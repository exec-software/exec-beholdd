//! Only the native device-FFN experiment can request approximate scores.
//! Greedy choices, termination and callback order are always exact.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Tolerance {
    absolute: f64,
    relative: f64,
}

impl Tolerance {
    pub(super) fn parse(absolute: &OsStr, relative: &OsStr) -> Result<Self> {
        let parse = |value: &OsStr| -> Result<f64> {
            let n = value
                .to_str()
                .context("expected numeric tolerance")?
                .parse::<f64>()?;
            ensure!(
                n.is_finite() && (0.0..=1.0).contains(&n),
                "tolerance must be finite in 0..=1"
            );
            Ok(n)
        };
        Ok(Self {
            absolute: parse(absolute)?,
            relative: parse(relative)?,
        })
    }
}

#[derive(Default)]
pub(super) struct Scores {
    bitwise: usize,
    compared: usize,
    max_absolute_error: f64,
    max_fraction_of_limit: f64,
}

impl Scores {
    pub(super) fn observe(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        tolerance: Option<Tolerance>,
    ) -> Result<usize> {
        let Some(tolerance) = tolerance else {
            let winner = compare(actual, reference)?;
            self.compared += actual.len();
            self.bitwise += actual.len();
            return Ok(winner);
        };
        ensure!(actual.len() == reference.len(), "score count differs");
        // greedy() checks every score for finiteness and resolves ties by ID.
        let winner = greedy(actual)?;
        ensure!(winner == greedy(reference)?, "greedy token mismatch");
        for (id, (&a, &b)) in actual.iter().zip(reference).enumerate() {
            let error = (f64::from(a) - f64::from(b)).abs();
            let limit = tolerance.absolute + tolerance.relative * f64::from(b).abs();
            ensure!(
                error <= limit,
                "token {id} has score {a}, reference {b}, error {error} exceeds {limit}"
            );
            self.bitwise += usize::from(a.to_bits() == b.to_bits());
            self.max_absolute_error = self.max_absolute_error.max(error);
            // The only admissible error at a zero limit is exactly zero.
            if limit > 0. {
                self.max_fraction_of_limit = self.max_fraction_of_limit.max(error / limit);
            }
        }
        self.compared += actual.len();
        Ok(winner)
    }

    pub(super) fn report(&self, report: &mut Value, tolerance: Option<Tolerance>) -> Result<()> {
        ensure!(self.compared == STEPS * ROWS, "incomplete score comparison");
        report["finite_bitwise_matches"] = json!(self.bitwise);
        if let Some(tolerance) = tolerance {
            report["score_comparison"] = json!({
                "criterion":"abs(actual-reference) <= atol + rtol * abs(reference)",
                "atol":tolerance.absolute, "rtol":tolerance.relative,
                "finite_scores_within_tolerance":self.compared,
                "max_absolute_error":self.max_absolute_error,
                "max_fraction_of_limit":self.max_fraction_of_limit,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_limits_use_reference_scale_and_preserve_greedy_order() -> Result<()> {
        let mut scores = Scores::default();
        let limits = Some(Tolerance {
            absolute: 0.25,
            relative: 0.125,
        });
        assert_eq!(
            scores.observe(&[4., -2.5, 0.25], &[4., -2., 0.], limits)?,
            0
        );
        assert_eq!(scores.compared, 3);
        assert_eq!(scores.bitwise, 1);
        assert_eq!(scores.max_absolute_error, 0.5);
        assert_eq!(scores.max_fraction_of_limit, 1.);
        assert!(scores.observe(&[4., -2.51], &[4., -2.], limits).is_err());
        assert!(scores.observe(&[4., 4.01], &[4., 4.], limits).is_err());
        assert!(scores.observe(&[4.], &[4., 4.], limits).is_err());
        assert!(scores.observe(&[4., f32::NAN], &[4., 0.], limits).is_err());
        assert!(scores.observe(&[4.], &[f32::INFINITY], limits).is_err());
        Ok(())
    }

    #[test]
    fn zero_limit_is_well_defined_and_cpu_stays_bitwise() -> Result<()> {
        let mut scores = Scores::default();
        let zero = Some(Tolerance {
            absolute: 0.,
            relative: 0.,
        });
        scores.observe(&[-0.], &[0.], zero)?;
        assert_eq!(scores.max_fraction_of_limit, 0.);
        assert_eq!(scores.bitwise, 0);
        assert!(scores.observe(&[-0.], &[0.], None).is_err());
        assert!(scores.observe(&[1.], &[0.], zero).is_err());
        assert!(scores.report(&mut json!({}), zero).is_err());
        Ok(())
    }
}
