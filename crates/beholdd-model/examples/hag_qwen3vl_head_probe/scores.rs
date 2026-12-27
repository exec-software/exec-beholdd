//! Native FFN, resident and image probes require explicit numerical limits.
//! Greedy choices, termination and callback order are always exact.
use super::*;

pub(super) use crate::numerics::{ComparisonStats as Scores, Tolerance};

impl Scores {
    pub(super) fn observe(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        tolerance: Option<Tolerance>,
    ) -> Result<usize> {
        let winner = greedy(actual)?;
        ensure!(winner == greedy(reference)?, "greedy token mismatch");
        self.include(actual, reference, tolerance)?;
        Ok(winner)
    }

    pub(super) fn report(&self, report: &mut Value, tolerance: Option<Tolerance>) -> Result<()> {
        self.report_rows(report, tolerance, STEPS)
    }

    pub(super) fn report_rows(
        &self,
        report: &mut Value,
        tolerance: Option<Tolerance>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows.checked_mul(ROWS) == Some(self.compared),
            "incomplete score comparison"
        );
        report["finite_bitwise_matches"] = json!(self.bitwise);
        if let Some(tolerance) = tolerance {
            report["score_comparison"] = json!({
                "criterion":"abs(actual-reference) <= atol + rtol * abs(reference)",
                "atol":tolerance.absolute, "rtol":tolerance.relative,
                "finite_scores_within_tolerance":self.compared,
                "max_absolute_error":self.max_absolute,
                "max_relative_error_nonzero_reference":self.max_relative_nonzero,
                "max_fraction_of_limit":self.max_fraction,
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
        assert_eq!(scores.max_absolute, 0.5);
        assert_eq!(scores.max_fraction, 1.);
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
        assert_eq!(scores.max_fraction, 0.);
        assert_eq!(scores.bitwise, 0);
        assert!(scores.observe(&[-0.], &[0.], None).is_err());
        assert!(scores.observe(&[1.], &[0.], zero).is_err());
        assert!(scores.report(&mut json!({}), zero).is_err());
        Ok(())
    }
}
