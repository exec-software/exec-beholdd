//! Common acceptance rule for the two explicit device SwiGLU probes.
//! CPU rehearsals and the original packed-only paths remain bitwise.
use anyhow::{ensure, Context, Result};
use std::ffi::OsStr;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Tolerance {
    pub(crate) absolute: f64,
    pub(crate) relative: f64,
}

impl Tolerance {
    pub(crate) fn parse(absolute: &OsStr, relative: &OsStr) -> Result<Self> {
        let bound = |value: &OsStr| -> Result<f64> {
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
            absolute: bound(absolute)?,
            relative: bound(relative)?,
        })
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct ComparisonStats {
    pub(crate) compared: usize,
    pub(crate) bitwise: usize,
    pub(crate) max_absolute: f64,
    pub(crate) max_relative_nonzero: f64,
    pub(crate) max_fraction: f64,
}

impl ComparisonStats {
    /// Commit the row only after the last element has passed. The relative
    /// term always uses the CPU reference, including at magnitude zero.
    pub(crate) fn include(
        &mut self,
        actual: &[f32],
        reference: &[f32],
        tolerance: Option<Tolerance>,
    ) -> Result<()> {
        ensure!(
            !actual.is_empty() && actual.len() == reference.len(),
            "invalid comparison extent"
        );
        let mut next = *self;
        for (i, (&a, &b)) in actual.iter().zip(reference).enumerate() {
            ensure!(
                a.is_finite() && b.is_finite(),
                "nonfinite value at index {i}"
            );
            let same = a.to_bits() == b.to_bits();
            let error = (f64::from(a) - f64::from(b)).abs();
            let magnitude = f64::from(b).abs();
            if let Some(t) = tolerance {
                let limit = t.absolute + t.relative * magnitude;
                ensure!(
                    error <= limit,
                    "index {i} differs: actual {a}, reference {b}, error {error} exceeds {limit}"
                );
                if limit > 0. {
                    next.max_fraction = next.max_fraction.max(error / limit);
                }
            } else {
                ensure!(
                    same,
                    "bits differ at index {i}: actual {a:?}, reference {b:?}"
                );
            }
            next.max_absolute = next.max_absolute.max(error);
            if magnitude > 0. {
                next.max_relative_nonzero = next.max_relative_nonzero.max(error / magnitude);
            }
            next.bitwise += usize::from(same);
            next.compared += 1;
        }
        *self = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_tail_leaves_prior_rows_intact() -> Result<()> {
        let mut stats = ComparisonStats::default();
        stats.include(&[2.], &[2.], None)?;
        let prior = stats;
        let tolerance = Some(Tolerance::parse(OsStr::new("0"), OsStr::new("0.25"))?);
        for tail in [f32::NAN, f32::INFINITY, 0.01] {
            assert!(stats.include(&[5., tail], &[4., 0.], tolerance).is_err());
            assert_eq!(stats, prior);
        }
        assert!(stats.include(&[], &[], None).is_err());
        assert!(stats.include(&[-0.], &[0.], None).is_err());
        assert_eq!(stats, prior);
        Ok(())
    }
}
