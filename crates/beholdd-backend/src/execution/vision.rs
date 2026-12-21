//! Recorded image operators. Image queries use the whole frame, including
//! later patches. Language attention keeps its distinct causal contract.
use super::*;

/// Nonlinearity used by a visual block or its spatial merger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gelu {
    /// Tanh approximation for the transformer MLP.
    Tanh,
    /// Normal CDF for the patch merger.
    Gaussian,
}

impl Gelu {
    fn apply(self, value: f32) -> f32 {
        match self {
            Self::Tanh => {
                let z = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
                0.5 * value * (1. + (z * (value + 0.044715 * value * value * value)).tanh())
            }
            Self::Gaussian if value.abs() >= 8.0 => value.max(0.0),
            Self::Gaussian => {
                let x = f64::from(value);
                let mut term = x;
                let mut sum = x;
                for k in 1..=128 {
                    term *= x * x / f64::from(2 * k + 1);
                    sum += term;
                    if term.abs() <= f64::EPSILON * sum.abs() {
                        break;
                    }
                }
                let density = (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
                (x * (0.5 + sum * density)) as f32
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum VisionOp {
    Copy {
        dst: F32TensorView,
        src: F32TensorView,
    },
    Add {
        dst: F32TensorView,
        src: F32TensorView,
        scale: f32,
    },
    Norm {
        dst: F32TensorView,
        src: F32TensorView,
        affine: F32TensorView,
    },
    Activate {
        dst: F32TensorView,
        kind: Gelu,
    },
    Attend {
        dst: F32TensorView,
        q: F32TensorView,
        k: F32TensorView,
        v: F32TensorView,
        heads: usize,
    },
}

impl VisionOp {
    pub(crate) fn dst(&self) -> &F32TensorView {
        match self {
            Self::Copy { dst, .. }
            | Self::Add { dst, .. }
            | Self::Norm { dst, .. }
            | Self::Activate { dst, .. }
            | Self::Attend { dst, .. } => dst,
        }
    }
    pub(super) fn operands(&self) -> impl Iterator<Item = &F32TensorView> {
        let other = match self {
            Self::Copy { src, .. } | Self::Add { src, .. } => [Some(src), None, None],
            Self::Norm { src, affine, .. } => [Some(src), Some(affine), None],
            Self::Activate { .. } => [None, None, None],
            Self::Attend { q, k, v, .. } => [Some(q), Some(k), Some(v)],
        };
        std::iter::once(self.dst()).chain(other.into_iter().flatten())
    }
    pub(crate) fn validate(&self) -> Result<(), ExecutionError> {
        let n = self.dst().len();
        let valid = n > 0
            && match self {
                Self::Copy { src, .. } => src.len() == n && n <= 4096,
                Self::Add { src, scale, .. } => src.len() == n && scale.is_finite(),
                Self::Norm { src, affine, .. } => {
                    src.len() == n && n.checked_mul(2) == Some(affine.len())
                }
                Self::Activate { .. } => true,
                Self::Attend { q, k, v, heads, .. } => {
                    *heads > 0
                        && n.is_multiple_of(*heads)
                        && q.len() == n
                        && !k.is_empty()
                        && k.len() == v.len()
                        && k.len().is_multiple_of(n)
                }
            };
        if !valid {
            return Err(ExecutionError::Shape(
                "invalid image operator geometry or scale".into(),
            ));
        }
        Ok(())
    }
}

impl CommandList {
    fn image_op(&mut self, op: VisionOp) -> Result<(), ExecutionError> {
        op.validate()?;
        let command = Command::Vision(op);
        self.accept_owners(&command)?;
        self.commands.push(command);
        Ok(())
    }

    /// Copy the exact bits of a row of 1..=4096 elements at execution time.
    /// CPU copies snapshot overlapping inputs. Native copies require disjoint views.
    pub fn copy_f32(
        &mut self,
        dst: &F32TensorView,
        src: &F32TensorView,
    ) -> Result<(), ExecutionError> {
        self.image_op(VisionOp::Copy {
            dst: dst.clone(),
            src: src.clone(),
        })
    }

    /// Add a scaled, equally sized source to a nonempty destination.
    pub fn scaled_add(
        &mut self,
        dst: &F32TensorView,
        src: &F32TensorView,
        scale: f32,
    ) -> Result<(), ExecutionError> {
        self.image_op(VisionOp::Add {
            dst: dst.clone(),
            src: src.clone(),
            scale,
        })
    }

    /// Normalize one row using population variance, epsilon 1e-6 and the
    /// concatenated scale and bias vectors of a Qwen vision LayerNorm.
    pub fn vision_layer_norm(
        &mut self,
        dst: &F32TensorView,
        src: &F32TensorView,
        affine: &F32TensorView,
    ) -> Result<(), ExecutionError> {
        self.image_op(VisionOp::Norm {
            dst: dst.clone(),
            src: src.clone(),
            affine: affine.clone(),
        })
    }

    /// Apply the selected GELU in place.
    pub fn gelu(&mut self, dst: &F32TensorView, kind: Gelu) -> Result<(), ExecutionError> {
        self.image_op(VisionOp::Activate {
            dst: dst.clone(),
            kind,
        })
    }

    /// One bidirectional image query over every row in a position-major
    /// key/value pair. All heads have equal width and independent KV rows.
    pub fn image_attention(
        &mut self,
        dst: &F32TensorView,
        q: &F32TensorView,
        k: &F32TensorView,
        v: &F32TensorView,
        heads: usize,
    ) -> Result<(), ExecutionError> {
        self.image_op(VisionOp::Attend {
            dst: dst.clone(),
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            heads,
        })
    }
}

impl CpuExecutionDevice {
    pub(super) fn execute_vision(&self, op: &VisionOp) -> Result<(), ExecutionError> {
        let n = op.dst().len();
        let result = match op {
            VisionOp::Copy { src, .. } => self.snapshot_view(src)?,
            VisionOp::Add { dst, src, scale } => {
                let mut out = self.snapshot_view(dst)?;
                for (x, y) in out.iter_mut().zip(self.snapshot_view(src)?) {
                    *x += *scale * y;
                }
                out
            }
            VisionOp::Norm { src, affine, .. } => {
                let mut row = self.snapshot_view(src)?;
                let weights = self.snapshot_view(affine)?;
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
                let var = row
                    .iter()
                    .map(|&v| (f64::from(v) - mean).powi(2))
                    .sum::<f64>()
                    / n as f64;
                let inv = (var + f64::from(1e-6f32)).sqrt().recip();
                for (i, x) in row.iter_mut().enumerate() {
                    *x = ((f64::from(*x) - mean) * inv) as f32 * weights[i] + weights[i + n];
                }
                row
            }
            VisionOp::Activate { dst, kind } => {
                let mut row = self.snapshot_view(dst)?;
                for x in &mut row {
                    *x = kind.apply(*x);
                }
                row
            }
            VisionOp::Attend { q, k, v, heads, .. } => {
                let queries = self.snapshot_view(q)?;
                let keys = self.snapshot_view(k)?;
                let values = self.snapshot_view(v)?;
                let mut out = try_zeroed_f32(n, self.name(), "image attention output")?;
                let mut scores =
                    try_zeroed_f32(keys.len() / n, self.name(), "image attention scores")?;
                let d = n / heads;
                let scale = (d as f32).sqrt().recip();
                for head in 0..*heads {
                    let range = head * d..(head + 1) * d;
                    let q = &queries[range.clone()];
                    for (dot, row) in scores.iter_mut().zip(keys.chunks_exact(n)) {
                        *dot = q
                            .iter()
                            .zip(&row[range.clone()])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                    }
                    if !scores.iter().all(|x| x.is_finite()) {
                        return Err(ExecutionError::Shape(
                            "nonfinite image attention score".into(),
                        ));
                    }
                    self.cpu.softmax(&mut scores)?;
                    for (p, row) in scores.iter().zip(values.chunks_exact(n)) {
                        for (a, b) in out[range.clone()].iter_mut().zip(&row[range.clone()]) {
                            *a += p * b;
                        }
                    }
                }
                out
            }
        };
        self.replace_view(op.dst(), &result)
    }
}

#[cfg(test)]
mod tests;
