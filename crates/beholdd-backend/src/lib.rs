//! The `Device` trait and its implementations.
//!
//! Owns: `cpu` (the correctness reference, and a real target on unified memory),
//! `vulkan` (the first accelerated backend), and `hag` — our own AMDGPU DRM path.
//!
//! # What this trait is for, and what it deliberately is not
//!
//! It exists so a model is written once and runs anywhere. The measure of whether the
//! seam is in the right place is Gate M4.3: **adding Vulkan must change no model code.**
//!
//! So the operations here are named at the level a model actually thinks in — "matvec
//! against a quantised weight", "normalise", "attend" — and not at the level of memory
//! management. A trait full of `alloc`/`copy`/`launch_kernel` would be a device API, and
//! every model written against it would end up containing device logic, which is the
//! same failure with more steps.
//!
//! # A trait with one implementation is a guess
//!
//! This one currently has exactly one, so it is currently a guess. It is written from
//! what the first real model needs (`qwen3moe`: GQA, RMSNorm, RoPE, SwiGLU, a top-k
//! router, and quantised matvecs) rather than from what a GPU offers, and it should be
//! expected to move when Vulkan lands. That is the point of doing Vulkan before HAG.
//!
//! Nothing here is stable until two backends implement it.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod cpu;

use beholdd_format::GgmlType;

/// A weight as it sits in memory: the raw bytes plus what they mean.
///
/// Weights are **not** dequantised at load. That is the whole economy of this engine: an
/// expert held as MXFP4 is 12.6 MB and as f32 is 100 MB, and since a matvec is
/// bandwidth-bound, reading an eighth of the bytes is faster rather than slower. A
/// `Device` that needs floats must dequantise on its own terms, at its own time.
#[derive(Debug, Clone, Copy)]
pub struct Weight<'a> {
    /// The stored bytes, exactly as read from the checkpoint.
    pub bytes: &'a [u8],
    /// How to interpret them.
    pub kind: GgmlType,
    /// Output length, i.e. the number of rows.
    pub rows: usize,
    /// Input length, i.e. the width of a row.
    pub cols: usize,
}

/// What went wrong, in terms a caller can act on.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    /// The device has no decoder for this weight format.
    ///
    /// This is a REFUSAL, not a fallback. Silently taking a slower or different path
    /// would make a model's numerics depend on which device it landed on.
    #[error("{device} cannot decode {kind} (weight {rows}x{cols})")]
    UnsupportedFormat {
        /// Device name.
        device: &'static str,
        /// The ggml type name.
        kind: String,
        /// Rows.
        rows: usize,
        /// Columns.
        cols: usize,
    },
    /// Shapes did not agree.
    #[error("shape mismatch: {0}")]
    Shape(String),
}

/// Where arithmetic happens.
///
/// Implementations must be deterministic: the same inputs give bit-identical outputs
/// across runs on the same device. A non-deterministic engine cannot be bisected, which
/// is Gate M1.3.
pub trait Device: Send + Sync {
    /// Name, for diagnostics and for error messages that must say who refused.
    fn name(&self) -> &'static str;

    /// Whether this device can decode a weight format at all.
    ///
    /// Asked at BIND time so an unsupported format is a load failure with a clear
    /// message, rather than a surprise part-way through generating a token.
    fn supports(&self, kind: GgmlType) -> bool;

    /// `y[r] = sum_i W[r][i] * x[i]`, overwriting `y`.
    fn matvec(&self, y: &mut [f32], x: &[f32], w: &Weight<'_>) -> Result<(), DeviceError>;

    /// As [`Device::matvec`] but accumulating into `y`.
    ///
    /// Separate from `matvec` because an MoE sums experts into one buffer, and a caller
    /// that had to zero-and-add would either allocate per expert or get it wrong.
    fn matvec_add(
        &self,
        y: &mut [f32],
        x: &[f32],
        w: &Weight<'_>,
        scale: f32,
    ) -> Result<(), DeviceError>;

    /// `y = x / sqrt(mean(x^2) + eps) * weight`.
    fn rmsnorm(&self, y: &mut [f32], x: &[f32], weight: Option<&[f32]>, eps: f32);

    /// Softmax in place. `-inf` entries must produce exactly zero.
    fn softmax(&self, v: &mut [f32]);

    /// `gate[i] = silu(gate[i]) * up[i]`, with an optional clamp.
    fn swiglu(&self, gate: &mut [f32], up: &[f32], limit: f32);

    /// Apply a rotary embedding in place. Pairs are interleaved.
    fn rope(&self, x: &mut [f32], cos: &[f32], sin: &[f32], inverse: bool);
}
