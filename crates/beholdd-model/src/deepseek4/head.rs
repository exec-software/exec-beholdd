//! Flash's final hyper-connection collapse, RMS normalization, and logits.

use std::ops::Range;

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::{gguf::Value, Gguf};
use beholdd_kernel::vecops;

use super::{weights, DeepSeek4Layout, HYPER_STREAMS, HYPER_WIDTH, VOCABULARY, WIDTH};

const STREAMS: usize = HYPER_STREAMS as usize;
const MODEL: usize = WIDTH as usize;
const RESIDUAL: usize = HYPER_WIDTH as usize;
const LOGIT_TILE: usize = 1024;

/// Bound output head for the no-draft DeepSeek V4 Flash checkpoint.
pub struct OutputHead<'a> {
    gguf: &'a Gguf,
    rms_epsilon: f32,
    hyper_epsilon: f32,
    mix_scale: f32,
    mix_base: Vec<f32>,
    norm: Vec<f32>,
}

impl<'a> OutputHead<'a> {
    /// Validate the checkpoint layout and load the compact head metadata.
    pub fn bind(gguf: &'a Gguf) -> Result<Self> {
        DeepSeek4Layout::bind(gguf)?;
        let epsilon = |name: &str| -> Result<f32> {
            let value =
                gguf.kv(name)
                    .and_then(Value::as_f64)
                    .with_context(|| format!("missing DeepSeek V4 {name}"))? as f32;
            ensure!(
                value.is_finite() && value > 0.0,
                "invalid DeepSeek V4 {name}"
            );
            Ok(value)
        };
        Ok(Self {
            gguf,
            rms_epsilon: epsilon("attention.layer_norm_rms_epsilon")?,
            hyper_epsilon: epsilon("hyper_connection.epsilon")?,
            mix_scale: weights::float_vector(gguf, "output_hc_scale.weight", 1)?[0],
            mix_base: weights::float_vector(gguf, "output_hc_base.weight", STREAMS)?,
            norm: weights::float_vector(gguf, "output_norm.weight", MODEL)?,
        })
    }

    /// Collapse the final four residual streams and produce the normalized
    /// vector consumed by the vocabulary projection.
    pub fn normalized(&self, residual: &[f32], device: &dyn Device) -> Result<Vec<f32>> {
        ensure!(
            residual.len() == RESIDUAL && residual.iter().all(|value| value.is_finite()),
            "expected four finite final DeepSeek V4 residual streams"
        );
        let mut flat_norm = vec![0.0; RESIDUAL];
        vecops::rmsnorm(&mut flat_norm, residual, None, self.rms_epsilon);
        let mut mixes = [0.0; STREAMS];
        weights::multiply(
            self.gguf,
            device,
            "output_hc_fn.weight",
            0,
            &flat_norm,
            &mut mixes,
        )?;
        for (mix, &base) in mixes.iter_mut().zip(&self.mix_base) {
            *mix = *mix * self.mix_scale + base;
        }
        ensure!(
            mixes.iter().all(|value| value.is_finite()),
            "invalid DeepSeek V4 output hyper-connection mixes"
        );

        let mut hidden = [0.0; MODEL];
        for (stream, logit) in residual.chunks_exact(MODEL).zip(mixes) {
            let weight = 1.0 / (1.0 + (-logit).exp()) + self.hyper_epsilon;
            for (out, &input) in hidden.iter_mut().zip(stream) {
                *out += input * weight;
            }
        }
        let mut normalized = vec![0.0; MODEL];
        vecops::rmsnorm(&mut normalized, &hidden, Some(&self.norm), self.rms_epsilon);
        ensure!(
            normalized.iter().all(|value| value.is_finite()),
            "non-finite DeepSeek V4 normalized output"
        );
        Ok(normalized)
    }

    /// Project a vocabulary range in bounded packed tiles. The input is the
    /// vector returned by [`Self::normalized`]. Rows are returned in token order.
    pub fn logits_range(
        &self,
        normalized: &[f32],
        rows: Range<usize>,
        device: &dyn Device,
    ) -> Result<Vec<f32>> {
        ensure!(
            normalized.len() == MODEL && normalized.iter().all(|value| value.is_finite()),
            "invalid normalized DeepSeek V4 output input"
        );
        ensure!(
            rows.start < rows.end && rows.end <= VOCABULARY as usize,
            "invalid DeepSeek V4 vocabulary row range"
        );
        let mut logits = vec![0.0; rows.len()];
        for (first, chunk) in rows.step_by(LOGIT_TILE).zip(logits.chunks_mut(LOGIT_TILE)) {
            weights::multiply(self.gguf, device, "output.weight", first, normalized, chunk)?;
        }
        Ok(logits)
    }

    /// Collapse the residual streams and project the full vocabulary.
    pub fn logits(&self, residual: &[f32], device: &dyn Device) -> Result<Vec<f32>> {
        let normalized = self.normalized(residual, device)?;
        self.logits_range(&normalized, 0..VOCABULARY as usize, device)
    }
}
