//! Hyper-connection mixing common to the raw and compressed Flash blocks.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::{gguf::Value, Gguf};
use beholdd_kernel::vecops;

use super::{weights, HYPER_STREAMS, WIDTH as MODEL_WIDTH};

const WIDTH: usize = MODEL_WIDTH as usize;
const STREAMS: usize = HYPER_STREAMS as usize;
const SINKHORN_ITERS: usize = 20;

pub(super) struct HyperConnections<'a> {
    gguf: &'a Gguf,
    layer: usize,
    rms_epsilon: f32,
    hyper_epsilon: f32,
}

impl<'a> HyperConnections<'a> {
    pub(super) fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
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
            layer,
            rms_epsilon: epsilon("attention.layer_norm_rms_epsilon")?,
            hyper_epsilon: epsilon("hyper_connection.epsilon")?,
        })
    }

    pub(super) fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }

    pub(super) fn normalize(&self, suffix: &str, x: &[f32], y: &mut [f32]) -> Result<()> {
        let name = format!("blk.{}.{}", self.layer, suffix);
        let w = weights::float_vector(self.gguf, &name, x.len())?;
        vecops::rmsnorm(y, x, Some(&w), self.rms_epsilon);
        Ok(())
    }

    pub(super) fn mix(
        &self,
        device: &dyn Device,
        branch: &str,
        residual: &[f32],
    ) -> Result<HyperMix> {
        ensure!(
            residual.len() == WIDTH * STREAMS && residual.iter().all(|x| x.is_finite()),
            "expected four finite DeepSeek V4 residual streams"
        );
        let layer = self.layer;
        let mut normalized = vec![0.0; residual.len()];
        vecops::rmsnorm(&mut normalized, residual, None, self.rms_epsilon);
        let mut logits = [0.0; STREAMS * (STREAMS + 2)];
        weights::multiply(
            self.gguf,
            device,
            &format!("blk.{layer}.hc_{branch}_fn.weight"),
            0,
            &normalized,
            &mut logits,
        )?;
        let shape = logits.len();
        let scale = weights::float_vector(
            self.gguf,
            &format!("blk.{layer}.hc_{branch}_scale.weight"),
            3,
        )?;
        let base = weights::float_vector(
            self.gguf,
            &format!("blk.{layer}.hc_{branch}_base.weight"),
            shape,
        )?;
        let pre: [f32; STREAMS] =
            std::array::from_fn(|i| sigmoid(logits[i] * scale[0] + base[i]) + self.hyper_epsilon);
        let post = std::array::from_fn(|i| {
            let offset = i + STREAMS;
            2.0 * sigmoid(logits[offset] * scale[1] + base[offset])
        });
        let mut comb = std::array::from_fn(|src| {
            std::array::from_fn(|dst| {
                let offset = 2 * STREAMS + src * STREAMS + dst;
                logits[offset] * scale[2] + base[offset]
            })
        });
        ensure!(
            comb.iter().flatten().all(|value| value.is_finite()),
            "non-finite DeepSeek V4 hyper-connection mixes"
        );
        sinkhorn(&mut comb, self.hyper_epsilon);
        let mut input = vec![0.0; WIDTH];
        for (stream, factor) in residual.chunks_exact(WIDTH).zip(pre) {
            for (out, &value) in input.iter_mut().zip(stream) {
                *out += value * factor;
            }
        }
        Ok(HyperMix { input, post, comb })
    }
}

pub(super) struct HyperMix {
    pub(super) input: Vec<f32>,
    post: [f32; STREAMS],
    comb: [[f32; STREAMS]; STREAMS],
}

impl HyperMix {
    pub(super) fn merge(&self, residual: &[f32], branch: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; residual.len()];
        for (dst, values) in output.chunks_exact_mut(WIDTH).enumerate() {
            for (value, &update) in values.iter_mut().zip(branch) {
                *value = update * self.post[dst];
            }
            for (src, original) in residual.chunks_exact(WIDTH).enumerate() {
                for (value, &prev) in values.iter_mut().zip(original) {
                    *value += prev * self.comb[src][dst];
                }
            }
        }
        output
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn sinkhorn(weights: &mut [[f32; STREAMS]; STREAMS], epsilon: f32) {
    let normalize_columns = |weights: &mut [[f32; STREAMS]; STREAMS]| {
        for col in 0..STREAMS {
            let sum = weights.iter().map(|row| row[col]).sum::<f32>() + epsilon;
            for row in weights.iter_mut() {
                row[col] /= sum;
            }
        }
    };
    for row in weights.iter_mut() {
        vecops::softmax(row);
        for entry in row {
            *entry += epsilon;
        }
    }
    normalize_columns(weights);
    for _ in 1..SINKHORN_ITERS {
        for row in weights.iter_mut() {
            let sum = row.iter().sum::<f32>() + epsilon;
            for entry in row {
                *entry /= sum;
            }
        }
        normalize_columns(weights);
    }
}
