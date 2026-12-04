//! DeepSeek V4 Flash dense compressed attention's disjoint 128-token groups.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{Device, Weight};
use beholdd_format::{gguf::Value, CheckpointId, GgmlType, Gguf};
use beholdd_kernel::vecops;

use super::{weights, AttentionKind, DeepSeek4Layout, HEAD_WIDTH, WIDTH};

/// Tokens represented by each completed dense compressed row.
pub const GROUP_SIZE: usize = 128;
const CHANNELS: usize = HEAD_WIDTH as usize;
const ROPE_WIDTH: usize = 64;

/// A shared key/value row ready at the final token of its group.
pub struct DenseRow {
    /// Absolute position of the first token, also the RoPE anchor.
    pub group_start: usize,
    /// RMS-normalized, tail-rotated key/value in the unquantized cache basis.
    pub kv: Vec<f32>,
}

#[derive(Clone, Copy)]
struct PoolCell {
    max: f64,
    weight: f64,
    weighted_value: f64,
}

impl PoolCell {
    const EMPTY: Self = Self {
        max: f64::NEG_INFINITY,
        weight: 0.0,
        weighted_value: 0.0,
    };

    fn push(&mut self, value: f32, score: f32) {
        let score = f64::from(score);
        let value = f64::from(value);
        if score > self.max {
            let shift = (self.max - score).exp();
            self.weight = self.weight * shift + 1.0;
            self.weighted_value = self.weighted_value * shift + value;
            self.max = score;
        } else {
            let weight = (score - self.max).exp();
            self.weight += weight;
            self.weighted_value += weight * value;
        }
    }

    fn mean(self) -> f32 {
        (self.weighted_value / self.weight) as f32
    }
}

/// Per-sequence compressor state. The caller owns the visible compressed KV
/// rows. This state holds at most 12 KiB of pooling accumulators at any position.
pub struct DenseState {
    checkpoint: CheckpointId,
    layer: usize,
    position: usize,
    pending: Box<[PoolCell; CHANNELS]>,
}

impl DenseState {
    /// Absolute position of the next normalized token.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Number of completed compressed rows in this sequence.
    pub fn visible_rows(&self) -> usize {
        self.position / GROUP_SIZE
    }
}

struct PackedProjection {
    bytes: Vec<u8>,
    kind: GgmlType,
}

impl PackedProjection {
    fn bind(gguf: &Gguf, name: &str) -> Result<Self> {
        let tensor = gguf.get(name).with_context(|| format!("missing {name}"))?;
        ensure!(
            tensor.dims() == [WIDTH, HEAD_WIDTH],
            "invalid projection shape for {name}"
        );
        let mut bytes = vec![0; usize::try_from(tensor.nbytes()).context("projection too large")?];
        gguf.read_into(tensor, &mut bytes)?;
        Ok(Self {
            bytes,
            kind: tensor.kind(),
        })
    }

    fn project(&self, device: &dyn Device, input: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            device.supports(self.kind),
            "{} does not support {} for HCA projection",
            device.name(),
            self.kind.name()
        );
        device.matvec(
            output,
            input,
            &Weight {
                bytes: &self.bytes,
                kind: self.kind,
                rows: CHANNELS,
                cols: WIDTH as usize,
            },
        )?;
        Ok(())
    }
}

/// Native CPU reference for one dense compressor. Its packed projections and
/// APE are shared across sequences, and loaded once when the layer is bound.
pub struct DenseCompressor {
    checkpoint: CheckpointId,
    layer: usize,
    context: u64,
    rms_epsilon: f32,
    rotary: Vec<f64>,
    kv: PackedProjection,
    gate: PackedProjection,
    ape: Vec<f32>,
    norm: Vec<f32>,
}

impl DenseCompressor {
    /// Bind the checkpoint weights of one 128:1 layer.
    pub fn bind(gguf: &Gguf, layer: usize) -> Result<Self> {
        let layout = DeepSeek4Layout::bind(gguf)?;
        ensure!(
            layout.attention.get(layer) == Some(&AttentionKind::Compressed),
            "layer is not DeepSeek V4 dense compressed attention"
        );
        let positive = |key: &str| -> Result<f64> {
            gguf.kv(key)
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value > 0.0)
                .with_context(|| format!("missing or invalid DeepSeek V4 {key}"))
        };
        let base = positive("attention.compress_rope_freq_base")?;
        let factor = positive("rope.scaling.factor")?;
        let original = gguf
            .kv("rope.scaling.original_context_length")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0)
            .context("missing or invalid DeepSeek V4 original context")?;
        let fast = positive("rope.scaling.yarn_beta_fast")?;
        let slow = positive("rope.scaling.yarn_beta_slow")?;
        let rms_epsilon = positive("attention.layer_norm_rms_epsilon")? as f32;
        ensure!(
            gguf.kv("rope.scaling.type").and_then(Value::as_str) == Some("yarn")
                && base > 1.0
                && factor >= 1.0
                && fast > slow
                && rms_epsilon.is_finite()
                && rms_epsilon > 0.0,
            "invalid DeepSeek V4 compressed rotary parameters"
        );

        let stem = format!("blk.{layer}.attn_compressor");
        let name = format!("{stem}_ape.weight");
        let tensor = gguf.get(&name).with_context(|| format!("missing {name}"))?;
        ensure!(
            tensor.kind() == GgmlType(0) && tensor.dims() == [HEAD_WIDTH, GROUP_SIZE as u64],
            "invalid {name}"
        );
        let mut bytes = vec![0; CHANNELS * GROUP_SIZE * 4];
        gguf.read_into(tensor, &mut bytes)?;
        let ape: Vec<_> = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
            .collect();
        ensure!(
            ape.iter().all(|value| value.is_finite()),
            "nonfinite values in {name}"
        );
        Ok(Self {
            checkpoint: gguf.checkpoint_id(),
            layer,
            context: layout.context,
            rms_epsilon,
            rotary: vecops::rope_freqs(base, ROPE_WIDTH, original, factor, fast, slow),
            kv: PackedProjection::bind(gguf, &format!("{stem}_kv.weight"))?,
            gate: PackedProjection::bind(gguf, &format!("{stem}_gate.weight"))?,
            ape,
            norm: weights::float_vector(gguf, &format!("{stem}_norm.weight"), CHANNELS)?,
        })
    }

    /// Start a sequence before the first token.
    pub fn sequence(&self) -> DenseState {
        DenseState {
            checkpoint: self.checkpoint,
            layer: self.layer,
            position: 0,
            pending: Box::new([PoolCell::EMPTY; CHANNELS]),
        }
    }

    /// Project a normalized layer input and append it to its current group.
    /// A completed group returns one row. Any failure leaves state unchanged.
    pub fn advance(
        &self,
        state: &mut DenseState,
        input: &[f32],
        device: &dyn Device,
    ) -> Result<Option<DenseRow>> {
        self.advance_with(state, input, device, |_| Ok(()))
            .map(|(row, ())| row)
    }

    pub(super) fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }

    pub(super) fn rotary_at(&self, position: usize, cos: &mut [f32], sin: &mut [f32]) {
        vecops::rope_at(&self.rotary, position, cos, sin);
    }

    pub(super) fn advance_with<T>(
        &self,
        state: &mut DenseState,
        input: &[f32],
        device: &dyn Device,
        finish: impl FnOnce(Option<&DenseRow>) -> Result<T>,
    ) -> Result<(Option<DenseRow>, T)> {
        ensure!(
            state.checkpoint == self.checkpoint && state.layer == self.layer,
            "dense compressor state belongs to another checkpoint or layer"
        );
        let position = state.position();
        ensure!(
            (position as u64) < self.context,
            "dense compressor exceeds checkpoint context"
        );
        ensure!(
            input.len() == WIDTH as usize && input.iter().all(|v| v.is_finite()),
            "expected finite normalized DeepSeek V4 layer input"
        );
        let mut values = [0.0; CHANNELS];
        let mut scores = [0.0; CHANNELS];
        self.kv.project(device, input, &mut values)?;
        self.gate.project(device, input, &mut scores)?;
        let offset = position % GROUP_SIZE;
        let bias = &self.ape[offset * CHANNELS..(offset + 1) * CHANNELS];
        for (score, bias) in scores.iter_mut().zip(bias) {
            *score += bias;
        }
        ensure!(
            values.iter().chain(&scores).all(|value| value.is_finite()),
            "nonfinite DeepSeek V4 dense compressor projection"
        );

        let result = if offset + 1 == GROUP_SIZE {
            let group_start = position - offset;
            let pooled: [f32; CHANNELS] = std::array::from_fn(|index| {
                let mut cell = state.pending[index];
                cell.push(values[index], scores[index]);
                cell.mean()
            });
            let mut kv = vec![0.0; CHANNELS];
            vecops::rmsnorm(&mut kv, &pooled, Some(&self.norm), self.rms_epsilon);
            let mut cos = [0.0; ROPE_WIDTH / 2];
            let mut sin = [0.0; ROPE_WIDTH / 2];
            // YaRN frequency interpolation stays active. The reference's magnitude
            // factors cancel, and RoPE starts at the first token of the group.
            self.rotary_at(group_start, &mut cos, &mut sin);
            vecops::rope_apply(&mut kv[CHANNELS - ROPE_WIDTH..], &cos, &sin, false);
            ensure!(
                kv.iter().all(|value| value.is_finite()),
                "nonfinite DeepSeek V4 compressed KV row"
            );
            Some(DenseRow { group_start, kv })
        } else {
            None
        };
        let output = finish(result.as_ref())?;
        if result.is_some() {
            state.pending.fill(PoolCell::EMPTY);
        } else {
            for (index, cell) in state.pending.iter_mut().enumerate() {
                cell.push(values[index], scores[index]);
            }
        }
        state.position += 1;
        Ok((result, output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_pool_matches_stable_batch_softmax() {
        for channel in 0..5 {
            let rows: Vec<(f32, f32)> = (0..GROUP_SIZE)
                .map(|position| {
                    let value = ((position * 71 + channel * 19) % 257) as f32 - 128.0;
                    let logit = match channel {
                        0 => position as f32 * 29.0 - 1_500.0,
                        1 => 1_100.0 - position as f32 * 29.0,
                        2 => 1_500.0,
                        _ => ((position * 53 + channel * 11) % 127) as f32 / 31.0,
                    };
                    (value, logit)
                })
                .collect();
            let max = rows
                .iter()
                .map(|&(_, logit)| f64::from(logit))
                .fold(f64::NEG_INFINITY, f64::max);
            let mut expected = 0.0;
            let mut weight_sum = 0.0;
            let mut cell = PoolCell::EMPTY;
            for (value, logit) in rows {
                let weight = (f64::from(logit) - max).exp();
                expected += f64::from(value) * weight;
                weight_sum += weight;
                cell.push(value, logit);
            }
            assert_eq!(cell.mean(), (expected / weight_sum) as f32);
        }
        assert_eq!(std::mem::size_of::<[PoolCell; CHANNELS]>(), 12 * 1024);
    }
}
