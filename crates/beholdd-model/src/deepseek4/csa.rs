//! Causal four-to-one overlapping compressor used by indexed DeepSeek V4 layers.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::{gguf::Value, CheckpointId, Gguf};
use beholdd_kernel::vecops;

use super::{weights, AttentionKind, DeepSeek4Layout, HEAD_WIDTH, INDEX_WIDTH, WIDTH};

const GROUP: usize = 4;
pub(super) const ROPE: usize = 64;

/// A shared K/V row and its indexer key, available at the same causal boundary.
pub struct IndexedRow {
    /// Position of the first token in the newly completed current group.
    pub group_start: usize,
    /// Shared attention key/value after RMS normalization and tail RoPE.
    pub kv: Vec<f32>,
    /// Sparse indexer key after RMS normalization and tail RoPE.
    pub index_key: Vec<f32>,
}

struct Projection {
    values: Vec<f32>,
    logits: Vec<f32>,
}

struct TokenProjections {
    kv: Projection,
    index: Projection,
}

#[derive(Default)]
struct Groups {
    position: usize,
    previous: Vec<TokenProjections>,
    partial: Vec<TokenProjections>,
}

impl Groups {
    fn commit(&mut self, projection: TokenProjections) {
        self.partial.push(projection);
        self.position += 1;
        if self.partial.len() == GROUP {
            std::mem::swap(&mut self.previous, &mut self.partial);
            self.partial.clear();
        }
    }

    fn pool(
        &self,
        token: &TokenProjections,
        width: usize,
        choose: fn(&TokenProjections) -> &Projection,
    ) -> Vec<f32> {
        let rows: Vec<_> = self
            .previous
            .iter()
            .map(|row| (choose(row), 0))
            .chain(
                self.partial
                    .iter()
                    .chain([token])
                    .map(|row| (choose(row), width)),
            )
            .collect();
        let mut weights = [0.0; 2 * GROUP];
        (0..width)
            .map(|channel| {
                for (weight, &(row, half)) in weights.iter_mut().zip(&rows) {
                    *weight = row.logits[half + channel];
                }
                let weights = &mut weights[..rows.len()];
                vecops::softmax(weights);
                weights
                    .iter()
                    .zip(&rows)
                    .map(|(&weight, &(row, half))| weight * row.values[half + channel])
                    .sum()
            })
            .collect()
    }
}

/// State for one sequence and one indexed layer. Stores at most seven projected
/// tokens, so incomplete groups do not increase the long-context cache.
pub struct IndexedState {
    checkpoint: CheckpointId,
    layer: usize,
    groups: Groups,
}

impl IndexedState {
    /// Absolute position of the next token to be projected.
    pub fn position(&self) -> usize {
        self.groups.position
    }

    /// Number of rows a caller should have appended to each compressed cache.
    pub fn visible_rows(&self) -> usize {
        self.position() / GROUP
    }
}

struct ProjectionWeights {
    width: usize,
    stem: String,
    ape: Vec<f32>,
    norm: Vec<f32>,
}

impl ProjectionWeights {
    fn bind(gguf: &Gguf, stem: String, width: usize) -> Result<Self> {
        let name = format!("{stem}_ape.weight");
        let tensor = gguf.get(&name).with_context(|| format!("missing {name}"))?;
        ensure!(
            tensor.kind().0 == 0 && tensor.dims() == &[2 * width as u64, GROUP as u64],
            "invalid {name}"
        );
        let mut bytes = vec![0u8; 2 * width * GROUP * 4];
        gguf.read_into(tensor, &mut bytes)?;
        let ape: Vec<_> = bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect();
        ensure!(
            ape.iter().all(|value| value.is_finite()),
            "non-finite {name}"
        );
        let norm = weights::float_vector(gguf, &format!("{stem}_norm.weight"), width)?;
        Ok(Self {
            width,
            stem,
            ape,
            norm,
        })
    }

    fn project(
        &self,
        gguf: &Gguf,
        position: usize,
        input: &[f32],
        device: &dyn Device,
    ) -> Result<Projection> {
        let mut values = vec![0.0; 2 * self.width];
        let mut logits = vec![0.0; 2 * self.width];
        weights::multiply(
            gguf,
            device,
            &format!("{}_kv.weight", self.stem),
            0,
            input,
            &mut values,
        )?;
        weights::multiply(
            gguf,
            device,
            &format!("{}_gate.weight", self.stem),
            0,
            input,
            &mut logits,
        )?;
        let offset = position % GROUP * logits.len();
        for (logit, &bias) in logits.iter_mut().zip(&self.ape[offset..]) {
            *logit += bias;
        }
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "non-finite DeepSeek V4 compression gate"
        );
        Ok(Projection { values, logits })
    }

    fn finish(
        &self,
        pooled: &[f32],
        rms_epsilon: f32,
        cos: &[f32],
        sin: &[f32],
    ) -> Result<Vec<f32>> {
        let mut output = vec![0.0; self.width];
        vecops::rmsnorm(&mut output, pooled, Some(&self.norm), rms_epsilon);
        vecops::rope_apply(&mut output[self.width - ROPE..], cos, sin, false);
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "non-finite compressed DeepSeek V4 row"
        );
        Ok(output)
    }
}

/// CPU reference for one indexed layer's K/V and indexer compressors. Returns
/// untransformed cache rows suitable for an f32 cache. A quantized backend can
/// apply its separate Hadamard transform to match its query/cache encoding.
pub struct IndexedCompressor<'a> {
    gguf: &'a Gguf,
    layer: usize,
    context: u64,
    rms_epsilon: f32,
    rotary: Vec<f64>,
    kv: ProjectionWeights,
    index: ProjectionWeights,
}

impl<'a> IndexedCompressor<'a> {
    /// Bind the compressor of one actual 4:1 layer from the Flash checkpoint.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        let layout = DeepSeek4Layout::bind(gguf)?;
        ensure!(
            layout.attention.get(layer) == Some(&AttentionKind::Indexed),
            "layer is not DeepSeek V4 indexed attention"
        );
        let positive = |name: &str| -> Result<f64> {
            let value = gguf
                .kv(name)
                .and_then(Value::as_f64)
                .with_context(|| format!("missing DeepSeek V4 {name}"))?;
            ensure!(
                value.is_finite() && value > 0.0,
                "invalid DeepSeek V4 {name}"
            );
            Ok(value)
        };
        let base = positive("attention.compress_rope_freq_base")?;
        let factor = positive("rope.scaling.factor")?;
        let original = gguf
            .kv("rope.scaling.original_context_length")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .filter(|&value| value > 0)
            .context("invalid original DeepSeek V4 YaRN context")?;
        ensure!(
            gguf.kv("rope.scaling.type").and_then(Value::as_str) == Some("yarn"),
            "DeepSeek V4 compressed attention requires YaRN"
        );
        let fast = positive("rope.scaling.yarn_beta_fast")?;
        let slow = positive("rope.scaling.yarn_beta_slow")?;
        let rms_epsilon = positive("attention.layer_norm_rms_epsilon")? as f32;
        ensure!(
            base > 1.0
                && factor >= 1.0
                && fast > slow
                && rms_epsilon.is_finite()
                && rms_epsilon > 0.0,
            "invalid DeepSeek V4 compression parameters"
        );
        Ok(Self {
            gguf,
            layer,
            context: layout.context,
            rms_epsilon,
            rotary: vecops::rope_freqs(base, ROPE, original, factor, fast, slow),
            kv: ProjectionWeights::bind(
                gguf,
                format!("blk.{layer}.attn_compressor"),
                HEAD_WIDTH as usize,
            )?,
            index: ProjectionWeights::bind(
                gguf,
                format!("blk.{layer}.indexer_compressor"),
                INDEX_WIDTH as usize,
            )?,
        })
    }

    /// Allocate state for one fresh sequence.
    pub fn sequence(&self) -> IndexedState {
        IndexedState {
            checkpoint: self.gguf.checkpoint_id(),
            layer: self.layer,
            groups: Groups::default(),
        }
    }

    /// Project one normalized layer input. An incomplete group returns
    /// `None`. A complete group returns both rows and only then commits.
    pub fn advance(
        &self,
        state: &mut IndexedState,
        input: &[f32],
        device: &dyn Device,
    ) -> Result<Option<IndexedRow>> {
        self.advance_with(state, input, device, |_| Ok(()))
            .map(|(row, ())| row)
    }

    // Scoring may inspect the row completed by this token. If scoring fails,
    // do not advance either the compressor or its caller's causal cache.
    pub(super) fn advance_with<T>(
        &self,
        state: &mut IndexedState,
        input: &[f32],
        device: &dyn Device,
        inspect: impl FnOnce(Option<&IndexedRow>) -> Result<T>,
    ) -> Result<(Option<IndexedRow>, T)> {
        ensure!(
            state.checkpoint == self.gguf.checkpoint_id() && state.layer == self.layer,
            "DeepSeek V4 compressor state belongs to a different layer or checkpoint"
        );
        let position = state.position();
        ensure!(
            (position as u64) < self.context,
            "DeepSeek V4 compressor exceeds checkpoint context"
        );
        ensure!(
            input.len() == WIDTH as usize && input.iter().all(|value| value.is_finite()),
            "expected finite normalized DeepSeek V4 layer input"
        );
        let projection = TokenProjections {
            kv: self.kv.project(self.gguf, position, input, device)?,
            index: self.index.project(self.gguf, position, input, device)?,
        };
        let result = if position % GROUP + 1 == GROUP {
            let group_start = position + 1 - GROUP;
            let kv = state.groups.pool(&projection, self.kv.width, |row| &row.kv);
            let index = state
                .groups
                .pool(&projection, self.index.width, |row| &row.index);
            let mut cos = [0.0; ROPE / 2];
            let mut sin = [0.0; ROPE / 2];
            // The pinned graph's YaRN magnitude factors cancel for this
            // rotation. Its frequency interpolation remains in use.
            self.rotary_at(group_start, &mut cos, &mut sin);
            Some(IndexedRow {
                group_start,
                kv: self.kv.finish(&kv, self.rms_epsilon, &cos, &sin)?,
                index_key: self.index.finish(&index, self.rms_epsilon, &cos, &sin)?,
            })
        } else {
            None
        };
        let inspected = inspect(result.as_ref())?;
        state.groups.commit(projection);
        Ok((result, inspected))
    }

    pub(super) fn rotary_at(&self, position: usize, cos: &mut [f32], sin: &mut [f32]) {
        vecops::rope_at(&self.rotary, position, cos, sin);
    }

    pub(super) fn rms_epsilon(&self) -> f32 {
        self.rms_epsilon
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(position: usize) -> TokenProjections {
        let v = position as f32;
        let logits = vec![v * 0.1, -v * 0.03, -v * 0.02, v * 0.05];
        TokenProjections {
            kv: Projection {
                values: vec![50.0 + v, 60.0 + v, 10.0 + v, 20.0 + v],
                logits: logits.clone(),
            },
            index: Projection {
                values: vec![1.0 - v, 30.0 - v, 40.0 - v, 70.0 - v],
                logits,
            },
        }
    }

    #[test]
    fn groups_use_only_completed_current_right_and_previous_left() {
        let mut groups = Groups::default();
        for position in 0..11 {
            let next = row(position);
            if position % GROUP == GROUP - 1 {
                for pick in [
                    (|projection: &TokenProjections| &projection.kv)
                        as fn(&TokenProjections) -> &Projection,
                    |projection| &projection.index,
                ] {
                    let actual = groups.pool(&next, 2, pick);
                    let start = position + 1 - GROUP;
                    for (channel, &actual) in actual.iter().enumerate() {
                        let mut numerator = 0.0;
                        let mut denominator = 0.0;
                        for row_pos in start.saturating_sub(GROUP)..=position {
                            let token = row(row_pos);
                            let projection = pick(&token);
                            let lane = if row_pos < start {
                                channel
                            } else {
                                channel + 2
                            };
                            let weight = f64::from(projection.logits[lane]).exp();
                            numerator += f64::from(projection.values[lane]) * weight;
                            denominator += weight;
                        }
                        assert!((f64::from(actual) - numerator / denominator).abs() < 1e-5);
                    }
                }
            }
            assert_eq!(groups.position, position);
            groups.commit(next);
            assert_eq!(groups.partial.len(), (position + 1) % GROUP);
            assert_eq!(groups.previous.len(), if position < 3 { 0 } else { GROUP });
        }
        // Ending on a partial third group retains its three projections but
        // does not increase the count of completed groups.
        assert_eq!(groups.position / GROUP, 2);
        assert_eq!(groups.partial.len(), 3);
    }
}
