//! Bounded CPU reference for the Laguna S 2.1 GGUF graph.
//!
//! The reference reads packed matrices one at a time and opens only selected
//! routed experts. It exists for numerical parity checks, never for serving.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device, IncrementalAttentionConfig, Weight};
use beholdd_core::ggml_block_geometry;
use beholdd_format::{gguf::Value, Gguf};
use beholdd_kernel::vecops;

use super::{
    ops, LagunaLayout, BLOCKS, DENSE_WIDTH, EXPERTS, EXPERT_WIDTH, HEAD_WIDTH, KV_HEADS,
    MODEL_WIDTH, VOCABULARY, WINDOW,
};

const DIM: usize = MODEL_WIDTH as usize;
const HEAD: usize = HEAD_WIDTH as usize;
const KV: usize = KV_HEADS as usize;
const MAX_POSITIONS: usize = 32;
static CPU: Cpu = Cpu;

/// Run a small, explicit prefix to produce the last token's FP32 logits.
///
/// `layers` selects how many original blocks to execute. A truncated run uses
/// the original checkpoint's final norm and vocabulary projection and is
/// useful only for comparison with an identically truncated reference.
/// Each invocation starts with a fresh in-memory cache.
pub fn logits(gguf: &Gguf, tokens: &[u32], layers: usize) -> Result<Vec<f32>> {
    ReferenceSequence::new(gguf, layers)?.append(tokens)
}

/// Evaluate the first dense Laguna block without running the vocabulary head.
/// The supplied device can replace block arithmetic for a backend parity check.
pub fn first_block_on(gguf: &Gguf, tokens: &[u32], device: &dyn Device) -> Result<Vec<Vec<f32>>> {
    let mut sequence = ReferenceSequence::new(gguf, 1)?;
    sequence.validate_append(tokens)?;
    let mut residuals = sequence.read_embeddings(tokens)?;
    let weights = Weights { gguf, device };
    let attention = Attention {
        query_heads: 48,
        rope: &sequence.rope_global,
        magnitude: sequence.global_magnitude,
        eps: sequence.eps,
    };
    weights.layer(0, &attention, &mut sequence.caches[0], &mut residuals, 0)?;
    Ok(residuals)
}

/// A diagnostic numeric-token sequence with incrementally reusable CPU KV state.
///
/// Invalid arguments leave the sequence available for retry. An execution
/// failure retires it because earlier layers may already have advanced.
pub struct ReferenceSequence<'a> {
    weights: Weights<'a>,
    rope_global: Vec<f64>,
    rope_sliding: Vec<f64>,
    eps: f32,
    global_magnitude: f32,
    caches: Vec<Cache>,
    capacity: usize,
    position: usize,
    retired: bool,
}

impl<'a> ReferenceSequence<'a> {
    /// Bind the original checkpoint and reset the selected leading layers' caches.
    pub fn new(gguf: &'a Gguf, layers: usize) -> Result<Self> {
        let layout = LagunaLayout::bind(gguf)?;
        ensure!((1..=BLOCKS).contains(&layers), "invalid Laguna layer count");
        let device = &CPU;
        for name in gguf.names() {
            let tensor = gguf.get(name).context("missing bound Laguna tensor")?;
            ensure!(
                device.supports(tensor.kind()),
                "unsupported Laguna CPU tensor {name}"
            );
        }
        let float = |field: &str| {
            gguf.kv(field)
                .and_then(Value::as_f64)
                .filter(|value| value.is_finite() && *value > 0.0)
                .with_context(|| format!("invalid Laguna {field}"))
        };
        let eps = float("attention.layer_norm_rms_epsilon")? as f32;
        let original = gguf
            .kv("rope.scaling.original_context_length")
            .and_then(Value::as_u64)
            .filter(|&value| value > 0)
            .context("invalid Laguna YaRN original context")?;
        ensure!(
            gguf.kv("rope.scaling.type").and_then(Value::as_str) == Some("yarn"),
            "the Laguna CPU reference expects YaRN on global layers"
        );
        let rope_global = vecops::rope_freqs(
            float("rope.freq_base")?,
            64,
            original.try_into()?,
            float("rope.scaling.factor")?,
            float("rope.scaling.yarn_beta_fast")?,
            float("rope.scaling.yarn_beta_slow")?,
        );
        let rope_sliding = vecops::rope_freqs(float("rope.freq_base_swa")?, HEAD, 0, 1.0, 0.0, 0.0);
        let global_magnitude = float("rope.scaling.yarn_attn_factor")? as f32;
        let capacity = layout.context.min(MAX_POSITIONS as u64) as usize;
        let caches = (0..layers)
            .map(|layer| {
                Cache::new(if layer % 4 == 0 {
                    capacity
                } else {
                    WINDOW as usize
                })
            })
            .collect();
        Ok(Self {
            weights: Weights { gguf, device },
            rope_global,
            rope_sliding,
            eps,
            global_magnitude,
            caches,
            capacity,
            position: 0,
            retired: false,
        })
    }

    fn validate_append(&self, tokens: &[u32]) -> Result<()> {
        ensure!(
            !self.retired,
            "Laguna reference sequence was retired after an execution failure"
        );
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.capacity - self.position,
            "Laguna reference supports 1–{} total positions",
            self.capacity
        );
        ensure!(
            tokens.iter().all(|&id| u64::from(id) < VOCABULARY),
            "Laguna reference token is outside the vocabulary"
        );
        Ok(())
    }

    fn read_embeddings(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        tokens
            .iter()
            .map(|&id| {
                self.weights
                    .vector("token_embd.weight", Some(id as usize), DIM)
            })
            .collect()
    }

    /// Append numeric token IDs and return the last token's FP32 logits.
    /// Earlier tokens are read only from their per-layer caches.
    pub fn append(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.validate_append(tokens)?;
        self.retired = true;
        let mut residuals = self.read_embeddings(tokens)?;
        for (layer, cache) in self.caches.iter_mut().enumerate() {
            let sliding = layer % 4 != 0;
            let attention = Attention {
                query_heads: if sliding { 72 } else { 48 },
                rope: if sliding {
                    &self.rope_sliding
                } else {
                    &self.rope_global
                },
                magnitude: if sliding { 1.0 } else { self.global_magnitude },
                eps: self.eps,
            };
            self.weights
                .layer(layer, &attention, cache, &mut residuals, self.position)?;
        }
        let residual = residuals.last().expect("nonempty sequence checked");
        let gain = self.weights.vector("output_norm.weight", None, DIM)?;
        let mut normed = vec![0.0; DIM];
        self.weights
            .device
            .rmsnorm(&mut normed, residual, Some(&gain), self.eps)?;
        let logits = self
            .weights
            .project("output.weight", None, &normed, VOCABULARY as usize)?;
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "non-finite Laguna output logits"
        );
        self.position += tokens.len();
        self.retired = false;
        Ok(logits)
    }
}

struct Attention<'a> {
    query_heads: usize,
    rope: &'a [f64],
    magnitude: f32,
    eps: f32,
}

struct Weights<'a> {
    gguf: &'a Gguf,
    device: &'a dyn Device,
}

impl Weights<'_> {
    fn packed<T>(
        &self,
        name: &str,
        index: Option<usize>,
        columns: usize,
        rows: usize,
        operation: impl FnOnce(&Weight<'_>) -> Result<T>,
    ) -> Result<T> {
        let tensor = self
            .gguf
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let (block_elements, block_bytes) =
            ggml_block_geometry(tensor.kind().0).context("unsupported block storage geometry")?;
        ensure!(
            columns % block_elements == 0,
            "unaligned Laguna tensor {name}"
        );
        let count = rows * (columns / block_elements) * block_bytes;
        let start = index
            .unwrap_or(0)
            .checked_mul(count)
            .context("tensor offset overflow")?;
        let end = start.checked_add(count).context("tensor range overflow")?;
        let mut bytes = vec![0; count];
        self.gguf
            .read_tensor_slice_into(tensor, start as u64..end as u64, &mut bytes)?;
        operation(&Weight {
            bytes: &bytes,
            kind: tensor.kind(),
            rows,
            cols: columns,
        })
        .with_context(|| format!("projecting Laguna tensor {name}"))
    }

    fn vector(&self, name: &str, row: Option<usize>, width: usize) -> Result<Vec<f32>> {
        let mut result = vec![0.0; width];
        self.packed(name, row, width, 1, |weight| {
            self.device.dequantize(&mut result, weight)?;
            Ok(())
        })?;
        Ok(result)
    }

    fn project(
        &self,
        name: &str,
        index: Option<usize>,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        let mut output = vec![0.0; rows];
        self.packed(name, index, input.len(), rows, |weight| {
            self.device.matvec(&mut output, input, weight)?;
            Ok(())
        })?;
        Ok(output)
    }

    // A prompt chunk shares each packed projection across its token rows. The
    // same matvec still runs for each row, keeping decode and prefill numerics
    // identical. The temporary activation matrices disappear at the layer boundary.
    fn project_chunk(
        &self,
        name: &str,
        index: Option<usize>,
        inputs: &[Vec<f32>],
        rows: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut outputs = vec![vec![0.0; rows]; inputs.len()];
        self.packed(name, index, inputs[0].len(), rows, |weight| {
            for (output, input) in outputs.iter_mut().zip(inputs) {
                self.device.matvec(output, input, weight)?;
            }
            Ok(())
        })?;
        Ok(outputs)
    }

    fn add_projection_chunk(
        &self,
        name: &str,
        index: Option<usize>,
        inputs: &[Vec<f32>],
        outputs: &mut [Vec<f32>],
        gain: f32,
    ) -> Result<()> {
        self.packed(name, index, inputs[0].len(), DIM, |weight| {
            for (output, input) in outputs.iter_mut().zip(inputs) {
                self.device.matvec_add(output, input, weight, gain)?;
            }
            Ok(())
        })
    }

    fn layer(
        &self,
        layer: usize,
        attention: &Attention<'_>,
        cache: &mut Cache,
        residuals: &mut [Vec<f32>],
        from: usize,
    ) -> Result<()> {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let input_gain = self.vector(&name("attn_norm.weight"), None, DIM)?;
        let query_gain = self.vector(&name("attn_q_norm.weight"), None, HEAD)?;
        let key_gain = self.vector(&name("attn_k_norm.weight"), None, HEAD)?;
        let ffn_gain = self.vector(&name("ffn_norm.weight"), None, DIM)?;
        let query_width = attention.query_heads * HEAD;
        let mut normed = vec![vec![0.0; DIM]; residuals.len()];
        for (output, residual) in normed.iter_mut().zip(residuals.iter()) {
            self.device
                .rmsnorm(output, residual, Some(&input_gain), attention.eps)?;
        }
        let mut queries = self.project_chunk(&name("attn_q.weight"), None, &normed, query_width)?;
        {
            let mut keys = self.project_chunk(&name("attn_k.weight"), None, &normed, KV * HEAD)?;
            let values = self.project_chunk(&name("attn_v.weight"), None, &normed, KV * HEAD)?;
            let gates = self.project_chunk(
                &name("attn_gate.weight"),
                None,
                &normed,
                attention.query_heads,
            )?;
            let mut output = vec![0.0; query_width];
            for (local, query) in queries.iter_mut().enumerate() {
                let position = from + local;
                normalize_and_rotate(query, &query_gain, attention, position);
                normalize_and_rotate(&mut keys[local], &key_gain, attention, position);
                cache.push(&keys[local], &values[local]);
                let stored = cache.positions();
                self.device.incremental_causal_attention(
                    &mut output,
                    query,
                    &cache.keys,
                    &cache.values,
                    IncrementalAttentionConfig {
                        n_query_positions: 1,
                        query_start: stored - 1,
                        n_kv_positions: stored,
                        n_heads: attention.query_heads,
                        n_kv_heads: KV,
                        head_dim: HEAD,
                        scale: (HEAD as f32).sqrt().recip(),
                    },
                )?;
                ops::gate_attention(&mut output, &gates[local], HEAD)?;
                std::mem::swap(query, &mut output);
            }
        }
        self.add_projection_chunk(&name("attn_output.weight"), None, &queries, residuals, 1.0)?;
        drop(queries);
        for (output, residual) in normed.iter_mut().zip(residuals.iter()) {
            self.device
                .rmsnorm(output, residual, Some(&ffn_gain), attention.eps)?;
        }

        if layer == 0 {
            self.feed_forward(
                layer,
                "",
                None,
                &normed,
                DENSE_WIDTH as usize,
                residuals,
                1.0,
            )?;
        } else {
            let bias = self.vector(&name("exp_probs_b.bias"), None, EXPERTS)?;
            let scores =
                self.project_chunk(&name("ffn_gate_inp.weight"), None, &normed, EXPERTS)?;
            self.feed_forward(
                layer,
                "shexp",
                None,
                &normed,
                EXPERT_WIDTH as usize,
                residuals,
                1.0,
            )?;
            for ((input, residual), scores) in normed.iter().zip(residuals.iter_mut()).zip(&scores)
            {
                let selected =
                    ops::route_experts(scores.as_slice().try_into()?, bias.as_slice().try_into()?)?;
                for (expert, weight) in selected {
                    self.feed_forward(
                        layer,
                        "exps",
                        Some(expert),
                        std::slice::from_ref(input),
                        EXPERT_WIDTH as usize,
                        std::slice::from_mut(residual),
                        weight,
                    )?;
                }
            }
        }
        ensure!(
            residuals.iter().flatten().all(|value| value.is_finite()),
            "non-finite Laguna residual in block {layer}"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn feed_forward(
        &self,
        layer: usize,
        bank: &str,
        expert: Option<usize>,
        inputs: &[Vec<f32>],
        width: usize,
        residuals: &mut [Vec<f32>],
        gain: f32,
    ) -> Result<()> {
        let name = |projection: &str| {
            if bank.is_empty() {
                format!("blk.{layer}.ffn_{projection}.weight")
            } else {
                format!("blk.{layer}.ffn_{projection}_{bank}.weight")
            }
        };
        let mut gate = self.project_chunk(&name("gate"), expert, inputs, width)?;
        let up = self.project_chunk(&name("up"), expert, inputs, width)?;
        for (gate, up) in gate.iter_mut().zip(&up) {
            self.device.swiglu(gate, up, 0.0)?;
        }
        self.add_projection_chunk(&name("down"), expert, &gate, residuals, gain)
    }
}

fn normalize_and_rotate(
    values: &mut [f32],
    gain: &[f32],
    attention: &Attention<'_>,
    position: usize,
) {
    let mut cos = vec![0.0; attention.rope.len()];
    let mut sin = cos.clone();
    vecops::rope_at(attention.rope, position, &mut cos, &mut sin);
    let mut normalized = [0.0; HEAD];
    for head in values.chunks_exact_mut(HEAD) {
        vecops::rmsnorm(&mut normalized, head, Some(gain), attention.eps);
        let rotated = &mut normalized[..cos.len() * 2];
        vecops::rope_apply_split_half(rotated, &cos, &sin, false);
        for value in rotated {
            *value *= attention.magnitude;
        }
        head.copy_from_slice(&normalized);
    }
}

// A ring can keep keys in physical order for one query over all occupied slots:
// both K and V use the same permutation, and absolute position is baked into K.
// No chronological gather or unbounded sliding history is needed.
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
    next: usize,
    window: usize,
}

impl Cache {
    fn new(window: usize) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            next: 0,
            window,
        }
    }

    fn positions(&self) -> usize {
        self.keys.len() / (KV * HEAD)
    }

    fn push(&mut self, keys: &[f32], values: &[f32]) {
        if self.positions() < self.window {
            self.keys.extend_from_slice(keys);
            self.values.extend_from_slice(values);
        } else {
            let start = self.next * KV * HEAD;
            self.keys[start..start + KV * HEAD].copy_from_slice(keys);
            self.values[start..start + KV * HEAD].copy_from_slice(values);
        }
        self.next = (self.next + 1) % self.window;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_cache_wrap_preserves_key_value_pairs() {
        let mut cache = Cache::new(3);
        for i in 0..5 {
            cache.push(&[i as f32; KV * HEAD], &[i as f32 + 10.0; KV * HEAD]);
        }
        assert_eq!(cache.positions(), 3);
        assert_eq!(
            cache
                .keys
                .chunks_exact(KV * HEAD)
                .map(|r| r[0])
                .collect::<Vec<_>>(),
            [3.0, 4.0, 2.0]
        );
        assert_eq!(
            cache
                .values
                .chunks_exact(KV * HEAD)
                .map(|r| r[0])
                .collect::<Vec<_>>(),
            [13.0, 14.0, 12.0]
        );
    }

    #[test]
    fn partial_rotary_leaves_the_rest_of_the_head_normalized_only() {
        let mut head = [0.0; HEAD];
        head[0] = 1.0;
        head[64] = 1.0;
        let gain = [1.0; HEAD];
        let attention = Attention {
            query_heads: 1,
            rope: &[1.0; 32],
            magnitude: 1.0,
            eps: 1e-6,
        };
        normalize_and_rotate(&mut head, &gain, &attention, 1);
        let rms = (2.0 / HEAD as f32 + attention.eps).sqrt().recip();
        assert!((head[0] - 1.0f32.cos() * rms).abs() < 1e-5);
        assert!((head[32] - 1.0f32.sin() * rms).abs() < 1e-5);
        assert!((head[64] - rms).abs() < 1e-5);
    }
}
