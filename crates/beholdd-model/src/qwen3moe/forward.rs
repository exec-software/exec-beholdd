//! Correctness-first execution of one Qwen3-MoE block.
//!
//! This is the M1 path: a [`WeightSource`] supplies exact encoded tensor slices and every
//! arithmetic operation goes through [`Device`]. The resident source used by the gate
//! has no cache or scheduler; M2 can provide those policies behind the same source seam.

use anyhow::{anyhow, bail, Context, Result};
use beholdd_backend::{AttentionConfig, Device, RopeLayout, Weight};
use beholdd_core::ggml_block_geometry;
use beholdd_format::GgmlType;
use beholdd_memory::{ResidentWeight, WeightSource};

use super::{Bound, Qwen3Moe};

/// Observable results from one transformer block.
///
/// Routing decisions are included because matching only the final hidden state can hide
/// a router convention error. All position-major fields are flattened: `experts` and
/// `expert_weights` have `n_positions * top_k` entries, and `hidden` has
/// `n_positions * dim` entries.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockOutput {
    /// Number of input positions.
    pub n_positions: usize,
    /// Hidden width.
    pub dim: usize,
    /// Routed experts evaluated per position.
    pub top_k: usize,
    /// Input token IDs, one per position.
    pub tokens: Vec<u32>,
    /// Selected expert indices, position-major.
    pub experts: Vec<usize>,
    /// Renormalised selected-expert probabilities, position-major.
    pub expert_weights: Vec<f32>,
    /// Block output hidden states, position-major.
    pub hidden: Vec<f32>,
}

struct ResidentTensor {
    storage: ResidentWeight,
    kind: GgmlType,
    rows: usize,
    cols: usize,
}

impl ResidentTensor {
    fn weight(&self) -> Weight<'_> {
        Weight {
            bytes: self.storage.bytes(),
            kind: self.kind,
            rows: self.rows,
            cols: self.cols,
        }
    }
}

impl Qwen3Moe {
    /// Check every checkpoint tensor against a device before executing any arithmetic.
    ///
    /// `Qwen3Moe::load` binds checkpoint shapes without choosing a backend. This is the
    /// second half of binding: an unsupported stored format is refused up front rather
    /// than halfway through a block after several gigabytes have been read.
    pub fn validate_device(&self, device: &dyn Device) -> Result<()> {
        let check = |bound: &Bound| -> Result<()> {
            if !device.supports(bound.tensor.kind()) {
                bail!(
                    "{} cannot bind {} weight {}x{}",
                    device.name(),
                    bound.tensor.kind().name(),
                    bound.rows,
                    bound.cols
                );
            }
            let expected = encoded_matrix_bytes(bound.tensor.kind(), bound.rows, bound.cols)?;
            if expected != bound.tensor.nbytes() {
                bail!(
                    "{}x{} {} weight needs exactly {expected} encoded bytes, tensor has {}",
                    bound.rows,
                    bound.cols,
                    bound.tensor.kind().name(),
                    bound.tensor.nbytes()
                );
            }
            Ok(())
        };
        let check_support = |bound: &Bound| -> Result<()> {
            if !device.supports(bound.tensor.kind()) {
                bail!(
                    "{} cannot bind {} weight {}x{}",
                    device.name(),
                    bound.tensor.kind().name(),
                    bound.rows,
                    bound.cols
                );
            }
            Ok(())
        };

        check(&self.embed)?;
        check(&self.out_norm)?;
        check(&self.output)?;
        for layer in &self.layers {
            for bound in [
                &layer.attn_norm,
                &layer.wq,
                &layer.wk,
                &layer.wv,
                &layer.q_norm,
                &layer.k_norm,
                &layer.wo,
                &layer.ffn_norm,
                &layer.router,
            ] {
                check(bound)?;
            }
            for bound in [&layer.gate_exps, &layer.up_exps, &layer.down_exps] {
                check_support(bound)?;
                let per_expert = encoded_matrix_bytes(bound.tensor.kind(), bound.rows, bound.cols)?;
                let expected = per_expert
                    .checked_mul(
                        u64::try_from(self.cfg.n_experts)
                            .context("expert count does not fit u64")?,
                    )
                    .context("aggregate expert encoded byte count overflows")?;
                if expected != bound.tensor.nbytes() {
                    bail!(
                        "aggregate {}x{}x{} {} expert weight needs exactly {expected} encoded bytes, tensor has {}",
                        bound.rows,
                        bound.cols,
                        self.cfg.n_experts,
                        bound.tensor.kind().name(),
                        bound.tensor.nbytes()
                    );
                }
            }
        }
        Ok(())
    }

    /// Run one complete block using weights supplied independently of model semantics.
    ///
    /// This is the correctness reference for Gate M1.1, not the eventual streaming
    /// scheduler. The input activations are real embedding rows from the weight source;
    /// positions use causal grouped-query attention, and Qwen's split-half/NEOX RoPE is
    /// selected explicitly. Positions are numbered from zero; KV-cache decode and a
    /// non-zero starting position arrive with the full-model path in Gate M1.2.
    pub fn forward_block(
        &self,
        device: &dyn Device,
        weights: &dyn WeightSource,
        layer_index: usize,
        tokens: &[u32],
    ) -> Result<BlockOutput> {
        if weights.checkpoint_id() != self.checkpoint_id {
            bail!(
                "qwen3moe model was bound to checkpoint {:?}, but weight source is checkpoint {:?}",
                self.checkpoint_id,
                weights.checkpoint_id()
            );
        }
        self.validate_device(device)?;
        let layer = self.layers.get(layer_index).with_context(|| {
            format!(
                "layer {layer_index} is outside {} layers",
                self.layers.len()
            )
        })?;
        if tokens.is_empty() {
            bail!("a block forward requires at least one token");
        }
        if tokens.len() > self.cfg.context {
            bail!(
                "{} positions exceed checkpoint context {}",
                tokens.len(),
                self.cfg.context
            );
        }
        if self.cfg.head_dim == 0 || !self.cfg.head_dim.is_multiple_of(2) {
            bail!("Qwen RoPE requires a positive even head dimension");
        }

        let n_positions = tokens.len();
        let dim = self.cfg.dim;
        let q_width = checked_product(self.cfg.n_heads, self.cfg.head_dim, "query width")?;
        let kv_width = checked_product(self.cfg.n_kv_heads, self.cfg.head_dim, "kv width")?;
        let hidden_len = checked_product(n_positions, dim, "block hidden state")?;
        let q_len = checked_product(n_positions, q_width, "projected queries")?;
        let kv_len = checked_product(n_positions, kv_width, "projected keys/values")?;

        let attn_norm = self.decode_bound(device, weights, &layer.attn_norm, "attention norm")?;
        let q_norm = self.decode_bound(device, weights, &layer.q_norm, "query norm")?;
        let k_norm = self.decode_bound(device, weights, &layer.k_norm, "key norm")?;
        let ffn_norm = self.decode_bound(device, weights, &layer.ffn_norm, "FFN norm")?;
        let wq = self.load_bound(weights, &layer.wq, "query projection")?;
        let wk = self.load_bound(weights, &layer.wk, "key projection")?;
        let wv = self.load_bound(weights, &layer.wv, "value projection")?;
        let wo = self.load_bound(weights, &layer.wo, "attention output projection")?;
        let router = self.load_bound(weights, &layer.router, "expert router")?;

        // Deterministic real activations: exactly the embedding rows named by `tokens`.
        let mut hidden = zeroed_f32(hidden_len, "block hidden state")?;
        for (position, &token) in tokens.iter().enumerate() {
            let token = usize::try_from(token).context("token ID does not fit usize")?;
            if token >= self.cfg.vocab {
                bail!("token {token} is outside vocabulary {}", self.cfg.vocab);
            }
            let embedding = self.load_row(weights, &self.embed, token, "token embedding")?;
            let out = &mut hidden[position * dim..(position + 1) * dim];
            device
                .dequantize(out, &embedding.weight())
                .with_context(|| format!("decoding embedding row for token {token}"))?;
        }

        let mut normalised = zeroed_f32(hidden_len, "normalised attention input")?;
        for position in 0..n_positions {
            let range = position * dim..(position + 1) * dim;
            device.rmsnorm(
                &mut normalised[range.clone()],
                &hidden[range],
                Some(&attn_norm),
                self.cfg.eps,
            )?;
        }

        let mut q = zeroed_f32(q_len, "queries")?;
        let mut k = zeroed_f32(kv_len, "keys")?;
        let mut v = zeroed_f32(kv_len, "values")?;
        for position in 0..n_positions {
            let input = &normalised[position * dim..(position + 1) * dim];
            device
                .matvec(
                    &mut q[position * q_width..(position + 1) * q_width],
                    input,
                    &wq.weight(),
                )
                .context("projecting queries")?;
            device
                .matvec(
                    &mut k[position * kv_width..(position + 1) * kv_width],
                    input,
                    &wk.weight(),
                )
                .context("projecting keys")?;
            device
                .matvec(
                    &mut v[position * kv_width..(position + 1) * kv_width],
                    input,
                    &wv.weight(),
                )
                .context("projecting values")?;
        }

        // QK-norm is per head and happens before RoPE.
        let mut q_normalised = zeroed_f32(q_len, "normalised queries")?;
        let mut k_normalised = zeroed_f32(kv_len, "normalised keys")?;
        for position in 0..n_positions {
            for head in 0..self.cfg.n_heads {
                let start = (position * self.cfg.n_heads + head) * self.cfg.head_dim;
                let range = start..start + self.cfg.head_dim;
                device.rmsnorm(
                    &mut q_normalised[range.clone()],
                    &q[range],
                    Some(&q_norm),
                    self.cfg.eps,
                )?;
            }
            for head in 0..self.cfg.n_kv_heads {
                let start = (position * self.cfg.n_kv_heads + head) * self.cfg.head_dim;
                let range = start..start + self.cfg.head_dim;
                device.rmsnorm(
                    &mut k_normalised[range.clone()],
                    &k[range],
                    Some(&k_norm),
                    self.cfg.eps,
                )?;
            }
        }
        q = q_normalised;
        k = k_normalised;

        let frequencies = rope_frequencies(self.cfg.rope_base, self.cfg.head_dim)?;
        let mut cos = zeroed_f32(self.cfg.head_dim / 2, "RoPE cosine table")?;
        let mut sin = zeroed_f32(self.cfg.head_dim / 2, "RoPE sine table")?;
        for position in 0..n_positions {
            rope_at(&frequencies, position, &mut cos, &mut sin)?;
            for head in 0..self.cfg.n_heads {
                let start = (position * self.cfg.n_heads + head) * self.cfg.head_dim;
                device.rope(
                    &mut q[start..start + self.cfg.head_dim],
                    &cos,
                    &sin,
                    RopeLayout::SplitHalf,
                    false,
                )?;
            }
            for head in 0..self.cfg.n_kv_heads {
                let start = (position * self.cfg.n_kv_heads + head) * self.cfg.head_dim;
                device.rope(
                    &mut k[start..start + self.cfg.head_dim],
                    &cos,
                    &sin,
                    RopeLayout::SplitHalf,
                    false,
                )?;
            }
        }

        let mut attended = zeroed_f32(q_len, "attention output")?;
        device
            .causal_attention(
                &mut attended,
                &q,
                &k,
                &v,
                AttentionConfig {
                    n_positions,
                    n_heads: self.cfg.n_heads,
                    n_kv_heads: self.cfg.n_kv_heads,
                    head_dim: self.cfg.head_dim,
                    scale: (self.cfg.head_dim as f32).sqrt().recip(),
                },
            )
            .context("causal grouped-query attention")?;

        let mut projected = zeroed_f32(dim, "attention projection scratch")?;
        for position in 0..n_positions {
            device
                .matvec(
                    &mut projected,
                    &attended[position * q_width..(position + 1) * q_width],
                    &wo.weight(),
                )
                .context("projecting attention output")?;
            let row = &mut hidden[position * dim..(position + 1) * dim];
            device
                .add_in_place(row, &projected)
                .context("adding attention residual")?;
        }

        let mut ffn_input = zeroed_f32(hidden_len, "normalised FFN input")?;
        for position in 0..n_positions {
            let range = position * dim..(position + 1) * dim;
            device.rmsnorm(
                &mut ffn_input[range.clone()],
                &hidden[range],
                Some(&ffn_norm),
                self.cfg.eps,
            )?;
        }

        // Router convention: softmax over all experts, stable top-k, then renormalise
        // only the selected probabilities.
        let route_len = checked_product(n_positions, self.cfg.n_experts, "router output")?;
        let selected_len = checked_product(
            n_positions,
            self.cfg.n_experts_used,
            "selected expert routes",
        )?;
        let mut probabilities = zeroed_f32(route_len, "router probabilities")?;
        let mut experts = reserved_vec(selected_len, "selected expert indices")?;
        let mut expert_weights = reserved_vec(selected_len, "selected expert weights")?;
        for position in 0..n_positions {
            let probs = &mut probabilities
                [position * self.cfg.n_experts..(position + 1) * self.cfg.n_experts];
            device
                .matvec(
                    probs,
                    &ffn_input[position * dim..(position + 1) * dim],
                    &router.weight(),
                )
                .context("computing expert-router logits")?;
            device
                .softmax(probs)
                .context("normalising expert-router logits")?;
            let (selected, weights) = stable_top_k(probs, self.cfg.n_experts_used)?;
            experts.extend(selected);
            expert_weights.extend(weights);
        }

        let mut moe = zeroed_f32(hidden_len, "MoE output")?;
        let mut gate = zeroed_f32(self.cfg.expert_ff, "expert gate scratch")?;
        let mut up = zeroed_f32(self.cfg.expert_ff, "expert up scratch")?;
        for position in 0..n_positions {
            let input = &ffn_input[position * dim..(position + 1) * dim];
            let output = &mut moe[position * dim..(position + 1) * dim];
            for route in 0..self.cfg.n_experts_used {
                let route_index = position * self.cfg.n_experts_used + route;
                let expert = experts[route_index];

                let gate_weight =
                    self.load_expert(weights, &layer.gate_exps, expert, "expert gate")?;
                device
                    .matvec(&mut gate, input, &gate_weight.weight())
                    .with_context(|| format!("running expert {expert} gate"))?;
                let up_weight = self.load_expert(weights, &layer.up_exps, expert, "expert up")?;
                device
                    .matvec(&mut up, input, &up_weight.weight())
                    .with_context(|| format!("running expert {expert} up projection"))?;
                device.swiglu(&mut gate, &up, 0.0)?;

                let down_weight =
                    self.load_expert(weights, &layer.down_exps, expert, "expert down")?;
                device
                    .matvec_add(
                        output,
                        &gate,
                        &down_weight.weight(),
                        expert_weights[route_index],
                    )
                    .with_context(|| format!("running expert {expert} down projection"))?;
            }
        }

        device
            .add_in_place(&mut hidden, &moe)
            .context("adding MoE residual")?;

        Ok(BlockOutput {
            n_positions,
            dim,
            top_k: self.cfg.n_experts_used,
            tokens: {
                let mut output_tokens = reserved_vec(tokens.len(), "output token IDs")?;
                output_tokens.extend_from_slice(tokens);
                output_tokens
            },
            experts,
            expert_weights,
            hidden,
        })
    }

    fn load_bound(
        &self,
        source: &dyn WeightSource,
        bound: &Bound,
        label: &str,
    ) -> Result<ResidentTensor> {
        let nbytes = encoded_matrix_bytes(bound.tensor.kind(), bound.rows, bound.cols)?;
        let storage = source
            .load_range(&bound.tensor, 0..nbytes)
            .with_context(|| format!("loading {label}"))?;
        Ok(ResidentTensor {
            storage,
            kind: bound.tensor.kind(),
            rows: bound.rows,
            cols: bound.cols,
        })
    }

    fn decode_bound(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        bound: &Bound,
        label: &str,
    ) -> Result<Vec<f32>> {
        let resident = self.load_bound(source, bound, label)?;
        let mut decoded = zeroed_f32(
            checked_product(bound.rows, bound.cols, label)?,
            &format!("decoded {label}"),
        )?;
        device
            .dequantize(&mut decoded, &resident.weight())
            .with_context(|| format!("decoding {label}"))?;
        Ok(decoded)
    }

    fn load_row(
        &self,
        source: &dyn WeightSource,
        bound: &Bound,
        row: usize,
        label: &str,
    ) -> Result<ResidentTensor> {
        if row >= bound.rows {
            bail!("{label} row {row} is outside {} rows", bound.rows);
        }
        let row_bytes = encoded_matrix_bytes(bound.tensor.kind(), 1, bound.cols)?;
        let start = row_bytes
            .checked_mul(row as u64)
            .with_context(|| format!("{label} row offset overflows"))?;
        let end = start
            .checked_add(row_bytes)
            .with_context(|| format!("{label} row end overflows"))?;
        let storage = source
            .load_range(&bound.tensor, start..end)
            .with_context(|| format!("loading {label} row {row}"))?;
        Ok(ResidentTensor {
            storage,
            kind: bound.tensor.kind(),
            rows: 1,
            cols: bound.cols,
        })
    }

    fn load_expert(
        &self,
        source: &dyn WeightSource,
        bound: &Bound,
        expert: usize,
        label: &str,
    ) -> Result<ResidentTensor> {
        if expert >= self.cfg.n_experts {
            bail!(
                "{label} index {expert} is outside {} experts",
                self.cfg.n_experts
            );
        }
        let stride = encoded_matrix_bytes(bound.tensor.kind(), bound.rows, bound.cols)?;
        let start = stride
            .checked_mul(expert as u64)
            .with_context(|| format!("{label} {expert} offset overflows"))?;
        let end = start
            .checked_add(stride)
            .with_context(|| format!("{label} {expert} end overflows"))?;
        let storage = source
            .load_range(&bound.tensor, start..end)
            .with_context(|| format!("loading {label} {expert}"))?;
        Ok(ResidentTensor {
            storage,
            kind: bound.tensor.kind(),
            rows: bound.rows,
            cols: bound.cols,
        })
    }
}

fn checked_product(a: usize, b: usize, label: &str) -> Result<usize> {
    a.checked_mul(b)
        .with_context(|| format!("{label} element count overflows: {a} * {b}"))
}

fn encoded_matrix_bytes(kind: GgmlType, rows: usize, cols: usize) -> Result<u64> {
    let (block_elements, block_bytes) = ggml_block_geometry(kind.0)
        .with_context(|| format!("cannot size unsupported {} weights", kind.name()))?;
    if !cols.is_multiple_of(block_elements) {
        bail!(
            "{rows}x{cols} {} weight has {cols} elements per row, not a whole number of {block_elements}-element blocks",
            kind.name()
        );
    }
    let bytes = rows
        .checked_mul(cols / block_elements)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .with_context(|| format!("{} encoded byte count overflows", kind.name()))?;
    u64::try_from(bytes).context("encoded byte count does not fit u64")
}

fn zeroed_f32(len: usize, label: &str) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| anyhow!("cannot allocate {len} f32 values for {label}: {error}"))?;
    values.resize(len, 0.0);
    Ok(values)
}

fn reserved_vec<T>(capacity: usize, label: &str) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|error| anyhow!("cannot reserve {capacity} entries for {label}: {error}"))?;
    Ok(values)
}

fn rope_frequencies(theta: f64, dim: usize) -> Result<Vec<f64>> {
    let half = dim / 2;
    let mut frequencies = reserved_vec(half, "RoPE frequencies")?;
    for index in 0..half {
        frequencies.push(1.0 / theta.powf((2 * index) as f64 / dim as f64));
    }
    Ok(frequencies)
}

fn rope_at(frequencies: &[f64], position: usize, cos: &mut [f32], sin: &mut [f32]) -> Result<()> {
    if cos.len() != frequencies.len() || sin.len() != frequencies.len() {
        bail!(
            "RoPE table shape mismatch: {} frequencies, {} cosine values, {} sine values",
            frequencies.len(),
            cos.len(),
            sin.len()
        );
    }
    for (index, &frequency) in frequencies.iter().enumerate() {
        let angle = position as f64 * frequency;
        cos[index] = angle.cos() as f32;
        sin[index] = angle.sin() as f32;
    }
    Ok(())
}

fn stable_top_k(probabilities: &[f32], k: usize) -> Result<(Vec<usize>, Vec<f32>)> {
    if k == 0 || k > probabilities.len() {
        bail!(
            "top-k must be between 1 and {}, got {k}",
            probabilities.len()
        );
    }
    if probabilities
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        bail!("router probabilities must be finite and non-negative");
    }

    let mut indices = reserved_vec(probabilities.len(), "router sort indices")?;
    indices.extend(0..probabilities.len());
    indices.sort_by(|left, right| {
        probabilities[*right]
            .total_cmp(&probabilities[*left])
            .then_with(|| left.cmp(right))
    });
    indices.truncate(k);
    let sum: f64 = indices
        .iter()
        .map(|&index| probabilities[index] as f64)
        .sum();
    if !sum.is_finite() || sum <= 0.0 {
        bail!("selected router probabilities do not have a positive finite sum");
    }
    let mut weights = reserved_vec(indices.len(), "renormalised router weights")?;
    weights.extend(
        indices
            .iter()
            .map(|&index| (probabilities[index] as f64 / sum) as f32),
    );
    Ok((indices, weights))
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use beholdd_backend::cpu::Cpu;
    use beholdd_format::Gguf;
    use beholdd_memory::ResidentSource;

    use super::*;

    #[test]
    fn stable_top_k_breaks_ties_by_expert_index_and_renormalises() {
        let (indices, weights) = stable_top_k(&[0.1, 0.4, 0.4, 0.1], 2).unwrap();
        assert_eq!(indices, vec![1, 2]);
        assert_eq!(weights, vec![0.5, 0.5]);
    }

    #[test]
    fn encoded_q8_rows_exclude_tensor_padding() {
        assert_eq!(encoded_matrix_bytes(GgmlType(8), 1, 2048).unwrap(), 2176);
        assert!(encoded_matrix_bytes(GgmlType(8), 1, 31).is_err());
        assert!(
            encoded_matrix_bytes(GgmlType(8), 32, 1).is_err(),
            "blocks may not straddle GGML rows"
        );
    }

    #[test]
    fn synthetic_block_forward_is_nontrivial_and_bit_deterministic() {
        let dir = tempdir("forward");
        let path = dir.join("tiny-qwen3moe.gguf");
        write_tiny_checkpoint(&path, true);
        let checkpoint = Gguf::open(&path).unwrap();
        let model = Qwen3Moe::load(&checkpoint).unwrap();
        let source = ResidentSource::new(&checkpoint);
        let device = Cpu::new();

        let first = model.forward_block(&device, &source, 0, &[0, 1]).unwrap();
        let second = model.forward_block(&device, &source, 0, &[0, 1]).unwrap();

        assert_eq!(first.experts, vec![0, 1]);
        assert_eq!(first.expert_weights, vec![1.0, 1.0]);
        assert!(
            first
                .hidden
                .iter()
                .zip([1.0f32, -0.5, 0.25, 2.0, -0.75, 1.5, 0.5, -1.0])
                .any(|(actual, embedding)| (actual - embedding).abs() > 0.1),
            "attention and MoE branches must change the residual"
        );
        assert_eq!(
            first
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            second
                .hidden
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "the complete block must be bit-deterministic"
        );

        // Fixed regression values from this deliberately tiny, hand-authored model.
        // The real-checkpoint f64 oracle remains the independent numerical proof; this
        // fixture ensures ordinary workspace tests exercise every assembly stage.
        let expected = [
            1.566_429_5,
            -0.698_426_66,
            0.364_983_08,
            3.507_802_2,
            -0.960_466_3,
            2.371_297,
            0.779_807_2,
            -1.195_086_2,
        ];
        for (index, (actual, expected)) in first.hidden.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "hidden[{index}] {actual} != {expected}"
            );
        }
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_weight_source_from_another_checkpoint_is_refused() {
        let dir = tempdir("source-identity");
        let first_path = dir.join("first.gguf");
        let second_path = dir.join("second.gguf");
        write_tiny_checkpoint(&first_path, true);
        write_tiny_checkpoint(&second_path, true);

        let first = Gguf::open(&first_path).unwrap();
        let second = Gguf::open(&second_path).unwrap();
        let model = Qwen3Moe::load(&first).unwrap();
        let wrong_source = ResidentSource::new(&second);
        let error = model
            .forward_block(&Cpu::new(), &wrong_source, 0, &[0])
            .unwrap_err()
            .to_string();

        assert!(error.contains("was bound to checkpoint"), "got: {error}");
        assert!(
            error.contains("weight source is checkpoint"),
            "got: {error}"
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn omitted_output_weight_ties_to_token_embeddings() {
        let dir = tempdir("tied-output");
        let path = dir.join("tiny-qwen3moe.gguf");
        write_tiny_checkpoint(&path, false);
        let checkpoint = Gguf::open(&path).unwrap();
        let model = Qwen3Moe::load(&checkpoint).unwrap();

        assert_eq!(model.output.tensor.offset(), model.embed.tensor.offset());
        assert_eq!(model.output.tensor.nbytes(), model.embed.tensor.nbytes());
        std::fs::remove_dir_all(dir).ok();
    }

    fn tempdir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("beholdd-qwen3moe-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn identity(scale: f32) -> Vec<f32> {
        let mut matrix = vec![0.0f32; 16];
        for diagonal in 0..4 {
            matrix[diagonal * 4 + diagonal] = scale;
        }
        matrix
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn write_tiny_checkpoint(path: &Path, include_output: bool) {
        let mut tensors: Vec<(&str, Vec<u64>, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![4, 2],
                f32_bytes(&[1.0, -0.5, 0.25, 2.0, -0.75, 1.5, 0.5, -1.0]),
            ),
            ("output_norm.weight", vec![4], f32_bytes(&[1.0; 4])),
            ("blk.0.attn_norm.weight", vec![4], f32_bytes(&[1.0; 4])),
            ("blk.0.attn_q.weight", vec![4, 4], f32_bytes(&identity(1.0))),
            ("blk.0.attn_k.weight", vec![4, 4], f32_bytes(&identity(1.0))),
            ("blk.0.attn_v.weight", vec![4, 4], f32_bytes(&identity(0.5))),
            ("blk.0.attn_q_norm.weight", vec![4], f32_bytes(&[1.0; 4])),
            ("blk.0.attn_k_norm.weight", vec![4], f32_bytes(&[1.0; 4])),
            (
                "blk.0.attn_output.weight",
                vec![4, 4],
                f32_bytes(&identity(1.0)),
            ),
            ("blk.0.ffn_norm.weight", vec![4], f32_bytes(&[1.0; 4])),
            (
                "blk.0.ffn_gate_inp.weight",
                vec![4, 2],
                f32_bytes(&[1.0, 0.5, -0.25, 0.1, -1.0, -0.5, 0.25, -0.1]),
            ),
        ];
        if include_output {
            tensors.push(("output.weight", vec![4, 2], f32_bytes(&[0.0; 8])));
        }

        let mut expert_gate = identity(1.0);
        expert_gate.extend(identity(-1.0));
        let mut expert_up = identity(1.0);
        expert_up.extend(identity(0.75));
        let mut expert_down = identity(0.25);
        expert_down.extend(identity(-0.5));
        tensors.extend([
            (
                "blk.0.ffn_gate_exps.weight",
                vec![4, 4, 2],
                f32_bytes(&expert_gate),
            ),
            (
                "blk.0.ffn_up_exps.weight",
                vec![4, 4, 2],
                f32_bytes(&expert_up),
            ),
            (
                "blk.0.ffn_down_exps.weight",
                vec![4, 4, 2],
                f32_bytes(&expert_down),
            ),
        ]);

        let metadata = [
            ("qwen3moe.block_count", 1u32),
            ("qwen3moe.embedding_length", 4),
            ("qwen3moe.attention.head_count", 1),
            ("qwen3moe.attention.head_count_kv", 1),
            ("qwen3moe.attention.key_length", 4),
            ("qwen3moe.attention.value_length", 4),
            ("qwen3moe.expert_count", 2),
            ("qwen3moe.expert_used_count", 1),
            ("qwen3moe.expert_feed_forward_length", 4),
            ("qwen3moe.expert_shared_feed_forward_length", 0),
            ("qwen3moe.feed_forward_length", 4),
            ("qwen3moe.context_length", 16),
        ];
        let mut header = Vec::new();
        header.extend(b"GGUF");
        header.extend(3u32.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend(15u64.to_le_bytes());
        push_kv_string(&mut header, "general.architecture", "qwen3moe");
        for (key, value) in metadata {
            push_string(&mut header, key);
            header.extend(4u32.to_le_bytes()); // u32
            header.extend(value.to_le_bytes());
        }
        push_string(&mut header, "qwen3moe.attention.layer_norm_rms_epsilon");
        header.extend(6u32.to_le_bytes()); // f32
        header.extend(1e-6f32.to_le_bytes());
        push_string(&mut header, "qwen3moe.rope.freq_base");
        header.extend(6u32.to_le_bytes()); // f32
        header.extend(10_000.0f32.to_le_bytes());

        let mut payload = Vec::new();
        let mut offsets = Vec::with_capacity(tensors.len());
        for (_, _, bytes) in &tensors {
            offsets.push(payload.len() as u64);
            payload.extend(bytes);
            while !payload.len().is_multiple_of(32) {
                payload.push(0);
            }
        }
        for ((name, dims, _), offset) in tensors.iter().zip(offsets) {
            push_string(&mut header, name);
            header.extend((dims.len() as u32).to_le_bytes());
            for dim in dims {
                header.extend(dim.to_le_bytes());
            }
            header.extend(0u32.to_le_bytes()); // F32
            header.extend(offset.to_le_bytes());
        }
        while !header.len().is_multiple_of(32) {
            header.push(0);
        }
        header.extend(payload);
        File::create(path).unwrap().write_all(&header).unwrap();
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn push_kv_string(bytes: &mut Vec<u8>, key: &str, value: &str) {
        push_string(bytes, key);
        bytes.extend(8u32.to_le_bytes());
        push_string(bytes, value);
    }
}
