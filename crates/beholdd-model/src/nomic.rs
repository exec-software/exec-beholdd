//! Nomic Embed Text v1.5, the 12-layer bidirectional F16 GGUF encoder.
//!
//! The checkpoint supplies the WordPiece vocabulary, split-half rotary Q/K
//! projections, post-residual LayerNorms and a bias-free SwiGLU network.
//! See the [model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
//! for task prefixes and Matryoshka pooling.

mod wordpiece;

use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{Device, RopeLayout, Weight};
use beholdd_format::{gguf::Value, Gguf};
use beholdd_memory::{WeightAccess, WeightSource};

use wordpiece::WordPiece;

/// Maximum input positions, including CLS and SEP, for this GGUF profile.
pub const CONTEXT: usize = 2048;
/// Full-width output before optional truncation.
pub const WIDTH: usize = 768;
const VOCAB: usize = 30522;
const HEAD: usize = 64;
const FFN: usize = 3072;
const LAYERS: usize = 12;
const EPSILON: f32 = 1e-12;

type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

/// Metadata-only binding. Weight residency is owned by the runtime.
pub struct NomicBert {
    checkpoint: Arc<Gguf>,
    tokenizer: WordPiece,
    payload: u64,
}

impl NomicBert {
    /// Reject unknown geometry, alternate tensor layouts and incompatible tokenizers
    /// before resident payload allocation.
    pub fn bind(checkpoint: Arc<Gguf>) -> Result<Self> {
        let cp = &checkpoint;
        ensure!(
            cp.arch() == Some("nomic-bert")
                && cp.metadata().get("general.name").and_then(Value::as_str)
                    == Some("nomic-embed-text-v1.5"),
            "expected a nomic-embed-text-v1.5 GGUF"
        );
        for (key, expected) in [
            ("embedding_length", WIDTH),
            ("feed_forward_length", FFN),
            ("block_count", LAYERS),
            ("attention.head_count", WIDTH / HEAD),
            ("context_length", CONTEXT),
            ("pooling_type", 1),
        ] {
            ensure!(
                cp.kv(key).and_then(Value::as_u64) == Some(expected as u64),
                "unsupported nomic-bert {key}"
            );
        }
        ensure!(
            cp.kv("attention.causal") == Some(&Value::Bool(false))
                && cp.kv("rope.freq_base").and_then(Value::as_f64) == Some(1000.0)
                && cp
                    .kv("attention.layer_norm_epsilon")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32)
                    == Some(EPSILON),
            "unsupported nomic-bert attention or normalization"
        );
        ensure!(
            cp.len() == 4 + LAYERS * 9,
            "unexpected nomic-bert tensor count"
        );
        let mut payload = 0u64;
        let mut check = |key: &str, kind: u32, dims: &[usize]| -> Result<()> {
            let tensor = cp.get(key).with_context(|| format!("missing {key}"))?;
            ensure!(
                tensor.kind().0 == kind
                    && tensor
                        .dims()
                        .iter()
                        .copied()
                        .eq(dims.iter().map(|&d| d as u64)),
                "unsupported type or shape for {key}"
            );
            payload = payload
                .checked_add(tensor.nbytes())
                .context("weight size overflow")?;
            Ok(())
        };
        check("token_embd.weight", 1, &[WIDTH, VOCAB])?;
        check("token_types.weight", 0, &[WIDTH, 2])?;
        for suffix in ["weight", "bias"] {
            check(&format!("token_embd_norm.{suffix}"), 0, &[WIDTH])?;
        }
        for layer in 0..LAYERS {
            for (name, width, rows) in [
                ("attn_qkv", WIDTH, 3 * WIDTH),
                ("attn_output", WIDTH, WIDTH),
                ("ffn_gate", WIDTH, FFN),
                ("ffn_up", WIDTH, FFN),
                ("ffn_down", FFN, WIDTH),
            ] {
                check(&format!("blk.{layer}.{name}.weight"), 1, &[width, rows])?;
            }
            for norm in ["attn_output_norm", "layer_output_norm"] {
                for suffix in ["weight", "bias"] {
                    check(&format!("blk.{layer}.{norm}.{suffix}"), 0, &[WIDTH])?;
                }
            }
        }
        let tokenizer = WordPiece::load(cp)?;
        Ok(Self {
            checkpoint,
            tokenizer,
            payload,
        })
    }

    /// Exact packed tensor bytes that a resident source must hold.
    pub fn weight_bytes(&self) -> u64 {
        self.payload
    }

    /// Upper bound for the activation buffers and bounded encoder metadata.
    /// The largest live projection is gate + up + hidden + projected output.
    /// Attention holds one scores row at a time, never a square attention matrix.
    pub fn workspace_bytes(&self, positions: usize) -> Result<u64> {
        ensure!(
            (2..=CONTEXT).contains(&positions),
            "invalid encoder context"
        );
        Ok((positions * (2 * FFN + 2 * WIDTH) * size_of::<f32>()) as u64 + (32 << 20))
    }

    /// Produce a single sequence with BERT delimiters. An oversize sequence
    /// returns None instead of silently truncating a document.
    pub fn tokenize(&self, text: &str) -> Option<Vec<usize>> {
        let ids = self.tokenizer.encode(text);
        (ids.len() <= CONTEXT).then_some(ids)
    }

    /// Encode one unpadded sequence. The caller supplies the desired output width.
    pub fn embed(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        tokens: &[usize],
        dimensions: usize,
        control: &mut Control<'_>,
    ) -> Result<Vec<f32>> {
        ensure!(
            source.checkpoint_id() == self.checkpoint.checkpoint_id(),
            "Nomic weights are from a different checkpoint"
        );
        ensure!(
            (2..=CONTEXT).contains(&tokens.len())
                && tokens.first() == Some(&101)
                && tokens.last() == Some(&102)
                && tokens.iter().all(|&id| id < VOCAB),
            "invalid Nomic token sequence"
        );
        ensure!(
            (1..=WIDTH).contains(&dimensions),
            "invalid embedding dimensions"
        );
        control()?;
        let run = Encoder {
            cp: &self.checkpoint,
            source,
            device,
        };
        let mut hidden = vec![0.0; tokens.len() * WIDTH];
        let type_zero = run.vector("token_types.weight", 0)?;
        for (&token, state) in tokens.iter().zip(hidden.chunks_exact_mut(WIDTH)) {
            run.read_row("token_embd.weight", token, state)?;
            device.add_in_place(state, &type_zero)?;
        }
        run.normalize(&mut hidden, "token_embd_norm")?;
        for layer in 0..LAYERS {
            control()?;
            let key = |name: &str| format!("blk.{layer}.{name}.weight");
            let mut qkv = run.project(&key("attn_qkv"), &hidden, control)?;
            let attention = attend(device, &mut qkv, control)?;
            drop(qkv);
            let projected = run.project(&key("attn_output"), &attention, control)?;
            device.add_in_place(&mut hidden, &projected)?;
            drop(projected);
            drop(attention);
            run.normalize(&mut hidden, &format!("blk.{layer}.attn_output_norm"))?;
            let up = run.project(&key("ffn_up"), &hidden, control)?;
            let mut gate = run.project(&key("ffn_gate"), &hidden, control)?;
            device.swiglu(&mut gate, &up, 0.0)?;
            drop(up);
            let down = run.project(&key("ffn_down"), &gate, control)?;
            device.add_in_place(&mut hidden, &down)?;
            run.normalize(&mut hidden, &format!("blk.{layer}.layer_output_norm"))?;
        }
        control()?;
        pool(&hidden, dimensions)
    }
}

struct Encoder<'a> {
    cp: &'a Gguf,
    source: &'a dyn WeightSource,
    device: &'a dyn Device,
}

impl Encoder<'_> {
    fn read_row(&self, key: &str, row: usize, out: &mut [f32]) -> Result<()> {
        let tensor = self.cp.get(key).context("missing bound tensor")?;
        let width = tensor.dims()[0] as usize;
        let rows = tensor.dims().get(1).copied().unwrap_or(1) as usize;
        ensure!(row < rows && width == out.len(), "invalid {key} row");
        let stride = tensor.nbytes() / rows as u64;
        let start = row as u64 * stride;
        let range = tensor.locator().range(start..start + stride)?;
        let bytes = self.source.load_range(&range, WeightAccess::Demand)?;
        ensure!(
            bytes.bytes().len() as u64 == stride,
            "invalid {key} row size"
        );
        self.device.dequantize(
            out,
            &Weight {
                bytes: bytes.bytes(),
                kind: tensor.kind(),
                rows: 1,
                cols: width,
            },
        )?;
        Ok(())
    }

    fn vector(&self, key: &str, row: usize) -> Result<Vec<f32>> {
        let mut result = vec![0.0; WIDTH];
        self.read_row(key, row, &mut result)?;
        Ok(result)
    }

    fn normalize(&self, data: &mut [f32], prefix: &str) -> Result<()> {
        let scale = self.vector(&format!("{prefix}.weight"), 0)?;
        let bias = self.vector(&format!("{prefix}.bias"), 0)?;
        for row in data.chunks_exact_mut(WIDTH) {
            layer_norm(row, &scale, &bias);
        }
        Ok(())
    }

    // Decode each F16 weight row once for the entire sequence. Retain only a
    // single row of F32 scratch and keep reduction order independent of batch size.
    fn project(&self, key: &str, input: &[f32], control: &mut Control<'_>) -> Result<Vec<f32>> {
        let tensor = self.cp.get(key).context("missing bound projection")?;
        let cols = tensor.dims()[0] as usize;
        let rows = tensor.dims()[1] as usize;
        ensure!(input.len() % cols == 0, "invalid {key} input width");
        let positions = input.len() / cols;
        let mut output = vec![0.0; positions * rows];
        let bytes = self
            .source
            .load_range(&tensor.locator().whole_range(), WeightAccess::Cyclic)?;
        ensure!(
            bytes.bytes().len() as u64 == tensor.nbytes(),
            "invalid {key} byte count"
        );
        let mut decoded = vec![0.0; cols];
        for (row, packed) in bytes.bytes().chunks_exact(2 * cols).enumerate() {
            if row % 16 == 0 {
                control()?;
            }
            self.device.dequantize(
                &mut decoded,
                &Weight {
                    bytes: packed,
                    kind: tensor.kind(),
                    rows: 1,
                    cols,
                },
            )?;
            for (position, x) in input.chunks_exact(cols).enumerate() {
                output[position * rows + row] = dot(x, &decoded);
            }
        }
        Ok(output)
    }
}

fn dot(x: &[f32], w: &[f32]) -> f32 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}

fn layer_norm(row: &mut [f32], scale: &[f32], bias: &[f32]) {
    let mean = row.iter().sum::<f32>() / row.len() as f32;
    let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / row.len() as f32;
    let inverse = (variance + EPSILON).sqrt().recip();
    for ((value, weight), offset) in row.iter_mut().zip(scale).zip(bias) {
        *value = (*value - mean) * inverse * weight + offset;
    }
}

fn attend(device: &dyn Device, qkv: &mut [f32], control: &mut Control<'_>) -> Result<Vec<f32>> {
    const STRIDE: usize = 3 * WIDTH;
    let positions = qkv.len() / STRIDE;
    for (position, block) in qkv.chunks_exact_mut(STRIDE).enumerate() {
        let mut cos = [0.0; HEAD / 2];
        let mut sin = [0.0; HEAD / 2];
        for j in 0..HEAD / 2 {
            let angle = position as f32 * 1000.0f32.powf(-2.0 * j as f32 / HEAD as f32);
            (sin[j], cos[j]) = angle.sin_cos();
        }
        for head in block[..2 * WIDTH].chunks_exact_mut(HEAD) {
            device.rope(head, &cos, &sin, RopeLayout::SplitHalf, false)?;
        }
    }
    let mut result = vec![0.0; positions * WIDTH];
    let mut scores = vec![0.0; positions];
    for (query, output) in qkv.chunks_exact(STRIDE).zip(result.chunks_exact_mut(WIDTH)) {
        control()?;
        for offset in (0..WIDTH).step_by(HEAD) {
            let q = &query[offset..offset + HEAD];
            for (score, other) in scores.iter_mut().zip(qkv.chunks_exact(STRIDE)) {
                let k = &other[WIDTH + offset..WIDTH + offset + HEAD];
                *score = dot(q, k) / (HEAD as f32).sqrt();
            }
            device.softmax(&mut scores)?;
            let out = &mut output[offset..offset + HEAD];
            for (score, other) in scores.iter().zip(qkv.chunks_exact(STRIDE)) {
                let v = &other[2 * WIDTH + offset..2 * WIDTH + offset + HEAD];
                for (x, weight) in out.iter_mut().zip(v) {
                    *x += score * weight;
                }
            }
        }
    }
    Ok(result)
}

fn pool(hidden: &[f32], dimensions: usize) -> Result<Vec<f32>> {
    let mut vector = vec![0.0; WIDTH];
    for row in hidden.chunks_exact(WIDTH) {
        for (value, x) in vector.iter_mut().zip(row) {
            *value += x;
        }
    }
    let n = (hidden.len() / WIDTH) as f32;
    for value in &mut vector {
        *value /= n;
    }
    if dimensions < WIDTH {
        // LayerNorm's uniform scale cancels in the final L2 normalization.
        // Center the complete embedding before taking a Matryoshka prefix.
        let mean = vector.iter().sum::<f32>() / WIDTH as f32;
        vector.truncate(dimensions);
        for value in &mut vector {
            *value -= mean;
        }
    }
    let norm = dot(&vector, &vector).sqrt();
    ensure!(
        norm.is_finite() && norm > 0.0,
        "non-finite or empty Nomic embedding"
    );
    for value in &mut vector {
        *value /= norm;
    }
    Ok(vector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use beholdd_backend::cpu::Cpu;

    #[test]
    fn layer_norm_uses_population_variance_and_applies_bias_last() {
        let mut row = [1.0, 3.0];
        layer_norm(&mut row, &[2.0, 4.0], &[0.25, -0.5]);
        assert_eq!(row, [-1.75, 3.5]);
        let mut constant = [2.0, 2.0];
        layer_norm(&mut constant, &[2.0, 4.0], &[0.25, -0.5]);
        assert_eq!(constant, [0.25, -0.5]);
    }

    #[test]
    fn first_position_attends_to_future_values_and_heads_stay_disjoint() {
        let mut qkv = vec![0.0; 2 * 3 * WIDTH];
        qkv[5 * WIDTH] = 8.0;
        qkv[2 * WIDTH + HEAD] = -4.0;
        let result = attend(&Cpu::new(), &mut qkv, &mut || Ok(())).unwrap();
        assert_eq!(result[0], 4.0);
        assert_eq!(result[WIDTH], 4.0);
        assert_eq!(result[HEAD], -2.0);
        assert_eq!(result[WIDTH + HEAD], -2.0);
    }

    #[test]
    fn mean_pooling_centers_before_truncation_and_refuses_invalid_vectors() {
        let mut rows = vec![1.0; WIDTH * 2];
        rows[0] = 5.0;
        rows[1] = -1.0;
        let full = pool(&rows, WIDTH).unwrap();
        assert!((dot(&full, &full) - 1.0).abs() < 1e-5);
        let small = pool(&rows, 2).unwrap();
        assert!(small[0] > 0.89 && small[1] < -0.44);
        assert!(pool(&[0.0; WIDTH], WIDTH).is_err());
        assert!(pool(&[f32::NAN; WIDTH], 64).is_err());
    }
}
