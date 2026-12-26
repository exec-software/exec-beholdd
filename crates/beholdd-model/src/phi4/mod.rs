//! Native, text-only Phi-4 and Phi-4 Reasoning Plus Q8_0 execution.
//!
//! These two 14B exports use the GGUF `phi3` tag. They have fused Q/K/V
//! and gate/up weights, full-head split-half RoPE, and no Q/K normalization.
//! The caller supplies the tokenizer, prompt formatting, stop policy and
//! admission budget. Each generation owns its sequence and drops it on error.

mod bind;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device, IncrementalAttentionConfig, RopeLayout};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

use crate::qwen35::weights::{self, ReadLimits};
use crate::{GenerateOutput, GenerationFinishReason};

/// Number of rows in each supported embedding and output table.
pub const VOCAB: usize = 100_352;
const LAYERS: usize = 40;
const HEADS: usize = 40;
const KV_HEADS: usize = 10;
const HEAD: usize = 128;
const WIDTH: usize = HEADS * HEAD;
const KV: usize = KV_HEADS * HEAD;
const FFN: usize = 17_920;
const EPS: f32 = 1e-5;
const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Profile {
    Base,
    ReasoningPlus,
}

impl Profile {
    fn context(self) -> usize {
        match self {
            Self::Base => 16_384,
            Self::ReasoningPlus => 32_768,
        }
    }

    fn theta(self) -> f64 {
        match self {
            Self::Base => 250_000.,
            Self::ReasoningPlus => 500_000.,
        }
    }

    fn capacity(self, prompt: usize, limit: usize) -> Result<usize> {
        ensure!(
            prompt > 0 && limit > 0,
            "Phi-4 needs a prompt and a positive generation limit"
        );
        // The last generated ID is returned without evaluating it.
        let n = prompt
            .checked_add(limit - 1)
            .context("Phi-4 length overflow")?;
        ensure!(
            n <= self.context(),
            "Phi-4 request exceeds checkpoint context"
        );
        Ok(n)
    }
}

/// Bound tensor locations for one validated, single-file Phi-4 checkpoint.
#[derive(Debug)]
pub struct Phi4Model {
    profile: Profile,
    embedding: GgufTensor,
    blocks: Vec<Block>,
    norm: GgufTensor,
    output: GgufTensor,
}

#[derive(Debug)]
struct Block {
    attn_norm: GgufTensor,
    qkv: GgufTensor,
    attn_output: GgufTensor,
    ffn_norm: GgufTensor,
    gate_up: GgufTensor,
    down: GgufTensor,
}

fn finite(values: &[f32]) -> Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite Phi-4 activation"
    );
    Ok(())
}

fn forecast(capacity: usize) -> u64 {
    // The profile caps capacity at 32,768. One f32 K and V per layer,
    // one temporary attention score row and prompt/generation IDs. Allow
    // both packed and expanded tile storage, final logits, matvec scratch,
    // and an upper bound on norm, residual, QKV and fused FFN vectors.
    let per_position = 2 * KV * LAYERS * 4 + 12;
    let vectors = (VOCAB + 2 * FFN + 8 * WIDTH + 2 * KV + HEAD) * 4;
    capacity as u64 * per_position as u64
        + (vectors + LIMITS.encoded_bytes + LIMITS.decoded_bytes) as u64
        + Cpu::MATVEC_SCRATCH_BYTES
}

struct Rotary {
    cos: [f32; HEAD / 2],
    sin: [f32; HEAD / 2],
}

impl Rotary {
    fn new(profile: Profile, position: usize) -> Self {
        let mut out = Self {
            cos: [0.; HEAD / 2],
            sin: [0.; HEAD / 2],
        };
        for i in 0..HEAD / 2 {
            let angle = position as f64 * profile.theta().powf(-2. * i as f64 / HEAD as f64);
            out.cos[i] = angle.cos() as f32;
            out.sin[i] = angle.sin() as f32;
        }
        out
    }

    fn apply(&self, vector: &mut [f32]) -> Result<()> {
        for head in vector.chunks_exact_mut(HEAD) {
            Cpu.rope(head, &self.cos, &self.sin, RopeLayout::SplitHalf, false)?;
        }
        finite(vector)
    }
}

struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
    capacity: usize,
}

impl Cache {
    fn new(capacity: usize) -> Result<Self> {
        let elements = capacity
            .checked_mul(KV)
            .context("Phi-4 cache length overflow")?;
        let allocate = || -> Result<Vec<f32>> {
            let mut v = Vec::new();
            v.try_reserve_exact(elements)
                .context("reserving Phi-4 KV storage")?;
            Ok(v)
        };
        Ok(Self {
            keys: allocate()?,
            values: allocate()?,
            capacity,
        })
    }

    fn attend(&mut self, qkv: &mut [f32], position: usize, rotary: &Rotary) -> Result<Vec<f32>> {
        ensure!(qkv.len() == WIDTH + 2 * KV, "invalid Phi-4 QKV projection");
        ensure!(
            position < self.capacity
                && self.keys.len() == position * KV
                && self.values.len() == self.keys.len(),
            "invalid Phi-4 cache position"
        );
        let (queries, kv) = qkv.split_at_mut(WIDTH);
        let (keys, values) = kv.split_at_mut(KV);
        rotary.apply(queries)?;
        rotary.apply(keys)?;
        finite(values)?;
        self.keys.extend_from_slice(keys);
        self.values.extend_from_slice(values);
        let mut attended = vec![0.; WIDTH];
        Cpu.incremental_causal_attention(
            &mut attended,
            queries,
            &self.keys,
            &self.values,
            IncrementalAttentionConfig {
                n_query_positions: 1,
                query_start: position,
                n_kv_positions: position + 1,
                n_heads: HEADS,
                n_kv_heads: KV_HEADS,
                head_dim: HEAD,
                scale: 1.0 / (HEAD as f32).sqrt(),
            },
        )?;
        finite(&attended)?;
        Ok(attended)
    }
}

fn activate(gate_up: &mut [f32]) -> Result<&[f32]> {
    ensure!(gate_up.len() == 2 * FFN, "invalid Phi-4 fused FFN width");
    let (gate, up) = gate_up.split_at_mut(FFN);
    Cpu.swiglu(gate, up, 0.)?;
    finite(gate)?;
    Ok(gate)
}

struct Run<'a> {
    source: &'a dyn WeightSource,
    control: &'a mut dyn FnMut() -> Result<()>,
}

impl Run<'_> {
    fn normalize(&mut self, weight: &GgufTensor, input: &[f32]) -> Result<Vec<f32>> {
        (self.control)()?;
        let norm = weights::f32_tensor(weight, self.source, LIMITS)?;
        let mut out = vec![0.; WIDTH];
        Cpu.rmsnorm(&mut out, input, Some(&norm), EPS)?;
        finite(&out)?;
        Ok(out)
    }

    fn linear(&mut self, weight: &GgufTensor, input: &[f32]) -> Result<Vec<f32>> {
        weights::matvec(weight, self.source, &Cpu, input, LIMITS, self.control)
    }

    fn block(
        &mut self,
        block: &Block,
        hidden: &mut [f32],
        cache: &mut Cache,
        position: usize,
        rotary: &Rotary,
    ) -> Result<()> {
        let x = self.normalize(&block.attn_norm, hidden)?;
        let mut qkv = self.linear(&block.qkv, &x)?;
        (self.control)()?;
        let context = cache.attend(&mut qkv, position, rotary)?;
        Cpu.add_in_place(hidden, &self.linear(&block.attn_output, &context)?)?;
        finite(hidden)?;
        let x = self.normalize(&block.ffn_norm, hidden)?;
        let mut gate_up = self.linear(&block.gate_up, &x)?;
        let product = activate(&mut gate_up)?;
        Cpu.add_in_place(hidden, &self.linear(&block.down, product)?)?;
        finite(hidden)
    }
}

fn greedy(logits: &[f32]) -> Result<u32> {
    ensure!(logits.len() == VOCAB, "invalid Phi-4 score row");
    finite(logits)?;
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

impl Phi4Model {
    /// Identity of the GGUF that issued every tensor in this model.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Maximum evaluated positions for this particular checkpoint.
    pub fn context_length(&self) -> usize {
        self.profile.context()
    }

    /// Conservative payload budget for one CPU sequence. Add checkpoint
    /// metadata, optional source caches and process headroom separately.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        Ok(forecast(self.profile.capacity(prompt_len, max_new_tokens)?))
    }

    /// Evaluate one new prompt, reuse its per-layer K/V for subsequent
    /// tokens and suppress matched stop tokens. The caller first admits
    /// [Self::generate_buffer_bytes]. Cancellation or a failed callback
    /// destroys all sequence state, including any partly updated cache.
    pub fn generate_greedy_controlled(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
        control: impl FnMut() -> Result<()>,
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.generate_with_scores(
            weights,
            prompt,
            max_new_tokens,
            stop_tokens,
            control,
            emit,
            |_| Ok(()),
        )
    }

    /// Diagnostic variant exposing the complete score row for each sampled
    /// token (including a matched stop). The row is borrowed for the callback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_scores(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
        mut scores: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        ensure!(
            weights.checkpoint_id() == self.checkpoint_id(),
            "Phi-4 weight source mismatch"
        );
        let capacity = self.profile.capacity(prompt.len(), max_new_tokens)?;
        ensure!(
            prompt
                .iter()
                .chain(stop_tokens)
                .all(|&id| (id as usize) < VOCAB),
            "Phi-4 token outside vocabulary"
        );
        control()?;
        ensure!(
            forecast(capacity) <= available_memory()?.effective_available_bytes(),
            "insufficient memory for Phi-4 sequence"
        );
        let mut caches = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            control()?;
            caches.push(Cache::new(capacity)?);
        }
        let mut run = Run {
            source: weights,
            control: &mut control,
        };
        let mut generated = Vec::with_capacity(max_new_tokens);
        for position in 0..capacity {
            (run.control)()?;
            let token = if position < prompt.len() {
                prompt[position]
            } else {
                generated[position - prompt.len()]
            };
            let mut hidden =
                weights::embedding_row(&self.embedding, token as usize, weights, &Cpu, LIMITS)?;
            let rotary = Rotary::new(self.profile, position);
            for (i, (block, cache)) in self.blocks.iter().zip(&mut caches).enumerate() {
                run.block(block, &mut hidden, cache, position, &rotary)
                    .with_context(|| format!("Phi-4 position {position} block {i}"))?;
            }
            if position + 1 < prompt.len() {
                continue;
            }
            let x = run.normalize(&self.norm, &hidden)?;
            let logits = run.linear(&self.output, &x)?;
            let token = greedy(&logits)?;
            (run.control)()?;
            scores(&logits)?;
            (run.control)()?;
            if stop_tokens.contains(&token) {
                return Ok(GenerateOutput {
                    generated,
                    stop_token: Some(token),
                    finish_reason: GenerationFinishReason::StopToken,
                });
            }
            emit(token)?;
            generated.push(token);
        }
        Ok(GenerateOutput {
            generated,
            stop_token: None,
            finish_reason: GenerationFinishReason::MaxNewTokens,
        })
    }
}

#[cfg(test)]
mod tests;
