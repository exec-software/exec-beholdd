//! Token-ID Phi-4 Mini Instruct Q8_0 decoder. This tied-embedding,
//! partial-LongRoPE profile is independent of the two 14B Phi-4 graphs.

mod bind;
mod rotary;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

use crate::nemotron::{AttentionCache, Run};
use crate::qwen35::weights::{self, ReadLimits};
use crate::{GenerateOutput, GenerationFinishReason};

use rotary::{Frequencies, Rotation};

/// Number of rows in Mini's tied input and output table.
pub const VOCAB: usize = 200_064;
const ORIGINAL: usize = 4096;
/// Largest prefix after switching to long factors.
pub const CONTEXT: usize = 131_072;
const LAYERS: usize = 32;
const HEAD: usize = 128;
const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const WIDTH: usize = HEADS * HEAD;
const KV: usize = KV_HEADS * HEAD;
const FFN: usize = 8192;
const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};

// The common 128-wide GQA cache accepts already-rotated Q/K. Run supplies
// tiled CPU projections and the same 1e-5 RMS epsilon for these models.
type Cache = AttentionCache<HEADS, KV_HEADS>;

/// Checked header descriptors. Each call owns its own cache and position state.
#[derive(Debug)]
pub struct MiniModel {
    embedding: GgufTensor,
    norm: GgufTensor,
    short: GgufTensor,
    long: GgufTensor,
    blocks: Vec<Block>,
}

#[derive(Debug)]
struct Block {
    attn_norm: GgufTensor,
    qkv: GgufTensor,
    out: GgufTensor,
    ffn_norm: GgufTensor,
    gate_up: GgufTensor,
    down: GgufTensor,
}

fn finite(x: &[f32]) -> Result<()> {
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "nonfinite Phi-4 Mini activation"
    );
    Ok(())
}

fn positions(prompt: usize, limit: usize) -> Result<usize> {
    ensure!(
        prompt != 0 && limit != 0,
        "Phi-4 Mini needs a prompt and output limit"
    );
    prompt
        .checked_add(limit - 1)
        .filter(|&n| n <= CONTEXT)
        .context("Phi-4 Mini request exceeds context")
}

#[derive(Debug, PartialEq, Eq)]
struct Pass {
    long: bool,
    first_score: usize,
    end: usize,
}

// A whole prefix has one frequency table. A long prompt starts in long mode.
// On crossing the boundary, discard every layer's short cache and replay the
// prefix without scoring or emitting it again. Hidden states also depend on
// earlier attention, so transforming just the retained keys would be wrong.
fn passes(prompt: usize, capacity: usize) -> impl Iterator<Item = Pass> {
    [
        Pass {
            long: false,
            first_score: prompt - 1,
            end: capacity.min(ORIGINAL),
        },
        Pass {
            long: true,
            first_score: (prompt - 1).max(ORIGINAL),
            end: capacity,
        },
    ]
    .into_iter()
    .filter(|p| p.first_score < p.end)
}

fn forecast(capacity: usize) -> u64 {
    // At most one pass is live. Budget both f32 caches, one attention score
    // row, two token ID arrays, all 200064 logits, projection scratch, packed
    // and expanded tiles, plus 2 MiB for intermediate vectors and descriptors.
    let per_position = 2 * LAYERS * KV * 4 + 12;
    (capacity as u64 * per_position as u64)
        + (LIMITS.encoded_bytes + LIMITS.decoded_bytes + VOCAB * 4 + (2 << 20)) as u64
        + Cpu::MATVEC_SCRATCH_BYTES
}

fn attend(cache: &mut Cache, qkv: &mut [f32], pos: usize, rotation: &Rotation) -> Result<Vec<f32>> {
    ensure!(qkv.len() == WIDTH + KV * 2, "invalid Phi-4 Mini QKV width");
    let (q, kv) = qkv.split_at_mut(WIDTH);
    let (k, v) = kv.split_at_mut(KV);
    rotation.apply(q)?;
    rotation.apply(k)?;
    finite(v)?;
    cache.append(pos, q, k, v)
}

impl Block {
    fn step(
        &self,
        run: &mut Run<'_>,
        cache: &mut Cache,
        pos: usize,
        rotation: &Rotation,
        hidden: &mut [f32],
    ) -> Result<()> {
        let x = run.normalized(&self.attn_norm, hidden)?;
        let mut qkv = run.linear(&self.qkv, &x)?;
        (run.control)()?;
        let context = attend(cache, &mut qkv, pos, rotation)?;
        Cpu.add_in_place(hidden, &run.linear(&self.out, &context)?)?;
        finite(hidden)?;

        let x = run.normalized(&self.ffn_norm, hidden)?;
        let mut fused = run.linear(&self.gate_up, &x)?;
        let (gate, up) = fused.split_at_mut(FFN);
        Cpu.swiglu(gate, up, 0.)?;
        Cpu.add_in_place(hidden, &run.linear(&self.down, gate)?)?;
        finite(hidden)
    }
}

fn winner(row: &[f32]) -> Result<u32> {
    ensure!(row.len() == VOCAB, "invalid Phi-4 Mini score width");
    finite(row)?;
    let best = (1..VOCAB).fold(0, |best, i| if row[i] > row[best] { i } else { best });
    Ok(best as u32)
}

impl MiniModel {
    /// Identity required of the caller's weight source.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Maximum number of evaluated positions, subject to memory admission.
    pub fn context_length(&self) -> usize {
        CONTEXT
    }

    /// Additional CPU payload for a sequence, excluding the weight source,
    /// checkpoint metadata, caller-owned diagnostic copies and process overhead.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        Ok(forecast(positions(prompt_len, max_new_tokens)?))
    }

    /// Greedy numeric decoding. Each selected row is presented once, including
    /// the row selecting a suppressed stop. An error drops the entire sequence.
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
        let capacity = positions(prompt.len(), max_new_tokens)?;
        ensure!(
            weights.checkpoint_id() == self.checkpoint_id(),
            "Phi-4 Mini source mismatch"
        );
        ensure!(
            prompt
                .iter()
                .chain(stop_tokens)
                .all(|&id| (id as usize) < VOCAB),
            "Phi-4 Mini ID outside vocabulary"
        );
        control()?;
        ensure!(
            forecast(capacity) <= available_memory()?.effective_available_bytes(),
            "insufficient memory for Phi-4 Mini sequence"
        );
        let mut run = Run {
            source: weights,
            limits: LIMITS,
            control: &mut control,
        };
        let mut generated = Vec::with_capacity(max_new_tokens);
        for pass in passes(prompt.len(), capacity) {
            let factors = run.vector(if pass.long { &self.long } else { &self.short })?;
            let frequencies = Frequencies::new(&factors, pass.long)?;
            let mut caches = Vec::with_capacity(LAYERS);
            for _ in 0..LAYERS {
                (run.control)()?;
                caches.push(Cache::new(pass.end)?);
            }
            for pos in 0..pass.end {
                (run.control)()?;
                let id = if pos < prompt.len() {
                    prompt[pos]
                } else {
                    generated[pos - prompt.len()]
                };
                let mut hidden =
                    weights::embedding_row(&self.embedding, id as usize, weights, &Cpu, LIMITS)?;
                let rotation = frequencies.at(pos);
                for (i, (block, cache)) in self.blocks.iter().zip(&mut caches).enumerate() {
                    block
                        .step(&mut run, cache, pos, &rotation, &mut hidden)
                        .with_context(|| format!("Phi-4 Mini position {pos} block {i}"))?;
                }
                if pos < pass.first_score {
                    continue;
                }
                let x = run.normalized(&self.norm, &hidden)?;
                let logits = run.linear(&self.embedding, &x)?;
                let id = winner(&logits)?;
                (run.control)()?;
                scores(&logits)?;
                (run.control)()?;
                if stop_tokens.contains(&id) {
                    return Ok(GenerateOutput {
                        generated,
                        stop_token: Some(id),
                        finish_reason: GenerationFinishReason::StopToken,
                    });
                }
                emit(id)?;
                generated.push(id);
            }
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
