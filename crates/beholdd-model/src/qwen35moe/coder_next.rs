//! Token-ID Qwen3-Coder-Next CPU graph. Its converter preserves
//! adjacent value heads and packs beta and alpha by key group. The layout
//! differs from the separate Qwen3.6 graph even where dimensions match.
mod bind;

use super::{finite, full, Experts, Run, State, DELTA, EPS, LIMITS, WIDTH};
use crate::qwen35::{
    attention::{AttentionShape, AttentionState},
    config::FullAttention,
    delta::{DeltaInput, DeltaState, DeltaWeights},
    weights,
};
use crate::{GenerateOutput, GenerationFinishReason};
use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

/// Number of logits in a Coder-Next vocabulary row.
pub const VOCAB: usize = 151_936;
/// File context limit. Memory must be admitted separately.
pub const CONTEXT: usize = 262_144;
const LAYERS: usize = 48;
const TOP: usize = 10;
const EXPERTS: usize = 512;

/// Bound descriptors for one exact split Q6_K or Q8_0 model. No shared
/// recurrent state, server capabilities or implicit tokenizer are attached.
#[derive(Debug)]
pub struct CoderNextModel {
    embedding: GgufTensor,
    output_norm: GgufTensor,
    output: GgufTensor,
    blocks: Vec<NextBlock>,
}

#[derive(Debug)]
struct NextBlock {
    pre: GgufTensor,
    post: GgufTensor,
    attention: NextAttention,
    ffn: Experts,
}

#[derive(Debug)]
enum NextAttention {
    Full(FullAttention),
    Delta(NextDelta),
}

#[derive(Debug)]
struct NextDelta {
    qkv: GgufTensor,
    gate: GgufTensor,
    ba: GgufTensor,
    conv: GgufTensor,
    a: GgufTensor,
    dt_bias: GgufTensor,
    norm: GgufTensor,
    output: GgufTensor,
}

fn attention(capacity: usize) -> AttentionShape {
    AttentionShape {
        rope_base: 5_000_000.,
        ..full(capacity)
    }
}

fn split_ba(ba: &[f32]) -> Result<([f32; 32], [f32; 32])> {
    ensure!(
        ba.len() == 64,
        "expected sixteen Coder-Next beta/alpha groups"
    );
    finite(ba)?;
    let mut beta = [0.; 32];
    let mut alpha = [0.; 32];
    for (group, values) in ba.chunks_exact(4).enumerate() {
        let i = 2 * group;
        beta[i..i + 2].copy_from_slice(&values[..2]);
        alpha[i..i + 2].copy_from_slice(&values[2..]);
    }
    Ok((beta, alpha))
}

impl NextBlock {
    fn step(
        &self,
        run: &mut Run<'_>,
        state: &mut State,
        x: &mut [f32],
        position: usize,
    ) -> Result<()> {
        let normalized = run.normalize(&self.pre, x)?;
        let projection = match (&self.attention, state) {
            (NextAttention::Full(w), State::Full(cache)) => {
                run.full_attention(w, cache, &normalized, [position; 3])?
            }
            (NextAttention::Delta(w), State::Delta(cache)) => {
                let (beta, alpha) = split_ba(&run.linear(&w.ba, &normalized)?)?;
                let result = cache.step_interleaved(
                    DeltaInput {
                        qkv: &run.linear(&w.qkv, &normalized)?,
                        z: &run.linear(&w.gate, &normalized)?,
                        alpha: &alpha,
                        beta: &beta,
                    },
                    DeltaWeights {
                        conv: &run.vector(&w.conv)?,
                        a: &run.vector(&w.a)?,
                        dt: &run.vector(&w.dt_bias)?,
                        norm: &run.vector(&w.norm)?,
                    },
                )?;
                run.linear(&w.output, &result)?
            }
            _ => anyhow::bail!("Coder-Next block does not match sequence state"),
        };
        Cpu.add_in_place(x, &projection)?;
        let normalized = run.normalize(&self.post, x)?;
        let (delta, _) = run.moe_sized::<EXPERTS, TOP>(
            &self.ffn,
            &normalized,
            super::expert::Reduction::ExpertId,
        )?;
        Cpu.add_in_place(x, &delta)?;
        finite(x)
    }
}

fn capacity(prompt: usize, output: usize) -> Result<usize> {
    ensure!(
        prompt > 0 && output > 0,
        "Coder-Next needs input and output positions"
    );
    prompt
        .checked_add(output - 1)
        .filter(|&n| n <= CONTEXT)
        .context("Coder-Next positions exceed context")
}

fn forecast(n: usize) -> Result<u64> {
    let state = 36 * DELTA.state_bytes()? as u64 + 12 * attention(n).cache_bytes()? as u64;
    // One transactional recurrent update is live at a time. Expert reads
    // hold a single selected plane, at most 1,114,112 bytes in Q8_0.
    let fixed = DELTA.step_scratch_bytes()?
        + LIMITS.encoded_bytes
        + LIMITS.decoded_bytes
        + 4 * VOCAB
        + (2 << 20);
    Ok(state + fixed as u64 + Cpu::MATVEC_SCRATCH_BYTES + 12 * n as u64)
}

impl CoderNextModel {
    /// Required weight-source identity.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Sequence, intermediate and tile buffers, excluding metadata, caller
    /// caches, retained observations and process overhead.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        forecast(capacity(prompt_len, max_new_tokens)?)
    }

    /// Greedy generation with cancellation and one full score row per sampled
    /// token. Matched stops reach the score callback and bypass the emitter.
    /// The caller supplies framed input IDs and admits the execution budget.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_scores(
        &self,
        source: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stops: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
        mut scores: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        control()?;
        ensure!(
            source.checkpoint_id() == self.checkpoint_id(),
            "Coder-Next source mismatch"
        );
        let count = capacity(prompt.len(), max_new_tokens)?;
        ensure!(
            prompt.iter().chain(stops).all(|&id| (id as usize) < VOCAB),
            "Coder-Next token outside vocabulary"
        );
        ensure!(
            forecast(count)? <= available_memory()?.effective_available_bytes(),
            "insufficient memory for Coder-Next state"
        );
        let shape = attention(count);
        let mut states = Vec::with_capacity(LAYERS);
        for block in &self.blocks {
            control()?;
            states.push(match &block.attention {
                NextAttention::Full(_) => {
                    State::Full(AttentionState::new(shape, shape.cache_bytes()?)?)
                }
                NextAttention::Delta(_) => State::Delta(DeltaState::new(
                    DELTA,
                    DELTA.state_bytes()? + DELTA.step_scratch_bytes()?,
                )?),
            });
        }
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut run = Run {
            source,
            control: &mut control,
        };
        for position in 0..count {
            (run.control)()?;
            let id = if position < prompt.len() {
                prompt[position]
            } else {
                generated[position - prompt.len()]
            };
            let mut hidden =
                weights::embedding_row(&self.embedding, id as usize, source, &Cpu, LIMITS)?;
            for (layer, (block, state)) in self.blocks.iter().zip(&mut states).enumerate() {
                block
                    .step(&mut run, state, &mut hidden, position)
                    .with_context(|| format!("Coder-Next position {position}, block {layer}"))?;
            }
            if position + 1 < prompt.len() {
                continue;
            }
            let normalized = run.normalize(&self.output_norm, &hidden)?;
            let logits = run.linear(&self.output, &normalized)?;
            ensure!(logits.len() == VOCAB, "invalid Coder-Next vocabulary width");
            // linear has already checked every row for finite values.
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            let next = best as u32;
            (run.control)()?;
            scores(&logits)?;
            (run.control)()?;
            if stops.contains(&next) {
                return Ok(GenerateOutput {
                    generated,
                    stop_token: Some(next),
                    finish_reason: GenerationFinishReason::StopToken,
                });
            }
            emit(next)?;
            generated.push(next);
        }
        Ok(GenerateOutput {
            generated,
            stop_token: None,
            finish_reason: GenerationFinishReason::MaxNewTokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_gates_keep_adjacent_values() -> Result<()> {
        let input: Vec<_> = (0..64).map(|v| v as f32).collect();
        let (beta, alpha) = split_ba(&input)?;
        assert_eq!(beta[..4], [0., 1., 4., 5.]);
        assert_eq!(alpha[..4], [2., 3., 6., 7.]);
        assert_eq!(beta[31], 61.);
        assert_eq!(alpha[31], 63.);
        assert!(split_ba(&input[..63]).is_err());
        assert!(split_ba(&[f32::NAN; 64]).is_err());
        Ok(())
    }

    #[test]
    fn counts_twelve_attention_caches_and_no_extra_final_step() -> Result<()> {
        assert_eq!(capacity(CONTEXT, 1)?, CONTEXT);
        assert_eq!(capacity(10, 4)?, 13);
        assert!(capacity(usize::MAX, 2).is_err());
        assert!(capacity(CONTEXT, 2).is_err());
        assert!(capacity(1, 0).is_err());
        assert_eq!(forecast(2)? - forecast(1)?, 12 * 2 * 512 * 4 + 12);
        assert_eq!(attention(4).rope_base, 5_000_000.);
        Ok(())
    }
}
