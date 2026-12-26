//! Qwen3.6-35B-A3B. The 40-block Q8_0 profile combines recurrent DeltaNet,
//! gated full attention and top-eight routed experts plus a shared expert.
//! The caller owns the source, memory budget, tokenizer and stop policy.

mod bind;
pub mod coder_next;
mod expert;
mod vision;

use anyhow::{bail, ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

use crate::qwen35::{
    attention::{AttentionShape, AttentionState},
    config::Attention,
    delta::{DeltaInput, DeltaShape, DeltaState, DeltaWeights},
    weights::{self, ReadLimits},
};
use crate::{GenerateOutput, GenerationFinishReason};

use vision::Layout;
pub use vision::{is_media, Qwen36Features, Qwen36Projector};

const WIDTH: usize = 2048;
const VOCAB: usize = 248_320;
const LAYERS: usize = 40;
const EPS: f32 = 1e-6;
/// Maximum number of physical positions declared by the Q8_0 checkpoint.
pub const CONTEXT: usize = 262_144;
const TOP: usize = 8;
const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 1024,
};
const DELTA: DeltaShape = DeltaShape {
    key_heads: 16,
    value_heads: 32,
    head_dim: 128,
    conv_kernel: 4,
    epsilon: EPS,
};
fn full(capacity: usize) -> AttentionShape {
    AttentionShape {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        rope_dim: 64,
        rope_base: 10_000_000.,
        epsilon: EPS,
        capacity,
    }
}

/// Validated single-file model. No weight bytes or mutable sequence state are retained.
#[derive(Debug)]
pub struct Qwen36Model {
    embedding: GgufTensor,
    output_norm: GgufTensor,
    output: GgufTensor,
    blocks: Vec<Block>,
}

#[derive(Debug)]
struct Block {
    pre: GgufTensor,
    post: GgufTensor,
    attention: Attention,
    ffn: Experts,
}

#[derive(Debug)]
struct Experts {
    router: GgufTensor,
    shared_gate: GgufTensor,
    routed: [GgufTensor; 3],
    shared: [GgufTensor; 3],
}

enum State {
    Full(AttentionState),
    Delta(DeltaState),
}

fn finite(x: &[f32]) -> Result<()> {
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "nonfinite hybrid Qwen activation"
    );
    Ok(())
}

struct Run<'a> {
    source: &'a dyn WeightSource,
    control: &'a mut dyn FnMut() -> Result<()>,
}

impl Run<'_> {
    fn vector(&mut self, w: &GgufTensor) -> Result<Vec<f32>> {
        (self.control)()?;
        weights::f32_tensor(w, self.source, LIMITS)
    }

    fn linear(&mut self, w: &GgufTensor, x: &[f32]) -> Result<Vec<f32>> {
        weights::matvec(w, self.source, &Cpu, x, LIMITS, self.control)
    }

    fn normalize(&mut self, w: &GgufTensor, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0.; WIDTH];
        Cpu.rmsnorm(&mut out, x, Some(&self.vector(w)?), EPS)?;
        finite(&out)?;
        Ok(out)
    }

    fn full_attention(
        &mut self,
        w: &crate::qwen35::config::FullAttention,
        s: &mut AttentionState,
        x: &[f32],
        axes: [usize; 3],
    ) -> Result<Vec<f32>> {
        let qg = self.linear(&w.query_gate, x)?;
        let k = self.linear(&w.key, x)?;
        let v = self.linear(&w.value, x)?;
        let out = s.step_with_axes(
            &Cpu,
            &qg,
            &k,
            &v,
            &self.vector(&w.query_norm)?,
            &self.vector(&w.key_norm)?,
            axes,
        )?;
        self.linear(&w.output, &out)
    }

    fn block(
        &mut self,
        block: &Block,
        state: &mut State,
        hidden: &mut [f32],
        axes: [usize; 3],
    ) -> Result<[usize; TOP]> {
        let x = self.normalize(&block.pre, hidden)?;
        let update = match (&block.attention, state) {
            (Attention::Full(w), State::Full(s)) => self.full_attention(w, s, &x, axes)?,
            (Attention::DeltaNet(w), State::Delta(s)) => {
                let out = s.step(
                    DeltaInput {
                        qkv: &self.linear(&w.qkv, &x)?,
                        z: &self.linear(&w.gate, &x)?,
                        alpha: &self.linear(&w.alpha, &x)?,
                        beta: &self.linear(&w.beta, &x)?,
                    },
                    DeltaWeights {
                        conv: &self.vector(&w.conv)?,
                        a: &self.vector(&w.a)?,
                        dt: &self.vector(&w.dt_bias)?,
                        norm: &self.vector(&w.norm)?,
                    },
                )?;
                self.linear(&w.output, &out)?
            }
            _ => bail!("Qwen3.6 block and sequence state disagree"),
        };
        Cpu.add_in_place(hidden, &update)?;
        let x = self.normalize(&block.post, hidden)?;
        let (update, selected) = self.moe(&block.ffn, &x)?;
        Cpu.add_in_place(hidden, &update)?;
        finite(hidden)?;
        Ok(selected)
    }
}

/// A short diagnostic trace in position-major, then layer-major order.
#[derive(Debug, Default)]
pub struct Qwen36Trace {
    /// Forty post-FFN residual rows per input token.
    pub hidden: Vec<f32>,
    /// Eight expert IDs per layer per token, sorted by descending router probability.
    pub routes: Vec<u32>,
    /// One full vocabulary score row per token.
    pub logits: Vec<f32>,
}

fn evaluated(prompt: usize, max_tokens: usize) -> Result<usize> {
    ensure!(
        prompt > 0 && max_tokens > 0,
        "expected a nonempty prompt and positive generation limit"
    );
    let n = prompt
        .checked_add(max_tokens - 1)
        .context("Qwen3.6 length overflow")?;
    ensure!(n <= CONTEXT, "Qwen3.6 request exceeds context");
    Ok(n)
}

fn forecast(capacity: usize) -> Result<u64> {
    ensure!(
        (1..=CONTEXT).contains(&capacity),
        "invalid Qwen3.6 capacity"
    );
    // Validated context bounds all products, including the full-attention
    // cache. Keep sums in u64 so even a 32-bit caller can inspect the estimate.
    let states = 30 * DELTA.state_bytes()? as u64 + 10 * full(capacity).cache_bytes()? as u64;
    // The recurrent step returns its next transactional state. The remaining
    // fixed allowance bounds all simultaneously live per-layer tensors, the
    // decoder output and CPU tile scratch. No previous token logits are retained.
    let fixed = (DELTA.step_scratch_bytes()?
        + LIMITS.encoded_bytes
        + LIMITS.decoded_bytes
        + 4 * VOCAB
        + 2 * 1024 * 1024) as u64;
    // Prompt and generated IDs plus one attention score row.
    Ok(states + fixed + Cpu::MATVEC_SCRATCH_BYTES + 12 * capacity as u64)
}

fn token_id(logits: &[f32]) -> Result<u32> {
    ensure!(logits.len() == VOCAB, "invalid Qwen3.6 score row");
    finite(logits)?;
    let mut best = 0;
    for (i, x) in logits.iter().enumerate().skip(1) {
        if *x > logits[best] {
            best = i;
        }
    }
    ensure!(
        !vision::is_media(best as u32),
        "Qwen3.6 selected an unsupported media control"
    );
    Ok(best as u32)
}

impl Qwen36Model {
    /// Identity of the GGUF whose tensor ranges and visual features this model accepts.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Conservative live data estimate for direct CPU reads, including encoded
    /// tiles, scratch, recurrent and KV state, logits and token IDs. Count image
    /// features, source caches and process headroom separately.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        forecast(evaluated(prompt_len, max_new_tokens)?)
    }

    /// Run a bounded complete-prefix reference probe with fresh per-layer state.
    /// Collect all score rows, routing IDs and residuals for independent comparison.
    pub fn trace(
        &self,
        source: &dyn WeightSource,
        prompt: &[u32],
        image: Option<&Qwen36Features>,
    ) -> Result<Qwen36Trace> {
        ensure!(
            (1..=16).contains(&prompt.len()),
            "diagnostic trace accepts 1..=16 tokens"
        );
        let mut trace = Qwen36Trace::default();
        self.run(
            source,
            prompt,
            image,
            1,
            &[],
            &mut || Ok(()),
            &mut |_| Ok(()),
            Some(&mut trace),
        )?;
        Ok(trace)
    }

    /// Greedy generation for one independent sequence. The caller must admit
    /// the result of [Self::generate_buffer_bytes] before starting generation.
    /// Any error discards the request's sequence state. The sink never receives
    /// a stop token or an incomplete token evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_controlled(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        image: Option<&Qwen36Features>,
        max_new_tokens: usize,
        stop_tokens: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.run(
            weights,
            prompt,
            image,
            max_new_tokens,
            stop_tokens,
            &mut control,
            &mut emit,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        source: &dyn WeightSource,
        prompt: &[u32],
        image: Option<&Qwen36Features>,
        max_new_tokens: usize,
        stop_tokens: &[u32],
        control: &mut dyn FnMut() -> Result<()>,
        emit: &mut dyn FnMut(u32) -> Result<()>,
        mut trace: Option<&mut Qwen36Trace>,
    ) -> Result<GenerateOutput> {
        ensure!(
            source.checkpoint_id() == self.checkpoint_id(),
            "Qwen3.6 weight source mismatch"
        );
        let capacity = evaluated(prompt.len(), max_new_tokens)?;
        ensure!(
            prompt
                .iter()
                .chain(stop_tokens)
                .all(|&id| (id as usize) < VOCAB),
            "Qwen3.6 token outside vocabulary"
        );
        let layout = Layout::new(self.checkpoint_id(), prompt, image)?;
        control()?;
        let diagnostics = if trace.is_some() {
            (prompt.len() * (VOCAB + LAYERS * (WIDTH + TOP)) * 8) as u64
        } else {
            0
        };
        ensure!(
            forecast(capacity)? + diagnostics <= available_memory()?.effective_available_bytes(),
            "insufficient memory for Qwen3.6 sequence"
        );
        let attention = full(capacity);
        let mut states = Vec::with_capacity(LAYERS);
        for layer in &self.blocks {
            control()?;
            states.push(match &layer.attention {
                Attention::Full(_) => {
                    State::Full(AttentionState::new(attention, attention.cache_bytes()?)?)
                }
                Attention::DeltaNet(_) => State::Delta(DeltaState::new(
                    DELTA,
                    DELTA.state_bytes()? + DELTA.step_scratch_bytes()?,
                )?),
            });
        }
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut runner = Run { source, control };
        for position in 0..capacity {
            (runner.control)()?;
            let token = if position < prompt.len() {
                prompt[position]
            } else {
                generated[position - prompt.len()]
            };
            let mut hidden = match layout.embedding(position) {
                Some(features) => features.to_vec(),
                None => {
                    weights::embedding_row(&self.embedding, token as usize, source, &Cpu, LIMITS)?
                }
            };
            let axes = layout.axes(position);
            for (index, (block, state)) in self.blocks.iter().zip(&mut states).enumerate() {
                let ids = runner
                    .block(block, state, &mut hidden, axes)
                    .with_context(|| format!("Qwen3.6 position {position}, block {index}"))?;
                if let Some(t) = trace.as_deref_mut() {
                    t.hidden.extend_from_slice(&hidden);
                    t.routes.extend(ids.map(|i| i as u32));
                }
            }
            if position + 1 < prompt.len() && trace.is_none() {
                continue;
            }
            let normalized = runner.normalize(&self.output_norm, &hidden)?;
            let logits = runner.linear(&self.output, &normalized)?;
            if let Some(t) = trace.as_deref_mut() {
                t.logits.extend_from_slice(&logits);
            }
            if position + 1 < prompt.len() {
                continue;
            }
            let token = token_id(&logits)?;
            (runner.control)()?;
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
mod tests {
    use super::*;
    #[test]
    fn forecast_covers_all_thirty_recurrences_and_ten_attention_caches() -> Result<()> {
        assert!(forecast(1)? > 30 * DELTA.state_bytes()? as u64);
        assert_eq!(forecast(2)? - forecast(1)?, 10 * 2 * 256 * 8 + 12);
        assert_eq!(evaluated(CONTEXT, 1)?, CONTEXT);
        for (prompt, limit) in [
            (0, 1),
            (1, 0),
            (CONTEXT, 2),
            (usize::MAX, 2),
            (2, usize::MAX),
        ] {
            assert!(evaluated(prompt, limit).is_err());
        }
        Ok(())
    }
    #[test]
    fn refuses_media_generation_and_invalid_logits() -> Result<()> {
        let mut scores = vec![0.; VOCAB];
        assert_eq!(token_id(&scores)?, 0);
        scores[248056] = 1.;
        assert!(token_id(&scores).is_err());
        scores[248056] = f32::NAN;
        assert!(token_id(&scores).is_err());
        Ok(())
    }
}
