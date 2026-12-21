//! Experimental token-ID execution for Nemotron 3 Nano 4B Q8_0.
//!
//! This profile is dense `nemotron_h`. Super's `nemotron_h_moe` has a
//! different graph. No tokenizer, HTTP capability or hardware route is implied.

mod bind;
mod ssm;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device, IncrementalAttentionConfig};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

use crate::qwen35::weights::{self, ReadLimits};
use crate::{GenerateOutput, GenerationFinishReason};

/// Context recorded by this conversion. Actual admission is subject to the caller's budget.
pub const CONTEXT: usize = 1_048_576;
const LAYERS: usize = 42;
const WIDTH: usize = 3136;
const VOCAB: usize = 131_072;
const FFN: usize = 12_544;
const EPS: f32 = 1e-5;
const HEAD_DIM: usize = 128;
const QUERY_HEADS: usize = 40;
const KV_HEADS: usize = 8;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;

const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 256,
};

/// Bound descriptors for all Nano layers. Sequence state is private to each request.
#[derive(Debug)]
pub struct NanoModel {
    embedding: GgufTensor,
    norm: GgufTensor,
    head: GgufTensor,
    blocks: Vec<Block>,
}

#[derive(Debug)]
struct Block {
    norm: GgufTensor,
    mixer: Mixer,
}

#[derive(Debug)]
enum Mixer {
    Recurrent(Box<Ssm>),
    Attention(Box<Attention>),
    Dense { up: GgufTensor, down: GgufTensor },
}

#[derive(Debug)]
struct Ssm {
    input: GgufTensor,
    convolution: GgufTensor,
    bias: GgufTensor,
    dt_bias: GgufTensor,
    a: GgufTensor,
    d: GgufTensor,
    norm: GgufTensor,
    output: GgufTensor,
}

#[derive(Debug)]
struct Attention {
    query: GgufTensor,
    key: GgufTensor,
    value: GgufTensor,
    output: GgufTensor,
}

enum State {
    Recurrent(ssm::MambaState),
    Attention(Kv),
    Dense,
}

struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .context("allocating Nemotron sequence state")?;
    data.resize(n, 0.);
    Ok(data)
}

fn finite(v: &[f32]) -> Result<()> {
    ensure!(
        v.iter().all(|x| x.is_finite()),
        "nonfinite Nemotron activation"
    );
    Ok(())
}

impl Kv {
    fn new(capacity: usize) -> Result<Self> {
        let n = capacity.checked_mul(KV_WIDTH).context("KV size overflow")?;
        Ok(Self {
            keys: zeros(n)?,
            values: zeros(n)?,
        })
    }

    fn append(&mut self, position: usize, q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            position < self.keys.len() / KV_WIDTH && k.len() == KV_WIDTH && v.len() == KV_WIDTH,
            "invalid Nemotron attention append"
        );
        let start = position * KV_WIDTH;
        let end = start + KV_WIDTH;
        self.keys[start..end].copy_from_slice(k);
        self.values[start..end].copy_from_slice(v);
        let mut output = vec![0.; QUERY_HEADS * HEAD_DIM];
        // Nano's attention has no position transform. The earlier tokens
        // participate through the causal cache and the intervening SSM layers.
        Cpu.incremental_causal_attention(
            &mut output,
            q,
            &self.keys[..end],
            &self.values[..end],
            IncrementalAttentionConfig {
                n_query_positions: 1,
                query_start: position,
                n_kv_positions: position + 1,
                n_heads: QUERY_HEADS,
                n_kv_heads: KV_HEADS,
                head_dim: HEAD_DIM,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            },
        )?;
        finite(&output)?;
        Ok(output)
    }
}

struct Run<'a> {
    weights: &'a dyn WeightSource,
    control: &'a mut dyn FnMut() -> Result<()>,
}

impl Run<'_> {
    fn parameter(&mut self, t: &GgufTensor) -> Result<Vec<f32>> {
        (self.control)()?;
        weights::f32_tensor(t, self.weights, LIMITS)
    }

    fn linear(&mut self, t: &GgufTensor, x: &[f32]) -> Result<Vec<f32>> {
        weights::matvec(t, self.weights, &Cpu, x, LIMITS, self.control)
    }

    fn normalized(&mut self, t: &GgufTensor, x: &[f32]) -> Result<Vec<f32>> {
        let mut y = vec![0.; WIDTH];
        Cpu.rmsnorm(&mut y, x, Some(&self.parameter(t)?), EPS)?;
        finite(&y)?;
        Ok(y)
    }

    fn step(
        &mut self,
        block: &Block,
        state: &mut State,
        position: usize,
        hidden: &mut [f32],
    ) -> Result<()> {
        let x = self.normalized(&block.norm, hidden)?;
        let update = match (&block.mixer, state) {
            (Mixer::Recurrent(w), State::Recurrent(s)) => self.mamba(w, s, &x)?,
            (Mixer::Dense { up, down }, State::Dense) => {
                let mut features = self.linear(up, &x)?;
                for element in &mut features {
                    *element = element.max(0.).powi(2);
                }
                self.linear(down, &features)?
            }
            (Mixer::Attention(w), State::Attention(s)) => {
                let q = self.linear(&w.query, &x)?;
                let k = self.linear(&w.key, &x)?;
                let v = self.linear(&w.value, &x)?;
                (self.control)()?;
                let y = s.append(position, &q, &k, &v)?;
                self.linear(&w.output, &y)?
            }
            _ => anyhow::bail!("Nemotron sequence state does not match the bound block"),
        };
        Cpu.add_in_place(hidden, &update)?;
        finite(hidden)
    }
}

fn positions(prompt: usize, output: usize) -> Result<usize> {
    ensure!(
        prompt > 0 && output > 0,
        "Nemotron requires a prompt and a positive output limit"
    );
    prompt
        .checked_add(output - 1)
        .filter(|&n| n <= CONTEXT)
        .context("Nemotron request exceeds the checkpoint context")
}

fn forecast(capacity: usize) -> u64 {
    // Fixed profile, at most CONTEXT positions. Include a packed tile, decoded
    // tile, simultaneous projections, logits, recurrent scratch, per-layer
    // descriptors and allocator slack. One score vector grows with the context.
    let fixed = 21 * ssm::STATE_FLOATS as u64 * 4
        + Cpu::MATVEC_SCRATCH_BYTES
        + (LIMITS.encoded_bytes + LIMITS.decoded_bytes + 4 * VOCAB + (2 << 20)) as u64;
    // One F32 attention score and both input and generated token ID storage.
    let per_position = 4 * 2 * KV_WIDTH as u64 * 4 + 12;
    fixed + capacity as u64 * per_position
}

fn winner(scores: &[f32]) -> Result<u32> {
    ensure!(scores.len() == VOCAB, "invalid Nemotron vocabulary row");
    finite(scores)?;
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

impl NanoModel {
    /// Identity required of the weight source for this model.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Maximum evaluated positions recorded by the bound GGUF.
    pub fn context_length(&self) -> usize {
        CONTEXT
    }

    /// Peak live working data for one sequence. Reserve model metadata,
    /// retained weight caches and process headroom separately.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        Ok(forecast(positions(prompt_len, max_new_tokens)?))
    }

    /// Generate from numeric prompt IDs, including any caller-specified BOS.
    /// The caller must admit [Self::generate_buffer_bytes] before invoking this.
    /// Stops are suppressed. Any failure drops the complete request state.
    pub fn generate_greedy_controlled(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.run(
            weights,
            prompt,
            max_new_tokens,
            stop_tokens,
            &mut control,
            &mut emit,
            &mut |_, _| Ok(()),
            false,
        )
    }

    /// Expose complete prefill score rows for a later numerical comparison.
    /// Each row is borrowed only for the duration of the callback.
    pub fn trace_prefix(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.run(
            weights,
            prompt,
            1,
            &[],
            &mut control,
            &mut |_| Ok(()),
            &mut observe,
            true,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_tokens: &[u32],
        control: &mut dyn FnMut() -> Result<()>,
        emit: &mut dyn FnMut(u32) -> Result<()>,
        observe: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
        trace: bool,
    ) -> Result<GenerateOutput> {
        control()?;
        ensure!(
            weights.checkpoint_id() == self.checkpoint_id(),
            "Nemotron checkpoint mismatch"
        );
        let capacity = positions(prompt.len(), max_new_tokens)?;
        ensure!(
            prompt
                .iter()
                .chain(stop_tokens)
                .all(|&id| (id as usize) < VOCAB),
            "Nemotron token outside vocabulary"
        );
        ensure!(
            forecast(capacity) <= available_memory()?.effective_available_bytes(),
            "insufficient available memory for Nemotron state"
        );
        let mut states = Vec::with_capacity(LAYERS);
        for layer in &self.blocks {
            control()?;
            states.push(match &layer.mixer {
                Mixer::Attention(_) => State::Attention(Kv::new(capacity)?),
                Mixer::Recurrent(_) => State::Recurrent(ssm::MambaState::new()?),
                Mixer::Dense { .. } => State::Dense,
            });
        }
        let mut run = Run { weights, control };
        let mut generated = Vec::with_capacity(max_new_tokens);
        for pos in 0..capacity {
            (run.control)()?;
            let id = if pos < prompt.len() {
                prompt[pos]
            } else {
                generated[pos - prompt.len()]
            };
            let mut x =
                weights::embedding_row(&self.embedding, id as usize, weights, &Cpu, LIMITS)?;
            for (index, (layer, state)) in self.blocks.iter().zip(&mut states).enumerate() {
                run.step(layer, state, pos, &mut x)
                    .with_context(|| format!("Nemotron position {pos}, block {index}"))?;
            }
            if !trace && pos + 1 < prompt.len() {
                continue;
            }
            let normalized = run.normalized(&self.norm, &x)?;
            let logits = run.linear(&self.head, &normalized)?;
            (run.control)()?;
            observe(pos, &logits)?;
            if pos + 1 < prompt.len() {
                continue;
            }
            let best = winner(&logits)?;
            (run.control)()?;
            if stop_tokens.contains(&best) {
                return Ok(GenerateOutput {
                    generated,
                    stop_token: Some(best),
                    finish_reason: GenerationFinishReason::StopToken,
                });
            }
            emit(best)?;
            generated.push(best);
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
    fn planning_counts_only_evaluated_tokens_and_all_four_kv_caches() {
        assert_eq!(positions(CONTEXT, 1).unwrap(), CONTEXT);
        for (p, n) in [(0, 1), (1, 0), (CONTEXT, 2), (usize::MAX, 2)] {
            assert!(positions(p, n).is_err());
        }
        assert_eq!(forecast(2) - forecast(1), 4 * 2 * 1024 * 4 + 12);
        assert!(forecast(1) > 21 * 7680 * 128 * 4);
    }

    #[test]
    fn equal_logits_prefer_first_id_and_nan_is_refused() {
        let mut scores = vec![-1.; VOCAB];
        scores[1] = 7.;
        scores[3] = 7.;
        assert_eq!(winner(&scores).unwrap(), 1);
        scores[42] = f32::NAN;
        assert!(winner(&scores).is_err());
    }

    #[test]
    fn causal_groups_use_five_queries_per_kv_head_and_preserve_history() -> Result<()> {
        let mut cache = Kv::new(2)?;
        let q = vec![0.; QUERY_HEADS * HEAD_DIM];
        let k = vec![0.; KV_WIDTH];
        let mut v: Vec<_> = (0..KV_WIDTH).map(|i| (i / HEAD_DIM) as f32).collect();
        let y = cache.append(0, &q, &k, &v)?;
        for x in &mut v {
            *x += 2.;
        }
        let z = cache.append(1, &q, &k, &v)?;
        for i in 0..y.len() {
            let group = (i / HEAD_DIM / 5) as f32;
            assert_eq!((y[i], z[i]), (group, group + 1.));
        }
        assert!(cache.append(2, &q, &k, &v).is_err());
        Ok(())
    }
}
