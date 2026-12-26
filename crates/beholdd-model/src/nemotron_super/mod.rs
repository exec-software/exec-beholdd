//! Experimental numeric CPU graph for the three-shard Nemotron 3 Super
//! 120B A12B Q4_K_M export. Payload verification belongs to the caller.
//! This graph is intentionally absent from the serving registry.
mod bind;
mod moe;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Device};
use beholdd_format::{CheckpointId, GgufTensor};
use beholdd_memory::{available_memory, WeightSource};

use crate::nemotron::{
    finite, positions, ssm::Recurrent, winner, Attention, AttentionCache, Run, Ssm,
};
use crate::qwen35::weights::{self, ReadLimits};
use crate::{GenerateOutput, GenerationFinishReason};

/// GGUF context bound, independent of the request's memory budget.
pub const CONTEXT: usize = crate::nemotron::CONTEXT;
/// Number of logits at each observed position.
pub const VOCAB: usize = 131_072;
const LAYERS: usize = 88;
const WIDTH: usize = 4096;
const EPS: f32 = 1e-5;
const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};
type Mamba = Recurrent<128, 64>;
type Kv = AttentionCache<32, 2>;

/// Checkpoint-bound Super descriptors. All mutable sequence state is request-local.
#[derive(Debug)]
pub struct SuperModel {
    embedding: GgufTensor,
    norm: GgufTensor,
    output: GgufTensor,
    blocks: Vec<Block>,
}

#[derive(Debug)]
struct Block {
    norm: GgufTensor,
    mixer: Mixer,
}

#[derive(Debug)]
enum Mixer {
    Attention(Attention),
    Ssm(Ssm),
    Moe(Moe),
}

#[derive(Debug)]
struct Moe {
    router: GgufTensor,
    bias: GgufTensor,
    latent_down: GgufTensor,
    latent_up: GgufTensor,
    up: GgufTensor,
    down: GgufTensor,
    shared_up: GgufTensor,
    shared_down: GgufTensor,
}

enum State {
    Attention(Kv),
    Ssm(Mamba),
    Moe,
}

/// One borrowed observation in position order. A complete position yields
/// 88 block observations followed by one full vocabulary row.
pub enum Trace<'a> {
    /// Post-residual hidden state and selected experts in descending rank.
    Block {
        /// Zero-based position, including prompt tokens.
        position: usize,
        /// Zero-based block index.
        layer: usize,
        /// All 4,096 residual coordinates.
        hidden: &'a [f32],
        /// Empty for attention and Mamba, otherwise 22 routed expert IDs.
        experts: &'a [usize],
    },
    /// Scores after final normalization and the untied vocabulary projection.
    Logits {
        /// Zero-based evaluated position.
        position: usize,
        /// All 131,072 logits, including any selected stop.
        scores: &'a [f32],
    },
}

fn forecast(capacity: usize) -> u64 {
    // The pinned schedule fixes 40 recurrent states, 8 attention caches
    // and 40 stateless MoE blocks. Expert matrices never become resident.
    // Payloads of one packed tile and one expanded tile can overlap. Also
    // allow the logits, live intermediate vectors, small weights, routing
    // scratch, layer descriptors and the CPU worker accumulators.
    let fixed = 40 * Mamba::STATE_FLOATS as u64 * 4
        + Cpu::MATVEC_SCRATCH_BYTES
        + (LIMITS.encoded_bytes + LIMITS.decoded_bytes + 4 * VOCAB + (2 << 20)) as u64;
    // Keys and values plus a temporary attention row and both ID buffers.
    let per_position = 8 * 2 * 2 * 128 * 4 + 12;
    fixed + capacity as u64 * per_position
}

impl Block {
    fn start(&self, capacity: usize) -> Result<State> {
        Ok(match &self.mixer {
            Mixer::Attention(_) => State::Attention(Kv::new(capacity)?),
            Mixer::Ssm(_) => State::Ssm(Mamba::new()?),
            Mixer::Moe(_) => State::Moe,
        })
    }

    fn step(
        &self,
        run: &mut Run<'_>,
        state: &mut State,
        position: usize,
        hidden: &mut [f32],
    ) -> Result<Vec<usize>> {
        let x = run.normalized(&self.norm, hidden)?;
        let (delta, experts) = match (&self.mixer, state) {
            (Mixer::Ssm(w), State::Ssm(s)) => (run.mamba(w, s, &x)?, Vec::new()),
            (Mixer::Attention(w), State::Attention(s)) => {
                (run.attend(w, s, position, &x)?, Vec::new())
            }
            (Mixer::Moe(w), State::Moe) => moe::forward(run, w, &x)?,
            _ => anyhow::bail!("Super cache does not match block type"),
        };
        Cpu.add_in_place(hidden, &delta)?;
        finite(hidden)?;
        Ok(experts)
    }
}

impl SuperModel {
    /// Identity required of every weight source used with this graph.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.embedding.checkpoint_id()
    }

    /// Upper bound on live generation buffers. Account separately for process
    /// overhead, metadata, source caches and data retained by a trace callback.
    pub fn generate_buffer_bytes(&self, prompt_len: usize, max_new_tokens: usize) -> Result<u64> {
        Ok(forecast(positions(prompt_len, max_new_tokens)?))
    }

    /// Greedy inference from numeric IDs. The caller supplies the framed
    /// prompt and admits the request using [Self::generate_buffer_bytes].
    /// Stops never reach the emitter. Any callback error drops all state.
    pub fn generate_greedy_controlled(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stops: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.run(
            weights,
            prompt,
            max_new_tokens,
            stops,
            &mut control,
            &mut emit,
            None,
        )
    }

    /// Diagnostic path computing scores even for intermediate prompt positions.
    /// Only the final prompt row and subsequent decode rows can select tokens.
    pub fn trace_greedy_controlled(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stops: &[u32],
        mut control: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(Trace<'_>) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.run(
            weights,
            prompt,
            max_new_tokens,
            stops,
            &mut control,
            &mut |_| Ok(()),
            Some(&mut observe),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        max_new_tokens: usize,
        stops: &[u32],
        control: &mut dyn FnMut() -> Result<()>,
        emit: &mut dyn FnMut(u32) -> Result<()>,
        mut observer: Option<&mut dyn FnMut(Trace<'_>) -> Result<()>>,
    ) -> Result<GenerateOutput> {
        control()?;
        ensure!(
            weights.checkpoint_id() == self.checkpoint_id(),
            "Super checkpoint mismatch"
        );
        let capacity = positions(prompt.len(), max_new_tokens)?;
        ensure!(
            prompt.iter().chain(stops).all(|&id| (id as usize) < VOCAB),
            "Super token outside vocabulary"
        );
        ensure!(
            forecast(capacity) <= available_memory()?.effective_available_bytes(),
            "insufficient available memory for Super sequence"
        );
        let mut states = Vec::with_capacity(LAYERS);
        for block in &self.blocks {
            control()?;
            states.push(block.start(capacity)?);
        }
        let mut run = Run {
            source: weights,
            control,
            limits: LIMITS,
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
            for (layer, (block, state)) in self.blocks.iter().zip(&mut states).enumerate() {
                let experts = block
                    .step(&mut run, state, position, &mut hidden)
                    .with_context(|| format!("Super position {position}, block {layer}"))?;
                if let Some(observe) = observer.as_mut() {
                    (run.control)()?;
                    observe(Trace::Block {
                        position,
                        layer,
                        hidden: &hidden,
                        experts: &experts,
                    })?;
                }
            }
            if observer.is_none() && position + 1 < prompt.len() {
                continue;
            }
            let x = run.normalized(&self.norm, &hidden)?;
            let scores = run.linear(&self.output, &x)?;
            if let Some(observe) = observer.as_mut() {
                (run.control)()?;
                observe(Trace::Logits {
                    position,
                    scores: &scores,
                })?;
            }
            if position + 1 < prompt.len() {
                continue;
            }
            let next = winner(&scores)?;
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
    fn forecast_counts_all_recurrent_memory_and_eight_incremental_caches() -> Result<()> {
        assert_eq!(Mamba::STATE_FLOATS, 8192 * 128 + 3 * 10240);
        assert!(forecast(1) > 40 * Mamba::STATE_FLOATS as u64 * 4);
        assert_eq!(forecast(CONTEXT) - forecast(CONTEXT - 1), 16_384 + 12);
        assert_eq!(positions(3, 2)?, 4);
        assert!(positions(CONTEXT, 2).is_err());
        assert!(positions(usize::MAX, 2).is_err());
        Ok(())
    }

    #[test]
    fn super_attention_uses_sixteen_queries_per_kv_head() -> Result<()> {
        let mut cache = Kv::new(2)?;
        let q = [0.; WIDTH];
        let k = [0.; 256];
        let mut v = [1.; 256];
        v[128..].fill(3.);
        assert!(cache.append(1, &q, &k, &v).is_err());
        let first = cache.append(0, &q, &k, &v)?;
        assert!(cache.append(0, &q, &k, &v).is_err());
        v.fill(5.);
        let second = cache.append(1, &q, &k, &v)?;
        for i in 0..WIDTH {
            let expected = if i < WIDTH / 2 { 1. } else { 3. };
            assert_eq!(first[i], expected);
            assert_eq!(second[i], (expected + 5.) / 2.);
        }
        assert!(cache.append(2, &q, &k, &v).is_err());
        Ok(())
    }
}
