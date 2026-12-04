//! Incremental uncompressed block reference for DeepSeek V4 Flash.
//!
//! The raw-attention cache holds shared key/value rows in a bounded window.
//! The reference includes both hyper-connection merges, the complete routed
//! and shared FFN, and plain tail RoPE for both uncompressed layers.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::{gguf::Value, Gguf};
use beholdd_kernel::vecops;

use super::{
    block::{BlockOutput, LayerCore},
    raw_swa::RawSequence,
    weights, AttentionKind, DeepSeek4Layout, VOCABULARY,
};

const HEADS: usize = super::HEADS as usize;
const HEAD_WIDTH: usize = super::HEAD_WIDTH as usize;
const QUERY_RANK: usize = super::QUERY_RANK as usize;
const ROPE_WIDTH: usize = 64;
const ROPE_START: usize = HEAD_WIDTH - ROPE_WIDTH;

/// The raw window for a sequence in one uncompressed Flash layer.
pub struct RawBlockState {
    layer: usize,
    raw: RawSequence,
}

impl RawBlockState {
    /// Next absolute sequence position.
    pub fn position(&self) -> usize {
        self.raw.position()
    }

    /// Number of retained raw key/value rows.
    pub fn cached_rows(&self) -> usize {
        self.raw.cached_rows()
    }
}

/// Complete uncompressed Flash block, consuming four residual streams per token.
pub struct RawBlock<'a> {
    gguf: &'a Gguf,
    layer: usize,
    core: LayerCore<'a>,
    context: u64,
    rotary_frequencies: Vec<f64>,
}

impl<'a> RawBlock<'a> {
    /// Bind a layer whose GGUF compression ratio selects raw attention.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        let layout = DeepSeek4Layout::bind(gguf)?;
        ensure!(
            layout.attention.get(layer) == Some(&AttentionKind::Window),
            "DeepSeek V4 layer {layer} does not use raw attention"
        );
        let rotary_base = gguf
            .kv("rope.freq_base")
            .and_then(Value::as_f64)
            .context("missing DeepSeek V4 raw RoPE base")?;
        ensure!(
            rotary_base.is_finite() && rotary_base > 0.0,
            "invalid DeepSeek V4 raw RoPE base"
        );
        Ok(Self {
            gguf,
            layer,
            core: LayerCore::bind(gguf, layer)?,
            context: layout.context,
            rotary_frequencies: vecops::rope_freqs(rotary_base, ROPE_WIDTH, 0, 1.0, 0.0, 0.0),
        })
    }

    /// Start a new raw attention window for this layer.
    pub fn sequence(&self) -> RawBlockState {
        RawBlockState {
            layer: self.layer,
            raw: RawSequence::new(self.gguf.checkpoint_id()),
        }
    }

    /// Evaluate one token using the sequence's cached K/V rows.
    /// The state advances only after the complete layer succeeds.
    pub fn advance(
        &self,
        state: &mut RawBlockState,
        token_id: u32,
        residual: &[f32],
        device: &dyn Device,
    ) -> Result<BlockOutput> {
        ensure!(
            state.raw.checkpoint == self.gguf.checkpoint_id() && state.layer == self.layer,
            "DeepSeek V4 raw state belongs to a different checkpoint or layer"
        );
        ensure!(
            (state.position() as u64) < self.context,
            "DeepSeek V4 sequence exceeds checkpoint context"
        );
        ensure!(
            u64::from(token_id) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        let prepared = self.core.prepare_attention(residual, device)?;
        let (attention, row) = self.raw_attention(device, &state.raw, &prepared.normalized)?;
        let output = self.core.finish(&prepared, token_id, attention, device)?;
        state.raw.commit(row);
        Ok(output)
    }

    fn raw_attention(
        &self,
        device: &dyn Device,
        state: &RawSequence,
        input: &[f32],
    ) -> Result<(Vec<f32>, [f32; HEAD_WIDTH])> {
        let layer = self.layer;
        let mut rank = [0.0; QUERY_RANK];
        weights::multiply(
            self.gguf,
            device,
            &format!("blk.{layer}.attn_q_a.weight"),
            0,
            input,
            &mut rank,
        )?;
        let mut rank_norm = [0.0; QUERY_RANK];
        self.core
            .hyper
            .normalize("attn_q_a_norm.weight", &rank, &mut rank_norm)?;
        let mut query = vec![0.0; HEADS * HEAD_WIDTH];
        weights::multiply(
            self.gguf,
            device,
            &format!("blk.{layer}.attn_q_b.weight"),
            0,
            &rank_norm,
            &mut query,
        )?;

        let mut kv = [0.0; HEAD_WIDTH];
        weights::multiply(
            self.gguf,
            device,
            &format!("blk.{layer}.attn_kv.weight"),
            0,
            input,
            &mut kv,
        )?;
        let mut kv_norm = [0.0; HEAD_WIDTH];
        self.core
            .hyper
            .normalize("attn_kv_a_norm.weight", &kv, &mut kv_norm)?;
        let sinks =
            weights::float_vector(self.gguf, &format!("blk.{layer}.attn_sinks.weight"), HEADS)?;

        let mut head_norm = [0.0; HEAD_WIDTH];
        let mut cos = [0.0; ROPE_WIDTH / 2];
        let mut sin = [0.0; ROPE_WIDTH / 2];
        let rotate = state.position() > 0;
        if rotate {
            vecops::rope_at(
                &self.rotary_frequencies,
                state.position(),
                &mut cos,
                &mut sin,
            );
            vecops::rope_apply(&mut kv_norm[ROPE_START..], &cos, &sin, false);
        }
        ensure!(
            kv_norm.iter().all(|value| value.is_finite()),
            "non-finite DeepSeek V4 KV row"
        );
        for (head, &sink) in query.chunks_exact_mut(HEAD_WIDTH).zip(&sinks) {
            vecops::rmsnorm(&mut head_norm, head, None, self.core.hyper.rms_epsilon());
            if rotate {
                vecops::rope_apply(&mut head_norm[ROPE_START..], &cos, &sin, false);
            }
            state.attend(&head_norm, &kv_norm, sink, head);
            if rotate {
                vecops::rope_apply(&mut head[ROPE_START..], &cos, &sin, true);
            }
        }
        let output = weights::attention_output(self.gguf, device, layer, &query)?;
        Ok((output, kv_norm))
    }
}
