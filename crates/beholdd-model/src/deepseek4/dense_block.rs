//! Complete incremental block for the 128:1 dense DeepSeek V4 Flash layers.

use anyhow::{ensure, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;

use super::{
    block::{BlockOutput, LayerCore},
    dense_attention::{DenseAttention, DenseAttentionState},
    VOCABULARY,
};

/// A dense compressed block with hyper-connections and routed plus shared FFN.
pub struct DenseBlock<'a> {
    attention: DenseAttention<'a>,
    core: LayerCore<'a>,
}

impl<'a> DenseBlock<'a> {
    /// Bind one layer whose GGUF compression ratio selects dense attention.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        Ok(Self {
            attention: DenseAttention::bind(gguf, layer)?,
            core: LayerCore::bind(gguf, layer)?,
        })
    }

    /// Start independent raw, compressed, and pooling state for one sequence.
    pub fn sequence(&self) -> DenseAttentionState {
        self.attention.sequence()
    }

    /// Apply this block to one token's four residual streams. Both caches and
    /// the compressor advance after the two merges and expert execution succeed.
    pub fn advance(
        &self,
        state: &mut DenseAttentionState,
        token_id: u32,
        residual: &[f32],
        device: &dyn Device,
    ) -> Result<BlockOutput> {
        ensure!(
            u64::from(token_id) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        let prepared = self.core.prepare_attention(residual, device)?;
        self.attention
            .advance_with(state, &prepared.normalized, device, |attention| {
                self.core.finish(&prepared, token_id, attention, device)
            })
    }
}
