//! Incremental complete block reference for DeepSeek V4 Flash indexed layers.

use anyhow::{ensure, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;

use super::{
    ffn::Ffn,
    hyper::{HyperConnections, HyperMix},
    indexed_attention::{IndexedAttention, IndexedAttentionState},
    ROUTES, VOCABULARY, WIDTH,
};

/// Intermediate and final activations for a complete Flash block.
pub struct BlockOutput {
    /// Attention output before the first hyper-connection merge.
    pub attention: Vec<f32>,
    /// Hyper-mixed and RMS-normalized input to the FFN.
    pub ffn_input: Vec<f32>,
    /// Routed plus shared FFN output before the final merge.
    pub ffn: Vec<f32>,
    /// Four model-width residual streams for the next layer.
    pub residual: Vec<f32>,
    /// Expert IDs and routed weights in reduction order.
    pub routes: [(usize, f32); ROUTES],
}

/// Outputs for a block using learned indexed attention.
pub struct IndexedBlockOutput {
    /// Complete block activations and expert routes.
    pub activations: BlockOutput,
    /// Compressed attention rows in descending indexer score order.
    pub indexed_rows: Vec<usize>,
}

/// Complete 4:1 indexed Flash block, consuming four residual streams per token.
pub struct IndexedBlock<'a> {
    attention: IndexedAttention<'a>,
    core: LayerCore<'a>,
}

impl<'a> IndexedBlock<'a> {
    /// Bind one layer whose GGUF compression ratio selects indexed attention.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        Ok(Self {
            attention: IndexedAttention::bind(gguf, layer)?,
            core: LayerCore::bind(gguf, layer)?,
        })
    }

    /// Start independent raw and indexed caches for a new sequence.
    pub fn sequence(&self) -> IndexedAttentionState {
        self.attention.sequence()
    }

    /// Run a complete block for one token. Cache state commits after both
    /// hyper-connection merges and expert execution succeed.
    pub fn advance(
        &self,
        state: &mut IndexedAttentionState,
        token_id: u32,
        residual: &[f32],
        device: &dyn Device,
    ) -> Result<IndexedBlockOutput> {
        ensure!(
            u64::from(token_id) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        let prepared = self.core.prepare_attention(residual, device)?;
        let (indexed_rows, activations) =
            self.attention
                .advance_with(state, &prepared.normalized, device, |attention| {
                    self.core.finish(&prepared, token_id, attention, device)
                })?;
        Ok(IndexedBlockOutput {
            activations,
            indexed_rows,
        })
    }
}

pub(super) struct PreparedAttention<'a> {
    residual: &'a [f32],
    mix: HyperMix,
    pub(super) normalized: Vec<f32>,
}

pub(super) struct LayerCore<'a> {
    layer: usize,
    pub(super) hyper: HyperConnections<'a>,
    ffn: Ffn<'a>,
}

impl<'a> LayerCore<'a> {
    pub(super) fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        Ok(Self {
            layer,
            hyper: HyperConnections::bind(gguf, layer)?,
            ffn: Ffn::bind(gguf)?,
        })
    }

    pub(super) fn prepare_attention<'residual>(
        &self,
        residual: &'residual [f32],
        device: &dyn Device,
    ) -> Result<PreparedAttention<'residual>> {
        let mix = self.hyper.mix(device, "attn", residual)?;
        let mut normalized = vec![0.0; WIDTH as usize];
        self.hyper
            .normalize("attn_norm.weight", &mix.input, &mut normalized)?;
        Ok(PreparedAttention {
            residual,
            mix,
            normalized,
        })
    }

    pub(super) fn finish(
        &self,
        prepared: &PreparedAttention<'_>,
        token_id: u32,
        attention: Vec<f32>,
        device: &dyn Device,
    ) -> Result<BlockOutput> {
        let residual = prepared.mix.merge(prepared.residual, &attention);
        let ffn_mix = self.hyper.mix(device, "ffn", &residual)?;
        let mut ffn_input = vec![0.0; WIDTH as usize];
        self.hyper
            .normalize("ffn_norm.weight", &ffn_mix.input, &mut ffn_input)?;
        let ffn = self.ffn.forward(self.layer, token_id, &ffn_input, device)?;
        let residual = ffn_mix.merge(&residual, &ffn.values);
        ensure!(
            residual.iter().all(|x| x.is_finite()),
            "non-finite DeepSeek V4 residual"
        );
        Ok(BlockOutput {
            attention,
            ffn_input,
            ffn: ffn.values,
            residual,
            routes: ffn.routes,
        })
    }
}
