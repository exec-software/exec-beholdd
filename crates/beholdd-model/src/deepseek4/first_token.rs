//! Layer-zero DeepSeek V4 Flash reference starting from token embeddings.

use anyhow::{ensure, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;

use super::{raw_block::RawBlock, weights, HYPER_STREAMS, VOCABULARY, WIDTH};

pub use super::block::BlockOutput as FirstTokenOutput;
pub use super::raw_block::RawBlockState as RawSequence;

/// Reference execution for the first raw-attention block.
pub struct FirstToken<'a> {
    gguf: &'a Gguf,
    block: RawBlock<'a>,
}

impl<'a> FirstToken<'a> {
    /// Check the Flash layout and bind the uncompressed layer-zero block.
    pub fn bind(gguf: &'a Gguf) -> Result<Self> {
        Ok(Self {
            gguf,
            block: RawBlock::bind(gguf, 0)?,
        })
    }

    /// Evaluate the complete layer for a vocabulary token at position zero.
    pub fn forward(&self, token_id: u32, device: &dyn Device) -> Result<FirstTokenOutput> {
        self.advance(&mut self.sequence(), token_id, device)
    }

    /// Start a fresh sequence. A separate state is needed for every sequence.
    pub fn sequence(&self) -> RawSequence {
        self.block.sequence()
    }

    /// Evaluate one embedded token and advance the raw window.
    pub fn advance(
        &self,
        state: &mut RawSequence,
        token_id: u32,
        device: &dyn Device,
    ) -> Result<FirstTokenOutput> {
        ensure!(
            u64::from(token_id) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        let mut embedding = vec![0.0; WIDTH as usize];
        weights::embedding(self.gguf, device, token_id as usize, &mut embedding)?;
        self.block.advance(
            state,
            token_id,
            &embedding.repeat(HYPER_STREAMS as usize),
            device,
        )
    }
}
