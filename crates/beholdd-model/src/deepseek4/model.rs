//! Full 43-layer DeepSeek V4 Flash CPU reference with bounded numeric inputs.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;

use super::{
    block::IndexedBlock,
    dense_attention::DenseAttentionState,
    dense_block::DenseBlock,
    head::OutputHead,
    indexed_attention::IndexedAttentionState,
    raw_block::{RawBlock, RawBlockState},
    weights, AttentionKind, DeepSeek4Layout, HYPER_STREAMS, VOCABULARY, WIDTH,
};

/// Maximum number of positions evaluated by this diagnostic sequence.
pub const MAX_POSITIONS: usize = 4;

/// Position and visible cache row counts for one decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerCache {
    /// The decoder layer's attention variant.
    pub kind: AttentionKind,
    /// Absolute position of the next input to this layer.
    pub position: usize,
    /// Visible raw key/value rows.
    pub raw_rows: usize,
    /// Published compressed key/value rows, when applicable.
    pub compressed_rows: usize,
}

enum Layer<'a> {
    Raw(RawBlock<'a>, RawBlockState),
    Indexed(IndexedBlock<'a>, IndexedAttentionState),
    Dense(DenseBlock<'a>, DenseAttentionState),
}

impl<'a> Layer<'a> {
    fn bind(gguf: &'a Gguf, index: usize, kind: AttentionKind) -> Result<Self> {
        Ok(match kind {
            AttentionKind::Window => {
                let block = RawBlock::bind(gguf, index)?;
                let state = block.sequence();
                Self::Raw(block, state)
            }
            AttentionKind::Indexed => {
                let block = IndexedBlock::bind(gguf, index)?;
                let state = block.sequence();
                Self::Indexed(block, state)
            }
            AttentionKind::Compressed => {
                let block = DenseBlock::bind(gguf, index)?;
                let state = block.sequence();
                Self::Dense(block, state)
            }
        })
    }

    fn cache(&self) -> LayerCache {
        let (kind, position, raw_rows, compressed_rows) = match self {
            Self::Raw(_, state) => (
                AttentionKind::Window,
                state.position(),
                state.cached_rows(),
                0,
            ),
            Self::Indexed(_, state) => (
                AttentionKind::Indexed,
                state.position(),
                state.raw_rows(),
                state.compressed_rows(),
            ),
            Self::Dense(_, state) => (
                AttentionKind::Compressed,
                state.position(),
                state.raw_rows(),
                state.compressed_rows(),
            ),
        };
        LayerCache {
            kind,
            position,
            raw_rows,
            compressed_rows,
        }
    }

    fn advance(&mut self, token: u32, residual: &[f32], device: &dyn Device) -> Result<Vec<f32>> {
        Ok(match self {
            Self::Raw(block, state) => block.advance(state, token, residual, device)?.residual,
            Self::Indexed(block, state) => {
                block
                    .advance(state, token, residual, device)?
                    .activations
                    .residual
            }
            Self::Dense(block, state) => block.advance(state, token, residual, device)?.residual,
        })
    }
}

struct Cursor {
    capacity: usize,
    position: usize,
    retired: bool,
}

impl Cursor {
    fn new(capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_POSITIONS).contains(&capacity),
            "DeepSeek V4 reference supports 1 to {MAX_POSITIONS} positions"
        );
        Ok(Self {
            capacity,
            position: 0,
            retired: false,
        })
    }

    fn admit(&self, token: u32) -> Result<()> {
        ensure!(
            !self.retired,
            "DeepSeek V4 sequence was retired after a partial decoder failure"
        );
        ensure!(
            self.position < self.capacity,
            "DeepSeek V4 sequence reached its position limit"
        );
        ensure!(
            u64::from(token) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        Ok(())
    }

    fn update<T>(&mut self, evaluate: impl FnOnce(usize) -> Result<T>) -> Result<T> {
        // A later layer or the head can fail after earlier layers committed.
        // No rollback is available across layers. Keep this sequence retired
        // unless the full position and vocabulary projection succeed.
        self.retired = true;
        let result = evaluate(self.position)?;
        self.position += 1;
        self.retired = false;
        Ok(result)
    }
}

/// Reference decoder state, bound to one checkpoint and one bounded sequence.
pub struct ReferenceSequence<'a> {
    gguf: &'a Gguf,
    layers: Vec<Layer<'a>>,
    head: OutputHead<'a>,
    cursor: Cursor,
}

impl<'a> ReferenceSequence<'a> {
    /// Bind all 43 serving layers, their cache variants, and the vocabulary head.
    /// Decode and expert matrices stream at evaluation time. Layer-specific
    /// compressor projections and compact gains are bound by their layer.
    pub fn bind(gguf: &'a Gguf, capacity: usize) -> Result<Self> {
        let cursor = Cursor::new(capacity)?;
        let layout = DeepSeek4Layout::bind(gguf)?;
        ensure!(
            capacity as u64 <= layout.context,
            "DeepSeek V4 reference exceeds checkpoint context"
        );
        let layers = layout
            .attention
            .into_iter()
            .enumerate()
            .map(|(index, kind)| {
                Layer::bind(gguf, index, kind)
                    .with_context(|| format!("binding DeepSeek V4 layer {index}"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            gguf,
            layers,
            head: OutputHead::bind(gguf)?,
            cursor,
        })
    }

    /// The number of completed positions, including their vocabulary projection.
    pub fn position(&self) -> usize {
        self.cursor.position
    }

    /// Whether an evaluation failed after it began to update model state.
    pub fn is_retired(&self) -> bool {
        self.cursor.retired
    }

    /// Cache row counts in model layer order.
    pub fn layer_caches(&self) -> impl ExactSizeIterator<Item = LayerCache> + '_ {
        self.layers.iter().map(Layer::cache)
    }

    /// Append one vocabulary token and produce full raw logits for that position.
    /// Invalid tokens and exhausted capacity are rejected before checkpoint I/O.
    pub fn advance(&mut self, token: u32, device: &dyn Device) -> Result<Vec<f32>> {
        self.cursor.admit(token)?;
        let mut embedding = vec![0.0; WIDTH as usize];
        weights::embedding(self.gguf, device, token as usize, &mut embedding)
            .context("reading DeepSeek V4 token embedding")?;
        let mut residual = embedding.repeat(HYPER_STREAMS as usize);
        self.cursor.update(|position| {
            for (index, layer) in self.layers.iter_mut().enumerate() {
                let before = layer.cache();
                ensure!(
                    before.position == position,
                    "DeepSeek V4 layer {index} cursor is out of sync"
                );
                residual = layer.advance(token, &residual, device).with_context(|| {
                    format!("executing DeepSeek V4 layer {index} at position {position}")
                })?;
                let after = layer.cache();
                let expected_compressed = match after.kind {
                    AttentionKind::Window => 0,
                    AttentionKind::Indexed => (position + 1) / 4,
                    AttentionKind::Compressed => (position + 1) / 128,
                };
                ensure!(
                    after.position == position + 1
                        && after.raw_rows == position + 1
                        && after.compressed_rows == expected_compressed,
                    "DeepSeek V4 layer {index} did not commit the expected cache rows"
                );
            }
            self.head.logits(&residual, device).with_context(|| {
                format!("projecting DeepSeek V4 vocabulary at position {position}")
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admission_rejects_invalid_limits_and_tokens_without_advancing() -> Result<()> {
        assert!(Cursor::new(0).is_err());
        assert!(Cursor::new(MAX_POSITIONS + 1).is_err());
        let mut cursor = Cursor::new(1)?;
        assert!(cursor.admit(VOCABULARY as u32).is_err());
        assert_eq!(cursor.position, 0);
        cursor.admit(VOCABULARY as u32 - 1)?;
        cursor.update(|position| {
            assert_eq!(position, 0);
            Ok(())
        })?;
        assert_eq!(cursor.position, 1);
        assert!(!cursor.retired);
        assert!(cursor.admit(0).is_err());
        Ok(())
    }

    #[test]
    fn failed_decoder_position_retires_a_partly_advanced_sequence() -> Result<()> {
        let mut cursor = Cursor::new(MAX_POSITIONS)?;
        cursor.admit(0)?;
        cursor.update(|_| Ok(()))?;
        let mut layer_positions = [1, 1];
        let result: Result<()> = cursor.update(|position| {
            assert_eq!(position, 1);
            layer_positions[0] += 1;
            Err(anyhow::anyhow!("injected second-layer error"))
        });
        assert!(result.is_err());
        assert_eq!(layer_positions, [2, 1]);
        assert_eq!(cursor.position, 1);
        assert!(cursor.retired);
        assert!(cursor.admit(0).is_err());
        Ok(())
    }
}
