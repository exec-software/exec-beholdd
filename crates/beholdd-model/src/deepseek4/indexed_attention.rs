//! Incremental float reference for the 4:1 indexed attention block.

use anyhow::{ensure, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;
use beholdd_kernel::vecops;

use super::{
    csa::ROPE,
    indexer::{attend_shared_rows, IndexHistory, LearnedIndexer},
    raw_swa::RawSequence,
    weights, HEADS, HEAD_WIDTH, WIDTH,
};

const N_HEADS: usize = HEADS as usize;
const HEAD: usize = HEAD_WIDTH as usize;
const MODEL: usize = WIDTH as usize;

/// Raw and compressed caches for one sequence in one indexed layer.
pub struct IndexedAttentionState {
    layer: usize,
    raw: RawSequence,
    index: IndexHistory,
}

impl IndexedAttentionState {
    /// Absolute position of the next token.
    pub fn position(&self) -> usize {
        self.raw.position()
    }

    /// Live raw K/V rows. Includes the most recently committed token.
    pub fn raw_rows(&self) -> usize {
        self.raw.cached_rows()
    }

    /// Complete attention/indexer row pairs in the compressed history.
    pub fn compressed_rows(&self) -> usize {
        self.index.visible_rows()
    }
}

/// The projected attention and the indexer's selected row IDs for this token.
pub struct IndexedAttentionOutput {
    /// Model-width attention output before the layer's residual merge.
    pub values: Vec<f32>,
    /// Selected compressed row IDs in descending score order.
    pub selected: Vec<usize>,
}

/// A bound DeepSeek V4 Flash 4:1 attention layer, with real GGUF projections.
pub struct IndexedAttention<'a> {
    gguf: &'a Gguf,
    layer: usize,
    kv_norm: Vec<f32>,
    sinks: Vec<f32>,
    indexer: LearnedIndexer<'a>,
}

impl<'a> IndexedAttention<'a> {
    /// Require a supported indexed layer in a checked Flash checkpoint.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        let indexer = LearnedIndexer::bind(gguf, layer)?;
        let kv_norm =
            weights::float_vector(gguf, &format!("blk.{layer}.attn_kv_a_norm.weight"), HEAD)?;
        let sinks =
            weights::float_vector(gguf, &format!("blk.{layer}.attn_sinks.weight"), N_HEADS)?;
        Ok(Self {
            gguf,
            layer,
            kv_norm,
            sinks,
            indexer,
        })
    }

    /// Create two empty caches for a fresh sequence.
    pub fn sequence(&self) -> IndexedAttentionState {
        IndexedAttentionState {
            layer: self.layer,
            raw: RawSequence::new(self.gguf.checkpoint_id()),
            index: self.indexer.sequence(),
        }
    }

    /// Apply one token's attention to the normalized input.
    ///
    /// The group's last token can read a row it completes. Raw and
    /// compressed caches commit together after output projection succeeds.
    pub fn advance(
        &self,
        state: &mut IndexedAttentionState,
        normalized: &[f32],
        device: &dyn Device,
    ) -> Result<IndexedAttentionOutput> {
        let (selected, values) = self.advance_with(state, normalized, device, Ok)?;
        Ok(IndexedAttentionOutput { values, selected })
    }

    /// Process the output before committing either attention cache.
    pub(super) fn advance_with<T>(
        &self,
        state: &mut IndexedAttentionState,
        normalized: &[f32],
        device: &dyn Device,
        inspect: impl FnOnce(Vec<f32>) -> Result<T>,
    ) -> Result<(Vec<usize>, T)> {
        ensure!(
            state.raw.checkpoint == self.gguf.checkpoint_id() && state.layer == self.layer,
            "DeepSeek V4 attention state belongs to a different checkpoint or layer"
        );
        let position = state.position();
        ensure!(
            position == state.index.position(),
            "DeepSeek V4 attention caches disagree on sequence position"
        );
        ensure!(
            normalized.len() == MODEL && normalized.iter().all(|x| x.is_finite()),
            "expected finite normalized DeepSeek V4 attention input"
        );
        let prefix = format!("blk.{}", self.layer);
        let rank = self.indexer.project_rank(normalized, device)?;
        let epsilon = self.indexer.rms_epsilon();
        let mut query = vec![0.0; N_HEADS * HEAD];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.attn_q_b.weight"),
            0,
            &rank,
            &mut query,
        )?;
        let mut kv = [0.0; HEAD];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.attn_kv.weight"),
            0,
            normalized,
            &mut kv,
        )?;
        let mut current = [0.0; HEAD];
        vecops::rmsnorm(&mut current, &kv, Some(&self.kv_norm), epsilon);

        let mut cos = [0.0; ROPE / 2];
        let mut sin = [0.0; ROPE / 2];
        // Indexed layers use the compressed YaRN frequencies for the raw
        // and compressed paths alike. Keep both caches in the same basis.
        self.indexer.rotary_at(position, &mut cos, &mut sin);
        vecops::rope_apply(&mut current[HEAD - ROPE..], &cos, &sin, false);
        let raw: Vec<&[f32]> = state
            .raw
            .with_current(&current)
            .map(|row| row.as_slice())
            .collect();
        let (selection, inspected) = self.indexer.advance_with(
            &mut state.index,
            normalized,
            device,
            Some(&rank),
            |selected| {
                let mut normalized_head = [0.0; HEAD];
                for (head, &sink) in query.chunks_exact_mut(HEAD).zip(&self.sinks) {
                    vecops::rmsnorm(&mut normalized_head, head, None, epsilon);
                    vecops::rope_apply(&mut normalized_head[HEAD - ROPE..], &cos, &sin, false);
                    attend_shared_rows(&normalized_head, &raw, selected, sink, head)?;
                    vecops::rope_apply(&mut head[HEAD - ROPE..], &cos, &sin, true);
                }
                let output = weights::attention_output(self.gguf, device, self.layer, &query)?;
                inspect(output)
            },
        )?;
        let selected = selection.indices().to_vec();
        state.raw.commit(current);
        Ok((selected, inspected))
    }
}
