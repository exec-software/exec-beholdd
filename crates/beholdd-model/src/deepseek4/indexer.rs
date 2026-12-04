//! Learned causal selector for DeepSeek V4 Flash's 4:1 indexed attention.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;
use beholdd_kernel::vecops;

use super::{
    csa::{IndexedCompressor, IndexedRow, IndexedState, ROPE},
    ops::select_indexed_rows,
    weights, HEADS, HEAD_WIDTH, INDEX_TOP_K, INDEX_WIDTH, QUERY_RANK, WINDOW,
};

const N_HEADS: usize = HEADS as usize;
const WIDTH: usize = INDEX_WIDTH as usize;
const KV_WIDTH: usize = HEAD_WIDTH as usize;
const RANK: usize = QUERY_RANK as usize;
const RAW_WINDOW: usize = WINDOW as usize;
const MAX_ATTENTION_ROWS: usize = RAW_WINDOW + INDEX_TOP_K;

/// Persistent 4:1 history for a single layer and sequence.
pub struct IndexHistory {
    compressor: IndexedState,
    rows: Vec<IndexedRow>,
}

impl IndexHistory {
    /// Absolute position of the next layer input.
    pub fn position(&self) -> usize {
        self.compressor.position()
    }

    /// Number of complete compressed groups in the history.
    pub fn visible_rows(&self) -> usize {
        self.rows.len()
    }
}

/// Selection for one token, borrowing its history to prevent stale lookups.
pub struct Selection<'a> {
    indices: Vec<usize>,
    /// Learned scores in chronological row order.
    pub scores: Vec<f32>,
    rows: &'a [IndexedRow],
}

impl Selection<'_> {
    /// Compressed row IDs in descending rank, with deterministic index tie-breaks.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// Selected shared K/V rows in chronological order, as used by the attention mask.
    pub fn selected_kv(&self) -> impl Iterator<Item = &[f32]> {
        selected_kv(&self.indices, self.rows, None).into_iter()
    }
}

fn selected_kv<'a>(
    indices: &[usize],
    rows: &'a [IndexedRow],
    pending: Option<&'a IndexedRow>,
) -> Vec<&'a [f32]> {
    // Use physical cache order for the attention reduction, independent of scoring rank.
    let mut chronological = indices.to_vec();
    chronological.sort_unstable();
    chronological
        .into_iter()
        .map(|index| {
            if index == rows.len() {
                pending
                    .expect("the indexed row was scored before selection")
                    .kv
                    .as_slice()
            } else {
                rows[index].kv.as_slice()
            }
        })
        .collect()
}

/// Real checkpoint compressor and learned query/head projections for one indexed layer.
pub struct LearnedIndexer<'a> {
    gguf: &'a Gguf,
    layer: usize,
    compressor: IndexedCompressor<'a>,
    query_norm: Vec<f32>,
}

impl<'a> LearnedIndexer<'a> {
    /// Bind one of this checkpoint's indexed layers.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        Ok(Self {
            gguf,
            layer,
            compressor: IndexedCompressor::bind(gguf, layer)?,
            query_norm: weights::float_vector(
                gguf,
                &format!("blk.{layer}.attn_q_a_norm.weight"),
                RANK,
            )?,
        })
    }

    /// Start independent compression and indexing state for one sequence.
    pub fn sequence(&self) -> IndexHistory {
        IndexHistory {
            compressor: self.compressor.sequence(),
            rows: Vec::new(),
        }
    }

    /// Finish any group closed by this token, score the causal prefix, and select up to 512 rows.
    ///
    /// The input is the layer's normalized attention input. Current-token
    /// completion participates in selection. A failed projection or score
    /// leaves the cursor and row history intact.
    pub fn advance<'state>(
        &self,
        history: &'state mut IndexHistory,
        input: &[f32],
        device: &dyn Device,
    ) -> Result<Selection<'state>> {
        self.advance_with(history, input, device, None, |_| Ok(()))
            .map(|(selection, ())| selection)
    }

    /// The inspector sees current-token completion before cache commit.
    pub(super) fn advance_with<'state, T>(
        &self,
        history: &'state mut IndexHistory,
        input: &[f32],
        device: &dyn Device,
        rank: Option<&[f32; RANK]>,
        inspect: impl FnOnce(&[&[f32]]) -> Result<T>,
    ) -> Result<(Selection<'state>, T)> {
        let position = history.position();
        let rows = &mut history.rows;
        let (completed, (scores, indices, result)) =
            self.compressor
                .advance_with(&mut history.compressor, input, device, |current| {
                    if rows.is_empty() && current.is_none() {
                        return Ok((Vec::new(), Vec::new(), inspect(&[])?));
                    }
                    let generated;
                    let rank = match rank {
                        Some(rank) => rank,
                        None => {
                            generated = self.project_rank(input, device)?;
                            &generated
                        }
                    };
                    let (query, head_weights) =
                        self.project_query(position, input, rank, device)?;
                    if current.is_some() {
                        rows.try_reserve(1)
                            .context("reserving an indexed DeepSeek V4 cache row")?;
                    }
                    let scores = rows
                        .iter()
                        .chain(current)
                        .map(|row| score_row(&query, &head_weights, &row.index_key))
                        .collect::<Result<Vec<_>>>()?;
                    let indices = select_indexed_rows(&scores, scores.len())?;
                    let result = inspect(&selected_kv(&indices, rows, current))?;
                    Ok((scores, indices, result))
                })?;
        if let Some(row) = completed {
            rows.push(row);
        }
        Ok((
            Selection {
                indices,
                scores,
                rows,
            },
            result,
        ))
    }

    pub(super) fn project_rank(&self, input: &[f32], device: &dyn Device) -> Result<[f32; RANK]> {
        let mut rank = [0.0; RANK];
        let prefix = format!("blk.{}", self.layer);
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.attn_q_a.weight"),
            0,
            input,
            &mut rank,
        )?;
        let mut normalized = [0.0; RANK];
        vecops::rmsnorm(
            &mut normalized,
            &rank,
            Some(&self.query_norm),
            self.compressor.rms_epsilon(),
        );
        Ok(normalized)
    }

    pub(super) fn rotary_at(&self, position: usize, cos: &mut [f32], sin: &mut [f32]) {
        self.compressor.rotary_at(position, cos, sin);
    }

    pub(super) fn rms_epsilon(&self) -> f32 {
        self.compressor.rms_epsilon()
    }

    fn project_query(
        &self,
        position: usize,
        input: &[f32],
        normalized_rank: &[f32; RANK],
        device: &dyn Device,
    ) -> Result<(Vec<f32>, [f32; N_HEADS])> {
        let prefix = format!("blk.{}", self.layer);
        let mut query = vec![0.0; N_HEADS * WIDTH];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.indexer.attn_q_b.weight"),
            0,
            normalized_rank,
            &mut query,
        )?;
        let mut cos = [0.0; ROPE / 2];
        let mut sin = [0.0; ROPE / 2];
        self.compressor.rotary_at(position, &mut cos, &mut sin);
        for head in query.chunks_exact_mut(WIDTH) {
            vecops::rope_apply(&mut head[WIDTH - ROPE..], &cos, &sin, false);
        }
        // The reference rotates both query and key with the same orthonormal
        // Hadamard for quantized storage. Float scoring is in the original basis.
        let mut head_weights = [0.0; N_HEADS];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.indexer.proj.weight"),
            0,
            input,
            &mut head_weights,
        )?;
        let scale = 1.0 / ((N_HEADS * WIDTH) as f32).sqrt();
        for weight in &mut head_weights {
            *weight *= scale;
        }
        Ok((query, head_weights))
    }
}

fn score_row(query: &[f32], head_weights: &[f32; N_HEADS], key: &[f32]) -> Result<f32> {
    let mut score = 0.0;
    for (head, &weight) in query.chunks_exact(WIDTH).zip(head_weights) {
        let affinity: f32 = head.iter().zip(key).map(|(q, k)| q * k).sum();
        ensure!(
            affinity.is_finite(),
            "non-finite DeepSeek V4 indexer affinity"
        );
        score += weight * affinity.max(0.0);
    }
    ensure!(score.is_finite(), "non-finite DeepSeek V4 indexer score");
    Ok(score)
}

/// One head of joint attention over a causal raw window and selected compressed rows.
///
/// Rows supply both key and value in the same f32 rotary basis as the query.
/// The learned sink is a logit for a zero value and shares the same softmax.
/// The caller applies inverse tail RoPE before the grouped output projection.
pub fn attend_shared_rows(
    query: &[f32],
    raw: &[&[f32]],
    selected: &[&[f32]],
    sink: f32,
    out: &mut [f32],
) -> Result<()> {
    ensure!(
        query.len() == KV_WIDTH
            && out.len() == KV_WIDTH
            && sink.is_finite()
            && query.iter().all(|q| q.is_finite()),
        "invalid DeepSeek V4 attention head shape or value"
    );
    ensure!(
        raw.len() <= RAW_WINDOW && selected.len() <= INDEX_TOP_K,
        "DeepSeek V4 attention rows exceed their bounds"
    );
    let rows = raw.iter().chain(selected);
    let factor = 1.0 / (KV_WIDTH as f32).sqrt();
    let mut logits = [0.0; MAX_ATTENTION_ROWS + 1];
    let count = raw.len() + selected.len();
    for (logit, row) in logits.iter_mut().zip(rows.clone()) {
        ensure!(row.len() == KV_WIDTH, "invalid DeepSeek V4 K/V width");
        *logit = query
            .iter()
            .zip(row.iter())
            .map(|(q, k)| q * k)
            .sum::<f32>()
            * factor;
        ensure!(logit.is_finite(), "non-finite DeepSeek V4 attention logit");
    }
    logits[count] = sink;
    vecops::softmax(&mut logits[..=count]);
    out.fill(0.0);
    for (row, weight) in rows.zip(&logits[..count]) {
        for (value, component) in out.iter_mut().zip(row.iter()) {
            *value += component * weight;
        }
    }
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "non-finite DeepSeek V4 attention output"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_compressed_and_sink_share_one_denominator() {
        let mut query = [0.0; KV_WIDTH];
        query[0] = (KV_WIDTH as f32).sqrt();
        let mut raw = [0.0; KV_WIDTH];
        raw[1] = 3.0;
        let mut compressed = [0.0; KV_WIDTH];
        compressed[0] = 2.0;
        compressed[1] = 4.0;
        let mut output = [0.0; KV_WIDTH];
        attend_shared_rows(&query, &[&raw], &[&compressed], 1.0, &mut output).unwrap();
        let denominator = 1.0 + 1.0f64.exp() + 2.0f64.exp();
        assert!((f64::from(output[1]) - (3.0 + 4.0 * 2.0f64.exp()) / denominator).abs() < 8e-7);
        assert!(attend_shared_rows(&query, &[&[]], &[], 0.0, &mut output).is_err());
    }
}
