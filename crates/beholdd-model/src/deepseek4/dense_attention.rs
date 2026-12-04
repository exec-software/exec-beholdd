//! Incremental dense attention in the DeepSeek V4 Flash 128:1 layers.

use anyhow::{ensure, Result};
use beholdd_backend::Device;
use beholdd_format::Gguf;
use beholdd_kernel::vecops;

use super::{
    hca::{DenseCompressor, DenseRow, DenseState},
    raw_swa::RawSequence,
    weights, HEADS, HEAD_WIDTH, QUERY_RANK, WIDTH,
};

const HEAD: usize = HEAD_WIDTH as usize;
const N_HEADS: usize = HEADS as usize;
const ROPE: usize = 64;

/// Raw window and disjoint compressed history for a dense layer and sequence.
pub struct DenseAttentionState {
    layer: usize,
    raw: RawSequence,
    compressor: DenseState,
    compressed: Vec<DenseRow>,
}

impl DenseAttentionState {
    /// Absolute position of the next token.
    pub fn position(&self) -> usize {
        self.raw.position()
    }

    /// Number of live raw key/value rows.
    pub fn raw_rows(&self) -> usize {
        self.raw.cached_rows()
    }

    /// Number of completed 128-token groups visible to attention.
    pub fn compressed_rows(&self) -> usize {
        self.compressed.len()
    }
}

/// CPU reference for one actual dense compressed layer of a Flash checkpoint.
pub struct DenseAttention<'a> {
    gguf: &'a Gguf,
    layer: usize,
    rank_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    sinks: Vec<f32>,
    compressor: DenseCompressor,
}

impl<'a> DenseAttention<'a> {
    /// Bind the compressor and the learned gain and sink values of a 128:1 layer.
    pub fn bind(gguf: &'a Gguf, layer: usize) -> Result<Self> {
        Ok(Self {
            gguf,
            layer,
            compressor: DenseCompressor::bind(gguf, layer)?,
            rank_norm: weights::float_vector(
                gguf,
                &format!("blk.{layer}.attn_q_a_norm.weight"),
                QUERY_RANK as usize,
            )?,
            kv_norm: weights::float_vector(
                gguf,
                &format!("blk.{layer}.attn_kv_a_norm.weight"),
                HEAD,
            )?,
            sinks: weights::float_vector(gguf, &format!("blk.{layer}.attn_sinks.weight"), N_HEADS)?,
        })
    }

    /// Start a sequence with empty raw and compressed caches.
    pub fn sequence(&self) -> DenseAttentionState {
        DenseAttentionState {
            layer: self.layer,
            raw: RawSequence::new(self.gguf.checkpoint_id()),
            compressor: self.compressor.sequence(),
            compressed: Vec::new(),
        }
    }

    /// Apply one token's attention to the normalized layer input.
    pub fn advance(
        &self,
        state: &mut DenseAttentionState,
        normalized: &[f32],
        device: &dyn Device,
    ) -> Result<Vec<f32>> {
        self.advance_with(state, normalized, device, Ok)
    }

    /// Use the projected attention in downstream layer work before committing
    /// all caches. Failure leaves the caller free to retry the same token.
    pub fn advance_with<T>(
        &self,
        state: &mut DenseAttentionState,
        normalized: &[f32],
        device: &dyn Device,
        finish: impl FnOnce(Vec<f32>) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            state.raw.checkpoint == self.gguf.checkpoint_id() && state.layer == self.layer,
            "dense attention state belongs to another checkpoint or layer"
        );
        let position = state.position();
        ensure!(
            position == state.compressor.position()
                && state.compressed_rows() == state.compressor.visible_rows(),
            "dense attention caches disagree on the sequence position"
        );
        ensure!(
            normalized.len() == WIDTH as usize && normalized.iter().all(|x| x.is_finite()),
            "expected finite normalized DeepSeek V4 attention input"
        );

        let prefix = format!("blk.{}", self.layer);
        let epsilon = self.compressor.rms_epsilon();
        let mut rank = [0.0; QUERY_RANK as usize];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.attn_q_a.weight"),
            0,
            normalized,
            &mut rank,
        )?;
        let mut normalized_rank = [0.0; QUERY_RANK as usize];
        vecops::rmsnorm(&mut normalized_rank, &rank, Some(&self.rank_norm), epsilon);
        let mut query = vec![0.0; N_HEADS * HEAD];
        weights::multiply(
            self.gguf,
            device,
            &format!("{prefix}.attn_q_b.weight"),
            0,
            &normalized_rank,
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
        self.compressor.rotary_at(position, &mut cos, &mut sin);
        vecops::rope_apply(&mut current[HEAD - ROPE..], &cos, &sin, false);
        let (newest, output) =
            self.compressor
                .advance_with(&mut state.compressor, normalized, device, |newest| {
                    let rows = state
                        .raw
                        .with_current(&current)
                        .map(|row| row.as_slice())
                        .chain(
                            state
                                .compressed
                                .iter()
                                .chain(newest)
                                .map(|row| row.kv.as_slice()),
                        );
                    let mut normalized_head = [0.0; HEAD];
                    for (head, &sink) in query.chunks_exact_mut(HEAD).zip(&self.sinks) {
                        vecops::rmsnorm(&mut normalized_head, head, None, epsilon);
                        vecops::rope_apply(&mut normalized_head[HEAD - ROPE..], &cos, &sin, false);
                        attend_dense(&normalized_head, rows.clone(), sink, head)?;
                        vecops::rope_apply(&mut head[HEAD - ROPE..], &cos, &sin, true);
                    }
                    let values = weights::attention_output(self.gguf, device, self.layer, &query)?;
                    finish(values)
                })?;
        if let Some(row) = newest {
            state.compressed.push(row);
        }
        state.raw.commit(current);
        Ok(output)
    }
}

fn attend_dense<'a>(
    query: &[f32; HEAD],
    rows: impl Iterator<Item = &'a [f32]>,
    sink: f32,
    out: &mut [f32],
) -> Result<()> {
    let scale = 1.0 / (HEAD as f32).sqrt();
    // The zero-valued sink starts the same denominator as all data rows.
    let mut max = sink;
    let mut sum = 1.0;
    out.fill(0.0);
    for row in rows {
        let score = query.iter().zip(row).map(|(q, k)| q * k).sum::<f32>() * scale;
        ensure!(score.is_finite(), "nonfinite dense attention logit");
        let (previous, weight) = if score > max {
            let previous = (max - score).exp();
            max = score;
            (previous, 1.0)
        } else {
            (1.0, (score - max).exp())
        };
        sum = previous * sum + weight;
        for (out, &value) in out.iter_mut().zip(row) {
            *out = previous * *out + weight * value;
        }
    }
    let normalizer = sum.recip();
    for value in &mut *out {
        *value *= normalizer;
    }
    ensure!(
        out.iter().all(|value| value.is_finite()),
        "nonfinite dense attention head"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_reduction_retains_rows_beyond_indexed_limit_and_shares_sink() {
        let mut query = [0.0; HEAD];
        query[0] = (HEAD as f32).sqrt();
        let mut raw = [0.0; HEAD];
        raw[1] = 3.0;
        let mut compressed = [0.0; HEAD];
        compressed[0] = 2.0;
        compressed[1] = 4.0;
        let suffix = std::iter::repeat_n(compressed.as_slice(), 513);
        let mut out = [0.0; HEAD];
        attend_dense(
            &query,
            std::iter::once(raw.as_slice()).chain(suffix),
            1.0,
            &mut out,
        )
        .unwrap();
        let weight = 513.0 * 2.0_f64.exp();
        let expected = (3.0 + 4.0 * weight) / (1.0 + 1.0_f64.exp() + weight);
        assert!((f64::from(out[1]) - expected).abs() < 1e-6);
    }
}
