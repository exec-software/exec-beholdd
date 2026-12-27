//! Position-major attention for one resident prompt chunk or decode row.
//! Only the new KV suffix is writable. The caller commits its position after
//! the whole chunk succeeds, so a failed layer cannot expose a partial prefix.

use super::*;
use beholdd_backend::IncrementalAttentionConfig;
use std::ops::Range;

// Offsets are relative to one layer's key or value view, not the backing
// tensor. The same range selects both suffixes and bounds both visible views.
fn cache_window(
    start: usize,
    rows: usize,
    stride: usize,
    capacity_elements: usize,
) -> Result<(usize, Range<usize>)> {
    ensure!(
        matches!(rows, 1 | 2 | 4) && stride > 0 && capacity_elements.is_multiple_of(stride),
        "invalid resident attention chunk or KV geometry"
    );
    let end = start
        .checked_add(rows)
        .context("attention position overflow")?;
    ensure!(
        end <= capacity_elements / stride,
        "resident KV capacity exceeded"
    );
    Ok((end, start * stride..end * stride))
}

impl Run<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &mut self,
        plan: &LayerPlan,
        rows: usize,
        start: usize,
        keys: &F32TensorView,
        values: &F32TensorView,
        weights: &Norms,
        rope: &[(F32TensorView, F32TensorView)],
    ) -> Result<()> {
        let s = self.shape;
        let scratch = self.scratch;
        ensure!(
            s.dim > 0
                && s.kv_heads > 0
                && s.heads.is_multiple_of(s.kv_heads)
                && s.heads.checked_mul(s.head_dim) == Some(s.dim)
                && s.head_dim.is_multiple_of(2)
                && keys.len() == values.len()
                && !keys.overlaps(values),
            "invalid resident grouped-query attention layout"
        );
        let stride = s.kv_heads * s.head_dim;
        let (end, suffix) = cache_window(start, rows, stride, keys.len())?;
        ensure!(
            rope.len() == rows
                && rope
                    .iter()
                    .all(|(cos, sin)| cos.len() == s.head_dim / 2 && sin.len() == s.head_dim / 2),
            "invalid chunk-local rotary coefficients"
        );
        let len = rows
            .checked_mul(s.dim)
            .context("attention chunk size overflow")?;
        let hidden = scratch.hidden.view(0, len)?;
        let norm = scratch.norm.view(0, len)?;
        let raw_q = scratch.raw_q.view(0, len)?;
        let raw_k = scratch.raw_k.view(0, suffix.len())?;
        let query = scratch.query.view(0, len)?;
        let attended = scratch.attended.view(0, len)?;
        let new_keys = keys.view(suffix.start, suffix.len())?;
        let new_values = values.view(suffix.start, suffix.len())?;

        self.poison(&norm)?;
        for row in 0..rows {
            let offset = row * s.dim;
            self.normalize(
                &norm.view(offset, s.dim)?,
                &hidden.view(offset, s.dim)?,
                &weights.attn,
            )?;
        }
        self.check(&norm)?;

        // V requires no per-head transform. Stream it directly into this
        // layer's append range, sharing each packed tile across the chunk.
        for (matrix, output, role) in [
            (&plan.q, &raw_q, "query"),
            (&plan.k, &raw_k, "key"),
            (&plan.v, &new_values, "value"),
        ] {
            self.poison(output)?;
            self.project(matrix, &norm, output, rows, LinearMode::Overwrite)
                .with_context(|| format!("projecting resident {role}"))?;
            self.check(output)?;
        }

        // Weighted RMS needs distinct source and destination views. Rotate
        // the normalized head in place, writing K directly into the cache.
        for (raw, output, heads, weight) in [
            (&raw_q, &query, s.heads, &weights.q),
            (&raw_k, &new_keys, s.kv_heads, &weights.k),
        ] {
            self.poison(output)?;
            let grouped = if self.batch_heads {
                heads / HEAD_BATCH * HEAD_BATCH
            } else {
                0
            };
            for (row, coefficients) in rope.iter().enumerate() {
                // Neither the normalization weight nor the rotary table may
                // change within a group. Finish weighting before any RoPE
                // reads its destination, including for a nonzero KV suffix.
                for head in (0..grouped).step_by(HEAD_BATCH) {
                    let offset = (row * heads + head) * s.head_dim;
                    let len = HEAD_BATCH * s.head_dim;
                    let dst = output.view(offset, len)?;
                    let commands = CommandList::independent_rmsnorm_rows(
                        &dst,
                        &raw.view(offset, len)?,
                        weight,
                        s.eps,
                    )?;
                    self.submit(&commands)?;
                    drop(commands);
                    for i in 0..HEAD_BATCH {
                        self.rotate(&dst.view(i * s.head_dim, s.head_dim)?, coefficients)?;
                    }
                }
                for head in grouped..heads {
                    let offset = (row * heads + head) * s.head_dim;
                    let dst = output.view(offset, s.head_dim)?;
                    self.normalize(&dst, &raw.view(offset, s.head_dim)?, weight)?;
                    self.rotate(&dst, coefficients)?;
                }
            }
            self.check(output)?;
        }

        self.poison(&attended)?;
        let mut commands = CommandList::new();
        commands.incremental_causal_attention(
            &attended,
            &query,
            &keys.view(0, suffix.end)?,
            &values.view(0, suffix.end)?,
            IncrementalAttentionConfig {
                n_query_positions: rows,
                query_start: start,
                n_kv_positions: end,
                n_heads: s.heads,
                n_kv_heads: s.kv_heads,
                head_dim: s.head_dim,
                scale: (s.head_dim as f32).sqrt().recip(),
            },
        )?;
        self.submit(&commands)?;
        drop(commands);
        self.check(&attended)?;

        // Hidden still holds the residual. Overwriting it with a sentinel
        // here would destroy an input to the scaled add.
        self.project(
            &plan.output,
            &attended,
            &hidden,
            rows,
            LinearMode::ScaledAdd { scale: 1.0 },
        )?;
        self.check(&hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_tail_and_decode_append_only_to_the_new_suffix() -> Result<()> {
        let capacity = 10 * 1024;
        for (start, rows, end) in [(0, 4, 4), (4, 2, 6), (6, 1, 7), (7, 1, 8)] {
            let (visible, suffix) = cache_window(start, rows, 1024, capacity)?;
            assert_eq!(visible, end);
            assert_eq!(suffix, start * 1024..end * 1024);
            assert!(suffix.end < capacity);
        }
        assert_eq!(cache_window(8, 2, 1024, capacity)?, (10, 8192..10240));
        assert!(cache_window(9, 2, 1024, capacity).is_err());
        assert!(cache_window(0, 3, 1024, capacity).is_err());
        assert!(cache_window(0, 1, 1024, capacity - 1).is_err());
        assert!(cache_window(0, 1, 0, capacity).is_err());
        assert!(cache_window(usize::MAX, 1, 1, usize::MAX).is_err());
        Ok(())
    }
}
