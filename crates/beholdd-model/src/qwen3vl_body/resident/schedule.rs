//! Header-only resource planning for the Qwen3VlProbe queue. Payload totals
//! exclude command-buffer transfers and driver-private allocations.
use super::*;
use beholdd_backend::hag::native_execution::{
    NativeExecutionConfig, NativeExecutionProfile, NativeExecutionStats, NativeRecordingFootprint,
};

const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;

impl ResidentPlan {
    /// Capacities and peak simultaneous recordings for this exact graph.
    /// Every recording retires before the next one. A single grouped attention
    /// command lowers to three dispatches per query head and position.
    pub fn hag_requirements(&self) -> Result<(NativeExecutionConfig, NativeRecordingFootprint)> {
        let spec = PROFILE
            .finite_check_spec()
            .context("missing resident HAG finite checker")?;
        self.check_spec(spec)?;
        let memory = self.memory();
        let cache = self.weight_cache();
        let width = self.text.prefill.tokens().min(self.capacity);
        let dispatches = (3 * self.shape.heads * width) as u64;
        let config = NativeExecutionConfig {
            weight_capacity_bytes: memory.packed_bytes.try_into()?,
            tensor_capacity_bytes: memory.tensor_bytes.try_into()?,
            auxiliary_capacity_bytes: self.auxiliary_bytes(self.capacity).try_into()?,
        };
        config.allocation_bytes_for_profile(PROFILE)?;
        let footprint = NativeRecordingFootprint {
            batches: 1,
            dispatches,
            // Each pinned tile retains one allocation. Even with every
            // projection cached, selected embedding rows still stream.
            weight_allocations: cache.body_tiles + cache.head_tiles + 1,
            // Shared scratch, shared KV, norm storage and the status packet.
            tensor_allocations: 4,
            auxiliary_allocations: 2,
            retained_allocation_references: 6,
            max_batch_commands: if self.batch_rows { width as u64 } else { 1 },
            max_batch_dispatches: dispatches,
            ..Default::default()
        };
        Ok((config, footprint))
    }

    fn auxiliary_bytes(&self, end: usize) -> usize {
        // Both weighted RMS and a scaled residual require scratch plus a
        // four-byte scalar. Attention reserves scores, probabilities, up to
        // four alignment bytes and one scale.
        (4 * self.shape.dim + 4).max(12 * end + 8)
    }

    /// Expected cumulative native counters for one fresh request. Sample zero
    /// includes the prepared graph and the initial upload of each pinned
    /// weight tile. Later snapshots cover the prompt and exactly samples - 1
    /// cached evaluations, with the prepared weights still live.
    pub fn hag_expected(
        &self,
        charge: u64,
        prompt: usize,
        samples: usize,
    ) -> Result<NativeExecutionStats> {
        self.expected(charge, prompt, 0, samples)
    }

    /// Cumulative decoder counters for a fresh single-image request. Prompt
    /// length includes both delimiters and every placeholder. Image tokens
    /// count only the merged cells. This excludes the separate encoder.
    pub fn hag_expected_image(
        &self,
        charge: u64,
        prompt: usize,
        image_tokens: usize,
        samples: usize,
    ) -> Result<NativeExecutionStats> {
        use crate::qwen3vl_vision::MAX_MERGED_AXIS;
        ensure!(
            image_tokens > 0
                && image_tokens <= prompt.saturating_sub(2)
                && (1..=MAX_MERGED_AXIS).any(|width| image_tokens.is_multiple_of(width)
                    && image_tokens / width <= MAX_MERGED_AXIS),
            "invalid image grid or missing image delimiters"
        );
        self.expected(charge, prompt, image_tokens, samples)
    }

    fn expected(
        &self,
        charge: u64,
        prompt: usize,
        image_tokens: usize,
        samples: usize,
    ) -> Result<NativeExecutionStats> {
        let (config, _) = self.hag_requirements()?;
        ensure!(
            charge == config.allocation_bytes_for_profile(PROFILE)?,
            "wrong resident HAG charge"
        );
        let evaluated = prompt
            .checked_add(samples.saturating_sub(1))
            .context("resident evaluation length overflow")?;
        ensure!(
            prompt > 0 && evaluated <= self.capacity,
            "invalid resident evaluation length"
        );
        let spec = PROFILE
            .finite_check_spec()
            .context("missing resident HAG finite checker")?;
        let live = u64::from(config.tensor_capacity_bytes);
        let cache = self.weight_cache();
        // Native allocation ranges include four-byte tail alignment. Only
        // logical packed bytes cross the transport at preparation.
        let initial_upload = cache.body_bytes + cache.head_bytes;
        let mut receipt = NativeExecutionStats {
            allocation_bytes: charge,
            weight_live_bytes: cache.allocation_bytes,
            weight_peak_bytes: cache.allocation_bytes,
            uploaded_weight_bytes: initial_upload,
            tensor_live_bytes: live,
            tensor_peak_bytes: live,
            host_write_bytes: live - CHECKER_BYTES
                + self.norm_bytes()
                + spec.initialization_write_bytes
                + initial_upload,
            ..Default::default()
        };
        if samples == 0 {
            return Ok(receipt);
        }
        let s = self.shape;
        let mut remaining = prompt;
        let mut chunks = 0u64;
        let mut attention_bytes = 0u64;
        while remaining > 0 {
            remaining -= chunk_width(remaining, self.text.prefill.tokens());
            chunks += 1;
            attention_bytes += (12 * (prompt - remaining) + 8) as u64;
        }
        for end in prompt + 1..=evaluated {
            chunks += 1;
            attention_bytes += (12 * end + 8) as u64;
        }
        let n = evaluated as u64;
        let samples = samples as u64;
        let layers = self.text.layers.len() as u64;
        let cells = image_tokens as u64;
        let embeddings = n - cells;
        let additions = cells * layers.min(3);
        let d = s.dim as u64;
        let h = s.head_dim as u64;
        let heads = (s.heads + s.kv_heads) as u64;
        let embed = self.text.embedding.row_bytes() as u64;
        let head = self.text.head.geometry();
        let body = self.text.body_cost();
        // Every chunk reuses the pinned body prefix. Only sampling reuses
        // the head. Prepared tiles still record and submit each application.
        let streamed_body = (body.packed_bytes - embed)
            .checked_sub(cache.body_bytes)
            .context("cached body exceeds projection payload")?;
        let streamed_head = head
            .row_range(0..head.rows())?
            .nbytes()
            .checked_sub(cache.head_bytes)
            .context("cached head exceeds vocabulary payload")?;
        let packed = streamed_body * chunks + embeddings * embed + samples * streamed_head;
        let packed_commands = n * body.tiles - cells + samples * self.text.head.tiles() as u64;
        let residual_tiles = self
            .text
            .layers
            .iter()
            .map(|l| {
                l.output.rows().div_ceil(l.output.tile_rows())
                    + l.down.rows().div_ceil(l.down.tile_rows())
            })
            .sum::<usize>() as u64;
        let rms = n * layers * (2 + heads) + samples;
        let rotate = n * layers * heads;
        let swiglu = n * layers * s.ff.div_ceil(SWIGLU_SLICE) as u64;
        // One embedding check per chunk, eight attention and five FFN
        // validations per layer, one check per DeepStack addition and one
        // final normalization per sampled row.
        let checks = chunks * (1 + 13 * layers) + samples + additions;
        let single = packed_commands + rms + rotate + swiglu + additions;
        // The embedding is one lookup per text position. Output and down
        // projections reuse scaled-add scratch, so only Q/K/V and gate/up
        // can share a fence. A scalar append adds one to both n and chunks.
        if self.batch_rows {
            let independent = body.tiles - 1 - residual_tiles;
            receipt.shared_fence_savings = (n - chunks) * independent;
        }
        receipt.logical_submissions = single + chunks * layers + checks * spec.logical_submissions
            - receipt.shared_fence_savings;
        receipt.dispatch_count = single
            + rms
            + n * residual_tiles
            + 3 * n * layers * s.heads as u64
            + checks * spec.physical_dispatches;
        receipt.dispatch_attempts = receipt.dispatch_count;
        // The prompt always includes a text lookup, even for images with
        // every projection pinned, since both delimiters are embeddings.
        receipt.weight_peak_bytes = u64::from(config.weight_capacity_bytes);
        receipt.auxiliary_peak_bytes = self.auxiliary_bytes(evaluated) as u64;
        receipt.uploaded_weight_bytes += packed;
        // Poison the embedding, seven attention destinations, three FFN
        // destinations and the two final projection views. Scaled adds use
        // the previous hidden row as their read/write destination.
        let poison = 4
            * (n * (d + layers * (5 * d + 3 * s.kv() as u64 + 2 * s.ff as u64))
                + samples * (d + s.vocab as u64));
        let rms_workspace = 4 * (n * layers * (2 * d + heads * h) + samples * d + rms);
        let residual_workspace = 4 * n * (2 * d * layers + residual_tiles);
        // Visual cells replace an embedding upload and its dummy scalar
        // with a merged row. Each tap uploads a residual and a unit scale.
        let visual_writes = 4 * ((cells + additions) * d + additions);
        receipt.host_write_bytes += packed
            + poison
            + 4 * (n * h + embeddings)
            + visual_writes
            + rms_workspace
            + residual_workspace
            + attention_bytes * layers
            + 4 * swiglu
            + checks * spec.pending_write_bytes;
        receipt.host_read_bytes = 4 * samples * s.vocab as u64 + checks * spec.status_read_bytes;
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests;
