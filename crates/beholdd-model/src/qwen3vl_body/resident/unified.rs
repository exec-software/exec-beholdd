//! One fresh device, two serialized graphs. Allocate all four feature matrices
//! together before encoder scratch so the decoder can reuse the entire tail.
use super::*;
use crate::qwen3vl_vision::DeviceVisionPlan;
use beholdd_backend::hag::native_execution::{
    NativeExecutionConfig, NativeExecutionProfile as Profile, NativeExecutionStats,
    NativeRecordingFootprint,
};

const UNIFIED: Profile = Profile::Qwen3VlMultimodalProbe;

impl ResidentPlan {
    /// One queue for [DeviceVisionPlan::encode_resident] followed by decoder
    /// preparation and [PreparedResident::generate_resident_image_with_scores].
    /// Only the feature allocation survives between the two phases.
    pub fn hag_unified_requirements(
        &self,
        vision: &DeviceVisionPlan<'_>,
    ) -> Result<(NativeExecutionConfig, NativeRecordingFootprint)> {
        let cells = vision.grid_width() * vision.grid_height();
        let features = vision.resident_memory().feature_bytes;
        ensure!(
            self.text.checkpoint == vision.text_checkpoint_id()
                && self.text.layers.len() >= 3
                && features == (4 * 4 * cells * self.shape.dim) as u64,
            "unified vision and text plans require the same paired 8B checkpoint"
        );
        ensure!(
            cells + 2 <= self.capacity,
            "unified KV capacity cannot fit the image span"
        );
        let spec = UNIFIED
            .finite_check_spec()
            .context("missing unified finite checker")?;
        ensure!(
            Some(spec) == Profile::Qwen3VlVisionProbe.finite_check_spec()
                && Some(spec) == Profile::Qwen3VlProbe.finite_check_spec(),
            "unified and split profiles need matching finite checks"
        );
        combine_requirements(
            vision.hag_requirements()?,
            self.hag_requirements()?,
            features,
        )
    }

    /// Cumulative counters for a single fresh request. None ends after encoding,
    /// Some(0) after decoder preparation and Some(n) after n score rows. The
    /// caller retains the four features until after the final snapshot.
    /// Pinned decoder weights become live at Some(0), after encoder retirement.
    pub fn hag_unified_expected(
        &self,
        vision: &DeviceVisionPlan<'_>,
        charge: u64,
        prompt: usize,
        samples: Option<usize>,
    ) -> Result<NativeExecutionStats> {
        let (config, _) = self.hag_unified_requirements(vision)?;
        ensure!(
            charge == config.allocation_bytes_for_profile(UNIFIED)?,
            "wrong unified HAG charge"
        );
        let cells = vision.grid_width() * vision.grid_height();
        let features = vision.resident_memory().feature_bytes;
        let vision_charge = vision
            .hag_requirements()?
            .0
            .allocation_bytes_for_profile(Profile::Qwen3VlVisionProbe)?;
        let text_charge = self
            .hag_requirements()?
            .0
            .allocation_bytes_for_profile(Profile::Qwen3VlProbe)?;
        // Validate prompt bounds even when forecasting only the first phase.
        let text = self.hag_expected_image(text_charge, prompt, cells, samples.unwrap_or(0))?;
        let encoded = vision.hag_expected(vision_charge)?;
        combine_counters(
            encoded,
            samples.map(|_| text),
            charge,
            features,
            if samples.unwrap_or(0) > 0 {
                cells as u64
            } else {
                0
            },
        )
    }
}

type Requirements = (NativeExecutionConfig, NativeRecordingFootprint);

fn combine_requirements(
    (v, a): Requirements,
    (t, b): Requirements,
    features: u64,
) -> Result<Requirements> {
    let tail = v.tensor_capacity_bytes.max(t.tensor_capacity_bytes);
    let config = NativeExecutionConfig {
        weight_capacity_bytes: v.weight_capacity_bytes.max(t.weight_capacity_bytes),
        tensor_capacity_bytes: tail
            .checked_add(features.try_into()?)
            .context("unified tensor arena overflow")?,
        auxiliary_capacity_bytes: v.auxiliary_capacity_bytes.max(t.auxiliary_capacity_bytes),
    };
    config.allocation_bytes_for_profile(UNIFIED)?;
    let recording = NativeRecordingFootprint {
        batches: a.batches.max(b.batches),
        dispatches: a.dispatches.max(b.dispatches),
        weight_allocations: a.weight_allocations.max(b.weight_allocations),
        tensor_allocations: a.tensor_allocations.max(b.tensor_allocations) + 1,
        auxiliary_allocations: a.auxiliary_allocations.max(b.auxiliary_allocations),
        retained_allocation_references: a
            .retained_allocation_references
            .max(b.retained_allocation_references)
            + 1,
        noop_operands: a.noop_operands.max(b.noop_operands),
        max_batch_commands: a.max_batch_commands.max(b.max_batch_commands),
        max_batch_dispatches: a.max_batch_dispatches.max(b.max_batch_dispatches),
    };
    Ok((config, recording))
}

// The split forecasts already include feature readbacks and row uploads.
// Replace those transfers with one zero-initialized allocation and one copy
// dispatch per merged row. The three residual adds borrow their inputs.
fn combine_counters(
    v: NativeExecutionStats,
    text: Option<NativeExecutionStats>,
    charge: u64,
    features: u64,
    copies: u64,
) -> Result<NativeExecutionStats> {
    let t = text.unwrap_or_default();
    let writes = if copies > 0 {
        t.host_write_bytes
            .checked_sub(features)
            .context("missing split feature uploads")?
    } else {
        t.host_write_bytes
    };
    let reads = v
        .host_read_bytes
        .checked_sub(features)
        .context("missing split feature readbacks")?;
    // Both schedules are bounded by the 48×48 patch grid, 8B dimensions
    // and at most 2,048 evaluated positions. Traffic fits in u64.
    Ok(NativeExecutionStats {
        allocation_bytes: charge,
        // Encoder tiles retire before the decoder pins any weights.
        weight_live_bytes: t.weight_live_bytes,
        tensor_live_bytes: features + t.tensor_live_bytes,
        tensor_peak_bytes: features + v.tensor_peak_bytes.max(t.tensor_peak_bytes),
        weight_peak_bytes: v.weight_peak_bytes.max(t.weight_peak_bytes),
        auxiliary_peak_bytes: v.auxiliary_peak_bytes.max(t.auxiliary_peak_bytes),
        uploaded_weight_bytes: v.uploaded_weight_bytes + t.uploaded_weight_bytes,
        host_write_bytes: v.host_write_bytes + features + writes + 4 * copies,
        host_read_bytes: reads + t.host_read_bytes,
        logical_submissions: v.logical_submissions + t.logical_submissions + copies,
        shared_fence_savings: v.shared_fence_savings + t.shared_fence_savings,
        dispatch_count: v.dispatch_count + t.dispatch_count + copies,
        dispatch_attempts: v.dispatch_attempts + t.dispatch_attempts + copies,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3vl_body::tests::checkpoint;
    use crate::qwen3vl_vision::Qwen3VlProjector;

    #[test]
    fn feature_prefix_survives_both_arena_sizes() -> Result<()> {
        let gguf = checkpoint()?;
        let projector = Qwen3VlProjector::for_test(
            gguf.checkpoint_id(),
            gguf.get("output_norm.weight").unwrap(),
        );
        let text = (
            NativeExecutionConfig {
                weight_capacity_bytes: 1_720_320,
                tensor_capacity_bytes: 5_021_460,
                auxiliary_capacity_bytes: 16_388,
            },
            NativeRecordingFootprint {
                batches: 1,
                dispatches: 384,
                weight_allocations: 1,
                tensor_allocations: 4,
                auxiliary_allocations: 2,
                retained_allocation_references: 6,
                max_batch_commands: 1,
                max_batch_dispatches: 384,
                ..Default::default()
            },
        );
        for (w, h) in [(32, 32), (64, 96), (768, 768)] {
            let vision = projector.device_plan(w, h)?;
            let v = vision.hag_requirements()?;
            let features = vision.resident_memory().feature_bytes;
            let (config, footprint) = combine_requirements(v, text, features)?;
            let charge = config.allocation_bytes_for_profile(UNIFIED)?;
            assert_eq!(config.weight_capacity_bytes, 4_718_592);
            assert_eq!(
                u64::from(config.tensor_capacity_bytes),
                features + vision.memory().tensor_bytes.max(5_021_460)
            );
            assert_eq!(
                config.auxiliary_capacity_bytes,
                v.0.auxiliary_capacity_bytes.max(16_388)
            );
            assert_eq!(footprint.tensor_allocations, 5);
            assert_eq!(footprint.max_batch_commands, 32);
            assert_eq!(footprint.max_batch_dispatches, 384);
            assert!(footprint.host_bytes()? > 0);
            let split = vision
                .hag_expected(v.0.allocation_bytes_for_profile(Profile::Qwen3VlVisionProbe)?)?;
            let encoded = combine_counters(split, None, charge, features, 0)?;
            assert_eq!(encoded.tensor_live_bytes, features);
            assert_eq!(
                encoded.tensor_peak_bytes,
                vision.resident_memory().tensor_bytes
            );
            assert_eq!(encoded.host_read_bytes + features, split.host_read_bytes);
            assert_eq!(encoded.host_write_bytes, split.host_write_bytes + features);
            assert_eq!(encoded.allocation_bytes, charge);
            assert!(combine_requirements(v, text, u32::MAX as u64).is_err());
        }
        Ok(())
    }

    #[test]
    fn serialized_cache_uses_the_larger_weight_arena_without_double_counting() -> Result<()> {
        let gguf = checkpoint()?;
        let projector = Qwen3VlProjector::for_test(
            gguf.checkpoint_id(),
            gguf.get("output_norm.weight").unwrap(),
        );
        let plan = projector.device_plan(64, 64)?;
        let vision = plan.hag_requirements()?;
        let v = plan.hag_expected(
            vision
                .0
                .allocation_bytes_for_profile(Profile::Qwen3VlVisionProbe)?,
        )?;
        let features = plan.resident_memory().feature_bytes;
        // The encoder wins for a single retained tile. For three retained
        // tiles, the decoder's packed prefix alone exceeds the vision peak.
        let tile = 1_720_320;
        for tiles in [1, 3] {
            let pinned = tile * tiles;
            let text = (
                NativeExecutionConfig {
                    weight_capacity_bytes: (pinned + tile).try_into()?,
                    ..vision.0
                },
                NativeRecordingFootprint {
                    weight_allocations: tiles + 1,
                    ..vision.1
                },
            );
            let (config, recording) = combine_requirements(vision, text, features)?;
            let charge = config.allocation_bytes_for_profile(UNIFIED)?;
            assert_eq!(recording.weight_allocations, tiles + 1);
            let encoded = combine_counters(v, None, charge, features, 0)?;
            assert_eq!(encoded.weight_live_bytes, 0);
            assert_eq!(encoded.weight_peak_bytes, 4_718_592);
            let t = NativeExecutionStats {
                weight_live_bytes: pinned,
                weight_peak_bytes: pinned,
                uploaded_weight_bytes: pinned,
                host_write_bytes: pinned,
                ..Default::default()
            };
            let ready = combine_counters(v, Some(t), charge, features, 0)?;
            assert_eq!(ready.weight_live_bytes, pinned);
            assert_eq!(ready.weight_peak_bytes, pinned.max(4_718_592));
            assert_eq!(
                ready.uploaded_weight_bytes,
                encoded.uploaded_weight_bytes + pinned
            );
            assert_eq!(ready.host_write_bytes, encoded.host_write_bytes + pinned);
            let running = NativeExecutionStats {
                weight_peak_bytes: pinned + tile,
                uploaded_weight_bytes: pinned + tile,
                host_write_bytes: pinned + tile + features,
                ..t
            };
            let last = combine_counters(v, Some(running), charge, features, 4)?;
            assert_eq!(last.weight_live_bytes, pinned);
            assert_eq!(last.weight_peak_bytes, (pinned + tile).max(4_718_592));
            assert_eq!(
                last.weight_peak_bytes,
                u64::from(config.weight_capacity_bytes)
            );
            assert_eq!(last.host_write_bytes, ready.host_write_bytes + tile + 16);
        }
        Ok(())
    }

    #[test]
    fn feature_copies_are_charged_once_at_prefill() -> Result<()> {
        let gguf = checkpoint()?;
        let projector = Qwen3VlProjector::for_test(
            gguf.checkpoint_id(),
            gguf.get("output_norm.weight").unwrap(),
        );
        let vision = projector.device_plan(64, 64)?;
        let v = vision.hag_expected(
            vision
                .hag_requirements()?
                .0
                .allocation_bytes_for_profile(Profile::Qwen3VlVisionProbe)?,
        )?;
        let features = vision.resident_memory().feature_bytes;
        let ready = NativeExecutionStats {
            tensor_live_bytes: 5_021_460,
            tensor_peak_bytes: 5_021_460,
            host_write_bytes: 6_254_628,
            ..Default::default()
        };
        let prepared = combine_counters(v, Some(ready), 1, features, 0)?;
        assert_eq!(prepared.tensor_live_bytes, 5_283_604);
        assert_eq!(prepared.host_write_bytes, 1_180_301_456);
        assert_eq!(prepared.logical_submissions, v.logical_submissions);
        let last = NativeExecutionStats {
            logical_submissions: 59_814,
            dispatch_count: 115_112,
            dispatch_attempts: 115_112,
            uploaded_weight_bytes: 13_863_849_216,
            host_write_bytes: 13_962_517_024,
            host_read_bytes: 1_579_264,
            ..ready
        };
        let end = combine_counters(v, Some(last), 1, features, 4)?;
        assert_eq!(end.tensor_live_bytes, prepared.tensor_live_bytes);
        assert_eq!(end.tensor_peak_bytes, end.tensor_live_bytes);
        assert_eq!(end.host_read_bytes, 1_673_728);
        assert_eq!(end.host_write_bytes, 15_136_301_724);
        assert_eq!(end.uploaded_weight_bytes, 15_010_393_344);
        assert_eq!(end.logical_submissions, 76_537);
        assert_eq!(end.dispatch_count, 165_579);
        assert_eq!(end.dispatch_attempts, end.dispatch_count);
        assert!(combine_counters(v, None, 1, features, 4).is_err());
        assert!(combine_counters(v, Some(last), 1, v.host_read_bytes + 1, 4).is_err());
        Ok(())
    }
}
