//! Keep the four merger outputs alive on one queue until both score rows
//! have been checked. Only finite-status packets and scores may come back.
use super::*;
use beholdd_backend::hag::native_execution::NativeExecutionConfig;
use beholdd_memory::WeightSource;
use beholdd_model::qwen3vl_vision::DeviceVisionPlan;
use resident::{Image, Target};

const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlMultimodalProbe;
const TENSORS: u64 = MEMORY.tensor_bytes + FEATURE_BYTES;

pub(super) struct Plan {
    config: NativeExecutionConfig,
    ceiling: u64,
    pub(super) charge: u64,
    pub(super) recording: u64,
    encoded: NativeExecutionStats,
    stages: [NativeExecutionStats; STEPS + 1],
}

// Pin the cumulative counts independently of the model's scheduling code.
// Output initialization costs one feature payload. The four image rows
// require four device copies during prefill, each with a four-byte dummy.
fn expected(
    charge: u64,
    initial: ResidentStats,
) -> (NativeExecutionStats, [NativeExecutionStats; STEPS + 1]) {
    // Encoder weights retire first. Preparation then pins a body and a
    // head prefix. Two prefill chunks share the body prefix, then the
    // cached token reuses both prefixes for one more score.
    let body = initial.body.uploaded_bytes;
    let pinned = body + initial.head.uploaded_bytes;
    let encoded = NativeExecutionStats {
        tensor_live_bytes: FEATURE_BYTES,
        tensor_peak_bytes: 800_532,
        host_write_bytes: 1_174_046_828,
        host_read_bytes: 94_464,
        ..encoder_retired(charge)
    };
    let ready = NativeExecutionStats {
        tensor_live_bytes: TENSORS,
        tensor_peak_bytes: TENSORS,
        weight_live_bytes: pinned,
        weight_peak_bytes: encoded.weight_peak_bytes.max(pinned),
        uploaded_weight_bytes: encoded.uploaded_weight_bytes + pinned,
        host_write_bytes: 1_180_301_456 + pinned,
        ..encoded
    };
    let first = NativeExecutionStats {
        auxiliary_peak_bytes: 16_388,
        logical_submissions: 69_324,
        dispatch_count: 152_245,
        dispatch_attempts: 152_245,
        weight_peak_bytes: ready.weight_peak_bytes.max(pinned + TILE),
        uploaded_weight_bytes: 10_218_943_488 - body,
        host_write_bytes: 10_334_031_716 - body,
        host_read_bytes: 945_664,
        ..ready
    };
    let last = NativeExecutionStats {
        logical_submissions: 76_537,
        dispatch_count: 165_579,
        dispatch_attempts: 165_579,
        uploaded_weight_bytes: 15_010_393_344 - body - pinned,
        host_write_bytes: 15_136_301_724 - body - pinned,
        host_read_bytes: 1_673_728,
        ..first
    };
    (encoded, [ready, first, last])
}

fn decoder_retired(last: NativeExecutionStats) -> NativeExecutionStats {
    NativeExecutionStats {
        weight_live_bytes: 0,
        tensor_live_bytes: FEATURE_BYTES,
        ..last
    }
}

fn schedule(
    charge: u64,
    initial: ResidentStats,
    batch_rows: bool,
) -> (NativeExecutionStats, [NativeExecutionStats; STEPS + 1]) {
    let (encoded, stages) = expected(charge, initial);
    if !batch_rows {
        return (encoded, stages);
    }
    let [ready, first, last] = stages;
    let both = VISION_SAVED + resident::IMAGE_DECODER_SAVED;
    (
        grouped(encoded, VISION_SAVED),
        [
            grouped(ready, VISION_SAVED),
            grouped(first, both),
            grouped(last, both),
        ],
    )
}

impl Plan {
    pub(super) fn new(
        decoder: &ResidentPlan,
        vision: &DeviceVisionPlan<'_>,
        initial: ResidentStats,
    ) -> Result<Self> {
        let pinned = initial.body.uploaded_bytes + initial.head.uploaded_bytes;
        let tiles = initial.body.read_attempts + initial.head.read_attempts;
        let ceiling = if pinned == 0 {
            CEILING
        } else {
            cached::CEILING
        };
        let (config, footprint) = decoder.hag_unified_requirements(vision)?;
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let recording = footprint.host_bytes()?;
        let memory = vision.resident_memory();
        let host = vision.memory();
        ensure!(
            charge <= ceiling
                && memory.feature_bytes == FEATURE_BYTES
                && memory.host_bytes.checked_add(FEATURE_BYTES) == Some(host.host_bytes)
                && memory.tensor_bytes == host.tensor_bytes + FEATURE_BYTES
                && memory.packed_bytes == host.packed_bytes
                && memory.source_tile_bytes == host.source_tile_bytes
                && u64::from(config.weight_capacity_bytes)
                    == memory.packed_bytes.max(pinned + TILE)
                && footprint.weight_allocations == tiles + 1
                && u64::from(config.tensor_capacity_bytes) == TENSORS
                && config.auxiliary_capacity_bytes == 16_388
                && footprint.max_batch_commands == 32
                && footprint.max_batch_dispatches == 384,
            "unexpected unified image queue requirements"
        );
        ensure!(
            decoder.row_batching() == vision.row_batching(),
            "inconsistent row batching"
        );
        let (encoded, stages) = schedule(charge, initial, decoder.row_batching());
        ensure!(
            decoder.hag_unified_expected(vision, charge, IDS.len(), None)? == encoded,
            "unexpected unified encoder schedule"
        );
        for (n, &stage) in stages.iter().enumerate() {
            ensure!(
                decoder.hag_unified_expected(vision, charge, IDS.len(), Some(n))? == stage,
                "unexpected unified image schedule after {n} samples"
            );
        }
        Ok(Self {
            config,
            ceiling,
            charge,
            recording,
            encoded,
            stages,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        target: Option<&Target>,
        vision: &DeviceVisionPlan<'_>,
        source: &dyn WeightSource,
        rgb: &[u8],
        comparison: &Comparison<'_>,
        between: impl Fn() -> Result<()>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(Value, u128)> {
        check()?;
        let mut execute = |device: &dyn ExecutionDevice,
                           verify: &mut dyn FnMut(NativeExecutionStats) -> Result<()>|
         -> Result<(Value, u128)> {
            let start = Instant::now();
            let features =
                vision.encode_resident(device, source, rgb, vision.resident_memory(), check)?;
            let us = start.elapsed().as_micros();
            verify(self.encoded).context("unified encoder return")?;
            ensure!(
                features.text_checkpoint_id() == vision.text_checkpoint_id()
                    && (features.grid_width(), features.grid_height()) == (2, 2),
                "invalid resident feature binding or merged grid"
            );
            between()?;
            check()?;
            let report = comparison.execute(
                device,
                Some(Image::Resident(&features)),
                target.map(|t| t.tolerance),
                |n| {
                    verify(self.stages[n])
                        .with_context(|| format!("unified decoder after {n} samples"))
                },
                check,
            )?;
            verify(decoder_retired(self.stages[STEPS])).context("unified decoder retirement")?;
            drop(features);
            Ok((report, us))
        };
        let Some(target) = target else {
            return execute(&CpuExecutionDevice::new(), &mut |_| Ok(()));
        };
        let retired = NativeExecutionStats {
            tensor_live_bytes: 0,
            ..decoder_retired(self.stages[STEPS])
        };
        let ((mut report, us), counters) = with_queue(
            target,
            PROFILE,
            self.config,
            self.ceiling,
            retired,
            |device, budget| {
                execute(device, &mut |expected| {
                    let actual = device.stats()?;
                    ensure!(
                        budget.current_bytes() == self.charge && actual == expected,
                        "unified queue counters differ: {actual:?}, expected {expected:?}"
                    );
                    Ok(())
                })
            },
        )?;
        report["native"] = counters;
        Ok((report, us))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_rows_save_fences_only_in_the_two_prefill_phases() {
        let (encoded, [ready, first, last]) = schedule(0, ResidentStats::default(), true);
        assert_eq!(encoded.completed_fences(), 42_447);
        assert_eq!(ready.completed_fences(), encoded.completed_fences());
        assert_eq!(first.shared_fence_savings, 20_976);
        assert_eq!(last.shared_fence_savings, first.shared_fence_savings);
        assert_eq!(last.logical_submissions, 55_561);
        assert_eq!(last.dispatch_count, 165_579);
        assert_eq!(last.completed_fences(), 144_603);
    }

    #[test]
    fn cached_image_pins_only_after_encoding_and_reuses_each_prefix_per_pass() {
        let body = 65_961_984;
        let head = 32_686_080;
        let pins = |read_attempts, bytes| StreamStats {
            read_attempts,
            returned_read_bytes: bytes,
            peak_read_bytes: TILE,
            uploaded_bytes: bytes,
            ..Default::default()
        };
        let initial = ResidentStats {
            body: pins(55, body),
            head: pins(19, head),
            ..Default::default()
        };
        let (encoded, stages) = expected(100 * MIB, initial);
        let (plain, baseline) = expected(100 * MIB, ResidentStats::default());
        assert_eq!(encoded, plain);
        assert_eq!(encoded.weight_live_bytes, 0);
        assert_eq!(stages[0].weight_peak_bytes, body + head);
        assert_eq!(
            stages[0].host_write_bytes,
            baseline[0].host_write_bytes + body + head
        );
        assert_eq!(
            stages[0].uploaded_weight_bytes,
            encoded.uploaded_weight_bytes + body + head
        );
        for (n, savings) in [(1, body), (2, 2 * body + head)] {
            assert_eq!(stages[n].weight_peak_bytes, body + head + TILE);
            assert_eq!(
                stages[n].uploaded_weight_bytes + savings,
                baseline[n].uploaded_weight_bytes
            );
            assert_eq!(
                stages[n].host_write_bytes + savings,
                baseline[n].host_write_bytes
            );
        }
        for (stage, plain) in stages.into_iter().zip(baseline) {
            assert_eq!(stage.weight_live_bytes, body + head);
            assert_eq!(stage.tensor_live_bytes, TENSORS);
            assert_eq!(stage.host_read_bytes, plain.host_read_bytes);
            assert_eq!(stage.logical_submissions, plain.logical_submissions);
            assert_eq!(stage.dispatch_count, plain.dispatch_count);
        }
        let retired = decoder_retired(stages[STEPS]);
        assert_eq!(retired.weight_live_bytes, 0);
        assert_eq!(retired.tensor_live_bytes, FEATURE_BYTES);
        let stats = cached::completed_after(completed(), initial);
        assert_eq!(stats.body.read_attempts, 10_049 - 2 * 55);
        assert_eq!(stats.head.read_attempts, 2 * TILES - 19);
        assert_eq!(
            stats.body.uploaded_bytes + stats.head.uploaded_bytes + encoded.uploaded_weight_bytes,
            retired.uploaded_weight_bytes
        );
    }

    #[test]
    fn resident_handoff_reads_only_status_packets_and_scores() {
        let charge = 12 * MIB;
        let host = encoder_retired(charge);
        let (encoded, [ready, first, last]) = expected(charge, ResidentStats::default());
        assert_eq!(encoded.tensor_live_bytes, FEATURE_BYTES);
        assert_eq!(
            encoded.tensor_peak_bytes,
            host.tensor_peak_bytes + FEATURE_BYTES
        );
        assert_eq!(
            encoded.host_write_bytes,
            host.host_write_bytes + FEATURE_BYTES
        );
        assert_eq!(encoded.host_read_bytes, 369 * 256);
        assert_eq!(
            encoded.host_read_bytes + FEATURE_BYTES,
            host.host_read_bytes
        );
        assert_eq!(ready.host_read_bytes, encoded.host_read_bytes);
        for (stage, n, checks) in [(first, 1, 951), (last, 2, completed().finite_checks)] {
            assert_eq!(stage.host_read_bytes, (369 + checks) * 256 + n * SCORES);
        }
        for stage in [ready, first, last] {
            assert_eq!(stage.allocation_bytes, charge);
            assert_eq!(stage.tensor_live_bytes, 5_283_604);
            assert_eq!(stage.tensor_peak_bytes, stage.tensor_live_bytes);
        }
    }

    #[test]
    fn resident_handoff_replaces_feature_uploads_with_four_copies() {
        let (encoded, [_, first, last]) = expected(0, ResidentStats::default());
        for (stage, logical, physical, writes) in [
            (first, 52_601, 101_778, 9_160_247_016),
            (last, 59_814, 115_112, 13_962_517_024),
        ] {
            let copies = CELLS as u64;
            assert_eq!(
                stage.logical_submissions - encoded.logical_submissions,
                logical + copies
            );
            assert_eq!(
                stage.dispatch_count - encoded.dispatch_count,
                physical + copies
            );
            assert_eq!(stage.dispatch_attempts, stage.dispatch_count);
            assert_eq!(
                stage.host_write_bytes - encoded.host_write_bytes,
                writes - FEATURE_BYTES + 4 * copies
            );
        }
    }
}
