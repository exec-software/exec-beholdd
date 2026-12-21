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
    pub(super) charge: u64,
    pub(super) recording: u64,
    encoded: NativeExecutionStats,
    stages: [NativeExecutionStats; STEPS + 1],
}

// Pin the cumulative counts independently of the model's scheduling code.
// Output initialization costs one feature payload. The four image rows
// require four device copies during prefill, each with a four-byte dummy.
fn expected(charge: u64) -> (NativeExecutionStats, [NativeExecutionStats; STEPS + 1]) {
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
        host_write_bytes: 1_180_301_456,
        ..encoded
    };
    let first = NativeExecutionStats {
        auxiliary_peak_bytes: 16_388,
        logical_submissions: 69_324,
        dispatch_count: 152_245,
        dispatch_attempts: 152_245,
        uploaded_weight_bytes: 10_218_943_488,
        host_write_bytes: 10_334_031_716,
        host_read_bytes: 945_664,
        ..ready
    };
    let last = NativeExecutionStats {
        logical_submissions: 76_537,
        dispatch_count: 165_579,
        dispatch_attempts: 165_579,
        uploaded_weight_bytes: 15_010_393_344,
        host_write_bytes: 15_136_301_724,
        host_read_bytes: 1_673_728,
        ..first
    };
    (encoded, [ready, first, last])
}

impl Plan {
    pub(super) fn new(decoder: &ResidentPlan, vision: &DeviceVisionPlan<'_>) -> Result<Self> {
        let (config, footprint) = decoder.hag_unified_requirements(vision)?;
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let recording = footprint.host_bytes()?;
        let memory = vision.resident_memory();
        let host = vision.memory();
        ensure!(
            charge <= CEILING
                && memory.feature_bytes == FEATURE_BYTES
                && memory.host_bytes.checked_add(FEATURE_BYTES) == Some(host.host_bytes)
                && memory.tensor_bytes == host.tensor_bytes + FEATURE_BYTES
                && memory.packed_bytes == host.packed_bytes
                && memory.source_tile_bytes == host.source_tile_bytes
                && u64::from(config.weight_capacity_bytes) == memory.packed_bytes
                && u64::from(config.tensor_capacity_bytes) == TENSORS
                && config.auxiliary_capacity_bytes == 16_388
                && footprint.max_batch_commands == 32
                && footprint.max_batch_dispatches == 384,
            "unexpected unified image queue requirements"
        );
        let (encoded, stages) = expected(charge);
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
            verify(NativeExecutionStats {
                tensor_live_bytes: FEATURE_BYTES,
                ..self.stages[STEPS]
            })
            .context("unified decoder retirement")?;
            drop(features);
            Ok((report, us))
        };
        let Some(target) = target else {
            return execute(&CpuExecutionDevice::new(), &mut |_| Ok(()));
        };
        let retired = NativeExecutionStats {
            tensor_live_bytes: 0,
            ..self.stages[STEPS]
        };
        let ((mut report, us), counters) = with_queue(
            target,
            PROFILE,
            self.config,
            CEILING,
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
    fn resident_handoff_reads_only_status_packets_and_scores() {
        let charge = 12 * MIB;
        let host = encoder_retired(charge);
        let (encoded, [ready, first, last]) = expected(charge);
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
        let (encoded, [_, first, last]) = expected(0);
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
