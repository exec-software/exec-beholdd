//! Explicit, experimental Qwen3-VL text serving. The decoder owns an isolated
//! probe queue. No projector, CPU inference, or alternate device is selected.

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use anyhow::{ensure, Context, Result};
use beholdd_backend::hag::native_execution::{
    MemoryBudget, NativeExecutionDevice, NativeExecutionProfile, NativeExecutionStats,
};
use beholdd_format::Gguf;
use beholdd_memory::StreamingSource;
use beholdd_model::qwen3vl_body::{PreparedResident, ResidentPlan, TextMemory, TextPlan};
use beholdd_model::{GenerateOutput, QwenModel};

use super::native_hag::checkpoint::{FileStamp, HASH_CHUNK};
use super::{
    native_hag,
    native_phase::{Phase, Recorder},
};
use crate::{HagConfig, HagQwen3VlConfig, RequestError};

const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;
const CHECKPOINT_BYTES: u64 = 5_148_699_488;
const CHECKPOINT_SHA256: [u8; 32] = [
    0xe3, 0xd1, 0xa6, 0xe8, 0x7c, 0x5c, 0xb3, 0x1e, 0x05, 0x4f, 0x2c, 0x3b, 0xc0, 0xdd, 0x82, 0xff,
    0xde, 0x05, 0x2f, 0x61, 0x3d, 0xe5, 0xee, 0xf3, 0x66, 0x5b, 0x7b, 0xd3, 0x3c, 0x9b, 0x70, 0x3e,
];

fn bind(
    model: &QwenModel,
    checkpoint: &Gguf,
    capacity: usize,
    profile: &HagQwen3VlConfig,
) -> Result<ResidentPlan> {
    let plan = TextPlan::bind(model, checkpoint)?
        .with_prefill_size(profile.prefill_tokens)?
        .into_resident(model, checkpoint, capacity)?
        .with_weight_cache(profile.body_cache_bytes, profile.head_cache_bytes)?;
    let plan = if profile.batch_rows {
        plan.with_row_batching()
    } else {
        plan
    };
    Ok(if profile.batch_heads {
        plan.with_head_batching()
    } else {
        plan
    })
}

fn process_bytes(
    charge: u64,
    recording: u64,
    working: u64,
    memory: TextMemory,
    prefetch_next_tile: bool,
    capacity: usize,
    headroom: u64,
) -> Result<u64> {
    // Reserve the whole file on unified memory, the actual rounded queue,
    // recorder, source/score/scratch buffers, a conservative transfer staging
    // allowance (even with direct score readback), hash scratch
    // and prompt/output IDs. Device-side KV is already part of the charge.
    // Working includes one fixed foreground slot. Read-ahead reserves a
    // second fixed slot plus its worker, including between requests.
    let read_ahead = if prefetch_next_tile {
        StreamingSource::tile_read_ahead_bytes(memory.source_tile_bytes)?
    } else {
        0
    };
    let tokens = u64::try_from(capacity)?
        .checked_mul(8)
        .context("token storage overflow")?;
    [
        CHECKPOINT_BYTES,
        charge,
        recording,
        working,
        memory.source_tile_bytes.max(memory.host_row_bytes),
        read_ahead,
        HASH_CHUNK as u64,
        tokens,
        headroom.max(128 * 1024 * 1024),
    ]
    .into_iter()
    .try_fold(0u64, u64::checked_add)
    .context("Qwen3-VL process memory forecast overflow")
}

/// Check the dedicated source at a request or score boundary. Cancellation
/// can detach one positional read already in the kernel. Its memory remains
/// reserved, but its result can never satisfy a subsequent request.
fn check_reader(source: &StreamingSource) -> Result<u64> {
    source.probe()?;
    let stats = source.stats()?;
    ensure!(
        stats.cached_bytes() == 0
            && stats.prefetch_outstanding() == 0
            && stats.prefetch_queued() == 0
            && stats.prefetch_ready() == 0
            && stats.prefetch_reading() == stats.prefetch_detached()
            && stats.prefetch_detached_peak() <= 1
            && stats.prefetch_outstanding_peak() <= 1
            && stats.prefetch_reserved_bytes_peak() <= source.config().prefetch_bytes()
            && source.tile_buffers_in_use() <= stats.prefetch_detached(),
        "Qwen3-VL reader exceeded its bounds or left an attached tile"
    );
    Ok(stats.foreground_demanded_bytes())
}

/// A cancelled request may already have completed part of a chunk. Its
/// traffic is part of the next baseline, but no temporary resources may live.
fn check_idle(
    stats: NativeExecutionStats,
    ready: NativeExecutionStats,
    budget: u64,
    kv: usize,
) -> Result<()> {
    ensure!(
        !stats.poisoned
            && stats.allocation_bytes == ready.allocation_bytes
            && budget == ready.allocation_bytes
            && stats.weight_live_bytes == ready.weight_live_bytes
            && stats.tensor_live_bytes == ready.tensor_live_bytes
            && stats.auxiliary_live_bytes == 0
            && stats.dispatch_attempts == stats.dispatch_count
            && kv == 0,
        "Qwen3-VL queue did not return to its prepared state"
    );
    Ok(())
}

/// The model forecasts a *fresh* queue. Rebase cumulative counters onto the
/// request's actual starting point, preserving the high-water marks of older
/// requests and charging prepared weights exactly once.
fn check_traffic(
    before: NativeExecutionStats,
    after: NativeExecutionStats,
    ready: NativeExecutionStats,
    fresh: NativeExecutionStats,
) -> Result<()> {
    let mut expected = fresh;
    macro_rules! rebase {
        ($($field:ident),+) => {$(
            expected.$field = fresh.$field.checked_sub(ready.$field)
                .and_then(|delta| before.$field.checked_add(delta))
                .context("Qwen3-VL traffic counter overflow")?;
        )+};
    }
    rebase!(
        uploaded_weight_bytes,
        host_write_bytes,
        host_read_bytes,
        dispatch_attempts,
        dispatch_count,
        shared_fence_savings,
        logical_submissions
    );
    expected.auxiliary_peak_bytes = before.auxiliary_peak_bytes.max(fresh.auxiliary_peak_bytes);
    expected.weight_peak_bytes = before.weight_peak_bytes.max(fresh.weight_peak_bytes);
    expected.tensor_peak_bytes = before.tensor_peak_bytes.max(fresh.tensor_peak_bytes);
    ensure!(
        after == expected,
        "Qwen3-VL execution/traffic accounting differs"
    );
    Ok(())
}

pub(super) struct HagQwen3VlExecution {
    resident: Option<PreparedResident<'static>>,
    reader: Option<Arc<StreamingSource>>,
    device: Option<Arc<NativeExecutionDevice>>,
    plan: Arc<ResidentPlan>,
    stamp: FileStamp,
    budget: MemoryBudget,
    ready: NativeExecutionStats,
    working: u64,
    healthy: Arc<AtomicBool>,
}

impl HagQwen3VlExecution {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        model: &QwenModel,
        checkpoint: &Arc<Gguf>,
        hag: &HagConfig,
        profile: &HagQwen3VlConfig,
        process_budget: u64,
        headroom: u64,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        phases: &Recorder,
    ) -> Result<Self> {
        phases.emit(Phase::PreparationStart);
        let healthy = native_hag::process_health();
        let mut poll = || native_hag::poll_request_control(&healthy, control);
        poll()?;
        ensure!(
            std::env::var_os("HAG_TRACE_SUBMISSION").as_deref() == Some(OsStr::new("0")),
            "Qwen3-VL HAG requires HAG_TRACE_SUBMISSION exactly 0"
        );
        let stamp = FileStamp::single(checkpoint, CHECKPOINT_BYTES)?;
        let plan = Arc::new(bind(model, checkpoint, hag.context_capacity, profile)?);
        let (config, recording) = plan.hag_requirements()?;
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        ensure!(
            charge <= hag.memory_budget_bytes,
            "Qwen3-VL exceeds HAG device budget"
        );
        let ready = plan.hag_expected(charge, 1, 0)?;
        let working = plan.working_bytes(model, 1, hag.context_capacity)?;
        let memory = plan.memory();
        let required = process_bytes(
            charge,
            recording.host_bytes()?,
            working,
            memory,
            profile.prefetch_next_tile,
            hag.context_capacity,
            headroom,
        )?;
        phases.emit(Phase::MemoryAdmissionStart);
        native_hag::admit_memory(required, process_budget, CHECKPOINT_BYTES)?;
        phases.emit(Phase::MemoryAdmissionEnd);
        ensure!(
            stamp.digest(checkpoint, &mut poll)? == CHECKPOINT_SHA256,
            "Qwen3-VL SHA256 differs from the pinned UD-Q4_K_XL checkpoint"
        );
        poll()?;
        native_hag::admit_memory(required, process_budget, CHECKPOINT_BYTES)?;
        stamp.check_source(checkpoint)?;

        // Arm retirement before opening the queue: even a failed open or a
        // cancelled prefix upload must release the complete device charge.
        let mut owner = Self {
            resident: None,
            reader: None,
            device: None,
            plan,
            stamp,
            budget: MemoryBudget::new(hag.memory_budget_bytes),
            ready,
            working,
            healthy: Arc::clone(&healthy),
        };
        poll()?;
        phases.emit(Phase::DeviceOpenStart);
        owner.device = Some(Arc::new(NativeExecutionDevice::open_with_profile(
            &hag.device,
            &owner.budget,
            config,
            PROFILE,
        )?));
        let device = owner.device.as_ref().context("missing Qwen3-VL queue")?;
        ensure!(
            device.profile() == PROFILE
                && owner.budget.current_bytes() == charge
                && device.stats()?
                    == NativeExecutionStats {
                        allocation_bytes: charge,
                        ..Default::default()
                    },
            "unexpected fresh Qwen3-VL queue"
        );
        phases.emit(Phase::DeviceOpenEnd);
        poll()?;
        phases.emit(Phase::ResidentPreparationStart);
        // Both modes read through the same GGUF handles used for the pin.
        // All host slots fit in the admitted working + read-ahead budgets.
        let reader = Arc::new(StreamingSource::with_tile_buffers(
            checkpoint.clone(),
            memory.source_tile_bytes,
            profile.prefetch_next_tile,
        )?);
        owner.reader = Some(Arc::clone(&reader));
        owner.resident = Some(Arc::clone(&owner.plan).prepare_owned(
            device.clone(),
            reader.clone(),
            memory,
            &mut poll,
        )?);
        ensure!(
            device.stats()? == ready,
            "Qwen3-VL preparation accounting differs"
        );
        check_reader(&reader)?;
        phases.emit(Phase::ResidentPreparationEnd);
        poll()?;
        stamp.check_source(checkpoint)?;
        phases.emit(Phase::PreparationEnd);
        Ok(owner)
    }

    pub(super) fn probe(&self) -> super::LoadedProbe {
        let health = Arc::clone(&self.healthy);
        match &self.reader {
            Some(reader) => super::LoadedProbe::HagStreaming(health, Arc::downgrade(reader)),
            None => super::LoadedProbe::Hag(health),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate(
        &mut self,
        model: &QwenModel,
        checkpoint: &Gguf,
        prompt: &[u32],
        steps: usize,
        eos: u32,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        phases: &Recorder,
        mut emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        native_hag::validate_request(self.plan.capacity(), prompt.len(), steps)?;
        model
            .validate_text_tokens(prompt)
            .map_err(|_| RequestError::UnsupportedMedia)?;
        native_hag::poll_request_control(&self.healthy, control)?;
        let forecast = self
            .plan
            .hag_forecast(self.ready.allocation_bytes, prompt.len())?;
        let device = self.device.as_ref().context("retired Qwen3-VL device")?;
        let graph = self.resident.as_mut().context("retired Qwen3-VL graph")?;
        let before = device
            .stats()
            .inspect_err(|_| self.healthy.store(false, Ordering::Release))?;
        let reader = self.reader.as_deref().context("retired Qwen3-VL reader")?;
        let mut read_baseline = 0;
        let session = native_hag::RequestSession::new(&self.healthy, phases, || {
            self.stamp.check_source(checkpoint)?;
            read_baseline = check_reader(reader)?;
            check_idle(
                before,
                self.ready,
                self.budget.current_bytes(),
                graph.stats().kv_positions,
            )
        })?;
        let callback_failed = Cell::new(false);
        let mut samples = 0;
        phases.emit(Phase::PrefillStart);
        let result = graph.generate_with_scores(
            model,
            prompt,
            steps,
            &[eos],
            self.working,
            || {
                native_hag::poll_request_control(&self.healthy, control)
                    .inspect_err(|_| callback_failed.set(true))
            },
            |token| emit(token).inspect_err(|_| callback_failed.set(true)),
            |_| {
                // Validate every fenced score row *before* it can reach SSE.
                // The stop row counts too, although it is never emitted.
                samples += 1;
                self.stamp.check_source(checkpoint)?;
                let expected = forecast(samples)?;
                check_traffic(before, device.stats()?, self.ready, expected)?;
                // Norms and pinned prefixes were consumed at preparation.
                // Every subsequent foreground byte must be uploaded once.
                ensure!(
                    check_reader(reader)?.checked_sub(read_baseline)
                        == Some(expected.uploaded_weight_bytes - self.ready.uploaded_weight_bytes),
                    "Qwen3-VL source and upload traffic differ"
                );
                phases.position_fenced(prompt.len() + samples - 1);
                if samples == 1 {
                    phases.emit(Phase::PrefillEnd);
                    phases.emit(Phase::DecodeStart);
                }
                Ok(())
            },
        );
        if result.is_ok() {
            phases.emit(Phase::DecodeEnd);
        } else if !callback_failed.get()
            && !result
                .as_ref()
                .is_err_and(|err| err.is::<beholdd_model::qwen3moe::VisualTokenInText>())
        {
            // Execution/validation errors cannot masquerade as a disconnect.
            self.healthy.store(false, Ordering::Release);
        }
        // PreparedResident clears the visible KV prefix even on cancellation.
        // Check that invariant independently of control before permitting reuse.
        session
            .finish(
                result,
                || {
                    self.stamp.check_source(checkpoint)?;
                    check_reader(reader)?;
                    check_idle(
                        device.stats()?,
                        self.ready,
                        self.budget.current_bytes(),
                        graph.stats().kv_positions,
                    )
                },
                || {
                    control()?;
                    self.stamp
                        .check_source(checkpoint)
                        .inspect_err(|_| self.healthy.store(false, Ordering::Release))
                },
            )
            .0
    }
}

impl Drop for HagQwen3VlExecution {
    fn drop(&mut self) {
        drop(self.resident.take());
        if let Some(reader) = self.reader.take() {
            // The registry holds only a weak probe. Retire the host slots
            // and settle any detached worker read before returning the device budget.
            if !Arc::try_unwrap(reader).is_ok_and(|reader| reader.finish().is_ok()) {
                self.healthy.store(false, Ordering::Release);
            }
        }
        if let Some(device) = self.device.take() {
            let clean = device.stats().is_ok_and(|stats| {
                !stats.poisoned
                    && stats.weight_live_bytes == 0
                    && stats.tensor_live_bytes == 0
                    && stats.auxiliary_live_bytes == 0
                    && stats.dispatch_attempts == stats.dispatch_count
            });
            if !clean {
                self.healthy.store(false, Ordering::Release);
            }
            drop(device);
        }
        if self.budget.current_bytes() != 0 {
            self.healthy.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GenerateRequest, InferenceRuntime, NativeRuntime, RuntimeConfig};

    const EXAMPLE: &str = include_str!("../../../config.hag-qwen3vl.example.yaml");
    const ID: &str = "qwen3-vl-8b-hag-text";

    #[test]
    fn lazy_profile_rejects_media_and_overflow_without_io() -> Result<()> {
        let mut config = RuntimeConfig::from_yaml_str(EXAMPLE)?;
        config.models[0].path = "/does/not/exist.gguf".into();
        let runtime = NativeRuntime::new(config)?;
        assert_eq!(
            runtime.execution_limits(ID)?.max_evaluated_tokens,
            Some(128)
        );
        assert_eq!(runtime.descriptor().execution_backends, ["cpu", "hag"]);
        for (prompt, steps) in [("Hi <|image_pad|>", 1), ("<|audio_pad|>", 1), ("Hi", 129)] {
            let planned = runtime
                .plan_request(ID, prompt, Some(steps), 16)
                .unwrap_err();
            let direct = runtime
                .generate(
                    GenerateRequest {
                        model: ID.into(),
                        prompt: prompt.into(),
                        max_new_tokens: steps,
                    },
                    &mut |_| panic!("unexpected output"),
                )
                .unwrap_err();
            for err in [planned, direct] {
                match err.downcast_ref::<RequestError>() {
                    Some(RequestError::UnsupportedMedia) if steps == 1 => {}
                    Some(RequestError::ContextCapacity { capacity: 128, .. }) if steps == 129 => {}
                    _ => panic!("unexpected refusal: {err:#}"),
                }
            }
        }
        runtime.unload(ID)?;
        runtime.unload(ID)?;
        assert!(!runtime.models()?[0].loaded);
        Ok(())
    }

    #[test]
    fn forecast_includes_file_headroom_and_staging_and_fails_on_overflow() -> Result<()> {
        let memory = TextMemory {
            packed_bytes: 0,
            tensor_bytes: 0,
            source_tile_bytes: 35,
            host_row_bytes: 40,
        };
        let need = process_bytes(10, 20, 30, memory, false, 128, 1)?;
        assert_eq!(
            need,
            CHECKPOINT_BYTES + 100 + 8 * 128 + HASH_CHUNK as u64 + (128 << 20)
        );
        let extra = StreamingSource::tile_read_ahead_bytes(memory.source_tile_bytes)?;
        assert_eq!(
            process_bytes(10, 20, 30, memory, true, 128, 1)?,
            need + extra
        );
        let almost_full = u64::MAX - (need - 10);
        assert_eq!(
            process_bytes(almost_full, 20, 30, memory, false, 128, 1)?,
            u64::MAX
        );
        assert!(process_bytes(almost_full, 20, 30, memory, true, 128, 1).is_err());
        assert!(process_bytes(1, 2, 3, memory, false, 128, u64::MAX).is_err());
        assert!(process_bytes(u64::MAX, 2, 3, memory, false, 128, 0).is_err());
        Ok(())
    }

    #[test]
    fn warm_traffic_counts_only_new_work_and_keeps_previous_peaks() -> Result<()> {
        let ready = NativeExecutionStats {
            allocation_bytes: 4096,
            tensor_live_bytes: 64,
            tensor_peak_bytes: 64,
            weight_live_bytes: 8,
            weight_peak_bytes: 8,
            uploaded_weight_bytes: 8,
            host_write_bytes: 72,
            ..Default::default()
        };
        let fresh = NativeExecutionStats {
            uploaded_weight_bytes: 32,
            host_write_bytes: 128,
            host_read_bytes: 24,
            dispatch_attempts: 6,
            dispatch_count: 6,
            logical_submissions: 4,
            shared_fence_savings: 2,
            weight_peak_bytes: 32,
            auxiliary_peak_bytes: 16,
            ..ready
        };
        let before = NativeExecutionStats {
            auxiliary_peak_bytes: 40,
            ..fresh
        };
        let after = NativeExecutionStats {
            uploaded_weight_bytes: 56,
            host_write_bytes: 184,
            host_read_bytes: 48,
            dispatch_attempts: 12,
            dispatch_count: 12,
            logical_submissions: 8,
            shared_fence_savings: 4,
            ..before
        };
        check_traffic(ready, fresh, ready, fresh)?;
        check_traffic(before, after, ready, fresh)?;
        check_idle(after, ready, 4096, 0)?;
        for bad in [
            NativeExecutionStats {
                dispatch_attempts: 13,
                ..after
            },
            NativeExecutionStats {
                auxiliary_live_bytes: 4,
                ..after
            },
            NativeExecutionStats {
                tensor_live_bytes: 0,
                ..after
            },
            NativeExecutionStats {
                weight_live_bytes: 24,
                ..after
            },
            NativeExecutionStats {
                poisoned: true,
                ..after
            },
        ] {
            assert!(check_traffic(before, bad, ready, fresh).is_err());
            assert!(check_idle(bad, ready, 4096, 0).is_err());
        }
        assert!(check_idle(after, ready, 4096, 1).is_err());
        assert!(check_idle(after, ready, 0, 0).is_err());
        for bad in [
            NativeExecutionStats {
                host_read_bytes: 47,
                ..after
            },
            NativeExecutionStats {
                uploaded_weight_bytes: 64,
                ..after
            },
            NativeExecutionStats {
                shared_fence_savings: 3,
                ..after
            },
            NativeExecutionStats {
                logical_submissions: 9,
                ..after
            },
        ] {
            assert!(check_traffic(before, bad, ready, fresh).is_err());
        }
        let overflow = NativeExecutionStats {
            dispatch_count: u64::MAX,
            ..before
        };
        assert!(check_traffic(overflow, after, ready, fresh).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_VL_MODEL and HAG_TRACE_SUBMISSION=0; metadata only, no render node"]
    fn real_header_forecasts_both_cache_policies_and_refuses_undersized_budgets() -> Result<()> {
        let path = std::env::var_os("BEHOLDD_QWEN3_VL_MODEL").context("missing checkpoint path")?;
        let checkpoint = Gguf::open_single(&path)?;
        FileStamp::single(&checkpoint, CHECKPOINT_BYTES)?;
        let model = QwenModel::load(&checkpoint)?;
        let mut config = RuntimeConfig::from_yaml_str(EXAMPLE)?;
        config.models[0].path = path.into();
        let hag = config.models[0].hag.as_ref().unwrap();
        let mut uploads = Vec::new();
        for profile in [
            HagQwen3VlConfig {
                prefill_tokens: 1,
                batch_heads: true,
                ..Default::default()
            },
            HagQwen3VlConfig::default(),
            HagQwen3VlConfig {
                prefill_tokens: 4,
                batch_rows: true,
                prefetch_next_tile: true,
                ..Default::default()
            },
            HagQwen3VlConfig {
                body_cache_bytes: 64 << 20,
                head_cache_bytes: 32 << 20,
                prefill_tokens: 4,
                batch_rows: true,
                batch_heads: true,
                prefetch_next_tile: true,
            },
        ] {
            let plan = bind(&model, &checkpoint, hag.context_capacity, &profile)?;
            let (requirements, recording) = plan.hag_requirements()?;
            let charge = requirements.allocation_bytes_for_profile(PROFILE)?;
            let working = plan.working_bytes(&model, 1, hag.context_capacity)?;
            let memory = plan.memory();
            let need = process_bytes(
                charge,
                recording.host_bytes()?,
                working,
                memory,
                profile.prefetch_next_tile,
                hag.context_capacity,
                config.runtime_headroom_bytes,
            )?;
            assert!(
                charge <= hag.memory_budget_bytes && need <= config.memory_budget_bytes.unwrap()
            );
            let stats = plan.hag_expected(charge, 4, 2)?;
            uploads.push(stats.uploaded_weight_bytes);
            assert_eq!(plan.head_batching(), profile.batch_heads);
            let rows = if profile.batch_rows { 6_480 } else { 0 };
            let heads = if profile.batch_heads { 5 * 2_160 } else { 0 };
            assert_eq!(stats.shared_fence_savings, rows + heads);
            let prefill = plan.hag_expected(charge, 4, 1)?;
            assert_eq!(
                stats.completed_fences() - prefill.completed_fences(),
                if profile.batch_heads { 11_174 } else { 13_334 }
            );
            assert_eq!(stats.weight_live_bytes > 0, profile.body_cache_bytes > 0);
        }
        // Four prompt positions need 4/2/1 body passes. Embedding reads
        // and the scalar decode append have identical cost across widths.
        const BODY: u64 = 4_280_942_592;
        assert_eq!(uploads[0] - uploads[1], 2 * BODY);
        assert_eq!(uploads[1] - uploads[2], BODY);
        assert!(uploads[3] < uploads[2]);
        for device_refusal in [true, false] {
            let mut config = config.clone();
            config.models[0].hag.as_mut().unwrap().device = "/dev/dri/renderD999".into();
            if device_refusal {
                config.models[0].hag.as_mut().unwrap().memory_budget_bytes = 1;
            } else {
                config.memory_budget_bytes = Some(1);
            }
            let runtime = NativeRuntime::new(config)?;
            let request = runtime.plan_request(ID, "Hello", Some(1), 16)?;
            let err = runtime
                .generate(request, &mut |_| panic!("unexpected output"))
                .unwrap_err();
            let expected = if device_refusal {
                "device budget"
            } else {
                "process budget"
            };
            assert!(format!("{err:#}").contains(expected), "{err:#}");
            assert!(!runtime.models()?[0].loaded);
        }
        Ok(())
    }
}
