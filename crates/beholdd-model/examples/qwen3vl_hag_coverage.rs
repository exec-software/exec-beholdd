//! Inspect an 8B Qwen3-VL GGUF pair without opening a GPU. The default path
//! reads headers only, reporting the original Qwen35Probe operator subset
//! and split and unified single-image plans with weight-cache alternatives.
//! --check-head rehearses only the packed output projection with CPU
//! command submission, then checks each logit via a separate row walk.
//!
//! cargo run -p beholdd-model --release --features hag-native \
//!   --example qwen3vl_hag_coverage -- TEXT.gguf mmproj-F16.gguf [--check-head]

use std::{collections::BTreeMap, path::PathBuf};

use anyhow::{ensure, Context, Result};
use beholdd_backend::{
    cpu::Cpu,
    execution::{CpuExecutionDevice, ExecutionDevice},
};
use beholdd_format::{Gguf, GgufTensor};
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::{
    qwen35::{
        recorded_weights::PackedRowPlan,
        weights::{self, ReadLimits},
    },
    qwen3vl_body::{BodyCost, TextPlan},
    qwen3vl_head::{HeadPlan, HeadSchedule},
    qwen3vl_vision::Qwen3VlProjector,
    QwenModel,
};
use serde::Serialize;
use serde_json::{json, Value};

const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};

#[derive(Default, Serialize)]
struct Group {
    tensors: usize,
    payload_bytes: u64,
    dimensions_fastest_first: Vec<u64>,
    use_on_qwen35_probe: &'static str,
    // One token position, no batching. The embedding lookup reads ONE row.
    eligible_read_bytes: u64,
    eligible_dispatches: usize,
}

#[derive(Default, Serialize)]
struct Encoding {
    tensors: usize,
    payload_bytes: u64,
}

#[derive(Default, Serialize)]
struct Coverage {
    by_encoding: BTreeMap<String, Encoding>,
    tensors: usize,
    payload_bytes: u64,
    eligible_matrix_tensors: usize,
    eligible_matrix_payload_bytes: u64,
    eligible_read_bytes: u64,
    eligible_dispatches: usize,
    groups: BTreeMap<String, Group>,
}

// Collapse repeated block indices but retain every operator, shape and encoding.
fn group_name(name: &str) -> String {
    name.split('.')
        .map(|part| {
            if part.parse::<usize>().is_ok() && name.contains("blk.") {
                "*"
            } else {
                part
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn inventory(gguf: &Gguf, vision: bool) -> Result<Coverage> {
    let mut result = Coverage::default();
    for name in gguf.names() {
        let t = gguf.get(name).context("missing manifest tensor")?;
        let key = format!("{} {}", group_name(name), t.kind().name());
        let group = result.groups.entry(key).or_default();
        if group.tensors == 0 {
            group.dimensions_fastest_first = t.dims().to_vec();
        }
        ensure!(
            group.dimensions_fastest_first == t.dims(),
            "mixed shapes for {name}"
        );
        result.payload_bytes = result
            .payload_bytes
            .checked_add(t.nbytes())
            .context("payload overflow")?;
        result.tensors += 1;
        let encoding = result.by_encoding.entry(t.kind().name()).or_default();
        encoding.tensors += 1;
        encoding.payload_bytes += t.nbytes();
        group.payload_bytes += t.nbytes();
        group.tensors += 1;
        group.use_on_qwen35_probe = if vision {
            // The bound projector has only F16 filters/matrices and F32
            // affine vectors/positions. F16 is not interchangeable with BF16.
            match t.kind().0 {
                1 => "no F16 kernel in Qwen35Probe",
                0 => "visual parameter, no encoder graph in Qwen35Probe",
                _ => anyhow::bail!("unexpected projector tensor {name}"),
            }
        } else if t.dims().len() == 1 {
            ensure!(t.kind().0 == 0, "expected F32 norm {name}");
            "F32 RMSNorm parameter, excluded from matrix totals"
        } else if matches!(t.kind().0, 12 | 14) {
            let plan = PackedRowPlan::new(t, LIMITS)?;
            result.eligible_matrix_tensors += 1;
            result.eligible_matrix_payload_bytes += t.nbytes();
            if name == "token_embd.weight" {
                // The selected-row kernel has a narrower bound than matvec.
                ensure!(plan.cols() <= 5120, "embedding width exceeds row decode");
                group.eligible_read_bytes += plan.row_range(0..1)?.nbytes();
                group.eligible_dispatches += 1;
                "selected row"
            } else {
                ensure!(
                    plan.rows() <= LIMITS.decoded_bytes / 4,
                    "output exceeds read limits"
                );
                group.eligible_read_bytes += plan.row_range(0..plan.rows())?.nbytes();
                group.eligible_dispatches += plan.rows().div_ceil(plan.tile_rows());
                "tiled overwrite matvec"
            }
        } else {
            "no matching packed kernel in this profile"
        };
    }
    for group in result.groups.values() {
        result.eligible_read_bytes += group.eligible_read_bytes;
        result.eligible_dispatches += group.eligible_dispatches;
    }
    Ok(result)
}

// One batch of overwrite operations. One tile is live for streaming, all for residency.
// No queue is constructed here. The HAG cost API accounts for the embedded
// library, command page, arena rounding and guards. No full-model fit claim.
#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn queue_cost(plan: &HeadPlan, schedule: HeadSchedule) -> Result<Value> {
    use beholdd_backend::hag::native_execution::NativeExecutionProfile;
    let (config, recording) = plan.hag_requirements(schedule)?;
    Ok(json!({
        "weight_arena_bytes": config.weight_capacity_bytes,
        "tensor_arena_bytes": config.tensor_capacity_bytes,
        "auxiliary_arena_bytes": config.auxiliary_capacity_bytes,
        "page_rounded_gpu_charge_bytes": config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen35Probe)?,
        "host_recording_metadata_estimate_bytes": recording.host_bytes()?,
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn queue_cost(_: &HeadPlan, _: HeadSchedule) -> Result<Value> {
    Ok(json!({"unavailable": "build on Linux with --features hag-native for the queue charge"}))
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn streamed_queue_cost(plan: &TextPlan) -> Result<Value> {
    use beholdd_backend::hag::native_execution::NativeExecutionProfile;
    let (config, recording) = plan.hag_requirements()?;
    Ok(json!({
        "weight_arena_bytes": config.weight_capacity_bytes,
        "tensor_arena_bytes": config.tensor_capacity_bytes,
        "auxiliary_arena_bytes": config.auxiliary_capacity_bytes,
        "page_rounded_gpu_charge_bytes": config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlProbe)?,
        "host_recording_metadata_estimate_bytes": recording.host_bytes()?,
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn streamed_queue_cost(_: &TextPlan) -> Result<Value> {
    Ok(json!({"unavailable": "build on Linux with --features hag-native for the queue charge"}))
}

// Each application of a packed tile has a separate submission and fence.
// Concurrent prompt rows reuse the same upload, except for embeddings.
// Body projections zero their temporary views then write input and sentinel.
// The persistent head views are zeroed only once, outside per-position costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Traffic {
    packed_read_and_upload_bytes: u64,
    uploaded_tiles: u64,
    fenced_dispatches: u64,
    host_write_bytes: u64,
    host_read_bytes: u64,
}

impl Traffic {
    fn body(cost: BodyCost) -> Self {
        // The first selected embedding row is already in the scalar cost.
        Self::prefill(cost, 0, 1)
    }

    // This report is limited to the validated 8B inventory and chunk widths
    // 1, 2 and 4. Every additional row repeats the tensor transfers, dummy
    // lookup parameter and selected embedding, but no other weight bytes.
    fn prefill(cost: BodyCost, embedding_bytes: u64, width: u64) -> Self {
        let packed = cost.packed_bytes + (width - 1) * embedding_bytes;
        Self {
            packed_read_and_upload_bytes: packed,
            uploaded_tiles: cost.tiles + width - 1,
            fenced_dispatches: cost.tiles * width,
            // The embedding dispatch writes one four-byte dummy per row.
            host_write_bytes: packed + (2 * cost.allocated_bytes + 4) * width,
            host_read_bytes: cost.readback_bytes * width,
        }
    }

    fn head(rows: &PackedRowPlan) -> Result<Self> {
        let packed = rows.row_range(0..rows.rows())?.nbytes();
        Ok(Self {
            packed_read_and_upload_bytes: packed,
            uploaded_tiles: rows.rows().div_ceil(rows.tile_rows()) as u64,
            fenced_dispatches: rows.rows().div_ceil(rows.tile_rows()) as u64,
            host_write_bytes: packed + 4 * (rows.rows() + rows.cols()) as u64,
            host_read_bytes: 4 * rows.rows() as u64,
        })
    }

    fn plus(self, other: Self) -> Self {
        Self {
            packed_read_and_upload_bytes: self.packed_read_and_upload_bytes
                + other.packed_read_and_upload_bytes,
            uploaded_tiles: self.uploaded_tiles + other.uploaded_tiles,
            fenced_dispatches: self.fenced_dispatches + other.fenced_dispatches,
            host_write_bytes: self.host_write_bytes + other.host_write_bytes,
            host_read_bytes: self.host_read_bytes + other.host_read_bytes,
        }
    }
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn device_ffn_report(
    plan: TextPlan,
    embedding_bytes: u64,
    logits: Traffic,
    head_initialization: u64,
) -> Result<Value> {
    use beholdd_backend::hag::native_execution::NativeExecutionProfile;
    let mut plan = plan.with_device_ffn();
    let check = NativeExecutionProfile::Qwen3VlProbe
        .finite_check_spec()
        .context("missing native Qwen3-VL finite check")?;
    let extra = plan.device_ffn_cost().context("missing device FFN costs")?;
    let ops = extra.operations;
    let cost = plan.body_cost();
    let body = |width: u64| {
        let mut traffic = Traffic::prefill(cost, embedding_bytes, width);
        // Limit parameter per activation, status packet per validation and
        // the reused input tensor's poison before the down projection.
        traffic.host_write_bytes += width
            * (extra.reuse_write_bytes
                + 4 * ops.swiglu_dispatches
                + check.pending_write_bytes * ops.finite_checks);
        traffic.host_read_bytes += width * check.status_read_bytes * ops.finite_checks;
        traffic.fenced_dispatches +=
            width * (ops.swiglu_dispatches + check.physical_dispatches * ops.finite_checks);
        traffic
    };
    let mut chunks = Vec::new();
    for width in [1, 2, 4] {
        plan = plan.with_prefill_size(width)?;
        let memory = plan.memory();
        chunks.push(json!({
            "positions": width,
            "body": body(width as u64),
            "peak_tensor_bytes": memory.tensor_bytes,
            "peak_host_row_bytes": memory.host_row_bytes,
            "queue": streamed_queue_cost(&plan)?,
        }));
    }
    let mut probe = body(2).plus(logits).plus(body(1)).plus(logits);
    probe.host_write_bytes += head_initialization + check.initialization_write_bytes;
    Ok(json!({
        "gpu_qualified": false, "native_swiglu_approximate": true,
        "prefill_chunks": chunks,
        "per_position": {
            "finite_checks": ops.finite_checks, "swiglu_dispatches": ops.swiglu_dispatches,
            "completed_ffn_rows": ops.completed_rows, "reused_input_poison_bytes": extra.reuse_write_bytes
        },
        "persistent_checker_bytes": check.resident_tensor_bytes,
        "checker_initialization_write_bytes": check.initialization_write_bytes,
        "block_probe": {
            "prompt_positions": 2, "cached_positions": 1, "sampled_rows": 2,
            "includes_head_and_checker_initialization": true, "traffic": probe
        },
        "cpu_operations": "Normalization, rotary positions, attention, KV, residuals and sampling."
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn device_ffn_report(_: TextPlan, _: u64, _: Traffic, _: u64) -> Result<Value> {
    Ok(json!({"unavailable": "build on Linux with --features hag-native for device FFN traffic"}))
}

// Report independent arena sizes. The input and decode lengths stay fixed so
// differences in initialization, KV capacity and upload sharing are visible.
#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn resident_report(model: &QwenModel, text: &Gguf) -> Result<Value> {
    use beholdd_backend::hag::native_execution::NativeExecutionProfile;
    let mut options = Vec::new();
    for (capacity, width) in [(3, 2), (128, 1), (128, 2), (128, 4), (2048, 4)] {
        if capacity > model.config().context() {
            continue;
        }
        let plan = TextPlan::bind(model, text)?
            .with_prefill_size(width)?
            .into_resident(model, text, capacity)?;
        let memory = plan.memory();
        let (config, recording) = plan.hag_requirements()?;
        let charge = config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlProbe)?;
        let ready = plan.hag_expected(charge, 2, 0)?;
        let probe = plan.hag_expected(charge, 2, 2)?;
        options.push(json!({
            "kv_positions": capacity, "prefill_width": width, "kv_bytes": plan.kv_bytes(),
            "peak_source_read_bytes": memory.source_tile_bytes,
            "peak_host_row_bytes": memory.host_row_bytes,
            "working_bytes": plan.working_bytes(model, 2, 2)?,
            "queue": {
                "weight_arena_bytes": config.weight_capacity_bytes,
                "tensor_arena_bytes": config.tensor_capacity_bytes,
                "auxiliary_arena_bytes": config.auxiliary_capacity_bytes,
                "page_rounded_gpu_charge_bytes": charge,
                "host_recording_metadata_estimate_bytes": recording.host_bytes()?,
                "max_batch_dispatches": recording.max_batch_dispatches,
            },
            "initialization_write_bytes": ready.host_write_bytes,
            "traffic_including_initialization": {
                "packed_read_and_upload_bytes": probe.uploaded_weight_bytes,
                "host_write_bytes": probe.host_write_bytes,
                "host_read_bytes": probe.host_read_bytes,
                "logical_submissions": probe.logical_submissions,
                "fenced_dispatches": probe.dispatch_count,
                "auxiliary_peak_bytes": probe.auxiliary_peak_bytes,
            },
        }));
    }
    Ok(json!({
        "gpu_qualified": false, "image_input": false, "weights": "streamed",
        "cpu_operations": "Weight reads, rotary coefficients, scheduling, score inspection and greedy selection.",
        "prompt_positions": 2, "cached_positions": 1, "sampled_rows": 2,
        "alternatives": options,
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn resident_report(_: &QwenModel, _: &Gguf) -> Result<Value> {
    Ok(
        json!({"unavailable": "build on Linux with --features hag-native for resident text traffic"}),
    )
}

// A successful native run would have these cumulative counters. Recording
// estimates and page-rounded charges come from the same profile as the plan.
// The report itself never constructs a queue or allocates model tensors.
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod image_hag {
    use super::*;
    use beholdd_backend::hag::native_execution::{
        NativeExecutionConfig, NativeExecutionProfile, NativeExecutionStats,
        NativeRecordingFootprint,
    };
    use beholdd_model::qwen3vl_vision::DeviceVisionPlan;

    fn queue(
        config: NativeExecutionConfig,
        recording: NativeRecordingFootprint,
        charge: u64,
    ) -> Result<Value> {
        Ok(json!({
            "weight_arena_bytes": config.weight_capacity_bytes,
            "tensor_arena_bytes": config.tensor_capacity_bytes,
            "auxiliary_arena_bytes": config.auxiliary_capacity_bytes,
            "page_rounded_gpu_charge_bytes": charge,
            "host_recording_metadata_estimate_bytes": recording.host_bytes()?,
            "max_batch_commands": recording.max_batch_commands,
            "max_batch_dispatches": recording.max_batch_dispatches,
        }))
    }

    fn counters(stats: NativeExecutionStats) -> Value {
        json!({
            "allocation_bytes": stats.allocation_bytes,
            "weight_live_bytes": stats.weight_live_bytes,
            "tensor_live_bytes": stats.tensor_live_bytes,
            "auxiliary_live_bytes": stats.auxiliary_live_bytes,
            "weight_peak_bytes": stats.weight_peak_bytes,
            "tensor_peak_bytes": stats.tensor_peak_bytes,
            "auxiliary_peak_bytes": stats.auxiliary_peak_bytes,
            "uploaded_weight_bytes": stats.uploaded_weight_bytes,
            "host_write_bytes": stats.host_write_bytes,
            "host_read_bytes": stats.host_read_bytes,
            "dispatch_attempts": stats.dispatch_attempts,
            "dispatch_count": stats.dispatch_count,
            "completed_fences": stats.completed_fences(),
            "shared_fence_savings": stats.shared_fence_savings,
            "logical_submissions": stats.logical_submissions,
            "poisoned": stats.poisoned,
        })
    }

    fn checks(
        profile: NativeExecutionProfile,
        stats: NativeExecutionStats,
        outputs: u64,
    ) -> Result<u64> {
        let packet = profile
            .finite_check_spec()
            .context("missing image finite checker")?
            .status_read_bytes;
        let status = stats
            .host_read_bytes
            .checked_sub(outputs)
            .context("missing image graph readback")?;
        ensure!(
            packet > 0 && status.is_multiple_of(packet),
            "image readback is not a whole number of status packets"
        );
        Ok(status / packet)
    }

    pub(super) fn encoder(plan: &DeviceVisionPlan<'_>) -> Result<Value> {
        let profile = NativeExecutionProfile::Qwen3VlVisionProbe;
        let (config, recording) = plan.hag_requirements()?;
        let charge = config.allocation_bytes_for_profile(profile)?;
        let stats = plan.hag_expected(charge)?;
        let checker = profile
            .finite_check_spec()
            .context("missing image finite checker")?
            .resident_tensor_bytes;
        let activations = stats
            .tensor_peak_bytes
            .checked_sub(checker)
            .context("missing vision activation arena")?;
        Ok(json!({
            "queue": queue(config, recording, charge)?,
            "activation_arena_bytes": activations,
            "finite_checker_bytes": checker,
            "finite_checks": checks(profile, stats, plan.memory().feature_bytes)?,
            "expected_counters": counters(stats),
        }))
    }

    fn delta(image: NativeExecutionStats, text: NativeExecutionStats) -> Value {
        let diff = |a: u64, b: u64| i128::from(a) - i128::from(b);
        json!({
            "uploaded_weight_bytes": diff(image.uploaded_weight_bytes, text.uploaded_weight_bytes),
            "host_write_bytes": diff(image.host_write_bytes, text.host_write_bytes),
            "host_read_bytes": diff(image.host_read_bytes, text.host_read_bytes),
            "logical_submissions": diff(image.logical_submissions, text.logical_submissions),
            "dispatch_count": diff(image.dispatch_count, text.dispatch_count),
            "completed_fences": diff(image.completed_fences(), text.completed_fences()),
            "shared_fence_savings": diff(image.shared_fence_savings, text.shared_fence_savings),
        })
    }

    pub(super) fn decoder(model: &QwenModel, text: &Gguf) -> Result<Value> {
        const PROMPT: usize = 8;
        const CELLS: usize = 4;
        const SAMPLES: usize = 2;
        const WIDTH: usize = 4;
        const CAPACITY: usize = PROMPT + SAMPLES - 1;
        let profile = NativeExecutionProfile::Qwen3VlProbe;
        let plan = TextPlan::bind(model, text)?
            .with_prefill_size(WIDTH)?
            .into_resident(model, text, CAPACITY)?;
        let memory = plan.memory();
        let (config, recording) = plan.hag_requirements()?;
        let charge = config.allocation_bytes_for_profile(profile)?;
        let ready = plan.hag_expected_image(charge, PROMPT, CELLS, 0)?;
        let prefill = plan.hag_expected_image(charge, PROMPT, CELLS, 1)?;
        let image = plan.hag_expected_image(charge, PROMPT, CELLS, SAMPLES)?;
        let baseline = plan.hag_expected(charge, PROMPT, SAMPLES)?;
        let scores = 4 * (model.config().vocab() * SAMPLES) as u64;
        Ok(json!({
            "profile": "Qwen3VlProbe", "gpu_qualified": false, "gpu_serving": false,
            "scope": "Decoder only. Four cells from a 64×64 still replace four embedding lookups. The three DeepStack taps are added after decoder blocks 0, 1 and 2.",
            "prompt_positions": PROMPT, "image_tokens": CELLS, "prefill_width": WIDTH,
            "cached_positions": SAMPLES - 1, "sampled_rows": SAMPLES,
            "kv_positions": CAPACITY, "kv_bytes": plan.kv_bytes(),
            "peak_source_read_bytes": memory.source_tile_bytes,
            "peak_host_row_bytes": memory.host_row_bytes,
            "working_bytes_excluding_features": plan.working_bytes(model, PROMPT, SAMPLES)?,
            "feature_bytes": 4 * (CELLS * model.config().dim() * 4) as u64,
            "queue": queue(config, recording, charge)?,
            "initialization_write_bytes": ready.host_write_bytes,
            "finite_checks": checks(profile, image, scores)?,
            "after_first_score": counters(prefill),
            "expected_counters": counters(image),
            "same_length_text_counters": counters(baseline),
            "image_minus_text": delta(image, baseline),
        }))
    }

    /// Compare cold preparation plus one full request against the same
    /// uncached schedule. Both decoder and encoder costs use bound headers.
    pub(super) fn weight_cache(
        model: &QwenModel,
        text: &Gguf,
        encoder: &Qwen3VlProjector,
    ) -> Result<Value> {
        const MIB: u64 = 1 << 20;
        let plan = match TextPlan::bind(model, text) {
            Ok(plan) => plan,
            Err(error) => return Ok(json!({"unavailable": error.to_string()})),
        };
        let mut decoder = plan.with_prefill_size(2)?.into_resident(model, text, 3)?;
        let mut image = TextPlan::bind(model, text)?
            .with_prefill_size(4)?
            .into_resident(model, text, 9)?;
        let vision = encoder.device_plan(64, 64)?;
        let plain = NativeExecutionProfile::Qwen3VlProbe;
        let combined = NativeExecutionProfile::Qwen3VlMultimodalProbe;
        let baseline = decoder.hag_expected(
            decoder
                .hag_requirements()?
                .0
                .allocation_bytes_for_profile(plain)?,
            2,
            2,
        )?;
        let image_baseline = image.hag_unified_expected(
            &vision,
            image
                .hag_unified_requirements(&vision)?
                .0
                .allocation_bytes_for_profile(combined)?,
            8,
            Some(2),
        )?;
        let mut options = Vec::new();
        for (body, head) in [(64, 32), (512, 0), (0, 512), (512, 512)] {
            decoder = decoder.with_weight_cache(body * MIB, head * MIB)?;
            image = image.with_weight_cache(body * MIB, head * MIB)?;
            let cache = decoder.weight_cache();
            let (config, recording) = decoder.hag_requirements()?;
            let charge = config.allocation_bytes_for_profile(plain)?;
            let ready = decoder.hag_expected(charge, 2, 0)?;
            let scores = decoder.hag_expected(charge, 2, 2)?;
            let (ic, ir) = image.hag_unified_requirements(&vision)?;
            let image_charge = ic.allocation_bytes_for_profile(combined)?;
            let visual = image.hag_unified_expected(&vision, image_charge, 8, Some(2))?;
            let payload = cache.body_bytes + cache.head_bytes;
            ensure!(
                cache == image.weight_cache()
                    && ready.uploaded_weight_bytes == payload
                    && scores.weight_live_bytes == cache.allocation_bytes
                    && visual.weight_live_bytes == cache.allocation_bytes,
                "cache selection or preparation differs between decoder schedules"
            );
            // Two body passes in text, three in the image fixture. Both
            // sample two rows and pay for the first upload at preparation.
            for (before, after, saved) in [
                (baseline, scores, payload),
                (image_baseline, visual, payload + cache.body_bytes),
            ] {
                ensure!(
                    after.uploaded_weight_bytes + saved == before.uploaded_weight_bytes
                        && after.host_write_bytes + saved == before.host_write_bytes
                        && after.host_read_bytes == before.host_read_bytes
                        && after.dispatch_count == before.dispatch_count
                        && after.logical_submissions == before.logical_submissions,
                    "cache traffic disagrees with the uncached schedule"
                );
            }
            options.push(json!({
                "body_budget_bytes": body * MIB, "head_budget_bytes": head * MIB,
                "body_tiles": cache.body_tiles, "head_tiles": cache.head_tiles,
                "body_bytes": cache.body_bytes, "head_bytes": cache.head_bytes,
                "retained_weight_bytes": cache.allocation_bytes,
                "host_cache_metadata_bytes": cache.host_bytes,
                "remaining_stream_slot_bytes": decoder.memory().packed_bytes - cache.allocation_bytes,
                "preparation_upload_bytes": payload,
                "text": {
                    "queue": queue(config, recording, charge)?,
                    "working_bytes": decoder.working_bytes(model, 2, 2)?,
                    "total_upload_bytes": scores.uploaded_weight_bytes,
                    "cached_minus_streamed": delta(scores, baseline),
                },
                "unified_image": {
                    "queue": queue(ic, ir, image_charge)?,
                    "decoder_working_bytes": image.working_bytes(model, 8, 2)?,
                    "total_upload_bytes": visual.uploaded_weight_bytes,
                    "cached_minus_streamed": delta(visual, image_baseline),
                },
            }));
        }
        Ok(json!({
            "gpu_qualified": false, "gpu_serving": false,
            "scope": "Cold preparation plus two scores for the B2 text and B4 unified image fixtures. Body and head budgets are independent. Only packed decoder projections are pinned.",
            "alternatives": options,
        }))
    }

    fn compare_rows(serial: NativeExecutionStats, grouped: NativeExecutionStats) -> Result<Value> {
        let saved = serial
            .logical_submissions
            .checked_sub(grouped.logical_submissions)
            .context("row batching increased the submission count")?;
        ensure!(
            serial.shared_fence_savings == 0
                && saved > 0
                && grouped
                    == NativeExecutionStats {
                        logical_submissions: serial.logical_submissions - saved,
                        shared_fence_savings: saved,
                        ..serial
                    },
            "row batching changed dispatches, storage or payload traffic"
        );
        Ok(json!({
            "serial": counters(serial), "batched": counters(grouped),
            "batched_minus_serial": delta(grouped, serial),
        }))
    }

    pub(super) fn row_batching(
        model: &QwenModel,
        text: &Gguf,
        encoder: &Qwen3VlProjector,
    ) -> Result<Value> {
        use NativeExecutionProfile::{Qwen3VlMultimodalProbe, Qwen3VlProbe, Qwen3VlVisionProbe};
        if let Err(error) = TextPlan::bind(model, text) {
            return Ok(json!({"unavailable": error.to_string()}));
        }
        let vision = encoder.device_plan(64, 64)?;
        let grouped = encoder.device_plan(64, 64)?.with_row_batching();
        let charge = vision
            .hag_requirements()?
            .0
            .allocation_bytes_for_profile(Qwen3VlVisionProbe)?;
        let encoder_only =
            compare_rows(vision.hag_expected(charge)?, grouped.hag_expected(charge)?)?;
        let mut options = Vec::new();
        for (body, head) in [(0, 0), (64u64 << 20, 32u64 << 20)] {
            let decoder = TextPlan::bind(model, text)?
                .with_prefill_size(2)?
                .into_resident(model, text, 3)?
                .with_weight_cache(body, head)?;
            let image = TextPlan::bind(model, text)?
                .with_prefill_size(4)?
                .into_resident(model, text, 9)?
                .with_weight_cache(body, head)?;
            let (config, recording) = decoder.hag_requirements()?;
            let charge = config.allocation_bytes_for_profile(Qwen3VlProbe)?;
            let serial = decoder.hag_expected(charge, 2, 2)?;
            let decoder = decoder.with_row_batching();
            let (batched_config, batched_recording) = decoder.hag_requirements()?;
            let batched_charge = batched_config.allocation_bytes_for_profile(Qwen3VlProbe)?;
            let batched = decoder.hag_expected(batched_charge, 2, 2)?;
            let image_charge = image
                .hag_unified_requirements(&vision)?
                .0
                .allocation_bytes_for_profile(Qwen3VlMultimodalProbe)?;
            let visual = image.hag_unified_expected(&vision, image_charge, 8, Some(2))?;
            let image = image.with_row_batching();
            let combined = image.hag_unified_expected(&grouped, image_charge, 8, Some(2))?;
            options.push(json!({
                "body_budget_bytes": body, "head_budget_bytes": head,
                "text_b2": compare_rows(serial, batched)?,
                "serial_text_recording_bytes": recording.host_bytes()?,
                "batched_text_recording_bytes": batched_recording.host_bytes()?,
                "unified_b4": compare_rows(visual, combined)?,
            }));
        }
        Ok(json!({
            "scope": "Header-only forecasts for independent overwrite rows, one 64×64 still and two sampled scores. No timing measurements.",
            "vision_only": encoder_only, "options": options,
        }))
    }

    pub(super) fn unified(
        model: &QwenModel,
        text: &Gguf,
        encoder: &Qwen3VlProjector,
    ) -> Result<Value> {
        const PROMPT: usize = 8;
        const SAMPLES: usize = 2;
        let profile = NativeExecutionProfile::Qwen3VlMultimodalProbe;
        let text_plan = match TextPlan::bind(model, text) {
            Ok(plan) => plan,
            Err(error) => {
                return Ok(
                    json!({"profile": "Qwen3VlMultimodalProbe", "unavailable": error.to_string()}),
                )
            }
        };
        let plan =
            text_plan
                .with_prefill_size(4)?
                .into_resident(model, text, PROMPT + SAMPLES - 1)?;
        let vision = encoder.device_plan(64, 64)?;
        let (config, recording) = plan.hag_unified_requirements(&vision)?;
        let charge = config.allocation_bytes_for_profile(profile)?;
        let at = |samples| plan.hag_unified_expected(&vision, charge, PROMPT, samples);
        let encoded = at(None)?;
        let ready = at(Some(0))?;
        let first = at(Some(1))?;
        let last = at(Some(SAMPLES))?;
        let memory = vision.resident_memory();
        let scores = 4 * (model.config().vocab() * SAMPLES) as u64;

        // Compare the same prompt and samples across both schedules. Peak
        // memory and page charges are phase-specific, so only sum traffic.
        let v = vision.hag_expected(
            vision
                .hag_requirements()?
                .0
                .allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlVisionProbe)?,
        )?;
        let t = plan.hag_expected_image(
            plan.hag_requirements()?
                .0
                .allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlProbe)?,
            PROMPT,
            vision.grid_width() * vision.grid_height(),
            SAMPLES,
        )?;
        let split = NativeExecutionStats {
            host_read_bytes: v.host_read_bytes + t.host_read_bytes,
            host_write_bytes: v.host_write_bytes + t.host_write_bytes,
            uploaded_weight_bytes: v.uploaded_weight_bytes + t.uploaded_weight_bytes,
            dispatch_count: v.dispatch_count + t.dispatch_count,
            logical_submissions: v.logical_submissions + t.logical_submissions,
            ..Default::default()
        };
        ensure!(
            encoded.tensor_live_bytes == memory.feature_bytes
                && encoded.host_read_bytes + memory.feature_bytes == v.host_read_bytes
                && last.host_read_bytes + memory.feature_bytes == split.host_read_bytes
                && last.uploaded_weight_bytes == split.uploaded_weight_bytes,
            "unified feature handoff disagrees with split queue traffic"
        );
        Ok(json!({
            "profile": "Qwen3VlMultimodalProbe", "gpu_qualified": false, "gpu_serving": false,
            "scope": "One 64×64 still, two four-token chunks and one cached position. All four feature matrices stay on the same device.",
            "queue": queue(config, recording, charge)?,
            "feature_bytes": memory.feature_bytes, "feature_readback_bytes": 0,
            "encoder_host_bytes": memory.host_bytes,
            "decoder_working_bytes_excluding_features": plan.working_bytes(model, PROMPT, SAMPLES)?,
            "finite_checks": checks(profile, last, scores)?,
            "after_encoding": counters(encoded), "after_preparation": counters(ready),
            "after_first_score": counters(first), "expected_counters": counters(last),
            "unified_minus_split": delta(last, split),
        }))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn image_traffic_savings_remain_signed() {
            let text = NativeExecutionStats {
                uploaded_weight_bytes: 10_000,
                ..Default::default()
            };
            let image = NativeExecutionStats {
                uploaded_weight_bytes: 784,
                host_write_bytes: 256_032,
                ..Default::default()
            };
            let report = delta(image, text);
            assert_eq!(report["uploaded_weight_bytes"], -9_216);
            assert_eq!(report["host_write_bytes"], 256_032);
        }

        #[test]
        fn status_counts_exclude_feature_and_score_rows() -> Result<()> {
            for profile in [
                NativeExecutionProfile::Qwen3VlVisionProbe,
                NativeExecutionProfile::Qwen3VlMultimodalProbe,
                NativeExecutionProfile::Qwen3VlProbe,
            ] {
                let mut stats = NativeExecutionStats::default();
                let output = 262_144;
                assert!(checks(profile, stats, output).is_err());
                stats.host_read_bytes = output + 3 * 256;
                assert_eq!(checks(profile, stats, output)?, 3);
                stats.host_read_bytes += 1;
                assert!(checks(profile, stats, output).is_err());
            }
            Ok(())
        }
    }
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
mod image_hag {
    use super::*;
    use beholdd_model::qwen3vl_vision::DeviceVisionPlan;

    pub(super) fn row_batching(_: &QwenModel, _: &Gguf, _: &Qwen3VlProjector) -> Result<Value> {
        Ok(json!({"unavailable": "build on Linux with --features hag-native for row batching"}))
    }

    pub(super) fn weight_cache(_: &QwenModel, _: &Gguf, _: &Qwen3VlProjector) -> Result<Value> {
        Ok(
            json!({"unavailable": "build on Linux with --features hag-native for weight cache traffic"}),
        )
    }

    pub(super) fn unified(_: &QwenModel, _: &Gguf, _: &Qwen3VlProjector) -> Result<Value> {
        Ok(
            json!({"unavailable": "build on Linux with --features hag-native for the unified image queue"}),
        )
    }

    pub(super) fn encoder(_: &DeviceVisionPlan<'_>) -> Result<Value> {
        Ok(
            json!({"unavailable": "build on Linux with --features hag-native for the image encoder queue"}),
        )
    }

    pub(super) fn decoder(_: &QwenModel, _: &Gguf) -> Result<Value> {
        Ok(
            json!({"unavailable": "build on Linux with --features hag-native for the image decoder queue"}),
        )
    }
}

// The encoder can be costed independently of the language matrix schedule.
// Match its output size to the CPU encoder forecast, even on non-HAG builds.
fn device_vision_report(encoder: &Qwen3VlProjector) -> Result<Value> {
    let mut options = Vec::new();
    for (width, height) in [(32, 32), (64, 64), (64, 96), (768, 768)] {
        let device = encoder.device_plan(width, height)?;
        let memory = device.memory();
        let cpu = encoder.memory_plan(width, height)?;
        ensure!(
            memory.feature_bytes == cpu.feature_bytes(),
            "projector feature geometry disagrees"
        );
        options.push(json!({
            "width": width, "height": height, "rgb8_bytes": width * height * 3,
            "patch_positions": cpu.image_tokens() * 4, "image_tokens": cpu.image_tokens(),
            "feature_bytes": memory.feature_bytes,
            "peak_packed_bytes": memory.packed_bytes,
            "peak_tensor_bytes": memory.tensor_bytes,
            "peak_source_read_bytes": memory.source_tile_bytes,
            "host_bytes_including_features": memory.host_bytes,
            "native": image_hag::encoder(&device)?,
        }));
    }
    Ok(json!({
        "profile": "Qwen3VlVisionProbe", "gpu_qualified": false, "gpu_serving": false,
        "scope": "Independent RGB8 encoder queues for one still each. Host work includes all four output matrices. Input pixels, transfer staging, source caches and recording metadata are separate.",
        "deepstack_encoder_blocks": encoder.deepstack_layers(),
        "alternatives": options,
    }))
}

fn streamed_text(model: &QwenModel, text: &Gguf, inventory: &Coverage) -> Result<Value> {
    // The isolated head remains inspectable even on an unrecognized body.
    let mut plan = match TextPlan::bind(model, text) {
        Ok(plan) => plan,
        Err(error) => {
            return Ok(json!({"profile": "Qwen3VlProbe", "unavailable": error.to_string()}))
        }
    };
    let head = HeadPlan::bind(model, text)?;
    let memory = plan.memory();
    let body = Traffic::body(plan.body_cost());
    let logits = Traffic::head(head.geometry())?;
    let total = body.plus(logits);
    let mut formats = BTreeMap::new();
    for name in ["Q4_K", "Q5_K", "Q6_K", "IQ4_XS"] {
        let encoding = inventory
            .by_encoding
            .get(name)
            .with_context(|| format!("missing streamed text encoding {name}"))?;
        formats.insert(name, encoding);
    }
    let matrices = formats.values().map(|e| e.tensors).sum::<usize>();
    let packed = formats.values().map(|e| e.payload_bytes).sum::<u64>();
    let embedding = text.get("token_embd.weight").context("missing embedding")?;
    let row_bytes = PackedRowPlan::new(embedding, LIMITS)?
        .row_range(0..1)?
        .nbytes();
    ensure!(
        matrices == 254
            && packed
                .checked_sub(embedding.nbytes())
                .and_then(|n| n.checked_add(row_bytes))
                == Some(total.packed_read_and_upload_bytes),
        "streamed text plan and packed matrix inventory disagree"
    );
    let scalar_queue = streamed_queue_cost(&plan)?;
    let mut chunks = Vec::new();
    for width in [1, 2, 4] {
        plan = plan.with_prefill_size(width)?;
        let peak = plan.memory();
        chunks.push(json!({
            "positions": width,
            "body": Traffic::prefill(plan.body_cost(), row_bytes, width as u64),
            "peak_tensor_bytes": peak.tensor_bytes,
            "peak_host_row_bytes": peak.host_row_bytes,
            "queue": streamed_queue_cost(&plan)?,
        }));
    }
    let initialization = head.memory(HeadSchedule::Streamed).tensor_bytes;
    let mut probe = Traffic::prefill(plan.body_cost(), row_bytes, 2)
        .plus(logits)
        .plus(total);
    probe.host_write_bytes += initialization;
    let ffn = device_ffn_report(plan, row_bytes, logits, initialization)?;
    let resident = resident_report(model, text)?;
    Ok(json!({
        "profile": "Qwen3VlProbe", "gpu_qualified": false, "full_graph_available": false,
        "matrix_tensors": matrices, "matrix_payload_bytes": packed, "by_encoding": formats,
        "device_ffn": ffn, "resident_text": resident,
        "resident_image": image_hag::decoder(model, text)?,
        "schedule": "Scalar costs are per position. Prefill shares projection uploads within each chunk. Each text token uses its own embedding and fences.",
        "prefill_chunks": chunks,
        "block_probe": {
            "prompt_positions": 2, "cached_positions": 1, "sampled_rows": 2,
            "includes_head_initialization": true, "traffic": probe
        },
        "selected_embedding_bytes": row_bytes,
        "persistent_head_initialization_bytes": initialization,
        "per_evaluated_position": body, "extra_per_sampled_row": logits,
        "position_with_logits": total,
        "peak_source_read_bytes": memory.source_tile_bytes,
        "peak_host_row_bytes": memory.host_row_bytes,
        "peak_packed_bytes": memory.packed_bytes,
        "peak_tensor_bytes": memory.tensor_bytes,
        "streamed_queue": scalar_queue,
        "cpu_operations": "Normalization, rotary positions, attention, KV, SwiGLU, residuals and sampling.",
    }))
}

fn matching(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
}

fn rehearse(gguf: &Gguf, head: &GgufTensor, plan: &HeadPlan) -> Result<Value> {
    let rows = plan.geometry();
    ensure!(
        available_memory()?.effective_available_bytes() >= head.nbytes() + (512 << 20),
        "resident CPU rehearsal needs one packed head plus 512 MiB headroom"
    );
    let source = ResidentSource::new(gguf);
    let input: Vec<f32> = (0..rows.cols())
        .map(|i| ((i * 37 + 11) % 257) as f32 / 128.0 - 1.0)
        .collect();
    let device = CpuExecutionDevice::new();
    let mut streamed = plan.prepare_streamed(
        &device,
        &source,
        plan.memory(HeadSchedule::Streamed),
        &mut || Ok(()),
    )?;
    let actual = streamed.project(&input, &mut || Ok(()))?;
    let stats = streamed.stats();
    drop(streamed);
    let tiles = plan.tiles() as u64;
    ensure!(
        stats.completed_tiles == tiles
            && stats.submission_attempts == tiles
            && stats.read_attempts == tiles
            && stats.peak_read_bytes == rows.peak_read_bytes() as u64
            && stats.returned_read_bytes == head.nbytes()
            && stats.uploaded_bytes == head.nbytes(),
        "recorded head did not follow its exact tile plan"
    );
    // The two paths share CPU arithmetic. Deliberately use a different
    // partition to catch misplaced or omitted rows in the command schedule.
    let expected = weights::matvec(
        head,
        &source,
        &Cpu::new(),
        &input,
        ReadLimits::default(),
        &mut || Ok(()),
    )?;
    ensure!(
        matching(&actual, &expected),
        "streamed and direct CPU head results differ"
    );
    let mut resident = plan.prepare_resident(
        &device,
        &source,
        plan.memory(HeadSchedule::Resident),
        &mut || Ok(()),
    )?;
    let prepared = resident.stats();
    ensure!(
        prepared.read_attempts == tiles
            && prepared.uploaded_bytes == head.nbytes()
            && prepared.returned_read_bytes == head.nbytes()
            && prepared.peak_read_bytes == rows.peak_read_bytes() as u64
            && prepared.submission_attempts == 0,
        "resident tile preparation differs"
    );
    let changed = input.iter().map(|v| -0.5 * v).collect::<Vec<_>>();
    let second = weights::matvec(
        head,
        &source,
        &Cpu::new(),
        &changed,
        ReadLimits::default(),
        &mut || Ok(()),
    )?;
    ensure!(
        expected != second,
        "head is insensitive to the changed input, cannot check replay"
    );
    for (values, reference) in [(&input, &expected), (&changed, &second)] {
        let actual = resident.project(values, &mut || Ok(()))?;
        ensure!(
            matching(&actual, reference),
            "resident and direct CPU head results differ"
        );
    }
    let replayed = resident.stats();
    ensure!(
        replayed.submission_attempts == 2
            && replayed.completed_tiles == 2 * tiles
            && replayed.read_attempts == prepared.read_attempts
            && replayed.uploaded_bytes == prepared.uploaded_bytes,
        "resident projection reloaded weights or skipped work"
    );
    Ok(json!({
        "backend": device.name(), "bitwise_equal_finite_scores": actual.len(),
        "completed_tiles": stats.completed_tiles, "resident_replays_checked": 2,
        "recorded_upload_bytes": stats.uploaded_bytes,
        "recorded_peak_read_bytes": stats.peak_read_bytes,
    }))
}

fn report(text: &Gguf, projector: &Gguf, check: bool) -> Result<Value> {
    let model = QwenModel::load(text)?;
    let encoder = Qwen3VlProjector::bind(projector, &model)?;
    model.validate_device(&Cpu::new())?;
    let language = inventory(text, false)?;
    let vision = inventory(projector, true)?;
    ensure!(
        language.payload_bytes == model.weight_memory()?.checkpoint_bytes()
            && vision.payload_bytes == encoder.weight_bytes(),
        "manifest accounting mismatch"
    );
    let streamed = streamed_text(&model, text, &language)?;
    let dense_denial = model
        .dense_model_plan_on_demand(2048, 512)
        .err()
        .context("dense planner changed, revisit the Qwen3-VL graph assessment")?;
    let head = text
        .get("output.weight")
        .context("report requires an untied output head")?;
    let target = match HeadPlan::bind(&model, text) {
        Ok(plan) => {
            let rows = plan.geometry();
            let x = rows.cols() * 4;
            let y = rows.rows() * 4;
            json!({
                "name": "output.weight", "kind": head.kind().name(),
                "profile": "Qwen35Probe", "operator": "overwrite matvec after final normalization",
                "rows": rows.rows(), "columns": rows.cols(), "row_bytes": rows.row_bytes(),
                "tile_rows": rows.tile_rows(), "tiles": plan.tiles(),
                "streamed_weight_bytes_per_token": head.nbytes(),
                "resident_initial_weight_bytes": head.nbytes(), "resident_replay_weight_bytes": 0,
                "peak_source_read_bytes": rows.peak_read_bytes(),
                "host_to_device_input_bytes": x, "device_to_host_score_bytes": y,
                "tensor_initialization_write_bytes": x+y,
                "sentinel_write_bytes_per_projection": y,
                "streamed_queue": queue_cost(&plan, HeadSchedule::Streamed)?,
                "resident_queue": queue_cost(&plan, HeadSchedule::Resident)?,
                "cpu_rehearsal": if check { rehearse(text, head, &plan)? } else { Value::Null },
            })
        }
        Err(e) if !check => json!({"unavailable": e.to_string()}),
        Err(e) => return Err(e),
    };
    Ok(json!({
        "schema": 1, "gpu_opened": false, "gpu_qualified": false,
        "full_graph_available": false, "gpu_serving": false,
        "resident_dense_plan_refusal": dense_denial.to_string(),
        "scope": "Eligibility counts and the isolated head use Qwen35Probe. Qwen3VlMultimodalProbe keeps image features on one queue. Qwen3VlVisionProbe and Qwen3VlProbe remain available for independent stage checks. No GPU serving is enabled.",
        "graph_gaps": [
            "DenseQwen3 uses a separate BF16/Q8_0 library and a tied Q8_0 vocabulary graph.",
            "The unified diagnostic still streams matrix tiles and reads vocabulary scores for host sampling.",
            "Native image operators and end-to-end generation await numerical, resource and timing qualification. Serving stays on CPU."
        ],
        "memory_scope": "Queue estimates describe separate alternatives. Host buffers, file cache, process and driver overhead require separate budgets.",
        "streamed_text": streamed,
        "device_vision": device_vision_report(&encoder)?,
        "unified_image": image_hag::unified(&model, text, &encoder)?,
        "resident_weight_cache": image_hag::weight_cache(&model, text, &encoder)?,
        "row_batching": image_hag::row_batching(&model, text, &encoder)?,
        "language": language, "vision": vision, "first_offload_target": target,
    }))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: qwen3vl_hag_coverage TEXT.gguf mmproj-F16.gguf [--check-head]";
    let language = PathBuf::from(args.next().context(usage)?);
    let projector = PathBuf::from(args.next().context(usage)?);
    let check = match args.next() {
        None => false,
        Some(flag) if flag == "--check-head" => true,
        _ => anyhow::bail!(usage),
    };
    ensure!(args.next().is_none(), usage);
    check_checkpoint_storage([&language, &projector], StorageOverride::RefuseUnsafe)?;
    let report = report(
        &Gguf::open_single(language)?,
        &Gguf::open_single(projector)?,
        check,
    )?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Write,
        sync::atomic::{AtomicUsize, Ordering},
    };

    fn fixture(name: &str, kind: u32, rows: usize) -> Result<Gguf> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let file = std::env::temp_dir().join(format!(
            "vl-coverage-{}-{}.gguf",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(256u64.to_le_bytes());
        bytes.extend((rows as u64).to_le_bytes());
        bytes.extend(kind.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        let (block, size) = beholdd_core::ggml_block_geometry(kind).unwrap();
        let start = bytes.len().next_multiple_of(32);
        bytes.resize(start + rows * (256 / block * size), 0);
        fs::File::create_new(&file)?.write_all(&bytes)?;
        let checkpoint = Gguf::open_single(&file);
        fs::remove_file(file)?;
        checkpoint
    }

    #[test]
    fn grouping_preserves_operator_and_merger_names() {
        assert_eq!(
            group_name("blk.15.ffn_down.weight"),
            "blk.*.ffn_down.weight"
        );
        assert_eq!(group_name("v.blk.17.ln2.bias"), "v.blk.*.ln2.bias");
        assert_eq!(group_name("v.patch_embd.weight.1"), "v.patch_embd.weight.1");
        assert_ne!(group_name("mm.0.weight"), group_name("mm.2.weight"));
    }

    #[test]
    fn selected_row_counts_only_one_transfer() -> Result<()> {
        let report = inventory(&fixture("token_embd.weight", 12, 513)?, false)?;
        assert_eq!(report.eligible_matrix_payload_bytes, 513 * 144);
        assert_eq!(report.by_encoding["Q4_K"].payload_bytes, 513 * 144);
        assert_eq!(report.by_encoding["Q4_K"].tensors, 1);
        assert_eq!(report.eligible_read_bytes, 144);
        assert_eq!(report.eligible_dispatches, 1);
        Ok(())
    }

    #[test]
    fn final_partial_tile_is_counted_and_mismatches_are_detected() -> Result<()> {
        let gguf = fixture("output.weight", 14, 513)?;
        let report = inventory(&gguf, false)?;
        assert_eq!(report.eligible_read_bytes, 513 * 210);
        assert_eq!(report.eligible_dispatches, 2);
        assert!(!matching(&[f32::NAN], &[f32::NAN]));
        assert!(!matching(&[1.0], &[1.0, 2.0]));
        Ok(())
    }

    #[test]
    fn body_cost_includes_lookup_and_only_sampled_positions_add_a_head() -> Result<()> {
        let gguf = fixture("output.weight", 14, 513)?;
        let rows = PackedRowPlan::new(gguf.get("output.weight").unwrap(), LIMITS)?;
        let lookup = Traffic::body(BodyCost {
            packed_bytes: 144,
            tiles: 1,
            allocated_bytes: 1024,
            readback_bytes: 1024,
        });
        let combined = lookup.plus(Traffic::head(&rows)?);
        // One selected embedding row, one full head tile and a one-row tail.
        assert_eq!(lookup.fenced_dispatches, 1);
        assert_eq!(combined.fenced_dispatches, 3);
        assert_eq!(combined.packed_read_and_upload_bytes, 144 + 513 * 210);
        assert_eq!(
            combined.host_write_bytes,
            144 + 2048 + 4 + 513 * 210 + 4 * (256 + 513)
        );
        assert_eq!(combined.host_read_bytes, 1024 + 4 * 513);
        Ok(())
    }

    #[test]
    fn prefill_reuses_uploads_but_keeps_embedding_rows_and_fences() {
        let cost = BodyCost {
            packed_bytes: 144 + 513 * 210,
            tiles: 3,
            allocated_bytes: 1024 + 4 * (256 + 513),
            readback_bytes: 1024 + 4 * 513,
        };
        assert_eq!(Traffic::prefill(cost, 144, 1), Traffic::body(cost));
        for width in [2, 4] {
            let chunk = Traffic::prefill(cost, 144, width);
            assert_eq!(chunk.uploaded_tiles, 2 + width);
            assert_eq!(chunk.fenced_dispatches, 3 * width);
            assert_eq!(chunk.packed_read_and_upload_bytes, width * 144 + 513 * 210);
            assert_eq!(
                chunk.host_write_bytes,
                width * (144 + 2 * cost.allocated_bytes + 4) + 513 * 210
            );
            assert_eq!(chunk.host_read_bytes, width * cost.readback_bytes);
        }
    }

    #[test]
    fn qwen35_eligibility_still_excludes_additional_formats_and_f16() -> Result<()> {
        for (kind, vision) in [(13, false), (23, false), (1, true)] {
            let gguf = fixture("matrix", kind, 1)?;
            let report = inventory(&gguf, vision)?;
            assert!(report.payload_bytes > 0);
            assert_eq!(report.eligible_matrix_tensors, 0);
            assert_eq!(report.eligible_read_bytes, 0);
            assert_eq!(report.eligible_dispatches, 0);
            assert!(PackedRowPlan::new(gguf.get("matrix").unwrap(), LIMITS).is_err());
        }
        Ok(())
    }
}
