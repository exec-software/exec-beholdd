//! Inspect an 8B Qwen3-VL GGUF pair without opening a GPU. The default path
//! reads headers only. --check-head also rehearses the packed output projection
//! with CPU command submission, then checks each logit via a separate row walk.
//!
//! cargo run -p beholdd-model --release --features hag-native \
//!   --example qwen3vl_hag_coverage -- TEXT.gguf mmproj-F16.gguf [--check-head]

use std::{collections::BTreeMap, path::PathBuf};

use anyhow::{ensure, Context, Result};
use beholdd_backend::{
    cpu::Cpu,
    execution::{
        CommandList, CpuExecutionDevice, ExecutionDevice, F32TensorView, LinearMode, RecordedBatch,
    },
    Weight,
};
use beholdd_format::{Gguf, GgufTensor};
use beholdd_memory::{
    available_memory, check_checkpoint_storage, ResidentSource, StorageOverride, WeightAccess,
    WeightSource,
};
use beholdd_model::{
    qwen35::{
        recorded_weights::{PackedRowPlan, StreamStats},
        weights::{self, ReadLimits},
    },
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
                1 => "no F16 kernel",
                0 => "visual parameter, no encoder graph",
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
fn queue_cost(peak: usize, tensors: usize, weights: u64) -> Result<Value> {
    use beholdd_backend::hag::native_execution::{
        NativeExecutionConfig, NativeExecutionProfile, NativeRecordingFootprint,
    };
    let config = NativeExecutionConfig {
        weight_capacity_bytes: u32::try_from(peak.next_multiple_of(4))?,
        tensor_capacity_bytes: u32::try_from(tensors)?,
        auxiliary_capacity_bytes: 4096,
    };
    let recording = NativeRecordingFootprint {
        batches: 1,
        dispatches: weights,
        weight_allocations: weights,
        tensor_allocations: 2,
        retained_allocation_references: weights + 2,
        max_batch_commands: weights,
        max_batch_dispatches: weights,
        ..Default::default()
    };
    Ok(json!({
        "weight_arena_bytes": config.weight_capacity_bytes,
        "tensor_arena_bytes": config.tensor_capacity_bytes,
        "auxiliary_arena_bytes": config.auxiliary_capacity_bytes,
        "page_rounded_gpu_charge_bytes": config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen35Probe)?,
        "host_recording_metadata_estimate_bytes": recording.host_bytes()?,
    }))
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn queue_cost(_: usize, _: usize, _: u64) -> Result<Value> {
    Ok(json!({"unavailable": "build on Linux with --features hag-native for the queue charge"}))
}

fn head_plan(tensor: &GgufTensor) -> Result<PackedRowPlan> {
    let plan = PackedRowPlan::new(tensor, LIMITS)?;
    ensure!(
        plan.rows() <= LIMITS.decoded_bytes / 4,
        "oversized head output"
    );
    ensure!(
        plan.row_range(0..plan.rows())?.nbytes() == tensor.nbytes(),
        "head range mismatch"
    );
    Ok(plan)
}

// Each command retains its prepared tile. The runner can reuse this batch
// after changing the input, with no source access between tokens.
fn record_resident(
    device: &dyn ExecutionDevice,
    source: &dyn WeightSource,
    head: &GgufTensor,
    plan: &PackedRowPlan,
    x: &F32TensorView,
    y: &F32TensorView,
) -> Result<RecordedBatch> {
    let mut commands = CommandList::new();
    let mut uploaded = 0;
    for first in (0..plan.rows()).step_by(plan.tile_rows()) {
        let end = (first + plan.tile_rows()).min(plan.rows());
        let range = plan.row_range(first..end)?;
        let tile = source.load_range(&range, WeightAccess::Cyclic)?;
        let packed = device.upload_weight(&Weight {
            bytes: tile.bytes(),
            kind: head.kind(),
            rows: end - first,
            cols: plan.cols(),
        })?;
        uploaded += packed.byte_len() as u64;
        let weight = device.prepare_weight(&packed)?;
        commands.linear(
            &y.view(first, end - first)?,
            x,
            &weight,
            LinearMode::Overwrite,
        )?;
    }
    ensure!(
        uploaded == head.nbytes(),
        "resident head upload size differs"
    );
    Ok(device.record(&commands)?)
}

fn matching(actual: &[f32], expected: &[f32]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
}

fn rehearse(gguf: &Gguf, head: &GgufTensor, plan: &PackedRowPlan) -> Result<Value> {
    ensure!(
        available_memory()?.effective_available_bytes() >= head.nbytes() + (512 << 20),
        "resident CPU rehearsal needs one packed head plus 512 MiB headroom"
    );
    let source = ResidentSource::new(gguf);
    let input: Vec<f32> = (0..plan.cols())
        .map(|i| ((i * 37 + 11) % 257) as f32 / 128.0 - 1.0)
        .collect();
    let device = CpuExecutionDevice::new();
    let x = device.upload_f32(&input)?;
    let y = device.upload_f32(&vec![f32::NAN; plan.rows()])?;
    let mut stats = StreamStats::default();
    plan.execute_rows(
        &device,
        &source,
        0..plan.rows(),
        &x.full_view(),
        &y.full_view(),
        LinearMode::Overwrite,
        &mut stats,
        &mut || Ok(()),
    )?;
    let tiles = plan.rows().div_ceil(plan.tile_rows()) as u64;
    ensure!(
        stats.completed_tiles == tiles
            && stats.submission_attempts == tiles
            && stats.read_attempts == tiles
            && stats.peak_read_bytes == plan.peak_read_bytes() as u64
            && stats.returned_read_bytes == head.nbytes()
            && stats.uploaded_bytes == head.nbytes(),
        "recorded head did not follow its exact tile plan"
    );
    let mut actual = vec![0.0; plan.rows()];
    device.read_f32(&y.full_view(), &mut actual)?;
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
    let resident = record_resident(&device, &source, head, plan, &x.full_view(), &y.full_view())?;
    ensure!(
        resident.len() as u64 == tiles,
        "resident tile count differs"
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
        device.write_f32(&x.full_view(), values)?;
        actual.fill(f32::NAN);
        device.write_f32(&y.full_view(), &actual)?;
        device.wait(&device.submit(&resident)?)?;
        device.read_f32(&y.full_view(), &mut actual)?;
        ensure!(
            matching(&actual, reference),
            "resident and direct CPU head results differ"
        );
    }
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
    let dense_denial = model
        .dense_model_plan_on_demand(2048, 512)
        .err()
        .context("dense planner changed, revisit the Qwen3-VL graph assessment")?;
    let head = text
        .get("output.weight")
        .context("report requires an untied output head")?;
    let target = match head_plan(head) {
        Ok(plan) => {
            let x = plan.cols() * 4;
            let y = plan.rows() * 4;
            json!({
                "name": "output.weight", "kind": head.kind().name(),
                "profile": "Qwen35Probe", "operator": "overwrite matvec after final normalization",
                "rows": plan.rows(), "columns": plan.cols(), "row_bytes": plan.row_bytes(),
                "tile_rows": plan.tile_rows(), "tiles": plan.rows().div_ceil(plan.tile_rows()),
                "streamed_weight_bytes_per_token": head.nbytes(),
                "resident_initial_weight_bytes": head.nbytes(), "resident_replay_weight_bytes": 0,
                "peak_source_read_bytes": plan.peak_read_bytes(),
                "host_to_device_input_bytes": x, "device_to_host_score_bytes": y,
                "tensor_initialization_write_bytes": x+y,
                "streamed_queue": queue_cost(plan.peak_read_bytes(), x+y, 1)?,
                "resident_queue": queue_cost(usize::try_from(head.nbytes())?, x+y,
                    plan.rows().div_ceil(plan.tile_rows()) as u64)?,
                "cpu_rehearsal": if check { rehearse(text, head, &plan)? } else { Value::Null },
            })
        }
        Err(e) if !check => json!({"unavailable": e.to_string()}),
        Err(e) => return Err(e),
    };
    Ok(json!({
        "schema": 1, "gpu_opened": false, "gpu_qualified": false,
        "full_graph_available": false,
        "resident_dense_plan_refusal": dense_denial.to_string(),
        "scope": "Qwen35Probe matrix and row geometry only. Counts describe one language position with logits. No model serving or CPU fallback.",
        "graph_gaps": [
            "DenseQwen3 uses a separate BF16/Q8_0 library and a tied Q8_0 vocabulary graph.",
            "The language graph needs mixed quantization, 12288-wide FFN slicing, DeepStack injection and multimodal rotary positions.",
            "The projector needs F16 patch and affine projections, positional interpolation, LayerNorm, GELU and bidirectional attention."
        ],
        "memory_scope": "Queue figures cover the isolated output head, one alternative at a time. Host buffers, file cache, process and driver overhead and all other operators require separate budgets.",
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
        if kind == 14 {
            // One Q6_K block per row. Vary the F16 scale across the tile
            // boundary so a repeated tile or a stale second replay is visible.
            for (index, row) in bytes[start..].chunks_exact_mut(size).enumerate() {
                row[192..208].fill(1);
                row[208..].copy_from_slice(&(0x3400 | (index as u16 & 1023)).to_le_bytes());
            }
        }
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
    fn final_partial_tile_is_counted_and_rehearsed() -> Result<()> {
        let gguf = fixture("output.weight", 14, 513)?;
        let report = inventory(&gguf, false)?;
        assert_eq!(report.eligible_read_bytes, 513 * 210);
        assert_eq!(report.eligible_dispatches, 2);
        let t = gguf.get("output.weight").unwrap();
        let check = rehearse(&gguf, t, &head_plan(t)?)?;
        assert_eq!(check["recorded_peak_read_bytes"], 512 * 210);
        assert_eq!(check["bitwise_equal_finite_scores"], 513);
        assert_eq!(check["resident_replays_checked"], 2);
        assert!(!matching(&[f32::NAN], &[f32::NAN]));
        assert!(!matching(&[1.0], &[1.0, 2.0]));
        Ok(())
    }

    #[test]
    fn unsupported_quantizers_and_f16_are_never_counted_as_packed_tiles() -> Result<()> {
        for (kind, vision) in [(13, false), (23, false), (1, true)] {
            let gguf = fixture("matrix", kind, 1)?;
            let report = inventory(&gguf, vision)?;
            assert!(report.payload_bytes > 0);
            assert_eq!(report.eligible_matrix_tensors, 0);
            assert_eq!(report.eligible_read_bytes, 0);
            assert_eq!(report.eligible_dispatches, 0);
            assert!(head_plan(gguf.get("matrix").unwrap()).is_err());
        }
        Ok(())
    }

    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    #[test]
    fn queue_cost_includes_library_command_and_guards() -> Result<()> {
        let cost = queue_cost(1_720_320, 624_128, 1)?;
        assert!(
            cost["page_rounded_gpu_charge_bytes"].as_u64().unwrap()
                > 1_720_320 + 624_128 + 4096 + 7 * 4096
        );
        assert!(
            cost["host_recording_metadata_estimate_bytes"]
                .as_u64()
                .unwrap()
                > 0
        );
        Ok(())
    }
}
