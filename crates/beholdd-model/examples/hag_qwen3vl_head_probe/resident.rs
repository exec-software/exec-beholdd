//! Full text graph with resident activations and a private bounded KV cache.
//! Compare every vocabulary row to an independently executed CPU reference.
//! Only explicit native execution can request a non-bitwise score comparison.

pub(super) mod cached;
mod decode;

use super::*;
use beholdd_backend::{
    execution::CpuExecutionDevice, hag::native_execution::NativeExecutionConfig,
};
use beholdd_memory::{StreamingSource, WeightSource};
use beholdd_model::qwen3vl_vision::{encoder::VisionFeatures, ResidentVisionFeatures};
use beholdd_model::{
    qwen3vl_body::{ResidentPlan, ResidentStats, TextMemory, TextPlan},
    DecodeOutput, GenerationFinishReason,
};
use scores::{Scores, Tolerance};
use std::{cell::Cell, sync::Arc};

const VL: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;
const CEILING: u64 = 8 * MIB;
const CAPACITY: usize = 3;
const KV: u64 = 884_736;
const NORM_READS: u64 = 36 * 4 + 1;
const NORM_BYTES: u64 = 4 * (36 * (2 * 4096 + 2 * 128) + 4096);
const MEMORY: TextMemory = TextMemory {
    packed_bytes: TILE,
    // KV, 145 F32 norms, shared B2 activation storage and checker.
    tensor_bytes: KV + NORM_BYTES + 870_912 + 276,
    source_tile_bytes: TILE,
    host_row_bytes: SCORES + 262_144,
};

pub(super) struct Target {
    node: PathBuf,
    minor: u8,
    pub(super) tolerance: Tolerance,
}

pub(super) struct Inputs {
    pub(super) text: PathBuf,
    pub(super) projector: PathBuf,
    pub(super) native: Option<Target>,
    pub(super) batch_rows: bool,
    batch_heads: bool,
    prefetch_next_tile: bool,
    decode_profile: bool,
}

fn inputs(args: &[OsString], trace: Option<&OsStr>) -> Result<(Inputs, bool)> {
    // Strip only here, not in parse_modes: vision and unified use that parser too.
    let (args, prefetch_next_tile) = match args {
        [rest @ .., flag] if flag == "--prefetch-next-tile" => (rest, true),
        _ => (args, false),
    };
    let (args, batch_heads) = match args {
        [rest @ .., flag] if flag == "--batch-heads" => (rest, true),
        _ => (args, false),
    };
    let (cpu, gpu, cached) = match args.first().and_then(|s| s.to_str()) {
        Some("--cpu-decode" | "--native-decode") => ("--cpu-decode", "--native-decode", true),
        Some("--cpu-cached" | "--native-cached") => ("--cpu-cached", "--native-cached", true),
        _ => ("--cpu-resident", "--native-resident", false),
    };
    let mut opts = parse_modes(args, trace, cpu, gpu)?;
    opts.decode_profile = cpu == "--cpu-decode";
    ensure!(!batch_heads || opts.decode_profile, USAGE);
    opts.batch_heads = batch_heads;
    ensure!(
        !opts.decode_profile || opts.batch_rows,
        "decode profile requires --batch-rows"
    );
    opts.prefetch_next_tile = prefetch_next_tile;
    Ok((opts, cached))
}

pub(super) fn parse_modes(
    args: &[OsString],
    trace: Option<&OsStr>,
    cpu: &str,
    gpu: &str,
) -> Result<Inputs> {
    let (args, batch_rows) = match args {
        [rest @ .., flag] if flag == "--batch-rows" => (rest, true),
        _ => (args, false),
    };
    let (text, projector, native) = match args {
        [mode, text, projector] if mode == cpu => (text, projector, None),
        [mode, node, text, projector, a, atol, r, rtol]
            if mode == gpu && a == "--atol" && r == "--rtol" =>
        {
            (
                text,
                projector,
                Some(Target {
                    node: node.into(),
                    minor: render_minor(node, trace)?,
                    tolerance: Tolerance::parse(atol, rtol)?,
                }),
            )
        }
        _ => anyhow::bail!(USAGE),
    };
    ensure!(
        Path::new(text).is_absolute() && Path::new(projector).is_absolute(),
        USAGE
    );
    Ok(Inputs {
        text: text.into(),
        projector: projector.into(),
        native,
        batch_rows,
        batch_heads: false,
        prefetch_next_tile: false,
        decode_profile: false,
    })
}

// Q, K, V, gate and up overwrite their destinations. The other two
// matrices in each block accumulate into the residual and stay serial.
const OVERWRITE_TILES: u64 = 36 * (8 + 2 + 2 + 24 + 24);
const TEXT_SAVED: u64 = OVERWRITE_TILES; // B2
pub(super) const IMAGE_DECODER_SAVED: u64 = 6 * OVERWRITE_TILES; // B4 + B4

// Pin the independent 36-layer fixture totals at preparation, after B2
// prefill and after the single cached row. Only score rows and 256-byte
// statuses are read back. No activation or cache payloads are transferred.
fn schedule(plan: &ResidentPlan, charge: u64, pinned: u64) -> Result<[NativeExecutionStats; 3]> {
    let forecast = plan.hag_forecast(charge, PROMPT_IDS.len())?;
    // Pinning moves one read of each selected tile into preparation. The
    // first score breaks even. The second score skips that payload once.
    pinned_stages(
        charge,
        MEMORY.tensor_bytes,
        pinned,
        if plan.row_batching() { TEXT_SAVED } else { 0 },
        |_| 0,
        [
            (0, 0, pinned, 4_221_988 + pinned, 0),
            (13_622, 25_899, 4_791_452_160, 4_816_546_416, 728_064),
            (
                20_835,
                39_233,
                9_582_902_016 - pinned,
                9_618_813_832 - pinned,
                1_456_128,
            ),
        ],
        forecast,
    )
}

pub(super) fn pinned_stages<const N: usize>(
    charge: u64,
    tensor_bytes: u64,
    pinned: u64,
    prefill_savings: u64,
    head_groups: impl Fn(usize) -> u64,
    totals: [(u64, u64, u64, u64, u64); N],
    planned: impl Fn(usize) -> Result<NativeExecutionStats>,
) -> Result<[NativeExecutionStats; N]> {
    let mut stages = [NativeExecutionStats::default(); N];
    for (n, (submissions, dispatches, packed, writes, reads)) in totals.into_iter().enumerate() {
        stages[n] = planned(n)?;
        let rows = if n == 0 { 0 } else { prefill_savings };
        // One weighted quartet replaces four logical commands but shares
        // two distinct fences. Scratch bytes stay fixed; three epsilons go.
        let groups = head_groups(n);
        let reference = NativeExecutionStats {
            allocation_bytes: charge,
            tensor_live_bytes: tensor_bytes,
            tensor_peak_bytes: tensor_bytes,
            weight_live_bytes: pinned,
            weight_peak_bytes: pinned + if n == 0 { 0 } else { TILE },
            auxiliary_peak_bytes: if n == 0 { 0 } else { 16_388 },
            uploaded_weight_bytes: packed,
            host_write_bytes: writes
                .checked_sub(12 * groups)
                .context("invalid scalar savings")?,
            host_read_bytes: reads,
            dispatch_attempts: dispatches,
            dispatch_count: dispatches,
            logical_submissions: submissions
                .checked_sub(rows + 3 * groups)
                .context("invalid logical submission savings")?,
            shared_fence_savings: rows + 6 * groups,
            ..Default::default()
        };
        ensure!(
            stages[n] == reference,
            "unexpected resident schedule after {n} samples"
        );
    }
    Ok(stages)
}

fn completed() -> ResidentStats {
    // Two reads of every projection tile, plus three individual embeddings.
    // Each token still requires a separate application of every packed tile.
    ResidentStats {
        body: StreamStats {
            read_attempts: 6_699,
            returned_read_bytes: 8_561_892_096,
            peak_read_bytes: TILE,
            uploaded_bytes: 8_561_892_096,
            submission_attempts: 10_047,
            completed_tiles: 6_699,
        },
        head: expected(HeadSchedule::Streamed, 0, STEPS as u64).0,
        // Two chunks, each with one embedding check, thirteen checks per
        // layer and one final norm check before its score projection.
        finite_checks: 2 * (1 + 36 * 13 + 1),
        completed_chunks: 2,
        evaluated_positions: 3,
        score_rows: 2,
        kv_positions: 0,
    }
}

#[derive(Clone, Copy)]
pub(super) enum Image<'a> {
    Host(&'a VisionFeatures),
    Resident(&'a ResidentVisionFeatures),
}

pub(super) struct Comparison<'a> {
    pub(super) model: &'a QwenModel,
    pub(super) source: &'a dyn beholdd_memory::WeightSource,
    pub(super) plan: &'a ResidentPlan,
    pub(super) baseline: &'a DecodeOutput,
    pub(super) stop: u32,
    pub(super) working: u64,
    pub(super) prompt: &'a [u32],
    pub(super) initial: ResidentStats,
    pub(super) expected: ResidentStats,
    pub(super) decode_profile: bool,
}

impl Comparison<'_> {
    pub(super) fn execute(
        &self,
        device: &dyn ExecutionDevice,
        features: Option<Image<'_>>,
        tolerance: Option<Tolerance>,
        mut check_queue: impl FnMut(usize) -> Result<()>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Value> {
        let steps = if self.decode_profile {
            decode::SAMPLES
        } else {
            STEPS
        };
        ensure!(
            self.expected.score_rows == steps as u64
                && self.baseline.generated.len() == steps
                && (!self.decode_profile || features.is_none()),
            "invalid reference length or decode mode"
        );
        let start = Instant::now();
        let mut prepared = self
            .plan
            .prepare(device, self.source, self.plan.memory(), check)?;
        ensure!(
            prepared.stats() == self.initial,
            "unexpected initial resident progress"
        );
        check_queue(0)?;
        let pending = Cell::new(None);
        let mut comparison = Scores::default();
        let mut delivered = Vec::with_capacity(steps);
        let mut timings = Vec::with_capacity(steps);
        let emit = |id: u32| -> Result<()> {
            ensure!(
                id != self.stop
                    && pending.take() == Some(id)
                    && self.baseline.generated.get(delivered.len()) == Some(&id),
                "resident token mismatch or callback out of order"
            );
            delivered.push(id);
            Ok(())
        };
        let observe = |row: &[f32]| -> Result<()> {
            let step = timings.len();
            ensure!(
                pending.get().is_none(),
                "new scores before prior token callback"
            );
            let reference = self
                .baseline
                .logits_for_step(step)
                .context("extra resident score row")?;
            let id = comparison
                .observe(row, reference, tolerance)
                .with_context(|| format!("resident score row {step}"))?;
            ensure!(
                self.baseline.generated[step] as usize == id,
                "reference winner mismatch"
            );
            check_queue(step + 1)?;
            pending.set(Some(id as u32));
            timings.push(start.elapsed().as_micros());
            Ok(())
        };
        let result = match features {
            Some(Image::Host(features)) => prepared.generate_image_with_scores(
                self.model,
                self.prompt,
                features,
                STEPS,
                &[self.stop],
                self.working,
                check,
                emit,
                observe,
            )?,
            Some(Image::Resident(features)) => prepared.generate_resident_image_with_scores(
                self.model,
                self.prompt,
                features,
                STEPS,
                &[self.stop],
                self.working,
                check,
                emit,
                observe,
            )?,
            None => prepared.generate_with_scores(
                self.model,
                self.prompt,
                steps,
                &[self.stop],
                self.working,
                check,
                emit,
                observe,
            )?,
        };
        let stats = prepared.stats();
        drop(prepared);
        let stop = self
            .baseline
            .generated
            .last()
            .copied()
            .filter(|&id| id == self.stop);
        let reason = if stop.is_some() {
            GenerationFinishReason::StopToken
        } else {
            GenerationFinishReason::MaxNewTokens
        };
        ensure!(
            timings.len() == steps
                && pending.get() == stop
                && result.stop_token == stop
                && result.finish_reason == reason
                && result.generated == delivered
                && delivered.len() + usize::from(stop.is_some()) == steps,
            "resident output length, callback sequence or termination differs"
        );
        let mut expected = self.expected;
        if self.plan.row_batching() {
            expected.body.submission_attempts -= if features.is_some() {
                IMAGE_DECODER_SAVED
            } else if self.decode_profile {
                decode::SAVED
            } else {
                TEXT_SAVED
            };
        }
        ensure!(
            stats == expected,
            "unexpected resident progress or visible KV suffix: {stats:?}"
        );
        let mut report = json!({
            "batch_heads":self.plan.head_batching(),
            "batch_rows":self.plan.row_batching(), "backend":device.name(), "generated_ids":delivered, "stop_token":result.stop_token,
            "finish_reason":format!("{:?}",result.finish_reason), "elapsed_to_score_us":timings,
            "resident_generation_us":start.elapsed().as_micros(), "compared_score_rows":stats.score_rows,
            "evaluated_positions":stats.evaluated_positions, "completed_chunks":stats.completed_chunks,
            "finite_checks":stats.finite_checks, "kv_positions_after_generation":stats.kv_positions,
            "kv_capacity":self.plan.capacity(), "kv_bytes":self.plan.kv_bytes(), "prefill_width":if features.is_some() || self.decode_profile { 4 } else { 2 },
            "packed_read_bytes":stats.body.returned_read_bytes + stats.head.returned_read_bytes,
            "peak_packed_read_bytes":stats.body.peak_read_bytes.max(stats.head.peak_read_bytes),
            "body_distinct_tiles":stats.body.completed_tiles, "body_packed_submissions":stats.body.submission_attempts,
            "head_fenced_tiles":stats.head.completed_tiles,
        });
        comparison.report_rows(&mut report, tolerance, steps)?;
        Ok(report)
    }

    pub(super) fn compare(
        &self,
        target: Option<&Target>,
        features: Option<&VisionFeatures>,
        config: NativeExecutionConfig,
        stages: &[NativeExecutionStats],
        ceiling: u64,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Value> {
        ensure!(
            stages.len() == self.baseline.generated.len() + 1,
            "incomplete resident counter plan"
        );
        let features = features.map(Image::Host);
        let Some(target) = target else {
            return self.execute(
                &CpuExecutionDevice::new(),
                features,
                None,
                |_| Ok(()),
                check,
            );
        };
        check()?;
        let mut retired = *stages.last().context("missing queue stages")?;
        retired.tensor_live_bytes = 0;
        retired.weight_live_bytes = 0;
        let (mut report, counters) =
            with_queue(target, VL, config, ceiling, retired, |device, budget| {
                let mut timing = if self.decode_profile {
                    device.enable_timing()?;
                    Some(decode::Timeline::new())
                } else {
                    None
                };
                let mut report = self.execute(
                    device,
                    features,
                    Some(target.tolerance),
                    |n| {
                        ensure!(
                            budget.current_bytes() == stages[n].allocation_bytes
                                && device.stats()? == stages[n],
                            "resident queue counters differ after {n} samples"
                        );
                        if let Some(timing) = &mut timing {
                            timing.snapshot(device, stages[n])?;
                        }
                        Ok(())
                    },
                    check,
                )?;
                if let Some(timing) = timing {
                    report["transport_timing"] = timing.report()?;
                }
                Ok(report)
            })?;
        report["native"] = counters;
        Ok(report)
    }
}

// A queue is private to one probe invocation or split stage. Its device must
// drop, including on error, before another queue may open the same render node.
pub(super) fn with_queue<T>(
    target: &Target,
    profile: NativeExecutionProfile,
    config: NativeExecutionConfig,
    ceiling: u64,
    retired: NativeExecutionStats,
    execute: impl FnOnce(&NativeExecutionDevice, &MemoryBudget) -> Result<T>,
) -> Result<(T, Value)> {
    let charge = config.allocation_bytes_for_profile(profile)?;
    ensure!(
        charge <= ceiling
            && retired.allocation_bytes == charge
            && retired.tensor_live_bytes == 0
            && retired.weight_live_bytes == 0
            && retired.auxiliary_live_bytes == 0,
        "invalid {profile:?} retirement plan"
    );
    verify_node(&target.node, target.minor)?;
    let budget = MemoryBudget::new(ceiling);
    let result = (|| -> Result<(T, Value)> {
        let device =
            NativeExecutionDevice::open_with_profile(&target.node, &budget, config, profile)?;
        verify_node(&target.node, target.minor)?;
        ensure!(
            device.profile() == profile
                && budget.current_bytes() == charge
                && device.stats()?
                    == NativeExecutionStats {
                        allocation_bytes: charge,
                        ..Default::default()
                    },
            "unexpected fresh {profile:?} queue"
        );
        let value = execute(&device, &budget)?;
        let stats = device.stats()?;
        ensure!(
            stats == retired && budget.current_bytes() == charge,
            "{profile:?} did not retire cleanly: {stats:?}"
        );
        Ok((
            value,
            json!({
                "profile":format!("{profile:?}"), "render_node":target.node, "charge_bytes":charge,
                "gpu_budget_bytes":ceiling, "weight_peak_bytes":stats.weight_peak_bytes,
                "tensor_peak_bytes":stats.tensor_peak_bytes, "auxiliary_peak_bytes":stats.auxiliary_peak_bytes,
                "host_write_bytes":stats.host_write_bytes, "host_read_bytes":stats.host_read_bytes,
                "uploaded_weight_bytes":stats.uploaded_weight_bytes, "fenced_dispatches":stats.dispatch_count,
                "logical_submissions":stats.logical_submissions,
                "completed_fences":stats.completed_fences(), "shared_fence_savings":stats.shared_fence_savings,
            }),
        ))
    })();
    let retained = budget.current_bytes();
    if retained != 0 {
        let message = format!("{profile:?} cleanup retained {retained} bytes");
        return match result {
            Err(error) => Err(error.context(message)),
            Ok(_) => anyhow::bail!(message),
        };
    }
    let (value, mut counters) = result?;
    counters["budget_after_drop_bytes"] = json!(retained);
    Ok((value, counters))
}

fn read_ahead_report(
    source: StreamingSource,
    extra_budget: u64,
    expected: ResidentStats,
) -> Result<Value> {
    let enabled = source.tile_read_ahead();
    let buffer_bytes = source.tile_buffer_bytes();
    let speculative_bytes = if enabled { MEMORY.source_tile_bytes } else { 0 };
    // Fixed capacity includes the foreground slot already charged to working
    // memory. Only the optional second slot belongs to the extra budget.
    ensure!(
        enabled == (extra_budget != 0)
            && source.tile_buffers_in_use() == 0
            && buffer_bytes == MEMORY.source_tile_bytes + speculative_bytes,
        "unexpected resident tile buffer capacity or read-ahead mode"
    );
    let stats = source.finish()?;
    // Device pinning reads its prefix once, already included in expected.
    // Only the small F32 norms are read outside packed stream accounting.
    let calls = NORM_READS + expected.body.read_attempts + expected.head.read_attempts;
    let bytes = NORM_BYTES + expected.body.returned_read_bytes + expected.head.returned_read_bytes;
    ensure!(
        stats.requests() == calls
            && stats.physical_reads() == calls
            && stats.foreground_demanded_bytes() == bytes
            && stats.read_bytes() == bytes
            && stats.physical_read_failures() == 0
            && stats.cached_bytes() == 0,
        "resident tile reader changed foreground or physical I/O: {stats:?}"
    );
    // Foreground takeover of a still-queued hint is late, not a worker read.
    // An in-flight hint can be both late and useful.
    ensure!(
        (stats.prefetch_submitted() > 0) == enabled
            && stats.prefetch_admitted() == stats.prefetch_submitted()
            && stats.prefetch_skipped() == 0
            && stats.prefetch_cancelled() == 0
            && stats.prefetch_wasted() == 0
            && stats.prefetch_physical_reads() == stats.prefetch_useful()
            && stats.prefetch_physical_read_bytes() == stats.prefetch_useful_bytes()
            && stats.prefetch_outstanding_peak() == usize::from(enabled)
            && stats.prefetch_reserved_bytes_peak() <= speculative_bytes
            && (enabled || stats.prefetch_physical_reads() == 0)
            && stats.prefetch_outstanding() == 0
            && stats.prefetch_detached() == 0
            && stats.prefetch_reserved_bytes() == 0,
        "tile read-ahead failed its one-tile contract: {stats:?}"
    );
    Ok(json!({
        "enabled": enabled,
        "extra_budget_bytes": extra_budget,
        "tile_buffer_bytes": buffer_bytes,
        "prefetch_submitted": stats.prefetch_submitted(),
        "prefetch_useful": stats.prefetch_useful(),
        "prefetch_late": stats.prefetch_late(),
        "prefetch_hidden_us": stats.prefetch_hidden_duration().as_micros(),
        "foreground_wait_us": stats.foreground_wait_duration().as_micros(),
        "physical_reads": stats.physical_reads(),
        "physical_bytes": stats.read_bytes(),
        "prefetch_physical_bytes": stats.prefetch_physical_read_bytes(),
        "peak_reserved_bytes": stats.prefetch_reserved_bytes_peak(),
    }))
}

pub(super) fn run(args: &[OsString], trace: Option<&OsStr>) -> Result<Value> {
    let (opts, cache_enabled) = inputs(args, trace)?;
    let (prompt, ids, steps, capacity, kv, memory) = if opts.decode_profile {
        (
            decode::PROMPT,
            decode::IDS.as_slice(),
            decode::SAMPLES,
            decode::CAPACITY,
            decode::KV,
            decode::MEMORY,
        )
    } else {
        (PROMPT, PROMPT_IDS.as_slice(), STEPS, CAPACITY, KV, MEMORY)
    };
    let width = ids.len();
    let start = Instant::now();
    let mut check = || -> Result<()> {
        ensure!(
            start.elapsed() < Duration::from_secs(240),
            "resident text cooperative deadline exceeded"
        );
        Ok(())
    };
    check_checkpoint_storage([&opts.text, &opts.projector], StorageOverride::RefuseUnsafe)?;
    let identify =
        || -> Result<_> { Ok([file_identity(&opts.text)?, file_identity(&opts.projector)?]) };
    let pair = identify()?;
    let language = Arc::new(Gguf::open_single(&opts.text)?);
    let projector = Gguf::open_single(&opts.projector)?;
    let model = QwenModel::load(&language)?;
    let encoder = Qwen3VlProjector::bind(&projector, &model)?;
    let plan = TextPlan::bind(&model, &language)?
        .with_prefill_size(width)?
        .into_resident(&model, &language, capacity)?;
    ensure!(
        pair == identify()?
            && projector.len() == 352
            && encoder.weight_bytes() == 1_159_009_216
            && encoder.text_checkpoint_id() == language.checkpoint_id()
            && encoder.checkpoint_id() == projector.checkpoint_id()
            && plan.capacity() == capacity
            && plan.kv_bytes() == kv
            && plan.memory() == memory,
        "unexpected resident plan or checkpoint pair"
    );
    let (plan, initial, ceiling) = if cache_enabled {
        let (plan, initial) = cached::bind(plan, &language)?;
        (plan, initial, cached::CEILING)
    } else {
        (plan, ResidentStats::default(), CEILING)
    };
    let plan = if opts.batch_rows {
        plan.with_row_batching()
    } else {
        plan
    };
    let plan = if opts.batch_heads {
        plan.with_head_batching()
    } else {
        plan
    };
    let pinned = initial.body.uploaded_bytes + initial.head.uploaded_bytes;
    let pinned_tiles = initial.body.read_attempts + initial.head.read_attempts;
    let (config, footprint) = plan.hag_requirements()?;
    let charge = config.allocation_bytes_for_profile(VL)?;
    let recording = footprint.host_bytes()?;
    ensure!(
        charge <= ceiling
            && u64::from(config.weight_capacity_bytes) == TILE + pinned
            && u64::from(config.tensor_capacity_bytes) == memory.tensor_bytes
            && config.auxiliary_capacity_bytes == 16_388
            && footprint.tensor_allocations == 4
            && footprint.weight_allocations == 1 + pinned_tiles
            && footprint.auxiliary_allocations == 2
            && footprint.retained_allocation_references == 6
            && footprint.batches == 1
            && footprint.max_batch_commands == (if opts.batch_rows { width as u64 } else { 1 })
            && footprint.max_batch_dispatches == 96 * width as u64
            && footprint.dispatches == 96 * width as u64,
        "unexpected resident arena or recording requirements"
    );
    let (stages, base) = if opts.decode_profile {
        (
            decode::schedule(&plan, charge, pinned)?.to_vec(),
            decode::completed(),
        )
    } else {
        (schedule(&plan, charge, pinned)?.to_vec(), completed())
    };
    let ordinary = model
        .greedy_decode_buffer_bytes(ids.len(), steps)?
        .checked_add(model.weight_memory()?.largest_request_bytes())
        .and_then(|n| n.checked_add(Cpu::MATVEC_SCRATCH_BYTES))
        .context("reference memory estimate overflow")?;
    let working = plan.working_bytes(&model, ids.len(), steps)?;
    ensure!(
        ordinary <= 512 * MIB && working <= 32 * MIB,
        "unexpected host working set"
    );
    let tile_bytes = plan.memory().source_tile_bytes;
    let extra_budget = if opts.prefetch_next_tile {
        StreamingSource::tile_read_ahead_bytes(tile_bytes)?
    } else {
        0
    };
    let admit = |host: u64| {
        check_available(
            charge,
            recording,
            host.checked_add(extra_budget)
                .context("read-ahead memory estimate overflows")?,
        )
    };
    // All CPU reference rows stay live until the candidate has completed.
    let candidate_host = working + steps as u64 * SCORES;
    let required = admit(ordinary.max(candidate_host))?;

    // Finish the reference and recheck the frozen files before any node I/O.
    let tokenizer = Qwen2Tokenizer::from_gguf(&language)?;
    ensure!(
        tokenizer.encode(prompt, false)? == ids,
        "unexpected fixture encoding"
    );
    let stop = tokenizer.eos_token_id();
    drop(tokenizer);
    check()?;
    let source = ResidentSource::new(language.as_ref());
    let cpu_start = Instant::now();
    let (baseline, forward_times) =
        model.greedy_decode_with_step_timings(&Cpu::new(), &source, ids, steps, false)?;
    let cpu_us = cpu_start.elapsed().as_micros();
    ensure!(
        baseline.generated.len() == steps
            && forward_times.len() == steps
            && (opts.decode_profile || baseline.generated[0] == 358)
            && !baseline.generated[..steps - 1].contains(&stop)
            && baseline.vocab == ROWS
            && baseline.step_logits.len() == steps * ROWS,
        "unexpected reference continuation"
    );
    for (step, &id) in baseline.generated.iter().enumerate() {
        let row = baseline
            .logits_for_step(step)
            .context("missing CPU reference scores")?;
        ensure!(greedy(row)? == id as usize, "invalid CPU reference winner");
    }
    check()?;
    ensure!(pair == identify()?, "checkpoint changed during reference");
    admit(candidate_host)?;
    let candidate =
        StreamingSource::with_tile_buffers(language.clone(), tile_bytes, opts.prefetch_next_tile)?;
    let expected = cached::completed_after(base, initial);
    let comparison = Comparison {
        model: &model,
        source: &candidate,
        plan: &plan,
        baseline: &baseline,
        stop,
        working,
        prompt: ids,
        initial,
        expected,
        decode_profile: opts.decode_profile,
    };
    let mut report = comparison.compare(
        opts.native.as_ref(),
        None,
        config,
        &stages,
        ceiling,
        &mut check,
    )?;
    report["tile_read_ahead"] = read_ahead_report(candidate, extra_budget, expected)?;
    ensure!(
        pair == identify()?,
        "checkpoint changed during resident comparison"
    );
    check()?;
    report["schema"] = json!(1);
    if cache_enabled {
        report["scope"] = json!("Qwen3-VL-8B text with resident activations, KV and a bounded packed weight cache, streamed remaining tiles and host greedy selection");
        report["weight_cache"] = cached::report(&plan, base, initial);
    } else {
        report["scope"] = json!("Qwen3-VL-8B text with resident activations and KV, streamed packed weights, host rotary coefficients and greedy selection");
    }
    report["gpu_opened"] = json!(opts.native.is_some());
    report["gpu_qualified"] = json!(false);
    report["full_graph_available"] = json!(false);
    report["cpu_fallback"] = json!(false);
    report["model"] = pair[0].clone();
    report["projector"] = pair[1].clone();
    report["reference_ids"] = json!(baseline.generated);
    report["input_ids"] = json!(ids);
    if opts.decode_profile {
        report["prompt"] = json!(prompt);
        report["cpu_forward_us"] = json!(forward_times
            .iter()
            .map(Duration::as_micros)
            .collect::<Vec<_>>());
    }
    report["cpu_reference_us"] = json!(cpu_us);
    report["cpu_working_bytes"] = json!(ordinary);
    report["resident_working_bytes"] = json!(working);
    report["required_available_bytes"] = json!(required);
    report["recording_estimate_bytes"] = json!(recording);
    report["total_us"] = json!(start.elapsed().as_micros());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_read_ahead_is_last_and_only_for_resident_text() -> Result<()> {
        let off = Some(OsStr::new("0"));
        for mode in [
            "--cpu-resident",
            "--cpu-cached",
            "--native-resident",
            "--native-cached",
        ] {
            let native = mode.starts_with("--native-");
            let mut args = vec![OsString::from(mode)];
            if native {
                args.push("/dev/dri/renderD130".into());
            }
            args.extend(["/text", "/projector"].map(OsString::from));
            if native {
                args.extend(["--atol", "0", "--rtol", "0"].map(OsString::from));
            }
            assert!(!inputs(&args, off)?.0.prefetch_next_tile);
            args.push("--prefetch-next-tile".into());
            let (opts, cached) = inputs(&args, off)?;
            assert!(opts.prefetch_next_tile && !opts.batch_rows);
            assert_eq!(opts.native.is_some(), native);
            assert_eq!(cached, mode.ends_with("-cached"));
            if native {
                assert!(inputs(&args, None).is_err());
            }
            args.push("--prefetch-next-tile".into());
            assert!(inputs(&args, off).is_err());
            *args.last_mut().unwrap() = "--batch-rows".into();
            assert!(inputs(&args, off).is_err());
            let end = args.len() - 1;
            args.swap(end - 1, end);
            let (opts, _) = inputs(&args, off)?;
            assert!(opts.prefetch_next_tile && opts.batch_rows);
        }
        for mode in ["--cpu-vision", "--cpu-unified", "--cpu-unified-cached"] {
            let args = [mode, "/text", "/projector", "--prefetch-next-tile"].map(OsString::from);
            assert!(parse_modes(&args, None, mode, "--native-vision").is_err());
            assert!(inputs(&args, None).is_err());
        }
        Ok(())
    }

    #[test]
    fn row_batching_is_a_single_trailing_opt_in() -> Result<()> {
        let mut args = ["--cpu-cached", "/text", "/projector"]
            .map(OsString::from)
            .to_vec();
        assert!(!inputs(&args, None)?.0.batch_rows);
        args.push("--batch-rows".into());
        let (opts, cached) = inputs(&args, None)?;
        assert!(opts.batch_rows && cached);
        args.push("--batch-rows".into());
        assert!(inputs(&args, None).is_err());
        args.remove(1);
        assert!(inputs(&args, None).is_err());
        Ok(())
    }

    #[test]
    fn cpu_is_exact_and_only_a_named_native_node_accepts_tolerances() -> Result<()> {
        let cpu = ["--cpu-resident", "/text", "/projector"].map(OsString::from);
        let (opts, cached) = inputs(&cpu, None)?;
        assert!(!cached && opts.native.is_none());
        let args = [
            "--native-resident",
            "/dev/dri/renderD130",
            "/text",
            "/projector",
            "--atol",
            "0",
            "--rtol",
            "1",
        ]
        .map(OsString::from);
        let off = Some(OsStr::new("0"));
        let (opts, cached) = inputs(&args, off)?;
        assert!(!cached);
        let target = opts.native.unwrap();
        assert_eq!(target.minor, 130);
        assert_eq!(target.tolerance.absolute, 0.);
        assert_eq!(target.tolerance.relative, 1.);
        assert!(inputs(&args, None).is_err());
        assert!(inputs(&args, Some(OsStr::new("1"))).is_err());
        assert!(inputs(&[&cpu[..], &args[4..]].concat(), off).is_err());
        for count in 4..args.len() {
            assert!(inputs(&args[..count], off).is_err());
        }
        for (index, value) in [
            (0, "--cpu-resident"),
            (1, "auto"),
            (1, "/dev/dri/renderD0130"),
            (2, "relative"),
            (3, "relative"),
            (4, "--rtol"),
            (5, "NaN"),
            (5, "-0.01"),
            (6, "--atol"),
            (7, "inf"),
            (7, "1.1"),
        ] {
            let mut bad = args.clone();
            bad[index] = value.into();
            assert!(inputs(&bad, off).is_err());
        }
        Ok(())
    }

    #[test]
    fn both_score_rows_and_every_check_are_in_the_readback_total() {
        let stats = completed();
        assert_eq!(MEMORY.tensor_bytes, 2_988_820);
        assert_eq!(MEMORY.host_row_bytes, 869_888);
        assert_eq!(
            stats.body.uploaded_bytes + stats.head.uploaded_bytes,
            9_582_902_016
        );
        assert_eq!(
            stats.score_rows * SCORES + stats.finite_checks * 256,
            1_456_128
        );
        assert_eq!(stats.score_rows * ROWS as u64, 303_872);
    }
}
