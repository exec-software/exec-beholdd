//! Full text graph with resident activations and a private three-position KV
//! cache. Both schedules compare two complete vocabulary rows to the CPU reference.
//! Only explicit native execution can request a non-bitwise score comparison.

pub(super) mod cached;

use super::*;
use beholdd_backend::{
    execution::CpuExecutionDevice, hag::native_execution::NativeExecutionConfig,
};
use beholdd_model::qwen3vl_vision::{encoder::VisionFeatures, ResidentVisionFeatures};
use beholdd_model::{
    qwen3vl_body::{ResidentPlan, ResidentStats, TextMemory, TextPlan},
    DecodeOutput, GenerationFinishReason,
};
use scores::{Scores, Tolerance};
use std::cell::Cell;

const VL: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;
const CEILING: u64 = 8 * MIB;
const CAPACITY: usize = 3;
const KV: u64 = 884_736;
const MEMORY: TextMemory = TextMemory {
    packed_bytes: TILE,
    // KV, 145 F32 norms, shared B2 activation storage and checker.
    tensor_bytes: KV + 1_232_896 + 870_912 + 276,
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
}

fn inputs(args: &[OsString], trace: Option<&OsStr>) -> Result<(Inputs, bool)> {
    match args.first().and_then(|s| s.to_str()) {
        Some("--cpu-cached" | "--native-cached") => Ok((
            parse_modes(args, trace, "--cpu-cached", "--native-cached")?,
            true,
        )),
        _ => Ok((
            parse_modes(args, trace, "--cpu-resident", "--native-resident")?,
            false,
        )),
    }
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
    // Pinning moves one read of each selected tile into preparation. The
    // first score breaks even. The second score skips that payload once.
    pinned_stages(
        charge,
        MEMORY.tensor_bytes,
        pinned,
        if plan.row_batching() { TEXT_SAVED } else { 0 },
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
        |n| plan.hag_expected(charge, PROMPT_IDS.len(), n),
    )
}

pub(super) fn pinned_stages(
    charge: u64,
    tensor_bytes: u64,
    pinned: u64,
    prefill_savings: u64,
    totals: [(u64, u64, u64, u64, u64); STEPS + 1],
    planned: impl Fn(usize) -> Result<NativeExecutionStats>,
) -> Result<[NativeExecutionStats; STEPS + 1]> {
    let mut stages = [NativeExecutionStats::default(); STEPS + 1];
    for (n, (submissions, dispatches, packed, writes, reads)) in totals.into_iter().enumerate() {
        stages[n] = planned(n)?;
        let savings = if n == 0 { 0 } else { prefill_savings };
        let reference = NativeExecutionStats {
            allocation_bytes: charge,
            tensor_live_bytes: tensor_bytes,
            tensor_peak_bytes: tensor_bytes,
            weight_live_bytes: pinned,
            weight_peak_bytes: pinned + if n == 0 { 0 } else { TILE },
            auxiliary_peak_bytes: if n == 0 { 0 } else { 16_388 },
            uploaded_weight_bytes: packed,
            host_write_bytes: writes,
            host_read_bytes: reads,
            dispatch_attempts: dispatches,
            dispatch_count: dispatches,
            logical_submissions: submissions - savings,
            shared_fence_savings: savings,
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
        let mut delivered = Vec::with_capacity(STEPS);
        let mut timings = Vec::with_capacity(STEPS);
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
                STEPS,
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
            timings.len() == STEPS
                && pending.get() == stop
                && result.stop_token == stop
                && result.finish_reason == reason
                && result.generated == delivered
                && delivered.len() + usize::from(stop.is_some()) == STEPS,
            "resident output length, callback sequence or termination differs"
        );
        let mut expected = self.expected;
        if self.plan.row_batching() {
            expected.body.submission_attempts -= if features.is_some() {
                IMAGE_DECODER_SAVED
            } else {
                TEXT_SAVED
            };
        }
        ensure!(
            stats == expected,
            "unexpected resident progress or visible KV suffix: {stats:?}"
        );
        let mut report = json!({
            "batch_rows":self.plan.row_batching(), "backend":device.name(), "generated_ids":delivered, "stop_token":result.stop_token,
            "finish_reason":format!("{:?}",result.finish_reason), "elapsed_to_score_us":timings,
            "resident_generation_us":start.elapsed().as_micros(), "compared_score_rows":stats.score_rows,
            "evaluated_positions":stats.evaluated_positions, "completed_chunks":stats.completed_chunks,
            "finite_checks":stats.finite_checks, "kv_positions_after_generation":stats.kv_positions,
            "kv_capacity":self.plan.capacity(), "kv_bytes":self.plan.kv_bytes(), "prefill_width":if features.is_some() { 4 } else { 2 },
            "packed_read_bytes":stats.body.returned_read_bytes + stats.head.returned_read_bytes,
            "peak_packed_read_bytes":stats.body.peak_read_bytes.max(stats.head.peak_read_bytes),
            "body_distinct_tiles":stats.body.completed_tiles, "body_packed_submissions":stats.body.submission_attempts,
            "head_fenced_tiles":stats.head.completed_tiles,
        });
        comparison.report(&mut report, tolerance)?;
        Ok(report)
    }

    pub(super) fn compare(
        &self,
        target: Option<&Target>,
        features: Option<&VisionFeatures>,
        config: NativeExecutionConfig,
        stages: &[NativeExecutionStats; STEPS + 1],
        ceiling: u64,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Value> {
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
        let mut retired = stages[STEPS];
        retired.tensor_live_bytes = 0;
        retired.weight_live_bytes = 0;
        let (mut report, counters) =
            with_queue(target, VL, config, ceiling, retired, |device, budget| {
                self.execute(
                    device,
                    features,
                    Some(target.tolerance),
                    |n| {
                        ensure!(
                            budget.current_bytes() == stages[n].allocation_bytes
                                && device.stats()? == stages[n],
                            "resident queue counters differ after {n} samples"
                        );
                        Ok(())
                    },
                    check,
                )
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

pub(super) fn run(args: &[OsString], trace: Option<&OsStr>) -> Result<Value> {
    let (opts, cache_enabled) = inputs(args, trace)?;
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
    let language = Gguf::open_single(&opts.text)?;
    let projector = Gguf::open_single(&opts.projector)?;
    let model = QwenModel::load(&language)?;
    let encoder = Qwen3VlProjector::bind(&projector, &model)?;
    let plan = TextPlan::bind(&model, &language)?
        .with_prefill_size(2)?
        .into_resident(&model, &language, CAPACITY)?;
    ensure!(
        pair == identify()?
            && projector.len() == 352
            && encoder.weight_bytes() == 1_159_009_216
            && encoder.text_checkpoint_id() == language.checkpoint_id()
            && encoder.checkpoint_id() == projector.checkpoint_id()
            && plan.capacity() == CAPACITY
            && plan.kv_bytes() == KV
            && plan.memory() == MEMORY,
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
    let pinned = initial.body.uploaded_bytes + initial.head.uploaded_bytes;
    let pinned_tiles = initial.body.read_attempts + initial.head.read_attempts;
    let (config, footprint) = plan.hag_requirements()?;
    let charge = config.allocation_bytes_for_profile(VL)?;
    let recording = footprint.host_bytes()?;
    ensure!(
        charge <= ceiling
            && u64::from(config.weight_capacity_bytes) == TILE + pinned
            && u64::from(config.tensor_capacity_bytes) == MEMORY.tensor_bytes
            && config.auxiliary_capacity_bytes == 16_388
            && footprint.tensor_allocations == 4
            && footprint.weight_allocations == 1 + pinned_tiles
            && footprint.auxiliary_allocations == 2
            && footprint.retained_allocation_references == 6
            && footprint.batches == 1
            && footprint.max_batch_commands == (if opts.batch_rows { 2 } else { 1 })
            && footprint.max_batch_dispatches == 192
            && footprint.dispatches == 192,
        "unexpected resident arena or recording requirements"
    );
    let stages = schedule(&plan, charge, pinned)?;
    let ordinary = model
        .greedy_decode_buffer_bytes(PROMPT_IDS.len(), STEPS)?
        .checked_add(model.weight_memory()?.largest_request_bytes())
        .and_then(|n| n.checked_add(Cpu::MATVEC_SCRATCH_BYTES))
        .context("reference memory estimate overflow")?;
    let working = plan.working_bytes(&model, PROMPT_IDS.len(), STEPS)?;
    ensure!(
        ordinary <= 512 * MIB && working <= 32 * MIB,
        "unexpected host working set"
    );
    let required = check_available(charge, recording, ordinary.max(working))?;

    // The same tokenization and ordinary CPU decode as the block comparison.
    // Finish the reference and recheck the frozen files before any node I/O.
    let tokenizer = Qwen2Tokenizer::from_gguf(&language)?;
    ensure!(
        tokenizer.encode(PROMPT, false)? == PROMPT_IDS,
        "unexpected fixture encoding"
    );
    let stop = tokenizer.eos_token_id();
    drop(tokenizer);
    check()?;
    let source = ResidentSource::new(&language);
    let cpu_start = Instant::now();
    let baseline = model.greedy_decode(&Cpu::new(), &source, &PROMPT_IDS, STEPS, false)?;
    let cpu_us = cpu_start.elapsed().as_micros();
    ensure!(
        baseline.generated.len() == STEPS
            && baseline.generated[0] == 358
            && stop != 358
            && baseline.vocab == ROWS
            && baseline.step_logits.len() == STEPS * ROWS,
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
    check_available(charge, recording, working)?;
    let comparison = Comparison {
        model: &model,
        source: &source,
        plan: &plan,
        baseline: &baseline,
        stop,
        working,
        prompt: &PROMPT_IDS,
        initial,
        expected: cached::completed_after(completed(), initial),
    };
    let mut report = comparison.compare(
        opts.native.as_ref(),
        None,
        config,
        &stages,
        ceiling,
        &mut check,
    )?;
    ensure!(
        pair == identify()?,
        "checkpoint changed during resident comparison"
    );
    check()?;
    report["schema"] = json!(1);
    if cache_enabled {
        report["scope"] = json!("Qwen3-VL-8B text with resident activations, KV and a bounded packed weight cache, streamed remaining tiles and host greedy selection");
        report["weight_cache"] = cached::report(&plan, completed(), initial);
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
    report["input_ids"] = json!(PROMPT_IDS);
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
