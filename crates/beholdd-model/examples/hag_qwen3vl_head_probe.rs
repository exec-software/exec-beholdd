//! Development only. Run an explicit Qwen3-VL-8B head, text or still-image schedule under
//! external memory, thermal and lifetime supervision. No discovery, fallback,
//! serving registration or whole-graph qualification. See docs/qwen3vl-hag-coverage.md.

#[cfg(all(target_os = "linux", feature = "hag-native"))]
#[path = "qwen3vl_diagnostics/numerics.rs"]
mod numerics;

#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod hag_qwen3vl_head_probe {
    mod blocks;
    mod resident;
    mod scores;
    mod vision;
    use std::{
        ffi::{OsStr, OsString},
        fs,
        os::unix::fs::{FileTypeExt, MetadataExt},
        path::{Path, PathBuf},
        time::{Duration, Instant},
    };

    use anyhow::{ensure, Context, Result};
    use beholdd_backend::{
        cpu::Cpu,
        execution::ExecutionDevice,
        hag::native_execution::{
            MemoryBudget, NativeExecutionDevice, NativeExecutionProfile, NativeExecutionStats,
        },
    };
    use beholdd_format::Gguf;
    use beholdd_memory::{
        available_memory, check_checkpoint_storage, ResidentSource, StorageOverride,
    };
    use beholdd_model::{
        qwen35::{
            recorded_weights::StreamStats,
            weights::{self, ReadLimits},
        },
        qwen3vl_head::{HeadMemory, HeadPlan, HeadSchedule},
        qwen3vl_vision::Qwen3VlProjector,
        GenerateOutput, Qwen2Tokenizer, QwenModel,
    };
    use serde_json::{json, Value};

    const USAGE: &str = "usage: hag_qwen3vl_head_probe --native|--native-text /dev/dri/renderDNNN streamed|resident TEXT PROJECTOR\n\
    hag_qwen3vl_head_probe --cpu-blocks|--cpu-ffn|--cpu-resident|--cpu-cached|--cpu-vision|--cpu-unified|--cpu-unified-cached TEXT PROJECTOR\n\
    hag_qwen3vl_head_probe --native-blocks /dev/dri/renderDNNN TEXT PROJECTOR\n\
    hag_qwen3vl_head_probe --native-ffn|--native-resident|--native-cached|--native-vision|--native-unified|--native-unified-cached /dev/dri/renderDNNN TEXT PROJECTOR --atol A --rtol R\n\
    hag_qwen3vl_head_probe --cpu-decode TEXT PROJECTOR --batch-rows\n\
    hag_qwen3vl_head_probe --native-decode /dev/dri/renderDNNN TEXT PROJECTOR --atol A --rtol R --batch-rows\n\
    Decode profiles use four prompt tokens, eight score rows and a bounded packed cache.\n\
    Append --batch-heads after --batch-rows for the decode profile only.\n\
    Append --batch-rows for resident, cached, vision, unified or unified-cached modes.\n\
    Append --prefetch-next-tile last for CPU or native resident, cached and decode text modes only.\n\
    Use absolute paths and finite tolerances in 0..=1.";
    const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen35Probe;
    const MIB: u64 = 1 << 20;
    const ROWS: usize = 151_936;
    const COLS: usize = 4096;
    const TILES: u64 = 297;
    const PACKED: u64 = 510_504_960;
    const TILE: u64 = 1_720_320;
    const SCORES: u64 = ROWS as u64 * 4;
    const TENSORS: u64 = SCORES + COLS as u64 * 4;

    struct Options {
        text_prompt: bool,
        node: PathBuf,
        minor: u8,
        schedule: HeadSchedule,
        text: PathBuf,
        projector: PathBuf,
    }

    fn render_minor(node: &OsStr, trace: Option<&OsStr>) -> Result<u8> {
        let path = node.to_str().context(USAGE)?;
        let minor = path
            .strip_prefix("/dev/dri/renderD")
            .and_then(|n| n.parse::<u8>().ok())
            .context(USAGE)?;
        ensure!(
            minor >= 128 && path == format!("/dev/dri/renderD{minor}"),
            USAGE
        );
        ensure!(
            trace == Some(OsStr::new("0")),
            "set HAG_TRACE_SUBMISSION exactly to 0"
        );
        Ok(minor)
    }

    fn parse(args: &[OsString], trace: Option<&OsStr>) -> Result<Options> {
        let [flag, node, schedule, text, projector] = args else {
            anyhow::bail!(USAGE)
        };
        let text_prompt = match flag.to_str() {
            Some("--native") => false,
            Some("--native-text") => true,
            _ => anyhow::bail!(USAGE),
        };
        let schedule = match schedule.to_str() {
            Some("streamed") => HeadSchedule::Streamed,
            Some("resident") => HeadSchedule::Resident,
            _ => anyhow::bail!(USAGE),
        };
        let minor = render_minor(node, trace)?;
        ensure!(
            Path::new(text).is_absolute() && Path::new(projector).is_absolute(),
            USAGE
        );
        Ok(Options {
            text_prompt,
            node: node.into(),
            minor,
            schedule,
            text: text.into(),
            projector: projector.into(),
        })
    }

    // Catch replacement or in-place edits between CPU and native traversals.
    // The run's externally frozen digests remain the content provenance.
    fn file_identity(path: &Path) -> Result<Value> {
        let metadata = fs::metadata(path)?;
        ensure!(metadata.is_file(), "checkpoint must be a regular file");
        Ok(json!({
            "path": path.display().to_string(), "device": metadata.dev(), "inode": metadata.ino(),
            "bytes": metadata.len(), "mtime": [metadata.mtime(), metadata.mtime_nsec()],
            "ctime": [metadata.ctime(), metadata.ctime_nsec()],
        }))
    }

    fn verify_node(node: &Path, minor: u8) -> Result<()> {
        // For DRM major 226 and an 8-bit render minor, Linux's dev_t layout
        // is exactly major << 8 | minor. Reject aliases to other nodes.
        let metadata = fs::symlink_metadata(node)?;
        ensure!(
            metadata.file_type().is_char_device()
                && metadata.rdev() == ((226_u64 << 8) | u64::from(minor))
                && fs::canonicalize(node)? == node,
            "expected the named DRM render device"
        );
        Ok(())
    }

    fn limits(schedule: HeadSchedule) -> HeadMemory {
        HeadMemory {
            packed_bytes: if schedule == HeadSchedule::Resident {
                PACKED
            } else {
                TILE
            },
            tensor_bytes: TENSORS,
            source_tile_bytes: TILE,
            score_bytes: SCORES,
        }
    }

    fn check_available(charge: u64, recording: u64, body: u64) -> Result<u64> {
        // Conservative allowance for file cache, the queue on unified memory,
        // direct source read, two input/reference pairs, output and transfer
        // staging, plus independent headroom for process/driver overhead.
        ensure!(recording <= MIB, "recording metadata exceeds 1 MiB");
        let need = PACKED + charge + TILE + 2 * TENSORS + 2 * SCORES + recording + 512 * MIB;
        let need = need
            .checked_add(body)
            .context("probe memory estimate overflows")?;
        let available = available_memory()?.effective_available_bytes();
        ensure!(
            available >= need,
            "head probe requires {need} bytes, available {available}"
        );
        Ok(need)
    }

    fn greedy(scores: &[f32]) -> Result<usize> {
        ensure!(!scores.is_empty(), "missing scores");
        let mut best = 0;
        for (row, &value) in scores.iter().enumerate() {
            ensure!(value.is_finite(), "nonfinite score at row {row}");
            if value > scores[best] {
                best = row;
            }
        }
        Ok(best)
    }

    fn compare(actual: &[f32], expected: &[f32]) -> Result<usize> {
        ensure!(actual.len() == expected.len(), "score count differs");
        let winner = greedy(actual)?;
        ensure!(winner == greedy(expected)?, "greedy token mismatch");
        for (row, (a, b)) in actual.iter().zip(expected).enumerate() {
            ensure!(a.to_bits() == b.to_bits(), "score bits differ at row {row}");
        }
        Ok(winner)
    }

    // Compute expected counters independently of the binding and the driver.
    // At pass zero, only resident preparation may have read/uploaded weights.
    fn expected(
        schedule: HeadSchedule,
        charge: u64,
        passes: u64,
    ) -> (StreamStats, NativeExecutionStats) {
        let resident = schedule == HeadSchedule::Resident;
        let loads = if resident { 1 } else { passes };
        let submissions = if resident { passes } else { passes * TILES };
        let progress = StreamStats {
            read_attempts: loads * TILES,
            returned_read_bytes: loads * PACKED,
            peak_read_bytes: if loads > 0 { TILE } else { 0 },
            uploaded_bytes: loads * PACKED,
            submission_attempts: submissions,
            completed_tiles: passes * TILES,
        };
        let stats = NativeExecutionStats {
            allocation_bytes: charge,
            weight_live_bytes: if resident { PACKED } else { 0 },
            weight_peak_bytes: if loads > 0 {
                limits(schedule).packed_bytes
            } else {
                0
            },
            tensor_live_bytes: TENSORS,
            tensor_peak_bytes: TENSORS,
            uploaded_weight_bytes: loads * PACKED,
            host_write_bytes: loads * PACKED + (passes + 1) * TENSORS,
            host_read_bytes: passes * SCORES,
            dispatch_attempts: passes * TILES,
            dispatch_count: passes * TILES,
            logical_submissions: submissions,
            ..Default::default()
        };
        (progress, stats)
    }

    enum Reference {
        Isolated {
            inputs: [Vec<f32>; 2],
            scores: Vec<Vec<f32>>,
        },
        Text {
            prompt: Vec<u32>,
            stop: u32,
            baseline: GenerateOutput,
        },
    }

    const PROMPT: &str = "Hello!";
    const PROMPT_IDS: [u32; 2] = [9707, 0];
    const STEPS: usize = 2;

    fn text_reference(
        language: &Gguf,
        model: &QwenModel,
        source: &ResidentSource<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Reference> {
        let tokenizer = Qwen2Tokenizer::from_gguf(language)?;
        let prompt = tokenizer.encode(PROMPT, false)?;
        ensure!(prompt == PROMPT_IDS, "unexpected prompt encoding");
        let stop = tokenizer.eos_token_id();
        drop(tokenizer);
        let mut delivered = Vec::with_capacity(STEPS);
        let baseline = model.generate_greedy_controlled(
            &Cpu::new(),
            source,
            &prompt,
            STEPS,
            &[stop],
            false,
            check,
            |id| {
                delivered.push(id);
                Ok(())
            },
        )?;
        ensure!(
            baseline.generated == delivered
                && delivered.first() == Some(&358)
                && delivered.len() + usize::from(baseline.stop_token.is_some()) == STEPS,
            "unexpected CPU continuation or callback sequence"
        );
        Ok(Reference::Text {
            prompt,
            stop,
            baseline,
        })
    }

    pub fn run() -> Result<Value> {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        let trace = std::env::var_os("HAG_TRACE_SUBMISSION");
        if matches!(
            args.first().and_then(|arg| arg.to_str()),
            Some(
                "--cpu-vision"
                    | "--native-vision"
                    | "--cpu-unified"
                    | "--native-unified"
                    | "--cpu-unified-cached"
                    | "--native-unified-cached"
            )
        ) {
            return vision::run(&args, trace.as_deref());
        }
        if matches!(
            args.first().and_then(|arg| arg.to_str()),
            Some(
                "--cpu-resident"
                    | "--native-resident"
                    | "--cpu-cached"
                    | "--native-cached"
                    | "--cpu-decode"
                    | "--native-decode"
            )
        ) {
            return resident::run(&args, trace.as_deref());
        }
        if matches!(
            args.first().and_then(|arg| arg.to_str()),
            Some("--cpu-blocks" | "--native-blocks" | "--cpu-ffn" | "--native-ffn")
        ) {
            return blocks::run(&args, trace.as_deref());
        }
        let opts = parse(&args, trace.as_deref())?;
        let start = Instant::now();
        let mut check = || -> Result<()> {
            ensure!(
                start.elapsed() < Duration::from_secs(180),
                "cooperative probe deadline exceeded"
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
        let plan = HeadPlan::bind(&model, &language)?;
        let head = language
            .get("output.weight")
            .context("missing untied head")?;
        let schedule = opts.schedule;
        ensure!(
            language.len() == 399
                && model.weight_memory()?.checkpoint_bytes() == 5_142_740_992
                && projector.len() == 352
                && encoder.weight_bytes() == 1_159_009_216
                && encoder.text_checkpoint_id() == language.checkpoint_id()
                && encoder.checkpoint_id() == projector.checkpoint_id()
                && plan.geometry().rows() == ROWS
                && plan.geometry().cols() == COLS
                && plan.tiles() as u64 == TILES
                && head.nbytes() == PACKED
                && plan.memory(schedule) == limits(schedule),
            "unexpected 8B manifest, binding or head layout"
        );
        let (config, footprint) = plan.hag_requirements(schedule)?;
        let recording = footprint.host_bytes()?;
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let ceiling = match schedule {
            HeadSchedule::Streamed => 4 * MIB,
            HeadSchedule::Resident => 512 * MIB,
        };
        ensure!(
            charge <= ceiling
                && u64::from(config.weight_capacity_bytes) == limits(schedule).packed_bytes
                && u64::from(config.tensor_capacity_bytes) == TENSORS
                && config.auxiliary_capacity_bytes == 4096,
            "queue exceeds isolated head limits"
        );
        // CPU comparison reads the complete head. The mixed run has its
        // own smaller body forecast, including the live dense FFN weights.
        let (ordinary, mixed) = if opts.text_prompt {
            let buffers = model.greedy_generate_buffer_bytes(PROMPT_IDS.len(), STEPS)?;
            let ordinary = model
                .weight_memory()?
                .largest_request_bytes()
                .checked_add(buffers)
                .and_then(|n| n.checked_add(Cpu::MATVEC_SCRATCH_BYTES))
                .context("CPU reference working set overflows")?;
            let mixed = plan.text_working_bytes(&model, PROMPT_IDS.len(), STEPS)?;
            ensure!(
                ordinary <= 512 * MIB && mixed <= 192 * MIB,
                "unexpected CPU working set"
            );
            (ordinary, mixed)
        } else {
            (0, 0)
        };
        let host_requirement = check_available(charge, recording, ordinary.max(mixed))?;
        let source = ResidentSource::new(&language);
        let cpu_start = Instant::now();
        let reference = if opts.text_prompt {
            text_reference(&language, &model, &source, &mut check)?
        } else {
            let input: Vec<_> = (0..COLS)
                .map(|i| ((i * 37 + 11) % 257) as f32 / 128.0 - 1.0)
                .collect();
            let changed: Vec<_> = input.iter().map(|x| -0.5 * x).collect();
            let inputs = [input, changed];
            let mut references = Vec::with_capacity(2);
            for input in &inputs {
                let scores = weights::matvec(
                    head,
                    &source,
                    &Cpu::new(),
                    input,
                    ReadLimits::default(),
                    &mut check,
                )?;
                ensure!(scores.len() == ROWS, "CPU reference extent differs");
                references.push(scores);
            }
            ensure!(
                greedy(&references[0])? != greedy(&references[1])?,
                "inconclusive changed-input fixture"
            );
            Reference::Isolated {
                inputs,
                scores: references,
            }
        };
        let cpu_us = cpu_start.elapsed().as_micros();

        // No device examination until the entire CPU reference succeeds.
        ensure!(
            pair == identify()?,
            "checkpoint changed during CPU traversal"
        );
        check_available(charge, recording, mixed)?;
        check()?;
        verify_node(&opts.node, opts.minor)?;
        let budget = MemoryBudget::new(ceiling);
        let result = (|| -> Result<Value> {
            // HAG rechecks the opened fd's driver, PCI ID, family, compute IP
            // and allowed ring. Never enumerate, substitute or retry a device.
            let open_start = Instant::now();
            let device =
                NativeExecutionDevice::open_with_profile(&opts.node, &budget, config, PROFILE)?;
            let open_us = open_start.elapsed().as_micros();
            verify_node(&opts.node, opts.minor)?;
            ensure!(
                device.profile() == PROFILE
                    && budget.current_bytes() == charge
                    && device.stats()?
                        == NativeExecutionStats {
                            allocation_bytes: charge,
                            ..Default::default()
                        },
                "unexpected fresh queue or budget"
            );
            let prepare_start = Instant::now();
            let mut prepared = match schedule {
                HeadSchedule::Streamed => {
                    plan.prepare_streamed(&device, &source, limits(schedule), &mut check)?
                }
                HeadSchedule::Resident => {
                    plan.prepare_resident(&device, &source, limits(schedule), &mut check)?
                }
            };
            let prepare_us = prepare_start.elapsed().as_micros();
            ensure!(
                (prepared.stats(), device.stats()?) == expected(schedule, charge, 0),
                "unexpected preparation counters"
            );
            let mut passes = Vec::with_capacity(STEPS);
            let mut text_receipt = None;
            match &reference {
                Reference::Isolated { inputs, scores } => {
                    for (index, (input, reference)) in inputs.iter().zip(scores).enumerate() {
                        let before = device.stats()?;
                        let projection_start = Instant::now();
                        let actual = prepared.project(input, &mut check)?;
                        let elapsed_us = projection_start.elapsed().as_micros();
                        let stats = device.stats()?;
                        ensure!(
                            (prepared.stats(), stats)
                                == expected(schedule, charge, index as u64 + 1)
                                && budget.current_bytes() == charge,
                            "pass {index} accounting, completion or queue health differs"
                        );
                        let token = compare(&actual, reference)
                            .with_context(|| format!("projection {index}"))?;
                        passes.push(json!({
                            "projection_us": elapsed_us, "finite_bitwise_matches": actual.len(),
                            "greedy_id": token, "cpu_greedy_id": greedy(reference)?,
                            "uploaded_weight_bytes": stats.uploaded_weight_bytes - before.uploaded_weight_bytes,
                            "score_readback_bytes": stats.host_read_bytes - before.host_read_bytes,
                            "fenced_dispatches": stats.dispatch_count - before.dispatch_count,
                            "logical_submissions": stats.logical_submissions - before.logical_submissions,
                        }));
                        check()?;
                    }
                }
                Reference::Text {
                    prompt,
                    stop,
                    baseline,
                } => {
                    let started = Instant::now();
                    let mut delivered = Vec::with_capacity(STEPS);
                    let result = prepared.generate_text_greedy_controlled(
                        &model,
                        &source,
                        prompt,
                        STEPS,
                        &[*stop],
                        mixed,
                        &mut check,
                        |id| {
                            let index = delivered.len();
                            ensure!(
                                baseline.generated.get(index) == Some(&id),
                                "mixed greedy token differs at step {index}"
                            );
                            let stats = device.stats()?;
                            ensure!(
                                stats == expected(schedule, charge, index as u64 + 1).1
                                    && budget.current_bytes() == charge,
                                "mixed queue accounting differs at step {index}"
                            );
                            delivered.push(id);
                            passes.push(json!({
                                "greedy_id": id,
                                "cpu_greedy_id": baseline.generated[index],
                                "elapsed_to_token_us": started.elapsed().as_micros(),
                                "cumulative_fenced_dispatches": stats.dispatch_count,
                            }));
                            Ok(())
                        },
                    )?;
                    let elapsed = started.elapsed().as_micros();
                    ensure!(
                        &result == baseline && result.generated == delivered,
                        "text result, stop reason or emitted token sequence differs"
                    );
                    ensure!(
                        (prepared.stats(), device.stats()?)
                            == expected(schedule, charge, STEPS as u64)
                            && budget.current_bytes() == charge,
                        "final mixed execution counters differ"
                    );
                    text_receipt = Some(json!({
                        "prompt": PROMPT, "input_ids": prompt, "generated_ids": delivered,
                        "stop_token": result.stop_token, "finish_reason": format!("{:?}", result.finish_reason),
                        "eos_id": stop, "evaluated_rows": STEPS, "cpu_working_bytes": ordinary,
                        "mixed_working_bytes": mixed, "mixed_generation_us": elapsed,
                        "comparison": "greedy IDs, callback order, stop token and finish reason",
                    }));
                }
            }
            let progress = prepared.stats();
            drop(prepared);
            let stats = device.stats()?;
            let mut retired = expected(schedule, charge, STEPS as u64).1;
            retired.weight_live_bytes = 0;
            retired.tensor_live_bytes = 0;
            ensure!(
                stats == retired && budget.current_bytes() == charge,
                "resources did not retire cleanly"
            );
            let mut receipt = json!({
                "schema": 1, "scope": "isolated Qwen3-VL-8B output.weight Q6_K",
                "gpu_qualified": false, "full_graph_available": false, "cpu_fallback": false,
                "backend": device.name(), "profile": format!("{:?}", device.profile()),
                "schedule": format!("{schedule:?}"), "render_node": opts.node,
                "required_hardware": "AMDGPU 0x1586 family 150 GC 11.5.1 compute ring 0",
                "model": pair[0], "projector": pair[1],
                "head_offset": head.offset(), "head_bytes": PACKED, "tiles_per_pass": TILES,
                "gpu_budget_bytes": ceiling, "gpu_charge_bytes": charge,
                "recording_estimate_bytes": recording, "required_available_bytes": host_requirement,
                "weight_peak_bytes": stats.weight_peak_bytes, "tensor_peak_bytes": stats.tensor_peak_bytes,
                "source_read_bytes": progress.returned_read_bytes, "source_read_count": progress.read_attempts,
                "uploaded_weight_bytes": stats.uploaded_weight_bytes, "host_write_bytes": stats.host_write_bytes,
                "host_read_bytes": stats.host_read_bytes, "fenced_dispatches": stats.dispatch_count,
                "logical_submissions": stats.logical_submissions, "cpu_reference_us": cpu_us,
                "queue_open_us": open_us, "preparation_us": prepare_us, "passes": passes,
            });
            if let Some(text) = text_receipt {
                receipt["scope"] =
                    json!("Qwen3-VL-8B CPU text transformer with HAG Q6_K output head");
                receipt["text"] = text;
            }
            Ok(receipt)
        })();
        // Check teardown even after a failed open, transfer or dispatch. A
        // quarantined allocation must never be reported as a successful run.
        let retained = budget.current_bytes();
        if retained != 0 {
            let why = format!("native cleanup retained {retained} bytes");
            return match result {
                Err(e) => Err(e.context(why)),
                Ok(_) => anyhow::bail!(why),
            };
        }
        let mut report = result?;
        ensure!(
            pair == identify()?,
            "checkpoint changed during native traversal"
        );
        check()?;
        report["budget_after_drop_bytes"] = json!(retained);
        report["total_us"] = json!(start.elapsed().as_micros());
        Ok(report)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn explicit_node_and_schedule_and_disabled_trace_are_required() {
            let mut args = [
                "--native",
                "/dev/dri/renderD128",
                "streamed",
                "/text.gguf",
                "/mmproj.gguf",
            ]
            .map(OsString::from);
            let off = Some(OsStr::new("0"));
            assert_eq!(parse(&args, off).unwrap().schedule, HeadSchedule::Streamed);
            assert!(!parse(&args, off).unwrap().text_prompt);
            args[0] = "--native-text".into();
            assert!(parse(&args, off).unwrap().text_prompt);
            args[2] = "resident".into();
            assert_eq!(parse(&args, off).unwrap().schedule, HeadSchedule::Resident);
            for trace in [None, Some(OsStr::new("1")), Some(OsStr::new("00"))] {
                assert!(parse(&args, trace).is_err());
            }
            assert!(parse(&args[1..], off).is_err());
            for (index, value) in [
                (0, "--check-head"),
                (1, "auto"),
                (1, "/dev/dri/card0"),
                (1, "/dev/dri/renderD127"),
                (1, "/dev/dri/renderD256"),
                (1, "/dev/dri/renderD0128"),
                (1, "/dev/dri/../dri/renderD128"),
                (2, "auto"),
                (3, "text.gguf"),
                (4, "mmproj.gguf"),
            ] {
                let mut bad = args.clone();
                bad[index] = value.into();
                assert!(parse(&bad, off).is_err(), "accepted {value}");
            }
        }

        #[test]
        fn every_score_and_first_maximum_must_match() {
            let reference = [1.0, 2.0, 2.0, 0.0];
            assert_eq!(compare(&reference, &reference).unwrap(), 1);
            assert!(compare(&reference[..3], &reference).is_err());
            assert!(compare(&[1.0, 2.0, 2.0, -0.0], &reference).is_err());
            assert!(compare(&[1.0, 2.0, 3.0, 0.0], &reference).is_err());
            assert!(compare(&[f32::NAN], &[f32::NAN]).is_err());
            assert!(compare(&[f32::INFINITY], &[f32::INFINITY]).is_err());
        }

        #[test]
        fn streaming_reloads_and_resident_replays_keep_the_same_dispatch_count() {
            let (initial, queue) = expected(HeadSchedule::Resident, 1, 0);
            assert_eq!(initial.uploaded_bytes, PACKED);
            assert_eq!(queue.dispatch_attempts, 0);
            let (stream, s) = expected(HeadSchedule::Streamed, 1, 2);
            let (resident, r) = expected(HeadSchedule::Resident, 1, 2);
            assert_eq!(s.dispatch_count, 594);
            assert_eq!(r.dispatch_count, s.dispatch_count);
            assert_eq!(stream.submission_attempts, 594);
            assert_eq!(resident.submission_attempts, 2);
            assert_eq!(resident.uploaded_bytes, initial.uploaded_bytes);
            assert_eq!(stream.uploaded_bytes, 2 * initial.uploaded_bytes);
            assert_eq!(s.host_write_bytes - r.host_write_bytes, PACKED);
            assert_eq!(r.host_read_bytes, 1_215_488);
            assert_eq!(r.host_read_bytes, s.host_read_bytes);
        }
    }
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
fn main() -> anyhow::Result<()> {
    let report = hag_qwen3vl_head_probe::run()?;
    serde_json::to_writer_pretty(std::io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

#[cfg(not(all(target_os = "linux", feature = "hag-native")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("hag_qwen3vl_head_probe requires Linux and --features hag-native")
}
