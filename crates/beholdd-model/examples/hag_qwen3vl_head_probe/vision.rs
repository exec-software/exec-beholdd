//! Compare the existing 64×64 still-image fixture end to end. The immediate
//! CPU reference completes before opening a queue. Split mode verifies every
//! feature on the host. Unified mode keeps features resident and checks scores.
mod unified;
use super::*;
use beholdd_backend::execution::CpuExecutionDevice;
use beholdd_model::{
    qwen3vl_body::{ResidentPlan, ResidentStats, TextMemory, TextPlan},
    qwen3vl_vision::encoder::VisionFeatures,
};
use resident::{cached, parse_modes, pinned_stages, with_queue, Comparison};
use scores::{Scores, Tolerance};

const VISION: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlVisionProbe;
const TEXT: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;
const CEILING: u64 = 16 * MIB;
const SIDE: usize = 64;
const CELLS: usize = 4;
const FEATURES: usize = 4 * CELLS * COLS;
const FEATURE_BYTES: u64 = 4 * FEATURES as u64;
// The independent qwen3vl_multimodal capture and NumPy full-prefix fixture.
// The image straddles the two prefill chunks, with two placeholders in each.
const IDS: [u32; 8] = [9707, 151652, 151655, 151655, 151655, 151655, 151653, 0];
const WINNERS: [u32; STEPS] = [50994, 2428];
const CAPACITY: usize = IDS.len() + STEPS - 1;
const KV: u64 = 2_654_208;
const MEMORY: TextMemory = TextMemory {
    packed_bytes: TILE,
    tensor_bytes: KV + 1_232_896 + 1_134_080 + 276,
    source_tile_bytes: TILE,
    host_row_bytes: SCORES + 262_144,
};

fn pattern() -> Vec<u8> {
    (0..SIDE * SIDE * 3)
        .map(|i| ((i * 37 + i / 11 + 13) % 256) as u8)
        .collect()
}

fn feature_rows(
    stats: &mut Scores,
    actual: &[f32],
    reference: &[f32],
    tolerance: Option<Tolerance>,
) -> Result<()> {
    ensure!(
        actual.len() == CELLS * COLS && reference.len() == CELLS * COLS,
        "expected exactly four complete 4096-coordinate feature rows"
    );
    for (cell, (a, b)) in actual
        .chunks_exact(COLS)
        .zip(reference.chunks_exact(COLS))
        .enumerate()
    {
        stats
            .include(a, b, tolerance)
            .with_context(|| format!("feature cell {cell}"))?;
    }
    Ok(())
}

fn compare_features(
    actual: &VisionFeatures,
    reference: &VisionFeatures,
    tolerance: Option<Tolerance>,
) -> Result<Value> {
    ensure!(
        actual.text_checkpoint_id() == reference.text_checkpoint_id()
            && [actual, reference]
                .iter()
                .all(|f| (f.grid_width(), f.grid_height()) == (2, 2)),
        "invalid recorded feature binding or merged grid"
    );
    let mut stats = Scores::default();
    feature_rows(&mut stats, actual.merged(), reference.merged(), tolerance)
        .context("final image merger")?;
    for ((a, b), layer) in actual
        .deepstack()
        .iter()
        .zip(reference.deepstack())
        .zip([8, 16, 24])
    {
        feature_rows(&mut stats, a, b, tolerance)
            .with_context(|| format!("DeepStack block {layer}"))?;
    }
    ensure!(stats.compared == FEATURES, "incomplete visual comparison");
    Ok(json!({
        "merged_rows": CELLS, "deepstack_rows": 3 * CELLS,
        "deepstack_blocks":[8,16,24], "compared":stats.compared,
        "finite_bitwise_matches":stats.bitwise, "max_absolute_error":stats.max_absolute,
        "max_relative_error_nonzero_reference":stats.max_relative_nonzero,
        "max_fraction_of_limit":tolerance.map(|_|stats.max_fraction),
        "atol":tolerance.map(|t| t.absolute), "rtol":tolerance.map(|t| t.relative),
    }))
}

fn decoder_schedule(plan: &ResidentPlan, charge: u64) -> Result<[NativeExecutionStats; STEPS + 1]> {
    // Logical submissions, physical dispatches, packed bytes, writes, reads.
    pinned_stages(
        charge,
        MEMORY.tensor_bytes,
        0,
        if plan.row_batching() {
            resident::IMAGE_DECODER_SAVED
        } else {
            0
        },
        |_| 0,
        [
            (0, 0, 0, 6_254_628, 0),
            (52_601, 101_778, 9_072_399_360, 9_160_247_016, 851_200),
            (59_814, 115_112, 13_863_849_216, 13_962_517_024, 1_579_264),
        ],
        |n| plan.hag_expected_image(charge, IDS.len(), CELLS, n),
    )
}

// Sixteen patches form four B4 groups. Each of the four mergers
// projects four rows. Only the first temporal filter overwrites.
const VISION_SAVED: u64 = 12 * (3 + 27 * (3 * 3 + 3 + 9 + 3)) + 4 * 3 * (9 + 8);

fn grouped(mut stats: NativeExecutionStats, savings: u64) -> NativeExecutionStats {
    stats.shared_fence_savings += savings;
    stats.logical_submissions -= savings;
    stats
}

// Independent fixed-grid totals include all 36 nonzero interpolation taps,
// the second temporal projection's 48 scaled adds and 369 status packets.
fn encoder_retired(charge: u64) -> NativeExecutionStats {
    NativeExecutionStats {
        allocation_bytes: charge,
        weight_peak_bytes: 4_718_592,
        tensor_peak_bytes: 538_388,
        auxiliary_peak_bytes: 2_052,
        uploaded_weight_bytes: 1_146_544_128,
        host_write_bytes: 1_173_784_684,
        host_read_bytes: 356_608,
        dispatch_attempts: 50_463,
        dispatch_count: 50_463,
        logical_submissions: 16_719,
        ..Default::default()
    }
}

fn completed() -> ResidentStats {
    // Three visits to each packed projection tile, nine applications and
    // five ordinary token lookups. Four visual rows bypass token_embd.
    ResidentStats {
        body: StreamStats {
            read_attempts: 10_049,
            returned_read_bytes: 12_842_839_296,
            peak_read_bytes: TILE,
            uploaded_bytes: 12_842_839_296,
            submission_attempts: 30_137,
            completed_tiles: 10_049,
        },
        head: expected(HeadSchedule::Streamed, 0, STEPS as u64).0,
        finite_checks: 3 * (1 + 36 * 13) + 2 + 12,
        completed_chunks: 3,
        evaluated_positions: CAPACITY as u64,
        score_rows: STEPS as u64,
        kv_positions: 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Split,
    Unified,
    UnifiedCached,
}

fn inputs(args: &[OsString], trace: Option<&OsStr>) -> Result<(resident::Inputs, Mode)> {
    let (cpu, native, mode) = match args.first().and_then(|s| s.to_str()) {
        Some("--cpu-unified-cached" | "--native-unified-cached") => (
            "--cpu-unified-cached",
            "--native-unified-cached",
            Mode::UnifiedCached,
        ),
        Some("--cpu-unified" | "--native-unified") => {
            ("--cpu-unified", "--native-unified", Mode::Unified)
        }
        _ => ("--cpu-vision", "--native-vision", Mode::Split),
    };
    Ok((parse_modes(args, trace, cpu, native)?, mode))
}

pub(super) fn run(args: &[OsString], trace: Option<&OsStr>) -> Result<Value> {
    let (opts, mode) = inputs(args, trace)?;
    let start = Instant::now();
    let mut check = || -> Result<()> {
        ensure!(
            start.elapsed() < Duration::from_secs(240),
            "image probe cooperative deadline exceeded"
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
    let vision = encoder.device_plan(SIDE, SIDE)?;
    let vision = if opts.batch_rows {
        vision.with_row_batching()
    } else {
        vision
    };
    let memory = vision.memory();
    let immediate = encoder.memory_plan(SIDE, SIDE)?;
    let decoder = TextPlan::bind(&model, &language)?
        .with_prefill_size(4)?
        .into_resident(&model, &language, CAPACITY)?;
    let decoder = if opts.batch_rows {
        decoder.with_row_batching()
    } else {
        decoder
    };
    ensure!(
        identify()? == pair
            && projector.len() == 352
            && encoder.weight_bytes() == 1_159_009_216
            && encoder.text_checkpoint_id() == language.checkpoint_id()
            && encoder.checkpoint_id() == projector.checkpoint_id()
            && encoder.deepstack_layers() == [8, 16, 24]
            && immediate.image_tokens() == CELLS
            && immediate.feature_bytes() == FEATURE_BYTES
            && memory.feature_bytes == FEATURE_BYTES
            && memory.packed_bytes == 4_718_592
            && memory.source_tile_bytes == memory.packed_bytes
            && memory.tensor_bytes == 538_388
            && decoder.capacity() == CAPACITY
            && decoder.kv_bytes() == KV
            && decoder.memory() == MEMORY,
        "unexpected image plan or checkpoint pair"
    );
    let (vconfig, vfootprint) = vision.hag_requirements()?;
    let (config, footprint) = decoder.hag_requirements()?;
    let vcharge = vconfig.allocation_bytes_for_profile(VISION)?;
    let charge = config.allocation_bytes_for_profile(TEXT)?;
    let vrecording = vfootprint.host_bytes()?;
    let recording = footprint.host_bytes()?;
    ensure!(
        vcharge <= CEILING
            && charge <= CEILING
            && u64::from(vconfig.weight_capacity_bytes) == memory.packed_bytes
            && u64::from(vconfig.tensor_capacity_bytes) == memory.tensor_bytes
            && vconfig.auxiliary_capacity_bytes == 2_052
            && vfootprint.max_batch_commands == 32
            && vfootprint.max_batch_dispatches == 48
            && u64::from(config.weight_capacity_bytes) == TILE
            && u64::from(config.tensor_capacity_bytes) == MEMORY.tensor_bytes
            && config.auxiliary_capacity_bytes == 16_388
            && footprint.max_batch_dispatches == 384,
        "image queue requirements differ"
    );
    let stages = decoder_schedule(&decoder, charge)?;
    let retired = vision.hag_expected(vcharge)?;
    ensure!(
        retired
            == grouped(
                encoder_retired(vcharge),
                if opts.batch_rows { VISION_SAVED } else { 0 }
            ),
        "unexpected vision schedule: {retired:?}"
    );

    // The standalone phase checks above use the original unpinned plans.
    // Only the combined queue may retain decoder weights alongside features.
    let (decoder, initial) = if mode == Mode::UnifiedCached {
        cached::bind(decoder, &language)?
    } else {
        (decoder, ResidentStats::default())
    };
    let unified = (mode != Mode::Split)
        .then(|| unified::Plan::new(&decoder, &vision, initial))
        .transpose()?;
    let pixels = (SIDE * SIDE * 3) as u64;
    // Split mode retains the CPU features for comparison, then keeps the
    // recorded features through decode. Unified mode retains only the RGB.
    let (peak_charge, peak_recording, encoder_memory, reference_bytes, decoder_extra) =
        match &unified {
            Some(plan) => (
                plan.charge,
                plan.recording,
                vision.resident_memory(),
                0,
                pixels,
            ),
            None => (
                vcharge.max(charge),
                vrecording.max(recording),
                memory,
                FEATURE_BYTES,
                FEATURE_BYTES,
            ),
        };
    let ordinary = model
        .greedy_decode_buffer_bytes(IDS.len(), STEPS)?
        .checked_add(model.weight_memory()?.largest_request_bytes())
        .and_then(|n| n.checked_add(Cpu::MATVEC_SCRATCH_BYTES))
        .and_then(|n| n.checked_add(FEATURE_BYTES))
        .context("image reference memory overflow")?
        .max(immediate.working_set_bytes());
    let working = decoder.working_bytes(&model, IDS.len(), STEPS)?;
    let encoder_host = encoder_memory
        .host_bytes
        .checked_add(encoder_memory.source_tile_bytes)
        .and_then(|n| n.checked_add(reference_bytes + pixels))
        .context("image encoder working set overflows")?;
    ensure!(
        ordinary <= 512 * MIB && encoder_host <= 32 * MIB && working <= 32 * MIB,
        "unexpected image working set"
    );
    let required = check_available(
        peak_charge,
        peak_recording,
        (ordinary + pixels)
            .max(encoder_host)
            .max(working + decoder_extra),
    )?;
    let tokenizer = Qwen2Tokenizer::from_gguf(&language)?;
    ensure!(
        tokenizer.encode(PROMPT, false)? == PROMPT_IDS,
        "unexpected text encoding"
    );
    let stop = tokenizer.eos_token_id();
    drop(tokenizer);
    let cpu = Cpu::new();
    model.validate_device(&cpu)?;
    check()?;
    let source = ResidentSource::new(&language);
    let projector_source = ResidentSource::new(&projector);
    let rgb = pattern();
    let reference_start = Instant::now();
    let reference = encoder.encode_rgb8(&cpu, &projector_source, SIDE, SIDE, &rgb, &mut check)?;
    check()?;
    let baseline = model.greedy_decode_image(&cpu, &source, &IDS, &reference, STEPS)?;
    let cpu_us = reference_start.elapsed().as_micros();
    ensure!(
        baseline.generated == WINNERS
            && WINNERS[0] != stop
            && baseline.vocab == ROWS
            && baseline.step_logits.len() == STEPS * ROWS,
        "unexpected image reference continuation"
    );
    for (n, &id) in WINNERS.iter().enumerate() {
        let row = baseline
            .logits_for_step(n)
            .context("missing CPU image score row")?;
        ensure!(greedy(row)? == id as usize, "invalid CPU reference winner");
    }
    check()?;
    ensure!(
        pair == identify()?,
        "checkpoint changed during CPU image reference"
    );
    let comparison = Comparison {
        model: &model,
        source: &source,
        plan: &decoder,
        baseline: &baseline,
        stop,
        working,
        prompt: &IDS,
        initial,
        expected: cached::completed_after(completed(), initial),
        decode_profile: false,
    };
    let (mut report, vision_report, report_recording, scope) = if let Some(plan) = unified {
        drop(reference);
        check_available(
            plan.charge,
            plan.recording,
            encoder_host.max(working + pixels),
        )?;
        let (report, encode_us) = plan.run(
            opts.native.as_ref(),
            &vision,
            &projector_source,
            &rgb,
            &comparison,
            || {
                ensure!(
                    pair == identify()?,
                    "checkpoint changed during resident image encoding"
                );
                // The native queue already reserved both arenas. CPU execution
                // allocates its decoder storage lazily after this handoff.
                let pending = if opts.native.is_some() {
                    0
                } else {
                    let need = decoder.memory();
                    need.tensor_bytes + need.packed_bytes
                };
                check_available(pending, plan.recording, working + pixels)?;
                Ok(())
            },
            &mut check,
        )?;
        let vision_report = json!({
            "fixture":"qwen3vl_multimodal pattern", "width":SIDE,"height":SIDE,"patches":16,
            "feature_bytes":FEATURE_BYTES, "handoff":"resident", "feature_readback_bytes":0,
            "comparison":null, "encoding_us":encode_us,"peak_host_bytes":encoder_host,
        });
        (report, vision_report, plan.recording, "Qwen3-VL-8B single still, one queue with resident image features and final score comparison")
    } else {
        check_available(vcharge, vrecording, encoder_host)?;
        let encode_start = Instant::now();
        let (features, counters) = match &opts.native {
            Some(target) => with_queue(target, VISION, vconfig, CEILING, retired, |device, _| {
                vision.encode(device, &projector_source, &rgb, memory, &mut check)
            })?,
            None => (
                vision.encode(
                    &CpuExecutionDevice::new(),
                    &projector_source,
                    &rgb,
                    memory,
                    &mut check,
                )?,
                Value::Null,
            ),
        };
        let encode_us = encode_start.elapsed().as_micros();
        drop(rgb);
        check()?;
        let feature_report = compare_features(
            &features,
            &reference,
            opts.native.as_ref().map(|t| t.tolerance),
        )?;
        drop(reference);
        ensure!(
            pair == identify()?,
            "checkpoint changed during recorded image encoding"
        );
        check_available(charge, recording, working + FEATURE_BYTES)?;
        let report = comparison.compare(
            opts.native.as_ref(),
            Some(&features),
            config,
            &stages,
            CEILING,
            &mut check,
        )?;
        let vision_report = json!({
            "fixture":"qwen3vl_multimodal pattern", "width":SIDE,"height":SIDE,"patches":16,
            "feature_bytes":FEATURE_BYTES,"comparison":feature_report,"native":counters,
            "encoding_us":encode_us, "recording_estimate_bytes":vrecording,
            "peak_host_bytes_including_reference_features":encoder_host,
        });

        (report, vision_report, recording, "Qwen3-VL-8B single still, recorded image encoder then resident language decoder with host feature handoff")
    };
    ensure!(
        pair == identify()?,
        "checkpoint changed during image decoding"
    );
    check()?;
    report["schema"] = json!(1);
    if mode == Mode::UnifiedCached {
        report["scope"] = json!("Qwen3-VL-8B single still, one queue with resident image features and cached decoder weights");
        report["weight_cache"] = cached::report(&decoder, completed(), initial);
    } else {
        report["scope"] = json!(scope);
    }
    report["gpu_opened"] = json!(opts.native.is_some());
    report["gpu_qualified"] = json!(false);
    report["full_graph_available"] = json!(false);
    report["cpu_fallback"] = json!(false);
    report["model"] = pair[0].clone();
    report["projector"] = pair[1].clone();
    report["reference_ids"] = json!(baseline.generated);
    report["input_ids"] = json!(IDS);
    report["cpu_reference_us"] = json!(cpu_us);
    report["cpu_working_bytes"] = json!(ordinary + pixels);
    report["resident_working_bytes"] = json!(working);
    report["required_available_bytes"] = json!(required);
    report["recording_estimate_bytes"] = json!(report_recording);
    report["vision"] = vision_report;
    report["total_us"] = json!(start.elapsed().as_micros());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_image_modes_accept_their_own_arguments() -> Result<()> {
        let parse = |args: &[OsString], trace: Option<&OsStr>| {
            parse_modes(args, trace, "--cpu-vision", "--native-vision")
        };
        let cpu = ["--cpu-vision", "/text", "/projector"].map(OsString::from);
        let gpu = [
            "--native-vision",
            "/dev/dri/renderD128",
            "/text",
            "/projector",
            "--atol",
            "0.1",
            "--rtol",
            "0",
        ]
        .map(OsString::from);
        let disabled = Some(OsStr::new("0"));
        assert!(parse(&cpu, None)?.native.is_none());
        assert!(parse(&gpu, disabled)?.native.is_some());
        assert!(parse(&gpu, None).is_err());
        assert!(parse(&gpu[..4], disabled).is_err());
        assert!(parse(&[&cpu[..], &gpu[4..]].concat(), disabled).is_err());
        for (i, value) in [
            (0, "--native-resident"),
            (1, "auto"),
            (3, "relative"),
            (5, "-0.1"),
            (7, "NaN"),
        ] {
            let mut bad = gpu.clone();
            bad[i] = value.into();
            assert!(parse(&bad, disabled).is_err());
        }
        Ok(())
    }

    #[test]
    fn unified_requires_explicit_mode_and_native_tolerances() -> Result<()> {
        let mut cpu = ["--cpu-unified", "/text", "/projector"].map(OsString::from);
        let mut gpu = [
            "--native-unified",
            "/dev/dri/renderD128",
            "/text",
            "/projector",
            "--atol",
            "0.01",
            "--rtol",
            "0",
        ]
        .map(OsString::from);
        let disabled = Some(OsStr::new("0"));
        let (opts, unified) = inputs(&cpu, None)?;
        assert!(unified == Mode::Unified && opts.native.is_none());
        let (opts, unified) = inputs(&gpu, disabled)?;
        assert!(unified == Mode::Unified && opts.native.is_some());
        assert!(inputs(&gpu, None).is_err());
        assert!(inputs(&gpu[..4], disabled).is_err());
        assert!(inputs(&[&cpu[..], &gpu[4..]].concat(), disabled).is_err());
        for (i, value) in [
            (0, "--cpu-unified"),
            (1, "auto"),
            (2, "relative"),
            (5, "NaN"),
            (7, "-1"),
        ] {
            let mut bad = gpu.clone();
            bad[i] = value.into();
            assert!(inputs(&bad, disabled).is_err());
        }
        cpu[0] = "--cpu-unified-cached".into();
        gpu[0] = "--native-unified-cached".into();
        let (opts, mode) = inputs(&cpu, None)?;
        assert!(mode == Mode::UnifiedCached && opts.native.is_none());
        let (opts, mode) = inputs(&gpu, disabled)?;
        assert!(mode == Mode::UnifiedCached && opts.native.is_some());
        assert!(inputs(&gpu, None).is_err());
        assert!(inputs(&gpu[..4], disabled).is_err());
        assert!(inputs(&[&cpu[..], &gpu[4..]].concat(), disabled).is_err());
        cpu[0] = "--cpu-vision-cached".into();
        assert!(inputs(&cpu, None).is_err());
        cpu[0] = "--cpu-vision".into();
        gpu[0] = "--native-vision".into();
        assert_eq!(inputs(&cpu, None)?.1, Mode::Split);
        assert_eq!(inputs(&gpu, disabled)?.1, Mode::Split);
        Ok(())
    }

    #[test]
    fn every_feature_position_is_checked_even_in_the_final_cell() -> Result<()> {
        let reference = vec![0.0; CELLS * COLS];
        let mut actual = reference.clone();
        let mut stats = Scores::default();
        let limit = Some(Tolerance {
            absolute: 0.25,
            relative: 0.0,
        });
        for _ in 0..4 {
            feature_rows(&mut stats, &actual, &reference, None)?;
        }
        assert_eq!((stats.compared, stats.bitwise), (FEATURES, FEATURES));
        assert!(feature_rows(&mut stats, &actual[..COLS], &reference, limit).is_err());
        for cell in 1..=CELLS {
            let tail = cell * COLS - 1;
            actual[tail] = 0.25;
            assert!(feature_rows(&mut stats, &actual, &reference, None).is_err());
            feature_rows(&mut stats, &actual, &reference, limit)?;
            for invalid in [0.251, f32::NAN, f32::INFINITY] {
                actual[tail] = invalid;
                assert!(feature_rows(&mut stats, &actual, &reference, limit).is_err());
            }
            actual[tail] = 0.0;
        }
        Ok(())
    }

    #[test]
    fn pattern_and_traffic_cover_two_prefill_chunks_and_the_cache_append() {
        let rgb = pattern();
        assert_eq!(rgb.len(), SIDE * SIDE * 3);
        assert_eq!(&rgb[..3], &[13, 50, 87]);
        assert_eq!(IDS[..4].iter().filter(|&&id| id == 151655).count(), 2);
        assert_eq!(IDS[4..].iter().filter(|&&id| id == 151655).count(), 2);
        let encoder = encoder_retired(0);
        assert_eq!(encoder.host_read_bytes, FEATURE_BYTES + 369 * 256);
        assert_eq!(FEATURES, 65_536);
        let decoder = completed();
        assert_eq!(
            decoder.body.returned_read_bytes + decoder.head.returned_read_bytes,
            13_863_849_216
        );
        assert_eq!(
            decoder.finite_checks * 256 + decoder.score_rows * SCORES,
            1_579_264
        );
        assert_eq!(decoder.body.completed_tiles, 3 * 3348 + 5);
        assert_eq!(decoder.body.submission_attempts, 9 * 3348 + 5);
        assert_eq!(MEMORY.tensor_bytes, 5_021_460);
    }
}
