//! Compare the ordinary CPU graph against one explicitly chosen streamed
//! schedule. The CPU-only mode never opens, enumerates or verifies render nodes.

use super::*;
use beholdd_backend::execution::CpuExecutionDevice;
use beholdd_model::{
    qwen3vl_body::{BodyCost, FeedForwardCost, FeedForwardStats, TextMemory, TextPlan},
    DecodeOutput, GenerationFinishReason,
};
use scores::{Scores, Tolerance};
use std::cell::Cell;

const BLOCK_USAGE: &str = "usage: hag_qwen3vl_head_probe --cpu-blocks|--cpu-ffn TEXT PROJECTOR\n\
    hag_qwen3vl_head_probe --native-blocks /dev/dri/renderDNNN TEXT PROJECTOR\n\
    hag_qwen3vl_head_probe --native-ffn /dev/dri/renderDNNN TEXT PROJECTOR --atol A --rtol R\n\
    Use absolute paths and finite tolerances in 0..=1.";
const VL: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;
const CEILING: u64 = 4 * MIB;
const PLAN: TextMemory = TextMemory {
    packed_bytes: TILE,
    tensor_bytes: TENSORS + 2 * 65_536,
    source_tile_bytes: TILE,
    host_row_bytes: SCORES,
};
// Fixed independently of the runtime planner, from the GGUF operator inventory.
const BODY: BodyCost = BodyCost {
    packed_bytes: 4_280_944_896,
    tiles: 3349,
    allocated_bytes: 10_928_128,
    readback_bytes: 5_619_712,
};

const LAYERS: u64 = 36;
const PACKET: u64 = 276;
const CHECK_INIT: u64 = PACKET + 16 + 256;

#[derive(Clone, Copy, Debug)]
enum FeedForward {
    Host,
    DeviceExact,
    DeviceApprox(Tolerance),
}

impl FeedForward {
    fn device(self) -> bool {
        !matches!(self, Self::Host)
    }

    fn tolerance(self) -> Option<Tolerance> {
        match self {
            Self::DeviceApprox(limits) => Some(limits),
            _ => None,
        }
    }

    fn memory(self) -> TextMemory {
        if self.device() {
            // Two simultaneous rows, each with a 4096-coordinate input
            // reused for down and two 12288-coordinate intermediate views.
            TextMemory {
                tensor_bytes: TENSORS + PACKET + 2 * 114_688,
                ..PLAN
            }
        } else {
            PLAN
        }
    }

    fn body(self) -> BodyCost {
        if self.device() {
            BodyCost {
                allocated_bytes: BODY.allocated_bytes - LAYERS * 81_920,
                readback_bytes: BODY.readback_bytes - LAYERS * 98_304,
                ..BODY
            }
        } else {
            BODY
        }
    }

    fn cost(self) -> Option<FeedForwardCost> {
        self.device().then_some(FeedForwardCost {
            reuse_write_bytes: LAYERS * 16_384,
            operations: FeedForwardStats {
                finite_checks: LAYERS * 3,
                swiglu_dispatches: LAYERS * 3,
                completed_rows: LAYERS,
            },
        })
    }
}

struct Inputs {
    native: Option<(PathBuf, u8)>,
    text: PathBuf,
    projector: PathBuf,
    ffn: FeedForward,
}

fn inputs(args: &[OsString], trace: Option<&OsStr>) -> Result<Inputs> {
    let native = |node: &OsString| -> Result<_> {
        Ok(Some((PathBuf::from(node), render_minor(node, trace)?)))
    };
    let (native, text, projector, ffn) = match args {
        [mode, text, projector] if mode == "--cpu-blocks" => {
            (None, text, projector, FeedForward::Host)
        }
        [mode, text, projector] if mode == "--cpu-ffn" => {
            (None, text, projector, FeedForward::DeviceExact)
        }
        [mode, node, text, projector] if mode == "--native-blocks" => {
            (native(node)?, text, projector, FeedForward::Host)
        }
        [mode, node, text, projector, a, atol, r, rtol]
            if mode == "--native-ffn" && a == "--atol" && r == "--rtol" =>
        {
            (
                native(node)?,
                text,
                projector,
                FeedForward::DeviceApprox(Tolerance::parse(atol, rtol)?),
            )
        }
        _ => anyhow::bail!(BLOCK_USAGE),
    };
    ensure!(
        Path::new(text).is_absolute() && Path::new(projector).is_absolute(),
        BLOCK_USAGE
    );
    Ok(Inputs {
        native,
        text: text.into(),
        projector: projector.into(),
        ffn,
    })
}

fn progress(positions: u64) -> StreamStats {
    // Two prompt positions reuse one copy of every projection tile.
    // Both still require a distinct 2,304-byte embedding row.
    let passes = positions.saturating_sub(1);
    let tiles = (BODY.tiles - 1) * passes + positions;
    let bytes = (BODY.packed_bytes - 2_304) * passes + 2_304 * positions;
    StreamStats {
        read_attempts: tiles,
        returned_read_bytes: bytes,
        peak_read_bytes: if positions > 0 { TILE } else { 0 },
        uploaded_bytes: bytes,
        submission_attempts: BODY.tiles * positions,
        completed_tiles: tiles,
    }
}

// Valid only for the fixed two-step fixture. The initial two head tensors
// remain live across the whole run. Each body allocation is initialized and
// then overwritten with the input or sentinel. Lookup also binds a dummy.
fn counts(charge: u64, samples: usize, ffn: FeedForward) -> NativeExecutionStats {
    let (_, mut stats) = expected(HeadSchedule::Streamed, charge, samples as u64);
    if ffn.device() {
        stats.tensor_live_bytes += PACKET;
        stats.tensor_peak_bytes += PACKET;
        stats.host_write_bytes += CHECK_INIT;
    }
    if samples > 0 {
        let n = (PROMPT_IDS.len() + samples - 1) as u64;
        stats.tensor_peak_bytes = ffn.memory().tensor_bytes;
        stats.auxiliary_peak_bytes = 4;
        let uploaded = progress(n).uploaded_bytes;
        stats.uploaded_weight_bytes += uploaded;
        stats.host_write_bytes += uploaded + (2 * ffn.body().allocated_bytes + 4) * n;
        stats.host_read_bytes += ffn.body().readback_bytes * n;
        let rows = if ffn.device() { n * LAYERS } else { 0 };
        // Re-poison the down destination in the reused input. Each of
        // three checks writes pending and reads status. Each of three
        // separately recorded SwiGLU slices binds one F32 limit.
        stats.host_write_bytes += rows * (16_384 + 3 * (256 + 4));
        stats.host_read_bytes += rows * 3 * 256;
        let calls = BODY.tiles * n + 6 * rows;
        stats.dispatch_attempts += calls;
        stats.dispatch_count += calls;
        stats.logical_submissions += calls;
    }
    stats
}

struct Comparison<'a> {
    model: &'a QwenModel,
    source: &'a dyn beholdd_memory::WeightSource,
    plan: &'a TextPlan,
    baseline: &'a DecodeOutput,
    stop: u32,
    working: u64,
    ffn: FeedForward,
}

impl Comparison<'_> {
    fn execute(
        &self,
        device: &dyn ExecutionDevice,
        mut check_queue: impl FnMut(usize) -> Result<()>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Value> {
        let start = Instant::now();
        let mut prepared =
            self.plan
                .prepare_streamed(device, self.source, self.ffn.memory(), check)?;
        check_queue(0)?;
        let scores_seen = Cell::new(0);
        let mut comparison = Scores::default();
        let mut delivered = Vec::with_capacity(STEPS);
        let mut timings = Vec::with_capacity(STEPS);
        let result = prepared.generate_with_scores(
            self.model,
            &PROMPT_IDS,
            STEPS,
            &[self.stop],
            self.working,
            check,
            |id| {
                ensure!(
                    scores_seen.get() == delivered.len() + 1
                        && self.baseline.generated.get(delivered.len()) == Some(&id)
                        && id != self.stop,
                    "streamed token mismatch"
                );
                delivered.push(id);
                Ok(())
            },
            |scores| {
                let step = scores_seen.get();
                let reference = self
                    .baseline
                    .logits_for_step(step)
                    .context("extra score row")?;
                let id = comparison
                    .observe(scores, reference, self.ffn.tolerance())
                    .with_context(|| format!("streamed score row {step}"))?;
                ensure!(
                    self.baseline.generated[step] as usize == id,
                    "reference greedy ID mismatch"
                );
                scores_seen.set(step + 1);
                check_queue(step + 1)?;
                timings.push(start.elapsed().as_micros());
                Ok(())
            },
        )?;
        let scores_seen = scores_seen.get();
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
            scores_seen == STEPS
                && result.stop_token == stop
                && result.finish_reason == reason
                && result.generated == delivered
                && delivered.len() + usize::from(stop.is_some()) == STEPS,
            "streamed output length or termination differs"
        );
        let positions = (PROMPT_IDS.len() + STEPS - 1) as u64;
        let body = prepared.body_stats();
        let head = prepared.head_stats();
        ensure!(
            body == progress(positions)
                && head == expected(HeadSchedule::Streamed, 0, STEPS as u64).0,
            "unexpected streamed weight, upload or completion counters"
        );
        let ffn = prepared.feed_forward_stats();
        let rows = if self.ffn.device() {
            positions * LAYERS
        } else {
            0
        };
        ensure!(
            ffn.completed_rows == rows
                && ffn.finite_checks == 3 * rows
                && ffn.swiglu_dispatches == 3 * rows,
            "incomplete feed-forward execution"
        );
        let mut report = json!({
            "backend":device.name(),"generated_ids":delivered,"stop_token":result.stop_token,
            "finish_reason":format!("{:?}",result.finish_reason),
            "evaluated_positions":positions,"compared_score_rows":scores_seen,
            "elapsed_to_score_us":timings,
            "packed_read_bytes":body.returned_read_bytes+head.returned_read_bytes,
            "body_distinct_tiles":body.completed_tiles, "body_fenced_dispatches":body.submission_attempts, "prefill_width":2,"head_fenced_tiles":head.completed_tiles,
            "peak_packed_read_bytes":body.peak_read_bytes.max(head.peak_read_bytes),
            "streamed_generation_us":start.elapsed().as_micros()
        });
        if self.ffn.device() {
            report["device_ffn"] = json!({
                "completed_rows":ffn.completed_rows, "finite_checks":ffn.finite_checks,
                "swiglu_dispatches":ffn.swiglu_dispatches,
            });
        }
        comparison.report(&mut report, self.ffn.tolerance())?;
        Ok(report)
    }
}

pub(super) fn run(args: &[OsString], trace: Option<&OsStr>) -> Result<Value> {
    let opts = inputs(args, trace)?;
    let start = Instant::now();
    let mut check = || -> Result<()> {
        ensure!(
            start.elapsed() < Duration::from_secs(240),
            "streamed text cooperative deadline exceeded"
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
    let plan = TextPlan::bind(&model, &language)?.with_prefill_size(2)?;
    let plan = if opts.ffn.device() {
        plan.with_device_ffn()
    } else {
        plan
    };
    ensure!(
        pair == identify()?
            && projector.len() == 352
            && encoder.weight_bytes() == 1_159_009_216
            && encoder.text_checkpoint_id() == language.checkpoint_id()
            && encoder.checkpoint_id() == projector.checkpoint_id()
            && plan.memory() == opts.ffn.memory()
            && plan.device_ffn_cost() == opts.ffn.cost()
            && plan.body_cost() == opts.ffn.body(),
        "unexpected streamed plan or checkpoint pair"
    );
    let (config, footprint) = plan.hag_requirements()?;
    let charge = config.allocation_bytes_for_profile(VL)?;
    let recording = footprint.host_bytes()?;
    ensure!(
        charge <= CEILING
            && config.auxiliary_capacity_bytes == 4096
            && footprint.tensor_allocations == if opts.ffn.device() { 9 } else { 6 }
            && footprint.auxiliary_allocations == 1
            && u64::from(config.weight_capacity_bytes) == TILE
            && u64::from(config.tensor_capacity_bytes) == opts.ffn.memory().tensor_bytes,
        "unexpected streamed arena requirements"
    );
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
    for (i, &id) in baseline.generated.iter().enumerate() {
        ensure!(
            greedy(
                baseline
                    .logits_for_step(i)
                    .context("missing reference row")?
            )? == id as usize,
            "invalid reference scores"
        );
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
        ffn: opts.ffn,
    };
    let mut report = if let Some((node, minor)) = &opts.native {
        verify_node(node, *minor)?;
        let budget = MemoryBudget::new(CEILING);
        let actual = (|| -> Result<Value> {
            let device = NativeExecutionDevice::open_with_profile(node, &budget, config, VL)?;
            verify_node(node, *minor)?;
            ensure!(
                device.profile() == VL
                    && budget.current_bytes() == charge
                    && device.stats()?
                        == NativeExecutionStats {
                            allocation_bytes: charge,
                            ..Default::default()
                        },
                "unexpected fresh queue"
            );
            let mut receipt = comparison.execute(
                &device,
                |n| {
                    ensure!(
                        budget.current_bytes() == charge
                            && device.stats()? == counts(charge, n, opts.ffn),
                        "queue counters differ after {n} samples"
                    );
                    Ok(())
                },
                &mut check,
            )?;
            let mut retired = counts(charge, STEPS, opts.ffn);
            retired.tensor_live_bytes = 0;
            let stats = device.stats()?;
            ensure!(
                stats == retired && budget.current_bytes() == charge,
                "queue did not retire cleanly"
            );
            receipt["native"] = json!({
                "profile":format!("{VL:?}"),"render_node":node,"charge_bytes":charge,
                "weight_peak_bytes":stats.weight_peak_bytes,"tensor_peak_bytes":stats.tensor_peak_bytes,
                "auxiliary_peak_bytes":stats.auxiliary_peak_bytes,"host_write_bytes":stats.host_write_bytes,
                "host_read_bytes":stats.host_read_bytes,"fenced_dispatches":stats.dispatch_count,
                "logical_submissions":stats.logical_submissions,"uploaded_weight_bytes":stats.uploaded_weight_bytes
            });
            Ok(receipt)
        })();
        if budget.current_bytes() != 0 {
            let message = format!("native cleanup retained {} bytes", budget.current_bytes());
            return Err(actual.err().map_or_else(
                || anyhow::anyhow!("{message}"),
                |e| e.context(message.clone()),
            ));
        }
        actual?
    } else {
        comparison.execute(&CpuExecutionDevice::new(), |_| Ok(()), &mut check)?
    };
    ensure!(
        pair == identify()?,
        "checkpoint changed during streamed comparison"
    );
    check()?;
    report["scope"] = if opts.ffn.device() {
        json!("Qwen3-VL-8B streamed packed language matrices and device SwiGLU with host attention, KV, norms, residuals and sampling")
    } else {
        json!("Qwen3-VL-8B streamed packed language matrices with host attention, KV, norms, activation and sampling")
    };
    report["schema"] = json!(1);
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
    report["streamed_working_bytes"] = json!(working);
    report["required_available_bytes"] = json!(required);
    report["recording_estimate_bytes"] = json!(recording);
    report["total_us"] = json!(start.elapsed().as_micros());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_is_explicit_and_streamed_only() {
        let args = ["--native-blocks", "/dev/dri/renderD130", "/t", "/v"].map(OsString::from);
        let off = Some(OsStr::new("0"));
        assert_eq!(inputs(&args, off).unwrap().native.unwrap().1, 130);
        assert!(inputs(&args, None).is_err());
        assert!(inputs(&args, Some(OsStr::new("1"))).is_err());
        let cpu = ["--cpu-blocks", "/t", "/v"].map(OsString::from);
        assert!(inputs(&cpu, None).unwrap().native.is_none());
        assert!(inputs(&args[1..], off).is_err());
        for (index, value) in [
            (0, "--cpu-blocks"),
            (1, "auto"),
            (1, "/dev/dri/renderD0130"),
            (2, "relative"),
        ] {
            let mut bad = args.clone();
            bad[index] = value.into();
            assert!(inputs(&bad, off).is_err());
        }
    }

    #[test]
    fn only_native_ffn_accepts_and_requires_both_bounded_limits() -> Result<()> {
        let cpu = ["--cpu-ffn", "/t", "/v"].map(OsString::from);
        let opts = inputs(&cpu, None)?;
        assert!(opts.native.is_none());
        assert!(matches!(opts.ffn, FeedForward::DeviceExact));
        let args = [
            "--native-ffn",
            "/dev/dri/renderD130",
            "/t",
            "/v",
            "--atol",
            "0",
            "--rtol",
            "1",
        ]
        .map(OsString::from);
        let off = Some(OsStr::new("0"));
        let opts = inputs(&args, off)?;
        assert!(matches!(opts.ffn, FeedForward::DeviceApprox(_)));
        assert_eq!(opts.native.unwrap().1, 130);
        for len in 4..args.len() {
            assert!(inputs(&args[..len], off).is_err());
        }
        assert!(inputs(&args, None).is_err());
        assert!(inputs(&args, Some(OsStr::new("1"))).is_err());
        for (index, value) in [
            (0, "--native-blocks"),
            (1, "auto"),
            (4, "--rtol"),
            (5, "NaN"),
            (5, "1.0001"),
            (6, "--atol"),
            (7, "-0.01"),
            (7, "inf"),
        ] {
            let mut bad = args.clone();
            bad[index] = value.into();
            assert!(inputs(&bad, off).is_err());
        }
        assert!(inputs(&[&cpu[..], &args[4..]].concat(), off).is_err());
        let mut extra = args.to_vec();
        extra.push("0".into());
        assert!(inputs(&extra, off).is_err());
        Ok(())
    }

    #[test]
    fn device_ffn_keeps_checker_live_and_counts_every_status_and_activation() {
        let ffn = FeedForward::DeviceExact;
        let initial = counts(1, 0, ffn);
        assert_eq!(initial.tensor_live_bytes, 624_404);
        assert_eq!(initial.host_write_bytes, 624_676);
        let prompt = counts(1, 1, ffn);
        assert_eq!(prompt.dispatch_count, 7_427);
        assert_eq!(prompt.host_write_bytes, 4_825_852_812);
        assert_eq!(prompt.host_read_bytes, 4_824_576);
        let end = counts(1, 2, ffn);
        assert_eq!(end.dispatch_count, 11_289);
        assert_eq!(end.logical_submissions, 11_289);
        assert_eq!(end.uploaded_weight_bytes, 9_582_902_016);
        assert_eq!(end.host_write_bytes, 9_634_502_720);
        assert_eq!(end.host_read_bytes, 7_540_736);
        assert_eq!(end.tensor_peak_bytes, 853_780);
        assert_eq!(end.auxiliary_peak_bytes, 4);
        assert_eq!(end.tensor_live_bytes, initial.tensor_live_bytes);
    }

    #[test]
    fn cached_step_uses_one_body_and_one_head() {
        let a = counts(1, 1, FeedForward::Host);
        let b = counts(1, 2, FeedForward::Host);
        assert_eq!(a.dispatch_count, 2 * 3349 + 297);
        assert_eq!(b.dispatch_count - a.dispatch_count, 3646);
        assert_eq!(b.dispatch_count, 10_641);
        assert_eq!(b.uploaded_weight_bytes, 9_582_902_016);
        assert_eq!(b.host_write_bytes, 9_650_343_180);
        assert_eq!(b.host_read_bytes, 18_074_624);
        assert_eq!(b.auxiliary_peak_bytes, 4);
    }
}
