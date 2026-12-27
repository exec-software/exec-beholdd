//! One dense synthetic block exercises the complete streaming path without
//! granting a reduced checkpoint access to the public 8B profile.

mod resident;

use super::*;
use crate::GenerationFinishReason;
use beholdd_backend::{cpu::Cpu, execution::CpuExecutionDevice};
use beholdd_format::WeightRange;
use beholdd_memory::{ResidentSource, ResidentWeight, WeightAccess, WeightRequest};
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(super) fn checkpoint() -> Result<Gguf> {
    checkpoint_with_context(16)
}

fn checkpoint_with_context(context: u32) -> Result<Gguf> {
    checkpoint_with_geometry(context, 1, 1)
}

// Keep the 256-wide packed input rows while varying the Q/K head layout.
pub(super) fn checkpoint_with_geometry(context: u32, heads: u32, kv_heads: u32) -> Result<Gguf> {
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }
    assert!(matches!(heads, 1 | 2 | 4 | 8) && kv_heads > 0 && heads.is_multiple_of(kv_heads));
    let head_dim = 256 / heads;
    let kv_rows = u64::from(kv_heads * head_dim);
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(14u64.to_le_bytes());
    header.extend(11u64.to_le_bytes());
    string(&mut header, "general.architecture");
    header.extend(8u32.to_le_bytes());
    string(&mut header, "qwen3");
    for (key, value) in [
        ("block_count", 1u32),
        ("embedding_length", 256),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        ("attention.key_length", head_dim),
        ("attention.value_length", head_dim),
        ("feed_forward_length", 256),
        ("context_length", context),
    ] {
        string(&mut header, &format!("qwen3.{key}"));
        header.extend(4u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-6f32),
        ("rope.freq_base", 10_000.0),
    ] {
        string(&mut header, &format!("qwen3.{key}"));
        header.extend(6u32.to_le_bytes());
        header.extend(value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, kind, rows) in [
        ("token_embd.weight", 12u32, 2u64),
        ("output_norm.weight", 0, 1),
        ("output.weight", 14, 2),
        ("blk.0.attn_norm.weight", 0, 1),
        ("blk.0.attn_q.weight", 12, 256),
        ("blk.0.attn_k.weight", 13, kv_rows),
        ("blk.0.attn_v.weight", 14, kv_rows),
        ("blk.0.attn_q_norm.weight", 0, 1),
        ("blk.0.attn_k_norm.weight", 0, 1),
        ("blk.0.attn_output.weight", 12, 256),
        ("blk.0.ffn_norm.weight", 0, 1),
        ("blk.0.ffn_gate.weight", 23, 256),
        ("blk.0.ffn_up.weight", 13, 256),
        ("blk.0.ffn_down.weight", 14, 256),
    ] {
        string(&mut header, name);
        header.extend((if rows == 1 { 1u32 } else { 2 }).to_le_bytes());
        let columns = match name {
            "blk.0.attn_q_norm.weight" | "blk.0.attn_k_norm.weight" => head_dim,
            _ => 256,
        };
        header.extend(u64::from(columns).to_le_bytes());
        if rows > 1 {
            header.extend(rows.to_le_bytes());
        }
        header.extend(kind.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        if kind == 0 {
            for col in 0..columns {
                let scale = if columns == 256 {
                    1.0
                } else {
                    0.75 + col as f32 / 256.0
                };
                data.extend(scale.to_le_bytes());
            }
            continue;
        }
        // Token embeddings decode to +1 and -1. The untied head reverses
        // their signs, so the selected token alternates across cached steps.
        // Small nonzero, row-varying projections keep both residuals active.
        let stride = beholdd_core::ggml_block_geometry(kind).unwrap().1;
        for i in 0..rows {
            let mut block = vec![0; stride];
            let scale = if rows == 2 {
                if kind == 12 {
                    0x3c00u16
                } else {
                    0x2800
                }
            } else {
                (if kind == 12 || kind == 23 {
                    0x1000
                } else {
                    0x0400
                }) | i as u16
            };
            match kind {
                12 | 13 => {
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    let min = if rows == 2 && i == 1 { 2 } else { 0 };
                    block[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
                    block[4..8].fill(1);
                    block[8..12].fill(min);
                    block[12..16].fill(min << 4 | 1);
                    block[16..].fill(0x11);
                    if kind == 13 {
                        block[16..48].fill(0xff);
                    }
                }
                14 => {
                    block[192..208].fill(if rows == 2 && i == 1 { 255 } else { 1 });
                    block[208..].copy_from_slice(&scale.to_le_bytes());
                }
                23 => {
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                    block[2..4].fill(0xaa);
                    block[4..8].fill(0x11);
                    block[8..].fill(0x88);
                }
                _ => unreachable!(),
            }
            data.extend(block);
        }
        data.resize(data.len().next_multiple_of(32), 0);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(data);
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "vl-body-{}-{}.gguf",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    fs::File::create_new(&path)?.write_all(&header)?;
    let result = Gguf::open_single(&path);
    fs::remove_file(path)?;
    result
}

pub(super) fn fixture(gguf: &Gguf) -> Result<(QwenModel, TextPlan)> {
    let model = QwenModel::load(gguf)?;
    assert!(TextPlan::bind(&model, gguf).is_err());
    let head = HeadPlan::from_tensor(gguf.get("output.weight").unwrap())?;
    let plan = TextPlan::from_parts(gguf, head, 1)?;
    Ok((model, plan))
}

// Count source traffic independently of the plan. A second CPU read of any
// streamed matrix must fail the accounting even if both outputs are equal.
struct Source<'a> {
    gguf: &'a Gguf,
    packed_reads: AtomicUsize,
    cleanups: AtomicUsize,
    fail_down: AtomicBool,
}

impl<'a> Source<'a> {
    fn new(gguf: &'a Gguf) -> Self {
        Self {
            gguf,
            packed_reads: 0.into(),
            cleanups: 0.into(),
            fail_down: false.into(),
        }
    }

    fn tensor(&self, range: &WeightRange) -> &beholdd_format::GgufTensor {
        self.gguf
            .names()
            .map(|name| self.gguf.get(name).unwrap())
            .find(|w| w.locator() == range.locator())
            .unwrap()
    }
}

impl WeightSource for Source<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.gguf.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        let w = self.tensor(range);
        if w.kind().0 != 0 {
            self.packed_reads.fetch_add(1, Ordering::Relaxed);
            if w.locator() == self.gguf.get("token_embd.weight").unwrap().locator() {
                assert_eq!(access, WeightAccess::Demand);
                assert_eq!(range.nbytes(), 144);
            } else {
                assert_eq!(access, WeightAccess::Cyclic);
            }
            if w.locator() == self.gguf.get("blk.0.ffn_down.weight").unwrap().locator()
                && self.fail_down.swap(false, Ordering::Relaxed)
            {
                anyhow::bail!("injected down projection failure");
            }
        }
        ResidentWeight::load_range(self.gguf, range)
    }

    fn prefetch_phase(&self, requests: &[WeightRequest]) -> Result<()> {
        for request in requests {
            ensure!(
                self.tensor(&request.range()).kind().0 == 0,
                "prefetched packed weight"
            );
        }
        Ok(())
    }

    fn cancel_prefetch(&self) -> Result<()> {
        self.cleanups.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

const BODY_BYTES: u64 = 144 + 256 * (144 + 176 + 210 + 144 + 136 + 176 + 210);

#[test]
fn full_graph_matches_cpu_scores_and_reuses_resources_across_requests() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, plan) = fixture(&gguf)?;
    let source = Source::new(&gguf);
    let device = CpuExecutionDevice::new();
    let mut prepared = plan.prepare_streamed(&device, &source, plan.memory(), &mut || Ok(()))?;
    let prompt = [0, 1];
    let reference =
        model.greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), &prompt, 3, false)?;
    assert_eq!(reference.generated, [0, 1, 0]);
    let budget = plan.working_bytes(&model, prompt.len(), 3)?;
    let mut seen = Vec::new();
    let mut scores = Vec::new();
    let result = prepared.generate_with_scores(
        &model,
        &prompt,
        3,
        &[],
        budget,
        || Ok(()),
        |id| {
            seen.push(id);
            Ok(())
        },
        |row| {
            scores.extend_from_slice(row);
            Ok(())
        },
    )?;
    assert_eq!(seen, reference.generated);
    assert_eq!(result.generated, reference.generated);
    assert_eq!(scores, reference.step_logits);
    assert_eq!(result.finish_reason, GenerationFinishReason::MaxNewTokens);
    let stop = prepared.generate_with_scores(
        &model,
        &prompt,
        3,
        &[0],
        budget,
        || Ok(()),
        |_| panic!("emitted a stop"),
        |row| {
            assert_eq!(Some(row), reference.logits_for_step(0));
            Ok(())
        },
    )?;
    assert_eq!(stop.finish_reason, GenerationFinishReason::StopToken);
    assert_eq!(stop.stop_token, Some(0));
    assert!(stop.generated.is_empty());

    // First request evaluates four positions, second evaluates only its prompt.
    assert_eq!(
        prepared.body_stats(),
        StreamStats {
            read_attempts: 6 * 8,
            returned_read_bytes: 6 * BODY_BYTES,
            peak_read_bytes: 256 * 210,
            uploaded_bytes: 6 * BODY_BYTES,
            submission_attempts: 6 * 8,
            completed_tiles: 6 * 8,
        }
    );
    assert_eq!(
        prepared.head_stats(),
        StreamStats {
            read_attempts: 4,
            returned_read_bytes: 4 * 420,
            peak_read_bytes: 420,
            uploaded_bytes: 4 * 420,
            submission_attempts: 4,
            completed_tiles: 4,
        }
    );
    assert_eq!(source.packed_reads.load(Ordering::Relaxed), 6 * 8 + 4);
    assert_eq!(source.cleanups.load(Ordering::Relaxed), 2);
    Ok(())
}

#[test]
fn resource_and_checkpoint_refusals_precede_reads() -> Result<()> {
    let gguf = checkpoint()?;
    let other = checkpoint()?;
    let (model, plan) = fixture(&gguf)?;
    let foreign = QwenModel::load(&other)?;
    let source = Source::new(&gguf);
    let device = CpuExecutionDevice::new();
    let need = plan.memory();
    assert_eq!(
        need,
        TextMemory {
            packed_bytes: 256 * 210,
            source_tile_bytes: 256 * 210,
            tensor_bytes: (256 + 2 + 2 * 256) * 4,
            host_row_bytes: 256 * 4,
        }
    );
    assert_eq!(
        plan.body_cost(),
        BodyCost {
            packed_bytes: BODY_BYTES,
            tiles: 8,
            allocated_bytes: (1 + 2 * 7) * 256 * 4,
            readback_bytes: 8 * 256 * 4,
        }
    );
    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    {
        let (config, footprint) = plan.hag_requirements()?;
        assert_eq!(u64::from(config.weight_capacity_bytes), need.packed_bytes);
        assert_eq!(u64::from(config.tensor_capacity_bytes), need.tensor_bytes);
        assert_eq!(footprint.tensor_allocations, 4);
        assert_eq!(footprint.weight_allocations, 1);
        assert_eq!(footprint.retained_allocation_references, 3);
        assert_eq!(footprint.max_batch_dispatches, 1);
    }
    for limits in [
        TextMemory {
            packed_bytes: need.packed_bytes - 1,
            ..need
        },
        TextMemory {
            tensor_bytes: need.tensor_bytes - 1,
            ..need
        },
        TextMemory {
            source_tile_bytes: need.source_tile_bytes - 1,
            ..need
        },
        TextMemory {
            host_row_bytes: need.host_row_bytes - 1,
            ..need
        },
    ] {
        assert!(plan
            .prepare_streamed(&device, &source, limits, &mut || Ok(()))
            .is_err());
    }
    assert!(plan
        .prepare_streamed(&device, &ResidentSource::new(&other), need, &mut || Ok(()))
        .is_err());
    assert!(plan.working_bytes(&model, 16, 2).is_err());
    let mut prepared = plan.prepare_streamed(&device, &source, need, &mut || Ok(()))?;
    let limit = plan.working_bytes(&model, 1, 1)?;
    for (model, bytes, stops) in [
        (&foreign, limit, &[][..]),
        (&model, limit - 1, &[][..]),
        (&model, limit, &[2][..]),
    ] {
        assert!(prepared
            .generate_with_scores(
                model,
                &[0],
                1,
                stops,
                bytes,
                || Ok(()),
                |_| panic!("unexpected token"),
                |_| panic!("unexpected scores")
            )
            .is_err());
    }
    assert_eq!(source.packed_reads.load(Ordering::Relaxed), 0);
    assert_eq!(prepared.body_stats(), StreamStats::default());
    assert_eq!(prepared.head_stats(), StreamStats::default());
    Ok(())
}

#[test]
fn interrupted_layers_and_callbacks_discard_kv_and_allow_reuse() -> Result<()> {
    check_interrupted_requests(false)
}

#[test]
fn device_ffn_interruption_releases_views_and_allows_retry() -> Result<()> {
    check_interrupted_requests(true)
}

fn check_interrupted_requests(device_ffn: bool) -> Result<()> {
    let gguf = checkpoint()?;
    let (model, plan) = fixture(&gguf)?;
    let plan = if device_ffn {
        plan.with_device_ffn()
    } else {
        plan
    };
    let source = Source::new(&gguf);
    let device = CpuExecutionDevice::new();
    let mut prepared = plan.prepare_streamed(&device, &source, plan.memory(), &mut || Ok(()))?;
    let budget = plan.working_bytes(&model, 1, 2)?;
    source.fail_down.store(true, Ordering::Relaxed);
    let failed = prepared
        .generate_with_scores(
            &model,
            &[0],
            2,
            &[],
            budget,
            || Ok(()),
            |_| panic!("token from failed layer"),
            |_| panic!("scores from failed layer"),
        )
        .unwrap_err();
    assert!(format!("{failed:#}").contains("injected down projection failure"));
    assert_eq!(prepared.body_stats().read_attempts, 8);
    assert_eq!(prepared.body_stats().completed_tiles, 7);
    assert_eq!(prepared.head_stats(), StreamStats::default());
    // All activation checks completed before the injected down read error.
    assert_eq!(
        prepared.feed_forward_stats(),
        FeedForwardStats {
            finite_checks: if device_ffn { 3 } else { 0 },
            swiglu_dispatches: u64::from(device_ffn),
            completed_rows: 0,
        }
    );

    let cancelled = prepared
        .generate_with_scores(
            &model,
            &[0],
            2,
            &[],
            budget,
            || {
                ensure!(
                    source.packed_reads.load(Ordering::Relaxed) < 11,
                    "cancel during attention"
                );
                Ok(())
            },
            |_| panic!("token after cancellation"),
            |_| panic!("scores after cancellation"),
        )
        .unwrap_err();
    assert!(format!("{cancelled:#}").contains("cancel during attention"));
    assert_eq!(prepared.head_stats(), StreamStats::default());

    let error = prepared
        .generate_with_scores(
            &model,
            &[0],
            2,
            &[],
            budget,
            || Ok(()),
            |_| panic!("token after observer failure"),
            |_| anyhow::bail!("score sink failure"),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("score sink failure"));
    let error = prepared
        .generate_with_scores(
            &model,
            &[0],
            2,
            &[],
            budget,
            || Ok(()),
            |_| anyhow::bail!("token sink failure"),
            |_| Ok(()),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("token sink failure"));
    let retry = prepared.generate_with_scores(
        &model,
        &[0],
        2,
        &[],
        budget,
        || Ok(()),
        |_| Ok(()),
        |_| Ok(()),
    )?;
    assert_eq!(retry.generated, [1, 0]);
    assert_eq!(source.cleanups.load(Ordering::Relaxed), 5);
    Ok(())
}

#[test]
fn prompt_chunks_share_uploads_without_changing_cached_scores() -> Result<()> {
    check_prompt_chunks(false)
}

#[test]
fn resident_prompt_chunks_preserve_scores_across_uneven_tails() -> Result<()> {
    check_prompt_chunks(true)
}

fn check_prompt_chunks(device_ffn: bool) -> Result<()> {
    let gguf = checkpoint()?;
    let device = CpuExecutionDevice::new();
    for (width, prompt_passes) in [(1, 7), (2, 4), (4, 3)] {
        let (model, scalar) = fixture(&gguf)?;
        let max = scalar.memory();
        let plan = scalar.with_prefill_size(width)?;
        let plan = if device_ffn {
            plan.with_device_ffn()
        } else {
            plan
        };
        let source = Source::new(&gguf);
        if width > 1 || device_ffn {
            assert!(plan
                .prepare_streamed(&device, &source, max, &mut || Ok(()))
                .is_err());
        }
        let mut prepared =
            plan.prepare_streamed(&device, &source, plan.memory(), &mut || Ok(()))?;
        let prompt = [0, 1, 1, 0, 0, 1, 0];
        let reference =
            model.greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), &prompt, 2, false)?;
        let mut rows = Vec::new();
        let output = prepared.generate_with_scores(
            &model,
            &prompt,
            2,
            &[],
            plan.working_bytes(&model, prompt.len(), 2)?,
            || Ok(()),
            |_| Ok(()),
            |row| {
                rows.extend_from_slice(row);
                Ok(())
            },
        )?;
        assert_eq!(output.generated, reference.generated);
        assert!(rows
            .iter()
            .map(|v| v.to_bits())
            .eq(reference.step_logits.iter().map(|v| v.to_bits())));
        let evaluated = if device_ffn { 8 } else { 0 };
        assert_eq!(
            prepared.feed_forward_stats(),
            FeedForwardStats {
                finite_checks: 3 * evaluated,
                swiglu_dispatches: evaluated,
                completed_rows: evaluated,
            }
        );
        let stats = prepared.body_stats();
        // Seven prompt lookups, one decode lookup, and one set of seven
        // projection uploads per chunk and for the single cached position.
        assert_eq!(stats.read_attempts, 8 + 7 * (prompt_passes + 1));
        assert_eq!(stats.completed_tiles, stats.read_attempts);
        assert_eq!(stats.submission_attempts, 8 * 8);
        assert_eq!(
            source.packed_reads.load(Ordering::Relaxed) as u64,
            stats.read_attempts + 2
        );
    }
    for invalid in [0, 3, 5, usize::MAX] {
        assert!(fixture(&gguf)?.1.with_prefill_size(invalid).is_err());
    }
    Ok(())
}

#[test]
fn device_ffn_preflights_combined_scratch_checker_and_all_live_views() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, plan) = fixture(&gguf)?;
    assert!(plan.device_ffn_cost().is_none());
    let ordinary = plan.body_cost();
    let plan = plan
        .with_device_ffn()
        .with_prefill_size(4)?
        .with_device_ffn();
    let memory = plan.memory();
    assert_eq!(memory.tensor_bytes, 4 * (256 + 2 + 4 * 3 * 256) + 276);
    assert_eq!(memory.host_row_bytes, 4 * 4 * 256 + 262_144);
    assert_eq!(
        plan.body_cost(),
        BodyCost {
            allocated_bytes: ordinary.allocated_bytes - 3 * 256 * 4,
            readback_bytes: ordinary.readback_bytes - 2 * 256 * 4,
            ..ordinary
        }
    );
    assert_eq!(
        plan.device_ffn_cost(),
        Some(FeedForwardCost {
            reuse_write_bytes: 256 * 4,
            operations: FeedForwardStats {
                finite_checks: 3,
                swiglu_dispatches: 1,
                completed_rows: 1,
            }
        })
    );
    let device = CpuExecutionDevice::new();
    let spec = device.finite_check_spec().unwrap();
    for invalid in [
        beholdd_backend::execution::FiniteCheckSpec {
            max_elements: 255,
            ..spec
        },
        beholdd_backend::execution::FiniteCheckSpec {
            host_scratch_bytes: 262_145,
            ..spec
        },
        beholdd_backend::execution::FiniteCheckSpec {
            resident_tensor_bytes: 277,
            ..spec
        },
    ] {
        assert!(plan.validate_checker(invalid).is_err());
    }
    let source = Source::new(&gguf);
    for limits in [
        TextMemory {
            tensor_bytes: memory.tensor_bytes - 1,
            ..memory
        },
        TextMemory {
            host_row_bytes: memory.host_row_bytes - 1,
            ..memory
        },
    ] {
        assert!(plan
            .prepare_streamed(&device, &source, limits, &mut || Ok(()))
            .is_err());
    }
    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    {
        let (config, recording) = plan.hag_requirements()?;
        assert_eq!(u64::from(config.tensor_capacity_bytes), memory.tensor_bytes);
        assert_eq!(recording.tensor_allocations, 15);
        assert_eq!(recording.auxiliary_allocations, 1);
        assert_eq!(recording.retained_allocation_references, 3);
        assert_eq!(recording.max_batch_dispatches, 1);
    }
    let mut polls = 0;
    let cancelled = plan.prepare_streamed(&device, &source, memory, &mut || {
        polls += 1;
        ensure!(polls < 3, "cancel after checker preparation");
        Ok(())
    });
    assert!(cancelled.is_err());
    assert_eq!(polls, 3);
    let mut prepared = plan.prepare_streamed(&device, &source, memory, &mut || Ok(()))?;
    let short = plan.working_bytes(&model, 3, 1)? - 1;
    assert!(prepared
        .generate_with_scores(
            &model,
            &[0, 0, 1],
            1,
            &[],
            short,
            || Ok(()),
            |_| panic!("unexpected token"),
            |_| panic!("unexpected scores"),
        )
        .is_err());
    assert_eq!(source.packed_reads.load(Ordering::Relaxed), 0);
    assert_eq!(prepared.feed_forward_stats(), FeedForwardStats::default());
    Ok(())
}
