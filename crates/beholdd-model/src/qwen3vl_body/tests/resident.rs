//! End-to-end device-resident activations and cache with a CPU execution
//! device. The ordinary CPU model and the streamed graph use separate sources.
use super::*;
use beholdd_memory::{FullyResidentSource, StreamingSource};
use std::{cell::Cell, sync::Arc};

mod cache;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod visual;

// A host layer fallback would request the norms again, even if it happened
// to produce identical scores. Keep the packed access checks in Source too.
struct CheckedSource<'a> {
    inner: Source<'a>,
    norms: AtomicUsize,
}

impl<'a> CheckedSource<'a> {
    fn new(gguf: &'a Gguf) -> Self {
        Self {
            inner: Source::new(gguf),
            norms: 0.into(),
        }
    }

    fn packed(&self) -> u64 {
        self.inner.packed_reads.load(Ordering::Relaxed) as u64
    }
}

impl WeightSource for CheckedSource<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.inner.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        if self.inner.tensor(range).kind().0 == 0 {
            let index = [
                "blk.0.attn_norm.weight",
                "blk.0.attn_q_norm.weight",
                "blk.0.attn_k_norm.weight",
                "blk.0.ffn_norm.weight",
                "output_norm.weight",
            ]
            .iter()
            .position(|name| self.inner.gguf.get(name).unwrap().locator() == range.locator())
            .expect("unexpected F32 read");
            assert_eq!(access, WeightAccess::Cyclic);
            assert_eq!(range.nbytes(), 256 * 4);
            assert_eq!(self.packed(), 0, "read norm after starting the graph");
            let bit = 1 << index;
            assert_eq!(self.norms.fetch_or(bit, Ordering::Relaxed) & bit, 0);
        }
        self.inner.load_range(range, access)
    }

    fn prefetch_phase(&self, requests: &[WeightRequest]) -> Result<()> {
        self.inner.prefetch_phase(requests)
    }

    fn cancel_prefetch(&self) -> Result<()> {
        self.inner.cancel_prefetch()
    }
}

#[test]
fn owned_graph_retains_its_binding_across_requests_then_releases_it() -> Result<()> {
    fn assert_send_static<T: Send + 'static>(_: &T) {}

    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let plan = Arc::new(
        text.into_resident(&model, &gguf, 2)?
            .with_weight_cache(u64::MAX, u64::MAX)?,
    );
    let limits = plan.memory();
    let budget = plan.working_bytes(&model, 1, 2)?;
    let device = Arc::new(CpuExecutionDevice::new());
    let source = Arc::new(FullyResidentSource::load(&gguf)?);
    let weak_plan = Arc::downgrade(&plan);
    let weak_device = Arc::downgrade(&device);
    let weak_source = Arc::downgrade(&source);
    let mut graph = plan.prepare_owned(device, source, limits, &mut || Ok(()))?;
    assert_send_static(&graph);
    drop(gguf);
    let pinned = graph.stats();
    assert!(pinned.body.uploaded_bytes > 0 && pinned.head.uploaded_bytes > 0);
    let interrupted = graph.generate_with_scores(
        &model,
        &[0],
        2,
        &[],
        budget,
        || Ok(()),
        |_| anyhow::bail!("disconnected"),
        |_| Ok(()),
    );
    assert_eq!(interrupted.unwrap_err().to_string(), "disconnected");
    assert_eq!(graph.stats().kv_positions, 0);
    let output = graph.generate_with_scores(
        &model,
        &[1],
        2,
        &[],
        budget,
        || Ok(()),
        |_| Ok(()),
        |_| Ok(()),
    )?;
    assert_eq!(output.generated, [0, 1]);
    let stats = graph.stats();
    assert_eq!(stats.kv_positions, 0);
    assert_eq!(stats.score_rows, 3);
    assert_eq!(stats.head.uploaded_bytes, pinned.head.uploaded_bytes);
    assert_eq!(
        stats.body.uploaded_bytes,
        pinned.body.uploaded_bytes + 3 * 144
    );
    assert!(weak_plan.upgrade().is_some());
    assert!(weak_device.upgrade().is_some());
    assert!(weak_source.upgrade().is_some());
    drop(graph);
    assert!(weak_plan.upgrade().is_none());
    assert!(weak_device.upgrade().is_none());
    assert!(weak_source.upgrade().is_none());
    Ok(())
}

#[test]
fn interrupted_owned_preparation_releases_the_binding() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let plan = Arc::new(text.into_resident(&model, &gguf, 2)?);
    let limits = plan.memory();
    let device = Arc::new(CpuExecutionDevice::new());
    let source = Arc::new(FullyResidentSource::load(&gguf)?);
    let weak_plan = Arc::downgrade(&plan);
    let weak_device = Arc::downgrade(&device);
    let weak_source = Arc::downgrade(&source);
    let mut polls = 0;
    let failed = plan.prepare_owned(device, source, limits, &mut || {
        polls += 1;
        ensure!(polls < 4, "cancel during preparation");
        Ok(())
    });
    assert_eq!(polls, 4);
    assert!(failed.is_err());
    assert!(weak_plan.upgrade().is_none());
    assert!(weak_device.upgrade().is_none());
    assert!(weak_source.upgrade().is_none());
    Ok(())
}

#[test]
fn uneven_prompts_and_cached_decode_match_every_cpu_bit_across_reuse() -> Result<()> {
    let gguf = checkpoint()?;
    let device = CpuExecutionDevice::new();
    for width in [1, 2, 4] {
        let (model, text) = fixture(&gguf)?;
        let plan = text
            .with_prefill_size(width)?
            .into_resident(&model, &gguf, 9)?;
        assert_eq!(plan.capacity(), 9);
        assert_eq!(plan.kv_bytes(), 2 * 9 * 256 * 4);
        // Five norms, a checker and two score elements. Each row needs
        // hidden, norm, Q/K scratch, query, attention and rotary storage.
        // The two FFN operands fit inside the shared attention scratch.
        // Host staging holds one rotary table, regardless of chunk width.
        assert_eq!(
            plan.memory(),
            TextMemory {
                packed_bytes: 256 * 210,
                source_tile_bytes: 256 * 210,
                tensor_bytes: plan.kv_bytes() + 5 * 1024 + 276 + 8 + 7 * 1024 * width as u64,
                host_row_bytes: 262_144 + 1024,
            }
        );
        let source = CheckedSource::new(&gguf);
        let mut prepared = plan.prepare(&device, &source, plan.memory(), &mut || Ok(()))?;
        assert_eq!(source.packed(), 0);
        assert_eq!(source.norms.load(Ordering::Relaxed), 0b1_1111);
        let mut positions = 0;
        let mut chunks = 0;
        let mut samples = 0;
        for (prompt, stops, stop_step) in [
            (&[0, 1, 1, 0, 0, 1, 0][..], &[][..], None), // 4 + 2 + 1, reaches capacity
            (&[1], &[0], Some(0)),                       // first score selects a stop
            (&[0, 1], &[1], Some(1)),                    // stop at cached step two
            (&[0, 0, 1, 0, 1], &[], None),               // change the prefix and tail
            (&[0, 1, 1, 0, 0, 1, 0], &[], None),         // replay after shorter requests
        ] {
            let reference =
                model.greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), prompt, 3, false)?;
            let stop = reference.generated.iter().position(|id| stops.contains(id));
            assert_eq!(stop, stop_step);
            let output_len = stop.unwrap_or(3);
            let score_count = output_len + usize::from(stop.is_some());
            let observed = Cell::new(0);
            let mut emitted = Vec::new();
            let result = prepared.generate_with_scores(
                &model,
                prompt,
                3,
                stops,
                plan.working_bytes(&model, prompt.len(), 3)?,
                || Ok(()),
                |id| {
                    assert_eq!(observed.get(), emitted.len() + 1);
                    assert!(!stops.contains(&id));
                    emitted.push(id);
                    Ok(())
                },
                |row| {
                    let step = observed.get();
                    let expected = reference.logits_for_step(step).unwrap();
                    assert!(row.iter().all(|x| x.is_finite()));
                    assert!(
                        row.iter()
                            .map(|v| v.to_bits())
                            .eq(expected.iter().map(|v| v.to_bits())),
                        "width {width}, prompt {prompt:?}, step {step}"
                    );
                    observed.set(step + 1);
                    Ok(())
                },
            )?;
            assert_eq!(observed.get(), score_count);
            assert_eq!(emitted, reference.generated[..output_len]);
            assert_eq!(result.generated, emitted);
            assert_eq!(result.stop_token, stop.map(|i| reference.generated[i]));
            assert_eq!(
                result.finish_reason,
                if stop.is_some() {
                    GenerationFinishReason::StopToken
                } else {
                    GenerationFinishReason::MaxNewTokens
                }
            );

            // Every full chunk and set bit of the tail uses one set of
            // seven projections. The sampled final token is never evaluated.
            let prefill = prompt.len() / width + (prompt.len() % width).count_ones() as usize;
            positions += (prompt.len() + score_count - 1) as u64;
            chunks += (prefill + score_count - 1) as u64;
            samples += score_count as u64;
            let stats = prepared.stats();
            assert_eq!(stats.kv_positions, 0);
            assert_eq!(stats.completed_chunks, chunks);
            assert_eq!(stats.evaluated_positions, positions);
            assert_eq!(stats.score_rows, samples);
            // Embeddings, eight attention checks, five FFN checks and
            // one final normalization per vocabulary row.
            assert_eq!(stats.finite_checks, 14 * chunks + samples);
            let reads = positions + 7 * chunks;
            let bytes = positions * 144 + chunks * (BODY_BYTES - 144);
            assert_eq!(source.packed(), reads + samples);
            assert_eq!(
                stats.body,
                StreamStats {
                    read_attempts: reads,
                    returned_read_bytes: bytes,
                    peak_read_bytes: 256 * 210,
                    uploaded_bytes: bytes,
                    submission_attempts: positions * 8,
                    completed_tiles: reads,
                }
            );
            assert_eq!(
                stats.head,
                StreamStats {
                    read_attempts: samples,
                    returned_read_bytes: samples * 420,
                    peak_read_bytes: 420,
                    uploaded_bytes: samples * 420,
                    submission_attempts: samples,
                    completed_tiles: samples,
                }
            );
        }
    }
    Ok(())
}

#[test]
fn grouped_head_norms_preserve_every_score_and_only_skip_redundant_submissions() -> Result<()> {
    let device = CpuExecutionDevice::new();
    let prompt = &[0, 1, 1, 0, 0, 1, 0];
    // Two Q groups and one K group, Q only, then two short projections
    // which must not be joined even though they sum to four heads.
    for (heads, kv_heads, groups) in [(8, 4, 3), (4, 2, 1), (2, 2, 0)] {
        let gguf = checkpoint_with_geometry(16, heads, kv_heads)?;
        let source = ResidentSource::new(&gguf);
        let reference =
            QwenModel::load(&gguf)?.greedy_decode(&Cpu::new(), &source, prompt, 3, false)?;
        for (width, batch_rows) in [(1, false), (2, true), (4, true)] {
            let run = |batch_heads| -> Result<_> {
                let (model, text) = fixture(&gguf)?;
                let mut plan = text
                    .with_prefill_size(width)?
                    .into_resident(&model, &gguf, 9)?;
                assert!(!plan.head_batching());
                if batch_heads {
                    plan = plan.with_head_batching();
                }
                if batch_rows {
                    plan = plan.with_row_batching();
                }
                assert_eq!(plan.head_batching(), batch_heads);
                assert_eq!(plan.row_batching(), batch_rows);
                let mut prepared = plan.prepare(&device, &source, plan.memory(), &mut || Ok(()))?;
                let mut polls = 0u64;
                let mut logits = Vec::new();
                let result = prepared.generate_with_scores(
                    &model,
                    prompt,
                    3,
                    &[],
                    plan.working_bytes(&model, prompt.len(), 3)?,
                    || {
                        polls += 1;
                        Ok(())
                    },
                    |_| Ok(()),
                    |scores| {
                        logits.extend(scores.iter().map(|x| x.to_bits()));
                        Ok(())
                    },
                )?;
                assert_eq!(result.generated, reference.generated);
                assert!(logits
                    .into_iter()
                    .eq(reference.step_logits.iter().map(|x| x.to_bits())));
                assert_eq!(prepared.stats().kv_positions, 0);
                Ok((prepared.stats(), polls))
            };
            let (serial, before) = run(false)?;
            let (grouped, after) = run(true)?;
            assert_eq!(serial, grouped);
            // Three fewer submissions per quartet, each polled before
            // lowering, before dispatch and after completion. RoPE is serial.
            assert_eq!(before - after, 3 * 3 * groups * grouped.evaluated_positions);
        }
    }
    Ok(())
}

#[test]
fn one_tile_read_ahead_replays_a_pinned_prefix_after_cancellation() -> Result<()> {
    let gguf = Arc::new(checkpoint()?);
    let (model, mut text) = fixture(&gguf)?;
    // Split only Q into four tiles. The first two stay on device, so each
    // chunk can hint twice: at the prefix boundary and inside the suffix.
    const TILE_BYTES: u64 = 64 * 144;
    text.layers[0].q.plan = PackedRowPlan::new_qwen3vl(
        gguf.get("blk.0.attn_q.weight").unwrap(),
        ReadLimits {
            encoded_bytes: TILE_BYTES as usize,
            decoded_bytes: 64 * 256 * 4,
            tile_rows: 64,
        },
    )?;
    text.cost.tiles += 3;
    let plan = text
        .with_prefill_size(4)?
        .into_resident(&model, &gguf, 9)?
        .with_weight_cache(2 * TILE_BYTES, 0)?
        .with_row_batching();
    assert_eq!(plan.weight_cache().body_tiles, 2);
    let device = CpuExecutionDevice::new();
    let prompt = &[0, 1, 1, 0, 0, 1, 0];
    let budget = plan.working_bytes(&model, prompt.len(), 3)?;
    let expected = model.greedy_decode(
        &Cpu::new(),
        &ResidentSource::new(gguf.as_ref()),
        prompt,
        3,
        false,
    )?;
    for read_ahead in [false, true] {
        let capacity = plan.memory().source_tile_bytes;
        let source = StreamingSource::with_tile_buffers(gguf.clone(), capacity, read_ahead)?;
        assert_eq!(source.tile_read_ahead(), read_ahead);
        assert_eq!(
            source.tile_buffer_bytes(),
            capacity * (1 + u64::from(read_ahead))
        );
        let mut graph = plan.prepare(&device, &source, plan.memory(), &mut || Ok(()))?;
        let ready = source.stats()?;
        assert_eq!(source.tile_buffers_in_use(), 0);
        assert_eq!(ready.prefetch_submitted(), 0);
        assert_eq!(ready.requests(), 5 + 2);
        let pinned = graph.stats().body.uploaded_bytes;
        // With prefetch off, interrupt just after reading the fourth embedding,
        // while that handle still owns the only slot. With prefetch on, stop
        // after the first hint, which may leave a detached read in flight.
        let cancelled = graph.generate_with_scores(
            &model,
            prompt,
            3,
            &[],
            budget,
            || {
                let io = source.stats()?;
                if read_ahead {
                    ensure!(io.prefetch_submitted() == 0, "cancel after hint");
                } else {
                    ensure!(io.requests() < ready.requests() + 4, "cancel before upload");
                }
                Ok(())
            },
            |_| panic!("emitted after cancellation"),
            |_| panic!("scored after cancellation"),
        );
        let reason = if read_ahead {
            "cancel after hint"
        } else {
            "cancel before upload"
        };
        assert!(format!("{:#}", cancelled.unwrap_err()).contains(reason));
        assert_eq!(
            graph.stats().body.uploaded_bytes - pinned,
            if read_ahead { 4 * 144 } else { 3 * 144 }
        );
        assert_eq!(graph.stats().kv_positions, 0);
        let interrupted = source.stats()?;
        assert_eq!(interrupted.prefetch_outstanding(), 0);
        assert!(source.tile_buffers_in_use() <= interrupted.prefetch_detached());
        let mut logits = Vec::new();
        let result = graph.generate_with_scores(
            &model,
            prompt,
            3,
            &[],
            budget,
            || Ok(()),
            |_| Ok(()),
            |row| {
                logits.extend(row.iter().map(|v| v.to_bits()));
                Ok(())
            },
        )?;
        assert_eq!(result.generated, expected.generated);
        assert!(logits
            .into_iter()
            .eq(expected.step_logits.iter().map(|v| v.to_bits())));
        assert_eq!(graph.stats().kv_positions, 0);
        assert_eq!(graph.stats().completed_chunks, 5); // 4 + 2 + 1, then two decode steps
        let replayed = source.stats()?;
        assert!(source.tile_buffers_in_use() <= replayed.prefetch_detached());
        drop(graph);

        // A cancelled hint may still be in the kernel. Drain before comparing
        // physical I/O; foreground takeover of a queued hint is equally valid.
        let io = source.finish()?;
        if read_ahead {
            assert_eq!(io.prefetch_submitted(), 1 + 2 * 5);
            assert_eq!(io.prefetch_admitted(), io.prefetch_submitted());
            assert_eq!(io.prefetch_cancelled(), 1);
            assert_eq!(io.prefetch_outstanding_peak(), 1);
            assert!(io.prefetch_reserved_bytes_peak() <= TILE_BYTES);
        } else {
            assert_eq!(io.prefetch_submitted(), 0);
            assert_eq!(io.prefetch_physical_reads(), 0);
            assert_eq!(io.prefetch_reserved_bytes_peak(), 0);
            assert_eq!(io.prefetch_wasted(), 0);
        }
        assert_eq!(io.cached_bytes(), 0);
        assert_eq!(io.physical_read_failures(), 0);
        assert_eq!(io.prefetch_reserved_bytes(), 0);
        // Five norms, two pins, nine embeddings (plus the four from the
        // interrupted prefill), eight streamed tiles per chunk and three heads.
        let embeddings = 9 + 4;
        assert_eq!(io.requests(), 5 + 2 + embeddings + 8 * 5 + 3);
        assert_eq!(
            io.foreground_demanded_bytes(),
            5 * 1024
                + 2 * TILE_BYTES
                + embeddings * 144
                + 5 * (BODY_BYTES - 144 - 2 * TILE_BYTES)
                + 3 * 420
        );
        assert_eq!(io.physical_reads(), io.requests() + io.prefetch_wasted());
        assert_eq!(
            io.read_bytes(),
            io.foreground_demanded_bytes() + io.prefetch_wasted_bytes()
        );
    }
    Ok(())
}

#[test]
fn invalid_plans_and_requests_do_no_weight_io() -> Result<()> {
    let gguf = checkpoint()?;
    let other = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let foreign = QwenModel::load(&other)?;
    let source = CheckedSource::new(&gguf);
    let device = CpuExecutionDevice::new();
    for (m, file, capacity) in [
        (&model, &gguf, 0),
        (&model, &gguf, 17),
        (&model, &gguf, usize::MAX),
        (&model, &other, 8),
        (&foreign, &gguf, 8),
        (&foreign, &other, 8),
    ] {
        assert!(fixture(&gguf)?.1.into_resident(m, file, capacity).is_err());
    }
    let plan = text.with_prefill_size(4)?.into_resident(&model, &gguf, 8)?;
    let need = plan.memory();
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
            host_row_bytes: need.host_row_bytes - 1,
            ..need
        },
        TextMemory {
            source_tile_bytes: need.source_tile_bytes - 1,
            ..need
        },
    ] {
        assert!(plan
            .prepare(&device, &source, limits, &mut || Ok(()))
            .is_err());
    }
    let wrong = CheckedSource::new(&other);
    assert!(plan.prepare(&device, &wrong, need, &mut || Ok(())).is_err());
    assert_eq!(wrong.norms.load(Ordering::Relaxed), 0);
    assert_eq!(wrong.packed(), 0);
    assert!(plan
        .prepare(&device, &source, need, &mut || anyhow::bail!("cancel"))
        .is_err());
    assert_eq!(source.norms.load(Ordering::Relaxed), 0);
    assert_eq!(source.packed(), 0);
    let partial = CheckedSource::new(&gguf);
    let interrupted = plan.prepare(&device, &partial, need, &mut || {
        ensure!(
            partial.norms.load(Ordering::Relaxed) == 0,
            "cancel norm upload"
        );
        Ok(())
    });
    assert!(interrupted.is_err());
    assert_eq!(partial.norms.load(Ordering::Relaxed).count_ones(), 1);
    assert_eq!(partial.packed(), 0);
    assert!(plan.working_bytes(&foreign, 1, 1).is_err());
    for (prompt, steps) in [(0, 1), (9, 1), (8, 2), (1, usize::MAX), (usize::MAX, 1)] {
        assert!(plan.working_bytes(&model, prompt, steps).is_err());
    }
    plan.working_bytes(&model, 8, 1)?;
    let mut prepared = plan.prepare(&device, &source, need, &mut || Ok(()))?;
    let budget = plan.working_bytes(&model, 1, 2)?;
    assert_eq!(
        budget,
        need.source_tile_bytes + need.host_row_bytes + 8 * 256 + 2 * 4 + Cpu::MATVEC_SCRATCH_BYTES
    );
    let empty = prepared.generate_with_scores(
        &model,
        &[1],
        0,
        &[],
        plan.working_bytes(&model, 1, 0)?,
        || Ok(()),
        |_| panic!("zero-step token"),
        |_| panic!("zero-step scores"),
    )?;
    assert!(empty.generated.is_empty() && empty.stop_token.is_none());
    assert_eq!(empty.finish_reason, GenerationFinishReason::MaxNewTokens);
    for (m, prompt, stops, limit) in [
        (&foreign, &[0][..], &[][..], budget),
        (&model, &[0], &[], budget - 1),
        (&model, &[], &[], u64::MAX),
        (&model, &[0, 0, 1, 1, 2], &[], u64::MAX), // invalid only beyond first chunk
        (&model, &[0], &[2], u64::MAX),
        (&model, &[0; 8], &[1], u64::MAX), // cannot rely on an early stop to fit
    ] {
        assert!(prepared
            .generate_with_scores(
                m,
                prompt,
                2,
                stops,
                limit,
                || Ok(()),
                |_| panic!("token from refused request"),
                |_| panic!("scores from refused request")
            )
            .is_err());
        assert_eq!(prepared.stats(), ResidentStats::default());
    }
    assert_eq!(source.packed(), 0);
    Ok(())
}

#[test]
fn failed_decode_cancelled_prefill_and_sink_errors_discard_all_kv() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let plan = text.with_prefill_size(2)?.into_resident(&model, &gguf, 8)?;
    let device = CpuExecutionDevice::new();
    let source = CheckedSource::new(&gguf);
    let mut prepared = plan.prepare(&device, &source, plan.memory(), &mut || Ok(()))?;
    let budget = plan.working_bytes(&model, 2, 2)?;
    let mut prefix = Vec::new();
    let mut scores = 0;
    let failure = prepared
        .generate_with_scores(
            &model,
            &[0, 1],
            2,
            &[],
            budget,
            || Ok(()),
            |id| {
                prefix.push(id);
                // Fail the next down tile after attention has written a KV
                // suffix. No retry, host execution, or second sample is allowed.
                source.inner.fail_down.store(true, Ordering::Relaxed);
                Ok(())
            },
            |_| {
                scores += 1;
                Ok(())
            },
        )
        .unwrap_err();
    assert!(format!("{failure:#}").contains("injected down projection failure"));
    assert_eq!(prefix, [0]);
    assert_eq!(scores, 1);
    let failed = prepared.stats();
    assert_eq!(failed.kv_positions, 0);
    assert_eq!(failed.completed_chunks, 1);
    assert_eq!(failed.evaluated_positions, 2);
    assert_eq!(failed.score_rows, 1);
    assert_eq!(failed.finite_checks, 14 + 1 + 13);
    assert_eq!(failed.body.read_attempts, 9 + 8);
    assert_eq!(failed.body.completed_tiles, 9 + 7);
    assert_eq!(failed.head.completed_tiles, 1);
    assert_eq!(source.packed(), 9 + 8 + 1);

    let before = source.packed();
    let cancelled = prepared
        .generate_with_scores(
            &model,
            &[1, 0, 1],
            2,
            &[],
            plan.working_bytes(&model, 3, 2)?,
            || {
                // Two embeddings plus seven projections complete the first
                // chunk. Abort in the tail, after another embedding is requested.
                ensure!(source.packed() < before + 10, "cancel prompt tail");
                Ok(())
            },
            |_| panic!("token after cancellation"),
            |_| panic!("scores after cancellation"),
        )
        .unwrap_err();
    assert!(format!("{cancelled:#}").contains("cancel prompt tail"));
    assert_eq!(prepared.stats().kv_positions, 0);
    assert_eq!(prepared.stats().completed_chunks, 2);
    assert_eq!(prepared.stats().head, failed.head);

    for abort in ["score sink", "control after score", "token sink"] {
        let observed = Cell::new(false);
        let mut emitted = false;
        let err = prepared
            .generate_with_scores(
                &model,
                &[1, 1],
                2,
                &[],
                budget,
                || {
                    ensure!(abort != "control after score" || !observed.get(), "{abort}");
                    Ok(())
                },
                |_| {
                    assert!(observed.get());
                    emitted = true;
                    anyhow::bail!("token sink")
                },
                |_| {
                    assert!(!observed.replace(true));
                    ensure!(abort != "score sink", "{abort}");
                    Ok(())
                },
            )
            .unwrap_err();
        assert!(format!("{err:#}").contains(abort));
        assert!(observed.get());
        assert_eq!(emitted, abort == "token sink");
        assert_eq!(prepared.stats().kv_positions, 0);
    }

    let prompt = [0, 0, 1];
    let reference =
        model.greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), &prompt, 3, false)?;
    let mut bits = Vec::new();
    let retry = prepared.generate_with_scores(
        &model,
        &prompt,
        3,
        &[],
        plan.working_bytes(&model, prompt.len(), 3)?,
        || Ok(()),
        |_| Ok(()),
        |row| {
            bits.extend(row.iter().map(|x| x.to_bits()));
            Ok(())
        },
    )?;
    assert_eq!(retry.generated, reference.generated);
    assert!(bits
        .into_iter()
        .eq(reference.step_logits.iter().map(|x| x.to_bits())));
    assert_eq!(prepared.stats().kv_positions, 0);
    assert_eq!(source.inner.cleanups.load(Ordering::Relaxed), 6);
    Ok(())
}

// The native planner only needs header geometry and the immutable HAG
// profile. None of these checks opens a queue or submits GPU work.
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod hag {
    use super::*;
    use beholdd_backend::hag::native_execution::{
        NativeExecutionProfile, NativeExecutionStats, NativeRecordingFootprint,
    };

    const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlProbe;

    fn cached_row(previous: NativeExecutionStats, end: u64) -> NativeExecutionStats {
        // Seven packed matrices (306,176 B), an embedding (144 B) and a
        // head (420 B). Fifteen status packets and two scores come back.
        // Attention's workspace grows with the visible prefix, even when
        // the 1,028-byte weighted RMS still dominates peak auxiliary use.
        NativeExecutionStats {
            uploaded_weight_bytes: previous.uploaded_weight_bytes + 306_740,
            host_write_bytes: previous.host_write_bytes + 331_112 + 12 * end,
            host_read_bytes: previous.host_read_bytes + 3_848,
            logical_submissions: previous.logical_submissions + 33,
            dispatch_attempts: previous.dispatch_attempts + 42,
            dispatch_count: previous.dispatch_count + 42,
            auxiliary_peak_bytes: 1_028u64.max(12 * end + 8),
            ..previous
        }
    }

    #[test]
    fn native_receipts_match_uneven_prefill_and_each_cached_row() -> Result<()> {
        let gguf = checkpoint()?;
        // Seven positions split as seven scalar chunks, 2+2+2+1 or 4+2+1.
        // Each chunk uploads one set of projections and performs 14 checks.
        // Per position there are 15 logical and 24 physical operations,
        // plus 15/14 per chunk and 3/4 per sampled row.
        for (width, live, initial, packed, submissions, dispatches, writes, reads) in [
            (1, 45_340, 50_732, 2_144_660, 213, 270, 2_352_436, 25_352),
            (2, 52_508, 57_900, 1_226_132, 168, 228, 1_430_192, 14_600),
            (4, 66_844, 72_236, 919_956, 153, 214, 1_134_736, 11_016),
        ] {
            let (model, text) = fixture(&gguf)?;
            let plan = text
                .with_prefill_size(width)?
                .into_resident(&model, &gguf, 16)?;
            let (config, recording) = plan.hag_requirements()?;
            assert_eq!(config.weight_capacity_bytes, 53_760);
            assert_eq!(u64::from(config.tensor_capacity_bytes), live);
            assert_eq!(config.auxiliary_capacity_bytes, 1_028);
            let largest_batch = 3 * width as u64;
            assert_eq!(
                recording,
                NativeRecordingFootprint {
                    batches: 1,
                    dispatches: largest_batch,
                    weight_allocations: 1,
                    tensor_allocations: 4,
                    auxiliary_allocations: 2,
                    retained_allocation_references: 6,
                    max_batch_commands: 1,
                    max_batch_dispatches: largest_batch,
                    ..Default::default()
                }
            );
            assert!(recording.host_bytes()? > 0);
            let charge = config.allocation_bytes_for_profile(PROFILE)?;
            let ready = NativeExecutionStats {
                allocation_bytes: charge,
                tensor_live_bytes: live,
                tensor_peak_bytes: live,
                host_write_bytes: initial,
                ..Default::default()
            };
            let forecast = plan.hag_forecast(charge, 7)?;
            assert_eq!(forecast(0)?, ready);
            let prompt = NativeExecutionStats {
                weight_peak_bytes: 53_760,
                auxiliary_peak_bytes: 1_028,
                uploaded_weight_bytes: packed,
                logical_submissions: submissions,
                dispatch_attempts: dispatches,
                dispatch_count: dispatches,
                host_write_bytes: writes,
                host_read_bytes: reads,
                ..ready
            };
            assert_eq!(forecast(1)?, prompt);
            let mut expected = prompt;
            for end in 8..=16 {
                expected = cached_row(expected, end);
                assert_eq!(forecast(end as usize - 6)?, expected);
            }
            assert!(forecast(11).is_err());
            assert!(forecast(usize::MAX).is_err());
            // A rejected prefix cannot advance or invalidate the calculator.
            assert_eq!(forecast(1)?, prompt);
            assert_eq!(forecast(0)?, ready);
        }
        Ok(())
    }

    #[test]
    fn short_capacity_trims_prefill_and_rejects_unreachable_snapshots() -> Result<()> {
        let gguf = checkpoint()?;
        let (model, text) = fixture(&gguf)?;
        let plan = text.with_prefill_size(4)?.into_resident(&model, &gguf, 3)?;
        let b2 = fixture(&gguf)?
            .1
            .with_prefill_size(2)?
            .into_resident(&model, &gguf, 3)?;
        let (config, recording) = plan.hag_requirements()?;
        assert_eq!(plan.memory(), b2.memory());
        assert_eq!(recording.max_batch_dispatches, 6);
        assert_eq!((config, recording), b2.hag_requirements()?);
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let at_capacity = plan.hag_expected(charge, 3, 1)?;
        assert_eq!(at_capacity, b2.hag_expected(charge, 3, 1)?);
        assert_eq!(
            at_capacity.uploaded_weight_bytes,
            2 * 306_176 + 3 * 144 + 420
        );
        for (prompt, samples) in [
            (0, 0),
            (0, 1),
            (4, 0),
            (4, 1),
            (3, 2),
            (1, 4),
            (usize::MAX, 2),
            (2, usize::MAX),
        ] {
            assert!(plan.hag_expected(charge, prompt, samples).is_err());
        }
        assert!(plan.hag_expected(charge - 1, 1, 0).is_err());
        assert!(plan.hag_expected(charge + 1, 1, 1).is_err());
        Ok(())
    }

    #[test]
    fn attention_peak_tracks_the_visible_prefix_and_not_the_reserved_cache() -> Result<()> {
        let gguf = checkpoint_with_context(128)?;
        let (model, text) = fixture(&gguf)?;
        let plan = text
            .with_prefill_size(4)?
            .into_resident(&model, &gguf, 128)?;
        let (config, _) = plan.hag_requirements()?;
        assert_eq!(config.auxiliary_capacity_bytes, 1_544);
        // CPU attention snapshots both cached tensors, query and output
        // and allocates one score per position, alongside the host row.
        assert_eq!(plan.memory().host_row_bytes, 271_872);
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let prefill = plan.hag_expected(charge, 84, 1)?;
        assert_eq!(prefill.auxiliary_peak_bytes, 1_028);
        let tie = plan.hag_expected(charge, 84, 2)?;
        assert_eq!(tie, cached_row(prefill, 85));
        assert_eq!(tie.auxiliary_peak_bytes, 1_028);
        let over = plan.hag_expected(charge, 84, 3)?;
        assert_eq!(over, cached_row(tie, 86));
        assert_eq!(over.auxiliary_peak_bytes, 1_040);
        assert_eq!(
            plan.hag_expected(charge, 128, 1)?.auxiliary_peak_bytes,
            1_544
        );
        Ok(())
    }
}
