//! End-to-end device-resident activations and cache with a CPU execution
//! device. The ordinary CPU model and the streamed graph use separate sources.
use super::*;
use std::cell::Cell;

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
        assert_eq!(
            plan.memory(),
            TextMemory {
                packed_bytes: 256 * 210,
                source_tile_bytes: 256 * 210,
                tensor_bytes: plan.kv_bytes() + 5 * 1024 + 276 + 8 + 7 * 1024 * width as u64,
                host_row_bytes: 262_144 + 1024 * width as u64,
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
