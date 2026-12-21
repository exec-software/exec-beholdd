//! The synthetic checkpoint has one tile per projection. Read counts come
//! from the source, independently of the packed-execution counters.
use super::*;

const Q: u64 = 256 * 144;
const K: u64 = 256 * 176;
const PROJECTIONS: u64 = BODY_BYTES - 144;
const HEAD: u64 = 2 * 210;

#[test]
fn cache_selection_is_strict_independent_and_replaceable() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let mut plan = text.into_resident(&model, &gguf, 9)?;
    let baseline = plan.memory();
    let working = plan.working_bytes(&model, 3, 2)?;
    for (body_budget, head_budget, body, head, tiles, transient) in [
        (Q - 1, HEAD - 1, 0, 0, 0, 256 * 210),
        // IQ4_XS further down the graph is smaller than K. Do not skip K.
        (Q + K - 1, HEAD, Q, HEAD, 1, 256 * 210),
        (Q + K, 0, Q + K, 0, 2, 256 * 210),
        (u64::MAX, 0, PROJECTIONS, 0, 7, HEAD),
        (0, u64::MAX, 0, HEAD, 0, 256 * 210),
        (u64::MAX, u64::MAX, PROJECTIONS, HEAD, 7, 144),
        (0, 0, 0, 0, 0, 256 * 210),
    ] {
        plan = plan.with_weight_cache(body_budget, head_budget)?;
        let cache = plan.weight_cache();
        assert_eq!((cache.body_bytes, cache.head_bytes), (body, head));
        assert_eq!(
            (cache.body_tiles, cache.head_tiles),
            (tiles, u64::from(head != 0))
        );
        assert_eq!(cache.allocation_bytes, body + head);
        assert_eq!(cache.host_bytes != 0, body + head > 0);
        assert_eq!(
            plan.memory(),
            TextMemory {
                packed_bytes: body + head + transient,
                host_row_bytes: baseline.host_row_bytes + cache.host_bytes,
                ..baseline
            }
        );
        assert_eq!(
            plan.working_bytes(&model, 3, 2)?,
            working + cache.host_bytes
        );
    }
    assert_eq!(plan.weight_cache(), WeightCachePlan::default());
    Ok(())
}

#[test]
fn replay_skips_only_pinned_reads_across_prompts_and_chunk_widths() -> Result<()> {
    let gguf = checkpoint()?;
    let device = CpuExecutionDevice::new();
    for (width, pinned, body, head, grouped) in [
        (1, 0, 0, HEAD, false),
        (2, 2, Q + K, 0, false),
        (4, 7, PROJECTIONS, HEAD, false),
        (1, 0, 0, 0, true),
        (2, 2, Q + K, 0, true),
        (4, 7, PROJECTIONS, HEAD, true),
        (4, 0, 0, 0, true),
    ] {
        let (model, text) = fixture(&gguf)?;
        let plan = text
            .with_prefill_size(width)?
            .into_resident(&model, &gguf, 9)?
            .with_weight_cache(body, head)?;
        let plan = if grouped {
            plan.with_row_batching()
        } else {
            plan
        };
        let source = CheckedSource::new(&gguf);
        let mut prepared = plan.prepare(&device, &source, plan.memory(), &mut || Ok(()))?;
        let initial = prepared.stats();
        assert_eq!(initial.body.uploaded_bytes, body);
        assert_eq!(initial.head.uploaded_bytes, head);
        assert_eq!(
            initial.body.completed_tiles + initial.head.completed_tiles,
            0
        );
        assert_eq!(
            initial.body.submission_attempts + initial.head.submission_attempts,
            0
        );
        let pinned_head = u64::from(head != 0);
        assert_eq!(source.packed(), pinned + pinned_head);
        let mut chunks = 0;
        let mut positions = 0;
        let mut samples = 0;
        for prompt in [&[0, 1, 1, 0, 0, 1, 0][..], &[1, 0, 1], &[0]] {
            let expected =
                model.greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), prompt, 3, false)?;
            let mut logits = Vec::new();
            let generated = prepared.generate_with_scores(
                &model,
                prompt,
                3,
                &[],
                plan.working_bytes(&model, prompt.len(), 3)?,
                || Ok(()),
                |_| Ok(()),
                |row| {
                    logits.extend(row.iter().map(|value| value.to_bits()));
                    Ok(())
                },
            )?;
            assert_eq!(generated.generated, expected.generated);
            assert!(logits
                .into_iter()
                .eq(expected.step_logits.iter().map(|v| v.to_bits())));
            chunks +=
                (prompt.len() / width + (prompt.len() % width).count_ones() as usize + 2) as u64;
            positions += (prompt.len() + 2) as u64;
            samples += 3;
            let stats = prepared.stats();
            assert_eq!(stats.kv_positions, 0);
            assert_eq!(stats.completed_chunks, chunks);
            assert_eq!(stats.evaluated_positions, positions);
            assert_eq!(stats.body.completed_tiles, positions + 7 * chunks);
            assert_eq!(stats.head.completed_tiles, samples);
            let saved = if grouped { 5 * (positions - chunks) } else { 0 };
            assert_eq!(stats.body.submission_attempts, 8 * positions - saved);
            assert_eq!(stats.head.submission_attempts, samples);
            let reads = pinned + positions + (7 - pinned) * chunks;
            let head_reads = pinned_head + (1 - pinned_head) * samples;
            assert_eq!(source.packed(), reads + head_reads);
            assert_eq!(
                (stats.body.read_attempts, stats.head.read_attempts),
                (reads, head_reads)
            );
            let bytes = body + 144 * positions + (PROJECTIONS - body) * chunks;
            assert_eq!(stats.body.uploaded_bytes, bytes);
            assert_eq!(stats.body.returned_read_bytes, bytes);
            assert_eq!(stats.head.uploaded_bytes, HEAD * head_reads);
            assert_eq!(stats.head.returned_read_bytes, HEAD * head_reads);
        }
    }
    Ok(())
}

#[test]
fn refusal_and_interruption_never_publish_a_partial_cache() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let plan = text
        .into_resident(&model, &gguf, 9)?
        .with_weight_cache(PROJECTIONS, HEAD)?;
    let need = plan.memory();
    let device = CpuExecutionDevice::new();
    let source = CheckedSource::new(&gguf);
    for small in [
        TextMemory {
            packed_bytes: need.packed_bytes - 1,
            ..need
        },
        TextMemory {
            host_row_bytes: need.host_row_bytes - 1,
            ..need
        },
    ] {
        assert!(plan
            .prepare(&device, &source, small, &mut || Ok(()))
            .is_err());
    }
    assert_eq!(source.norms.load(Ordering::Relaxed), 0);
    assert_eq!(source.packed(), 0);
    assert!(plan
        .prepare(&device, &source, need, &mut || {
            ensure!(source.packed() < 3, "cancel partial preparation");
            Ok(())
        })
        .is_err());
    assert_eq!(source.packed(), 3);
    assert_eq!(source.inner.cleanups.load(Ordering::Relaxed), 1);
    let failed = CheckedSource::new(&gguf);
    failed.inner.fail_down.store(true, Ordering::Relaxed);
    assert!(plan
        .prepare(&device, &failed, need, &mut || Ok(()))
        .is_err());
    assert_eq!(failed.packed(), 7);
    assert_eq!(failed.inner.cleanups.load(Ordering::Relaxed), 1);
    let retry = CheckedSource::new(&gguf);
    let mut prepared = plan.prepare(&device, &retry, need, &mut || Ok(()))?;
    assert_eq!(retry.packed(), 8);
    let prompt = &[0, 1];
    let budget = plan.working_bytes(&model, prompt.len(), 2)?;
    let failure = prepared.generate_with_scores(
        &model,
        prompt,
        2,
        &[],
        budget,
        || Ok(()),
        |_| panic!("emitted after cancellation"),
        |_| anyhow::bail!("cancel after first score"),
    );
    assert!(failure.is_err());
    assert_eq!(prepared.stats().kv_positions, 0);
    assert_eq!(retry.packed(), 10);
    let result = prepared.generate_with_scores(
        &model,
        prompt,
        2,
        &[],
        budget,
        || Ok(()),
        |_| Ok(()),
        |_| Ok(()),
    )?;
    assert_eq!(
        result.generated,
        model
            .greedy_decode(&Cpu::new(), &ResidentSource::new(&gguf), prompt, 2, false)?
            .generated
    );
    assert_eq!(retry.packed(), 13);
    assert_eq!(prepared.stats().head.read_attempts, 1);
    Ok(())
}
