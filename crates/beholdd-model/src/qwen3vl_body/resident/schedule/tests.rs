//! Compare the cached and streamed forecasts on the same synthetic block.
//! Only packed uploads, their matching writes and weight storage may differ.
use super::*;
use crate::qwen3vl_body::tests::{checkpoint, checkpoint_with_geometry, fixture};

// One tile per synthetic matrix and two rows in the vocabulary projection.
const BODY: u64 = (144 + 176 + 210 + 144 + 136 + 176 + 210) * 256;
const HEAD: u64 = 2 * 210;
const EMBED: u64 = 144;

#[test]
fn closed_form_traffic_matches_prompt_tails_and_each_decode_boundary() {
    for width in [1, 2, 4] {
        for prompt in (1..=16).chain([127, 128, 129, 2045, 2046, 2047, 2048]) {
            let mut end = 0;
            let mut chunks = 0;
            let mut bytes = 0;
            while end < prompt {
                end += chunk_width(prompt - end, width);
                chunks += 1;
                bytes += (12 * end + 8) as u64;
            }
            for evaluated in prompt..=MAX_POSITIONS {
                assert_eq!(attention_traffic(prompt, evaluated, width), (chunks, bytes));
                chunks += 1;
                bytes += (12 * (evaluated + 1) + 8) as u64;
            }
        }
    }
}

fn graph(gguf: &Gguf, width: usize) -> Result<ResidentPlan> {
    let (model, text) = fixture(gguf)?;
    text.with_prefill_size(width)?
        .into_resident(&model, gguf, 16)
}

#[test]
fn preparation_charges_only_retained_tiles_and_keeps_a_streaming_slot() -> Result<()> {
    let gguf = checkpoint()?;
    let base = graph(&gguf, 4)?;
    let (original, stream) = base.hag_requirements()?;
    let initial = base.hag_expected(original.allocation_bytes_for_profile(PROFILE)?, 7, 0)?;
    for (body, head, tiles, transient) in [
        (0, HEAD, 1, 256 * 210),
        (256 * 144, 0, 1, 256 * 210),
        (256 * (144 + 176), HEAD, 3, 256 * 210),
        (BODY, 0, 7, HEAD),
        (BODY, HEAD, 8, EMBED),
    ] {
        let plan = graph(&gguf, 4)?.with_weight_cache(body, head)?;
        let (config, recording) = plan.hag_requirements()?;
        let pinned = body + head;
        assert_eq!(u64::from(config.weight_capacity_bytes), pinned + transient);
        assert_eq!(
            recording,
            NativeRecordingFootprint {
                weight_allocations: 1 + tiles,
                ..stream
            }
        );
        assert!(recording.host_bytes()? > stream.host_bytes()?);
        let charge = config.allocation_bytes_for_profile(PROFILE)?;
        let ready = NativeExecutionStats {
            allocation_bytes: charge,
            weight_live_bytes: pinned,
            weight_peak_bytes: pinned,
            uploaded_weight_bytes: pinned,
            host_write_bytes: initial.host_write_bytes + pinned,
            ..initial
        };
        assert_eq!(plan.hag_expected(charge, 7, 0)?, ready);
        assert_eq!(plan.hag_expected_image(charge, 7, 5, 0)?, ready);
        assert!(plan.hag_expected(charge - 1, 7, 0).is_err());
    }
    Ok(())
}

#[test]
fn cached_body_saves_per_chunk_and_cached_head_saves_per_score() -> Result<()> {
    let gguf = checkpoint()?;
    // Seven positions split as seven individual tokens, 2+2+2+1 or 4+2+1.
    for (width, prefill_chunks) in [(1, 7u64), (2, 4), (4, 3)] {
        let base = graph(&gguf, width)?;
        let plain_charge = base
            .hag_requirements()?
            .0
            .allocation_bytes_for_profile(PROFILE)?;
        for (body, head, transient) in [
            (0, HEAD, 256 * 210),
            (256 * 144, 0, 256 * 210),
            (256 * (144 + 176), HEAD, 256 * 210),
            (BODY, 0, HEAD),
            (BODY, HEAD, EMBED),
        ] {
            let plan = graph(&gguf, width)?.with_weight_cache(body, head)?;
            let charge = plan
                .hag_requirements()?
                .0
                .allocation_bytes_for_profile(PROFILE)?;
            let pinned = body + head;
            for samples in [1, 2, 5] {
                let extra = (samples - 1) as u64;
                let saved = body * (prefill_chunks - 1 + extra) + head * extra;
                for cells in [0, 5] {
                    let forecast = |p: &ResidentPlan, amount| {
                        if cells == 0 {
                            p.hag_expected(amount, 7, samples)
                        } else {
                            p.hag_expected_image(amount, 7, cells, samples)
                        }
                    };
                    let before = forecast(&base, plain_charge)?;
                    let after = forecast(&plan, charge)?;
                    assert_eq!(
                        after,
                        NativeExecutionStats {
                            allocation_bytes: charge,
                            weight_live_bytes: pinned,
                            weight_peak_bytes: pinned + transient,
                            uploaded_weight_bytes: before.uploaded_weight_bytes - saved,
                            host_write_bytes: before.host_write_bytes - saved,
                            ..before
                        }
                    );
                    if (body, head) == (BODY, HEAD) {
                        // The delimiters always require real embeddings.
                        assert_eq!(
                            after.uploaded_weight_bytes,
                            pinned + (7 - cells as u64 + extra) * EMBED
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn head_groups_save_two_fences_but_only_one_epsilon_per_omitted_submission() -> Result<()> {
    for (heads, kv_heads, groups) in [(8, 4, 3), (4, 2, 1), (2, 2, 0)] {
        let gguf = checkpoint_with_geometry(16, heads, kv_heads)?;
        for (width, batch_rows) in [(1, false), (2, true), (4, false), (4, true)] {
            let build = || -> Result<_> {
                let plan = graph(&gguf, width)?.with_weight_cache(256 * 144, HEAD)?;
                Ok(if batch_rows {
                    plan.with_row_batching()
                } else {
                    plan
                })
            };
            let plain = build()?;
            let grouped = build()?.with_head_batching();
            let (config, mut footprint) = plain.hag_requirements()?;
            if groups > 0 {
                footprint.max_batch_commands = 4;
            }
            assert_eq!(grouped.hag_requirements()?, (config, footprint));
            let charge = config.allocation_bytes_for_profile(PROFILE)?;
            for samples in [0, 1, 2, 5] {
                let positions = if samples == 0 { 0 } else { 7 + samples - 1 };
                let saved = positions as u64 * groups * 3;
                for image in [false, true] {
                    let forecast = |plan: &ResidentPlan| {
                        if image {
                            plan.hag_expected_image(charge, 7, 5, samples)
                        } else {
                            plan.hag_expected(charge, 7, samples)
                        }
                    };
                    let before = forecast(&plain)?;
                    let after = forecast(&grouped)?;
                    assert_eq!(
                        after,
                        NativeExecutionStats {
                            logical_submissions: before.logical_submissions - saved,
                            shared_fence_savings: before.shared_fence_savings + 2 * saved,
                            host_write_bytes: before.host_write_bytes - 4 * saved,
                            ..before
                        }
                    );
                    assert_eq!(
                        after.completed_fences(),
                        before.completed_fences() - 2 * saved
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sharing_overwrite_rows_preserves_dispatches_reads_and_scalar_decode() -> Result<()> {
    let gguf = checkpoint()?;
    // Five independent projections per block. Seven positions use B4+B2+B1,
    // B2+B2+B2+B1, or seven individual appends.
    for (width, savings) in [(1, 0), (2, 15), (4, 20)] {
        for (body, head) in [(0, 0), (256 * 144, HEAD), (BODY, HEAD)] {
            let plain = graph(&gguf, width)?.with_weight_cache(body, head)?;
            let (config, recording) = plain.hag_requirements()?;
            let charge = config.allocation_bytes_for_profile(PROFILE)?;
            let grouped = graph(&gguf, width)?
                .with_row_batching()
                .with_weight_cache(body, head)?;
            assert!(!plain.row_batching() && grouped.row_batching());
            assert_eq!(
                grouped.hag_requirements()?,
                (
                    config,
                    NativeRecordingFootprint {
                        max_batch_commands: width as u64,
                        ..recording
                    }
                )
            );
            for samples in [0, 1, 2, 5] {
                let saved = if samples == 0 { 0 } else { savings };
                for cells in [0, 5] {
                    let forecast = |plan: &ResidentPlan| {
                        if cells == 0 {
                            plan.hag_expected(charge, 7, samples)
                        } else {
                            plan.hag_expected_image(charge, 7, cells, samples)
                        }
                    };
                    let serial = forecast(&plain)?;
                    let actual = forecast(&grouped)?;
                    assert_eq!(
                        actual,
                        NativeExecutionStats {
                            logical_submissions: serial.logical_submissions - saved,
                            shared_fence_savings: saved,
                            ..serial
                        }
                    );
                    assert_eq!(actual.completed_fences(), serial.dispatch_count - saved);
                }
            }
        }
    }
    Ok(())
}
