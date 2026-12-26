//! A reduced one-layer graph still consumes one residual per image row.
//! Its counters isolate all image-specific traffic from the text baseline.
use super::*;
use beholdd_backend::hag::native_execution::{NativeExecutionProfile, NativeExecutionStats};

#[test]
fn image_rows_replace_only_prompt_lookups_and_add_one_status_per_tap() -> Result<()> {
    let gguf = checkpoint()?;
    for width in [1, 2, 4] {
        let (model, text) = fixture(&gguf)?;
        let plan = text
            .with_prefill_size(width)?
            .into_resident(&model, &gguf, 16)?;
        let (config, _) = plan.hag_requirements()?;
        let charge = config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlProbe)?;
        for cells in [1, 4, 6, 8] {
            let prompt = 10;
            assert_eq!(
                plan.hag_expected_image(charge, prompt, cells, 0)?,
                plan.hag_expected(charge, prompt, 0)?
            );
            for samples in [1, 2, 7] {
                let text = plan.hag_expected(charge, prompt, samples)?;
                let n = cells as u64;
                // Replace one 144-byte embedding and its four-byte dummy
                // with two 1 KiB rows, a scale and a 256-byte status reset.
                let expected = NativeExecutionStats {
                    uploaded_weight_bytes: text.uploaded_weight_bytes - n * 144,
                    host_write_bytes: text.host_write_bytes + n * 2_160,
                    host_read_bytes: text.host_read_bytes + n * 256,
                    logical_submissions: text.logical_submissions + n,
                    dispatch_attempts: text.dispatch_attempts + n,
                    dispatch_count: text.dispatch_count + n,
                    ..text
                };
                assert_eq!(
                    plan.hag_expected_image(charge, prompt, cells, samples)?,
                    expected
                );
            }
        }
    }
    Ok(())
}

#[test]
fn reject_impossible_grids_even_before_prompt_evaluation() -> Result<()> {
    let gguf = checkpoint_with_context(1024)?;
    let (model, text) = fixture(&gguf)?;
    let plan = text.into_resident(&model, &gguf, 1024)?;
    let (config, _) = plan.hag_requirements()?;
    let charge = config.allocation_bytes_for_profile(NativeExecutionProfile::Qwen3VlProbe)?;
    for (prompt, cells) in [
        (0, 0),
        (8, 0),
        (2, 1),
        (9, 8),
        (32, 29),
        (600, 577),
        (1025, 1),
        (usize::MAX, usize::MAX),
    ] {
        assert!(plan.hag_expected_image(charge, prompt, cells, 0).is_err());
    }
    for cells in [1, 23, 24, 25, 24 * 23, 24 * 24] {
        plan.hag_expected_image(charge, cells + 2, cells, 0)?;
    }
    assert!(plan.hag_expected_image(charge - 1, 4, 1, 1).is_err());
    assert!(plan.hag_expected_image(charge, 1024, 1, 2).is_err());
    assert!(plan.hag_expected_image(charge, 3, 1, usize::MAX).is_err());
    Ok(())
}

#[test]
fn reduced_text_graph_cannot_admit_the_8b_projector() -> Result<()> {
    let gguf = checkpoint()?;
    let (model, text) = fixture(&gguf)?;
    let plan = text.into_resident(&model, &gguf, 9)?;
    let projector = crate::qwen3vl_vision::Qwen3VlProjector::for_test(
        gguf.checkpoint_id(),
        gguf.get("output_norm.weight").unwrap(),
    );
    let vision = projector.device_plan(64, 64)?;
    assert!(plan.hag_unified_requirements(&vision).is_err());
    assert!(plan.hag_unified_expected(&vision, 0, 8, None).is_err());
    Ok(())
}
