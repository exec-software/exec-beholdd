//! Compare chunk-local device uploads and additions with independent absolute
//! image coordinates. A synthetic header supplies identity. The row harness
//! rejects every packed weight request.
use super::*;
use beholdd_backend::execution::CpuExecutionDevice;
use beholdd_format::WeightRange;
use beholdd_memory::{ResidentWeight, WeightAccess};

const D: usize = 128;
const FIRST: usize = 3;
const CELLS: usize = 6;

fn prompt() -> Vec<u32> {
    let mut ids = vec![0, 1, 151_652];
    ids.extend([151_655; CELLS]);
    ids.extend([151_653, 2]);
    ids
}

struct NoWeights;

impl WeightSource for NoWeights {
    fn checkpoint_id(&self) -> CheckpointId {
        panic!("unexpected weight access")
    }
    fn load_range(&self, _: &WeightRange, _: WeightAccess) -> Result<ResidentWeight> {
        panic!("unexpected weight read")
    }
}

fn with_run(
    device: &CpuExecutionDevice,
    image: &DecoderImage<'_>,
    poll: &mut dyn FnMut() -> Result<()>,
    execute: impl FnOnce(&mut Run<'_>) -> Result<()>,
) -> Result<()> {
    let shape = Shape {
        dim: D,
        heads: 1,
        kv_heads: 1,
        head_dim: D,
        ff: 256,
        vocab: 2,
        eps: 1e-6,
        base: 5_000_000.,
    };
    let scratch = Scratch::new(shape, 4, device)?;
    let mut checker = device.prepare_finite_check()?;
    let mut stats = ResidentStats::default();
    let mut run = Run {
        shape,
        scratch: &scratch,
        device,
        source: &NoWeights,
        checker: &mut checker,
        poll,
        stats: &mut stats,
        cache: &PreparedCache::default(),
        batch_rows: false,
        batch_heads: false,
        next_body_matrix: 0,
        host: vec![f32::NAN; shape.host_row_len()],
        frequencies: rope_frequencies(shape.base, shape.head_dim)?,
        visual: Some(image),
    };
    execute(&mut run)
}

#[test]
fn split_image_chunks_keep_raster_offsets_and_compress_subsequent_text() -> Result<()> {
    let merged: Vec<_> = (0..D * CELLS).map(|i| i as f32).collect();
    let taps = std::array::from_fn(|layer| {
        (0..D * CELLS)
            .map(|i| (10 * layer + i / D + 1) as f32)
            .collect()
    });
    let image = VisualPrompt::from_rows(&prompt(), 3, 2, D, &merged, &taps)?;
    let device = CpuExecutionDevice::new();
    let features = resident_rows(&device, &merged, &taps)?;
    let handle = device.clone();
    for input in [
        DecoderImage::Host(image),
        DecoderImage::resident(&handle, &prompt(), D, &features)?,
    ] {
        with_run(&handle, &input, &mut || Ok(()), |run| {
            let hidden = run.scratch.hidden.clone();
            // 4+4+2+1 prompt, then two cached positions. The first and last
            // visual cells each share a chunk with a delimiter.
            let mut start = 0;
            for rows in [4, 4, 2, 1, 1, 1] {
                let mut expected = [-1.; 4 * D];
                run.device.write_f32(&hidden, &expected)?;
                for row in 0..rows {
                    let position = start + row;
                    let view = hidden.view(row * D, D)?;
                    let cell = (FIRST..FIRST + CELLS).contains(&position);
                    assert_eq!(run.upload_image_row(position, &view)?, cell);
                    if cell {
                        let offset = (position - FIRST) * D;
                        expected[row * D..(row + 1) * D]
                            .copy_from_slice(&merged[offset..offset + D]);
                    }
                    let axes = if position < FIRST {
                        [position; 3]
                    } else if cell {
                        [
                            FIRST,
                            FIRST + (position - FIRST) / 3,
                            FIRST + (position - FIRST) % 3,
                        ]
                    } else {
                        [position - 3; 3]
                    };
                    let (cos, sin) = run.rotary_tables(row, position)?;
                    let (mut c, mut s) = ([0.; 64], [0.; 64]);
                    run.device.read_f32(&cos, &mut c)?;
                    run.device.read_f32(&sin, &mut s)?;
                    for i in 0..64 {
                        let axis = if i < 60 { i % 3 } else { 0 };
                        let theta = axes[axis] as f64 * run.frequencies[i];
                        assert_eq!((c[i], s[i]), (theta.cos() as f32, theta.sin() as f32));
                    }
                }
                for layer in 0..4 {
                    run.deepstack(layer, start, rows)?;
                    if let Some(tap) = taps.get(layer) {
                        for row in 0..rows {
                            let absolute = start + row;
                            if (FIRST..FIRST + CELLS).contains(&absolute) {
                                for col in 0..D {
                                    expected[row * D + col] += tap[(absolute - FIRST) * D + col];
                                }
                            }
                        }
                    }
                    let mut got = [f32::NAN; 4 * D];
                    run.device.read_f32(&hidden, &mut got)?;
                    assert_eq!(got, expected);
                }
                start += rows;
            }
            assert_eq!(start, prompt().len() + 2);
            assert_eq!(run.stats.finite_checks, (3 * CELLS) as u64);
            // Dropping the visual request restores ordinary text positions.
            run.visual = None;
            assert!(!run.upload_image_row(FIRST, &hidden.view(0, D)?)?);
            let (cos, _) = run.rotary_tables(0, start)?;
            let mut values = [0.; 64];
            run.device.read_f32(&cos, &mut values)?;
            assert_eq!(values[0], (start as f64).cos() as f32);
            Ok(())
        })?;
    }
    Ok(())
}

fn resident_rows(
    device: &CpuExecutionDevice,
    merged: &[f32],
    taps: &[Vec<f32>; 3],
) -> Result<ResidentVisionFeatures> {
    let gguf = crate::qwen3vl_body::tests::checkpoint()?;
    ResidentVisionFeatures::for_test(device, gguf.checkpoint_id(), 3, 2, merged, taps)
}

#[test]
fn resident_binding_checks_device_geometry_and_delimiters() -> Result<()> {
    let device = CpuExecutionDevice::new();
    let taps = std::array::from_fn(|_| vec![1.; D * CELLS]);
    let features = resident_rows(&device, &[2.; D * CELLS], &taps)?;
    assert!(DecoderImage::resident(&CpuExecutionDevice::new(), &prompt(), D, &features).is_err());
    assert!(DecoderImage::resident(&device, &prompt(), 2 * D, &features).is_err());
    let mut broken = prompt();
    broken[FIRST + 1] = 0;
    assert!(DecoderImage::resident(&device, &broken, D, &features).is_err());
    let other = crate::qwen3vl_body::tests::checkpoint()?;
    let model = QwenModel::load(&other)?;
    assert!(ImageInput::Device(&features)
        .bind(&model, &prompt(), &device)
        .err()
        .unwrap()
        .to_string()
        .contains("paired Qwen3-VL"));
    Ok(())
}

#[test]
fn cancelled_poison_can_retry_a_chunk_larger_than_the_host_row() -> Result<()> {
    let taps = std::array::from_fn(|_| vec![1.; D * CELLS]);
    let image = VisualPrompt::from_rows(&prompt(), 3, 2, D, &[0.; D * CELLS], &taps)?;
    let mut calls = 0;
    with_run(
        &CpuExecutionDevice::new(),
        &DecoderImage::Host(image),
        &mut || {
            calls += 1;
            ensure!(calls != 1, "cancel poison");
            Ok(())
        },
        |run| {
            let gate = run.scratch.gate.clone();
            assert!(gate.len() > run.host.len());
            run.host.fill(1.);
            assert_eq!(run.poison(&gate).unwrap_err().to_string(), "cancel poison");
            let mut row = vec![0.; gate.len()];
            run.device.read_f32(&gate, &mut row)?;
            assert!(row.iter().all(|x| *x == 0.));
            run.poison(&gate)?;
            run.device.read_f32(&gate, &mut row)?;
            assert!(row.iter().all(|x| x.is_nan()));
            assert!(run.host.iter().all(|x| *x == 1.));
            let oversized = run.device.allocate_f32(gate.len() + 1)?.full_view();
            assert!(run.poison(&oversized).is_err());
            Ok(())
        },
    )
}

#[test]
fn cancelled_resident_copy_keeps_source_and_destination_for_retry() -> Result<()> {
    let device = CpuExecutionDevice::new();
    let taps = std::array::from_fn(|_| vec![1.; D * CELLS]);
    let features = resident_rows(&device, &[2.; D * CELLS], &taps)?;
    let image = DecoderImage::resident(&device, &prompt(), D, &features)?;
    let mut calls = 0;
    with_run(
        &device,
        &image,
        &mut || {
            calls += 1;
            ensure!(calls != 2, "cancel recorded copy before submission");
            Ok(())
        },
        |run| {
            let view = run.scratch.hidden.view(0, D)?;
            run.device.write_f32(&view, &[-7.; D])?;
            assert!(run.upload_image_row(FIRST, &view).is_err());
            let mut row = [f32::NAN; D];
            run.device.read_f32(&view, &mut row)?;
            assert_eq!(row, [-7.; D]);
            for _ in 0..2 {
                assert!(run.upload_image_row(FIRST, &view)?);
                run.deepstack(2, FIRST, 1)?;
                run.device.read_f32(&view, &mut row)?;
                assert_eq!(row, [3.; D]);
            }
            Ok(())
        },
    )
}

#[test]
fn interrupted_addition_leaves_the_hidden_row_intact_until_retry() -> Result<()> {
    let taps = std::array::from_fn(|_| vec![1.; D * CELLS]);
    let image = VisualPrompt::from_rows(&prompt(), 3, 2, D, &[0.; D * CELLS], &taps)?;
    let mut calls = 0;
    let mut poll = || {
        calls += 1;
        ensure!(calls != 2, "cancel after uploading residual");
        Ok(())
    };
    with_run(
        &CpuExecutionDevice::new(),
        &DecoderImage::Host(image),
        &mut poll,
        |run| {
            let view = run.scratch.hidden.view(0, D)?;
            run.device.write_f32(&view, &[8.; D])?;
            assert!(run.deepstack(0, FIRST, 1).is_err());
            let mut actual = [f32::NAN; D];
            run.device.read_f32(&view, &mut actual)?;
            assert_eq!(actual, [8.; D]);
            assert_eq!(run.stats.finite_checks, 0);
            run.deepstack(0, FIRST, 1)?;
            run.device.read_f32(&view, &mut actual)?;
            assert_eq!(actual, [9.; D]);
            assert_eq!(run.stats.finite_checks, 1);
            Ok(())
        },
    )
}

#[test]
fn finite_inputs_can_overflow_only_after_the_device_residual() -> Result<()> {
    let taps = std::array::from_fn(|_| vec![f32::MAX; D * CELLS]);
    let image = VisualPrompt::from_rows(&prompt(), 3, 2, D, &[f32::MAX; D * CELLS], &taps)?;
    with_run(
        &CpuExecutionDevice::new(),
        &DecoderImage::Host(image),
        &mut || Ok(()),
        |run| {
            let view = run.scratch.hidden.view(0, D)?;
            assert!(run.upload_image_row(FIRST, &view)?);
            assert!(run.deepstack(2, FIRST, 1).is_err());
            assert_eq!(run.stats.finite_checks, 0);
            Ok(())
        },
    )
}
