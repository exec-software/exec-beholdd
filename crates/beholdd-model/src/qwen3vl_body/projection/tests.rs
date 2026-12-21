use super::*;
use beholdd_backend::execution::CpuExecutionDevice;
use beholdd_core::ggml_block_geometry;
use beholdd_format::{Gguf, WeightRange};
use beholdd_memory::{ResidentSource, ResidentWeight, WeightAccess};
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};

// Exactly representable f16 scales distinguish rows across tile boundaries.
// Each block in a row decodes to a constant times its row's scale. The Q5_K
// codes use the high plane, and IQ4_XS uses the upper codebook bank.
fn fixture(kind: u32, cols: usize, rows: usize) -> Result<Gguf> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    bytes.push(b'w');
    bytes.extend(2u32.to_le_bytes());
    bytes.extend((cols as u64).to_le_bytes());
    bytes.extend((rows as u64).to_le_bytes());
    bytes.extend(kind.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let (block, stride) = ggml_block_geometry(kind).unwrap();
    let row_bytes = cols / block * stride;
    let start = bytes.len().next_multiple_of(32);
    bytes.resize(start + rows * row_bytes, 0);
    for (i, row) in bytes[start..].chunks_exact_mut(row_bytes).enumerate() {
        let scale = (0x3c00 | (i as u16 & 1023)).to_le_bytes();
        for packed in row.chunks_exact_mut(stride) {
            match kind {
                12 | 13 => {
                    packed[..2].copy_from_slice(&scale);
                    packed[4..8].fill(1);
                    packed[12..16].fill(1);
                    packed[16..].fill(0x11);
                    if kind == 13 {
                        packed[16..48].fill(0xff);
                    }
                }
                14 => {
                    packed[192..208].fill(1);
                    packed[208..].copy_from_slice(&scale);
                }
                23 => {
                    packed[..2].copy_from_slice(&scale);
                    packed[2..4].fill(0xaa);
                    packed[4..8].fill(0x11);
                    packed[8..].fill(0x88);
                }
                8 => {} // Disallowed quantization.
                _ => unreachable!(),
            }
        }
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let file = std::env::temp_dir().join(format!(
        "vl-projection-{}-{}.gguf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::File::create_new(&file)?.write_all(&bytes)?;
    let result = Gguf::open_single(&file);
    fs::remove_file(file)?;
    result
}

#[test]
fn all_four_kinds_stream_exact_rows_including_one_row_tail() -> Result<()> {
    let device = CpuExecutionDevice::new();
    for (kind, code) in [(12, 1.), (13, 17.), (14, -32.), (23, 1.)] {
        let gguf = fixture(kind, 256, 513)?;
        let source = ResidentSource::new(&gguf);
        let tensor = gguf.get("w").unwrap();
        let projection = Projection::bind(tensor)?;
        let stride = ggml_block_geometry(kind).unwrap().1;
        assert_eq!(projection.kind(), GgmlType(kind));
        assert_eq!(projection.tile_rows(), 512);
        assert_eq!(projection.peak_read_bytes(), stride * 512);
        let mut stats = StreamStats::default();
        let mut output = [f32::NAN; 513];
        for value in [1., -0.5] {
            let mut input = [0.; 256];
            input[255] = value;
            projection.project(
                &device,
                &source,
                &input,
                &mut output,
                &mut || Ok(()),
                &mut stats,
            )?;
            for (i, got) in output.iter().enumerate() {
                assert_eq!(*got, value * code * (1. + i as f32 / 1024.));
            }
        }
        assert_eq!(
            stats,
            StreamStats {
                read_attempts: 4,
                returned_read_bytes: tensor.nbytes() * 2,
                peak_read_bytes: (stride * 512) as u64,
                uploaded_bytes: tensor.nbytes() * 2,
                submission_attempts: 4,
                completed_tiles: 4,
            }
        );
        if matches!(kind, 13 | 23) {
            assert!(PackedRowPlan::new(tensor, LIMITS).is_err());
            let y = device.allocate_f32(256)?.full_view();
            assert!(projection
                .plan
                .embedding_row(&device, &source, 0, &y, &mut stats, &mut || Ok(()))
                .is_err());
            assert_eq!(stats.read_attempts, 4);
        }
    }
    Ok(())
}

#[test]
fn ffn_down_is_bounded_by_decoded_tile_and_uses_the_last_input_column() -> Result<()> {
    let gguf = fixture(14, 12_288, 171)?;
    let projection = Projection::bind(gguf.get("w").unwrap())?;
    assert_eq!(projection.tile_rows(), 170);
    assert_eq!(projection.peak_read_bytes(), 170 * 48 * 210);
    let mut x = vec![0.; 12_288];
    x[12_287] = 1.;
    let mut y = [0.; 171];
    let mut stats = StreamStats::default();
    projection.project(
        &CpuExecutionDevice::new(),
        &ResidentSource::new(&gguf),
        &x,
        &mut y,
        &mut || Ok(()),
        &mut stats,
    )?;
    assert_eq!(stats.completed_tiles, 2);
    assert_eq!(y[170], -32. * (1. + 170. / 1024.));
    Ok(())
}

struct ShortTail<'a>(&'a Gguf);

impl WeightSource for ShortTail<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.0.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        assert_eq!(access, WeightAccess::Cyclic);
        if range.nbytes() == 176 {
            return ResidentWeight::load_slice(self.0, range.locator(), 0..175);
        }
        ResidentWeight::load_range(self.0, range)
    }
}

#[test]
fn wrong_checkpoint_bad_shapes_and_short_tail_never_publish_partial_output() -> Result<()> {
    for (kind, cols) in [(8, 256), (14, 12_544)] {
        let gguf = fixture(kind, cols, 1)?;
        assert!(Projection::bind(gguf.get("w").unwrap()).is_err());
    }
    let gguf = fixture(13, 256, 513)?;
    let other = fixture(13, 256, 513)?;
    let projection = Projection::bind(gguf.get("w").unwrap())?;
    let device = CpuExecutionDevice::new();
    let source = ShortTail(&gguf);
    let mut output = [9.; 513];
    let mut stats = StreamStats::default();
    for (checkpoint, input, len) in [
        (&other, &[1.; 256][..], 513),
        (&gguf, &[1.; 255][..], 513),
        (&gguf, &[1.; 256][..], 512),
        (&gguf, &[f32::NAN; 256][..], 513),
    ] {
        assert!(projection
            .project(
                &device,
                &ShortTail(checkpoint),
                input,
                &mut output[..len],
                &mut || Ok(()),
                &mut stats
            )
            .is_err());
    }
    assert_eq!(stats, StreamStats::default());
    assert!(projection
        .project(
            &device,
            &source,
            &[1.; 256],
            &mut output,
            &mut || Ok(()),
            &mut stats
        )
        .is_err());
    assert_eq!(output, [9.; 513]);
    assert_eq!(stats.completed_tiles, 1);
    assert_eq!(stats.submission_attempts, 1);
    assert_eq!(stats.returned_read_bytes, 512 * 176 + 175);
    assert_eq!(stats.uploaded_bytes, 512 * 176);
    Ok(())
}

#[test]
fn cancellation_and_nonfinite_results_do_not_publish_or_poison_the_next_call() -> Result<()> {
    let gguf = fixture(13, 256, 513)?;
    let projection = Projection::bind(gguf.get("w").unwrap())?;
    let device = CpuExecutionDevice::new();
    let source = ResidentSource::new(&gguf);
    let mut output = [0.; 513];
    let mut stats = StreamStats::default();
    let mut calls = 0;
    projection.project(
        &device,
        &source,
        &[1.; 256],
        &mut output,
        &mut || {
            calls += 1;
            Ok(())
        },
        &mut stats,
    )?;
    let expected = output;
    for stop in 1..=calls {
        let mut index = 0;
        assert!(projection
            .project(
                &device,
                &source,
                &[-1.; 256],
                &mut output,
                &mut || {
                    index += 1;
                    ensure!(index != stop, "cancel");
                    Ok(())
                },
                &mut stats
            )
            .is_err());
        assert_eq!(index, stop);
        assert_eq!(output, expected);
    }
    assert!(projection
        .project(
            &device,
            &source,
            &[f32::MAX; 256],
            &mut output,
            &mut || Ok(()),
            &mut stats
        )
        .is_err());
    assert_eq!(output, expected);
    projection.project(
        &device,
        &source,
        &[-1.; 256],
        &mut output,
        &mut || Ok(()),
        &mut stats,
    )?;
    assert_eq!(output, expected.map(|value| -value));
    Ok(())
}
