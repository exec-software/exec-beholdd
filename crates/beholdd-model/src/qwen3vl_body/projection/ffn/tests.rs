use super::*;
use beholdd_backend::{cpu::Cpu, execution::CpuExecutionDevice, Device};
use beholdd_format::Gguf;
use beholdd_memory::ResidentSource;
use std::{
    fs,
    io::Write,
    sync::atomic::{AtomicUsize, Ordering},
};

// Q4_K rows with exact, deliberately different scales for the three roles.
fn fixture(ff: usize) -> Result<(Gguf, [Projection; 3])> {
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(3u64.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    let mut data = Vec::new();
    for (name, cols, rows, scale) in [
        (b'g', 256, ff, 0x3c00u16),
        (b'u', 256, ff, 0x3800),
        (b'd', ff, 256, 0x2800),
    ] {
        header.extend(1u64.to_le_bytes());
        header.push(name);
        header.extend(2u32.to_le_bytes());
        header.extend((cols as u64).to_le_bytes());
        header.extend((rows as u64).to_le_bytes());
        header.extend(12u32.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        let mut block = [0u8; 144];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        block[4..8].fill(1);
        block[12..16].fill(1);
        block[16..].fill(0x11);
        for _ in 0..rows * (cols / 256) {
            data.extend_from_slice(&block);
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "vl-ffn-{}-{}.gguf",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&path)?;
    file.write_all(&header)?;
    file.write_all(&data)?;
    drop(file);
    let result = Gguf::open_single(&path);
    fs::remove_file(path)?;
    let gguf = result?;
    let [g, u, d] = ["g", "u", "d"].map(|name| Projection::bind(gguf.get(name).unwrap()));
    Ok((gguf, [g?, u?, d?]))
}

#[test]
fn resident_chunks_match_scalar_host_activation_and_share_each_tile() -> Result<()> {
    let device = CpuExecutionDevice::new();
    let mut checker = device.prepare_finite_check()?;
    for (tokens, ff) in [(1, 256), (2, 4352), (4, 256)] {
        let (gguf, [gate, up, down]) = fixture(ff)?;
        let source = ResidentSource::new(&gguf);
        let mut x = vec![0.; 256 * tokens];
        let mut expected = vec![0.; x.len()];
        for (i, row) in x.chunks_exact_mut(256).enumerate() {
            row[i] = [1., -2., -0., 0.5][i];
            let mut g = vec![0.; ff];
            let mut u = vec![0.; ff];
            let mut scalar = StreamStats::default();
            gate.project(&device, &source, row, &mut g, &mut || Ok(()), &mut scalar)?;
            up.project(&device, &source, row, &mut u, &mut || Ok(()), &mut scalar)?;
            Cpu::new().swiglu(&mut g, &u, 0.0)?;
            down.project(
                &device,
                &source,
                &g,
                &mut expected[i * 256..][..256],
                &mut || Ok(()),
                &mut scalar,
            )?;
        }
        let mut actual = vec![f32::NAN; x.len()];
        let mut stats = StreamStats::default();
        let mut progress = FeedForwardStats::default();
        feed_forward(
            &gate,
            &up,
            &down,
            &device,
            &source,
            &x,
            &mut actual,
            &mut || Ok(()),
            &mut stats,
            &mut checker,
            &mut progress,
        )?;
        assert!(actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let tiles = (2 * ff.div_ceil(512) + 1) as u64;
        assert_eq!(stats.completed_tiles, tiles);
        assert_eq!(stats.read_attempts, tiles);
        assert_eq!(stats.uploaded_bytes, (3 * ff * 144) as u64);
        assert_eq!(stats.submission_attempts, tiles * tokens as u64);
        assert_eq!(progress.finite_checks, 3 * tokens as u64);
        assert_eq!(
            progress.swiglu_dispatches,
            (tokens * ff.div_ceil(4096)) as u64
        );
        assert_eq!(progress.completed_rows, tokens as u64);
    }
    Ok(())
}

#[test]
fn activation_preserves_signed_zero_across_a_short_tail_and_split_checks() -> Result<()> {
    let device = CpuExecutionDevice::new();
    let mut checker = device.prepare_finite_check()?;
    let mut expected = [-0.0, 0.0, -1.0, 1.0].repeat(1025);
    let up = [1.0, -1.0, -0.0, 0.0].repeat(1025);
    let g = device.upload_f32(&expected)?.full_view();
    let u = device.upload_f32(&up)?.full_view();
    let mut progress = FeedForwardStats::default();
    activate(&device, &g, &u, &mut || Ok(()), &mut progress)?;
    check_row(
        &device,
        &mut checker,
        &g,
        2048,
        &mut || Ok(()),
        &mut progress,
    )?;
    assert_eq!(progress.swiglu_dispatches, 2);
    assert_eq!(progress.finite_checks, 3);
    Cpu::new().swiglu(&mut expected, &up, 0.0)?;
    let mut actual = vec![f32::NAN; expected.len()];
    device.read_f32(&g, &mut actual)?;
    assert!(actual
        .iter()
        .zip(&expected)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    Ok(())
}

#[test]
fn invalid_chunks_and_intermediate_overflow_never_publish_a_row() -> Result<()> {
    let (gguf, [g, u, d]) = fixture(256)?;
    let source = ResidentSource::new(&gguf);
    let device = CpuExecutionDevice::new();
    let mut checker = device.prepare_finite_check()?;
    for (len, value, tiles, checks, dispatches) in [
        (768, 1., 0, 0, 0),
        (257, 1., 0, 0, 0),
        (256, f32::NAN, 0, 0, 0),
        // Both inputs are finite, but the product overflows before down.
        (256, 1e20, 2, 2, 1),
        // The activation is finite but summing the down products overflows.
        (256, 1e19, 3, 3, 1),
    ] {
        let mut x = vec![0.; len];
        x[0] = value;
        let mut y = vec![7.; len];
        let mut stats = StreamStats::default();
        let mut progress = FeedForwardStats::default();
        assert!(feed_forward(
            &g,
            &u,
            &d,
            &device,
            &source,
            &x,
            &mut y,
            &mut || Ok(()),
            &mut stats,
            &mut checker,
            &mut progress
        )
        .is_err());
        assert_eq!(y, vec![7.; len]);
        assert_eq!(stats.read_attempts, tiles);
        assert_eq!(progress.completed_rows, 0);
        assert_eq!(progress.finite_checks, checks);
        assert_eq!(progress.swiglu_dispatches, dispatches);
    }
    Ok(())
}

#[test]
fn cancellation_at_every_boundary_keeps_the_original_error_and_private_output() -> Result<()> {
    let (gguf, [g, u, d]) = fixture(256)?;
    let source = ResidentSource::new(&gguf);
    let device = CpuExecutionDevice::new();
    let mut checker = device.prepare_finite_check()?;
    let mut input = [0.; 256];
    input[255] = 1.;
    let mut expected = [0.; 256];
    let mut calls = 0;
    feed_forward(
        &g,
        &u,
        &d,
        &device,
        &source,
        &input,
        &mut expected,
        &mut || {
            calls += 1;
            Ok(())
        },
        &mut StreamStats::default(),
        &mut checker,
        &mut FeedForwardStats::default(),
    )?;
    for stop in 1..=calls {
        let mut output = [7.; 256];
        let mut progress = FeedForwardStats::default();
        let mut index = 0;
        let error = feed_forward(
            &g,
            &u,
            &d,
            &device,
            &source,
            &input,
            &mut output,
            &mut || {
                index += 1;
                ensure!(index != stop, "cancelled at {stop}");
                Ok(())
            },
            &mut StreamStats::default(),
            &mut checker,
            &mut progress,
        )
        .unwrap_err();
        assert_eq!(
            error.root_cause().to_string(),
            format!("cancelled at {stop}")
        );
        assert_eq!(index, stop);
        assert_eq!(output, [7.; 256]);
        assert_eq!(progress.completed_rows, 0);
    }
    let mut retry = [0.; 256];
    feed_forward(
        &g,
        &u,
        &d,
        &device,
        &source,
        &input,
        &mut retry,
        &mut || Ok(()),
        &mut StreamStats::default(),
        &mut checker,
        &mut FeedForwardStats::default(),
    )?;
    assert_eq!(retry, expected);
    Ok(())
}
