//! Synthetic Q4_K and Q6_K rows isolate cache traffic from model scheduling.
use super::*;

#[test]
fn prefix_replay_keeps_tile_order_and_only_reads_the_suffix() -> Result<()> {
    for kind in [12, 14] {
        let (_dir, checkpoint) = fixture(kind, 256, 5);
        let plan = PackedRowPlan::new(checkpoint.get("w").unwrap(), limits(kind))?;
        let device = CpuExecutionDevice::new();
        let handle = device.clone();
        let ranges = [
            plan.row_range(0..2)?,
            plan.row_range(2..4)?,
            plan.row_range(4..5)?,
        ];
        for count in 0..=ranges.len() {
            let source = Source::new(&checkpoint);
            let mut stats = StreamStats::default();
            let pinned = plan.pin_prefix(&device, &source, count, &mut stats, &mut || Ok(()))?;
            assert_eq!(stats.read_attempts, count as u64);
            assert_eq!(stats.submission_attempts, 0);
            assert_eq!(stats.completed_tiles, 0);
            let mut expected = ranges[..count].to_vec();
            let mut chunks = ChunkStreamStats::default();
            // The last partial tile, the tile cache and the previously streamed
            // tail all need to work after rebinding every activation view.
            for (index, width) in [4, 2, 1].into_iter().enumerate() {
                let mode = if index == 1 {
                    LinearMode::ScaledAdd { scale: -0.5 }
                } else {
                    LinearMode::Overwrite
                };
                let inputs = (0..width)
                    .map(|i| Ok(device.upload_f32(&[i as f32 + 0.5; 256])?.full_view()))
                    .collect::<Result<Vec<_>>>()?;
                let output = device.upload_f32(&vec![7.; width * 5 + 2])?;
                let views = (0..width)
                    .map(|i| Ok(output.view(1 + 5 * i, 5)?))
                    .collect::<Result<Vec<_>>>()?;
                plan.execute_with_prefix(
                    &handle,
                    &source,
                    &pinned,
                    &inputs,
                    &views,
                    mode,
                    &mut stats,
                    &mut chunks,
                    &mut || Ok(()),
                )?;
                let mut values = vec![0.; width * 5 + 2];
                device.read_f32(&output.full_view(), &mut values)?;
                assert_eq!((values[0], values[width * 5 + 1]), (7., 7.));
                for token in 0..width {
                    for row in 0..5 {
                        let dot = (token as f32 + 0.5) * 256. * (row + 1) as f32;
                        let want = if index == 1 { 7. - 0.5 * dot } else { dot };
                        assert_eq!(values[1 + 5 * token + row].to_bits(), want.to_bits());
                    }
                }
                expected.extend_from_slice(&ranges[count..]);
                assert_eq!(stats.completed_tiles, 3 * (index + 1) as u64);
            }
            let reads = source.reads.lock().unwrap();
            assert!(reads
                .iter()
                .copied()
                .eq(expected.iter().map(|&r| (r, WeightAccess::Cyclic))));
            assert_eq!(stats.read_attempts, expected.len() as u64);
            assert_eq!(
                stats.uploaded_bytes,
                expected.iter().map(|r| r.nbytes()).sum::<u64>()
            );
            assert_eq!(stats.returned_read_bytes, stats.uploaded_bytes);
            assert_eq!(stats.peak_read_bytes, plan.peak_read_bytes() as u64);
            assert_eq!(stats.submission_attempts, 21);
            assert_eq!(chunks.completed_applications, 21);
        }
    }
    Ok(())
}

#[test]
fn admission_fails_before_reads_and_bad_spans_are_never_uploaded() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let (_other_dir, other) = fixture(12, 256, 5);
    let device = CpuExecutionDevice::new();
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let mut source = Source::new(&gguf);
    let mut stats = StreamStats::default();
    assert!(PinnedRows::metadata_bytes(usize::MAX).is_err());
    assert!(
        PinnedRows::metadata_bytes(3)?
            >= (std::mem::size_of::<PinnedRows>() + 3 * std::mem::size_of::<PreparedWeight>())
                as u64
    );
    assert!(plan
        .pin_prefix(&device, &source, 4, &mut stats, &mut || panic!())
        .is_err());
    assert!(plan
        .pin_prefix(
            &device,
            &Source::new(&other),
            1,
            &mut stats,
            &mut || panic!()
        )
        .is_err());
    assert_eq!(stats, StreamStats::default());
    source.short = true;
    assert!(plan
        .pin_prefix(&device, &source, 3, &mut stats, &mut || Ok(()))
        .is_err());
    assert_eq!(
        stats,
        StreamStats {
            read_attempts: 1,
            returned_read_bytes: 1,
            peak_read_bytes: 1,
            ..Default::default()
        }
    );
    Ok(())
}

#[test]
fn replay_rejects_foreign_cache_source_views_and_layout_before_submit_or_read() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let (_other_dir, other) = fixture(12, 256, 5);
    let device = CpuExecutionDevice::new();
    let other_device = CpuExecutionDevice::new();
    let tensor = gguf.get("w").unwrap();
    let plan = PackedRowPlan::new(tensor, limits(12))?;
    let changed = PackedRowPlan::new(
        tensor,
        ReadLimits {
            tile_rows: 1,
            ..limits(12)
        },
    )?;
    let foreign = PackedRowPlan::new(other.get("w").unwrap(), limits(12))?;
    let source = Source::new(&gguf);
    let other_source = Source::new(&other);
    let pinned = plan.pin_prefix(
        &device,
        &source,
        1,
        &mut StreamStats::default(),
        &mut || Ok(()),
    )?;
    let x = device.upload_f32(&[1.; 256])?.full_view();
    let y = device.upload_f32(&[7.; 5])?.full_view();
    let x2 = other_device.upload_f32(&[1.; 256])?.full_view();
    let y2 = other_device.upload_f32(&[7.; 5])?.full_view();
    let alias = x.view(0, 5)?;
    let mut stats = StreamStats::default();
    let mut chunk = ChunkStreamStats::default();
    let overwrite = LinearMode::Overwrite;
    for (matrix, backing, owner, input, output, mode) in [
        (&foreign, &other_source, &device, &x, &y, overwrite),
        (&changed, &source, &device, &x, &y, overwrite),
        (&plan, &other_source, &device, &x, &y, overwrite),
        (&plan, &source, &device, &x, &y2, overwrite),
        (&plan, &source, &other_device, &x2, &y2, overwrite),
        (&plan, &source, &device, &x, &alias, overwrite),
        (
            &plan,
            &source,
            &device,
            &x,
            &y,
            LinearMode::ScaledAdd { scale: f32::NAN },
        ),
    ] {
        assert!(matrix
            .execute_with_prefix(
                owner,
                backing,
                &pinned,
                std::slice::from_ref(input),
                std::slice::from_ref(output),
                mode,
                &mut stats,
                &mut chunk,
                &mut || Ok(())
            )
            .is_err());
    }
    assert_eq!(stats, StreamStats::default());
    assert_eq!(chunk, ChunkStreamStats::default());
    assert_eq!(source.reads.lock().unwrap().len(), 1);
    assert!(other_source.reads.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn cancellation_during_preparation_and_replay_preserves_actual_progress() -> Result<()> {
    let (_dir, gguf) = fixture(14, 256, 5);
    let device = CpuExecutionDevice::new();
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(14))?;
    let source = Source::new(&gguf);
    for stop in 1u64..=9 {
        let mut stats = StreamStats::default();
        let mut calls = 0;
        assert!(plan
            .pin_prefix(&device, &source, 3, &mut stats, &mut || {
                calls += 1;
                ensure!(calls != stop, "cancel pin");
                Ok(())
            })
            .is_err());
        assert_eq!(stats.read_attempts, (stop + 1) / 3);
        assert_eq!(
            stats.uploaded_bytes,
            (2 * (stop / 3)).min(5) * plan.row_bytes() as u64
        );
        assert_eq!(stats.submission_attempts, 0);
    }
    let pinned = plan.pin_prefix(
        &device,
        &source,
        1,
        &mut StreamStats::default(),
        &mut || Ok(()),
    )?;
    let x = device.upload_f32(&[1.; 256])?.full_view();
    let y = device.allocate_f32(10)?;
    let inputs = [x.clone(), x];
    let outputs = [y.view(0, 5)?, y.view(5, 5)?];
    for stop in 1u64..=7 {
        let mut stats = StreamStats::default();
        let mut chunk = ChunkStreamStats::default();
        let mut calls = 0;
        assert!(plan
            .execute_with_prefix(
                &device,
                &source,
                &pinned,
                &inputs,
                &outputs,
                LinearMode::Overwrite,
                &mut stats,
                &mut chunk,
                &mut || {
                    calls += 1;
                    ensure!(calls != stop, "cancel replay");
                    Ok(())
                }
            )
            .is_err());
        assert_eq!(stats.read_attempts, 0);
        assert_eq!(stats.submission_attempts, stop / 3);
        assert_eq!(chunk.completed_applications, stop / 3);
        assert_eq!(stats.completed_tiles, stop / 6);
    }
    let mut stats = StreamStats::default();
    plan.execute_with_prefix(
        &device,
        &source,
        &pinned,
        &inputs,
        &outputs,
        LinearMode::Overwrite,
        &mut stats,
        &mut ChunkStreamStats::default(),
        &mut || Ok(()),
    )?;
    assert_eq!(
        (
            stats.read_attempts,
            stats.completed_tiles,
            stats.submission_attempts
        ),
        (2, 3, 6)
    );
    Ok(())
}
