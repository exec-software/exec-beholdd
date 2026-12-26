//! One group per tile, including an uneven final tile. CPU execution checks
//! arithmetic and ownership, while the recorder double injects fence failures.
use super::*;

#[test]
fn grouped_overwrite_matches_serial_bits_and_reuses_each_cached_prefix() -> Result<()> {
    for kind in [12, 14] {
        let (_dir, gguf) = fixture(kind, 256, 5);
        let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(kind))?;
        let device = CpuExecutionDevice::new();
        for width in [2, 4] {
            let inputs = (0..width)
                .map(|i| Ok(device.upload_f32(&[i as f32 - 1.5; 256])?.full_view()))
                .collect::<Result<Vec<_>>>()?;
            let output = device.allocate_f32(2 + width * 5)?;
            let views = (0..width)
                .map(|i| Ok(output.view(1 + i * 5, 5)?))
                .collect::<Result<Vec<_>>>()?;
            let initial = vec![7.; output.full_view().len()];
            device.write_f32(&output.full_view(), &initial)?;
            let mut serial = StreamStats::default();
            plan.execute_rows_chunk(
                &device,
                &Source::new(&gguf),
                0..5,
                &inputs,
                &views,
                LinearMode::Overwrite,
                &mut serial,
                &mut ChunkStreamStats::default(),
                &mut || Ok(()),
            )?;
            assert_eq!(serial.submission_attempts, 3 * width as u64);
            let mut expected = initial.clone();
            device.read_f32(&output.full_view(), &mut expected)?;
            assert_eq!(expected[0], 7.);
            assert_eq!(*expected.last().unwrap(), 7.);
            for prefix in [None, Some(0), Some(1), Some(2), Some(3)] {
                let source = Source::new(&gguf);
                let mut stats = StreamStats::default();
                let mut progress = ChunkStreamStats::default();
                let pinned = prefix
                    .map(|tiles| {
                        plan.pin_prefix(&device, &source, tiles, &mut stats, &mut || Ok(()))
                    })
                    .transpose()?;
                for _ in 0..2 {
                    device.write_f32(&output.full_view(), &initial)?;
                    plan.execute_independent_rows(
                        &device.clone(),
                        &source,
                        pinned.as_ref(),
                        &inputs,
                        &views,
                        &mut stats,
                        &mut progress,
                        &mut || Ok(()),
                    )?;
                    let mut got = initial.clone();
                    device.read_f32(&output.full_view(), &mut got)?;
                    assert!(got
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected.iter().map(|v| v.to_bits())));
                }
                let tiles = prefix.unwrap_or(0) as u64;
                let rows = (2 * tiles).min(5);
                assert_eq!(stats.read_attempts, 6 - tiles);
                let ranges = [
                    plan.row_range(0..2)?,
                    plan.row_range(2..4)?,
                    plan.row_range(4..5)?,
                ];
                // Pinning and the first replay together visit the full matrix.
                // Only the suffix should appear on the second replay.
                assert!(source.reads.lock().unwrap().iter().copied().eq(ranges
                    .iter()
                    .chain(&ranges[tiles as usize..])
                    .map(|&range| (range, WeightAccess::Cyclic))));
                assert_eq!(stats.uploaded_bytes, (10 - rows) * plan.row_bytes() as u64);
                assert_eq!(stats.returned_read_bytes, stats.uploaded_bytes);
                assert_eq!((stats.submission_attempts, stats.completed_tiles), (6, 6));
                assert_eq!(progress.completed_applications, 6 * width as u64);
            }
        }
    }
    Ok(())
}

#[test]
fn group_validation_rejects_cross_row_aliases_and_bad_shapes_before_reads() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let source = Source::new(&gguf);
    let device = CpuExecutionDevice::new();
    let other = CpuExecutionDevice::new();
    let x = device.allocate_f32(256)?.full_view();
    let y = device.allocate_f32(20)?;
    let a = y.view(0, 5)?;
    let b = y.view(5, 5)?;
    let mut stats = StreamStats::default();
    let mut progress = ChunkStreamStats::default();
    for (inputs, outputs) in [
        (vec![x.clone()], vec![a.clone()]),
        (
            vec![x.clone(); 3],
            vec![a.clone(), b.clone(), y.view(10, 5)?],
        ),
        (vec![x.clone(); 2], vec![a.clone()]),
        (vec![x.clone(); 2], vec![a.clone(), y.view(4, 5)?]),
        (vec![x.clone(); 2], vec![a.clone(), y.view(5, 4)?]),
        (vec![x.clone(), x.view(0, 255)?], vec![a.clone(), b.clone()]),
        (
            vec![x.clone(); 2],
            vec![a.clone(), other.allocate_f32(5)?.full_view()],
        ),
        (
            vec![device.allocate_f32(256)?.full_view(), x.clone()],
            vec![x.view(0, 5)?, b.clone()],
        ),
    ] {
        assert!(plan
            .execute_independent_rows(
                &device,
                &source,
                None,
                &inputs,
                &outputs,
                &mut stats,
                &mut progress,
                &mut || panic!("invalid group passed validation"),
            )
            .is_err());
    }
    assert!(source.reads.lock().unwrap().is_empty());
    let (_large_dir, large) = fixture(12, 256, 513);
    let oversized = PackedRowPlan::new(
        large.get("w").unwrap(),
        ReadLimits {
            tile_rows: 513,
            encoded_bytes: 1 << 20,
            decoded_bytes: 1 << 20,
        },
    )?;
    let backing = Source::new(&large);
    let z = device.allocate_f32(1026)?;
    assert!(oversized
        .execute_independent_rows(
            &device,
            &backing,
            None,
            &[x.clone(), x.clone()],
            &[z.view(0, 513)?, z.view(513, 513)?],
            &mut stats,
            &mut progress,
            &mut || panic!("oversized tile passed validation"),
        )
        .is_err());
    assert!(backing.reads.lock().unwrap().is_empty());
    assert_eq!(stats, StreamStats::default());
    assert_eq!(progress, ChunkStreamStats::default());
    // Shared read-only inputs are valid even for a short last tile.
    plan.execute_independent_rows(
        &device,
        &source,
        None,
        &[x.clone(), x],
        &[a, b],
        &mut stats,
        &mut progress,
        &mut || Ok(()),
    )?;
    assert_eq!(progress.completed_applications, 6);
    Ok(())
}

#[test]
fn grouped_failures_and_cancellation_never_credit_an_unfenced_row() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let live = Arc::new(AtomicUsize::new(0));
    let mut source = Source::new(&gguf);
    source.live = Some(live.clone());
    let make = |fail| ChunkFake {
        base: Fake {
            live: live.clone(),
            fail,
        },
        applications: Vec::new(),
        fail_application: None,
        shared: true,
    };
    for width in [2, 4] {
        let size = PrefillChunkSize::new(width)?;
        for fail in [
            Fail::Upload,
            Fail::Prepare,
            Fail::Record,
            Fail::Submit,
            Fail::Wait,
        ] {
            let mut stats = StreamStats::default();
            let mut progress = ChunkStreamStats::default();
            assert!(plan
                .run_chunk_tiles(
                    &source,
                    0..5,
                    size,
                    &[],
                    &mut make(fail),
                    &mut stats,
                    &mut progress,
                    &mut || Ok(()),
                )
                .is_err());
            assert_eq!(stats.read_attempts, 1);
            assert_eq!(
                stats.submission_attempts,
                u64::from(matches!(fail, Fail::Submit | Fail::Wait))
            );
            assert_eq!(
                (stats.completed_tiles, progress.completed_applications),
                (0, 0)
            );
            assert_eq!(live.load(Ordering::SeqCst), 0);
        }
        // Read, upload, record, submit, fence, retirement. A late cancellation
        // still reports the entire successfully fenced group.
        for stop in 1u64..=18 {
            let mut stats = StreamStats::default();
            let mut progress = ChunkStreamStats::default();
            let mut polls = 0;
            assert!(plan
                .run_chunk_tiles(
                    &source,
                    0..5,
                    size,
                    &[],
                    &mut make(Fail::None),
                    &mut stats,
                    &mut progress,
                    &mut || {
                        polls += 1;
                        ensure!(polls != stop, "interrupt shared fence");
                        Ok(())
                    },
                )
                .is_err());
            let completed = (stop + 1) / 6;
            assert_eq!(stats.read_attempts, (stop + 4) / 6);
            assert_eq!(
                (stats.submission_attempts, stats.completed_tiles),
                (completed, completed)
            );
            assert_eq!(progress.completed_applications, completed * width as u64);
            assert_eq!(live.load(Ordering::SeqCst), 0);
        }
    }
    Ok(())
}

#[test]
fn cancelling_a_cached_group_leaves_the_streamed_suffix_unread() -> Result<()> {
    let (_dir, gguf) = fixture(14, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(14))?;
    let device = CpuExecutionDevice::new();
    let source = Source::new(&gguf);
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
    // The first four polls surround the cached record, submit, fence and
    // retirement. The fifth is just before reading the first streamed tile.
    for stop in 1..=5 {
        let mut stats = StreamStats::default();
        let mut progress = ChunkStreamStats::default();
        let mut polls = 0;
        assert!(plan
            .execute_independent_rows(
                &device,
                &source,
                Some(&pinned),
                &inputs,
                &outputs,
                &mut stats,
                &mut progress,
                &mut || {
                    polls += 1;
                    ensure!(polls != stop, "cancel cached replay");
                    Ok(())
                },
            )
            .is_err());
        assert_eq!(polls, stop);
        let complete = u64::from(stop >= 3);
        assert_eq!(stats.read_attempts, 0);
        assert_eq!(stats.submission_attempts, complete);
        assert_eq!(stats.completed_tiles, complete);
        assert_eq!(progress.completed_applications, 2 * complete);
    }
    assert_eq!(source.reads.lock().unwrap().len(), 1);
    Ok(())
}
