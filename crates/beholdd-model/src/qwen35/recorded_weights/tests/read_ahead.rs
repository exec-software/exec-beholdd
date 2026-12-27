//! Observe the foreground/hint ordering without timing a real worker or GPU.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Event {
    Load(WeightRequest),
    Hint(WeightRequest),
    Poll(WeightRequest),
    Cancel,
}

struct Trace<'a> {
    source: Source<'a>,
    enabled: bool,
    events: Mutex<Vec<Event>>,
    refuse_hint: bool,
    poll_reads: bool,
}

impl<'a> Trace<'a> {
    fn new(gguf: &'a Gguf) -> Self {
        Self {
            source: Source::new(gguf),
            enabled: true,
            events: Mutex::default(),
            refuse_hint: false,
            poll_reads: false,
        }
    }

    fn take(&self) -> Vec<Event> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

impl WeightSource for Trace<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.source.checkpoint_id()
    }

    fn tile_read_ahead(&self) -> bool {
        self.enabled
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        self.events
            .lock()
            .unwrap()
            .push(Event::Load(WeightRequest::new(*range, access)));
        self.source.load_range(range, access)
    }

    fn load_range_controlled(
        &self,
        range: &WeightRange,
        access: WeightAccess,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<ResidentWeight> {
        if self.poll_reads {
            self.events
                .lock()
                .unwrap()
                .push(Event::Poll(WeightRequest::new(*range, access)));
            control()?;
        }
        self.load_range(range, access)
    }

    fn prefetch_phase(&self, requests: &[WeightRequest]) -> Result<()> {
        assert_eq!(requests.len(), 1);
        self.events.lock().unwrap().push(Event::Hint(requests[0]));
        ensure!(!self.refuse_hint, "hint failed");
        Ok(())
    }

    fn cancel_prefetch(&self) -> Result<()> {
        self.events.lock().unwrap().push(Event::Cancel);
        Ok(())
    }
}

fn cyclic(plan: &PackedRowPlan, rows: Range<usize>) -> Result<WeightRequest> {
    Ok(WeightRequest::new(
        plan.row_range(rows)?,
        WeightAccess::Cyclic,
    ))
}

#[test]
fn read_ahead_respects_partial_selections_and_foreground_traffic() -> Result<()> {
    let (_dir, gguf) = fixture(14, 256, 7);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(14))?;
    let mut source = Trace::new(&gguf);
    let [a, b, c] = [
        cyclic(&plan, 1..3)?,
        cyclic(&plan, 3..5)?,
        cyclic(&plan, 5..6)?,
    ];
    let live = Arc::new(AtomicUsize::new(0));
    source.source.live = Some(live.clone());
    let mut executor = Fake {
        live,
        fail: Fail::None,
    };
    for enabled in [false, true] {
        source.enabled = enabled;
        let mut stats = StreamStats::default();
        plan.run_tiles(
            &source,
            1..6,
            WeightAccess::Cyclic,
            &mut executor,
            &mut stats,
            &mut || Ok(()),
        )?;
        let expected = if enabled {
            vec![
                Event::Load(a),
                Event::Hint(b),
                Event::Load(b),
                Event::Hint(c),
                Event::Load(c),
            ]
        } else {
            vec![Event::Load(a), Event::Load(b), Event::Load(c)]
        };
        assert_eq!(source.take(), expected);
        assert_eq!(stats.read_attempts, 3);
        assert_eq!(stats.returned_read_bytes, 5 * plan.row_bytes() as u64);
        assert_eq!(stats.uploaded_bytes, stats.returned_read_bytes);
        assert_eq!(stats.completed_tiles, 3);
    }
    Ok(())
}

#[test]
fn cached_and_shared_chunks_hint_only_the_next_streamed_tile_once() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let source = Trace::new(&gguf);
    let device = CpuExecutionDevice::new();
    let x = device.upload_f32(&[1.; 256])?.full_view();
    let inputs = vec![x; 4];
    let outputs = (0..4)
        .map(|_| Ok(device.allocate_f32(5)?.full_view()))
        .collect::<Result<Vec<_>>>()?;
    let tiles = [
        cyclic(&plan, 0..2)?,
        cyclic(&plan, 2..4)?,
        cyclic(&plan, 4..5)?,
    ];
    for n in 0..=tiles.len() {
        let pinned = plan.pin_prefix(
            &device,
            &source,
            n,
            &mut StreamStats::default(),
            &mut || Ok(()),
        )?;
        assert!(source
            .take()
            .into_iter()
            .eq(tiles[..n].iter().copied().map(Event::Load)));
        for shared in [false, true] {
            let mut stats = StreamStats::default();
            let mut chunks = ChunkStreamStats::default();
            let mut expected = Vec::new();
            for (i, &tile) in tiles.iter().enumerate().skip(n) {
                if i > 0 {
                    expected.push(Event::Hint(tile));
                }
                expected.push(Event::Load(tile));
            }
            if shared {
                plan.execute_independent_rows(
                    &device,
                    &source,
                    Some(&pinned),
                    &inputs,
                    &outputs,
                    &mut stats,
                    &mut chunks,
                    &mut || Ok(()),
                )?;
            } else {
                plan.execute_with_prefix(
                    &device,
                    &source,
                    &pinned,
                    &inputs,
                    &outputs,
                    LinearMode::Overwrite,
                    &mut stats,
                    &mut chunks,
                    &mut || Ok(()),
                )?;
            }
            assert_eq!(source.take(), expected);
            assert_eq!(chunks.completed_applications, 12);
            assert_eq!(stats.submission_attempts, if shared { 3 } else { 12 });
            assert_eq!(stats.read_attempts, (tiles.len() - n) as u64);
        }
    }
    Ok(())
}

#[test]
fn hints_follow_control_and_are_cancelled_on_refusal_or_interruption() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let mut source = Trace::new(&gguf);
    let first = Event::Load(cyclic(&plan, 0..2)?);
    let next = Event::Hint(cyclic(&plan, 2..4)?);
    for (enabled, refuse_hint, fail, stop, attempts) in [
        (false, false, Fail::Submit, 0, 1),
        (true, false, Fail::None, 2, 0), // Before the first hint and upload.
        (true, false, Fail::None, 3, 0), // Before the first submit.
        (true, true, Fail::None, 0, 0),
        (true, false, Fail::Submit, 0, 1),
        (true, false, Fail::Wait, 0, 1),
        (true, false, Fail::None, 4, 1), // After its fence.
        (true, false, Fail::None, 5, 1), // Before the second load.
    ] {
        source.enabled = enabled;
        source.refuse_hint = refuse_hint;
        let mut stats = StreamStats::default();
        let mut calls = 0;
        let mut executor = Fake {
            live: Arc::default(),
            fail,
        };
        assert!(plan
            .run_tiles(
                &source,
                0..5,
                WeightAccess::Cyclic,
                &mut executor,
                &mut stats,
                &mut || {
                    calls += 1;
                    ensure!(calls != stop, "interrupted");
                    Ok(())
                }
            )
            .is_err());
        assert_eq!(stats.submission_attempts, attempts);
        let expected = if enabled && stop != 2 {
            vec![first, next, Event::Cancel]
        } else {
            vec![first]
        };
        assert_eq!(source.take(), expected);
    }
    Ok(())
}

#[test]
fn next_read_is_pending_before_upload_and_cancelled_on_early_failure() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let source = Trace::new(&gguf);
    let first = cyclic(&plan, 0..2)?;
    let next = cyclic(&plan, 2..4)?;
    for chunk in [false, true] {
        for fail in [Fail::Upload, Fail::Prepare, Fail::Record] {
            let mut executor = Fake {
                live: Arc::default(),
                fail,
            };
            let mut stats = StreamStats::default();
            let result = if chunk {
                plan.run_chunk_tiles(
                    &source,
                    0..5,
                    PrefillChunkSize::new(2)?,
                    &[],
                    &mut executor,
                    &mut stats,
                    &mut ChunkStreamStats::default(),
                    &mut || Ok(()),
                )
            } else {
                plan.run_tiles(
                    &source,
                    0..5,
                    WeightAccess::Cyclic,
                    &mut executor,
                    &mut stats,
                    &mut || Ok(()),
                )
            };
            assert!(result.is_err());
            assert_eq!(
                source.take(),
                [Event::Load(first), Event::Hint(next), Event::Cancel]
            );
            assert_eq!(stats.read_attempts, 1);
            assert_eq!(stats.returned_read_bytes, first.range().nbytes());
            let uploaded = if fail == Fail::Upload {
                0
            } else {
                first.range().nbytes()
            };
            assert_eq!(stats.uploaded_bytes, uploaded);
            assert_eq!((stats.submission_attempts, stats.completed_tiles), (0, 0));
            assert_eq!(executor.live.load(Ordering::SeqCst), 0);
        }
    }
    Ok(())
}

#[test]
fn cancellation_during_a_hinted_read_leaves_only_the_fenced_tile_visible() -> Result<()> {
    let (_dir, gguf) = fixture(12, 256, 5);
    let plan = PackedRowPlan::new(gguf.get("w").unwrap(), limits(12))?;
    let mut source = Trace::new(&gguf);
    source.poll_reads = true;
    let first = cyclic(&plan, 0..2)?;
    let second = cyclic(&plan, 2..4)?;
    for chunk in [false, true] {
        let mut executor = Fake {
            live: Arc::default(),
            fail: Fail::None,
        };
        let mut stats = StreamStats::default();
        let mut chunks = ChunkStreamStats::default();
        let mut control = || {
            ensure!(
                source.events.lock().unwrap().last() != Some(&Event::Poll(second)),
                "cancelled inside demand read"
            );
            Ok(())
        };
        let result = if chunk {
            plan.run_chunk_tiles(
                &source,
                0..5,
                PrefillChunkSize::new(2)?,
                &[],
                &mut executor,
                &mut stats,
                &mut chunks,
                &mut control,
            )
        } else {
            plan.run_tiles(
                &source,
                0..5,
                WeightAccess::Cyclic,
                &mut executor,
                &mut stats,
                &mut control,
            )
        };
        assert!(format!("{:#}", result.unwrap_err()).contains("cancelled inside demand read"));
        assert_eq!(
            source.take(),
            [
                Event::Poll(first),
                Event::Load(first),
                Event::Hint(second),
                Event::Poll(second),
                Event::Cancel,
            ]
        );
        assert_eq!((stats.read_attempts, stats.completed_tiles), (2, 1));
        assert_eq!(stats.returned_read_bytes, first.range().nbytes());
        assert_eq!(stats.uploaded_bytes, stats.returned_read_bytes);
        assert_eq!(stats.submission_attempts, if chunk { 2 } else { 1 });
        assert_eq!(chunks.completed_applications, if chunk { 2 } else { 0 });
        assert_eq!(executor.live.load(Ordering::SeqCst), 0);
    }
    Ok(())
}
