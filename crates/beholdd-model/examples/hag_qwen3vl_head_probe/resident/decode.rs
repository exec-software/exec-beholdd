//! Fixed text-only comparison: one four-row prefill, then seven cached forwards.
//! Keep an independent inventory instead of trusting the queue forecast alone.
use super::*;
use beholdd_backend::hag::native_execution::NativeExecutionTiming;

pub(super) const PROMPT: &str = "Hello, world!";
pub(super) const IDS: [u32; 4] = [9707, 11, 1879, 0];
pub(super) const SAMPLES: usize = 8;
pub(super) const CAPACITY: usize = IDS.len() + SAMPLES - 1;
pub(super) const SAVED: u64 = 3 * OVERWRITE_TILES;
pub(super) const KV: u64 = 294_912 * CAPACITY as u64;
pub(super) const MEMORY: TextMemory = TextMemory {
    tensor_bytes: KV + NORM_BYTES + 1_134_080 + 276,
    ..super::MEMORY
};

// Unbatched logical submissions, dispatches, packed upload bytes, writes,
// reads. Stage zero pins the 64/32 MiB prefix. Each append reuses the
// prefix, uploads 4,692,539,648 B and extends 36 attention workspaces.
const TOTALS: [(u64, u64, u64, u64, u64); SAMPLES + 1] = [
    (0, 0, 98_910_208, 105_754_660, 0),
    (26_440, 51_029, 4_791_456_768, 4_839_284_632, 728_064),
    (33_653, 64_363, 9_483_996_416, 9_542_642_704, 1_456_128),
    (40_866, 77_697, 14_176_536_064, 14_246_001_208, 2_184_192),
    (48_079, 91_031, 18_869_075_712, 18_949_360_144, 2_912_256),
    (55_292, 104_365, 23_561_615_360, 23_652_719_512, 3_640_320),
    (62_505, 117_699, 28_254_155_008, 28_356_079_312, 4_368_384),
    (69_718, 131_033, 32_946_694_656, 33_059_439_544, 5_096_448),
    (76_931, 144_367, 37_639_234_304, 37_762_800_208, 5_824_512),
];

// Each evaluated position has 36 blocks with eight Q and two K quartets.
fn head_groups(samples: usize) -> u64 {
    if samples == 0 {
        0
    } else {
        (3 + samples as u64) * 36 * (8 + 2)
    }
}

pub(super) fn schedule(
    plan: &ResidentPlan,
    charge: u64,
    pinned: u64,
) -> Result<[NativeExecutionStats; SAMPLES + 1]> {
    ensure!(
        plan.row_batching() && pinned == TOTALS[0].2,
        "unexpected decode cache or batching"
    );
    pinned_stages(
        charge,
        MEMORY.tensor_bytes,
        pinned,
        SAVED,
        |n| {
            if plan.head_batching() {
                head_groups(n)
            } else {
                0
            }
        },
        TOTALS,
        plan.hag_forecast(charge, IDS.len())?,
    )
}

pub(super) fn completed() -> ResidentStats {
    // Eight passes over 3,348 projection tiles, eleven separate embeddings.
    // A tile can be read once and applied four times during prefill.
    let tiles = 3_348 * SAMPLES as u64 + CAPACITY as u64;
    let bytes = 4_280_942_592 * SAMPLES as u64 + 2_304 * CAPACITY as u64;
    ResidentStats {
        body: StreamStats {
            read_attempts: tiles,
            returned_read_bytes: bytes,
            peak_read_bytes: TILE,
            uploaded_bytes: bytes,
            submission_attempts: 3_349 * CAPACITY as u64,
            completed_tiles: tiles,
        },
        head: expected(HeadSchedule::Streamed, 0, SAMPLES as u64).0,
        finite_checks: SAMPLES as u64 * (1 + 36 * 13 + 1),
        completed_chunks: SAMPLES as u64,
        evaluated_positions: CAPACITY as u64,
        score_rows: SAMPLES as u64,
        kv_positions: 0,
    }
}

// Snapshot after preparation and after checking each score row. Collect
// only fixed-size counters in the hot path; format JSON after retirement.
pub(super) struct Timeline {
    start: Instant,
    samples: Vec<(Duration, NativeExecutionTiming)>,
}

impl Timeline {
    pub(super) fn new() -> Self {
        Self {
            start: Instant::now(),
            samples: Vec::with_capacity(SAMPLES + 1),
        }
    }

    pub(super) fn snapshot(
        &mut self,
        device: &NativeExecutionDevice,
        stats: NativeExecutionStats,
    ) -> Result<()> {
        let timing = device.timing()?.context("missing transport timing")?;
        ensure!(
            timing.submissions.calls == stats.completed_fences() && self.samples.len() <= SAMPLES,
            "transport count differs from completed fences"
        );
        self.samples.push((self.start.elapsed(), timing));
        Ok(())
    }

    pub(super) fn report(self) -> Result<Value> {
        ensure!(self.samples.len() == SAMPLES + 1, "missing timing samples");
        let mut prev = (Duration::ZERO, NativeExecutionTiming::default());
        let mut intervals = Vec::with_capacity(SAMPLES + 1);
        for (i, sample) in self.samples.into_iter().enumerate() {
            let wall = sample
                .0
                .checked_sub(prev.0)
                .context("elapsed time decreased")?;
            let t = sample
                .1
                .checked_sub(prev.1)
                .context("transport counters decreased")?;
            let other = wall
                .checked_sub(t.submissions.elapsed)
                .and_then(|x| x.checked_sub(t.reads.elapsed))
                .and_then(|x| x.checked_sub(t.writes.elapsed))
                .context("transport time exceeds phase")?;
            intervals.push(json!({
                "phase": match i {0 => "prepare", 1 => "prefill", _ => "decode"},
                "wall_us": wall.as_micros(), "other_us": other.as_micros(),
                "submissions": t.submissions.calls, "submit_wait_us": t.submissions.elapsed.as_micros(),
                "reads": t.reads.calls, "read_us": t.reads.elapsed.as_micros(),
                "writes": t.writes.calls, "write_us": t.writes.elapsed.as_micros(),
            }));
            prev = sample;
        }
        Ok(Value::Array(intervals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_modes_require_batching_and_retain_device_guards() -> Result<()> {
        let off = Some(OsStr::new("0"));
        let cpu = ["--cpu-decode", "/text", "/projector", "--batch-rows"].map(OsString::from);
        let native = [
            "--native-decode",
            "/dev/dri/renderD128",
            "/text",
            "/projector",
            "--atol",
            "0.002",
            "--rtol",
            "0.0002",
            "--batch-rows",
            "--prefetch-next-tile",
        ]
        .map(OsString::from);
        let (opts, cache) = inputs(&cpu, None)?;
        assert!(cache && opts.decode_profile && opts.batch_rows && opts.native.is_none());
        assert!(inputs(&cpu[..3], None).is_err());
        assert!(inputs(&native, None).is_err());
        assert!(inputs(&native[..8], off).is_err());
        let (opts, cache) = inputs(&native, off)?;
        assert!(cache && opts.decode_profile && opts.prefetch_next_tile && opts.native.is_some());
        assert!(!opts.batch_heads);
        let mut grouped = native.to_vec();
        grouped.insert(grouped.len() - 1, "--batch-heads".into());
        assert!(inputs(&grouped, off)?.0.batch_heads);
        assert!(inputs(&grouped, None).is_err());
        grouped.push("--batch-heads".into());
        assert!(inputs(&grouped, off).is_err());
        let mut cpu = cpu.to_vec();
        cpu.push("--batch-heads".into());
        assert!(inputs(&cpu, None)?.0.batch_heads);
        cpu[0] = "--cpu-cached".into();
        assert!(inputs(&cpu, None).is_err());
        Ok(())
    }

    #[test]
    fn head_quartets_save_two_fences_per_removed_logical_call() {
        assert_eq!(head_groups(0), 0);
        assert_eq!(head_groups(1), 1_440);
        let groups = head_groups(SAMPLES);
        let (logical, dispatches, _, writes, _) = TOTALS[SAMPLES];
        assert_eq!(logical - SAVED - 3 * groups, 58_571);
        assert_eq!(dispatches - SAVED - 6 * groups, 114_127);
        assert_eq!(writes - 12 * groups, 37_762_752_688);
        for n in 2..=SAMPLES {
            assert_eq!(
                TOTALS[n].1 - TOTALS[n - 1].1 - 6 * (head_groups(n) - head_groups(n - 1)),
                11_174
            );
        }
    }

    #[test]
    fn without_head_groups_only_prefill_shares_fences() {
        let s = completed();
        assert_eq!(MEMORY.tensor_bytes, 5_611_284);
        assert_eq!(s.body.read_attempts, 26_795);
        assert_eq!(s.finite_checks, 3_760);
        assert_eq!(
            s.score_rows * SCORES + s.finite_checks * 256,
            TOTALS[SAMPLES].4
        );
        assert_eq!(
            s.body.uploaded_bytes + s.head.uploaded_bytes - 7 * TOTALS[0].2,
            TOTALS[SAMPLES].2
        );
        assert_eq!(SAVED, 6_480);
        assert_eq!(TOTALS[SAMPLES].1 - SAVED, 137_887);
        for pair in TOTALS[1..].windows(2) {
            let [a, b] = pair else { unreachable!() };
            assert_eq!(b.0 - a.0, 7_213);
            assert_eq!(b.1 - a.1, 13_334);
            assert_eq!(b.2 - a.2, 4_280_944_896 + PACKED - TOTALS[0].2);
            assert_eq!(b.4 - a.4, SCORES + 470 * 256);
        }
    }

    #[test]
    fn timing_uses_intervals_and_rejects_partial_or_inconsistent_samples() -> Result<()> {
        assert!(Timeline::new().report().is_err());
        let snapshots = || {
            let mut timeline = Timeline::new();
            for i in 1..=SAMPLES as u64 + 1 {
                let mut t = NativeExecutionTiming::default();
                t.submissions.calls = i * 3;
                t.submissions.elapsed = Duration::from_micros(i * 5);
                t.reads.elapsed = Duration::from_micros(i);
                t.writes.elapsed = Duration::from_micros(i * 2);
                timeline.samples.push((Duration::from_micros(i * 10), t));
            }
            timeline
        };
        let report = snapshots().report()?;
        assert_eq!(report[0]["phase"], "prepare");
        assert_eq!(report[1]["phase"], "prefill");
        assert_eq!(report[8]["phase"], "decode");
        assert_eq!(report[8]["submissions"], 3);
        assert_eq!(report[8]["submit_wait_us"], 5);
        assert_eq!(report[8]["other_us"], 2);
        let mut broken = snapshots();
        broken.samples[3].1.submissions.calls = 0;
        assert!(broken.report().is_err());
        let mut broken = snapshots();
        broken.samples[1].0 = Duration::from_micros(11);
        assert!(broken.report().is_err());
        Ok(())
    }
}
