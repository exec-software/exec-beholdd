//! Header-only accounting, independent of queue execution. All costs here
//! include arena initialization and all four feature readbacks.
use super::*;
use beholdd_backend::hag::native_execution::{
    NativeExecutionConfig, NativeExecutionProfile, NativeExecutionStats, NativeRecordingFootprint,
};
const PROFILE: NativeExecutionProfile = NativeExecutionProfile::Qwen3VlVisionProbe;

impl DeviceVisionPlan<'_> {
    /// Exact arena capacities and a conservative retained-recording bound.
    pub fn hag_requirements(&self) -> Result<(NativeExecutionConfig, NativeRecordingFootprint)> {
        self.grid.requirements()
    }

    /// Cumulative counters for a fresh queue after encoding and retirement.
    pub fn hag_expected(&self, charge: u64) -> Result<NativeExecutionStats> {
        self.grid.expected(charge, self.batch_rows)
    }
}

impl Grid {
    fn requirements(self) -> Result<(NativeExecutionConfig, NativeRecordingFootprint)> {
        let memory = self.memory();
        let config = NativeExecutionConfig {
            weight_capacity_bytes: memory.packed_bytes.try_into()?,
            tensor_capacity_bytes: memory.tensor_bytes.try_into()?,
            // Second temporal projection uses one tile of scaled-add scratch.
            // Full-frame attention needs aligned scores, probabilities and scale.
            auxiliary_capacity_bytes: (4 * TILE + 4).max(12 * self.count() + 8).try_into()?,
        };
        config.allocation_bytes_for_profile(PROFILE)?;
        let dispatches = (3 * HEADS) as u64;
        Ok((
            config,
            NativeRecordingFootprint {
                batches: 1,
                dispatches,
                weight_allocations: 1,
                tensor_allocations: 2,
                auxiliary_allocations: 2,
                retained_allocation_references: 4,
                max_batch_commands: (2 * HEADS) as u64,
                max_batch_dispatches: dispatches,
                ..Default::default()
            },
        ))
    }

    fn expected(self, charge: u64, batch_rows: bool) -> Result<NativeExecutionStats> {
        let (config, _) = self.requirements()?;
        ensure!(
            charge == config.allocation_bytes_for_profile(PROFILE)?,
            "incorrect vision queue charge"
        );
        let memory = self.memory();
        let check = PROFILE
            .finite_check_spec()
            .context("missing HAG vision checker")?;
        let n = self.count();
        let groups = n / (MERGE * MERGE);
        let mut work = Work {
            batch_rows,
            ..Default::default()
        };
        work.write(n * (INPUT + HEAD));
        work.matrix(n, INPUT, WIDTH, false);
        work.matrix(n, INPUT, WIDTH, true);
        work.bias(n, WIDTH);
        work.scan(n * WIDTH);
        let taps = (0..n).map(|i| self.positions(i).count()).sum::<usize>();
        work.write((n + taps) * WIDTH);
        work.add(n + taps);
        work.scan(n * WIDTH);
        for _ in 0..LAYERS {
            work.norm(n, WIDTH);
            for _ in 0..3 {
                work.matrix(n, WIDTH, WIDTH, false);
                work.bias(n, WIDTH);
            }
            work.scan(3 * n * WIDTH);
            work.batches(n, 2 * HEADS);
            work.scan(2 * n * WIDTH);
            work.write(n * WIDTH); // poisoned destination
            work.writes += (n * (12 * n + 8)) as u64;
            work.batches(n, 3 * HEADS);
            work.scan(n * WIDTH);
            work.linear(n, WIDTH, WIDTH);
            work.residual(n);
            work.norm(n, WIDTH);
            work.linear(n, WIDTH, FFN);
            work.activate(n, FFN);
            work.linear(n, FFN, WIDTH);
            work.residual(n);
        }
        for i in 0..=DEEPSTACK.len() {
            if i == DEEPSTACK.len() {
                work.norm(n, WIDTH);
            } else {
                work.norm(groups, MERGED_WIDTH);
            }
            work.linear(groups, MERGED_WIDTH, MERGED_WIDTH);
            work.activate(groups, MERGED_WIDTH);
            work.linear(groups, MERGED_WIDTH, PROJECTION);
        }
        let scans = work.scans as u64;
        let dispatch_count = work.dispatches as u64 + scans * check.physical_dispatches;
        Ok(NativeExecutionStats {
            allocation_bytes: charge,
            weight_peak_bytes: memory.packed_bytes,
            tensor_peak_bytes: memory.tensor_bytes,
            auxiliary_peak_bytes: u64::from(config.auxiliary_capacity_bytes),
            uploaded_weight_bytes: work.packed,
            host_write_bytes: memory.tensor_bytes - CHECKER
                + check.initialization_write_bytes
                + work.packed
                + work.writes
                + scans * check.pending_write_bytes,
            host_read_bytes: memory.feature_bytes + scans * check.status_read_bytes,
            logical_submissions: work.submissions as u64 + scans * check.logical_submissions,
            shared_fence_savings: work.shared_fence_savings as u64,
            dispatch_attempts: dispatch_count,
            dispatch_count,
            ..Default::default()
        })
    }
}

// Bounded by Grid::new (48 x 48 patches) and the immutable 8B dimensions.
// Use u64 for byte totals, which exceed 32 bits at the largest grid.
#[derive(Default)]
struct Work {
    batch_rows: bool,
    shared_fence_savings: usize,
    submissions: usize,
    dispatches: usize,
    scans: usize,
    packed: u64,
    writes: u64,
}

impl Work {
    fn batches(&mut self, count: usize, dispatches: usize) {
        self.submissions += count;
        self.dispatches += count * dispatches;
    }
    fn write(&mut self, elements: usize) {
        self.writes += 4 * elements as u64;
    }
    fn scan(&mut self, elements: usize) {
        self.scans += elements.div_ceil(SCAN);
    }
    fn add(&mut self, count: usize) {
        self.write(count); // one scale per recording
        self.batches(count, 1);
    }
    fn residual(&mut self, n: usize) {
        self.add((n * WIDTH).div_ceil(ADD));
        self.scan(n * WIDTH);
    }
    fn bias(&mut self, n: usize, width: usize) {
        self.write(width);
        self.add(n * width.div_ceil(ADD));
    }
    fn norm(&mut self, n: usize, width: usize) {
        self.write((n + 2) * width); // destination, scale and bias
        self.batches(n, 1);
        self.scan(n * width);
    }
    fn activate(&mut self, n: usize, width: usize) {
        self.write(2 * n); // the two dummy descriptors
        self.batches(n, 1);
        self.scan(n * width);
    }
    fn matrix(&mut self, n: usize, cols: usize, rows: usize, accumulate: bool) {
        self.packed += 2 * (cols * rows) as u64;
        let count = n * rows.div_ceil(TILE);
        // Poison before overwrite, or zero the equivalent scratch for add.
        self.write(n * rows);
        if accumulate {
            self.write(count);
        }
        if self.batch_rows && !accumulate {
            // Full groups of four, then a pair and/or one scalar tail.
            let batches = n / 4 + (n % 4).count_ones() as usize;
            let submissions = batches * rows.div_ceil(TILE);
            self.dispatches += count;
            self.submissions += submissions;
            self.shared_fence_savings += count - submissions;
        } else {
            self.batches(count, if accumulate { 2 } else { 1 });
        }
    }
    fn linear(&mut self, n: usize, cols: usize, rows: usize) {
        self.matrix(n, cols, rows, false);
        self.bias(n, rows);
        self.scan(n * rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_patch_and_merger_groups_leave_accumulation_and_tails_serial() -> Result<()> {
        // Count eligible tiles independently of the scheduling loops. Four
        // mergers each have two matrices. Their widths include real B1/B2 tails.
        for (w, h, patch_saved, merger_saved) in [
            (32, 32, 3, 0),
            (64, 64, 12, 3),
            (64, 96, 18, 4),
            (96, 96, 27, 6),
        ] {
            let grid = Grid::new(w, h)?;
            let charge = grid
                .requirements()?
                .0
                .allocation_bytes_for_profile(PROFILE)?;
            let plain = grid.expected(charge, false)?;
            let saved = patch_saved * 651 + 4 * merger_saved * 17;
            let actual = grid.expected(charge, true)?;
            assert_eq!(
                actual,
                NativeExecutionStats {
                    shared_fence_savings: saved,
                    logical_submissions: plain.logical_submissions - saved,
                    ..plain
                }
            );
            assert_eq!(actual.completed_fences(), plain.dispatch_count - saved);
        }
        Ok(())
    }

    #[test]
    fn fixed_queues_include_chunked_scans_and_retire_all_allocations() -> Result<()> {
        for (w, h, charge, auxiliary, submissions, dispatches, writes, reads) in [
            (32, 32, 4_923_392, 2052, 4438, 12874, 1_154_787_092, 146_176),
            (
                64,
                64,
                5_300_224,
                2052,
                16719,
                50463,
                1_173_784_684,
                356_608,
            ),
            (
                64,
                96,
                5_550_080,
                2052,
                24900,
                75516,
                1_186_511_580,
                494_592,
            ),
            (
                768,
                768,
                77_004_800,
                27656,
                2369788,
                7228924,
                6_486_287_524,
                43_420_672,
            ),
        ] {
            let grid = Grid::new(w, h)?;
            let (cfg, footprint) = grid.requirements()?;
            assert_eq!(cfg.allocation_bytes_for_profile(PROFILE)?, charge);
            assert_eq!(u64::from(cfg.auxiliary_capacity_bytes), auxiliary);
            assert_eq!(footprint.max_batch_commands, 32);
            assert_eq!(footprint.max_batch_dispatches, 48);
            assert!(grid.expected(charge - 1, false).is_err());
            assert_eq!(
                grid.expected(charge, false)?,
                NativeExecutionStats {
                    allocation_bytes: charge,
                    weight_peak_bytes: 4_718_592,
                    tensor_peak_bytes: grid.memory().tensor_bytes,
                    auxiliary_peak_bytes: auxiliary,
                    uploaded_weight_bytes: 1_146_544_128,
                    logical_submissions: submissions,
                    dispatch_count: dispatches,
                    dispatch_attempts: dispatches,
                    host_write_bytes: writes,
                    host_read_bytes: reads,
                    ..Default::default()
                }
            );
        }
        Ok(())
    }
}
