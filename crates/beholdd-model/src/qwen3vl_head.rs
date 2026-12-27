//! Qwen3-VL-8B's untied Q6_K projection after the final language RMSNorm.
//!
//! The caller selects a device, a schedule and explicit limits. Both schedules
//! keep activations private, wait for every submission and publish only complete,
//! finite score vectors. No queue is opened here. The optional text generator
//! keeps its CPU sequence state local to each request. The prepared projection
//! retains only its checkpoint binding, device resources and progress counters.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{
    execution::{CommandList, ExecutionDevice, F32TensorView, LinearMode, RecordedBatch},
    Weight,
};
use beholdd_format::{CheckpointId, GgmlType, Gguf, GgufTensor};
use beholdd_memory::{WeightAccess, WeightSource};

use crate::{
    qwen35::{
        recorded_weights::{PackedRowPlan, StreamStats},
        weights::ReadLimits,
    },
    QwenModel,
};

const Q6_K: GgmlType = GgmlType(14);

/// Packed weight retention across successive normalized inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadSchedule {
    /// Read, upload, execute, fence and retire one tile at a time.
    Streamed,
    /// Upload once and retain a single immutable recording across calls.
    Resident,
}

/// Logical payload requirements or independently enforced ceilings in bytes.
///
/// Source caches, caller inputs, backend staging, recording metadata, page
/// rounding and private scratch require additional accounting by the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadMemory {
    /// Simultaneous device-owned packed bytes.
    pub packed_bytes: u64,
    /// Private device input and output, both F32.
    pub tensor_bytes: u64,
    /// Largest single range requested from the weight source.
    pub source_tile_bytes: u64,
    /// One private host score vector for validated readback.
    pub score_bytes: u64,
}

/// A metadata-only plan bound to the original language checkpoint.
#[derive(Clone, Debug)]
pub struct HeadPlan {
    checkpoint: CheckpointId,
    rows: PackedRowPlan,
    packed_bytes: u64,
}

impl HeadPlan {
    /// Bind only the validated 8B language profile and its own untied head.
    pub fn bind(model: &QwenModel, language: &Gguf) -> Result<Self> {
        crate::qwen3vl_vision::validate_text(model.architecture(), model.config())?;
        ensure!(
            model.checkpoint_id() == language.checkpoint_id(),
            "output head and text model belong to different checkpoints"
        );
        let head = language
            .get("output.weight")
            .context("expected an untied output.weight")?;
        ensure!(
            head.dims() == [model.config().dim() as u64, model.config().vocab() as u64],
            "output.weight does not match the language model"
        );
        Self::from_tensor(head)
    }

    // Private so that reduced synthetic matrices cannot stand in for a bound model.
    pub(crate) fn from_tensor(head: &GgufTensor) -> Result<Self> {
        ensure!(head.kind() == Q6_K, "8B output projection requires Q6_K");
        let rows = PackedRowPlan::new(
            head,
            ReadLimits {
                encoded_bytes: 4 << 20,
                decoded_bytes: 8 << 20,
                tile_rows: 512,
            },
        )?;
        ensure!(
            rows.cols() <= 4096
                && rows.rows() <= 151_936
                && rows.row_range(0..rows.rows())?.nbytes() == head.nbytes(),
            "8B output projection has invalid dimensions or extent"
        );
        Ok(Self {
            checkpoint: head.checkpoint_id(),
            rows,
            packed_bytes: head.nbytes(),
        })
    }

    /// Exact packed row and tile geometry, common to both schedules.
    pub fn geometry(&self) -> &PackedRowPlan {
        &self.rows
    }

    /// Number of nonempty row tiles, including a partial final tile.
    pub fn tiles(&self) -> usize {
        self.rows.rows().div_ceil(self.rows.tile_rows())
    }

    /// Compute the logical requirements before allocating or reading weights.
    pub fn memory(&self, schedule: HeadSchedule) -> HeadMemory {
        let source_tile_bytes = self.rows.peak_read_bytes() as u64;
        HeadMemory {
            packed_bytes: match schedule {
                HeadSchedule::Streamed => source_tile_bytes,
                HeadSchedule::Resident => self.packed_bytes,
            },
            tensor_bytes: (self.rows.cols() + self.rows.rows()) as u64 * 4,
            source_tile_bytes,
            score_bytes: self.rows.rows() as u64 * 4,
        }
    }

    /// Host working set for [text generation](PreparedHead::generate_text_greedy_controlled)
    /// with direct reads. Includes model buffers (including score rows), CPU
    /// matvec scratch and the larger of the live body weights and a packed
    /// head tile. The tile allowance is conservative for a resident head.
    ///
    /// Budget the device, its recording, transfer staging, cached/prefetched
    /// weights, allocator overhead and caller-owned storage separately.
    pub fn text_working_bytes(
        &self,
        model: &QwenModel,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<u64> {
        ensure!(
            self.checkpoint == model.checkpoint_id()
                && self.rows.cols() == model.config().dim()
                && self.rows.rows() == model.config().vocab(),
            "prepared head does not match the text model"
        );
        let buffers = model.greedy_generate_buffer_bytes(prompt_tokens, max_new_tokens)?;
        let weights = model
            .body_weight_bytes()?
            .max(self.rows.peak_read_bytes() as u64);
        buffers
            .checked_add(weights)
            .and_then(|bytes| bytes.checked_add(beholdd_backend::cpu::Cpu::MATVEC_SCRATCH_BYTES))
            .context("CPU text generation working set overflows")
    }

    /// HAG arena sizes and peak recording counts for an isolated Qwen35Probe
    /// projection. This performs no device I/O and makes no reservation.
    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    pub fn hag_requirements(
        &self,
        schedule: HeadSchedule,
    ) -> Result<(
        beholdd_backend::hag::native_execution::NativeExecutionConfig,
        beholdd_backend::hag::native_execution::NativeRecordingFootprint,
    )> {
        use beholdd_backend::hag::native_execution::{
            NativeExecutionConfig, NativeRecordingFootprint,
        };
        let memory = self.memory(schedule);
        let live = match schedule {
            HeadSchedule::Streamed => 1,
            HeadSchedule::Resident => self.tiles() as u64,
        };
        // Full tiles have 512 rows and therefore need no alignment gaps.
        // Only the tail can require rounding up the final arena extent.
        Ok((
            NativeExecutionConfig {
                weight_capacity_bytes: u32::try_from(memory.packed_bytes.next_multiple_of(4))?,
                tensor_capacity_bytes: u32::try_from(memory.tensor_bytes)?,
                auxiliary_capacity_bytes: 4096,
            },
            NativeRecordingFootprint {
                batches: 1,
                dispatches: live,
                weight_allocations: live,
                tensor_allocations: 2,
                retained_allocation_references: live + 2,
                max_batch_commands: live,
                max_batch_dispatches: live,
                ..Default::default()
            },
        ))
    }

    fn allocate(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        schedule: HeadSchedule,
        limits: HeadMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(F32TensorView, F32TensorView)> {
        ensure!(
            source.checkpoint_id() == self.checkpoint,
            "wrong output head source"
        );
        ensure!(device.supports(Q6_K), "{} refuses Q6_K", device.name());
        let need = self.memory(schedule);
        ensure!(
            need.packed_bytes <= limits.packed_bytes
                && need.tensor_bytes <= limits.tensor_bytes
                && need.source_tile_bytes <= limits.source_tile_bytes
                && need.score_bytes <= limits.score_bytes,
            "output projection exceeds limits: need {need:?}, have {limits:?}"
        );
        control()?;
        let input = device.allocate_f32(self.rows.cols())?.full_view();
        control()?;
        let output = device.allocate_f32(self.rows.rows())?.full_view();
        control()?;
        Ok((input, output))
    }

    /// Prepare private tensors only. Each projection reads the original tiles.
    pub fn prepare_streamed<'a>(
        &self,
        device: &'a dyn ExecutionDevice,
        source: &'a dyn WeightSource,
        limits: HeadMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedHead<'a>> {
        let (input, output) =
            self.allocate(device, source, HeadSchedule::Streamed, limits, control)?;
        Ok(PreparedHead {
            plan: self.clone(),
            device,
            input,
            output,
            execution: Execution::Streamed(source),
            stats: StreamStats::default(),
        })
    }

    /// Record every packed tile once. The returned projection borrows only the
    /// device. Dropping the source after preparation cannot affect replay.
    pub fn prepare_resident<'a>(
        &self,
        device: &'a dyn ExecutionDevice,
        source: &dyn WeightSource,
        limits: HeadMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedHead<'a>> {
        let (input, output) =
            self.allocate(device, source, HeadSchedule::Resident, limits, control)?;
        let mut commands = CommandList::new();
        let mut stats = StreamStats::default();
        for first in (0..self.rows.rows()).step_by(self.rows.tile_rows()) {
            let count = self.rows.tile_rows().min(self.rows.rows() - first);
            let range = self.rows.row_range(first..first + count)?;
            control()?;
            let tile = source.load_range(&range, WeightAccess::Cyclic)?;
            ensure!(
                tile.len() as u64 == range.nbytes(),
                "incorrect resident head tile length"
            );
            stats.read_attempts += 1;
            stats.returned_read_bytes += range.nbytes();
            stats.peak_read_bytes = stats.peak_read_bytes.max(range.nbytes());
            control()?;
            let packed = device.upload_weight(&Weight {
                bytes: tile.bytes(),
                kind: Q6_K,
                rows: count,
                cols: self.rows.cols(),
            })?;
            drop(tile);
            ensure!(
                packed.byte_len() as u64 == range.nbytes(),
                "incorrect packed head extent"
            );
            stats.uploaded_bytes += range.nbytes();
            let weight = device.prepare_weight(&packed)?;
            commands.linear(
                &output.view(first, count)?,
                &input,
                &weight,
                LinearMode::Overwrite,
            )?;
        }
        ensure!(
            stats.uploaded_bytes == self.packed_bytes,
            "incomplete resident head"
        );
        control()?;
        let batch = device.record(&commands)?;
        ensure!(
            batch.len() == self.tiles(),
            "incomplete resident head recording"
        );
        control()?;
        Ok(PreparedHead {
            plan: self.clone(),
            device,
            input,
            output,
            execution: Execution::Resident(batch),
            stats,
        })
    }
}

enum Execution<'a> {
    Streamed(&'a dyn WeightSource),
    Resident(RecordedBatch),
}

/// A serialized execution binding. The owner must budget and serialize any
/// other use of the same device. The projection never exposes partial scores.
pub struct PreparedHead<'a> {
    plan: HeadPlan,
    device: &'a dyn ExecutionDevice,
    input: F32TensorView,
    output: F32TensorView,
    execution: Execution<'a>,
    stats: StreamStats,
}

impl PreparedHead<'_> {
    /// Original immutable checkpoint binding and geometry, also retained on replay.
    pub fn plan(&self) -> &HeadPlan {
        &self.plan
    }

    /// Cumulative tile progress, including preparation uploads and failed
    /// calls. A resident submission covers all tiles in one fence.
    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    /// Project a single final-normalized hidden row. Every call overwrites both
    /// private views, including after cancellation. No callback runs between a
    /// successful submit and its wait. Resident replay is one indivisible batch.
    /// Transport errors propagate unchanged; device quarantine still applies.
    pub fn project(
        &mut self,
        normalized: &[f32],
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        ensure!(
            normalized.len() == self.input.len() && normalized.iter().all(|x| x.is_finite()),
            "expected one finite normalized hidden row of width {}",
            self.input.len()
        );
        control()?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(self.output.len())
            .context("reserving output scores")?;
        scores.resize(self.output.len(), f32::NAN);
        self.device.write_f32(&self.input, normalized)?;
        control()?;
        // Detect skipped rows even if a previous projection returned valid scores.
        self.device.fill_f32(&self.output, f32::NAN)?;
        match &self.execution {
            Execution::Streamed(source) => {
                let rows = self.plan.geometry();
                rows.execute_rows(
                    self.device,
                    *source,
                    0..rows.rows(),
                    &self.input,
                    &self.output,
                    LinearMode::Overwrite,
                    &mut self.stats,
                    control,
                )?;
            }
            Execution::Resident(batch) => {
                control()?;
                let completed = self
                    .stats
                    .completed_tiles
                    .checked_add(batch.len() as u64)
                    .context("head tile counter overflow")?;
                self.stats.submission_attempts = self
                    .stats
                    .submission_attempts
                    .checked_add(1)
                    .context("head submission counter overflow")?;
                self.device.wait(&self.device.submit(batch)?)?;
                self.stats.completed_tiles = completed;
            }
        }
        control()?;
        self.device.read_f32_scratch(&self.output, &mut scores)?;
        ensure!(
            scores.iter().all(|x| x.is_finite()),
            "nonfinite or unwritten output score"
        );
        control()?;
        Ok(scores)
    }
}

#[cfg(test)]
mod tests;
