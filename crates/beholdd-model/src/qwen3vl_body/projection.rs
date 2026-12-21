//! Stream one language projection into an explicitly supplied device. The
//! body binder checks the exact role and shape of each matrix. This primitive
//! bounds all allocations and publishes only complete, finite output rows.

pub(super) mod ffn;
pub(super) use ffn::feed_forward;

use anyhow::{ensure, Context, Result};
use beholdd_backend::execution::{ExecutionDevice, F32TensorView, LinearMode};
use beholdd_format::{CheckpointId, GgmlType, GgufTensor};
use beholdd_memory::WeightSource;

use crate::qwen35::{
    recorded_weights::{ChunkStreamStats, PackedRowPlan, PrefillChunkSize, StreamStats},
    weights::ReadLimits,
};

const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};

#[derive(Debug, Clone)]
pub(super) struct Projection {
    pub(super) plan: PackedRowPlan,
    checkpoint: CheckpointId,
    kind: GgmlType,
}

impl Projection {
    pub(super) fn bind(tensor: &GgufTensor) -> Result<Self> {
        let plan = PackedRowPlan::new_qwen3vl(tensor, LIMITS)?;
        // Gate/up and down reach opposite extremes. They never require
        // two FFN-width vectors simultaneously in a single projection.
        ensure!(
            plan.cols() <= 12_288 && plan.rows() <= 12_288 && plan.cols() + plan.rows() <= 16_384,
            "projection exceeds the Qwen3-VL body dimensions"
        );
        Ok(Self {
            plan,
            checkpoint: tensor.checkpoint_id(),
            kind: tensor.kind(),
        })
    }

    pub(super) fn kind(&self) -> GgmlType {
        self.kind
    }

    pub(super) fn rows(&self) -> usize {
        self.plan.rows()
    }

    pub(super) fn cols(&self) -> usize {
        self.plan.cols()
    }

    pub(super) fn tile_rows(&self) -> usize {
        self.plan.tile_rows()
    }

    pub(super) fn peak_read_bytes(&self) -> usize {
        self.plan.peak_read_bytes()
    }

    fn scratch(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        tokens: usize,
        input: &[f32],
        output: &[f32],
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        // tokens is one, two or four. Both dimensions are capped at bind time.
        ensure!(
            input.len() == tokens * self.cols() && output.len() == tokens * self.rows(),
            "Qwen3-VL projection shape mismatch"
        );
        ensure!(
            source.checkpoint_id() == self.checkpoint,
            "Qwen3-VL projection belongs to a different checkpoint"
        );
        ensure!(
            device.supports(self.kind()),
            "{} refuses Qwen3-VL {} projection",
            device.name(),
            self.kind().name()
        );
        ensure!(
            input.iter().all(|x| x.is_finite()),
            "nonfinite Qwen3-VL projection input"
        );
        control()?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(output.len())
            .context("reserving private Qwen3-VL projection output")?;
        scratch.resize(output.len(), f32::NAN);
        Ok(scratch)
    }

    fn views(
        &self,
        device: &dyn ExecutionDevice,
        input: &[f32],
        poison: &[f32],
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(F32TensorView, F32TensorView)> {
        control()?;
        let x = device.allocate_f32(self.cols())?.full_view();
        control()?;
        let y = device.allocate_f32(self.rows())?.full_view();
        control()?;
        device.write_f32(&x, input)?;
        control()?;
        // Poison the entire device destination, including every tail tile.
        device.write_f32(&y, poison)?;
        Ok((x, y))
    }

    fn publish(
        &self,
        device: &dyn ExecutionDevice,
        views: &[F32TensorView],
        scratch: &mut [f32],
        output: &mut [f32],
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        for (view, row) in views.iter().zip(scratch.chunks_exact_mut(self.rows())) {
            control()?;
            device.read_f32(view, row)?;
        }
        ensure!(
            scratch.iter().all(|x| x.is_finite()),
            "nonfinite or unwritten Qwen3-VL projection output"
        );
        control()?;
        output.copy_from_slice(scratch);
        Ok(())
    }

    /// At most two F32 device vectors, one packed tile, one fenced command,
    /// and one private host output row. An incomplete operation can advance
    /// the stream counters but never writes the caller's destination.
    pub(super) fn project(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        input: &[f32],
        output: &mut [f32],
        control: &mut dyn FnMut() -> Result<()>,
        stats: &mut StreamStats,
    ) -> Result<()> {
        let mut scratch = self.scratch(device, source, 1, input, output, control)?;
        let (x, y) = self.views(device, input, &scratch, control)?;
        self.plan.execute_rows(
            device,
            source,
            0..self.rows(),
            &x,
            &y,
            LinearMode::Overwrite,
            stats,
            control,
        )?;
        self.publish(device, &[y], &mut scratch, output, control)
    }

    /// Apply each uploaded tile to one, two or four contiguous token rows.
    /// Only the current tile is live. The entire chunk is validated before
    /// allocating any view and is copied to the host destination atomically
    /// with respect to errors and cancellation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_chunk(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        input: &[f32],
        output: &mut [f32],
        control: &mut dyn FnMut() -> Result<()>,
        stats: &mut StreamStats,
        chunk_stats: &mut ChunkStreamStats,
    ) -> Result<()> {
        let tokens = PrefillChunkSize::new(input.len() / self.cols())?.tokens();
        let mut scratch = self.scratch(device, source, tokens, input, output, control)?;
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        inputs.try_reserve_exact(tokens)?;
        outputs.try_reserve_exact(tokens)?;
        for row in input.chunks_exact(self.cols()) {
            let (x, y) = self.views(device, row, &scratch[..self.rows()], control)?;
            inputs.push(x);
            outputs.push(y);
        }
        self.plan.execute_rows_chunk(
            device,
            source,
            0..self.rows(),
            &inputs,
            &outputs,
            LinearMode::Overwrite,
            stats,
            chunk_stats,
            control,
        )?;
        self.publish(device, &outputs, &mut scratch, output, control)
    }
}

#[cfg(test)]
mod tests;
