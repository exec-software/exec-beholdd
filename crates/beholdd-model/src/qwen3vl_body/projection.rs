//! Stream one language projection into an explicitly supplied device. The
//! body binder checks the exact role and shape of each matrix. This primitive
//! bounds all allocations and publishes only a complete, finite output row.

use anyhow::{ensure, Context, Result};
use beholdd_backend::execution::{ExecutionDevice, LinearMode};
use beholdd_format::{CheckpointId, GgmlType, GgufTensor};
use beholdd_memory::WeightSource;

use crate::qwen35::{
    recorded_weights::{PackedRowPlan, StreamStats},
    weights::ReadLimits,
};

const LIMITS: ReadLimits = ReadLimits {
    encoded_bytes: 4 << 20,
    decoded_bytes: 8 << 20,
    tile_rows: 512,
};

#[derive(Debug, Clone)]
pub(super) struct Projection {
    plan: PackedRowPlan,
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
        ensure!(
            input.len() == self.cols() && output.len() == self.rows(),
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
            .try_reserve_exact(self.rows())
            .context("reserving private Qwen3-VL projection output")?;
        scratch.resize(self.rows(), f32::NAN);
        let x = device.allocate_f32(self.cols())?.full_view();
        control()?;
        let y = device.allocate_f32(self.rows())?.full_view();
        control()?;
        device.write_f32(&x, input)?;
        control()?;
        // Poison the entire device destination, including every tail tile.
        device.write_f32(&y, &scratch)?;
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
        control()?;
        device.read_f32(&y, &mut scratch)?;
        ensure!(
            scratch.iter().all(|x| x.is_finite()),
            "nonfinite or unwritten Qwen3-VL projection output"
        );
        control()?;
        output.copy_from_slice(&scratch);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
