//! A prompt chunk shares packed tiles while its gate and up rows stay on the
//! device. Only the completed down projection crosses back to the host.

use super::*;
use crate::qwen3vl_body::FeedForwardStats;
use beholdd_backend::execution::{CommandList, ExecutionError, FiniteCheck};

const ACTIVATION_ELEMENTS: usize = 4096;

/// Keep three F32 views per token and one private poison/readback buffer.
/// The original input is dead after both projections and becomes the down
/// destination. Every view is local to this call, including on cancellation.
#[allow(clippy::too_many_arguments)]
pub(in crate::qwen3vl_body) fn feed_forward(
    gate: &Projection,
    up: &Projection,
    down: &Projection,
    device: &dyn ExecutionDevice,
    source: &dyn WeightSource,
    input: &[f32],
    output: &mut [f32],
    control: &mut dyn FnMut() -> Result<()>,
    stats: &mut StreamStats,
    checker: &mut FiniteCheck,
    progress: &mut FeedForwardStats,
) -> Result<()> {
    let dim = gate.cols();
    let ff = gate.rows();
    let tokens = PrefillChunkSize::new(input.len() / dim)?.tokens();
    ensure!(
        input.len() == tokens * dim
            && input.len() == output.len()
            && (up.cols(), up.rows()) == (dim, ff)
            && (down.cols(), down.rows()) == (ff, dim),
        "invalid resident Qwen3-VL FFN shape"
    );
    for matrix in [gate, up, down] {
        ensure!(
            matrix.checkpoint == source.checkpoint_id() && device.supports(matrix.kind()),
            "incompatible resident Qwen3-VL FFN matrix"
        );
    }
    ensure!(
        input.iter().all(|x| x.is_finite()),
        "nonfinite resident Qwen3-VL FFN input"
    );
    let check_width = device
        .finite_check_spec()
        .filter(|spec| spec.max_elements > 0)
        .context("resident Qwen3-VL FFN requires device finite checks")?
        .max_elements;
    let completed = progress
        .completed_rows
        .checked_add(tokens as u64)
        .context("FFN completed row counter overflow")?;
    control()?;
    let len = ff.max(output.len());
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(len)?;
    scratch.resize(len, f32::NAN);
    let mut hidden = Vec::new();
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    for rows in [&mut hidden, &mut gates, &mut ups] {
        rows.try_reserve_exact(tokens)?;
    }
    for row in input.chunks_exact(dim) {
        let (x, g) = gate.views(device, row, &scratch[..ff], control)?;
        control()?;
        let u = device.allocate_f32(ff)?.full_view();
        control()?;
        device.write_f32(&u, &scratch[..ff])?;
        hidden.push(x);
        gates.push(g);
        ups.push(u);
    }

    for (matrix, rows, phase) in [(gate, &gates, "gate"), (up, &ups, "up")] {
        project(matrix, device, source, &hidden, rows, stats, control)
            .with_context(|| format!("streaming resident FFN {phase}"))?;
        for row in rows {
            check_row(device, checker, row, check_width, control, progress)
                .with_context(|| format!("checking resident FFN {phase}"))?;
        }
    }
    for (g, u) in gates.iter().zip(&ups) {
        activate(device, g, u, control, progress)?;
        check_row(device, checker, g, check_width, control, progress)
            .context("checking resident FFN activation")?;
    }
    for row in &hidden {
        control()?;
        device.write_f32(row, &scratch[..dim])?;
    }
    project(down, device, source, &gates, &hidden, stats, control)
        .context("streaming resident FFN down")?;
    down.publish(
        device,
        &hidden,
        &mut scratch[..output.len()],
        output,
        control,
    )?;
    progress.completed_rows = completed;
    Ok(())
}

fn project(
    matrix: &Projection,
    device: &dyn ExecutionDevice,
    source: &dyn WeightSource,
    inputs: &[F32TensorView],
    outputs: &[F32TensorView],
    stats: &mut StreamStats,
    control: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let mut chunk = ChunkStreamStats::default();
    matrix.plan.execute_rows_chunk(
        device,
        source,
        0..matrix.rows(),
        inputs,
        outputs,
        LinearMode::Overwrite,
        stats,
        &mut chunk,
        control,
    )?;
    ensure!(
        chunk.completed_applications
            == (inputs.len() * matrix.rows().div_ceil(matrix.tile_rows())) as u64,
        "incomplete resident FFN projection"
    );
    Ok(())
}

pub(in crate::qwen3vl_body) fn check_row(
    device: &dyn ExecutionDevice,
    checker: &mut FiniteCheck,
    row: &F32TensorView,
    width: usize,
    control: &mut dyn FnMut() -> Result<()>,
    progress: &mut FeedForwardStats,
) -> Result<()> {
    for start in (0..row.len()).step_by(width) {
        let view = row.view(start, width.min(row.len() - start))?;
        let next = progress
            .finite_checks
            .checked_add(1)
            .context("FFN finite check counter overflow")?;
        // Keep the caller's original cancellation error across the backend's
        // typed control boundary, including its final post-status callback.
        let mut cancelled = None;
        let result = device.check_finite(checker, &view, &mut || {
            control().map_err(|error| {
                cancelled = Some(error);
                ExecutionError::Shape("resident FFN finite check interrupted".into())
            })
        });
        if let Some(error) = cancelled {
            return Err(error);
        }
        result?;
        progress.finite_checks = next;
    }
    Ok(())
}

pub(in crate::qwen3vl_body) fn activate(
    device: &dyn ExecutionDevice,
    gate: &F32TensorView,
    up: &F32TensorView,
    control: &mut dyn FnMut() -> Result<()>,
    progress: &mut FeedForwardStats,
) -> Result<()> {
    for start in (0..gate.len()).step_by(ACTIVATION_ELEMENTS) {
        let count = ACTIVATION_ELEMENTS.min(gate.len() - start);
        let next = progress
            .swiglu_dispatches
            .checked_add(1)
            .context("FFN SwiGLU counter overflow")?;
        control()?;
        {
            let mut commands = CommandList::new();
            commands.swiglu(&gate.view(start, count)?, &up.view(start, count)?, 0.0)?;
            let batch = device.record(&commands)?;
            control()?;
            let submission = device.submit(&batch)?;
            device.wait(&submission)?;
        }
        progress.swiglu_dispatches = next;
        control()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
