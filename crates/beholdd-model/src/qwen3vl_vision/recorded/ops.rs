use super::*;
use crate::execution::{check_finite, execute_once};
use beholdd_backend::execution::{ExecutionRequest, PreparedWeight};

// Preserve the cancellation interval even if the backend can fill the
// entire activation in a single operation.
fn fill_scans(
    device: &dyn ExecutionDevice,
    view: &F32TensorView,
    value: f32,
    control: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    for start in (0..view.len()).step_by(SCAN) {
        control()?;
        let n = (view.len() - start).min(SCAN);
        device.fill_f32(&view.view(start, n)?, value)?;
    }
    Ok(())
}

impl<'a> Run<'a, '_> {
    pub(super) fn tensor(&self, name: &str) -> Result<&'a GgufTensor> {
        self.model
            .encoder
            .get(name)
            .with_context(|| format!("missing recorded vision tensor {name}"))
    }

    pub(super) fn submit(&mut self, list: CommandList) -> Result<()> {
        (self.control)()?;
        execute_once(self.device, ExecutionRequest::Commands(&list), self.control)?;
        (self.control)()
    }

    pub(super) fn fill(&mut self, view: &F32TensorView, value: f32) -> Result<()> {
        fill_scans(self.device, view, value, self.control)
    }

    pub(super) fn check(&mut self, view: &F32TensorView) -> Result<()> {
        for start in (0..view.len()).step_by(SCAN) {
            check_finite(
                self.device,
                &mut self.checker,
                &view.view(start, (view.len() - start).min(SCAN))?,
                self.control,
            )?;
        }
        Ok(())
    }

    pub(super) fn vector(
        &mut self,
        t: &GgufTensor,
        offset: usize,
        dst: &F32TensorView,
        access: WeightAccess,
    ) -> Result<()> {
        (self.control)()?;
        let n = dst.len();
        ensure!(
            t.kind().0 == F32 && n <= PARAMS,
            "invalid recorded vision vector"
        );
        let bytes = t
            .locator()
            .range((4 * offset) as u64..(4 * (offset + n)) as u64)?;
        let data = self.source.load_range(&bytes, access)?;
        ensure!(data.bytes().len() == n * 4, "short vision vector");
        let values = &mut self.staging[..n];
        for (x, b) in values.iter_mut().zip(data.bytes().as_chunks::<4>().0) {
            *x = f32::from_le_bytes(*b);
        }
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite vision vector"
        );
        (self.control)()?;
        self.device.write_f32(dst, values)?;
        Ok(())
    }

    pub(super) fn add(
        &mut self,
        dst: &F32TensorView,
        src: &F32TensorView,
        scale: f32,
    ) -> Result<()> {
        ensure!(dst.len() == src.len(), "recorded residual length mismatch");
        for off in (0..dst.len()).step_by(ADD) {
            let len = ADD.min(dst.len() - off);
            let mut list = CommandList::new();
            list.scaled_add(&dst.view(off, len)?, &src.view(off, len)?, scale)?;
            self.submit(list)?;
        }
        Ok(())
    }

    pub(super) fn add_rows(&mut self, dst: &F32TensorView, bias: &F32TensorView) -> Result<()> {
        ensure!(
            !bias.is_empty() && dst.len().is_multiple_of(bias.len()),
            "invalid vision bias shape"
        );
        for offset in (0..dst.len()).step_by(bias.len()) {
            self.add(&dst.view(offset, bias.len())?, bias, 1.)?;
        }
        Ok(())
    }

    pub(super) fn norm(
        &mut self,
        name: &str,
        src: &F32TensorView,
        dst: &F32TensorView,
        width: usize,
    ) -> Result<()> {
        ensure!(
            src.len() == dst.len() && src.len().is_multiple_of(width),
            "invalid vision norm shape"
        );
        let affine = self.arena.params.view(0, 2 * width)?;
        for (part, suffix) in ["weight", "bias"].into_iter().enumerate() {
            self.vector(
                self.tensor(&format!("{name}.{suffix}"))?,
                0,
                &affine.view(part * width, width)?,
                WeightAccess::Cyclic,
            )?;
        }
        self.fill(dst, f32::NAN)?;
        for off in (0..src.len()).step_by(width) {
            let mut list = CommandList::new();
            list.vision_layer_norm(&dst.view(off, width)?, &src.view(off, width)?, &affine)?;
            self.submit(list)?;
        }
        self.check(dst)
    }

    pub(super) fn gelu(&mut self, row: &F32TensorView, width: usize, kind: Gelu) -> Result<()> {
        ensure!(row.len().is_multiple_of(width), "invalid GELU width");
        for offset in (0..row.len()).step_by(width) {
            let mut list = CommandList::new();
            list.gelu(&row.view(offset, width)?, kind)?;
            self.submit(list)?;
        }
        self.check(row)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn matrix(
        &mut self,
        t: &GgufTensor,
        first: usize,
        cols: usize,
        rows: usize,
        input: &F32TensorView,
        output: &F32TensorView,
        mode: LinearMode,
    ) -> Result<()> {
        ensure!(
            t.kind().0 == F16
                && input.len().is_multiple_of(cols)
                && input.len() / cols * rows == output.len(),
            "invalid recorded vision matrix"
        );
        if matches!(mode, LinearMode::Overwrite) {
            self.fill(output, f32::NAN)?;
        }
        for start in (0..rows).step_by(TILE) {
            let count = (rows - start).min(TILE);
            let begin = ((first + start) * cols * 2) as u64;
            let len = count * cols * 2;
            let range = t.locator().range(begin..begin + len as u64)?;
            (self.control)()?;
            let prepared = {
                let bytes = self.source.load_range(&range, WeightAccess::Cyclic)?;
                ensure!(bytes.bytes().len() == len, "short vision matrix tile");
                (self.control)()?;
                let encoded = self.device.upload_weight(&Weight {
                    kind: t.kind(),
                    rows: count,
                    cols,
                    bytes: bytes.bytes(),
                })?;
                self.device.prepare_weight(&encoded)?
            };
            submit_tile(
                self.device,
                &prepared,
                input,
                output,
                rows,
                start,
                mode,
                self.batch_rows,
                self.control,
            )?;
        }
        Ok(())
    }

    pub(super) fn linear(
        &mut self,
        name: &str,
        input: &F32TensorView,
        output: &F32TensorView,
        cols: usize,
        rows: usize,
    ) -> Result<()> {
        self.matrix(
            self.tensor(&format!("{name}.weight"))?,
            0,
            cols,
            rows,
            input,
            output,
            LinearMode::Overwrite,
        )?;
        let bias = self.arena.params.view(0, rows)?;
        self.vector(
            self.tensor(&format!("{name}.bias"))?,
            0,
            &bias,
            WeightAccess::Cyclic,
        )?;
        self.add_rows(output, &bias)?;
        self.check(output)
    }
}

// The output stride is the full matrix height, including rows outside
// this tile. Keep the temporary row views on the stack.
#[allow(clippy::too_many_arguments)]
fn submit_tile(
    device: &dyn ExecutionDevice,
    weight: &PreparedWeight,
    input: &F32TensorView,
    output: &F32TensorView,
    stride: usize,
    start: usize,
    mode: LinearMode,
    batch_rows: bool,
    control: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let positions = input.len() / weight.cols();
    let grouped = batch_rows && matches!(mode, LinearMode::Overwrite);
    let x = |r: usize| input.view(r * weight.cols(), weight.cols());
    let y = |r: usize| output.view(r * stride + start, weight.rows());
    let mut i = 0;
    while i < positions {
        let width = if grouped && positions - i >= 4 {
            4
        } else if grouped && positions - i >= 2 {
            2
        } else {
            1
        };
        // Poll before creating views, before committing the entire group
        // (inside execute_once), and after its fence.
        control()?;
        let mut group = |inputs: &[F32TensorView], outputs: &[F32TensorView]| {
            execute_once(
                device,
                ExecutionRequest::IndependentLinearRows {
                    weight,
                    inputs,
                    outputs,
                },
                control,
            )
        };
        match width {
            4 => group(
                &[x(i)?, x(i + 1)?, x(i + 2)?, x(i + 3)?],
                &[y(i)?, y(i + 1)?, y(i + 2)?, y(i + 3)?],
            ),
            2 => group(&[x(i)?, x(i + 1)?], &[y(i)?, y(i + 1)?]),
            _ => execute_once(
                device,
                ExecutionRequest::Linear {
                    output: &y(i)?,
                    input: &x(i)?,
                    weight,
                    mode,
                },
                control,
            ),
        }?;
        control()?;
        i += width;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use beholdd_backend::execution::CpuExecutionDevice;

    #[test]
    fn cancelled_fill_stops_before_the_scan_tail() -> Result<()> {
        let device = CpuExecutionDevice::new();
        let storage = device.allocate_f32(SCAN + 3)?.full_view();
        let view = storage.view(1, SCAN + 1)?;
        let mut polls = 0;
        let error = fill_scans(&device, &view, f32::NAN, &mut || {
            polls += 1;
            ensure!(polls != 2, "cancel fill");
            Ok(())
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "cancel fill");
        let mut tail = [0.; 3];
        device.read_f32(&storage.view(SCAN, 3)?, &mut tail)?;
        assert!(tail[0].is_nan());
        assert_eq!(tail[1..], [0., 0.]);
        fill_scans(&device, &view, f32::NAN, &mut || Ok(()))?;
        device.read_f32(&storage.view(SCAN, 3)?, &mut tail)?;
        assert!(tail[0].is_nan() && tail[1].is_nan());
        assert_eq!(tail[2], 0.);
        Ok(())
    }

    #[test]
    fn f16_rows_respect_the_tile_stride_tail_and_temporal_accumulation() -> Result<()> {
        let device = CpuExecutionDevice::new();
        // Two rows of a larger matrix, [1, -1] and [2, 1].
        let bytes: Vec<_> = [0x3c00u16, 0xbc00, 0x4000, 0x3c00]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let encoded = device.upload_weight(&Weight {
            kind: GgmlType(F16),
            rows: 2,
            cols: 2,
            bytes: &bytes,
        })?;
        let weight = device.prepare_weight(&encoded)?;
        let values: Vec<_> = (1..=7).flat_map(|i| [i as f32, -2.]).collect();
        let input = device.upload_f32(&values)?.full_view();
        let output = device.upload_f32(&[-99.; 28])?.full_view();
        for (mode, grouped, groups, factor) in [
            (LinearMode::Overwrite, false, 7, 1.),
            (LinearMode::Overwrite, true, 3, 1.),
            (LinearMode::ScaledAdd { scale: 1. }, true, 7, 2.),
        ] {
            if matches!(mode, LinearMode::Overwrite) {
                device.write_f32(&output, &[-99.; 28])?;
            }
            let mut polls = 0;
            submit_tile(
                &device,
                &weight,
                &input,
                &output,
                4,
                1,
                mode,
                grouped,
                &mut || {
                    polls += 1;
                    Ok(())
                },
            )?;
            assert_eq!(polls, 3 * groups);
            let mut result = [-1.; 28];
            device.read_f32(&output, &mut result)?;
            for (i, row) in result.chunks_exact(4).enumerate() {
                let x = (i + 1) as f32;
                assert_eq!(row, [-99., factor * (x + 2.), factor * (2. * x - 2.), -99.]);
            }
        }
        Ok(())
    }

    #[test]
    fn cancellation_only_publishes_fenced_vision_groups_and_tail() -> Result<()> {
        let device = CpuExecutionDevice::new();
        let weight = device.prepare_weight(&device.upload_weight(&Weight {
            kind: GgmlType(F16),
            rows: 1,
            cols: 1,
            bytes: &0x3c00u16.to_le_bytes(),
        })?)?;
        let values = [1., 2., 3., 4., 5., 6., 7.];
        let input = device.upload_f32(&values)?.full_view();
        // Stop at every poll: before recording, before submission, after
        // the fence. Seven positions must execute as 4 + 2 + 1.
        for (stop, done) in [0, 0, 4, 4, 4, 6, 6, 6, 7].into_iter().enumerate() {
            let output = device.upload_f32(&[-1.; 7])?.full_view();
            let mut polls = 0;
            let error = submit_tile(
                &device,
                &weight,
                &input,
                &output,
                1,
                0,
                LinearMode::Overwrite,
                true,
                &mut || {
                    polls += 1;
                    ensure!(polls != stop + 1, "cancelled vision tile");
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(error.to_string(), "cancelled vision tile");
            assert_eq!(polls, stop + 1);
            let mut result = [0.; 7];
            device.read_f32(&output, &mut result)?;
            let mut expected = [-1.; 7];
            expected[..done].copy_from_slice(&values[..done]);
            assert_eq!(result, expected);
        }
        Ok(())
    }
}
