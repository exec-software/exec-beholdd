use super::*;
use beholdd_backend::execution::ExecutionError;

impl<'a> Run<'a, '_> {
    pub(super) fn tensor(&self, name: &str) -> Result<&'a GgufTensor> {
        self.model
            .encoder
            .get(name)
            .with_context(|| format!("missing recorded vision tensor {name}"))
    }

    pub(super) fn submit(&mut self, list: CommandList) -> Result<()> {
        (self.control)()?;
        let batch = self.device.record(&list)?;
        (self.control)()?;
        let submission = self.device.submit(&batch)?;
        self.device.wait(&submission)?;
        (self.control)()
    }

    pub(super) fn fill(&mut self, view: &F32TensorView, value: f32) -> Result<()> {
        self.staging[..view.len().min(SCAN)].fill(value);
        for start in (0..view.len()).step_by(SCAN) {
            (self.control)()?;
            let n = (view.len() - start).min(SCAN);
            self.device
                .write_f32(&view.view(start, n)?, &self.staging[..n])?;
        }
        Ok(())
    }

    pub(super) fn check(&mut self, view: &F32TensorView) -> Result<()> {
        for start in (0..view.len()).step_by(SCAN) {
            let mut cancelled = None;
            let check = self.device.check_finite(
                &mut self.checker,
                &view.view(start, (view.len() - start).min(SCAN))?,
                &mut || {
                    (self.control)().map_err(|err| {
                        cancelled = Some(err);
                        ExecutionError::Shape("interrupted vision scan".into())
                    })
                },
            );
            if let Some(err) = cancelled {
                return Err(err);
            }
            check?;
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
            for i in 0..input.len() / cols {
                let mut list = CommandList::new();
                list.linear(
                    &output.view(i * rows + start, count)?,
                    &input.view(i * cols, cols)?,
                    &prepared,
                    mode,
                )?;
                self.submit(list)?;
            }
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
