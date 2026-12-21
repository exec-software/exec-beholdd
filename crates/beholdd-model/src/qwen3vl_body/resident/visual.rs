//! DeepStack taps enter after the first three complete language blocks.
//! The FFN no longer needs the normalized row, so it can hold an image
//! residual until the add retires. Adjacent text rows are never rewritten.

use super::*;

impl Run<'_> {
    // Return true only when this position has replaced a packed lookup.
    pub(super) fn upload_image_row(
        &mut self,
        absolute: usize,
        dst: &F32TensorView,
    ) -> Result<bool> {
        let Some(values) = self.visual.and_then(|v| v.merged_row(absolute)) else {
            return Ok(false);
        };
        (self.poll)()?;
        self.device.write_f32(dst, values)?;
        Ok(true)
    }

    pub(super) fn deepstack(&mut self, layer: usize, start: usize, rows: usize) -> Result<()> {
        let Some(visual) = self.visual else {
            return Ok(());
        };
        let dim = self.shape.dim;
        for row in 0..rows {
            let Some(delta) = visual.residual_row(layer, start + row) else {
                continue;
            };
            let scratch = self.scratch.norm.view(0, dim)?;
            let output = self.scratch.hidden.view(row * dim, dim)?;
            (self.poll)()?;
            self.device.write_f32(&scratch, delta)?;
            let mut commands = CommandList::new();
            commands.scaled_add(&output, &scratch, 1.)?;
            self.submit(&commands)?;
            // A finite hidden row and a finite residual can still overflow.
            self.check(&output)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
