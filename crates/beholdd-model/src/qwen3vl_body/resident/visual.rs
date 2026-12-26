//! A single prompt layout drives host and device image inputs. The merged
//! rows replace embeddings. DeepStack taps enter after language blocks 0–2.
use super::*;

pub(super) enum ImageInput<'a> {
    Host(&'a VisionFeatures),
    Device(&'a ResidentVisionFeatures),
}

pub(super) enum DecoderImage<'a> {
    Host(VisualPrompt<'a>),
    Device {
        layout: VisualLayout,
        features: &'a ResidentVisionFeatures,
    },
}

impl<'a> ImageInput<'a> {
    pub(super) fn bind(
        self,
        model: &QwenModel,
        prompt: &[u32],
        device: &dyn ExecutionDevice,
    ) -> Result<DecoderImage<'a>> {
        match self {
            Self::Host(features) => Ok(DecoderImage::Host(model.image_prompt(prompt, features)?)),
            Self::Device(features) => {
                model.validate_image_checkpoint(features.text_checkpoint_id())?;
                DecoderImage::resident(device, prompt, model.config().dim(), features)
            }
        }
    }
}

impl<'a> DecoderImage<'a> {
    fn resident(
        device: &dyn ExecutionDevice,
        prompt: &[u32],
        dim: usize,
        features: &'a ResidentVisionFeatures,
    ) -> Result<Self> {
        let layout = VisualLayout::new(prompt, features.grid_width(), features.grid_height(), dim)?;
        // Only the encoder can construct these views. It already checked
        // finiteness before publishing them, so binding needs no readback.
        for view in std::iter::once(features.merged()).chain(features.deepstack()) {
            ensure!(
                view.len() == layout.feature_len(),
                "resident image feature shape mismatch"
            );
            ensure!(
                device.owns_view(view),
                "resident image belongs to another execution device"
            );
        }
        Ok(Self::Device { layout, features })
    }

    pub(super) fn layout(&self) -> &VisualLayout {
        match self {
            Self::Host(image) => &image.layout,
            Self::Device { layout, .. } => layout,
        }
    }
}

impl Run<'_> {
    // Return true only when this position has replaced a packed lookup.
    pub(super) fn upload_image_row(
        &mut self,
        absolute: usize,
        dst: &F32TensorView,
    ) -> Result<bool> {
        let Some(image) = self.visual else {
            return Ok(false);
        };
        match image {
            DecoderImage::Host(host) => {
                let Some(values) = host.merged_row(absolute) else {
                    return Ok(false);
                };
                (self.poll)()?;
                self.device.write_f32(dst, values)?;
            }
            DecoderImage::Device { layout, features } => {
                let Some(range) = layout.row_range(absolute) else {
                    return Ok(false);
                };
                let src = features.merged().view(range.start, range.len())?;
                let mut commands = CommandList::new();
                commands.copy_f32(dst, &src)?;
                self.submit(&commands)?;
            }
        }
        Ok(true)
    }

    pub(super) fn deepstack(&mut self, layer: usize, start: usize, rows: usize) -> Result<()> {
        let Some(visual) = self.visual else {
            return Ok(());
        };
        if layer >= 3 {
            return Ok(());
        }
        let dim = self.shape.dim;
        for row in 0..rows {
            let absolute = start + row;
            let delta = match visual {
                DecoderImage::Host(host) => {
                    let Some(values) = host.residual_row(layer, absolute) else {
                        continue;
                    };
                    // The completed feed-forward block has released its normalized row.
                    let scratch = self.scratch.norm.view(0, dim)?;
                    (self.poll)()?;
                    self.device.write_f32(&scratch, values)?;
                    scratch
                }
                DecoderImage::Device { layout, features } => {
                    let Some(range) = layout.row_range(absolute) else {
                        continue;
                    };
                    features.deepstack()[layer].view(range.start, range.len())?
                }
            };
            let output = self.scratch.hidden.view(row * dim, dim)?;
            let mut commands = CommandList::new();
            commands.scaled_add(&output, &delta, 1.)?;
            self.submit(&commands)?;
            // A finite hidden row and a finite residual can still overflow.
            self.check(&output)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
