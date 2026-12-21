//! The 35B projector shares patch, position, full attention and merger
//! operators with Qwen3-VL, but has no DeepStack and a 2048-wide final output.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::{CheckpointId, Gguf};
use beholdd_memory::WeightSource;

use super::{Qwen36Model, WIDTH};
use crate::qwen3vl_vision::{encoder::VisionFeatures, Qwen3VlProjector, VisionMemory};

/// Paired F32-patch/BF16 Qwen3.6-35B-A3B visual encoder.
#[derive(Debug)]
pub struct Qwen36Projector(Qwen3VlProjector);

/// Language-model-specific features, available only from a validated projector.
#[derive(Debug)]
pub struct Qwen36Features(VisionFeatures);

impl Qwen36Features {
    /// One 2,048-component row per merged cell, in raster order.
    pub fn merged(&self) -> &[f32] {
        self.0.merged()
    }
    /// Width of the merged cell grid.
    pub fn grid_width(&self) -> usize {
        self.0.grid_width()
    }
    /// Height of the merged cell grid.
    pub fn grid_height(&self) -> usize {
        self.0.grid_height()
    }
    /// The paired language checkpoint identity.
    pub fn text_checkpoint_id(&self) -> CheckpointId {
        self.0.text_checkpoint_id()
    }
}

impl Qwen36Projector {
    /// Validate all 334 tensors and the exact visual profile against the language model.
    pub fn bind(projector: &Gguf, text: &Qwen36Model) -> Result<Self> {
        Ok(Self(Qwen3VlProjector::bind_qwen36(projector, text)?))
    }
    /// Identity required of the projector weight source.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.0.checkpoint_id()
    }
    /// Forecast one uncached CPU encode including its retained output.
    pub fn memory_plan(&self, width: usize, height: usize) -> Result<VisionMemory> {
        self.0.memory_plan(width, height)
    }
    /// Project one tightly packed, upright 8-bit RGB image on a 32-pixel grid.
    pub fn encode_rgb8(
        &self,
        device: &Cpu,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut (dyn FnMut() -> Result<()> + Send + '_),
    ) -> Result<Qwen36Features> {
        Ok(Qwen36Features(self.0.encode_rgb8(
            device, source, width, height, rgb, control,
        )?))
    }

    /// Diagnostic variant of [Self::encode_rgb8]. After both residual updates
    /// in each block, the observer receives the zero-based block index and
    /// borrowed 1,152-wide patch rows in 2×2 merge order. An observer error
    /// aborts encoding before the next block or merger. The caller must budget
    /// any storage retained by the observer separately from [Self::memory_plan].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rgb8_observed(
        &self,
        device: &Cpu,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut (dyn FnMut() -> Result<()> + Send + '_),
        observe: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<Qwen36Features> {
        Ok(Qwen36Features(self.0.encode_rgb8_observed(
            device, source, width, height, rgb, control, observe,
        )?))
    }
}

/// Reserved image, video and audio IDs. Only one renderer-owned still-image span is accepted.
pub fn is_media(id: u32) -> bool {
    matches!(id, 248_053..=248_057 | 248_070..=248_076)
}

#[derive(Debug, Default)]
pub(super) struct Layout<'a> {
    first: usize,
    end: usize,
    width: usize,
    compression: usize,
    rows: &'a [f32],
}

impl<'a> Layout<'a> {
    pub(super) fn new(
        identity: CheckpointId,
        tokens: &[u32],
        image: Option<&'a Qwen36Features>,
    ) -> Result<Self> {
        if let Some(image) = image {
            ensure!(
                image.text_checkpoint_id() == identity,
                "Qwen3.6 image belongs to another checkpoint"
            );
            Self::place(
                tokens,
                image.grid_width(),
                image.grid_height(),
                image.merged(),
            )
        } else {
            ensure!(
                !tokens.iter().copied().any(is_media),
                "Qwen3.6 text cannot supply media controls"
            );
            Ok(Self::default())
        }
    }
    fn place(tokens: &[u32], width: usize, height: usize, rows: &'a [f32]) -> Result<Self> {
        ensure!(
            (1..=24).contains(&width) && (1..=24).contains(&height),
            "invalid Qwen3.6 image geometry"
        );
        let count = width * height;
        ensure!(
            rows.len() == count * WIDTH,
            "invalid Qwen3.6 image feature width"
        );
        super::finite(rows)?;
        let start = tokens
            .iter()
            .position(|&id| is_media(id))
            .context("missing image span")?;
        let first = start + 1;
        let end = first + count;
        ensure!(
            tokens[start] == 248053
                && tokens.get(end) == Some(&248054)
                && tokens[first..end].iter().all(|&id| id == 248056)
                && !tokens[end + 1..].iter().copied().any(is_media),
            "expected exactly one Qwen3.6 image span"
        );
        Ok(Self {
            first,
            end,
            width,
            compression: count - width.max(height),
            rows,
        })
    }
    pub(super) fn embedding(&self, pos: usize) -> Option<&'a [f32]> {
        if !(self.first..self.end).contains(&pos) {
            return None;
        }
        let start = (pos - self.first) * WIDTH;
        Some(&self.rows[start..start + WIDTH])
    }
    pub(super) fn axes(&self, pos: usize) -> [usize; 3] {
        if pos < self.first {
            [pos; 3]
        } else if pos < self.end {
            let cell = pos - self.first;
            [
                self.first,
                self.first + cell / self.width,
                self.first + cell % self.width,
            ]
        } else {
            [pos - self.compression; 3]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_position_and_continuation_are_independent_of_kv_length() -> Result<()> {
        let tokens = [
            1, 248053, 248056, 248056, 248056, 248056, 248056, 248056, 248054, 0,
        ];
        let rows: Vec<_> = (0..6 * WIDTH).map(|i| i as f32).collect();
        let map = Layout::place(&tokens, 3, 2, &rows)?;
        assert_eq!(map.axes(1), [1; 3]);
        assert_eq!(map.axes(4), [2, 2, 4]);
        assert_eq!(map.axes(5), [2, 3, 2]);
        assert_eq!(map.axes(8), [5; 3]);
        assert_eq!(map.axes(10), [7; 3]);
        assert_eq!(map.embedding(5).unwrap()[0], (3 * WIDTH) as f32);
        assert_eq!(map.embedding(8), None);
        assert_eq!(Layout::default().axes(10), [10; 3]);
        for index in [0, 1, 3, 8, 9] {
            let mut invalid = tokens;
            invalid[index] = 248057;
            assert!(Layout::place(&invalid, 3, 2, &rows).is_err());
        }
        assert!(Layout::place(&tokens, 3, 2, &rows[1..]).is_err());
        Ok(())
    }
}
