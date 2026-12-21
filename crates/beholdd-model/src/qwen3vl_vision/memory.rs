//! Live-buffer accounting for direct CPU image encoding.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;

use super::{
    patch::CHANNELS, Profile, Qwen3VlProjector, FFN, IMAGE_SIZE, MERGE, MERGED_WIDTH, PATCH, WIDTH,
};

/// Logical byte counts for one unpadded RGB8 still at the requested dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionMemory {
    working_set_bytes: u64,
    feature_bytes: u64,
    image_tokens: usize,
}

impl VisionMemory {
    /// Peak CPU data bytes, including input pixels, concurrent encoded weights,
    /// temporary buffers, retained features and decoded matvec scratch. Add any
    /// caches, metadata, allocator and process headroom separately.
    pub const fn working_set_bytes(&self) -> u64 {
        self.working_set_bytes
    }

    /// F32 bytes retained by the feature matrices after encoding. These
    /// are already included in the peak and remain live during text prefill.
    pub const fn feature_bytes(&self) -> u64 {
        self.feature_bytes
    }

    /// Number of merged cells (one image placeholder per cell).
    pub const fn image_tokens(&self) -> usize {
        self.image_tokens
    }
}

impl Qwen3VlProjector {
    /// Forecast [`Self::encode_rgb8`] on CPU with uncached weight reads.
    /// This inspects only the bound geometry and allocates no tensor storage.
    pub fn memory_plan(&self, width: usize, height: usize) -> Result<VisionMemory> {
        plan_for(self.profile, width, height, self.largest_tensor_bytes())
    }
}

pub(super) fn rgb8_bytes(width: usize, height: usize) -> Result<usize> {
    const ALIGNMENT: usize = PATCH * MERGE;
    ensure!(
        [width, height]
            .into_iter()
            .all(|side| (ALIGNMENT..=IMAGE_SIZE).contains(&side) && side.is_multiple_of(ALIGNMENT)),
        "Qwen3-VL RGB8 axes must be multiples of {ALIGNMENT} through {IMAGE_SIZE}"
    );
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(CHANNELS))
        .context("RGB8 image size overflow")
}

fn sum(bytes: &[u64]) -> Result<u64> {
    bytes
        .iter()
        .try_fold(0u64, |n, &b| n.checked_add(b))
        .context("vision working set overflows")
}

fn product(factors: &[usize]) -> Result<u64> {
    factors.iter().try_fold(1u64, |n, &factor| {
        n.checked_mul(u64::try_from(factor)?)
            .context("vision buffer size overflows")
    })
}

#[cfg(test)]
fn plan(width: usize, height: usize, largest_tensor: u64) -> Result<VisionMemory> {
    plan_for(Profile::Vl8, width, height, largest_tensor)
}

fn plan_for(
    profile: Profile,
    width: usize,
    height: usize,
    largest_tensor: u64,
) -> Result<VisionMemory> {
    let rgb = u64::try_from(rgb8_bytes(width, height)?)?;
    let patches = (width / PATCH)
        .checked_mul(height / PATCH)
        .context("vision patch count overflows")?;
    let image_tokens = patches / (MERGE * MERGE);
    let hidden = product(&[patches, WIDTH, size_of::<f32>()])?;
    let feature_bytes = product(&[image_tokens, profile.projection(), size_of::<f32>()])?;
    let retained = product(&[
        profile.taps().len(),
        image_tokens,
        profile.projection(),
        size_of::<f32>(),
    ])?;

    // In a late block any earlier mergers remain live. The up projection
    // keeps the normalized input and output beside the packed matrix and F32 bias.
    // Down has the same matrix size and a smaller bias. FFN > 3 * WIDTH, so
    // this also covers QKV and the one score row of bidirectional attention.
    let block = sum(&[
        hidden,
        product(&[patches, FFN, size_of::<f32>()])?,
        product(&[WIDTH, FFN, 2])?,
        product(&[FFN, size_of::<f32>()])?,
    ])?;

    // The largest tensor is the first merger's square projection. Both
    // its input and output have one patch grid's worth of floats. The second
    // projection releases the normalized input and produces narrower rows.
    // These peaks also dominate normalization, sparse position interpolation
    // and patch embedding, including its two simultaneous temporal filters.
    let merger = sum(&[
        hidden,
        hidden,
        largest_tensor,
        product(&[MERGED_WIDTH, size_of::<f32>()])?,
    ])?;

    // The residual grid stays alive across each block and all active mergers.
    let working_set_bytes = sum(&[
        rgb,
        retained,
        hidden,
        Cpu::MATVEC_SCRATCH_BYTES,
        block.max(merger),
    ])?;
    Ok(VisionMemory {
        working_set_bytes,
        feature_bytes: sum(&[retained, feature_bytes])?,
        image_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FC1_BYTES: u64 = 42_467_328;

    #[test]
    fn moe_features_are_one_matrix_without_deepstack() -> Result<()> {
        let plan = plan_for(Profile::Moe35, 64, 32, FC1_BYTES)?;
        assert_eq!(plan.image_tokens(), 2);
        assert_eq!(plan.feature_bytes(), 2 * 2048 * 4);
        assert_eq!(plan.working_set_bytes(), 42_708_992 - 3 * 2 * 4096 * 4);
        Ok(())
    }

    #[test]
    fn forecast_counts_pixels_retained_rows_and_the_live_merger() -> Result<()> {
        let one = plan(32, 32, FC1_BYTES)?;
        assert_eq!(one.image_tokens(), 1);
        assert_eq!(one.feature_bytes(), 4 * 4096 * 4);
        // RGB, three retained outputs, three live grids, matrix, bias and scratch.
        assert_eq!(
            one.working_set_bytes(),
            3072 + 3 * 16384 + 3 * 18432 + FC1_BYTES + 18432 + Cpu::MATVEC_SCRATCH_BYTES
        );
        let wide = plan(64, 32, FC1_BYTES)?;
        assert_eq!(wide, plan(32, 64, FC1_BYTES)?);
        assert_eq!(wide.image_tokens(), 2);
        assert_eq!(wide.feature_bytes(), 2 * one.feature_bytes());
        assert_eq!(wide.working_set_bytes(), 42_708_992);
        let max = plan(768, 768, FC1_BYTES)?;
        assert_eq!(max.image_tokens(), 576);
        assert_eq!(max.feature_bytes(), 37_748_736);
        assert_eq!(max.working_set_bytes(), 104_425_472);
        Ok(())
    }

    #[test]
    fn forecast_rejects_invalid_axes_and_arithmetic_overflow() {
        for side in [0, 1, 16, 31, 33, 48, 767, 769, 800, usize::MAX] {
            assert!(plan(32, side, FC1_BYTES).is_err());
            assert!(plan(side, 32, FC1_BYTES).is_err());
        }
        assert!(plan(32, 32, u64::MAX).is_err());
        assert!(product(&[usize::MAX, usize::MAX, 16]).is_err());
    }
}
