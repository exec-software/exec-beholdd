//! Single-image Qwen3-VL prefill and rotary coordinates. KV cache indices
//! still count every token, including all placeholder rows.

use std::ops::Range;

use anyhow::{ensure, Context, Result};

use super::{QwenArchitecture, VISION_START};
use crate::qwen3vl_vision::encoder::VisionFeatures;

const VISION_END: u32 = VISION_START + 1;
const IMAGE_PAD: u32 = VISION_START + 3;

/// Geometry is independent of whether the four feature matrices live on
/// the host or the execution device. Validate exactly once per request.
#[derive(Debug)]
pub(crate) struct VisualLayout {
    first: usize,
    end: usize,
    width: usize,
    compression: usize,
    dim: usize,
    hidden_len: usize,
    feature_span: Range<usize>,
}

impl VisualLayout {
    pub(crate) fn new(tokens: &[u32], width: usize, height: usize, dim: usize) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && dim > 0,
            "empty image feature geometry"
        );
        let count = width.checked_mul(height).context("image grid overflows")?;
        let hidden_len = tokens
            .len()
            .checked_mul(dim)
            .context("prompt hidden size overflows")?;
        let visual = |&id: &u32| QwenArchitecture::Qwen3VlText.is_media_token(id);
        let start = tokens
            .iter()
            .position(visual)
            .context("missing image span")?;
        ensure!(
            tokens[start] == VISION_START,
            "unexpected visual token before image"
        );
        let first = start + 1;
        let end = first.checked_add(count).context("image span overflows")?;
        ensure!(
            tokens.get(end) == Some(&VISION_END)
                && tokens[first..end].iter().all(|&id| id == IMAGE_PAD)
                && !tokens[end + 1..].iter().any(visual),
            "expected one image span with {count} contiguous image placeholders"
        );
        // Both endpoints fit because the checked full hidden size includes
        // both delimiters. Only the placeholders receive visual features.
        let feature_span = first * dim..end * dim;
        Ok(Self {
            first,
            end,
            width,
            compression: count - width.max(height),
            dim,
            hidden_len,
            feature_span,
        })
    }

    pub(crate) fn feature_len(&self) -> usize {
        self.feature_span.len()
    }

    pub(super) fn contains(&self, position: usize) -> bool {
        (self.first..self.end).contains(&position)
    }

    // The whole prompt was checked before any device work. Chunk boundaries
    // never reset these offsets and cached decode positions have no image row.
    pub(crate) fn row_range(&self, absolute: usize) -> Option<Range<usize>> {
        self.contains(absolute).then(|| {
            let start = (absolute - self.first) * self.dim;
            start..start + self.dim
        })
    }

    fn coordinates(&self, absolute: usize) -> [usize; 3] {
        if absolute < self.first {
            [absolute; 3]
        } else if absolute < self.end {
            let row = absolute - self.first;
            [
                self.first,
                self.first + row / self.width,
                self.first + row % self.width,
            ]
        } else {
            // The whole image advances text positions by max(height, width).
            // Keep this offset even when processing a one-token cache append.
            [absolute - self.compression; 3]
        }
    }

    pub(crate) fn rope_at(
        &self,
        frequencies: &[f64],
        absolute: usize,
        cos: &mut [f32],
        sin: &mut [f32],
    ) -> Result<()> {
        ensure!(
            frequencies.len() == 64 && cos.len() == 64 && sin.len() == 64,
            "Qwen3-VL needs 64 rotary frequency pairs"
        );
        let axes = self.coordinates(absolute);
        // The bound [24, 20, 20, 0] split interleaves 20 triplets, then
        // assigns the remaining four frequencies to the temporal axis.
        for (i, &frequency) in frequencies.iter().enumerate() {
            let axis = if i < 60 { i % 3 } else { 0 };
            let angle = axes[axis] as f64 * frequency;
            cos[i] = angle.cos() as f32;
            sin[i] = angle.sin() as f32;
        }
        Ok(())
    }
}

/// A validated image span and the corresponding features borrowed from one
/// encoder pass. Construct once for the prompt and retain through cached decode.
#[derive(Debug)]
pub(crate) struct VisualPrompt<'a> {
    pub(crate) layout: VisualLayout,
    merged: &'a [f32],
    deepstack: &'a [Vec<f32>; 3],
}

impl<'a> VisualPrompt<'a> {
    pub(super) fn new(tokens: &[u32], features: &'a VisionFeatures, dim: usize) -> Result<Self> {
        Self::from_rows(
            tokens,
            features.grid_width(),
            features.grid_height(),
            dim,
            features.merged(),
            features.deepstack(),
        )
    }

    pub(crate) fn from_rows(
        tokens: &[u32],
        width: usize,
        height: usize,
        dim: usize,
        merged: &'a [f32],
        deepstack: &'a [Vec<f32>; 3],
    ) -> Result<Self> {
        let layout = VisualLayout::new(tokens, width, height, dim)?;
        for rows in std::iter::once(merged).chain(deepstack.iter().map(Vec::as_slice)) {
            ensure!(
                rows.len() == layout.feature_len(),
                "image feature shape mismatch"
            );
            ensure!(
                rows.iter().all(|x| x.is_finite()),
                "nonfinite image features"
            );
        }
        Ok(Self {
            layout,
            merged,
            deepstack,
        })
    }

    pub(super) fn contains(&self, position: usize) -> bool {
        self.layout.contains(position)
    }

    pub(crate) fn rope_at(
        &self,
        frequencies: &[f64],
        absolute: usize,
        cos: &mut [f32],
        sin: &mut [f32],
    ) -> Result<()> {
        self.layout.rope_at(frequencies, absolute, cos, sin)
    }

    fn image_rows<'h>(&self, hidden: &'h mut [f32]) -> Result<&'h mut [f32]> {
        ensure!(
            hidden.len() == self.layout.hidden_len,
            "expected the full image prefill buffer"
        );
        Ok(&mut hidden[self.layout.feature_span.clone()])
    }

    pub(crate) fn merged_row(&self, absolute: usize) -> Option<&[f32]> {
        Some(&self.merged[self.layout.row_range(absolute)?])
    }

    pub(crate) fn residual_row(&self, layer: usize, absolute: usize) -> Option<&[f32]> {
        Some(&self.deepstack.get(layer)?[self.layout.row_range(absolute)?])
    }

    pub(super) fn embed(&self, hidden: &mut [f32]) -> Result<()> {
        self.image_rows(hidden)?.copy_from_slice(self.merged);
        Ok(())
    }

    pub(super) fn after_layer(&self, layer: usize, hidden: &mut [f32]) -> Result<()> {
        if let Some(residual) = self.deepstack.get(layer) {
            let rows = self.image_rows(hidden)?;
            ensure!(
                rows.iter()
                    .zip(residual)
                    .all(|(x, delta)| (x + delta).is_finite()),
                "nonfinite image residual after language layer {layer}"
            );
            for (x, delta) in rows.iter_mut().zip(residual) {
                *x += delta;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(count: usize) -> Vec<u32> {
        let mut ids = vec![9, VISION_START];
        ids.resize(2 + count, IMAGE_PAD);
        ids.extend([VISION_END, 10]);
        ids
    }

    #[test]
    fn rectangular_grid_compresses_text_and_cached_positions() -> Result<()> {
        let rows = [0.0; 6];
        let taps = std::array::from_fn(|_| rows.to_vec());
        let wide = VisualPrompt::from_rows(&prompt(6), 3, 2, 1, &rows, &taps)?;
        let tall = VisualPrompt::from_rows(&prompt(6), 2, 3, 1, &rows, &taps)?;
        for (index, [y, x]) in [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
            .into_iter()
            .enumerate()
        {
            assert_eq!(wide.layout.coordinates(index + 2), [2, 2 + y, 2 + x]);
        }
        assert_eq!(tall.layout.coordinates(4), [2, 3, 2]);
        assert_eq!(tall.layout.coordinates(7), [2, 4, 3]);
        for view in [&wide, &tall] {
            assert_eq!(
                (0..12)
                    .filter(|&pos| view.contains(pos))
                    .collect::<Vec<_>>(),
                [2, 3, 4, 5, 6, 7]
            );
            assert_eq!(view.layout.coordinates(1), [1; 3]);
            assert_eq!(view.layout.coordinates(8), [5; 3]);
            assert_eq!(view.layout.coordinates(9), [6; 3]);
            assert_eq!(view.layout.coordinates(10), [7; 3]);
            assert_eq!(view.layout.coordinates(100), [97; 3]);
        }
        Ok(())
    }

    #[test]
    fn rotary_uses_twenty_spatial_pairs_per_axis_and_four_temporal_tail_pairs() -> Result<()> {
        let taps = std::array::from_fn(|_| vec![0.0; 6]);
        let visual = VisualPrompt::from_rows(&prompt(6), 3, 2, 1, &[0.0; 6], &taps)?;
        let frequencies: [f64; 64] = std::array::from_fn(|i| 1.0 / 5e6_f64.powf(i as f64 / 64.0));
        let (mut cos, mut sin) = ([0.0; 64], [0.0; 64]);
        for (pos, axes) in [(0, [0, 0, 0]), (7, [2, 3, 4]), (8, [5; 3]), (12, [9; 3])] {
            visual.rope_at(&frequencies, pos, &mut cos, &mut sin)?;
            let expected = axes.into_iter().cycle().take(60).chain([axes[0]; 4]);
            for (i, position) in expected.enumerate() {
                let theta = f64::from(position) * frequencies[i];
                assert_eq!((cos[i], sin[i]), (theta.cos() as f32, theta.sin() as f32));
            }
        }
        assert!(visual
            .rope_at(&frequencies, 0, &mut cos[..63], &mut sin)
            .is_err());
        assert!(visual
            .rope_at(&frequencies[..63], 0, &mut cos[..63], &mut sin[..63])
            .is_err());
        Ok(())
    }

    #[test]
    fn embedding_and_deepstack_only_touch_placeholder_rows() -> Result<()> {
        let taps = [vec![1.0; 4], vec![-2.0; 4], vec![0.5; 4]];
        let visual = VisualPrompt::from_rows(&prompt(2), 1, 2, 2, &[2.0, 3.0, 4.0, 5.0], &taps)?;
        let mut hidden = [-8.0; 12];
        assert!(visual.embed(&mut hidden[..10]).is_err());
        assert!(visual.after_layer(0, &mut hidden[..2]).is_err());
        assert_eq!(hidden, [-8.0; 12]);
        visual.embed(&mut hidden)?;
        assert_eq!(&hidden[4..8], &[2.0, 3.0, 4.0, 5.0]);
        for (layer, base) in [(0, 3.0), (1, 1.0), (2, 1.5), (3, 1.5)] {
            visual.after_layer(layer, &mut hidden)?;
            assert_eq!(&hidden[4..8], &[base, base + 1.0, base + 2.0, base + 3.0]);
            assert_eq!(&hidden[..4], &[-8.0; 4]);
            assert_eq!(&hidden[8..], &[-8.0; 4]);
        }
        assert_eq!(visual.layout.coordinates(6), [6; 3]);
        Ok(())
    }

    #[test]
    fn malformed_spans_fail_without_accepting_any_other_visual_control() {
        let taps = std::array::from_fn(|_| vec![0.0; 2]);
        let rejects =
            |ids: &[u32]| VisualPrompt::from_rows(ids, 1, 2, 1, &[0.0; 2], &taps).is_err();
        assert!(rejects(&[]));
        assert!(rejects(&[10, 11]));
        assert!(rejects(&prompt(1)));
        assert!(rejects(&prompt(3)));
        assert!(rejects(&[VISION_START, IMAGE_PAD, IMAGE_PAD]));
        assert!(rejects(&[prompt(2), prompt(2)].concat()));
        for marker in VISION_START..=VISION_START + 4 {
            for index in 0..6 {
                let mut ids = prompt(2);
                if ids[index] != marker {
                    ids[index] = marker;
                    assert!(rejects(&ids), "accepted {ids:?}");
                }
            }
        }
    }

    #[test]
    fn invalid_feature_extents_and_nonfinite_residuals_fail_before_writes() -> Result<()> {
        let mut taps = std::array::from_fn(|_| vec![0.0; 2]);
        let ids = prompt(1);
        for (width, height, dim) in [
            (0, 1, 2),
            (1, 0, 2),
            (1, 1, 0),
            (usize::MAX, 2, 1),
            (1, 1, usize::MAX),
            (1, 1, 3),
        ] {
            assert!(VisualPrompt::from_rows(&ids, width, height, dim, &[0.0; 2], &taps).is_err());
        }
        assert!(VisualPrompt::from_rows(&ids, 1, 1, 2, &[0.0, f32::NAN], &taps).is_err());
        taps[2].pop();
        assert!(VisualPrompt::from_rows(&ids, 1, 1, 2, &[0.0; 2], &taps).is_err());
        taps[2].push(f32::INFINITY);
        assert!(VisualPrompt::from_rows(&ids, 1, 1, 2, &[0.0; 2], &taps).is_err());
        taps[2][1] = f32::MAX;
        let visual = VisualPrompt::from_rows(&ids, 1, 1, 2, &[0.0; 2], &taps)?;
        let mut hidden = [f32::MAX; 10];
        assert!(visual.after_layer(2, &mut hidden).is_err());
        assert_eq!(hidden, [f32::MAX; 10]);
        Ok(())
    }
}
