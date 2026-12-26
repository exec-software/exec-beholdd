//! Still-image patch preparation and the first Qwen3-VL vision projection.
//!
//! This stage consumes an already oriented, tightly packed RGB8 image. It neither
//! resizes nor pads pixels. The optional position stage stops before vision attention.

pub(super) mod position;

use anyhow::{ensure, Context, Result};
use beholdd_backend::{Device, Weight};
use beholdd_format::GgmlType;
use beholdd_memory::{WeightAccess, WeightSource};

use super::{Qwen3VlProjector, IMAGE_SIZE, MEAN, MERGE, PATCH, STD, WIDTH};

pub(super) const CHANNELS: usize = 3;
const PLANE: usize = PATCH * PATCH;
const INPUT: usize = CHANNELS * PLANE;

type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

/// One still frame of activations, either projected or position-enriched,
/// according to the method used to construct the grid. Each row contains 1,152
/// features. The four rows of each 2×2 merge group are contiguous, in raster
/// order within a group and raster order across groups.
#[derive(Debug)]
pub struct PatchGrid {
    width: usize,
    height: usize,
    values: Vec<f32>,
}

impl PatchGrid {
    /// Number of 16-pixel patches across, before merging.
    pub fn grid_width(&self) -> usize {
        self.width
    }

    /// Number of 16-pixel patches down, before merging.
    pub fn grid_height(&self) -> usize {
        self.height
    }

    /// Borrow all projected rows in merge order.
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    /// Transfer the projected rows to the next stage without copying them.
    pub fn into_values(self) -> Vec<f32> {
        self.values
    }
}

impl Qwen3VlProjector {
    /// Prepare the input to the first vision block. This applies
    /// [`Self::project_rgb8`] and adds the learned 48×48 position table with
    /// align-corners bilinear interpolation in the original patch order.
    /// The input and cancellation contract is the same as for projection.
    pub fn embed_rgb8(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut Control<'_>,
    ) -> Result<PatchGrid> {
        let grid = self.project_rgb8(device, source, width, height, rgb, control)?;
        position::add(grid, device, source, &self.position_embedding, control)
    }

    /// Project one row-major RGB8 image through the two temporal kernels
    /// and the F32 bias. Both axes must be multiples of 32 in 32..=768.
    /// No image decoder, vision blocks, or language model are invoked.
    ///
    /// The caller supplies a source for the bound projector. Only the three
    /// patch tensors are fetched. Cancellation never publishes a partial grid.
    pub fn project_rgb8(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut Control<'_>,
    ) -> Result<PatchGrid> {
        let image = Image::new(width, height, rgb)?;
        ensure!(
            source.checkpoint_id() == self.checkpoint_id(),
            "patch source belongs to another checkpoint"
        );
        let mut load = |tensor: &beholdd_format::GgufTensor| {
            control()?;
            let weight =
                source.load_range(&tensor.locator().whole_range(), WeightAccess::Cyclic)?;
            ensure!(
                weight.bytes().len() as u64 == tensor.nbytes(),
                "unexpected vision patch tensor length"
            );
            Ok(weight)
        };
        let first = load(&self.patch_weights[0])?;
        let second = load(&self.patch_weights[1])?;
        let bias = load(&self.patch_bias)?;
        image.project(
            device,
            self.patch_weights[0].kind(),
            [first.bytes(), second.bytes()],
            bias.bytes(),
            control,
        )
    }
}

// The learned table and RGB patch extractor must address the same pixel region.
pub(super) fn patch_coordinates(index: usize, grid_width: usize) -> (usize, usize) {
    let groups_across = grid_width / MERGE;
    let group = index / (MERGE * MERGE);
    let x = group % groups_across * MERGE + index % MERGE;
    let y = group / groups_across * MERGE + index / MERGE % MERGE;
    (x, y)
}

pub(super) struct Image<'a> {
    width: usize,
    height: usize,
    rgb: &'a [u8],
}

impl<'a> Image<'a> {
    pub(super) fn new(width: usize, height: usize, rgb: &'a [u8]) -> Result<Self> {
        let expected = super::memory::rgb8_bytes(width, height)?;
        ensure!(
            rgb.len() == expected,
            "expected exactly {expected} tightly packed RGB8 bytes"
        );
        Ok(Self { width, height, rgb })
    }

    pub(super) fn fill_patch(&self, index: usize, patch: &mut [f32; INPUT]) {
        let (x, y) = patch_coordinates(index, self.width / PATCH);
        let (x0, y0) = (x * PATCH, y * PATCH);
        // Each GGUF kernel has axes [x, y, channel, output], fastest first.
        for y in 0..PATCH {
            let start = ((y0 + y) * self.width + x0) * CHANNELS;
            for x in 0..PATCH {
                for channel in 0..CHANNELS {
                    let byte = self.rgb[start + x * CHANNELS + channel];
                    patch[channel * PLANE + y * PATCH + x] = (f32::from(byte) / 255.0 - MEAN) / STD;
                }
            }
        }
    }

    fn project(
        &self,
        device: &dyn Device,
        kind: GgmlType,
        kernels: [&[u8]; 2],
        bias: &[u8],
        control: &mut Control<'_>,
    ) -> Result<PatchGrid> {
        let size = match kind.0 {
            super::F16 => 2,
            super::F32 => 4,
            _ => anyhow::bail!("unexpected patch kernel type"),
        };
        ensure!(
            kernels
                .iter()
                .all(|bytes| bytes.len() == size * WIDTH * INPUT)
                && bias.len() == 4 * WIDTH,
            "invalid vision patch weights"
        );
        let width = self.width / PATCH;
        let height = self.height / PATCH;
        let elements = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(WIDTH))
            .context("projected patch count overflow")?;
        control()?;
        let mut offsets = [0.0; WIDTH];
        device.dequantize(
            &mut offsets,
            &Weight {
                kind: GgmlType(0),
                bytes: bias,
                rows: 1,
                cols: WIDTH,
            },
        )?;
        ensure!(
            offsets.iter().all(|x| x.is_finite()),
            "nonfinite patch bias"
        );
        let [first, second] = kernels.map(|bytes| Weight {
            kind,
            bytes,
            rows: WIDTH,
            cols: INPUT,
        });
        let mut values = Vec::new();
        values
            .try_reserve_exact(elements)
            .context("allocating projected image patches")?;
        values.resize(elements, 0.0);
        let mut patch = [0.0; INPUT];
        for (index, row) in values.chunks_exact_mut(WIDTH).enumerate() {
            control()?;
            self.fill_patch(index, &mut patch);
            // For one still frame the temporal dimension repeats the same
            // pixels twice. Keep one input buffer and add the bias only once.
            device.matvec(row, &patch, &first)?;
            control()?;
            device.matvec_add(row, &patch, &second, 1.0)?;
            device.add_in_place(row, &offsets)?;
            ensure!(
                row.iter().all(|x| x.is_finite()),
                "nonfinite patch projection"
            );
        }
        control()?;
        Ok(PatchGrid {
            width,
            height,
            values,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beholdd_backend::cpu::Cpu;
    use beholdd_format::Gguf;
    use beholdd_memory::ResidentSource;

    #[test]
    fn exact_rgb8_extent_excludes_padding_partial_groups_and_oversize_images() {
        for (width, height, length) in [
            (0, 32, 0),
            (32, 0, 0),
            (16, 32, 16 * 32 * 3),
            (32, 48, 32 * 48 * 3),
            (32, 32, 32 * 32 * 3 - 1),
            (32, 32, 32 * (32 * 3 + 1)),
            (800, 32, 800 * 32 * 3),
            (32, 800, 32 * 800 * 3),
            (usize::MAX, usize::MAX, 0),
        ] {
            assert!(Image::new(width, height, &vec![0; length]).is_err());
        }
        let data = vec![255; 768 * 768 * 3];
        let image = Image::new(768, 768, &data).unwrap();
        let mut patch = [0.0; INPUT];
        image.fill_patch(48 * 48 - 1, &mut patch);
        assert_eq!(patch, [1.0; INPUT]);
    }

    #[test]
    fn patch_order_groups_four_neighbors_and_preserves_planar_rgb() {
        // Two horizontal groups. Ordinary raster indexing would put x=32
        // at index 2 instead of the next row of the first group.
        let mut rgb = Vec::new();
        for y in 0..32u8 {
            for x in 0..64u8 {
                rgb.extend([x, y, 255 - x - y]);
            }
        }
        let image = Image::new(64, 32, &rgb).unwrap();
        let mut patch = [0.0; INPUT];
        for (index, (x, y)) in [
            (0, 0),
            (16, 0),
            (0, 16),
            (16, 16),
            (32, 0),
            (48, 0),
            (32, 16),
            (48, 16),
        ]
        .into_iter()
        .enumerate()
        {
            image.fill_patch(index, &mut patch);
            for (u, v) in [(0, 0), (11, 5), (15, 15)] {
                let x = x + u;
                let y = y + v;
                for (channel, pixel) in [x, y, 255 - x - y].into_iter().enumerate() {
                    let expected = 2.0 * pixel as f32 / 255.0 - 1.0;
                    assert!((patch[channel * 256 + v * 16 + u] - expected).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn moe_temporal_filters_are_f32() -> Result<()> {
        let rgb = [255, 0, 0].repeat(32 * 32);
        let image = Image::new(32, 32, &rgb)?;
        let mut kernel = vec![0; 4 * WIDTH * INPUT];
        kernel[..4].copy_from_slice(&1.25_f32.to_le_bytes());
        let bias = vec![0; 4 * WIDTH];
        let grid = image.project(&Cpu, GgmlType(0), [&kernel; 2], &bias, &mut || Ok(()))?;
        for row in grid.as_slice().chunks_exact(WIDTH) {
            assert_eq!(row[0], 2.5);
            assert!(row[1..].iter().all(|&x| x == 0.));
        }
        assert!(image
            .project(&Cpu, GgmlType(1), [&kernel; 2], &bias, &mut || Ok(()))
            .is_err());
        Ok(())
    }

    #[test]
    fn temporal_kernels_see_the_same_frame_and_add_bias_once() -> Result<()> {
        let rgb = [255, 0, 255].repeat(32 * 32);
        let image = Image::new(32, 32, &rgb)?;
        let mut first = vec![0; 2 * WIDTH * INPUT];
        let mut second = first.clone();
        let mut bias = vec![0; 4 * WIDTH];
        first[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // +1, red
        second[2 * PLANE..2 * PLANE + 2].copy_from_slice(&0x4000u16.to_le_bytes()); // +2, green
        first[2 * WIDTH * INPUT - 2..].copy_from_slice(&0xbc00u16.to_le_bytes()); // -1, last blue
        bias[..4].copy_from_slice(&7.0f32.to_le_bytes());
        let mut checks = 0;
        let grid = image.project(
            &Cpu::new(),
            GgmlType(1),
            [&first, &second],
            &bias,
            &mut || {
                checks += 1;
                Ok(())
            },
        )?;
        assert_eq!((grid.grid_width(), grid.grid_height()), (2, 2));
        assert_eq!(grid.as_slice().len(), 4 * WIDTH);
        for row in grid.into_values().chunks_exact(WIDTH) {
            assert_eq!(row[0], 6.0);
            assert_eq!(row[WIDTH - 1], -1.0);
            assert!(row[1..WIDTH - 1].iter().all(|&x| x == 0.0));
        }
        // Cancel at the final poll, after every output row was computed.
        let mut left = checks;
        let error = image
            .project(
                &Cpu::new(),
                GgmlType(1),
                [&first, &second],
                &bias,
                &mut || {
                    left -= 1;
                    ensure!(left != 0, "cancel at publication");
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(error.to_string(), "cancel at publication");
        Ok(())
    }

    #[test]
    fn malformed_weights_and_nonfinite_values_never_publish() -> Result<()> {
        let rgb = vec![0; 32 * 32 * 3];
        let image = Image::new(32, 32, &rgb)?;
        let mut kernel = vec![0; 2 * WIDTH * INPUT];
        let mut bias = vec![0; 4 * WIDTH];
        let cpu = Cpu::new();
        assert!(image
            .project(
                &cpu,
                GgmlType(1),
                [&kernel[2..], &kernel],
                &bias,
                &mut || panic!()
            )
            .is_err());
        assert!(image
            .project(
                &cpu,
                GgmlType(1),
                [&kernel; 2],
                &bias[1..],
                &mut || panic!()
            )
            .is_err());
        assert!(image
            .project(
                &cpu,
                GgmlType(1),
                [&kernel; 2],
                &bias,
                &mut || anyhow::bail!("stop")
            )
            .is_err());
        kernel[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(image
            .project(&cpu, GgmlType(1), [&kernel; 2], &bias, &mut || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("nonfinite patch projection"));
        bias[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(image
            .project(&cpu, GgmlType(1), [&kernel; 2], &bias, &mut || Ok(()))
            .unwrap_err()
            .to_string()
            .contains("nonfinite patch bias"));
        Ok(())
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_VL_MODEL and BEHOLDD_QWEN3_VL_PROJECTOR"]
    fn real_qwen3_vl_patch_projection_matches_scalar() -> Result<()> {
        let text = Gguf::open(std::env::var("BEHOLDD_QWEN3_VL_MODEL")?)?;
        let vision = Gguf::open(std::env::var("BEHOLDD_QWEN3_VL_PROJECTOR")?)?;
        let binding = Qwen3VlProjector::bind(&vision, &crate::QwenModel::load(&text)?)?;
        let rgb: Vec<u8> = (0..32 * 32 * 3)
            .map(|i| ((i * 31 + i / 97) % 256) as u8)
            .collect();
        let cpu = Cpu::new();
        assert!(binding
            .project_rgb8(
                &cpu,
                &ResidentSource::new(&text),
                32,
                32,
                &rgb,
                &mut || panic!()
            )
            .is_err());
        let source = ResidentSource::new(&vision);
        let grid = binding.project_rgb8(&cpu, &source, 32, 32, &rgb, &mut || Ok(()))?;
        assert_eq!(grid.as_slice().len(), 4 * 1152);
        let positioned = binding.embed_rgb8(&cpu, &source, 32, 32, &rgb, &mut || Ok(()))?;
        // Independent raw tensor reads, interleaved pixel addressing and f64
        // convolution. The position check reads the learned corners separately.
        let read = |name: &str| -> Result<Vec<u8>> {
            let t = vision.get(name).context("missing fixture tensor")?;
            let mut bytes = vec![0; t.nbytes() as usize];
            vision.read_into(t, &mut bytes)?;
            Ok(bytes)
        };
        let kernels = [read("v.patch_embd.weight")?, read("v.patch_embd.weight.1")?];
        let bias = read("v.patch_embd.bias")?;
        let positions = vision
            .get("v.position_embd.weight")
            .context("missing learned positions")?;
        for (patch, (x0, y0)) in [(0, 0), (16, 0), (0, 16), (16, 16)].into_iter().enumerate() {
            // On a 2×2 target each sample hits one learned corner exactly.
            let start = [0u64, 47, 2256, 2303][patch] * 1152 * 4;
            let mut corner = [0u8; 1152 * 4];
            vision.read_tensor_slice_into(positions, start..start + 1152 * 4, &mut corner)?;
            for out in 0..1152 {
                let mut expected =
                    f32::from_le_bytes(bias[4 * out..4 * out + 4].try_into()?) as f64;
                for y in 0..16 {
                    for x in 0..16 {
                        for channel in 0..3 {
                            let pixel = rgb[3 * ((y0 + y) * 32 + x0 + x) + channel] as f64;
                            let k = 2 * (((out * 3 + channel) * 16 + y) * 16 + x);
                            for kernel in &kernels {
                                let bits = u16::from_le_bytes([kernel[k], kernel[k + 1]]);
                                expected += (pixel * 2.0 / 255.0 - 1.0)
                                    * f64::from(beholdd_core::f16_to_f32(bits));
                            }
                        }
                    }
                }
                let actual = f64::from(grid.as_slice()[patch * 1152 + out]);
                ensure!(
                    (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "patch {patch}, feature {out}: {actual} differs from {expected}"
                );
                let offset = f32::from_le_bytes(corner[4 * out..4 * out + 4].try_into()?);
                assert_eq!(
                    positioned.as_slice()[patch * 1152 + out],
                    actual as f32 + offset
                );
            }
        }
        Ok(())
    }
}
