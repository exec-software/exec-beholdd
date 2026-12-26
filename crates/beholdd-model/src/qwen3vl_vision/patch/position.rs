//! Learned image positions for the first Qwen3-VL vision block.
//!
//! Qwen3VLVisionModel in Transformers 5.17.0 uses its shared
//! get_vision_interpolation_indices_and_weights helper with bilinear sampling,
//! aligned corners, border clamping and spatial merge order.

use anyhow::{ensure, Result};
use beholdd_backend::{Device, Weight};
use beholdd_format::GgufTensor;
use beholdd_memory::{WeightAccess, WeightSource};

use super::{patch_coordinates, Control, PatchGrid, IMAGE_SIZE, PATCH, WIDTH};

const SIDE: usize = IMAGE_SIZE / PATCH;
const ROW_BYTES: u64 = (WIDTH * size_of::<f32>()) as u64;

pub(super) fn add(
    grid: PatchGrid,
    device: &dyn Device,
    source: &dyn WeightSource,
    table: &GgufTensor,
    control: &mut Control<'_>,
) -> Result<PatchGrid> {
    ensure!(
        table.checkpoint_id() == source.checkpoint_id(),
        "position source belongs to another checkpoint"
    );
    interpolate(
        grid,
        |index, row| {
            // The binder verifies the 48×48 table and F32 feature width.
            // For a small grid, fetch only the rows with nonzero weight.
            let start = index as u64 * ROW_BYTES;
            let range = table.locator().range(start..start + ROW_BYTES)?;
            let bytes = source.load_range(&range, WeightAccess::Demand)?;
            ensure!(
                bytes.bytes().len() as u64 == ROW_BYTES,
                "invalid position row length"
            );
            device.dequantize(
                row,
                &Weight {
                    bytes: bytes.bytes(),
                    kind: table.kind(),
                    rows: 1,
                    cols: WIDTH,
                },
            )?;
            Ok(())
        },
        control,
    )
}

pub(in crate::qwen3vl_vision) fn taps(index: usize, length: usize) -> [(usize, f32); 2] {
    // Both target axes contain at least one full merge group. The two
    // endpoints map exactly to the corresponding learned-table endpoints.
    let sample = (index * (SIDE - 1)) as f32 / (length - 1) as f32;
    let low = sample.floor() as usize;
    let fraction = sample - low as f32;
    [(low, 1.0 - fraction), ((low + 1).min(SIDE - 1), fraction)]
}

fn interpolate(
    mut grid: PatchGrid,
    mut read: impl FnMut(usize, &mut [f32]) -> Result<()>,
    control: &mut Control<'_>,
) -> Result<PatchGrid> {
    // Take ownership of the unpositioned grid so failure cannot expose a
    // partially updated activation. Two fixed rows suffice for every image.
    let mut gathered = [0.0; WIDTH];
    let mut offset = [0.0; WIDTH];
    for (index, row) in grid.values.chunks_exact_mut(WIDTH).enumerate() {
        let (x, y) = patch_coordinates(index, grid.width);
        offset.fill(0.0);
        for (sy, wy) in taps(y, grid.height) {
            for (sx, wx) in taps(x, grid.width) {
                let weight = wy * wx;
                if weight == 0.0 {
                    continue;
                }
                control()?;
                read(sy * SIDE + sx, &mut gathered)?;
                for (value, sample) in offset.iter_mut().zip(&gathered) {
                    *value += weight * sample;
                }
            }
        }
        for (feature, position) in row.iter_mut().zip(&offset) {
            *feature += position;
        }
        ensure!(
            row.iter().all(|x| x.is_finite()),
            "nonfinite positioned patch"
        );
    }
    control()?;
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(width: usize, height: usize) -> PatchGrid {
        PatchGrid {
            width,
            height,
            values: vec![0.5; width * height * WIDTH],
        }
    }

    #[test]
    fn smallest_grid_loads_only_the_four_learned_corners() -> Result<()> {
        let mut seen = Vec::new();
        let output = interpolate(
            grid(2, 2),
            |index, row| {
                seen.push(index);
                row.fill(index as f32);
                Ok(())
            },
            &mut || Ok(()),
        )?;
        assert_eq!(seen, [0, 47, 47 * 48, 48 * 48 - 1]);
        for (row, index) in output.as_slice().chunks_exact(WIDTH).zip(seen) {
            assert!(row.iter().all(|&x| x == index as f32 + 0.5));
        }
        for i in 0..48 {
            assert_eq!(taps(i, 48)[0], (i, 1.0));
            assert_eq!(taps(i, 48)[1].1, 0.0);
        }
        Ok(())
    }

    #[test]
    fn rectangular_grids_interpolate_both_axes_in_merge_order() -> Result<()> {
        for (width, height) in [(6, 4), (4, 6)] {
            let output = interpolate(
                grid(width, height),
                |index, row| {
                    let (x, y) = ((index % 48) as f32, (index / 48) as f32);
                    row[0] = x;
                    row[1] = y;
                    row[WIDTH - 1] = x * y;
                    Ok(())
                },
                &mut || Ok(()),
            )?;
            // Build expected positions directly in nested group order,
            // independent of the implementation's flattened-index decoder.
            let mut rows = output.as_slice().chunks_exact(WIDTH);
            for top in (0..height).step_by(2) {
                for left in (0..width).step_by(2) {
                    for (x, y) in [
                        (left, top),
                        (left + 1, top),
                        (left, top + 1),
                        (left + 1, top + 1),
                    ] {
                        let sx = x as f64 * 47.0 / (width - 1) as f64;
                        let sy = y as f64 * 47.0 / (height - 1) as f64;
                        let row = rows.next().unwrap();
                        assert!((f64::from(row[0]) - sx - 0.5).abs() < 1e-5);
                        assert!((f64::from(row[1]) - sy - 0.5).abs() < 1e-5);
                        assert!((f64::from(row[WIDTH - 1]) - sx * sy - 0.5).abs() < 5e-4);
                    }
                }
            }
            assert!(rows.next().is_none());
        }
        Ok(())
    }

    #[test]
    fn position_reads_fail_closed_on_cancellation_and_nonfinite_rows() {
        // Four corner fetches and one final pre-publication poll.
        for stop in [0, 2, 4] {
            let mut reads = 0;
            let mut polls = 0;
            let error = interpolate(
                grid(2, 2),
                |_, _| {
                    reads += 1;
                    Ok(())
                },
                &mut || {
                    ensure!(polls != stop, "cancel positions");
                    polls += 1;
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(error.to_string(), "cancel positions");
            assert_eq!(reads, stop);
        }
        assert!(interpolate(
            grid(2, 2),
            |_, row| {
                row[0] = f32::INFINITY;
                Ok(())
            },
            &mut || Ok(())
        )
        .is_err());
    }
}
