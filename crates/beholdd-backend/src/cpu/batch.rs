//! Share a packed weight block across independent prompt positions. Reduction
//! order stays scalar within each position. Only the positions are independent.

use super::{iquant, kquant, Cpu, DeviceError, GgmlType, Weight};
use crate::{matvec_each, validate_batch, MAX_MATVEC_BATCH};

type Decoder = fn(&[u8], &mut [f32]);

fn decoder(kind: GgmlType) -> Option<(usize, Decoder)> {
    match kind.0 {
        8 => Some((kquant::q8_0::BYTES, kquant::q8_0::dequant)),
        12 => Some((kquant::q4_k::BYTES, kquant::q4_k::dequant)),
        13 => Some((kquant::q5_k::BYTES, kquant::q5_k::dequant)),
        14 => Some((kquant::q6_k::BYTES, kquant::q6_k::dequant)),
        23 => Some((iquant::iq4_xs::BLOCK_BYTES, iquant::iq4_xs::dequant)),
        _ => None,
    }
}

pub(super) fn width(kind: GgmlType) -> usize {
    if decoder(kind).is_some() {
        MAX_MATVEC_BATCH
    } else {
        1
    }
}

impl Cpu {
    /// Extra reduction sums across all workers, in addition to the one decoded
    /// block (at most 256 elements) per worker included in MATVEC_SCRATCH_BYTES.
    pub const BATCH_ACCUMULATOR_BYTES: u64 =
        (Self::MAX_WORKER_THREADS * MAX_MATVEC_BATCH * std::mem::size_of::<f32>()) as u64;

    pub(super) fn run_batch(
        &self,
        y: &mut [f32],
        x: &[f32],
        w: &Weight<'_>,
        positions: usize,
        available: usize,
    ) -> Result<(), DeviceError> {
        let Some((stride, decode)) = decoder(w.kind) else {
            return matvec_each(self, y, x, w, positions);
        };
        if positions == 1 || w.cols == 0 || w.rows == 0 {
            return matvec_each(self, y, x, w, positions);
        }
        validate_batch(y, x, w, positions)?;
        self.validate_storage(w)?;
        let workers = Self::worker_count(w.rows, x.len(), available);
        match positions {
            2 => project::<2>(y, x, w, stride, decode, workers),
            3 => project::<3>(y, x, w, stride, decode, workers),
            4 => project::<4>(y, x, w, stride, decode, workers),
            5 => project::<5>(y, x, w, stride, decode, workers),
            6 => project::<6>(y, x, w, stride, decode, workers),
            7 => project::<7>(y, x, w, stride, decode, workers),
            8 => project::<8>(y, x, w, stride, decode, workers),
            _ => unreachable!("validated batched projection width"),
        }
        Ok(())
    }
}

fn project<const N: usize>(
    y: &mut [f32],
    x: &[f32],
    w: &Weight<'_>,
    stride: usize,
    decode: Decoder,
    workers: usize,
) {
    // Select once per projection so the block loop keeps fixed-size arrays
    // even for Q8_0 rows that are not a multiple of a K-quant super-block.
    let project_rows = match w.kind.0 {
        8 => project_rows::<N, { kquant::q8_0::ELEMS }>,
        _ => project_rows::<N, { kquant::QK_K }>,
    };
    let row_bytes = w.bytes.len() / w.rows;
    let inputs: [&[f32]; N] = std::array::from_fn(|p| &x[p * w.cols..(p + 1) * w.cols]);
    let mut outputs = y.chunks_exact_mut(w.rows);
    if workers == 1 {
        let rows = std::array::from_fn(|_| outputs.next().unwrap());
        project_rows(rows, inputs, w.bytes, row_bytes, stride, decode);
        return;
    }
    // Each job owns the same disjoint row interval in every output vector.
    // The caller works on the last interval, including a possible short tail.
    let per_worker = w.rows.div_ceil(workers);
    let mut intervals: [_; N] =
        std::array::from_fn(|_| outputs.next().unwrap().chunks_mut(per_worker));
    std::thread::scope(|scope| {
        let mut chunks = w.bytes.chunks(per_worker * row_bytes).peekable();
        while let Some(packed) = chunks.next() {
            let rows = intervals.each_mut().map(|s| s.next().unwrap());
            let work = move || project_rows(rows, inputs, packed, row_bytes, stride, decode);
            if chunks.peek().is_some() {
                scope.spawn(work);
            } else {
                work();
            }
        }
    });
}

fn project_rows<const N: usize, const BLOCK: usize>(
    mut output: [&mut [f32]; N],
    input: [&[f32]; N],
    packed: &[u8],
    row_bytes: usize,
    stride: usize,
    decode: Decoder,
) {
    let mut block = [0.0; BLOCK];
    for (row, bytes) in packed.chunks_exact(row_bytes).enumerate() {
        let mut sums = [0.0_f32; N];
        for (index, encoded) in bytes.chunks_exact(stride).enumerate() {
            decode(encoded, &mut block);
            let activations =
                input.map(|values| values[index * BLOCK..].first_chunk::<BLOCK>().unwrap());
            // Do not reduce a block to a partial sum or fuse multiplication and
            // addition. Continue each position's running sum across block edges.
            for (col, &weight) in block.iter().enumerate() {
                for p in 0..N {
                    sums[p] += weight * activations[p][col];
                }
            }
        }
        for (values, sum) in output.iter_mut().zip(sums) {
            values[row] = sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn packed_tiles_match_independent_matvecs_bit_for_bit() {
        let cpu = Cpu::new();
        let rows = 11;
        for (id, blocks) in [(8, 1), (8, 3), (8, 9), (12, 3), (13, 3), (14, 3), (23, 3)] {
            let kind = GgmlType(id);
            assert_eq!(cpu.matvec_batch_width(kind), MAX_MATVEC_BATCH);
            let (elements, stride) = kquant::block_geometry(id).unwrap();
            let cols = blocks * elements;
            let x: Vec<_> = (0..MAX_MATVEC_BATCH * cols)
                .map(|i| ((i * 251 % 317) as f32 - 130.0) / 237.0)
                .collect();
            let mut bytes: Vec<_> = (0..rows * blocks * stride)
                .map(|i| (i * 37 + i / 71) as u8)
                .collect();
            for block in bytes.chunks_exact_mut(stride) {
                match id {
                    14 => block[stride - 2..].copy_from_slice(&[1, 0x22]),
                    8 | 23 => block[..2].copy_from_slice(&[3, 0x2d]),
                    _ => block[..4].copy_from_slice(&[3, 0x2d, 2, 0x23]),
                }
            }
            let w = Weight {
                bytes: &bytes,
                kind,
                rows,
                cols,
            };
            let mut expected = vec![0.0; rows * MAX_MATVEC_BATCH];
            for (out, input) in expected.chunks_exact_mut(rows).zip(x.chunks_exact(cols)) {
                cpu.matvec(out, input, &w).unwrap();
            }
            assert!(expected.iter().all(|v| v.is_finite()));
            for count in 1..=MAX_MATVEC_BATCH {
                let mut actual = vec![f32::NAN; count * rows];
                cpu.matvec_batch(&mut actual, &x[..cols * count], &w, count)
                    .unwrap();
                for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "kind {id}, tile {count}, output {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn uneven_worker_ranges_decode_every_block_once_per_tile() {
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        fn counted(src: &[u8], out: &mut [f32]) {
            BLOCKS.fetch_add(1, Ordering::Relaxed);
            kquant::q4_k::dequant(src, out);
        }
        let stride = kquant::q4_k::BYTES;
        let (rows, cols) = (11, 2 * kquant::QK_K);
        let mut bytes = vec![0x11; rows * 2 * stride];
        for (i, data) in bytes.chunks_exact_mut(stride).enumerate() {
            data[..4].copy_from_slice(&[i as u8, 0x2d, 2, 0x23]);
        }
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(12),
            rows,
            cols,
        };
        let x: Vec<_> = (0..cols * 8).map(|i| (i % 67) as f32 / 23.0).collect();
        let mut y = vec![f32::NAN; rows * 8];
        project::<8>(&mut y, &x, &w, stride, counted, 3);
        assert_eq!(BLOCKS.load(Ordering::Relaxed), rows * 2);
        let mut expected = vec![0.0; y.len()];
        matvec_each(&Cpu::new(), &mut expected, &x, &w, 8).unwrap();
        assert!(y
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn reject_malformed_tiles_before_writing_and_keep_scalar_fallback() {
        let cpu = Cpu::new();
        let bytes = [0; kquant::q4_k::BYTES];
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(12),
            rows: 1,
            cols: 256,
        };
        for (weight, count, x_len, y_len) in [
            (w, 0, 0, 0),
            (w, 9, 9 * 256, 9),
            (w, 2, 511, 2),
            (w, 2, 512, 3),
            (
                Weight {
                    bytes: &bytes[..kquant::q8_0::BYTES - 1],
                    kind: GgmlType(8),
                    rows: 1,
                    cols: 32,
                },
                2,
                64,
                2,
            ),
            (
                Weight {
                    bytes: &bytes[..kquant::q8_0::BYTES],
                    kind: GgmlType(8),
                    rows: 2,
                    cols: 16,
                },
                2,
                32,
                4,
            ),
            (
                Weight {
                    bytes: &bytes[1..],
                    ..w
                },
                2,
                512,
                2,
            ),
            (
                Weight {
                    rows: 2,
                    cols: 128,
                    ..w
                },
                2,
                256,
                4,
            ),
            (
                Weight {
                    cols: usize::MAX,
                    ..w
                },
                2,
                1,
                2,
            ),
        ] {
            let mut y = vec![3.25; y_len];
            assert!(cpu
                .matvec_batch(&mut y, &vec![0.0; x_len], &weight, count)
                .is_err());
            assert_eq!(y, vec![3.25; y_len]);
        }
        let scalar = Weight {
            bytes: &(-2.0f32).to_le_bytes(),
            kind: GgmlType(0),
            rows: 1,
            cols: 1,
        };
        assert_eq!(cpu.matvec_batch_width(scalar.kind), 1);
        let mut y = [0.0; 2];
        cpu.matvec_batch(&mut y, &[1.5, -3.0], &scalar, 2).unwrap();
        assert_eq!(y, [-3.0, 6.0]);
    }
}
