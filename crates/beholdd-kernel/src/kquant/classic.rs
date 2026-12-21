//! GGUF's 32-value Q4 and Q5 blocks. Each contains an f16 scale, an
//! optional f16 minimum, an optional 32-bit plane and 16 pairs of nibbles.
//! See the [GGUF quantization table](https://huggingface.co/docs/hub/gguf)
//! for the scale and minimum conventions.

use beholdd_core::f16_to_f32;

const LANES: usize = 32;

fn values<const BITS: u8, const AFFINE: bool>(block: &[u8]) -> impl Iterator<Item = f32> + '_ {
    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let minimum = if AFFINE {
        f16_to_f32(u16::from_le_bytes([block[2], block[3]]))
    } else {
        0.0
    };
    let (header, nibbles) = block.split_at(block.len() - LANES / 2);
    let plane = if BITS == 5 {
        u32::from_le_bytes(header[header.len() - 4..].try_into().unwrap())
    } else {
        0
    };

    // Walk logical lanes in order. Nibble pairs are 16 positions apart,
    // whereas the fifth bits are stored consecutively, one per lane.
    (0..LANES).map(move |lane| {
        let packed = nibbles[lane % 16];
        let lower = if lane < 16 { packed & 15 } else { packed >> 4 };
        let code = lower | ((((plane >> lane) & 1) as u8) << 4);
        if AFFINE {
            scale * f32::from(code) + minimum
        } else {
            // Avoid adding +0.0 here, which would erase a negative zero.
            scale * f32::from(code as i8 - (1 << (BITS - 1)))
        }
    })
}

// Expose the same checked dequant/dot interface as Q8_0. Each instantiation
// has a fixed block size and no runtime format dispatch inside the row.
macro_rules! classic_block {
    ($name:ident, $bits:literal, $affine:literal, $description:literal) => {
        #[doc = $description]
        pub mod $name {
            /// Logical weights per block.
            pub const ELEMS: usize = super::LANES;
            /// Packed bytes per block including the header.
            pub const BYTES: usize = 2 + (if $affine { 2 } else { 0 }) + ELEMS * $bits / 8;

            fn row(src: &[u8], len: usize) -> impl Iterator<Item = f32> + '_ {
                assert_eq!(len % ELEMS, 0, "row must contain whole blocks");
                assert_eq!(src.len(), len / ELEMS * BYTES, "incorrect packed row size");
                src.chunks_exact(BYTES)
                    .flat_map(super::values::<$bits, $affine>)
            }

            /// Decode whole blocks into the supplied output in logical order.
            pub fn dequant(src: &[u8], out: &mut [f32]) {
                let weights = row(src, out.len());
                for (target, value) in out.iter_mut().zip(weights) {
                    *target = value;
                }
            }

            /// Dot a packed row against f32 activations without a matrix allocation.
            pub fn dot(src: &[u8], x: &[f32]) -> f32 {
                row(src, x.len())
                    .zip(x)
                    .fold(0.0, |sum, (weight, value)| sum + weight * value)
            }
        }
    };
}

classic_block!(
    q4_0,
    4,
    false,
    "Q4_0 uses centered codes from -8 through 7."
);
classic_block!(
    q4_1,
    4,
    true,
    "Q4_1 scales unsigned nibbles and adds the block minimum."
);
classic_block!(
    q5_0,
    5,
    false,
    "Q5_0 uses centered codes from -16 through 15."
);
classic_block!(
    q5_1,
    5,
    true,
    "Q5_1 scales unsigned five-bit codes and adds the block minimum."
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_at_every_position_round_trips_with_independent_planes() {
        // Pack pairs of logical values, then pack the fifth bits in octets.
        // This oracle starts from known integer codes and exact f16 constants.
        for (kind, size, bits, affine, decode, dot) in [
            (
                2,
                q4_0::BYTES,
                4,
                false,
                q4_0::dequant as fn(&[u8], &mut [f32]),
                q4_0::dot as fn(&[u8], &[f32]) -> f32,
            ),
            (3, q4_1::BYTES, 4, true, q4_1::dequant, q4_1::dot),
            (6, q5_0::BYTES, 5, false, q5_0::dequant, q5_0::dot),
            (7, q5_1::BYTES, 5, true, q5_1::dequant, q5_1::dot),
        ] {
            assert_eq!(super::super::block_geometry(kind), Some((32, size)));
            let mut packed = Vec::new();
            let mut expected = Vec::new();
            let levels = 1u8 << bits;
            for shift in 0..levels {
                // Give the two halves different low nibbles so swapping them is visible.
                let codes: [u8; 32] = std::array::from_fn(|lane| {
                    (lane as u8 * 5 + 3 * (lane / 16) as u8 + shift) % levels
                });
                let (scale_bits, scale) = match shift % 3 {
                    0 => (0xb800u16, -0.5f32),
                    1 => (0x0001, 1.0 / 16_777_216.0),
                    _ => (0x3c00, 1.0),
                };
                packed.extend(scale_bits.to_le_bytes());
                if affine {
                    packed.extend(0xbe00u16.to_le_bytes()); // -1.5
                }
                if bits == 5 {
                    for octet in codes.chunks_exact(8) {
                        packed.push(
                            octet
                                .iter()
                                .rev()
                                .fold(0u8, |byte, code| (byte << 1) | (code >> 4)),
                        );
                    }
                }
                packed.extend(
                    codes[..16]
                        .iter()
                        .zip(&codes[16..])
                        .map(|(lo, hi)| (lo & 15) | (hi << 4)),
                );
                expected.extend(codes.map(|code| {
                    if affine {
                        f32::from(code) * scale - 1.5
                    } else {
                        (f32::from(code) - f32::from(levels / 2)) * scale
                    }
                }));
            }
            let mut actual = vec![f32::NAN; expected.len()];
            decode(&packed, &mut actual);
            for (lane, (want, got)) in expected.iter().zip(actual).enumerate() {
                assert_eq!(want.to_bits(), got.to_bits(), "type {kind}, lane {lane}");
            }
            let x: Vec<_> = (0..expected.len())
                .map(|i| ((i * 37 % 113) as f32 - 11.0) / 7.0)
                .collect();
            let reference = expected
                .iter()
                .zip(&x)
                .fold(0.0f32, |sum, (w, x)| sum + w * x);
            assert_eq!(
                dot(&packed, &x).to_bits(),
                reference.to_bits(),
                "type {kind}"
            );
        }
    }
}
