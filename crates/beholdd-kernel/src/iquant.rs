//! CPU reference decoders for the IQ formats used by Laguna S 2.1 and DeepSeek V4.
//!
//! Each packed block holds 256 values. Scales and signs are independent of
//! the nonlinear quantizer codebook. The layouts match ggml's block definitions.

use beholdd_core::f16_to_f32;

use crate::iquant_tables::{IQ2_XS_GRID, IQ3_S_GRID, IQ3_XXS_GRID, IQ4_NL_VALUES};

/// Number of values in each supported importance-quantized block.
pub const BLOCK_VALUES: usize = 256;

/// Accumulate one decoded block at a time in the same order as a full f32 row.
fn dot_blocks<const BYTES: usize>(src: &[u8], x: &[f32], decode: fn(&[u8], &mut [f32])) -> f32 {
    assert_eq!(x.len() % BLOCK_VALUES, 0);
    assert_eq!(src.len() / BYTES, x.len() / BLOCK_VALUES);
    assert_eq!(src.len() % BYTES, 0);
    let mut block = [0.0_f32; BLOCK_VALUES];
    let mut sum = 0.0_f32;
    for (packed, input) in src.chunks_exact(BYTES).zip(x.chunks_exact(BLOCK_VALUES)) {
        decode(packed, &mut block);
        for (&weight, &activation) in block.iter().zip(input) {
            sum += weight * activation;
        }
    }
    sum
}

/// IQ2_XS and IQ3_XXS store only the first seven signs in each octet. The
/// eighth bit gives an even parity over the complete sign mask.
#[inline]
fn complete_sign_mask(seven_bits: u8) -> u8 {
    seven_bits | (((seven_bits.count_ones() & 1) as u8) << 7)
}

#[inline]
fn signed_magnitude(magnitude: u8, multiplier: f32, mask: u8, index: usize) -> f32 {
    let sign = if mask & (1 << index) == 0 { 1.0 } else { -1.0 };
    multiplier * f32::from(magnitude) * sign
}

/// IQ2_XS: a block scale, 32 16-bit packed codebook/sign words, and eight
/// pairs of four-bit scales.
pub mod iq2_xs {
    use super::*;

    /// Size of one packed block in bytes.
    pub const BLOCK_BYTES: usize = 2 + 64 + 8;

    /// Eight unsigned magnitudes per grid entry, in packed little-endian order.
    pub fn codebook() -> &'static [u64; 512] {
        &IQ2_XS_GRID
    }

    /// Dot a packed row against f32 activations using one block of scratch.
    pub fn dot(src: &[u8], x: &[f32]) -> f32 {
        dot_blocks::<BLOCK_BYTES>(src, x, dequant)
    }

    /// Decode complete IQ2_XS blocks, with one codebook entry per eight values.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % BLOCK_VALUES, 0);
        assert_eq!(src.len(), out.len() / BLOCK_VALUES * BLOCK_BYTES);
        for (block, values) in src
            .chunks_exact(BLOCK_BYTES)
            .zip(out.chunks_exact_mut(BLOCK_VALUES))
        {
            let block_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let codes = &block[2..66];
            let scales = &block[66..74];
            for (sub, result) in values.chunks_exact_mut(32).enumerate() {
                let packed_scale = scales[sub];
                let low_scale = block_scale * (0.5 + f32::from(packed_scale & 0xf)) * 0.25;
                let high_scale = block_scale * (0.5 + f32::from(packed_scale >> 4)) * 0.25;
                for (group, octet) in result.chunks_exact_mut(8).enumerate() {
                    let at = sub * 8 + group * 2;
                    let word = u16::from_le_bytes([codes[at], codes[at + 1]]);
                    let magnitudes = IQ2_XS_GRID[usize::from(word & 0x1ff)].to_le_bytes();
                    let mask = complete_sign_mask((word >> 9) as u8);
                    let multiplier = if group < 2 { low_scale } else { high_scale };
                    for (index, magnitude) in magnitudes.into_iter().enumerate() {
                        octet[index] = signed_magnitude(magnitude, multiplier, mask, index);
                    }
                }
            }
        }
    }
}

/// IQ3_XXS: a block scale, 64 codebook indices, and eight 32-bit words
/// with four seven-bit sign codes followed by a four-bit scale.
pub mod iq3_xxs {
    use super::*;

    /// Size of one packed block in bytes.
    pub const BLOCK_BYTES: usize = 2 + 64 + 32;

    /// Four unsigned magnitudes per grid entry, in packed little-endian order.
    pub fn codebook() -> &'static [u32; 256] {
        &IQ3_XXS_GRID
    }

    /// Dot a packed row against f32 activations using one block of scratch.
    pub fn dot(src: &[u8], x: &[f32]) -> f32 {
        dot_blocks::<BLOCK_BYTES>(src, x, dequant)
    }

    /// Decode complete IQ3_XXS blocks, with two codebook entries per eight values.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % BLOCK_VALUES, 0);
        assert_eq!(src.len(), out.len() / BLOCK_VALUES * BLOCK_BYTES);
        for (block, values) in src
            .chunks_exact(BLOCK_BYTES)
            .zip(out.chunks_exact_mut(BLOCK_VALUES))
        {
            let block_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let codes = &block[2..66];
            let scales_and_signs = &block[66..98];
            for (sub, result) in values.chunks_exact_mut(32).enumerate() {
                let at = sub * 4;
                let packed = u32::from_le_bytes(scales_and_signs[at..at + 4].try_into().unwrap());
                let multiplier = block_scale * (0.5 + (packed >> 28) as f32) * 0.5;
                for (group, octet) in result.chunks_exact_mut(8).enumerate() {
                    let at = sub * 8 + group * 2;
                    let low = IQ3_XXS_GRID[usize::from(codes[at])].to_le_bytes();
                    let high = IQ3_XXS_GRID[usize::from(codes[at + 1])].to_le_bytes();
                    let mask = complete_sign_mask(((packed >> (7 * group)) & 127) as u8);
                    for (index, magnitude) in low.into_iter().chain(high).enumerate() {
                        octet[index] = signed_magnitude(magnitude, multiplier, mask, index);
                    }
                }
            }
        }
    }
}

/// IQ3_S: a block scale, 64 low codebook indices, eight high index bits,
/// 32 sign masks, and four bytes of packed sub-block scales.
pub mod iq3_s {
    use super::*;

    /// Size of one packed block in bytes.
    pub const BLOCK_BYTES: usize = 2 + 64 + 8 + 32 + 4;

    /// Four unsigned magnitudes per grid entry, in packed little-endian order.
    pub fn codebook() -> &'static [u32; 512] {
        &IQ3_S_GRID
    }

    /// Dot a packed row against f32 activations without expanding the full row.
    pub fn dot(src: &[u8], x: &[f32]) -> f32 {
        dot_blocks::<BLOCK_BYTES>(src, x, dequant)
    }

    /// Decode complete IQ3_S blocks. Each codebook entry gives four magnitudes.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % BLOCK_VALUES, 0);
        assert_eq!(src.len(), out.len() / BLOCK_VALUES * BLOCK_BYTES);
        for (block, values) in src
            .chunks_exact(BLOCK_BYTES)
            .zip(out.chunks_exact_mut(BLOCK_VALUES))
        {
            let block_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let indices_low = &block[2..66];
            let indices_high = &block[66..74];
            let signs = &block[74..106];
            let scales = &block[106..110];
            for (sub, result) in values.chunks_exact_mut(32).enumerate() {
                let scale = (scales[sub / 2] >> (4 * (sub % 2))) & 0xf;
                let multiplier = block_scale * f32::from(1 + 2 * scale);
                for (group, magnitudes) in result.chunks_exact_mut(4).enumerate() {
                    let low = usize::from(indices_low[sub * 8 + group]);
                    let high = usize::from((indices_high[sub] >> group) & 1);
                    let code = IQ3_S_GRID[low | (high << 8)].to_le_bytes();
                    let mask = signs[sub * 4 + group / 2] >> (4 * (group % 2));
                    for (index, magnitude) in code.into_iter().enumerate() {
                        let sign = if mask & (1 << index) == 0 { 1.0 } else { -1.0 };
                        magnitudes[index] = multiplier * f32::from(magnitude) * sign;
                    }
                }
            }
        }
    }
}

/// IQ4_XS: a block scale, eight signed six-bit sub-block scales, and a
/// four-bit nonlinear codebook index per value.
pub mod iq4_xs {
    use super::*;

    /// Size of one packed block in bytes.
    pub const BLOCK_BYTES: usize = 2 + 2 + 4 + 128;

    /// Signed magnitudes indexed by each four-bit code.
    pub fn codebook() -> &'static [i8; 16] {
        &IQ4_NL_VALUES
    }

    /// Dot a packed row against f32 activations without expanding the full row.
    pub fn dot(src: &[u8], x: &[f32]) -> f32 {
        dot_blocks::<BLOCK_BYTES>(src, x, dequant)
    }

    /// Decode complete IQ4_XS blocks. Each quant byte covers indices 16 apart.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % BLOCK_VALUES, 0);
        assert_eq!(src.len(), out.len() / BLOCK_VALUES * BLOCK_BYTES);
        for (block, values) in src
            .chunks_exact(BLOCK_BYTES)
            .zip(out.chunks_exact_mut(BLOCK_VALUES))
        {
            let block_scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let scales_high = u16::from_le_bytes([block[2], block[3]]);
            let scales_low = &block[4..8];
            let quants = &block[8..];
            for (sub, result) in values.chunks_exact_mut(32).enumerate() {
                let low = u16::from((scales_low[sub / 2] >> (4 * (sub % 2))) & 0xf);
                let high = (scales_high >> (2 * sub)) & 3;
                let scale = block_scale * f32::from((low | (high << 4)) as i16 - 32);
                for (index, &byte) in quants[sub * 16..][..16].iter().enumerate() {
                    result[index] = scale * f32::from(IQ4_NL_VALUES[usize::from(byte & 0xf)]);
                    result[index + 16] = scale * f32::from(IQ4_NL_VALUES[usize::from(byte >> 4)]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_layout_matches_ggml_reference() {
        // Expected hashes came from llama.cpp b11223's libggml-base. A varied
        // byte pattern exercises the upper codebook bank, signs, all scale
        // planes and both nibbles. Scales are overwritten with finite f16.
        for (bytes, decode, expected) in [
            (
                iq2_xs::BLOCK_BYTES,
                iq2_xs::dequant as fn(&[u8], &mut [f32]),
                0xb32a_637f_2e9d_a4c6u64,
            ),
            (
                iq3_xxs::BLOCK_BYTES,
                iq3_xxs::dequant,
                0x73b7_140e_88b5_506du64,
            ),
            (
                iq3_s::BLOCK_BYTES,
                iq3_s::dequant as fn(&[u8], &mut [f32]),
                0x4af6_2a98_4fb6_1c32u64,
            ),
            (
                iq4_xs::BLOCK_BYTES,
                iq4_xs::dequant,
                0x24ba_deee_d296_6033u64,
            ),
        ] {
            let mut seed = 0x8a6c_d151u32;
            let mut source: Vec<u8> = (0..32 * bytes)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            for (i, block) in source.chunks_exact_mut(bytes).enumerate() {
                let scale = 0x3000 + 13 * i as u16;
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let mut output = vec![0.0; 32 * BLOCK_VALUES];
            decode(&source, &mut output);
            let actual = output
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
                });
            assert_eq!(actual, expected);
        }
    }
}
