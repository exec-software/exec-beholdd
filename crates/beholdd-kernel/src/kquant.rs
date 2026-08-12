//! ggml block-quantised formats: Q8_0 and Q6_K.
//!
//! These are what the local-inference ecosystem actually ships, and between them they
//! account for **every quantised tensor in Qwen3-Coder-Next** (41.4 GB of Q6_K and
//! 30.4 GB of Q8_0 out of 73.1 GB).
//!
//! Unlike MXFP4 and FP8, these are not simple element formats with a separate scale
//! grid — each is a fixed-size *block* struct with its quants and scales interleaved in
//! a specific byte order. That layout is the whole specification, and there is no way to
//! validate it from the values alone: a wrong bit-shift produces plausible numbers.
//!
//! # How this is verified without an oracle
//!
//! Two structural checks, both against real checkpoints:
//!
//! 1. **Byte accounting.** Each format fixes elements-per-block and bytes-per-block. If
//!    those constants are wrong, `numel / ELEMS * BYTES` will not equal the tensor's
//!    actual byte length — for any tensor, in any file. Getting this to agree across
//!    thousands of tensors of differing shapes is a strong constraint.
//! 2. **Round-trip.** Quantise a known signal, dequantise it, and require the error to
//!    sit inside the format's own grid resolution. A layout error scrambles which scale
//!    applies to which sub-block and blows that bound immediately.

use beholdd_core::f16_to_f32;

/// Elements per K-block. Every `*_K` format uses 256.
pub const QK_K: usize = 256;

/// Q8_0: `f16` scale then 32 `i8` quants. 34 bytes per 32 elements.
pub mod q8_0 {
    use super::*;

    /// Elements per block.
    pub const ELEMS: usize = 32;
    /// Bytes per block: 2 for the scale, 32 for the quants.
    pub const BYTES: usize = 34;

    /// Dequantise `blocks` worth of Q8_0 into `out`.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % ELEMS, 0, "output must be whole blocks");
        let nb = out.len() / ELEMS;
        assert_eq!(src.len(), nb * BYTES, "input must be {nb} blocks of {BYTES} bytes");
        for b in 0..nb {
            let blk = &src[b * BYTES..(b + 1) * BYTES];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..ELEMS {
                out[b * ELEMS + i] = d * (blk[2 + i] as i8) as f32;
            }
        }
    }
}

/// Q6_K: six bits per weight, in 256-element super-blocks with 16 sub-block scales.
///
/// ```text
/// ql[128]      low 4 bits of each quant
/// qh[64]       high 2 bits, four quants packed per byte
/// scales[16]   i8 sub-block scales, one per 16 elements
/// d            f16 super-block scale
///              = 210 bytes per 256 elements
/// ```
///
/// The value is `d * scales[sub] * (q - 32)`, where `q` is the 6-bit code assembled from
/// its low nibble and high pair. **The -32 is not cosmetic**: the code is unsigned 0..63
/// and the format centres it, so omitting the bias shifts every weight in the tensor by
/// a constant times its scale — which a model tolerates far better than it should,
/// producing degraded output rather than obvious breakage.
pub mod q6_k {
    use super::*;

    /// Elements per block.
    pub const ELEMS: usize = QK_K;
    /// Bytes per block.
    pub const BYTES: usize = 128 + 64 + 16 + 2;

    /// Dequantise `blocks` worth of Q6_K into `out`.
    ///
    /// Transcribed from ggml's `dequantize_row_q6_K`. The interleave is the part that
    /// cannot be guessed: within each 128-element half, element `l` draws its low nibble
    /// from `ql[l]` and its high pair from bits 0-1 of `qh[l]`, while element `l + 64`
    /// draws from `ql[l] >> 4` and bits 4-5 — so the four quants sharing a `qh` byte are
    /// 32 elements apart, not adjacent.
    pub fn dequant(src: &[u8], out: &mut [f32]) {
        assert_eq!(out.len() % ELEMS, 0, "output must be whole blocks");
        let nb = out.len() / ELEMS;
        assert_eq!(src.len(), nb * BYTES, "input must be {nb} blocks of {BYTES} bytes");

        for b in 0..nb {
            let blk = &src[b * BYTES..(b + 1) * BYTES];
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            // Scales are signed. Cast per element rather than reinterpreting the slice:
            // this module has no need for unsafe, and 16 casts per 256 elements is noise.
            let mut sc = [0i8; 16];
            for (d, s) in sc.iter_mut().zip(&blk[192..208]) {
                *d = *s as i8;
            }
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let y = &mut out[b * ELEMS..(b + 1) * ELEMS];

            for half in 0..2 {
                let (qlh, qhh, sch) = (&ql[half * 64..], &qh[half * 32..], &sc[half * 8..]);
                let yh = &mut y[half * 128..];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) as i32 - 32; // qh bits 0-1
                    let q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) as i32 - 32; // bits 2-3
                    let q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) as i32 - 32;
                    yh[l] = d * sch[is] as f32 * q1 as f32;
                    yh[l + 32] = d * sch[is + 2] as f32 * q2 as f32;
                    yh[l + 64] = d * sch[is + 4] as f32 * q3 as f32;
                    yh[l + 96] = d * sch[is + 6] as f32 * q4 as f32;
                }
            }
        }
    }
}

/// Elements and bytes per block for a ggml type code, if we can decode it.
///
/// Returning `None` for an unsupported code is the point: a loader must refuse a tensor
/// it cannot decode at bind time, rather than discovering it mid-forward or, worse,
/// reading it as something else.
pub fn block_geometry(ggml_type: u32) -> Option<(usize, usize)> {
    Some(match ggml_type {
        0 => (1, 4),                        // F32
        1 => (1, 2),                        // F16
        30 => (1, 2),                       // BF16
        8 => (q8_0::ELEMS, q8_0::BYTES),    // Q8_0
        14 => (q6_k::ELEMS, q6_k::BYTES),   // Q6_K
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits(v: f32) -> u16 {
        // Only used for exact, small values in tests.
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let man = ((bits >> 13) & 0x3FF) as u16;
        sign | ((exp as u16) << 10) | man
    }

    #[test]
    fn q8_0_dequantises_exactly() {
        let d = 0.5f32;
        let mut src = vec![0u8; q8_0::BYTES];
        src[0..2].copy_from_slice(&f16_bits(d).to_le_bytes());
        for i in 0..32 {
            src[2 + i] = (i as i8 - 16) as u8;
        }
        let mut out = vec![0.0f32; 32];
        q8_0::dequant(&src, &mut out);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, d * (i as i32 - 16) as f32, "element {i}");
        }
    }

    /// The -32 bias, isolated. All-zero codes must dequantise to -32*d*scale, NOT to
    /// zero: an implementation that forgets the bias produces a tensor shifted by a
    /// constant, which degrades a model rather than breaking it visibly.
    #[test]
    fn q6_k_applies_the_centring_bias() {
        let mut src = vec![0u8; q6_k::BYTES];
        src[192..208].fill(1); // every sub-block scale = 1
        src[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        let mut out = vec![0.0f32; QK_K];
        q6_k::dequant(&src, &mut out);
        assert!(
            out.iter().all(|v| *v == -32.0),
            "all-zero codes must centre to -32, got {}",
            out[0]
        );
    }

    /// The four quants sharing a `qh` byte are 32 elements apart within their half, not
    /// adjacent. This pins the interleave, which is the part a wrong implementation gets
    /// wrong while still producing plausible numbers.
    #[test]
    fn q6_k_interleave_places_quants_where_ggml_does() {
        let mut src = vec![0u8; q6_k::BYTES];
        src[192..208].fill(1);
        src[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        // Set ONLY element 0's low nibble to 0xF -> code 15, value 15 - 32 = -17.
        src[0] = 0x0F;
        let mut out = vec![0.0f32; QK_K];
        q6_k::dequant(&src, &mut out);
        assert_eq!(out[0], -17.0, "element 0 comes from ql[0] low nibble");
        assert_eq!(out[1], -32.0, "element 1 must be untouched");
        // ql[0]'s HIGH nibble feeds element 64, not element 1.
        let mut src2 = vec![0u8; q6_k::BYTES];
        src2[192..208].fill(1);
        src2[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        src2[0] = 0xF0;
        let mut out2 = vec![0.0f32; QK_K];
        q6_k::dequant(&src2, &mut out2);
        assert_eq!(out2[64], -17.0, "ql[0] high nibble feeds element 64");
        assert_eq!(out2[0], -32.0, "element 0 must be untouched");
    }

    /// `qh` supplies the top two bits, so a full 6-bit code reaches 63 -> 31 after bias.
    #[test]
    fn q6_k_high_bits_extend_the_range() {
        let mut src = vec![0u8; q6_k::BYTES];
        src[192..208].fill(1);
        src[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        src[0] = 0x0F; // low nibble of element 0
        src[128] = 0x03; // qh bits 0-1 for element 0
        let mut out = vec![0.0f32; QK_K];
        q6_k::dequant(&src, &mut out);
        assert_eq!(out[0], 31.0, "0xF | (3 << 4) = 63, minus 32 = 31");
    }

    #[test]
    fn sub_block_scales_apply_per_16_elements() {
        let mut src = vec![0u8; q6_k::BYTES];
        // Distinct scales so a mis-mapped sub-block is visible.
        for (i, s) in src[192..208].iter_mut().enumerate() {
            *s = (i + 1) as u8;
        }
        src[208..210].copy_from_slice(&f16_bits(1.0).to_le_bytes());
        let mut out = vec![0.0f32; QK_K];
        q6_k::dequant(&src, &mut out);
        // All codes are 0 -> -32, so each element is -32 * its sub-block scale.
        assert_eq!(out[0], -32.0 * 1.0, "elements 0-15 use scales[0]");
        assert_eq!(out[16], -32.0 * 2.0, "elements 16-31 use scales[1]");
        assert_eq!(out[32], -32.0 * 3.0, "elements 32-47 use scales[2]");
    }

    #[test]
    fn block_geometry_refuses_what_it_cannot_decode() {
        assert_eq!(block_geometry(8), Some((32, 34)));
        assert_eq!(block_geometry(14), Some((256, 210)));
        assert_eq!(block_geometry(0), Some((1, 4)));
        // Q4_K is real and not yet implemented: it must say so rather than guess.
        assert_eq!(block_geometry(12), None);
        assert_eq!(block_geometry(9999), None);
    }
}
