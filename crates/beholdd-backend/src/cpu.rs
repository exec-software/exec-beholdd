//! The CPU device: the correctness reference, and a real target on unified memory.
//!
//! This implementation is never deleted and never allowed to rot. Every other backend is
//! checked against it, which is the discipline that made the previous engine trustworthy
//! — a GPU path with no reference is a GPU path nobody can debug.
//!
//! It is also not a toy. On a unified-memory part the CPU sees the same bandwidth the
//! iGPU does, and a streamed MoE spends most of a token moving expert bytes rather than
//! doing arithmetic on them.
//!
//! # Threading
//!
//! There is none here yet, deliberately. The measurement that governs it says the cost
//! is per fork/join barrier rather than per flop — 9.5x from a thread-count default on
//! small regions, while one big region was unchanged and a pure-vector control was 22%
//! *faster*. So threading belongs where the whole call graph is visible, not sprinkled
//! inside each operator, and `beholdd-kernel::vecops::Granularity` is how a kernel tells
//! the scheduler what it is about to do.

use beholdd_format::GgmlType;
use beholdd_kernel::{bf16, fp8, kquant, mxfp4, vecops};

use crate::{Device, DeviceError, Weight};

/// Arithmetic on the host CPU.
#[derive(Debug, Default, Clone, Copy)]
pub struct Cpu;

impl Cpu {
    /// A new CPU device.
    pub fn new() -> Self {
        Cpu
    }

    /// Dequantise a whole weight row-major into `out`.
    ///
    /// Used by the block-quantised GGUF formats, whose blocks span a row and cannot be
    /// consumed by a matvec that walks elements. This is the honest cost of those
    /// formats on the first pass: they are decoded, then multiplied. Fusing the two is a
    /// real optimisation and is deliberately not being guessed at before there is a
    /// forward pass to measure it against.
    fn dequant(&self, w: &Weight<'_>, out: &mut [f32]) -> Result<(), DeviceError> {
        let n = w.rows * w.cols;
        if out.len() != n {
            return Err(DeviceError::Shape(format!("expected {n} floats, got {}", out.len())));
        }
        match w.kind.0 {
            0 => {
                for (o, c) in out.iter_mut().zip(w.bytes.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            30 => {
                for (o, c) in out.iter_mut().zip(w.bytes.chunks_exact(2)) {
                    *o = beholdd_core::bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
                }
            }
            8 => kquant::q8_0::dequant(w.bytes, out),
            12 => kquant::q4_k::dequant(w.bytes, out),
            13 => kquant::q5_k::dequant(w.bytes, out),
            14 => kquant::q6_k::dequant(w.bytes, out),
            _ => return Err(self.unsupported(w)),
        }
        Ok(())
    }

    fn unsupported(&self, w: &Weight<'_>) -> DeviceError {
        DeviceError::UnsupportedFormat {
            device: self.name(),
            kind: w.kind.name(),
            rows: w.rows,
            cols: w.cols,
        }
    }

    /// The shared body of `matvec` and `matvec_add`.
    ///
    /// `scale` multiplies the result before it lands, which is what an MoE's router
    /// weight is. Folding it here rather than in a separate pass over `y` saves a full
    /// traversal of the output per expert.
    fn run(
        &self,
        y: &mut [f32],
        x: &[f32],
        w: &Weight<'_>,
        scale: f32,
        accumulate: bool,
    ) -> Result<(), DeviceError> {
        if x.len() != w.cols || y.len() != w.rows {
            return Err(DeviceError::Shape(format!(
                "weight is {}x{}, got x={} y={}",
                w.rows,
                w.cols,
                x.len(),
                y.len()
            )));
        }

        // DEQUANTISE-THEN-MULTIPLY, for now, and this is the one place the engine
        // currently spends memory it does not have to.
        //
        // The packed-byte kernels (mxfp4, fp8, bf16) never materialise a float matrix,
        // which is the entire reason a streamed expert stays 12.6 MB instead of 100 MB.
        // They cannot be used here yet because they take the scale grid as a separate
        // argument, which is how SAFETENSORS stores it; GGUF interleaves scales into
        // each block of the row. Wiring them up means either a GGUF-shaped kernel or a
        // repack at load, and choosing between those before there is a forward pass to
        // measure is exactly the guess this project avoids.
        let mut tmp = vec![0.0f32; w.rows * w.cols];
        self.dequant(w, &mut tmp)?;
        for (r, out) in y.iter_mut().enumerate() {
            let row = &tmp[r * w.cols..(r + 1) * w.cols];
            let mut acc = 0.0f32;
            for (i, v) in row.iter().enumerate() {
                acc += v * x[i];
            }
            if accumulate {
                *out += acc * scale;
            } else {
                *out = acc * scale;
            }
        }
        Ok(())
    }
}

impl Device for Cpu {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn supports(&self, kind: GgmlType) -> bool {
        kquant::block_geometry(kind.0).is_some()
    }

    fn matvec(&self, y: &mut [f32], x: &[f32], w: &Weight<'_>) -> Result<(), DeviceError> {
        self.run(y, x, w, 1.0, false)
    }

    fn matvec_add(
        &self,
        y: &mut [f32],
        x: &[f32],
        w: &Weight<'_>,
        scale: f32,
    ) -> Result<(), DeviceError> {
        self.run(y, x, w, scale, true)
    }

    fn rmsnorm(&self, y: &mut [f32], x: &[f32], weight: Option<&[f32]>, eps: f32) {
        vecops::rmsnorm(y, x, weight, eps);
    }

    fn softmax(&self, v: &mut [f32]) {
        vecops::softmax(v);
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32], limit: f32) {
        vecops::swiglu(gate, up, limit);
    }

    fn rope(&self, x: &mut [f32], cos: &[f32], sin: &[f32], inverse: bool) {
        vecops::rope_apply(x, cos, sin, inverse);
    }
}

/// Keep the direct-kernel paths referenced so they cannot rot unnoticed.
///
/// `mxfp4`, `fp8` and `bf16` matvecs consume packed bytes without materialising a float
/// matrix, and they are what the SAFETENSORS path uses. The GGUF path above dequantises
/// first because its block formats interleave scales into the row. Both are real; wiring
/// the first into `Device` needs the scale grids that safetensors carries separately,
/// which arrives with the safetensors model loader.
#[allow(dead_code)]
fn direct_kernels_are_live() {
    let _ = mxfp4::matvec;
    let _ = fp8::matvec;
    let _ = bf16::matvec;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let man = ((bits >> 13) & 0x3FF) as u16;
        sign | ((exp as u16) << 10) | man
    }

    /// One Q8_0 block: scale 0.5, quants 1..32 in the first row.
    fn q8_row(scale: f32, vals: &[i8]) -> Vec<u8> {
        let mut v = Vec::new();
        for chunk in vals.chunks(32) {
            v.extend_from_slice(&f16_bits(scale).to_le_bytes());
            for i in 0..32 {
                v.push(*chunk.get(i).unwrap_or(&0) as u8);
            }
        }
        v
    }

    #[test]
    fn matvec_overwrites_and_matvec_add_accumulates() {
        let cpu = Cpu::new();
        let vals: Vec<i8> = (0..32).map(|i| (i % 5) as i8).collect();
        let bytes = q8_row(0.5, &vals);
        let w = Weight { bytes: &bytes, kind: GgmlType(8), rows: 1, cols: 32 };
        let x = vec![1.0f32; 32];
        let expect: f32 = vals.iter().map(|v| 0.5 * *v as f32).sum();

        let mut y = [99.0f32];
        cpu.matvec(&mut y, &x, &w).unwrap();
        assert_eq!(y[0], expect, "matvec must overwrite");

        let mut y2 = [10.0f32];
        cpu.matvec_add(&mut y2, &x, &w, 2.0).unwrap();
        assert_eq!(y2[0], 10.0 + expect * 2.0, "matvec_add must accumulate and scale");
    }

    /// An unsupported format is REFUSED with a message naming the device and the format.
    /// Falling back silently would make a model's numerics depend on where it ran.
    #[test]
    fn an_undecodable_format_is_refused_by_name() {
        let cpu = Cpu::new();
        let bytes = vec![0u8; 256];
        // 23 = IQ4_XS, deliberately not implemented.
        let w = Weight { bytes: &bytes, kind: GgmlType(23), rows: 1, cols: 256 };
        assert!(!cpu.supports(w.kind));
        let mut y = [0.0f32];
        let e = cpu.matvec(&mut y, &vec![0.0; 256], &w).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("cpu"), "must name the device: {msg}");
        assert!(msg.contains("IQ4_XS"), "must name the format: {msg}");
    }

    #[test]
    fn a_shape_mismatch_says_what_it_expected() {
        let cpu = Cpu::new();
        let bytes = q8_row(1.0, &[0i8; 32]);
        let w = Weight { bytes: &bytes, kind: GgmlType(8), rows: 1, cols: 32 };
        let mut y = [0.0f32];
        let e = cpu.matvec(&mut y, &[0.0; 8], &w).unwrap_err();
        assert!(e.to_string().contains("1x32"), "got: {e}");
    }

    /// Gate M1.3 in miniature: the same inputs must give bit-identical outputs. An
    /// engine that is not deterministic cannot be bisected.
    #[test]
    fn results_are_bit_identical_across_runs() {
        let cpu = Cpu::new();
        let vals: Vec<i8> = (0..256).map(|i| ((i * 7) % 61) as i8 - 30).collect();
        let bytes = q8_row(0.125, &vals);
        let w = Weight { bytes: &bytes, kind: GgmlType(8), rows: 8, cols: 32 };
        let x: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.3).sin()).collect();
        let mut a = vec![0.0f32; 8];
        let mut b = vec![0.0f32; 8];
        cpu.matvec(&mut a, &x, &w).unwrap();
        cpu.matvec(&mut b, &x, &w).unwrap();
        for (p, q) in a.iter().zip(&b) {
            assert_eq!(p.to_bits(), q.to_bits(), "not deterministic");
        }
    }

    #[test]
    fn supports_reports_the_formats_we_actually_decode() {
        let cpu = Cpu::new();
        for code in [0u32, 8, 12, 13, 14, 30] {
            assert!(cpu.supports(GgmlType(code)), "should support {code}");
        }
        for code in [23u32, 16, 9999] {
            assert!(!cpu.supports(GgmlType(code)), "should refuse {code}");
        }
    }
}
