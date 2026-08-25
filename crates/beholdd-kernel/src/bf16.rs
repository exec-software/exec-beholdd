//! bf16 matvec: the embedding and the output head.
//!
//! Not a quantised format and not a small matmul. An lm_head is `[vocab][dim]` — for
//! DeepSeek-V4 that is 129,280 x 4096, i.e. **529 M multiply-accumulates and 1.06 GB of
//! weight reads for a single token**, larger than any individual expert. It is the one
//! place in a decode step where a single parallel region has enough work to amortise
//! anything, which is why it is also the control case in the threading measurements: it
//! ran unchanged at 0.020 s whether given 16 threads or 32, while everything built from
//! small regions got up to 24.8x worse.
//!
//! Weights stay bf16 in memory. Widening to f32 at load would double the bytes this
//! reads, and for a bandwidth-bound matvec bytes are the cost.

use beholdd_core::bf16_to_f32;

/// The scalar definition. Overwrites `y`.
pub fn matvec_scalar(y: &mut [f32], x: &[f32], w: &[u16], rows: usize, cols: usize) {
    assert_eq!(x.len(), cols);
    assert_eq!(y.len(), rows);
    assert_eq!(w.len(), rows * cols);
    for (r, out) in y.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (i, &b) in row.iter().enumerate() {
            acc += bf16_to_f32(b) * x[i];
        }
        *out = acc;
    }
}

/// AVX-512 where available, scalar otherwise.
pub fn matvec(y: &mut [f32], x: &[f32], w: &[u16], rows: usize, cols: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: feature checked; lengths asserted inside.
            unsafe { return avx512::matvec(y, x, w, rows, cols) };
        }
    }
    matvec_scalar(y, x, w, rows, cols);
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    //! bf16 -> f32 is a widen and a 16-bit shift, so the inner loop is three
    //! instructions. Four independent accumulators, because a single FMA chain is
    //! latency-bound rather than throughput-bound at this width.
    //!
    //! f32 accumulation rather than f64: the inputs are bf16 (eight mantissa bits) to
    //! begin with, and four independent 16-lane chains summing `cols` terms is better
    //! conditioned than one serial f64 chain, not worse.
    use std::arch::x86_64::*;

    use beholdd_core::bf16_to_f32;

    /// # Safety
    /// Requires `avx512f`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn matvec(y: &mut [f32], x: &[f32], w: &[u16], rows: usize, cols: usize) {
        assert_eq!(x.len(), cols);
        assert_eq!(y.len(), rows);
        assert_eq!(w.len(), rows * cols);
        unsafe {
            for (r, out) in y.iter_mut().enumerate() {
                let row = w.as_ptr().add(r * cols);
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let mut i = 0usize;
                while i + 64 <= cols {
                    for (k, acc) in [&mut a0, &mut a1, &mut a2, &mut a3].into_iter().enumerate() {
                        let off = i + k * 16;
                        let r16 = _mm256_loadu_si256(row.add(off) as *const __m256i);
                        let w32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(r16), 16);
                        *acc = _mm512_fmadd_ps(
                            _mm512_castsi512_ps(w32),
                            _mm512_loadu_ps(x.as_ptr().add(off)),
                            *acc,
                        );
                    }
                    i += 64;
                }
                let mut acc = _mm512_reduce_add_ps(_mm512_add_ps(
                    _mm512_add_ps(a0, a1),
                    _mm512_add_ps(a2, a3),
                ));
                while i < cols {
                    acc += bf16_to_f32(*row.add(i)) * *x.get_unchecked(i);
                    i += 1;
                }
                *out = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    #[test]
    fn scalar_matches_hand_computation() {
        let w = vec![bf(1.0), bf(2.0), bf(-0.5), bf(4.0)];
        let x = vec![3.0f32, 5.0, 8.0, 0.25];
        let mut y = [0.0f32];
        matvec_scalar(&mut y, &x, &w, 1, 4);
        // 3 + 10 - 4 + 1 = 10
        assert_eq!(y[0], 10.0);
    }

    /// Gate M0.2 for bf16. Tolerance 1e-5: eight mantissa bits in the weights, and the
    /// paths differ only in summation order over `cols` terms.
    #[test]
    fn vector_agrees_with_the_definition() {
        for (rows, cols) in [(37usize, 4096usize), (8, 64), (5, 100), (1, 6144)] {
            let w: Vec<u16> = (0..rows * cols)
                .map(|i| bf(((i as f32) * 0.013).sin() * 0.4))
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.021).cos() * 0.6)
                .collect();
            let mut a = vec![0.0f32; rows];
            let mut b = vec![0.0f32; rows];
            matvec_scalar(&mut a, &x, &w, rows, cols);
            matvec(&mut b, &x, &w, rows, cols);
            let rms = (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / rows as f64).sqrt();
            let worst = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (*p as f64 - *q as f64).abs())
                .fold(0.0f64, f64::max);
            assert!(rms > 0.0, "{rows}x{cols}: degenerate");
            assert!(
                worst / rms < 1e-5,
                "{rows}x{cols}: {:.2e} relative",
                worst / rms
            );
        }
    }
}
