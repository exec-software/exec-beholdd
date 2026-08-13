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

use crate::{AttentionConfig, Device, DeviceError, IncrementalAttentionConfig, RopeLayout, Weight};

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
    fn validate_storage(&self, w: &Weight<'_>) -> Result<usize, DeviceError> {
        let n = w.rows.checked_mul(w.cols).ok_or_else(|| {
            DeviceError::Shape(format!(
                "weight element count overflows for {}x{}",
                w.rows, w.cols
            ))
        })?;
        let (block_elements, block_bytes) =
            kquant::block_geometry(w.kind.0).ok_or_else(|| self.unsupported(w))?;
        if !w.cols.is_multiple_of(block_elements) {
            return Err(DeviceError::Shape(format!(
                "{}x{} {} weight has {} elements per row, not a whole number of \
                 {block_elements}-element blocks",
                w.rows,
                w.cols,
                w.cols,
                w.kind.name()
            )));
        }
        let blocks_per_row = w.cols / block_elements;
        let expected_bytes = w
            .rows
            .checked_mul(blocks_per_row)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .ok_or_else(|| {
                DeviceError::Shape(format!(
                    "weight byte count overflows for {}x{} {}",
                    w.rows,
                    w.cols,
                    w.kind.name()
                ))
            })?;
        if w.bytes.len() != expected_bytes {
            return Err(DeviceError::Shape(format!(
                "{}x{} {} weight needs {expected_bytes} bytes, got {}",
                w.rows,
                w.cols,
                w.kind.name(),
                w.bytes.len()
            )));
        }
        Ok(n)
    }

    fn dequant(&self, w: &Weight<'_>, out: &mut [f32]) -> Result<(), DeviceError> {
        let n = self.validate_storage(w)?;
        if out.len() != n {
            return Err(DeviceError::Shape(format!(
                "expected {n} floats, got {}",
                out.len()
            )));
        }
        match w.kind.0 {
            0 => {
                for (o, c) in out.iter_mut().zip(w.bytes.chunks_exact(4)) {
                    *o = f32::from_le_bytes(c.try_into().unwrap());
                }
            }
            1 => {
                for (o, c) in out.iter_mut().zip(w.bytes.chunks_exact(2)) {
                    *o = beholdd_core::f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()));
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
        // Validate the packed span before reserving the f32 scratch. A malformed public
        // `Weight` must not turn a three-byte input into a multi-gigabyte allocation.
        let weight_len = self.validate_storage(w)?;
        let scratch_bytes = weight_len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                DeviceError::Shape(format!(
                    "f32 scratch byte count overflows for {}x{}",
                    w.rows, w.cols
                ))
            })?;
        let mut tmp = Vec::new();
        tmp.try_reserve_exact(weight_len)
            .map_err(|_| DeviceError::Allocation {
                device: self.name(),
                bytes: scratch_bytes,
                purpose: "dequantized weight scratch",
            })?;
        tmp.resize(weight_len, 0.0f32);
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

    fn dequantize(&self, out: &mut [f32], weight: &Weight<'_>) -> Result<(), DeviceError> {
        self.dequant(weight, out)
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

    fn rmsnorm(
        &self,
        y: &mut [f32],
        x: &[f32],
        weight: Option<&[f32]>,
        eps: f32,
    ) -> Result<(), DeviceError> {
        if y.len() != x.len() {
            return Err(DeviceError::Shape(format!(
                "RMSNorm expected y={} to match x={}",
                x.len(),
                y.len()
            )));
        }
        if let Some(weight) = weight {
            if weight.len() != x.len() {
                return Err(DeviceError::Shape(format!(
                    "RMSNorm expected {} weights, got {}",
                    x.len(),
                    weight.len()
                )));
            }
        }
        if x.is_empty() {
            return Err(DeviceError::Shape("RMSNorm input cannot be empty".into()));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(DeviceError::Shape(format!(
                "RMSNorm epsilon must be finite and non-negative, got {eps}"
            )));
        }
        vecops::rmsnorm(y, x, weight, eps);
        Ok(())
    }

    fn softmax(&self, v: &mut [f32]) -> Result<(), DeviceError> {
        if v.is_empty() {
            return Err(DeviceError::Shape("softmax input cannot be empty".into()));
        }
        if v.iter().any(|value| value.is_nan()) {
            return Err(DeviceError::Shape(
                "softmax input cannot contain NaN".into(),
            ));
        }
        vecops::softmax(v);
        Ok(())
    }

    fn causal_attention(
        &self,
        out: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        config: AttentionConfig,
    ) -> Result<(), DeviceError> {
        let AttentionConfig {
            n_positions,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        } = config;
        if n_positions == 0 {
            return Err(DeviceError::Shape(
                "causal attention requires at least one position".into(),
            ));
        }
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(DeviceError::Shape(format!(
                "causal attention dimensions must be non-zero, got heads={n_heads} \
                 kv_heads={n_kv_heads} head_dim={head_dim}"
            )));
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(DeviceError::Shape(format!(
                "causal attention needs query heads divisible by kv heads, got \
                 {n_heads} and {n_kv_heads}"
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(DeviceError::Shape(format!(
                "causal attention scale must be positive and finite, got {scale}"
            )));
        }

        let elements = |heads: usize| {
            n_positions
                .checked_mul(heads)
                .and_then(|n| n.checked_mul(head_dim))
                .ok_or_else(|| {
                    DeviceError::Shape(format!(
                        "causal attention shape overflows: positions={n_positions} \
                         heads={heads} head_dim={head_dim}"
                    ))
                })
        };
        let q_len = elements(n_heads)?;
        let kv_len = elements(n_kv_heads)?;
        if out.len() != q_len || q.len() != q_len || k.len() != kv_len || v.len() != kv_len {
            return Err(DeviceError::Shape(format!(
                "causal attention expected out={q_len} q={q_len} k={kv_len} v={kv_len}, \
                 got out={} q={} k={} v={}",
                out.len(),
                q.len(),
                k.len(),
                v.len()
            )));
        }

        let group = n_heads / n_kv_heads;
        let score_bytes = n_positions
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| DeviceError::Shape("causal attention score bytes overflow".into()))?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(n_positions)
            .map_err(|_| DeviceError::Allocation {
                device: self.name(),
                bytes: score_bytes,
                purpose: "causal attention scores",
            })?;
        scores.resize(n_positions, 0.0f32);
        for position in 0..n_positions {
            for head in 0..n_heads {
                let kv_head = head / group;
                let q_start = (position * n_heads + head) * head_dim;
                let query = &q[q_start..q_start + head_dim];

                for (key_position, score) in scores[..=position].iter_mut().enumerate() {
                    let k_start = (key_position * n_kv_heads + kv_head) * head_dim;
                    let key = &k[k_start..k_start + head_dim];
                    let dot: f64 = query
                        .iter()
                        .zip(key)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum();
                    *score = (dot * scale as f64) as f32;
                }
                vecops::softmax(&mut scores[..=position]);

                let out_start = (position * n_heads + head) * head_dim;
                for dimension in 0..head_dim {
                    let mut sum = 0.0f64;
                    for (value_position, probability) in scores[..=position].iter().enumerate() {
                        let v_index =
                            (value_position * n_kv_heads + kv_head) * head_dim + dimension;
                        sum += *probability as f64 * v[v_index] as f64;
                    }
                    out[out_start + dimension] = sum as f32;
                }
            }
        }
        Ok(())
    }

    fn incremental_causal_attention(
        &self,
        out: &mut [f32],
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        config: IncrementalAttentionConfig,
    ) -> Result<(), DeviceError> {
        let IncrementalAttentionConfig {
            n_query_positions,
            query_start,
            n_kv_positions,
            n_heads,
            n_kv_heads,
            head_dim,
            scale,
        } = config;
        if n_query_positions == 0 {
            return Err(DeviceError::Shape(
                "incremental causal attention requires at least one query position".into(),
            ));
        }
        if n_kv_positions == 0 {
            return Err(DeviceError::Shape(
                "incremental causal attention requires at least one cached position".into(),
            ));
        }
        if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(DeviceError::Shape(format!(
                "incremental causal attention dimensions must be non-zero, got heads={n_heads} \
                 kv_heads={n_kv_heads} head_dim={head_dim}"
            )));
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(DeviceError::Shape(format!(
                "incremental causal attention needs query heads divisible by kv heads, got \
                 {n_heads} and {n_kv_heads}"
            )));
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(DeviceError::Shape(format!(
                "incremental causal attention scale must be positive and finite, got {scale}"
            )));
        }

        let query_end = query_start.checked_add(n_query_positions).ok_or_else(|| {
            DeviceError::Shape(format!(
                "incremental causal attention query range overflows: start={query_start} \
                 positions={n_query_positions}"
            ))
        })?;
        if query_end > n_kv_positions {
            return Err(DeviceError::Shape(format!(
                "incremental causal attention query range {query_start}..{query_end} exceeds \
                 {n_kv_positions} cached positions"
            )));
        }

        let query_len = n_query_positions
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| {
                DeviceError::Shape(format!(
                    "incremental causal attention query shape overflows: \
                     positions={n_query_positions} heads={n_heads} head_dim={head_dim}"
                ))
            })?;
        let cache_len = n_kv_positions
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| {
                DeviceError::Shape(format!(
                    "incremental causal attention cache shape overflows: \
                     positions={n_kv_positions} heads={n_kv_heads} head_dim={head_dim}"
                ))
            })?;
        if out.len() != query_len
            || q.len() != query_len
            || k_cache.len() != cache_len
            || v_cache.len() != cache_len
        {
            return Err(DeviceError::Shape(format!(
                "incremental causal attention expected out={query_len} q={query_len} \
                 k_cache={cache_len} v_cache={cache_len}, got out={} q={} k_cache={} v_cache={}",
                out.len(),
                q.len(),
                k_cache.len(),
                v_cache.len()
            )));
        }

        // The last query can see exactly `query_end` keys. Reserve all score storage
        // before touching output, so allocation failure has the same all-or-nothing
        // behavior as shape refusal.
        let score_bytes = query_end
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| {
                DeviceError::Shape("incremental causal attention score byte count overflows".into())
            })?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(query_end)
            .map_err(|_| DeviceError::Allocation {
                device: self.name(),
                bytes: score_bytes,
                purpose: "incremental causal attention scores",
            })?;
        scores.resize(query_end, 0.0f32);

        let group = n_heads / n_kv_heads;
        for query_position in 0..n_query_positions {
            let absolute_position = query_start + query_position;
            for head in 0..n_heads {
                let kv_head = head / group;
                let q_start = (query_position * n_heads + head) * head_dim;
                let query = &q[q_start..q_start + head_dim];

                for (key_position, score) in scores[..=absolute_position].iter_mut().enumerate() {
                    let k_start = (key_position * n_kv_heads + kv_head) * head_dim;
                    let key = &k_cache[k_start..k_start + head_dim];
                    let dot: f64 = query
                        .iter()
                        .zip(key)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum();
                    *score = (dot * scale as f64) as f32;
                }
                vecops::softmax(&mut scores[..=absolute_position]);

                let out_start = (query_position * n_heads + head) * head_dim;
                for dimension in 0..head_dim {
                    let mut sum = 0.0f64;
                    for (value_position, probability) in
                        scores[..=absolute_position].iter().enumerate()
                    {
                        let v_index =
                            (value_position * n_kv_heads + kv_head) * head_dim + dimension;
                        sum += *probability as f64 * v_cache[v_index] as f64;
                    }
                    out[out_start + dimension] = sum as f32;
                }
            }
        }
        Ok(())
    }

    fn add_in_place(&self, output: &mut [f32], residual: &[f32]) -> Result<(), DeviceError> {
        if output.len() != residual.len() {
            return Err(DeviceError::Shape(format!(
                "residual add expected output={} to match residual={}",
                output.len(),
                residual.len()
            )));
        }
        for (value, residual) in output.iter_mut().zip(residual) {
            *value += residual;
        }
        Ok(())
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32], limit: f32) -> Result<(), DeviceError> {
        if gate.len() != up.len() {
            return Err(DeviceError::Shape(format!(
                "SwiGLU expected gate={} to match up={}",
                gate.len(),
                up.len()
            )));
        }
        if !limit.is_finite() || limit < 0.0 {
            return Err(DeviceError::Shape(format!(
                "SwiGLU limit must be finite and non-negative, got {limit}"
            )));
        }
        vecops::swiglu(gate, up, limit);
        Ok(())
    }

    fn rope(
        &self,
        x: &mut [f32],
        cos: &[f32],
        sin: &[f32],
        layout: RopeLayout,
        inverse: bool,
    ) -> Result<(), DeviceError> {
        let expected = cos
            .len()
            .checked_mul(2)
            .ok_or_else(|| DeviceError::Shape("RoPE coordinate count overflows".into()))?;
        if sin.len() != cos.len() || x.len() != expected {
            return Err(DeviceError::Shape(format!(
                "RoPE expected x={expected}, cos={} and sin={}, got x={} cos={} sin={}",
                cos.len(),
                cos.len(),
                x.len(),
                cos.len(),
                sin.len()
            )));
        }
        match layout {
            RopeLayout::Interleaved => vecops::rope_apply(x, cos, sin, inverse),
            RopeLayout::SplitHalf => vecops::rope_apply_split_half(x, cos, sin, inverse),
        }
        Ok(())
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
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(8),
            rows: 1,
            cols: 32,
        };
        let x = vec![1.0f32; 32];
        let expect: f32 = vals.iter().map(|v| 0.5 * *v as f32).sum();

        let mut y = [99.0f32];
        cpu.matvec(&mut y, &x, &w).unwrap();
        assert_eq!(y[0], expect, "matvec must overwrite");

        let mut y2 = [10.0f32];
        cpu.matvec_add(&mut y2, &x, &w, 2.0).unwrap();
        assert_eq!(
            y2[0],
            10.0 + expect * 2.0,
            "matvec_add must accumulate and scale"
        );
    }

    /// An unsupported format is REFUSED with a message naming the device and the format.
    /// Falling back silently would make a model's numerics depend on where it ran.
    #[test]
    fn an_undecodable_format_is_refused_by_name() {
        let cpu = Cpu::new();
        let bytes = vec![0u8; 256];
        // 23 = IQ4_XS, deliberately not implemented.
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(23),
            rows: 1,
            cols: 256,
        };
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
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(8),
            rows: 1,
            cols: 32,
        };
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
        let w = Weight {
            bytes: &bytes,
            kind: GgmlType(8),
            rows: 8,
            cols: 32,
        };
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
        for code in [0u32, 1, 8, 12, 13, 14, 30] {
            assert!(cpu.supports(GgmlType(code)), "should support {code}");
        }
        for code in [23u32, 16, 9999] {
            assert!(!cpu.supports(GgmlType(code)), "should refuse {code}");
        }
    }

    #[test]
    fn rope_layout_is_explicitly_routed() {
        let cpu = Cpu::new();
        let (cos, sin) = ([0.0f32, 0.0], [1.0f32, 1.0]);

        let mut interleaved = [1.0f32, 2.0, 3.0, 4.0];
        cpu.rope(&mut interleaved, &cos, &sin, RopeLayout::Interleaved, false)
            .unwrap();
        assert_eq!(interleaved, [-2.0, 1.0, -4.0, 3.0]);

        let mut split_half = [1.0f32, 2.0, 3.0, 4.0];
        cpu.rope(&mut split_half, &cos, &sin, RopeLayout::SplitHalf, false)
            .unwrap();
        assert_eq!(split_half, [-3.0, -4.0, 1.0, 2.0]);

        cpu.rope(&mut split_half, &cos, &sin, RopeLayout::SplitHalf, true)
            .unwrap();
        assert_eq!(split_half, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn causal_attention_matches_a_known_softmax_result() {
        let cpu = Cpu::new();
        let q = [1.0f32, 0.0, 1.0, 0.0];
        let k = [0.0f32, 0.0, 3.0f32.ln(), 0.0];
        let v = [2.0f32, 4.0, 6.0, 8.0];
        let mut out = [0.0f32; 4];

        let config = AttentionConfig {
            n_positions: 2,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 2,
            scale: 1.0,
        };
        cpu.causal_attention(&mut out, &q, &k, &v, config).unwrap();

        // Position zero has one visible value. At position one the scores are
        // [0, ln(3)], hence probabilities [1/4, 3/4].
        let expected = [2.0f32, 4.0, 5.0, 7.0];
        for (actual, expected) in out.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }

    #[test]
    fn causal_attention_masks_the_future_and_maps_gqa_groups_contiguously() {
        let cpu = Cpu::new();
        // Four query heads in two contiguous groups. Zero keys make every visible
        // position equiprobable, isolating the causal mask and head mapping.
        let q = [0.0f32; 8];
        let k = [0.0f32; 4];
        // [position][kv_head]: future values are deliberately very different.
        let v = [1.0f32, 10.0, 3.0, 30.0];
        let mut out = [f32::NAN; 8];

        let config = AttentionConfig {
            n_positions: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 1,
            scale: 1.0,
        };
        cpu.causal_attention(&mut out, &q, &k, &v, config).unwrap();

        assert_eq!(
            out,
            [
                1.0, 1.0, 10.0, 10.0, // t=0: the future is excluded
                2.0, 2.0, 20.0, 20.0, // t=1: mean of both visible positions
            ]
        );
    }

    #[test]
    fn causal_attention_refuses_bad_shapes_before_touching_output() {
        let cpu = Cpu::new();
        let mut out = [123.0f32; 4];

        let mut config = AttentionConfig {
            n_positions: 0,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 1,
            scale: 1.0,
        };
        let error = cpu
            .causal_attention(&mut out, &[], &[], &[], config)
            .unwrap_err();
        assert!(error.to_string().contains("at least one position"));
        assert_eq!(out, [123.0; 4]);

        config = AttentionConfig {
            n_positions: 1,
            n_heads: 4,
            n_kv_heads: 3,
            head_dim: 1,
            scale: 1.0,
        };
        let error = cpu
            .causal_attention(&mut out, &[0.0; 4], &[0.0; 4], &[0.0; 4], config)
            .unwrap_err();
        assert!(error.to_string().contains("divisible"));
        assert_eq!(out, [123.0; 4]);

        config.n_kv_heads = 2;
        let error = cpu
            .causal_attention(&mut out, &[0.0; 3], &[0.0; 2], &[0.0; 2], config)
            .unwrap_err();
        assert!(error.to_string().contains("expected out=4 q=4 k=2 v=2"));
        assert_eq!(out, [123.0; 4]);

        config = AttentionConfig {
            n_positions: 4,
            n_heads: 1,
            n_kv_heads: 1,
            head_dim: 1,
            scale: f32::NAN,
        };
        let error = cpu
            .causal_attention(&mut out, &[0.0; 4], &[0.0; 4], &[0.0; 4], config)
            .unwrap_err();
        assert!(error.to_string().contains("positive and finite"));
        assert_eq!(out, [123.0; 4]);
    }

    #[test]
    fn incremental_attention_matches_the_corresponding_full_sequence_chunk() {
        let cpu = Cpu::new();
        let q: Vec<f32> = (0..24)
            .map(|index| ((index as f32 + 1.0) * 0.37).sin())
            .collect();
        let k: Vec<f32> = (0..12)
            .map(|index| ((index as f32 + 2.0) * 0.23).cos())
            .collect();
        let v: Vec<f32> = (0..12).map(|index| index as f32 * 0.5 - 2.0).collect();
        let full_config = AttentionConfig {
            n_positions: 3,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 2,
            scale: 0.5,
        };
        let mut full = vec![0.0f32; q.len()];
        cpu.causal_attention(&mut full, &q, &k, &v, full_config)
            .unwrap();

        let first_new_element = full_config.n_heads * full_config.head_dim;
        let mut incremental = vec![0.0f32; full.len() - first_new_element];
        cpu.incremental_causal_attention(
            &mut incremental,
            &q[first_new_element..],
            &k,
            &v,
            IncrementalAttentionConfig {
                n_query_positions: 2,
                query_start: 1,
                n_kv_positions: 3,
                n_heads: full_config.n_heads,
                n_kv_heads: full_config.n_kv_heads,
                head_dim: full_config.head_dim,
                scale: full_config.scale,
            },
        )
        .unwrap();

        for (actual, expected) in incremental.iter().zip(&full[first_new_element..]) {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "incremental attention must use identical arithmetic"
            );
        }
    }

    #[test]
    fn incremental_attention_uses_absolute_position_and_masks_later_cache_entries() {
        let cpu = Cpu::new();
        // The query is at absolute position one. The third cache entry is present but
        // still in its future and must not affect the result. Visible scores are
        // [0, ln(3)], hence probabilities [1/4, 3/4].
        let q = [1.0f32];
        let k = [0.0f32, 3.0f32.ln(), 100.0];
        let v = [2.0f32, 6.0, 10_000.0];
        let mut out = [f32::NAN];
        cpu.incremental_causal_attention(
            &mut out,
            &q,
            &k,
            &v,
            IncrementalAttentionConfig {
                n_query_positions: 1,
                query_start: 1,
                n_kv_positions: 3,
                n_heads: 1,
                n_kv_heads: 1,
                head_dim: 1,
                scale: 1.0,
            },
        )
        .unwrap();
        assert!((out[0] - 5.0).abs() < 1e-6, "got {}", out[0]);
    }

    #[test]
    fn incremental_attention_refuses_invalid_ranges_and_shapes_without_touching_output() {
        let cpu = Cpu::new();
        let mut out = [123.0f32; 2];
        let base = IncrementalAttentionConfig {
            n_query_positions: 1,
            query_start: 2,
            n_kv_positions: 3,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 1,
            scale: 1.0,
        };

        let error = cpu
            .incremental_causal_attention(
                &mut out,
                &[0.0; 2],
                &[0.0; 3],
                &[0.0; 3],
                IncrementalAttentionConfig {
                    query_start: usize::MAX,
                    ..base
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("query range overflows"));
        assert_eq!(out, [123.0; 2]);

        let error = cpu
            .incremental_causal_attention(
                &mut out,
                &[0.0; 2],
                &[0.0; 3],
                &[0.0; 3],
                IncrementalAttentionConfig {
                    query_start: 3,
                    ..base
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("exceeds 3 cached positions"));
        assert_eq!(out, [123.0; 2]);

        let error = cpu
            .incremental_causal_attention(&mut out, &[0.0], &[0.0; 3], &[0.0; 3], base)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("expected out=2 q=2 k_cache=3 v_cache=3"));
        assert_eq!(out, [123.0; 2]);

        let error = cpu
            .incremental_causal_attention(
                &mut out,
                &[0.0; 2],
                &[0.0; 3],
                &[0.0; 3],
                IncrementalAttentionConfig {
                    scale: f32::NAN,
                    ..base
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("positive and finite"));
        assert_eq!(out, [123.0; 2]);

        let error = cpu
            .incremental_causal_attention(
                &mut out,
                &[0.0; 2],
                &[0.0; 3],
                &[0.0; 3],
                IncrementalAttentionConfig {
                    n_query_positions: 0,
                    ..base
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("at least one query position"));
        assert_eq!(out, [123.0; 2]);
    }

    #[test]
    fn dequantize_decodes_the_complete_weight_and_requires_exact_output_shape() {
        let cpu = Cpu::new();
        let bytes: Vec<u8> = [1.0f32, -2.5, 3.25]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let weight = Weight {
            bytes: &bytes,
            kind: GgmlType(0),
            rows: 1,
            cols: 3,
        };

        let mut out = [0.0f32; 3];
        cpu.dequantize(&mut out, &weight).unwrap();
        assert_eq!(out, [1.0, -2.5, 3.25]);

        let mut wrong = [9.0f32; 2];
        let error = cpu.dequantize(&mut wrong, &weight).unwrap_err();
        assert!(error.to_string().contains("expected 3 floats, got 2"));
        assert_eq!(wrong, [9.0; 2], "a refused decode must not touch output");
    }

    #[test]
    fn dequantize_supports_f16_and_refuses_incomplete_storage() {
        let cpu = Cpu::new();
        let bits = [f16_bits(1.0), f16_bits(-2.0)];
        let bytes: Vec<u8> = bits.into_iter().flat_map(u16::to_le_bytes).collect();
        let weight = Weight {
            bytes: &bytes,
            kind: GgmlType(1),
            rows: 1,
            cols: 2,
        };
        let mut out = [0.0f32; 2];
        cpu.dequantize(&mut out, &weight).unwrap();
        assert_eq!(out, [1.0, -2.0]);

        let incomplete = Weight {
            bytes: &bytes[..3],
            ..weight
        };
        let error = cpu.dequantize(&mut out, &incomplete).unwrap_err();
        assert!(error.to_string().contains("needs 4 bytes, got 3"));
    }

    #[test]
    fn shape_sensitive_small_ops_return_errors_instead_of_panicking() {
        let cpu = Cpu::new();

        let mut rms_out = [7.0f32; 2];
        let error = cpu.rmsnorm(&mut rms_out, &[1.0], None, 1e-6).unwrap_err();
        assert!(error.to_string().contains("RMSNorm"));
        assert_eq!(rms_out, [7.0; 2]);

        let mut gate = [3.0f32; 2];
        let error = cpu.swiglu(&mut gate, &[1.0], 0.0).unwrap_err();
        assert!(error.to_string().contains("SwiGLU"));
        assert_eq!(gate, [3.0; 2]);

        let mut residual_out = [3.0f32; 2];
        let error = cpu.add_in_place(&mut residual_out, &[1.0]).unwrap_err();
        assert!(error.to_string().contains("residual add"));
        assert_eq!(residual_out, [3.0; 2]);

        let error = cpu.softmax(&mut []).unwrap_err();
        assert!(error.to_string().contains("softmax input cannot be empty"));
        let mut nan_logits = [f32::NAN, 0.0];
        let error = cpu.softmax(&mut nan_logits).unwrap_err();
        assert!(error.to_string().contains("cannot contain NaN"));
        assert!(nan_logits[0].is_nan());
        assert_eq!(nan_logits[1], 0.0);

        let mut coordinates = [1.0f32; 4];
        let error = cpu
            .rope(
                &mut coordinates,
                &[1.0, 1.0],
                &[0.0],
                RopeLayout::SplitHalf,
                false,
            )
            .unwrap_err();
        assert!(error.to_string().contains("RoPE"));
        assert_eq!(coordinates, [1.0; 4]);
    }
}
