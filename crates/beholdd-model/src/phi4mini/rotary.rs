//! LongRoPE tables for the first 96 of each head's 128 coordinates.

use anyhow::{ensure, Result};
use beholdd_backend::{cpu::Cpu, Device, RopeLayout};
use sha2::{Digest, Sha256};

use super::{finite, HEAD};

pub(super) const ROTARY: usize = 96;
const PAIRS: usize = ROTARY / 2;
pub(super) const THETA: f32 = 10_000.;
pub(super) const SCALE: f32 = 1.190_238_1;

// SHA-256 of the 48 little-endian F32 long_factor entries from Microsoft's
// Phi-4-mini-instruct config. The short_factor vector consists entirely of 1s.
const LONG_HASH: &str = "71ee3eca648f61d1734bd9eccbdf950860b2c21e375ce29e8aedb11accc17b6b";

pub(super) struct Frequencies([f32; PAIRS]);

impl Frequencies {
    pub(super) fn new(factors: &[f32], long: bool) -> Result<Self> {
        ensure!(
            factors.len() == PAIRS,
            "invalid Phi-4 Mini LongRoPE factor count"
        );
        if long {
            let mut hash = Sha256::new();
            for f in factors {
                hash.update(f.to_le_bytes());
            }
            ensure!(
                format!("{:x}", hash.finalize()) == LONG_HASH,
                "unexpected Phi-4 Mini long factors"
            );
        } else {
            ensure!(
                factors.iter().all(|&f| f == 1.),
                "unexpected Phi-4 Mini short factors"
            );
        }
        Ok(Self(std::array::from_fn(|i| {
            1. / (factors[i] * THETA.powf(i as f32 / PAIRS as f32))
        })))
    }

    pub(super) fn at(&self, position: usize) -> Rotation {
        let mut cos = [0.; PAIRS];
        let mut sin = [0.; PAIRS];
        for (i, &inv) in self.0.iter().enumerate() {
            let (s, c) = (position as f32 * inv).sin_cos();
            cos[i] = c * SCALE;
            sin[i] = s * SCALE;
        }
        Rotation { cos, sin }
    }
}

pub(super) struct Rotation {
    cos: [f32; PAIRS],
    sin: [f32; PAIRS],
}

impl Rotation {
    pub(super) fn apply(&self, heads: &mut [f32]) -> Result<()> {
        ensure!(
            heads.len().is_multiple_of(HEAD),
            "misaligned Phi-4 Mini head"
        );
        for head in heads.chunks_exact_mut(HEAD) {
            Cpu.rope(
                &mut head[..ROTARY],
                &self.cos,
                &self.sin,
                RopeLayout::SplitHalf,
                false,
            )?;
        }
        finite(heads)
    }
}
