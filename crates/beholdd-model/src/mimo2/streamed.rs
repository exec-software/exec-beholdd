//! Packed and bounded reads for the MiMo routed experts.

use std::collections::VecDeque;

use anyhow::{ensure, Context, Result};
use beholdd_format::gguf::{GgmlType, Gguf, GgufTensor};
use beholdd_format::mxfp4;
use beholdd_kernel::{mxfp4 as kernel, vecops};

use super::{Config, Ffn};

struct Expert {
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

/// The three expert tensor stacks of one layer and its bounded packed cache.
///
/// Bind the locators once, then obtain one expert at a time from the router callback. Keeping
/// matrices packed avoids both float expansion and a second copy of every selected expert.
pub struct ExpertReader<'a> {
    checkpoint: &'a Gguf,
    gate: &'a GgufTensor,
    up: &'a GgufTensor,
    down: &'a GgufTensor,
    dim: usize,
    experts: usize,
    bytes_per_plane: usize,
    capacity: usize,
    held: VecDeque<(usize, Expert)>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
}

impl<'a> ExpertReader<'a> {
    /// Validate an MXFP4 expert layer before any weight allocation or read.
    pub fn open(
        checkpoint: &'a Gguf,
        cfg: &Config,
        layer: usize,
        cache_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            cfg.blocks
                .get(layer)
                .is_some_and(|block| matches!(block.ffn, Ffn::Routed { .. })),
            "blk.{layer} is not a routed MiMo block"
        );
        ensure!(
            cfg.dim > 0
                && cfg.expert_ff > 0
                && cfg.dim.is_multiple_of(mxfp4::BLOCK)
                && cfg.expert_ff.is_multiple_of(mxfp4::BLOCK),
            "MiMo experts must use complete MXFP4 rows"
        );
        let bytes_per_plane = (cfg.dim / mxfp4::BLOCK)
            .checked_mul(cfg.expert_ff)
            .and_then(|n| n.checked_mul(mxfp4::BLOCK_BYTES))
            .context("MiMo expert plane is too large")?;
        let bytes_per_expert = bytes_per_plane
            .checked_mul(3)
            .context("MiMo expert is too large")?;
        let expected_bytes = bytes_per_plane
            .checked_mul(cfg.n_experts)
            .context("MiMo expert stack is too large")?;
        let locate = |part: &str, first: usize, second: usize| -> Result<&'a GgufTensor> {
            let name = format!("blk.{layer}.ffn_{part}_exps.weight");
            let tensor = checkpoint
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                tensor.kind() == GgmlType(39)
                    && tensor.dims() == [first as u64, second as u64, cfg.n_experts as u64]
                    && tensor.nbytes() == expected_bytes as u64,
                "{name} is not the expected MXFP4 expert stack"
            );
            Ok(tensor)
        };
        let gate = locate("gate", cfg.dim, cfg.expert_ff)?;
        let up = locate("up", cfg.dim, cfg.expert_ff)?;
        let down = locate("down", cfg.expert_ff, cfg.dim)?;
        let capacity = (cache_bytes / bytes_per_expert).min(cfg.n_experts);
        ensure!(
            capacity > 0,
            "MiMo cache needs {bytes_per_expert} bytes for at least one packed expert"
        );
        Ok(Self {
            checkpoint,
            gate,
            up,
            down,
            dim: cfg.dim,
            experts: cfg.n_experts,
            bytes_per_plane,
            capacity,
            held: VecDeque::new(),
            gate_buf: vec![0.0; cfg.expert_ff],
            up_buf: vec![0.0; cfg.expert_ff],
            down_buf: vec![0.0; cfg.dim],
        })
    }

    /// Accumulate a routed expert in the same shape as [`super::block::forward_streamed`].
    pub fn apply(
        &mut self,
        id: usize,
        input: &[f32],
        weight: f32,
        output: &mut [f32],
    ) -> Result<()> {
        ensure!(
            id < self.experts && input.len() == self.dim && output.len() == self.dim,
            "MiMo routed expert request does not match the bound layer"
        );
        if let Some(index) = self.held.iter().position(|(key, _)| *key == id) {
            let entry = self.held.remove(index).expect("index came from the cache");
            self.held.push_back(entry);
        } else {
            if self.held.len() == self.capacity {
                self.held.pop_front();
            }
            let from = (id * self.bytes_per_plane) as u64;
            let to = from + self.bytes_per_plane as u64;
            let read = |tensor| -> Result<Vec<u8>> {
                let mut raw = vec![0; self.bytes_per_plane];
                self.checkpoint
                    .read_tensor_slice_into(tensor, from..to, &mut raw)?;
                Ok(raw)
            };
            let gate = read(self.gate)?;
            let up = read(self.up)?;
            let down = read(self.down)?;
            self.held.push_back((id, Expert { gate, up, down }));
        }
        let expert = &self.held.back().expect("the requested expert is last").1;
        kernel::matvec_gguf(&mut self.gate_buf, input, &expert.gate);
        kernel::matvec_gguf(&mut self.up_buf, input, &expert.up);
        vecops::swiglu(&mut self.gate_buf, &self.up_buf, 0.0);
        kernel::matvec_gguf(&mut self.down_buf, &self.gate_buf, &expert.down);
        for (dst, &value) in output.iter_mut().zip(&self.down_buf) {
            *dst += weight * value;
        }
        Ok(())
    }
}
