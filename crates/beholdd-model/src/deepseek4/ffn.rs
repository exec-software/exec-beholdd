//! Bounded single-token DeepSeek V4 Flash feed-forward reference.

use anyhow::{ensure, Context, Result};
use beholdd_backend::Device;
use beholdd_format::{gguf::Value, Gguf};
use beholdd_kernel::vecops;

use super::{
    ops::{route_experts, Routing},
    weights, DeepSeek4Layout, BLOCK_COUNT, EXPERT_COUNT, EXPERT_WIDTH, HASH_LAYERS, ROUTES,
    VOCABULARY, WIDTH,
};

/// Reads only the six selected experts and the shared expert for a token.
pub struct Ffn<'a> {
    gguf: &'a Gguf,
    routed_clamp: [f32; BLOCK_COUNT],
    shared_clamp: [f32; BLOCK_COUNT],
}

/// The model-width feed-forward output before hyper-connection mixing.
pub struct FfnOutput {
    /// Weighted sum of all routed experts plus the shared expert.
    pub values: Vec<f32>,
    /// Selected expert IDs and normalized routed weights, in reduction order.
    pub routes: [(usize, f32); ROUTES],
}

impl<'a> Ffn<'a> {
    /// Check the exact Flash tensor layout and per-layer SwiGLU limits.
    pub fn bind(gguf: &'a Gguf) -> Result<Self> {
        DeepSeek4Layout::bind(gguf)?;
        let limits = |field: &str| -> Result<[f32; BLOCK_COUNT]> {
            let raw = gguf.kv(field).with_context(|| format!("missing {field}"))?;
            let mut result = [0.0; BLOCK_COUNT];
            if let Some(values) = raw.as_arr() {
                ensure!(
                    values.len() >= BLOCK_COUNT,
                    "{field} has fewer than {BLOCK_COUNT} layers"
                );
                for (limit, value) in result.iter_mut().zip(values) {
                    *limit = checked_limit(value)?;
                }
            } else {
                result.fill(checked_limit(raw)?);
            }
            Ok(result)
        };
        let routed_clamp = limits("swiglu_clamp_exp")?;
        let shared_clamp = if gguf.kv("swiglu_clamp_shexp").is_some() {
            limits("swiglu_clamp_shexp")?
        } else {
            routed_clamp
        };
        Ok(Self {
            gguf,
            routed_clamp,
            shared_clamp,
        })
    }

    /// Apply one layer's FFN to its post-attention, hyper-mixed and RMS-normalized
    /// `ffn_norm` input. The token ID selects the early layers' hash route.
    pub fn forward(
        &self,
        layer: usize,
        token_id: u32,
        normalized: &[f32],
        device: &dyn Device,
    ) -> Result<FfnOutput> {
        ensure!(layer < BLOCK_COUNT, "DeepSeek V4 FFN layer is out of range");
        ensure!(
            u64::from(token_id) < VOCABULARY,
            "DeepSeek V4 token ID is out of range"
        );
        ensure!(
            normalized.len() == WIDTH as usize && normalized.iter().all(|x| x.is_finite()),
            "expected {} finite DeepSeek V4 FFN input values",
            WIDTH
        );
        let mut logits = [0.0; EXPERT_COUNT];
        self.multiply(
            device,
            layer,
            "ffn_gate_inp.weight",
            normalized,
            &mut logits,
            0,
        )?;
        let routes = if layer < HASH_LAYERS {
            let tensor = self
                .gguf
                .get(&format!("blk.{layer}.ffn_gate_tid2eid.weight"))
                .context("missing DeepSeek V4 token hash table")?;
            let mut row = [0u8; ROUTES * 4];
            let length = row.len() as u64;
            let offset = u64::from(token_id) * length;
            self.gguf
                .read_tensor_slice_into(tensor, offset..offset + length, &mut row)?;
            let ids =
                std::array::from_fn(|i| i32::from_le_bytes(row[i * 4..][..4].try_into().unwrap()));
            route_experts(&logits, Routing::TokenHash(ids))?
        } else {
            let tensor = self
                .gguf
                .get(&format!("blk.{layer}.exp_probs_b.bias"))
                .context("missing DeepSeek V4 correction bias")?;
            ensure!(
                tensor.kind().0 == 0,
                "DeepSeek V4 correction bias must be f32"
            );
            let mut bytes = [0u8; EXPERT_COUNT * 4];
            self.gguf.read_into(tensor, &mut bytes)?;
            let bias = std::array::from_fn(|i| {
                f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
            });
            route_experts(&logits, Routing::Learned(&bias))?
        };

        let mut values = vec![0.0; WIDTH as usize];
        let mut branch = vec![0.0; WIDTH as usize];
        let mut gate = vec![0.0; EXPERT_WIDTH as usize];
        let mut up = vec![0.0; EXPERT_WIDTH as usize];
        for (expert, weight) in routes {
            self.multiply(
                device,
                layer,
                "ffn_gate_exps.weight",
                normalized,
                &mut gate,
                expert,
            )?;
            self.multiply(
                device,
                layer,
                "ffn_up_exps.weight",
                normalized,
                &mut up,
                expert,
            )?;
            vecops::swiglu(&mut gate, &up, self.routed_clamp[layer]);
            self.multiply(
                device,
                layer,
                "ffn_down_exps.weight",
                &gate,
                &mut branch,
                expert,
            )?;
            for (total, &activation) in values.iter_mut().zip(&branch) {
                *total += activation * weight;
            }
        }
        self.multiply(
            device,
            layer,
            "ffn_gate_shexp.weight",
            normalized,
            &mut gate,
            0,
        )?;
        self.multiply(device, layer, "ffn_up_shexp.weight", normalized, &mut up, 0)?;
        vecops::swiglu(&mut gate, &up, self.shared_clamp[layer]);
        self.multiply(
            device,
            layer,
            "ffn_down_shexp.weight",
            &gate,
            &mut branch,
            0,
        )?;
        for (total, &shared) in values.iter_mut().zip(&branch) {
            *total += shared;
        }
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "non-finite DeepSeek V4 FFN output"
        );
        Ok(FfnOutput { values, routes })
    }

    fn multiply(
        &self,
        device: &dyn Device,
        layer: usize,
        suffix: &str,
        x: &[f32],
        y: &mut [f32],
        expert: usize,
    ) -> Result<()> {
        let name = format!("blk.{layer}.{suffix}");
        let first_row = expert
            .checked_mul(y.len())
            .context("DeepSeek V4 expert row offset overflow")?;
        weights::multiply(self.gguf, device, &name, first_row, x, y)
    }
}

fn checked_limit(value: &Value) -> Result<f32> {
    let limit = value
        .as_f64()
        .context("non-numeric DeepSeek V4 SwiGLU limit")? as f32;
    ensure!(
        limit.is_finite() && limit >= 0.0,
        "invalid DeepSeek V4 SwiGLU limit"
    );
    Ok(if limit <= 1e-6 { 0.0 } else { limit })
}
