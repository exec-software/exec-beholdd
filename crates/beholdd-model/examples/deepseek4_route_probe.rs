//! Check the real checkpoint's hash and learned expert routers on CPU.
//!
//! The probe reads two BF16 router matrices and their metadata rows.
//! Input activations are deterministic synthetic values, not a model forward pass.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{cpu::Cpu, Weight};
use beholdd_format::Gguf;
use beholdd_model::deepseek4::{
    ops::{route_experts, Routing},
    DeepSeek4Layout,
};

const WIDTH: usize = 4096;
const EXPERTS: usize = 256;
const ROUTES: usize = 6;

fn main() -> Result<()> {
    let input = std::env::args_os()
        .nth(1)
        .context("usage: deepseek4_route_probe <first shard>")?;
    let checkpoint = Gguf::open(input)?;
    DeepSeek4Layout::bind(&checkpoint)?;
    let hidden: [f32; WIDTH] = std::array::from_fn(|i| ((i * 401 % 307) as f32 - 153.0) / 150.0);
    for layer in [0, 3] {
        let name = format!("blk.{layer}.ffn_gate_inp.weight");
        let tensor = checkpoint
            .get(&name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            tensor.kind().0 == 30 && tensor.nbytes() == (WIDTH * EXPERTS * 2) as u64,
            "{name} is not the supported BF16 router matrix"
        );
        let mut bytes = vec![0; WIDTH * EXPERTS * 2];
        checkpoint.read_into(tensor, &mut bytes)?;
        let weight = Weight {
            bytes: &bytes,
            kind: tensor.kind(),
            rows: EXPERTS,
            cols: WIDTH,
        };
        let mut logits = [0.0; EXPERTS];
        Cpu::new().matvec_with_threads(&mut logits, &hidden, &weight, 1)?;

        let mut oracle_scores = [0.0; EXPERTS];
        for (out, row) in oracle_scores.iter_mut().zip(bytes.chunks_exact(WIDTH * 2)) {
            let logit: f64 = row
                .chunks_exact(2)
                .zip(hidden)
                .map(|(packed, x)| {
                    let bits = u16::from_le_bytes([packed[0], packed[1]]);
                    f64::from(f32::from_bits(u32::from(bits) << 16)) * f64::from(x)
                })
                .sum();
            *out = (1.0 + logit.exp()).ln().sqrt();
        }
        let (actual, expected) = if layer == 0 {
            let tensor = checkpoint
                .get("blk.0.ffn_gate_tid2eid.weight")
                .context("missing hash router")?;
            let mut row = [0; ROUTES * 4];
            // Token ID 1. The tensor layout has six i32 values per token.
            checkpoint.read_tensor_slice_into(
                tensor,
                (ROUTES * 4) as u64..(ROUTES * 8) as u64,
                &mut row,
            )?;
            let ids: [i32; ROUTES] =
                std::array::from_fn(|i| i32::from_le_bytes(row[i * 4..][..4].try_into().unwrap()));
            (
                route_experts(&logits, Routing::TokenHash(ids))?,
                ids.map(|id| id as usize),
            )
        } else {
            let tensor = checkpoint
                .get("blk.3.exp_probs_b.bias")
                .context("missing learned routing bias")?;
            ensure!(
                tensor.kind().0 == 0 && tensor.nbytes() == (EXPERTS * 4) as u64,
                "learned routing bias is not f32"
            );
            let mut bytes = [0; EXPERTS * 4];
            checkpoint.read_into(tensor, &mut bytes)?;
            let bias: [f32; EXPERTS] = std::array::from_fn(|i| {
                f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
            });
            let mut order: [usize; EXPERTS] = std::array::from_fn(|i| i);
            order.sort_by(|&a, &b| {
                (oracle_scores[b] + f64::from(bias[b]))
                    .total_cmp(&(oracle_scores[a] + f64::from(bias[a])))
                    .then(a.cmp(&b))
            });
            (
                route_experts(&logits, Routing::Learned(&bias))?,
                order[..ROUTES].try_into().unwrap(),
            )
        };
        let total = expected
            .iter()
            .map(|&id| oracle_scores[id])
            .sum::<f64>()
            .max(2.0_f64.powi(-14));
        let mut max_error = 0.0_f64;
        for ((id, weight), expected_id) in actual.into_iter().zip(expected) {
            ensure!(
                id == expected_id,
                "layer {layer} selected expert {id}, f64 reference selected {expected_id}"
            );
            max_error = max_error.max((f64::from(weight) - oracle_scores[id] / total * 1.5).abs());
        }
        ensure!(
            max_error < 1e-5,
            "layer {layer} route weight error {max_error:e}"
        );
        println!("Layer {layer}: six real-checkpoint routes agree with f64, max weight error {max_error:e}");
    }
    Ok(())
}
