//! Report trunk and routed-expert sizes without loading checkpoint payloads.
//!
//! A trunk includes attention, routers, dense and shared feed-forward weights,
//! embeddings, norms and the output head. These allocations remain necessary even
//! when routed experts are streamed or placed on another device.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_model::{
    deepseek4::DeepSeek4Layout,
    laguna::{CacheEncoding, LagunaLayout},
    mimo2::{Config, KvStorage},
};

#[derive(Default)]
struct Footprint {
    trunk: u64,
    experts: u64,
    active: u64,
}

impl Footprint {
    fn packed_bytes(&self) -> Result<u64> {
        self.trunk
            .checked_add(self.experts)
            .context("packed bytes overflow")
    }

    fn add(&mut self, other: &Self) -> Result<()> {
        self.trunk = self
            .trunk
            .checked_add(other.trunk)
            .context("trunk bytes overflow")?;
        self.experts = self
            .experts
            .checked_add(other.experts)
            .context("expert bytes overflow")?;
        self.active = self
            .active
            .checked_add(other.active)
            .context("active expert bytes overflow")?;
        Ok(())
    }
}

fn layer_number(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

fn inventory(gguf: &Gguf, experts: u64, used: u64) -> Result<BTreeMap<Option<usize>, Footprint>> {
    ensure!(
        used > 0 && used <= experts,
        "checkpoint has invalid routing dimensions"
    );
    let mut footprint = BTreeMap::<_, Footprint>::new();
    for name in gguf.names() {
        let tensor = gguf.get(name).context("tensor not present in index")?;
        let layer = layer_number(name);
        let bytes = tensor.nbytes();
        let cost =
            if name.contains("_exps.") && name.ends_with(".weight") && tensor.dims().len() == 3 {
                ensure!(layer.is_some(), "expert tensor outside a block: {name}");
                ensure!(
                    tensor.dims()[2] == experts && bytes % experts == 0,
                    "unexpected expert packing in {name}"
                );
                // Count the packed gate/up/down rows for every selected expert once.
                Footprint {
                    experts: bytes,
                    active: bytes / experts * used,
                    ..Footprint::default()
                }
            } else {
                Footprint {
                    trunk: bytes,
                    ..Footprint::default()
                }
            };
        footprint.entry(layer).or_default().add(&cost)?;
    }
    Ok(footprint)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn stage_split(block_bytes: &[u64], first: u64, last: u64) -> Result<(usize, u64, u64)> {
    let block_total = block_bytes
        .iter()
        .copied()
        .try_fold(0u64, u64::checked_add)
        .context("block allocation size overflow")?;
    let mut best: Option<(usize, u64, u64)> = None;
    let mut prefix = 0;
    for (index, bytes) in block_bytes
        .iter()
        .enumerate()
        .take(block_bytes.len().saturating_sub(1))
    {
        prefix += bytes;
        let left = first
            .checked_add(prefix)
            .context("first stage size overflow")?;
        let right = last
            .checked_add(block_total - prefix)
            .context("last stage size overflow")?;
        if best.is_none_or(|(_, a, b)| left.max(right) < a.max(b)) {
            best = Some((index + 1, left, right));
        }
    }
    best.context("at least two blocks are required for a split")
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .context("usage: moe_placement <first-file.gguf> [context-tokens]")?;
    let tokens = args
        .next()
        .map(|s| {
            s.to_str()
                .context("context must be a positive integer")?
                .parse::<u64>()
                .context("context must be a positive integer")
        })
        .transpose()?;
    ensure!(
        args.next().is_none() && tokens != Some(0),
        "expected one positive context size"
    );
    let gguf = Gguf::open(path)?;
    let integer = |key: &str| {
        gguf.kv(key)
            .and_then(|v| v.as_u64())
            .with_context(|| format!("missing integer {key}"))
    };
    let architecture = gguf.arch().context("checkpoint has no architecture")?;
    let context = integer("context_length")?;
    let experts = integer("expert_count")?;
    let used = integer("expert_used_count")?;
    let inventory = inventory(&gguf, experts, used)?;
    let mut all = Footprint::default();
    for cost in inventory.values() {
        all.add(cost)?;
    }
    ensure!(
        all.experts != 0,
        "no packed routed experts found; placement estimate unsupported"
    );
    println!("{architecture}: {} shards, {} tensors, {used} of {experts} experts, {context} declared positions", gguf.shards().len(), gguf.len());
    println!(
        "Trunk {:.3} GiB · all routed experts {:.3} GiB · all packed weights {:.3} GiB",
        gib(all.trunk),
        gib(all.experts),
        gib(all.packed_bytes()?)
    );
    println!(
        "Routed expert bytes selected per token: {:.3} GiB (all layers, packed, before reuse).",
        gib(all.active)
    );
    println!("Weight-only estimate excludes KV, device work buffers, replication, tensor padding, and network scheduling.");
    println!("For host-streaming, the per-token demand on the link depends on how many selected experts miss device residency.");
    let blocks = inventory
        .iter()
        .filter_map(|(layer, cost)| layer.map(|index| (index, cost)))
        .collect::<Vec<_>>();
    ensure!(
        blocks.len() >= 2 && blocks.iter().enumerate().all(|(i, (index, _))| i == *index),
        "expected consecutive block indices for a contiguous placement estimate"
    );
    let non_block = inventory
        .get(&None)
        .map(Footprint::packed_bytes)
        .transpose()?
        .unwrap_or(0);
    let block_weights = blocks
        .iter()
        .map(|(_, cost)| cost.packed_bytes())
        .collect::<Result<Vec<_>>>()?;
    let (boundary, left, right) = stage_split(&block_weights, 0, 0)?;
    println!("Balanced contiguous split after {boundary} blocks: {:.3} GiB / {:.3} GiB in block weights, plus {:.3} GiB of embeddings, heads and other non-block tensors.",
        gib(left), gib(right), gib(non_block));
    if let Some(tokens) = tokens {
        let (encoding, cache) = match architecture {
            "laguna" => (
                "Q8_0",
                LagunaLayout::bind(&gguf)?
                    .cache_layers(tokens, CacheEncoding::Q8_0)
                    .context("Laguna KV size overflow")?,
            ),
            "deepseek4" => (
                "F16 compressed",
                DeepSeek4Layout::bind(&gguf)?
                    .f16_cache_layers(tokens)
                    .context("DeepSeek KV size overflow")?,
            ),
            "mimo2" => (
                "Q8_0 candidate",
                Config::from_header(&gguf)?.kv_layers(usize::try_from(tokens)?, KvStorage::Q8_0)?,
            ),
            other => anyhow::bail!("KV sizing is unavailable for {other}"),
        };
        ensure!(
            cache.len() == block_weights.len(),
            "KV layout and weight inventory have different block counts"
        );
        let blocks_with_cache = block_weights
            .iter()
            .zip(&cache)
            .map(|(weight, kv)| {
                weight
                    .checked_add(*kv)
                    .context("block and KV size overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        let embedding = gguf
            .get("token_embd.weight")
            .context("token embedding is missing")?
            .nbytes();
        let mut last_stage = non_block
            .checked_sub(embedding)
            .context("embedding is not in the non-block allocation")?;
        if gguf.get("output.weight").is_none() {
            last_stage = last_stage
                .checked_add(embedding)
                .context("tied output head size overflow")?;
            println!("The last stage includes a copy of the tied input/output embedding.");
        }
        let (boundary, left, right) = stage_split(&blocks_with_cache, embedding, last_stage)?;
        let cache_total = cache
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .context("total cache size overflow")?;
        println!(
            "{tokens} positions, {encoding} KV: {:.3} GiB KV payload for one sequence.",
            gib(cache_total)
        );
        println!("Balanced weights and KV after {boundary} blocks: {:.3} GiB / {:.3} GiB. Excludes workspace and tensor padding.", gib(left), gib(right));
        if tokens > context {
            println!("Requested positions exceed the checkpoint header. This is a capacity estimate only.");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_includes_stage_fixed_cost_and_uses_contiguous_blocks() {
        assert_eq!(stage_split(&[10, 9, 7, 20], 0, 0).unwrap(), (3, 26, 20));
        assert_eq!(stage_split(&[10, 9, 7, 20], 14, 0).unwrap(), (2, 33, 27));
        assert!(stage_split(&[10], 0, 0).is_err());
        assert!(stage_split(&[u64::MAX, 1], 0, 0).is_err());
    }
}
