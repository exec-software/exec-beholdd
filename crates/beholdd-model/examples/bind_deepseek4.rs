//! Bounded header-only qualification of DeepSeek V4 Flash GGUF.

use anyhow::{Context, Result};
use beholdd_format::Gguf;
use beholdd_model::deepseek4::{AttentionKind, DeepSeek4Layout};

fn main() -> Result<()> {
    let input = std::env::args_os()
        .nth(1)
        .context("usage: bind_deepseek4 <first shard>")?;
    let checkpoint = Gguf::open(input)?;
    let layout = DeepSeek4Layout::bind(&checkpoint)?;
    println!(
        "DeepSeek V4 Flash: {} tensors, {} shards, {} GGUF context tokens",
        checkpoint.len(),
        checkpoint.shards().len(),
        layout.context
    );
    for kind in [
        AttentionKind::Window,
        AttentionKind::Indexed,
        AttentionKind::Compressed,
    ] {
        println!(
            "  {kind:?}: {} layers",
            layout
                .attention
                .iter()
                .filter(|&&actual| actual == kind)
                .count()
        );
    }
    let gib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "  {:.2} GiB packed weight payload",
        gib(layout.weight_bytes)
    );
    for tokens in [16_384, 131_072, 262_144, 1_048_576] {
        let bytes = layout
            .f16_cache_bytes(tokens)
            .context("cache footprint overflow")?;
        println!(
            "  {tokens:>8} tokens: {:.2} GiB F16 cache payload before workspace",
            gib(bytes)
        );
    }
    Ok(())
}
