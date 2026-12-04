//! Inspect the local Laguna S 2.1 checkpoint and size one sequence's KV cache.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use beholdd_format::Gguf;
use beholdd_model::laguna::{CacheEncoding, LagunaLayout};

fn main() -> Result<()> {
    let checkpoint = std::env::args_os()
        .nth(1)
        .context("usage: bind_laguna <file.gguf>")?;
    let gguf = Gguf::open(checkpoint)?;
    let layout = LagunaLayout::bind(&gguf)?;
    println!(
        "Laguna S 2.1 header: {} shards, {} tensors, {} declared tokens",
        gguf.shards().len(),
        gguf.len(),
        layout.context
    );
    println!(
        "{} full attention layers and {} sliding attention layers ({} tokens)",
        layout.full_layers, layout.sliding_layers, layout.sliding_window
    );
    let gib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let mut by_type = BTreeMap::new();
    for name in gguf.names() {
        let tensor = gguf
            .get(name)
            .context("tensor disappeared from parsed index")?;
        *by_type.entry(tensor.kind().name()).or_insert(0) += tensor.nbytes();
    }
    for (format, bytes) in by_type {
        println!("  {format:<8} {:>6.2} GiB", gib(bytes));
    }
    println!("  total    {:>6.2} GiB", gib(layout.weight_bytes));
    println!("One sequence. Numbers exclude work buffers, padding, and allocator overhead.");
    println!("    tokens   F16 KV   Q8_0 KV   overall Q8_0   qualification");
    for tokens in [16_384, 32_768, 131_072, 262_144, 1_048_576] {
        let f16 = layout
            .cache_bytes(tokens, CacheEncoding::F16)
            .context("F16 KV count overflow")?;
        let q8 = layout
            .cache_bytes(tokens, CacheEncoding::Q8_0)
            .context("Q8_0 KV count overflow")?;
        let overall = layout
            .weight_bytes
            .checked_add(q8)
            .context("total byte count overflow")?;
        let scope = if tokens > layout.context {
            "exceeds checkpoint context"
        } else {
            "checkpoint context"
        };
        println!(
            "{:>10} {:>8.2} {:>9.2} {:>14.2} GiB   {scope}",
            tokens,
            gib(f16),
            gib(q8),
            gib(overall)
        );
    }
    Ok(())
}
