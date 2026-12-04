//! Project selected rows of the actual Flash vocabulary from synthetic residuals.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::head::OutputHead;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

fn save(path: &Path, values: &[f32]) -> Result<()> {
    let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
    for value in values {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_head_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let head = OutputHead::bind(&checkpoint)?;
    let device = Cpu::new();
    fs::create_dir(&output)?;
    for pos in 0..2 {
        let residual: Vec<_> = (0..4 * 4096)
            .map(|i| (((i * 53 + (i / 4096) * 79 + 17 * pos) % 257) as f32 - 128.0) / 128.0)
            .collect();
        let normalized = head.normalized(&residual, &device)?;
        ensure!(head
            .logits_range(&normalized, 129_280..129_281, &device)
            .is_err());
        let mut logits = Vec::new();
        for range in [0..8, 4092..4100, 129_272..129_280] {
            logits.extend(head.logits_range(&normalized, range, &device)?);
        }
        save(&output.join(format!("{pos}-normalized.f32")), &normalized)?;
        save(&output.join(format!("{pos}-logits.f32")), &logits)?;
        println!(
            "case {pos}: {} normalized values, {} sampled vocabulary logits",
            normalized.len(),
            logits.len()
        );
    }
    Ok(())
}
