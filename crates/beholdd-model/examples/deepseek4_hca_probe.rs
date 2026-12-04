//! Bounded CPU probe of two complete dense compressor groups from the Flash GGUF.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::hca::{DenseCompressor, GROUP_SIZE};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_hca_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let compressor = DenseCompressor::bind(&checkpoint, 3)?;
    let mut state = compressor.sequence();
    let cpu = Cpu::new();
    fs::create_dir(&output)?;
    for position in 0..2 * GROUP_SIZE + 1 {
        let input: Vec<f32> = (0..4096)
            .map(|i| (((i * 53 + 17 * position) % 257) as f32 - 128.0) / 128.0)
            .collect();
        if position == GROUP_SIZE - 1 {
            let mut invalid = input.clone();
            invalid[64] = f32::NAN;
            ensure!(
                compressor.advance(&mut state, &invalid, &cpu).is_err(),
                "invalid activation accepted"
            );
            ensure!(
                state.position() == position && state.visible_rows() == 0,
                "rejected activation changed the cursor"
            );
        }
        let row = compressor.advance(&mut state, &input, &cpu)?;
        let completed = (position + 1) / GROUP_SIZE;
        ensure!(
            state.position() == position + 1 && state.visible_rows() == completed,
            "wrong compressor cursor"
        );
        ensure!(
            row.is_some() == (position + 1).is_multiple_of(GROUP_SIZE),
            "wrong causal completion boundary"
        );
        if let Some(row) = row {
            ensure!(
                row.group_start == position + 1 - GROUP_SIZE,
                "wrong group RoPE anchor"
            );
            let path = output.join(format!("{:03}-kv.f32", row.group_start));
            let file = OpenOptions::new().write(true).create_new(true).open(path)?;
            let mut file = BufWriter::new(file);
            for value in row.kv {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
            println!(
                "token {position}: released group anchored at {}",
                row.group_start
            );
        }
    }
    println!(
        "257 tokens left 2 visible rows and 1 pending token. Invalid input left state intact."
    );
    Ok(())
}
