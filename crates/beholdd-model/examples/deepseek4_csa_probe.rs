//! Bounded actual-checkpoint compressor qualification with deterministic projections.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::csa::IndexedCompressor;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_csa_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let layer = IndexedCompressor::bind(&checkpoint, 2)?;
    let mut state = layer.sequence();
    let cpu = Cpu::new();
    fs::create_dir(&output)?;
    for position in 0..14 {
        let input: Vec<f32> = (0..4096)
            .map(|i| (((i * 53 + 17 * position) % 257) as f32 - 128.0) / 128.0)
            .collect();
        if position == 7 {
            let before = (state.position(), state.visible_rows());
            ensure!(
                layer.advance(&mut state, &[f32::NAN], &cpu).is_err(),
                "malformed input accepted"
            );
            ensure!(
                before == (state.position(), state.visible_rows()),
                "malformed input changed state"
            );
        }
        let row = layer.advance(&mut state, &input, &cpu)?;
        ensure!(
            row.is_some() == ((position + 1) % 4 == 0),
            "incorrect causal boundary"
        );
        ensure!(
            state.position() == position + 1 && state.visible_rows() == (position + 1) / 4,
            "state cursor mismatch"
        );
        if let Some(row) = row {
            for (suffix, values) in [("kv", row.kv), ("index", row.index_key)] {
                let name = format!("{:02}-{suffix}.f32", row.group_start);
                let f = File::options()
                    .write(true)
                    .create_new(true)
                    .open(output.join(name))?;
                let mut f = BufWriter::new(f);
                for value in values {
                    f.write_all(&value.to_le_bytes())?;
                }
                f.flush()?;
            }
            println!(
                "token {position}: released pair anchored at {}",
                row.group_start
            );
        }
    }
    println!(
        "14 tokens leave 3 visible pairs and 2 pending tokens. Rejected input left state intact."
    );
    Ok(())
}
