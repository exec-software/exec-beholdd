//! Capture complete indexed Flash blocks across two compressor boundaries.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::block::IndexedBlock;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage =
        "usage: deepseek4_indexed_block_probe <first shard> <indexed layer> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let layer = args
        .next()
        .and_then(|value| value.to_str()?.parse().ok())
        .context(usage)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let block = IndexedBlock::bind(&checkpoint, layer)?;
    let mut state = block.sequence();
    let device = Cpu::new();
    fs::create_dir(&output)?;
    for position in 0..10 {
        let token = 17 * (position as u32 % 5);
        let residual: Vec<_> = (0..4 * 4096)
            .map(|i| (((i * 53 + (i / 4096) * 79 + 17 * position) % 257) as f32 - 128.0) / 128.0)
            .collect();
        if position == 7 {
            let before = (state.position(), state.raw_rows(), state.compressed_rows());
            ensure!(block
                .advance(&mut state, u32::MAX, &residual, &device)
                .is_err());
            ensure!(block
                .advance(&mut state, token, &residual[..4096], &device)
                .is_err());
            ensure!((state.position(), state.raw_rows(), state.compressed_rows()) == before);
        }
        let output_token = block.advance(&mut state, token, &residual, &device)?;
        let visible = (position + 1) / 4;
        ensure!(
            state.position() == position + 1
                && state.raw_rows() == position + 1
                && state.compressed_rows() == visible
                && output_token.indexed_rows.len() == visible
        );
        let stages = output_token.activations;
        for (name, values) in [
            ("attention", stages.attention),
            ("ffn_input", stages.ffn_input),
            ("ffn", stages.ffn),
            ("residual", stages.residual),
        ] {
            let path = output.join(format!("{position:02}-{name}.f32"));
            let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
            for value in values {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
        }
        println!(
            "layer {layer}, position {position:02}, token {token}, indexed {:?}, routes {:?}",
            output_token.indexed_rows, stages.routes
        );
    }
    Ok(())
}
