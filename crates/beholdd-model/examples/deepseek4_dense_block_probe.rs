//! Evaluate all stages of two actual layer-3 dense Flash blocks.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::dense_block::DenseBlock;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_dense_block_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let block = DenseBlock::bind(&checkpoint, 3)?;
    let mut state = block.sequence();
    let device = Cpu::new();
    fs::create_dir(&output)?;
    for pos in 0..2 {
        let token = (17 * pos) as u32;
        let residual: Vec<_> = (0..4 * 4096)
            .map(|i| (((i * 53 + (i / 4096) * 79 + 17 * pos) % 257) as f32 - 128.0) / 128.0)
            .collect();
        ensure!(block
            .advance(&mut state, u32::MAX, &residual, &device)
            .is_err());
        ensure!(state.position() == pos && state.raw_rows() == pos && state.compressed_rows() == 0);
        let stages = block.advance(&mut state, token, &residual, &device)?;
        ensure!(
            state.position() == pos + 1
                && state.raw_rows() == pos + 1
                && state.compressed_rows() == 0
        );
        for (name, values) in [
            ("attention", stages.attention),
            ("ffn_input", stages.ffn_input),
            ("ffn", stages.ffn),
            ("residual", stages.residual),
        ] {
            let path = output.join(format!("{pos}-{name}.f32"));
            let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
            for value in values {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
        }
        println!("position {pos}, token {token}, routes {:?}", stages.routes);
    }
    Ok(())
}
