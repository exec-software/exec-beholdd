//! Validate real layer-2 indexed attention with deterministic normalized inputs.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::indexed_attention::IndexedAttention;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_indexed_attention_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let layer = IndexedAttention::bind(&checkpoint, 2)?;
    let mut state = layer.sequence();
    let device = Cpu::new();
    fs::create_dir(&output)?;
    for position in 0..10 {
        let input: Vec<_> = (0..4096)
            .map(|i| (((i * 53 + 17 * position) % 257) as f32 - 128.0) / 128.0)
            .collect();
        if position == 7 {
            let before = (state.position(), state.raw_rows(), state.compressed_rows());
            let mut malformed = input.clone();
            malformed[4095] = f32::NAN;
            ensure!(
                layer.advance(&mut state, &malformed, &device).is_err(),
                "invalid input accepted"
            );
            ensure!(
                (state.position(), state.raw_rows(), state.compressed_rows()) == before,
                "invalid token advanced one of the attention caches"
            );
        }
        let result = layer.advance(&mut state, &input, &device)?;
        let visible = (position + 1) / 4;
        ensure!(
            state.position() == position + 1
                && state.raw_rows() == position + 1
                && state.compressed_rows() == visible
                && result.selected.len() == visible
        );
        let path = output.join(format!("{position:02}-attention.f32"));
        let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
        for value in result.values {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        println!(
            "position {position:02}, raw {}, visible {visible}, selected {:?}",
            state.raw_rows(),
            result.selected
        );
    }
    Ok(())
}
