//! Validate the first dense layer's full attention with actual Flash weights.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::{dense_attention::DenseAttention, hca::GROUP_SIZE};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_dense_attention_probe <first shard> <new output directory>";
    let checkpoint = Gguf::open(args.next().context(usage)?)?;
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let attention = DenseAttention::bind(&checkpoint, 3)?;
    let device = Cpu::new();
    let mut state = attention.sequence();
    fs::create_dir(&output)?;
    for position in 0..=GROUP_SIZE {
        let input: Vec<f32> = (0..4096)
            .map(|i| (((i * 53 + 17 * position) % 257) as f32 - 128.0) / 128.0)
            .collect();
        if position == GROUP_SIZE - 1 {
            let error = attention
                .advance_with(&mut state, &input, &device, |values| -> Result<()> {
                    ensure!(
                        values.iter().all(|value| value.is_finite()),
                        "invalid projected values"
                    );
                    anyhow::bail!("simulated downstream failure")
                })
                .expect_err("downstream failure must propagate");
            ensure!(
                error.to_string() == "simulated downstream failure",
                "unexpected failure: {error}"
            );
            ensure!(
                state.position() == position
                    && state.raw_rows() == position
                    && state.compressed_rows() == 0,
                "downstream failure committed a cache"
            );
        }
        let values = attention.advance(&mut state, &input, &device)?;
        let visible = (position + 1) / GROUP_SIZE;
        ensure!(
            state.position() == position + 1
                && state.raw_rows() == (position + 1).min(128)
                && state.compressed_rows() == visible,
            "wrong dense attention cache state at position {position}"
        );
        if matches!(position, 0 | 126 | 127 | 128) {
            let path = output.join(format!("{position:03}-attention.f32"));
            let file = OpenOptions::new().write(true).create_new(true).open(path)?;
            let mut file = BufWriter::new(file);
            for value in values {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
            println!(
                "position {position}: raw {}, compressed {visible}",
                state.raw_rows()
            );
        }
    }
    println!("129 tokens, first compressed row visible to its final token. Downstream failure rolled back.");
    Ok(())
}
