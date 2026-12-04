//! Evaluate position zero of the first Flash layer and save reference activations.

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::first_token::FirstToken;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args
        .next()
        .context("usage: deepseek4_first_token <first shard> <token ID> <new output directory>")?;
    let token = args
        .next()
        .and_then(|value| value.to_str()?.parse().ok())
        .context("invalid token ID")?;
    let output = PathBuf::from(args.next().context("missing new output directory")?);
    ensure!(args.next().is_none(), "unexpected argument");
    let gguf = Gguf::open(input)?;
    let block = FirstToken::bind(&gguf)?;
    let start = std::time::Instant::now();
    let result = block.forward(token, &Cpu::new())?;
    println!(
        "DeepSeek V4 layer 0, token {token}, {:.3}s",
        start.elapsed().as_secs_f64()
    );
    println!("routes = {:?}", result.routes);
    fs::create_dir(&output)?;
    for (name, values) in [
        ("attention", result.attention),
        ("ffn_input", result.ffn_input),
        ("ffn", result.ffn),
        ("residual", result.residual),
    ] {
        let mut file = BufWriter::new(
            File::options()
                .write(true)
                .create_new(true)
                .open(output.join(format!("{name}.f32")))?,
        );
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
    }
    Ok(())
}
