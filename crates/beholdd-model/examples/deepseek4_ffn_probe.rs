//! Apply the actual DeepSeek V4 Flash FFN to a captured `ffn_norm` vector.

use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::ffn::Ffn;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().context(
        "usage: deepseek4_ffn_probe <first shard> <layer> <token ID> <4096 little-endian f32s> <output>",
    )?;
    let layer = args
        .next()
        .and_then(|s| s.to_str()?.parse().ok())
        .context("invalid layer")?;
    let token = args
        .next()
        .and_then(|s| s.to_str()?.parse().ok())
        .context("invalid token ID")?;
    let capture = PathBuf::from(args.next().context("missing capture path")?);
    let output = PathBuf::from(args.next().context("missing output path")?);
    ensure!(args.next().is_none(), "unexpected argument");
    let mut file = File::open(capture)?;
    ensure!(
        file.metadata()?.len() == 4096 * 4,
        "expected 4096 f32 values"
    );
    let mut bytes = [0u8; 4096 * 4];
    file.read_exact(&mut bytes)?;
    let input_activation: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let checkpoint = Gguf::open(input)?;
    let begin = std::time::Instant::now();
    let result = Ffn::bind(&checkpoint)?.forward(layer, token, &input_activation, &Cpu::new())?;
    let mut file = File::options().write(true).create_new(true).open(output)?;
    for value in &result.values {
        file.write_all(&value.to_le_bytes())?;
    }
    println!(
        "layer {layer}, token {token}, {} output values, {:.3}s",
        result.values.len(),
        begin.elapsed().as_secs_f64()
    );
    println!("routes = {:?}", result.routes);
    Ok(())
}
