//! Evaluate consecutive tokens through layer zero and dump bounded activations.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::first_token::FirstToken;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: deepseek4_raw_sequence <first shard> <comma-separated token IDs> <new output directory>";
    let model = args.next().context(usage)?;
    let ids = args.next().context(usage)?;
    let tokens = ids
        .to_str()
        .context("token IDs must be text")?
        .split(',')
        .map(str::parse::<u32>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        (1..=16).contains(&tokens.len()),
        "probe expects 1 to 16 tokens"
    );
    let output = PathBuf::from(args.next().context(usage)?);
    ensure!(args.next().is_none(), "{usage}");
    let gguf = Gguf::open(model)?;
    let layer = FirstToken::bind(&gguf)?;
    let mut state = layer.sequence();
    let cpu = Cpu::new();
    fs::create_dir(&output)?;
    for (position, token) in tokens.into_iter().enumerate() {
        let result = layer.advance(&mut state, token, &cpu)?;
        for (stage, values) in [
            ("attention", result.attention),
            ("ffn_input", result.ffn_input),
            ("ffn", result.ffn),
            ("residual", result.residual),
        ] {
            let file = File::options()
                .write(true)
                .create_new(true)
                .open(output.join(format!("{position:02}-{stage}.f32")))?;
            let mut buffered = BufWriter::new(file);
            for value in values {
                buffered.write_all(&value.to_le_bytes())?;
            }
            buffered.flush()?;
        }
        println!(
            "position {position} token {token} cached rows {} routes {:?}",
            state.cached_rows(),
            result.routes
        );
    }
    // An invalid token cannot advance the cursor or evict a cache row.
    let saved = (state.position(), state.cached_rows());
    ensure!(
        layer.advance(&mut state, u32::MAX, &cpu).is_err(),
        "invalid token accepted"
    );
    ensure!(
        saved == (state.position(), state.cached_rows()),
        "invalid token changed state"
    );
    println!("invalid token left state unchanged");
    Ok(())
}
