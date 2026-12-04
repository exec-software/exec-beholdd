//! Bind all Flash layers or run a bounded numeric-position CPU diagnostic.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_model::deepseek4::{
    model::{ReferenceSequence, MAX_POSITIONS},
    AttentionKind,
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag, checkpoint] if flag == "--inspect" => {
            let checkpoint = Gguf::open(checkpoint)?;
            let sequence = ReferenceSequence::bind(&checkpoint, MAX_POSITIONS)?;
            report_layout(&sequence);
            ensure!(sequence.layer_caches().all(|layer| layer.position == 0
                && layer.raw_rows == 0 && layer.compressed_rows == 0));
        }
        [flag, checkpoint, tokens, output] if flag == "--execute" => {
            let tokens = tokens
                .to_str()
                .context("token IDs must be text")?
                .split(',')
                .map(str::parse::<u32>)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ensure!((1..=MAX_POSITIONS).contains(&tokens.len()), "provide one to {MAX_POSITIONS} numeric token IDs");
            let output = Path::new(output);
            let gguf = Gguf::open(checkpoint)?;
            let mut sequence = ReferenceSequence::bind(&gguf, tokens.len())?;
            report_layout(&sequence);
            fs::create_dir(output).context("create a new directory for raw logits")?;
            let cpu = Cpu::new();
            let started = Instant::now();
            for (position, token) in tokens.into_iter().enumerate() {
                let started_token = Instant::now();
                let logits = sequence.advance(token, &cpu)?;
                let best = logits.iter().enumerate()
                    .max_by(|(a_id, a), (b_id, b)| a.total_cmp(b).then_with(|| b_id.cmp(a_id)))
                    .context("empty DeepSeek V4 vocabulary")?;
                let path = output.join(format!("{position:02}-logits.f32"));
                let mut file = BufWriter::new(File::options().write(true).create_new(true).open(path)?);
                for value in &logits {
                    file.write_all(&value.to_le_bytes())?;
                }
                file.flush()?;
                println!(
                    "position={position} token={token} logits={} greedy_id={} greedy_logit={:.9} elapsed_s={:.3}",
                    logits.len(), best.0, best.1, started_token.elapsed().as_secs_f64(),
                );
            }
            println!("PASS DeepSeek V4 CPU full decoder positions={} elapsed_s={:.3}", sequence.position(), started.elapsed().as_secs_f64());
        }
        _ => anyhow::bail!("usage: deepseek4_model_probe --inspect <first-shard.gguf>\n       deepseek4_model_probe --execute <first-shard.gguf> <comma-separated token IDs> <new output directory>"),
    }
    Ok(())
}

fn report_layout(sequence: &ReferenceSequence<'_>) {
    let [window, indexed, dense] = sequence.layer_caches().fold([0; 3], |mut counts, layer| {
        counts[match layer.kind {
            AttentionKind::Window => 0,
            AttentionKind::Indexed => 1,
            AttentionKind::Compressed => 2,
        }] += 1;
        counts
    });
    println!("DeepSeek V4 layers={} raw={window} indexed={indexed} dense={dense} max_positions={MAX_POSITIONS}", window + indexed + dense);
}
