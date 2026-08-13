//! Correctness-first full-model greedy decode from text.
//!
//! The Qwen2 tokenizer is loaded from the same GGUF as the model. This example accepts a
//! plain completion prompt; it does not interpret the checkpoint's Jinja chat template.
//!
//! usage: cargo run -p beholdd-model --release --example decode -- <model.gguf> <new_tokens> <prompt text>

use std::time::Instant;

use anyhow::{Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::ResidentSource;
use beholdd_model::{Qwen2Tokenizer, Qwen3Moe};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .context("usage: decode <model.gguf> <new_tokens> <prompt text>")?;
    let max_new_tokens: usize = args
        .next()
        .context("usage: decode <model.gguf> <new_tokens> <prompt text>")?
        .parse()
        .context("new_tokens must be a non-negative integer")?;
    let prompt_text = args
        .next()
        .context("usage: decode <model.gguf> <new_tokens> <prompt text>")?;
    if args.next().is_some() {
        anyhow::bail!("prompt text must be passed as one quoted argument");
    }

    let checkpoint = Gguf::open(&model_path)?;
    let tokenizer = Qwen2Tokenizer::from_gguf(&checkpoint)?;
    let prompt = tokenizer.encode(&prompt_text, false)?;
    if prompt.is_empty() {
        anyhow::bail!("prompt tokenized to an empty sequence");
    }
    let model = Qwen3Moe::load(&checkpoint)?;
    let weights = ResidentSource::new(&checkpoint);
    let started = Instant::now();
    let output = model.greedy_decode(&Cpu::new(), &weights, &prompt, max_new_tokens)?;

    println!("{model_path}");
    println!("  prompt text: {prompt_text:?}");
    println!("  prompt:    {:?}", &output.tokens[..output.prompt_len]);
    println!("  generated: {:?}", output.generated);
    for (step, &token) in output.generated.iter().enumerate() {
        let logits = output
            .logits_for_step(step)
            .context("decode result is missing a logits row")?;
        println!(
            "    step {step:>3}: token {token:>6}, logit {:.7}",
            logits[token as usize]
        );
    }
    let decoded = tokenizer.decode_bytes(&output.generated, false)?;
    println!("  text:       {:?}", String::from_utf8_lossy(&decoded));
    println!("  elapsed: {:.2}s", started.elapsed().as_secs_f64());
    Ok(())
}
