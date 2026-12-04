//! Run numeric token IDs through the bounded Laguna CPU graph.
//!
//! `cargo run --release -p beholdd-model --example real_laguna_reference -- \
//!     <first-shard.gguf> <leading-blocks> [--split-at N] <token> [<token> ...]`
//! Use all 48 layers for original logits and an explicitly truncated oracle
//! for comparisons with fewer blocks. No chat template is applied here.

use anyhow::{ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_model::laguna::reference::{logits, ReferenceSequence};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("missing first GGUF shard path")?;
    let layers: usize = args
        .next()
        .context("missing number of leading layers to execute")?
        .to_str()
        .context("layer count is not UTF-8")?
        .parse()?;
    let mut args = args.peekable();
    let split = if args.peek().is_some_and(|arg| arg == "--split-at") {
        args.next();
        Some(
            args.next()
                .context("missing split position")?
                .to_str()
                .context("split position is not UTF-8")?
                .parse::<usize>()?,
        )
    } else {
        None
    };
    let tokens: Vec<u32> = args
        .map(|arg| Ok(arg.to_str().context("token ID is not UTF-8")?.parse()?))
        .collect::<Result<_>>()?;
    if let Some(at) = split {
        ensure!(
            at > 0 && at < tokens.len(),
            "split must leave two nonempty chunks"
        );
    }
    let checkpoint = Gguf::open(path)?;
    let replay = logits(&checkpoint, &tokens, layers)?;
    if let Some(at) = split {
        let mut state = ReferenceSequence::new(&checkpoint, layers)?;
        state.append(&tokens[..at])?;
        let appended = state.append(&tokens[at..])?;
        ensure!(
            replay.len() == appended.len()
                && replay
                    .iter()
                    .zip(&appended)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "cached append does not match clean replay bit for bit"
        );
    }
    let mut ranked: Vec<_> = replay.iter().copied().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let max = f64::from(ranked[0].1);
    let mass: f64 = replay.iter().map(|x| (f64::from(*x) - max).exp()).sum();
    let top: Vec<_> = ranked
        .iter()
        .take(10)
        .map(|&(id, score)| {
            serde_json::json!({"id":id,"logit":score,"probability":(f64::from(score)-max).exp()/mass})
        })
        .collect();
    println!(
        "{}",
        serde_json::json!({"tokens":tokens,"layers":layers,"split_at":split,"bit_exact_append":split.is_some(),"top":top})
    );
    Ok(())
}
