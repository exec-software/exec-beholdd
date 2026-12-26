//! Capture an admitted Phi-4 prefix and its cached continuation for a later
//! independent numerical comparison. No automatic chat framing or BOS.
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::phi4::{Phi4Model, VOCAB};

fn main() -> Result<()> {
    let usage = "usage: phi4_trace MODEL.gguf NEW_CAPTURE.bin STEPS ID [ID ...]";
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().context(usage)?);
    let destination = PathBuf::from(args.next().context(usage)?);
    let steps: usize = args
        .next()
        .context(usage)?
        .to_str()
        .context(usage)?
        .parse()?;
    ensure!((1..=4).contains(&steps), "expected 1..=4 decode steps");
    let mut ids = Vec::new();
    for value in args {
        let id = value.to_str().context(usage)?.parse::<u32>()?;
        ensure!(
            ids.len() < 16 && (id as usize) < VOCAB,
            "expected at most 16 Phi-4 token IDs"
        );
        ids.push(id);
    }
    ensure!(!ids.is_empty(), usage);
    ensure!(!destination.try_exists()?, "choose a new capture path");
    let policy = StorageOverride::RefuseUnsafe;
    check_checkpoint_storage([&path], policy)?;
    let gguf = Gguf::open_single(&path)?;
    check_checkpoint_storage(gguf.shards(), policy)?;
    let model = Phi4Model::load(&gguf)?;
    let needed = model.generate_buffer_bytes(ids.len(), steps)?;
    ensure!(
        needed + (512 << 20) <= available_memory()?.effective_available_bytes(),
        "insufficient room for sequence and 512 MiB of process headroom"
    );

    // Keep at most four complete rows. A cancelled or failed forward pass
    // cannot leave a plausible but incomplete file in the capture directory.
    let mut rows = Vec::with_capacity(steps * VOCAB);
    let output = model.generate_with_scores(
        &ResidentSource::new(&gguf),
        &ids,
        steps,
        &[100_265, 100_257],
        || Ok(()),
        |_| Ok(()),
        |row| {
            ensure!(
                row.len() == VOCAB && row.iter().all(|x| x.is_finite()),
                "invalid score row"
            );
            rows.extend_from_slice(row);
            Ok(())
        },
    )?;
    let count = output.generated.len() + usize::from(output.stop_token.is_some());
    ensure!(rows.len() == count * VOCAB, "inconsistent trace");
    let mut out = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(destination)?,
    );
    out.write_all(b"PHI4v001")?;
    for field in [model.context_length(), ids.len(), count, VOCAB] {
        out.write_all(&(field as u32).to_le_bytes())?;
    }
    for id in &ids {
        out.write_all(&id.to_le_bytes())?;
    }
    for (id, row) in output
        .generated
        .iter()
        .copied()
        .chain(output.stop_token)
        .zip(rows.chunks_exact(VOCAB))
    {
        out.write_all(&id.to_le_bytes())?;
        for value in row {
            out.write_all(&value.to_le_bytes())?;
        }
    }
    out.flush()?;
    println!(
        "captured {count} Phi-4 score rows, stop={:?}",
        output.stop_token
    );
    Ok(())
}
