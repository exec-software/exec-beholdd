//! Record one complete vocabulary row per numeric input ID for an independent oracle.
//! Usage: nemotron_nano MODEL.gguf NEW_CAPTURE.bin ID [ID ...]

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::nemotron::NanoModel;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().context("expected Nano Q8_0 GGUF")?);
    let destination = PathBuf::from(args.next().context("expected a new output path")?);
    let ids = args
        .map(|s| {
            let id = s.to_str().context("non-UTF8 token ID")?.parse::<u32>()?;
            ensure!(id < 131_072, "invalid token ID {id}");
            Ok(id)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!((1..=16).contains(&ids.len()), "expected 1..=16 numeric IDs");
    ensure!(!destination.try_exists()?, "choose a new capture path");
    let policy = StorageOverride::RefuseUnsafe;
    check_checkpoint_storage([&path], policy)?;
    let gguf = Gguf::open_single(&path)?;
    check_checkpoint_storage(gguf.shards(), policy)?;
    let model = NanoModel::load(&gguf)?;
    let needed = model.generate_buffer_bytes(ids.len(), 1)?;
    ensure!(
        needed + (512 << 20) <= available_memory()?.effective_available_bytes(),
        "insufficient room for state and 512 MiB of process headroom"
    );

    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&destination)?;
    let mut out = BufWriter::new(file);
    out.write_all(b"NH4Bv001")?;
    out.write_all(&(ids.len() as u32).to_le_bytes())?;
    out.write_all(&131_072u32.to_le_bytes())?;
    for id in &ids {
        out.write_all(&id.to_le_bytes())?;
    }
    model.trace_prefix(
        &ResidentSource::new(&gguf),
        &ids,
        || Ok(()),
        |_, scores| {
            for score in scores {
                out.write_all(&score.to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    out.flush()?;
    println!("captured {} positions, 131072 scores each", ids.len());
    Ok(())
}
