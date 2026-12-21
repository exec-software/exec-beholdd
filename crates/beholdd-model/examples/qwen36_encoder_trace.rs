//! Capture the residual after every Qwen3.6 visual block for tools/qwen36_vision_ref.py.
//! Usage: qwen36_encoder_trace TEXT.gguf PROJECTOR.gguf NEW_CAPTURE
//! Only the text header is needed. The language model is never evaluated.

use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
};

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::qwen35moe::{Qwen36Model, Qwen36Projector};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let text = args.next().context("expected language path")?;
    let projector = args.next().context("expected projector path")?;
    let output = args.next().context("expected new output path")?;
    ensure!(args.next().is_none(), "unexpected extra argument");
    beholdd_model::artifact::refuse_existing_output(&output)?;
    check_checkpoint_storage([&text, &projector], StorageOverride::RefuseUnsafe)?;
    let text = Gguf::open_single(text)?;
    let visual = Gguf::open_single(projector)?;
    let model = Qwen36Model::load(&text)?;
    let encoder = Qwen36Projector::bind(&visual, &model)?;
    let rgb: Vec<u8> = (0..64 * 64 * 3)
        .map(|i| ((i * 37 + i / 11 + 13) % 256) as u8)
        .collect();

    const GRID: usize = 16 * 1152;
    let mut grids = Vec::with_capacity(27 * GRID);
    let features = encoder.encode_rgb8_observed(
        &Cpu,
        &ResidentSource::new(&visual),
        64,
        64,
        &rgb,
        &mut || Ok(()),
        |layer, rows| {
            ensure!(
                layer < 27 && grids.len() == layer * GRID && rows.len() == GRID,
                "unexpected Qwen3.6 residual grid at block {layer}"
            );
            grids.extend_from_slice(rows);
            Ok(())
        },
    )?;
    ensure!(
        grids.len() == 27 * GRID && features.merged().len() == 4 * 2048,
        "incomplete Qwen3.6 encoder trace"
    );
    let mut file = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(output)?,
    );
    file.write_all(b"BHDQ36E1")?;
    for value in grids.iter().chain(features.merged()) {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    println!("PASS: captured 27 Qwen3.6 vision residual grids and the final merger");
    Ok(())
}
