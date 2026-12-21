//! Capture all four visual feature rows for a deterministic 32×32 RGB8 image.
//! Usage: qwen3vl_vision TEXT.gguf mmproj-F16.gguf NEW_OUTPUT.json

use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{ensure, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::{qwen3vl_vision::Qwen3VlProjector, QwenModel};

fn main() -> Result<()> {
    let args = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let [text_path, projector_path, output] = args.as_slice() else {
        anyhow::bail!("usage: qwen3vl_vision TEXT.gguf mmproj-F16.gguf NEW_OUTPUT.json");
    };
    ensure!(!output.try_exists()?, "choose a new capture path");
    let policy = StorageOverride::RefuseUnsafe;
    check_checkpoint_storage([text_path.as_path(), projector_path.as_path()], policy)?;
    let text = Gguf::open(text_path)?;
    let projector = Gguf::open(projector_path)?;
    check_checkpoint_storage(text.shards(), policy)?;
    check_checkpoint_storage(projector.shards(), policy)?;
    let encoder = Qwen3VlProjector::bind(&projector, &QwenModel::load(&text)?)?;
    let rgb = (0..32 * 32 * 3)
        .map(|i| ((i * 37 + i / 11 + 13) % 256) as u8)
        .collect::<Vec<_>>();
    let features = encoder.encode_rgb8(
        &Cpu::new(),
        &ResidentSource::new(&projector),
        32,
        32,
        &rgb,
        &mut || Ok(()),
    )?;
    let rows = features
        .deepstack()
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(features.merged()));
    for row in rows {
        ensure!(
            row.len() == encoder.projection_width() && row.iter().all(|v| v.is_finite()),
            "invalid feature row"
        );
    }
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    let mut writer = BufWriter::new(file);
    let capture = serde_json::json!({
        "merged": features.merged(),
        "deepstack": features.deepstack(),
    });
    serde_json::to_writer(&mut writer, &capture)?;
    writer.flush()?;
    println!("Captured 3 DeepStack rows and one final row from the 27-layer vision encoder.");
    Ok(())
}
