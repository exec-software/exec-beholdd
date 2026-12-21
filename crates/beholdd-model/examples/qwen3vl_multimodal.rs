//! Capture one visual prefill and one cached step for comparison with the FP64 oracle.
//! Usage: qwen3vl_multimodal TEXT.gguf mmproj-F16.gguf NEW_CAPTURE.bin

use std::path::PathBuf;

use anyhow::{ensure, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::{
    artifact::{refuse_existing_output, write_logits_artifact},
    qwen3vl_vision::Qwen3VlProjector,
    QwenModel,
};

const PROMPT: [u32; 8] = [9707, 151652, 151655, 151655, 151655, 151655, 151653, 0];

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [text_path, projector_path, output] = args.as_slice() else {
        anyhow::bail!("usage: qwen3vl_multimodal TEXT.gguf mmproj-F16.gguf NEW_CAPTURE.bin");
    };
    refuse_existing_output(output)?;
    let policy = StorageOverride::RefuseUnsafe;
    check_checkpoint_storage([text_path.as_path(), projector_path.as_path()], policy)?;
    let text = Gguf::open_single(text_path)?;
    let projector = Gguf::open_single(projector_path)?;
    check_checkpoint_storage(text.shards(), policy)?;
    check_checkpoint_storage(projector.shards(), policy)?;
    let model = QwenModel::load(&text)?;
    let encoder = Qwen3VlProjector::bind(&projector, &model)?;
    let cpu = Cpu::new();
    model.validate_device(&cpu)?;
    let plan = encoder.memory_plan(64, 64)?;
    let peak = plan.working_set_bytes().max(
        model.weight_memory()?.largest_request_bytes()
            + Cpu::MATVEC_SCRATCH_BYTES
            + plan.feature_bytes()
            + model.greedy_decode_buffer_bytes(PROMPT.len(), 2)?,
    );
    ensure!(
        peak + (512 << 20)
            <= available_memory()?
                .effective_available_bytes()
                .min(1536 << 20),
        "two-step comparison does not fit in memory"
    );
    let rgb: Vec<u8> = (0..64 * 64 * 3)
        .map(|i| ((i * 37 + i / 11 + 13) % 256) as u8)
        .collect();
    let features = encoder.encode_rgb8(
        &cpu,
        &ResidentSource::new(&projector),
        64,
        64,
        &rgb,
        &mut || Ok(()),
    )?;
    drop(rgb);
    let source = ResidentSource::new(&text);
    let capture = model.greedy_decode_image(&cpu, &source, &PROMPT, &features, 2)?;
    println!("generated={:?}", capture.generated);
    write_logits_artifact(output, &capture)
}
