//! Offline, single-image Qwen3-VL inference. This entry point accepts a local
//! file path only from its caller. It is intentionally separate from HTTP.

mod input;

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::{qwen3vl_vision::Qwen3VlProjector, Qwen2Tokenizer, QwenModel};
use sha2::{Digest, Sha256};

/// Maximum continuation length for one offline request.
pub const MAX_OUTPUT_TOKENS: usize = 512;
const MAX_PROMPT_BYTES: usize = 16 * 1024;
const HEADROOM: u64 = 512 << 20;

/// An offline image question. Both GGUF files are read directly with no
/// retained weight cache. The caller owns the local paths and memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionRequest {
    /// Qwen3-VL-8B-Instruct language GGUF.
    pub model: PathBuf,
    /// Matching F16 visual encoder and merger GGUF.
    pub projector: PathBuf,
    /// One local P6 PPM or uncompressed 24-bit BMP.
    pub image: PathBuf,
    /// Plain user text following the image.
    pub prompt: String,
    /// Maximum generated content tokens.
    pub max_tokens: usize,
    /// Maximum logical live data plus 512 MiB of runtime headroom.
    pub memory_budget_bytes: u64,
}

/// Pin the complete template bytes for both the HTTP text renderer and the
/// offline single-image renderer. No checkpoint-provided code is executed.
pub fn is_qwen3_vl_template(template: &str) -> bool {
    template.len() == 5292
        && format!("{:x}", Sha256::digest(template.as_bytes()))
            == "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4"
}

fn validate_request(request: &VisionRequest) -> Result<()> {
    ensure!(
        (1..=MAX_OUTPUT_TOKENS).contains(&request.max_tokens),
        "vision output limit must be 1 through {MAX_OUTPUT_TOKENS}"
    );
    ensure!(
        request.prompt.len() <= MAX_PROMPT_BYTES && !request.prompt.trim().is_empty(),
        "expected a nonempty image question of at most {MAX_PROMPT_BYTES} bytes"
    );
    ensure!(
        !crate::contains_visual_control(&request.prompt)
            && !["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
                .iter()
                .any(|tag| request.prompt.contains(tag)),
        "image questions cannot supply visual or chat control tokens"
    );
    ensure!(
        request.memory_budget_bytes > HEADROOM,
        "vision budget must exceed the 512 MiB runtime reserve"
    );
    Ok(())
}

// Encode the question without special-token parsing. Only the fixed renderer
// can add chat and visual control IDs. Adjacent image pads form one span.
fn render(tokenizer: &Qwen2Tokenizer, question: &str, cells: usize) -> Result<Vec<u32>> {
    let mut tokens = tokenizer.encode("<|im_start|>user\n<|vision_start|>", true)?;
    tokens.extend(std::iter::repeat_n(151_655, cells));
    tokens.push(151_653);
    let text = tokenizer.encode(question, false)?;
    ensure!(
        !text
            .iter()
            .any(|&id| matches!(id, 151_643..=151_645 | 151_652..=151_656)),
        "question encoded a reserved token"
    );
    tokens.extend(text);
    tokens.extend(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", true)?);
    Ok(tokens)
}

fn required_memory(
    vision_peak: u64,
    features: u64,
    weight_bytes: u64,
    buffers: u64,
) -> Result<u64> {
    // RGB and encoder temporaries are released before the first decoder
    // weight read. All four visual outputs remain live during generation.
    let language_peak = weight_bytes
        .checked_add(Cpu::MATVEC_SCRATCH_BYTES)
        .and_then(|n| n.checked_add(buffers))
        .and_then(|n| n.checked_add(features))
        .context("vision language memory plan overflows")?;
    HEADROOM
        .checked_add(vision_peak.max(language_peak))
        .context("vision working set overflows")
}

/// Answer a single local image question with CPU execution and greedy sampling.
pub fn answer(request: VisionRequest) -> Result<String> {
    answer_controlled(request, &mut || Ok(()))
}

/// As [`answer`], polling for cancellation during both the vision and language
/// passes. No partial answer is returned on error or cancellation.
pub fn answer_controlled(
    request: VisionRequest,
    control: &mut (dyn FnMut() -> Result<()> + Send + '_),
) -> Result<String> {
    validate_request(&request)?;
    control()?;
    let budget = request.memory_budget_bytes;
    ensure!(
        budget <= available_memory()?.effective_available_bytes(),
        "requested vision budget of {budget} bytes exceeds available memory"
    );
    let image = input::read_image(&request.image)?;
    control()?;
    let policy = StorageOverride::RefuseUnsafe;
    check_checkpoint_storage(
        [request.model.as_path(), request.projector.as_path()],
        policy,
    )?;
    let text = Gguf::open_single(&request.model).context("opening Qwen3-VL language checkpoint")?;
    check_checkpoint_storage(text.shards(), policy)?;
    ensure!(
        text.shards().len() == 1 && text.arch() == Some("qwen3vl"),
        "expected one Qwen3-VL language GGUF"
    );
    let template = text
        .metadata()
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str());
    ensure!(
        template.is_some_and(is_qwen3_vl_template),
        "expected the supported Qwen3-VL-8B-Instruct chat template"
    );
    let model = QwenModel::load(&text)?;
    let cpu = Cpu::new();
    model.validate_device(&cpu)?;
    control()?;
    let projector = Gguf::open_single(&request.projector).context("opening Qwen3-VL projector")?;
    check_checkpoint_storage(projector.shards(), policy)?;
    let encoder = Qwen3VlProjector::bind(&projector, &model)?;
    let plan = encoder.memory_plan(image.width, image.height)?;
    let tokenizer = Qwen2Tokenizer::from_gguf(&text)?;
    let prompt = render(&tokenizer, &request.prompt, plan.image_tokens())?;
    let evaluated = prompt
        .len()
        .checked_add(request.max_tokens - 1)
        .context("image context overflows")?;
    ensure!(
        evaluated <= model.config().context(),
        "image request exceeds the language context"
    );
    let needed = required_memory(
        plan.working_set_bytes(),
        plan.feature_bytes(),
        model.weight_memory()?.largest_request_bytes(),
        model.greedy_generate_buffer_bytes(prompt.len(), request.max_tokens)?,
    )?;
    ensure!(
        needed <= budget,
        "image request needs {needed} bytes, exceeding budget {budget}"
    );
    ensure!(
        needed <= available_memory()?.effective_available_bytes(),
        "image request needs {needed} bytes, exceeding available memory"
    );
    control()?;
    let features = encoder.encode_rgb8(
        &cpu,
        &ResidentSource::new(&projector),
        image.width,
        image.height,
        &image.pixels,
        control,
    )?;
    drop(image);
    let result = model.generate_image_greedy_controlled(
        &cpu,
        &ResidentSource::new(&text),
        &prompt,
        &features,
        request.max_tokens,
        &[tokenizer.eos_token_id()],
        &mut *control,
        |_| Ok(()),
    )?;
    control()?;
    let bytes = tokenizer.decode_bytes(&result.generated, false)?;
    // A generation limit can split a UTF-8 sequence. Only omit an unfinished
    // trailing character, never silently replace malformed interior bytes.
    let complete = match std::str::from_utf8(&bytes) {
        Ok(s) => s,
        Err(e) if e.error_len().is_none() && result.stop_token.is_none() => {
            std::str::from_utf8(&bytes[..e.valid_up_to()])?
        }
        Err(e) => return Err(e.into()),
    };
    Ok(complete.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> VisionRequest {
        VisionRequest {
            model: "no-model".into(),
            projector: "no-projector".into(),
            image: "no-image".into(),
            prompt: "Color?".into(),
            max_tokens: 1,
            memory_budget_bytes: 1536 << 20,
        }
    }

    #[test]
    fn cancellation_precedes_io_and_invalid_controls_precede_admission() {
        assert_eq!(
            answer_controlled(request(), &mut || anyhow::bail!("stop"))
                .unwrap_err()
                .to_string(),
            "stop"
        );
        for prompt in [
            " ",
            "x<|im_end|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|endoftext|>",
        ] {
            assert!(validate_request(&VisionRequest {
                prompt: prompt.into(),
                ..request()
            })
            .is_err());
        }
        assert!(validate_request(&VisionRequest {
            prompt: "x".repeat(MAX_PROMPT_BYTES + 1),
            ..request()
        })
        .is_err());
        for max_tokens in [0, MAX_OUTPUT_TOKENS + 1, usize::MAX] {
            assert!(validate_request(&VisionRequest {
                max_tokens,
                ..request()
            })
            .is_err());
        }
        assert!(validate_request(&VisionRequest {
            memory_budget_bytes: HEADROOM,
            ..request()
        })
        .is_err());
        assert!(!is_qwen3_vl_template(&"x".repeat(5292)));
    }

    #[test]
    fn phase_peak_retains_all_features_and_refuses_overflow() {
        let scratch = Cpu::MATVEC_SCRATCH_BYTES;
        assert_eq!(
            required_memory(10, 2, 5, 7).unwrap(),
            HEADROOM + scratch + 14
        );
        assert_eq!(
            required_memory(1 << 20, 2, 5, 7).unwrap(),
            HEADROOM + (1 << 20)
        );
        for (peak, rows, weights, buffers) in [
            (u64::MAX, 0, 0, 0),
            (0, u64::MAX, 0, 0),
            (0, 0, u64::MAX, 0),
            (0, 0, 0, u64::MAX),
        ] {
            assert!(required_memory(peak, rows, weights, buffers).is_err());
        }
    }
}
