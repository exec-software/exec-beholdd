//! Paired still-image inference. Only the offline API accepts local image paths.

mod input;

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{available_memory, check_checkpoint_storage, ResidentSource, StorageOverride};
use beholdd_model::qwen35moe::{self, Qwen36Model, Qwen36Projector};
use beholdd_model::qwen3vl_vision::VisionMemory;
use beholdd_model::{qwen3vl_vision::Qwen3VlProjector, Qwen2Tokenizer, QwenModel};
use sha2::{Digest, Sha256};

/// Maximum continuation length for one offline request.
pub const MAX_OUTPUT_TOKENS: usize = 512;
const MAX_PROMPT_BYTES: usize = 16 * 1024;
pub(crate) const HEADROOM: u64 = 512 << 20;

/// An offline image question. Both GGUF files are read directly with no
/// retained weight cache. The caller owns the local paths and memory budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionRequest {
    /// Supported Qwen3-VL or Qwen3.6 language GGUF.
    pub model: PathBuf,
    /// Matching visual encoder and merger GGUF.
    pub projector: PathBuf,
    /// One local PNG, JPEG, P6 PPM or uncompressed 24-bit BMP.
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

/// Recognize the exact Qwen3.6-35B-A3B chat template on the Q8_0 pair.
/// Only the supported subset is rendered, without running checkpoint code.
pub fn is_qwen36_template(template: &str) -> bool {
    template.len() == 7764
        && format!("{:x}", Sha256::digest(template.as_bytes()))
            == "e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259"
}

/// Maximum compressed image size for structured requests, before base64 encoding.
pub const MAX_IMAGE_BYTES: usize = 8 << 20;
/// Maximum generated content tokens for an HTTP or embedded image question.
pub const MAX_CHAT_OUTPUT: usize = 2048;

/// An ordered, single-image user turn with an optional plain system message.
/// The image stays separate from both text runs. No filename or URL is accepted.
pub struct ImageQuestion {
    /// Plain text system instructions, if present.
    pub system: Option<String>,
    /// Text immediately preceding the image.
    pub before: String,
    /// Text immediately following the image.
    pub after: String,
    /// Exact image/png or image/jpeg media type.
    pub mime: String,
    /// Compressed image bytes, never a URL or path.
    pub data: Vec<u8>,
    /// Requested continuation length.
    pub max_new_tokens: usize,
}

/// Caller-correctable image errors. Diagnostics never echo the image or prompt.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    /// Invalid content, MIME type, dimensions or encoding.
    #[error("invalid or unsupported image")]
    InvalidImage,
    /// Image byte limit exceeded.
    #[error("image exceeds the 8 MiB compressed input limit")]
    TooLarge,
    /// Invalid plain text or control markers.
    #[error(
        "expected a nonempty question and at most 16 KiB of plain text without control tokens"
    )]
    InvalidText,
    /// Request would exceed the configured memory budget.
    #[error("image and requested output exceed the model's memory budget")]
    Budget,
    /// The continuation is too large.
    #[error("image max_tokens must be between 1 and {MAX_CHAT_OUTPUT}")]
    OutputLimit,
}

/// Detect reserved media delimiters before any paired checkpoint lookup.
pub fn contains_media_control(text: &str) -> bool {
    crate::contains_visual_control(text)
        || [
            "<|audio_start|>",
            "<|audio_end|>",
            "<|audio_pad|>",
            "<tts_pad>",
            "<tts_text_bos>",
            "<tts_text_eod>",
            "<tts_text_bos_single>",
        ]
        .iter()
        .any(|tag| text.contains(tag))
}

fn plain(text: &str) -> bool {
    !contains_media_control(text)
        && !["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
            .iter()
            .any(|tag| text.contains(tag))
}

fn validate_text(system: Option<&str>, before: &str, after: &str) -> Result<()> {
    let system = system.unwrap_or_default();
    if system
        .len()
        .saturating_add(before.len())
        .saturating_add(after.len())
        > MAX_PROMPT_BYTES
        || (before.trim().is_empty() && after.trim().is_empty())
        || ![system, before, after].into_iter().all(plain)
    {
        return Err(ImageError::InvalidText.into());
    }
    Ok(())
}

fn validate_request(request: &VisionRequest) -> Result<()> {
    ensure!(
        (1..=MAX_OUTPUT_TOKENS).contains(&request.max_tokens),
        "vision output limit must be 1 through {MAX_OUTPUT_TOKENS}"
    );
    validate_text(None, "", &request.prompt)?;
    ensure!(
        request.memory_budget_bytes > HEADROOM,
        "vision budget must exceed the 512 MiB runtime reserve"
    );
    Ok(())
}

pub(crate) enum PairInput {
    Text(crate::GenerateRequest),
    Still {
        system: Option<String>,
        before: String,
        after: String,
        pixels: input::RgbImage,
        max_new_tokens: usize,
    },
}

type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

impl PairInput {
    pub(crate) fn decode(question: ImageQuestion, control: &mut Control<'_>) -> Result<Self> {
        control()?;
        let ImageQuestion {
            system,
            before,
            after,
            data,
            mime,
            max_new_tokens,
        } = question;
        validate_text(system.as_deref(), &before, &after)?;
        if !(1..=MAX_CHAT_OUTPUT).contains(&max_new_tokens) {
            return Err(ImageError::OutputLimit.into());
        }
        if data.len() > MAX_IMAGE_BYTES {
            return Err(ImageError::TooLarge.into());
        }
        if data.is_empty() || !matches!(mime.as_str(), "image/png" | "image/jpeg") {
            return Err(ImageError::InvalidImage.into());
        }
        ensure!(
            available_memory()?.effective_available_bytes() >= HEADROOM,
            "insufficient memory for image decoding"
        );
        let mut cancelled = None;
        let decoded = input::read_bytes(&mime, &data, &mut || {
            if let Err(error) = control() {
                cancelled = Some(error);
                anyhow::bail!("image decode interrupted");
            }
            Ok(())
        });
        if let Some(error) = cancelled {
            return Err(error);
        }
        control()?;
        let pixels = decoded.map_err(|_| ImageError::InvalidImage)?;
        Ok(Self::Still {
            system,
            before,
            after,
            pixels,
            max_new_tokens,
        })
    }
}

// Only these fixed fragments may introduce control IDs. Text on either side of
// the visual span is tokenized separately so no BPE merge can cross it.
fn render(
    hybrid: bool,
    tokenizer: &Qwen2Tokenizer,
    system: Option<&str>,
    before: &str,
    after: &str,
    cells: usize,
) -> Result<Vec<u32>> {
    // The hybrid template trims the complete rendered content, including
    // the image span. Preserve spaces immediately adjacent to that span.
    let (system, before, after, start, pad, end) = if hybrid {
        (
            system.map(str::trim),
            before.trim_start(),
            after.trim_end(),
            248_053,
            248_056,
            248_054,
        )
    } else {
        (system, before, after, 151_652, 151_655, 151_653)
    };
    let mut tokens = Vec::new();
    let append = |tokens: &mut Vec<u32>, text: &str| -> Result<()> {
        if !text.is_empty() {
            let ids = tokenizer.encode(text, false)?;
            if ids.iter().any(|&id| {
                if hybrid {
                    matches!(id, 248_044..=248_046) || qwen35moe::is_media(id)
                } else {
                    matches!(id, 151_643..=151_645 | 151_652..=151_656)
                }
            }) {
                return Err(ImageError::InvalidText.into());
            }
            tokens.extend(ids);
        }
        Ok(())
    };
    if let Some(text) = system {
        tokens.extend(tokenizer.encode("<|im_start|>", true)?);
        append(&mut tokens, &format!("system\n{text}"))?;
        tokens.extend(tokenizer.encode("<|im_end|>\n", true)?);
    }
    tokens.extend(tokenizer.encode("<|im_start|>", true)?);
    append(&mut tokens, &format!("user\n{before}"))?;
    tokens.push(start);
    tokens.extend(std::iter::repeat_n(pad, cells));
    tokens.push(end);
    append(&mut tokens, after)?;
    // Use the template's non-thinking option for image descriptions. Encode
    // framing together so consecutive newlines can merge in the tokenizer.
    let suffix = if hybrid {
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    } else {
        "<|im_end|>\n<|im_start|>assistant\n"
    };
    tokens.extend(tokenizer.encode(suffix, true)?);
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

enum PairModel {
    Dense {
        model: QwenModel,
        encoder: Qwen3VlProjector,
    },
    Hybrid {
        model: Qwen36Model,
        encoder: Qwen36Projector,
    },
}

impl PairModel {
    fn memory_plan(&self, width: usize, height: usize) -> Result<VisionMemory> {
        match self {
            Self::Dense { encoder, .. } => encoder.memory_plan(width, height),
            Self::Hybrid { encoder, .. } => encoder.memory_plan(width, height),
        }
    }

    fn is_hybrid(&self) -> bool {
        matches!(self, Self::Hybrid { .. })
    }
}

/// Both open file identities remain live together. The projector cannot be
/// replaced behind the bound language model by changing the path on disk.
pub(crate) struct BoundPair {
    text: Gguf,
    projector: Gguf,
    tokenizer: Qwen2Tokenizer,
    backend: PairModel,
    budget: u64,
    headroom: u64,
}

pub(crate) struct Prepared {
    required_bytes: u64,
    prompt: Vec<u32>,
    pixels: Option<input::RgbImage>,
    max_new_tokens: usize,
}

impl BoundPair {
    pub(crate) fn bind(
        language: &std::path::Path,
        visual: &std::path::Path,
        budget: u64,
        headroom: u64,
        policy: StorageOverride,
        control: &mut Control<'_>,
    ) -> Result<Self> {
        control()?;
        ensure!(
            headroom >= HEADROOM && budget > headroom,
            "invalid paired model budget"
        );
        ensure!(
            HEADROOM <= available_memory()?.effective_available_bytes(),
            "insufficient memory for paired model metadata"
        );
        check_checkpoint_storage([language, visual], policy)?;
        let text = Gguf::open_single(language).context("opening vision language checkpoint")?;
        check_checkpoint_storage(text.shards(), policy)?;
        control()?;
        let template = text
            .metadata()
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .context("missing vision chat template")?;
        let hybrid = match text.arch() {
            Some("qwen3vl") if is_qwen3_vl_template(template) => false,
            Some("qwen35moe") if is_qwen36_template(template) => true,
            _ => anyhow::bail!("unsupported paired language architecture or chat template"),
        };
        let tokenizer = Qwen2Tokenizer::from_gguf(&text)?;
        control()?;
        let projector = Gguf::open_single(visual).context("opening vision projector")?;
        check_checkpoint_storage(projector.shards(), policy)?;
        let backend = if hybrid {
            let model = Qwen36Model::load(&text)?;
            let encoder = Qwen36Projector::bind(&projector, &model)?;
            PairModel::Hybrid { model, encoder }
        } else {
            let model = QwenModel::load(&text)?;
            model.validate_device(&Cpu::new())?;
            let encoder = Qwen3VlProjector::bind(&projector, &model)?;
            PairModel::Dense { model, encoder }
        };
        let pair = Self {
            text,
            projector,
            tokenizer,
            backend,
            budget,
            headroom,
        };
        // A text-only warmup cannot publish a pair incapable of fitting even
        // the smallest legal image question.
        let min = pair.backend.memory_plan(32, 32)?;
        let prompt = render(hybrid, &pair.tokenizer, None, "", "?", min.image_tokens())?;
        pair.admit(
            prompt.len(),
            1,
            min.working_set_bytes(),
            min.feature_bytes(),
        )?;
        control()?;
        Ok(pair)
    }

    pub(crate) fn chat_template(&self) -> String {
        self.tokenizer
            .chat_template()
            .expect("checked at bind")
            .to_owned()
    }

    fn admit(&self, prompt: usize, output: usize, peak: u64, features: u64) -> Result<u64> {
        let context = match &self.backend {
            PairModel::Dense { model, .. } => model.config().context(),
            PairModel::Hybrid { .. } => qwen35moe::CONTEXT,
        };
        crate::ExecutionLimits {
            max_evaluated_tokens: Some(context),
        }
        .resolve(prompt, Some(output), 1)?;
        let needed = match &self.backend {
            PairModel::Dense { model, .. } => required_memory(
                peak,
                features,
                model.weight_memory()?.largest_request_bytes(),
                model.greedy_generate_buffer_bytes(prompt, output)?,
            )?
            .checked_add(self.headroom - HEADROOM),
            PairModel::Hybrid { model, .. } => {
                let decoder = model
                    .generate_buffer_bytes(prompt, output)?
                    .checked_add(features)
                    .context("Qwen3.6 feature storage overflows")?;
                self.headroom.checked_add(peak.max(decoder))
            }
        }
        .context("vision memory plan overflows")?;
        if needed > self.budget {
            return Err(anyhow::Error::new(ImageError::Budget).context(format!(
                "image request needs {needed} bytes, exceeding budget {}",
                self.budget
            )));
        }
        Ok(needed)
    }

    // Plan against the configured limit before retiring a warm owner. Check
    // actual free memory only once that owner's buffers have been released.
    pub(crate) fn check_available(&self, plan: &Prepared, cold: bool) -> Result<()> {
        let needed = if cold {
            self.budget
        } else {
            plan.required_bytes
        };
        ensure!(
            needed <= available_memory()?.effective_available_bytes(),
            "image request needs {needed} bytes, exceeding available memory"
        );
        Ok(())
    }

    pub(crate) fn prepare(&self, input: PairInput, control: &mut Control<'_>) -> Result<Prepared> {
        control()?;
        let (prompt, pixels, max_new_tokens, peak, features) = match input {
            PairInput::Text(text) => {
                let prompt = self.tokenizer.encode(&text.prompt, true)?;
                match &self.backend {
                    PairModel::Dense { model, .. } => model
                        .validate_text_tokens(&prompt)
                        .map_err(|_| crate::RequestError::UnsupportedMedia)?,
                    PairModel::Hybrid { .. } if prompt.iter().copied().any(qwen35moe::is_media) => {
                        return Err(crate::RequestError::UnsupportedMedia.into())
                    }
                    PairModel::Hybrid { .. } => {}
                }
                (prompt, None, text.max_new_tokens, 0, 0)
            }
            PairInput::Still {
                system,
                before,
                after,
                pixels,
                max_new_tokens,
            } => {
                let plan = self.backend.memory_plan(pixels.width, pixels.height)?;
                let prompt = render(
                    self.backend.is_hybrid(),
                    &self.tokenizer,
                    system.as_deref(),
                    &before,
                    &after,
                    plan.image_tokens(),
                )?;
                (
                    prompt,
                    Some(pixels),
                    max_new_tokens,
                    plan.working_set_bytes(),
                    plan.feature_bytes(),
                )
            }
        };
        control()?;
        let required_bytes = self.admit(prompt.len(), max_new_tokens, peak, features)?;
        Ok(Prepared {
            required_bytes,
            prompt,
            pixels,
            max_new_tokens,
        })
    }

    pub(crate) fn generate(
        &self,
        plan: Prepared,
        control: &mut Control<'_>,
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<crate::Generation> {
        let Prepared {
            prompt,
            pixels,
            max_new_tokens,
            ..
        } = plan;
        let cpu = Cpu::new();
        let source = ResidentSource::new(&self.text);
        let stops = [self.tokenizer.eos_token_id()];
        let mut sink = crate::native::Utf8Sink::new(on_text);
        let push = |id| sink.push_bytes(&self.tokenizer.decode_bytes(&[id], false)?);
        control()?;
        let image = pixels.is_some();
        let vision = ResidentSource::new(&self.projector);
        let output = match (&self.backend, pixels) {
            (PairModel::Dense { model, encoder }, Some(pixels)) => {
                let features = encoder.encode_rgb8(
                    &cpu,
                    &vision,
                    pixels.width,
                    pixels.height,
                    &pixels.pixels,
                    control,
                )?;
                drop(pixels);
                model.generate_image_greedy_controlled(
                    &cpu,
                    &source,
                    &prompt,
                    &features,
                    max_new_tokens,
                    &stops,
                    &mut *control,
                    push,
                )?
            }
            (PairModel::Dense { model, .. }, None) => model.generate_greedy_controlled(
                &cpu,
                &source,
                &prompt,
                max_new_tokens,
                &stops,
                false,
                &mut *control,
                push,
            )?,
            (PairModel::Hybrid { model, encoder }, pixels) => {
                let features = pixels
                    .map(|rgb| {
                        encoder.encode_rgb8(
                            &cpu,
                            &vision,
                            rgb.width,
                            rgb.height,
                            &rgb.pixels,
                            control,
                        )
                    })
                    .transpose()?;
                model.generate_greedy_controlled(
                    &source,
                    &prompt,
                    features.as_ref(),
                    max_new_tokens,
                    &stops,
                    &mut *control,
                    push,
                )?
            }
        };
        control()?;
        let at_limit = output.stop_token.is_none();
        Ok(crate::Generation {
            text: sink.finish_at_limit(image && at_limit)?,
            prompt_tokens: prompt.len(),
            completion_tokens: output.generated.len(),
            token_ids: output.generated,
            finish_reason: if at_limit {
                crate::FinishReason::Length
            } else {
                crate::FinishReason::Stop
            },
        })
    }
}

/// Answer a single local image question with CPU execution and greedy sampling.
pub fn answer(request: VisionRequest) -> Result<String> {
    answer_controlled(request, &mut || Ok(()))
}

/// As [`answer`], polling for cancellation through both model passes.
pub fn answer_controlled(request: VisionRequest, control: &mut Control<'_>) -> Result<String> {
    validate_request(&request)?;
    control()?;
    ensure!(
        request.memory_budget_bytes <= available_memory()?.effective_available_bytes(),
        "requested vision budget exceeds available memory"
    );
    let pixels = input::read_image_controlled(&request.image, control)?;
    let pair = BoundPair::bind(
        &request.model,
        &request.projector,
        request.memory_budget_bytes,
        HEADROOM,
        StorageOverride::RefuseUnsafe,
        control,
    )?;
    let input = PairInput::Still {
        system: None,
        before: String::new(),
        after: request.prompt,
        pixels,
        max_new_tokens: request.max_tokens,
    };
    let plan = pair.prepare(input, control)?;
    pair.check_available(&plan, false)?;
    Ok(pair.generate(plan, control, &mut |_| Ok(()))?.text)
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
            "<|audio_start|>",
            "<tts_text_bos_single>",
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
    fn structured_validation_and_cancellation_precede_model_loading() {
        let question = || ImageQuestion {
            system: None,
            before: "which color?".into(),
            after: String::new(),
            mime: "image/png".into(),
            data: vec![1],
            max_new_tokens: 800,
        };
        let bad = |q| PairInput::decode(q, &mut || Ok(())).err().unwrap();
        assert!(matches!(
            bad(ImageQuestion {
                system: Some("<|im_start|>".into()),
                ..question()
            })
            .downcast_ref::<ImageError>(),
            Some(ImageError::InvalidText)
        ));
        assert!(matches!(
            bad(ImageQuestion {
                data: vec![0; MAX_IMAGE_BYTES + 1],
                ..question()
            })
            .downcast_ref::<ImageError>(),
            Some(ImageError::TooLarge)
        ));
        assert!(matches!(
            bad(ImageQuestion {
                max_new_tokens: MAX_CHAT_OUTPUT + 1,
                ..question()
            })
            .downcast_ref::<ImageError>(),
            Some(ImageError::OutputLimit)
        ));
        let mut calls = 0;
        let error = PairInput::decode(question(), &mut || {
            calls += 1;
            ensure!(calls < 2, "client left");
            Ok(())
        })
        .err()
        .unwrap();
        assert_eq!(error.to_string(), "client left");
    }

    #[test]
    #[ignore = "requires the real local Qwen3-VL pair"]
    fn real_qwen3vl_vision_order_and_framing() -> Result<()> {
        let model = PathBuf::from(std::env::var_os("BEHOLDD_QWEN3_VL_MODEL").unwrap());
        let proj = PathBuf::from(std::env::var_os("BEHOLDD_QWEN3_VL_PROJECTOR").unwrap());
        let pair = BoundPair::bind(
            &model,
            &proj,
            1536 << 20,
            HEADROOM,
            StorageOverride::RefuseUnsafe,
            &mut || Ok(()),
        )?;
        let ids = render(
            false,
            &pair.tokenizer,
            Some("\nSystem"),
            "\nLeft ",
            " right",
            2,
        )?;
        let full = "<|im_start|>system\n\nSystem<|im_end|>\n<|im_start|>user\n\nLeft <|vision_start|><|image_pad|><|image_pad|><|vision_end|> right<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(ids, pair.tokenizer.encode(full, true)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN36_MODEL metadata"]
    fn real_qwen36_image_turn_uses_one_merged_span_and_closes_thinking() -> Result<()> {
        let checkpoint = Gguf::open_single(std::env::var("BEHOLDD_QWEN36_MODEL")?)?;
        let tok = Qwen2Tokenizer::from_gguf(&checkpoint)?;
        assert!(is_qwen36_template(tok.chat_template().unwrap()));
        let actual = render(true, &tok, Some("  Guide.  "), "   Left ", " right  ", 4)?;
        let expected = concat!(
            "<|im_start|>system\nGuide.<|im_end|>\n<|im_start|>user\nLeft ",
            "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|>",
            "<|vision_end|> right<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(actual, tok.encode(expected, true)?);
        Ok(())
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
