//! Opt-in, streamed CPU text graphs. Only binding sees a checkpoint. A
//! request owns its recurrent state and KV until it finishes or cancels.
use super::*;
use crate::ExperimentalText;
use beholdd_model::{
    nemotron::{self, NanoModel},
    phi4::Phi4Model,
    qwen35moe::{self, Qwen36Model},
    GenerateOutput,
};
use sha2::{Digest, Sha256};

impl ExperimentalText {
    /// Identify one of the supported, byte-exact templates without evaluating Jinja.
    /// Template recognition alone does not enable a decoder or grant capabilities.
    pub fn for_template(template: &str) -> Option<Self> {
        let (profile, expected) = match template.len() {
            462 => (
                Self::Phi4,
                "fe4120415a3858b873955c92ce3a103a95bc97c2cb00b72e62659aaf0f891ee5",
            ),
            1767 => (
                Self::Phi4ReasoningPlus,
                "4e88dcaabb2b09ddb706f789a9ca66bc60dc4cb05fc142ae20b418b46198829e",
            ),
            10504 => (
                Self::NemotronNano,
                "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862",
            ),
            _ => return crate::vision::is_qwen36_template(template).then_some(Self::Qwen36),
        };
        (format!("{:x}", Sha256::digest(template.as_bytes())) == expected).then_some(profile)
    }

    pub(super) fn architecture(self) -> &'static str {
        match self {
            Self::Phi4 | Self::Phi4ReasoningPlus => "phi3",
            Self::NemotronNano => "nemotron_h",
            Self::Qwen36 => "qwen35moe",
        }
    }

    fn capacity(self) -> usize {
        match self {
            Self::Phi4 => 16_384,
            Self::Phi4ReasoningPlus => 32_768,
            Self::NemotronNano => nemotron::CONTEXT,
            Self::Qwen36 => qwen35moe::CONTEXT,
        }
    }

    pub(super) fn limits(self) -> ExecutionLimits {
        ExecutionLimits {
            max_evaluated_tokens: Some(self.capacity()),
        }
    }

    pub(super) fn check_header(self, gguf: &Gguf) -> Result<()> {
        let meta = gguf.metadata();
        let template = meta
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .context("experimental text requires the checkpoint chat template")?;
        let key = format!("{}.context_length", self.architecture());
        ensure!(
            gguf.arch() == Some(self.architecture())
                && meta.get(&key).and_then(|v| v.as_u64()) == Some(self.capacity() as u64)
                && Self::for_template(template) == Some(self),
            "checkpoint architecture, context or template does not match {self:?}"
        );
        Ok(())
    }

    fn stops(self) -> &'static [u32] {
        // The first ID is the GGUF EOS. Suppress an alternate end-of-text
        // marker only for profiles that explicitly define one.
        match self {
            Self::Phi4 | Self::Phi4ReasoningPlus => &[100_265, 100_257],
            Self::NemotronNano => &[11, 2],
            Self::Qwen36 => &[248_046, 248_044, 248_063, 248_064, 248_065],
        }
    }

    fn check_tokenizer(self, tokenizer: &Qwen2Tokenizer) -> Result<()> {
        let (pre, vocab, bos, pad, add_bos) = match self {
            Self::Phi4 => ("dbrx", 100_352, 100_257, 100_257, false),
            Self::Phi4ReasoningPlus => ("dbrx", 100_352, 100_257, 100_349, false),
            Self::NemotronNano => ("pixtral", 131_072, 1, 0, true),
            Self::Qwen36 => ("qwen35", 248_320, 248_044, 248_044, false),
        };
        ensure!(
            tokenizer.pretokenizer() == pre
                && tokenizer.vocab_len() == vocab
                && tokenizer.bos_token_id() == Some(bos)
                && tokenizer.padding_token_id() == Some(pad)
                && tokenizer.eos_token_id() == self.stops()[0]
                && tokenizer.adds_bos_token() == add_bos
                && !tokenizer.adds_eos_token(),
            "tokenizer does not match {self:?}"
        );
        let markers: &[&str] = match self {
            Self::Phi4 | Self::Phi4ReasoningPlus => &["<|im_end|>", "<|endoftext|>"],
            Self::NemotronNano => &["<|im_end|>", "</s>"],
            Self::Qwen36 => &[
                "<|im_end|>",
                "<|endoftext|>",
                "<|fim_pad|>",
                "<|repo_name|>",
                "<|file_sep|>",
            ],
        };
        for (&id, &marker) in self.stops().iter().zip(markers) {
            let encoded = tokenizer.encode(marker, true)?;
            let expected = [bos, id];
            ensure!(
                tokenizer.decode(&[id], true)? == marker
                    && encoded == expected[usize::from(!add_bos)..],
                "unexpected {self:?} stop token {id}"
            );
        }
        if self == Self::Qwen36 {
            for (id, text) in [
                (248_058, "<tool_call>"),
                (248_059, "</tool_call>"),
                (248_068, "<think>"),
                (248_069, "</think>"),
            ] {
                ensure!(
                    tokenizer.decode(&[id], true)? == text && tokenizer.encode(text, true)? == [id],
                    "unexpected Qwen3.6 protocol delimiter {id}"
                );
            }
        }
        // Check framing through the actual encoder, including special token
        // kinds and any automatically inserted BOS.
        let (text, ids): (&str, &[u32]) = match self {
            Self::Phi4 | Self::Phi4ReasoningPlus => (
                "<|im_start|><|im_sep|><|im_end|>",
                &[100_264, 100_266, 100_265],
            ),
            Self::NemotronNano => (
                "<|im_start|><think></think><|im_end|>",
                &[1, 10, 12, 13, 11],
            ),
            Self::Qwen36 => ("<|im_start|><|im_end|>", &[248_045, 248_046]),
        };
        ensure!(
            tokenizer.encode(text, true)? == ids,
            "unexpected {self:?} chat control IDs"
        );
        Ok(())
    }
}

pub(super) struct TextDecoder {
    profile: ExperimentalText,
    graph: Graph,
}

enum Graph {
    Phi(Phi4Model),
    Nano(NanoModel),
    Hybrid(Qwen36Model),
}

impl TextDecoder {
    pub(super) fn bind(
        gguf: &Gguf,
        tokenizer: &Qwen2Tokenizer,
        profile: ExperimentalText,
    ) -> Result<Self> {
        profile.check_header(gguf)?;
        profile.check_tokenizer(tokenizer)?;
        let graph = match profile {
            ExperimentalText::Phi4 | ExperimentalText::Phi4ReasoningPlus => {
                let model = Phi4Model::load(gguf)?;
                ensure!(
                    model.context_length() == profile.capacity(),
                    "wrong Phi-4 variant"
                );
                Graph::Phi(model)
            }
            ExperimentalText::NemotronNano => Graph::Nano(NanoModel::load(gguf)?),
            ExperimentalText::Qwen36 => Graph::Hybrid(Qwen36Model::load(gguf)?),
        };
        Ok(Self { profile, graph })
    }

    pub(super) fn render_control(&self, id: u32) -> bool {
        match self.profile {
            ExperimentalText::Phi4ReasoningPlus => matches!(id, 5809 | 100_350 | 100_351),
            ExperimentalText::Qwen36 => matches!(id, 248_058 | 248_059 | 248_068 | 248_069),
            _ => false,
        }
    }

    pub(super) fn admit(
        &self,
        prompt: &[u32],
        output: usize,
        budget: u64,
        headroom: u64,
    ) -> Result<()> {
        self.profile
            .limits()
            .resolve(prompt.len(), Some(output), 1)?;
        let buffers = match &self.graph {
            Graph::Phi(m) => m.generate_buffer_bytes(prompt.len(), output)?,
            Graph::Nano(m) => m.generate_buffer_bytes(prompt.len(), output)?,
            Graph::Hybrid(m) => {
                if prompt.iter().copied().any(qwen35moe::is_media) {
                    return Err(RequestError::UnsupportedMedia.into());
                }
                m.generate_buffer_bytes(prompt.len(), output)?
            }
        };
        let needed = headroom
            .checked_add(buffers)
            .context("experimental text memory estimate overflow")?;
        ensure!(
            needed <= budget,
            "experimental text requires {needed} bytes, budget is {budget}"
        );
        ensure!(
            needed <= available_memory()?.effective_available_bytes(),
            "insufficient available memory for {needed} bytes of experimental text execution"
        );
        Ok(())
    }

    pub(super) fn generate(
        &self,
        weights: &dyn WeightSource,
        prompt: &[u32],
        output: usize,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        emit: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerateOutput> {
        let stops = self.profile.stops();
        match &self.graph {
            Graph::Phi(m) => {
                m.generate_greedy_controlled(weights, prompt, output, stops, control, emit)
            }
            Graph::Nano(m) => {
                m.generate_greedy_controlled(weights, prompt, output, stops, control, emit)
            }
            Graph::Hybrid(m) => {
                m.generate_greedy_controlled(weights, prompt, None, output, stops, control, emit)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const EXAMPLE: &str = include_str!("../../../config.experimental-text.example.yaml");

    #[test]
    fn profiles_are_explicit_lazy_and_reject_impossible_requests_before_io() -> Result<()> {
        let config = RuntimeConfig::from_yaml_str(EXAMPLE)?;
        config.validate_standalone()?;
        let runtime = NativeRuntime::new(config)?;
        let models = runtime.models()?;
        assert_eq!(models.len(), 4);
        assert!(models
            .iter()
            .all(|m| !m.loaded && m.compatibility == ModelCompatibility::Unverified));
        let archs = runtime.descriptor().architectures;
        for arch in ["phi3", "nemotron_h", "qwen35moe"] {
            assert_eq!(archs.iter().filter(|&&a| a == arch).count(), 1);
        }
        for (id, capacity) in [
            ("phi-4", 16_384),
            ("phi-4-reasoning-plus", 32_768),
            ("nemotron-3-nano-4b", 1_048_576),
            ("qwen3.6-35b-a3b", 262_144),
        ] {
            let limits = runtime.execution_limits(id)?;
            assert_eq!(limits.resolve(capacity, None, 16)?, 1);
            let err = runtime
                .plan_request(id, "x", Some(capacity + 1), 1)
                .unwrap_err();
            assert!(matches!(
                err.downcast_ref::<RequestError>(),
                Some(RequestError::ContextCapacity { .. })
            ));
            runtime.unload(id)?;
        }
        let err = runtime
            .plan_request("qwen3.6-35b-a3b", "<|image_pad|>", Some(1), 1)
            .unwrap_err();
        assert_eq!(err.downcast_ref(), Some(&RequestError::UnsupportedMedia));
        assert_eq!(runtime.models()?, models);
        Ok(())
    }

    #[test]
    fn experimental_config_is_opt_in_and_rejects_mixed_execution() -> Result<()> {
        let config = RuntimeConfig::from_yaml_str(EXAMPLE)?;
        assert_eq!(
            ModelConfig::new("phi-4", "phi-4.gguf").experimental_text,
            None
        );
        assert!(RuntimeConfig::from_yaml_str(&EXAMPLE.replace("phi4\n", "phi4-mini\n")).is_err());
        for case in 0..8 {
            let mut changed = config.clone();
            let model = &mut changed.models[0];
            match case {
                0 => changed.memory_budget_bytes = None,
                1 => model.runtime_headroom_bytes = Some(crate::vision::HEADROOM - 1),
                2 => model.memory_budget_bytes = Some(crate::vision::HEADROOM),
                3 => model.execution_backend = ExecutionBackend::Hag,
                4 => model.task = ModelTask::Embedding,
                5 => model.vision_projector_path = Some("visual.gguf".into()),
                6 => model.pinned_cache_bytes = 1,
                _ => model.near_miss_prefetch = true,
            }
            assert!(changed.validate().is_err(), "accepted case {case}");
        }
        for n in [0, 462, 1767, 7764, 10504] {
            assert_eq!(ExperimentalText::for_template(&"x".repeat(n)), None);
        }
        Ok(())
    }

    #[test]
    #[ignore = "set BEHOLDD_EXPERIMENTAL_CONFIG to local copies of the example checkpoints"]
    fn bind_experimental_text_profiles() -> Result<()> {
        let path =
            std::env::var_os("BEHOLDD_EXPERIMENTAL_CONFIG").context("missing config path")?;
        let config = RuntimeConfig::from_path(std::path::Path::new(&path))?;
        let mut bound = 0;
        for model in &config.models {
            let Some(profile) = model.experimental_text else {
                continue;
            };
            let checkpoint = checkpoint_metadata(model, &mut || Ok(()))?;
            let tokenizer = Qwen2Tokenizer::from_gguf(&checkpoint)?;
            let decoder = TextDecoder::bind(&checkpoint, &tokenizer, profile)?;
            let ids = tokenizer.encode("Hello 12345 😃", true)?;
            assert_eq!(tokenizer.decode(&ids, false)?, "Hello 12345 😃");
            decoder.admit(
                &ids,
                1,
                model
                    .memory_budget_bytes
                    .or(config.memory_budget_bytes)
                    .unwrap(),
                model
                    .runtime_headroom_bytes
                    .unwrap_or(config.runtime_headroom_bytes),
            )?;
            assert!(decoder
                .admit(&ids, 1, crate::vision::HEADROOM, crate::vision::HEADROOM)
                .is_err());
            bound += 1;
        }
        ensure!(bound > 0, "expected at least one experimental model");
        Ok(())
    }
}
