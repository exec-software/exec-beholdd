//! In-process byte generation under the same admission lock as GGUF and Nomic.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use beholdd_memory::available_memory;
use beholdd_model::demiurge::{Demiurge, WINDOW};

use super::{
    check_model_storage, fit_budget, lock_runtime_execution, NativeRuntime, RegistryEntry, Utf8Sink,
};
use crate::{DemiurgeConfig, FinishReason, GenerateRequest, Generation, RequestError};

// The restricted reader holds one ~17 MB snapshot and 46 decoded FP32
// storages of similar total size. Allow slack for allocation and binding.
// The full 512-position KV cache occupies 4 MiB alongside bounded scratch.
const LOAD_BYTES: u64 = 48 << 20;
const WORKSPACE_BYTES: u64 = 16 << 20;

pub(super) struct LoadedDemiurge {
    model: Demiurge,
    budget: u64,
}

impl NativeRuntime {
    pub(super) fn generate_demiurge(
        &self,
        entry: &RegistryEntry,
        profile: &DemiurgeConfig,
        request: &GenerateRequest,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<Generation> {
        control()?;
        if request.prompt.is_empty() {
            return Err(RequestError::EmptyPrompt.into());
        }
        // The window is measured in bytes, even if it bisects a UTF-8 scalar.
        let prompt = request.prompt.as_bytes();
        let prompt = &prompt[prompt.len().saturating_sub(WINDOW)..];
        let limit = request.max_new_tokens.min(profile.max_output_bytes);
        let _admission = lock_runtime_execution(&self.execution, control)?;
        let slot = || {
            entry
                .demiurge
                .lock()
                .map_err(|_| anyhow!("Demiurge residency lock poisoned"))
        };
        let existing = slot()?.clone();
        let cold = existing.is_none();
        if cold {
            check_model_storage(&entry.config)?;
            control()?;
        }
        let budget = fit_budget(
            LOAD_BYTES,
            WORKSPACE_BYTES,
            entry
                .config
                .runtime_headroom_bytes
                .unwrap_or(self.config.runtime_headroom_bytes),
            existing
                .as_ref()
                .map(|owner| owner.budget)
                .or(entry.config.memory_budget_bytes)
                .or(self.config.memory_budget_bytes),
            || self.evict_other_models(&request.model),
            || Ok(available_memory()?.effective_available_bytes()),
            cold,
        )?;
        control()?;
        let owner = match existing {
            Some(owner) => owner,
            None => Arc::new(LoadedDemiurge {
                model: Demiurge::from_storages(beholdd_format::demiurge::read_storages(
                    &entry.config.path,
                    &profile.sha256,
                    control,
                )?)?,
                budget,
            }),
        };
        control()?;
        let mut sink = Utf8Sink::new(on_text);
        sink.replace_invalid = true;
        let mut tokens = Vec::with_capacity(limit);
        owner.model.generate(prompt, limit, control, &mut |byte| {
            tokens.push(u32::from(byte));
            sink.push_bytes(&[byte])
        })?;
        ensure!(tokens.len() == limit, "incomplete Demiurge generation");
        control()?;
        let text = sink.finish()?;
        control()?;
        // First use publishes only after the entire stream completed successfully.
        if cold {
            *slot()? = Some(owner);
        }
        Ok(Generation {
            text,
            prompt_tokens: prompt.len(),
            completion_tokens: tokens.len(),
            token_ids: tokens,
            finish_reason: FinishReason::Length,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ChatTemplate, ConfiguredRuntime, InferenceRuntime, ModelCompatibility, RuntimeConfig,
        RuntimeKind, UnloadError,
    };

    const EXAMPLE: &str = include_str!("../../../config.demiurge.example.yaml");

    #[test]
    fn demiurge_model_registration_and_planning_need_no_checkpoint() -> Result<()> {
        let config = RuntimeConfig::from_yaml_str(EXAMPLE)?;
        config.validate_standalone()?;
        let runtime = ConfiguredRuntime::new(config)?;
        let descriptor = runtime.descriptor();
        assert_eq!(descriptor.runtime, RuntimeKind::Native);
        assert!(descriptor.architectures.contains(&"moeoe-byte"));
        assert!(descriptor.model_formats.contains(&"pytorch-pt"));
        assert_eq!(descriptor.execution_backends, ["cpu"]);
        let card = runtime.model_profile("demiurge").unwrap();
        assert_eq!(card.display_name, "Demiurge");
        assert_eq!(card.context_bytes, WINDOW);
        assert_eq!(card.max_output_bytes, 320);
        assert!(card.metrics_path.is_none());
        assert_eq!(runtime.configured_backend("demiurge"), Some("cpu"));
        assert!(runtime.model_profile("unknown").is_none());
        assert_eq!(
            runtime.chat_template_controlled("demiurge", &mut || Ok(()))?,
            ChatTemplate::Legacy
        );
        let request = runtime.plan_request("demiurge", "x", Some(1024), 1)?;
        assert_eq!(request.max_new_tokens, 320);
        assert_eq!(
            runtime
                .plan_request("demiurge", "x", None, 3)?
                .max_new_tokens,
            3
        );
        assert!(runtime.plan_request("demiurge", "x", Some(0), 1).is_err());
        assert!(runtime.plan_request("demiurge", "", Some(1), 1).is_err());
        let error = runtime
            .generate_controlled(
                request,
                &mut || anyhow::bail!("cancel before I/O"),
                &mut |_| panic!(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("cancel before I/O"));
        assert_eq!(
            runtime.models()?[0].compatibility,
            ModelCompatibility::Unverified
        );
        assert!(!runtime.models()?[0].loaded);
        runtime.unload("demiurge")?;
        Ok(())
    }

    #[test]
    fn demiurge_validation_rejects_incompatible_serving_options() {
        for (key, bad) in [
            ("execution_backend: cpu", "execution_backend: hag"),
            ("task: completion", "task: embedding"),
            ("weight_mode: resident", "weight_mode: streaming"),
            ("fit_policy: exact", "fit_policy: degrade"),
            ("fit_policy: exact", "prefetch_bytes: 1"),
            ("fit_policy: exact", "near_miss_prefetch: true"),
            ("display_name: Demiurge", "display_name: ' '"),
            ("sha256: \"397", "sha256: \"A97"),
            ("max_output_bytes: 320", "max_output_bytes: 0"),
            ("max_output_bytes: 320", "max_output_bytes: 513"),
            ("max_output_bytes: 320", "python: /usr/bin/python"),
            ("max_output_bytes: 320", "metrics_path: ''"),
        ] {
            assert!(
                RuntimeConfig::from_yaml_str(&EXAMPLE.replace(key, bad)).is_err(),
                "{bad}"
            );
        }
        let mut config = RuntimeConfig::from_yaml_str(EXAMPLE).unwrap();
        let model = &mut config.models[0];
        model.demiurge.as_mut().unwrap().metrics_path = Some(model.path.clone());
        assert!(config.validate().is_err());
    }

    #[cfg(feature = "managed-workers")]
    #[test]
    fn demiurge_and_legacy_routes_have_distinct_backends_and_shared_format() -> Result<()> {
        let yaml = format!(
            "{EXAMPLE}\n{}",
            r#"
byte_models:
  - id: old
    display_name: Worker fixture
    checkpoint: absent.pt
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    python: unused
    worker: unused
    implementation: unused
"#
        );
        let mut config = RuntimeConfig::from_yaml_str(&yaml)?;
        assert!(config.validate_standalone().is_err());
        let runtime = ConfiguredRuntime::new(config.clone())?;
        let descriptor = runtime.descriptor();
        assert_eq!(
            descriptor
                .architectures
                .iter()
                .filter(|&&a| a == "moeoe-byte")
                .count(),
            1
        );
        assert_eq!(
            descriptor
                .model_formats
                .iter()
                .filter(|&&a| a == "pytorch-pt")
                .count(),
            1
        );
        assert_eq!(runtime.configured_backend("old"), Some("pytorch-cpu"));
        assert_eq!(runtime.configured_backend("demiurge"), Some("cpu"));
        assert_eq!(
            runtime.model_profile("demiurge").unwrap().display_name,
            "Demiurge"
        );
        assert_eq!(
            runtime.model_profile("old").unwrap().display_name,
            "Worker fixture"
        );
        assert!(runtime.models()?.iter().all(|m| !m.loaded));
        config.byte_models[0].metrics_path = Some(config.models[0].path.clone());
        assert!(config.validate().is_err());
        Ok(())
    }

    #[test]
    fn demiurge_rejects_bad_request_and_honors_shared_admission() -> Result<()> {
        let runtime = NativeRuntime::new(RuntimeConfig::from_yaml_str(EXAMPLE)?)?;
        let mut request = GenerateRequest {
            prompt: String::new(),
            model: "demiurge".into(),
            max_new_tokens: 3,
        };
        let error = runtime
            .generate(request.clone(), &mut |_| panic!())
            .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<RequestError>(),
            Some(RequestError::EmptyPrompt)
        ));
        request.prompt = "test".into();
        request.max_new_tokens = 0;
        assert!(runtime
            .generate(request, &mut |_| panic!())
            .unwrap_err()
            .is::<RequestError>());
        let _held = runtime.execution.lock().unwrap();
        assert!(matches!(runtime.unload("demiurge"), Err(UnloadError::Busy)));
        Ok(())
    }

    #[test]
    fn demiurge_utf8_stream_replaces_malformed_and_truncated_sequences() -> Result<()> {
        let bytes = b"a\xf0\x9f\x98\x80\xf4\x90\x80\x80\xe2\x82b\xf0\x9f";
        for size in 1..=bytes.len() {
            let mut chunks = String::new();
            let mut emit = |s: &str| {
                chunks.push_str(s);
                Ok(())
            };
            let mut sink = Utf8Sink::new(&mut emit);
            sink.replace_invalid = true;
            for part in bytes.chunks(size) {
                sink.push_bytes(part)?;
            }
            let text = sink.finish()?;
            assert_eq!(text, String::from_utf8_lossy(bytes));
            assert_eq!(text, chunks);
        }
        Ok(())
    }
}
