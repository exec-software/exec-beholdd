//! Native Nomic encoder ownership. All tasks share NativeRuntime's admission lock.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_memory::{available_memory, FullyResidentSource};
use beholdd_model::nomic::{NomicBert, WIDTH};

use super::{checkpoint_metadata, lock_runtime_execution, NativeRuntime};
use crate::{EmbeddingError, Embeddings, ModelTask, MAX_EMBEDDING_BATCH};

pub(super) struct LoadedEncoder {
    model: NomicBert,
    source: FullyResidentSource,
    budget: u64,
    headroom: u64,
}

impl LoadedEncoder {
    pub(super) fn resident(&self) -> bool {
        self.model.weight_bytes() == self.source.resident_bytes()
    }
}

fn encode_inputs(
    model: &NomicBert,
    inputs: &[String],
    control: &mut (dyn FnMut() -> Result<()> + Send),
) -> Result<Vec<Vec<usize>>> {
    inputs
        .iter()
        .map(|text| {
            control()?;
            let tokens = model
                .tokenize(text)
                .ok_or(EmbeddingError::ContextCapacity)?;
            ensure!(tokens.len() > 2, EmbeddingError::InvalidInput);
            Ok(tokens)
        })
        .collect()
}

fn check_fit(
    model: &NomicBert,
    batch: &[Vec<usize>],
    budget: u64,
    headroom: u64,
    evict: Option<(&NativeRuntime, &str)>,
) -> Result<()> {
    // Inputs are processed sequentially. The largest sequence bounds scratch.
    let longest = batch
        .iter()
        .map(Vec::len)
        .max()
        .context("empty embedding batch")?;
    let workspace = model.workspace_bytes(longest)?;
    let required = model
        .weight_bytes()
        .checked_add(workspace)
        .and_then(|v| v.checked_add(headroom))
        .context("embedding memory forecast overflow")?;
    ensure!(
        required <= budget,
        "Nomic embedding requires {required} bytes, budget is {budget}"
    );
    // A request that cannot fit its configured budget must leave the warm
    // model intact. Account for reclaimable bytes only after this check.
    if let Some((runtime, id)) = evict {
        runtime.evict_other_models(id)?;
    }
    let available = available_memory()?.effective_available_bytes();
    // Reusing a warm owner must not charge its packed weights again.
    let additional = if evict.is_some() { budget } else { workspace };
    ensure!(
        additional <= available,
        "Nomic embedding needs {additional} available bytes, only {available} remain"
    );
    Ok(())
}

impl NativeRuntime {
    pub(super) fn encode_text(
        &self,
        id: &str,
        inputs: &[String],
        dimensions: Option<usize>,
        control: &mut (dyn FnMut() -> Result<()> + Send),
    ) -> Result<Embeddings> {
        let entry = self.entry(id)?;
        ensure!(
            entry.config.task == ModelTask::Embedding,
            EmbeddingError::WrongTask
        );
        ensure!(
            (1..=MAX_EMBEDDING_BATCH).contains(&inputs.len())
                && !inputs.iter().any(|s| s.trim().is_empty()),
            EmbeddingError::InvalidInput
        );
        let dimensions = dimensions.unwrap_or(WIDTH);
        ensure!(
            (1..=WIDTH).contains(&dimensions),
            EmbeddingError::InvalidDimensions
        );
        control()?;
        let _admission = lock_runtime_execution(&self.execution, control)?;
        let encoder_slot = || {
            entry
                .encoder
                .lock()
                .map_err(|_| anyhow!("encoder residency lock poisoned"))
        };
        let resident = encoder_slot()?.clone();
        let cold = resident.is_none();
        let (owner, batch) = if let Some(owner) = resident {
            let batch = encode_inputs(&owner.model, inputs, control)?;
            check_fit(&owner.model, &batch, owner.budget, owner.headroom, None)?;
            (owner, batch)
        } else {
            let checkpoint = checkpoint_metadata(&entry.config, control)?;
            let model = NomicBert::bind(Arc::clone(&checkpoint))?;
            // Validate every input before evicting another model or reading weights.
            let batch = encode_inputs(&model, inputs, control)?;
            control()?;
            let headroom = entry
                .config
                .runtime_headroom_bytes
                .unwrap_or(self.config.runtime_headroom_bytes);
            let budget = entry
                .config
                .memory_budget_bytes
                .or(self.config.memory_budget_bytes)
                .unwrap_or(available_memory()?.effective_available_bytes() / 2);
            check_fit(&model, &batch, budget, headroom, Some((self, id)))?;
            control()?;
            let source = FullyResidentSource::load(checkpoint.as_ref())?;
            ensure!(
                source.resident_bytes() == model.weight_bytes(),
                "Nomic payload size changed"
            );
            (
                Arc::new(LoadedEncoder {
                    model,
                    source,
                    budget,
                    headroom,
                }),
                batch,
            )
        };
        let mut vectors = Vec::with_capacity(batch.len());
        let mut prompt_tokens = 0;
        for tokens in batch {
            control()?;
            vectors.push(owner.model.embed(
                &Cpu::new(),
                &owner.source,
                &tokens,
                dimensions,
                control,
            )?);
            prompt_tokens += tokens.len();
        }
        control()?;
        // A failed first request must not advertise a usable binding.
        if cold {
            *encoder_slot()? = Some(owner);
        }
        Ok(Embeddings {
            vectors,
            prompt_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConfiguredRuntime, InferenceRuntime, RuntimeConfig, UnloadError};

    fn registry() -> RuntimeConfig {
        RuntimeConfig::from_yaml_str(
            r#"
models:
  - {id: text, path: absent.gguf}
  - {id: vectors, task: embedding, path: absent.gguf, weight_mode: resident}
"#,
        )
        .unwrap()
    }

    #[test]
    fn embedding_registry_is_lazy_and_never_treats_generation_as_embedding() {
        let runtime = ConfiguredRuntime::new(registry()).unwrap();
        assert_eq!(runtime.model_task("vectors"), ModelTask::Embedding);
        assert_eq!(runtime.model_task("text"), ModelTask::Completion);
        assert!(runtime.descriptor().architectures.contains(&"nomic-bert"));
        assert_eq!(
            runtime
                .execution_limits("vectors")
                .unwrap()
                .max_evaluated_tokens,
            Some(2048)
        );
        for (id, inputs, dimensions, expected) in [
            (
                "text",
                vec!["hello".into()],
                None,
                EmbeddingError::WrongTask,
            ),
            ("vectors", vec![], None, EmbeddingError::InvalidInput),
            (
                "vectors",
                vec!["  ".into()],
                None,
                EmbeddingError::InvalidInput,
            ),
            (
                "vectors",
                vec!["x".into(); 33],
                None,
                EmbeddingError::InvalidInput,
            ),
            (
                "vectors",
                vec!["hello".into()],
                Some(769),
                EmbeddingError::InvalidDimensions,
            ),
        ] {
            let error = runtime
                .embed_controlled(id, &inputs, dimensions, &mut || Ok(()))
                .unwrap_err();
            assert_eq!(error.downcast_ref::<EmbeddingError>(), Some(&expected));
        }
        assert_eq!(
            runtime
                .plan_request("vectors", "x", None, 1)
                .unwrap_err()
                .downcast_ref::<EmbeddingError>(),
            Some(&EmbeddingError::WrongTask)
        );
        let error = runtime
            .embed_controlled("vectors", &["hello".into()], None, &mut || {
                anyhow::bail!("cancelled")
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "cancelled");
        assert!(runtime.models().unwrap().iter().all(|model| !model.loaded));
        runtime.unload("vectors").unwrap();
    }

    #[test]
    fn embeddings_share_native_admission_and_refuse_unsupported_backends() {
        let runtime = NativeRuntime::new(registry()).unwrap();
        let _execution = runtime.execution.lock().unwrap();
        assert!(matches!(runtime.unload("vectors"), Err(UnloadError::Busy)));
        for option in 0..5 {
            let mut config = registry();
            let model = &mut config.models[1];
            match option {
                0 => model.execution_backend = crate::ExecutionBackend::Hag,
                1 => model.weight_mode = beholdd_model::execution::WeightMode::Streaming,
                2 => model.fit_policy = beholdd_memory::FitPolicy::Degrade,
                3 => model.near_miss_prefetch = true,
                _ => model.pinned_cache_bytes = 1024,
            }
            assert!(
                config.validate().is_err(),
                "accepted invalid option {option}"
            );
        }
    }
}
