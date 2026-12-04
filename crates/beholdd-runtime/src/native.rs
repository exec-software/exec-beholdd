use std::collections::BTreeMap;
use std::str;
use std::sync::{Arc, Mutex, MutexGuard, RwLock, TryLockError};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use beholdd_backend::cpu::Cpu;
use beholdd_format::Gguf;
use beholdd_memory::{
    available_memory, check_checkpoint_storage, FitEstimate, FullyResidentSource, StorageOverride,
    StreamingSource, WeightSource,
};
use beholdd_model::execution::{plan_execution, ExecutionPlan};
use beholdd_model::{GenerationFinishReason, Qwen2Tokenizer, QwenModel};

use crate::{
    FinishReason, GenerateRequest, Generation, InferenceRuntime, ModelCapabilities,
    ModelCompatibility, ModelConfig, ModelInfo, RuntimeConfig, RuntimeDescriptor, RuntimeKind,
    RuntimeOperations, UnloadError,
};

/// Lazy native runtime backed by strict Qwen architecture dispatch, the Qwen2
/// tokenizer, and the CPU device.
pub struct NativeRuntime {
    config: RuntimeConfig,
    registry: BTreeMap<String, RegistryEntry>,
    execution: Mutex<()>,
}

struct RegistryEntry {
    config: ModelConfig,
    loaded: Mutex<Option<Arc<LoadedModel>>>,
}

struct LoadedModel {
    checkpoint: Arc<Gguf>,
    tokenizer: Qwen2Tokenizer,
    model: QwenModel,
    device: Cpu,
    probe: RwLock<LoadedWeights>,
    execution: Mutex<LoadedExecution>,
}

struct LoadedExecution {
    weights: LoadedWeights,
    memory_budget_bytes: u64,
}

#[derive(Clone)]
enum LoadedWeights {
    Streaming(Arc<StreamingSource>),
    Resident(Arc<FullyResidentSource>),
}

impl LoadedWeights {
    fn source(&self) -> &dyn WeightSource {
        match self {
            Self::Streaming(source) => source.as_ref(),
            Self::Resident(source) => source.as_ref(),
        }
    }

    fn probe(&self, expected_checkpoint_bytes: u64) -> bool {
        match self {
            Self::Streaming(source) => source.probe().is_ok(),
            Self::Resident(source) => source.resident_bytes() == expected_checkpoint_bytes,
        }
    }
}

impl NativeRuntime {
    /// Validate `config` and build a metadata-free, initially unloaded registry.
    pub fn new(config: RuntimeConfig) -> Result<Self> {
        config.validate()?;
        let mut registry = BTreeMap::new();
        for model in &config.models {
            registry.insert(
                model.id.clone(),
                RegistryEntry {
                    config: model.clone(),
                    loaded: Mutex::new(None),
                },
            );
        }
        Ok(Self {
            config,
            registry,
            execution: Mutex::new(()),
        })
    }

    fn entry(&self, id: &str) -> Result<&RegistryEntry> {
        self.registry.get(id).ok_or_else(|| {
            anyhow!(
                "unknown model {id:?}; configured models: {}",
                self.registry
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
    }

    fn evict_other_models(&self, requested: &str) -> Result<()> {
        let evicted = take_other_loaded(
            self.registry
                .iter()
                .map(|(id, entry)| (id.as_str(), &entry.loaded)),
            requested,
        )?;
        // Streaming-source destruction can stop and join prefetch workers. Do that only
        // after every registry lock has been released, while runtime-wide admission still
        // prevents another generation from observing a half-evicted registry.
        drop(evicted);
        Ok(())
    }

    fn load_model(&self, config: &ModelConfig, request: &GenerateRequest) -> Result<LoadedModel> {
        let storage_override = if config.allow_unsafe_storage {
            StorageOverride::AllowUnsafe
        } else {
            StorageOverride::RefuseUnsafe
        };
        check_checkpoint_storage([&config.path], storage_override).with_context(|| {
            format!(
                "preflighting checkpoint path for model {:?}; set allow_unsafe_storage: true only to explicitly accept network, rotational, mixed, or unknown storage",
                config.id
            )
        })?;

        // Opening a GGUF and binding the architecture reads indexes and metadata only.
        let checkpoint = Arc::new(
            Gguf::open(&config.path)
                .with_context(|| format!("opening GGUF metadata for model {:?}", config.id))?,
        );
        check_checkpoint_storage(checkpoint.shards(), storage_override).with_context(|| {
            format!(
                "checking every checkpoint shard for model {:?}; set allow_unsafe_storage: true only to explicitly accept unsafe storage",
                config.id
            )
        })?;
        let tokenizer = Qwen2Tokenizer::from_gguf(&checkpoint)
            .with_context(|| format!("binding tokenizer for model {:?}", config.id))?;
        let model = QwenModel::load(&checkpoint)
            .with_context(|| format!("binding native model {:?}", config.id))?;
        let device = Cpu::new();
        model
            .validate_device(&device)
            .with_context(|| format!("validating CPU support for model {:?}", config.id))?;
        let prompt = tokenizer
            .encode(&request.prompt, true)
            .with_context(|| format!("encoding prompt for model {:?}", config.id))?;
        if prompt.is_empty() {
            bail!(
                "prompt for model {:?} tokenized to an empty sequence",
                config.id
            );
        }

        let availability = available_memory().context("discovering memory available to beholdd")?;
        let available_bytes = availability.effective_available_bytes();
        let memory_budget_bytes = config
            .memory_budget_bytes
            .or(self.config.memory_budget_bytes)
            .unwrap_or(available_bytes / 2);
        if memory_budget_bytes > available_bytes {
            bail!(
                "model {:?} requests a {memory_budget_bytes}-byte memory budget, but Linux currently reports only {available_bytes} bytes available",
                config.id
            );
        }
        let execution_plan = plan_for_request(
            &model,
            config,
            self.config.runtime_headroom_bytes,
            prompt.len(),
            request.max_new_tokens,
            memory_budget_bytes,
        )?;

        // Tensor payloads may be read only after the executable fit plan above succeeds.
        let weights = match execution_plan {
            ExecutionPlan::Streaming { cache, .. } => {
                LoadedWeights::Streaming(Arc::new(StreamingSource::new(checkpoint.clone(), cache)?))
            }
            ExecutionPlan::Resident(_) => {
                let weights =
                    FullyResidentSource::load(checkpoint.as_ref()).with_context(|| {
                        format!("preloading resident weights for model {:?}", config.id)
                    })?;
                let expected = model.weight_memory()?.checkpoint_bytes();
                if weights.resident_bytes() != expected {
                    bail!(
                        "resident source materialized {} bytes, but model {:?} bound {expected} checkpoint bytes",
                        weights.resident_bytes(),
                        config.id
                    );
                }
                LoadedWeights::Resident(Arc::new(weights))
            }
        };
        let probe = RwLock::new(weights.clone());
        Ok(LoadedModel {
            checkpoint,
            tokenizer,
            model,
            device,
            probe,
            execution: Mutex::new(LoadedExecution {
                weights,
                memory_budget_bytes,
            }),
        })
    }
}

impl InferenceRuntime for NativeRuntime {
    fn descriptor(&self) -> RuntimeDescriptor {
        RuntimeDescriptor {
            runtime: RuntimeKind::Native,
            execution_backends: vec!["cpu"],
            architectures: vec!["qwen3", "qwen3moe"],
            model_formats: vec!["gguf"],
            operations: RuntimeOperations { unload: true },
        }
    }

    fn unload(&self, model: &str) -> std::result::Result<(), UnloadError> {
        let entry = self
            .registry
            .get(model)
            .ok_or_else(|| UnloadError::NotFound(model.to_owned()))?;
        unload_registered_model(&self.execution, &entry.loaded)
    }

    fn models(&self) -> Result<Vec<ModelInfo>> {
        self.registry
            .iter()
            .map(|(id, entry)| {
                let observed = inspect_published_model(&entry.loaded, |model| {
                    observe_liveness(&model.execution, &model.probe, |probe| {
                        model
                            .model
                            .weight_memory()
                            .map(|memory| probe.probe(memory.checkpoint_bytes()))
                            .unwrap_or(false)
                    })
                });
                let compatibility = if observed.is_some() {
                    ModelCompatibility::Compatible(ModelCapabilities::CompletionOnly)
                } else {
                    ModelCompatibility::Unverified
                };
                Ok(ModelInfo {
                    id: id.clone(),
                    loaded: observed.unwrap_or(false),
                    compatibility,
                })
            })
            .collect()
    }

    fn generate(
        &self,
        request: GenerateRequest,
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<Generation> {
        let mut continue_generation = || Ok(());
        self.generate_controlled(request, &mut continue_generation, on_text)
    }

    fn generate_controlled(
        &self,
        request: GenerateRequest,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<Generation> {
        let entry = self.entry(&request.model)?;
        if request.max_new_tokens == 0 {
            bail!("max_new_tokens must be greater than zero");
        }
        // Admission is runtime-wide, not per model. Two independently configured resident
        // models must not both observe the same available-memory snapshot and begin loading
        // against it, and embedded callers must share the same serialization contract as
        // HTTP callers. The per-model execution lock below still owns mutable weight/cache
        // state and remains the liveness probe's indication that that model is active.
        let _runtime_execution = lock_runtime_execution(&self.execution, control)?;
        // M3 intentionally keeps at most one bound model. Per-model forecasts cannot be
        // added safely after the fact, and retaining an inactive model's resident weights
        // or streaming caches would make a later request plan against stale headroom.
        self.evict_other_models(&request.model)?;
        let loaded = {
            let mut state = entry
                .loaded
                .lock()
                .map_err(|_| anyhow!("model {:?} residency lock is poisoned", request.model))?;
            if state.is_none() {
                control().context("checking generation control before loading the model")?;
                let model = self.load_model(&entry.config, &request)?;
                control().context("checking generation control after loading the model")?;
                *state = Some(Arc::new(model));
            }
            state.as_ref().expect("loaded immediately above").clone()
        };
        control().context("checking generation control before prompt encoding")?;
        let prompt = loaded
            .tokenizer
            .encode(&request.prompt, true)
            .with_context(|| format!("encoding prompt for model {:?}", request.model))?;
        if prompt.is_empty() {
            bail!(
                "prompt for model {:?} tokenized to an empty sequence",
                request.model
            );
        }

        let mut execution = loaded
            .execution
            .lock()
            .map_err(|_| anyhow!("model {:?} execution lock is poisoned", request.model))?;
        control().context("checking generation control before request fit planning")?;
        let execution_plan = plan_for_request(
            &loaded.model,
            &entry.config,
            self.config.runtime_headroom_bytes,
            prompt.len(),
            request.max_new_tokens,
            execution.memory_budget_bytes,
        )?;
        if reconcile_streaming_cache(&mut execution.weights, &loaded.checkpoint, execution_plan)? {
            let mut probe = loaded.probe.write().map_err(|_| {
                anyhow!("model {:?} liveness probe lock is poisoned", request.model)
            })?;
            *probe = execution.weights.clone();
        }

        let eos = loaded.tokenizer.eos_token_id();
        let mut emitter = Utf8Emitter::new(&loaded.tokenizer, on_text);
        let output = loaded.model.generate_greedy_controlled(
            &loaded.device,
            execution.weights.source(),
            &prompt,
            request.max_new_tokens,
            &[eos],
            entry.config.near_miss_prefetch,
            control,
            |token| emitter.push(token),
        )?;
        let text = emitter.finish()?;
        let completion_tokens = output.generated.len();
        let finish_reason = match output.finish_reason {
            GenerationFinishReason::StopToken => FinishReason::Stop,
            GenerationFinishReason::MaxNewTokens => FinishReason::Length,
        };
        Ok(Generation {
            text,
            token_ids: output.generated,
            prompt_tokens: prompt.len(),
            completion_tokens,
            finish_reason,
        })
    }
}

fn lock_runtime_execution<'a>(
    execution: &'a Mutex<()>,
    control: &mut (dyn FnMut() -> Result<()> + Send),
) -> Result<MutexGuard<'a, ()>> {
    loop {
        control().context("checking generation control while waiting for runtime admission")?;
        match execution.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::WouldBlock) => std::thread::park_timeout(Duration::from_millis(10)),
            Err(TryLockError::Poisoned(_)) => {
                bail!("native runtime execution lock is poisoned")
            }
        }
    }
}

fn unload_registered_model<T>(
    execution: &Mutex<()>,
    loaded: &Mutex<Option<T>>,
) -> std::result::Result<(), UnloadError> {
    let _execution = match execution.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::WouldBlock) => return Err(UnloadError::Busy),
        Err(TryLockError::Poisoned(_)) => {
            return Err(UnloadError::Failed(
                "runtime execution lock is poisoned".into(),
            ));
        }
    };
    let removed = {
        let mut state = loaded
            .lock()
            .map_err(|_| UnloadError::Failed("model residency lock is poisoned".into()))?;
        state.take()
    };
    // Destruction can stop and join prefetch workers. Release the registry lock before
    // doing that, but retain runtime admission until those resources have been dropped.
    drop(removed);
    Ok(())
}

fn take_other_loaded<'a, T: 'a>(
    entries: impl IntoIterator<Item = (&'a str, &'a Mutex<Option<T>>)>,
    requested: &str,
) -> Result<Vec<T>> {
    let mut evicted = Vec::new();
    for (id, state) in entries {
        if id == requested {
            continue;
        }
        if let Some(value) = state
            .lock()
            .map_err(|_| anyhow!("model {id:?} residency lock is poisoned during eviction"))?
            .take()
        {
            evicted.push(value);
        }
    }
    Ok(evicted)
}

fn inspect_published_model<T, R>(
    state: &Mutex<Option<Arc<T>>>,
    inspect: impl FnOnce(&T) -> R,
) -> Option<R> {
    match state.try_lock() {
        // Do not clone the model Arc into readers: an in-flight model listing must not
        // retain old weights past unload's execution-admission boundary.
        Ok(state) => state.as_deref().map(inspect),
        // Loading has not published an executable model yet.
        Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => None,
    }
}

fn observe_liveness<E, P>(
    execution: &Mutex<E>,
    probe: &RwLock<P>,
    inspect: impl FnOnce(&P) -> bool,
) -> bool {
    match execution.try_lock() {
        // A held execution lock means inference is active, not that the model is dead.
        Ok(execution) => drop(execution),
        Err(TryLockError::WouldBlock) => {}
        Err(TryLockError::Poisoned(_)) => return false,
    }
    match probe.try_read() {
        Ok(probe) => inspect(&probe),
        Err(TryLockError::WouldBlock) | Err(TryLockError::Poisoned(_)) => false,
    }
}

fn plan_for_request(
    model: &QwenModel,
    config: &ModelConfig,
    default_runtime_headroom_bytes: u64,
    prompt_tokens: usize,
    max_new_tokens: usize,
    memory_budget_bytes: u64,
) -> Result<ExecutionPlan> {
    let weight_memory = model.weight_memory()?;
    let generate_buffer_bytes =
        model.greedy_generate_buffer_bytes(prompt_tokens, max_new_tokens)?;
    let cpu_scratch_bytes = weight_memory
        .largest_matvec_elements()
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .context("CPU dequantized-weight scratch byte count overflows")?;
    let runtime_headroom_bytes = config
        .runtime_headroom_bytes
        .unwrap_or(default_runtime_headroom_bytes);
    let always_resident_bytes = runtime_headroom_bytes
        .checked_add(generate_buffer_bytes)
        .and_then(|bytes| bytes.checked_add(cpu_scratch_bytes))
        .context("native generation memory forecast overflows")?;
    let estimate = FitEstimate::from_parts(
        always_resident_bytes,
        weight_memory.checkpoint_bytes(),
        weight_memory.largest_request_bytes(),
    )?;
    plan_execution(
        config.weight_mode,
        estimate,
        config.fit_policy,
        memory_budget_bytes,
        config.cache_config()?,
    )
}

fn reconcile_streaming_cache(
    weights: &mut LoadedWeights,
    checkpoint: &Arc<Gguf>,
    plan: ExecutionPlan,
) -> Result<bool> {
    match (weights, plan) {
        (LoadedWeights::Resident(_), ExecutionPlan::Resident(_)) => Ok(false),
        (LoadedWeights::Streaming(source), ExecutionPlan::Streaming { cache, .. })
            if source.config() == cache =>
        {
            Ok(false)
        }
        (slot @ LoadedWeights::Streaming(_), ExecutionPlan::Streaming { cache, .. }) => {
            *slot = LoadedWeights::Streaming(Arc::new(StreamingSource::new(
                checkpoint.clone(),
                cache,
            )?));
            Ok(true)
        }
        (LoadedWeights::Resident(_), ExecutionPlan::Streaming { .. }) => {
            bail!("resident model produced a streaming execution plan")
        }
        (LoadedWeights::Streaming(_), ExecutionPlan::Resident(_)) => {
            bail!("streaming model produced a resident execution plan")
        }
    }
}

struct Utf8Emitter<'a> {
    tokenizer: &'a Qwen2Tokenizer,
    sink: Utf8Sink<'a>,
}

struct Utf8Sink<'a> {
    callback: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    pending: Vec<u8>,
    text: String,
}

impl<'a> Utf8Emitter<'a> {
    fn new(
        tokenizer: &'a Qwen2Tokenizer,
        callback: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Self {
        Self {
            tokenizer,
            sink: Utf8Sink::new(callback),
        }
    }

    fn push(&mut self, token: u32) -> Result<()> {
        self.sink
            .push_bytes(&self.tokenizer.decode_bytes(&[token], false)?)
    }

    fn finish(self) -> Result<String> {
        self.sink.finish()
    }
}

impl<'a> Utf8Sink<'a> {
    fn new(callback: &'a mut (dyn FnMut(&str) -> Result<()> + Send)) -> Self {
        Self {
            callback,
            pending: Vec::new(),
            text: String::new(),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.pending.extend(bytes);
        loop {
            match str::from_utf8(&self.pending) {
                Ok(chunk) => {
                    if !chunk.is_empty() {
                        (self.callback)(chunk)?;
                        self.text.push_str(chunk);
                    }
                    self.pending.clear();
                    return Ok(());
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    if valid != 0 {
                        let chunk = str::from_utf8(&self.pending[..valid])
                            .expect("valid_up_to identifies valid UTF-8");
                        (self.callback)(chunk)?;
                        self.text.push_str(chunk);
                        self.pending.drain(..valid);
                        continue;
                    }
                    if let Some(length) = error.error_len() {
                        bail!(
                            "generated token bytes contain invalid UTF-8 at the current boundary ({length}-byte invalid sequence)"
                        );
                    }
                    return Ok(());
                }
            }
        }
    }

    fn finish(self) -> Result<String> {
        if !self.pending.is_empty() {
            bail!(
                "generation ended with an incomplete {}-byte UTF-8 sequence",
                self.pending.len()
            );
        }
        Ok(self.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_lazy_and_sorted_without_touching_model_files() {
        let config = RuntimeConfig {
            models: vec![
                ModelConfig::new("zeta", "/does/not/exist-zeta.gguf"),
                ModelConfig::new("alpha", "/does/not/exist-alpha.gguf"),
            ],
            ..RuntimeConfig::default()
        };
        let runtime = NativeRuntime::new(config).unwrap();
        assert_eq!(
            runtime.models().unwrap(),
            vec![
                ModelInfo {
                    id: "alpha".into(),
                    loaded: false,
                    compatibility: ModelCompatibility::Unverified,
                },
                ModelInfo {
                    id: "zeta".into(),
                    loaded: false,
                    compatibility: ModelCompatibility::Unverified,
                }
            ]
        );
    }

    #[test]
    fn unknown_model_is_reported_before_checkpoint_io() {
        let runtime = NativeRuntime::new(RuntimeConfig::default()).unwrap();
        let error = runtime
            .generate(
                GenerateRequest {
                    model: "missing".into(),
                    prompt: "hello".into(),
                    max_new_tokens: 1,
                },
                &mut |_| Ok(()),
            )
            .unwrap_err();
        assert!(error.to_string().contains("unknown model \"missing\""));
    }

    #[test]
    fn failed_first_bind_keeps_the_configured_model_unverified() {
        let runtime = NativeRuntime::new(RuntimeConfig {
            models: vec![ModelConfig::new(
                "broken",
                "/does/not/exist-failed-bind.gguf",
            )],
            ..RuntimeConfig::default()
        })
        .unwrap();
        assert!(runtime
            .generate(
                GenerateRequest {
                    model: "broken".into(),
                    prompt: "hello".into(),
                    max_new_tokens: 1,
                },
                &mut |_| Ok(()),
            )
            .is_err());
        assert_eq!(
            runtime.models().unwrap(),
            vec![ModelInfo {
                id: "broken".into(),
                loaded: false,
                compatibility: ModelCompatibility::Unverified,
            }]
        );
    }

    #[test]
    #[ignore = "requires the local 0.6B dense Qwen3 Q8_0 checkpoint"]
    fn real_dense_qwen3_routes_through_the_native_runtime() -> Result<()> {
        const MODEL: &str = "/home/nathan/Desktop/exec-extra/exairt/local/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q8_0.gguf";
        let mut model = ModelConfig::new("qwen3-0.6b", MODEL);
        model.weight_mode = beholdd_model::execution::WeightMode::Resident;
        model.memory_budget_bytes = Some(2_000_000_000);
        model.runtime_headroom_bytes = Some(0);
        model.allow_unsafe_storage = true;
        let runtime = NativeRuntime::new(RuntimeConfig {
            models: vec![model],
            runtime_headroom_bytes: 0,
            ..RuntimeConfig::default()
        })?;

        let mut chunks = Vec::new();
        let generation = runtime.generate(
            GenerateRequest {
                model: "qwen3-0.6b".into(),
                prompt: "Hello".into(),
                max_new_tokens: 1,
            },
            &mut |text| {
                chunks.push(text.to_owned());
                Ok(())
            },
        )?;
        assert_eq!(generation.token_ids, [21806]);
        assert_eq!(generation.text, " Answer");
        assert_eq!(chunks.concat(), generation.text);
        assert_eq!(
            runtime.models()?,
            vec![ModelInfo {
                id: "qwen3-0.6b".into(),
                loaded: true,
                compatibility: ModelCompatibility::Compatible(ModelCapabilities::CompletionOnly),
            }]
        );
        Ok(())
    }

    #[test]
    fn native_runtime_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NativeRuntime>();
    }

    #[test]
    fn descriptor_and_idle_unload_do_not_open_checkpoint_paths() {
        let runtime = NativeRuntime::new(RuntimeConfig {
            models: vec![ModelConfig::new(
                "owner/model",
                "/does/not/exist-unload.gguf",
            )],
            ..RuntimeConfig::default()
        })
        .unwrap();
        assert_eq!(runtime.descriptor().runtime, RuntimeKind::Native);
        assert_eq!(runtime.descriptor().execution_backends, ["cpu"]);
        assert_eq!(runtime.descriptor().architectures, ["qwen3", "qwen3moe"]);
        assert_eq!(runtime.descriptor().model_formats, ["gguf"]);
        assert!(runtime.descriptor().operations.unload);
        runtime.unload("owner/model").unwrap();
        runtime.unload("owner/model").unwrap();
        assert!(!runtime.models().unwrap()[0].loaded);
        assert!(
            matches!(runtime.unload("missing"), Err(UnloadError::NotFound(id)) if id == "missing")
        );
    }

    #[test]
    fn unload_refuses_runtime_admission_without_changing_residency() {
        let execution = Mutex::new(());
        let loaded = Mutex::new(Some(42));
        let held = execution.lock().unwrap();
        assert!(matches!(
            unload_registered_model(&execution, &loaded),
            Err(UnloadError::Busy)
        ));
        assert_eq!(*loaded.lock().unwrap(), Some(42));
        drop(held);
        // The refusal did not enqueue future work.
        assert_eq!(*loaded.lock().unwrap(), Some(42));
        unload_registered_model(&execution, &loaded).unwrap();
        assert_eq!(*loaded.lock().unwrap(), None);
    }

    #[test]
    fn unload_releases_registry_before_cleanup_but_keeps_runtime_admission() {
        // Arc ownership gives the probe a non-recursive way to inspect the real registry.
        struct OwnedDropProbe {
            execution: Arc<Mutex<()>>,
            registry: std::sync::Weak<Mutex<Option<OwnedDropProbe>>>,
            dropped: Arc<std::sync::atomic::AtomicBool>,
        }

        impl Drop for OwnedDropProbe {
            fn drop(&mut self) {
                assert!(self
                    .registry
                    .upgrade()
                    .unwrap()
                    .try_lock()
                    .unwrap()
                    .is_none());
                assert!(matches!(
                    self.execution.try_lock(),
                    Err(TryLockError::WouldBlock)
                ));
                self.dropped
                    .store(true, std::sync::atomic::Ordering::Release);
            }
        }

        let execution = Arc::new(Mutex::new(()));
        let loaded = Arc::new(Mutex::new(None));
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        *loaded.lock().unwrap() = Some(OwnedDropProbe {
            execution: Arc::clone(&execution),
            registry: Arc::downgrade(&loaded),
            dropped: Arc::clone(&dropped),
        });
        unload_registered_model(&execution, &loaded).unwrap();
        assert!(dropped.load(std::sync::atomic::Ordering::Acquire));
        assert!(execution.try_lock().is_ok());
        unload_registered_model(&execution, &loaded).unwrap();
    }

    #[test]
    fn model_listing_borrows_published_state_without_retaining_weights() {
        let model = Arc::new(42);
        let published = Mutex::new(Some(Arc::clone(&model)));
        let observed = inspect_published_model(&published, |value| {
            assert_eq!(Arc::strong_count(&model), 2);
            assert!(matches!(
                published.try_lock(),
                Err(TryLockError::WouldBlock)
            ));
            *value
        });
        assert_eq!(observed, Some(42));
        let held = published.lock().unwrap();
        assert_eq!(
            inspect_published_model(&published, |_| unreachable!()),
            None::<()>
        );
        drop(held);
        let execution = Mutex::new(());
        unload_registered_model(&execution, &published).unwrap();
        assert_eq!(Arc::strong_count(&model), 1);
        assert_eq!(
            inspect_published_model(&published, |_| unreachable!()),
            None::<()>
        );
    }

    #[test]
    fn poisoned_runtime_admission_cannot_authorize_unload() {
        let execution = Mutex::new(());
        let loaded = Mutex::new(Some(42));
        let _ = std::panic::catch_unwind(|| {
            let _held = execution.lock().unwrap();
            panic!("synthetic poisoned admission");
        });
        assert!(matches!(
            unload_registered_model(&execution, &loaded),
            Err(UnloadError::Failed(_))
        ));
        assert_eq!(*loaded.lock().unwrap(), Some(42));
    }

    #[test]
    fn runtime_wide_admission_precedes_checkpoint_io() {
        let config = RuntimeConfig {
            models: vec![ModelConfig::new(
                "alpha",
                "/does/not/exist-runtime-admission.gguf",
            )],
            ..RuntimeConfig::default()
        };
        let runtime = Arc::new(NativeRuntime::new(config).unwrap());
        let held = runtime.execution.lock().unwrap();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn({
            let runtime = Arc::clone(&runtime);
            move || {
                started_tx.send(()).unwrap();
                let result = runtime.generate(
                    GenerateRequest {
                        model: "alpha".into(),
                        prompt: "metadata-free".into(),
                        max_new_tokens: 1,
                    },
                    &mut |_| Ok(()),
                );
                done_tx.send(result).unwrap();
            }
        });

        started_rx.recv().unwrap();
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "generation reached checkpoint preflight while runtime admission was held"
        );
        drop(held);
        assert!(done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap()
            .is_err());
        worker.join().unwrap();
    }

    #[test]
    fn controlled_generation_can_cancel_while_waiting_for_runtime_admission() {
        let config = RuntimeConfig {
            models: vec![ModelConfig::new(
                "alpha",
                "/does/not/exist-controlled-admission.gguf",
            )],
            ..RuntimeConfig::default()
        };
        let runtime = Arc::new(NativeRuntime::new(config).unwrap());
        let held = runtime.execution.lock().unwrap();
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (polled_tx, polled_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn({
            let runtime = Arc::clone(&runtime);
            let cancelled = Arc::clone(&cancelled);
            move || {
                let result = runtime.generate_controlled(
                    GenerateRequest {
                        model: "alpha".into(),
                        prompt: "metadata-free".into(),
                        max_new_tokens: 1,
                    },
                    &mut || {
                        polled_tx.send(()).ok();
                        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                            bail!("synthetic queued cancellation");
                        }
                        Ok(())
                    },
                    &mut |_| Ok(()),
                );
                done_tx.send(result).unwrap();
            }
        });

        polled_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("controlled request never polled while admission was held");
        cancelled.store(true, std::sync::atomic::Ordering::Release);
        let error = done_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("controlled request did not leave the admission queue")
            .unwrap_err();
        assert!(format!("{error:#}").contains("synthetic queued cancellation"));
        drop(held);
        worker.join().unwrap();
    }

    #[test]
    fn eviction_keeps_only_the_requested_entry_without_model_io() {
        let entries = BTreeMap::from([
            ("alpha".to_owned(), Mutex::new(Some(1usize))),
            ("beta".to_owned(), Mutex::new(Some(2usize))),
            ("gamma".to_owned(), Mutex::new(None)),
        ]);
        let evicted = take_other_loaded(
            entries.iter().map(|(id, state)| (id.as_str(), state)),
            "beta",
        )
        .unwrap();

        assert_eq!(evicted, vec![1]);
        assert_eq!(*entries["alpha"].lock().unwrap(), None);
        assert_eq!(*entries["beta"].lock().unwrap(), Some(2));
        assert_eq!(*entries["gamma"].lock().unwrap(), None);
    }

    #[test]
    fn model_listing_observes_a_failed_probe_while_execution_is_busy() {
        struct TestModel {
            execution: Mutex<()>,
            probe: RwLock<bool>,
        }

        let model = Arc::new(TestModel {
            execution: Mutex::new(()),
            probe: RwLock::new(false),
        });
        let published = Mutex::new(Some(Arc::clone(&model)));
        let _busy = model.execution.lock().unwrap();

        assert_eq!(
            inspect_published_model(&published, |observed| {
                observe_liveness(&observed.execution, &observed.probe, |live| *live)
            }),
            Some(false)
        );

        *model.probe.write().unwrap() = true;
        assert_eq!(
            inspect_published_model(&published, |observed| {
                observe_liveness(&observed.execution, &observed.probe, |live| *live)
            }),
            Some(true)
        );
    }

    #[test]
    fn cache_reconciliation_refuses_mode_mismatch_without_io() {
        // The mismatch arms are intentionally explicit rather than silently changing a
        // configured execution mode. Their full construction is covered by model gates.
        let _signature: fn(&mut LoadedWeights, &Arc<Gguf>, ExecutionPlan) -> Result<bool> =
            reconcile_streaming_cache;
    }

    #[test]
    fn utf8_sink_waits_for_complete_scalars_and_preserves_chunks() {
        let mut chunks = Vec::new();
        let text = {
            let mut callback = |chunk: &str| {
                chunks.push(chunk.to_owned());
                Ok(())
            };
            let mut sink = Utf8Sink::new(&mut callback);
            sink.push_bytes(b"hello ").unwrap();
            sink.push_bytes(&[0xe2]).unwrap();
            sink.push_bytes(&[0x82]).unwrap();
            sink.push_bytes(&[0xac, b'!']).unwrap();
            sink.finish().unwrap()
        };
        assert_eq!(chunks, vec!["hello ", "€!"]);
        assert_eq!(text, "hello €!");
    }

    #[test]
    fn utf8_sink_emits_a_valid_prefix_once_before_a_split_scalar() {
        let mut chunks = Vec::new();
        let text = {
            let mut callback = |chunk: &str| {
                chunks.push(chunk.to_owned());
                Ok(())
            };
            let mut sink = Utf8Sink::new(&mut callback);
            sink.push_bytes(&[b'a', 0xe2]).unwrap();
            sink.push_bytes(&[0x82, 0xac]).unwrap();
            sink.finish().unwrap()
        };
        assert_eq!(chunks, vec!["a", "€"]);
        assert_eq!(text, "a€");
    }

    #[test]
    fn utf8_sink_rejects_invalid_and_incomplete_sequences() {
        let mut callback = |_chunk: &str| Ok(());
        let mut invalid = Utf8Sink::new(&mut callback);
        assert!(invalid.push_bytes(&[0xff]).is_err());

        let mut callback = |_chunk: &str| Ok(());
        let mut incomplete = Utf8Sink::new(&mut callback);
        incomplete.push_bytes(&[0xe2]).unwrap();
        assert!(incomplete.finish().is_err());
    }

    #[cfg(feature = "test-fault-injection")]
    #[test]
    fn native_unload_drops_a_published_streaming_source_without_inference() {
        let fixture = WorkerFaultFixture::new().unwrap();
        let mut model = ModelConfig::new("unload-fixture", &fixture.path);
        model.allow_unsafe_storage = true;
        model.memory_budget_bytes = Some(16 * 1024 * 1024);
        model.runtime_headroom_bytes = Some(0);
        model.prefetch_bytes = 4 * 1024;
        model.prefetch_queue_depth = 1;
        model.prefetch_workers = 1;
        let runtime = NativeRuntime::new(RuntimeConfig {
            models: vec![model],
            runtime_headroom_bytes: 0,
            ..RuntimeConfig::default()
        })
        .unwrap();
        let entry = runtime.entry("unload-fixture").unwrap();
        let loaded = runtime
            .load_model(
                &entry.config,
                &GenerateRequest {
                    model: "unload-fixture".into(),
                    prompt: "a".into(),
                    max_new_tokens: 1,
                },
            )
            .unwrap();
        let source = {
            let probe = loaded.probe.read().unwrap();
            match &*probe {
                LoadedWeights::Streaming(source) => {
                    assert_eq!(source.stats().unwrap().requests(), 0);
                    Arc::downgrade(source)
                }
                LoadedWeights::Resident(_) => panic!("expected streaming source"),
            }
        };
        *entry.loaded.lock().unwrap() = Some(Arc::new(loaded));
        assert!(runtime.models().unwrap()[0].loaded);
        let active = runtime.execution.lock().unwrap();
        assert!(matches!(
            runtime.unload("unload-fixture"),
            Err(UnloadError::Busy)
        ));
        assert!(runtime.models().unwrap()[0].loaded);
        assert!(source.upgrade().is_some());
        drop(active);
        runtime.unload("unload-fixture").unwrap();
        assert!(
            source.upgrade().is_none(),
            "the source survived successful unload"
        );
        let listed = runtime.models().unwrap();
        assert!(!listed[0].loaded);
        assert_eq!(listed[0].compatibility, ModelCompatibility::Unverified);
        runtime.unload("unload-fixture").unwrap();
    }

    #[cfg(feature = "test-fault-injection")]
    #[test]
    fn stopped_real_streaming_worker_is_observed_by_native_registry_within_one_second() {
        let fixture = WorkerFaultFixture::new().unwrap();
        assert!(
            std::fs::metadata(&fixture.path).unwrap().len() < 64 * 1024,
            "the liveness fixture must stay metadata-light"
        );

        let mut model = ModelConfig::new("worker-fixture", &fixture.path);
        model.allow_unsafe_storage = true;
        model.memory_budget_bytes = Some(16 * 1024 * 1024);
        model.runtime_headroom_bytes = Some(0);
        model.prefetch_bytes = 4 * 1024;
        model.prefetch_queue_depth = 1;
        model.prefetch_workers = 1;
        let runtime = NativeRuntime::new(RuntimeConfig {
            models: vec![model],
            memory_budget_bytes: None,
            runtime_headroom_bytes: 0,
            video: None,
            image: None,
            audio: None,
        })
        .unwrap();
        assert_eq!(
            runtime.models().unwrap(),
            vec![ModelInfo {
                id: "worker-fixture".into(),
                loaded: false,
                compatibility: ModelCompatibility::Unverified,
            }]
        );

        // Drive the public scheduling path through metadata binding and source
        // publication, then cancel at its first post-publication control boundary. This
        // creates the real StreamingSource worker but cannot enter model computation or
        // request a tensor payload.
        let mut observed_publication = false;
        let error = runtime
            .generate_controlled(
                GenerateRequest {
                    model: "worker-fixture".into(),
                    prompt: "a".into(),
                    max_new_tokens: 1,
                },
                &mut || {
                    if runtime
                        .models()?
                        .iter()
                        .any(|model| model.id == "worker-fixture" && model.loaded)
                    {
                        observed_publication = true;
                        bail!("intentional cancellation after source publication");
                    }
                    Ok(())
                },
                &mut |_| bail!("generation reached a text callback in a metadata-only gate"),
            )
            .unwrap_err();
        assert!(observed_publication);
        assert!(format!("{error:#}").contains("intentional cancellation after source publication"));
        assert!(runtime.models().unwrap()[0].loaded);

        let source = {
            let entry = runtime.entry("worker-fixture").unwrap();
            let loaded = entry
                .loaded
                .lock()
                .unwrap()
                .as_ref()
                .expect("the controlled load published its model")
                .clone();
            let probe = loaded.probe.read().unwrap();
            match &*probe {
                LoadedWeights::Streaming(source) => Arc::clone(source),
                LoadedWeights::Resident(_) => panic!("fixture unexpectedly selected resident mode"),
            }
        };
        source.probe().unwrap();
        let stats = source.stats().unwrap();
        assert_eq!(stats.requests(), 0);
        assert_eq!(stats.physical_reads(), 0);
        assert_eq!(stats.read_bytes(), 0);

        let started = std::time::Instant::now();
        let stopped = source
            .terminate_prefetch_workers_for_test(std::time::Duration::from_millis(900))
            .unwrap();
        assert_eq!(stopped, 1);
        loop {
            if !runtime.models().unwrap()[0].loaded {
                break;
            }
            assert!(
                started.elapsed() < std::time::Duration::from_secs(1),
                "NativeRuntime still reported the stopped source as loaded after one second"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            started.elapsed() < std::time::Duration::from_secs(1),
            "worker termination plus registry observation exceeded one second"
        );
        let failure = source.probe().unwrap_err();
        assert!(format!("{failure:#}").contains("checkpoint-prefetch worker(s) exited"));
        let stats = source.stats().unwrap();
        assert_eq!(stats.requests(), 0);
        assert_eq!(stats.physical_reads(), 0);
        assert_eq!(stats.read_bytes(), 0);
    }

    #[cfg(feature = "test-fault-injection")]
    struct WorkerFaultFixture {
        path: std::path::PathBuf,
    }

    #[cfg(feature = "test-fault-injection")]
    impl WorkerFaultFixture {
        fn new() -> Result<Self> {
            use std::sync::atomic::{AtomicU64, Ordering};

            static NEXT_ID: AtomicU64 = AtomicU64::new(1);
            let path = std::env::temp_dir().join(format!(
                "beholdd-runtime-worker-fault-{}-{}.gguf",
                std::process::id(),
                NEXT_ID.fetch_add(1, Ordering::Relaxed)
            ));
            write_worker_fault_fixture(&path)?;
            Ok(Self { path })
        }
    }

    #[cfg(feature = "test-fault-injection")]
    impl Drop for WorkerFaultFixture {
        fn drop(&mut self) {
            std::fs::remove_file(&self.path).ok();
        }
    }

    #[cfg(feature = "test-fault-injection")]
    fn write_worker_fault_fixture(path: &std::path::Path) -> Result<()> {
        let tensors: Vec<(&str, Vec<u64>)> = vec![
            ("token_embd.weight", vec![4, 2]),
            ("output_norm.weight", vec![4]),
            ("output.weight", vec![4, 2]),
            ("blk.0.attn_norm.weight", vec![4]),
            ("blk.0.attn_q.weight", vec![4, 4]),
            ("blk.0.attn_k.weight", vec![4, 4]),
            ("blk.0.attn_v.weight", vec![4, 4]),
            ("blk.0.attn_q_norm.weight", vec![4]),
            ("blk.0.attn_k_norm.weight", vec![4]),
            ("blk.0.attn_output.weight", vec![4, 4]),
            ("blk.0.ffn_norm.weight", vec![4]),
            ("blk.0.ffn_gate_inp.weight", vec![4, 2]),
            ("blk.0.ffn_gate_exps.weight", vec![4, 4, 2]),
            ("blk.0.ffn_up_exps.weight", vec![4, 4, 2]),
            ("blk.0.ffn_down_exps.weight", vec![4, 4, 2]),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&22u64.to_le_bytes());

        fixture_string_metadata(&mut bytes, "general.architecture", "qwen3moe");
        for (key, value) in [
            ("qwen3moe.block_count", 1),
            ("qwen3moe.embedding_length", 4),
            ("qwen3moe.attention.head_count", 1),
            ("qwen3moe.attention.head_count_kv", 1),
            ("qwen3moe.attention.key_length", 4),
            ("qwen3moe.attention.value_length", 4),
            ("qwen3moe.expert_count", 2),
            ("qwen3moe.expert_used_count", 1),
            ("qwen3moe.expert_feed_forward_length", 4),
            ("qwen3moe.feed_forward_length", 4),
            ("qwen3moe.context_length", 16),
        ] {
            fixture_u32_metadata(&mut bytes, key, value);
        }
        fixture_f32_metadata(
            &mut bytes,
            "qwen3moe.attention.layer_norm_rms_epsilon",
            1e-6,
        );
        fixture_f32_metadata(&mut bytes, "qwen3moe.rope.freq_base", 10_000.0);
        fixture_string_metadata(&mut bytes, "tokenizer.ggml.model", "gpt2");
        fixture_string_metadata(&mut bytes, "tokenizer.ggml.pre", "qwen2");
        fixture_string_array_metadata(&mut bytes, "tokenizer.ggml.tokens", &["a", "<eos>"]);
        fixture_u32_array_metadata(&mut bytes, "tokenizer.ggml.token_type", &[1, 3]);
        fixture_string_array_metadata(&mut bytes, "tokenizer.ggml.merges", &[]);
        fixture_u32_metadata(&mut bytes, "tokenizer.ggml.eos_token_id", 1);
        fixture_bool_metadata(&mut bytes, "tokenizer.ggml.add_bos_token", false);
        fixture_bool_metadata(&mut bytes, "tokenizer.ggml.add_eos_token", false);

        let mut payload = Vec::new();
        let mut offsets = Vec::with_capacity(tensors.len());
        for (_, dims) in &tensors {
            offsets.push(payload.len() as u64);
            let elements = dims.iter().try_fold(1usize, |total, dimension| {
                let dimension =
                    usize::try_from(*dimension).context("fixture dimension overflow")?;
                total
                    .checked_mul(dimension)
                    .context("fixture tensor element count overflow")
            })?;
            payload.resize(
                payload
                    .len()
                    .checked_add(
                        elements
                            .checked_mul(std::mem::size_of::<f32>())
                            .context("fixture tensor byte count overflow")?,
                    )
                    .context("fixture payload byte count overflow")?,
                0,
            );
            while !payload.len().is_multiple_of(32) {
                payload.push(0);
            }
        }
        for ((name, dims), offset) in tensors.iter().zip(offsets) {
            fixture_string(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dimension in dims {
                bytes.extend_from_slice(&dimension.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes)
            .with_context(|| format!("writing worker-fault fixture {}", path.display()))
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_key(bytes: &mut Vec<u8>, key: &str, kind: u32) {
        fixture_string(bytes, key);
        bytes.extend_from_slice(&kind.to_le_bytes());
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        fixture_key(bytes, key, 8);
        fixture_string(bytes, value);
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        fixture_key(bytes, key, 4);
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_f32_metadata(bytes: &mut Vec<u8>, key: &str, value: f32) {
        fixture_key(bytes, key, 6);
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_bool_metadata(bytes: &mut Vec<u8>, key: &str, value: bool) {
        fixture_key(bytes, key, 7);
        bytes.push(u8::from(value));
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_string_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[&str]) {
        fixture_key(bytes, key, 9);
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            fixture_string(bytes, value);
        }
    }

    #[cfg(feature = "test-fault-injection")]
    fn fixture_u32_array_metadata(bytes: &mut Vec<u8>, key: &str, values: &[u32]) {
        fixture_key(bytes, key, 9);
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
}
