use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use beholdd_memory::{CacheConfig, FitPolicy};
use beholdd_model::execution::WeightMode;
use serde::{Deserialize, Deserializer};

/// Conservative non-model allowance used when a config does not override it.
pub const DEFAULT_RUNTIME_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Strict YAML configuration for the native runtime.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeConfig {
    /// Optional Beholdd-owned media backend. Its process and job state belong to this server.
    #[cfg(feature = "managed-workers")]
    #[serde(default)]
    pub video: Option<crate::video::VideoConfig>,
    /// Optional image generation runtime with independent model and output ownership.
    #[cfg(feature = "managed-workers")]
    #[serde(default)]
    pub image: Option<crate::image::ImageConfig>,
    /// Optional owned audio generation architectures.
    #[cfg(feature = "managed-workers")]
    #[serde(default)]
    pub audio: Option<crate::audio::AudioConfig>,
    /// Optional hash-pinned PyTorch byte checkpoints.
    #[cfg(feature = "managed-workers")]
    #[serde(default)]
    pub byte_models: Vec<crate::ByteModelConfig>,
    /// Models exposed by this process.
    #[serde(default)]
    pub models: Vec<ModelConfig>,
    /// Optional hard execution budget shared as the default for every model.
    #[serde(default)]
    pub memory_budget_bytes: Option<u64>,
    /// Allowance for indexes, thread stacks, executable mappings, and allocator overhead.
    #[serde(default = "default_runtime_headroom_bytes")]
    pub runtime_headroom_bytes: u64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            #[cfg(feature = "managed-workers")]
            video: None,
            #[cfg(feature = "managed-workers")]
            image: None,
            #[cfg(feature = "managed-workers")]
            audio: None,
            #[cfg(feature = "managed-workers")]
            byte_models: Vec::new(),
            models: Vec::new(),
            memory_budget_bytes: None,
            runtime_headroom_bytes: DEFAULT_RUNTIME_HEADROOM_BYTES,
        }
    }
}

impl RuntimeConfig {
    /// Parse a complete YAML document and reject duplicate IDs or inconsistent caches.
    pub fn from_yaml_str(yaml: &str) -> Result<Self> {
        let config: Self = serde_yaml::from_str(yaml).context("parsing beholdd runtime YAML")?;
        config.validate()?;
        Ok(config)
    }

    /// Load YAML from `path`; relative checkpoint paths resolve beside the config file.
    pub fn from_path(path: &Path) -> Result<Self> {
        let yaml = fs::read_to_string(path)
            .with_context(|| format!("reading runtime config {}", path.display()))?;
        let mut config = Self::from_yaml_str(&yaml)
            .with_context(|| format!("loading runtime config {}", path.display()))?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        for model in &mut config.models {
            if model.path.is_relative() {
                model.path = base.join(&model.path);
            }
            if let Some(path) = &mut model.vision_projector_path {
                if path.is_relative() {
                    *path = base.join(&*path);
                }
            }
            if let Some(path) = model
                .demiurge
                .as_mut()
                .and_then(|d| d.metrics_path.as_mut())
            {
                if path.is_relative() {
                    *path = base.join(&*path);
                }
            }
        }
        #[cfg(feature = "managed-workers")]
        {
            for model in &mut config.byte_models {
                model.resolve_paths(base);
            }
            if let Some(video) = &mut config.video {
                video.resolve_paths(base);
            }
            if let Some(image) = &mut config.image {
                image.resolve_paths(base);
            }
            if let Some(audio) = &mut config.audio {
                audio.resolve_paths(base);
            }
        }
        config.validate()?;
        Ok(config)
    }

    /// Load `$BEHOLDD_HOME/config.yaml`, or `$HOME/.beholdd/config.yaml` when unset.
    pub fn from_default_path() -> Result<Self> {
        Self::from_path(&default_config_path()?)
    }

    /// Check that a standalone caller can serve every configured model without
    /// workers, even if another dependency enabled them through Cargo feature
    /// unification. Ordinary model validation still runs during parsing and
    /// runtime construction.
    pub fn validate_standalone(&self) -> Result<()> {
        #[cfg(feature = "managed-workers")]
        for (field, configured) in [
            ("byte_models", !self.byte_models.is_empty()),
            ("audio", self.audio.is_some()),
            ("image", self.image.is_some()),
            ("video", self.video.is_some()),
        ] {
            if configured {
                bail!("{field} requires managed workers and cannot run in standalone mode");
            }
        }
        Ok(())
    }

    /// Validate values supplied programmatically as strictly as parsed YAML.
    pub fn validate(&self) -> Result<()> {
        #[cfg(feature = "managed-workers")]
        {
            if let Some(video) = &self.video {
                video.validate()?;
            }
            if let Some(image) = &self.image {
                image.validate()?;
            }
            if let Some(audio) = &self.audio {
                audio.validate()?;
            }
        }
        // Check exact collisions without opening a checkpoint during registration.
        // The writer also verifies the actual journal handle before appending.
        let journals = self
            .models
            .iter()
            .filter_map(|m| m.demiurge.as_ref()?.metrics_path.as_ref());
        #[cfg(feature = "managed-workers")]
        let journals = journals.chain(
            self.byte_models
                .iter()
                .filter_map(|m| m.metrics_path.as_ref()),
        );
        let journals: HashSet<_> = journals.collect();
        let checkpoints = self
            .models
            .iter()
            .flat_map(|m| std::iter::once(&m.path).chain(m.vision_projector_path.iter()));
        #[cfg(feature = "managed-workers")]
        let checkpoints = checkpoints.chain(self.byte_models.iter().map(|m| &m.checkpoint));
        if checkpoints.into_iter().any(|p| journals.contains(p)) {
            bail!("a request journal cannot be a registered checkpoint");
        }
        let mut ids = HashSet::new();
        ids.try_reserve(self.models.len())
            .context("reserving model-ID validation set")?;
        for (index, model) in self.models.iter().enumerate() {
            if model.id.is_empty() || model.id.trim() != model.id {
                bail!("models[{index}].id must be non-empty and have no surrounding whitespace");
            }
            if !ids.insert(model.id.as_str()) {
                bail!("duplicate model id {:?}", model.id);
            }
            if model.path.as_os_str().is_empty() {
                bail!("model {:?} has an empty checkpoint path", model.id);
            }
            model.validate_execution_backend().with_context(|| {
                format!("validating execution backend for model {:?}", model.id)
            })?;
            if model.vision_projector_path.is_some() || model.experimental_text.is_some() {
                let reserve = model
                    .runtime_headroom_bytes
                    .unwrap_or(self.runtime_headroom_bytes);
                if reserve < crate::vision::HEADROOM
                    || model
                        .memory_budget_bytes
                        .or(self.memory_budget_bytes)
                        .is_none_or(|limit| limit <= reserve)
                {
                    bail!("vision and experimental text profiles require at least 512 MiB of headroom and an explicit larger memory budget");
                }
            }
            if model
                .memory_budget_bytes
                .or(self.memory_budget_bytes)
                .is_none_or(|v| v == 0)
            {
                if model.hag_qwen35.is_some() {
                    bail!(
                        "OpenMythos requires an explicit positive complete process memory budget"
                    );
                }
                if model.hag_qwen3vl.is_some() {
                    bail!(
                        "Qwen3-VL HAG requires an explicit positive complete process memory budget"
                    );
                }
            }
            let cache = model
                .cache_config()
                .with_context(|| format!("validating weight cache for model {:?}", model.id))?;
            if matches!(model.weight_mode, WeightMode::Resident) && cache.total_bytes() != 0 {
                bail!(
                    "model {:?} uses resident weights, so all streaming cache limits must be zero",
                    model.id
                );
            }
        }
        #[cfg(feature = "managed-workers")]
        for model in &self.byte_models {
            model.validate()?;
            if !ids.insert(model.id.as_str()) {
                bail!("duplicate model id {:?}", model.id);
            }
        }
        Ok(())
    }
}

/// Explicit model execution selection; existing configurations continue to use CPU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionBackend {
    /// Production CPU execution.
    #[default]
    Cpu,
    /// Experimental native HAG execution, available only with the `hag-native` feature.
    Hag,
}

/// Explicit device and allocation budget for experimental native HAG execution.
///
/// Existing configurations retain 2048 positions. Larger on-demand contexts are
/// explicit and remain subject to checkpoint, device and combined-memory admission.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HagConfig {
    /// Absolute `/dev/dri/renderD<number>` path; no automatic device selection.
    pub device: PathBuf,
    /// Positive hard budget for native HAG allocations, separate from the process budget.
    pub memory_budget_bytes: u64,
    /// Evaluated prompt/decode positions, 1..=16384; defaults to 2048.
    /// Larger contexts require a correspondingly larger allocation/process budget.
    #[serde(default = "default_hag_context_capacity")]
    pub context_capacity: usize,
}

fn default_hag_context_capacity() -> usize {
    2048
}

/// Experimental text-only Qwen3-VL HAG execution. All optional caches start disabled.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HagQwen3VlConfig {
    /// Maximum bytes retained for body weights, up to 64 MiB.
    pub body_cache_bytes: u64,
    /// Maximum bytes retained for the output head, up to 32 MiB.
    pub head_cache_bytes: u64,
    /// Maximum prompt positions sharing an upload (1, 2 or 4). Decode stays scalar.
    pub prefill_tokens: usize,
    /// Share a fence across independent prefill rows; requires a width of 2 or 4.
    pub batch_rows: bool,
    /// Group four independent Q/K normalizations per stage, even during decode.
    pub batch_heads: bool,
    /// Allow one worker to read the next packed tile while the current tile executes.
    pub prefetch_next_tile: bool,
}

impl Default for HagQwen3VlConfig {
    fn default() -> Self {
        Self {
            body_cache_bytes: 0,
            head_cache_bytes: 0,
            prefill_tokens: 2,
            batch_rows: false,
            batch_heads: false,
            prefetch_next_tile: false,
        }
    }
}

/// Explicit pinned OpenMythos profile. This experimental path requires a separate
/// `hag-openmythos` build feature; ordinary `hag-native` builds retain Qwen3 only.
/// Registration contains policy only and never opens a checkpoint or GPU.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HagQwen35Config {
    /// Largest requested row tile, 1..=4096; actual plans can reduce this limit.
    #[serde(default = "default_qwen35_tile_rows")]
    pub tile_rows: usize,
    /// Largest packed positional read, 1..=64 MiB.
    #[serde(default = "default_qwen35_read_bytes")]
    pub encoded_read_bytes: usize,
    /// Decoded tile/result bound, 1..=64 MiB; native payloads stay packed.
    #[serde(default = "default_qwen35_read_bytes")]
    pub decoded_read_bytes: usize,
    /// Independent reset deadline after cancellation, 1..=120000 milliseconds.
    #[serde(default = "default_qwen35_cleanup_timeout_ms")]
    pub cleanup_timeout_ms: u64,
}
fn default_qwen35_tile_rows() -> usize {
    4096
}
fn default_qwen35_read_bytes() -> usize {
    64 * 1024 * 1024
}
fn default_qwen35_cleanup_timeout_ms() -> u64 {
    60_000
}
impl Default for HagQwen35Config {
    fn default() -> Self {
        Self {
            tile_rows: default_qwen35_tile_rows(),
            encoded_read_bytes: default_qwen35_read_bytes(),
            decoded_read_bytes: default_qwen35_read_bytes(),
            cleanup_timeout_ms: default_qwen35_cleanup_timeout_ms(),
        }
    }
}

#[cfg(test)]
mod qwen35_profile_tests {
    use super::*;

    #[test]
    fn profile_defaults_are_explicit_bounded_policy_and_unknown_keys_refuse() {
        let profile: HagQwen35Config = serde_yaml::from_str("{}").unwrap();
        assert_eq!(profile, HagQwen35Config::default());
        assert_eq!(
            (
                profile.tile_rows,
                profile.encoded_read_bytes,
                profile.decoded_read_bytes
            ),
            (4096, 64 * 1024 * 1024, 64 * 1024 * 1024)
        );
        assert_eq!(profile.cleanup_timeout_ms, 60_000);
        profile.validate().unwrap();
        assert!(serde_yaml::from_str::<HagQwen35Config>("allow_cpu_fallback: true").is_err());
        assert!(serde_yaml::from_str::<HagQwen35Config>("checkpoint_sha256: user-claim").is_err());
        assert!(ModelConfig::new("plain", "/missing.gguf")
            .hag_qwen35
            .is_none());
    }

    #[test]
    #[cfg(not(all(target_os = "linux", feature = "hag-openmythos")))]
    fn ordinary_build_cannot_activate_the_staged_profile() {
        let mut model = ModelConfig::new("openmythos", "/missing.gguf");
        model.execution_backend = ExecutionBackend::Hag;
        model.hag = Some(HagConfig {
            device: "/dev/dri/renderD128".into(),
            memory_budget_bytes: 1024,
            context_capacity: 1,
        });
        model.hag_qwen35 = Some(HagQwen35Config::default());
        model.memory_budget_bytes = Some(1024);
        let error = RuntimeConfig {
            models: vec![model],
            ..RuntimeConfig::default()
        }
        .validate()
        .unwrap_err();
        assert!(format!("{error:#}").contains("hag-openmythos build feature"));
    }
}
impl HagQwen35Config {
    fn validate(&self) -> Result<()> {
        if !(1..=4096).contains(&self.tile_rows)
            || !(1..=64 * 1024 * 1024).contains(&self.encoded_read_bytes)
            || !(1..=64 * 1024 * 1024).contains(&self.decoded_read_bytes)
            || !(1..=120_000).contains(&self.cleanup_timeout_ms)
        {
            bail!("OpenMythos read, tile or cleanup limits are outside explicit bounds");
        }
        Ok(())
    }
}

/// The operation this model accepts. Completion is the existing default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTask {
    /// Autoregressive text generation.
    #[default]
    Completion,
    /// Bidirectional sentence encoding.
    Embedding,
}

/// Explicit CPU decoder selection for unqualified, pinned GGUF exports.
/// A profile constrains the manifest, tokenizer and chat framing together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ExperimentalText {
    /// Microsoft Phi-4 14B.
    #[serde(rename = "phi4")]
    Phi4,
    /// Microsoft Phi-4 Reasoning Plus 14B.
    #[serde(rename = "phi4-reasoning-plus")]
    Phi4ReasoningPlus,
    /// Microsoft Phi-4 Mini Instruct with tied output and LongRoPE.
    #[serde(rename = "phi4-mini-instruct")]
    Phi4Mini,
    /// Qwen3 Coder Next 80B, split Q6_K or Q8_0.
    #[serde(rename = "qwen3-coder-next")]
    CoderNext,
    /// NVIDIA Nemotron 3 Nano 4B, dense hybrid.
    #[serde(rename = "nemotron-3-nano-4b")]
    NemotronNano,
    /// Qwen3.6 35B A3B, without a visual encoder.
    #[serde(rename = "qwen3.6-35b-a3b")]
    Qwen36,
}

/// Native reader and CPU execution of a pinned grouped, weighted Demiurge byte model.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemiurgeConfig {
    /// Human-readable checkpoint name presented on the model card.
    pub display_name: String,
    /// Lowercase SHA-256 of the complete local checkpoint.
    pub sha256: String,
    /// Optional metadata-only request journal, relative to the YAML file.
    #[serde(default)]
    pub metrics_path: Option<PathBuf>,
    /// Hard cap on generated bytes in one request.
    #[serde(default = "default_demiurge_limit")]
    pub max_output_bytes: usize,
}

fn default_demiurge_limit() -> usize {
    320
}

impl DemiurgeConfig {
    fn validate(&self) -> Result<()> {
        if self.display_name.trim().is_empty()
            || self.sha256.len() != 64
            || !self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || !(1..=beholdd_model::demiurge::WINDOW).contains(&self.max_output_bytes)
            || self
                .metrics_path
                .as_ref()
                .is_some_and(|p| p.as_os_str().is_empty())
        {
            bail!("Demiurge requires a display name, lowercase SHA-256, nonempty optional journal path and 1..=512 output bytes");
        }
        Ok(())
    }
}

/// Native execution policy for one model.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// Stable API-facing identifier.
    pub id: String,
    /// First or only GGUF shard, or the single checkpoint for a Demiurge profile.
    pub path: PathBuf,
    /// Optional paired visual encoder. A configured path alone grants no capabilities.
    #[serde(default)]
    pub vision_projector_path: Option<PathBuf>,
    /// Experimental text-only graph. Never inferred from a filename or registry ID.
    #[serde(default)]
    pub experimental_text: Option<ExperimentalText>,
    /// Select the model task before opening checkpoint metadata.
    #[serde(default)]
    pub task: ModelTask,
    /// Opt into native byte completion instead of GGUF tokenization.
    #[serde(default)]
    pub demiurge: Option<DemiurgeConfig>,
    /// Explicit execution implementation; omitted entries continue to use CPU.
    #[serde(default)]
    pub execution_backend: ExecutionBackend,
    /// Required explicit HAG settings when `execution_backend` is `hag`.
    #[serde(default)]
    pub hag: Option<HagConfig>,
    /// Opt into the separately built, strictly pinned OpenMythos Q4_K owner.
    #[serde(default)]
    pub hag_qwen35: Option<HagQwen35Config>,
    /// Opt into text-only Qwen3-VL with the separate `hag-qwen3vl` build feature.
    #[serde(default)]
    pub hag_qwen3vl: Option<HagQwen3VlConfig>,
    /// Stream weights through bounded caches or preload every tensor payload.
    #[serde(default, deserialize_with = "deserialize_weight_mode")]
    pub weight_mode: WeightMode,
    /// Exact/degrade/refuse fit contract applied before payload reads.
    #[serde(default, deserialize_with = "deserialize_fit_policy")]
    pub fit_policy: FitPolicy,
    /// Model-specific hard budget, overriding the runtime-level value.
    #[serde(default)]
    pub memory_budget_bytes: Option<u64>,
    /// Model-specific runtime allowance, overriding the runtime-level value.
    #[serde(default)]
    pub runtime_headroom_bytes: Option<u64>,
    /// Explicitly allow network, rotational, mixed, or unidentifiable storage.
    #[serde(default)]
    pub allow_unsafe_storage: bool,
    /// Bytes retained for the repeated cyclic weight prefix.
    #[serde(default)]
    pub pinned_cache_bytes: u64,
    /// Bytes retained by the demand-driven LRU.
    #[serde(default)]
    pub demand_cache_bytes: u64,
    /// Bytes reserved for speculative reads.
    #[serde(default)]
    pub prefetch_bytes: u64,
    /// Maximum outstanding speculative requests.
    #[serde(default)]
    pub prefetch_queue_depth: usize,
    /// Number of concurrent speculative-read workers.
    #[serde(default)]
    pub prefetch_workers: usize,
    /// Enable the measured, optional near-miss expert prefetch experiment.
    #[serde(default)]
    pub near_miss_prefetch: bool,
}

impl ModelConfig {
    /// Construct a model entry with exact streaming and conservative storage defaults.
    pub fn new(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            path: path.into(),
            vision_projector_path: None,
            experimental_text: None,
            task: ModelTask::default(),
            demiurge: None,
            execution_backend: ExecutionBackend::default(),
            hag: None,
            hag_qwen35: None,
            hag_qwen3vl: None,
            weight_mode: WeightMode::default(),
            fit_policy: FitPolicy::default(),
            memory_budget_bytes: None,
            runtime_headroom_bytes: None,
            allow_unsafe_storage: false,
            pinned_cache_bytes: 0,
            demand_cache_bytes: 0,
            prefetch_bytes: 0,
            prefetch_queue_depth: 0,
            prefetch_workers: 0,
            near_miss_prefetch: false,
        }
    }

    pub(crate) fn cache_config(&self) -> Result<CacheConfig> {
        CacheConfig::new(self.pinned_cache_bytes, self.demand_cache_bytes)?.with_prefetch(
            self.prefetch_bytes,
            self.prefetch_queue_depth,
            self.prefetch_workers,
        )
    }

    fn validate_execution_backend(&self) -> Result<()> {
        if self.hag_qwen3vl.is_some() {
            if self.execution_backend != ExecutionBackend::Hag {
                bail!("hag_qwen3vl requires execution_backend: hag");
            }
            if self.hag_qwen35.is_some() {
                bail!("hag_qwen3vl cannot be combined with hag_qwen35");
            }
        }
        if let Some(path) = &self.vision_projector_path {
            if path.as_os_str().is_empty() || path == &self.path {
                bail!("vision_projector_path must name a separate projector");
            }
            if self.experimental_text.is_some() {
                bail!("experimental_text cannot be combined with a vision projector");
            }
        }
        if self.vision_projector_path.is_some() || self.experimental_text.is_some() {
            if self.task != ModelTask::Completion
                || self.execution_backend != ExecutionBackend::Cpu
                || self.demiurge.is_some()
                || self.weight_mode != WeightMode::Streaming
                || self.fit_policy != FitPolicy::Exact
                || self.cache_config()?.total_bytes() != 0
                || self.near_miss_prefetch
            {
                bail!("vision and experimental text profiles require CPU completion, exact streaming and no weight caches or prefetch");
            }
        }
        if let Some(profile) = &self.demiurge {
            profile.validate()?;
            if self.task != ModelTask::Completion
                || self.execution_backend != ExecutionBackend::Cpu
                || self.weight_mode != WeightMode::Resident
                || self.fit_policy != FitPolicy::Exact
                || self.near_miss_prefetch
            {
                bail!(
                    "Demiurge requires CPU completion, resident weights, exact fit and no prefetch"
                );
            }
        }
        if self.task == ModelTask::Embedding
            && (self.execution_backend != ExecutionBackend::Cpu
                || self.weight_mode != WeightMode::Resident
                || self.fit_policy != FitPolicy::Exact
                || self.near_miss_prefetch)
        {
            bail!("embedding requires CPU, resident weights and exact fit without prefetch");
        }
        if let Some(profile) = &self.hag_qwen35 {
            profile.validate()?;
            if self.execution_backend != ExecutionBackend::Hag {
                bail!("OpenMythos requires execution_backend: hag and explicit hag settings");
            }
            if self
                .hag
                .as_ref()
                .is_some_and(|hag| hag.context_capacity > 2048)
            {
                bail!("OpenMythos runtime capacity is bounded to 2048 until further qualification");
            }
            if !cfg!(all(target_os = "linux", feature = "hag-openmythos")) {
                bail!("OpenMythos requires the separately qualified Linux hag-openmythos build feature");
            }
        }
        match self.execution_backend {
            ExecutionBackend::Cpu => {
                if self.hag.is_some() {
                    bail!("CPU execution does not accept hag settings");
                }
            }
            ExecutionBackend::Hag => {
                let hag = self
                    .hag
                    .as_ref()
                    .context("HAG execution requires hag settings")?;
                let valid_device = hag
                    .device
                    .to_str()
                    .and_then(|path| path.strip_prefix("/dev/dri/renderD"))
                    .is_some_and(|number| {
                        !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
                    });
                if !valid_device {
                    bail!("HAG device must be an explicit absolute /dev/dri/renderD<number> path");
                }
                if hag.memory_budget_bytes == 0 {
                    bail!("HAG memory_budget_bytes must be positive");
                }
                if !(1..=beholdd_model::qwen3moe::MAX_ON_DEMAND_CAPACITY)
                    .contains(&hag.context_capacity)
                {
                    bail!("HAG context_capacity must be between 1 and 16384");
                }
                if self.fit_policy != FitPolicy::Exact {
                    bail!("HAG execution requires fit_policy: exact");
                }
                if self.weight_mode != WeightMode::Streaming {
                    bail!("HAG execution requires weight_mode: streaming for bounded preparation staging");
                }
                if self.pinned_cache_bytes != 0
                    || self.demand_cache_bytes != 0
                    || self.prefetch_bytes != 0
                    || self.prefetch_queue_depth != 0
                    || self.prefetch_workers != 0
                    || self.near_miss_prefetch
                {
                    bail!("HAG execution requires all weight caches, prefetch settings, and near_miss_prefetch to be disabled outside backend-specific profiles");
                }
                if let Some(profile) = &self.hag_qwen3vl {
                    if hag.context_capacity > 2048 {
                        bail!("Qwen3-VL HAG context_capacity must be between 1 and 2048");
                    }
                    if profile.body_cache_bytes > 64 * 1024 * 1024 {
                        bail!("hag_qwen3vl body_cache_bytes cannot exceed 64 MiB");
                    }
                    if profile.head_cache_bytes > 32 * 1024 * 1024 {
                        bail!("hag_qwen3vl head_cache_bytes cannot exceed 32 MiB");
                    }
                    if !matches!(profile.prefill_tokens, 1 | 2 | 4) {
                        bail!("hag_qwen3vl prefill_tokens must be 1, 2 or 4");
                    }
                    if profile.batch_rows && profile.prefill_tokens == 1 {
                        bail!("hag_qwen3vl batch_rows requires prefill_tokens of 2 or 4");
                    }
                    if !cfg!(all(target_os = "linux", feature = "hag-qwen3vl")) {
                        bail!("Qwen3-VL HAG requires the experimental Linux hag-qwen3vl build feature");
                    }
                }
                if !cfg!(all(target_os = "linux", feature = "hag-native")) {
                    bail!("HAG execution requires Linux and a build with the hag-native feature");
                }
            }
        }
        Ok(())
    }
}

fn default_runtime_headroom_bytes() -> u64 {
    DEFAULT_RUNTIME_HEADROOM_BYTES
}

fn default_config_path() -> Result<PathBuf> {
    if let Some(home) = env::var_os("BEHOLDD_HOME") {
        if home.is_empty() {
            bail!("BEHOLDD_HOME is set but empty");
        }
        return Ok(PathBuf::from(home).join("config.yaml"));
    }
    let home = env::var_os("HOME").context("HOME is unset; set BEHOLDD_HOME explicitly")?;
    if home.is_empty() {
        bail!("HOME is empty; set BEHOLDD_HOME explicitly");
    }
    Ok(PathBuf::from(home).join(".beholdd/config.yaml"))
}

fn deserialize_weight_mode<'de, D>(deserializer: D) -> Result<WeightMode, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    value.parse().map_err(serde::de::Error::custom)
}

fn deserialize_fit_policy<'de, D>(deserializer: D) -> Result<FitPolicy, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    value.parse().map_err(serde::de::Error::custom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_vision_paths_resolve_together_and_require_a_complete_budget() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("beholdd-pair-config-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let path = dir.join("pair.yaml");
        std::fs::write(&path,"memory_budget_bytes: 1610612736\nruntime_headroom_bytes: 536870912\nmodels:\n  - id: pair\n    path: lang.gguf\n    vision_projector_path: vision/proj.gguf\n")?;
        let config = RuntimeConfig::from_path(&path)?;
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(config.models[0].path, dir.join("lang.gguf"));
        assert_eq!(
            config.models[0].vision_projector_path,
            Some(dir.join("vision/proj.gguf"))
        );
        for case in 0..8 {
            let mut bad = config.clone();
            let m = &mut bad.models[0];
            match case {
                0 => m.vision_projector_path = Some(PathBuf::new()),
                1 => m.vision_projector_path = Some(m.path.clone()),
                2 => m.demand_cache_bytes = 1,
                3 => m.weight_mode = WeightMode::Resident,
                4 => m.execution_backend = ExecutionBackend::Hag,
                5 => m.task = ModelTask::Embedding,
                6 => bad.memory_budget_bytes = None,
                _ => m.runtime_headroom_bytes = Some(1),
            }
            assert!(bad.validate().is_err(), "case {case}");
        }
        Ok(())
    }

    #[test]
    fn strict_yaml_applies_safe_defaults() {
        let config =
            RuntimeConfig::from_yaml_str("models:\n  - id: coder\n    path: weights/model.gguf\n")
                .unwrap();
        assert_eq!(
            config.runtime_headroom_bytes,
            DEFAULT_RUNTIME_HEADROOM_BYTES
        );
        assert_eq!(
            config.models[0],
            ModelConfig::new("coder", "weights/model.gguf")
        );
    }

    #[test]
    fn duplicate_and_unknown_fields_are_rejected() {
        assert!(RuntimeConfig::from_yaml_str(
            "models: []\nruntime_headroom_bytes: 1\nruntime_headroom_bytes: 2\n"
        )
        .is_err());
        assert!(RuntimeConfig::from_yaml_str("models: []\nserver: {}\n").is_err());
        assert!(RuntimeConfig::from_yaml_str(
            "models:\n  - id: coder\n    path: a.gguf\n    backend: auto\n"
        )
        .is_err());
    }

    #[test]
    fn standalone_rejects_managed_settings_even_when_features_are_unified() {
        // All four sections are valid worker settings when support is compiled in.
        // Parsing a configuration must never start a process or open a checkpoint.
        for (field, settings) in [
            (
                "byte_models",
                r#"
  - id: bytes
    display_name: Test
    checkpoint: absent.pt
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    python: unused
    worker: unused
    implementation: unused"#,
            ),
            (
                "audio",
                r#"
  models:
    - model: hexgrad/Kokoro-82M
      python: unused
      worker: unused
      model_dir: unused
      output_dir: unused"#,
            ),
            (
                "image",
                "{python: unused, worker: unused, model_dir: unused, output_dir: unused}",
            ),
            (
                "video",
                "{python: unused, worker: unused, model_dir: unused, output_dir: unused}",
            ),
        ] {
            let parsed =
                RuntimeConfig::from_yaml_str(&format!("models: []\n{field}: {settings}\n"));
            #[cfg(feature = "managed-workers")]
            let error = parsed.unwrap().validate_standalone().unwrap_err();
            #[cfg(not(feature = "managed-workers"))]
            let error = parsed.unwrap_err();
            let message = error.root_cause().to_string();
            assert!(message.contains(field), "{message}");
            #[cfg(not(feature = "managed-workers"))]
            assert!(message.contains("unknown field"), "{message}");
        }
    }

    #[test]
    fn empty_worker_sections_are_known_only_to_worker_builds() {
        for section in [
            "byte_models: []",
            "audio: null",
            "image: null",
            "video: null",
        ] {
            let parsed = RuntimeConfig::from_yaml_str(section);
            #[cfg(feature = "managed-workers")]
            parsed.unwrap().validate_standalone().unwrap();
            #[cfg(not(feature = "managed-workers"))]
            assert!(parsed
                .unwrap_err()
                .root_cause()
                .to_string()
                .contains("unknown field"));
        }
    }

    #[test]
    fn duplicate_ids_and_partial_prefetch_are_rejected() {
        assert!(RuntimeConfig::from_yaml_str(
            "models:\n  - { id: coder, path: a.gguf }\n  - { id: coder, path: b.gguf }\n"
        )
        .is_err());
        assert!(RuntimeConfig::from_yaml_str(
            "models:\n  - id: coder\n    path: a.gguf\n    prefetch_bytes: 1\n"
        )
        .is_err());
    }

    #[test]
    fn enums_are_case_sensitive_and_strict() {
        assert!(RuntimeConfig::from_yaml_str(
            "models:\n  - { id: coder, path: a.gguf, weight_mode: Resident }\n"
        )
        .is_err());
        assert!(RuntimeConfig::from_yaml_str(
            "models:\n  - { id: coder, path: a.gguf, fit_policy: approximate }\n"
        )
        .is_err());
    }

    #[test]
    fn mixed_native_example_is_valid_without_hardware_or_weights() {
        let config =
            RuntimeConfig::from_yaml_str(include_str!("../../../config.embedding.example.yaml"))
                .unwrap();
        config.validate_standalone().unwrap();
        assert_eq!(config.models.len(), 2);
        assert_eq!(config.models[0].task, ModelTask::Completion);
        assert_eq!(config.models[1].task, ModelTask::Embedding);
        assert_eq!(config.models[1].weight_mode, WeightMode::Resident);
        assert_eq!(config.models[1].execution_backend, ExecutionBackend::Cpu);
    }

    fn hag_model() -> ModelConfig {
        let mut model = ModelConfig::new("native", "model.gguf");
        model.execution_backend = ExecutionBackend::Hag;
        model.hag = Some(HagConfig {
            context_capacity: 2048,
            device: PathBuf::from("/dev/dri/renderD128"),
            memory_budget_bytes: 768 * 1024 * 1024,
        });
        model
    }

    #[test]
    fn hag_context_capacity_is_explicit_bounded_and_defaults_to_2048() {
        let settings = "{device: /dev/dri/renderD128, memory_budget_bytes: 1}";
        assert_eq!(
            serde_yaml::from_str::<HagConfig>(settings)
                .unwrap()
                .context_capacity,
            2048
        );
        for capacity in [1, 2048, 8192, 16384] {
            let mut model = hag_model();
            model.hag.as_mut().unwrap().context_capacity = capacity;
            if cfg!(all(target_os = "linux", feature = "hag-native")) {
                model.validate_execution_backend().unwrap();
            }
            let yaml = format!("{{device: /dev/dri/renderD128, memory_budget_bytes: 1, context_capacity: {capacity}}}");
            assert_eq!(
                serde_yaml::from_str::<HagConfig>(&yaml)
                    .unwrap()
                    .context_capacity,
                capacity
            );
        }
        for capacity in [0, 16385, usize::MAX] {
            let mut model = hag_model();
            model.hag.as_mut().unwrap().context_capacity = capacity;
            rejected(model, "context_capacity");
        }
        for value in ["-1", "1.5", "null", "'8192'"] {
            let yaml = format!("{{device: /dev/dri/renderD128, memory_budget_bytes: 1, context_capacity: {value}}}");
            assert!(serde_yaml::from_str::<HagConfig>(&yaml).is_err());
        }
    }

    #[test]
    fn larger_hag_example_has_explicit_context_and_finite_budgets() {
        let config: RuntimeConfig =
            serde_yaml::from_str(include_str!("../../../config.hag-16k.example.yaml")).unwrap();
        assert_eq!(config.memory_budget_bytes, Some(6 * 1024 * 1024 * 1024));
        assert_eq!(config.runtime_headroom_bytes, 128 * 1024 * 1024);
        assert_eq!(config.models.len(), 1);
        let model = &config.models[0];
        assert_eq!(model.execution_backend, ExecutionBackend::Hag);
        let hag = model.hag.as_ref().unwrap();
        assert_eq!(hag.context_capacity, 16_384);
        assert_eq!(hag.memory_budget_bytes, 4608 * 1024 * 1024);
        if cfg!(all(target_os = "linux", feature = "hag-native")) {
            config.validate().unwrap();
        } else {
            assert!(format!("{:#}", config.validate().unwrap_err()).contains("hag-native feature"));
        }
    }

    fn rejected(model: ModelConfig, expected: &str) {
        let config = RuntimeConfig {
            models: vec![model],
            ..RuntimeConfig::default()
        };
        let error = format!("{:#}", config.validate().unwrap_err());
        assert!(error.contains(expected), "{error}");
    }

    #[test]
    fn hag_qwen3vl_policy_is_explicit_strict_and_disabled_by_default() {
        assert!(hag_model().hag_qwen3vl.is_none());
        let model: ModelConfig =
            serde_yaml::from_str("id: test\npath: model.gguf\nhag_qwen3vl: {}\n").unwrap();
        assert_eq!(
            model.hag_qwen3vl,
            Some(HagQwen3VlConfig {
                body_cache_bytes: 0,
                head_cache_bytes: 0,
                prefill_tokens: 2,
                batch_rows: false,
                batch_heads: false,
                prefetch_next_tile: false,
            })
        );
        assert_eq!(model.hag_qwen3vl, Some(HagQwen3VlConfig::default()));
        rejected(model, "requires execution_backend: hag");
        for invalid in [
            "allow_cpu_fallback: true",
            "body_cache_bytes: -1",
            "head_cache_bytes: 1.5",
            "prefill_tokens: -1",
            "prefill_tokens: '4'",
            "prefill_tokens: 2\nprefill_tokens: 4",
            "batch_rows: 1",
            "batch_rows: true\nbatch_rows: false",
            "batch_heads: 1",
            "batch_heads: true\nbatch_heads: false",
            "prefetch_next_tile: 1",
            "prefetch_next_tile: false\nprefetch_next_tile: true",
        ] {
            assert!(serde_yaml::from_str::<HagQwen3VlConfig>(invalid).is_err());
        }
    }

    #[test]
    fn hag_qwen3vl_prefill_width_and_tile_read_ahead_are_independent() {
        for width in [1, 2, 4] {
            for read_ahead in [false, true] {
                let mut model = hag_model();
                let yaml = format!(
                    "prefill_tokens: {width}\nbatch_rows: {}\nbatch_heads: true\nprefetch_next_tile: {read_ahead}",
                    width > 1
                );
                let profile: HagQwen3VlConfig = serde_yaml::from_str(&yaml).unwrap();
                assert_eq!(profile.prefill_tokens, width);
                assert!(profile.batch_heads);
                assert_eq!(profile.prefetch_next_tile, read_ahead);
                model.hag_qwen3vl = Some(profile);
                if cfg!(all(target_os = "linux", feature = "hag-qwen3vl")) {
                    model.validate_execution_backend().unwrap();
                } else {
                    rejected(model.clone(), "hag-qwen3vl build feature");
                }
                model.prefetch_bytes = 1024;
                model.prefetch_queue_depth = 1;
                model.prefetch_workers = 1;
                rejected(model, "requires all weight caches, prefetch settings");
            }
        }
        for width in [0, 3, 5, usize::MAX] {
            let mut model = hag_model();
            model.hag_qwen3vl = Some(HagQwen3VlConfig {
                prefill_tokens: width,
                ..Default::default()
            });
            rejected(model, "prefill_tokens must be 1, 2 or 4");
        }
        let mut model = hag_model();
        model.hag_qwen3vl = Some(HagQwen3VlConfig {
            prefill_tokens: 1,
            batch_rows: true,
            ..Default::default()
        });
        rejected(model, "batch_rows requires prefill_tokens");
    }

    #[test]
    fn hag_qwen3vl_is_feature_gated_and_requires_a_positive_process_budget() {
        let mut model = hag_model();
        model.hag_qwen3vl = Some(
            serde_yaml::from_str(
                "body_cache_bytes: 67108864\nhead_cache_bytes: 33554432\nbatch_rows: true",
            )
            .unwrap(),
        );
        if !cfg!(all(target_os = "linux", feature = "hag-qwen3vl")) {
            rejected(model, "hag-qwen3vl build feature");
            return;
        }
        rejected(model.clone(), "positive complete process memory budget");
        let mut config = RuntimeConfig {
            models: vec![model],
            memory_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            ..RuntimeConfig::default()
        };
        config.validate().unwrap();
        config.models[0].memory_budget_bytes = Some(0);
        assert!(config.validate().is_err());
        config.models[0].memory_budget_bytes = config.memory_budget_bytes.take();
        config.validate().unwrap();
    }

    #[test]
    fn hag_qwen3vl_rejects_excessive_limits_and_conflicting_profiles() {
        let mut profile = hag_model();
        profile.hag_qwen3vl = Some(HagQwen3VlConfig::default());
        let reject = |edit: fn(&mut ModelConfig), expected: &str| {
            let mut model = profile.clone();
            edit(&mut model);
            rejected(model, expected);
        };
        reject(
            |m| m.hag_qwen3vl.as_mut().unwrap().body_cache_bytes = 64 * 1024 * 1024 + 1,
            "body_cache_bytes",
        );
        reject(
            |m| m.hag_qwen3vl.as_mut().unwrap().head_cache_bytes = 32 * 1024 * 1024 + 1,
            "head_cache_bytes",
        );
        reject(
            |m| m.hag.as_mut().unwrap().context_capacity = 2049,
            "context_capacity",
        );
        reject(
            |m| m.vision_projector_path = Some("projector.gguf".into()),
            "require CPU completion",
        );
        reject(
            |m| m.experimental_text = Some(ExperimentalText::Phi4),
            "require CPU completion",
        );
        reject(
            |m| m.hag_qwen35 = Some(HagQwen35Config::default()),
            "cannot be combined with hag_qwen35",
        );
        reject(
            |m| {
                m.demiurge = Some(DemiurgeConfig {
                    display_name: "test".into(),
                    sha256: "0".repeat(64),
                    metrics_path: None,
                    max_output_bytes: 1,
                })
            },
            "Demiurge requires CPU",
        );
        reject(|m| m.task = ModelTask::Embedding, "embedding requires CPU");
        reject(
            |m| m.weight_mode = WeightMode::Resident,
            "weight_mode: streaming",
        );
        reject(|m| m.fit_policy = FitPolicy::Degrade, "fit_policy: exact");
        reject(|m| m.pinned_cache_bytes = 1, "requires all weight caches");
    }

    #[test]
    fn hag_is_an_explicit_feature_gated_choice_and_cpu_defaults_are_unchanged() {
        let cpu = RuntimeConfig::from_yaml_str(
            "models:\n  - { id: cpu, path: model.gguf, execution_backend: cpu }\n",
        )
        .unwrap();
        assert_eq!(cpu.models[0], ModelConfig::new("cpu", "model.gguf"));
        let yaml = "models:\n  - id: native\n    path: model.gguf\n    execution_backend: hag\n    hag:\n      device: /dev/dri/renderD128\n      memory_budget_bytes: 805306368\n";
        let parsed: RuntimeConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(parsed.models, vec![hag_model()]);
        if cfg!(all(target_os = "linux", feature = "hag-native")) {
            parsed.validate().unwrap();
            assert_eq!(RuntimeConfig::from_yaml_str(yaml).unwrap(), parsed);
        } else {
            rejected(hag_model(), "hag-native feature");
            assert!(RuntimeConfig::from_yaml_str(yaml).is_err());
        }
    }

    #[test]
    fn hag_schema_rejects_unknown_fields_and_implicit_values() {
        for backend in ["Hag", "auto", "vulkan", "CPU"] {
            let yaml = format!(
                "models:\n  - {{ id: native, path: model.gguf, execution_backend: {backend} }}\n"
            );
            assert!(serde_yaml::from_str::<RuntimeConfig>(&yaml).is_err());
        }
        for settings in [
            "{}",
            "{ device: /dev/dri/renderD128 }",
            "{ memory_budget_bytes: 1 }",
            "{ device: /dev/dri/renderD128, memory_budget_bytes: -1 }",
            "{ device: /dev/dri/renderD128, memory_budget_bytes: 1, capacity: 8 }",
            "{ device: /dev/dri/renderD128, memory_budget_bytes: 1, memory_budget_bytes: 2 }",
        ] {
            let yaml = format!(
                "models:\n  - id: native\n    path: model.gguf\n    execution_backend: hag\n    hag: {settings}\n"
            );
            assert!(
                serde_yaml::from_str::<RuntimeConfig>(&yaml).is_err(),
                "{yaml}"
            );
        }
        let mut missing = hag_model();
        missing.hag = None;
        rejected(missing, "requires hag settings");
        let mut cpu = hag_model();
        cpu.execution_backend = ExecutionBackend::Cpu;
        rejected(cpu, "CPU execution does not accept hag settings");
    }

    #[test]
    fn hag_requires_explicit_render_node_and_positive_allocation_budget() {
        for path in [
            "",
            "renderD128",
            "dev/dri/renderD128",
            "/dev/dri/card0",
            "/dev/dri/renderD",
            "/dev/dri/renderD-1",
            "/dev/dri/renderD128/child",
            "/dev/dri/renderD128/",
            "/dev/dri/../dri/renderD128",
            "/other/renderD128",
        ] {
            let mut model = hag_model();
            model.hag.as_mut().unwrap().device = path.into();
            rejected(model, "explicit absolute /dev/dri/renderD<number> path");
        }
        let mut zero = hag_model();
        zero.hag.as_mut().unwrap().memory_budget_bytes = 0;
        rejected(zero, "memory_budget_bytes must be positive");
    }

    #[test]
    fn hag_refuses_resident_cpu_weights_degradation_and_all_prefetch_settings() {
        for fit_policy in [FitPolicy::Degrade, FitPolicy::Refuse] {
            let mut model = hag_model();
            model.fit_policy = fit_policy;
            rejected(model, "fit_policy: exact");
        }
        let mut resident = hag_model();
        resident.weight_mode = WeightMode::Resident;
        rejected(resident, "weight_mode: streaming");
        for setting in 0..6 {
            let mut model = hag_model();
            match setting {
                0 => model.pinned_cache_bytes = 1,
                1 => model.demand_cache_bytes = 1,
                2 => model.prefetch_bytes = 1,
                3 => model.prefetch_queue_depth = 1,
                4 => model.prefetch_workers = 1,
                5 => model.near_miss_prefetch = true,
                _ => unreachable!(),
            }
            rejected(model, "requires all weight caches, prefetch settings");
        }
    }
}
