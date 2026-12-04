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
    #[serde(default)]
    pub video: Option<crate::video::VideoConfig>,
    /// Optional image generation runtime with independent model and output ownership.
    #[serde(default)]
    pub image: Option<crate::image::ImageConfig>,
    /// Optional owned audio generation architectures.
    #[serde(default)]
    pub audio: Option<crate::audio::AudioConfig>,
    /// Optional hash-pinned PyTorch byte checkpoints.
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
            video: None,
            image: None,
            audio: None,
            models: Vec::new(),
            byte_models: Vec::new(),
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
        }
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
        config.validate()?;
        Ok(config)
    }

    /// Load `$BEHOLDD_HOME/config.yaml`, or `$HOME/.beholdd/config.yaml` when unset.
    pub fn from_default_path() -> Result<Self> {
        Self::from_path(&default_config_path()?)
    }

    /// Validate values supplied programmatically as strictly as parsed YAML.
    pub fn validate(&self) -> Result<()> {
        if let Some(video) = &self.video {
            video.validate()?;
        }
        if let Some(image) = &self.image {
            image.validate()?;
        }
        if let Some(audio) = &self.audio {
            audio.validate()?;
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
        for model in &self.byte_models {
            model.validate()?;
            if !ids.insert(model.id.as_str()) {
                bail!("duplicate model id {:?}", model.id);
            }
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
    /// First GGUF shard, or the only GGUF file.
    pub path: PathBuf,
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
}
