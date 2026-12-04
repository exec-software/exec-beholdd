//! Owned music, sound-effect and speech queues. All outputs are bounded PCM WAV files.
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::video::{VideoConfig, VideoEngine, VideoError, VideoJobs};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

/// Official ACE-Step music checkpoint.
pub const MUSIC_MODEL: &str = "ACE-Step/acestep-v15-xl-turbo-diffusers";
/// Official non-speech sound effect checkpoint.
pub const EFFECTS_MODEL: &str = "OpenMOSS-Team/MOSS-SoundEffect-v2.0";
/// Official local narration checkpoint.
pub const SPEECH_MODEL: &str = "hexgrad/Kokoro-82M";
/// Maximum generated WAV size.
pub const MAX_AUDIO_BYTES: u64 = 64 * 1024 * 1024;
/// Voices included by the pinned speech installer.
pub const VOICES: &[&str] = &["af_heart", "am_michael", "bf_emma", "bm_george"];

/// One locally installed audio model; executable paths remain server-owned.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioModelConfig {
    /// Canonical model identifier.
    pub model: String,
    /// Python in the managed runtime.
    pub python: PathBuf,
    /// Shipped audio_worker.py entry point.
    pub worker: PathBuf,
    /// Verified local checkpoint directory.
    pub model_dir: PathBuf,
    /// Separate private output and state directory for this model.
    pub output_dir: PathBuf,
}
/// The server may install one or more audio architectures.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    /// Explicitly installed models, without duplicates.
    pub models: Vec<AudioModelConfig>,
}
impl AudioConfig {
    /// Validate installed model names and paths, without allocating weights.
    pub fn validate(&self) -> Result<()> {
        if self.models.is_empty() || self.models.len() > 3 {
            bail!("audio.models must contain 1–3 models");
        }
        let mut seen = std::collections::HashSet::new();
        for model in &self.models {
            if kind_for(&model.model).is_none() || !seen.insert(&model.model) {
                bail!("unknown or duplicate audio model");
            }
            model.media().validate_media()?;
        }
        Ok(())
    }
    pub(crate) fn resolve_paths(&mut self, base: &Path) {
        for model in &mut self.models {
            for path in [
                &mut model.python,
                &mut model.worker,
                &mut model.model_dir,
                &mut model.output_dir,
            ] {
                if path.is_relative() {
                    *path = base.join(&*path);
                }
            }
        }
    }
}
impl AudioModelConfig {
    fn media(&self) -> VideoConfig {
        VideoConfig {
            model: self.model.clone(),
            python: self.python.clone(),
            worker: self.worker.clone(),
            model_dir: self.model_dir.clone(),
            output_dir: self.output_dir.clone(),
            steps: if self.model == EFFECTS_MODEL { 100 } else { 8 },
            guidance: 0.0,
        }
    }
}
/// Audio model registry; each model owns its bounded durable queue and child.
pub struct AudioJobs {
    queues: Vec<(String, Arc<VideoJobs>)>,
}
impl AudioJobs {
    /// Lazily start managed execution on the first request.
    pub fn new(config: AudioConfig) -> Result<Arc<Self>> {
        config.validate()?;
        let queues = config
            .models
            .into_iter()
            .map(|model| Ok((model.model.clone(), VideoJobs::new_media(model.media())?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Arc::new(Self { queues }))
    }
    /// Hardware-free queue injection for lifecycle tests.
    pub fn with_engine(
        config: AudioModelConfig,
        engine: Box<dyn VideoEngine>,
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            queues: vec![(
                config.model.clone(),
                VideoJobs::with_media_engine(config.media(), engine)?,
            )],
        }))
    }
    /// Validate and enqueue a model-specific generation.
    pub fn submit(&self, request: Value) -> std::result::Result<Value, VideoError> {
        let model = request["model"]
            .as_str()
            .ok_or_else(|| VideoError::Invalid("model is required".into()))?;
        let queue = self
            .queues
            .iter()
            .find(|(id, _)| id == model)
            .ok_or_else(|| VideoError::Invalid("unknown audio model".into()))?;
        queue.1.submit(request)
    }
    fn queue(&self, id: &str) -> std::result::Result<&Arc<VideoJobs>, VideoError> {
        self.queues
            .iter()
            .find(|(_, queue)| queue.get(id).is_ok())
            .map(|(_, queue)| queue)
            .ok_or(VideoError::NotFound)
    }
    /// Read a job without exposing server paths.
    pub fn get(&self, id: &str) -> std::result::Result<Value, VideoError> {
        self.queue(id)?.get(id)
    }
    /// Cancel only the specified job.
    pub fn cancel(&self, id: &str) -> std::result::Result<Value, VideoError> {
        self.queue(id)?.cancel(id)
    }
    /// Resolve a completed confined WAV.
    pub fn content(&self, id: &str) -> std::result::Result<PathBuf, VideoError> {
        self.queue(id)?.content(id)
    }
    /// Release only these queues and their workers.
    pub fn shutdown(&self) {
        for (_, queue) in &self.queues {
            queue.shutdown();
        }
    }
    /// Model discovery never adds audio models to the text catalog.
    pub fn models(&self) -> Value {
        let data=self.queues.iter().map(|(id,_)| {
            let kind=kind_for(id).expect("validated model");
            json!({"id":id,"object":"model","owned_by":"beholdd","architecture":match kind {"music"=>"ace-step-v15-xl-turbo","effects"=>"moss-soundeffect-v2",_=>"kokoro-82m"},
                "execution_backend":if kind=="speech" {"pytorch-cpu"} else {"pytorch-rocm"},
                "capabilities":["audio_generation",kind],"kinds":[kind],
                "defaults":match kind {"music"=>json!({"seconds":30,"steps":8}),"effects"=>json!({"seconds":10,"steps":100}),_=>json!({"voice":"af_heart"})},
                "limits":match kind {"music"=>json!({"min_seconds":10,"max_seconds":120,"min_steps":1,"max_steps":20,"max_prompt_chars":4000,"max_lyrics_chars":4096}),"effects"=>json!({"min_seconds":1,"max_seconds":30,"min_steps":1,"max_steps":100,"max_prompt_chars":4000}),_=>json!({"max_prompt_chars":4000,"max_output_seconds":300})},
                "voices":if kind=="speech" {VOICES} else {&[]},
                "supported_fields":match kind {"music"=>vec!["seconds","steps","seed","bpm","lyrics"],"effects"=>vec!["seconds","steps","seed"],_=>vec!["voice"]}})
        }).collect::<Vec<_>>();
        json!({"object":"list","data":data})
    }
    /// Report the actual managed backend.
    pub fn descriptor(&self) -> Value {
        json!({"enabled":true,"execution_backend":"managed-pytorch","operations":["audio_generation","audio_status","audio_cancel","audio_content"],"models":self.models()["data"],"memory_budget":"independent Python allocators; native text memory_budget_bytes does not constrain audio"})
    }
}

pub(crate) fn kind_for(model: &str) -> Option<&'static str> {
    match model {
        MUSIC_MODEL => Some("music"),
        EFFECTS_MODEL => Some("effects"),
        SPEECH_MODEL => Some("speech"),
        _ => None,
    }
}
pub(crate) fn validate_media_config(config: &VideoConfig) -> Result<()> {
    if kind_for(&config.model).is_none() {
        bail!("unknown audio model");
    }
    if [
        &config.python,
        &config.worker,
        &config.model_dir,
        &config.output_dir,
    ]
    .iter()
    .any(|p| p.as_os_str().is_empty())
    {
        bail!("audio runtime paths must not be empty");
    }
    Ok(())
}
pub(crate) fn normalize_request(value: Value, config: &VideoConfig) -> Result<Value> {
    let fields = value
        .as_object()
        .context("audio request must be an object")?;
    let kind = kind_for(&config.model).context("unknown audio model")?;
    let optional = match kind {
        "music" => vec!["seconds", "steps", "seed", "bpm", "lyrics"],
        "effects" => vec!["seconds", "steps", "seed"],
        _ => vec!["voice"],
    };
    if fields.keys().any(|key| {
        !(["model", "kind", "prompt"].contains(&key.as_str()) || optional.contains(&key.as_str()))
    }) {
        bail!("unsupported field for this audio model");
    }
    if fields.get("model").and_then(Value::as_str) != Some(&config.model)
        || fields.get("kind").and_then(Value::as_str) != Some(kind)
    {
        bail!("audio model and kind do not match");
    }
    let prompt = fields
        .get("prompt")
        .and_then(Value::as_str)
        .context("prompt must be text")?
        .trim();
    if prompt.is_empty() || prompt.chars().count() > 4000 {
        bail!("prompt must contain 1–4000 characters");
    }
    let mut output = json!({"model":config.model,"kind":kind,"prompt":prompt});
    let integer = |key: &str, default: u64, low: u64, high: u64| -> Result<u64> {
        let value = fields
            .get(key)
            .map(|v| {
                v.as_u64()
                    .with_context(|| format!("{key} must be an integer"))
            })
            .transpose()?
            .unwrap_or(default);
        if !(low..=high).contains(&value) {
            bail!("{key} must be between {low} and {high}");
        }
        Ok(value)
    };
    if kind == "speech" {
        let voice = fields
            .get("voice")
            .map(|v| v.as_str().context("voice must be text"))
            .transpose()?
            .unwrap_or("af_heart");
        if !VOICES.contains(&voice) {
            bail!("unknown voice");
        }
        output["voice"] = json!(voice);
    } else {
        let seconds = fields
            .get("seconds")
            .map(|v| v.as_f64().context("seconds must be a number"))
            .transpose()?
            .unwrap_or(if kind == "music" { 30.0 } else { 10.0 });
        if !seconds.is_finite()
            || !(if kind == "music" {
                10.0..=120.0
            } else {
                1.0..=30.0
            })
            .contains(&seconds)
        {
            bail!("audio duration exceeds model limits");
        }
        output["seconds"] = json!(seconds);
        output["steps"] = json!(integer(
            "steps",
            config.steps as u64,
            1,
            if kind == "music" { 20 } else { 100 }
        )?);
        if fields.contains_key("seed") {
            output["seed"] = json!(integer("seed", 0, 0, u32::MAX as u64)?);
        }
        if kind == "music" {
            if fields.contains_key("bpm") {
                let bpm = fields["bpm"].as_f64().context("bpm must be a number")?;
                if !bpm.is_finite() || !(30.0..=300.0).contains(&bpm) {
                    bail!("bpm must be between 30 and 300");
                }
                output["bpm"] = json!(bpm);
            }
            if let Some(lyrics) = fields.get("lyrics") {
                let text = lyrics.as_str().context("lyrics must be text")?;
                if text.chars().count() > 4096 {
                    bail!("lyrics exceed 4096 characters");
                }
                output["lyrics"] = json!(text);
            }
        }
    }
    Ok(output)
}
pub(crate) fn validate_output(output: &Value) -> Result<()> {
    let rate = output["sample_rate"]
        .as_u64()
        .context("invalid sample rate")?;
    let channels = output["channels"]
        .as_u64()
        .context("invalid channel count")?;
    let seconds = output["seconds"].as_f64().context("invalid duration")?;
    if ![24000, 44100, 48000].contains(&rate)
        || !(1..=2).contains(&channels)
        || !seconds.is_finite()
        || !(0.01..=300.0).contains(&seconds)
        || output["format"] != "wav"
        || !output["seed"]
            .as_u64()
            .is_some_and(|s| s <= u32::MAX as u64)
    {
        bail!("invalid audio output metadata");
    }
    Ok(())
}
pub(crate) fn validate_request_output(request: &Value, output: &Value) -> Result<()> {
    validate_output(output)?;
    let kind = request["kind"]
        .as_str()
        .context("missing audio request kind")?;
    let (rate, channels) = match kind {
        "music" => (48000, 2),
        "effects" => (48000, 1),
        "speech" => (24000, 1),
        _ => bail!("unknown audio kind"),
    };
    if output["sample_rate"] != rate || output["channels"] != channels {
        bail!("audio backend changed the model sample format");
    }
    if let Some(seconds) = request["seconds"].as_f64() {
        if (output["seconds"].as_f64().context("output duration")? - seconds).abs()
            > 1.01 / rate as f64
        {
            bail!("audio backend changed the requested duration");
        }
    }
    if request.get("seed").is_some() && request["seed"] != output["seed"] {
        bail!("audio backend changed the requested seed");
    }
    Ok(())
}

pub(crate) fn media_path(root: &Path, id: &str) -> Result<PathBuf> {
    if id.len() != 38
        || !id.starts_with("audio_")
        || !id[6..].bytes().all(|b| b.is_ascii_hexdigit())
    {
        bail!("invalid audio job id");
    }
    let folder = root.join(id);
    let path = folder.join("audio.wav");
    if fs::symlink_metadata(&folder)?.file_type().is_symlink()
        || fs::symlink_metadata(&path)?.file_type().is_symlink()
        || fs::canonicalize(&path)? != path
    {
        bail!("audio output escapes its directory");
    }
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() || !(46..=MAX_AUDIO_BYTES).contains(&metadata.len()) {
        bail!("invalid audio output size");
    }
    Ok(path)
}
pub(crate) fn validate_wav_metadata(path: &Path, output: &Value) -> Result<()> {
    // The managed exporter writes canonical little-endian PCM16 RIFF, without extra chunks.
    let mut header = [0u8; 44];
    File::open(path)?.read_exact(&mut header)?;
    let u16at = |i| u16::from_le_bytes([header[i], header[i + 1]]) as u64;
    let u32at = |i| u32::from_le_bytes(header[i..i + 4].try_into().expect("header range")) as u64;
    if &header[..4] != b"RIFF"
        || &header[8..12] != b"WAVE"
        || &header[12..16] != b"fmt "
        || &header[36..40] != b"data"
        || u32at(16) != 16
        || u16at(20) != 1
        || u16at(34) != 16
    {
        bail!("audio must be canonical PCM16 WAV");
    }
    let rate = u32at(24);
    let channels = u16at(22);
    let bytes = u32at(40);
    if rate == 0
        || channels == 0
        || rate != output["sample_rate"]
        || channels != output["channels"]
        || bytes + 44 != fs::metadata(path)?.len()
        || u32at(4) + 8 != bytes + 44
        || u16at(32) != channels * 2
        || u32at(28) != rate * channels * 2
        || bytes % (channels * 2) != 0
        || (output["seconds"].as_f64().context("duration")?
            - bytes as f64 / (rate * channels * 2) as f64)
            .abs()
            > 1.0 / rate as f64
    {
        bail!("WAV content does not match output metadata");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
