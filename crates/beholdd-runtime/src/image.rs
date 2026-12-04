//! Z-Image generation using the same owned, durable media lifecycle as video.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::video::{VideoConfig, VideoEngine, VideoError, VideoJobs};

/// Shared owned media engine contract, exposed under image-specific public names.
pub use crate::video::{
    VideoEngine as ImageEngine, VideoError as ImageError, VideoOutput as ImageOutput,
};

/// Pinned architecture served by the first image runtime.
pub const IMAGE_MODEL: &str = "Tongyi-MAI/Z-Image-Turbo";
/// Upper bound for a generated PNG.
pub const MAX_IMAGE_BYTES: u64 = 32 * 1024 * 1024;

/// Server-owned image runtime paths. Clients can never choose executable or filesystem paths.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageConfig {
    /// Canonical supported image model identifier.
    #[serde(default = "default_model")]
    pub model: String,
    /// Interpreter inside the Beholdd media environment.
    pub python: PathBuf,
    /// Shipped image_worker.py entry point.
    pub worker: PathBuf,
    /// Verified local Diffusers checkpoint.
    pub model_dir: PathBuf,
    /// Private state and output directory, separate from video.
    pub output_dir: PathBuf,
    /// Nine scheduler steps yield the upstream default eight model evaluations.
    #[serde(default = "default_steps")]
    pub steps: u32,
}
fn default_model() -> String {
    IMAGE_MODEL.into()
}
fn default_steps() -> u32 {
    9
}
impl ImageConfig {
    /// Validate without importing Python or allocating model memory.
    pub fn validate(&self) -> Result<()> {
        if self.model != IMAGE_MODEL {
            bail!("image.model must be {IMAGE_MODEL}");
        }
        if !(2..=20).contains(&self.steps) {
            bail!("image.steps must be 2–20");
        }
        if [
            &self.python,
            &self.worker,
            &self.model_dir,
            &self.output_dir,
        ]
        .iter()
        .any(|p| p.as_os_str().is_empty())
        {
            bail!("image runtime paths must not be empty");
        }
        Ok(())
    }
    pub(crate) fn resolve_paths(&mut self, base: &Path) {
        for path in [
            &mut self.python,
            &mut self.worker,
            &mut self.model_dir,
            &mut self.output_dir,
        ] {
            if path.is_relative() {
                *path = base.join(&*path);
            }
        }
    }
    fn into_media(self) -> VideoConfig {
        VideoConfig {
            model: self.model,
            python: self.python,
            worker: self.worker,
            model_dir: self.model_dir,
            output_dir: self.output_dir,
            steps: self.steps,
            guidance: 0.0,
        }
    }
}

/// Image queue with a distinct configuration and model catalog, sharing tested process ownership.
pub struct ImageJobs {
    inner: Arc<VideoJobs>,
    steps: u32,
}
impl ImageJobs {
    /// Configure an image queue; loading weights remains lazy until its first job.
    pub fn new(config: ImageConfig) -> Result<Arc<Self>> {
        config.validate()?;
        let steps = config.steps;
        Ok(Arc::new(Self {
            steps,
            inner: VideoJobs::new_media(config.into_media())?,
        }))
    }
    /// Inject an engine for hardware-free lifecycle tests.
    pub fn with_engine(config: ImageConfig, engine: Box<dyn VideoEngine>) -> Result<Arc<Self>> {
        config.validate()?;
        let steps = config.steps;
        Ok(Arc::new(Self {
            steps,
            inner: VideoJobs::with_media_engine(config.into_media(), engine)?,
        }))
    }
    /// Submit a validated generation request.
    pub fn submit(&self, request: Value) -> std::result::Result<Value, VideoError> {
        self.inner.submit(request)
    }
    /// Read a public job record without server paths.
    pub fn get(&self, id: &str) -> std::result::Result<Value, VideoError> {
        self.inner.get(id)
    }
    /// Cancel only this job.
    pub fn cancel(&self, id: &str) -> std::result::Result<Value, VideoError> {
        self.inner.cancel(id)
    }
    /// Resolve only a completed, confined PNG.
    pub fn content(&self, id: &str) -> std::result::Result<PathBuf, VideoError> {
        self.inner.content(id)
    }
    /// Cancel outstanding work and release only this queue's child process.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
    /// Image models never enter the chat model catalog.
    pub fn models(&self) -> Value {
        json!({"object":"list","data":[{"id":IMAGE_MODEL,"object":"model","owned_by":"beholdd",
            "architecture":"z-image-turbo","execution_backend":"diffusers-rocm","capabilities":["image_generation"],
            "defaults":{"width":1024,"height":1024,"steps":self.steps,"guidance":0},
            "limits":{"min_edge":256,"max_edge":1536,"dimension_multiple":16,"max_pixels":2359296,"min_steps":2,"max_steps":20}}]})
    }
    /// Report the real execution backend without claiming native HAG kernels.
    pub fn descriptor(&self) -> Value {
        json!({"enabled":true,"execution_backend":"diffusers-rocm","architectures":["z-image-turbo"],
            "model_formats":["diffusers-safetensors"],"operations":["image_generation","image_status","image_cancel","image_content"],
            "memory_budget":"independent Python/ROCm allocator; native text memory_budget_bytes does not constrain this backend"})
    }
}

pub(crate) fn validate_media_config(config: &VideoConfig) -> Result<()> {
    ImageConfig {
        model: config.model.clone(),
        python: config.python.clone(),
        worker: config.worker.clone(),
        model_dir: config.model_dir.clone(),
        output_dir: config.output_dir.clone(),
        steps: config.steps,
    }
    .validate()?;
    if config.guidance != 0.0 {
        bail!("Z-Image Turbo requires zero guidance");
    }
    Ok(())
}

pub(crate) fn normalize_request(value: Value, config: &VideoConfig) -> Result<Value> {
    let fields = value
        .as_object()
        .context("image request must be an object")?;
    if fields
        .keys()
        .any(|key| !["model", "prompt", "width", "height", "steps", "seed"].contains(&key.as_str()))
    {
        bail!("unsupported image request field; Z-Image Turbo generates from text and does not accept editing masks");
    }
    if fields
        .get("model")
        .is_some_and(|model| model.as_str() != Some(IMAGE_MODEL))
    {
        bail!("unknown image model");
    }
    let prompt = fields
        .get("prompt")
        .and_then(Value::as_str)
        .context("prompt must be text")?;
    if prompt.trim().is_empty() || prompt.chars().count() > 4000 {
        bail!("prompt must contain 1–4000 characters");
    }
    let integer = |key: &str, fallback: u64, low: u64, high: u64| -> Result<u64> {
        let number = match fields.get(key) {
            Some(value) => value
                .as_u64()
                .with_context(|| format!("{key} must be an integer"))?,
            None => fallback,
        };
        if !(low..=high).contains(&number) {
            bail!("{key} must be between {low} and {high}");
        }
        Ok(number)
    };
    let width = integer("width", 1024, 256, 1536)?;
    let height = integer("height", 1024, 256, 1536)?;
    if width % 16 != 0 || height % 16 != 0 {
        bail!("image dimensions must be multiples of 16");
    }
    let steps = integer("steps", config.steps as u64, 2, 20)?;
    let mut request = json!({"prompt":prompt.trim(),"width":width,"height":height,"steps":steps});
    if fields.contains_key("seed") {
        request["seed"] = json!(integer("seed", 0, 0, u32::MAX as u64)?);
    }
    Ok(request)
}

pub(crate) fn validate_output(output: &Value) -> Result<()> {
    for key in ["width", "height"] {
        let edge = output[key]
            .as_u64()
            .context("image output dimensions must be integers")?;
        if !(256..=1536).contains(&edge) || edge % 16 != 0 {
            bail!("image output dimensions exceed limits");
        }
    }
    if output["format"] != "png"
        || !output["seed"]
            .as_u64()
            .is_some_and(|seed| seed <= u32::MAX as u64)
    {
        bail!("invalid image output metadata");
    }
    Ok(())
}

pub(crate) fn media_path(root: &Path, id: &str) -> Result<PathBuf> {
    if id.len() != 38
        || !id.starts_with("image_")
        || !id[6..].bytes().all(|b| b.is_ascii_hexdigit())
    {
        bail!("invalid image job id");
    }
    let folder = root.join(id);
    let path = folder.join("image.png");
    if fs::symlink_metadata(&folder)?.file_type().is_symlink()
        || fs::symlink_metadata(&path)?.file_type().is_symlink()
        || fs::canonicalize(&path)? != path
    {
        bail!("image output escapes its directory");
    }
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() || metadata.len() < 33 || metadata.len() > MAX_IMAGE_BYTES {
        bail!("invalid image output size");
    }
    let mut header = [0; 24];
    File::open(&path)?.read_exact(&mut header)?;
    if &header[..8] != b"\x89PNG\r\n\x1a\n" || &header[12..16] != b"IHDR" {
        bail!("generated image is not a PNG");
    }
    let width = u32::from_be_bytes(header[16..20].try_into()?);
    let height = u32::from_be_bytes(header[20..24].try_into()?);
    if !(256..=1536).contains(&width)
        || !(256..=1536).contains(&height)
        || width % 16 != 0
        || height % 16 != 0
    {
        bail!("generated PNG dimensions exceed limits");
    }
    Ok(path)
}

pub(crate) fn validate_png_metadata(path: &Path, output: &Value) -> Result<()> {
    let mut header = [0; 24];
    File::open(path)?.read_exact(&mut header)?;
    if output["width"] != u32::from_be_bytes(header[16..20].try_into()?)
        || output["height"] != u32::from_be_bytes(header[20..24].try_into()?)
    {
        bail!("PNG dimensions do not match generated image metadata");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
