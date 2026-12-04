//! Beholdd-owned asynchronous video jobs and its initial Diffusers/ROCm execution backend.
//!
//! This is a separate media operation, not text completion or a native-HAG capability claim.
//! The backend seam permits replacing Diffusers without changing HTTP, job persistence or clients.
//! ImageJobs reuses the lifecycle internally with image-specific validation and output rules.

mod process;

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Exact checkpoint supported by the initial video backend.
pub const WAN_MODEL: &str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
/// Maximum video file delivered by the backend.
pub const MAX_VIDEO_BYTES: u64 = 512 * 1024 * 1024;
const MAX_STATE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_ACTIVE: usize = 8;
const HISTORY: usize = 100;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Server-side installation and defaults; paths never arrive in generation requests.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoConfig {
    /// Canonical Wan model identifier.
    #[serde(default = "default_model")]
    pub model: String,
    /// Interpreter inside the installed, independent media environment.
    pub python: PathBuf,
    /// Shipped Beholdd media worker entry point.
    pub worker: PathBuf,
    /// Existing local Diffusers checkpoint directory.
    pub model_dir: PathBuf,
    /// Private job state and generated media directory.
    pub output_dir: PathBuf,
    /// Default diffusion step count.
    #[serde(default = "default_steps")]
    pub steps: u32,
    /// Default classifier-free guidance strength.
    #[serde(default = "default_guidance")]
    pub guidance: f64,
}
fn default_model() -> String {
    WAN_MODEL.into()
}
fn default_steps() -> u32 {
    50
}
fn default_guidance() -> f64 {
    5.0
}
impl VideoConfig {
    /// Validate configuration without importing a runtime or opening weights.
    pub fn validate(&self) -> Result<()> {
        if self.model != WAN_MODEL {
            bail!("video.model must be {WAN_MODEL}");
        }
        if [
            self.python.as_path(),
            self.worker.as_path(),
            self.model_dir.as_path(),
            self.output_dir.as_path(),
        ]
        .iter()
        .any(|p| p.as_os_str().is_empty())
        {
            bail!("video runtime paths must not be empty");
        }
        if !(1..=50).contains(&self.steps)
            || !self.guidance.is_finite()
            || !(0.0..=10.0).contains(&self.guidance)
        {
            bail!("video steps must be 1–50 and guidance must be 0–10");
        }
        Ok(())
    }
    pub(crate) fn is_image(&self) -> bool {
        self.model == crate::image::IMAGE_MODEL
    }
    pub(crate) fn is_audio(&self) -> bool {
        crate::audio::kind_for(&self.model).is_some()
    }
    pub(crate) fn validate_media(&self) -> Result<()> {
        if self.is_image() {
            crate::image::validate_media_config(self)
        } else if self.is_audio() {
            crate::audio::validate_media_config(self)
        } else {
            self.validate()
        }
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
}

/// Failures exposed as distinct HTTP classes by the serving layer.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    /// Invalid request or unsupported model/settings.
    #[error("{0}")]
    Invalid(String),
    /// No such generated job, or its output is unavailable.
    #[error("media job or completed output not found")]
    NotFound,
    /// The bounded queue has no remaining capacity.
    #[error("the media queue is full")]
    Busy,
    /// A storage or lifecycle operation failed.
    #[error("{0}")]
    Failed(String),
}
impl From<anyhow::Error> for VideoError {
    fn from(error: anyhow::Error) -> Self {
        Self::Failed(format!("{error:#}"))
    }
}

/// A backend result. The job manager verifies both the metadata and the generated path.
pub struct VideoOutput {
    /// Exact relative `<job-id>/video.mp4` path.
    pub path: String,
    /// Measured width, height, frames, fps, seconds, audio and seed.
    pub output: Value,
    /// Adjustments made to the submitted request.
    pub notes: Vec<String>,
}
/// Replaceable synchronous media execution boundary; one job enters an engine at a time.
pub trait VideoEngine: Send {
    /// Execute a request, observing cancellation independently of progress output.
    fn render(
        &mut self,
        id: &str,
        request: &Value,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(f64, &str),
    ) -> Result<VideoOutput>;
    /// Release only resources owned by this backend.
    fn shutdown(&mut self) {}
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    id: String,
    model: String,
    created_at: u64,
    status: String,
    phase: String,
    progress: f64,
    request: Value,
    output: Option<Value>,
    notes: Vec<String>,
    error: Option<Value>,
}
impl Job {
    fn public(&self, config: &VideoConfig) -> Value {
        let error = self.error.as_ref().map(|error| json!({"message":public_error(config,error["message"].as_str().unwrap_or("Media generation failed."))}));
        json!({"id":self.id,"model":self.model,"created_at":self.created_at,"status":self.status,"phase":self.phase,"progress":self.progress,"output":self.output,"notes":self.notes,"error":error})
    }
}
#[derive(Default)]
struct State {
    jobs: BTreeMap<String, Job>,
    order: VecDeque<String>,
    active: Option<(String, Arc<AtomicBool>)>,
    stopped: bool,
}
struct Shared {
    config: VideoConfig,
    state: Mutex<State>,
    wake: Condvar,
    engine: Mutex<Box<dyn VideoEngine>>,
    _lock: File,
}
/// Durable bounded video queue owned by one Beholdd server process.
pub struct VideoJobs {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl VideoJobs {
    /// Configure the real backend without importing Python or allocating GPU memory.
    pub fn new(config: VideoConfig) -> Result<Arc<Self>> {
        config.validate()?;
        Self::new_media(config)
    }
    pub(crate) fn new_media(mut config: VideoConfig) -> Result<Arc<Self>> {
        config.validate_media()?;
        fs::create_dir_all(&config.output_dir)?;
        config.output_dir = fs::canonicalize(&config.output_dir)?;
        let engine = process::PythonVideoEngine::new(config.clone())?;
        Self::with_media_engine(config, Box::new(engine))
    }
    /// Inject a hardware-free engine while exercising the real queue and storage contract.
    pub fn with_engine(config: VideoConfig, engine: Box<dyn VideoEngine>) -> Result<Arc<Self>> {
        config.validate()?;
        Self::with_media_engine(config, engine)
    }
    pub(crate) fn with_media_engine(
        mut config: VideoConfig,
        engine: Box<dyn VideoEngine>,
    ) -> Result<Arc<Self>> {
        config.validate_media()?;
        fs::create_dir_all(&config.output_dir).context("creating media job directory")?;
        config.output_dir = fs::canonicalize(&config.output_dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&config.output_dir, fs::Permissions::from_mode(0o700))?;
        }
        let lock = acquire_lock(&config.output_dir)?;
        let mut state = State::default();
        let store = config.output_dir.join("jobs.json");
        if store.exists() {
            if fs::metadata(&store)?.len() > MAX_STATE_BYTES {
                bail!("media job state exceeds its size limit");
            }
            let saved: Saved = serde_json::from_slice(&fs::read(&store)?)
                .context("reading media job state; the original was preserved")?;
            if saved.version != 1 || saved.jobs.len() > HISTORY + MAX_ACTIVE {
                bail!("invalid media job history");
            }
            for mut job in saved.jobs {
                if !valid_id(&job.id)
                    || job.id.starts_with("image_") != config.is_image()
                    || job.id.starts_with("audio_") != config.is_audio()
                    || job.model != config.model
                    || !["queued", "in_progress", "completed", "failed", "cancelled"]
                        .contains(&job.status.as_str())
                    || state.jobs.contains_key(&job.id)
                    || !job.progress.is_finite()
                    || !(0.0..=100.0).contains(&job.progress)
                {
                    bail!("invalid saved media job");
                }
                if job.status == "completed" {
                    validate_media_output(
                        &config,
                        job.output.as_ref().context("saved media has no metadata")?,
                    )?;
                    if config.is_audio() {
                        crate::audio::validate_request_output(
                            &job.request,
                            job.output.as_ref().context("saved audio metadata")?,
                        )?;
                    }
                }
                if job.status == "queued" || job.status == "in_progress" {
                    job.status = "failed".into();
                    job.phase = "failed".into();
                    job.error = Some(
                        json!({"message":"Beholdd restarted before this generation finished. Resubmit it explicitly."}),
                    );
                }
                state.order.push_back(job.id.clone());
                state.jobs.insert(job.id.clone(), job);
            }
        }
        save(&config, &mut state)?;
        let shared = Arc::new(Shared {
            config,
            state: Mutex::new(state),
            wake: Condvar::new(),
            engine: Mutex::new(engine),
            _lock: lock,
        });
        let owned = shared.clone();
        let worker = thread::Builder::new()
            .name("beholdd-media".into())
            .spawn(move || work(owned))?;
        Ok(Arc::new(Self {
            shared,
            thread: Mutex::new(Some(worker)),
        }))
    }
    /// Submit one validated video request and return its persisted queued record.
    pub fn submit(&self, value: Value) -> std::result::Result<Value, VideoError> {
        let request = normalize_request(value, &self.shared.config)
            .map_err(|e| VideoError::Invalid(e.to_string()))?;
        let notes = normalized_request_notes(&request);
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| VideoError::Failed("media state lock failed".into()))?;
        if state.stopped {
            return Err(VideoError::Failed("media runtime is stopping".into()));
        }
        if state.jobs.values().filter(|j| j.status == "queued").count()
            + usize::from(state.active.is_some())
            >= MAX_ACTIVE
        {
            return Err(VideoError::Busy);
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = format!(
            "{}_{:016x}{:016x}",
            if self.shared.config.is_image() {
                "image"
            } else if self.shared.config.is_audio() {
                "audio"
            } else {
                "video"
            },
            stamp.as_nanos() as u64,
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        );
        let job = Job {
            id: id.clone(),
            model: self.shared.config.model.clone(),
            created_at: stamp.as_secs(),
            status: "queued".into(),
            phase: "queued".into(),
            progress: 0.0,
            request,
            output: None,
            notes,
            error: None,
        };
        let public = job.public(&self.shared.config);
        state.order.push_back(id.clone());
        state.jobs.insert(id.clone(), job);
        if let Err(error) = save(&self.shared.config, &mut state) {
            state.jobs.remove(&id);
            state.order.retain(|v| v != &id);
            return Err(error.into());
        }
        self.shared.wake.notify_one();
        Ok(public)
    }
    /// Read a job without leaking server-side runtime or checkpoint paths.
    pub fn get(&self, id: &str) -> std::result::Result<Value, VideoError> {
        let state = self
            .shared
            .state
            .lock()
            .map_err(|_| VideoError::Failed("media state lock failed".into()))?;
        state
            .jobs
            .get(id)
            .map(|job| job.public(&self.shared.config))
            .ok_or(VideoError::NotFound)
    }
    /// Cancel only the specified job; completed or previously cancelled jobs are idempotent.
    pub fn cancel(&self, id: &str) -> std::result::Result<Value, VideoError> {
        let mut state = self
            .shared
            .state
            .lock()
            .map_err(|_| VideoError::Failed("media state lock failed".into()))?;
        if let Some((active, cancel)) = &state.active {
            if active == id {
                cancel.store(true, Ordering::Release);
            }
        }
        let job = state.jobs.get_mut(id).ok_or(VideoError::NotFound)?;
        if job.status == "queued" || job.status == "in_progress" {
            job.status = "cancelled".into();
            job.phase = "cancelled".into();
            job.output = None;
        }
        let result = job.public(&self.shared.config);
        save(&self.shared.config, &mut state)?;
        Ok(result)
    }
    /// Resolve only an existing, completed generated file inside this service's private root.
    pub fn content(&self, id: &str) -> std::result::Result<PathBuf, VideoError> {
        let state = self
            .shared
            .state
            .lock()
            .map_err(|_| VideoError::Failed("media state lock failed".into()))?;
        if !state.jobs.get(id).is_some_and(|j| j.status == "completed") {
            return Err(VideoError::NotFound);
        }
        media_path_for(&self.shared.config, id).map_err(|_| VideoError::NotFound)
    }
    /// Video-only discovery, deliberately separate from the text model catalog.
    pub fn models(&self) -> Value {
        json!({"object":"list","data":[{"id":self.shared.config.model,"object":"model","owned_by":"beholdd","architecture":"wan2.2-ti2v-5b","execution_backend":"diffusers-rocm","capabilities":["video_generation"]}]})
    }
    /// Explicit media implementation facts; this does not claim native Rust or HAG arithmetic.
    pub fn descriptor(&self) -> Value {
        json!({"enabled":true,"execution_backend":"diffusers-rocm","architectures":["wan2.2-ti2v-5b"],"model_formats":["diffusers-safetensors"],"operations":["video_generation","video_status","video_cancel","video_content"],"memory_budget":"independent Python/ROCm allocator; native text memory_budget_bytes does not constrain this backend"})
    }
    /// Cancel outstanding work and join the owned execution thread.
    pub fn shutdown(&self) {
        if let Ok(mut state) = self.shared.state.lock() {
            state.stopped = true;
            if let Some((_, cancel)) = &state.active {
                cancel.store(true, Ordering::Release);
            }
            for job in state.jobs.values_mut() {
                if job.status == "queued" || job.status == "in_progress" {
                    job.status = "cancelled".into();
                    job.phase = "cancelled".into();
                }
            }
            let _ = save(&self.shared.config, &mut state);
            self.shared.wake.notify_all();
        }
        if let Ok(mut owned) = self.thread.lock() {
            if let Some(worker) = owned.take() {
                let _ = worker.join();
            }
        }
    }
}
impl Drop for VideoJobs {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    version: u32,
    jobs: Vec<Job>,
}
fn save(config: &VideoConfig, state: &mut State) -> Result<()> {
    let keep = HISTORY
        + state.jobs.values().filter(|j| j.status == "queued").count()
        + usize::from(state.active.is_some());
    let prune = state.jobs.len().saturating_sub(keep);
    let expired = state
        .order
        .iter()
        .filter(|id| {
            !state
                .active
                .as_ref()
                .is_some_and(|(active, _)| active == *id)
                && state
                    .jobs
                    .get(*id)
                    .is_some_and(|job| !["queued", "in_progress"].contains(&job.status.as_str()))
        })
        .take(prune)
        .cloned()
        .collect::<Vec<_>>();
    let saved = Saved {
        version: 1,
        jobs: state
            .order
            .iter()
            .filter(|id| !expired.contains(id))
            .filter_map(|id| state.jobs.get(id).cloned())
            .collect(),
    };
    let bytes = serde_json::to_vec(&saved)?;
    if bytes.len() as u64 > MAX_STATE_BYTES {
        bail!("media job state exceeds its size limit");
    }
    let temp = config.output_dir.join("jobs.json.tmp");
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = options.open(&temp)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    fs::rename(temp, config.output_dir.join("jobs.json"))?;
    // Retention becomes visible only after the replacement state is durable. A failed
    // state write must never erase a previously reachable completed clip.
    state.order.retain(|id| !expired.contains(id));
    for id in expired {
        state.jobs.remove(&id);
        if let Err(error) = remove_expired_output(config, &id) {
            eprintln!("[beholdd-media:{id}] Could not remove expired output: {error}");
        }
    }
    Ok(())
}
fn remove_expired_output(config: &VideoConfig, id: &str) -> Result<()> {
    if !valid_id(id)
        || id.starts_with("image_") != config.is_image()
        || id.starts_with("audio_") != config.is_audio()
    {
        bail!("invalid expired media id");
    }
    let root = &config.output_dir;
    if fs::canonicalize(root)? != *root {
        bail!("media root changed during cleanup");
    }
    let path = root.join(id);
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        // Remove the owned directory entry, never its target.
        fs::remove_file(path)?;
    } else if metadata.is_dir() {
        // std::fs::remove_dir_all does not follow directory symlinks, including children.
        fs::remove_dir_all(path)?;
    } else {
        bail!("expired media directory is not a directory");
    }
    Ok(())
}
fn acquire_lock(root: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(root.join("jobs.lock"))?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: this descriptor remains owned by Shared for the entire queue lifetime.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            bail!("another Beholdd process owns this media output directory");
        }
    }
    Ok(file)
}
fn work(shared: Arc<Shared>) {
    loop {
        let (id, request, cancel) = {
            let Ok(mut state) = shared.state.lock() else {
                break;
            };
            loop {
                if state.stopped {
                    break;
                }
                if let Some(id) = state
                    .order
                    .iter()
                    .find(|id| state.jobs.get(*id).is_some_and(|j| j.status == "queued"))
                    .cloned()
                {
                    let cancel = Arc::new(AtomicBool::new(false));
                    let job = state.jobs.get_mut(&id).expect("queued job exists");
                    job.status = "in_progress".into();
                    job.phase = "loading".into();
                    state.active = Some((id.clone(), cancel.clone()));
                    if let Err(error) = save(&shared.config, &mut state) {
                        if let Some(job) = state.jobs.get_mut(&id) {
                            fail_job(job, &shared.config, &error.to_string());
                        }
                        state.active = None;
                        continue;
                    }
                    break;
                }
                let Ok(next) = shared.wake.wait(state) else {
                    return;
                };
                state = next;
            }
            if state.stopped {
                break;
            }
            let (id, cancel) = state.active.clone().expect("active job selected");
            let request = state.jobs[&id].request.clone();
            (id, request, cancel)
        };
        let result = if let Ok(mut engine) = shared.engine.lock() {
            engine.render(&id, &request, &cancel, &mut |percent, phase| {
                if !percent.is_finite()
                    || !(0.0..=100.0).contains(&percent)
                    || !["loading", "generating", "decoding", "exporting"].contains(&phase)
                {
                    return;
                }
                if let Ok(mut state) = shared.state.lock() {
                    if let Some(job) = state.jobs.get_mut(&id) {
                        if job.status == "in_progress" {
                            job.progress = percent;
                            job.phase = phase.into();
                        }
                    }
                }
            })
        } else {
            Err(anyhow::anyhow!("media engine lock failed"))
        };
        if let Ok(mut state) = shared.state.lock() {
            if let Some(job) = state.jobs.get_mut(&id) {
                if cancel.load(Ordering::Acquire) || job.status == "cancelled" {
                    job.status = "cancelled".into();
                    job.phase = "cancelled".into();
                    let _ = fs::remove_dir_all(shared.config.output_dir.join(&id));
                } else {
                    match result.and_then(|output| {
                        if output.path
                            != format!(
                                "{id}/{}",
                                if shared.config.is_image() {
                                    "image.png"
                                } else if shared.config.is_audio() {
                                    "audio.wav"
                                } else {
                                    "video.mp4"
                                }
                            )
                        {
                            bail!("media backend returned an unexpected output path");
                        }
                        validate_media_output(&shared.config, &output.output)?;
                        if shared.config.is_audio() {
                            crate::audio::validate_request_output(&request, &output.output)?;
                        }
                        let path = media_path_for(&shared.config, &id)?;
                        if shared.config.is_image() {
                            crate::image::validate_png_metadata(&path, &output.output)?;
                        } else if shared.config.is_audio() {
                            crate::audio::validate_wav_metadata(&path, &output.output)?;
                        }
                        if shared.config.is_image()
                            && (output.output["width"] != request["width"]
                                || output.output["height"] != request["height"])
                        {
                            bail!("image backend changed the requested dimensions");
                        }
                        if output.notes.len() > 64 || output.notes.iter().any(|n| n.len() > 2048) {
                            bail!("media backend returned excessive notes");
                        }
                        Ok(output)
                    }) {
                        Ok(output) => {
                            job.status = "completed".into();
                            job.phase = "completed".into();
                            job.progress = 100.0;
                            job.output = Some(output.output);
                            for note in output.notes {
                                if !job.notes.contains(&note) {
                                    job.notes.push(note);
                                }
                            }
                        }
                        Err(error) => fail_job(job, &shared.config, &format!("{error:#}")),
                    }
                }
            }
            state.active = None;
            if let Err(error) = save(&shared.config, &mut state) {
                if let Some(job) = state.jobs.get_mut(&id) {
                    fail_job(
                        job,
                        &shared.config,
                        &format!("Could not persist the completed media: {error}"),
                    );
                }
            }
        }
    }
    if let Ok(mut engine) = shared.engine.lock() {
        engine.shutdown();
    }
}
fn fail_job(job: &mut Job, config: &VideoConfig, message: &str) {
    eprintln!("[beholdd-media:{}] {message}", job.id);
    job.status = "failed".into();
    job.phase = "failed".into();
    job.output = None;
    job.error = Some(json!({"message":public_error(config,message)}));
}
fn public_error(config: &VideoConfig, message: &str) -> String {
    let mut paths = vec![
        config.model_dir.clone(),
        config.python.clone(),
        config.worker.clone(),
        config.output_dir.clone(),
    ];
    // Tracebacks can mention sibling worker modules and runtime libraries, not just entrypoints.
    if let Some(directory) = config.worker.parent() {
        if directory.components().count() > 2 {
            paths.push(directory.to_path_buf());
        }
    }
    if let Some(venv) = config.python.parent().and_then(Path::parent) {
        if venv.file_name().is_some_and(|name| name == "venv") {
            if let Some(runtime) = venv.parent() {
                paths.push(runtime.to_path_buf());
            }
        }
    }
    let canonical = paths
        .iter()
        .filter_map(|path| fs::canonicalize(path).ok())
        .collect::<Vec<_>>();
    paths.extend(canonical);
    let mut paths = paths
        .into_iter()
        .map(|path| path.to_string_lossy().into_owned())
        .filter(|path| !path.is_empty() && path != "/")
        .collect::<Vec<_>>();
    paths.sort_by_key(|path| std::cmp::Reverse(path.len()));
    paths.dedup();
    let mut message = message.to_owned();
    for path in paths {
        message = message.replace(&path, "<server-path>");
    }
    message.chars().take(2000).collect()
}
fn valid_id(id: &str) -> bool {
    id.len() == 38
        && (id.starts_with("video_") || id.starts_with("image_") || id.starts_with("audio_"))
        && id[6..].bytes().all(|b| b.is_ascii_hexdigit())
}
fn media_path_for(config: &VideoConfig, id: &str) -> Result<PathBuf> {
    if config.is_image() {
        crate::image::media_path(&config.output_dir, id)
    } else if config.is_audio() {
        crate::audio::media_path(&config.output_dir, id)
    } else {
        media_path(&config.output_dir, id)
    }
}
fn validate_media_output(config: &VideoConfig, output: &Value) -> Result<()> {
    if config.is_image() {
        crate::image::validate_output(output)
    } else if config.is_audio() {
        crate::audio::validate_output(output)
    } else {
        validate_output(output)
    }
}
fn media_path(root: &Path, id: &str) -> Result<PathBuf> {
    if !valid_id(id) {
        bail!("invalid video job id");
    }
    let folder = root.join(id);
    let path = folder.join("video.mp4");
    if fs::symlink_metadata(&folder)?.file_type().is_symlink()
        || fs::symlink_metadata(&path)?.file_type().is_symlink()
        || fs::canonicalize(&path)? != path
    {
        bail!("video output escapes its directory");
    }
    let metadata = fs::metadata(&path)?;
    if !metadata.is_file() || metadata.len() < 12 || metadata.len() > MAX_VIDEO_BYTES {
        bail!("invalid video output size");
    }
    use std::io::Read;
    let mut header = [0; 8];
    File::open(&path)?.read_exact(&mut header)?;
    if &header[4..] != b"ftyp" {
        bail!("generated output is not an MP4");
    }
    Ok(path)
}
fn validate_output(output: &Value) -> Result<()> {
    let number = |key: &str, low: u64, high: u64| -> Result<u64> {
        let value = output[key]
            .as_u64()
            .with_context(|| format!("invalid output {key}"))?;
        if !(low..=high).contains(&value) {
            bail!("output {key} exceeds limits");
        }
        Ok(value)
    };
    let width = number("width", 320, 1280)?;
    let height = number("height", 320, 1280)?;
    let frames = number("frames", 5, 121)?;
    let fps = number("fps", 1, 60)?;
    number("seed", 0, u32::MAX as u64)?;
    let seconds = output["seconds"]
        .as_f64()
        .context("invalid output duration")?;
    if width * height > 1280 * 720
        || frames % 4 != 1
        || !seconds.is_finite()
        || (seconds - frames as f64 / fps as f64).abs() > 0.002
        || output["audio"] != false
    {
        bail!("invalid video output metadata");
    }
    Ok(())
}
fn normalized_request_notes(request: &Value) -> Vec<String> {
    if request["frames"].as_u64().is_some_and(|frames| frames < 33) {
        vec!["Very short clips are useful for runtime checks; use at least 33 frames to assess Wan visual quality.".into()]
    } else {
        Vec::new()
    }
}

fn normalize_request(value: Value, config: &VideoConfig) -> Result<Value> {
    if config.is_image() {
        return crate::image::normalize_request(value, config);
    }
    if config.is_audio() {
        return crate::audio::normalize_request(value, config);
    }
    let fields = value
        .as_object()
        .context("video request must be an object")?;
    if fields.keys().any(|k| {
        ![
            "model",
            "prompt",
            "negative_prompt",
            "seconds",
            "size",
            "fps",
            "frames",
            "seed",
            "steps",
            "guidance",
        ]
        .contains(&k.as_str())
    }) {
        bail!("unsupported video request field");
    }
    if fields
        .get("model")
        .is_some_and(|v| v.as_str() != Some(config.model.as_str()))
    {
        bail!("unknown video model");
    }
    let prompt = fields
        .get("prompt")
        .and_then(Value::as_str)
        .context("prompt must be text")?;
    if prompt.trim().is_empty() || prompt.chars().count() > 4000 {
        bail!("prompt must contain 1–4000 characters");
    }
    let integer = |key: &str, fallback: u64, low: u64, high: u64| -> Result<u64> {
        let value = match fields.get(key) {
            Some(v) => v
                .as_u64()
                .with_context(|| format!("{key} must be an integer"))?,
            None => fallback,
        };
        if !(low..=high).contains(&value) {
            bail!("{key} must be between {low} and {high}");
        }
        Ok(value)
    };
    let (width, height) = match fields.get("size") {
        None => (1280, 704),
        Some(Value::String(size)) => {
            let (w, h) = size.split_once('x').context("size must be WIDTHxHEIGHT")?;
            (w.parse::<u64>()?, h.parse::<u64>()?)
        }
        _ => bail!("size must be WIDTHxHEIGHT"),
    };
    // TI2V-5B was trained for the upstream 720p profile. Smaller shapes can execute but
    // produced unusable imagery in qualification; never silently upscale an API request.
    // Retain the submitted dimensions so the worker reports its stride-alignment note.
    if width > 1280
        || height > 1280
        || width * height > 1280 * 720
        || !matches!(
            (width / 32 * 32, height / 32 * 32),
            (1280, 704) | (704, 1280)
        )
    {
        bail!(
            "Wan 2.2 TI2V-5B supports 1280x704 or 704x1280 after 32-pixel alignment; unsupported sizes are not upscaled"
        );
    }
    let seconds = match fields.get("seconds") {
        None => 4.0,
        Some(Value::String(v)) => v.parse::<f64>()?,
        Some(v) => v.as_f64().context("seconds must be numeric")?,
    };
    if !seconds.is_finite() || !(1.0 / 60.0..=5.0).contains(&seconds) {
        bail!("seconds must be greater than zero and at most 5");
    }
    let fps = integer("fps", 24, 1, 60)?;
    let frames = integer(
        "frames",
        ((((seconds * fps as f64 - 1.0) / 4.0).ceil() as u64) * 4 + 1).clamp(5, 121),
        5,
        121,
    )?;
    if frames % 4 != 1 {
        bail!("Wan frames must be 4n+1");
    }
    let steps = integer("steps", config.steps as u64, 1, 50)?;
    let guidance = match fields.get("guidance") {
        None => config.guidance,
        Some(v) => v.as_f64().context("guidance must be numeric")?,
    };
    if !guidance.is_finite() || !(0.0..=10.0).contains(&guidance) {
        bail!("guidance must be between 0 and 10");
    }
    let mut request = json!({"prompt":prompt.trim(),"width":width,"height":height,"seconds":seconds,"fps":fps,"frames":frames,"steps":steps,"guidance":guidance});
    if let Some(value) = fields.get("seed") {
        request["seed"] = json!(value
            .as_u64()
            .filter(|v| *v <= u32::MAX as u64)
            .context("seed must be an unsigned32-bit integer")?);
    }
    if let Some(value) = fields.get("negative_prompt") {
        let negative = value.as_str().context("negative_prompt must be text")?;
        if negative.chars().count() > 4000 {
            bail!("negative_prompt is too long");
        }
        request["negative"] = json!(negative);
    }
    Ok(request)
}

#[cfg(test)]
mod tests;
