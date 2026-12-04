//! Persistent owned Python execution, behind the replaceable media-engine boundary.

use std::collections::VecDeque;
use std::env;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::{VideoConfig, VideoEngine, VideoOutput};

const LINE_LIMIT: u64 = 32 * 1024;
const READY_TIMEOUT: Duration = Duration::from_secs(15);
const JOB_TIMEOUT: Duration = Duration::from_secs(2 * 60 * 60);
const CANCEL_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) struct PythonVideoEngine {
    config: VideoConfig,
    process: Option<Process>,
}
struct Process {
    child: Child,
    input: ChildStdin,
    output: mpsc::Receiver<std::result::Result<Value, String>>,
    diagnostics: Arc<Mutex<VecDeque<u8>>>,
    stopped: bool,
}
impl PythonVideoEngine {
    pub(super) fn new(config: VideoConfig) -> Result<Self> {
        if !cfg!(target_os = "linux") {
            bail!("the initial Diffusers/ROCm media backend requires Linux");
        }
        config.validate_media()?;
        if !config.python.is_file() || !config.worker.is_file() || !config.model_dir.is_dir() {
            bail!(
                "media runtime files are not installed; check the configured python, worker and model_dir"
            );
        }
        Ok(Self {
            config,
            process: None,
        })
    }
}
impl VideoEngine for PythonVideoEngine {
    fn render(
        &mut self,
        id: &str,
        request: &Value,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(f64, &str),
    ) -> Result<VideoOutput> {
        if cancel.load(Ordering::Acquire) {
            bail!("media render cancelled");
        }
        if self.process.as_mut().is_some_and(|process| {
            process.stopped || process.child.try_wait().ok().flatten().is_some()
        }) {
            if !self.process.as_mut().expect("present").stop() {
                bail!("the previous media worker has not stopped; restart Beholdd");
            }
            self.process = None;
        }
        if self.process.is_none() {
            self.process = Some(Process::spawn(&self.config, cancel)?);
        }
        let result =
            self.process
                .as_mut()
                .expect("started")
                .render(id, request, cancel, on_progress);
        if result.is_err() {
            // A model/driver failure must not poison later jobs. Release this owned worker;
            // it cannot unload or stop the independent native text runtime.
            if self.process.as_mut().expect("present").stop() {
                self.process = None;
            }
        }
        result
    }
    fn shutdown(&mut self) {
        if let Some(process) = &mut self.process {
            if process.stop() {
                self.process = None;
            }
        }
    }
}
impl Drop for PythonVideoEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Process {
    fn spawn(config: &VideoConfig, cancel: &AtomicBool) -> Result<Self> {
        let worker = std::fs::canonicalize(&config.worker)?;
        let model = std::fs::canonicalize(&config.model_dir)?;
        let output = std::fs::canonicalize(&config.output_dir)?;
        // Make the launcher absolute before changing the child's working directory, but do
        // not resolve its symlink: Python needs the venv launcher path to discover pyvenv.cfg.
        let python = if config.python.is_absolute() {
            config.python.clone()
        } else {
            env::current_dir()?.join(&config.python)
        };
        let mut command = Command::new(&python);
        command
            .args(["-I", "-u"])
            .arg(&worker)
            .arg("--model-dir")
            .arg(model)
            .arg("--output-dir")
            .arg(output)
            .current_dir(worker.parent().context("worker has no parent directory")?)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, _) in env::vars_os() {
            if key.to_string_lossy().starts_with("PYTHON")
                || ["VIRTUAL_ENV", "LD_PRELOAD", "LD_LIBRARY_PATH"]
                    .iter()
                    .any(|name| key == *name)
            {
                command.env_remove(key);
            }
        }
        command
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("TOKENIZERS_PARALLELISM", "false")
            .env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            .env("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1");
        if let Some(runtime) = python
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            let lib = runtime.join("lib");
            if lib.is_dir() {
                command.env("LD_LIBRARY_PATH", lib);
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let owner = std::process::id() as libc::pid_t;
            // SAFETY: only Linux syscalls and errno-backed errors run after fork. No locks,
            // allocation, Rust runtime work or model imports enter this pre-exec closure.
            unsafe {
                command.pre_exec(move || {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    // Cover a parent exit between fork and installing the death signal.
                    if libc::getppid() != owner {
                        libc::kill(libc::getpid(), libc::SIGKILL);
                        return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                    }
                    Ok(())
                });
            }
        }
        let mut child = command
            .spawn()
            .context("starting the Beholdd media worker")?;
        let input = child.stdin.take().context("media stdin unavailable")?;
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: ChildStdin owns a live pipe descriptor. Nonblocking writes keep
            // malformed or stalled workers from preventing cancellation and shutdown.
            let flags = unsafe { libc::fcntl(input.as_raw_fd(), libc::F_GETFL) };
            if flags < 0
                || unsafe {
                    libc::fcntl(input.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK)
                } < 0
            {
                let _ = child.kill();
                let _ = child.wait();
                bail!("could not make media command writes nonblocking");
            }
        }
        let stdout = child.stdout.take().context("media stdout unavailable")?;
        let stderr = child.stderr.take().context("media stderr unavailable")?;
        let (send, output) = mpsc::sync_channel(16);
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = Vec::new();
                let result = (&mut reader)
                    .take(LINE_LIMIT + 1)
                    .read_until(b'\n', &mut line);
                let message = match result {
                    Ok(0) => break,
                    Ok(count) if count as u64 > LINE_LIMIT || line.last() != Some(&b'\n') => {
                        Err("media protocol line exceeds its limit or is incomplete".into())
                    }
                    Ok(_) => serde_json::from_slice(&line)
                        .map_err(|e| format!("invalid media protocol JSON: {e}")),
                    Err(error) => Err(format!("reading media protocol: {error}")),
                };
                let failed = message.is_err();
                if send.send(message).is_err() || failed {
                    break;
                }
            }
        });
        let diagnostics = Arc::new(Mutex::new(VecDeque::with_capacity(8192)));
        let log = diagnostics.clone();
        thread::spawn(move || {
            let mut stderr = stderr;
            let mut buffer = [0; 4096];
            while let Ok(count) = stderr.read(&mut buffer) {
                if count == 0 {
                    break;
                }
                if let Ok(mut log) = log.lock() {
                    for byte in &buffer[..count] {
                        if log.len() == 8192 {
                            log.pop_front();
                        }
                        log.push_back(*byte);
                    }
                }
            }
        });
        let mut process = Self {
            child,
            input,
            output,
            diagnostics,
            stopped: false,
        };
        let deadline = Instant::now() + READY_TIMEOUT;
        let ready = loop {
            if cancel.load(Ordering::Acquire) {
                break Err(anyhow::anyhow!("media render cancelled during startup"));
            }
            if Instant::now() >= deadline {
                break Err(anyhow::anyhow!("media worker readiness timed out"));
            }
            match process.receive() {
                Ok(Some(event)) if event["type"] == "ready" && event.get("id").is_none() => {
                    break Ok(());
                }
                Ok(Some(_)) => break Err(anyhow::anyhow!("unexpected media readiness response")),
                Ok(None) => {}
                Err(error) => break Err(error),
            }
        };
        if let Err(error) = ready {
            process.stop();
            return Err(error);
        }
        Ok(process)
    }
    fn write(&mut self, value: Value) -> Result<()> {
        let mut bytes = serde_json::to_vec(&value)?;
        if bytes.len() as u64 >= LINE_LIMIT {
            bail!("media command exceeds its size limit");
        }
        bytes.push(b'\n');
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut offset = 0;
        while offset < bytes.len() {
            match self.input.write(&bytes[offset..]) {
                Ok(0) => bail!("media command pipe closed"),
                Ok(count) => offset += count,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if Instant::now() >= deadline {
                        bail!("media worker stopped reading commands");
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }
    fn receive(&self) -> Result<Option<Value>> {
        match self.output.recv_timeout(Duration::from_millis(100)) {
            Ok(Ok(value)) => Ok(Some(value)),
            Ok(Err(error)) => bail!("{error}"),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let details = self
                    .diagnostics
                    .lock()
                    .map(|log| {
                        String::from_utf8_lossy(&log.iter().copied().collect::<Vec<_>>())
                            .into_owned()
                    })
                    .unwrap_or_default();
                bail!(
                    "media worker exited: {}",
                    details
                        .chars()
                        .rev()
                        .take(1500)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect::<String>()
                )
            }
        }
    }
    fn render(
        &mut self,
        id: &str,
        request: &Value,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(f64, &str),
    ) -> Result<VideoOutput> {
        self.write(json!({"type":"render","id":id,"request":request}))?;
        let deadline = Instant::now() + JOB_TIMEOUT;
        let mut cancellation = None;
        loop {
            if cancel.load(Ordering::Acquire) && cancellation.is_none() {
                self.write(json!({"type":"cancel","id":id}))?;
                cancellation = Some(Instant::now() + CANCEL_TIMEOUT);
            }
            if Instant::now() >= deadline {
                bail!("media generation exceeded its two-hour limit");
            }
            if cancellation.is_some_and(|when| Instant::now() >= when) {
                bail!("media render cancelled; stopping the unresponsive owned worker");
            }
            let Some(event) = self.receive()? else {
                continue;
            };
            if event["id"].as_str() != Some(id) {
                bail!("media response does not match the active job");
            }
            match event["type"].as_str() {
                Some("progress") => {
                    let value = event["progress"]
                        .as_f64()
                        .context("invalid media progress")?;
                    let phase = event["phase"].as_str().context("invalid media phase")?;
                    if !value.is_finite()
                        || !(0.0..=100.0).contains(&value)
                        || !["loading", "generating", "decoding", "exporting"].contains(&phase)
                    {
                        bail!("invalid media progress");
                    }
                    if cancellation.is_none() {
                        on_progress(value, phase);
                    }
                }
                Some("result") if cancellation.is_none() => {
                    let path = event["path"]
                        .as_str()
                        .context("missing media path")?
                        .to_string();
                    let notes = serde_json::from_value(event["notes"].clone())
                        .context("invalid media notes")?;
                    return Ok(VideoOutput {
                        path,
                        output: event["output"].clone(),
                        notes,
                    });
                }
                Some("error") => bail!(
                    "{}",
                    event["message"]
                        .as_str()
                        .unwrap_or("media generation failed")
                ),
                Some("cancelled") | Some("result") => bail!("media render cancelled"),
                _ => bail!("unknown media protocol response"),
            }
        }
    }
    fn signal(&mut self, signal: i32) {
        #[cfg(unix)]
        {
            // SAFETY: the child was started in its own process group, which this backend owns.
            unsafe {
                libc::kill(-(self.child.id() as i32), signal);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = signal;
            let _ = self.child.kill();
        }
    }
    fn stop(&mut self) -> bool {
        self.stopped = true;
        if self.child.try_wait().ok().flatten().is_some() {
            return true;
        }
        // Do not enqueue a shutdown command into a potentially full/unread pipe.
        // This process group is ours, and the job queue has already persisted cancellation.
        self.signal(15);
        let start = Instant::now();
        let mut forced = false;
        while start.elapsed() < Duration::from_secs(2) {
            if self.child.try_wait().ok().flatten().is_some() {
                return true;
            }
            if !forced && start.elapsed() >= Duration::from_millis(500) {
                self.signal(9);
                forced = true;
            }
            thread::sleep(Duration::from_millis(10));
        }
        false
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicU64;
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    fn root() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "beholdd-worker-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }
    fn fixture(root: &Path) -> VideoConfig {
        let python = root.join("fixture-python");
        let worker = root.join("worker.py");
        fs::write(&python,format!("#!/bin/sh\nprintf '%s' $$ > '{}'\nprintf '{{\"type\":\"ready\"}}\\n'\nwhile :; do :; done\n",root.join("pid").display())).unwrap();
        fs::set_permissions(&python, fs::Permissions::from_mode(0o700)).unwrap();
        fs::write(&worker, "fixture").unwrap();
        VideoConfig {
            model: super::super::WAN_MODEL.into(),
            python,
            worker,
            model_dir: root.into(),
            output_dir: root.into(),
            steps: 20,
            guidance: 1.0,
        }
    }
    #[test]
    fn stalled_command_reader_cannot_block_cancellation_or_shutdown() {
        let root = root();
        let config = fixture(&root);
        let mut process = Process::spawn(&config, &AtomicBool::new(false)).unwrap();
        // SAFETY: the test owns this live pipe and asks Linux for a smaller bounded buffer.
        assert!(unsafe { libc::fcntl(process.input.as_raw_fd(), libc::F_SETPIPE_SZ, 4096) } >= 0);
        let started = Instant::now();
        let result = process
            .write(json!({"type":"render","id":"test","request":{"prompt":"x".repeat(16000)}}));
        assert!(result.unwrap_err().to_string().contains("stopped reading"));
        assert!(process.stop());
        assert!(started.elapsed() < Duration::from_secs(4));
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn relative_interpreter_is_resolved_before_changing_worker_directory() {
        let root = root();
        let mut config = fixture(&root);
        let mut relative = std::path::PathBuf::new();
        for component in std::env::current_dir().unwrap().components() {
            if matches!(component, std::path::Component::Normal(_)) {
                relative.push("..");
            }
        }
        relative.push(config.python.strip_prefix("/").unwrap());
        config.python = relative;
        let mut process = Process::spawn(&config, &AtomicBool::new(false)).unwrap();
        assert!(process.stop());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "subprocess fixture invoked by parent_death_kills_owned_worker"]
    fn parent_death_host_fixture() {
        let root = PathBuf::from(
            std::env::var_os("BEHOLDD_TEST_PDEATH_ROOT").expect("subprocess fixture root"),
        );
        let process = Process::spawn(&fixture(&root), &AtomicBool::new(false)).unwrap();
        std::mem::forget(process);
        std::process::exit(0);
    }
    #[test]
    fn parent_death_kills_owned_worker() {
        let root = root();
        let executable = std::env::current_exe().unwrap();
        let status = Command::new(executable)
            .args([
                "--exact",
                "video::process::tests::parent_death_host_fixture",
                "--ignored",
                "--nocapture",
            ])
            .env("BEHOLDD_TEST_PDEATH_ROOT", &root)
            .status()
            .unwrap();
        assert!(status.success());
        let pid: libc::pid_t = fs::read_to_string(root.join("pid"))
            .unwrap()
            .parse()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let gone = loop {
            let state = fs::read_to_string(format!("/proc/{pid}/stat"));
            if state.as_ref().is_err()
                || state.as_ref().is_ok_and(|text| {
                    text.rsplit_once(')')
                        .is_some_and(|(_, fields)| fields.trim_start().starts_with('Z'))
                })
            {
                break true;
            }
            if Instant::now() >= deadline {
                break false;
            }
            thread::sleep(Duration::from_millis(10));
        };
        if !gone {
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
        assert!(gone, "owned worker survived its host process");
        fs::remove_dir_all(root).unwrap();
    }
}
