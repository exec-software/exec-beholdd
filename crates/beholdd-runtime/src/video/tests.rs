use super::*;
use std::time::{Duration, Instant};

struct Fixture {
    root: PathBuf,
    config: VideoConfig,
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "beholdd-video-test-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let config = VideoConfig {
            model: WAN_MODEL.into(),
            python: root.join("python"),
            worker: root.join("worker.py"),
            model_dir: root.join("weights"),
            output_dir: root.join("output"),
            steps: default_steps(),
            guidance: default_guidance(),
        };
        Self { root, config }
    }
    fn jobs(&self) -> Arc<VideoJobs> {
        VideoJobs::with_engine(
            self.config.clone(),
            Box::new(Fake {
                root: self.config.output_dir.clone(),
            }),
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
struct Fake {
    root: PathBuf,
}
impl VideoEngine for Fake {
    fn render(
        &mut self,
        id: &str,
        request: &Value,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(f64, &str),
    ) -> Result<VideoOutput> {
        progress(20.0, "generating");
        if request["prompt"] == "wait" {
            while !cancel.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(2));
            }
            bail!("cancelled at a safe boundary");
        }
        if request["prompt"] == "error" {
            bail!("synthetic backend failure");
        }
        let folder = self.root.join(id);
        fs::create_dir(&folder)?;
        if request["prompt"] == "symlink" {
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(
                    self.root.join("external.mp4"),
                    folder.join("video.mp4"),
                )?;
            }
        } else {
            fs::write(folder.join("video.mp4"), b"0000ftypisomDATA")?;
        }
        let mut output = json!({"width":request["width"].as_u64().unwrap()/32*32,"height":request["height"].as_u64().unwrap()/32*32,"frames":5,"fps":24,"seconds":5.0/24.0,"audio":false,"seed":request.get("seed").cloned().unwrap_or(json!(42))});
        if request["prompt"] == "bad-metadata" {
            output["seconds"] = json!(99);
        }
        Ok(VideoOutput {
            path: format!("{id}/video.mp4"),
            output,
            notes: Vec::new(),
        })
    }
}
fn submitted(jobs: &VideoJobs, prompt: &str) -> String {
    jobs.submit(json!({"prompt":prompt})).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned()
}
fn settled(jobs: &VideoJobs, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let job = jobs.get(id).unwrap();
        if ["completed", "failed", "cancelled"].contains(&job["status"].as_str().unwrap()) {
            return job;
        }
        assert!(Instant::now() < deadline, "video did not settle");
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn request_contract_preserves_sampling_seed_and_rejects_paths() {
    let f = Fixture::new();
    let request=normalize_request(json!({"prompt":"A coastline","model":WAN_MODEL,"size":"1280x704","seconds":"1","frames":5,"steps":2,"guidance":0,"fps":24,"seed":4_000_000_000u64,"negative_prompt":"blur"}),&f.config).unwrap();
    assert_eq!(request["seed"], 4_000_000_000u64);
    assert_eq!(request["steps"], 2);
    assert_eq!(request["guidance"], 0.0);
    assert_eq!(request["negative"], "blur");
    for body in [
        json!({"prompt":"x","path":"/outside"}),
        json!({"prompt":"x","model":"other"}),
        json!({"prompt":"x","size":"8192x8192"}),
        json!({"prompt":"x","frames":6}),
        json!({"prompt":"x","seed":-1}),
        json!({"prompt":"x","seconds":"NaN"}),
        json!({"prompt":"x","steps":51}),
    ] {
        assert!(normalize_request(body, &f.config).is_err());
    }
}
#[test]
fn wan_profile_uses_supported_sizes_and_full_sampling_defaults() {
    let f = Fixture::new();
    let request = normalize_request(json!({"prompt":"coast"}), &f.config).unwrap();
    assert_eq!(request["width"], 1280);
    assert_eq!(request["height"], 704);
    assert_eq!(request["steps"], 50);
    assert_eq!(request["guidance"], 5.0);
    for size in ["1280x704", "704x1280", "1280x720", "720x1280"] {
        let request = normalize_request(json!({"prompt":"coast","size":size}), &f.config).unwrap();
        let (width, height) = size.split_once('x').unwrap();
        assert_eq!(request["width"], width.parse::<u64>().unwrap());
        assert_eq!(request["height"], height.parse::<u64>().unwrap());
    }
    for size in [
        "640x384",
        "832x480",
        "480x832",
        "1024x704",
        "1280x480",
        "1280x1280",
        "0x0",
    ] {
        let error =
            normalize_request(json!({"prompt":"coast","size":size}), &f.config).unwrap_err();
        assert!(error.to_string().contains("1280x704 or 704x1280"));
    }
    let mut custom = f.config.clone();
    custom.steps = 30;
    custom.guidance = 4.0;
    let request = normalize_request(json!({"prompt":"coast"}), &custom).unwrap();
    assert_eq!(request["steps"], 30);
    assert_eq!(request["guidance"], 4.0);
}
#[test]
fn short_clip_note_survives_completion_without_changing_requested_frames() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let expected = "Very short clips are useful for runtime checks; use at least 33 frames to assess Wan visual quality.";
    for frames in [5, 29, 33, 97] {
        let body = json!({"prompt":"coast","frames":frames});
        let request = normalize_request(body.clone(), &f.config).unwrap();
        assert_eq!(request["frames"], frames);
        let queued = jobs.submit(body).unwrap();
        let notes = if frames < 33 {
            json!([expected])
        } else {
            json!([])
        };
        assert_eq!(queued["notes"], notes);
        let completed = settled(&jobs, queued["id"].as_str().unwrap());
        assert_eq!(completed["status"], "completed");
        assert_eq!(completed["notes"], notes);
    }
    jobs.shutdown();
}
#[test]
fn config_supports_media_only_and_relative_paths() {
    let f = Fixture::new();
    let path = f.root.join("config.yaml");
    fs::write(&path,"models: []\nvideo:\n  python: runtime/venv/bin/python\n  worker: runtime/worker.py\n  model_dir: weights\n  output_dir: outputs\n").unwrap();
    let cfg = crate::RuntimeConfig::from_path(&path).unwrap();
    assert!(cfg.models.is_empty());
    let video = cfg.video.unwrap();
    assert_eq!(video.model, WAN_MODEL);
    assert_eq!(video.steps, 50);
    assert_eq!(video.guidance, 5.0);
    assert_eq!(video.output_dir, f.root.join("outputs"));
    assert!(crate::RuntimeConfig::from_yaml_str(
        "video:\n  python: p\n  worker: w\n  model_dir: m\n  output_dir: o\n  surprise: true\n"
    )
    .is_err());
}
#[test]
fn real_queue_persists_measured_output_and_video_only_discovery() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let id = jobs
        .submit(json!({"prompt":"coast","seed":4_000_000_000u64}))
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_owned();
    let job = settled(&jobs, &id);
    assert_eq!(job["status"], "completed");
    assert_eq!(job["output"]["seed"], 4_000_000_000u64);
    assert!(jobs.content(&id).unwrap().is_file());
    assert_eq!(
        jobs.models()["data"][0]["execution_backend"],
        "diffusers-rocm"
    );
    assert!(jobs.models()["data"][0].get("loaded").is_none());
    jobs.shutdown();
    drop(jobs);
    let restored = f.jobs();
    assert_eq!(restored.get(&id).unwrap()["status"], "completed");
    assert!(restored.content(&id).is_ok());
}
#[test]
fn cancellation_is_scoped_and_later_jobs_continue() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let first = submitted(&jobs, "wait");
    let second = submitted(&jobs, "next");
    assert_eq!(jobs.cancel(&first).unwrap()["status"], "cancelled");
    assert_eq!(settled(&jobs, &second)["status"], "completed");
    assert!(jobs.content(&first).is_err());
    assert_eq!(jobs.cancel(&second).unwrap()["status"], "completed");
}
#[test]
fn bounded_queue_and_shutdown_leave_no_running_records() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let first = submitted(&jobs, "wait");
    let deadline = Instant::now() + Duration::from_secs(2);
    while jobs.get(&first).unwrap()["status"] != "in_progress" {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }
    for _ in 1..MAX_ACTIVE {
        submitted(&jobs, "later");
    }
    assert!(matches!(
        jobs.submit(json!({"prompt":"overflow"})),
        Err(VideoError::Busy)
    ));
    jobs.shutdown();
    assert_eq!(jobs.get(&first).unwrap()["status"], "cancelled");
    assert!(jobs.submit(json!({"prompt":"after-stop"})).is_err());
}
#[test]
fn failure_does_not_poison_subsequent_jobs_or_allow_invalid_output() {
    let f = Fixture::new();
    let jobs = f.jobs();
    for prompt in ["error", "bad-metadata"] {
        let id = submitted(&jobs, prompt);
        assert_eq!(settled(&jobs, &id)["status"], "failed");
        assert!(jobs.content(&id).is_err());
    }
    let valid = submitted(&jobs, "valid");
    assert_eq!(settled(&jobs, &valid)["status"], "completed");
    assert!(jobs.content("../../outside").is_err());
}
#[cfg(unix)]
#[test]
fn generated_symlink_cannot_be_served_or_destroy_its_target() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let external = f.config.output_dir.join("external.mp4");
    fs::write(&external, b"0000ftypisomDATA").unwrap();
    let id = submitted(&jobs, "symlink");
    assert_eq!(settled(&jobs, &id)["status"], "failed");
    assert!(jobs.content(&id).is_err());
    assert!(external.is_file());
}
#[test]
fn invalid_state_is_preserved_and_two_servers_cannot_own_one_directory() {
    let f = Fixture::new();
    let jobs = f.jobs();
    assert!(VideoJobs::with_engine(
        f.config.clone(),
        Box::new(Fake {
            root: f.config.output_dir.clone()
        })
    )
    .is_err());
    jobs.shutdown();
    drop(jobs);
    fs::write(f.config.output_dir.join("jobs.json"), b"broken").unwrap();
    assert!(VideoJobs::with_engine(
        f.config.clone(),
        Box::new(Fake {
            root: f.config.output_dir.clone()
        })
    )
    .is_err());
    assert_eq!(
        fs::read(f.config.output_dir.join("jobs.json")).unwrap(),
        b"broken"
    );
}
#[test]
fn interrupted_records_fail_on_restart_instead_of_running_again() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let id = submitted(&jobs, "valid");
    settled(&jobs, &id);
    jobs.shutdown();
    drop(jobs);
    let path = f.config.output_dir.join("jobs.json");
    let mut state: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    state["jobs"][0]["status"] = json!("in_progress");
    state["jobs"][0]["output"] = Value::Null;
    fs::write(&path, serde_json::to_vec(&state).unwrap()).unwrap();
    let restored = f.jobs();
    let job = restored.get(&id).unwrap();
    assert_eq!(job["status"], "failed");
    assert!(job["error"]["message"]
        .as_str()
        .unwrap()
        .contains("restarted"));
}

#[test]
fn public_failures_redact_server_paths_including_saved_records() {
    struct Failing {
        detail: String,
    }
    impl VideoEngine for Failing {
        fn render(
            &mut self,
            _id: &str,
            _request: &Value,
            _cancel: &AtomicBool,
            _progress: &mut dyn FnMut(f64, &str),
        ) -> Result<VideoOutput> {
            bail!("{}", self.detail)
        }
    }
    let f = Fixture::new();
    let detail = format!(
        "Failure loading {} with {} and {} into {} for {WAN_MODEL}",
        f.config.model_dir.display(),
        f.config.python.display(),
        f.config.worker.display(),
        f.config.output_dir.display()
    );
    let jobs = VideoJobs::with_engine(
        f.config.clone(),
        Box::new(Failing {
            detail: detail.clone(),
        }),
    )
    .unwrap();
    let id = submitted(&jobs, "render");
    let job = settled(&jobs, &id);
    let message = job["error"]["message"].as_str().unwrap();
    assert!(!message.contains(f.root.to_str().unwrap()));
    assert!(message.contains("<server-path>"));
    assert!(message.contains(WAN_MODEL));
    jobs.shutdown();
    drop(jobs);
    // Even an earlier state file containing full local diagnostics is filtered on reads.
    let path = f.config.output_dir.join("jobs.json");
    let mut state: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    state["jobs"][0]["error"] = json!({"message":detail});
    fs::write(&path, serde_json::to_vec(&state).unwrap()).unwrap();
    let restored = f.jobs();
    let response = restored.get(&id).unwrap().to_string();
    assert!(!response.contains(f.root.to_str().unwrap()));
}

#[test]
fn retention_removes_only_expired_owned_outputs_after_successful_save() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let first = submitted(&jobs, "coast");
    settled(&jobs, &first);
    let outside = f.root.join("keep.txt");
    fs::write(&outside, b"keep").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        &outside,
        f.config.output_dir.join(&first).join("outside-link"),
    )
    .unwrap();
    let mut last = String::new();
    for _ in 0..HISTORY {
        last = submitted(&jobs, "coast");
        assert_eq!(settled(&jobs, &last)["status"], "completed");
    }
    assert!(jobs.get(&first).is_err());
    assert!(!f.config.output_dir.join(&first).exists());
    assert_eq!(fs::read(&outside).unwrap(), b"keep");
    assert!(jobs.content(&last).is_ok());
    let active = submitted(&jobs, "wait");
    let active_dir = f.config.output_dir.join(&active);
    fs::create_dir(&active_dir).unwrap();
    {
        let mut state = jobs.shared.state.lock().unwrap();
        save(&jobs.shared.config, &mut state).unwrap();
    }
    assert!(active_dir.exists());
    jobs.cancel(&active).unwrap();
    jobs.shutdown();
}

#[cfg(unix)]
#[test]
fn retention_unlinks_symlinks_and_rejects_other_queue_ids() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let outside = f.root.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("keep"), b"keep").unwrap();
    let id = "video_00000000000000000000000000000042";
    std::os::unix::fs::symlink(&outside, f.config.output_dir.join(id)).unwrap();
    remove_expired_output(&jobs.shared.config, id).unwrap();
    assert!(outside.join("keep").exists());
    assert!(fs::symlink_metadata(f.config.output_dir.join(id)).is_err());
    assert!(remove_expired_output(&jobs.shared.config, "../../outside").is_err());
    assert!(remove_expired_output(
        &jobs.shared.config,
        "audio_00000000000000000000000000000042"
    )
    .is_err());
    jobs.shutdown();
}

#[test]
fn failed_history_write_preserves_expired_records_and_files() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let first = submitted(&jobs, "coast");
    settled(&jobs, &first);
    jobs.shutdown();
    let mut state = jobs.shared.state.lock().unwrap();
    let template = state.jobs[&first].clone();
    for index in 0..HISTORY {
        let mut job = template.clone();
        job.id = format!("video_{:032x}", index);
        state.order.push_back(job.id.clone());
        state.jobs.insert(job.id.clone(), job);
    }
    fs::create_dir(jobs.shared.config.output_dir.join("jobs.json.tmp")).unwrap();
    assert!(save(&jobs.shared.config, &mut state).is_err());
    assert!(state.jobs.contains_key(&first));
    assert!(jobs
        .shared
        .config
        .output_dir
        .join(&first)
        .join("video.mp4")
        .exists());
}
