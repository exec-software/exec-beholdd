use super::*;
use crate::video::VideoOutput;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    root: PathBuf,
    config: ImageConfig,
}
impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "beholdd-image-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        let config = ImageConfig {
            model: IMAGE_MODEL.into(),
            python: root.join("python"),
            worker: root.join("image_worker.py"),
            model_dir: root.join("weights"),
            output_dir: root.join("output"),
            steps: 9,
        };
        Self { root, config }
    }
    fn jobs(&self) -> Arc<ImageJobs> {
        ImageJobs::with_engine(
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
        progress(25.0, "generating");
        if request["prompt"] == "wait" {
            while !cancel.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(2));
            }
            bail!("cancelled");
        }
        let folder = self.root.join(id);
        fs::create_dir(&folder)?;
        let mut header = vec![0u8; 33];
        header[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        header[8..12].copy_from_slice(&13u32.to_be_bytes());
        header[12..16].copy_from_slice(b"IHDR");
        header[16..20].copy_from_slice(&(request["width"].as_u64().unwrap() as u32).to_be_bytes());
        header[20..24].copy_from_slice(&(request["height"].as_u64().unwrap() as u32).to_be_bytes());
        if request["prompt"] == "bad-file" {
            header[..8].fill(0);
        }
        fs::write(folder.join("image.png"), header)?;
        let mut output =
            json!({"width":request["width"],"height":request["height"],"seed":42,"format":"png"});
        if request["prompt"] == "bad-metadata" {
            output["width"] = json!(256);
        }
        Ok(VideoOutput {
            path: format!("{id}/image.png"),
            output,
            notes: Vec::new(),
        })
    }
}
fn settle(jobs: &ImageJobs, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let job = jobs.get(id).unwrap();
        if ["completed", "failed", "cancelled"].contains(&job["status"].as_str().unwrap()) {
            return job;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn image_contract_rejects_unsupported_edits_paths_and_unbounded_numbers() {
    let f = Fixture::new();
    let config = f.config.clone().into_media();
    let default = normalize_request(json!({"prompt":"  coast  "}), &config).unwrap();
    assert_eq!(
        default,
        json!({"prompt":"coast","width":1024,"height":1024,"steps":9})
    );
    for value in [
        json!({"prompt":"x","width":257}),
        json!({"prompt":"x","height":8192}),
        json!({"prompt":"x","seed":-1}),
        json!({"prompt":"x","steps":1}),
        json!({"prompt":"x","mask":"/tmp/mask"}),
        json!({"prompt":"x","guidance":7}),
        json!({"prompt":"x","model":"other"}),
        json!({"prompt":"x","width":true}),
    ] {
        assert!(normalize_request(value, &config).is_err());
    }
}

#[test]
fn image_lifecycle_persists_only_valid_completed_pngs() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let job = jobs.submit(json!({"prompt":"coast","seed":42})).unwrap();
    let id = job["id"].as_str().unwrap();
    assert!(id.starts_with("image_"));
    assert_eq!(settle(&jobs, id)["status"], "completed");
    assert!(jobs.content(id).unwrap().ends_with("image.png"));
    for prompt in ["bad-metadata", "bad-file"] {
        let invalid = jobs.submit(json!({"prompt":prompt})).unwrap();
        let invalid_id = invalid["id"].as_str().unwrap();
        assert_eq!(settle(&jobs, invalid_id)["status"], "failed");
        assert!(jobs.content(invalid_id).is_err());
    }
    jobs.shutdown();
    drop(jobs);
    let restored = f.jobs();
    assert_eq!(restored.get(id).unwrap()["status"], "completed");
    restored.shutdown();
}

#[test]
fn image_cancel_is_scoped_and_does_not_poison_next_job() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let first = jobs.submit(json!({"prompt":"wait"})).unwrap();
    let second = jobs.submit(json!({"prompt":"coast"})).unwrap();
    let id = first["id"].as_str().unwrap();
    assert_eq!(jobs.cancel(id).unwrap()["status"], "cancelled");
    assert_eq!(
        settle(&jobs, second["id"].as_str().unwrap())["status"],
        "completed"
    );
    assert!(jobs.content(id).is_err());
    jobs.shutdown();
}

#[test]
fn image_and_video_configuration_are_not_interchangeable() {
    let f = Fixture::new();
    let config = f.config.clone().into_media();
    assert!(config.validate().is_err());
    assert!(config.validate_media().is_ok());
    let mut invalid = f.config.clone();
    invalid.model = crate::video::WAN_MODEL.into();
    assert!(invalid.validate().is_err());
    let jobs = f.jobs();
    assert_eq!(
        jobs.models()["data"][0]["capabilities"],
        json!(["image_generation"])
    );
    assert_eq!(jobs.models()["data"][0]["defaults"]["steps"], 9);
    jobs.shutdown();
}

#[cfg(unix)]
#[test]
fn image_content_rejects_symlink_and_traversal() {
    let f = Fixture::new();
    let jobs = f.jobs();
    let job = jobs.submit(json!({"prompt":"coast"})).unwrap();
    let id = job["id"].as_str().unwrap();
    settle(&jobs, id);
    let path = jobs.content(id).unwrap();
    fs::remove_file(&path).unwrap();
    let outside = f.root.join("private.png");
    fs::write(&outside, b"private").unwrap();
    std::os::unix::fs::symlink(outside, path).unwrap();
    assert!(jobs.content(id).is_err());
    assert!(jobs.content("../../private.png").is_err());
    jobs.shutdown();
}
