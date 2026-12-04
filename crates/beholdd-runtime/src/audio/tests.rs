use super::*;
fn config(model: &str) -> VideoConfig {
    AudioModelConfig {
        model: model.into(),
        python: "python".into(),
        worker: "worker.py".into(),
        model_dir: "model".into(),
        output_dir: "output".into(),
    }
    .media()
}
#[test]
fn rejects_cross_kind_fields_paths_and_unbounded_values() {
    for model in [MUSIC_MODEL, EFFECTS_MODEL, SPEECH_MODEL] {
        let mut value = json!({"model":model,"kind":kind_for(model),"prompt":"  test  "});
        assert_eq!(
            normalize_request(value.clone(), &config(model)).unwrap()["prompt"],
            "test"
        );
        for (field, bad) in [
            ("kind", json!("video")),
            ("model", json!("unknown")),
            ("prompt", json!(" ")),
            ("output_dir", json!("/etc")),
            ("voice", json!("../../secret")),
            ("seconds", json!(999)),
            ("steps", json!(false)),
            ("seed", json!(-1)),
        ] {
            let old = value.get(field).cloned();
            value[field] = bad;
            assert!(
                normalize_request(value.clone(), &config(model)).is_err(),
                "{model} {field}"
            );
            if let Some(old) = old {
                value[field] = old;
            } else {
                value.as_object_mut().unwrap().remove(field);
            }
        }
    }
    assert!(normalize_request(
        json!({"model":EFFECTS_MODEL,"kind":"effects","prompt":"rain","lyrics":"sing"}),
        &config(EFFECTS_MODEL)
    )
    .is_err());
    assert!(normalize_request(
        json!({"model":SPEECH_MODEL,"kind":"speech","prompt":"hello","seconds":10}),
        &config(SPEECH_MODEL)
    )
    .is_err());
}
#[test]
fn models_are_independent_and_configuration_is_bounded() {
    for model in [MUSIC_MODEL, EFFECTS_MODEL, SPEECH_MODEL] {
        assert!(config(model).validate_media().is_ok());
        assert!(config(model).validate().is_err());
    }
    assert!(AudioConfig { models: vec![] }.validate().is_err());
    assert!(config("unknown").validate_media().is_err());
}
#[test]
fn output_requires_finite_bounded_pcm_metadata() {
    let good = json!({"seconds":1.0,"sample_rate":48000,"channels":2,"seed":42,"format":"wav"});
    assert!(validate_output(&good).is_ok());
    for (key, bad) in [
        ("seconds", json!(0)),
        ("sample_rate", json!(0)),
        ("channels", json!(8)),
        ("seed", json!(-1)),
        ("format", json!("mp3")),
    ] {
        let mut value = good.clone();
        value[key] = bad;
        assert!(validate_output(&value).is_err());
    }
}

use crate::video::VideoOutput;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
struct Fake(PathBuf);
impl VideoEngine for Fake {
    fn render(
        &mut self,
        id: &str,
        request: &Value,
        cancel: &AtomicBool,
        _: &mut dyn FnMut(f64, &str),
    ) -> Result<VideoOutput> {
        if request["prompt"] == "wait" {
            while !cancel.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            bail!("cancelled");
        }
        let folder = self.0.join(id);
        fs::create_dir(&folder)?;
        let mut bytes = vec![0u8; 44 + 480];
        bytes[..4].copy_from_slice(b"RIFF");
        bytes[4..8].copy_from_slice(&516u32.to_le_bytes());
        bytes[8..12].copy_from_slice(b"WAVE");
        bytes[12..16].copy_from_slice(b"fmt ");
        bytes[16..20].copy_from_slice(&16u32.to_le_bytes());
        bytes[20..22].copy_from_slice(&1u16.to_le_bytes());
        bytes[22..24].copy_from_slice(&1u16.to_le_bytes());
        bytes[24..28].copy_from_slice(&24000u32.to_le_bytes());
        bytes[28..32].copy_from_slice(&48000u32.to_le_bytes());
        bytes[32..34].copy_from_slice(&2u16.to_le_bytes());
        bytes[34..36].copy_from_slice(&16u16.to_le_bytes());
        bytes[36..40].copy_from_slice(b"data");
        bytes[40..44].copy_from_slice(&480u32.to_le_bytes());
        if request["prompt"] == "bad-file" {
            bytes[8] = 0;
        }
        fs::write(folder.join("audio.wav"), bytes)?;
        Ok(VideoOutput {
            path: format!("{id}/audio.wav"),
            output: json!({"seconds":0.01,"sample_rate":24000,"channels":1,"seed":42,"format":"wav"}),
            notes: vec![],
        })
    }
}
fn settled(jobs: &AudioJobs, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let job = jobs.get(id).unwrap();
        if ["completed", "failed", "cancelled"].contains(&job["status"].as_str().unwrap()) {
            return job;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
}
#[test]
fn durable_audio_jobs_cancel_recover_and_reject_malformed_content() {
    let root = std::env::temp_dir().join(format!("beholdd-audio-lifecycle-{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let config = AudioModelConfig {
        model: SPEECH_MODEL.into(),
        python: root.join("python"),
        worker: root.join("worker"),
        model_dir: root.join("model"),
        output_dir: root.join("output"),
    };
    let make = || {
        AudioJobs::with_engine(config.clone(), Box::new(Fake(config.output_dir.clone()))).unwrap()
    };
    let jobs = make();
    let submit = |prompt| json!({"model":SPEECH_MODEL,"kind":"speech","prompt":prompt});
    let waiting = jobs.submit(submit("wait")).unwrap();
    let waiting = waiting["id"].as_str().unwrap();
    assert_eq!(jobs.cancel(waiting).unwrap()["status"], "cancelled");
    let good = jobs.submit(submit("hello")).unwrap();
    let id = good["id"].as_str().unwrap();
    assert!(id.starts_with("audio_"));
    assert_eq!(settled(&jobs, id)["status"], "completed");
    assert!(jobs.content(id).is_ok());
    assert!(jobs.content(waiting).is_err());
    let bad = jobs.submit(submit("bad-file")).unwrap();
    assert_eq!(
        settled(&jobs, bad["id"].as_str().unwrap())["status"],
        "failed"
    );
    assert!(jobs.content("../../etc/passwd").is_err());
    jobs.shutdown();
    drop(jobs);
    let restored = make();
    assert_eq!(restored.get(id).unwrap()["status"], "completed");
    assert!(restored.content(id).is_ok());
    #[cfg(unix)]
    {
        let path = restored.content(id).unwrap();
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink("/etc/passwd", path).unwrap();
        assert!(restored.content(id).is_err());
    }
    restored.shutdown();
    drop(restored);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn completion_must_match_model_format_requested_duration_and_seed() {
    let request = json!({"kind":"music","seconds":10.125,"seed":42});
    let good = json!({"seconds":10.125,"sample_rate":48000,"channels":2,"seed":42,"format":"wav"});
    assert!(validate_request_output(&request, &good).is_ok());
    for (key, bad) in [
        ("seconds", json!(10)),
        ("sample_rate", json!(44100)),
        ("channels", json!(1)),
        ("seed", json!(43)),
    ] {
        let mut output = good.clone();
        output[key] = bad;
        assert!(validate_request_output(&request, &output).is_err(), "{key}");
    }
}

#[test]
fn music_preserves_fractional_tempo() {
    let request = json!({"model":MUSIC_MODEL,"kind":"music","prompt":"jazz","bpm":120.5});
    assert_eq!(
        normalize_request(request, &config(MUSIC_MODEL)).unwrap()["bpm"],
        120.5
    );
}
