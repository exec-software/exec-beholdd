//! A connected client can stall without ever dropping the SSE response.
use super::*;
use crate::{router_with_state, AppState, STREAM_QUEUE};
use std::path::PathBuf;
use tokio::time::timeout;

struct StallRuntime {
    normal: FakeRuntime,
    first: AtomicBool,
    stall_at_finish: bool,
    cleaning: Notify,
    release: Arc<(Mutex<bool>, Condvar)>,
    journal: PathBuf,
}

impl InferenceRuntime for StallRuntime {
    fn models(&self) -> anyhow::Result<Vec<ModelInfo>> {
        self.normal.models()
    }

    fn model_profile(&self, _: &str) -> Option<beholdd_runtime::ModelProfile> {
        Some(beholdd_runtime::ModelProfile {
            display_name: "Stall fixture".into(),
            context_bytes: 1024,
            max_output_bytes: 512,
            checkpoint_sha256: "b".repeat(64),
            metrics_path: Some(self.journal.clone()),
        })
    }

    fn generate(
        &self,
        request: GenerateRequest,
        on_text: &mut (dyn FnMut(&str) -> anyhow::Result<()> + Send),
    ) -> anyhow::Result<Generation> {
        if !self.first.swap(false, Ordering::AcqRel) {
            return self.normal.generate(request, on_text);
        }
        if self.stall_at_finish {
            // Leave exactly one slot: the terminal usage event fits on its own,
            // but a complete terminal + [DONE] pair does not.
            let chunks = ["part"; STREAM_QUEUE - 1];
            return FakeRuntime::new(&chunks.concat(), &chunks).generate(request, on_text);
        }
        // Chat already has a role event; raw completions start with an empty queue.
        for _ in 0..=STREAM_QUEUE {
            if let Err(error) = on_text("part") {
                self.cleaning.notify_one();
                let (lock, ready) = &*self.release;
                let (released, _) = ready
                    .wait_timeout_while(lock.lock().unwrap(), Duration::from_secs(5), |open| !*open)
                    .unwrap();
                assert!(*released, "test did not release synthetic model cleanup");
                return Err(error);
            }
        }
        panic!("an unpolled response accepted more events than its queue holds");
    }
}

async fn stalled_stream(path: &str, mut payload: Value, stall_at_finish: bool) {
    let dir = std::env::temp_dir().join(crate::next_response_id());
    std::fs::create_dir(&dir).unwrap();
    let runtime = Arc::new(StallRuntime {
        normal: FakeRuntime::new("ok", &["ok"]),
        first: AtomicBool::new(true),
        stall_at_finish,
        cleaning: Notify::new(),
        release: Arc::new((Mutex::new(false), Condvar::new())),
        journal: dir.join("metrics.jsonl"),
    });
    let _release_on_failure = OpenGateOnDrop(runtime.release.clone());
    let mut state = AppState::new(runtime.clone());
    state.stream_stall_timeout = Duration::from_millis(25);
    let app = router_with_state(state);
    payload["stream"] = json!(true);
    let stalled = app
        .clone()
        .oneshot(request(Method::POST, path, payload.clone()))
        .await
        .unwrap();
    assert_eq!(stalled.status(), StatusCode::OK);
    assert!(stalled.headers()[header::CONTENT_TYPE]
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));

    // Neither poll nor drop the body. Only a full-queue timeout can interrupt
    // generation here, and cancellation must not release the permit early.
    if !stall_at_finish {
        runtime.cleaning.notified().await;
        let unload = app
            .clone()
            .oneshot(request(
                Method::POST,
                "/v1/models/qwen-test/unload",
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(unload.status(), StatusCode::CONFLICT);
        open_gate(&runtime.release);
    }

    // A second request must complete even though the first body's queue is
    // still stalled. In particular the error path cannot block trying to report it.
    payload["stream"] = json!(false);
    let next = app
        .oneshot(request(Method::POST, path, payload))
        .await
        .unwrap();
    assert_eq!(next.status(), StatusCode::OK);
    assert_eq!(body_json(next).await["choices"][0]["finish_reason"], "stop");
    let wire = body_text(stalled).await;
    assert!(wire.contains("part"));
    assert!(!wire.contains("[DONE]"));
    assert!(!wire.contains("\"usage\""));
    if stall_at_finish {
        assert_eq!(wire.matches("part").count(), STREAM_QUEUE - 1);
    }
    for data in wire.lines().filter_map(|line| line.strip_prefix("data: ")) {
        let event: Value = serde_json::from_str(data).unwrap();
        assert!(event["choices"][0]["finish_reason"].is_null());
    }

    let log = std::fs::read_to_string(&runtime.journal).unwrap();
    std::fs::remove_file(&runtime.journal).unwrap();
    std::fs::remove_dir(dir).unwrap();
    let records: Vec<Value> = log
        .lines()
        .map(|row| serde_json::from_str(row).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    let failed = records.iter().find(|row| row["streaming"] == true).unwrap();
    assert_eq!(failed["status"], "failed_or_cancelled");
    assert!(failed.get("finish_reason").is_none());
    assert!(records
        .iter()
        .any(|row| row["streaming"] == false && row["status"] == "completed"));
}

#[tokio::test]
async fn unpolled_chat_stream_cancels_and_releases_admission_after_cleanup() {
    timeout(
        Duration::from_secs(3),
        stalled_stream("/v1/chat/completions", completion_request(json!({})), false),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn unpolled_raw_stream_cancels_and_releases_admission_after_cleanup() {
    timeout(
        Duration::from_secs(3),
        stalled_stream(
            "/v1/completions",
            json!({"model": "qwen-test", "prompt": "hello"}),
            false,
        ),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn successful_generation_with_no_room_for_done_is_not_recorded_as_delivered() {
    timeout(
        Duration::from_secs(3),
        stalled_stream(
            "/v1/completions",
            json!({"model": "qwen-test", "prompt": "hello"}),
            true,
        ),
    )
    .await
    .unwrap();
}
