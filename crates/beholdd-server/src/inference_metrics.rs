use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use beholdd_runtime::{Generation, ModelProfile};
use serde_json::{json, Value};

use crate::protocol::{ChatMessage, Role};

static APPEND_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct InferenceMetrics {
    path: PathBuf,
    started: Instant,
    record: Value,
    finished: bool,
}

impl InferenceMetrics {
    pub(crate) fn new(
        profile: ModelProfile,
        request_id: &str,
        created: u64,
        model: &str,
        prompt_bytes: usize,
        streaming: bool,
        messages: &[ChatMessage],
        offered_tools: usize,
    ) -> Option<Self> {
        Some(Self {
            path: profile.metrics_path?,
            started: Instant::now(),
            record: json!({
                "request_id": request_id,
                "created_unix": created,
                "model": model,
                "checkpoint_sha256": profile.checkpoint_sha256,
                "rendered_prompt_bytes": prompt_bytes,
                "offered_tools": offered_tools,
                "tool_results": messages.iter().filter(|message| message.role == Role::Tool).count(),
                "streaming": streaming,
            }),
            finished: false,
        })
    }

    pub(crate) fn finish(
        &mut self,
        generation: &Generation,
        finish_reason: &str,
        tool_calls: usize,
    ) {
        self.record["status"] = json!("completed");
        self.record["prompt_bytes"] = json!(generation.prompt_tokens);
        self.record["dropped_prompt_bytes"] = json!(self.record["rendered_prompt_bytes"]
            .as_u64()
            .unwrap_or_default()
            .saturating_sub(generation.prompt_tokens as u64));
        self.record["generated_bytes"] = json!(generation.completion_tokens);
        self.record["finish_reason"] = json!(finish_reason);
        self.record["generated_tool_calls"] = json!(tool_calls);
        self.finished = true;
    }
}

impl Drop for InferenceMetrics {
    fn drop(&mut self) {
        if !self.finished {
            self.record["status"] = json!("failed_or_cancelled");
        }
        self.record["elapsed_ms"] = json!(self.started.elapsed().as_millis() as u64);
        let mut line = self.record.to_string();
        line.push('\n');
        let mut options = OpenOptions::new();
        options.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let _lock = APPEND_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Err(error) = options
            .open(&self.path)
            .and_then(|mut file| file.write_all(line.as_bytes()))
        {
            eprintln!("could not append inference metrics: {error}");
        }
    }
}
