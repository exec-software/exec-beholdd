//! Raw text completions share Chat's admission, planning and cancellation.
//! The prompt and output are literal text, including any template or tool markup.

use super::{
    generate_admitted, plan_admitted_request, response_id, runtime_finish_reason, send_done,
    send_stream_error, stream_admitted, unix_timestamp, validate_request, ApiError, AppState,
    InferenceMetrics,
};
use anyhow::anyhow;
use axum::extract::{rejection::JsonRejection, Json, State};
use axum::response::{sse::Event, IntoResponse, Response};
use beholdd_runtime::Generation;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CompletionRequest {
    model: String,
    prompt: String,
    temperature: Option<f64>,
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
}

struct Completion {
    id: String,
    created: u64,
    model: String,
    metrics: Option<InferenceMetrics>,
}

impl Completion {
    fn choice(&self, text: &str, finish: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "text": text, "logprobs": null, "finish_reason": finish}],
        })
    }

    fn finish(&mut self, generation: &Generation, text: &str) -> Value {
        let reason = runtime_finish_reason(generation.finish_reason);
        if let Some(metrics) = &mut self.metrics {
            metrics.finish(generation, reason, 0);
        }
        let mut response = self.choice(text, Some(reason));
        response["usage"] = json!({
            "prompt_tokens": generation.prompt_tokens,
            "completion_tokens": generation.completion_tokens,
            "total_tokens": generation.prompt_tokens.saturating_add(generation.completion_tokens),
        });
        response
    }
}

pub(super) async fn complete(
    State(state): State<AppState>,
    payload: Result<Json<CompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let request = payload.map_err(ApiError::json)?.0;
    validate_request(
        &state,
        &request.model,
        request.temperature,
        request.max_tokens,
    )?;
    if request.prompt.is_empty() {
        return Err(ApiError::invalid(
            "prompt must not be empty",
            Some("prompt"),
            "invalid_value",
        ));
    }
    let (plan, (), permit) = plan_admitted_request(
        Arc::clone(&state.runtime),
        state.admission,
        request.model.clone(),
        request.max_tokens,
        move |_, _, _| Ok((request.prompt, ())),
    )
    .await?;
    let id = response_id("cmpl");
    let created = unix_timestamp();
    let metrics = state
        .runtime
        .model_profile(&request.model)
        .and_then(|profile| {
            InferenceMetrics::new(
                profile,
                &id,
                created,
                &request.model,
                plan.prompt.len(),
                request.stream,
                0,
                0,
            )
        });
    let mut completion = Completion {
        id,
        created,
        model: request.model,
        metrics,
    };
    if !request.stream {
        let generation = generate_admitted(state.runtime, permit, plan).await?;
        return Ok(Json(completion.finish(&generation, &generation.text)).into_response());
    }

    Ok(stream_admitted(permit, None, move |sender| {
        let mut control = || {
            if sender.is_closed() {
                return Err(anyhow!("stream receiver disconnected"));
            }
            Ok(())
        };
        let mut emit = |piece: &str| {
            sender
                .blocking_send(Event::default().data(completion.choice(piece, None).to_string()))
                .map_err(|_| anyhow!("stream receiver disconnected"))
        };
        match state
            .runtime
            .generate_controlled(plan, &mut control, &mut emit)
        {
            Ok(generation) => {
                let terminal = completion.finish(&generation, "");
                let _ = sender.blocking_send(Event::default().data(terminal.to_string()));
                send_done(sender);
            }
            Err(error) => send_stream_error(sender, ApiError::runtime(error)),
        }
    }))
}
