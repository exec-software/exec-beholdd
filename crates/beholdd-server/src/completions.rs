//! Raw text completions share Chat's admission, planning and cancellation.
//! The prompt and output are literal text, including any template or tool markup.

use super::stream::CompletionChunk;
use super::{
    generate_admitted, plan_admitted_request, response_id, runtime_finish_reason, stream_admitted,
    unix_timestamp, validate_request, ApiError, AppState, InferenceMetrics,
};
use axum::extract::{rejection::JsonRejection, Json, State};
use axum::response::{IntoResponse, Response};
use beholdd_runtime::Generation;
use serde::{Deserialize, Serialize};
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

#[derive(Serialize)]
struct TextChoice<'a> {
    index: usize,
    text: &'a str,
    logprobs: (),
    finish_reason: Option<&'static str>,
}

impl Completion {
    fn chunk<'a>(
        &'a self,
        text: &'a str,
        terminal: Option<&Generation>,
    ) -> CompletionChunk<'a, TextChoice<'a>> {
        CompletionChunk {
            id: &self.id,
            object: "text_completion",
            created: self.created,
            model: &self.model,
            choices: [TextChoice {
                index: 0,
                text,
                logprobs: (),
                finish_reason: terminal.map(|g| runtime_finish_reason(g.finish_reason)),
            }],
            usage: terminal.map(Into::into),
        }
    }

    fn record(&mut self, generation: &Generation) {
        if let Some(metrics) = &mut self.metrics {
            metrics.finish(
                generation,
                runtime_finish_reason(generation.finish_reason),
                0,
            );
        }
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
        completion.record(&generation);
        return Ok(Json(completion.chunk(&generation.text, Some(&generation))).into_response());
    }

    Ok(stream_admitted(
        permit,
        None,
        state.stream_stall_timeout,
        move |sender| {
            let mut control = || sender.check();
            let mut emit = |piece: &str| sender.send(completion.chunk(piece, None).into_event());
            match state
                .runtime
                .generate_controlled(plan, &mut control, &mut emit)
            {
                Ok(generation) => {
                    let terminal = completion.chunk("", Some(&generation)).into_event();
                    if sender.finish(terminal).is_ok() {
                        completion.record(&generation);
                    }
                }
                Err(error) => sender.error(ApiError::runtime(error)),
            }
        },
    ))
}
