//! OpenAI-compatible HTTP for the beholdd runtime.
//!
//! This crate owns HTTP and checkpoint-selected chat and tool translation.
//! Inference stays behind [`beholdd_runtime::InferenceRuntime`], which also makes
//! every route testable without loading a model.
//!
//! The default `managed-workers` feature adds audio, image and video job routes.
//! Disable default features for a server with only the core inference APIs.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

#[cfg(feature = "managed-workers")]
mod audio;
mod completions;
mod embeddings;
#[cfg(feature = "managed-workers")]
mod image;
mod inference_metrics;
mod protocol;
#[cfg(feature = "managed-workers")]
mod video;
mod vision;

#[cfg(test)]
mod tests;

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context};
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{Json, Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
#[cfg(feature = "managed-workers")]
use beholdd_runtime::{audio::AudioJobs, image::ImageJobs, video::VideoJobs};
use beholdd_runtime::{
    EmbeddingError, FinishReason as RuntimeFinishReason, GenerateRequest, Generation,
    InferenceRuntime, ModelCapabilities, ModelCompatibility, ModelTask, RequestError, UnloadError,
};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use inference_metrics::InferenceMetrics;
use protocol::{
    normalize_message_content, prepare_chat, render_byte_prompt, translate_output_for_dialect,
    ChatRequest, OutputDialect, ProtocolError, Role, ToolDefinition, TranslatedOutput,
    DEFAULT_MAX_TOKENS, MAX_TOKENS,
};

static REQUEST_ID: AtomicU64 = AtomicU64::new(1);
const STREAM_QUEUE: usize = 32;
const TOOL_MARKERS: &[&str] = &[
    "<tool_call",
    "</tool_call",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
];

#[derive(Clone)]
struct AppState {
    runtime: Arc<dyn InferenceRuntime>,
    admission: Arc<Semaphore>,
    uploads: Arc<Semaphore>,
    #[cfg(feature = "managed-workers")]
    video: Option<Arc<VideoJobs>>,
    #[cfg(feature = "managed-workers")]
    image: Option<Arc<ImageJobs>>,
    #[cfg(feature = "managed-workers")]
    audio: Option<Arc<AudioJobs>>,
}

impl AppState {
    fn new(runtime: Arc<dyn InferenceRuntime>) -> Self {
        Self {
            runtime,
            admission: Arc::new(Semaphore::new(1)),
            uploads: Arc::new(Semaphore::new(2)),
            #[cfg(feature = "managed-workers")]
            video: None,
            #[cfg(feature = "managed-workers")]
            image: None,
            #[cfg(feature = "managed-workers")]
            audio: None,
        }
    }

    #[cfg(feature = "managed-workers")]
    fn with_workers(
        runtime: Arc<dyn InferenceRuntime>,
        video: Option<Arc<VideoJobs>>,
        image: Option<Arc<ImageJobs>>,
        audio: Option<Arc<AudioJobs>>,
    ) -> Self {
        Self {
            video,
            image,
            audio,
            ..Self::new(runtime)
        }
    }
}

/// Build the OpenAI-compatible application around an inference runtime.
pub fn router(runtime: Arc<dyn InferenceRuntime>) -> Router {
    router_with_state(AppState::new(runtime))
}

/// Build HTTP with an optional, separately configured video job runtime.
///
/// Video models have their own discovery route and never enter the chat model list.
#[cfg(feature = "managed-workers")]
pub fn router_with_video(
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
) -> Router {
    router_with_media(runtime, video, None)
}

/// Build HTTP with separately configured video and image job runtimes.
#[cfg(feature = "managed-workers")]
pub fn router_with_media(
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
    image: Option<Arc<ImageJobs>>,
) -> Router {
    router_with_audio(runtime, video, image, None)
}

/// Build HTTP with owned audio, image and video queues.
#[cfg(feature = "managed-workers")]
pub fn router_with_audio(
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
    image: Option<Arc<ImageJobs>>,
    audio: Option<Arc<AudioJobs>>,
) -> Router {
    router_with_state(AppState::with_workers(runtime, video, image, audio))
}

fn router_with_state(state: AppState) -> Router {
    let chat = if state.runtime.vision_configured(None) {
        post(vision::chat).layer(axum::extract::DefaultBodyLimit::max(vision::BODY_LIMIT))
    } else {
        post(chat_completions)
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/beholdd/info", get(runtime_info))
        .route("/v1/models", get(models))
        .route("/v1/models/:id/unload", post(unload_model))
        .route("/v1/completions", post(completions::complete))
        .route("/v1/embeddings", post(embeddings::embed))
        .route("/v1/chat/completions", chat);
    #[cfg(feature = "managed-workers")]
    let app = app
        .merge(video::routes())
        .merge(image::routes())
        .merge(audio::routes());
    app.with_state(state)
}

/// Serve the OpenAI-compatible application on an already-bound listener.
pub async fn serve(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
) -> anyhow::Result<()> {
    serve_with_shutdown(listener, runtime, std::future::pending()).await
}

/// Serve HTTP with video jobs whose lifecycle remains owned by the caller.
#[cfg(feature = "managed-workers")]
pub async fn serve_with_video(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
) -> anyhow::Result<()> {
    serve_with_media(listener, runtime, video, None).await
}

/// Serve HTTP while the caller owns both media queues and their shutdown.
#[cfg(feature = "managed-workers")]
pub async fn serve_with_media(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
    image: Option<Arc<ImageJobs>>,
) -> anyhow::Result<()> {
    serve_with_audio(listener, runtime, video, image, None).await
}

/// Serve all configured media architectures.
#[cfg(feature = "managed-workers")]
pub async fn serve_with_audio(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
    image: Option<Arc<ImageJobs>>,
    audio: Option<Arc<AudioJobs>>,
) -> anyhow::Result<()> {
    serve_with_audio_and_shutdown(
        listener,
        runtime,
        video,
        image,
        audio,
        std::future::pending(),
    )
    .await
}

/// Serve until `shutdown` resolves, then finish admitted requests before returning.
pub async fn serve_with_shutdown(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    serve_with_state(listener, AppState::new(runtime), shutdown).await
}

/// Drain admitted HTTP work before the caller shuts down its media workers.
#[cfg(feature = "managed-workers")]
pub async fn serve_with_audio_and_shutdown(
    listener: TcpListener,
    runtime: Arc<dyn InferenceRuntime>,
    video: Option<Arc<VideoJobs>>,
    image: Option<Arc<ImageJobs>>,
    audio: Option<Arc<AudioJobs>>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let state = AppState::with_workers(runtime, video, image, audio);
    serve_with_state(listener, state, shutdown).await
}

async fn serve_with_state(
    listener: TcpListener,
    state: AppState,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    let admission = Arc::clone(&state.admission);
    let app = router_with_state(state);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .context("beholdd HTTP server stopped unexpectedly");
    // A disconnected handler can leave detached planning/generation work. Its
    // permit stays in that blocking worker; wait for it even when Axum failed.
    let _finished = admission
        .acquire_owned()
        .await
        .context("waiting for admitted HTTP work during shutdown")?;
    result
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn runtime_info(State(state): State<AppState>) -> Json<Value> {
    let descriptor = state.runtime.descriptor();
    // Keep the discovery schema stable even when media routes are compiled out.
    #[cfg(feature = "managed-workers")]
    let (audio, image, video) = (
        state.audio.as_ref().map(|jobs| jobs.descriptor()),
        state.image.as_ref().map(|jobs| jobs.descriptor()),
        state.video.as_ref().map(|jobs| jobs.descriptor()),
    );
    #[cfg(not(feature = "managed-workers"))]
    let (audio, image, video) = (None, None, None);
    let disabled = || json!({"enabled": false});
    Json(json!({
        "schema_version": 1,
        "service": "beholdd",
        "generation": 2,
        "runtime": descriptor.runtime,
        "execution_backends": descriptor.execution_backends,
        "architectures": descriptor.architectures,
        "model_formats": descriptor.model_formats,
        "operations": descriptor.operations,
        "audio": audio.unwrap_or_else(disabled),
        "image": image.unwrap_or_else(disabled),
        "video": video.unwrap_or_else(disabled),
    }))
}

async fn unload_model(
    State(state): State<AppState>,
    path: Result<Path<String>, PathRejection>,
) -> Result<Json<Value>, ApiError> {
    let Path(model) =
        path.map_err(|error| ApiError::invalid(error.body_text(), Some("model"), "invalid_model"))?;
    // Unlike inference, unload is never queued behind a request: a delayed management
    // action must not remove the model immediately after a user's active turn completes.
    let permit = state
        .admission
        .try_acquire_owned()
        .map_err(|error| match error {
            tokio::sync::TryAcquireError::NoPermits => ApiError::unload(UnloadError::Busy),
            tokio::sync::TryAcquireError::Closed => ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "model management admission is unavailable",
                "server_error",
                None,
                "admission_closed",
            ),
        })?;
    let runtime = state.runtime;
    let unloaded_id = tokio::task::spawn_blocking(move || {
        // Keep the permit in blocking work if the HTTP caller disconnects during cleanup.
        let _permit = permit;
        runtime.unload(&model)?;
        Ok::<_, UnloadError>(model)
    })
    .await
    .map_err(ApiError::join)?
    .map_err(ApiError::unload)?;
    Ok(Json(json!({"id": unloaded_id, "loaded": false})))
}

async fn models(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let models = state.runtime.models().map_err(ApiError::runtime)?;
    let data = models
        .into_iter()
        .map(|model| {
            let execution_limits = state
                .runtime
                .execution_limits(&model.id)
                .map_err(ApiError::runtime)?;
            let (compatibility, capabilities) = match model.compatibility {
                ModelCompatibility::Unverified => ("unverified", Vec::new()),
                ModelCompatibility::Compatible(ModelCapabilities::CompletionOnly) => {
                    ("compatible", vec!["completion"])
                }
                ModelCompatibility::Compatible(ModelCapabilities::CompletionAndVision) => {
                    ("compatible", vec!["completion", "vision"])
                }
                ModelCompatibility::Compatible(ModelCapabilities::EmbeddingOnly) => {
                    ("compatible", vec!["embedding"])
                }
            };
            let mut entry = json!({
                "id": model.id,
                "object": "model",
                "created": 0,
                "owned_by": "beholdd",
                "loaded": model.loaded,
                "compatibility": compatibility,
                "capabilities": capabilities,
                "execution_limits": execution_limits,
            });
            if let Some(backend) = state.runtime.configured_backend(&model.id) {
                entry["execution_backend"] = json!(backend);
            }
            // The configured task is known before the first successful bind.
            if state.runtime.model_task(&model.id) == ModelTask::Embedding {
                entry["task"] = json!("embedding");
            }
            if let Some(profile) = state.runtime.model_profile(&model.id) {
                entry["display_name"] = json!(profile.display_name);
                entry["context_length"] = json!(profile.context_bytes);
                entry["tokenizer_unit"] = json!("byte");
                entry["max_output_bytes"] = json!(profile.max_output_bytes);
                entry["checkpoint_sha256"] = json!(profile.checkpoint_sha256);
            }
            Ok(entry)
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    Ok(Json(json!({"object": "list", "data": data})))
}

async fn chat_completions(
    State(state): State<AppState>,
    payload: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let mut request = payload.map_err(ApiError::json)?.0;
    validate_request(
        &state,
        &request.model,
        request.temperature,
        request.max_tokens,
    )?;
    normalize_message_content(&mut request.messages, &request.model)
        .map_err(ApiError::request_protocol)?;
    if state.runtime.vision_configured(Some(&request.model))
        && request.messages.iter().any(|message| {
            message
                .content
                .as_ref()
                .and_then(Value::as_str)
                .is_some_and(beholdd_runtime::vision::contains_media_control)
        })
    {
        return Err(ApiError::invalid(
            "text turns cannot contain reserved media delimiters",
            Some("messages"),
            "unsupported_content_type",
        ));
    }
    let tools = request.tools.unwrap_or_default();
    let profile = state.runtime.model_profile(&request.model);
    let tool_results = request
        .messages
        .iter()
        .filter(|message| message.role == Role::Tool)
        .count();
    let prompt_tools = tools.clone();
    let (generation, output_dialect, permit) = plan_admitted_request(
        Arc::clone(&state.runtime),
        state.admission,
        request.model.clone(),
        request.max_tokens,
        move |runtime, model, control| {
            if runtime.model_profile(model).is_some() {
                if request.enable_thinking.is_some() || request.preserve_thinking.is_some() {
                    return Err(ApiError::invalid(
                        "thinking options are unsupported for byte models",
                        None,
                        "unsupported_value",
                    ));
                }
                Ok((
                    render_byte_prompt(&request.messages, &prompt_tools)
                        .map_err(ApiError::request_protocol)?,
                    OutputDialect::CoderXml,
                ))
            } else {
                let template = runtime
                    .chat_template_controlled(model, control)
                    .map_err(ApiError::runtime)?;
                control().map_err(ApiError::runtime)?;
                prepare_chat(
                    &request.messages,
                    &prompt_tools,
                    &template,
                    request.enable_thinking,
                    request.preserve_thinking,
                )
                .map_err(ApiError::request_protocol)
            }
        },
    )
    .await?;
    let generation_request = PreparedRequest {
        generation,
        output_dialect,
    };
    let response_id = next_response_id();
    let created = unix_timestamp();
    let metrics = profile.and_then(|profile| {
        InferenceMetrics::new(
            profile,
            &response_id,
            created,
            &request.model,
            generation_request.generation.prompt.len(),
            request.stream,
            tool_results,
            tools.len(),
        )
    });

    if request.stream {
        Ok(streaming_response(
            state.runtime,
            permit,
            generation_request,
            request.model,
            tools,
            response_id,
            created,
            metrics,
        ))
    } else {
        nonstream_response(
            state.runtime,
            permit,
            generation_request,
            request.model,
            tools,
            response_id,
            created,
            metrics,
        )
        .await
    }
}

struct PreparedRequest {
    generation: GenerateRequest,
    // Keep parsing bound to the exact template used for this admitted prompt.
    output_dialect: OutputDialect,
}

// Both routes hold the same permit from preflight through the last native
// callback. Only Chat resolves a checkpoint template and output dialect.
async fn plan_admitted_request<D: Send + 'static>(
    runtime: Arc<dyn InferenceRuntime>,
    admission: Arc<Semaphore>,
    model: String,
    max_new_tokens: Option<usize>,
    prepare_prompt: impl FnOnce(
            &dyn InferenceRuntime,
            &str,
            &mut (dyn FnMut() -> anyhow::Result<()> + Send),
        ) -> Result<(String, D), ApiError>
        + Send
        + 'static,
) -> Result<(GenerateRequest, D, OwnedSemaphorePermit), ApiError> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_on_drop = CancelOnDrop::new(Arc::clone(&cancelled));
    // Queue without occupying a blocking worker. Once admitted, the same permit
    // belongs to planning and generation, even if the HTTP future disappears.
    let permit = admission
        .acquire_owned()
        .await
        .map_err(ApiError::admission)?;
    let worker = tokio::task::spawn_blocking(move || {
        let mut control = || -> anyhow::Result<()> {
            if cancelled.load(Ordering::Acquire) {
                Err(anyhow!(
                    "request was cancelled by the client during planning"
                ))
            } else {
                Ok(())
            }
        };
        control().map_err(ApiError::runtime)?;
        // Preserve refusal of an impossible explicit output limit before any
        // checkpoint metadata. Only the actual rendered prompt can resolve omission.
        if let Some(explicit) = max_new_tokens {
            runtime
                .execution_limits(&model)
                .map_err(ApiError::runtime)?
                .resolve(1, Some(explicit), DEFAULT_MAX_TOKENS)
                .map_err(|error| ApiError::runtime(error.into()))?;
        }
        let (prompt, dialect) = prepare_prompt(runtime.as_ref(), &model, &mut control)?;
        control().map_err(ApiError::runtime)?;
        let request = runtime
            .plan_request_controlled(
                &model,
                &prompt,
                max_new_tokens,
                DEFAULT_MAX_TOKENS,
                &mut control,
            )
            .map_err(ApiError::runtime)?;
        control().map_err(ApiError::runtime)?;
        Ok::<_, ApiError>((request, dialect, permit))
    })
    .await;
    cancel_on_drop.disarm();
    worker.map_err(ApiError::join)?
}

fn validate_model_task(state: &AppState, model: &str, task: ModelTask) -> Result<(), ApiError> {
    if model.trim().is_empty() {
        return Err(ApiError::invalid(
            "model must not be empty",
            Some("model"),
            "invalid_model",
        ));
    }
    let models = state.runtime.models().map_err(ApiError::runtime)?;
    if !models.into_iter().any(|entry| entry.id == model) {
        return Err(ApiError::new(
            StatusCode::NOT_FOUND,
            format!("model {:?} was not found", model),
            "invalid_request_error",
            Some("model"),
            "model_not_found",
        ));
    }
    if state.runtime.model_task(model) != task {
        return Err(ApiError::runtime(EmbeddingError::WrongTask.into()));
    }
    Ok(())
}

fn validate_request(
    state: &AppState,
    model: &str,
    temperature: Option<f64>,
    max_tokens: Option<usize>,
) -> Result<(), ApiError> {
    validate_model_task(state, model, ModelTask::Completion)?;
    if temperature.is_some_and(|temperature| temperature != 0.0) {
        return Err(ApiError::invalid(
            "temperature is unsupported; omit it or set it to 0",
            Some("temperature"),
            "unsupported_value",
        ));
    }
    if let Some(max_tokens) = max_tokens {
        if max_tokens == 0 || max_tokens > MAX_TOKENS {
            return Err(ApiError::invalid(
                format!("max_tokens must be between 1 and {MAX_TOKENS}"),
                Some("max_tokens"),
                "invalid_value",
            ));
        }
    }
    Ok(())
}

async fn nonstream_response(
    runtime: Arc<dyn InferenceRuntime>,
    permit: OwnedSemaphorePermit,
    request: PreparedRequest,
    model: String,
    tools: Vec<ToolDefinition>,
    response_id: String,
    created: u64,
    metrics: Option<InferenceMetrics>,
) -> Result<Response, ApiError> {
    let PreparedRequest {
        generation: request,
        output_dialect,
    } = request;
    let generation = generate_admitted(runtime, permit, request).await?;
    let translated = translate_output_for_dialect(&generation.text, &tools, output_dialect)
        .map_err(ApiError::generated_protocol)?;
    completed_chat(generation, model, translated, response_id, created, metrics)
}

fn completed_chat(
    generation: Generation,
    model: String,
    translated: TranslatedOutput,
    response_id: String,
    created: u64,
    mut metrics: Option<InferenceMetrics>,
) -> Result<Response, ApiError> {
    let finish_reason = finish_reason(&generation, &translated);
    if let Some(metrics) = &mut metrics {
        metrics.finish(&generation, finish_reason, translated.tool_calls.len());
    }
    let tool_calls = translated
        .tool_calls
        .iter()
        .map(|call| {
            json!({
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            })
        })
        .collect::<Vec<_>>();
    let mut message = json!({
        "role": "assistant",
        "content": translated.content,
    });
    if let Some(reasoning) = translated.reasoning_content {
        message
            .as_object_mut()
            .expect("object")
            .insert("reasoning_content".into(), Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        message
            .as_object_mut()
            .expect("message is an object")
            .insert("tool_calls".to_owned(), Value::Array(tool_calls));
    }

    Ok(Json(json!({
        "id": response_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": generation.prompt_tokens,
            "completion_tokens": generation.completion_tokens,
            "total_tokens": generation.prompt_tokens.saturating_add(generation.completion_tokens),
        }
    }))
    .into_response())
}

async fn generate_admitted(
    runtime: Arc<dyn InferenceRuntime>,
    permit: OwnedSemaphorePermit,
    request: GenerateRequest,
) -> Result<Generation, ApiError> {
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_on_drop = CancelOnDrop::new(cancelled.clone());
    let worker = tokio::task::spawn_blocking(move || {
        // Keep admission with the detached blocking work if the HTTP handler is dropped.
        // Releasing it with the handler would allow a replacement request to overlap the
        // still-running native call.
        let _permit = permit;
        let control_cancelled = cancelled.clone();
        let mut control = move || -> anyhow::Result<()> {
            if control_cancelled.load(Ordering::Acquire) {
                Err(anyhow!("request was cancelled by the client"))
            } else {
                Ok(())
            }
        };
        let mut discard = move |_piece: &str| -> anyhow::Result<()> {
            if cancelled.load(Ordering::Acquire) {
                Err(anyhow!("request was cancelled by the client"))
            } else {
                Ok(())
            }
        };
        runtime.generate_controlled(request, &mut control, &mut discard)
    })
    .await;
    cancel_on_drop.disarm();
    worker.map_err(ApiError::join)?.map_err(ApiError::runtime)
}

struct CancelOnDrop {
    cancelled: Arc<AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(cancelled: Arc<AtomicBool>) -> Self {
        Self {
            cancelled,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

fn streaming_response(
    runtime: Arc<dyn InferenceRuntime>,
    permit: OwnedSemaphorePermit,
    request: PreparedRequest,
    model: String,
    tools: Vec<ToolDefinition>,
    response_id: String,
    created: u64,
    mut metrics: Option<InferenceMetrics>,
) -> Response {
    let role = chunk_event(
        &response_id,
        created,
        &model,
        json!({"role": "assistant"}),
        None,
    );
    stream_admitted(permit, Some(role), move |worker_sender| {
        if matches!(request.output_dialect, OutputDialect::OpenMythos { .. }) {
            stream_openmythos_generation(
                runtime,
                request,
                &tools,
                worker_sender,
                &response_id,
                created,
                &model,
            );
        } else if tools.is_empty() {
            stream_text_generation(
                runtime,
                request,
                worker_sender,
                &response_id,
                created,
                &model,
                metrics.as_mut(),
            );
        } else {
            stream_tool_generation(
                runtime,
                request,
                &tools,
                worker_sender,
                &response_id,
                created,
                &model,
                metrics.as_mut(),
            );
        }
    })
}

fn stream_admitted(
    permit: OwnedSemaphorePermit,
    initial: Option<Event>,
    generate: impl FnOnce(&mpsc::Sender<Event>) + Send + 'static,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Event>(STREAM_QUEUE);
    if let Some(initial) = initial {
        // A fresh bounded queue always has room for the Chat role.
        let _ = sender.try_send(initial);
    }

    // Planning has completed before response headers, with admission retained.
    tokio::spawn(async move {
        if sender.is_closed() {
            return;
        }
        let worker_sender = sender.clone();
        let worker = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if !worker_sender.is_closed() {
                generate(&worker_sender);
            }
        });
        if let Err(error) = worker.await {
            let _ = sender
                .send(
                    Event::default()
                        .event("error")
                        .data(ApiError::join(error).envelope_json()),
                )
                .await;
        }
    });

    let stream = ReceiverStream::new(receiver).map(Ok::<Event, Infallible>);
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(10))
                .text("keep-alive"),
        )
        .into_response()
}

fn stream_openmythos_generation(
    runtime: Arc<dyn InferenceRuntime>,
    request: PreparedRequest,
    tools: &[ToolDefinition],
    sender: &mpsc::Sender<Event>,
    response_id: &str,
    created: u64,
    model: &str,
) {
    let PreparedRequest {
        generation: request,
        output_dialect,
    } = request;
    let OutputDialect::OpenMythos { thinking } = output_dialect else {
        unreachable!("selected dialect")
    };
    let mut parser = protocol::openmythos::Stream::new(thinking);
    let emit_fragments = |fragments: Vec<protocol::openmythos::Fragment>| -> anyhow::Result<()> {
        for fragment in fragments {
            let delta = match fragment {
                protocol::openmythos::Fragment::Reasoning(value) => {
                    json!({"reasoning_content": value})
                }
                protocol::openmythos::Fragment::Content(value) => json!({"content": value}),
            };
            sender
                .blocking_send(chunk_event(response_id, created, model, delta, None))
                .map_err(|_| anyhow!("stream receiver disconnected"))?;
        }
        Ok(())
    };
    let result = {
        let mut control = || -> anyhow::Result<()> {
            if sender.is_closed() {
                Err(anyhow!("stream receiver disconnected"))
            } else {
                Ok(())
            }
        };
        let mut emit = |piece: &str| -> anyhow::Result<()> {
            let fragments = parser
                .push(piece)
                .map_err(|error| anyhow!("{}", error.message))?;
            emit_fragments(fragments)
        };
        runtime.generate_controlled(request, &mut control, &mut emit)
    };
    let generation = match result {
        Ok(value) => value,
        Err(error) => {
            send_stream_error(sender, ApiError::runtime(error));
            return;
        }
    };
    // Do not publish calls from callbacks that disagree with the runtime's final
    // canonical text. Neither malformed nor incomplete payloads execute a tool.
    let canonical = match translate_output_for_dialect(&generation.text, tools, output_dialect) {
        Ok(value) => value,
        Err(error) => {
            send_stream_error(sender, ApiError::generated_protocol(error));
            return;
        }
    };
    let (translated, tail) = match parser.finish(tools) {
        Ok(value) => value,
        Err(error) => {
            send_stream_error(sender, ApiError::generated_protocol(error));
            return;
        }
    };
    if translated != canonical {
        send_stream_error(
            sender,
            ApiError::runtime(anyhow!(
                "OpenMythos callback text disagrees with canonical completion"
            )),
        );
        return;
    }
    if emit_fragments(tail).is_err() {
        return;
    }
    if !translated.tool_calls.is_empty() {
        let calls = translated
            .tool_calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                json!({
                    "index": index, "id": call.id, "type": "function",
                    "function": { "name": call.name, "arguments": call.arguments },
                })
            })
            .collect::<Vec<_>>();
        if sender
            .blocking_send(chunk_event(
                response_id,
                created,
                model,
                json!({"tool_calls": calls}),
                None,
            ))
            .is_err()
        {
            return;
        }
    }
    let _ = sender.blocking_send(terminal_chunk_event(
        response_id,
        created,
        model,
        finish_reason(&generation, &translated),
        &generation,
    ));
    send_done(sender);
}

fn stream_text_generation(
    runtime: Arc<dyn InferenceRuntime>,
    request: PreparedRequest,
    sender: &mpsc::Sender<Event>,
    response_id: &str,
    created: u64,
    model: &str,
    metrics: Option<&mut InferenceMetrics>,
) {
    let PreparedRequest {
        generation: request,
        output_dialect,
    } = request;
    let callback_sender = sender.clone();
    let control_sender = sender.clone();
    let callback_id = response_id.to_owned();
    let callback_model = model.to_owned();
    // Literal text profiles have no tool grammar. Keep their SSE output
    // identical to JSON even if a marker spans two callback chunks.
    let mut guard = (!matches!(output_dialect, OutputDialect::Literal)).then(MarkupGuard::default);
    let result = {
        let mut control = move || -> anyhow::Result<()> {
            if control_sender.is_closed() {
                Err(anyhow!("stream receiver disconnected"))
            } else {
                Ok(())
            }
        };
        let mut emit = |piece: &str| -> anyhow::Result<()> {
            let safe = match &mut guard {
                Some(guard) => match guard.push(piece)? {
                    Some(text) => text,
                    None => return Ok(()),
                },
                None => piece.to_owned(),
            };
            callback_sender
                .blocking_send(chunk_event(
                    &callback_id,
                    created,
                    &callback_model,
                    json!({"content": safe}),
                    None,
                ))
                .map_err(|_| anyhow!("stream receiver disconnected"))
        };
        runtime.generate_controlled(request, &mut control, &mut emit)
    };

    match result {
        Ok(generation) => {
            // Validate the canonical final text too: a runtime is allowed to combine
            // token bytes differently from its callback chunks.
            if let Err(error) = translate_output_for_dialect(&generation.text, &[], output_dialect)
            {
                send_stream_error(sender, ApiError::generated_protocol(error));
                return;
            }
            if let Some(safe) = guard.as_mut().and_then(MarkupGuard::finish) {
                let _ = sender.blocking_send(chunk_event(
                    response_id,
                    created,
                    model,
                    json!({"content": safe}),
                    None,
                ));
            }
            let finish = runtime_finish_reason(generation.finish_reason);
            if let Some(metrics) = metrics {
                metrics.finish(&generation, finish, 0);
            }
            let _ = sender.blocking_send(terminal_chunk_event(
                response_id,
                created,
                model,
                finish,
                &generation,
            ));
            send_done(sender);
        }
        Err(error) => {
            send_stream_error(sender, ApiError::runtime(error));
        }
    }
}

fn stream_tool_generation(
    runtime: Arc<dyn InferenceRuntime>,
    request: PreparedRequest,
    tools: &[ToolDefinition],
    sender: &mpsc::Sender<Event>,
    response_id: &str,
    created: u64,
    model: &str,
    metrics: Option<&mut InferenceMetrics>,
) {
    let PreparedRequest {
        generation: request,
        output_dialect,
    } = request;
    let cancellation = sender.clone();
    let control_cancellation = cancellation.clone();
    let mut control = move || -> anyhow::Result<()> {
        if control_cancellation.is_closed() {
            Err(anyhow!("stream receiver disconnected"))
        } else {
            Ok(())
        }
    };
    let mut discard = move |_piece: &str| -> anyhow::Result<()> {
        if cancellation.is_closed() {
            Err(anyhow!("stream receiver disconnected"))
        } else {
            Ok(())
        }
    };
    match runtime.generate_controlled(request, &mut control, &mut discard) {
        Ok(generation) => {
            match translate_output_for_dialect(&generation.text, tools, output_dialect) {
                Ok(translated) => {
                    if let Some(content) = translated.content.as_deref() {
                        if !content.is_empty() {
                            let _ = sender.blocking_send(chunk_event(
                                response_id,
                                created,
                                model,
                                json!({"content": content}),
                                None,
                            ));
                        }
                    }
                    if !translated.tool_calls.is_empty() {
                        let calls = translated
                            .tool_calls
                            .iter()
                            .enumerate()
                            .map(|(index, call)| {
                                json!({
                                    "index": index,
                                    "id": call.id,
                                    "type": "function",
                                    "function": {
                                        "name": call.name,
                                        "arguments": call.arguments,
                                    }
                                })
                            })
                            .collect::<Vec<_>>();
                        let _ = sender.blocking_send(chunk_event(
                            response_id,
                            created,
                            model,
                            json!({"tool_calls": calls}),
                            None,
                        ));
                    }
                    let finish = finish_reason(&generation, &translated);
                    if let Some(metrics) = metrics {
                        metrics.finish(&generation, finish, translated.tool_calls.len());
                    }
                    let _ = sender.blocking_send(terminal_chunk_event(
                        response_id,
                        created,
                        model,
                        finish,
                        &generation,
                    ));
                    send_done(sender);
                }
                Err(error) => {
                    send_stream_error(sender, ApiError::generated_protocol(error));
                }
            }
        }
        Err(error) => {
            send_stream_error(sender, ApiError::runtime(error));
        }
    }
}

fn chunk_event(
    response_id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> Event {
    Event::default().data(
        serde_json::to_string(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }]
        }))
        .expect("JSON response serialization is infallible"),
    )
}

fn send_stream_error(sender: &mpsc::Sender<Event>, error: ApiError) {
    let _ = sender.blocking_send(Event::default().event("error").data(error.envelope_json()));
}

fn terminal_chunk_event(
    response_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
    generation: &Generation,
) -> Event {
    // Usage is authoritative only once generation succeeds. Keep it on the
    // terminal choice so consumers can bind the text, finish reason and counts.
    Event::default().data(
        serde_json::to_string(&json!({
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "total_tokens": generation.prompt_tokens.saturating_add(generation.completion_tokens),
            }
        }))
        .expect("JSON response serialization is infallible"),
    )
}

fn send_done(sender: &mpsc::Sender<Event>) {
    let _ = sender.blocking_send(Event::default().data("[DONE]"));
}

fn finish_reason(generation: &Generation, output: &TranslatedOutput) -> &'static str {
    if output.tool_calls.is_empty() {
        runtime_finish_reason(generation.finish_reason)
    } else {
        "tool_calls"
    }
}

fn runtime_finish_reason(reason: RuntimeFinishReason) -> &'static str {
    match reason {
        RuntimeFinishReason::Stop => "stop",
        RuntimeFinishReason::Length => "length",
    }
}

fn next_response_id() -> String {
    response_id("chatcmpl")
}

fn response_id(prefix: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "{prefix}-beholdd-{:x}-{}-{}",
        now.as_nanos(),
        std::process::id(),
        REQUEST_ID.fetch_add(1, Ordering::Relaxed)
    )
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Default)]
struct MarkupGuard {
    pending: String,
}

impl MarkupGuard {
    fn push(&mut self, piece: &str) -> anyhow::Result<Option<String>> {
        self.pending.push_str(piece);
        if TOOL_MARKERS
            .iter()
            .any(|marker| self.pending.contains(marker))
        {
            return Err(anyhow!("model emitted native tool markup without tools"));
        }
        let keep = self
            .pending
            .rfind('<')
            .filter(|at| {
                let suffix = &self.pending[*at..];
                TOOL_MARKERS.iter().any(|marker| marker.starts_with(suffix))
            })
            .map_or(0, |at| self.pending.len() - at);
        let emit_len = self.pending.len() - keep;
        if emit_len == 0 {
            return Ok(None);
        }
        let suffix = self.pending.split_off(emit_len);
        let emit = std::mem::replace(&mut self.pending, suffix);
        Ok(Some(emit))
    }

    fn finish(&mut self) -> Option<String> {
        (!self.pending.is_empty()).then(|| std::mem::take(&mut self.pending))
    }
}

#[derive(Debug, Serialize)]
struct ErrorEnvelope {
    error: ErrorBody,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
    param: Option<&'static str>,
    code: &'static str,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    body: ErrorBody,
}

impl ApiError {
    fn unload(error: UnloadError) -> Self {
        let (status, kind, param, code) = match &error {
            UnloadError::NotFound(_) => (
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                Some("model"),
                "model_not_found",
            ),
            UnloadError::Busy => (StatusCode::CONFLICT, "server_error", None, "runtime_busy"),
            UnloadError::Unsupported => (
                StatusCode::NOT_IMPLEMENTED,
                "server_error",
                None,
                "unsupported_operation",
            ),
            UnloadError::Failed(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                None,
                "unload_error",
            ),
        };
        Self::new(status, error.to_string(), kind, param, code)
    }

    fn new(
        status: StatusCode,
        message: impl Into<String>,
        kind: &'static str,
        param: Option<&'static str>,
        code: &'static str,
    ) -> Self {
        Self {
            status,
            body: ErrorBody {
                message: message.into(),
                kind,
                param,
                code,
            },
        }
    }

    fn invalid(
        message: impl Into<String>,
        param: Option<&'static str>,
        code: &'static str,
    ) -> Self {
        Self::new(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            param,
            code,
        )
    }

    fn json(error: JsonRejection) -> Self {
        Self::invalid(
            format!("invalid JSON request: {}", error.body_text()),
            None,
            "invalid_json",
        )
    }

    fn request_protocol(error: ProtocolError) -> Self {
        Self::invalid(error.message, error.param, error.code)
    }

    fn generated_protocol(error: ProtocolError) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            error.message,
            "server_error",
            None,
            error.code,
        )
    }

    fn runtime(error: anyhow::Error) -> Self {
        if let Some(image) = error.downcast_ref::<beholdd_runtime::vision::ImageError>() {
            return vision::image_error(image);
        }
        if let Some(embedding) = error.downcast_ref::<EmbeddingError>() {
            let (param, code) = match embedding {
                EmbeddingError::InvalidInput => ("input", "invalid_value"),
                EmbeddingError::InvalidDimensions => ("dimensions", "invalid_value"),
                EmbeddingError::ContextCapacity => ("input", "context_length_exceeded"),
                EmbeddingError::WrongTask => ("model", "model_task_mismatch"),
            };
            return Self::invalid(embedding.to_string(), Some(param), code);
        }
        if let Some(request) = error.downcast_ref::<RequestError>() {
            let (param, code) = match request {
                RequestError::EmptyPrompt => ("messages", "invalid_value"),
                RequestError::UnsupportedMedia => ("prompt", "unsupported_content_type"),
                RequestError::InvalidOutputLimit => ("max_tokens", "invalid_value"),
                RequestError::ContextCapacity { .. } => ("max_tokens", "context_length_exceeded"),
            };
            return Self::invalid(request.to_string(), Some(param), code);
        }
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("inference failed: {error:#}"),
            "server_error",
            None,
            "inference_error",
        )
    }

    fn join(error: tokio::task::JoinError) -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("inference worker failed: {error}"),
            "server_error",
            None,
            "worker_error",
        )
    }

    fn admission(error: tokio::sync::AcquireError) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("inference admission is unavailable: {error}"),
            "server_error",
            None,
            "admission_closed",
        )
    }

    fn envelope_json(&self) -> String {
        serde_json::to_string(&ErrorEnvelope {
            error: ErrorBody {
                message: self.body.message.clone(),
                kind: self.body.kind,
                param: self.body.param,
                code: self.body.code,
            },
        })
        .expect("JSON error serialization is infallible")
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(ErrorEnvelope { error: self.body })).into_response()
    }
}
