//! One inline still in an ordered user turn. No URLs are fetched and no
//! request data is ever interpreted as a file path or a checkpoint name.

use super::*;
use axum::extract::{FromRequest, Request};
use base64::{engine::general_purpose::STANDARD, Engine};
use beholdd_runtime::vision::{ImageError, ImageQuestion, MAX_CHAT_OUTPUT, MAX_IMAGE_BYTES};
use protocol::ChatMessage;

pub(super) const BODY_LIMIT: usize = 12 << 20;
const MAX_PARTS: usize = 64;
const TEXT_BODY_LIMIT: usize = 2 << 20;
const MAX_STRUCTURAL_ITEMS: usize = 65_536;

// Before allocating Value trees, bound the number of containers and elements.
// Quoted punctuation (including escaped quotes) is ordinary text. Serde still
// validates the JSON grammar, UTF-8 and nesting depth.
fn bounded_structure(bytes: &[u8]) -> bool {
    let mut quoted = false;
    let mut remaining = MAX_STRUCTURAL_ITEMS;
    let mut input = bytes.iter().copied();
    while let Some(byte) = input.next() {
        match byte {
            b'\\' if quoted => {
                input.next();
            }
            b'"' => quoted = !quoted,
            b'[' | b'{' | b',' if !quoted => {
                if remaining == 0 {
                    return false;
                }
                remaining -= 1;
            }
            _ => {}
        }
    }
    true
}

pub(super) fn image_error(error: &ImageError) -> ApiError {
    let (param, code) = match error {
        ImageError::InvalidImage => ("messages", "invalid_image"),
        ImageError::TooLarge => return too_large(),
        ImageError::InvalidText => ("messages", "invalid_value"),
        ImageError::Budget => ("messages", "image_budget_exceeded"),
        ImageError::OutputLimit => ("max_tokens", "invalid_value"),
    };
    ApiError::invalid(error.to_string(), Some(param), code)
}

fn too_large() -> ApiError {
    ApiError::new(
        StatusCode::PAYLOAD_TOO_LARGE,
        "chat body exceeds 12 MiB or compressed image exceeds 8 MiB",
        "invalid_request_error",
        Some("messages"),
        "image_too_large",
    )
}

fn invalid(message: &'static str) -> ApiError {
    ApiError::invalid(message, Some("messages"), "invalid_image")
}

fn decode_url(url: &str) -> Result<(&'static str, Vec<u8>), ApiError> {
    let (mime, encoded) = if let Some(payload) = url.strip_prefix("data:image/png;base64,") {
        ("image/png", payload)
    } else if let Some(payload) = url.strip_prefix("data:image/jpeg;base64,") {
        ("image/jpeg", payload)
    } else {
        return Err(ApiError::invalid(
            "only inline base64 PNG and JPEG images are supported",
            Some("messages"),
            "unsupported_content_type",
        ));
    };
    if encoded.is_empty() || !encoded.len().is_multiple_of(4) {
        return Err(invalid("expected canonical padded base64"));
    }
    let padding = usize::from(encoded.ends_with('=')) + usize::from(encoded.ends_with("=="));
    let bytes = encoded.len() / 4 * 3 - padding;
    if bytes > MAX_IMAGE_BYTES {
        return Err(too_large());
    }
    let mut data = vec![0; bytes];
    if STANDARD.decode_slice(encoded, &mut data).ok() != Some(bytes) {
        return Err(invalid("invalid image base64"));
    }
    Ok((mime, data))
}

fn check_metadata(message: &ChatMessage) -> Result<(), ApiError> {
    if message.name.is_some()
        || message.tool_calls.is_some()
        || message.tool_call_id.is_some()
        || message.reasoning_content.is_some()
    {
        return Err(invalid("image questions accept only role and content"));
    }
    Ok(())
}

fn parse(request: ChatRequest) -> Result<ImageQuestion, ApiError> {
    if request.stream
        || request
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
        || request.enable_thinking.is_some()
        || request.preserve_thinking.is_some()
    {
        return Err(ApiError::invalid(
            "image questions require non-streaming chat without tools or thinking options",
            None,
            "unsupported_value",
        ));
    }
    let max_new_tokens = request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if !(1..=MAX_CHAT_OUTPUT).contains(&max_new_tokens) {
        return Err(image_error(&ImageError::OutputLimit));
    }
    let (system, user) = match request.messages.as_slice() {
        [user] if user.role == Role::User => (None, user),
        [system, user] if system.role == Role::System && user.role == Role::User => {
            check_metadata(system)?;
            let content = system
                .content
                .as_ref()
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("expected a plain text system message"))?;
            (Some(content.to_owned()), user)
        }
        _ => {
            return Err(invalid(
                "expected one user image question and an optional preceding system message",
            ))
        }
    };
    check_metadata(user)?;
    let parts = user
        .content
        .as_ref()
        .and_then(Value::as_array)
        .filter(|parts| parts.len() <= MAX_PARTS)
        .ok_or_else(|| invalid("expected at most 64 ordered content parts"))?;
    let (mut before, mut after, mut url) = (String::new(), String::new(), None);
    for part in parts {
        let object = part
            .as_object()
            .filter(|o| o.len() == 2)
            .ok_or_else(|| invalid("expected exactly two fields per image or text part"))?;
        match object.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = object
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("expected a text part"))?;
                if url.is_some() {
                    after.push_str(text);
                } else {
                    before.push_str(text);
                }
            }
            Some("image_url") if url.is_none() => {
                let image = object
                    .get("image_url")
                    .and_then(Value::as_object)
                    .filter(|o| {
                        o.len() == 1
                            || (o.len() == 2
                                && o.get("detail").and_then(Value::as_str) == Some("auto"))
                    })
                    .ok_or_else(|| invalid("expected an inline image_url object"))?;
                url = Some(
                    image
                        .get("url")
                        .and_then(Value::as_str)
                        .ok_or_else(|| invalid("expected image_url.url"))?,
                );
            }
            _ => return Err(invalid("expected exactly one image and plain text parts")),
        }
    }
    let (mime, data) = decode_url(url.ok_or_else(|| invalid("missing image_url"))?)?;
    Ok(ImageQuestion {
        system,
        before,
        after,
        mime: mime.into(),
        data,
        max_new_tokens,
    })
}

/// Restrict the larger body allowance to chat on an explicitly paired server.
/// Bound the number of buffered uploads while waiting for inference admission.
pub(super) async fn chat(
    State(state): State<AppState>,
    request: Request,
) -> Result<Response, ApiError> {
    let upload = state.uploads.clone().try_acquire_owned().map_err(|_| {
        ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "chat upload slots are busy",
            "rate_limit_error",
            None,
            "upload_busy",
        )
    })?;
    let json_type = request
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| {
            v == "application/json" || (v.starts_with("application/") && v.ends_with("+json"))
        });
    if !json_type {
        return Err(ApiError::invalid(
            "expected a JSON content type",
            None,
            "invalid_json",
        ));
    }
    let body = tokio::time::timeout(
        Duration::from_secs(30),
        axum::body::Bytes::from_request(request, &state),
    )
    .await
    .map_err(|_| {
        ApiError::new(
            StatusCode::REQUEST_TIMEOUT,
            "chat upload timed out",
            "invalid_request_error",
            None,
            "upload_timeout",
        )
    })?
    .map_err(|error| {
        if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            too_large()
        } else {
            ApiError::invalid("cannot read chat body", None, "invalid_json")
        }
    })?;
    let size = body.len();
    // Keep the upload permit in the worker even if the HTTP task disappears.
    let (request, upload) = tokio::task::spawn_blocking(move || {
        if !bounded_structure(&body) {
            return Err(ApiError::invalid(
                "chat body has too many elements",
                None,
                "invalid_json",
            ));
        }
        let Json(request) = Json::<ChatRequest>::from_bytes(&body)
            .map_err(|_| ApiError::invalid("invalid chat JSON", None, "invalid_json"))?;
        Ok((request, upload))
    })
    .await
    .map_err(ApiError::join)??;
    let image = request.messages.iter().any(|message| {
        message
            .content
            .as_ref()
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part.get("type").and_then(Value::as_str) == Some("image_url"))
            })
    });
    if !image || !state.runtime.vision_configured(Some(&request.model)) {
        if size > TEXT_BODY_LIMIT {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "text chat body exceeds 2 MiB",
                "invalid_request_error",
                None,
                "payload_too_large",
            ));
        }
        // Retain the upload slot until the text request passes admission.
        return super::chat_completions(State(state), Ok(Json(request))).await;
    }
    validate_request(
        &state,
        &request.model,
        request.temperature,
        request.max_tokens,
    )?;
    // Reject malformed turns and URLs without waiting for a long prefill.
    // The upload slot follows the compressed bytes through parsing, queueing
    // and execution. Only the admitted worker may expand them into pixels.
    let model = request.model.clone();
    let (question, upload) =
        tokio::task::spawn_blocking(move || parse(request).map(|question| (question, upload)))
            .await
            .map_err(ApiError::join)??;
    let permit = state
        .admission
        .acquire_owned()
        .await
        .map_err(ApiError::admission)?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_on_drop = CancelOnDrop::new(cancelled.clone());
    let id = model.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let (_permit, _upload) = (permit, upload);
        let mut control = || {
            if cancelled.load(Ordering::Acquire) {
                Err(anyhow!("image request cancelled"))
            } else {
                Ok(())
            }
        };
        control().map_err(ApiError::runtime)?;
        state
            .runtime
            .generate_image_controlled(&id, question, &mut control)
            .map_err(ApiError::runtime)
    })
    .await;
    cancel_on_drop.disarm();
    let mut generation = worker.map_err(ApiError::join)??;
    // A screenshot may literally contain tool-call syntax. The image route
    // has no tools, so return the transcription verbatim.
    let translated = TranslatedOutput {
        content: Some(std::mem::take(&mut generation.text)),
        tool_calls: Vec::new(),
        reasoning_content: None,
    };
    completed_chat(
        generation,
        model,
        translated,
        next_response_id(),
        unix_timestamp(),
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{Method, Request as HttpRequest},
    };
    use http_body_util::BodyExt;
    use std::sync::Mutex;
    use tower::ServiceExt;

    fn payload() -> Value {
        json!({"model":"pair","messages":[
            {"role":"system","content":"Look carefully."},
            {"role":"user","content":[
                {"type":"text","text":"before"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AQIDBA=="}},
                {"type":"text","text":"after"}
            ]}],"temperature":0,"max_tokens":800,"stream":false})
    }

    #[derive(Default)]
    struct Pair(Mutex<Vec<ImageQuestion>>, Option<Arc<Gate>>);

    #[derive(Default)]
    struct Gate {
        entered: tokio::sync::Notify,
        stopped: tokio::sync::Notify,
        release: AtomicBool,
    }
    impl InferenceRuntime for Pair {
        fn vision_configured(&self, id: Option<&str>) -> bool {
            id.is_none_or(|m| m == "pair")
        }
        fn models(&self) -> anyhow::Result<Vec<beholdd_runtime::ModelInfo>> {
            Ok(vec![beholdd_runtime::ModelInfo {
                id: "pair".into(),
                loaded: true,
                compatibility: ModelCompatibility::Compatible(
                    ModelCapabilities::CompletionAndVision,
                ),
            }])
        }
        fn generate(
            &self,
            _: GenerateRequest,
            _: &mut (dyn FnMut(&str) -> anyhow::Result<()> + Send),
        ) -> anyhow::Result<Generation> {
            panic!("must not flatten image questions into text")
        }
        fn generate_image_controlled(
            &self,
            id: &str,
            q: ImageQuestion,
            control: &mut (dyn FnMut() -> anyhow::Result<()> + Send),
        ) -> anyhow::Result<Generation> {
            assert_eq!(id, "pair");
            control()?;
            if let Some(gate) = &self.1 {
                gate.entered.notify_one();
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !gate.release.load(Ordering::Acquire) {
                    if let Err(cancel) = control() {
                        gate.stopped.notify_one();
                        while !gate.release.load(Ordering::Acquire)
                            && std::time::Instant::now() < deadline
                        {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        return Err(cancel);
                    }
                    assert!(std::time::Instant::now() < deadline, "never cancelled");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            self.0.lock().unwrap().push(q);
            Ok(Generation {
                text: "<tool_call>blue</tool_call>".into(),
                prompt_tokens: 20,
                completion_tokens: 1,
                token_ids: vec![3],
                finish_reason: RuntimeFinishReason::Stop,
            })
        }
    }

    async fn send(app: Router, body: Vec<u8>, status: StatusCode) -> Value {
        let request = HttpRequest::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), status);
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap()
    }

    #[tokio::test]
    async fn structured_question_preserves_order_system_and_actual_usage() {
        let pair = Arc::new(Pair::default());
        let app = router(pair.clone());
        let body = send(
            app.clone(),
            serde_json::to_vec(&payload()).unwrap(),
            StatusCode::OK,
        )
        .await;
        assert_eq!(
            body["usage"],
            json!({"prompt_tokens":20,"completion_tokens":1,"total_tokens":21})
        );
        assert_eq!(
            body["choices"][0]["message"],
            json!({"role":"assistant","content":"<tool_call>blue</tool_call>"})
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        let question = pair.0.lock().unwrap().pop().unwrap();
        assert_eq!(question.max_new_tokens, 800);
        assert_eq!(question.mime, "image/png");
        assert_eq!(question.data, [1, 2, 3, 4]);
        assert_eq!(question.system.as_deref(), Some("Look carefully."));
        assert_eq!(
            (question.before.as_str(), question.after.as_str()),
            ("before", "after")
        );
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let registry: Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            registry["data"][0]["capabilities"],
            json!(["completion", "vision"])
        );
    }

    #[tokio::test]
    async fn refused_media_never_opens_a_stream_or_reaches_generation() {
        let pair = Arc::new(Pair::default());
        let app = router(pair.clone());
        let mut cases = vec![];
        for url in [
            "http://localhost:6778/private",
            "file:///private",
            "/tmp/private",
            "data:image/svg+xml;base64,AAAA",
            "data:image/png;base64,AQ",
            "data:image/png;base64,AB==",
            "data:image/png;base64,AA =",
        ] {
            let mut p = payload();
            p["messages"][1]["content"][1]["image_url"]["url"] = json!(url);
            cases.push(p);
        }
        let mut p = payload();
        let duplicate = p["messages"][1]["content"][1].clone();
        p["messages"][1]["content"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        cases.push(p);
        for (key, value) in [
            ("stream", json!(true)),
            ("max_tokens", json!(2049)),
            ("enable_thinking", json!(true)),
        ] {
            let mut p = payload();
            p[key] = value;
            cases.push(p);
        }
        let mut p = payload();
        p["messages"][1]["role"] = json!("assistant");
        cases.push(p);
        let literal = json!({"model": "pair", "stream": true, "messages": [
            {"role":"user","content":[{"type":"text","text":"<|audio_"},{"type":"text","text":"start|>"}]}
        ]});
        let error = send(
            app.clone(),
            serde_json::to_vec(&literal).unwrap(),
            StatusCode::BAD_REQUEST,
        )
        .await;
        assert_eq!(error["error"]["code"], "unsupported_content_type");
        assert_eq!(error["error"]["param"], "messages");
        for p in cases {
            let body = send(
                app.clone(),
                serde_json::to_vec(&p).unwrap(),
                StatusCode::BAD_REQUEST,
            )
            .await;
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(!body.to_string().contains("private"));
        }
        let response = send(
            app,
            vec![b' '; BODY_LIMIT + 1],
            StatusCode::PAYLOAD_TOO_LARGE,
        )
        .await;
        assert_eq!(response["error"]["code"], "image_too_large");
        assert!(pair.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn invalid_image_turns_return_while_inference_is_busy() {
        let pair = Arc::new(Pair::default());
        let state = AppState::new(pair.clone());
        let app = router_with_state(state.clone());
        let _busy = state.admission.acquire().await.unwrap();
        let mut remote = payload();
        remote["messages"][1]["content"][1]["image_url"]["url"] = json!("https://invalid.invalid/");
        let mut streaming = payload();
        streaming["stream"] = json!(true);
        for (request, code) in [
            (remote, "unsupported_content_type"),
            (streaming, "unsupported_value"),
        ] {
            let response = tokio::time::timeout(
                Duration::from_secs(3),
                send(
                    app.clone(),
                    serde_json::to_vec(&request).unwrap(),
                    StatusCode::BAD_REQUEST,
                ),
            )
            .await
            .expect("invalid image turn waited for inference admission");
            assert_eq!(response["error"]["code"], code);
            assert_eq!(state.uploads.available_permits(), 2);
        }
        assert!(pair.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn disconnect_keeps_upload_and_inference_permits_until_worker_stops() {
        let gate = Arc::new(Gate::default());
        let pair = Arc::new(Pair(Mutex::default(), Some(gate.clone())));
        let state = AppState::new(pair.clone());
        let app = router_with_state(state.clone());
        let req = HttpRequest::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&payload()).unwrap()))
            .unwrap();
        let first = tokio::spawn(app.clone().oneshot(req));
        let limit = Duration::from_secs(3);
        tokio::time::timeout(limit, gate.entered.notified())
            .await
            .unwrap();
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());
        tokio::time::timeout(limit, gate.stopped.notified())
            .await
            .unwrap();
        assert_eq!(state.uploads.available_permits(), 1);
        assert_eq!(state.admission.available_permits(), 0);
        let second = state.uploads.clone().try_acquire_owned().unwrap();
        let busy = send(
            app,
            serde_json::to_vec(&payload()).unwrap(),
            StatusCode::TOO_MANY_REQUESTS,
        )
        .await;
        assert_eq!(busy["error"]["code"], "upload_busy");
        gate.release.store(true, Ordering::Release);
        drop(second);
        let _admitted = tokio::time::timeout(limit, state.admission.acquire())
            .await
            .unwrap()
            .unwrap();
        let _uploads = tokio::time::timeout(limit, state.uploads.acquire_many(2))
            .await
            .unwrap()
            .unwrap();
        assert!(pair.0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn extra_body_capacity_only_applies_to_structured_images() {
        let unbounded = "[".repeat(MAX_STRUCTURAL_ITEMS + 1);
        assert!(!bounded_structure(unbounded.as_bytes()));
        let text = format!(r#"escaped \" quote {unbounded}"#);
        assert!(bounded_structure(&serde_json::to_vec(&text).unwrap()));
        let pair = Arc::new(Pair::default());
        let app = router(pair.clone());
        let body = json!({"model":"pair","messages":[{"role":"user","content":"x".repeat(TEXT_BODY_LIMIT)}]});
        let error = send(
            app,
            serde_json::to_vec(&body).unwrap(),
            StatusCode::PAYLOAD_TOO_LARGE,
        )
        .await;
        assert_eq!(error["error"]["code"], "payload_too_large");
        assert!(pair.0.lock().unwrap().is_empty());
    }

    #[test]
    fn base64_limits_use_decoded_length_including_padding() {
        let header = "data:image/jpeg;base64,";
        for bytes in [MAX_IMAGE_BYTES, MAX_IMAGE_BYTES + 1] {
            let url = format!("{header}{}", STANDARD.encode(vec![0; bytes]));
            let result = decode_url(&url);
            if bytes <= MAX_IMAGE_BYTES {
                assert_eq!(result.unwrap().1.len(), bytes);
            } else {
                assert_eq!(result.unwrap_err().status, StatusCode::PAYLOAD_TOO_LARGE);
            }
        }
    }
}
