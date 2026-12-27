use super::*;

async fn post(runtime: Arc<dyn InferenceRuntime>, body: Value) -> Response {
    router(runtime)
        .oneshot(request(Method::POST, "/v1/completions", body))
        .await
        .unwrap()
}

#[tokio::test]
async fn raw_prompt_never_fetches_a_chat_template_or_translates_tool_text() {
    let mut runtime = TemplateRuntime::new(ChatTemplate::Checkpoint(None));
    runtime.inner = FakeRuntime::new("<tool_call>λ", &["<tool_call>", "λ"]);
    let runtime = Arc::new(runtime);
    let prompt = "\n  verbatim <|im_start|>λ\n";
    for stream in [false, true] {
        let response = post(runtime.clone(), json!({
            "model": "qwen-test", "prompt": prompt, "max_tokens": 3, "temperature": 0, "stream": stream,
        })).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = if stream {
            let wire = body_text(response).await;
            let mut data = wire
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect::<Vec<_>>();
            assert_eq!(data.pop(), Some("[DONE]"));
            let mut events = data
                .iter()
                .map(|event| serde_json::from_str::<Value>(event).unwrap())
                .collect::<Vec<_>>();
            let terminal = events.pop().unwrap();
            assert_eq!(terminal["choices"][0]["text"], "");
            let mut text = String::new();
            for event in events {
                assert_eq!(event["id"], terminal["id"]);
                assert_eq!(event["object"], "text_completion");
                assert!(event["choices"][0]["finish_reason"].is_null());
                assert!(event.get("usage").is_none());
                text.push_str(event["choices"][0]["text"].as_str().unwrap());
            }
            assert_eq!(text, "<tool_call>λ");
            terminal
        } else {
            let body = body_json(response).await;
            assert_eq!(body["choices"][0]["text"], "<tool_call>λ");
            body
        };
        assert_eq!(body["object"], "text_completion");
        assert!(body["id"].as_str().unwrap().starts_with("cmpl-"));
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            body["usage"],
            json!({"prompt_tokens":7,"completion_tokens":2,"total_tokens":9})
        );
    }
    assert_eq!(
        *runtime.events.lock().unwrap(),
        ["plan", "generate", "plan", "generate"]
    );
    for request in runtime.inner.requests.lock().unwrap().iter() {
        assert_eq!(request.prompt, prompt);
        assert_eq!(request.max_new_tokens, 3);
    }
}

#[tokio::test]
async fn raw_completion_validates_before_sse_headers_and_resolves_omission() {
    let runtime = Arc::new(PlanningRuntime::new());
    for (extra, status, code) in [
        (json!({"max_tokens":17}), 400, "context_length_exceeded"),
        (json!({"max_tokens":9}), 400, "context_length_exceeded"),
        (json!({"max_tokens":0}), 400, "invalid_value"),
        (json!({"temperature":0.25}), 400, "unsupported_value"),
        (json!({"model":"missing"}), 404, "model_not_found"),
        (json!({"prompt":""}), 400, "invalid_value"),
        (json!({"prompt":["batch"]}), 400, "invalid_json"),
        (json!({"tools":[]}), 400, "invalid_json"),
    ] {
        let mut payload = json!({"model":"qwen-test","prompt":"x","stream":true});
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let response = post(runtime.clone(), payload).await;
        assert_eq!(response.status().as_u16(), status);
        assert_eq!(body_json(response).await["error"]["code"], code);
    }
    assert!(runtime.inner.requests.lock().unwrap().is_empty());
    let response = post(runtime.clone(), json!({"model":"qwen-test","prompt":"x"})).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        *runtime.plans.lock().unwrap(),
        [(Some(9), DEFAULT_MAX_TOKENS), (None, DEFAULT_MAX_TOKENS)]
    );
    assert_eq!(runtime.inner.requests.lock().unwrap()[0].max_new_tokens, 8);
}

#[tokio::test]
async fn raw_sse_disconnect_cancels_before_the_first_token() {
    let runtime = Arc::new(CancellationRuntime {
        entered: Arc::new(Notify::new()),
        gate: Arc::new((Mutex::new(true), Condvar::new())),
        cancelled: Arc::new(AtomicBool::new(false)),
        control_polls: Arc::new(AtomicUsize::new(0)),
        text_emitted: Arc::new(AtomicBool::new(false)),
        finished: Arc::new(Notify::new()),
    });
    let response = post(
        runtime.clone(),
        json!({"model":"qwen-test","prompt":"x","stream":true}),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), runtime.entered.notified())
        .await
        .unwrap();
    drop(response);
    tokio::time::timeout(Duration::from_secs(2), runtime.finished.notified())
        .await
        .unwrap();
    assert!(runtime.cancelled.load(Ordering::Acquire));
    assert!(!runtime.text_emitted.load(Ordering::Acquire));
}

#[cfg(all(target_os = "linux", feature = "hag-native"))]
#[tokio::test]
async fn configured_hag_route_reports_its_limit_and_never_falls_through_to_cpu() {
    let config = RuntimeConfig::from_yaml_str(
        r#"
models:
  - { id: cpu, path: absent.gguf }
  - id: gpu
    path: absent.gguf
    execution_backend: hag
    hag: {device: /dev/dri/renderD128, memory_budget_bytes: 1024, context_capacity: 64}
"#,
    )
    .unwrap();
    let runtime = Arc::new(beholdd_runtime::ConfiguredRuntime::new(config).unwrap());
    let app = router(runtime.clone());
    let models = body_json(
        app.clone()
            .oneshot(request(Method::GET, "/v1/models", json!({})))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(models["data"][0]["execution_backend"], "cpu");
    assert_eq!(models["data"][1]["execution_backend"], "hag");
    assert_eq!(
        models["data"][1]["execution_limits"]["max_evaluated_tokens"],
        64
    );
    for (path, body) in [
        (
            "/v1/completions",
            json!({"model":"gpu","prompt":"x","stream":true,"max_tokens":65}),
        ),
        (
            "/v1/chat/completions",
            completion_request(json!({"model":"gpu","max_tokens":65})),
        ),
    ] {
        let response = app
            .clone()
            .oneshot(request(Method::POST, path, body))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body_json(response).await["error"]["code"],
            "context_length_exceeded"
        );
    }
    assert!(runtime.models().unwrap().iter().all(|model| !model.loaded));
}

#[cfg(all(target_os = "linux", feature = "hag-qwen3vl"))]
#[tokio::test]
async fn qwen3vl_hag_refuses_media_and_excess_context_before_json_or_sse() {
    let mut config =
        RuntimeConfig::from_yaml_str(include_str!("../../../../config.hag-qwen3vl.example.yaml"))
            .unwrap();
    config.models[0].path = "/does/not/exist.gguf".into();
    let id = config.models[0].id.clone();
    let runtime = Arc::new(NativeRuntime::new(config).unwrap());
    for stream in [false, true] {
        for (prompt, limit, code) in [
            ("<|image_pad|>", 1, "unsupported_content_type"),
            ("hello", 129, "context_length_exceeded"),
        ] {
            let response = post(
                runtime.clone(),
                json!({
                    "model": id, "prompt": prompt, "max_tokens": limit, "stream": stream,
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(body_json(response).await["error"]["code"], code);
        }
    }
    assert!(!runtime.models().unwrap()[0].loaded);
}
