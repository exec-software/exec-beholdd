use super::*;

use beholdd_runtime::{
    EmbeddingError, Embeddings, ModelTask, EMBEDDING_WIDTH, MAX_EMBEDDING_BATCH,
};

struct Encoder {
    calls: Mutex<Vec<(Vec<String>, Option<usize>)>>,
    completion: FakeRuntime,
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    entered: Notify,
    cancelled: AtomicBool,
}

impl Encoder {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            completion: FakeRuntime::new("generated", &["generated"]),
            gate: None,
            entered: Notify::new(),
            cancelled: AtomicBool::new(false),
        }
    }
}

impl InferenceRuntime for Encoder {
    fn model_task(&self, model: &str) -> ModelTask {
        if model == "encoder" {
            ModelTask::Embedding
        } else {
            ModelTask::Completion
        }
    }

    fn models(&self) -> anyhow::Result<Vec<ModelInfo>> {
        let loaded = !self.calls.lock().unwrap().is_empty();
        let mut models = self.completion.models()?;
        models.push(ModelInfo {
            id: "encoder".into(),
            loaded,
            compatibility: if loaded {
                ModelCompatibility::Compatible(ModelCapabilities::EmbeddingOnly)
            } else {
                ModelCompatibility::Unverified
            },
        });
        Ok(models)
    }

    fn embed_controlled(
        &self,
        model: &str,
        inputs: &[String],
        dimensions: Option<usize>,
        control: &mut (dyn FnMut() -> anyhow::Result<()> + Send),
    ) -> anyhow::Result<Embeddings> {
        assert_eq!(model, "encoder");
        self.calls
            .lock()
            .unwrap()
            .push((inputs.to_vec(), dimensions));
        if let Some(gate) = &self.gate {
            self.entered.notify_one();
            let (lock, ready) = &**gate;
            let mut open = lock.lock().unwrap();
            while !*open {
                open = ready.wait(open).unwrap();
            }
            if let Err(error) = control() {
                self.cancelled.store(true, Ordering::Release);
                return Err(error);
            }
        }
        let width = dimensions.unwrap_or(EMBEDDING_WIDTH);
        let mut vectors = (0..inputs.len())
            .map(|i| vec![i as f32 - 0.5; width])
            .collect::<Vec<_>>();
        match inputs.last().unwrap().as_str() {
            "overflow" => {
                return Err(anyhow::Error::new(EmbeddingError::ContextCapacity).context("encoding"))
            }
            "partial" => {
                vectors.pop();
            }
            "short" => {
                vectors.last_mut().unwrap().pop();
            }
            "nan" => vectors.last_mut().unwrap()[0] = f32::NAN,
            "infinite" => vectors.last_mut().unwrap()[0] = f32::INFINITY,
            _ => {}
        }
        Ok(Embeddings {
            vectors,
            prompt_tokens: 17,
        })
    }

    fn generate(
        &self,
        request: GenerateRequest,
        on_text: &mut (dyn FnMut(&str) -> anyhow::Result<()> + Send),
    ) -> anyhow::Result<Generation> {
        self.completion.generate(request, on_text)
    }
}

async fn send(app: &axum::Router, path: &str, body: Value) -> Response {
    app.clone()
        .oneshot(request(Method::POST, path, body))
        .await
        .unwrap()
}

async fn models(app: &axum::Router) -> Value {
    let response = app
        .clone()
        .oneshot(request(Method::GET, "/v1/models", json!({})))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    body_json(response).await
}

#[tokio::test]
async fn configured_cold_encoder_is_discoverable_without_opening_the_checkpoint() {
    let config = RuntimeConfig::from_yaml_str(
        "models:\n  - {id: encoder, task: embedding, path: absent.gguf, weight_mode: resident}\n",
    )
    .unwrap();
    let app = router(Arc::new(
        beholdd_runtime::ConfiguredRuntime::new(config).unwrap(),
    ));
    let cold = models(&app).await;
    let card = &cold["data"][0];
    assert_eq!(card["id"], "encoder");
    assert_eq!(card["task"], "embedding");
    assert_eq!(card["loaded"], false);
    assert_eq!(card["capabilities"], json!([]));
    for (path, body) in [
        ("/v1/completions", json!({"model":"encoder","prompt":"x"})),
        (
            "/v1/chat/completions",
            completion_request(json!({"model":"encoder", "stream":true})),
        ),
    ] {
        let response = send(&app, path, body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body_json(response).await["error"]["code"],
            "model_task_mismatch"
        );
    }
    assert_eq!(models(&app).await, cold);
}

#[tokio::test]
async fn embedding_discovery_and_float_rows_preserve_order_exact_text_and_usage() {
    let runtime = Arc::new(Encoder::new());
    let app = router(runtime.clone());
    let cold = models(&app).await;
    assert_eq!(cold["data"][1]["task"], "embedding");
    assert_eq!(cold["data"][1]["capabilities"], json!([]));
    assert_eq!(cold["data"][1]["compatibility"], "unverified");
    assert!(runtime.calls.lock().unwrap().is_empty());

    let single = send(
        &app,
        "/v1/embeddings",
        json!({"model":"encoder", "input":"  λ\n"}),
    )
    .await;
    assert_eq!(single.status(), StatusCode::OK);
    let single = body_json(single).await;
    assert_eq!(
        single["data"][0]["embedding"].as_array().unwrap().len(),
        EMBEDDING_WIDTH
    );
    let batch = send(
        &app,
        "/v1/embeddings",
        json!({
            "model":"encoder", "input":["left", "right"], "dimensions":2, "encoding_format":"float"
        }),
    )
    .await;
    assert_eq!(batch.status(), StatusCode::OK);
    assert_eq!(
        body_json(batch).await,
        json!({
            "object":"list", "model":"encoder",
            "data":[
                {"object":"embedding","index":0,"embedding":[-0.5,-0.5]},
                {"object":"embedding","index":1,"embedding":[0.5,0.5]}
            ],
            "usage":{"prompt_tokens":17,"total_tokens":17}
        })
    );
    let hot = models(&app).await;
    assert_eq!(hot["data"][1]["task"], "embedding");
    assert_eq!(hot["data"][1]["capabilities"], json!(["embedding"]));
    assert_eq!(hot["data"][0]["capabilities"], json!(["completion"]));
    assert_eq!(
        *runtime.calls.lock().unwrap(),
        [
            (vec!["  λ\n".to_owned()], None),
            (vec!["left".to_owned(), "right".to_owned()], Some(2))
        ]
    );
    let full = send(
        &app,
        "/v1/embeddings",
        json!({
            "model":"encoder", "input": vec!["x"; MAX_EMBEDDING_BATCH], "dimensions":1
        }),
    )
    .await;
    assert_eq!(
        body_json(full).await["data"].as_array().unwrap().len(),
        MAX_EMBEDDING_BATCH
    );
}

#[tokio::test]
async fn oversized_batches_skip_excess_values_but_still_check_json_syntax() {
    let runtime = Arc::new(Encoder::new());
    let app = router(runtime.clone());
    let prefix = r#""x","#.repeat(MAX_EMBEDDING_BATCH);
    for (tail, expected_code) in [
        (r#""one too many""#.to_owned(), "invalid_value"),
        (r#""x","#.repeat(4096) + r#""last""#, "invalid_value"),
        // Once oversized, the visitor skips the tail instead of attempting
        // to deserialize it as more strings.
        (r#"{"nested":[null,true]},42"#.to_owned(), "invalid_value"),
        (r#""x",]"#.to_owned(), "invalid_json"),
    ] {
        let body = format!(r#"{{"model":"encoder","input":[{prefix}{tail}]}}"#);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/embeddings")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = body_json(response).await;
        assert_eq!(error["error"]["code"], expected_code);
        if expected_code == "invalid_value" {
            assert_eq!(error["error"]["param"], "input");
        }
    }
    assert!(runtime.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn refuses_malformed_unsupported_and_wrong_task_requests_before_inference() {
    let runtime = Arc::new(Encoder::new());
    let app = router(runtime.clone());
    for extra in [
        json!({"input":""}),
        json!({"input":["text"," \t\n"]}),
        json!({"input":[]}),
        json!({"input":["ok",""]}),
        json!({"input":[1,2,3]}),
        json!({"input":["text",42]}),
        json!({"dimensions":0}),
        json!({"dimensions":EMBEDDING_WIDTH+1}),
        json!({"dimensions":null}),
        json!({"dimensions":1.5}),
        json!({"encoding_format":"base64"}),
        json!({"encoding_format":null}),
        json!({"stream":true}),
        json!({"unknown":true}),
    ] {
        let mut payload = json!({"model":"encoder","input":"x"});
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let response = send(&app, "/v1/embeddings", payload).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{extra}");
        assert_eq!(
            body_json(response).await["error"]["type"],
            "invalid_request_error"
        );
    }
    let missing = send(
        &app,
        "/v1/embeddings",
        json!({"model":"missing","input":"x"}),
    )
    .await;
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    assert_eq!(body_json(missing).await["error"]["code"], "model_not_found");
    for (path, body) in [
        ("/v1/embeddings", json!({"model":"qwen-test","input":"x"})),
        (
            "/v1/completions",
            json!({"model":"encoder","prompt":"x","stream":true}),
        ),
        (
            "/v1/chat/completions",
            completion_request(json!({"model":"encoder"})),
        ),
    ] {
        let response = send(&app, path, body).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = body_json(response).await;
        assert_eq!(error["error"]["code"], "model_task_mismatch");
        assert_eq!(error["error"]["param"], "model");
    }
    assert!(runtime.calls.lock().unwrap().is_empty());
    assert!(runtime.completion.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn embedding_failures_never_publish_partial_or_nonfinite_rows() {
    let app = router(Arc::new(Encoder::new()));
    for last in ["partial", "short", "nan", "infinite", "overflow"] {
        let response = send(
            &app,
            "/v1/embeddings",
            json!({
                "model":"encoder", "input":["valid", last], "dimensions":2
            }),
        )
        .await;
        let status = response.status();
        let error = body_json(response).await;
        assert!(error.get("data").is_none());
        if last == "overflow" {
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(error["error"]["code"], "context_length_exceeded");
            assert_eq!(error["error"]["param"], "input");
        } else {
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(error["error"]["code"], "inference_error");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropped_embedding_keeps_shared_admission_until_runtime_retires() {
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let _release = OpenGateOnDrop(gate.clone());
    let runtime = Arc::new(Encoder {
        gate: Some(gate.clone()),
        ..Encoder::new()
    });
    let app = router(runtime.clone());
    let first = tokio::spawn(app.clone().oneshot(request(
        Method::POST,
        "/v1/embeddings",
        json!({"model":"encoder","input":"x"}),
    )));
    tokio::time::timeout(Duration::from_secs(2), runtime.entered.notified())
        .await
        .unwrap();
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());
    assert_eq!(
        send(&app, "/v1/models/encoder/unload", json!({}))
            .await
            .status(),
        StatusCode::CONFLICT
    );
    let next = tokio::spawn(app.oneshot(request(
        Method::POST,
        "/v1/completions",
        json!({"model":"qwen-test","prompt":"x"}),
    )));
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(!next.is_finished());
    assert!(runtime.completion.requests.lock().unwrap().is_empty());
    open_gate(&gate);
    let response = tokio::time::timeout(Duration::from_secs(2), next)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(runtime.cancelled.load(Ordering::Acquire));
}
