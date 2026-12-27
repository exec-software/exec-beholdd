//! Video HTTP translates requests and streams files; model execution stays in runtime.

use std::fs::OpenOptions;
use std::io::{self, Read};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::{JsonRejection, PathRejection};
use axum::extract::{DefaultBodyLimit, Json, Path, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use beholdd_runtime::video::{VideoError, VideoJobs};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{ApiError, AppState};

const MAX_REQUEST_BYTES: usize = 32 * 1024;
const MAX_MEDIA_BYTES: u64 = 512 * 1024 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/videos/models", get(models))
        .route("/v1/videos", post(submit))
        .route("/v1/videos/:id", get(status).delete(cancel))
        .route("/v1/videos/:id/content", get(content))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
}

fn required(state: &AppState) -> Result<Arc<VideoJobs>, ApiError> {
    state.video.clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Video generation is not configured on this Beholdd server.",
            "server_error",
            None,
            "video_unavailable",
        )
    })
}

fn runtime_error(error: VideoError) -> ApiError {
    match error {
        VideoError::Invalid(message) => ApiError::invalid(message, None, "invalid_video_request"),
        VideoError::NotFound => ApiError::new(
            StatusCode::NOT_FOUND,
            "The video job was not found.",
            "invalid_request_error",
            Some("id"),
            "video_not_found",
        ),
        VideoError::Busy => ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "The video queue is full or unavailable.",
            "server_error",
            None,
            "video_busy",
        ),
        VideoError::Failed(message) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            "server_error",
            None,
            "video_error",
        ),
    }
}

fn job_id(path: Result<Path<String>, PathRejection>) -> Result<String, ApiError> {
    path.map(|Path(id)| id)
        .map_err(|error| ApiError::invalid(error.body_text(), Some("id"), "invalid_video_id"))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(
        state
            .video
            .as_ref()
            .map(|video| video.models())
            .unwrap_or_else(|| json!({"object": "list", "data": []})),
    )
}

async fn submit(
    State(state): State<AppState>,
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<(StatusCode, Json<Value>), ApiError> {
    let Json(request) = payload.map_err(|error| {
        if error.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Video requests must not exceed 32 KiB.",
                "invalid_request_error",
                None,
                "request_too_large",
            )
        } else {
            ApiError::json(error)
        }
    })?;
    let video = required(&state)?;
    let job = tokio::task::spawn_blocking(move || video.submit(request))
        .await
        .map_err(ApiError::join)?
        .map_err(runtime_error)?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

async fn status(
    State(state): State<AppState>,
    path: Result<Path<String>, PathRejection>,
) -> Result<Json<Value>, ApiError> {
    let id = job_id(path)?;
    let video = required(&state)?;
    tokio::task::spawn_blocking(move || video.get(&id))
        .await
        .map_err(ApiError::join)?
        .map(Json)
        .map_err(runtime_error)
}

async fn cancel(
    State(state): State<AppState>,
    path: Result<Path<String>, PathRejection>,
) -> Result<Json<Value>, ApiError> {
    let id = job_id(path)?;
    let video = required(&state)?;
    tokio::task::spawn_blocking(move || video.cancel(&id))
        .await
        .map_err(ApiError::join)?
        .map(Json)
        .map_err(runtime_error)
}

async fn content(
    State(state): State<AppState>,
    path: Result<Path<String>, PathRejection>,
) -> Result<Response, ApiError> {
    let id = job_id(path)?;
    let video = required(&state)?;
    let (file, size) = tokio::task::spawn_blocking(move || {
        // The runtime confines this path to the completed job's output directory.
        let path = video.content(&id)?;
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Recheck the final component while opening; a path check alone races rename.
            options.custom_flags(libc::O_NOFOLLOW);
        }
        let file = options
            .open(path)
            .map_err(|error| VideoError::Failed(format!("Could not open video: {error}")))?;
        let metadata = file
            .metadata()
            .map_err(|error| VideoError::Failed(format!("Could not inspect video: {error}")))?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_MEDIA_BYTES {
            return Err(VideoError::Failed(
                "The video is empty or exceeds the 512 MiB limit.".into(),
            ));
        }
        Ok((file, metadata.len()))
    })
    .await
    .map_err(ApiError::join)?
    .map_err(runtime_error)?;
    // At most two chunks are buffered. A disconnected downloader closes the receiver and
    // releases the reader instead of draining or loading the entire clip into RAM.
    let (sender, receiver) = mpsc::channel::<Result<Vec<u8>, io::Error>>(2);
    tokio::task::spawn_blocking(move || {
        let mut reader = file.take(size);
        let mut remaining = size;
        loop {
            let mut chunk = vec![0; CHUNK_BYTES];
            match reader.read(&mut chunk) {
                Ok(0) => {
                    if remaining != 0 {
                        let _ = sender.blocking_send(Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "The generated video was truncated during transfer.",
                        )));
                    }
                    break;
                }
                Ok(count) => {
                    remaining -= count as u64;
                    chunk.truncate(count);
                    if sender.blocking_send(Ok(chunk)).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.blocking_send(Err(error));
                    break;
                }
            }
        }
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(header::CONTENT_LENGTH, size)
        .header(header::CACHE_CONTROL, "no-store")
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff")
        .body(Body::from_stream(ReceiverStream::new(receiver)))
        .map_err(|error| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                error.to_string(),
                "server_error",
                None,
                "video_response_error",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{Method, Request};
    use beholdd_runtime::video::{VideoConfig, VideoEngine, VideoOutput};
    use beholdd_runtime::{
        GenerateRequest, Generation, InferenceRuntime, ModelCapabilities, ModelCompatibility,
        ModelInfo,
    };
    use http_body_util::BodyExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    use tower::ServiceExt;

    const WAN: &str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers";
    const MP4: &[u8] = b"0000ftypisomfixture-video";
    static NEXT_ROOT: AtomicU64 = AtomicU64::new(1);

    struct TextRuntime;
    impl InferenceRuntime for TextRuntime {
        fn models(&self) -> anyhow::Result<Vec<ModelInfo>> {
            Ok(vec![ModelInfo {
                id: "text-model".into(),
                loaded: false,
                compatibility: ModelCompatibility::Compatible(ModelCapabilities::default()),
            }])
        }
        fn generate(
            &self,
            _: GenerateRequest,
            _: &mut (dyn FnMut(&str) -> anyhow::Result<()> + Send),
        ) -> anyhow::Result<Generation> {
            anyhow::bail!("video routes must not call text inference")
        }
    }
    struct FakeVideo {
        root: PathBuf,
    }
    impl VideoEngine for FakeVideo {
        fn render(
            &mut self,
            id: &str,
            request: &Value,
            cancel: &AtomicBool,
            on_progress: &mut dyn FnMut(f64, &str),
        ) -> anyhow::Result<VideoOutput> {
            on_progress(20.0, "generating");
            if request["prompt"] == "wait" {
                while !cancel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                anyhow::bail!("cancelled by caller")
            }
            let path = self.root.join(id);
            std::fs::create_dir_all(&path)?;
            std::fs::write(path.join("video.mp4"), MP4)?;
            Ok(VideoOutput {
                path: format!("{id}/video.mp4"),
                output: json!({"width":640,"height":384,"frames":5,"fps":24,
                    "seconds":5.0/24.0,"audio":false,"seed":request["seed"].as_u64().unwrap_or(42)}),
                notes: vec!["Fixture output".into()],
            })
        }
    }
    struct Fixture {
        root: PathBuf,
        jobs: Arc<VideoJobs>,
    }
    impl Fixture {
        fn new() -> Self {
            let suffix = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "beholdd-video-http-{}-{suffix}-{}",
                std::process::id(),
                NEXT_ROOT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&root).unwrap();
            let config = VideoConfig {
                model: WAN.into(),
                python: root.join("python"),
                worker: root.join("worker.py"),
                model_dir: root.join("model"),
                output_dir: root.join("outputs"),
                steps: 20,
                guidance: 1.0,
            };
            let jobs = VideoJobs::with_engine(
                config.clone(),
                Box::new(FakeVideo {
                    root: config.output_dir.clone(),
                }),
            )
            .unwrap();
            Self { root, jobs }
        }
        fn router(&self) -> Router {
            crate::router_with_video(Arc::new(TextRuntime), Some(Arc::clone(&self.jobs)))
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            self.jobs.shutdown();
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
    fn request(method: Method, path: &str, value: Value) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(value.to_string()))
            .unwrap()
    }
    async fn body(response: Response) -> Value {
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap()
    }
    async fn completed(app: &Router, id: &str) -> Value {
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let response = app
                    .clone()
                    .oneshot(request(Method::GET, &format!("/v1/videos/{id}"), json!({})))
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let job = body(response).await;
                if job["status"] == "completed" {
                    return job;
                }
                assert_ne!(job["status"], "failed", "{job}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("fixture render did not finish")
    }

    #[tokio::test]
    async fn video_is_disabled_by_default_and_discovery_stays_separate() {
        let app = crate::router(Arc::new(TextRuntime));
        let discovery = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/videos/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(discovery, json!({"object":"list","data":[]}));
        let chat = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(chat["data"].as_array().unwrap().len(), 1);
        assert_eq!(chat["data"][0]["id"], "text-model");
        let info = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/beholdd/info", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(info["video"]["enabled"], false);
        let response = app
            .oneshot(request(
                Method::POST,
                "/v1/videos",
                json!({"prompt":"coast"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body(response).await["error"]["code"], "video_unavailable");
    }

    #[tokio::test]
    async fn owned_video_submission_status_and_bounded_media_download_work() {
        let fixture = Fixture::new();
        let app = fixture.router();
        let models = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/videos/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(models["data"][0]["id"], WAN);
        let info = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/beholdd/info", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(info["video"]["execution_backend"], "diffusers-rocm");
        let response = app.clone().oneshot(request(Method::POST, "/v1/videos", json!({
            "model":WAN,"prompt":"coast","seconds":1,"size":"1280x704","seed":4_000_000_000u64
        }))).await.unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let submitted = body(response).await;
        let id = submitted["id"].as_str().unwrap();
        let job = completed(&app, id).await;
        assert_eq!(job["output"]["seed"], 4_000_000_000u64);
        assert_eq!(job["output"]["frames"], 5);
        let response = app
            .clone()
            .oneshot(request(
                Method::GET,
                &format!("/v1/videos/{id}/content"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "video/mp4");
        assert_eq!(
            response.headers()[header::CONTENT_LENGTH],
            MP4.len().to_string()
        );
        assert_eq!(
            response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .as_ref(),
            MP4
        );
        let chat = body(
            app.oneshot(request(Method::GET, "/v1/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(chat["data"].as_array().unwrap().len(), 1);
        assert_eq!(chat["data"][0]["id"], "text-model");
    }

    #[tokio::test]
    async fn unsupported_video_resolution_returns_a_clear_client_error() {
        let fixture = Fixture::new();
        let response = fixture
            .router()
            .oneshot(request(
                Method::POST,
                "/v1/videos",
                json!({"prompt":"coast","size":"832x480"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error = body(response).await;
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("1280x704 or 704x1280"));
    }

    #[tokio::test]
    async fn video_responses_do_not_expose_installation_paths_or_authentication_headers() {
        let fixture = Fixture::new();
        let app = fixture.router();
        let mut submission = request(Method::POST, "/v1/videos", json!({"prompt":"coast"}));
        let canary = format!("video-auth-canary-{}", std::process::id());
        submission.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {canary}").parse().unwrap(),
        );
        let submitted = body(app.clone().oneshot(submission).await.unwrap()).await;
        assert!(!submitted.to_string().contains(&canary));
        let id = submitted["id"].as_str().unwrap();
        completed(&app, id).await;
        for path in [
            "/v1/videos/models".to_owned(),
            "/v1/beholdd/info".to_owned(),
            format!("/v1/videos/{id}"),
        ] {
            let value = body(
                app.clone()
                    .oneshot(request(Method::GET, &path, json!({})))
                    .await
                    .unwrap(),
            )
            .await
            .to_string();
            assert!(
                !value.contains(fixture.root.to_string_lossy().as_ref()),
                "server installation path leaked: {path}"
            );
            assert!(
                !value.contains(&canary),
                "authorization header leaked: {path}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn completed_media_cannot_be_replaced_with_a_symbolic_link() {
        let fixture = Fixture::new();
        let app = fixture.router();
        let submitted = body(
            app.clone()
                .oneshot(request(
                    Method::POST,
                    "/v1/videos",
                    json!({"prompt":"coast"}),
                ))
                .await
                .unwrap(),
        )
        .await;
        let id = submitted["id"].as_str().unwrap();
        completed(&app, id).await;
        let target = fixture.root.join("outside.mp4");
        std::fs::write(&target, b"private file must not be served").unwrap();
        let output = fixture.root.join("outputs").join(id).join("video.mp4");
        std::fs::remove_file(&output).unwrap();
        std::os::unix::fs::symlink(&target, output).unwrap();
        let response = app
            .oneshot(request(
                Method::GET,
                &format!("/v1/videos/{id}/content"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert!(!body(response)
            .await
            .to_string()
            .contains("private file must not be served"));
    }

    #[tokio::test]
    async fn cancellation_only_changes_the_identified_job() {
        let fixture = Fixture::new();
        let app = fixture.router();
        let submitted = body(
            app.clone()
                .oneshot(request(
                    Method::POST,
                    "/v1/videos",
                    json!({"prompt":"wait"}),
                ))
                .await
                .unwrap(),
        )
        .await;
        let id = submitted["id"].as_str().unwrap();
        let next = body(
            app.clone()
                .oneshot(request(
                    Method::POST,
                    "/v1/videos",
                    json!({"prompt":"coast"}),
                ))
                .await
                .unwrap(),
        )
        .await;
        let next_id = next["id"].as_str().unwrap();
        let response = app
            .clone()
            .oneshot(request(
                Method::DELETE,
                &format!("/v1/videos/{id}"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(body(response).await["status"], "cancelled");
        assert_eq!(
            completed(&app, next_id).await["status"],
            "completed",
            "cancelling one job must not cancel the next one"
        );
        let response = app
            .oneshot(request(
                Method::GET,
                &format!("/v1/videos/{id}/content"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_ne!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn invalid_and_oversized_submissions_are_rejected_before_generation() {
        let fixture = Fixture::new();
        let app = fixture.router();
        let response = app
            .clone()
            .oneshot(request(
                Method::POST,
                "/v1/videos",
                json!({"prompt":"coast","unexpected":true}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            body(response).await["error"]["code"],
            "invalid_video_request"
        );
        let response = app
            .clone()
            .oneshot(request(
                Method::POST,
                "/v1/videos",
                json!({"prompt":"x".repeat(33000)}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body(response).await["error"]["code"], "request_too_large");
        let response = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/videos")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(body(response).await["error"]["code"], "invalid_json");
    }
}
