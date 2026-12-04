//! Image HTTP translates requests and streams files; model execution stays in runtime.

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
use beholdd_runtime::image::ImageJobs;
use beholdd_runtime::video::VideoError;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{ApiError, AppState};

const MAX_REQUEST_BYTES: usize = 32 * 1024;
const MAX_MEDIA_BYTES: u64 = 32 * 1024 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/images/models", get(models))
        .route("/v1/images", post(submit))
        .route("/v1/images/:id", get(status).delete(cancel))
        .route("/v1/images/:id/content", get(content))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
}

fn required(state: &AppState) -> Result<Arc<ImageJobs>, ApiError> {
    state.image.clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Image generation is not configured on this Beholdd server.",
            "server_error",
            None,
            "image_unavailable",
        )
    })
}

fn runtime_error(error: VideoError) -> ApiError {
    match error {
        VideoError::Invalid(message) => ApiError::invalid(message, None, "invalid_image_request"),
        VideoError::NotFound => ApiError::new(
            StatusCode::NOT_FOUND,
            "The image job was not found.",
            "invalid_request_error",
            Some("id"),
            "image_not_found",
        ),
        VideoError::Busy => ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "The image queue is full or unavailable.",
            "server_error",
            None,
            "image_busy",
        ),
        VideoError::Failed(message) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            "server_error",
            None,
            "image_error",
        ),
    }
}

fn job_id(path: Result<Path<String>, PathRejection>) -> Result<String, ApiError> {
    path.map(|Path(id)| id)
        .map_err(|error| ApiError::invalid(error.body_text(), Some("id"), "invalid_image_id"))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(
        state
            .image
            .as_ref()
            .map(|image| image.models())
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
                "Image requests must not exceed 32 KiB.",
                "invalid_request_error",
                None,
                "request_too_large",
            )
        } else {
            ApiError::json(error)
        }
    })?;
    let image = required(&state)?;
    let job = tokio::task::spawn_blocking(move || image.submit(request))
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
    let image = required(&state)?;
    tokio::task::spawn_blocking(move || image.get(&id))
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
    let image = required(&state)?;
    tokio::task::spawn_blocking(move || image.cancel(&id))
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
    let image = required(&state)?;
    let (file, size) = tokio::task::spawn_blocking(move || {
        // The runtime confines this path to the completed job's output directory.
        let path = image.content(&id)?;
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
            .map_err(|error| VideoError::Failed(format!("Could not open image: {error}")))?;
        let metadata = file
            .metadata()
            .map_err(|error| VideoError::Failed(format!("Could not inspect image: {error}")))?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_MEDIA_BYTES {
            return Err(VideoError::Failed(
                "The image is empty or exceeds the 32 MiB limit.".into(),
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
                            "The generated image was truncated during transfer.",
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
        .header(header::CONTENT_TYPE, "image/png")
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
                "image_response_error",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{Method, Request};
    use beholdd_runtime::image::{ImageConfig, IMAGE_MODEL};
    use beholdd_runtime::video::{VideoEngine, VideoOutput};
    use beholdd_runtime::{GenerateRequest, Generation, InferenceRuntime, ModelInfo};
    use http_body_util::BodyExt;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::time::Duration;
    use tower::ServiceExt;

    struct Runtime;
    impl InferenceRuntime for Runtime {
        fn models(&self) -> anyhow::Result<Vec<ModelInfo>> {
            Ok(vec![])
        }
        fn generate(
            &self,
            _: GenerateRequest,
            _: &mut (dyn FnMut(&str) -> anyhow::Result<()> + Send),
        ) -> anyhow::Result<Generation> {
            anyhow::bail!("image request must not reach text inference")
        }
    }
    struct Fake(PathBuf);
    impl VideoEngine for Fake {
        fn render(
            &mut self,
            id: &str,
            request: &Value,
            _: &AtomicBool,
            _: &mut dyn FnMut(f64, &str),
        ) -> anyhow::Result<VideoOutput> {
            let path = self.0.join(id);
            std::fs::create_dir(&path)?;
            let mut bytes = [0u8; 33];
            bytes[..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
            bytes[8..12].copy_from_slice(&13u32.to_be_bytes());
            bytes[12..16].copy_from_slice(b"IHDR");
            bytes[16..20].copy_from_slice(&1024u32.to_be_bytes());
            bytes[20..24].copy_from_slice(&1024u32.to_be_bytes());
            std::fs::write(path.join("image.png"), bytes)?;
            Ok(VideoOutput {
                path: format!("{id}/image.png"),
                output: json!({"width":1024,"height":1024,"seed":request["seed"],"format":"png"}),
                notes: vec![],
            })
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
    #[tokio::test]
    async fn image_disabled_discovery_does_not_advertise_unsupported_runtime() {
        let app = crate::router(Arc::new(Runtime));
        let response = app
            .clone()
            .oneshot(request(Method::GET, "/v1/images/models", json!({})))
            .await
            .unwrap();
        assert_eq!(body(response).await["data"], json!([]));
        let response = app
            .oneshot(request(
                Method::POST,
                "/v1/images",
                json!({"prompt":"coast"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    #[tokio::test]
    async fn image_http_job_content_and_validation_are_isolated_from_chat() {
        let root = std::env::temp_dir().join(format!("beholdd-image-http-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let config = ImageConfig {
            model: IMAGE_MODEL.into(),
            python: root.join("python"),
            worker: root.join("worker.py"),
            model_dir: root.join("model"),
            output_dir: root.join("output"),
            steps: 9,
        };
        let jobs =
            ImageJobs::with_engine(config.clone(), Box::new(Fake(config.output_dir))).unwrap();
        let app = crate::router_with_media(Arc::new(Runtime), None, Some(jobs.clone()));
        let info = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/images/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(info["data"][0]["id"], IMAGE_MODEL);
        let text = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(text["data"], json!([]));
        let response = app
            .clone()
            .oneshot(request(
                Method::POST,
                "/v1/images",
                json!({"prompt":"coast","seed":42}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let record = body(response).await;
        let id = record["id"].as_str().unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let job = body(
                    app.clone()
                        .oneshot(request(Method::GET, &format!("/v1/images/{id}"), json!({})))
                        .await
                        .unwrap(),
                )
                .await;
                if job["status"] == "completed" {
                    break;
                }
                assert_ne!(job["status"], "failed", "{job}");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        let content = app
            .clone()
            .oneshot(request(
                Method::GET,
                &format!("/v1/images/{id}/content"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::OK);
        assert_eq!(content.headers()[header::CONTENT_TYPE], "image/png");
        assert_eq!(content.headers()[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(
            content
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .len(),
            33
        );
        for invalid in [
            json!({"prompt":"coast","width":1025}),
            json!({"prompt":"coast","mask":"/etc/passwd"}),
        ] {
            let response = app
                .clone()
                .oneshot(request(Method::POST, "/v1/images", invalid))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        jobs.shutdown();
        drop(app);
        drop(jobs);
        std::fs::remove_dir_all(root).unwrap();
    }
}
