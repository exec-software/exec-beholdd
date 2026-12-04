//! Audio HTTP translates requests and streams files; model execution stays in runtime.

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
use beholdd_runtime::audio::AudioJobs;
use beholdd_runtime::video::VideoError;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{ApiError, AppState};

const MAX_REQUEST_BYTES: usize = 32 * 1024;
const MAX_MEDIA_BYTES: u64 = 64 * 1024 * 1024;
const CHUNK_BYTES: usize = 64 * 1024;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/audio/models", get(models))
        .route("/v1/audio/generations", post(submit))
        .route("/v1/audio/generations/:id", get(status).delete(cancel))
        .route("/v1/audio/generations/:id/content", get(content))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
}

fn required(state: &AppState) -> Result<Arc<AudioJobs>, ApiError> {
    state.audio.clone().ok_or_else(|| {
        ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Audio generation is not configured on this Beholdd server.",
            "server_error",
            None,
            "audio_unavailable",
        )
    })
}

fn runtime_error(error: VideoError) -> ApiError {
    match error {
        VideoError::Invalid(message) => ApiError::invalid(message, None, "invalid_audio_request"),
        VideoError::NotFound => ApiError::new(
            StatusCode::NOT_FOUND,
            "The audio job was not found.",
            "invalid_request_error",
            Some("id"),
            "audio_not_found",
        ),
        VideoError::Busy => ApiError::new(
            StatusCode::TOO_MANY_REQUESTS,
            "The audio queue is full or unavailable.",
            "server_error",
            None,
            "audio_busy",
        ),
        VideoError::Failed(message) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            "server_error",
            None,
            "audio_error",
        ),
    }
}

fn job_id(path: Result<Path<String>, PathRejection>) -> Result<String, ApiError> {
    path.map(|Path(id)| id)
        .map_err(|error| ApiError::invalid(error.body_text(), Some("id"), "invalid_audio_id"))
}

async fn models(State(state): State<AppState>) -> Json<Value> {
    Json(
        state
            .audio
            .as_ref()
            .map(|audio| audio.models())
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
                "Audio requests must not exceed 32 KiB.",
                "invalid_request_error",
                None,
                "request_too_large",
            )
        } else {
            ApiError::json(error)
        }
    })?;
    let audio = required(&state)?;
    let job = tokio::task::spawn_blocking(move || audio.submit(request))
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
    let audio = required(&state)?;
    tokio::task::spawn_blocking(move || audio.get(&id))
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
    let audio = required(&state)?;
    tokio::task::spawn_blocking(move || audio.cancel(&id))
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
    let audio = required(&state)?;
    let (file, size) = tokio::task::spawn_blocking(move || {
        // The runtime confines this path to the completed job's output directory.
        let path = audio.content(&id)?;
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
            .map_err(|error| VideoError::Failed(format!("Could not open audio: {error}")))?;
        let metadata = file
            .metadata()
            .map_err(|error| VideoError::Failed(format!("Could not inspect audio: {error}")))?;
        if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_MEDIA_BYTES {
            return Err(VideoError::Failed(
                "The audio is empty or exceeds the 64 MiB limit.".into(),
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
                            "The generated audio was truncated during transfer.",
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
        .header(header::CONTENT_TYPE, "audio/wav")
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
                "audio_response_error",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{Method, Request};
    use beholdd_runtime::audio::{AudioModelConfig, EFFECTS_MODEL};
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
            anyhow::bail!("audio request must not reach text inference")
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
            let mut bytes = vec![0u8; 44 + 96000];
            bytes[..4].copy_from_slice(b"RIFF");
            bytes[4..8].copy_from_slice(&96036u32.to_le_bytes());
            bytes[8..12].copy_from_slice(b"WAVE");
            bytes[12..16].copy_from_slice(b"fmt ");
            bytes[16..20].copy_from_slice(&16u32.to_le_bytes());
            bytes[20..22].copy_from_slice(&1u16.to_le_bytes());
            bytes[22..24].copy_from_slice(&1u16.to_le_bytes());
            bytes[24..28].copy_from_slice(&48000u32.to_le_bytes());
            bytes[28..32].copy_from_slice(&96000u32.to_le_bytes());
            bytes[32..34].copy_from_slice(&2u16.to_le_bytes());
            bytes[34..36].copy_from_slice(&16u16.to_le_bytes());
            bytes[36..40].copy_from_slice(b"data");
            bytes[40..44].copy_from_slice(&96000u32.to_le_bytes());
            std::fs::write(path.join("audio.wav"), bytes)?;
            Ok(VideoOutput {
                path: format!("{id}/audio.wav"),
                output: json!({"seconds":1.0,"sample_rate":48000,"channels":1,"seed":request["seed"],"format":"wav"}),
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
    async fn audio_disabled_discovery_does_not_advertise_unsupported_runtime() {
        let app = crate::router(Arc::new(Runtime));
        let response = app
            .clone()
            .oneshot(request(Method::GET, "/v1/audio/models", json!({})))
            .await
            .unwrap();
        assert_eq!(body(response).await["data"], json!([]));
        let response = app
            .oneshot(request(
                Method::POST,
                "/v1/audio/generations",
                json!({"prompt":"coast"}),
            ))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
    #[tokio::test]
    async fn audio_http_job_content_and_validation_are_isolated_from_chat() {
        let root = std::env::temp_dir().join(format!("beholdd-audio-http-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let config = AudioModelConfig {
            model: EFFECTS_MODEL.into(),
            python: root.join("python"),
            worker: root.join("worker.py"),
            model_dir: root.join("model"),
            output_dir: root.join("output"),
        };
        let jobs =
            AudioJobs::with_engine(config.clone(), Box::new(Fake(config.output_dir))).unwrap();
        let app = crate::router_with_audio(Arc::new(Runtime), None, None, Some(jobs.clone()));
        let info = body(
            app.clone()
                .oneshot(request(Method::GET, "/v1/audio/models", json!({})))
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(info["data"][0]["id"], EFFECTS_MODEL);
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
                "/v1/audio/generations",
                json!({"model":EFFECTS_MODEL,"kind":"effects","seconds":1,"prompt":"coast","seed":42}),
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
                        .oneshot(request(
                            Method::GET,
                            &format!("/v1/audio/generations/{id}"),
                            json!({}),
                        ))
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
                &format!("/v1/audio/generations/{id}/content"),
                json!({}),
            ))
            .await
            .unwrap();
        assert_eq!(content.status(), StatusCode::OK);
        assert_eq!(content.headers()[header::CONTENT_TYPE], "audio/wav");
        assert_eq!(content.headers()[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
        assert_eq!(
            content
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .len(),
            96044
        );
        for invalid in [
            json!({"prompt":"coast","width":1025}),
            json!({"prompt":"coast","mask":"/etc/passwd"}),
        ] {
            let response = app
                .clone()
                .oneshot(request(Method::POST, "/v1/audio/generations", invalid))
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
