//! Native text embeddings. The configured task is checked before any model work.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::ensure;
use axum::extract::{rejection::JsonRejection, Json, State};
use beholdd_runtime::{
    EmbeddingError, Embeddings, ModelTask, EMBEDDING_WIDTH, MAX_EMBEDDING_BATCH,
};
use serde::{Deserialize, Deserializer, Serialize};

use super::{validate_model_task, ApiError, AppState, CancelOnDrop};

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Batch(Vec<String>),
}

// An omitted option has a default. Explicit null is not a format or dimension.
fn present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EmbeddingRequest {
    model: String,
    input: Input,
    #[serde(default, deserialize_with = "present")]
    dimensions: Option<usize>,
    #[serde(default, deserialize_with = "present")]
    encoding_format: Option<String>,
}

#[derive(Serialize)]
pub(super) struct EmbeddingList {
    object: &'static str,
    model: String,
    data: Vec<Embedding>,
    usage: Usage,
}

#[derive(Serialize)]
struct Embedding {
    object: &'static str,
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: usize,
    total_tokens: usize,
}

pub(super) async fn embed(
    State(state): State<AppState>,
    payload: Result<Json<EmbeddingRequest>, JsonRejection>,
) -> Result<Json<EmbeddingList>, ApiError> {
    let request = payload.map_err(ApiError::json)?.0;
    let inputs = match request.input {
        Input::Text(text) => vec![text],
        Input::Batch(batch) => batch,
    };
    if !(1..=MAX_EMBEDDING_BATCH).contains(&inputs.len())
        || inputs.iter().any(|text| text.trim().is_empty())
    {
        return Err(ApiError::runtime(EmbeddingError::InvalidInput.into()));
    }
    let width = request.dimensions.unwrap_or(EMBEDDING_WIDTH);
    if !(1..=EMBEDDING_WIDTH).contains(&width) {
        return Err(ApiError::runtime(EmbeddingError::InvalidDimensions.into()));
    }
    if !matches!(request.encoding_format.as_deref(), None | Some("float")) {
        return Err(ApiError::invalid(
            "only float encoding is supported",
            Some("encoding_format"),
            "unsupported_value",
        ));
    }
    validate_model_task(&state, &request.model, ModelTask::Embedding)?;

    let permit = state
        .admission
        .acquire_owned()
        .await
        .map_err(ApiError::admission)?;
    let cancelled = Arc::new(AtomicBool::new(false));
    let mut cancel_on_drop = CancelOnDrop::new(cancelled.clone());
    let worker = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        // Disconnects signal cancellation but cannot release the permit while
        // the blocking runtime still owns the model or its scratch storage.
        let _permit = permit;
        let mut control = || {
            ensure!(
                !cancelled.load(Ordering::Acquire),
                "embedding request cancelled"
            );
            Ok(())
        };
        control()?;
        let Embeddings {
            vectors,
            prompt_tokens,
        } = state.runtime.embed_controlled(
            &request.model,
            &inputs,
            request.dimensions,
            &mut control,
        )?;
        control()?;
        // Validate the entire batch before serialization. serde_json would
        // otherwise turn non-finite values into null entries in a success reply.
        ensure!(
            vectors.len() == inputs.len()
                && vectors
                    .iter()
                    .all(|row| row.len() == width && row.iter().all(|v| v.is_finite())),
            "runtime returned an invalid embedding batch"
        );
        let data = vectors
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| Embedding {
                object: "embedding",
                index,
                embedding,
            })
            .collect();
        Ok(EmbeddingList {
            object: "list",
            model: request.model,
            data,
            usage: Usage {
                prompt_tokens,
                total_tokens: prompt_tokens,
            },
        })
    })
    .await;
    cancel_on_drop.disarm();
    worker
        .map_err(ApiError::join)?
        .map(Json)
        .map_err(ApiError::runtime)
}
