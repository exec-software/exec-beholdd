//! Bridge blocking inference callbacks to a bounded, asynchronous SSE body.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, ensure, Result};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use beholdd_runtime::Generation;
use serde::Serialize;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, mpsc::error::TrySendError, OwnedSemaphorePermit};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use super::{ApiError, ErrorEnvelope, STREAM_QUEUE};

// Borrow the model, response ID and text instead of building a JSON tree and
// an intermediate String per token. Both OpenAI routes emit one choice.
#[derive(Serialize)]
pub(super) struct CompletionChunk<'a, C> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub model: &'a str,
    pub choices: [C; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

impl<C: Serialize> CompletionChunk<'_, C> {
    pub(super) fn into_event(self) -> Event {
        Event::default()
            .json_data(self)
            .expect("serializable completion chunk")
    }
}

#[derive(Serialize)]
pub(super) struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

impl From<&Generation> for Usage {
    fn from(generation: &Generation) -> Self {
        Self {
            prompt_tokens: generation.prompt_tokens,
            completion_tokens: generation.completion_tokens,
            total_tokens: generation
                .prompt_tokens
                .saturating_add(generation.completion_tokens),
        }
    }
}

pub(super) struct StreamSender {
    queue: mpsc::Sender<Event>,
    runtime: Handle,
    stall_timeout: Duration,
    timed_out: AtomicBool,
}

impl StreamSender {
    fn new(queue: mpsc::Sender<Event>, stall_timeout: Duration) -> Self {
        Self {
            queue,
            runtime: Handle::current(),
            stall_timeout,
            timed_out: AtomicBool::new(false),
        }
    }

    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            !self.timed_out.load(Ordering::Relaxed),
            "stream receiver stalled"
        );
        ensure!(!self.queue.is_closed(), "stream receiver disconnected");
        Ok(())
    }

    pub(super) fn send(&self, event: Event) -> Result<()> {
        self.enqueue([event])
    }

    pub(super) fn finish(&self, terminal: Event) -> Result<()> {
        // A stalled client must not leave a success/usage chunk queued without
        // its matching [DONE]. Acquire capacity for both before publishing either.
        self.enqueue([terminal, Event::default().data("[DONE]")])
    }

    pub(super) fn error(&self, error: ApiError) {
        let _ = self.send(error_event(error));
    }

    // Called only from the blocking worker. A healthy stream needs neither a
    // timer nor a runtime transition; quiet loading/prefill has no deadline.
    fn enqueue<const N: usize>(&self, events: [Event; N]) -> Result<()> {
        self.check()?;
        let permits = match self.queue.try_reserve_many(N) {
            Ok(permits) => permits,
            Err(TrySendError::Closed(_)) => return Err(anyhow!("stream receiver disconnected")),
            Err(TrySendError::Full(_)) => self.runtime.block_on(async {
                tokio::time::timeout(self.stall_timeout, self.queue.reserve_many(N))
                    .await
                    .map_err(|_| {
                        // Don't start a second wait to send an error, or resume
                        // generation if a runtime swallowed a callback error.
                        self.timed_out.store(true, Ordering::Relaxed);
                        anyhow!("stream receiver stalled")
                    })?
                    .map_err(|_| anyhow!("stream receiver disconnected"))
            })?,
        };
        for (permit, event) in permits.zip(events) {
            permit.send(event);
        }
        Ok(())
    }
}

fn error_event(error: ApiError) -> Event {
    Event::default()
        .event("error")
        .json_data(ErrorEnvelope { error: error.body })
        .expect("serializable error envelope")
}

pub(super) fn stream_admitted(
    permit: OwnedSemaphorePermit,
    initial: Option<Event>,
    stall_timeout: Duration,
    generate: impl FnOnce(&StreamSender) + Send + 'static,
) -> Response {
    let (queue, receiver) = mpsc::channel(STREAM_QUEUE);
    if let Some(initial) = initial {
        // A fresh bounded queue always has room for the Chat role.
        let _ = queue.try_send(initial);
    }
    let sender = Arc::new(StreamSender::new(queue, stall_timeout));
    tokio::spawn(async move {
        if sender.check().is_err() {
            return;
        }
        let worker_sender = Arc::clone(&sender);
        let worker = tokio::task::spawn_blocking(move || {
            // Disconnect and timeout request cancellation, but must never
            // admit another inference until this worker has actually retired.
            let _permit = permit;
            if worker_sender.check().is_ok() {
                generate(&worker_sender);
            }
        });
        if let Err(error) = worker.await {
            if sender.check().is_ok() {
                let _ = sender
                    .queue
                    .send_timeout(error_event(ApiError::join(error)), stall_timeout)
                    .await;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn terminal_reservation_recovers_when_the_client_resumes_reading() {
        let (queue, mut receiver) = mpsc::channel(2);
        let sender = StreamSender::new(queue, Duration::from_secs(3));
        sender.send(Event::default().data("first")).unwrap();
        let worker =
            tokio::task::spawn_blocking(move || sender.finish(Event::default().data("usage")));
        // The two-slot reservation takes the remaining slot while waiting
        // for the client to release the first. Never rely on a timed sleep.
        tokio::time::timeout(Duration::from_secs(2), async {
            while receiver.capacity() != 0 {
                assert!(!worker.is_finished());
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(receiver.len(), 1);
        assert!(receiver.recv().await.is_some());
        worker.await.unwrap().unwrap();
        assert_eq!(receiver.len(), 2);
        assert!(receiver.recv().await.is_some());
        assert!(receiver.recv().await.is_some());
        assert!(receiver.recv().await.is_none());
    }

    #[tokio::test]
    async fn timeout_remains_cancelled_after_capacity_returns() {
        let (queue, mut receiver) = mpsc::channel(2);
        let sender = StreamSender::new(queue, Duration::from_millis(25));
        sender.send(Event::default().data("first")).unwrap();
        let sender = tokio::task::spawn_blocking(move || {
            assert!(sender.finish(Event::default().data("usage")).is_err());
            sender
        })
        .await
        .unwrap();
        assert_eq!(receiver.len(), 1);
        assert!(receiver.try_recv().is_ok());
        assert_eq!(receiver.capacity(), 2);
        assert!(sender.check().is_err());
        assert!(sender.send(Event::default().data("late")).is_err());
        assert!(sender.finish(Event::default().data("usage")).is_err());
        assert!(receiver.is_empty());
    }
}
