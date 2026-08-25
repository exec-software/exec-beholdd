//! Native model configuration, lazy residency, and serialized inference scheduling.
//!
//! The runtime owns model discovery and execution policy. HTTP-specific request shapes,
//! chat templates, and tool-call conventions deliberately live above this crate.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod config;
mod native;

pub use config::{ModelConfig, RuntimeConfig, DEFAULT_RUNTIME_HEADROOM_BYTES};
pub use native::NativeRuntime;

use anyhow::Result;

/// Observable state for one configured model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Stable model identifier accepted by generation requests.
    pub id: String,
    /// Whether this process currently holds a bound model and executable weight source.
    pub loaded: bool,
}

/// One already-rendered completion prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateRequest {
    /// Configured model identifier.
    pub model: String,
    /// Prompt text, including any special tokens rendered by the caller.
    pub prompt: String,
    /// Maximum number of content tokens to emit.
    pub max_new_tokens: usize,
}

/// Why generation finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model selected its EOS token.
    Stop,
    /// The caller's maximum token count was reached.
    Length,
}

/// Completed generation and usage accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// Decoded UTF-8 content, excluding the stop token.
    pub text: String,
    /// Emitted content token IDs, excluding the stop token.
    pub token_ids: Vec<u32>,
    /// Number of encoded prompt tokens evaluated.
    pub prompt_tokens: usize,
    /// Number of content tokens emitted.
    pub completion_tokens: usize,
    /// Condition that ended generation.
    pub finish_reason: FinishReason,
}

/// Synchronous, object-safe inference boundary shared by HTTP and embedded callers.
pub trait InferenceRuntime: Send + Sync {
    /// List configured models and their process-observed residency.
    fn models(&self) -> Result<Vec<ModelInfo>>;

    /// Generate from an already-rendered prompt, delivering only valid UTF-8 chunks.
    fn generate(
        &self,
        request: GenerateRequest,
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<Generation>;

    /// Generate while polling a fallible serving-control callback independently of text.
    ///
    /// Runtimes with long admission, loading, or prefill phases should override this and
    /// invoke `control` at safe progress boundaries. The default preserves compatibility
    /// for alternate runtimes by checking once before their existing generation method.
    fn generate_controlled(
        &self,
        request: GenerateRequest,
        control: &mut (dyn FnMut() -> Result<()> + Send),
        on_text: &mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> Result<Generation> {
        control()?;
        self.generate(request, on_text)
    }
}
