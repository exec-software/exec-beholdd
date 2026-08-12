//! OpenAI-compatible HTTP.
//!
//! Owns: /v1/chat/completions with SSE, /v1/models, health, and tool-call translation
//! between a model's native format and the OpenAI shape.
//!
//! Does NOT own: inference. If this crate computes anything, the layering has failed.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
