//! Checkpoint readers.
//!
//! Owns: safetensors and GGUF parsing, tensor discovery, byte-range resolution, and the
//! geometry of an on-disk expert.
//!
//! Does NOT own: what the tensors MEAN. A reader that knows the word `attention` has
//! reached into `beholdd-model`.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
