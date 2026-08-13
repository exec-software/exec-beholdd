//! Checkpoint readers.
//!
//! Owns: safetensors and GGUF parsing, tensor discovery, byte-range resolution, and the
//! geometry of an on-disk expert.
//!
//! Does NOT own: what the tensors MEAN. A reader that knows the word `attention` has
//! reached into `beholdd-model`.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod gguf;
pub mod safetensors;

pub use gguf::{CheckpointId, GgmlType, Gguf, GgufTensor};
pub use safetensors::{SafeTensors, TensorInfo};
