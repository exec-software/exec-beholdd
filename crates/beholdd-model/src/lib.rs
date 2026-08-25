//! Architectures.
//!
//! The extension point. The architectures we care most about DO NOT EXIST YET -- Liz is
//! not a transformer and the next experiment will not be either -- so an in-house
//! architecture is the primary case and a public one is the same mechanism.
//!
//! Three levels, cheapest first:
//!   1. declarative -- a spec in `.beholdd/archs/*.yaml`, no code compiled
//!   2. composed    -- Rust assembling published operators
//!   3. novel op    -- a new kernel, which then becomes available to levels 1 and 2
//!
//! `qwen3moe` is a level-2 architecture and the first one, chosen because it is the
//! plainest thing we run.
//!
//! Does NOT own: where weights come from.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

pub mod artifact;
pub mod execution;
pub mod qwen3moe;
pub mod tokenizer;

pub use qwen3moe::{
    BlockOutput, Config, DecodeOutput, ForwardOutput, GenerateOutput, GenerationFinishReason,
    Qwen3Moe, StepRoute, WeightMemory,
};
pub use tokenizer::Qwen2Tokenizer;
