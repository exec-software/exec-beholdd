//! The `.beholdd` home, config, registry and scheduling.
//!
//! Owns: runtime-folder layout, YAML config, the model registry, request scheduling, and
//! the threading policy that consumes `beholdd-kernel`'s granularity reports.
//!
//! Residency here is OBSERVED, never remembered: `loaded` is answered by probing, because
//! v1 shipped a liveness check that returned true for a zombie.
//!
//! Does NOT own: HTTP.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
