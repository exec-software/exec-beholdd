//! Residency, streaming and the fit contract.
//!
//! Owns: the streaming expert cache, pinning, prefetch, and `FitPolicy`
//! (Exact/Degrade/Refuse -- see docs/adr/0001-fit-contract.md).
//!
//! Two measured rules govern the caches: LRU returns EXACTLY ZERO on a cyclic layer scan
//! and must be pinned-prefix there; model residency is demand-driven and LRU is correct
//! there. Getting them the wrong way round is its own bug.
//!
//! Does NOT own: model semantics.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
