//! In-process inference for games and Liz.
//!
//! No daemon, no ports, no HTTP. This exists as a first-class surface rather than an
//! afterthought because if the server is the only way in, embedded users get served by a
//! COPY of the engine that drifts -- which is precisely the rot beholdd v2 exists to
//! prevent, arriving by a different road.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
