//! The `Device` trait and its implementations.
//!
//! Owns: `cpu` (the correctness reference and a real target on unified memory), `vulkan`
//! (the first accelerated backend), and `hag` -- our own AMDGPU DRM path, which is why
//! this trait exists at all: going under the graphics API is where explicit residency and
//! our own allocator live.
//!
//! A trait with one implementation is a guess. Vulkan lands first so that `hag` arrives
//! into a seam that has already been proven by a second implementation.
//!
//! Does NOT own: which model is running.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
