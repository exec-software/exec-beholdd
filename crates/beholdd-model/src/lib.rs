//! Architectures.
//!
//! The extension point. The architectures we care most about DO NOT EXIST YET -- Liz is
//! not a transformer and the next experiment will not be either -- so an in-house
//! architecture is the primary case and a public one is the same mechanism.
//!
//! Three levels, cheapest first:
//!   1. declarative -- a spec in `.beholdd/archs/*.yaml`, no code compiled
//!   2. composed    -- Rust assembling published operators (DS4's compressor lives here)
//!   3. novel op    -- a new kernel, which then becomes available to levels 1 and 2
//!
//! The test of whether this is real: a level-1 or level-2 architecture must be
//! indistinguishable, in performance AND tooling, from one shipped in-tree.
//!
//! Does NOT own: where weights come from.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
