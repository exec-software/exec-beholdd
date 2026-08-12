//! The arithmetic, per ISA.
//!
//! Owns: matmul, matvec, norms, rope, softmax, activation quantisation -- with an
//! AVX-512 path, a NEON path and a scalar reference that is never deleted, because it is
//! the oracle everything else is diffed against.
//!
//! Two results from the previous engine are baked into the design here:
//! decode belongs in the register file (`vpermps` IS a 16-entry float table, and E2M1 has
//! exactly 16 values -- 4.2x), and a kernel must be able to report the GRANULARITY of the
//! work it is about to do, because region size, not thread count, is what cost 9.5x.
//!
//! Does NOT own: threading policy. It reports; the scheduler decides.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
