//! Tensors, dtypes and quantisation formats. The vocabulary every other
//! crate speaks.
//!
//! Owns: shapes, strides, dtype and quant-format definitions (MXFP4/E2M1, FP8-E4M3,
//! E8M0 scales, bf16), and the decode semantics of each.
//!
//! Does NOT own: any I/O, any arithmetic. If it reads a file or multiplies a matrix it
//! is in the wrong crate.
//!
//! Status: contract only. Nothing is implemented yet.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
