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
//! M1 implements only resident loading: [`ResidentWeight`] owns checkpoint bytes after
//! `beholdd-format` has read them. Streaming, caches, pinning and fit planning arrive in
//! M2; keeping the first API this small makes the ownership seam testable now.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

use std::ops::Range;

use anyhow::{anyhow, Context, Result};
use beholdd_format::{CheckpointId, Gguf, GgufTensor};

/// Supplies exact encoded weight ranges to a model.
///
/// This is the seam between model semantics and residency policy. A model names the
/// tensor bytes needed for an operation; a source decides whether those bytes come from
/// a resident allocation, a streaming cache, a prefetched buffer, or another strategy.
pub trait WeightSource {
    /// Identity of the checkpoint whose tensor locators this source accepts.
    fn checkpoint_id(&self) -> CheckpointId;

    /// Materialise a half-open byte range relative to `tensor`.
    fn load_range(&self, tensor: &GgufTensor, range: Range<u64>) -> Result<ResidentWeight>;
}

/// Correctness-first source that reads every requested range directly from a GGUF.
///
/// It has no cache and makes no streaming prediction. M2 can add sources with those
/// policies without changing architecture code.
#[derive(Debug, Clone, Copy)]
pub struct ResidentSource<'a> {
    checkpoint: &'a Gguf,
}

impl<'a> ResidentSource<'a> {
    /// Borrow a checkpoint as a direct resident source.
    pub fn new(checkpoint: &'a Gguf) -> Self {
        Self { checkpoint }
    }
}

impl WeightSource for ResidentSource<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.checkpoint.checkpoint_id()
    }

    fn load_range(&self, tensor: &GgufTensor, range: Range<u64>) -> Result<ResidentWeight> {
        ResidentWeight::load_slice(self.checkpoint, tensor, range)
    }
}

/// Raw checkpoint bytes held resident in host memory.
///
/// This type deliberately carries no row, column, layer or expert meaning. The format
/// layer owns where bytes come from, this layer owns their lifetime in memory, and the
/// model layer decides how the bytes are interpreted.
#[derive(Debug, PartialEq, Eq)]
pub struct ResidentWeight {
    bytes: Vec<u8>,
}

impl ResidentWeight {
    /// Load the complete encoded bytes of a located GGUF tensor into resident memory.
    pub fn load(checkpoint: &Gguf, tensor: &GgufTensor) -> Result<Self> {
        Self::load_slice(checkpoint, tensor, 0..tensor.nbytes()).with_context(|| {
            format!(
                "loading {}-byte tensor from GGUF shard {} at offset {}",
                tensor.nbytes(),
                tensor.shard(),
                tensor.offset()
            )
        })
    }

    /// Load a byte subrange of a located GGUF tensor into resident memory.
    ///
    /// `range` is half-open and relative to the tensor's start. Invalid, overflowing or
    /// out-of-bounds ranges are rejected by the checkpoint reader before any I/O.
    pub fn load_slice(checkpoint: &Gguf, tensor: &GgufTensor, range: Range<u64>) -> Result<Self> {
        checkpoint
            .resolve_tensor_slice(tensor, range.clone())
            .context("validating resident tensor slice before allocation")?;
        // The format preflight above has already established ordering, tensor bounds,
        // source identity and absolute shard bounds without allocating.
        let nbytes = range.end - range.start;
        let len = usize::try_from(nbytes).with_context(|| {
            format!(
                "resident tensor slice {}..{} ({nbytes} bytes) does not fit in address space",
                range.start, range.end
            )
        })?;

        // `vec![0; len]` aborts or panics on an impossible allocation. A checkpoint is
        // untrusted input, so make allocation failure an ordinary, actionable error.
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|err| {
            anyhow!(
                "cannot allocate {nbytes} resident bytes for tensor slice {}..{} in GGUF shard {}: {err}",
                range.start,
                range.end,
                tensor.shard()
            )
        })?;
        bytes.resize(len, 0);

        checkpoint.read_tensor_slice_into(tensor, range, &mut bytes)?;
        Ok(Self { bytes })
    }

    /// Borrow the resident bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Number of resident bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether this buffer owns no bytes.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Release the wrapper and return the owned bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl AsRef<[u8]> for ResidentWeight {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};

    use super::*;

    fn write_fixture(path: &Path) {
        let mut bytes = Vec::new();
        bytes.extend(b"GGUF");
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes()); // tensors
        bytes.extend(0u64.to_le_bytes()); // metadata

        let name = "weight";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(8u64.to_le_bytes());
        bytes.extend(24u32.to_le_bytes()); // ggml I8
        bytes.extend(0u64.to_le_bytes());

        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        bytes.extend(10u8..18);
        File::create(path).unwrap().write_all(&bytes).unwrap();
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("beholdd-memory-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_a_full_tensor_and_a_relative_slice() {
        let dir = tmpdir("resident");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();

        let full = ResidentWeight::load(&checkpoint, tensor).unwrap();
        assert_eq!(full.bytes(), &[10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(full.len(), 8);
        assert!(!full.is_empty());
        assert_eq!(full.as_ref(), full.bytes());

        let slice = ResidentWeight::load_slice(&checkpoint, tensor, 2..6).unwrap();
        assert_eq!(slice.into_bytes(), vec![12, 13, 14, 15]);

        let empty = ResidentWeight::load_slice(&checkpoint, tensor, 8..8).unwrap();
        assert!(empty.is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn invalid_slice_is_an_error_not_an_allocation_or_read() {
        let dir = tmpdir("invalid");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();

        let err = format!(
            "{:#}",
            ResidentWeight::load_slice(&checkpoint, tensor, 7..9).unwrap_err()
        );
        assert!(err.contains("outside a 8-byte tensor"), "got: {err}");

        let reversed = Range { start: 9, end: 7 };
        let err = format!(
            "{:#}",
            ResidentWeight::load_slice(&checkpoint, tensor, reversed).unwrap_err()
        );
        assert!(err.contains("invalid tensor byte slice 9..7"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
