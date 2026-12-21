//! Single-file identity checks for the explicitly qualified native HAG graphs.
//!
//! Use the handle retained by GGUF for both verification and weight reads. The
//! deployment must keep the file immutable. Metadata checks detect ordinary edits
//! and replacement, but cannot lock out an adversarial writer.

use std::fs::Metadata;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use beholdd_format::{Gguf, RangeReader};
use sha2::{Digest, Sha256};

pub(crate) const HASH_CHUNK: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStamp {
    device: u64,
    inode: u64,
    bytes: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileStamp {
    fn from_metadata(m: Metadata) -> Result<Self> {
        ensure!(m.is_file(), "pinned HAG checkpoint is not a regular file");
        Ok(Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            modified: (m.mtime(), m.mtime_nsec()),
            changed: (m.ctime(), m.ctime_nsec()),
        })
    }

    pub(crate) fn single(checkpoint: &Gguf, bytes: u64) -> Result<Self> {
        ensure!(
            checkpoint.shard_count() == 1 && checkpoint.shard_len(0) == Some(bytes),
            "pinned HAG checkpoint requires one file of exactly {bytes} bytes"
        );
        let stamp = Self::from_metadata(checkpoint.shard_metadata(0)?)?;
        ensure!(stamp.bytes == bytes, "pinned HAG checkpoint extent changed");
        stamp.unchanged(&checkpoint.shards()[0])?;
        Ok(stamp)
    }

    pub(crate) fn unchanged(self, path: &Path) -> Result<()> {
        let metadata = std::fs::metadata(path).context("reading pinned HAG checkpoint identity")?;
        ensure!(
            Self::from_metadata(metadata)? == self,
            "pinned HAG checkpoint changed; unload it"
        );
        Ok(())
    }

    pub(crate) fn check_source(self, checkpoint: &Gguf) -> Result<()> {
        ensure!(
            Self::from_metadata(checkpoint.shard_metadata(0)?)? == self,
            "open HAG checkpoint changed during preparation"
        );
        self.unchanged(&checkpoint.shards()[0])
    }

    /// Call after memory admission, before opening the device. Check again
    /// after the last control callback, which may itself have blocked.
    pub(crate) fn digest(
        self,
        checkpoint: &Gguf,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<[u8; 32]> {
        self.check_source(checkpoint)?;
        let digest = hash_reader(
            self.bytes,
            |offset, buffer| {
                checkpoint.read_range_into(0, offset..offset + buffer.len() as u64, buffer)
            },
            control,
        )?;
        self.check_source(checkpoint)?;
        Ok(digest)
    }
}

pub(crate) fn hash_reader(
    bytes: u64,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<()>,
    control: &mut dyn FnMut() -> Result<()>,
) -> Result<[u8; 32]> {
    ensure!(bytes > 0, "empty pinned checkpoint");
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(HASH_CHUNK)
        .context("allocating checkpoint hash scratch")?;
    buffer.resize(HASH_CHUNK, 0u8);
    let mut hasher = Sha256::new();
    let mut offset = 0u64;
    while offset < bytes {
        control()?;
        let n = usize::try_from((bytes - offset).min(HASH_CHUNK as u64))?;
        read(offset, &mut buffer[..n])?;
        control()?;
        hasher.update(&buffer[..n]);
        offset += n as u64;
    }
    control()?;
    Ok(hasher.finalize().into())
}
