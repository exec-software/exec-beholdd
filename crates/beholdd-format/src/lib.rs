//! Checkpoint readers.
//!
//! Owns: safetensors and GGUF parsing, tensor discovery, checked byte-range resolution,
//! and physical contiguity discovery.
//!
//! Does NOT own: what the tensors MEAN. A reader that knows the word `attention` has
//! reached into `beholdd-model`.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};

pub mod gguf;
pub mod safetensors;

pub use gguf::{GgmlType, Gguf, GgufTensor};
pub use safetensors::{SafeTensors, TensorInfo};

static NEXT_CHECKPOINT_ID: AtomicU64 = AtomicU64::new(1);

/// Identity of one opened checkpoint and every weight locator it issued.
///
/// Byte offsets have meaning only inside the checkpoint that produced them. This ID is
/// intentionally opaque: consumers can compare it, but cannot manufacture an identity
/// for a different file with a coincidentally compatible layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CheckpointId(u64);

impl CheckpointId {
    pub(crate) fn fresh() -> Result<Self> {
        NEXT_CHECKPOINT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
                value.checked_add(1)
            })
            .map(Self)
            .map_err(|_| anyhow::anyhow!("exhausted in-process checkpoint identities"))
    }
}

/// Opaque location of one complete encoded weight inside an opened checkpoint.
///
/// A locator is format-neutral: GGUF and safetensors issue the same type, while model
/// and memory code need know only the checkpoint, shard, and checked byte extent. Its
/// fields are private so callers cannot forge a stale checkpoint identity or invalid
/// extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightLocator {
    checkpoint_id: CheckpointId,
    shard: usize,
    start: u64,
    end: u64,
}

impl WeightLocator {
    pub(crate) fn new(
        checkpoint_id: CheckpointId,
        shard: usize,
        offset: u64,
        nbytes: u64,
    ) -> Result<Self> {
        let end = offset.checked_add(nbytes).with_context(|| {
            format!("weight byte extent overflows: shard {shard}, offset {offset}, length {nbytes}")
        })?;
        Ok(Self {
            checkpoint_id,
            shard,
            start: offset,
            end,
        })
    }

    /// Checkpoint that issued this locator.
    pub fn checkpoint_id(self) -> CheckpointId {
        self.checkpoint_id
    }

    /// Index in the checkpoint's ordered shard list.
    pub fn shard(self) -> usize {
        self.shard
    }

    /// Absolute start byte within the shard.
    pub fn start(self) -> u64 {
        self.start
    }

    /// Absolute exclusive end byte within the shard.
    pub fn end(self) -> u64 {
        self.end
    }

    /// Encoded byte length.
    pub fn nbytes(self) -> u64 {
        self.end - self.start
    }

    /// Resolve a weight-relative byte range into a checked absolute range.
    pub fn range(self, relative: Range<u64>) -> Result<WeightRange> {
        relative.end.checked_sub(relative.start).with_context(|| {
            format!(
                "invalid weight-relative byte range {}..{}",
                relative.start, relative.end
            )
        })?;
        if relative.end > self.nbytes() {
            bail!(
                "weight-relative byte range {}..{} is outside the {}-byte weight",
                relative.start,
                relative.end,
                self.nbytes()
            );
        }
        let start = self.start.checked_add(relative.start).with_context(|| {
            format!(
                "weight-relative byte range {}..{} overflows shard offset {}",
                relative.start, relative.end, self.start
            )
        })?;
        let end = self.start.checked_add(relative.end).with_context(|| {
            format!(
                "weight-relative byte range {}..{} overflows shard offset {}",
                relative.start, relative.end, self.start
            )
        })?;
        debug_assert!(end <= self.end);
        Ok(WeightRange {
            locator: self,
            start,
            end,
        })
    }

    /// The checked range covering this entire weight.
    pub fn whole_range(self) -> WeightRange {
        WeightRange {
            locator: self,
            start: self.start,
            end: self.end,
        }
    }
}

/// A checked absolute byte range belonging to one [`WeightLocator`].
///
/// The parent locator remains attached so a resident or prefetched subrange can map
/// back to the complete stored weight without guessing from overlapping intervals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightRange {
    locator: WeightLocator,
    start: u64,
    end: u64,
}

impl WeightRange {
    /// Complete weight from which this range was resolved.
    pub fn locator(self) -> WeightLocator {
        self.locator
    }

    /// Checkpoint that issued the parent locator.
    pub fn checkpoint_id(self) -> CheckpointId {
        self.locator.checkpoint_id()
    }

    /// Index in the checkpoint's ordered shard list.
    pub fn shard(self) -> usize {
        self.locator.shard()
    }

    /// Absolute start byte within the shard.
    pub fn start(self) -> u64 {
        self.start
    }

    /// Absolute exclusive end byte within the shard.
    pub fn end(self) -> u64 {
        self.end
    }

    /// Byte length of this range.
    pub fn nbytes(self) -> u64 {
        self.end - self.start
    }
}

/// Concurrent-safe positional byte-range reader for an opened checkpoint.
///
/// Implementations perform exact positional reads rather than mutating a shared file
/// cursor. A single reader may therefore serve demand loads and prefetches concurrently.
/// Every read must reject ranges issued by another checkpoint, missing shards, ranges
/// beyond the recorded shard length, buffer-size mismatches, and short underlying reads.
pub trait RangeReader: Send + Sync {
    /// Identity shared by this reader and its locators.
    fn checkpoint_id(&self) -> CheckpointId;

    /// Every complete weight locator issued by this checkpoint.
    fn locators(&self) -> Box<dyn Iterator<Item = WeightLocator> + '_>;

    /// Number of opened shard files.
    fn shard_count(&self) -> usize;

    /// Recorded length of one shard, or `None` when the index is invalid.
    fn shard_len(&self, shard: usize) -> Option<u64>;

    /// Refuse a foreign, missing-shard or out-of-bounds range without allocating or
    /// reading payload bytes.
    fn validate_range(&self, range: &WeightRange) -> Result<()> {
        validate_range_bounds(self, range)
    }

    /// Read exactly `range.nbytes()` into an equally sized buffer.
    fn read_range_into(&self, range: &WeightRange, buf: &mut [u8]) -> Result<()>;
}

fn validate_range_bounds<R: RangeReader + ?Sized>(reader: &R, range: &WeightRange) -> Result<()> {
    if range.checkpoint_id() != reader.checkpoint_id() {
        bail!(
            "weight range belongs to checkpoint {:?}, not source checkpoint {:?}",
            range.checkpoint_id(),
            reader.checkpoint_id()
        );
    }
    let Some(shard_len) = reader.shard_len(range.shard()) else {
        bail!(
            "weight range names shard {}, checkpoint has {} shards",
            range.shard(),
            reader.shard_count()
        );
    };
    if range.end() > shard_len {
        bail!(
            "weight range {}..{} is outside shard {}, which is {shard_len} bytes",
            range.start(),
            range.end(),
            range.shard()
        );
    }
    Ok(())
}

pub(crate) fn validate_range_read<R: RangeReader + ?Sized>(
    reader: &R,
    range: &WeightRange,
    buf: &[u8],
) -> Result<()> {
    reader.validate_range(range)?;
    let buf_len = u64::try_from(buf.len()).context("buffer length does not fit in u64")?;
    if buf_len != range.nbytes() {
        bail!(
            "buffer is {buf_len} bytes, but weight range {}..{} in shard {} is {} bytes",
            range.start(),
            range.end(),
            range.shard(),
            range.nbytes()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locator_resolves_checked_ranges_and_retains_parent() {
        let locator = WeightLocator::new(CheckpointId::fresh().unwrap(), 3, 100, 20).unwrap();
        let range = locator.range(4..11).unwrap();
        assert_eq!(range.locator(), locator);
        assert_eq!(range.shard(), 3);
        assert_eq!(range.start(), 104);
        assert_eq!(range.end(), 111);
        assert_eq!(range.nbytes(), 7);
        assert_eq!(locator.whole_range().nbytes(), 20);
    }

    #[test]
    fn locator_rejects_reversed_out_of_bounds_and_overflowing_extents() {
        let checkpoint = CheckpointId::fresh().unwrap();
        let locator = WeightLocator::new(checkpoint, 0, 100, 20).unwrap();

        let error = locator
            .range(Range { start: 9, end: 4 })
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid weight-relative byte range 9..4"));

        let error = locator.range(19..21).unwrap_err().to_string();
        assert!(error.contains("outside the 20-byte weight"));

        let error = WeightLocator::new(checkpoint, 0, u64::MAX - 1, 4)
            .unwrap_err()
            .to_string();
        assert!(error.contains("weight byte extent overflows"));
    }
}
