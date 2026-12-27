//! Reusable payload storage for a serialized packed-weight scan. This is
//! not a cache: every checkout performs a fresh, exact checkpoint read.

use super::{PhysicalRead, RangeReader, ResidentWeight, WeightRange};
use anyhow::{anyhow, ensure, Context, Result};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Instant;

type Slot = Mutex<Arc<Vec<u8>>>;

pub(super) struct TileBuffers {
    // Serialize slot selection, not the reads. A detached reader must not
    // appear to occupy both slots as it moves from probing one to the next.
    checkout: Mutex<()>,
    first: Slot,
    second: Option<Slot>,
    tile_bytes: usize,
}

impl TileBuffers {
    pub(super) fn new(max_tile_bytes: u64, read_ahead: bool) -> Result<Self> {
        ensure!(
            max_tile_bytes > 0,
            "tile buffers require a positive tile size"
        );
        let count = if read_ahead { 2 } else { 1 };
        let total = max_tile_bytes
            .checked_mul(count)
            .context("tile buffer size overflow")?;
        ensure!(
            total <= isize::MAX as u64,
            "tile buffers exceed address space"
        );
        let tile_bytes = usize::try_from(max_tile_bytes)?;
        let allocate = || -> Result<Slot> {
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(tile_bytes)
                .context("allocating packed tile buffer")?;
            bytes.resize(tile_bytes, 0);
            Ok(Mutex::new(Arc::new(bytes)))
        };
        Ok(Self {
            checkout: Mutex::new(()),
            first: allocate()?,
            second: read_ahead.then(allocate).transpose()?,
            tile_bytes,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.tile_bytes as u64 * if self.second.is_some() { 2 } else { 1 }
    }

    fn slots(&self) -> impl Iterator<Item = &Slot> {
        std::iter::once(&self.first).chain(self.second.as_ref())
    }

    pub(super) fn in_use(&self) -> usize {
        let Ok(_checkout) = self.checkout.lock() else {
            return self.slots().count();
        };
        self.slots()
            .filter(|slot| {
                // Diagnostic only. Checkout itself always requires exclusive
                // access through Arc::get_mut, not a reference-count snapshot.
                !slot
                    .try_lock()
                    .is_ok_and(|owner| Arc::strong_count(&owner) == 1)
            })
            .count()
    }

    pub(super) fn is_poisoned(&self) -> bool {
        self.checkout.is_poisoned() || self.slots().any(Mutex::is_poisoned)
    }

    pub(super) fn read(&self, checkpoint: &dyn RangeReader, range: &WeightRange) -> PhysicalRead {
        // Both the foreground lookup and the complete speculative phase
        // validate the checkpoint identity and range before reaching here.
        if range.nbytes() > self.tile_bytes as u64 {
            return PhysicalRead::refused(anyhow!(
                "weight range of {} bytes exceeds the {}-byte tile buffer",
                range.nbytes(),
                self.tile_bytes
            ));
        }
        let len = range.nbytes() as usize;
        let Ok(checkout) = self.checkout.lock() else {
            return PhysicalRead::refused(anyhow!("tile checkout lock is poisoned"));
        };
        for slot in self.slots() {
            // Never wait on a reader, a retained handle or the calling thread
            // itself. Only this slot's lock spans I/O, never a cache/flight lock.
            let mut owner = match slot.try_lock() {
                Ok(owner) => owner,
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Poisoned(_)) => {
                    return PhysicalRead::refused(anyhow!("packed tile buffer is poisoned"));
                }
            };
            let Some(bytes) = Arc::get_mut(&mut owner) else {
                continue;
            };
            drop(checkout);
            // Preserve the initialized tail. Short reads expose just the
            // requested prefix; a partially failed refill publishes nothing.
            let started = Instant::now();
            let read = checkpoint.read_range_into(range, &mut bytes[..len]);
            let result = read.map(|()| ResidentWeight {
                bytes: Arc::clone(&owner),
                range: 0..len,
            });
            return PhysicalRead::completed(started, result);
        }
        PhysicalRead::refused(anyhow!(
            "no free packed tile buffer; release the previous tile before reading another"
        ))
    }
}
