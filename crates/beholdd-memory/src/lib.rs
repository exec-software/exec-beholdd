//! Residency, streaming and the fit contract.
//!
//! Owns: residency, bounded weight-range caches, pinning, and `FitPolicy`
//! (Exact/Degrade/Refuse -- see docs/adr/0001-fit-contract.md). Generic prefetch will
//! build on the same format-neutral range seam; it is not implemented yet.
//!
//! Two measured rules govern the caches: LRU returns EXACTLY ZERO on a cyclic layer scan
//! and must be pinned-prefix there; model residency is demand-driven and LRU is correct
//! there. Getting them the wrong way round is its own bug.
//!
//! Does NOT own: model semantics.
//!
//! [`ResidentWeight`] keeps exact checkpoint bytes alive for an operation.
//! [`ResidentSource`] is the compatibility direct-read source and performs a positional
//! read for every request. [`FullyResidentSource`] eagerly packs every tensor payload
//! into one shared allocation, while [`StreamingSource`] adds the two deliberately
//! different M2 policies: a pinned prefix for cyclic scans and LRU for demand-driven
//! reads.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use beholdd_format::{CheckpointId, RangeReader, WeightLocator, WeightRange};

mod fit;
mod process;
mod storage;

pub use fit::{
    ExactStreamingPlan, FitDecision, FitDegradation, FitEstimate, FitEstimateError, FitRefusal,
    FullyResidentPlan, RefusalReason, StreamingFitDecision,
};
pub use process::{
    available_memory, process_memory, AvailableMemory, AvailableMemoryError, ProcessMemory,
    ProcessMemoryError,
};
pub use storage::{
    check_checkpoint_storage, classify_checkpoint_storage, require_safe_checkpoint_storage,
    ShardStorage, StorageAssessment, StorageClass, StorageOverride, StorageRefusal,
    StorageSafetyError,
};

/// What beholdd may give up when the requested model does not fit.
///
/// This is the public form of the contract accepted in ADR-0001. In particular,
/// [`FitPolicy::Exact`] may trade latency for fit, but never changes model arithmetic.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum FitPolicy {
    /// Never change what the model computes; stream exact bytes when it does not fit.
    #[default]
    Exact,
    /// Reduce fidelity-affecting resources, while identifying the change in the plan
    /// and the response.
    Degrade,
    /// Do not start; report the memory shortfall and the available alternatives.
    Refuse,
}

impl FitPolicy {
    /// Whether this policy permits an exact streaming plan when resident weights do not
    /// fit. Streaming changes latency, not arithmetic.
    pub const fn allows_streaming(self) -> bool {
        matches!(self, Self::Exact | Self::Degrade)
    }

    /// Whether this policy permits an explicitly reported semantic degradation.
    pub const fn allows_degradation(self) -> bool {
        matches!(self, Self::Degrade)
    }
}

impl fmt::Display for FitPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Exact => "exact",
            Self::Degrade => "degrade",
            Self::Refuse => "refuse",
        })
    }
}

/// Error returned when a fit policy is not one of its three stable spellings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseFitPolicyError {
    value: String,
}

impl fmt::Display for ParseFitPolicyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "unknown fit policy {:?}; expected exact, degrade, or refuse",
            self.value
        )
    }
}

impl std::error::Error for ParseFitPolicyError {}

impl FromStr for FitPolicy {
    type Err = ParseFitPolicyError;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "exact" => Ok(Self::Exact),
            "degrade" => Ok(Self::Degrade),
            "refuse" => Ok(Self::Refuse),
            _ => Err(ParseFitPolicyError {
                value: value.to_owned(),
            }),
        }
    }
}

/// Expected reuse pattern for one weight request.
///
/// The distinction is semantic, not a performance hint that a source may reinterpret:
/// cyclic scans use a pinned prefix because LRU provably thrashes on them, while demand
/// reads use LRU because their reuse is data-dependent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightAccess {
    /// Part of a stable scan repeated in the same order for every decode step.
    Cyclic,
    /// Selected from data at runtime, such as an embedding row or routed expert.
    Demand,
}

/// Supplies exact encoded weight ranges to a model.
///
/// This is the seam between model semantics and residency policy. A model names the
/// tensor bytes needed for an operation; a source decides whether those bytes come from
/// a resident allocation, a streaming cache, a prefetched buffer, or another strategy.
pub trait WeightSource: Send + Sync {
    /// Identity of the checkpoint whose tensor locators this source accepts.
    fn checkpoint_id(&self) -> CheckpointId;

    /// Materialise one checked half-open checkpoint byte range.
    ///
    /// `access` selects a retention policy only. It must never change the bytes returned.
    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight>;
}

/// Correctness-first direct-read source that reads every requested checkpoint range.
///
/// Despite its compatibility name, this does not keep the full checkpoint resident: it
/// has no cache and performs a positional read for every request. Use
/// [`FullyResidentSource`] when every tensor payload must be loaded before execution.
#[derive(Clone, Copy)]
pub struct ResidentSource<'a> {
    checkpoint: &'a dyn RangeReader,
}

impl fmt::Debug for ResidentSource<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResidentSource")
            .field("checkpoint_id", &self.checkpoint.checkpoint_id())
            .finish()
    }
}

impl<'a> ResidentSource<'a> {
    /// Borrow a checkpoint as a direct-read source.
    pub fn new(checkpoint: &'a dyn RangeReader) -> Self {
        Self { checkpoint }
    }
}

impl WeightSource for ResidentSource<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.checkpoint.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, _access: WeightAccess) -> Result<ResidentWeight> {
        ResidentWeight::load_range(self.checkpoint, range)
    }
}

/// Every encoded tensor payload packed into one shared resident allocation.
///
/// Construction reads the complete checkpoint transactionally before returning. Tensor
/// payloads are ordered by shard and disk offset while they are read, then packed without
/// checkpoint headers or alignment padding. Consequently [`Self::resident_bytes`] is exactly
/// the sum of encoded tensor bytes used by the fit planner. Requests return immutable
/// zero-copy views into the packed allocation and perform no further checkpoint I/O.
pub struct FullyResidentSource {
    checkpoint_id: CheckpointId,
    bytes: Arc<Vec<u8>>,
    tensors: HashMap<WeightLocator, Range<usize>>,
    resident_bytes: u64,
}

impl fmt::Debug for FullyResidentSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FullyResidentSource")
            .field("checkpoint_id", &self.checkpoint_id)
            .field("resident_bytes", &self.resident_bytes)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl FullyResidentSource {
    /// Load every tensor payload from `checkpoint` into one packed allocation.
    pub fn load(checkpoint: &dyn RangeReader) -> Result<Self> {
        let mut tensors = Vec::new();
        for tensor in checkpoint.locators() {
            tensors.try_reserve(1).map_err(|error| {
                anyhow!("cannot allocate fully resident weight-locator list: {error}")
            })?;
            tensors.push(tensor);
        }
        tensors.sort_unstable_by_key(|tensor| (tensor.shard(), tensor.start(), tensor.end()));

        // Non-empty encoded weights must not alias or overlap. Besides making the
        // packed-byte forecast untrustworthy, accepting overlaps lets a tiny malformed
        // file amplify into an arbitrarily large resident allocation. Empty tensors are
        // valid and may share the same [N,N] extent, so coalesce those harmless aliases.
        for pair in tensors.windows(2) {
            let previous = pair[0];
            let current = pair[1];
            if previous == current && current.nbytes() != 0 {
                return Err(anyhow!(
                    "duplicate non-empty weight locator in shard {} at {}..{}",
                    current.shard(),
                    current.start(),
                    current.end()
                ));
            }
        }
        tensors.dedup();
        let mut previous_nonempty: Option<WeightLocator> = None;
        for tensor in &tensors {
            if tensor.nbytes() == 0 {
                continue;
            }
            if let Some(previous) = previous_nonempty {
                if previous.shard() == tensor.shard() && tensor.start() < previous.end() {
                    return Err(anyhow!(
                        "overlapping weight locators in shard {}: {}..{} and {}..{}",
                        tensor.shard(),
                        previous.start(),
                        previous.end(),
                        tensor.start(),
                        tensor.end()
                    ));
                }
            }
            previous_nonempty = Some(*tensor);
        }
        let tensor_count = tensors.len();

        // Validate the entire index before computing or allocating the packed model.
        // A malformed reader must not turn an eventual refusal into a model-sized
        // speculative allocation.
        for tensor in &tensors {
            checkpoint
                .validate_range(&tensor.whole_range())
                .with_context(|| {
                    format!(
                        "validating weight in shard {} at {}..{} before resident allocation",
                        tensor.shard(),
                        tensor.start(),
                        tensor.end()
                    )
                })?;
        }

        let resident_bytes = tensors.iter().try_fold(0u64, |total, tensor| {
            total
                .checked_add(tensor.nbytes())
                .context("fully resident checkpoint byte count overflows")
        })?;
        let resident_len = usize::try_from(resident_bytes).with_context(|| {
            format!(
                "fully resident checkpoint has {resident_bytes} encoded bytes, which does not fit in this address space"
            )
        })?;

        // Reserving explicitly turns an impossible model allocation into an ordinary
        // error rather than the abort or panic that a direct `vec![0; len]` may cause.
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(resident_len).map_err(|error| {
            anyhow!(
                "cannot allocate {resident_bytes} bytes for a fully resident checkpoint: {error}"
            )
        })?;
        bytes.resize(resident_len, 0);

        let mut index = HashMap::new();
        index
            .try_reserve(tensor_count)
            .map_err(|error| anyhow!("cannot allocate fully resident tensor index: {error}"))?;
        let mut packed_start = 0usize;
        for tensor in tensors {
            let tensor_len = usize::try_from(tensor.nbytes()).with_context(|| {
                format!(
                    "weight in shard {} at {} has {} encoded bytes, which does not fit in this address space",
                    tensor.shard(),
                    tensor.start(),
                    tensor.nbytes()
                )
            })?;
            let packed_end = packed_start
                .checked_add(tensor_len)
                .context("fully resident packed tensor range overflows")?;
            checkpoint
                .read_range_into(&tensor.whole_range(), &mut bytes[packed_start..packed_end])
                .with_context(|| {
                    format!(
                        "preloading weight from shard {} at {}..{} into resident memory",
                        tensor.shard(),
                        tensor.start(),
                        tensor.end()
                    )
                })?;

            if index.insert(tensor, packed_start..packed_end).is_some() {
                return Err(anyhow!(
                    "duplicate weight locator in shard {} at {}..{}",
                    tensor.shard(),
                    tensor.start(),
                    tensor.end()
                ));
            }
            packed_start = packed_end;
        }
        debug_assert_eq!(packed_start, resident_len);

        Ok(Self {
            checkpoint_id: checkpoint.checkpoint_id(),
            bytes: Arc::new(bytes),
            tensors: index,
            resident_bytes,
        })
    }

    /// Exact number of encoded checkpoint bytes retained by this source.
    pub const fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }
}

impl WeightSource for FullyResidentSource {
    fn checkpoint_id(&self) -> CheckpointId {
        self.checkpoint_id
    }

    fn load_range(&self, range: &WeightRange, _access: WeightAccess) -> Result<ResidentWeight> {
        if range.checkpoint_id() != self.checkpoint_id {
            return Err(anyhow!(
                "weight range belongs to checkpoint {:?}, not source checkpoint {:?}",
                range.checkpoint_id(),
                self.checkpoint_id
            ));
        }
        let locator = range.locator();
        let packed = self.tensors.get(&locator).with_context(|| {
            format!(
                "weight locator in shard {} at {}..{} was not preloaded",
                locator.shard(),
                locator.start(),
                locator.end()
            )
        })?;
        let relative_start = usize::try_from(range.start() - locator.start())
            .context("fully resident tensor slice start does not fit in this address space")?;
        let relative_end = usize::try_from(range.end() - locator.start())
            .context("fully resident tensor slice end does not fit in this address space")?;
        let start = packed
            .start
            .checked_add(relative_start)
            .context("fully resident packed slice start overflows")?;
        let end = packed
            .start
            .checked_add(relative_end)
            .context("fully resident packed slice end overflows")?;
        if start < packed.start || end > packed.end {
            return Err(anyhow!(
                "fully resident packed slice {start}..{end} is outside tensor range {}..{}",
                packed.start,
                packed.end
            ));
        }
        ResidentWeight::shared_view(self.bytes.clone(), start..end)
    }
}

/// Independent byte limits for the two weight-cache policies.
///
/// The sum is checked when the configuration is constructed so every reported total is
/// exact. Neither cache allocates its budget up front.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheConfig {
    pinned_bytes: u64,
    demand_bytes: u64,
}

impl CacheConfig {
    /// Configure the maximum retained bytes for cyclic and demand-driven reads.
    pub fn new(pinned_bytes: u64, demand_bytes: u64) -> Result<Self> {
        pinned_bytes
            .checked_add(demand_bytes)
            .context("combined weight-cache budget overflows u64")?;
        Ok(Self {
            pinned_bytes,
            demand_bytes,
        })
    }

    /// Maximum bytes retained by the pinned cyclic prefix.
    pub fn pinned_bytes(self) -> u64 {
        self.pinned_bytes
    }

    /// Maximum bytes retained by the demand LRU.
    pub fn demand_bytes(self) -> u64 {
        self.demand_bytes
    }

    /// Combined maximum retained bytes.
    pub fn total_bytes(self) -> u64 {
        // Construction established that this cannot overflow.
        self.pinned_bytes + self.demand_bytes
    }
}

/// Snapshot of observable streaming-cache behaviour.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    requests: u64,
    hits: u64,
    misses: u64,
    read_bytes: u64,
    read_nanos: u64,
    evictions: u64,
    pinned_bytes: u64,
    demand_bytes: u64,
    pinned_entries: usize,
    demand_entries: usize,
}

impl CacheStats {
    /// Successful and failed lookup attempts, saturating at `u64::MAX`.
    pub fn requests(self) -> u64 {
        self.requests
    }

    /// Requests served from either cache, saturating at `u64::MAX`.
    pub fn hits(self) -> u64 {
        self.hits
    }

    /// Requests that required, or attempted, a checkpoint read.
    pub fn misses(self) -> u64 {
        self.misses
    }

    /// Bytes successfully fetched from the checkpoint, including uncached reads.
    pub fn read_bytes(self) -> u64 {
        self.read_bytes
    }

    /// Wall time spent allocating and filling buffers on cache misses.
    pub fn read_duration(self) -> Duration {
        Duration::from_nanos(self.read_nanos)
    }

    /// Bytes fetched per second during measured miss reads, or zero before any timed
    /// read completes.
    pub fn read_bytes_per_second(self) -> f64 {
        if self.read_nanos == 0 {
            0.0
        } else {
            self.read_bytes as f64 * 1_000_000_000.0 / self.read_nanos as f64
        }
    }

    /// Demand entries removed by LRU replacement.
    pub fn evictions(self) -> u64 {
        self.evictions
    }

    /// Bytes retained in the pinned cyclic prefix.
    pub fn pinned_bytes(self) -> u64 {
        self.pinned_bytes
    }

    /// Bytes retained in the demand LRU.
    pub fn demand_bytes(self) -> u64 {
        self.demand_bytes
    }

    /// Bytes retained by both caches.
    pub fn cached_bytes(self) -> u64 {
        self.pinned_bytes + self.demand_bytes
    }

    /// Number of pinned cyclic entries.
    pub fn pinned_entries(self) -> usize {
        self.pinned_entries
    }

    /// Number of demand-LRU entries.
    pub fn demand_entries(self) -> usize {
        self.demand_entries
    }

    /// Fraction of requests served from cache, or zero before the first request.
    pub fn hit_rate(self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct CacheKey {
    shard: usize,
    start: u64,
    end: u64,
}

#[derive(Debug)]
struct DemandEntry {
    weight: ResidentWeight,
    last_used: u64,
}

#[derive(Debug, Default)]
struct CacheState {
    pinned: HashMap<CacheKey, ResidentWeight>,
    demand: HashMap<CacheKey, DemandEntry>,
    pinning_closed: bool,
    clock: u64,
    requests: u64,
    hits: u64,
    misses: u64,
    read_bytes: u64,
    read_nanos: u64,
    evictions: u64,
    pinned_bytes: u64,
    demand_bytes: u64,
}

impl CacheState {
    fn stats(&self) -> CacheStats {
        CacheStats {
            requests: self.requests,
            hits: self.hits,
            misses: self.misses,
            read_bytes: self.read_bytes,
            read_nanos: self.read_nanos,
            evictions: self.evictions,
            pinned_bytes: self.pinned_bytes,
            demand_bytes: self.demand_bytes,
            pinned_entries: self.pinned.len(),
            demand_entries: self.demand.len(),
        }
    }

    fn request(&mut self) {
        self.requests = self.requests.saturating_add(1);
    }

    fn hit(&mut self) {
        self.hits = self.hits.saturating_add(1);
    }

    fn miss(&mut self) {
        self.misses = self.misses.saturating_add(1);
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }
}

/// Exact positional-read source with a bounded two-policy cache.
///
/// A cyclic request fills the pinned cache only while it extends the initial request
/// prefix. Once the next unique request does not fit, pinning closes permanently; later
/// small reads cannot turn the cache into a misleading non-prefix sample. Demand reads
/// use exact LRU replacement. Entries are shared with returned [`ResidentWeight`] values,
/// so a cache hit performs no checkpoint read and no byte copy.
pub struct StreamingSource<'a> {
    checkpoint: &'a dyn RangeReader,
    config: CacheConfig,
    state: Mutex<CacheState>,
}

impl fmt::Debug for StreamingSource<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingSource")
            .field("checkpoint_id", &self.checkpoint.checkpoint_id())
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<'a> StreamingSource<'a> {
    /// Create a streaming source with explicit pinned and demand-cache limits.
    pub fn new(checkpoint: &'a dyn RangeReader, config: CacheConfig) -> Self {
        Self {
            checkpoint,
            config,
            state: Mutex::new(CacheState::default()),
        }
    }

    /// Configured cache limits.
    pub fn config(&self) -> CacheConfig {
        self.config
    }

    /// Snapshot counters and currently retained bytes.
    pub fn stats(&self) -> Result<CacheStats> {
        let state = self
            .state
            .lock()
            .map_err(|_| anyhow!("streaming weight-cache lock is poisoned"))?;
        Ok(state.stats())
    }

    fn read(&self, range: &WeightRange, state: &mut CacheState) -> Result<ResidentWeight> {
        let started = Instant::now();
        let result = ResidentWeight::load_range(self.checkpoint, range);
        let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        state.read_nanos = state.read_nanos.saturating_add(elapsed);
        let weight = result?;
        state.read_bytes = state.read_bytes.saturating_add(weight.len() as u64);
        Ok(weight)
    }

    fn load_cyclic(
        &self,
        key: CacheKey,
        range: &WeightRange,
        nbytes: u64,
        state: &mut CacheState,
    ) -> Result<ResidentWeight> {
        if let Some(weight) = state.pinned.get(&key).cloned() {
            state.hit();
            return Ok(weight);
        }
        state.miss();

        if nbytes == 0 || state.pinning_closed {
            return self.read(range, state);
        }
        let Some(projected) = state.pinned_bytes.checked_add(nbytes) else {
            state.pinning_closed = true;
            return self.read(range, state);
        };
        if projected > self.config.pinned_bytes {
            state.pinning_closed = true;
            return self.read(range, state);
        }

        let weight = self.read(range, state)?;
        state.pinned.insert(key, weight.clone());
        state.pinned_bytes = projected;
        Ok(weight)
    }

    fn load_demand(
        &self,
        key: CacheKey,
        range: &WeightRange,
        nbytes: u64,
        state: &mut CacheState,
    ) -> Result<ResidentWeight> {
        if state.demand.contains_key(&key) {
            let stamp = state.next_stamp();
            let weight = {
                let entry = state
                    .demand
                    .get_mut(&key)
                    .expect("demand key was checked while the cache lock is held");
                entry.last_used = stamp;
                entry.weight.clone()
            };
            state.hit();
            return Ok(weight);
        }
        state.miss();
        let weight = self.read(range, state)?;
        if nbytes == 0 || nbytes > self.config.demand_bytes {
            return Ok(weight);
        }

        while state.demand_bytes > self.config.demand_bytes - nbytes {
            let victim = state
                .demand
                .iter()
                .min_by_key(|(candidate, entry)| (entry.last_used, **candidate))
                .map(|(candidate, _)| *candidate)
                .expect("a non-empty demand cache has an LRU entry");
            let removed = state
                .demand
                .remove(&victim)
                .expect("the selected demand-cache victim still exists");
            state.demand_bytes -= removed.weight.len() as u64;
            state.evictions = state.evictions.saturating_add(1);
        }

        let stamp = state.next_stamp();
        state.demand.insert(
            key,
            DemandEntry {
                weight: weight.clone(),
                last_used: stamp,
            },
        );
        state.demand_bytes += nbytes;
        Ok(weight)
    }
}

impl WeightSource for StreamingSource<'_> {
    fn checkpoint_id(&self) -> CheckpointId {
        self.checkpoint.checkpoint_id()
    }

    fn load_range(&self, range: &WeightRange, access: WeightAccess) -> Result<ResidentWeight> {
        self.checkpoint
            .validate_range(range)
            .context("validating streaming weight range before cache lookup")?;
        let nbytes = range.nbytes();
        let key = CacheKey {
            shard: range.shard(),
            start: range.start(),
            end: range.end(),
        };
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("streaming weight-cache lock is poisoned"))?;
        state.request();
        match access {
            WeightAccess::Cyclic => self.load_cyclic(key, range, nbytes, &mut state),
            WeightAccess::Demand => self.load_demand(key, range, nbytes, &mut state),
        }
    }
}

/// Raw checkpoint bytes held resident in host memory.
///
/// This type deliberately carries no row, column, layer or expert meaning. The format
/// layer owns where bytes come from, this layer owns their lifetime in memory, and the
/// model layer decides how the bytes are interpreted.
#[derive(Clone)]
pub struct ResidentWeight {
    bytes: Arc<Vec<u8>>,
    range: Range<usize>,
}

impl fmt::Debug for ResidentWeight {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResidentWeight")
            .field("allocation_bytes", &self.bytes.len())
            .field("range", &self.range)
            .finish()
    }
}

impl ResidentWeight {
    /// Load the complete encoded bytes of a format-neutral weight locator.
    pub fn load(checkpoint: &dyn RangeReader, locator: WeightLocator) -> Result<Self> {
        Self::load_range(checkpoint, &locator.whole_range()).with_context(|| {
            format!(
                "loading {}-byte weight from shard {} at offset {}",
                locator.nbytes(),
                locator.shard(),
                locator.start()
            )
        })
    }

    /// Resolve and load a byte subrange of a format-neutral weight locator.
    ///
    /// `range` is half-open and relative to the tensor's start. Invalid, overflowing or
    /// out-of-bounds ranges are rejected by the checkpoint reader before any I/O.
    pub fn load_slice(
        checkpoint: &dyn RangeReader,
        locator: WeightLocator,
        range: Range<u64>,
    ) -> Result<Self> {
        let range = locator
            .range(range)
            .context("validating resident weight slice before allocation")?;
        Self::load_range(checkpoint, &range)
    }

    /// Load one checked format-neutral checkpoint range into resident memory.
    pub fn load_range(checkpoint: &dyn RangeReader, range: &WeightRange) -> Result<Self> {
        checkpoint
            .validate_range(range)
            .context("validating resident weight range before allocation")?;
        let nbytes = range.nbytes();
        let len = usize::try_from(nbytes).with_context(|| {
            format!(
                "resident weight range {}..{} ({nbytes} bytes) does not fit in address space",
                range.start(),
                range.end()
            )
        })?;

        // `vec![0; len]` aborts or panics on an impossible allocation. A checkpoint is
        // untrusted input, so make allocation failure an ordinary, actionable error.
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(|err| {
            anyhow!(
                "cannot allocate {nbytes} resident bytes for weight range {}..{} in shard {}: {err}",
                range.start(),
                range.end(),
                range.shard()
            )
        })?;
        bytes.resize(len, 0);

        checkpoint.read_range_into(range, &mut bytes)?;
        let range = 0..bytes.len();
        Ok(Self {
            bytes: Arc::new(bytes),
            range,
        })
    }

    fn shared_view(bytes: Arc<Vec<u8>>, range: Range<usize>) -> Result<Self> {
        if range.end < range.start {
            return Err(anyhow!(
                "invalid resident byte view {}..{}",
                range.start,
                range.end
            ));
        }
        if range.end > bytes.len() {
            return Err(anyhow!(
                "resident byte view {}..{} is outside a {}-byte allocation",
                range.start,
                range.end,
                bytes.len()
            ));
        }
        Ok(Self { bytes, range })
    }

    /// Borrow the resident bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes[self.range.clone()]
    }

    /// Number of resident bytes.
    pub fn len(&self) -> usize {
        self.range.end - self.range.start
    }

    /// Whether this buffer owns no bytes.
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Release the wrapper and return owned bytes.
    ///
    /// This reuses the original allocation when the handle is a unique view of all its
    /// bytes. A cache hit or a subrange of a larger resident allocation is copied.
    pub fn into_bytes(self) -> Vec<u8> {
        let Self { bytes, range } = self;
        if range.start == 0 && range.end == bytes.len() {
            match Arc::try_unwrap(bytes) {
                Ok(bytes) => bytes,
                Err(bytes) => bytes.as_ref().clone(),
            }
        } else {
            bytes[range].to_vec()
        }
    }
}

impl PartialEq for ResidentWeight {
    fn eq(&self, other: &Self) -> bool {
        self.bytes() == other.bytes()
    }
}

impl Eq for ResidentWeight {}

impl AsRef<[u8]> for ResidentWeight {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{File, OpenOptions};
    use std::io::Write;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};

    use beholdd_format::{Gguf, GgufTensor, SafeTensors};

    use super::*;

    fn gguf_range(tensor: &GgufTensor, range: Range<u64>) -> WeightRange {
        tensor.locator().range(range).unwrap()
    }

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

    fn write_two_tensor_fixture(path: &Path) {
        let mut bytes = Vec::new();
        bytes.extend(b"GGUF");
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes()); // tensors
        bytes.extend(0u64.to_le_bytes()); // metadata

        for (name, len, offset) in [("first", 5u64, 0u64), ("second", 3, 32)] {
            bytes.extend((name.len() as u64).to_le_bytes());
            bytes.extend(name.as_bytes());
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(len.to_le_bytes());
            bytes.extend(24u32.to_le_bytes()); // ggml I8
            bytes.extend(offset.to_le_bytes());
        }

        while !bytes.len().is_multiple_of(32) {
            bytes.push(0);
        }
        let data_start = bytes.len();
        bytes.extend([10, 11, 12, 13, 14]);
        bytes.resize(data_start + 32, 0);
        bytes.extend([20, 21, 22]);
        File::create(path).unwrap().write_all(&bytes).unwrap();
    }

    fn write_two_tensor_safetensors_fixture(path: &Path) {
        let header = br#"{"first":{"dtype":"I8","shape":[5],"data_offsets":[0,5]},"second":{"dtype":"I8","shape":[3],"data_offsets":[5,8]}}"#;
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&[10, 11, 12, 13, 14, 20, 21, 22]).unwrap();
    }

    fn write_empty_alias_safetensors_fixture(path: &Path) {
        let header = br#"{"empty_a":{"dtype":"I8","shape":[0],"data_offsets":[0,0]},"empty_b":{"dtype":"I8","shape":[0],"data_offsets":[0,0]},"value":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut file = File::create(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header).unwrap();
        file.write_all(&[42]).unwrap();
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("beholdd-memory-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn assert_source_matrix(
        checkpoint: &dyn RangeReader,
        first: WeightLocator,
        second: WeightLocator,
    ) {
        let first_full = first.whole_range();
        let first_slice = first.range(1..4).unwrap();
        let second_full = second.whole_range();
        let second_slice = second.range(1..3).unwrap();
        let requests: [(WeightRange, &[u8]); 4] = [
            (first_full, &[10, 11, 12, 13, 14]),
            (first_slice, &[11, 12, 13]),
            (second_full, &[20, 21, 22]),
            (second_slice, &[21, 22]),
        ];

        let assert_all = |source: &dyn WeightSource| {
            for access in [WeightAccess::Cyclic, WeightAccess::Demand] {
                for (range, expected) in requests {
                    assert_eq!(
                        source.load_range(&range, access).unwrap().bytes(),
                        expected,
                        "wrong bytes for {range:?} with {access:?}"
                    );
                }
            }
        };

        let direct = ResidentSource::new(checkpoint);
        assert_all(&direct);

        let resident = FullyResidentSource::load(checkpoint).unwrap();
        assert_eq!(resident.resident_bytes(), 8);
        assert_all(&resident);

        let streamed = StreamingSource::new(checkpoint, CacheConfig::new(16, 16).unwrap());
        assert_all(&streamed);
        let initial = streamed
            .load_range(&first_full, WeightAccess::Cyclic)
            .unwrap();
        let hit = streamed
            .load_range(&first_full, WeightAccess::Cyclic)
            .unwrap();
        assert_eq!(initial.bytes(), &[10, 11, 12, 13, 14]);
        assert!(Arc::ptr_eq(&initial.bytes, &hit.bytes));
        assert!(streamed.stats().unwrap().hits() >= 1);
        assert!(streamed.stats().unwrap().cached_bytes() <= streamed.config().total_bytes());
    }

    fn assert_failure_matrix(
        checkpoint: &dyn RangeReader,
        local: WeightLocator,
        foreign: WeightLocator,
        path: &Path,
    ) {
        let direct = ResidentSource::new(checkpoint);
        let resident = FullyResidentSource::load(checkpoint).unwrap();
        let streamed = StreamingSource::new(checkpoint, CacheConfig::new(16, 16).unwrap());
        for source in [
            &direct as &dyn WeightSource,
            &resident as &dyn WeightSource,
            &streamed as &dyn WeightSource,
        ] {
            let foreign_error = source
                .load_range(&foreign.whole_range(), WeightAccess::Demand)
                .unwrap_err();
            let foreign_error = format!("{foreign_error:#}");
            assert!(
                foreign_error.contains("belongs to checkpoint"),
                "got: {foreign_error}"
            );
        }
        assert_eq!(streamed.stats().unwrap(), CacheStats::default());

        let reversed = local
            .range(Range { start: 2, end: 1 })
            .unwrap_err()
            .to_string();
        assert!(reversed.contains("invalid weight-relative byte range"));
        let oob = local
            .range(local.nbytes()..local.nbytes() + 1)
            .unwrap_err()
            .to_string();
        assert!(oob.contains("outside the"), "got: {oob}");
        assert_eq!(streamed.stats().unwrap(), CacheStats::default());

        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(local.end() - 1)
            .unwrap();
        let truncated = direct
            .load_range(&local.whole_range(), WeightAccess::Demand)
            .unwrap_err();
        let truncated = format!("{truncated:#}");
        assert!(
            truncated.contains("failed to fill whole buffer"),
            "got: {truncated}"
        );

        let failed_stream = StreamingSource::new(checkpoint, CacheConfig::new(16, 16).unwrap());
        let truncated = failed_stream
            .load_range(&local.whole_range(), WeightAccess::Demand)
            .unwrap_err();
        assert!(
            format!("{truncated:#}").contains("failed to fill whole buffer"),
            "got: {truncated:#}"
        );
        let stats = failed_stream.stats().unwrap();
        assert_eq!(stats.requests(), 1);
        assert_eq!(stats.misses(), 1);
        assert_eq!(stats.hits(), 0);
        assert_eq!(stats.read_bytes(), 0);
        assert_eq!(stats.cached_bytes(), 0);

        let truncated = FullyResidentSource::load(checkpoint).unwrap_err();
        assert!(
            format!("{truncated:#}").contains("failed to fill whole buffer"),
            "got: {truncated:#}"
        );
    }

    #[test]
    fn gguf_and_safetensors_share_the_same_direct_resident_and_streaming_contract() {
        let gguf_dir = tmpdir("format-matrix-gguf");
        let gguf_path = gguf_dir.join("m.gguf");
        write_two_tensor_fixture(&gguf_path);
        let gguf = Gguf::open(&gguf_path).unwrap();
        assert_source_matrix(
            &gguf,
            gguf.get("first").unwrap().locator(),
            gguf.get("second").unwrap().locator(),
        );

        let safetensors_dir = tmpdir("format-matrix-safetensors");
        let safetensors_path = safetensors_dir.join("m.safetensors");
        write_two_tensor_safetensors_fixture(&safetensors_path);
        let safetensors = SafeTensors::open(&safetensors_path).unwrap();
        assert_source_matrix(
            &safetensors,
            safetensors.get("first").unwrap().locator(),
            safetensors.get("second").unwrap().locator(),
        );

        std::fs::remove_dir_all(gguf_dir).ok();
        std::fs::remove_dir_all(safetensors_dir).ok();
    }

    #[test]
    fn gguf_and_safetensors_share_the_same_range_refusal_contract() {
        let gguf_dir = tmpdir("format-refusal-gguf");
        let gguf_path = gguf_dir.join("m.gguf");
        write_two_tensor_fixture(&gguf_path);
        let gguf = Gguf::open(&gguf_path).unwrap();
        let gguf_foreign = Gguf::open(&gguf_path).unwrap();
        assert_failure_matrix(
            &gguf,
            gguf.get("second").unwrap().locator(),
            gguf_foreign.get("second").unwrap().locator(),
            &gguf_path,
        );

        let safetensors_dir = tmpdir("format-refusal-safetensors");
        let safetensors_path = safetensors_dir.join("m.safetensors");
        write_two_tensor_safetensors_fixture(&safetensors_path);
        let safetensors = SafeTensors::open(&safetensors_path).unwrap();
        let safetensors_foreign = SafeTensors::open(&safetensors_path).unwrap();
        assert_failure_matrix(
            &safetensors,
            safetensors.get("second").unwrap().locator(),
            safetensors_foreign.get("second").unwrap().locator(),
            &safetensors_path,
        );

        std::fs::remove_dir_all(gguf_dir).ok();
        std::fs::remove_dir_all(safetensors_dir).ok();
    }

    #[test]
    fn fully_resident_source_coalesces_valid_empty_safetensors_aliases() {
        let dir = tmpdir("empty-safetensors-aliases");
        let path = dir.join("m.safetensors");
        write_empty_alias_safetensors_fixture(&path);
        let checkpoint = SafeTensors::open(&path).unwrap();
        let first = checkpoint.get("empty_a").unwrap().locator();
        let second = checkpoint.get("empty_b").unwrap().locator();
        assert_eq!(first, second);

        let source = FullyResidentSource::load(&checkpoint).unwrap();
        assert_eq!(source.resident_bytes(), 1);
        assert!(source
            .load_range(&first.whole_range(), WeightAccess::Demand)
            .unwrap()
            .is_empty());
        assert!(source
            .load_range(&second.whole_range(), WeightAccess::Cyclic)
            .unwrap()
            .is_empty());
        assert_eq!(
            source
                .load_range(
                    &checkpoint.get("value").unwrap().locator().whole_range(),
                    WeightAccess::Demand,
                )
                .unwrap()
                .bytes(),
            &[42]
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn loads_a_full_tensor_and_a_relative_slice() {
        let dir = tmpdir("resident");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();

        let full = ResidentWeight::load(&checkpoint, tensor.locator()).unwrap();
        assert_eq!(full.bytes(), &[10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(full.len(), 8);
        assert!(!full.is_empty());
        assert_eq!(full.as_ref(), full.bytes());

        let slice = ResidentWeight::load_slice(&checkpoint, tensor.locator(), 2..6).unwrap();
        assert_eq!(slice.into_bytes(), vec![12, 13, 14, 15]);

        let empty = ResidentWeight::load_slice(&checkpoint, tensor.locator(), 8..8).unwrap();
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
            ResidentWeight::load_slice(&checkpoint, tensor.locator(), 7..9).unwrap_err()
        );
        assert!(err.contains("outside the 8-byte weight"), "got: {err}");

        let reversed = Range { start: 9, end: 7 };
        let err = format!(
            "{:#}",
            ResidentWeight::load_slice(&checkpoint, tensor.locator(), reversed).unwrap_err()
        );
        assert!(
            err.contains("invalid weight-relative byte range 9..7"),
            "got: {err}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn fully_resident_source_packs_only_payloads_and_returns_shared_views() {
        let dir = tmpdir("fully-resident-packed");
        let path = dir.join("m.gguf");
        write_two_tensor_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let source = FullyResidentSource::load(&checkpoint).unwrap();

        assert_eq!(source.resident_bytes(), 8);
        assert_eq!(source.bytes.len(), 8);
        assert!(path.metadata().unwrap().len() > source.resident_bytes());
        assert_eq!(source.bytes.as_slice(), &[10, 11, 12, 13, 14, 20, 21, 22]);

        let first = checkpoint.get("first").unwrap();
        let second = checkpoint.get("second").unwrap();
        let first_full = gguf_range(first, 0..5);
        let first_slice = gguf_range(first, 1..4);
        let second_full = gguf_range(second, 0..3);
        let second_empty = gguf_range(second, 3..3);
        let full = source
            .load_range(&first_full, WeightAccess::Cyclic)
            .unwrap();
        let slice = source
            .load_range(&first_slice, WeightAccess::Demand)
            .unwrap();
        let other = source
            .load_range(&second_full, WeightAccess::Cyclic)
            .unwrap();
        let empty = source
            .load_range(&second_empty, WeightAccess::Demand)
            .unwrap();

        assert_eq!(full.bytes(), &[10, 11, 12, 13, 14]);
        assert_eq!(slice.bytes(), &[11, 12, 13]);
        assert_eq!(other.bytes(), &[20, 21, 22]);
        assert!(empty.is_empty());
        assert!(Arc::ptr_eq(&full.bytes, &slice.bytes));
        assert!(Arc::ptr_eq(&full.bytes, &other.bytes));
        assert!(Arc::ptr_eq(&full.bytes, &source.bytes));
        assert_ne!(full, slice);
        assert_eq!(
            slice,
            ResidentWeight::load_slice(&checkpoint, first.locator(), 1..4).unwrap()
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn fully_resident_source_performs_no_reads_after_preload() {
        let dir = tmpdir("fully-resident-no-reread");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();
        let source = FullyResidentSource::load(&checkpoint).unwrap();

        let replacement = [90, 91, 92, 93, 94, 95, 96, 97];
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.write_all_at(&replacement, tensor.offset()).unwrap();
        file.sync_all().unwrap();

        let resident = source
            .load_range(&gguf_range(tensor, 0..8), WeightAccess::Demand)
            .unwrap();
        assert_eq!(resident.bytes(), &[10, 11, 12, 13, 14, 15, 16, 17]);

        let direct = ResidentSource::new(&checkpoint)
            .load_range(&gguf_range(tensor, 0..8), WeightAccess::Demand)
            .unwrap();
        assert_eq!(direct.bytes(), replacement);
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn fully_resident_source_refuses_foreign_ranges_and_locators_refuse_invalid_slices() {
        let first_dir = tmpdir("fully-resident-source-first");
        let second_dir = tmpdir("fully-resident-source-second");
        let first_path = first_dir.join("m.gguf");
        let second_path = second_dir.join("m.gguf");
        write_fixture(&first_path);
        write_fixture(&second_path);
        let first = Gguf::open(&first_path).unwrap();
        let second = Gguf::open(&second_path).unwrap();
        let source = FullyResidentSource::load(&first).unwrap();

        let foreign = format!(
            "{:#}",
            source
                .load_range(
                    &gguf_range(second.get("weight").unwrap(), 0..2),
                    WeightAccess::Demand,
                )
                .unwrap_err()
        );
        assert!(
            foreign.contains("weight range belongs to checkpoint"),
            "got: {foreign}"
        );

        let tensor = first.get("weight").unwrap();
        let reversed = tensor
            .locator()
            .range(Range { start: 3, end: 2 })
            .unwrap_err()
            .to_string();
        assert!(reversed.contains("invalid weight-relative byte range 3..2"));

        let oob = tensor.locator().range(7..9).unwrap_err().to_string();
        assert!(oob.contains("outside the 8-byte weight"), "got: {oob}");
        std::fs::remove_dir_all(first_dir).ok();
        std::fs::remove_dir_all(second_dir).ok();
    }

    #[test]
    fn fully_resident_view_outlives_source_checkpoint_and_file() {
        let dir = tmpdir("fully-resident-view-lifetime");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let source = FullyResidentSource::load(&checkpoint).unwrap();
        let retained_range = gguf_range(checkpoint.get("weight").unwrap(), 2..6);
        let retained = source
            .load_range(&retained_range, WeightAccess::Demand)
            .unwrap();

        drop(source);
        drop(checkpoint);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(retained.bytes(), &[12, 13, 14, 15]);
        assert_eq!(retained.into_bytes(), vec![12, 13, 14, 15]);
    }

    #[test]
    fn fit_policy_has_stable_spelling_default_and_permissions() {
        assert_eq!(FitPolicy::default(), FitPolicy::Exact);
        for (policy, spelling, streaming, degradation) in [
            (FitPolicy::Exact, "exact", true, false),
            (FitPolicy::Degrade, "degrade", true, true),
            (FitPolicy::Refuse, "refuse", false, false),
        ] {
            assert_eq!(policy.to_string(), spelling);
            assert_eq!(spelling.parse::<FitPolicy>().unwrap(), policy);
            assert_eq!(policy.allows_streaming(), streaming);
            assert_eq!(policy.allows_degradation(), degradation);
        }
        let error = "auto".parse::<FitPolicy>().unwrap_err().to_string();
        assert_eq!(
            error,
            "unknown fit policy \"auto\"; expected exact, degrade, or refuse"
        );
        assert!("Exact".parse::<FitPolicy>().is_err());
    }

    #[test]
    fn cache_config_checks_and_reports_its_exact_budget() {
        let config = CacheConfig::new(7, 11).unwrap();
        assert_eq!(config.pinned_bytes(), 7);
        assert_eq!(config.demand_bytes(), 11);
        assert_eq!(config.total_bytes(), 18);
        assert_eq!(CacheConfig::default().total_bytes(), 0);
        assert!(CacheConfig::new(u64::MAX, 1).is_err());
    }

    #[test]
    fn cyclic_cache_pins_only_the_initial_request_prefix() {
        let dir = tmpdir("pinned-prefix");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();
        let source = StreamingSource::new(&checkpoint, CacheConfig::new(4, 0).unwrap());

        assert_eq!(
            source
                .load_range(&gguf_range(tensor, 0..2), WeightAccess::Cyclic)
                .unwrap()
                .bytes(),
            &[10, 11]
        );
        source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Cyclic)
            .unwrap();
        // This does not fit the two remaining bytes, so it closes the pinned prefix.
        source
            .load_range(&gguf_range(tensor, 2..5), WeightAccess::Cyclic)
            .unwrap();
        // A later small request would fit, but caching it would no longer be a prefix.
        source
            .load_range(&gguf_range(tensor, 5..6), WeightAccess::Cyclic)
            .unwrap();
        source
            .load_range(&gguf_range(tensor, 5..6), WeightAccess::Cyclic)
            .unwrap();

        let stats = source.stats().unwrap();
        assert_eq!(stats.requests(), 5);
        assert_eq!(stats.hits(), 1);
        assert_eq!(stats.misses(), 4);
        assert_eq!(stats.read_bytes(), 7);
        assert_eq!(stats.pinned_bytes(), 2);
        assert_eq!(stats.demand_bytes(), 0);
        assert_eq!(stats.cached_bytes(), 2);
        assert_eq!(stats.pinned_entries(), 1);
        assert_eq!(stats.demand_entries(), 0);
        assert_eq!(stats.hit_rate(), 0.2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn demand_cache_is_exact_lru_with_a_strict_byte_limit() {
        let dir = tmpdir("demand-lru");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();
        let source = StreamingSource::new(&checkpoint, CacheConfig::new(0, 4).unwrap());

        let a = source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Demand)
            .unwrap();
        let b = source
            .load_range(&gguf_range(tensor, 2..4), WeightAccess::Demand)
            .unwrap();
        assert_eq!(a.bytes(), &[10, 11]);
        assert_eq!(b.bytes(), &[12, 13]);
        let a_hit = source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Demand)
            .unwrap(); // A is newest.
        assert!(Arc::ptr_eq(&a.bytes, &a_hit.bytes));
        source
            .load_range(&gguf_range(tensor, 4..6), WeightAccess::Demand)
            .unwrap(); // evicts B.
        source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Demand)
            .unwrap(); // A survived.
        source
            .load_range(&gguf_range(tensor, 2..4), WeightAccess::Demand)
            .unwrap(); // B was evicted.
        assert_eq!(a.bytes(), &[10, 11], "an evicted handle remains valid");

        let stats = source.stats().unwrap();
        assert_eq!(stats.requests(), 6);
        assert_eq!(stats.hits(), 2);
        assert_eq!(stats.misses(), 4);
        assert_eq!(stats.read_bytes(), 8);
        assert_eq!(stats.evictions(), 2);
        assert_eq!(stats.demand_bytes(), 4);
        assert_eq!(stats.demand_entries(), 2);
        assert!(stats.cached_bytes() <= source.config().total_bytes());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn oversized_demand_read_bypasses_without_flushing_useful_entries() {
        let dir = tmpdir("demand-bypass");
        let path = dir.join("m.gguf");
        write_fixture(&path);
        let checkpoint = Gguf::open(&path).unwrap();
        let tensor = checkpoint.get("weight").unwrap();
        let source = StreamingSource::new(&checkpoint, CacheConfig::new(0, 2).unwrap());

        source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Demand)
            .unwrap();
        source
            .load_range(&gguf_range(tensor, 2..5), WeightAccess::Demand)
            .unwrap();
        source
            .load_range(&gguf_range(tensor, 0..2), WeightAccess::Demand)
            .unwrap();

        let stats = source.stats().unwrap();
        assert_eq!(stats.hits(), 1);
        assert_eq!(stats.misses(), 2);
        assert_eq!(stats.evictions(), 0);
        assert_eq!(stats.demand_bytes(), 2);
        assert_eq!(stats.demand_entries(), 1);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn streaming_source_refuses_foreign_locators_before_a_cache_lookup() {
        let first_dir = tmpdir("source-first");
        let second_dir = tmpdir("source-second");
        let first_path = first_dir.join("m.gguf");
        let second_path = second_dir.join("m.gguf");
        write_fixture(&first_path);
        write_fixture(&second_path);
        let first = Gguf::open(&first_path).unwrap();
        let second = Gguf::open(&second_path).unwrap();
        let source = StreamingSource::new(&first, CacheConfig::new(8, 8).unwrap());

        let error = source
            .load_range(
                &gguf_range(second.get("weight").unwrap(), 0..2),
                WeightAccess::Demand,
            )
            .unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("weight range belongs to checkpoint"));
        assert_eq!(source.stats().unwrap(), CacheStats::default());

        let reversed = Range { start: 3, end: 2 };
        let error = first
            .get("weight")
            .unwrap()
            .locator()
            .range(reversed)
            .unwrap_err()
            .to_string();
        assert!(error.contains("invalid weight-relative byte range"));
        assert_eq!(source.stats().unwrap(), CacheStats::default());
        std::fs::remove_dir_all(&first_dir).ok();
        std::fs::remove_dir_all(&second_dir).ok();
    }
}
