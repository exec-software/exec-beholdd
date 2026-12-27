//! Experimental resident HAG execution: bounded linear, activation and attention.
//!
//! One native queue holds an immutable program library, a packed-weight arena, a tensor
//! arena and a bounded auxiliary arena for private scratch and immutable parameters.
//! A logical batch executes in list order with one synchronous physical submission
//! per overwrite linear/SwiGLU and two per scaled-add linear (matvec then add).
//! Explicit Qwen3-VL groups share a fence across independent overwrites:
//! two or four same-weight linear rows, or four contiguous RMSNorm rows
//! per stage (one normalization fence, then one weighting fence).
//! Ordinary lists stay ordered.
//! Unweighted RMSNorm uses one submission; weighted RMSNorm uses private resident
//! scratch and a following pointwise multiply stage. Parameters are immutable, while input
//! and weight tensor values are read when the recorded command executes.
//! RoPE reads resident coefficients and updates disjoint coordinate pairs in place.
//! Incremental causal attention reads resident caches without appending to them;
//! each query/head uses ordered QK, stable softmax and PV dispatches with private scratch.
//! Standalone attention records fixed geometry and emits one descriptor at a time.
//! Q8_0 embedding lookup decodes one selected packed row in one submission, retaining
//! a four-byte dummy for the unchanged three-descriptor ABI. Each batch shares one
//! private workspace across its ordered operators and interns immutable scalar bits.
//! The explicit Qwen35 probe profile replaces only its private library/admission:
//! Q4_K/Q6_K linear and row decode, plus full-width RMS up to 5120 elements whose
//! pointwise weight stage is sliced to the existing 4096-element multiply limit.
//! The separate Qwen3-VL probe uses Q4_K/Q5_K/Q6_K/IQ4_XS linear programs
//! and Q4_K row lookup. Its vector operations retain the dense 4096-element cap.
//! The isolated Qwen3-VL vision library admits F16 projections, affine LayerNorm,
//! two GELUs, scaled residuals, axial RoPE and bidirectional attention.
//! The multimodal probe unifies those VL libraries and adds a bit-preserving
//! device-local copy for handing a visual row to the language graph.
//! All probe profiles can separately scan up to 65,536 resident F32 values for finiteness.
//! Dispatches contain descriptors only; each batch retains its distinct allocations.
//! Empty SwiGLU/RoPE are retained no-ops with no physical submission. Intermediate tensors stay
//! resident: submit performs no adapter host data transfers. This is not an optimized
//! serving backend, asynchronous executor, or complete model-operator implementation.
//!
//! Clones serialize all queue access. Resources, batches and completed submissions
//! retain the queue and its budget. Arena reuse does not release the preallocated
//! hardware budget; only final successful queue cleanup does. Failed/uncertain work
//! permanently disables reuse; HAG retains uncertain hardware allocations on cleanup.

use std::borrow::Cow;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use beholdd_format::GgmlType;
pub use exec_hag::budget::MemoryBudget;
use exec_hag::linux::compute::{
    shader_library_bytes, BufferRegion, ComputeQueue, KernelAbi, GFX1151_SERIAL_ABI, MAX_SLOT_BYTES,
};

use super::kernels::kquant::KQuantKind;
use super::kernels::{self, KernelKind};
use crate::execution::{
    sealed, Command, CommandList, EncodedWeight, ErasedResource, ExecutionDevice, ExecutionError,
    ExecutionOwner, ExecutionRequest, F32Tensor, F32TensorView, FiniteCheck, FiniteCheckSpec, Gelu,
    LinearMode, PreparedWeight, RecordedBatch, Submission, VisionOp,
};
use crate::{DeviceError, IncrementalAttentionConfig, RopeLayout, Weight};

mod attention;
#[cfg(test)]
use attention::attention_commands;
use attention::{AttentionDispatches, NativeAttentionBatch};
mod rms_rows;
use rms_rows::NativeRmsRows;

#[path = "native_delta.rs"]
pub mod delta;

#[path = "native_finite.rs"]
pub mod finite;

#[cfg(test)]
#[path = "native_sigmoid_tests.rs"]
mod native_sigmoid_tests;

const BACKEND: &str = "hag-native-experimental";
const MAX_ARENA_BYTES: u32 = 64 * 1024 * 1024;
const MAX_TENSOR_ARENA_BYTES: u32 = MAX_SLOT_BYTES;
const MAX_WEIGHT_ARENA_BYTES: u32 = 1024 * 1024 * 1024;
// Attention scores need up to 256 groups. Other programs retain their own
// narrower host and ISA admission limits inside this shared library.
const NATIVE_KERNEL_ABI: KernelAbi = match GFX1151_SERIAL_ABI.with_max_groups(256) {
    Some(abi) => abi,
    None => panic!("native attention workgroup limit exceeds HAG ABI"),
};
const WEIGHTS: usize = 0;
const TENSORS: usize = 1;
const AUXILIARY: usize = 2;
const DEFAULT_AUXILIARY_BYTES: u32 = 4096;
// Shared by all queues, independent of cache capacity and vocabulary size.
const F32_INIT_CHUNK_BYTES: usize = 64 * 1024;
static F32_INIT_ZEROES: [u8; F32_INIT_CHUNK_BYTES] = [0; F32_INIT_CHUNK_BYTES];
static F32_INIT_NANS: [[u8; 4]; F32_INIT_CHUNK_BYTES / 4] =
    [f32::NAN.to_le_bytes(); F32_INIT_CHUNK_BYTES / 4];
// Enough for one complete finite-status transfer. Larger transactional
// reads use one fallible staging allocation and one transport operation.
const INLINE_TRANSFER_BYTES: usize = 256;

/// Explicit immutable kernel library and its matching admission rules.
///
/// Callers must explicitly select a probe. Model metadata alone never
/// selects a probe or enables serving.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeExecutionProfile {
    /// Existing BF16/Q8_0 dense runtime, with its unchanged 4096-element limits.
    #[default]
    DenseQwen3,
    /// Isolated Q4_K/Q6_K operator probes, including 5120-wide RMS/row lookup.
    Qwen35Probe,
    /// Development-only Qwen3-VL language matvecs and Q4_K token lookup.
    /// The Q5_K and IQ4_XS programs await independent hardware qualification.
    Qwen3VlProbe,
    /// Isolated Qwen3-VL-8B F16 visual encoder, development only.
    Qwen3VlVisionProbe,
    /// Development-only Qwen3-VL language and visual encoder on one device.
    Qwen3VlMultimodalProbe,
}

impl NativeExecutionProfile {
    // Per-token accounting must not rebuild and align a complete shader
    // library. Cache only its size; opening a queue still validates and
    // uploads the actual programs, and each arena is charged independently.
    fn shader_bytes(self) -> Result<u64, ExecutionError> {
        static DENSE: OnceLock<u64> = OnceLock::new();
        static QWEN35: OnceLock<u64> = OnceLock::new();
        static VL: OnceLock<u64> = OnceLock::new();
        static VISION: OnceLock<u64> = OnceLock::new();
        static MULTIMODAL: OnceLock<u64> = OnceLock::new();
        let cache = match self {
            Self::DenseQwen3 => &DENSE,
            Self::Qwen35Probe => &QWEN35,
            Self::Qwen3VlProbe => &VL,
            Self::Qwen3VlVisionProbe => &VISION,
            Self::Qwen3VlMultimodalProbe => &MULTIMODAL,
        };
        if let Some(&bytes) = cache.get() {
            return Ok(bytes);
        }
        let programs = self.programs();
        let references: Vec<_> = programs.iter().map(Vec::as_slice).collect();
        let bytes = shader_library_bytes(&references).map_err(backend)?;
        Ok(*cache.get_or_init(|| bytes))
    }

    // Library counts are the actual program array lengths. Keep admission and
    // recording on the same immutable slot without materializing the library.
    fn finite_program(self) -> Option<usize> {
        let (slot, count) = match self {
            Self::DenseQwen3 => return None,
            Self::Qwen35Probe => (17, kernels::QWEN35_PROGRAM_COUNT),
            Self::Qwen3VlProbe => (13, kernels::QWEN3VL_PROGRAM_COUNT),
            Self::Qwen3VlVisionProbe => (5, kernels::VISION_PROGRAM_COUNT),
            Self::Qwen3VlMultimodalProbe => (13, kernels::MULTIMODAL_PROGRAM_COUNT),
        };
        (slot < count).then_some(slot)
    }

    /// Inspect finite-validation support before opening a queue or allocating its
    /// arenas. This reads immutable profile/library metadata only: no program
    /// vectors, queue lock, allocation, device access or other I/O is required.
    ///
    /// Availability describes the real embedded program slot, not numerical or
    /// serving qualification. Preparation still validates the actual device and
    /// checker resources; this query does not certify a queue's current health.
    pub fn finite_check_spec(self) -> Option<FiniteCheckSpec> {
        self.finite_program()?;
        Some(FiniteCheckSpec {
            max_elements: finite::NATIVE_FINITE_MAX_ELEMENTS,
            resident_tensor_bytes: u64::from(finite::NATIVE_FINITE_PACKET_BYTES),
            initialization_write_bytes: u64::from(finite::NATIVE_FINITE_PACKET_BYTES) + 16 + 256,
            // Portable bound: status words plus optional endian conversion.
            // Little-endian native reads use only the status words.
            host_scratch_bytes: 512,
            physical_dispatches: 1,
            logical_submissions: 1,
            pending_write_bytes: 256,
            status_read_bytes: 256,
        })
    }

    fn programs(self) -> Vec<Vec<u8>> {
        match self {
            Self::DenseQwen3 => kernels::program_bytes().into(),
            Self::Qwen35Probe => kernels::qwen35_program_bytes().into(),
            Self::Qwen3VlProbe => kernels::qwen3vl_program_bytes().into(),
            Self::Qwen3VlVisionProbe => kernels::vision_program_bytes().into(),
            Self::Qwen3VlMultimodalProbe => kernels::multimodal_program_bytes().into(),
        }
    }

    fn supports(self, kind: GgmlType) -> bool {
        match self {
            Self::DenseQwen3 => packed_kind(kind).is_some(),
            Self::Qwen35Probe => kquant_kind(kind).is_some(),
            Self::Qwen3VlProbe => qwen3vl_matvec(kind).is_some(),
            Self::Qwen3VlVisionProbe => kind.0 == 1,
            Self::Qwen3VlMultimodalProbe => kind.0 == 1 || qwen3vl_matvec(kind).is_some(),
        }
    }

    fn packed_size(
        self,
        kind: GgmlType,
        rows: usize,
        cols: usize,
    ) -> Result<usize, ExecutionError> {
        let unsupported = || DeviceError::UnsupportedFormat {
            device: BACKEND,
            kind: kind.name(),
            rows,
            cols,
        };
        let bytes = match self {
            Self::DenseQwen3 => packed_kind(kind)
                .ok_or_else(unsupported)?
                .packed_bytes(rows, cols),
            Self::Qwen35Probe => kquant_kind(kind)
                .ok_or_else(unsupported)?
                .packed_bytes(rows, cols),
            Self::Qwen3VlVisionProbe | Self::Qwen3VlMultimodalProbe if kind.0 == 1 => {
                kernels::vision_f16::packed_matrix_bytes(rows, cols)
            }
            Self::Qwen3VlVisionProbe => return Err(unsupported().into()),
            Self::Qwen3VlProbe | Self::Qwen3VlMultimodalProbe => {
                let (_, block_bytes) = qwen3vl_matvec(kind).ok_or_else(unsupported)?;
                kernels::kquant::packed_matrix_bytes(rows, cols, block_bytes)
            }
        };
        bytes.map_err(|message| ExecutionError::Shape(message.into()))
    }

    fn linear_program(self, kind: GgmlType) -> Result<usize, ExecutionError> {
        match (self, kind.0) {
            (Self::Qwen3VlVisionProbe, 1) | (Self::DenseQwen3, 30) | (Self::Qwen35Probe, 12) => {
                Ok(0)
            }
            (Self::DenseQwen3, 8) | (Self::Qwen35Probe, 14) => Ok(1),
            (Self::Qwen3VlMultimodalProbe, 1) => Ok(14),
            (Self::Qwen3VlProbe | Self::Qwen3VlMultimodalProbe, _) => qwen3vl_matvec(kind)
                .map(|(program, _)| program)
                .ok_or_else(|| backend("unsupported Qwen3-VL projection format")),
            _ => Err(backend(
                "packed format does not belong to native execution profile",
            )),
        }
    }

    fn embedding_layout(
        self,
        kind: GgmlType,
        cols: usize,
    ) -> Result<(usize, usize, u32), ExecutionError> {
        match self {
            Self::DenseQwen3 if kind.0 == 8 => Ok((
                10,
                self.packed_size(kind, 1, cols)?,
                kernels::dispatch_groups(cols)
                    .map_err(|message| ExecutionError::Shape(message.into()))?,
            )),
            Self::Qwen3VlProbe | Self::Qwen3VlMultimodalProbe => {
                if kind.0 != 12 {
                    return Err(backend("native Qwen3-VL embedding requires Q4_K"));
                }
                Ok((
                    10,
                    self.packed_size(kind, 1, cols)?,
                    self.wide_groups(cols)?,
                ))
            }
            Self::Qwen35Probe => {
                let kernel = kquant_kind(kind).ok_or_else(|| {
                    backend("native Qwen35 probe embedding requires Q4_K or Q6_K; no CPU fallback")
                })?;
                let bytes = kernel
                    .row_bytes(cols)
                    .map_err(|message| ExecutionError::Shape(message.into()))?;
                Ok((
                    if kind.0 == 12 { 10 } else { 11 },
                    bytes,
                    self.wide_groups(cols)?,
                ))
            }
            _ => Err(backend(
                "native embedding rows require Q8_0; no CPU fallback",
            )),
        }
    }

    fn rms_limit(self) -> usize {
        match self {
            Self::DenseQwen3 | Self::Qwen3VlProbe | Self::Qwen3VlMultimodalProbe => {
                kernels::MAX_ELEMENTS
            }
            Self::Qwen3VlVisionProbe => 0,
            Self::Qwen35Probe => 5120,
        }
    }

    fn wide_groups(self, count: usize) -> Result<u32, ExecutionError> {
        if !(1..=self.rms_limit()).contains(&count) {
            return Err(ExecutionError::Shape(format!(
                "native {self:?} dispatch requires 1..={} elements",
                self.rms_limit()
            )));
        }
        Ok(count.div_ceil(kernels::THREADS[0] as usize) as u32)
    }
}

/// Fixed logical capacities; the queue separately charges page rounding and guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeExecutionConfig {
    /// Packed-weight bytes, 1..=1 GiB. Individual reservations are four-byte aligned.
    pub weight_capacity_bytes: u32,
    /// Tensor bytes, 1..=4 GiB minus 4 KiB. Each f32 element consumes four bytes.
    pub tensor_capacity_bytes: u32,
    /// Private scratch/parameter bytes, 1..=64 MiB; charged even when unused.
    pub auxiliary_capacity_bytes: u32,
}

impl Default for NativeExecutionConfig {
    fn default() -> Self {
        Self {
            weight_capacity_bytes: 64 * 1024,
            tensor_capacity_bytes: 64 * 1024,
            auxiliary_capacity_bytes: DEFAULT_AUXILIARY_BYTES,
        }
    }
}

impl NativeExecutionConfig {
    fn validate(self) -> Result<(), ExecutionError> {
        if !(1..=MAX_WEIGHT_ARENA_BYTES).contains(&self.weight_capacity_bytes)
            || !(1..=MAX_TENSOR_ARENA_BYTES).contains(&self.tensor_capacity_bytes)
            || !(1..=MAX_ARENA_BYTES).contains(&self.auxiliary_capacity_bytes)
        {
            return Err(ExecutionError::Shape(
                "native HAG weight capacity must be 1 byte..=1 GiB; tensor capacity must be 1 byte..=4 GiB minus 4 KiB and auxiliary capacity 1 byte..=64 MiB".into(),
            ));
        }
        Ok(())
    }

    /// Page-rounded GPU charge for this fixed three-arena queue, without device I/O.
    ///
    /// Includes the current page-rounded shader library, one command page and both
    /// guard pages around every arena.
    /// This is a cost query, not a reservation or a process-wide memory forecast:
    /// host staging and driver-private allocations are separate. The shared HAG
    /// budget still admits each actual allocation atomically when the queue opens.
    pub fn allocation_bytes(self) -> Result<u64, ExecutionError> {
        self.allocation_bytes_for_profile(NativeExecutionProfile::DenseQwen3)
    }

    /// Page-rounded cost of the explicitly selected immutable program library.
    /// The default cost query continues to use only the dense Qwen3 library.
    pub fn allocation_bytes_for_profile(
        self,
        profile: NativeExecutionProfile,
    ) -> Result<u64, ExecutionError> {
        self.validate()?;
        let shader_bytes = profile.shader_bytes()?;
        [
            self.weight_capacity_bytes,
            self.tensor_capacity_bytes,
            self.auxiliary_capacity_bytes,
        ]
        .into_iter()
        .try_fold(shader_bytes + 4096, |total, size| {
            total
                .checked_add(u64::from(size).div_ceil(4096) * 4096 + 8192)
                .ok_or_else(|| ExecutionError::Shape("native allocation charge overflows".into()))
        })
    }
}

/// Peak counts for a sequential application's retained native recordings.
///
/// Count concurrently retained resources, including temporary lookup batches.
/// This describes host ownership metadata, not tensor payloads or GPU storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeRecordingFootprint {
    /// Recorded batches simultaneously retained by the application.
    pub batches: u64,
    /// Physical dispatches across those batches, after semantic lowering.
    pub dispatches: u64,
    /// Distinct packed-weight allocations, including shared tiles only once.
    pub weight_allocations: u64,
    /// Distinct public F32 allocations, including norms, scratch and caches.
    pub tensor_allocations: u64,
    /// Distinct private scratch and parameter allocations retained by batches.
    pub auxiliary_allocations: u64,
    /// Sum of distinct allocation references in each batch's ownership table.
    /// A shared public allocation counts once for every batch that retains it.
    pub retained_allocation_references: u64,
    /// Extra allocation references retained by no-op semantic commands.
    pub noop_operands: u64,
    /// Largest semantic command list constructed at one time.
    pub max_batch_commands: u64,
    /// Largest physical dispatch list constructed at one time.
    pub max_batch_dispatches: u64,
}

impl NativeRecordingFootprint {
    /// Conservative checked host-metadata estimate without device access.
    ///
    /// Uses actual private structure sizes, Arc counters/alignment, and a 64-byte
    /// per-allocation bookkeeping allowance. Vec storage allows twice the element
    /// count plus four slots per batch, with an additional largest-batch workspace
    /// for simultaneous semantic/planned commands and dispatch-vector reallocation.
    /// Arena fragmentation during retirement is included. These are conservative
    /// estimates for the supported Rust/system allocator, not reservations or a
    /// portable allocator overhead guarantee. Payload staging, model-side metadata,
    /// tokenizer/HTTP state and a separate general process margin remain required.
    pub fn host_bytes(self) -> Result<u64, ExecutionError> {
        fn overflow() -> ExecutionError {
            ExecutionError::Shape("native recording host metadata overflows".into())
        }
        fn add(a: u64, b: u64) -> Result<u64, ExecutionError> {
            a.checked_add(b).ok_or_else(overflow)
        }
        fn mul(a: u64, b: u64) -> Result<u64, ExecutionError> {
            a.checked_mul(b).ok_or_else(overflow)
        }
        fn array<T>(slots: u64) -> Result<u64, ExecutionError> {
            add(mul(slots, std::mem::size_of::<T>() as u64)?, 64)
        }
        fn arc<T>() -> u64 {
            (std::mem::size_of::<T>()
                + 2 * std::mem::size_of::<usize>()
                + std::mem::align_of::<T>()
                - 1) as u64
                + 64
        }
        let allocations = add(
            add(self.weight_allocations, self.tensor_allocations)?,
            self.auxiliary_allocations,
        )?;
        let dispatch_slots = add(mul(self.dispatches, 2)?, mul(self.batches, 4)?)?;
        let retained_slots = add(
            mul(
                add(self.retained_allocation_references, self.noop_operands)?,
                2,
            )?,
            mul(self.batches, 4)?,
        )?;
        let command_slots = add(mul(self.max_batch_commands, 2)?, 4)?;
        let workspace_dispatches = add(mul(self.max_batch_dispatches, 2)?, 4)?;
        let free_spans = add(mul(allocations, 2)?, 12)?;
        [
            arc::<Inner>(),
            array::<NativeTransport>(1)?,
            // Keep the previous per-batch grouping flag allowance even
            // though grouped rows now have their own inline representation.
            mul(self.batches, arc::<(NativeBatch, bool)>() + 2 * 64)?,
            array::<NativeDispatch>(dispatch_slots)?,
            array::<Arc<Allocation>>(retained_slots)?,
            mul(allocations, arc::<Allocation>())?,
            // Keep the existing two-wrapper allowance even though encoded and
            // prepared handles now share a single native weight payload.
            mul(self.weight_allocations, 2 * arc::<NativeWeight>())?,
            mul(self.tensor_allocations, arc::<NativeTensor>())?,
            array::<Span>(free_spans)?,
            array::<Command>(command_slots)?,
            array::<PlannedCommand>(command_slots)?,
            array::<NativeDispatch>(workspace_dispatches)?,
            // The owner Vec can reallocate while a batch is recorded. Counting
            // all retained slots again bounds its largest old backing store.
            array::<Arc<Allocation>>(retained_slots)?,
            // Each ordinary command contributes at most one scalar. All
            // GELUs in the batch share two dummy keys, so at most commands
            // + 1 distinct keys fit inside the 2 * commands + 4 allowance.
            // Workspace zero staging belongs to the separate payload budget.
            array::<(u32, BufferRegion)>(command_slots)?,
            // Retain the previous queue + recording wrapper allowance. A
            // synchronous completion now shares the batch allocation itself.
            arc::<(Arc<Inner>, RecordedBatch)>(),
        ]
        .into_iter()
        .try_fold(0, add)
    }
}

#[cfg(test)]
mod recording_footprint_tests {
    use super::*;

    #[test]
    fn vector_spare_capacity_allowance_covers_native_recording_element_layouts() {
        fn check<const WIDTH: usize>() {
            let mut values = Vec::<[u8; WIDTH]>::new();
            for len in 1..=512 {
                values.push([0; WIDTH]);
                assert!(values.capacity() <= 2 * len + 4);
            }
        }
        check::<{ std::mem::size_of::<NativeDispatch>() }>();
        check::<{ std::mem::size_of::<Command>() }>();
        check::<{ std::mem::size_of::<PlannedCommand>() }>();
        check::<{ std::mem::size_of::<Arc<Allocation>>() }>();
        check::<{ std::mem::size_of::<Span>() }>();
    }

    #[test]
    fn footprint_includes_layout_growth_and_rejects_every_count_overflow() {
        let baseline = NativeRecordingFootprint::default().host_bytes().unwrap();
        for field in 0..9 {
            let change = |n| {
                let mut counts = NativeRecordingFootprint::default();
                match field {
                    0 => counts.batches = n,
                    1 => counts.dispatches = n,
                    2 => counts.weight_allocations = n,
                    3 => counts.tensor_allocations = n,
                    4 => counts.auxiliary_allocations = n,
                    5 => counts.noop_operands = n,
                    6 => counts.retained_allocation_references = n,
                    7 => counts.max_batch_commands = n,
                    _ => counts.max_batch_dispatches = n,
                }
                counts
            };
            assert!(change(1).host_bytes().unwrap() > baseline);
            assert!(change(u64::MAX).host_bytes().is_err());
        }
        let one_dispatch = NativeRecordingFootprint {
            dispatches: 1,
            ..Default::default()
        }
        .host_bytes()
        .unwrap();
        assert_eq!(
            one_dispatch - baseline,
            2 * std::mem::size_of::<NativeDispatch>() as u64
        );
    }
}

/// Queue accounting. Transfer counters describe adapter data traffic only, not IB
/// uploads or HAG's guard checks. All cumulative counters saturate at u64::MAX.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeExecutionStats {
    /// Actual HAG page-rounded charge including programs, IB, guards and auxiliary arena.
    pub allocation_bytes: u64,
    /// Bytes currently reserved in the packed arena, including four-byte tail alignment.
    pub weight_live_bytes: u64,
    /// Bytes currently reserved in the tensor arena.
    pub tensor_live_bytes: u64,
    /// Private scratch and immutable parameter bytes retained by recorded batches.
    pub auxiliary_live_bytes: u64,
    /// Peak reserved bytes in the packed arena.
    pub weight_peak_bytes: u64,
    /// Peak reserved bytes in the tensor arena.
    pub tensor_peak_bytes: u64,
    /// Peak private scratch and immutable parameter bytes.
    pub auxiliary_peak_bytes: u64,
    /// Successfully uploaded packed checkpoint bytes; preparing weights adds nothing.
    pub uploaded_weight_bytes: u64,
    /// Successful host-to-arena bytes, including tensor/scratch zeros and parameters.
    pub host_write_bytes: u64,
    /// Successful explicit arena-to-host bytes.
    pub host_read_bytes: u64,
    /// Individual dispatches attempted, including every row in a failed group.
    pub dispatch_attempts: u64,
    /// Successfully fenced and validated physical dispatches.
    pub dispatch_count: u64,
    /// Fences avoided on successful independent row groups (one less than
    /// the number of dispatches in each group). Ordinary lists contribute zero.
    pub shared_fence_savings: u64,
    /// Fully completed logical batches, including empty batches.
    pub logical_submissions: u64,
    /// Further allocation, recording, transfers and submission are refused.
    pub poisoned: bool,
}

impl NativeExecutionStats {
    /// Successfully completed physical submissions, one fence per independent
    /// group or ordinary dispatch. Exact until the cumulative counters saturate.
    pub fn completed_fences(&self) -> u64 {
        self.dispatch_count
            .saturating_sub(self.shared_fence_savings)
    }
}

/// Cumulative host wall time for one kind of synchronous transport call.
/// Both counters saturate. Calls returning errors are included, but an
/// unwinding transport cannot report its duration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeOperationTiming {
    /// Number of calls that returned, including errors.
    pub calls: u64,
    /// Time spent inside the transport, not GPU-only kernel time.
    pub elapsed: Duration,
}

impl NativeOperationTiming {
    fn checked_sub(self, earlier: Self) -> Option<Self> {
        Some(Self {
            calls: self.calls.checked_sub(earlier.calls)?,
            elapsed: self.elapsed.checked_sub(earlier.elapsed)?,
        })
    }
}

/// Optional cumulative timings shared by all handles to a native queue.
/// Excludes queue opening, adapter staging, command lowering and lock waits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeExecutionTiming {
    /// Physical submissions through synchronous completion, including transport
    /// validation. An independent group sharing a fence contributes one call.
    pub submissions: NativeOperationTiming,
    /// Explicit nonempty transfers from the arena to the host.
    pub reads: NativeOperationTiming,
    /// Explicit nonempty transfers from the host to the arena.
    pub writes: NativeOperationTiming,
}

impl NativeExecutionTiming {
    /// Difference between snapshots of the same queue, or `None` on regression.
    pub fn checked_sub(self, earlier: Self) -> Option<Self> {
        Some(Self {
            submissions: self.submissions.checked_sub(earlier.submissions)?,
            reads: self.reads.checked_sub(earlier.reads)?,
            writes: self.writes.checked_sub(earlier.writes)?,
        })
    }
}

/// An explicit, experimental `ExecutionDevice`; never selected as a CPU fallback.
#[derive(Clone)]
pub struct NativeExecutionDevice {
    inner: Arc<Inner>,
}

impl fmt::Debug for NativeExecutionDevice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeExecutionDevice")
            .field("config", &self.inner.config)
            .field("profile", &self.inner.profile)
            .finish_non_exhaustive()
    }
}

struct Inner {
    owner: ExecutionOwner,
    config: NativeExecutionConfig,
    profile: NativeExecutionProfile,
    state: Mutex<State>,
}

struct State {
    transport: Box<dyn Transport>,
    arenas: [Arena; 3],
    counters: NativeExecutionStats,
    timing: Option<NativeExecutionTiming>,
    poisoned: bool,
}

impl State {
    fn ready(&self) -> Result<(), ExecutionError> {
        if self.poisoned || self.transport.is_poisoned() {
            return Err(backend(
                "native HAG queue is poisoned; no automatic recovery or fallback",
            ));
        }
        Ok(())
    }

    fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        if bytes.is_empty() {
            return Ok(());
        }
        self.transport_call(
            |t| &mut t.writes,
            |transport| transport.write(slot, offset, bytes),
        )?;
        self.counters.host_write_bytes = self
            .counters
            .host_write_bytes
            .saturating_add(bytes.len() as u64);
        if slot == WEIGHTS {
            self.counters.uploaded_weight_bytes = self
                .counters
                .uploaded_weight_bytes
                .saturating_add(bytes.len() as u64);
        }
        Ok(())
    }

    fn read(&mut self, region: BufferRegion, bytes: &mut [u8]) -> Result<(), ExecutionError> {
        debug_assert_eq!(bytes.len(), region.length as usize);
        if !bytes.is_empty() {
            self.transport_call(
                |t| &mut t.reads,
                |transport| transport.read(region.slot, region.offset, bytes),
            )?;
            self.counters.host_read_bytes = self
                .counters
                .host_read_bytes
                .saturating_add(bytes.len() as u64);
        }
        Ok(())
    }

    // One queue lock covers the entire validated range. Count each successful
    // prefix even if a later write poisons the queue.
    fn fill_tensor(
        &mut self,
        base: u64,
        byte_len: usize,
        value: f32,
    ) -> Result<(), ExecutionError> {
        let custom;
        let block: &[u8] = match value.to_bits() {
            0 => &F32_INIT_ZEROES,
            bits if bits == f32::NAN.to_bits() => F32_INIT_NANS.as_flattened(),
            _ => {
                // Preserve negative zero and noncanonical NaN payloads.
                custom = [value.to_le_bytes(); 256];
                custom.as_flattened()
            }
        };
        for offset in (0..byte_len).step_by(block.len()) {
            let count = (byte_len - offset).min(block.len());
            self.write(TENSORS, base + offset as u64, &block[..count])?;
        }
        Ok(())
    }

    // Both one-shot work and replay enter with the queue locked. Every
    // transport call waits for its fence. Only credit the complete batch.
    fn submit_dispatches(&mut self, dispatches: Dispatches<'_>) -> Result<(), ExecutionError> {
        match dispatches {
            Dispatches::Independent(batch) => self.dispatch_independent_rows(
                batch.program,
                batch.weight_region,
                &batch.rows[..batch.count],
                batch.scalars,
                batch.groups,
            )?,
            Dispatches::RmsRows(batch) => batch.submit(self)?,
            Dispatches::Attention(plan) => plan.visit(|command| self.dispatch(&command))?,
            Dispatches::Ordered(commands) => {
                for command in commands {
                    self.dispatch(command)?;
                }
            }
        }
        self.counters.logical_submissions = self.counters.logical_submissions.saturating_add(1);
        Ok(())
    }

    fn dispatch(&mut self, command: &NativeDispatch) -> Result<(), ExecutionError> {
        self.counters.dispatch_attempts = self.counters.dispatch_attempts.saturating_add(1);
        self.transport_call(
            |t| &mut t.submissions,
            |transport| {
                transport.dispatch(
                    command.program,
                    command.bindings,
                    command.scalars,
                    command.groups,
                )
            },
        )?;
        self.counters.dispatch_count = self.counters.dispatch_count.saturating_add(1);
        Ok(())
    }

    fn dispatch_independent_rows(
        &mut self,
        program: usize,
        shared: BufferRegion,
        rows: &[[BufferRegion; 2]],
        scalars: [u32; 2],
        groups: u32,
    ) -> Result<(), ExecutionError> {
        let count = rows.len() as u64;
        self.counters.dispatch_attempts = self.counters.dispatch_attempts.saturating_add(count);
        // An uncertain fence cannot be retried, including as serial dispatches.
        self.transport_call(
            |t| &mut t.submissions,
            |transport| transport.dispatch_independent_rows(program, shared, rows, scalars, groups),
        )?;
        self.counters.dispatch_count = self.counters.dispatch_count.saturating_add(count);
        self.counters.shared_fence_savings =
            self.counters.shared_fence_savings.saturating_add(count - 1);
        Ok(())
    }

    fn transport_call<T>(
        &mut self,
        metric: fn(&mut NativeExecutionTiming) -> &mut NativeOperationTiming,
        operation: impl FnOnce(&mut dyn Transport) -> Result<T, ExecutionError>,
    ) -> Result<T, ExecutionError> {
        // No clock reads unless the caller explicitly enabled timing.
        let timer = self.timing.as_mut().map(|t| (metric(t), Instant::now()));
        let result = operation(self.transport.as_mut());
        if let Some((counter, start)) = timer {
            counter.elapsed = counter.elapsed.saturating_add(start.elapsed());
            counter.calls = counter.calls.saturating_add(1);
        }
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
}

/// Private transport seam: mock implementations exist only in hardware-free tests.
trait Transport: Send {
    fn allocation_bytes(&self) -> u64;
    fn is_poisoned(&self) -> bool;
    fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError>;
    fn read(&mut self, slot: usize, offset: u64, bytes: &mut [u8]) -> Result<(), ExecutionError>;
    fn dispatch(
        &mut self,
        program: usize,
        bindings: [BufferRegion; 3],
        scalars: [u32; 2],
        groups: u32,
    ) -> Result<u64, ExecutionError>;
    fn dispatch_independent_rows(
        &mut self,
        _program: usize,
        _weight: BufferRegion,
        _rows: &[[BufferRegion; 2]],
        _scalars: [u32; 2],
        _groups: u32,
    ) -> Result<u64, ExecutionError> {
        Err(backend("transport does not support independent rows"))
    }
}

struct NativeTransport(ComputeQueue);

impl Transport for NativeTransport {
    fn allocation_bytes(&self) -> u64 {
        self.0.allocation_bytes()
    }

    fn is_poisoned(&self) -> bool {
        self.0.is_poisoned()
    }

    fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        self.0.write(slot, offset, bytes).map_err(backend)
    }

    fn read(&mut self, slot: usize, offset: u64, bytes: &mut [u8]) -> Result<(), ExecutionError> {
        self.0.read(slot, offset, bytes).map_err(backend)
    }

    fn dispatch(
        &mut self,
        program: usize,
        bindings: [BufferRegion; 3],
        scalars: [u32; 2],
        groups: u32,
    ) -> Result<u64, ExecutionError> {
        // SAFETY: only the immutable embedded library programs are reachable. Recording
        // validates their exact packed byte lengths, bounded shapes, f32 alignment
        // and disjoint descriptor extents. One to 256 wave64 groups cover the
        // output exactly; the immutable program masks the final partial group.
        unsafe { self.0.dispatch_regions(program, bindings, scalars, groups) }.map_err(backend)
    }

    fn dispatch_independent_rows(
        &mut self,
        program: usize,
        weight: BufferRegion,
        rows: &[[BufferRegion; 2]],
        scalars: [u32; 2],
        groups: u32,
    ) -> Result<u64, ExecutionError> {
        // SAFETY: recording admits only immutable VL overwrite kernels with
        // identical shared weight or epsilon and geometry. Normalization and
        // weighting are separately fenced. Each retained output is disjoint from
        // all reads and other writes. Up to eight wave64 groups cover each
        // row and the kernel masks its tail. Queue opening forbids tracing.
        unsafe {
            self.0
                .dispatch_independent_rows(program, weight, rows, scalars, groups)
        }
        .map_err(backend)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    offset: u32,
    bytes: u32,
}

struct Arena {
    free: Vec<Span>,
    live: u64,
    peak: u64,
}

impl Arena {
    fn new(capacity: u32) -> Self {
        Self {
            free: vec![Span {
                offset: 0,
                bytes: capacity,
            }],
            live: 0,
            peak: 0,
        }
    }

    fn reserve(&mut self, logical_bytes: usize) -> Option<Span> {
        let bytes = u32::try_from(logical_bytes).ok()?.checked_add(3)? & !3;
        if bytes == 0 {
            return Some(Span {
                offset: 0,
                bytes: 0,
            });
        }
        let index = self.free.iter().position(|span| span.bytes >= bytes)?;
        let span = Span {
            offset: self.free[index].offset,
            bytes,
        };
        self.free[index].offset += bytes;
        self.free[index].bytes -= bytes;
        if self.free[index].bytes == 0 {
            self.free.remove(index);
        }
        self.live += u64::from(bytes);
        self.peak = self.peak.max(self.live);
        Some(span)
    }

    fn release(&mut self, span: Span) {
        if span.bytes == 0 {
            return;
        }
        let index = self.free.partition_point(|free| free.offset < span.offset);
        self.free.insert(index, span);
        let mut index = index.saturating_sub(1);
        while index + 1 < self.free.len() {
            if self.free[index].offset + self.free[index].bytes == self.free[index + 1].offset {
                let next = self.free.remove(index + 1);
                self.free[index].bytes += next.bytes;
            } else {
                index += 1;
            }
        }
        self.live -= u64::from(span.bytes);
    }
}

/// No state-to-allocation edges: allocations retain the queue without an Arc cycle.
struct Allocation {
    inner: Arc<Inner>,
    slot: usize,
    span: Span,
    logical_bytes: usize,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let mut state = match self.inner.state.lock() {
            Ok(state) => state,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.poisoned = true;
                state
            }
        };
        // Never recycle a possibly in-flight range. The native queue retains all
        // arena backing allocations and quarantines uncertain cleanup itself.
        if state.ready().is_ok() {
            state.arenas[self.slot].release(self.span);
        }
    }
}

#[derive(Clone)]
struct NativeWeight {
    allocation: Arc<Allocation>,
    kind: GgmlType,
    rows: usize,
    cols: usize,
}

struct NativeTensor {
    allocation: Arc<Allocation>,
    len: usize,
}

struct NativeDispatch {
    program: usize,
    bindings: [BufferRegion; 3],
    scalars: [u32; 2],
    groups: u32,
}

impl NativeDispatch {
    fn embedding(program: usize, bindings: [BufferRegion; 3], cols: u32, groups: u32) -> Self {
        Self {
            program,
            bindings,
            scalars: [cols, 1],
            groups,
        }
    }

    fn gelu(profile: NativeExecutionProfile, kind: Gelu, bindings: [BufferRegion; 3]) -> Self {
        let count = bindings[2].length / 4;
        Self {
            program: match (profile, kind) {
                (NativeExecutionProfile::Qwen3VlMultimodalProbe, Gelu::Tanh) => 16,
                (NativeExecutionProfile::Qwen3VlMultimodalProbe, Gelu::Gaussian) => 17,
                (_, Gelu::Tanh) => 2,
                (_, Gelu::Gaussian) => 4,
            },
            bindings,
            scalars: [count, 1],
            groups: count.div_ceil(kernels::THREADS[0]),
        }
    }

    // Always emit the matvec into scratch before adding to the old output.
    fn scaled_add(mut self, scratch: BufferRegion, parameter: BufferRegion) -> [Self; 2] {
        let add = Self {
            program: 3,
            bindings: [parameter, scratch, self.bindings[2]],
            scalars: [self.scalars[1], 1],
            groups: self.groups,
        };
        self.bindings[2] = scratch;
        [self, add]
    }

    fn normalize(
        profile: NativeExecutionProfile,
        parameter: BufferRegion,
        input: BufferRegion,
        output: BufferRegion,
    ) -> Result<Self, ExecutionError> {
        Ok(Self {
            program: 4,
            bindings: [parameter, input, output],
            scalars: [input.length / 4, 1],
            groups: profile.wide_groups(input.length as usize / 4)?,
        })
    }

    // Only the pointwise weighting may be sliced, never the reduction.
    fn weight_slice(
        weight: BufferRegion,
        scratch: BufferRegion,
        output: BufferRegion,
        first: usize,
    ) -> Result<Self, ExecutionError> {
        let count = (output.length as usize / 4 - first).min(kernels::MAX_ELEMENTS);
        let slice = |region: BufferRegion| BufferRegion {
            slot: region.slot,
            offset: region.offset + (first * 4) as u64,
            length: (count * 4) as u32,
        };
        Ok(Self {
            program: 5,
            bindings: [slice(weight), slice(scratch), slice(output)],
            scalars: [count as u32, 1],
            groups: kernels::dispatch_groups(count)
                .map_err(|message| ExecutionError::Shape(message.into()))?,
        })
    }

    fn pointwise(
        program: usize,
        bindings: [BufferRegion; 3],
        count: usize,
        flags: u32,
    ) -> Result<Option<Self>, ExecutionError> {
        if count == 0 {
            return Ok(None);
        }
        Ok(Some(Self {
            program,
            bindings,
            scalars: [count as u32, flags],
            groups: kernels::dispatch_groups(count)
                .map_err(|message| ExecutionError::Shape(message.into()))?,
        }))
    }
}

struct NativeBatch {
    inner: Arc<Inner>,
    semantic_count: usize,
    commands: Vec<NativeDispatch>,
    // Every public/private allocation is retained once, including no-op operands.
    _retained: Vec<Arc<Allocation>>,
}

// Each of these records one semantic command. Disjoint views may share
// storage. The first owner retains the queue and budget; multi-stage kernels
// also retain a private workspace and immutable scalar through completion.
type NativeSingleBatch = NativeInlineBatch<1, 0>;
type NativePairBatch = NativeInlineBatch<2, 2>;
type NativeTripleBatch = NativeInlineBatch<3, 2>;

struct NativeInlineBatch<const N: usize, const A: usize> {
    commands: [NativeDispatch; N],
    first: Arc<Allocation>,
    _second: Option<Arc<Allocation>>,
    _third: Option<Arc<Allocation>>,
    _auxiliary: [Arc<Allocation>; A],
}

impl<const N: usize, const A: usize> NativeInlineBatch<N, A> {
    fn new(
        commands: [NativeDispatch; N],
        [first, second, third]: [Arc<Allocation>; 3],
        auxiliary: [Arc<Allocation>; A],
    ) -> Self {
        let distinct_second = !Arc::ptr_eq(&first, &second);
        let distinct_third = !Arc::ptr_eq(&first, &third) && !Arc::ptr_eq(&second, &third);
        Self {
            commands,
            first,
            _second: distinct_second.then_some(second),
            _third: distinct_third.then_some(third),
            _auxiliary: auxiliary,
        }
    }

    fn view(&self, len: usize) -> Result<BatchView<'_>, ExecutionError> {
        if len != 1 {
            return Err(incompatible("recorded batch"));
        }
        Ok(BatchView {
            inner: &self.first.inner,
            dispatches: Dispatches::Ordered(&self.commands),
        })
    }
}

// One immutable transport descriptor for a whole group. Only the first
// `count` rows are submitted. The weight and at most eight distinct tensor
// allocations keep the queue alive through the last replay/completion.
struct NativeRowBatch {
    program: usize,
    weight_region: BufferRegion,
    scalars: [u32; 2],
    groups: u32,
    count: usize,
    rows: [[BufferRegion; 2]; 4],
    weight: Arc<Allocation>,
    _tensors: [Option<Arc<Allocation>>; 8],
}

// The unchanged host forecast includes a batch, dispatch and retained slots.
// All inline representations must fit within those allowances.
const _: () = {
    use std::mem::{align_of, size_of};
    assert!(
        size_of::<NativeSingleBatch>() + align_of::<NativeSingleBatch>()
            <= size_of::<NativeBatch>()
                + align_of::<NativeBatch>()
                + size_of::<NativeDispatch>()
                + size_of::<Arc<Allocation>>()
    );
    assert!(
        size_of::<NativePairBatch>() + align_of::<NativePairBatch>()
            <= size_of::<NativeBatch>()
                + align_of::<NativeBatch>()
                + 2 * size_of::<NativeDispatch>()
                + 3 * size_of::<Arc<Allocation>>()
    );
    assert!(
        size_of::<NativeTripleBatch>() + align_of::<NativeTripleBatch>()
            <= size_of::<NativeBatch>()
                + align_of::<NativeBatch>()
                + 3 * size_of::<NativeDispatch>()
                + 3 * size_of::<Arc<Allocation>>()
    );
    // One query/head, one shared tensor, scratch and scale is the smallest
    // attention allowance in the expanded forecast.
    assert!(
        size_of::<NativeAttentionBatch>() + align_of::<NativeAttentionBatch>()
            <= size_of::<NativeBatch>()
                + align_of::<NativeBatch>()
                + 3 * size_of::<NativeDispatch>()
                + 3 * size_of::<Arc<Allocation>>()
    );
    // Even a two-row group with one shared tensor fits the conservative
    // allowance of two dispatch slots per physical dispatch.
    assert!(
        size_of::<NativeRowBatch>() + align_of::<NativeRowBatch>()
            <= size_of::<NativeBatch>()
                + align_of::<NativeBatch>()
                + 4 * size_of::<NativeDispatch>()
                + 2 * size_of::<Arc<Allocation>>()
    );
};

enum Dispatches<'a> {
    Ordered(&'a [NativeDispatch]),
    Attention(&'a AttentionDispatches),
    Independent(&'a NativeRowBatch),
    RmsRows(&'a NativeRmsRows),
}

// Lower once into the same concrete owner for both execution modes.
// Only replayable recordings need to allocate and erase a batch handle.
enum LoweredBatch {
    Single(NativeSingleBatch),
    Pair(NativePairBatch),
    Triple(NativeTripleBatch),
    Attention(NativeAttentionBatch),
    Independent(NativeRowBatch),
    RmsRows(NativeRmsRows),
    Ordered(NativeBatch),
}

impl LoweredBatch {
    fn dispatches(&self) -> Dispatches<'_> {
        match self {
            Self::Single(batch) => Dispatches::Ordered(&batch.commands),
            Self::Pair(batch) => Dispatches::Ordered(&batch.commands),
            Self::Triple(batch) => Dispatches::Ordered(&batch.commands),
            Self::Attention(batch) => Dispatches::Attention(&batch.plan),
            Self::Independent(batch) => Dispatches::Independent(batch),
            Self::RmsRows(batch) => Dispatches::RmsRows(batch),
            Self::Ordered(batch) => Dispatches::Ordered(&batch.commands),
        }
    }

    fn into_recorded(self, owner: ExecutionOwner) -> RecordedBatch {
        let (count, payload): (usize, ErasedResource) = match self {
            Self::Single(batch) => (1, Arc::new(batch)),
            Self::Pair(batch) => (1, Arc::new(batch)),
            Self::Triple(batch) => (1, Arc::new(batch)),
            Self::Attention(batch) => (1, Arc::new(batch)),
            Self::Independent(batch) => (batch.count, Arc::new(batch)),
            Self::RmsRows(batch) => (4, Arc::new(batch)),
            Self::Ordered(batch) => (batch.semantic_count, Arc::new(batch)),
        };
        RecordedBatch::new(owner, count, payload)
    }
}

struct BatchView<'a> {
    inner: &'a Arc<Inner>,
    dispatches: Dispatches<'a>,
}

impl<'a> BatchView<'a> {
    fn recorded(batch: &'a RecordedBatch) -> Result<Self, ExecutionError> {
        if let Some(single) = batch.payload::<NativeSingleBatch>() {
            return single.view(batch.len());
        }
        if let Some(pair) = batch.payload::<NativePairBatch>() {
            return pair.view(batch.len());
        }
        if let Some(attention) = batch.payload::<NativeAttentionBatch>() {
            return attention.view(batch.len());
        }
        if let Some(triple) = batch.payload::<NativeTripleBatch>() {
            return triple.view(batch.len());
        }
        if let Some(rows) = batch.payload::<NativeRmsRows>() {
            if batch.len() != 4 {
                return Err(incompatible("independent RMSNorm row count"));
            }
            return Ok(Self {
                inner: rows.inner(),
                dispatches: Dispatches::RmsRows(rows),
            });
        }
        if let Some(rows) = batch.payload::<NativeRowBatch>() {
            if !matches!(rows.count, 2 | 4) || rows.count != batch.len() {
                return Err(incompatible("independent linear row count"));
            }
            return Ok(Self {
                inner: &rows.weight.inner,
                dispatches: Dispatches::Independent(rows),
            });
        }
        let native = batch
            .payload::<NativeBatch>()
            .ok_or_else(|| incompatible("recorded batch"))?;
        if native.semantic_count != batch.len() {
            return Err(incompatible("recorded batch"));
        }
        Ok(Self {
            inner: &native.inner,
            dispatches: Dispatches::Ordered(&native.commands),
        })
    }
}

enum PlannedCommand {
    // Copy, scaled add and SwiGLU share [scalar, source, destination].
    // Keep the parameter as a value until the entire list passes validation.
    Pointwise {
        program: usize,
        output: BufferRegion,
        input: BufferRegion,
        parameter: f32,
        allocations: [Arc<Allocation>; 2],
    },
    // No auxiliary descriptors. Empty operations retain their operands but
    // must not submit anything, even in the middle of an ordered batch.
    Direct {
        command: Option<NativeDispatch>,
        allocations: [Arc<Allocation>; 3],
    },
    Gelu {
        output: BufferRegion,
        kind: Gelu,
        allocations: [Arc<Allocation>; 1],
    },
    EmbeddingRow {
        program: usize,
        weight: BufferRegion,
        output: BufferRegion,
        allocations: [Arc<Allocation>; 2],
        cols: u32,
        groups: u32,
    },
    Linear {
        command: NativeDispatch,
        allocations: [Arc<Allocation>; 3],
        scale: Option<f32>,
    },
    RmsNorm {
        output: BufferRegion,
        input: BufferRegion,
        allocations: [Arc<Allocation>; 2],
        weight: Option<(BufferRegion, Arc<Allocation>)>,
        eps: f32,
    },
    Attention {
        output: BufferRegion,
        q: BufferRegion,
        k: BufferRegion,
        v: BufferRegion,
        allocations: [Arc<Allocation>; 4],
        config: IncrementalAttentionConfig,
    },
}

impl PlannedCommand {
    // Count physical dispatches after validation. A single causal attention
    // command can expand to 24,576 descriptors; do not grow by doubling.
    fn dispatch_count(&self) -> Result<usize, ExecutionError> {
        Ok(match self {
            Self::Direct { command, .. } => usize::from(command.is_some()),
            Self::Pointwise { output, .. } => usize::from(output.length != 0),
            Self::Linear { scale, .. } => 1 + usize::from(scale.is_some()),
            Self::RmsNorm { input, weight, .. } => {
                1 + if weight.is_some() {
                    (input.length as usize / 4).div_ceil(kernels::MAX_ELEMENTS)
                } else {
                    0
                }
            }
            Self::Gelu { .. } | Self::EmbeddingRow { .. } => 1,
            Self::Attention { config, .. } => config
                .n_query_positions
                .checked_mul(config.n_heads)
                .and_then(|heads| heads.checked_mul(3))
                .ok_or_else(|| {
                    ExecutionError::Shape("native attention dispatch count overflows".into())
                })?,
        })
    }

    fn workspace_bytes(&self) -> Result<usize, ExecutionError> {
        Ok(match self {
            Self::Linear {
                command,
                scale: Some(_),
                ..
            } => command.bindings[2].length as usize,
            Self::RmsNorm {
                input,
                weight: Some(_),
                ..
            } => input.length as usize,
            Self::Attention { config, .. } => attention::workspace_bytes(config)?,
            _ => 0,
        })
    }

    fn retain_operands(&self, resources: &mut RecordingResources) -> Result<(), ExecutionError> {
        let allocations: &[Arc<Allocation>] = match self {
            Self::Gelu { allocations, .. } => allocations,
            Self::EmbeddingRow { allocations, .. }
            | Self::Pointwise { allocations, .. }
            | Self::RmsNorm { allocations, .. } => allocations,
            Self::Linear { allocations, .. } | Self::Direct { allocations, .. } => allocations,
            Self::Attention { allocations, .. } => allocations,
        };
        for allocation in allocations {
            resources.retain(Arc::clone(allocation))?;
        }
        if let Self::RmsNorm {
            weight: Some((_, allocation)),
            ..
        } = self
        {
            resources.retain(Arc::clone(allocation))?;
        }
        Ok(())
    }
}

/// Recording-local state only: no queue-to-allocation edge or mutable shared cache.
struct RecordingResources {
    workspace: Option<BufferRegion>,
    parameters: Vec<(u32, BufferRegion)>,
    retained: Vec<Arc<Allocation>>,
}

impl RecordingResources {
    fn prepare(
        device: &NativeExecutionDevice,
        plans: &[PlannedCommand],
    ) -> Result<(Self, Vec<NativeDispatch>), ExecutionError> {
        // Reserve host descriptors before writing any auxiliary GPU storage.
        let mut workspace_bytes = 0;
        let mut dispatches = 0_usize;
        for plan in plans {
            workspace_bytes = workspace_bytes.max(plan.workspace_bytes()?);
            dispatches = dispatches
                .checked_add(plan.dispatch_count()?)
                .ok_or_else(|| {
                    ExecutionError::Shape("native batch dispatch count overflows".into())
                })?;
        }
        let commands = recording_vec(dispatches, "native dispatch descriptors")?;
        let mut resources = Self {
            workspace: None,
            parameters: Vec::new(),
            retained: Vec::new(),
        };
        for plan in plans {
            plan.retain_operands(&mut resources)?;
        }
        if workspace_bytes != 0 {
            reserve_entry(&mut resources.retained, "native workspace owner")?;
            let workspace = device.allocate(AUXILIARY, &workspace_zeroes(workspace_bytes)?)?;
            resources.workspace = Some(NativeExecutionDevice::auxiliary_region(&workspace));
            resources.retained.push(workspace);
        }
        Ok((resources, commands))
    }

    fn retain(&mut self, allocation: Arc<Allocation>) -> Result<(), ExecutionError> {
        if !self
            .retained
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &allocation))
        {
            reserve_entry(&mut self.retained, "native operand owners")?;
            self.retained.push(allocation);
        }
        Ok(())
    }

    fn parameter(
        &mut self,
        device: &NativeExecutionDevice,
        value: f32,
    ) -> Result<BufferRegion, ExecutionError> {
        let bits = value.to_bits();
        if let Some((_, region)) = self.parameters.iter().find(|(key, _)| *key == bits) {
            return Ok(*region);
        }
        // This is a new private allocation, never a duplicate operand.
        reserve_entry(&mut self.retained, "native parameter owner")?;
        reserve_entry(&mut self.parameters, "native scalar table")?;
        let allocation = device.allocate(AUXILIARY, &bits.to_le_bytes())?;
        let region = NativeExecutionDevice::auxiliary_region(&allocation);
        self.retained.push(allocation);
        self.parameters.push((bits, region));
        Ok(region)
    }

    fn workspace_region(&self, bytes: usize) -> Result<BufferRegion, ExecutionError> {
        let mut region = self
            .workspace
            .ok_or_else(|| backend("missing planned batch workspace"))?;
        if bytes > region.length as usize {
            return Err(backend("planned batch workspace is too small"));
        }
        region.length = bytes as u32;
        Ok(region)
    }
}

fn reserve_entry<T>(entries: &mut Vec<T>, purpose: &'static str) -> Result<(), ExecutionError> {
    entries
        .try_reserve(1)
        .map_err(|_| DeviceError::Allocation {
            device: BACKEND,
            bytes: entries
                .len()
                .saturating_add(1)
                .saturating_mul(std::mem::size_of::<T>()),
            purpose,
        })?;
    Ok(())
}

fn recording_vec<T>(count: usize, purpose: &'static str) -> Result<Vec<T>, ExecutionError> {
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(count)
        .map_err(|_| DeviceError::Allocation {
            device: BACKEND,
            bytes: count.saturating_mul(std::mem::size_of::<T>()),
            purpose,
        })?;
    Ok(entries)
}

fn backend(error: impl fmt::Display) -> ExecutionError {
    DeviceError::Backend {
        device: BACKEND,
        message: error.to_string(),
    }
    .into()
}

fn incompatible(resource: &'static str) -> ExecutionError {
    ExecutionError::IncompatibleResource {
        device: BACKEND,
        resource,
    }
}

fn packed_kind(kind: GgmlType) -> Option<KernelKind> {
    match kind.0 {
        30 => Some(KernelKind::Bf16),
        8 => Some(KernelKind::Q8_0),
        _ => None,
    }
}

fn kquant_kind(kind: GgmlType) -> Option<KQuantKind> {
    match kind.0 {
        12 => Some(KQuantKind::Q4K),
        14 => Some(KQuantKind::Q6K),
        _ => None,
    }
}

/// Pair the VL library's matvec slot with its ISA stride per 256 columns.
/// One allowlist governs support, byte accounting and recorded dispatches.
fn qwen3vl_matvec(kind: GgmlType) -> Option<(usize, usize)> {
    match kind.0 {
        12 => Some((0, KQuantKind::Q4K.block_bytes())),
        14 => Some((1, KQuantKind::Q6K.block_bytes())),
        13 => Some((11, 176)),
        23 => Some((12, 136)),
        _ => None,
    }
}

// Most RMSNorm, scaled-add and short attention recordings fit in the same
// immutable zero buffer used by tensor initialization. Keep a single write
// even for longer attention so transport failure semantics stay unchanged.
fn workspace_zeroes(len: usize) -> Result<Cow<'static, [u8]>, ExecutionError> {
    match F32_INIT_ZEROES.get(..len) {
        Some(bytes) => Ok(Cow::Borrowed(bytes)),
        None => zero_bytes(len, "native batch workspace").map(Cow::Owned),
    }
}

fn zero_bytes(len: usize, purpose: &'static str) -> Result<Vec<u8>, ExecutionError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| DeviceError::Allocation {
            device: BACKEND,
            bytes: len,
            purpose,
        })?;
    bytes.resize(len, 0);
    Ok(bytes)
}

// Keep small control packets off the heap. A transport may write a partial
// result on failure, so even inline reads must stage before publishing F32s.
fn with_transfer_staging(
    len: usize,
    purpose: &'static str,
    transfer: impl FnOnce(&mut [u8]) -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    if len <= INLINE_TRANSFER_BYTES {
        transfer(&mut [0; INLINE_TRANSFER_BYTES][..len])
    } else {
        let mut storage = zero_bytes(len, purpose)?;
        transfer(&mut storage)
    }
}

fn overlaps(first: BufferRegion, second: BufferRegion) -> bool {
    first.slot == second.slot
        && first.offset < second.offset + u64::from(second.length)
        && second.offset < first.offset + u64::from(first.length)
}

// Recheck the native descriptors before allocating any recording resources.
// This supplements per-command planning, which validates owner, program,
// geometry and extents against the selected profile and retained allocations.
fn validate_independent_rows(
    profile: NativeExecutionProfile,
    plans: &[PlannedCommand],
) -> Result<(), ExecutionError> {
    use NativeExecutionProfile::*;
    if !matches!(
        profile,
        Qwen3VlProbe | Qwen3VlVisionProbe | Qwen3VlMultimodalProbe
    ) {
        return Err(backend(
            "independent linear rows require a Qwen3-VL probe profile",
        ));
    }
    if !matches!(plans.len(), 2 | 4) {
        return Err(incompatible("independent linear row count"));
    }
    fn overwrite(plan: &PlannedCommand) -> Result<&NativeDispatch, ExecutionError> {
        match plan {
            PlannedCommand::Linear {
                command,
                scale: None,
                ..
            } => Ok(command),
            _ => Err(incompatible("independent linear overwrite")),
        }
    }
    let first = overwrite(&plans[0])?;
    if !(1..=512).contains(&first.scalars[1]) {
        return Err(ExecutionError::Shape(
            "independent linear projections require 1..=512 output rows".into(),
        ));
    }
    for (index, plan) in plans.iter().enumerate() {
        let command = overwrite(plan)?;
        if command.program != first.program
            || command.bindings[0] != first.bindings[0]
            || command.scalars != first.scalars
            || command.groups != first.groups
        {
            return Err(incompatible("independent linear weight or geometry"));
        }
        let output = command.bindings[2];
        for (other_index, other) in plans.iter().enumerate() {
            let other = overwrite(other)?;
            if overlaps(output, other.bindings[1])
                || (index != other_index && overlaps(output, other.bindings[2]))
            {
                return Err(backend(
                    "independent linear outputs overlap another operand",
                ));
            }
        }
    }
    Ok(())
}

impl NativeExecutionDevice {
    /// Open an explicit allowlisted native queue with resident fixed-size arenas.
    ///
    /// Only the embedded audited programs are accepted; arbitrary shader bytes are
    /// never exposed. Payload tracing is refused because it reads intermediate data.
    /// HAG enforces the caller's shared budget including guards and page rounding.
    pub fn open(
        path: impl AsRef<Path>,
        budget: &MemoryBudget,
        config: NativeExecutionConfig,
    ) -> Result<Self, ExecutionError> {
        Self::open_with_profile(path, budget, config, NativeExecutionProfile::DenseQwen3)
    }

    /// Open a queue with an explicit operator-probe profile. This does not widen
    /// default serving admission, and resources cannot cross profile/queue owners.
    pub fn open_with_profile(
        path: impl AsRef<Path>,
        budget: &MemoryBudget,
        config: NativeExecutionConfig,
        profile: NativeExecutionProfile,
    ) -> Result<Self, ExecutionError> {
        config.validate()?;
        if std::env::var("HAG_TRACE_SUBMISSION").as_deref() == Ok("1") {
            return Err(backend(
                "disable HAG_TRACE_SUBMISSION=1 before opening resident execution; payload tracing reads intermediate tensors",
            ));
        }
        if NATIVE_KERNEL_ABI
            != (KernelAbi {
                program_resources: [kernels::RSRC1, kernels::RSRC2, kernels::RSRC3],
                raw_descriptor: kernels::RAW_SRD_WORD3,
                threads: kernels::THREADS,
                max_groups: 256,
            })
        {
            return Err(backend("native kernel/queue ABI mismatch"));
        }
        let programs = profile.programs();
        let references: Vec<_> = programs.iter().map(Vec::as_slice).collect();
        // SAFETY: all immutable trusted programs obey the matched GFX1151 ABI;
        // upload is once per queue and every later dispatch is validated below.
        let queue = unsafe {
            ComputeQueue::open_programs_with_abi(
                path,
                budget,
                &references,
                [
                    config.weight_capacity_bytes,
                    config.tensor_capacity_bytes,
                    config.auxiliary_capacity_bytes,
                ],
                NATIVE_KERNEL_ABI,
            )
        }
        .map_err(backend)?;
        if queue.payload_tracing_enabled() {
            return Err(backend(
                "native queue captured payload tracing; disable HAG_TRACE_SUBMISSION and reopen",
            ));
        }
        Self::from_transport_with_profile(config, profile, Box::new(NativeTransport(queue)))
    }

    fn from_transport_with_profile(
        config: NativeExecutionConfig,
        profile: NativeExecutionProfile,
        transport: Box<dyn Transport>,
    ) -> Result<Self, ExecutionError> {
        config.validate()?;
        let counters = NativeExecutionStats {
            allocation_bytes: transport.allocation_bytes(),
            ..Default::default()
        };
        Ok(Self {
            inner: Arc::new(Inner {
                owner: ExecutionOwner::fresh(),
                config,
                profile,
                state: Mutex::new(State {
                    transport,
                    arenas: [
                        Arena::new(config.weight_capacity_bytes),
                        Arena::new(config.tensor_capacity_bytes),
                        Arena::new(config.auxiliary_capacity_bytes),
                    ],
                    counters,
                    timing: None,
                    poisoned: false,
                }),
            }),
        })
    }

    /// The fixed library/admission profile selected when this queue was opened.
    pub fn profile(&self) -> NativeExecutionProfile {
        self.inner.profile
    }

    fn state(&self) -> Result<MutexGuard<'_, State>, ExecutionError> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| ExecutionError::Synchronization {
                device: BACKEND,
                resource: "native queue",
            })?;
        state.ready()?;
        Ok(state)
    }

    fn diagnostic_state(&self) -> MutexGuard<'_, State> {
        match self.inner.state.lock() {
            Ok(state) => state,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.poisoned = true;
                state
            }
        }
    }

    /// Start profiling subsequent transport calls on this queue and its clones.
    /// Idempotent: repeated calls never discard previous measurements.
    pub fn enable_timing(&self) -> Result<(), ExecutionError> {
        self.state()?.timing.get_or_insert_default();
        Ok(())
    }

    /// Snapshot timings without GPU access, even after a transport failure.
    /// Returns `None` until [`Self::enable_timing`] is called.
    pub fn timing(&self) -> Result<Option<NativeExecutionTiming>, ExecutionError> {
        Ok(self.diagnostic_state().timing)
    }

    /// Snapshot counters without touching GPU memory; available even after poisoning.
    pub fn stats(&self) -> Result<NativeExecutionStats, ExecutionError> {
        let state = self.diagnostic_state();
        Ok(NativeExecutionStats {
            weight_live_bytes: state.arenas[WEIGHTS].live,
            tensor_live_bytes: state.arenas[TENSORS].live,
            auxiliary_live_bytes: state.arenas[AUXILIARY].live,
            weight_peak_bytes: state.arenas[WEIGHTS].peak,
            tensor_peak_bytes: state.arenas[TENSORS].peak,
            auxiliary_peak_bytes: state.arenas[AUXILIARY].peak,
            poisoned: state.poisoned || state.transport.is_poisoned(),
            ..state.counters
        })
    }

    fn allocate(&self, slot: usize, bytes: &[u8]) -> Result<Arc<Allocation>, ExecutionError> {
        let span = {
            let mut state = self.state()?;
            let span = state.arenas[slot]
                .reserve(bytes.len())
                .ok_or(DeviceError::Allocation {
                    device: BACKEND,
                    bytes: bytes.len(),
                    purpose: "native HAG arena range",
                })?;
            state.write(slot, u64::from(span.offset), bytes)?;
            span
        };
        Ok(Arc::new(Allocation {
            inner: Arc::clone(&self.inner),
            slot,
            span,
            logical_bytes: bytes.len(),
        }))
    }

    fn allocate_zeroed_tensor(&self, byte_len: usize) -> Result<Arc<Allocation>, ExecutionError> {
        let span = {
            let mut state = self.state()?;
            let span = state.arenas[TENSORS]
                .reserve(byte_len)
                .ok_or(DeviceError::Allocation {
                    device: BACKEND,
                    bytes: byte_len,
                    purpose: "native HAG arena range",
                })?;
            // Keep one reservation and the queue lock for the complete operation.
            // A failed write retains the entire range under the existing poison
            // policy; no partially initialized tensor owner can escape.
            state.fill_tensor(u64::from(span.offset), byte_len, 0.0)?;
            span
        };
        Ok(Arc::new(Allocation {
            inner: Arc::clone(&self.inner),
            slot: TENSORS,
            span,
            logical_bytes: byte_len,
        }))
    }

    fn validate_weight<'a>(
        &self,
        owner: ExecutionOwner,
        payload: Option<&'a NativeWeight>,
        geometry: (GgmlType, usize, usize, usize),
        resource: &'static str,
    ) -> Result<&'a NativeWeight, ExecutionError> {
        let (kind, rows, cols, byte_len) = geometry;
        self.inner.owner.require(owner, resource)?;
        let weight = payload.ok_or_else(|| incompatible(resource))?;
        if !Arc::ptr_eq(&self.inner, &weight.allocation.inner)
            || weight.allocation.slot != WEIGHTS
            || (kind, rows, cols, byte_len)
                != (
                    weight.kind,
                    weight.rows,
                    weight.cols,
                    weight.allocation.logical_bytes,
                )
            || self.inner.profile.packed_size(kind, rows, cols)? != byte_len
        {
            return Err(incompatible(resource));
        }
        Ok(weight)
    }

    fn tensor_region<'a>(
        &self,
        view: &'a F32TensorView,
        resource: &'static str,
    ) -> Result<(&'a NativeTensor, BufferRegion), ExecutionError> {
        self.inner.owner.require(view.owner(), resource)?;
        let tensor = view
            .tensor()
            .payload::<NativeTensor>()
            .ok_or_else(|| incompatible(resource))?;
        if !Arc::ptr_eq(&self.inner, &tensor.allocation.inner)
            || tensor.allocation.slot != TENSORS
            || tensor.len != view.tensor().len()
            || tensor.len.checked_mul(4) != Some(tensor.allocation.logical_bytes)
            || view
                .offset()
                .checked_add(view.len())
                .filter(|end| *end <= tensor.len)
                .is_none()
        {
            return Err(incompatible(resource));
        }
        Ok((
            tensor,
            BufferRegion {
                slot: TENSORS,
                offset: u64::from(tensor.allocation.span.offset) + (view.offset() as u64) * 4,
                length: u32::try_from(view.len() * 4).map_err(|_| incompatible(resource))?,
            },
        ))
    }

    fn read_region(
        &self,
        source: &F32TensorView,
        len: usize,
    ) -> Result<BufferRegion, ExecutionError> {
        let (_, region) = self.tensor_region(source, "host-read tensor view")?;
        if len != source.len() {
            return Err(ExecutionError::Shape(
                "native host read length does not match tensor view".into(),
            ));
        }
        Ok(region)
    }

    fn plan_image(&self, op: &VisionOp) -> Result<PlannedCommand, ExecutionError> {
        op.validate()?;
        let permitted = match self.profile() {
            NativeExecutionProfile::Qwen3VlMultimodalProbe => true,
            NativeExecutionProfile::Qwen3VlVisionProbe => !matches!(op, VisionOp::Copy { .. }),
            NativeExecutionProfile::Qwen3VlProbe => matches!(op, VisionOp::Add { .. }),
            _ => false,
        };
        if !permitted {
            return Err(backend("image command unavailable in this native profile"));
        }
        let (out, output) = self.tensor_region(op.dst(), "image output")?;
        if op.dst().len() > 4608 {
            return Err(backend("native image row exceeds 4608 elements"));
        }
        match op {
            VisionOp::Copy { src, .. } => {
                let (operand, input) = self.tensor_region(src, "row copy input")?;
                if overlaps(output, input) {
                    return Err(backend("native row copy requires disjoint views"));
                }
                Ok(PlannedCommand::Pointwise {
                    program: 18,
                    parameter: 0.0, // HAG requires a nonempty dummy; copy never reads it.
                    output,
                    input,
                    allocations: [out.allocation.clone(), operand.allocation.clone()],
                })
            }
            VisionOp::Add { src, scale, .. } => {
                let (operand, input) = self.tensor_region(src, "residual input")?;
                if overlaps(output, input) || src.len() > kernels::MAX_ELEMENTS {
                    return Err(backend(
                        "scaled add requires disjoint views of at most 4096 elements",
                    ));
                }
                Ok(PlannedCommand::Pointwise {
                    program: 3,
                    output,
                    input,
                    parameter: *scale,
                    allocations: [out.allocation.clone(), operand.allocation.clone()],
                })
            }
            VisionOp::Norm { src, affine, .. } => {
                let (x, input) = self.tensor_region(src, "LayerNorm input")?;
                let (ab, params) = self.tensor_region(affine, "LayerNorm affine")?;
                if overlaps(output, input) || overlaps(output, params) || overlaps(input, params) {
                    return Err(backend("native LayerNorm requires disjoint views"));
                }
                Ok(PlannedCommand::Direct {
                    command: Some(NativeDispatch {
                        program: if self.profile() == NativeExecutionProfile::Qwen3VlMultimodalProbe
                        {
                            15
                        } else {
                            1
                        },
                        scalars: [output.length / 4, 1],
                        bindings: [input, params, output],
                        groups: 1,
                    }),
                    allocations: [
                        x.allocation.clone(),
                        ab.allocation.clone(),
                        out.allocation.clone(),
                    ],
                })
            }
            VisionOp::Activate { kind, .. } => Ok(PlannedCommand::Gelu {
                output,
                kind: *kind,
                allocations: [out.allocation.clone()],
            }),
            VisionOp::Attend {
                dst,
                q,
                k,
                v,
                heads,
            } => {
                // A single query at the end of the visibility window sees
                // every key. Position is already encoded by axial RoPE.
                let rows = k.len() / q.len();
                let dim = q.len() / heads;
                self.plan(&Command::IncrementalCausalAttention {
                    output: dst.clone(),
                    q: q.clone(),
                    k_cache: k.clone(),
                    v_cache: v.clone(),
                    config: IncrementalAttentionConfig {
                        n_query_positions: 1,
                        query_start: rows - 1,
                        n_kv_positions: rows,
                        n_heads: *heads,
                        n_kv_heads: *heads,
                        head_dim: dim,
                        scale: (dim as f32).sqrt().recip(),
                    },
                })
            }
        }
    }

    // Validation does not allocate arena ranges or touch transport memory. The
    // complete command list is planned before lowering its first command.
    fn plan(&self, command: &Command) -> Result<PlannedCommand, ExecutionError> {
        if let Command::Vision(op) = command {
            return self.plan_image(op);
        }
        if self.profile() == NativeExecutionProfile::Qwen3VlVisionProbe
            && !matches!(
                command,
                Command::Linear { .. }
                    | Command::Rope { .. }
                    | Command::IncrementalCausalAttention { .. }
            )
        {
            return Err(backend("unsupported operation in native vision profile"));
        }
        if let Command::EmbeddingRow {
            output,
            weight,
            row,
        } = command
        {
            let packed = self.validate_weight(
                weight.owner(),
                weight.payload(),
                (
                    weight.kind(),
                    weight.rows(),
                    weight.cols(),
                    weight.byte_len(),
                ),
                "embedding prepared weight",
            )?;
            let (tensor, output_region) = self.tensor_region(output, "embedding output tensor")?;
            let (program, stride, groups) = self
                .inner
                .profile
                .embedding_layout(weight.kind(), packed.cols)?;
            if output.len() != packed.cols || *row >= packed.rows {
                return Err(ExecutionError::Shape(
                    "native embedding row/output shape differs from weight".into(),
                ));
            }
            let offset = row.checked_mul(stride).ok_or_else(|| {
                ExecutionError::Shape("native embedding row offset overflows".into())
            })?;
            if offset
                .checked_add(stride)
                .is_none_or(|end| end > packed.allocation.logical_bytes)
            {
                return Err(incompatible("embedding prepared weight extent"));
            }
            return Ok(PlannedCommand::EmbeddingRow {
                program,
                weight: BufferRegion {
                    slot: WEIGHTS,
                    offset: u64::from(packed.allocation.span.offset) + offset as u64,
                    length: stride as u32,
                },
                output: output_region,
                allocations: [
                    Arc::clone(&packed.allocation),
                    Arc::clone(&tensor.allocation),
                ],
                cols: packed.cols as u32,
                groups,
            });
        }
        if let Command::IncrementalCausalAttention {
            output,
            q,
            k_cache,
            v_cache,
            config,
        } = command
        {
            let (out_tensor, out_region) = self.tensor_region(output, "attention output tensor")?;
            let (q_tensor, q_region) = self.tensor_region(q, "attention query tensor")?;
            let (k_tensor, k_region) = self.tensor_region(k_cache, "attention key cache")?;
            let (v_tensor, v_region) = self.tensor_region(v_cache, "attention value cache")?;
            crate::execution::validate_incremental_attention_shape(
                output.len(),
                q.len(),
                k_cache.len(),
                v_cache.len(),
                *config,
            )?;
            if !(1..=256).contains(&config.head_dim)
                || !(1..=32).contains(&config.n_heads)
                || !(1..=32).contains(&config.n_kv_heads)
                || !(1..=256).contains(&config.n_query_positions)
                || !(1..=kernels::MAX_ATTENTION_POSITIONS).contains(&config.n_kv_positions)
            {
                return Err(ExecutionError::Shape(
                    "native attention requires 1..=256 head coordinates/query positions, 1..=16384 cache positions, 1..=32 heads and positive finite scale".into(),
                ));
            }
            let kv_width = config.n_kv_heads * config.head_dim;
            if kv_width > 4096 {
                return Err(ExecutionError::Shape(
                    "native attention requires KV width <=4096".into(),
                ));
            }
            if [q_region, k_region, v_region]
                .into_iter()
                .any(|region| overlaps(out_region, region))
                || overlaps(q_region, k_region)
            {
                return Err(backend(
                    "native HAG refuses attention output/input overlap and query/key descriptor overlap at record time",
                ));
            }
            // K and V are read-only and are never bound in the same physical
            // dispatch. The same is true of Q and V, so those aliases are safe.
            return Ok(PlannedCommand::Attention {
                output: out_region,
                q: q_region,
                k: k_region,
                v: v_region,
                allocations: [
                    Arc::clone(&out_tensor.allocation),
                    Arc::clone(&q_tensor.allocation),
                    Arc::clone(&k_tensor.allocation),
                    Arc::clone(&v_tensor.allocation),
                ],
                config: *config,
            });
        }
        if let Command::Rope {
            x,
            cos,
            sin,
            layout,
            inverse,
        } = command
        {
            let (x_tensor, x_region) = self.tensor_region(x, "RoPE coordinate tensor")?;
            let (cos_tensor, cos_region) = self.tensor_region(cos, "RoPE cosine tensor")?;
            let (sin_tensor, sin_region) = self.tensor_region(sin, "RoPE sine tensor")?;
            if cos.len().checked_mul(2) != Some(x.len())
                || sin.len() != cos.len()
                || cos.len() > kernels::MAX_ROPE_PAIRS
            {
                return Err(ExecutionError::Shape(
                    "native RoPE requires 0..=4096 coordinates and equal half-length coefficients"
                        .into(),
                ));
            }
            if overlaps(cos_region, sin_region)
                || overlaps(cos_region, x_region)
                || overlaps(sin_region, x_region)
            {
                return Err(backend(
                    "native HAG refuses overlapping RoPE coordinate/coefficient views at record time",
                ));
            }
            let flags = u32::from(*layout == RopeLayout::SplitHalf) | (u32::from(*inverse) << 1);
            return Ok(PlannedCommand::Direct {
                command: NativeDispatch::pointwise(
                    6,
                    [cos_region, sin_region, x_region],
                    cos.len(),
                    1 + flags,
                )?,
                allocations: [
                    Arc::clone(&cos_tensor.allocation),
                    Arc::clone(&sin_tensor.allocation),
                    Arc::clone(&x_tensor.allocation),
                ],
            });
        }
        if let Command::RmsNorm {
            output,
            input,
            weight,
            eps,
        } = command
        {
            if !eps.is_finite() || *eps < 0.0 {
                return Err(ExecutionError::Shape(
                    "native RMSNorm epsilon must be finite and non-negative".into(),
                ));
            }
            let (input_tensor, input_region) = self.tensor_region(input, "RMSNorm input tensor")?;
            let (output_tensor, output_region) =
                self.tensor_region(output, "RMSNorm output tensor")?;
            if !(1..=self.inner.profile.rms_limit()).contains(&input.len())
                || output.len() != input.len()
            {
                return Err(ExecutionError::Shape(format!(
                    "native RMSNorm requires equal input/output lengths of 1..={} elements",
                    self.inner.profile.rms_limit()
                )));
            }
            if overlaps(input_region, output_region) {
                return Err(backend(
                    "native HAG refuses overlapping RMSNorm input/output views at record time",
                ));
            }
            let weight = if let Some(weight) = weight {
                let (tensor, region) = self.tensor_region(weight, "RMSNorm weight tensor")?;
                if weight.len() != input.len() {
                    return Err(ExecutionError::Shape(
                        "native RMSNorm weight length must match input".into(),
                    ));
                }
                if overlaps(region, output_region) {
                    return Err(backend(
                        "native HAG refuses overlapping RMSNorm weight/output views at record time",
                    ));
                }
                // Input and weight may overlap: neither dispatch writes either.
                Some((region, Arc::clone(&tensor.allocation)))
            } else {
                None
            };
            return Ok(PlannedCommand::RmsNorm {
                output: output_region,
                input: input_region,
                allocations: [
                    Arc::clone(&input_tensor.allocation),
                    Arc::clone(&output_tensor.allocation),
                ],
                weight,
                eps: *eps,
            });
        }
        if let Command::SigmoidGate {
            output,
            input,
            gate,
        } = command
        {
            if self.profile() != NativeExecutionProfile::Qwen35Probe
                || kernels::QWEN35_PROGRAM_COUNT <= 16
            {
                return Err(backend(
                    "sigmoid gate is unavailable in this native program library",
                ));
            }
            let (out, out_region) = self.tensor_region(output, "sigmoid output tensor")?;
            let (src, in_region) = self.tensor_region(input, "sigmoid input tensor")?;
            let (g, gate_region) = self.tensor_region(gate, "sigmoid gate tensor")?;
            if output.len() != input.len()
                || input.len() != gate.len()
                || input.len() > kernels::MAX_ELEMENTS
                || overlaps(out_region, in_region)
                || overlaps(out_region, gate_region)
                || overlaps(in_region, gate_region)
            {
                return Err(ExecutionError::Shape(
                    "native sigmoid gate requires equal disjoint views of at most 4096 elements"
                        .into(),
                ));
            }
            return Ok(PlannedCommand::Direct {
                command: NativeDispatch::pointwise(
                    16,
                    [gate_region, in_region, out_region],
                    input.len(),
                    1,
                )?,
                allocations: [
                    Arc::clone(&out.allocation),
                    Arc::clone(&src.allocation),
                    Arc::clone(&g.allocation),
                ],
            });
        }
        if let Command::SwiGlu { gate, up, limit } = command {
            if !limit.is_finite() || *limit < 0.0 {
                return Err(ExecutionError::Shape(
                    "native SwiGLU limit must be finite and non-negative".into(),
                ));
            }
            let (gate_tensor, gate_region) = self.tensor_region(gate, "SwiGLU gate tensor")?;
            let (up_tensor, up_region) = self.tensor_region(up, "SwiGLU up tensor")?;
            if gate.len() != up.len() || gate.len() > kernels::MAX_ELEMENTS {
                return Err(ExecutionError::Shape(
                    "native SwiGLU requires equal view lengths of 0..=4096 elements".into(),
                ));
            }
            if overlaps(gate_region, up_region) {
                return Err(backend(
                    "native HAG refuses overlapping SwiGLU gate/up views at record time",
                ));
            }
            return Ok(PlannedCommand::Pointwise {
                program: 2,
                output: gate_region,
                input: up_region,
                allocations: [
                    Arc::clone(&gate_tensor.allocation),
                    Arc::clone(&up_tensor.allocation),
                ],
                parameter: *limit,
            });
        }
        let Command::Linear {
            output,
            input,
            weight,
            mode,
        } = command
        else {
            return Err(backend(
                "native HAG does not implement this operation; no CPU fallback",
            ));
        };
        self.plan_linear(output, input, weight, *mode)
    }

    // This is also the direct recording path. Validate all handles and
    // physical extents here, without first cloning them into a Command.
    fn plan_linear(
        &self,
        output: &F32TensorView,
        input: &F32TensorView,
        weight: &PreparedWeight,
        mode: LinearMode,
    ) -> Result<PlannedCommand, ExecutionError> {
        Command::validate_linear(output, input, weight, mode)?;
        let scale = match mode {
            LinearMode::Overwrite => None,
            LinearMode::ScaledAdd { scale } => Some(scale),
        };
        let packed = self.validate_weight(
            weight.owner(),
            weight.payload(),
            (
                weight.kind(),
                weight.rows(),
                weight.cols(),
                weight.byte_len(),
            ),
            "prepared weight",
        )?;
        let (input_tensor, input_region) = self.tensor_region(input, "linear input tensor")?;
        let (output_tensor, output_region) = self.tensor_region(output, "linear output tensor")?;
        if overlaps(input_region, output_region) {
            return Err(backend(
                "native HAG refuses overlapping linear input/output views at record time",
            ));
        }
        let weight_region = BufferRegion {
            slot: WEIGHTS,
            offset: u64::from(packed.allocation.span.offset),
            length: weight.byte_len() as u32,
        };
        // The wider F16 shader may overwrite a 4,608-wide row. The
        // separate scaled residual shader still accepts at most 4,096.
        let groups = if weight.kind().0 == 1 && scale.is_none() {
            kernels::vision_f16::dispatch_groups(packed.rows)
        } else {
            kernels::dispatch_groups(packed.rows)
        }
        .map_err(|message| ExecutionError::Shape(message.into()))?;
        Ok(PlannedCommand::Linear {
            command: NativeDispatch {
                program: self.inner.profile.linear_program(weight.kind())?,
                bindings: [weight_region, input_region, output_region],
                scalars: [packed.cols as u32, packed.rows as u32],
                groups,
            },
            allocations: [
                Arc::clone(&packed.allocation),
                Arc::clone(&input_tensor.allocation),
                Arc::clone(&output_tensor.allocation),
            ],
            scale,
        })
    }

    fn auxiliary_region(allocation: &Allocation) -> BufferRegion {
        BufferRegion {
            slot: AUXILIARY,
            offset: u64::from(allocation.span.offset),
            length: allocation.logical_bytes as u32,
        }
    }

    fn lower_request(&self, request: ExecutionRequest<'_>) -> Result<LoweredBatch, ExecutionError> {
        match request {
            ExecutionRequest::Commands(commands) => {
                if let Some(owner) = commands.owner() {
                    self.inner.owner.require(owner, "command list")?;
                }
                if commands.has_independent_rows() {
                    if matches!(commands.commands().first(), Some(Command::RmsNorm { .. })) {
                        return self
                            .lower_rms_rows(commands.commands())
                            .map(LoweredBatch::RmsRows);
                    }
                    return self.lower_rows(commands.len(), |i| self.plan(&commands.commands()[i]));
                }
                if let [command] = commands.commands() {
                    let plan = {
                        let _state = self.state()?;
                        self.plan(command)?
                    };
                    return self.lower_single_plan(plan);
                }
                let mut plans = recording_vec(commands.len(), "native command plans")?;
                {
                    let _state = self.state()?;
                    for command in commands.commands() {
                        plans.push(self.plan(command)?);
                    }
                }
                self.lower_plans(plans).map(LoweredBatch::Ordered)
            }
            ExecutionRequest::Linear {
                output,
                input,
                weight,
                mode,
            } => {
                let plan = {
                    let _state = self.state()?;
                    self.plan_linear(output, input, weight, mode)?
                };
                self.lower_single_plan(plan)
            }
            ExecutionRequest::IndependentLinearRows {
                weight,
                inputs,
                outputs,
            } => {
                if inputs.len() != outputs.len() {
                    return Err(incompatible("independent linear row count"));
                }
                self.lower_rows(inputs.len(), |i| {
                    self.plan_linear(&outputs[i], &inputs[i], weight, LinearMode::Overwrite)
                })
            }
        }
    }

    // Independent overwrites have no parameters, workspace or ordered
    // lowering. Bound the temporary plan by the only admitted group sizes.
    fn lower_rows(
        &self,
        count: usize,
        plan: impl Fn(usize) -> Result<PlannedCommand, ExecutionError>,
    ) -> Result<LoweredBatch, ExecutionError> {
        // The caller's operands keep every planned allocation alive.
        // Release the queue lock before assembling the immutable recording.
        let state = self.state()?;
        match count {
            2 => {
                let plans = [plan(0)?, plan(1)?];
                drop(state);
                self.pack_rows(&plans)
            }
            4 => {
                let plans = [plan(0)?, plan(1)?, plan(2)?, plan(3)?];
                drop(state);
                self.pack_rows(&plans)
            }
            _ => Err(incompatible("independent linear row count")),
        }
    }

    fn pack_rows(&self, plans: &[PlannedCommand]) -> Result<LoweredBatch, ExecutionError> {
        validate_independent_rows(self.profile(), plans)?;
        let PlannedCommand::Linear {
            command: first,
            allocations,
            ..
        } = &plans[0]
        else {
            return Err(incompatible("independent linear overwrite"));
        };
        let weight = &allocations[0];
        let mut rows = [[first.bindings[1], first.bindings[2]]; 4];
        let mut tensors: [Option<Arc<Allocation>>; 8] = Default::default();
        let mut retained = 0;
        for (row, plan) in rows.iter_mut().zip(plans) {
            let PlannedCommand::Linear {
                command,
                allocations: [packed, input, output],
                ..
            } = plan
            else {
                return Err(incompatible("independent linear overwrite"));
            };
            if !Arc::ptr_eq(weight, packed) {
                return Err(incompatible("independent linear weight owner"));
            }
            *row = [command.bindings[1], command.bindings[2]];
            for allocation in [input, output] {
                if !tensors[..retained]
                    .iter()
                    .flatten()
                    .any(|other| Arc::ptr_eq(other, allocation))
                {
                    tensors[retained] = Some(Arc::clone(allocation));
                    retained += 1;
                }
            }
        }
        Ok(LoweredBatch::Independent(NativeRowBatch {
            program: first.program,
            weight_region: first.bindings[0],
            scalars: first.scalars,
            groups: first.groups,
            count: plans.len(),
            rows,
            weight: Arc::clone(weight),
            _tensors: tensors,
        }))
    }

    // As in RecordingResources, reserve scratch first and release the queue
    // lock before any owner can drop on scalar or descriptor failure.
    fn lower_with_scratch<const N: usize>(
        &self,
        allocations: [Arc<Allocation>; 3],
        bytes: usize,
        value: f32,
        lower: impl FnOnce(BufferRegion, BufferRegion) -> Result<[NativeDispatch; N], ExecutionError>,
    ) -> Result<NativeInlineBatch<N, 2>, ExecutionError> {
        let scratch = self.allocate(AUXILIARY, &workspace_zeroes(bytes)?)?;
        let scalar = self.allocate(AUXILIARY, &value.to_le_bytes())?;
        let commands = lower(
            Self::auxiliary_region(&scratch),
            Self::auxiliary_region(&scalar),
        )?;
        Ok(NativeInlineBatch::new(
            commands,
            allocations,
            [scratch, scalar],
        ))
    }

    fn lower_single_plan(&self, plan: PlannedCommand) -> Result<LoweredBatch, ExecutionError> {
        let (command, allocations) = match plan {
            PlannedCommand::EmbeddingRow {
                program,
                weight,
                output,
                allocations: [packed, dst],
                cols,
                groups,
            } => {
                let dummy = self.allocate(AUXILIARY, &0_f32.to_le_bytes())?;
                let bindings = [weight, Self::auxiliary_region(&dummy), output];
                (
                    NativeDispatch::embedding(program, bindings, cols, groups),
                    [packed, dst, dummy],
                )
            }
            PlannedCommand::Gelu {
                output,
                kind,
                allocations: [dst],
            } => {
                // Even this unary operator needs two disjoint dummy SRDs.
                let a = self.allocate(AUXILIARY, &0_f32.to_le_bytes())?;
                let b = self.allocate(AUXILIARY, &1_f32.to_le_bytes())?;
                let bindings = [
                    Self::auxiliary_region(&a),
                    Self::auxiliary_region(&b),
                    output,
                ];
                (
                    NativeDispatch::gelu(self.profile(), kind, bindings),
                    [dst, a, b],
                )
            }
            PlannedCommand::Attention {
                output,
                q,
                k,
                v,
                config,
                allocations,
            } => {
                return self
                    .lower_attention([output, q, k, v], config, allocations)
                    .map(LoweredBatch::Attention);
            }
            PlannedCommand::Linear {
                command,
                allocations,
                scale: None,
            }
            | PlannedCommand::Direct {
                command: Some(command),
                allocations,
            } => (command, allocations),
            PlannedCommand::Linear {
                command,
                allocations,
                scale: Some(scale),
            } => {
                return self
                    .lower_with_scratch(
                        allocations,
                        command.bindings[2].length as usize,
                        scale,
                        |scratch, parameter| Ok(command.scaled_add(scratch, parameter)),
                    )
                    .map(LoweredBatch::Pair);
            }
            PlannedCommand::RmsNorm {
                output,
                input,
                weight: Some((weight, owner)),
                eps,
                allocations: [src, dst],
            } => {
                let len = input.length as usize / 4;
                let stages = |scratch, parameter| {
                    Ok::<_, ExecutionError>([
                        NativeDispatch::normalize(self.profile(), parameter, input, scratch)?,
                        NativeDispatch::weight_slice(weight, scratch, output, 0)?,
                    ])
                };
                if len <= kernels::MAX_ELEMENTS {
                    return self
                        .lower_with_scratch([src, dst, owner], input.length as usize, eps, stages)
                        .map(LoweredBatch::Pair);
                }
                // The wider Qwen35 profile still needs just one extra
                // pointwise slice. Never silently truncate a future profile.
                if len > 2 * kernels::MAX_ELEMENTS {
                    return Err(incompatible("native inline RMSNorm width"));
                }
                return self
                    .lower_with_scratch(
                        [src, dst, owner],
                        input.length as usize,
                        eps,
                        |scratch, parameter| {
                            let [norm, first] = stages(scratch, parameter)?;
                            let tail = NativeDispatch::weight_slice(
                                weight,
                                scratch,
                                output,
                                kernels::MAX_ELEMENTS,
                            )?;
                            Ok([norm, first, tail])
                        },
                    )
                    .map(LoweredBatch::Triple);
            }
            PlannedCommand::RmsNorm {
                output,
                input,
                weight: None,
                eps,
                allocations: [src, dst],
            } => {
                let scalar = self.allocate(AUXILIARY, &eps.to_le_bytes())?;
                let command = NativeDispatch::normalize(
                    self.profile(),
                    Self::auxiliary_region(&scalar),
                    input,
                    output,
                )?;
                (command, [src, dst, scalar])
            }
            PlannedCommand::Pointwise {
                program,
                output,
                input,
                parameter,
                allocations: [dst, src],
            } if output.length != 0 => {
                // One immutable scalar, so there is nothing to intern. The
                // planning lock has already been released before allocation.
                let scalar = self.allocate(AUXILIARY, &parameter.to_le_bytes())?;
                let command = NativeDispatch::pointwise(
                    program,
                    [Self::auxiliary_region(&scalar), input, output],
                    output.length as usize / 4,
                    1,
                )?
                .ok_or_else(|| incompatible("empty pointwise output"))?;
                (command, [dst, src, scalar])
            }
            plan => return self.lower_plans([plan]).map(LoweredBatch::Ordered),
        };
        Ok(LoweredBatch::Single(NativeSingleBatch::new(
            [command],
            allocations,
            [],
        )))
    }

    // The planning lock is released before lowering or dropping any owners.
    fn lower_plans(
        &self,
        plans: impl AsRef<[PlannedCommand]> + IntoIterator<Item = PlannedCommand>,
    ) -> Result<NativeBatch, ExecutionError> {
        let semantic_count = plans.as_ref().len();
        let (mut resources, mut native) = RecordingResources::prepare(self, plans.as_ref())?;
        let capacity = native.capacity();
        for plan in plans {
            self.lower(plan, &mut native, &mut resources)?;
        }
        debug_assert_eq!(
            native.capacity(),
            capacity,
            "dispatch forecast was too small"
        );
        Ok(NativeBatch {
            inner: Arc::clone(&self.inner),
            semantic_count,
            commands: native,
            _retained: resources.retained,
        })
    }

    // No queue guard is held here: a failed allocation may drop newly created
    // Allocation owners, whose Drop must reacquire the mutex to reclaim spans.
    fn lower(
        &self,
        plan: PlannedCommand,
        commands: &mut Vec<NativeDispatch>,
        resources: &mut RecordingResources,
    ) -> Result<(), ExecutionError> {
        // Operands were retained before lowering. Every operator fully overwrites
        // its workspace before reading it, and submit fences each dispatch before
        // the next operator may reuse that workspace. Parameters never overlap it.
        match plan {
            PlannedCommand::Direct { command, .. } => commands.extend(command),
            PlannedCommand::Pointwise {
                program,
                output,
                input,
                parameter,
                ..
            } => {
                if output.length != 0 {
                    let scalar = resources.parameter(self, parameter)?;
                    commands.extend(NativeDispatch::pointwise(
                        program,
                        [scalar, input, output],
                        output.length as usize / 4,
                        1,
                    )?);
                }
            }
            PlannedCommand::Gelu { output, kind, .. } => {
                // HAG requires three disjoint, nonempty descriptors even for
                // an in-place unary operator. The two dummies are never read.
                let a = resources.parameter(self, 0.)?;
                let b = resources.parameter(self, 1.)?;
                commands.push(NativeDispatch::gelu(self.profile(), kind, [a, b, output]));
            }
            PlannedCommand::EmbeddingRow {
                program,
                weight,
                output,
                cols,
                groups,
                ..
            } => {
                let dummy = resources.parameter(self, 0.0)?;
                commands.push(NativeDispatch::embedding(
                    program,
                    [weight, dummy, output],
                    cols,
                    groups,
                ));
            }
            PlannedCommand::Attention {
                output,
                q,
                k,
                v,
                config,
                ..
            } => {
                let scale = resources.parameter(self, config.scale)?;
                let workspace = resources.workspace_region(attention::workspace_bytes(&config)?)?;
                AttentionDispatches::new([output, q, k, v], config, workspace, scale)?.visit(
                    |command| {
                        commands.push(command);
                        Ok(())
                    },
                )?;
            }
            PlannedCommand::Linear { command, scale, .. } => {
                if let Some(scale) = scale {
                    let parameter = resources.parameter(self, scale)?;
                    let scratch =
                        resources.workspace_region(command.bindings[2].length as usize)?;
                    commands.extend(command.scaled_add(scratch, parameter));
                } else {
                    commands.push(command);
                }
            }
            PlannedCommand::RmsNorm {
                output,
                input,
                weight,
                eps,
                ..
            } => {
                let parameter = resources.parameter(self, eps)?;
                if let Some((weight_region, _)) = weight {
                    let scratch = resources.workspace_region(input.length as usize)?;
                    commands.push(NativeDispatch::normalize(
                        self.profile(),
                        parameter,
                        input,
                        scratch,
                    )?);
                    // Normalization is one full-width reduction. Only the
                    // following pointwise multiply is sliced to the unchanged
                    // 4096-element shader limit; each slice has exact extents.
                    let len = input.length as usize / 4;
                    for first in (0..len).step_by(kernels::MAX_ELEMENTS) {
                        commands.push(NativeDispatch::weight_slice(
                            weight_region,
                            scratch,
                            output,
                            first,
                        )?);
                    }
                } else {
                    commands.push(NativeDispatch::normalize(
                        self.profile(),
                        parameter,
                        input,
                        output,
                    )?);
                }
            }
        }
        Ok(())
    }
}

impl sealed::Sealed for NativeExecutionDevice {}

impl ExecutionDevice for NativeExecutionDevice {
    fn name(&self) -> &'static str {
        BACKEND
    }

    fn supports(&self, kind: GgmlType) -> bool {
        self.inner.profile.supports(kind)
    }

    fn owns_view(&self, view: &F32TensorView) -> bool {
        view.owner() == self.inner.owner
    }

    fn finite_check_spec(&self) -> Option<FiniteCheckSpec> {
        self.profile().finite_check_spec()
    }

    fn prepare_finite_check(&self) -> Result<FiniteCheck, ExecutionError> {
        if self.finite_check_spec().is_none() {
            return Err(backend(
                "native finite validation requires a probe library with a finite-status shader",
            ));
        }
        let check = finite::NativeFiniteCheck::new(self)?;
        Ok(FiniteCheck::new(self.inner.owner, check))
    }

    fn check_finite(
        &self,
        check: &mut FiniteCheck,
        input: &F32TensorView,
        control: &mut dyn FnMut() -> Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        self.inner.owner.require(check.owner(), "finite checker")?;
        self.inner
            .owner
            .require(input.owner(), "finite-check input")?;
        if self.finite_check_spec().is_none() {
            return Err(backend(
                "native finite validation requires a probe library with a finite-status shader",
            ));
        }
        let native = check
            .payload_mut::<finite::NativeFiniteCheck>()
            .ok_or_else(|| incompatible("finite checker"))?;
        // The private owner revalidates actual input storage/extent and rejects
        // private packet aliases before pending writes or dispatch. It retains
        // both allocations through fence/status read and preserves queue poison.
        native.check_controlled(input, control)
    }

    fn upload_weight(&self, weight: &Weight<'_>) -> Result<EncodedWeight, ExecutionError> {
        let expected = self
            .inner
            .profile
            .packed_size(weight.kind, weight.rows, weight.cols)?;
        if weight.bytes.len() != expected {
            return Err(ExecutionError::Shape(format!(
                "native packed weight needs {expected} bytes, got {}",
                weight.bytes.len()
            )));
        }
        let allocation = self.allocate(WEIGHTS, weight.bytes)?;
        Ok(EncodedWeight::new(
            self.inner.owner,
            weight.kind,
            weight.rows,
            weight.cols,
            expected,
            Arc::new(NativeWeight {
                allocation,
                kind: weight.kind,
                rows: weight.rows,
                cols: weight.cols,
            }),
        ))
    }

    fn prepare_weight(&self, weight: &EncodedWeight) -> Result<PreparedWeight, ExecutionError> {
        self.validate_weight(
            weight.owner(),
            weight.payload(),
            (
                weight.kind(),
                weight.rows(),
                weight.cols(),
                weight.byte_len(),
            ),
            "encoded weight",
        )?;
        let _state = self.state()?;
        Ok(weight.as_prepared())
    }

    fn allocate_f32(&self, len: usize) -> Result<F32Tensor, ExecutionError> {
        let byte_len = len
            .checked_mul(4)
            .filter(|bytes| *bytes <= self.inner.config.tensor_capacity_bytes as usize)
            .ok_or_else(|| {
                ExecutionError::Shape(
                    "native f32 allocation exceeds tensor arena capacity or overflows".into(),
                )
            })?;
        let allocation = self.allocate_zeroed_tensor(byte_len)?;
        Ok(F32Tensor::new(
            self.inner.owner,
            len,
            Arc::new(NativeTensor { allocation, len }),
        ))
    }

    fn write_f32(&self, destination: &F32TensorView, values: &[f32]) -> Result<(), ExecutionError> {
        let (_, region) = self.tensor_region(destination, "host-write tensor view")?;
        if values.len() != destination.len() {
            return Err(ExecutionError::Shape(
                "native host write length does not match tensor view".into(),
            ));
        }
        #[cfg(target_endian = "little")]
        {
            // SAFETY: f32 consists of four initialized bytes with no padding.
            // The shared byte view covers the same slice and the synchronous
            // transport does not retain it. Native byte order matches HAG.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    values.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(values),
                )
            };
            self.state()?.write(region.slot, region.offset, bytes)
        }
        #[cfg(target_endian = "big")]
        {
            with_transfer_staging(
                region.length as usize,
                "native host write staging",
                |bytes| {
                    for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                        *chunk = value.to_le_bytes();
                    }
                    self.state()?.write(region.slot, region.offset, bytes)
                },
            )
        }
    }

    fn fill_f32(&self, destination: &F32TensorView, value: f32) -> Result<(), ExecutionError> {
        let (_, region) = self.tensor_region(destination, "host-fill tensor view")?;
        self.state()?
            .fill_tensor(region.offset, region.length as usize, value)
    }

    fn read_f32(&self, source: &F32TensorView, values: &mut [f32]) -> Result<(), ExecutionError> {
        let region = self.read_region(source, values.len())?;
        with_transfer_staging(
            region.length as usize,
            "native host read staging",
            |bytes| {
                self.state()?.read(region, bytes)?;
                for (value, chunk) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*chunk);
                }
                Ok(())
            },
        )
    }

    #[cfg(target_endian = "little")]
    fn read_f32_scratch(
        &self,
        source: &F32TensorView,
        scratch: &mut [f32],
    ) -> Result<(), ExecutionError> {
        let region = self.read_region(source, scratch.len())?;
        let len = std::mem::size_of_val(scratch);
        // SAFETY: the caller lends this entire initialized slice exclusively.
        // f32 has no padding, and every bit pattern (including a partial
        // transfer on error) is valid. The byte borrow ends with this read.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<u8>(), len) };
        self.state()?.read(region, bytes)
    }

    fn record(&self, commands: &CommandList) -> Result<RecordedBatch, ExecutionError> {
        Ok(self
            .lower_request(ExecutionRequest::Commands(commands))?
            .into_recorded(self.inner.owner))
    }

    fn record_linear(
        &self,
        output: &F32TensorView,
        input: &F32TensorView,
        weight: &PreparedWeight,
        mode: LinearMode,
    ) -> Result<RecordedBatch, ExecutionError> {
        Ok(self
            .lower_request(ExecutionRequest::Linear {
                output,
                input,
                weight,
                mode,
            })?
            .into_recorded(self.inner.owner))
    }

    fn record_independent_linear_rows(
        &self,
        weight: &PreparedWeight,
        inputs: &[F32TensorView],
        outputs: &[F32TensorView],
    ) -> Result<RecordedBatch, ExecutionError> {
        Ok(self
            .lower_request(ExecutionRequest::IndependentLinearRows {
                weight,
                inputs,
                outputs,
            })?
            .into_recorded(self.inner.owner))
    }

    fn execute_once(
        &self,
        request: ExecutionRequest<'_>,
        before_submit: &mut dyn FnMut() -> Result<(), ExecutionError>,
    ) -> Result<(), ExecutionError> {
        let batch = self.lower_request(request)?;
        before_submit()?;
        // The callback can itself use or poison the device. Recheck readiness,
        // and release the lock before dropping any retained arena allocations.
        let mut state = self.state()?;
        state.submit_dispatches(batch.dispatches())
    }

    fn submit(&self, batch: &RecordedBatch) -> Result<Submission, ExecutionError> {
        self.inner.owner.require(batch.owner(), "recorded batch")?;
        let native = BatchView::recorded(batch)?;
        if !Arc::ptr_eq(&self.inner, native.inner) {
            return Err(incompatible("recorded batch"));
        }
        self.state()?.submit_dispatches(native.dispatches)?;
        Ok(batch.completed_submission())
    }

    fn wait(&self, submission: &Submission) -> Result<(), ExecutionError> {
        self.inner.owner.require(submission.owner(), "submission")?;
        let inner = submission
            .payload::<NativeSingleBatch>()
            .map(|single| &single.first.inner)
            .or_else(|| {
                submission
                    .payload::<NativePairBatch>()
                    .map(|pair| &pair.first.inner)
            })
            .or_else(|| {
                submission
                    .payload::<NativeAttentionBatch>()
                    .map(NativeAttentionBatch::inner)
            })
            .or_else(|| {
                submission
                    .payload::<NativeTripleBatch>()
                    .map(|triple| &triple.first.inner)
            })
            .or_else(|| {
                submission
                    .payload::<NativeRowBatch>()
                    .map(|rows| &rows.weight.inner)
            })
            .or_else(|| {
                submission
                    .payload::<NativeRmsRows>()
                    .map(NativeRmsRows::inner)
            })
            .or_else(|| {
                submission
                    .payload::<NativeBatch>()
                    .map(|batch| &batch.inner)
            })
            .ok_or_else(|| incompatible("submission"))?;
        if !Arc::ptr_eq(&self.inner, inner) {
            return Err(incompatible("submission"));
        }
        // submit already waited every native fence. Repeated waits replay this known
        // successful completion even if a later, separate submission poisons the queue.
        Ok(())
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "native_rows_tests.rs"]
mod native_rows_tests;

#[cfg(test)]
#[path = "native_vision_tests.rs"]
mod native_vision_tests;

#[cfg(test)]
mod profile_tests {
    use super::*;

    #[test]
    fn cached_profile_charge_matches_the_actual_shader_library() {
        for profile in [
            NativeExecutionProfile::DenseQwen3,
            NativeExecutionProfile::Qwen35Probe,
            NativeExecutionProfile::Qwen3VlProbe,
            NativeExecutionProfile::Qwen3VlVisionProbe,
            NativeExecutionProfile::Qwen3VlMultimodalProbe,
        ] {
            let programs = profile.programs();
            let references: Vec<_> = programs.iter().map(Vec::as_slice).collect();
            let expected = shader_library_bytes(&references).unwrap();
            assert_eq!(profile.shader_bytes().unwrap(), expected);
            assert_eq!(profile.shader_bytes().unwrap(), expected);
        }
    }

    #[test]
    fn finite_profile_metadata_uses_real_library_without_opening_a_device() {
        assert_eq!(NativeExecutionProfile::DenseQwen3.finite_check_spec(), None);
        for (profile, slot) in [
            (NativeExecutionProfile::Qwen35Probe, 17),
            (NativeExecutionProfile::Qwen3VlProbe, 13),
            (NativeExecutionProfile::Qwen3VlVisionProbe, 5),
            (NativeExecutionProfile::Qwen3VlMultimodalProbe, 13),
        ] {
            assert_eq!(profile.finite_program(), Some(slot));
            assert_eq!(
                profile.finite_check_spec(),
                Some(FiniteCheckSpec {
                    max_elements: 65_536,
                    resident_tensor_bytes: 276,
                    initialization_write_bytes: 548,
                    host_scratch_bytes: 512,
                    physical_dispatches: 1,
                    logical_submissions: 1,
                    pending_write_bytes: 256,
                    status_read_bytes: 256,
                })
            );
        }
    }

    #[test]
    fn finite_instance_metadata_delegates_without_resources_transfers_or_health_claim() {
        for profile in [
            NativeExecutionProfile::DenseQwen3,
            NativeExecutionProfile::Qwen35Probe,
            NativeExecutionProfile::Qwen3VlProbe,
            NativeExecutionProfile::Qwen3VlVisionProbe,
            NativeExecutionProfile::Qwen3VlMultimodalProbe,
        ] {
            // Only the existing hardware-free recorder is constructed. No fake
            // program count/support override is supplied to either query.
            let device = recorder(profile);
            let before = device.stats().unwrap();
            assert_eq!(
                ExecutionDevice::finite_check_spec(&device),
                profile.finite_check_spec()
            );
            assert_eq!(device.stats().unwrap(), before);
            device.inner.state.lock().unwrap().poisoned = true;
            let poisoned = device.stats().unwrap();
            assert!(poisoned.poisoned);
            assert_eq!(
                ExecutionDevice::finite_check_spec(&device),
                profile.finite_check_spec()
            );
            assert_eq!(device.stats().unwrap(), poisoned);
        }
    }

    // Exercises admission and recording only. There is deliberately no CPU
    // imitation of the new ISA, and reaching submit/read is a test failure.
    struct RecordingTransport {
        capacities: [u32; 3],
        charge: u64,
    }
    impl Transport for RecordingTransport {
        fn allocation_bytes(&self) -> u64 {
            self.charge
        }
        fn is_poisoned(&self) -> bool {
            false
        }
        fn write(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
            assert!(offset + bytes.len() as u64 <= u64::from(self.capacities[slot]));
            Ok(())
        }
        fn read(
            &mut self,
            _slot: usize,
            _offset: u64,
            _bytes: &mut [u8],
        ) -> Result<(), ExecutionError> {
            panic!("profile recording tests must not read device data")
        }
        fn dispatch(
            &mut self,
            _program: usize,
            _bindings: [BufferRegion; 3],
            _scalars: [u32; 2],
            _groups: u32,
        ) -> Result<u64, ExecutionError> {
            panic!("profile recording tests must not execute ISA")
        }
    }

    pub(super) fn recorder(profile: NativeExecutionProfile) -> NativeExecutionDevice {
        let config = NativeExecutionConfig {
            weight_capacity_bytes: 256 * 1024,
            tensor_capacity_bytes: 256 * 1024,
            auxiliary_capacity_bytes: 64 * 1024,
        };
        NativeExecutionDevice::from_transport_with_profile(
            config,
            profile,
            Box::new(RecordingTransport {
                capacities: [
                    config.weight_capacity_bytes,
                    config.tensor_capacity_bytes,
                    config.auxiliary_capacity_bytes,
                ],
                charge: config.allocation_bytes_for_profile(profile).unwrap(),
            }),
        )
        .unwrap()
    }

    pub(super) fn prepared(
        device: &NativeExecutionDevice,
        kind: u32,
        rows: usize,
        cols: usize,
    ) -> PreparedWeight {
        let kind = GgmlType(kind);
        let bytes = vec![0; device.profile().packed_size(kind, rows, cols).unwrap()];
        let encoded = device
            .upload_weight(&Weight {
                bytes: &bytes,
                kind,
                rows,
                cols,
            })
            .unwrap();
        device.prepare_weight(&encoded).unwrap()
    }

    #[test]
    fn explicit_profiles_keep_libraries_costs_and_format_admission_separate() {
        use NativeExecutionProfile::*;
        assert_eq!(NativeExecutionProfile::default(), DenseQwen3);
        assert_eq!(DenseQwen3.programs(), kernels::program_bytes());
        assert_eq!(DenseQwen3.programs().len(), 11);
        assert_eq!(Qwen35Probe.programs(), kernels::qwen35_program_bytes());
        assert_eq!(Qwen35Probe.programs().len(), 18);
        let config = NativeExecutionConfig {
            weight_capacity_bytes: 4097,
            tensor_capacity_bytes: 1,
            auxiliary_capacity_bytes: 1,
        };
        assert_eq!(config.allocation_bytes().unwrap(), 53_248);
        assert_eq!(
            config.allocation_bytes().unwrap(),
            config.allocation_bytes_for_profile(DenseQwen3).unwrap()
        );
        let library = Qwen35Probe.programs();
        let references: Vec<_> = library.iter().map(Vec::as_slice).collect();
        let charge = shader_library_bytes(&references).unwrap() + 4096 + 8192 + 4096 * 2 + 3 * 8192;
        assert_eq!(
            config.allocation_bytes_for_profile(Qwen35Probe).unwrap(),
            charge
        );
        for profile in [
            DenseQwen3,
            Qwen35Probe,
            Qwen3VlProbe,
            Qwen3VlVisionProbe,
            Qwen3VlMultimodalProbe,
        ] {
            let device = recorder(profile);
            assert_eq!(device.profile(), profile);
            for kind in [0, 1, 8, 12, 13, 14, 20, 23, 30] {
                assert_eq!(
                    device.supports(GgmlType(kind)),
                    match profile {
                        DenseQwen3 => matches!(kind, 8 | 30),
                        Qwen35Probe => matches!(kind, 12 | 14),
                        Qwen3VlProbe => matches!(kind, 12 | 13 | 14 | 23),
                        Qwen3VlVisionProbe => kind == 1,
                        Qwen3VlMultimodalProbe => matches!(kind, 1 | 12 | 13 | 14 | 23),
                    }
                );
            }
        }
    }

    #[test]
    fn vl_library_charges_only_its_own_programs_and_never_widens_other_profiles() {
        use NativeExecutionProfile::*;
        let programs = Qwen3VlProbe.programs();
        let probe = Qwen35Probe.programs();
        let dense = DenseQwen3.programs();
        assert_eq!(programs.len(), 14);
        assert_eq!(&programs[0..2], &probe[0..2]);
        assert_eq!(&programs[2..10], &dense[2..10]);
        assert_eq!(programs[10], probe[10]);
        assert_eq!(programs[11].len(), 904);
        assert_eq!(programs[12].len(), 864);
        for program in &programs[11..=12] {
            assert!(!dense.contains(program));
            assert!(!probe.contains(program));
        }
        assert_eq!(programs[13], probe[17]);
        assert_eq!(programs[13].len(), 540);
        assert!(!dense.contains(&programs[13]));
        assert!(!probe[12..17]
            .iter()
            .any(|program| programs.contains(program)));
        let refs: Vec<_> = programs.iter().map(Vec::as_slice).collect();
        assert_eq!(shader_library_bytes(&refs).unwrap(), 12_288);
        let config = NativeExecutionConfig {
            weight_capacity_bytes: 4097,
            tensor_capacity_bytes: 1,
            auxiliary_capacity_bytes: 1,
        };
        // Three shader pages, command page, four data and six guard pages.
        assert_eq!(
            config.allocation_bytes_for_profile(Qwen3VlProbe).unwrap(),
            14 * 4096
        );
        for kind in [GgmlType(13), GgmlType(23)] {
            for other in [DenseQwen3, Qwen35Probe] {
                assert!(other.packed_size(kind, 1, 256).is_err());
                assert!(other.linear_program(kind).is_err());
                assert!(other.embedding_layout(kind, 256).is_err());
            }
        }
    }

    #[test]
    fn vl_linear_records_exact_packed_extents_partial_wave_and_nonzero_views() {
        let profile = NativeExecutionProfile::Qwen3VlProbe;
        let device = recorder(profile);
        for (kind, program, stride) in [(12, 0, 144), (14, 1, 210), (13, 11, 176), (23, 12, 136)] {
            let kind = GgmlType(kind);
            assert_eq!(
                beholdd_core::ggml_block_geometry(kind.0),
                Some((256, stride))
            );
            assert_eq!(
                profile.packed_size(kind, 4096, 17408).unwrap(),
                4096 * 68 * stride
            );
            for (rows, cols) in [
                (0, 256),
                (4097, 256),
                (1, 0),
                (1, 255),
                (1, 257),
                (1, 17664),
                (usize::MAX, usize::MAX),
            ] {
                assert!(profile.packed_size(kind, rows, cols).is_err());
            }
            // Exercise the final active lane of a second wave and the FFN
            // down-projection width, independently of the small test arena.
            for (rows, cols) in [(65, 4096), (3, 12288)] {
                let weight = prepared(&device, kind.0, rows, cols);
                let input = device.allocate_f32(cols + 2).unwrap();
                let output = device.allocate_f32(rows + 2).unwrap();
                let mut list = CommandList::new();
                list.linear(
                    &output.view(1, rows).unwrap(),
                    &input.view(1, cols).unwrap(),
                    &weight,
                    LinearMode::Overwrite,
                )
                .unwrap();
                let recorded = device.record(&list).unwrap();
                let batch = recorded.payload::<NativeSingleBatch>().unwrap();
                let command = &batch.commands[0];
                assert_eq!(command.program, program);
                assert_eq!(command.scalars, [cols as u32, rows as u32]);
                assert_eq!(command.groups, rows.div_ceil(64) as u32);
                assert_eq!(
                    command.bindings[0].length as usize,
                    rows * (cols / 256) * stride
                );
                for (region, tensor) in [
                    (command.bindings[1], &input),
                    (command.bindings[2], &output),
                ] {
                    let (_, full) = device.tensor_region(&tensor.full_view(), "test").unwrap();
                    assert_eq!(region.offset, full.offset + 4);
                    assert_eq!(region.length, full.length - 8);
                }
            }
        }
    }

    #[test]
    fn vl_rejects_bad_lengths_and_unsupported_operations_before_side_effects() {
        let device = recorder(NativeExecutionProfile::Qwen3VlProbe);
        for (kind, bytes) in [
            (13, 175),
            (13, 177),
            (23, 135),
            (23, 137),
            (8, 272),
            (30, 512),
        ] {
            let before = device.stats().unwrap();
            assert!(device
                .upload_weight(&Weight {
                    bytes: &vec![0; bytes],
                    kind: GgmlType(kind),
                    rows: 1,
                    cols: 256
                })
                .is_err());
            assert_eq!(device.stats().unwrap(), before);
        }
        let output = device.allocate_f32(4096).unwrap();
        for kind in [12, 13, 14, 23] {
            let weight = prepared(&device, kind, 3, 4096);
            let mut list = CommandList::new();
            list.embedding_row(&output.full_view(), &weight, 2).unwrap();
            let before = device.stats().unwrap();
            if kind == 12 {
                let recorded = device.record(&list).unwrap();
                let batch = recorded.payload::<NativeSingleBatch>().unwrap();
                assert_eq!(batch.commands.len(), 1);
                let command = &batch.commands[0];
                assert_eq!(command.program, 10);
                assert_eq!(command.groups, 64);
                let base = weight
                    .payload::<NativeWeight>()
                    .unwrap()
                    .allocation
                    .span
                    .offset;
                assert_eq!(command.bindings[0].offset, u64::from(base) + 2 * 16 * 144);
                assert_eq!(
                    command.bindings.map(|region| region.length),
                    [16 * 144, 4, 4096 * 4]
                );
            } else {
                assert!(device.record(&list).is_err());
                assert_eq!(device.stats().unwrap(), before);
            }
        }
        assert!(device
            .profile()
            .embedding_layout(GgmlType(12), 4352)
            .is_err());
        let mut list = CommandList::new();
        list.sigmoid_gate(
            &output.view(0, 1).unwrap(),
            &output.view(1, 1).unwrap(),
            &output.view(2, 1).unwrap(),
        )
        .unwrap();
        let before = device.stats().unwrap();
        assert!(device.record(&list).is_err());
        assert!(device
            .execute_once(ExecutionRequest::Commands(&list), &mut || unreachable!())
            .is_err());
        assert_eq!(device.stats().unwrap(), before);

        // The rejected gate must leave the VL finite-status shader usable.
        let spec = device.finite_check_spec().unwrap();
        let check = device.prepare_finite_check().unwrap();
        let live = before.tensor_live_bytes + spec.resident_tensor_bytes;
        assert_eq!(
            device.stats().unwrap(),
            NativeExecutionStats {
                tensor_live_bytes: live,
                tensor_peak_bytes: before.tensor_peak_bytes.max(live),
                host_write_bytes: before.host_write_bytes + spec.initialization_write_bytes,
                ..before
            }
        );
        drop(check);
        assert_eq!(
            device.stats().unwrap().tensor_live_bytes,
            before.tensor_live_bytes
        );
    }

    #[test]
    fn k_quant_matrix_and_row_geometries_are_independently_bounded() {
        use NativeExecutionProfile::*;
        for (kind, block_bytes, matvec, row) in [(12, 144, 0, 10), (14, 210, 1, 11)] {
            let kind = GgmlType(kind);
            assert_eq!(
                Qwen35Probe.packed_size(kind, 4096, 17408).unwrap(),
                4096 * 68 * block_bytes
            );
            assert_eq!(Qwen35Probe.linear_program(kind).unwrap(), matvec);
            assert_eq!(
                Qwen35Probe.embedding_layout(kind, 5120).unwrap(),
                (row, 20 * block_bytes, 80)
            );
            for (rows, cols) in [
                (0, 256),
                (4097, 256),
                (1, 0),
                (1, 255),
                (1, 257),
                (1, 17664),
            ] {
                assert!(Qwen35Probe.packed_size(kind, rows, cols).is_err());
            }
            for cols in [0, 255, 257, 5376, 17408] {
                assert!(Qwen35Probe.embedding_layout(kind, cols).is_err());
            }
            assert!(DenseQwen3.packed_size(kind, 1, 256).is_err());
            assert!(DenseQwen3.embedding_layout(kind, 256).is_err());
        }
        for kind in [GgmlType(8), GgmlType(30)] {
            assert!(Qwen35Probe.packed_size(kind, 1, 256).is_err());
            assert!(Qwen35Probe.linear_program(kind).is_err());
            assert!(DenseQwen3.packed_size(kind, 1, 5120).is_err());
        }
        assert_eq!(
            DenseQwen3.embedding_layout(GgmlType(8), 4096).unwrap(),
            (10, 128 * 34, 64)
        );
    }

    #[test]
    fn upload_prepare_and_foreign_resources_obey_the_selected_profile_before_side_effects() {
        use NativeExecutionProfile::*;
        let probe = recorder(Qwen35Probe);
        let dense = recorder(DenseQwen3);
        for (device, kind, bytes) in [(&probe, 8, 272), (&dense, 12, 144)] {
            let before = device.stats().unwrap();
            assert!(device
                .upload_weight(&Weight {
                    bytes: &vec![0; bytes],
                    kind: GgmlType(kind),
                    rows: 1,
                    cols: 256
                })
                .is_err());
            assert_eq!(device.stats().unwrap(), before);
        }
        let before = probe.stats().unwrap();
        assert!(probe
            .upload_weight(&Weight {
                bytes: &[0; 143],
                kind: GgmlType(12),
                rows: 1,
                cols: 256
            })
            .is_err());
        assert_eq!(probe.stats().unwrap(), before);
        let encoded = probe
            .upload_weight(&Weight {
                bytes: &[0; 144],
                kind: GgmlType(12),
                rows: 1,
                cols: 256,
            })
            .unwrap();
        let after_upload = probe.stats().unwrap();
        let weight = probe.prepare_weight(&encoded).unwrap();
        assert_eq!(probe.stats().unwrap(), after_upload);
        assert!(dense.prepare_weight(&encoded).is_err());
        assert!(recorder(Qwen35Probe).prepare_weight(&encoded).is_err());
        // A forged wrapper cannot relabel packed bytes into the other program.
        let packed = encoded.payload::<NativeWeight>().unwrap();
        let forged = EncodedWeight::new(
            encoded.owner(),
            GgmlType(14),
            1,
            256,
            144,
            Arc::new(packed.clone()),
        );
        assert!(probe.prepare_weight(&forged).is_err());
        assert_eq!(probe.stats().unwrap(), after_upload);
        let input = dense.allocate_f32(256).unwrap();
        let output = dense.allocate_f32(1).unwrap();
        let mut commands = CommandList::new();
        assert!(commands
            .linear(
                &output.full_view(),
                &input.full_view(),
                &weight,
                LinearMode::Overwrite
            )
            .is_err());
    }

    #[test]
    fn wide_k_quant_linear_uses_profile_program_and_bounded_scaled_add() {
        let device = recorder(NativeExecutionProfile::Qwen35Probe);
        for (kind, program) in [(12, 0), (14, 1)] {
            let weight = prepared(&device, kind, 3, 17408);
            let input = device.allocate_f32(17408).unwrap();
            let output = device.allocate_f32(3).unwrap();
            let mut list = CommandList::new();
            list.linear(
                &output.full_view(),
                &input.full_view(),
                &weight,
                LinearMode::ScaledAdd { scale: 0.5 },
            )
            .unwrap();
            let recorded = device.record(&list).unwrap();
            let native = recorded.payload::<NativePairBatch>().unwrap();
            assert_eq!(native.commands.len(), 2);
            assert_eq!(native.commands[0].program, program);
            assert_eq!(native.commands[0].scalars, [17408, 3]);
            assert_eq!(native.commands[0].groups, 1);
            assert_eq!(
                native.commands[0].bindings[0].length as usize,
                weight.byte_len()
            );
            assert_eq!(native.commands[0].bindings[1].length, 17408 * 4);
            assert_eq!(native.commands[0].bindings[2].length, 3 * 4);
            assert_eq!(native.commands[1].program, 3);
            assert_eq!(native.commands[1].scalars, [3, 1]);
            assert_eq!(
                native.commands[1].bindings[1],
                native.commands[0].bindings[2]
            );
        }
    }

    #[test]
    fn k_quant_embedding_decodes_only_the_selected_exact_row_with_eighty_groups() {
        let device = recorder(NativeExecutionProfile::Qwen35Probe);
        for (kind, program, stride) in [(12, 10, 2880), (14, 11, 4200)] {
            let weight = prepared(&device, kind, 3, 5120);
            let output = device.allocate_f32(5120).unwrap();
            let allocation = &weight.payload::<NativeWeight>().unwrap().allocation;
            let mut list = CommandList::new();
            list.embedding_row(&output.full_view(), &weight, 2).unwrap();
            let recorded = device.record(&list).unwrap();
            let native = recorded.payload::<NativeSingleBatch>().unwrap();
            assert_eq!(native.commands.len(), 1);
            let command = &native.commands[0];
            assert_eq!(command.program, program);
            assert_eq!(command.scalars, [5120, 1]);
            assert_eq!(command.groups, 80);
            assert_eq!(
                command.bindings[0],
                BufferRegion {
                    slot: WEIGHTS,
                    offset: u64::from(allocation.span.offset) + 2 * stride,
                    length: stride as u32
                }
            );
            assert_eq!(command.bindings[1].length, 4);
            assert_eq!(command.bindings[2].length, 5120 * 4);
        }
        let weight = prepared(&device, 12, 1, 5376);
        let output = device.allocate_f32(5376).unwrap();
        let mut list = CommandList::new();
        list.embedding_row(&output.full_view(), &weight, 0).unwrap();
        let before = device.stats().unwrap();
        assert!(device.record(&list).is_err());
        assert_eq!(device.stats().unwrap(), before);
    }

    #[test]
    fn wide_weighted_rms_reduces_once_and_only_slices_the_pointwise_multiply() {
        let device = recorder(NativeExecutionProfile::Qwen35Probe);
        for len in [4096, 4097, 5120] {
            let input = device.allocate_f32(len).unwrap();
            let output = device.allocate_f32(len).unwrap();
            let weight = device.allocate_f32(len).unwrap();
            for weighted in [false, true] {
                let input_view = input.full_view();
                let output_view = output.full_view();
                let weight_view = weight.full_view();
                let mut list = CommandList::new();
                list.rmsnorm(
                    &output_view,
                    &input_view,
                    weighted.then_some(&weight_view),
                    1e-6,
                )
                .unwrap();
                let recorded = device.record(&list).unwrap();
                let Dispatches::Ordered(commands) =
                    BatchView::recorded(&recorded).unwrap().dispatches
                else {
                    panic!("expected ordered RMSNorm");
                };
                assert_eq!(recorded.payload::<NativeSingleBatch>().is_some(), !weighted);
                assert_eq!(
                    recorded.payload::<NativePairBatch>().is_some(),
                    weighted && len <= 4096
                );
                assert_eq!(
                    recorded.payload::<NativeTripleBatch>().is_some(),
                    weighted && len > 4096
                );
                assert_eq!(
                    commands.len(),
                    1 + if weighted { len.div_ceil(4096) } else { 0 }
                );
                let norm = &commands[0];
                assert_eq!(norm.program, 4);
                assert_eq!(norm.scalars, [len as u32, 1]);
                assert_eq!(norm.groups, len.div_ceil(64) as u32);
                assert_eq!(norm.bindings[1].length, len as u32 * 4);
                assert_eq!(norm.bindings[2].length, len as u32 * 4);
                for (slice, command) in commands[1..].iter().enumerate() {
                    let first = slice * 4096;
                    let count = (len - first).min(4096);
                    assert_eq!(command.program, 5);
                    assert_eq!(command.scalars, [count as u32, 1]);
                    assert_eq!(command.groups, count.div_ceil(64) as u32);
                    assert!(command
                        .bindings
                        .iter()
                        .all(|r| r.length == count as u32 * 4));
                    assert_eq!(
                        command.bindings[1].offset,
                        norm.bindings[2].offset + (first * 4) as u64
                    );
                    let (_, weight_region) = device.tensor_region(&weight_view, "test").unwrap();
                    let (_, output_region) = device.tensor_region(&output_view, "test").unwrap();
                    assert_eq!(
                        command.bindings[0].offset,
                        weight_region.offset + (first * 4) as u64
                    );
                    assert_eq!(
                        command.bindings[2].offset,
                        output_region.offset + (first * 4) as u64
                    );
                }
            }
        }
    }

    #[test]
    fn wide_probe_bounds_do_not_widen_swiglu_or_default_rms_and_refusal_is_transactional() {
        for (profile, len) in [
            (NativeExecutionProfile::DenseQwen3, 4097),
            (NativeExecutionProfile::Qwen35Probe, 5121),
            (NativeExecutionProfile::Qwen3VlProbe, 4097),
        ] {
            let device = recorder(profile);
            let input = device.allocate_f32(len).unwrap();
            let output = device.allocate_f32(len).unwrap();
            let mut list = CommandList::new();
            list.rmsnorm(&output.full_view(), &input.full_view(), None, 1e-6)
                .unwrap();
            let before = device.stats().unwrap();
            assert!(device.record(&list).is_err());
            assert_eq!(device.stats().unwrap(), before);
        }
        let device = recorder(NativeExecutionProfile::Qwen35Probe);
        let input = device.allocate_f32(5120).unwrap();
        let output = device.allocate_f32(5120).unwrap();
        let mut list = CommandList::new();
        list.rmsnorm(
            &output.full_view(),
            &input.full_view(),
            Some(&input.full_view()),
            1e-6,
        )
        .unwrap();
        list.swiglu(&output.full_view(), &input.full_view(), 0.0)
            .unwrap();
        let before = device.stats().unwrap();
        assert!(device.record(&list).is_err());
        assert_eq!(
            device.stats().unwrap(),
            before,
            "late invalid command must not allocate RMS workspace/parameters"
        );
    }
}
