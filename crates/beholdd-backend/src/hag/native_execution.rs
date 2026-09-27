//! Experimental resident HAG execution: bounded BF16/Q8_0 linear and SwiGLU.
//!
//! One native queue holds four immutable programs, a packed-weight arena, a tensor
//! arena and a 4 KiB auxiliary arena for private scratch and immutable parameters.
//! A logical batch executes in list order with one synchronous physical submission
//! per overwrite linear/SwiGLU and two per scaled-add linear (matvec then add).
//! Empty SwiGLU is a semantic no-op with no physical submission. Intermediate tensors stay
//! resident: submit performs no adapter host data transfers. This is not an optimized
//! serving backend, asynchronous executor, or complete model-operator implementation.
//!
//! Clones serialize all queue access. Resources, batches and completed submissions
//! retain the queue and its budget. Arena reuse does not release the preallocated
//! hardware budget; only final successful queue cleanup does. Failed/uncertain work
//! permanently disables reuse; HAG retains uncertain hardware allocations on cleanup.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use beholdd_format::GgmlType;
use exec_hag::budget::MemoryBudget;
use exec_hag::linux::compute::{BufferRegion, ComputeQueue, KernelAbi, GFX1151_SERIAL_ABI};

use super::kernels::{self, KernelKind};
use crate::execution::{
    sealed, Command, CommandList, EncodedWeight, ExecutionDevice, ExecutionError, ExecutionOwner,
    F32Tensor, F32TensorView, LinearMode, PreparedWeight, RecordedBatch, Submission,
};
use crate::{DeviceError, Weight};

const BACKEND: &str = "hag-native-experimental";
const MAX_ARENA_BYTES: u32 = 1024 * 1024;
const WEIGHTS: usize = 0;
const TENSORS: usize = 1;
const AUXILIARY: usize = 2;
const AUXILIARY_BYTES: u32 = 4096;

/// Fixed logical capacities; the queue separately charges page rounding and guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeExecutionConfig {
    /// Packed-weight bytes, 1..=1 MiB. Individual reservations are four-byte aligned.
    pub weight_capacity_bytes: u32,
    /// Tensor bytes, 1..=1 MiB. Each f32 element consumes four bytes.
    pub tensor_capacity_bytes: u32,
}

impl Default for NativeExecutionConfig {
    fn default() -> Self {
        Self {
            weight_capacity_bytes: 64 * 1024,
            tensor_capacity_bytes: 64 * 1024,
        }
    }
}

impl NativeExecutionConfig {
    fn validate(self) -> Result<(), ExecutionError> {
        if [self.weight_capacity_bytes, self.tensor_capacity_bytes]
            .into_iter()
            .any(|bytes| !(1..=MAX_ARENA_BYTES).contains(&bytes))
        {
            return Err(ExecutionError::Shape(
                "native HAG arena capacities must each be 1 byte..=1 MiB".into(),
            ));
        }
        Ok(())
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
    /// Physical dispatch calls attempted, including failures.
    pub dispatch_attempts: u64,
    /// Successfully fenced and validated physical dispatches.
    pub dispatch_count: u64,
    /// Fully completed logical batches, including empty batches.
    pub logical_submissions: u64,
    /// Further allocation, recording, transfers and submission are refused.
    pub poisoned: bool,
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
            .finish_non_exhaustive()
    }
}

struct Inner {
    owner: ExecutionOwner,
    config: NativeExecutionConfig,
    state: Mutex<State>,
}

struct State {
    transport: Box<dyn Transport>,
    arenas: [Arena; 3],
    counters: NativeExecutionStats,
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

    fn observe<T>(&mut self, result: Result<T, ExecutionError>) -> Result<T, ExecutionError> {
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
    ) -> Result<u64, ExecutionError>;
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
    ) -> Result<u64, ExecutionError> {
        // SAFETY: only the four immutable embedded programs are reachable. Recording
        // validates their exact packed byte lengths, bounded shapes, f32 alignment
        // and disjoint descriptor extents. Each dispatch has one 64-thread group.
        unsafe { self.0.dispatch_regions(program, bindings, scalars, 1) }.map_err(backend)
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
    _allocations: [Arc<Allocation>; 3],
}

struct NativeBatch {
    inner: Arc<Inner>,
    semantic_count: usize,
    commands: Vec<NativeDispatch>,
    // No-op commands still retain their source resources as part of the recording.
    _retained: Vec<Arc<Allocation>>,
}

enum PlannedCommand {
    Linear {
        command: NativeDispatch,
        scale: Option<f32>,
    },
    SwiGlu {
        gate: BufferRegion,
        up: BufferRegion,
        allocations: [Arc<Allocation>; 2],
        limit: f32,
    },
}

struct CompletedSubmission {
    inner: Arc<Inner>,
    _batch: RecordedBatch,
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

fn packed_size(kind: GgmlType, rows: usize, cols: usize) -> Result<usize, ExecutionError> {
    let kernel = packed_kind(kind).ok_or_else(|| DeviceError::UnsupportedFormat {
        device: BACKEND,
        kind: kind.name(),
        rows,
        cols,
    })?;
    kernel
        .packed_bytes(rows, cols)
        .map_err(|message| ExecutionError::Shape(message.into()))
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

fn overlaps(first: BufferRegion, second: BufferRegion) -> bool {
    first.slot == second.slot
        && first.offset < second.offset + u64::from(second.length)
        && second.offset < first.offset + u64::from(first.length)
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
        config.validate()?;
        if std::env::var("HAG_TRACE_SUBMISSION").as_deref() == Ok("1") {
            return Err(backend("disable HAG_TRACE_SUBMISSION=1 before opening resident execution; payload tracing reads intermediate tensors"));
        }
        if GFX1151_SERIAL_ABI
            != (KernelAbi {
                program_resources: [kernels::RSRC1, kernels::RSRC2, kernels::RSRC3],
                raw_descriptor: kernels::RAW_SRD_WORD3,
                threads: kernels::THREADS,
            })
        {
            return Err(backend("native kernel/queue ABI mismatch"));
        }
        let bf16 = KernelKind::Bf16.shader_bytes();
        let q8 = KernelKind::Q8_0.shader_bytes();
        let swiglu = kernels::swiglu_bytes();
        let scaled_add = kernels::scaled_add_bytes();
        // SAFETY: all immutable trusted programs obey the matched GFX1151 ABI;
        // upload is once per queue and every later dispatch is validated below.
        let queue = unsafe {
            ComputeQueue::open_programs(
                path,
                budget,
                &[&bf16, &q8, &swiglu, &scaled_add],
                [
                    config.weight_capacity_bytes,
                    config.tensor_capacity_bytes,
                    AUXILIARY_BYTES,
                ],
            )
        }
        .map_err(backend)?;
        if queue.payload_tracing_enabled() {
            return Err(backend(
                "native queue captured payload tracing; disable HAG_TRACE_SUBMISSION and reopen",
            ));
        }
        Self::from_transport(config, Box::new(NativeTransport(queue)))
    }

    fn from_transport(
        config: NativeExecutionConfig,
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
                state: Mutex::new(State {
                    transport,
                    arenas: [
                        Arena::new(config.weight_capacity_bytes),
                        Arena::new(config.tensor_capacity_bytes),
                        Arena::new(AUXILIARY_BYTES),
                    ],
                    counters,
                    poisoned: false,
                }),
            }),
        })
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

    /// Snapshot counters without touching GPU memory; available even after poisoning.
    pub fn stats(&self) -> Result<NativeExecutionStats, ExecutionError> {
        let state = match self.inner.state.lock() {
            Ok(state) => state,
            Err(poisoned) => {
                let mut state = poisoned.into_inner();
                state.poisoned = true;
                state
            }
        };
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
            if !bytes.is_empty() {
                let result = state.transport.write(slot, u64::from(span.offset), bytes);
                state.observe(result)?;
                state.counters.host_write_bytes = state
                    .counters
                    .host_write_bytes
                    .saturating_add(bytes.len() as u64);
                if slot == WEIGHTS {
                    state.counters.uploaded_weight_bytes = state
                        .counters
                        .uploaded_weight_bytes
                        .saturating_add(bytes.len() as u64);
                }
            }
            span
        };
        Ok(Arc::new(Allocation {
            inner: Arc::clone(&self.inner),
            slot,
            span,
            logical_bytes: bytes.len(),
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
            || packed_size(kind, rows, cols)? != byte_len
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

    // Validation does not allocate arena ranges or touch transport memory. The
    // complete command list is planned before lowering its first command.
    fn plan(&self, command: &Command) -> Result<PlannedCommand, ExecutionError> {
        if let Command::SwiGlu { gate, up, limit } = command {
            if !limit.is_finite() || *limit < 0.0 {
                return Err(ExecutionError::Shape(
                    "native SwiGLU limit must be finite and non-negative".into(),
                ));
            }
            let (gate_tensor, gate_region) = self.tensor_region(gate, "SwiGLU gate tensor")?;
            let (up_tensor, up_region) = self.tensor_region(up, "SwiGLU up tensor")?;
            if gate.len() != up.len() || gate.len() > kernels::MAX_ROWS {
                return Err(ExecutionError::Shape(
                    "native SwiGLU requires equal view lengths of 0..=64 elements".into(),
                ));
            }
            if overlaps(gate_region, up_region) {
                return Err(backend(
                    "native HAG refuses overlapping SwiGLU gate/up views at record time",
                ));
            }
            return Ok(PlannedCommand::SwiGlu {
                gate: gate_region,
                up: up_region,
                allocations: [
                    Arc::clone(&gate_tensor.allocation),
                    Arc::clone(&up_tensor.allocation),
                ],
                limit: *limit,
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
        let scale = match *mode {
            LinearMode::Overwrite => None,
            LinearMode::ScaledAdd { scale } if scale.is_finite() => Some(scale),
            LinearMode::ScaledAdd { .. } => {
                return Err(ExecutionError::Shape(
                    "native scaled-add multiplier must be finite".into(),
                ))
            }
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
        if input.len() != packed.cols || output.len() != packed.rows {
            return Err(ExecutionError::Shape(
                "native linear input/output lengths do not match packed weight".into(),
            ));
        }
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
        Ok(PlannedCommand::Linear {
            command: NativeDispatch {
                program: if weight.kind().0 == 30 { 0 } else { 1 },
                bindings: [weight_region, input_region, output_region],
                scalars: [packed.cols as u32, packed.rows as u32],
                _allocations: [
                    Arc::clone(&packed.allocation),
                    Arc::clone(&input_tensor.allocation),
                    Arc::clone(&output_tensor.allocation),
                ],
            },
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

    // No queue guard is held here: a failed allocation may drop newly created
    // Allocation owners, whose Drop must reacquire the mutex to reclaim spans.
    fn lower(
        &self,
        plan: PlannedCommand,
        commands: &mut Vec<NativeDispatch>,
        retained: &mut Vec<Arc<Allocation>>,
    ) -> Result<(), ExecutionError> {
        match plan {
            PlannedCommand::Linear { mut command, scale } => {
                if let Some(scale) = scale {
                    let parameter = self.allocate(AUXILIARY, &scale.to_le_bytes())?;
                    let scratch = self.allocate(
                        AUXILIARY,
                        &zero_bytes(
                            command.bindings[2].length as usize,
                            "native scaled-add scratch",
                        )?,
                    )?;
                    let output_region = command.bindings[2];
                    let output = Arc::clone(&command._allocations[2]);
                    command.bindings[2] = Self::auxiliary_region(&scratch);
                    command._allocations[2] = Arc::clone(&scratch);
                    let len = command.scalars[1];
                    commands.push(command);
                    commands.push(NativeDispatch {
                        program: 3,
                        bindings: [
                            Self::auxiliary_region(&parameter),
                            Self::auxiliary_region(&scratch),
                            output_region,
                        ],
                        scalars: [len, 1],
                        _allocations: [parameter, scratch, output],
                    });
                } else {
                    commands.push(command);
                }
            }
            PlannedCommand::SwiGlu {
                gate,
                up,
                allocations: [gate_owner, up_owner],
                limit,
            } => {
                if gate.length == 0 {
                    retained.extend([gate_owner, up_owner]);
                } else {
                    let parameter = self.allocate(AUXILIARY, &limit.to_le_bytes())?;
                    commands.push(NativeDispatch {
                        program: 2,
                        bindings: [Self::auxiliary_region(&parameter), up, gate],
                        scalars: [gate.length / 4, 1],
                        _allocations: [parameter, up_owner, gate_owner],
                    });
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
        packed_kind(kind).is_some()
    }

    fn upload_weight(&self, weight: &Weight<'_>) -> Result<EncodedWeight, ExecutionError> {
        let expected = packed_size(weight.kind, weight.rows, weight.cols)?;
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
        let packed = self.validate_weight(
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
        Ok(PreparedWeight::new(
            self.inner.owner,
            weight.kind(),
            weight.rows(),
            weight.cols(),
            weight.byte_len(),
            Arc::new(packed.clone()),
        ))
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
        let bytes = zero_bytes(byte_len, "native f32 initialization")?;
        let allocation = self.allocate(TENSORS, &bytes)?;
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
        let mut bytes = zero_bytes(region.length as usize, "native host write staging")?;
        for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *chunk = value.to_le_bytes();
        }
        let mut state = self.state()?;
        if !bytes.is_empty() {
            let result = state.transport.write(region.slot, region.offset, &bytes);
            state.observe(result)?;
            state.counters.host_write_bytes = state
                .counters
                .host_write_bytes
                .saturating_add(bytes.len() as u64);
        }
        Ok(())
    }

    fn read_f32(&self, source: &F32TensorView, values: &mut [f32]) -> Result<(), ExecutionError> {
        let (_, region) = self.tensor_region(source, "host-read tensor view")?;
        if values.len() != source.len() {
            return Err(ExecutionError::Shape(
                "native host read length does not match tensor view".into(),
            ));
        }
        let mut bytes = zero_bytes(region.length as usize, "native host read staging")?;
        let mut state = self.state()?;
        if !bytes.is_empty() {
            let result = state.transport.read(region.slot, region.offset, &mut bytes);
            state.observe(result)?;
            state.counters.host_read_bytes = state
                .counters
                .host_read_bytes
                .saturating_add(bytes.len() as u64);
        }
        for (value, chunk) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    fn record(&self, commands: &CommandList) -> Result<RecordedBatch, ExecutionError> {
        if let Some(owner) = commands.owner() {
            self.inner.owner.require(owner, "command list")?;
        }
        let plans = {
            let _state = self.state()?;
            commands
                .commands()
                .iter()
                .map(|command| self.plan(command))
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut native = Vec::new();
        let mut retained = Vec::new();
        for plan in plans {
            self.lower(plan, &mut native, &mut retained)?;
        }
        Ok(RecordedBatch::new(
            self.inner.owner,
            commands.len(),
            Arc::new(NativeBatch {
                inner: Arc::clone(&self.inner),
                semantic_count: commands.len(),
                commands: native,
                _retained: retained,
            }),
        ))
    }

    fn submit(&self, batch: &RecordedBatch) -> Result<Submission, ExecutionError> {
        self.inner.owner.require(batch.owner(), "recorded batch")?;
        let native = batch
            .payload::<NativeBatch>()
            .ok_or_else(|| incompatible("recorded batch"))?;
        if !Arc::ptr_eq(&self.inner, &native.inner) || native.semantic_count != batch.len() {
            return Err(incompatible("recorded batch"));
        }
        {
            let mut state = self.state()?;
            for command in &native.commands {
                state.counters.dispatch_attempts =
                    state.counters.dispatch_attempts.saturating_add(1);
                let result =
                    state
                        .transport
                        .dispatch(command.program, command.bindings, command.scalars);
                state.observe(result)?;
                state.counters.dispatch_count = state.counters.dispatch_count.saturating_add(1);
            }
            state.counters.logical_submissions =
                state.counters.logical_submissions.saturating_add(1);
        }
        Ok(Submission::new(
            self.inner.owner,
            Arc::new(CompletedSubmission {
                inner: Arc::clone(&self.inner),
                _batch: batch.clone(),
            }),
        ))
    }

    fn wait(&self, submission: &Submission) -> Result<(), ExecutionError> {
        self.inner.owner.require(submission.owner(), "submission")?;
        let completed = submission
            .payload::<CompletedSubmission>()
            .ok_or_else(|| incompatible("submission"))?;
        if !Arc::ptr_eq(&self.inner, &completed.inner) {
            return Err(incompatible("submission"));
        }
        // submit already waited every native fence. Repeated waits replay this known
        // successful completion even if a later, separate submission poisons the queue.
        Ok(())
    }
}

#[cfg(test)]
mod tests;
