//! Development-only Qwen3-VL-8B decoding with streamed packed weights.
//!
//! All 254 language matrices use one caller-selected execution device. The
//! hybrid schedules keep attention, KV, normalization and residuals on the
//! host with optional device SwiGLU. The resident schedule keeps the entire
//! transformer and KV on the device and can consume one encoded still.
//! An optional weight cache holds complete packed tiles across requests.
//! Sampling stays on the host in all cases.
//! A device error is terminal for the current request.
mod projection;
mod resident;
pub use resident::{PreparedResident, ResidentPlan, ResidentStats, WeightCachePlan};

use anyhow::{ensure, Context, Result};
use beholdd_backend::execution::{ExecutionDevice, FiniteCheck};
use beholdd_format::{CheckpointId, GgmlType, Gguf};
use beholdd_memory::WeightSource;

use crate::{
    qwen35::{
        recorded_weights::{ChunkStreamStats, PackedRowPlan, PrefillChunkSize, StreamStats},
        weights::ReadLimits,
    },
    qwen3vl_head::{HeadPlan, HeadSchedule, PreparedHead},
    QwenModel,
};
use projection::Projection;

/// Simultaneous logical resources. Page rounding, native recording metadata,
/// allocator overhead and source caches are separate from these quantities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextMemory {
    /// Peak packed arena, including pinned weights and one streamed tile.
    pub packed_bytes: u64,
    /// Peak device tensors, including any resident KV, norms and checker.
    pub tensor_bytes: u64,
    /// One live returned weight slice.
    pub source_tile_bytes: u64,
    /// Private row, checker or attention scratch, and any pinned weight metadata.
    pub host_row_bytes: u64,
}

/// One row through all 36 blocks, excluding the separately counted head.
/// The selected embedding row is included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyCost {
    /// Weight bytes read and uploaded per evaluated position.
    pub packed_bytes: u64,
    /// Packed weight applications per position, excluding activation commands.
    pub tiles: u64,
    /// Temporary activation allocations in bytes, each initialized once.
    pub allocated_bytes: u64,
    /// F32 outputs read back, excluding finite status traffic.
    pub readback_bytes: u64,
}

// One native checker stores 69 words. CPU checking uses a bounded private
// snapshot instead. Preflight checks both limits against the chosen device.
const CHECKER_BYTES: u64 = 69 * 4;
const CHECKER_HOST_BYTES: u64 = 65_536 * 4;

/// Successful operations in the optional device feed-forward schedule.
/// Counts are cumulative across requests, including successful prefixes
/// before cancellation. Packed matrix applications stay in StreamStats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedForwardStats {
    /// Gate, up and activated gate validations.
    pub finite_checks: u64,
    /// Independently fenced slices of at most 4,096 values.
    pub swiglu_dispatches: u64,
    /// Token rows published after the down projection, summed over layers.
    pub completed_rows: u64,
}

/// Additional per-position work outside the packed matrix counters.
/// Apply the selected backend's finite-check costs separately.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedForwardCost {
    /// Extra host writes to re-poison reused inputs as down destinations.
    pub reuse_write_bytes: u64,
    /// Successful checks and activation applications across all layers.
    pub operations: FeedForwardStats,
}

#[derive(Debug)]
struct LayerPlan {
    q: Projection,
    k: Projection,
    v: Projection,
    output: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl LayerPlan {
    fn matrices(&self) -> [&Projection; 7] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.output,
            &self.gate,
            &self.up,
            &self.down,
        ]
    }
}

/// Header-only plan for streamed embeddings, seven projections per block,
/// and the final untied Q6_K output head. No queue is opened by binding.
#[derive(Debug)]
pub struct TextPlan {
    checkpoint: CheckpointId,
    embedding: PackedRowPlan,
    layers: Vec<LayerPlan>,
    head: HeadPlan,
    cost: BodyCost,
    memory: TextMemory,
    prefill: PrefillChunkSize,
    device_ffn: bool,
}

impl TextPlan {
    /// Bind the exact profile and all its matrix shapes before any device work.
    pub fn bind(model: &QwenModel, language: &Gguf) -> Result<Self> {
        let head = HeadPlan::bind(model, language)?;
        ensure!(
            language.len() == 399 && model.weight_memory()?.checkpoint_bytes() == 5_142_740_992,
            "unexpected Qwen3-VL-8B tensor inventory"
        );
        let plan = Self::from_parts(language, head, model.config().n_layers())?;
        // Pin the measured UD-Q4_K_XL operator inventory. In particular, do not
        // accept another quantization based only on the model dimensions.
        let mut counts = [[0usize; 4]; 7];
        for layer in &plan.layers {
            for (role, matrix) in layer.matrices().iter().enumerate() {
                let kind = match matrix.kind().0 {
                    12 => 0,
                    13 => 1,
                    14 => 2,
                    23 => 3,
                    _ => anyhow::bail!("unexpected language matrix encoding"),
                };
                counts[role][kind] += 1;
            }
        }
        let mixed = [26, 5, 0, 5];
        ensure!(
            counts
                == [
                    mixed,
                    mixed,
                    [0, 0, 36, 0],
                    [36, 0, 0, 0],
                    mixed,
                    mixed,
                    [12, 5, 19, 0]
                ]
                && plan.embedding.cols() == 4096
                && plan.embedding.rows() == 151_936
                && plan.cost.packed_bytes == 4_280_944_896
                && plan.cost.tiles == 3349,
            "unexpected Qwen3-VL-8B matrix placement or tile geometry"
        );
        Ok(plan)
    }

    // The already-bound QwenModel validates the dimension of every role.
    // Reduced fixtures use this private helper without relaxing public binding.
    fn from_parts(language: &Gguf, head: HeadPlan, count: usize) -> Result<Self> {
        let embed = language
            .get("token_embd.weight")
            .context("missing token embedding")?;
        ensure!(embed.kind() == GgmlType(12), "expected Q4_K embedding");
        let embedding = PackedRowPlan::new(
            embed,
            ReadLimits {
                encoded_bytes: 4 << 20,
                decoded_bytes: 8 << 20,
                tile_rows: 1,
            },
        )?;
        let mut layers = Vec::with_capacity(count);
        for i in 0..count {
            let tensor = |name: &str| {
                language
                    .get(&format!("blk.{i}.{name}.weight"))
                    .with_context(|| format!("missing block {i} {name}"))
            };
            for norm in ["attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"] {
                ensure!(
                    tensor(norm)?.kind() == GgmlType(0),
                    "non-F32 block {i} {norm}"
                );
            }
            let matrix = |name: &str| {
                Projection::bind(tensor(name)?).with_context(|| format!("binding block {i} {name}"))
            };
            layers.push(LayerPlan {
                q: matrix("attn_q")?,
                k: matrix("attn_k")?,
                v: matrix("attn_v")?,
                output: matrix("attn_output")?,
                gate: matrix("ffn_gate")?,
                up: matrix("ffn_up")?,
                down: matrix("ffn_down")?,
            });
        }
        ensure!(
            language
                .get("output_norm.weight")
                .is_some_and(|w| w.kind() == GgmlType(0)),
            "expected F32 output norm"
        );
        let head_memory = head.memory(HeadSchedule::Streamed);
        let mut cost = BodyCost {
            packed_bytes: embedding.row_bytes() as u64,
            tiles: 1,
            allocated_bytes: 4 * embedding.cols() as u64,
            readback_bytes: 4 * embedding.cols() as u64,
        };
        let mut live = cost.allocated_bytes;
        let mut peak = head_memory.packed_bytes.max(cost.packed_bytes);
        let mut host_row = head_memory.score_bytes.max(cost.readback_bytes);
        for w in layers.iter().flat_map(LayerPlan::matrices) {
            // Shapes are bounded by Projection::bind and at most 36 layers.
            let tile = w.peak_read_bytes() as u64;
            let row_bytes = tile / w.tile_rows().min(w.rows()) as u64;
            let views = 4 * (w.cols() + w.rows()) as u64;
            cost.packed_bytes += row_bytes * w.rows() as u64;
            cost.tiles += w.rows().div_ceil(w.tile_rows()) as u64;
            cost.allocated_bytes += views;
            cost.readback_bytes += 4 * w.rows() as u64;
            live = live.max(views);
            peak = peak.max(tile);
            host_row = host_row.max(4 * w.rows() as u64);
        }
        Ok(Self {
            checkpoint: language.checkpoint_id(),
            embedding,
            layers,
            head,
            cost,
            prefill: PrefillChunkSize::new(1)?,
            device_ffn: false,
            memory: TextMemory {
                packed_bytes: peak.next_multiple_of(4),
                tensor_bytes: head_memory.tensor_bytes + live,
                source_tile_bytes: peak,
                host_row_bytes: host_row,
            },
        })
    }

    /// Reuse one uploaded tile for up to 1, 2 or 4 prompt positions.
    /// Every application still has a separate command, fence and control check.
    /// Short tails use the largest remaining power of two. Decode stays scalar.
    pub fn with_prefill_size(mut self, tokens: usize) -> Result<Self> {
        self.prefill = PrefillChunkSize::new(tokens)?;
        Ok(self)
    }

    /// Keep FFN gate and up activations on the execution device until the
    /// down projection completes. Native SwiGLU is approximate. This opt-in
    /// mode requires a status-only checker on HAG and never falls back.
    #[must_use]
    pub fn with_device_ffn(mut self) -> Self {
        self.device_ffn = true;
        self
    }

    /// Extra work per position for the selected activation schedule.
    pub fn device_ffn_cost(&self) -> Option<FeedForwardCost> {
        self.device_ffn.then(|| {
            let mut cost = FeedForwardCost::default();
            for layer in &self.layers {
                cost.reuse_write_bytes += 4 * layer.down.rows() as u64;
                cost.operations.finite_checks += 3;
                cost.operations.swiglu_dispatches += layer.gate.rows().div_ceil(4096) as u64;
                cost.operations.completed_rows += 1;
            }
            cost
        })
    }

    /// Peak logical payloads for the maximum configured prefill chunk.
    pub fn memory(&self) -> TextMemory {
        let mut need = self.memory;
        let head = self.head.memory(HeadSchedule::Streamed);
        let width = self.prefill.tokens() as u64;
        // The selected embedding remains scalar and no projection can have
        // fewer live bytes than a single embedding for this graph.
        need.tensor_bytes = head.tensor_bytes + (need.tensor_bytes - head.tensor_bytes) * width;
        let max_rows = self
            .layers
            .iter()
            .flat_map(LayerPlan::matrices)
            .map(Projection::rows)
            .max()
            .unwrap_or(0) as u64;
        need.host_row_bytes = need.host_row_bytes.max(4 * width * max_rows);
        if self.device_ffn {
            for layer in &self.layers {
                // One normalized input doubles as the down destination. Gate
                // and up both stay live. No full extra output allocation.
                let dim = layer.gate.cols() as u64;
                let ff = layer.gate.rows() as u64;
                need.tensor_bytes = need
                    .tensor_bytes
                    .max(head.tensor_bytes + 4 * width * (dim + 2 * ff));
                // Gate/up sentinels are filled in place; only down is read back.
                let scratch = 4 * width * dim;
                need.host_row_bytes = need.host_row_bytes.max(scratch + CHECKER_HOST_BYTES);
            }
            need.tensor_bytes += CHECKER_BYTES;
        }
        need
    }

    /// Scalar work per position, excluding the head. A prefill chunk reads
    /// all projection weights once, plus a separate embedding row per token.
    /// For device FFNs, include the extra work from [Self::device_ffn_cost]
    /// and backend-specific status traffic when calculating totals.
    pub fn body_cost(&self) -> BodyCost {
        let mut cost = self.cost;
        if self.device_ffn {
            for layer in &self.layers {
                let dim = layer.gate.cols() as u64;
                let ff = layer.gate.rows() as u64;
                // Three independent (dim + ff) pairs become one dim + 2*ff.
                cost.allocated_bytes -= 4 * (2 * dim + ff);
                cost.readback_bytes -= 8 * ff;
            }
        }
        cost
    }

    /// Direct-read host buffers. Keep the recording, staging, allocator,
    /// callback-owned data and source caches in separate budgets.
    pub fn working_bytes(&self, model: &QwenModel, prompt: usize, steps: usize) -> Result<u64> {
        ensure!(
            self.checkpoint == model.checkpoint_id(),
            "text plan and model differ"
        );
        let memory = self.memory();
        model
            .greedy_generate_buffer_bytes(prompt, steps)?
            .checked_add(memory.source_tile_bytes)
            .and_then(|x| x.checked_add(memory.host_row_bytes))
            .and_then(|x| x.checked_add(beholdd_backend::cpu::Cpu::MATVEC_SCRATCH_BYTES))
            .context("streamed text working set overflow")
    }

    /// Peak arena and recorder capacities for NativeExecutionProfile::Qwen3VlProbe.
    #[cfg(all(target_os = "linux", feature = "hag-native"))]
    pub fn hag_requirements(
        &self,
    ) -> Result<(
        beholdd_backend::hag::native_execution::NativeExecutionConfig,
        beholdd_backend::hag::native_execution::NativeRecordingFootprint,
    )> {
        let (mut config, mut footprint) = self.head.hag_requirements(HeadSchedule::Streamed)?;
        let memory = self.memory();
        config.weight_capacity_bytes = memory.packed_bytes.try_into()?;
        config.tensor_capacity_bytes = memory.tensor_bytes.try_into()?;
        // The checker adds one permanent tensor and each FFN row has
        // three views. Matvec, check and activation recordings never overlap.
        let (persistent, per_row) = if self.device_ffn {
            let spec = beholdd_backend::hag::native_execution::NativeExecutionProfile::Qwen3VlProbe
                .finite_check_spec()
                .context("missing HAG FFN finite checker")?;
            self.validate_checker(spec)?;
            (3, 3)
        } else {
            (2, 2)
        };
        footprint.tensor_allocations = persistent + per_row * self.prefill.tokens() as u64;
        // The selected-row dummy and SwiGLU limit each use four bytes.
        footprint.auxiliary_allocations = 1;
        Ok((config, footprint))
    }

    fn validate_checker(&self, spec: beholdd_backend::execution::FiniteCheckSpec) -> Result<()> {
        ensure!(
            spec.resident_tensor_bytes <= CHECKER_BYTES
                && spec.host_scratch_bytes <= CHECKER_HOST_BYTES
                && self
                    .layers
                    .iter()
                    .all(|l| l.gate.rows() <= spec.max_elements),
            "finite checker cannot validate a full FFN row within plan limits"
        );
        Ok(())
    }

    /// Preflight the entire graph before allocating the persistent head views.
    pub fn prepare_streamed<'a>(
        &'a self,
        device: &'a dyn ExecutionDevice,
        source: &'a dyn WeightSource,
        limits: TextMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedText<'a>> {
        control()?;
        let need = self.memory();
        ensure!(
            need.packed_bytes <= limits.packed_bytes
                && need.tensor_bytes <= limits.tensor_bytes
                && need.source_tile_bytes <= limits.source_tile_bytes
                && need.host_row_bytes <= limits.host_row_bytes,
            "streamed text exceeds limits: need {need:?}, have {limits:?}"
        );
        ensure!(
            self.checkpoint == source.checkpoint_id(),
            "wrong text checkpoint"
        );
        ensure!(
            device.supports(GgmlType(12))
                && self
                    .layers
                    .iter()
                    .flat_map(LayerPlan::matrices)
                    .all(|p| device.supports(p.kind())),
            "{} does not support all text matrix formats",
            device.name()
        );
        let checker = if self.device_ffn {
            let spec = device
                .finite_check_spec()
                .context("device FFN needs finite validation")?;
            self.validate_checker(spec)?;
            control()?;
            let check = device
                .prepare_finite_check()
                .context("preparing FFN finite checker")?;
            control()?;
            Some(check)
        } else {
            None
        };
        let head = self.head.prepare_streamed(
            device,
            source,
            self.head.memory(HeadSchedule::Streamed),
            control,
        )?;
        Ok(PreparedText {
            head,
            body: BodySession {
                plan: self,
                device,
                source,
                stats: StreamStats::default(),
                checker,
                feed_forward: FeedForwardStats::default(),
            },
        })
    }
}

/// Reusable queue binding. Each generation gets a fresh CPU KV cache.
pub struct PreparedText<'a> {
    pub(crate) head: PreparedHead<'a>,
    pub(crate) body: BodySession<'a>,
}

impl PreparedText<'_> {
    /// Cumulative body progress, including failed attempts and selected embeddings.
    /// Completed tiles count distinct uploads, submissions count token applications.
    pub fn body_stats(&self) -> StreamStats {
        self.body.stats
    }
    /// Extra validation and activation work. Zero for the host SwiGLU path.
    pub fn feed_forward_stats(&self) -> FeedForwardStats {
        self.body.feed_forward
    }
    /// Cumulative head progress, including failed attempts.
    pub fn head_stats(&self) -> StreamStats {
        self.head.stats()
    }
}

pub(crate) struct BodySession<'a> {
    pub(crate) plan: &'a TextPlan,
    device: &'a dyn ExecutionDevice,
    pub(crate) source: &'a dyn WeightSource,
    stats: StreamStats,
    checker: Option<FiniteCheck>,
    feed_forward: FeedForwardStats,
}

impl BodySession<'_> {
    pub(crate) fn embed(
        &mut self,
        tokens: &[u32],
        output: &mut [f32],
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let e = &self.plan.embedding;
        ensure!(
            e.cols().checked_mul(tokens.len()) == Some(output.len()),
            "invalid embedding destination"
        );
        for (&id, row) in tokens.iter().zip(output.chunks_exact_mut(e.cols())) {
            control()?;
            let view = self.device.allocate_f32(row.len())?.full_view();
            control()?;
            self.device.fill_f32(&view, f32::NAN)?;
            e.embedding_row(
                self.device,
                self.source,
                id as usize,
                &view,
                &mut self.stats,
                control,
            )?;
            control()?;
            self.device.read_f32(&view, row)?;
            ensure!(
                row.iter().all(|x| x.is_finite()),
                "incomplete streamed embedding"
            );
            control()?;
        }
        Ok(())
    }

    pub(crate) fn layer<'a>(
        &'a mut self,
        index: usize,
        poll: &'a mut dyn FnMut() -> Result<()>,
    ) -> Result<LayerRun<'a>> {
        Ok(LayerRun {
            plan: self
                .plan
                .layers
                .get(index)
                .context("missing streamed layer")?,
            device: self.device,
            source: self.source,
            stats: &mut self.stats,
            checker: self.checker.as_mut(),
            feed_forward: &mut self.feed_forward,
            prefill: self.plan.prefill,
            poll,
        })
    }
}

pub(crate) struct LayerRun<'a> {
    plan: &'a LayerPlan,
    device: &'a dyn ExecutionDevice,
    source: &'a dyn WeightSource,
    stats: &'a mut StreamStats,
    checker: Option<&'a mut FiniteCheck>,
    feed_forward: &'a mut FeedForwardStats,
    prefill: PrefillChunkSize,
    poll: &'a mut dyn FnMut() -> Result<()>,
}

pub(crate) enum Matrix {
    Query,
    Key,
    Value,
    Output,
    Gate,
    Up,
    Down,
}

impl LayerRun<'_> {
    pub(crate) fn width(&self, positions: usize) -> usize {
        positions.min(self.prefill.tokens())
    }

    pub(crate) fn device_ffn(&self) -> bool {
        self.checker.is_some()
    }

    pub(crate) fn feed_forward(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        let dim = self.plan.gate.cols();
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(dim) && input.len() == output.len(),
            "invalid device FFN batch shape"
        );
        let checker = self.checker.as_deref_mut().context("missing FFN checker")?;
        let tokens = input.len() / dim;
        let mut first = 0;
        while first < tokens {
            let count = 1usize << (tokens - first).min(self.prefill.tokens()).ilog2();
            let range = first * dim..(first + count) * dim;
            projection::feed_forward(
                &self.plan.gate,
                &self.plan.up,
                &self.plan.down,
                self.device,
                self.source,
                &input[range.clone()],
                &mut output[range],
                self.poll,
                self.stats,
                checker,
                self.feed_forward,
            )?;
            first += count;
        }
        Ok(())
    }

    pub(crate) fn project(
        &mut self,
        role: Matrix,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        let p = match role {
            Matrix::Query => &self.plan.q,
            Matrix::Key => &self.plan.k,
            Matrix::Value => &self.plan.v,
            Matrix::Output => &self.plan.output,
            Matrix::Gate => &self.plan.gate,
            Matrix::Up => &self.plan.up,
            Matrix::Down => &self.plan.down,
        };
        ensure!(
            input.len().is_multiple_of(p.cols())
                && !input.is_empty()
                && (input.len() / p.cols()).checked_mul(p.rows()) == Some(output.len()),
            "invalid projection batch shape"
        );
        let tokens = input.len() / p.cols();
        let mut first = 0;
        while first < tokens {
            let count = 1usize << self.width(tokens - first).ilog2();
            let last = first + count;
            let x = &input[first * p.cols()..last * p.cols()];
            let y = &mut output[first * p.rows()..last * p.rows()];
            if count == 1 {
                p.project(self.device, self.source, x, y, self.poll, self.stats)?;
            } else {
                let mut chunk = ChunkStreamStats::default();
                p.project_chunk(
                    self.device,
                    self.source,
                    x,
                    y,
                    self.poll,
                    self.stats,
                    &mut chunk,
                )?;
                ensure!(
                    chunk.completed_applications
                        == (count * p.rows().div_ceil(p.tile_rows())) as u64,
                    "incomplete streamed projection chunk"
                );
            }
            first = last;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
