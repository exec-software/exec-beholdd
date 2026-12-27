//! Text and single-image decoder graph. The cache is private to a serialized binding.
//! Each request starts with an empty visible prefix. No query can access a
//! suffix from a previous request, including after an interrupted append.
use super::*;
use crate::{
    qwen35::weights::f32_tensor,
    qwen3moe::{greedy_token, rope_at, rope_frequencies, VisualLayout, VisualPrompt},
    qwen3vl_vision::{encoder::VisionFeatures, ResidentVisionFeatures},
    GenerateOutput, GenerationFinishReason, Qwen3Moe,
};
use beholdd_backend::{
    execution::{CommandList, ExecutionRequest, F32TensorView, LinearMode},
    RopeLayout,
};
use beholdd_format::GgufTensor;
use std::sync::Arc;

mod attention;
mod cache;
pub use cache::WeightCachePlan;
use cache::{CacheLayout, PreparedCache};
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod schedule;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod unified;
mod visual;
use visual::{DecoderImage, ImageInput};

const MAX_POSITIONS: usize = 2048;
const HEAD_BATCH: usize = 4;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
const SWIGLU_SLICE: usize = 4096;

#[derive(Clone, Copy, Debug)]
struct Shape {
    dim: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    ff: usize,
    vocab: usize,
    eps: f32,
    base: f64,
}

impl Shape {
    fn kv(self) -> usize {
        self.kv_heads * self.head_dim
    }
    fn shared_width(self) -> usize {
        // At different phases, either the Q/K scratch and attention output,
        // or the two wide FFN operands, occupy this span.
        (3 * self.dim + self.kv()).max(2 * self.ff)
    }
    fn scratch_len(self, width: usize) -> usize {
        width * (2 * self.dim + self.shared_width() + self.head_dim) + self.vocab
    }
    fn host_row_len(self) -> usize {
        self.vocab.max(self.head_dim)
    }
}

/// Header-only description of the resident graph with optional packed weight reuse.
/// Enabling this plan always includes device SwiGLU, both residual additions,
/// grouped attention, RMSNorm, text or multimodal RoPE and a bounded KV cache.
#[derive(Debug)]
pub struct ResidentPlan {
    text: TextPlan,
    shape: Shape,
    capacity: usize,
    norms: Vec<GgufTensor>,
    cache: CacheLayout,
    batch_rows: bool,
    batch_heads: bool,
}

/// Cumulative work on a prepared graph, including successful prefixes of
/// failed requests. The visible KV length resets when a generation returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentStats {
    /// Packed embeddings and block projections, including any preparation uploads.
    pub body: StreamStats,
    /// Vocabulary projection, including any preparation uploads.
    pub head: StreamStats,
    /// Successful validation calls. HAG returns only lane status.
    pub finite_checks: u64,
    /// Chunks committed after all layers completed.
    pub completed_chunks: u64,
    /// Committed positions in the current request only.
    pub kv_positions: usize,
    /// Total positions that passed through every layer.
    pub evaluated_positions: u64,
    /// Number of vocabulary vectors read back and validated.
    pub score_rows: u64,
}

impl TextPlan {
    /// Select the resident activation graph. The capacity must fit the checkpoint
    /// context and the development limit of 2,048 evaluated positions.
    pub fn into_resident(
        self,
        model: &QwenModel,
        language: &Gguf,
        capacity: usize,
    ) -> Result<ResidentPlan> {
        ensure!(
            self.checkpoint == model.checkpoint_id() && self.checkpoint == language.checkpoint_id(),
            "resident text checkpoint mismatch"
        );
        let cfg = model.config();
        ensure!(
            (1..=MAX_POSITIONS.min(cfg.context())).contains(&capacity),
            "invalid resident KV capacity"
        );
        let shape = Shape {
            dim: cfg.dim(),
            heads: cfg.n_heads(),
            kv_heads: cfg.n_kv_heads(),
            head_dim: cfg.head_dim(),
            ff: self
                .layers
                .first()
                .context("empty resident graph")?
                .gate
                .rows(),
            vocab: cfg.vocab(),
            eps: cfg.eps(),
            base: cfg.rope_base(),
        };
        let s = shape;
        // Bound every dimension before deriving arena extents or recording
        // counts. The public TextPlan binder additionally pins the 8B export.
        ensure!(
            (1..=32).contains(&s.heads)
                && (1..=s.heads).contains(&s.kv_heads)
                && s.heads.is_multiple_of(s.kv_heads)
                && (2..=256).contains(&s.head_dim)
                && s.head_dim.is_multiple_of(2)
                && s.dim == s.heads * s.head_dim
                && s.dim <= 4096
                && (1..=12_288).contains(&s.ff)
                && (1..=151_936).contains(&s.vocab)
                && self.layers.len() == cfg.n_layers()
                && self.layers.len() <= 36
                && s.eps.is_finite()
                && s.eps > 0.
                && s.base.is_finite()
                && s.base > 0.
                && self.embedding.rows() == s.vocab
                && self.embedding.cols() == s.dim
                && self.head.geometry().rows() == s.vocab
                && self.head.geometry().cols() == s.dim,
            "unsupported resident transformer geometry"
        );
        let mut norms = Vec::with_capacity(4 * self.layers.len() + 1);
        let mut bind = |name: &str, len: usize| -> Result<()> {
            let t = language
                .get(name)
                .with_context(|| format!("missing resident norm {name}"))?;
            ensure!(
                t.kind() == GgmlType(0) && t.nbytes() == 4 * len as u64,
                "invalid resident norm {name}"
            );
            norms.push(t.clone());
            Ok(())
        };
        for (i, layer) in self.layers.iter().enumerate() {
            let dims = layer.matrices().map(|m| (m.cols(), m.rows()));
            ensure!(
                dims == [
                    (s.dim, s.dim),
                    (s.dim, s.kv()),
                    (s.dim, s.kv()),
                    (s.dim, s.dim),
                    (s.dim, s.ff),
                    (s.dim, s.ff),
                    (s.ff, s.dim)
                ],
                "invalid resident layer {i}"
            );
            for (role, len) in [
                ("attn_norm", s.dim),
                ("attn_q_norm", s.head_dim),
                ("attn_k_norm", s.head_dim),
                ("ffn_norm", s.dim),
            ] {
                bind(&format!("blk.{i}.{role}.weight"), len)?;
            }
        }
        bind("output_norm.weight", s.dim)?;
        // Reserve only chunks that can fit in the cache.
        let mut text = self;
        text.prefill = PrefillChunkSize::new(chunk_width(capacity, text.prefill.tokens()))?;
        Ok(ResidentPlan {
            cache: CacheLayout::streamed(text.memory().packed_bytes),
            batch_rows: false,
            batch_heads: false,
            text,
            shape,
            capacity,
            norms,
        })
    }
}

impl ResidentPlan {
    /// Submit two or four independent overwrite projections of the same
    /// packed tile together. Scaled residuals and scalar projections stay serial.
    /// Cancellation is observed between groups, never inside a shared fence.
    #[must_use]
    pub fn with_row_batching(mut self) -> Self {
        self.batch_rows = true;
        self
    }

    /// Whether eligible prompt rows share a submission.
    pub fn row_batching(&self) -> bool {
        self.batch_rows
    }

    /// Normalize four adjacent Q or K heads together during prefill and
    /// decode. Each row and projection has its own groups. Remaining heads
    /// and all rotary transforms stay serial. Independent of row batching.
    #[must_use]
    pub fn with_head_batching(mut self) -> Self {
        self.batch_heads = true;
        self
    }

    /// Whether full groups of four heads share RMSNorm stages.
    pub fn head_batching(&self) -> bool {
        self.batch_heads
    }

    /// Number of positions in the private, fixed-size cache.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Logical key and value payload for all layers together.
    pub fn kv_bytes(&self) -> u64 {
        (8 * self.text.layers.len() * self.capacity * self.shape.kv()) as u64
    }

    fn norm_bytes(&self) -> u64 {
        self.norms.iter().map(GgufTensor::nbytes).sum()
    }

    /// Peak logical storage. Includes the checker, device-side rotary
    /// coefficients and one private host row shared by scores and rotary tables.
    pub fn memory(&self) -> TextMemory {
        let width = self.text.prefill.tokens();
        let mut memory = self.text.memory();
        // The same fixed host slot reads F32 norms during preparation.
        // Its largest norm is the full model width, even if packed
        // projections use unusually narrow tiles.
        memory.source_tile_bytes = memory.source_tile_bytes.max(4 * self.shape.dim as u64);
        memory.packed_bytes = self.cache.peak_packed_bytes;
        memory.tensor_bytes = self.kv_bytes()
            + self.norm_bytes()
            + 4 * self.shape.scratch_len(width) as u64
            + CHECKER_BYTES;
        // The CPU executor snapshots the query and cached K/V prefixes and
        // needs an output and one row of scores. This and the checker run
        // sequentially. Transfer staging is budgeted separately.
        let snapshots = 4
            * (2 * width * self.shape.dim + 2 * self.capacity * self.shape.kv() + self.capacity)
                as u64;
        memory.host_row_bytes = 4 * self.shape.host_row_len() as u64
            + CHECKER_HOST_BYTES.max(snapshots)
            + self.weight_cache().host_bytes;
        memory
    }

    /// Host payload ceiling for direct weight reads, scores and coefficient
    /// generation. The execution device's storage, transfer staging, recorder,
    /// source caches, driver and callback data are separate budgets. Pinned
    /// tile handle metadata is included in the host row allowance.
    pub fn working_bytes(&self, model: &QwenModel, prompt: usize, steps: usize) -> Result<u64> {
        ensure!(
            self.text.checkpoint == model.checkpoint_id(),
            "resident model checkpoint mismatch"
        );
        ensure!(
            prompt > 0
                && prompt
                    .checked_add(steps.saturating_sub(1))
                    .is_some_and(|n| n <= self.capacity),
            "resident generation exceeds KV capacity or has an empty prompt"
        );
        let memory = self.memory();
        Ok(memory.source_tile_bytes
            + memory.host_row_bytes
            + 8 * self.shape.head_dim as u64
            + 4 * steps as u64
            + beholdd_backend::cpu::Cpu::MATVEC_SCRATCH_BYTES)
    }

    /// Allocate a reusable graph. Read the small F32 norms, then eagerly pin
    /// any selected packed tiles. A refused budget or foreign checkpoint
    /// performs no reads. A failed preparation publishes no partial cache.
    pub fn prepare<'a>(
        &'a self,
        device: &'a dyn ExecutionDevice,
        source: &'a dyn WeightSource,
        limits: TextMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedResident<'a>> {
        Self::prepare_binding(
            Binding::Borrowed {
                plan: self,
                device,
                source,
            },
            limits,
            control,
        )
    }

    /// Prepare a graph that retains its plan, execution device and weight
    /// source across requests without borrowing the caller's runtime state.
    pub fn prepare_owned(
        self: Arc<Self>,
        device: Arc<dyn ExecutionDevice>,
        source: Arc<dyn WeightSource>,
        limits: TextMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedResident<'static>> {
        Self::prepare_binding(
            Binding::Owned {
                plan: self,
                device,
                source,
            },
            limits,
            control,
        )
    }

    fn prepare_binding<'a>(
        binding: Binding<'a>,
        limits: TextMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<PreparedResident<'a>> {
        let (plan, device, source) = binding.parts();
        control()?;
        let need = plan.memory();
        ensure!(
            need.packed_bytes <= limits.packed_bytes
                && need.tensor_bytes <= limits.tensor_bytes
                && need.host_row_bytes <= limits.host_row_bytes
                && need.source_tile_bytes <= limits.source_tile_bytes,
            "resident graph exceeds limits: need {need:?}, have {limits:?}"
        );
        ensure!(
            source.checkpoint_id() == plan.text.checkpoint,
            "foreign resident source"
        );
        ensure!(
            device.supports(GgmlType(12))
                && device.supports(GgmlType(14))
                && plan
                    .text
                    .layers
                    .iter()
                    .flat_map(LayerPlan::matrices)
                    .all(|m| device.supports(m.kind())),
            "unsupported resident graph weight format"
        );
        plan.check_spec(
            device
                .finite_check_spec()
                .context("resident graph requires finite checks")?,
        )?;
        let checker = device.prepare_finite_check()?;
        control()?;
        let kv = device
            .allocate_f32(plan.kv_bytes() as usize / 4)?
            .full_view();
        control()?;
        let scratch = Scratch::new(plan.shape, plan.text.prefill.tokens(), device)?;
        control()?;
        let buffer = device
            .allocate_f32(plan.norm_bytes() as usize / 4)?
            .full_view();
        let mut offset = 0;
        let mut next = plan.norms.iter();
        let mut upload = || -> Result<F32TensorView> {
            control()?;
            let t = next.next().context("resident norm missing")?;
            let vals = f32_tensor(
                t,
                source,
                ReadLimits {
                    encoded_bytes: 4 * 4096,
                    decoded_bytes: 4 * 4096,
                    tile_rows: 1,
                },
            )?;
            let view = buffer.view(offset, vals.len())?;
            control()?;
            device.write_f32(&view, &vals)?;
            offset += vals.len();
            Ok(view)
        };
        let mut norms = Vec::with_capacity(plan.text.layers.len());
        for _ in &plan.text.layers {
            norms.push(Norms {
                attn: upload()?,
                q: upload()?,
                k: upload()?,
                ffn: upload()?,
            });
        }
        let final_norm = upload()?;
        ensure!(offset == buffer.len(), "incomplete resident norm upload");
        control()?;
        let mut stats = ResidentStats::default();
        let cache = plan
            .cache
            .prepare(&plan.text, device, source, &mut stats, control)?;
        Ok(PreparedResident {
            kv,
            scratch,
            norms,
            final_norm,
            checker,
            cache,
            stats,
            binding,
        })
    }

    fn check_spec(&self, spec: beholdd_backend::execution::FiniteCheckSpec) -> Result<()> {
        self.text.validate_checker(spec)?;
        ensure!(
            self.text.prefill.tokens() * self.shape.ff.max(self.shape.dim) <= spec.max_elements,
            "finite checker cannot scan a complete resident chunk"
        );
        Ok(())
    }
}

struct Norms {
    attn: F32TensorView,
    q: F32TensorView,
    k: F32TensorView,
    ffn: F32TensorView,
}

struct Scratch {
    hidden: F32TensorView,
    norm: F32TensorView,
    raw_q: F32TensorView,
    raw_k: F32TensorView,
    query: F32TensorView,
    attended: F32TensorView,
    gate: F32TensorView,
    up: F32TensorView,
    rope: F32TensorView,
    scores: F32TensorView,
}

impl Scratch {
    fn new(s: Shape, width: usize, device: &dyn ExecutionDevice) -> Result<Self> {
        let storage = device.allocate_f32(s.scratch_len(width))?.full_view();
        let d = width * s.dim;
        let k = width * s.kv();
        let f = width * s.ff;
        let shared = storage.view(2 * d, width * s.shared_width())?;
        let end = 2 * d + shared.len();
        Ok(Self {
            hidden: storage.view(0, d)?,
            norm: storage.view(d, d)?,
            raw_q: shared.view(0, d)?,
            raw_k: shared.view(d, k)?,
            query: shared.view(d + k, d)?,
            attended: shared.view(2 * d + k, d)?,
            gate: shared.view(0, f)?,
            up: shared.view(f, f)?,
            rope: storage.view(end, width * s.head_dim)?,
            scores: storage.view(end + width * s.head_dim, s.vocab)?,
        })
    }
}

enum Binding<'a> {
    Borrowed {
        plan: &'a ResidentPlan,
        device: &'a dyn ExecutionDevice,
        source: &'a dyn WeightSource,
    },
    Owned {
        plan: Arc<ResidentPlan>,
        device: Arc<dyn ExecutionDevice>,
        source: Arc<dyn WeightSource>,
    },
}

impl Binding<'_> {
    fn parts(&self) -> (&ResidentPlan, &dyn ExecutionDevice, &dyn WeightSource) {
        match self {
            Self::Borrowed {
                plan,
                device,
                source,
            } => (*plan, *device, *source),
            Self::Owned {
                plan,
                device,
                source,
            } => (plan.as_ref(), device.as_ref(), source.as_ref()),
        }
    }
}

/// A serialized execution binding. Each request owns only the visible prefix
/// of its fixed KV storage. Existing cache contents are never imported.
pub struct PreparedResident<'a> {
    kv: F32TensorView,
    scratch: Scratch,
    norms: Vec<Norms>,
    final_norm: F32TensorView,
    checker: FiniteCheck,
    stats: ResidentStats,
    cache: PreparedCache,
    // Fields drop in declaration order. Release all device handles first.
    binding: Binding<'a>,
}

struct Run<'a> {
    shape: Shape,
    scratch: &'a Scratch,
    device: &'a dyn ExecutionDevice,
    source: &'a dyn WeightSource,
    checker: &'a mut FiniteCheck,
    poll: &'a mut dyn FnMut() -> Result<()>,
    stats: &'a mut ResidentStats,
    cache: &'a PreparedCache,
    batch_rows: bool,
    batch_heads: bool,
    next_body_matrix: usize,
    host: Vec<f32>,
    frequencies: Vec<f64>,
    visual: Option<&'a DecoderImage<'a>>,
}

// Decode already has an exact row view. For prefill, split relative to
// this chunk's arena/KV slice and keep only the admitted rows on the stack.
fn with_projection_rows(
    flat: &F32TensorView,
    stride: usize,
    rows: usize,
    apply: impl FnOnce(&[F32TensorView]) -> Result<()>,
) -> Result<()> {
    ensure!(
        stride > 0 && rows.checked_mul(stride) == Some(flat.len()),
        "resident projection chunk shape"
    );
    let row = |i: usize| flat.view(i * stride, stride);
    match rows {
        1 => apply(std::slice::from_ref(flat)),
        2 => apply(&[row(0)?, row(1)?]),
        4 => apply(&[row(0)?, row(1)?, row(2)?, row(3)?]),
        _ => anyhow::bail!("invalid resident projection chunk width"),
    }
}

impl Run<'_> {
    fn submit(&mut self, commands: &CommandList) -> Result<()> {
        (self.poll)()?;
        crate::execution::execute_once(
            self.device,
            ExecutionRequest::Commands(commands),
            self.poll,
        )?;
        (self.poll)()
    }

    fn poison(&mut self, view: &F32TensorView) -> Result<()> {
        (self.poll)()?;
        // Keep the admitted chunk bound independent of host staging.
        let t = self.scratch;
        ensure!(
            view.len() <= t.scores.len().max(t.gate.len()).max(t.hidden.len()),
            "resident sentinel extent"
        );
        self.device.fill_f32(view, f32::NAN)?;
        Ok(())
    }

    fn check(&mut self, view: &F32TensorView) -> Result<()> {
        let mut progress = FeedForwardStats {
            finite_checks: self.stats.finite_checks,
            ..Default::default()
        };
        projection::ffn::check_row(
            self.device,
            self.checker,
            view,
            view.len(),
            self.poll,
            &mut progress,
        )?;
        self.stats.finite_checks = progress.finite_checks;
        Ok(())
    }

    fn normalize(
        &mut self,
        output: &F32TensorView,
        input: &F32TensorView,
        weight: &F32TensorView,
    ) -> Result<()> {
        let mut commands = CommandList::new();
        commands.rmsnorm(output, input, Some(weight), self.shape.eps)?;
        self.submit(&commands)
    }

    fn rotate(
        &mut self,
        view: &F32TensorView,
        tables: &(F32TensorView, F32TensorView),
    ) -> Result<()> {
        let mut commands = CommandList::new();
        commands.rope(view, &tables.0, &tables.1, RopeLayout::SplitHalf, false)?;
        self.submit(&commands)
    }

    fn project(
        &mut self,
        matrix: &Projection,
        input: &F32TensorView,
        output: &F32TensorView,
        rows: usize,
        mode: LinearMode,
    ) -> Result<()> {
        with_projection_rows(input, matrix.cols(), rows, |inputs| {
            with_projection_rows(output, matrix.rows(), rows, |outputs| {
                self.project_rows(matrix, inputs, outputs, mode)
            })
        })
    }

    fn project_rows(
        &mut self,
        matrix: &Projection,
        inputs: &[F32TensorView],
        outputs: &[F32TensorView],
        mode: LinearMode,
    ) -> Result<()> {
        let rows = inputs.len();
        let mut chunk = ChunkStreamStats::default();
        let prefix = self.cache.body.get(self.next_body_matrix);
        if self.batch_rows && rows > 1 && matches!(mode, LinearMode::Overwrite) {
            matrix.plan.execute_independent_rows(
                self.device,
                self.source,
                prefix,
                inputs,
                outputs,
                &mut self.stats.body,
                &mut chunk,
                self.poll,
            )?;
        } else if let Some(prefix) = prefix {
            // The order matches LayerPlan::matrices. The packed plan also
            // checks the exact tensor identity before accepting a cache hit.
            matrix.plan.execute_with_prefix(
                self.device,
                self.source,
                prefix,
                inputs,
                outputs,
                mode,
                &mut self.stats.body,
                &mut chunk,
                self.poll,
            )?;
        } else {
            matrix.plan.execute_rows_chunk(
                self.device,
                self.source,
                0..matrix.rows(),
                inputs,
                outputs,
                mode,
                &mut self.stats.body,
                &mut chunk,
                self.poll,
            )?;
        }
        self.next_body_matrix += usize::from(prefix.is_some());
        ensure!(
            chunk.completed_applications
                == (rows * matrix.rows().div_ceil(matrix.tile_rows())) as u64,
            "incomplete resident projection"
        );
        Ok(())
    }

    fn feed_forward(&mut self, layer: &LayerPlan, norms: &Norms, rows: usize) -> Result<()> {
        let s = self.shape;
        let t = self.scratch;
        let hidden = t.hidden.view(0, rows * s.dim)?;
        let norm = t.norm.view(0, rows * s.dim)?;
        let gate = t.gate.view(0, rows * s.ff)?;
        let up = t.up.view(0, rows * s.ff)?;
        self.poison(&norm)?;
        for i in 0..rows {
            self.normalize(
                &norm.view(i * s.dim, s.dim)?,
                &hidden.view(i * s.dim, s.dim)?,
                &norms.ffn,
            )?;
        }
        self.check(&norm)?;
        for (matrix, dst) in [(&layer.gate, &gate), (&layer.up, &up)] {
            self.poison(dst)?;
            self.project(matrix, &norm, dst, rows, LinearMode::Overwrite)?;
            self.check(dst)?;
        }
        for i in 0..rows {
            projection::ffn::activate(
                self.device,
                &gate.view(i * s.ff, s.ff)?,
                &up.view(i * s.ff, s.ff)?,
                self.poll,
                &mut FeedForwardStats::default(),
            )?;
        }
        self.check(&gate)?;
        self.project(
            &layer.down,
            &gate,
            &hidden,
            rows,
            LinearMode::ScaledAdd { scale: 1.0 },
        )?;
        self.check(&hidden)
    }

    // The physical row belongs to this chunk. Its rotary coordinates are
    // absolute and keep the image compression offset through cached decode.
    fn rotary_tables(
        &mut self,
        index: usize,
        position: usize,
    ) -> Result<(F32TensorView, F32TensorView)> {
        let dim = self.shape.head_dim;
        let row = self.scratch.rope.view(index * dim, dim)?;
        let coeff = &mut self.host[..dim];
        let (cos, sin) = coeff.split_at_mut(dim / 2);
        if let Some(visual) = self.visual {
            visual
                .layout()
                .rope_at(&self.frequencies, position, cos, sin)?;
        } else {
            rope_at(&self.frequencies, position, cos, sin)?;
        }
        ensure!(
            coeff.iter().all(|v| v.is_finite()),
            "nonfinite rotary coefficients"
        );
        (self.poll)()?;
        self.device.write_f32(&row, coeff)?;
        Ok((row.view(0, dim / 2)?, row.view(dim / 2, dim / 2)?))
    }

    fn chunk(
        &mut self,
        plan: &ResidentPlan,
        kv: &F32TensorView,
        norms: &[Norms],
        ids: &[u32],
    ) -> Result<()> {
        let start = self.stats.kv_positions;
        let b = ids.len();
        let end = start.checked_add(b).context("resident position overflow")?;
        ensure!(
            end <= plan.capacity && matches!(b, 1 | 2 | 4) && b <= plan.text.prefill.tokens(),
            "invalid resident chunk"
        );
        let s = self.shape;
        let t = self.scratch;
        let hidden = t.hidden.view(0, b * s.dim)?;
        self.poison(&hidden)?;
        // A rotary pair is shared by every layer at the same absolute position.
        let mut prepare_row = |i: usize| {
            let position = start + i;
            let destination = hidden.view(i * s.dim, s.dim)?;
            if !self.upload_image_row(position, &destination)? {
                plan.text.embedding.embedding_row(
                    self.device,
                    self.source,
                    ids[i] as usize,
                    &destination,
                    &mut self.stats.body,
                    self.poll,
                )?;
            }
            self.rotary_tables(i, position)
        };
        let (single, pair, quad);
        let rope: &[_] = match b {
            1 => {
                single = [prepare_row(0)?];
                &single
            }
            2 => {
                pair = [prepare_row(0)?, prepare_row(1)?];
                &pair
            }
            4 => {
                quad = [
                    prepare_row(0)?,
                    prepare_row(1)?,
                    prepare_row(2)?,
                    prepare_row(3)?,
                ];
                &quad
            }
            _ => unreachable!("validated resident chunk width"),
        };
        self.check(&hidden)?;
        self.next_body_matrix = 0;
        let span = plan.capacity * s.kv();
        for (i, layer) in plan.text.layers.iter().enumerate() {
            let weights = norms.get(i).context("missing resident norm views")?;
            let keys = kv.view(2 * i * span, span)?;
            let values = kv.view((2 * i + 1) * span, span)?;
            self.attention(layer, b, start, &keys, &values, weights, rope)
                .with_context(|| format!("resident layer {i} attention"))?;
            self.feed_forward(layer, weights, b)
                .with_context(|| format!("resident layer {i} FFN"))?;
            self.deepstack(i, start, b)
                .with_context(|| format!("resident layer {i} DeepStack"))?;
        }
        ensure!(
            self.next_body_matrix == self.cache.body.len(),
            "incomplete cached body traversal"
        );
        (self.poll)()?;
        self.stats.completed_chunks = self
            .stats
            .completed_chunks
            .checked_add(1)
            .context("resident chunk counter overflow")?;
        self.stats.evaluated_positions = self
            .stats
            .evaluated_positions
            .checked_add(b as u64)
            .context("resident position counter overflow")?;
        self.stats.kv_positions = end;
        Ok(())
    }

    fn select(
        &mut self,
        plan: &ResidentPlan,
        final_norm: &F32TensorView,
        last_row: usize,
    ) -> Result<u32> {
        let t = self.scratch;
        let s = self.shape;
        let normalized = t.norm.view(0, s.dim)?;
        self.poison(&normalized)?;
        self.normalize(
            &normalized,
            &t.hidden.view(last_row * s.dim, s.dim)?,
            final_norm,
        )?;
        self.check(&normalized)?;
        self.poison(&t.scores)?;
        if let Some(prefix) = &self.cache.head {
            plan.text.head.geometry().execute_with_prefix(
                self.device,
                self.source,
                prefix,
                std::slice::from_ref(&normalized),
                std::slice::from_ref(&t.scores),
                LinearMode::Overwrite,
                &mut self.stats.head,
                &mut ChunkStreamStats::default(),
                self.poll,
            )?;
        } else {
            plan.text.head.geometry().execute_rows(
                self.device,
                self.source,
                0..s.vocab,
                &normalized,
                &t.scores,
                LinearMode::Overwrite,
                &mut self.stats.head,
                self.poll,
            )?;
        }
        (self.poll)()?;
        let row = &mut self.host[..s.vocab];
        self.device.read_f32_scratch(&t.scores, row)?;
        let token = greedy_token(row)?;
        self.stats.score_rows = self
            .stats
            .score_rows
            .checked_add(1)
            .context("resident score counter overflow")?;
        Ok(token)
    }
}

impl PreparedResident<'_> {
    /// A snapshot of the cumulative counters, including failed prefixes.
    pub fn stats(&self) -> ResidentStats {
        self.stats
    }

    /// Greedy generation with observable vocabulary rows. Each call starts
    /// at position zero, even after a failed, stopped or cancelled request.
    /// Only scores and bounded finite status cross back to the host on HAG.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_scores(
        &mut self,
        model: &QwenModel,
        prompt: &[u32],
        steps: usize,
        stops: &[u32],
        working_limit_bytes: u64,
        control: impl FnMut() -> Result<()>,
        emit: impl FnMut(u32) -> Result<()>,
        observe: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.generate(
            model,
            prompt,
            None,
            steps,
            stops,
            working_limit_bytes,
            control,
            emit,
            observe,
        )
    }

    /// Generate from a single validated image span, reusing the normal KV and
    /// scratch arenas. The caller owns the encoder features and budgets them
    /// separately. Each placeholder replaces a packed embedding lookup. Three
    /// residual rows per cell are added on the selected execution device.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_image_with_scores(
        &mut self,
        model: &QwenModel,
        prompt: &[u32],
        features: &VisionFeatures,
        steps: usize,
        stops: &[u32],
        working_limit_bytes: u64,
        control: impl FnMut() -> Result<()>,
        emit: impl FnMut(u32) -> Result<()>,
        observe: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.generate(
            model,
            prompt,
            Some(ImageInput::Host(features)),
            steps,
            stops,
            working_limit_bytes,
            control,
            emit,
            observe,
        )
    }

    /// Decode directly from four validated matrices on this execution device.
    /// The caller retains the matrices through generation and can reuse them
    /// for a new request, including after cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_resident_image_with_scores(
        &mut self,
        model: &QwenModel,
        prompt: &[u32],
        features: &ResidentVisionFeatures,
        steps: usize,
        stops: &[u32],
        working_limit_bytes: u64,
        control: impl FnMut() -> Result<()>,
        emit: impl FnMut(u32) -> Result<()>,
        observe: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        self.generate(
            model,
            prompt,
            Some(ImageInput::Device(features)),
            steps,
            stops,
            working_limit_bytes,
            control,
            emit,
            observe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        model: &QwenModel,
        prompt: &[u32],
        features: Option<ImageInput<'_>>,
        steps: usize,
        stops: &[u32],
        working_limit_bytes: u64,
        mut control: impl FnMut() -> Result<()>,
        mut emit: impl FnMut(u32) -> Result<()>,
        mut observe: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<GenerateOutput> {
        let (plan, device, source) = self.binding.parts();
        let shape = plan.shape;
        self.stats.kv_positions = 0;
        let result = Qwen3Moe::with_prefetch_cleanup(source, || {
            ensure!(
                plan.working_bytes(model, prompt.len(), steps)? <= working_limit_bytes,
                "resident working set exceeds budget"
            );
            ensure!(
                prompt
                    .iter()
                    .chain(stops)
                    .all(|&id| (id as usize) < shape.vocab),
                "invalid resident token ID"
            );
            model.validate_text_tokens(stops)?;
            let visual = if let Some(features) = features {
                // Check cancellation before scanning the borrowed feature matrices.
                control()?;
                Some(features.bind(model, prompt, device)?)
            } else {
                model.validate_text_tokens(prompt)?;
                None
            };
            let mut result = GenerateOutput {
                generated: Vec::new(),
                stop_token: None,
                finish_reason: GenerationFinishReason::MaxNewTokens,
            };
            if steps == 0 {
                return Ok(result);
            }
            control()?;
            result.generated.try_reserve_exact(steps)?;
            let width = plan.text.prefill.tokens();
            let mut host = Vec::new();
            host.try_reserve_exact(shape.host_row_len())?;
            host.resize(shape.host_row_len(), f32::NAN);
            let mut run = Run {
                shape,
                scratch: &self.scratch,
                device,
                source,
                checker: &mut self.checker,
                poll: &mut control,
                stats: &mut self.stats,
                cache: &self.cache,
                batch_rows: plan.batch_rows,
                batch_heads: plan.batch_heads,
                next_body_matrix: 0,
                host,
                frequencies: rope_frequencies(shape.base, shape.head_dim)?,
                visual: visual.as_ref(),
            };
            let mut remaining = prompt;
            let mut last = 0;
            while !remaining.is_empty() {
                let count = chunk_width(remaining.len(), width);
                let (ids, tail) = remaining.split_at(count);
                run.chunk(plan, &self.kv, &self.norms, ids)?;
                last = count - 1;
                remaining = tail;
            }
            for step in 0..steps {
                let token = run.select(plan, &self.final_norm, last)?;
                model.validate_text_tokens(&[token])?;
                (run.poll)()?;
                observe(&run.host[..shape.vocab])?;
                (run.poll)()?;
                if stops.contains(&token) {
                    result.stop_token = Some(token);
                    result.finish_reason = GenerationFinishReason::StopToken;
                    break;
                }
                emit(token)?;
                result.generated.push(token);
                if step + 1 < steps {
                    run.chunk(plan, &self.kv, &self.norms, &[token])?;
                    last = 0;
                }
            }
            Ok(result)
        });
        // On error, partially written suffixes and all earlier positions are
        // immediately unreachable. New writes poison and replace the suffix
        // before it enters any attention command. No host copy or rollback I/O.
        self.stats.kv_positions = 0;
        result
    }
}

fn chunk_width(remaining: usize, width: usize) -> usize {
    1usize << remaining.min(width).ilog2()
}

#[cfg(test)]
mod row_tests {
    use super::*;
    use beholdd_backend::execution::CpuExecutionDevice;

    #[test]
    fn projection_rows_preserve_nonzero_offsets_and_independent_strides() -> Result<()> {
        let storage = CpuExecutionDevice::new().allocate_f32(48)?;
        for rows in [1, 2, 4] {
            let input = storage.view(3, rows * 5)?;
            let output = storage.view(27, rows * 3)?;
            with_projection_rows(&input, 5, rows, |xs| {
                with_projection_rows(&output, 3, rows, |ys| {
                    assert_eq!((xs.len(), ys.len()), (rows, rows));
                    for i in 0..rows {
                        assert_eq!((xs[i].offset(), xs[i].len()), (3 + i * 5, 5));
                        assert_eq!((ys[i].offset(), ys[i].len()), (27 + i * 3, 3));
                    }
                    if rows == 1 {
                        assert!(std::ptr::eq(&xs[0], &input));
                        assert!(std::ptr::eq(&ys[0], &output));
                    }
                    Ok(())
                })
            })?;
        }
        for (len, stride, rows) in [(9, 3, 3), (7, 2, 4), (0, 0, 1), (2, usize::MAX, 2)] {
            let view = storage.view(1, len)?;
            assert!(
                with_projection_rows(&view, stride, rows, |_| panic!("invalid rows accepted"))
                    .is_err()
            );
        }
        Ok(())
    }
}
