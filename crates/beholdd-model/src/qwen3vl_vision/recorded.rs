//! Development-only recorded Qwen3-VL-8B image encoder. The queue retains
//! patch activations and reuses a single F16 tile across every spatial row.
//! Only the four merged feature matrices are published after complete success.
use super::*;
use beholdd_backend::{
    execution::{CommandList, ExecutionDevice, F32TensorView, FiniteCheck, Gelu, LinearMode},
    RopeLayout, Weight,
};
use beholdd_format::GgmlType;
use beholdd_kernel::vecops;
use beholdd_memory::{WeightAccess, WeightSource};
use encoder::VisionFeatures;
use patch::{patch_coordinates, position::taps, Image};

mod feature;
mod ops;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
mod schedule;

pub use feature::ResidentVisionFeatures;

const HEAD: usize = WIDTH / HEADS;
const AXIS: usize = HEAD / 4;
const INPUT: usize = PATCH * PATCH * patch::CHANNELS;
const TILE: usize = 512;
const SCAN: usize = 65_536;
const ADD: usize = 4096;
const CHECKER: u64 = 276;
const PARAMS: usize = 2 * MERGED_WIDTH;

/// Simultaneous logical payload limits. Device allocation rounding, source
/// caches, command metadata, transfer staging and the input RGB are separate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceVisionMemory {
    /// Encoded F16 tile reused across all patches.
    pub packed_bytes: u64,
    /// Activation arena, finite status packet and any device-resident features.
    pub tensor_bytes: u64,
    /// Largest individual projector read.
    pub source_tile_bytes: u64,
    /// Host work buffers, CPU execution snapshots and any host-returned features.
    pub host_bytes: u64,
    /// Four feature matrices, included in `host_bytes` for [`DeviceVisionPlan::memory`]
    /// or `tensor_bytes` for [`DeviceVisionPlan::resident_memory`].
    pub feature_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
struct Grid {
    width: usize,
    height: usize,
}

impl Grid {
    fn new(width: usize, height: usize) -> Result<Self> {
        memory::rgb8_bytes(width, height)?;
        Ok(Self {
            width: width / PATCH,
            height: height / PATCH,
        })
    }

    fn count(self) -> usize {
        self.width * self.height
    }
    fn elements(self) -> usize {
        self.count() * (3 * WIDTH + FFN + HEAD) + PARAMS
    }
    fn feature_len(self) -> usize {
        self.count() / (MERGE * MERGE) * PROJECTION
    }
    fn memory(self) -> DeviceVisionMemory {
        let n = self.count();
        let packed_bytes = (TILE * MERGED_WIDTH * 2) as u64;
        let feature_bytes = (4 * (1 + DEEPSTACK.len()) * self.feature_len()) as u64;
        // CPU attention snapshots the entire K/V pair, one query, one result
        // and one score row. Finite checking is a separate phase. Only
        // parameter decoding uses the persistent F32 staging buffer.
        let snapshots = (2 * n * WIDTH + 2 * WIDTH + n).max(SCAN);
        DeviceVisionMemory {
            packed_bytes,
            tensor_bytes: 4 * self.elements() as u64 + CHECKER,
            source_tile_bytes: packed_bytes,
            host_bytes: feature_bytes
                + 4 * (PARAMS + snapshots + INPUT + HEAD + 2 * AXIS) as u64
                + beholdd_backend::cpu::Cpu::MATVEC_SCRATCH_BYTES,
            feature_bytes,
        }
    }

    fn positions(self, index: usize) -> impl Iterator<Item = (usize, f32)> {
        let (x, y) = patch_coordinates(index, self.width);
        taps(y, self.height).into_iter().flat_map(move |(sy, wy)| {
            taps(x, self.width).into_iter().filter_map(move |(sx, wx)| {
                let weight = wy * wx;
                (weight != 0.).then_some((sy * (IMAGE_SIZE / PATCH) + sx, weight))
            })
        })
    }
}

/// Header-only plan for one still of a fixed size. No queue or weights are
/// touched until encode. The original projector binding pins the 352 tensors.
#[derive(Debug)]
pub struct DeviceVisionPlan<'a> {
    model: &'a Qwen3VlProjector,
    grid: Grid,
    batch_rows: bool,
}

impl Qwen3VlProjector {
    /// Admit only the paired F16 Qwen3-VL-8B image encoder.
    pub fn device_plan(&self, width: usize, height: usize) -> Result<DeviceVisionPlan<'_>> {
        ensure!(
            self.profile == Profile::Vl8,
            "recorded vision requires the F16 Qwen3-VL-8B projector"
        );
        Ok(DeviceVisionPlan {
            model: self,
            grid: Grid::new(width, height)?,
            batch_rows: false,
        })
    }
}

impl DeviceVisionPlan<'_> {
    /// Group independent F16 overwrite projections into up to four rows
    /// per submission. The second temporal filter accumulates into the
    /// first filter's output and retains the serial scaled-add path.
    #[must_use]
    pub fn with_row_batching(mut self) -> Self {
        self.batch_rows = true;
        self
    }

    /// Whether eligible patch and merger rows share a submission.
    pub fn row_batching(&self) -> bool {
        self.batch_rows
    }

    /// Identity of the language model paired with this projector.
    pub fn text_checkpoint_id(&self) -> CheckpointId {
        self.model.text_checkpoint_id()
    }

    /// Number of merged features across the image.
    pub fn grid_width(&self) -> usize {
        self.grid.width / MERGE
    }

    /// Number of merged features down the image.
    pub fn grid_height(&self) -> usize {
        self.grid.height / MERGE
    }

    /// Admission ceilings for [`Self::encode`], including host output buffers.
    pub fn memory(&self) -> DeviceVisionMemory {
        self.grid.memory()
    }

    /// Admission ceilings for [`Self::encode_resident`]. The four matrices
    /// share one allocation that outlives the encoder's temporary storage.
    pub fn resident_memory(&self) -> DeviceVisionMemory {
        let mut need = self.memory();
        need.tensor_bytes += need.feature_bytes;
        need.host_bytes -= need.feature_bytes;
        need
    }

    /// Execute both patch filters, learned positions, 27 visual blocks and
    /// four mergers. The caller must provide a device with image operations.
    pub fn encode(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        rgb: &[u8],
        limits: DeviceVisionMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<VisionFeatures> {
        control()?;
        let image = self.admit(device, source, rgb, limits, self.memory())?;
        let len = self.grid.feature_len();
        let mut merged = Vec::new();
        let mut deepstack = std::array::from_fn(|_| Vec::new());
        self.execute(device, source, &image, control, |run, slot| {
            let out = run.arena.out.view(0, len)?;
            run.merge(slot, &out)?;
            let dst = match slot {
                Some(i) => &mut deepstack[i],
                None => &mut merged,
            };
            *dst = run.read_features(&out)?;
            Ok(())
        })?;
        ensure!(
            merged.len() == len && deepstack.iter().all(|x| x.len() == len),
            "incomplete recorded features"
        );
        Ok(VisionFeatures::from_device(
            self.text_checkpoint_id(),
            self.grid_width(),
            self.grid_height(),
            merged,
            deepstack,
        ))
    }

    /// Encode on a single vision and text queue. The four projections write
    /// directly into their final views and remain private until all checks pass.
    /// Native HAG callers need the combined multimodal profile and its budgets.
    /// The standalone vision queue and schedule cover [`Self::encode`] only.
    pub fn encode_resident(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        rgb: &[u8],
        limits: DeviceVisionMemory,
        control: &mut dyn FnMut() -> Result<()>,
    ) -> Result<ResidentVisionFeatures> {
        control()?;
        let image = self.admit(device, source, rgb, limits, self.resident_memory())?;
        ensure!(
            [12, 13, 14, 23]
                .into_iter()
                .all(|kind| device.supports(GgmlType(kind))),
            "recorded resident vision requires a combined vision and text device"
        );
        // The long-lived output must precede checker and arena so their
        // release leaves one contiguous region for decoder scratch.
        let features = ResidentVisionFeatures::allocate(
            device,
            self.text_checkpoint_id(),
            self.grid_width(),
            self.grid_height(),
            PROJECTION,
        )?;
        control()?;
        self.execute(device, source, &image, control, |run, slot| {
            let out = match slot {
                Some(i) => &features.deepstack()[i],
                None => features.merged(),
            };
            run.merge(slot, out)
        })?;
        Ok(features)
    }

    fn admit<'a>(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        rgb: &'a [u8],
        limits: DeviceVisionMemory,
        need: DeviceVisionMemory,
    ) -> Result<Image<'a>> {
        let grid = self.grid;
        let image = Image::new(grid.width * PATCH, grid.height * PATCH, rgb)?;
        ensure!(
            source.checkpoint_id() == self.model.checkpoint_id(),
            "vision source checkpoint mismatch"
        );
        ensure!(
            need.packed_bytes <= limits.packed_bytes
                && need.tensor_bytes <= limits.tensor_bytes
                && need.source_tile_bytes <= limits.source_tile_bytes
                && need.host_bytes <= limits.host_bytes
                && need.feature_bytes <= limits.feature_bytes,
            "recorded vision exceeds limits: need {need:?}"
        );
        let spec = device
            .finite_check_spec()
            .context("recorded vision requires device finite checks")?;
        ensure!(
            device.supports(GgmlType(F16))
                && spec.resident_tensor_bytes <= CHECKER
                && spec.max_elements >= SCAN
                && spec.host_scratch_bytes <= 4 * SCAN as u64,
            "device cannot execute the recorded F16 vision graph"
        );
        Ok(image)
    }

    fn execute(
        &self,
        device: &dyn ExecutionDevice,
        source: &dyn WeightSource,
        image: &Image<'_>,
        control: &mut dyn FnMut() -> Result<()>,
        mut project: impl FnMut(&mut Run<'_, '_>, Option<usize>) -> Result<()>,
    ) -> Result<()> {
        let grid = self.grid;
        let checker = device.prepare_finite_check()?;
        control()?;
        let arena = Arena::new(grid, device)?;
        let mut staging = Vec::new();
        staging.try_reserve_exact(PARAMS)?;
        staging.resize(PARAMS, 0.);
        let mut run = Run {
            model: self.model,
            device,
            source,
            control,
            checker,
            staging,
            batch_rows: self.batch_rows,
            grid,
            arena: &arena,
        };
        run.patches(image)?;
        let mut completed = 0;
        for i in 0..LAYERS {
            run.block(i)
                .with_context(|| format!("recorded image block {i}"))?;
            if DEEPSTACK.get(completed) == Some(&i) {
                project(&mut run, Some(completed))?;
                completed += 1;
            }
        }
        ensure!(
            completed == DEEPSTACK.len(),
            "incomplete recorded DeepStack features"
        );
        project(&mut run, None)?;
        (run.control)()
    }
}

struct Arena {
    hidden: F32TensorView,
    norm: F32TensorView,
    out: F32TensorView,
    wide: F32TensorView,
    rope: F32TensorView,
    params: F32TensorView,
}

impl Arena {
    fn new(grid: Grid, device: &dyn ExecutionDevice) -> Result<Self> {
        let storage = device.allocate_f32(grid.elements())?.full_view();
        let n = grid.count();
        let mut offset = 0;
        let mut take = |len| -> Result<F32TensorView> {
            let view = storage.view(offset, len)?;
            offset += len;
            Ok(view)
        };
        let arena = Self {
            hidden: take(n * WIDTH)?,
            norm: take(n * WIDTH)?,
            out: take(n * WIDTH)?,
            wide: take(n * FFN)?,
            rope: take(n * HEAD)?,
            params: take(PARAMS)?,
        };
        ensure!(
            offset == storage.len(),
            "recorded vision arena length mismatch"
        );
        Ok(arena)
    }
}

struct Run<'a, 'c> {
    model: &'a Qwen3VlProjector,
    device: &'a dyn ExecutionDevice,
    source: &'a dyn WeightSource,
    control: &'c mut dyn FnMut() -> Result<()>,
    checker: FiniteCheck,
    staging: Vec<f32>,
    batch_rows: bool,
    grid: Grid,
    arena: &'a Arena,
}

impl Run<'_, '_> {
    fn patches(&mut self, image: &Image<'_>) -> Result<()> {
        let a = self.arena;
        let n = self.grid.count();
        let rgb = a.wide.view(0, n * INPUT)?;
        let frequencies: [f64; AXIS] =
            std::array::from_fn(|i| 10000.0f64.powf(-(i as f64) / AXIS as f64));
        let mut patch = [0.; INPUT];
        let mut angles = [0.; HEAD];
        for i in 0..n {
            (self.control)()?;
            image.fill_patch(i, &mut patch);
            self.device
                .write_f32(&rgb.view(i * INPUT, INPUT)?, &patch)?;
            let (x, y) = patch_coordinates(i, self.grid.width);
            let (cos, sin) = angles.split_at_mut(2 * AXIS);
            vecops::rope_at(&frequencies, y, &mut cos[..AXIS], &mut sin[..AXIS]);
            vecops::rope_at(&frequencies, x, &mut cos[AXIS..], &mut sin[AXIS..]);
            self.device
                .write_f32(&a.rope.view(i * HEAD, HEAD)?, &angles)?;
        }
        self.matrix(
            &self.model.patch_weights[0],
            0,
            INPUT,
            WIDTH,
            &rgb,
            &a.hidden,
            LinearMode::Overwrite,
        )?;
        self.matrix(
            &self.model.patch_weights[1],
            0,
            INPUT,
            WIDTH,
            &rgb,
            &a.hidden,
            LinearMode::ScaledAdd { scale: 1. },
        )?;
        let row = a.params.view(0, WIDTH)?;
        self.vector(&self.model.patch_bias, 0, &row, WeightAccess::Cyclic)?;
        self.add_rows(&a.hidden, &row)?;
        self.check(&a.hidden)?;
        // Accumulate the learned offset separately, preserving CPU operation
        // order and touching only table rows with nonzero interpolation weight.
        let offset = a.params.view(WIDTH, WIDTH)?;
        for i in 0..n {
            self.fill(&offset, 0.)?;
            for (idx, weight) in self.grid.positions(i) {
                self.vector(
                    &self.model.position_embedding,
                    idx * WIDTH,
                    &row,
                    WeightAccess::Demand,
                )?;
                self.add(&offset, &row, weight)?;
            }
            self.add(&a.hidden.view(i * WIDTH, WIDTH)?, &offset, 1.)?;
        }
        self.check(&a.hidden)
    }

    fn block(&mut self, index: usize) -> Result<()> {
        let a = self.arena;
        let n = self.grid.count();
        let name = format!("v.blk.{index}");
        self.norm(&format!("{name}.ln1"), &a.hidden, &a.norm, WIDTH)?;
        let all = a.wide.view(0, 3 * n * WIDTH)?;
        let q = all.view(0, n * WIDTH)?;
        let k = all.view(n * WIDTH, n * WIDTH)?;
        let v = all.view(2 * n * WIDTH, n * WIDTH)?;
        // The GGUF stores consecutive Q/K/V output rows. Stream them as
        // three disjoint ranges to avoid a layout conversion after projection.
        let stem = format!("{name}.attn_qkv");
        let bias = a.params.view(0, 3 * WIDTH)?;
        self.vector(
            self.tensor(&format!("{stem}.bias"))?,
            0,
            &bias,
            WeightAccess::Cyclic,
        )?;
        for (part, dst) in [&q, &k, &v].into_iter().enumerate() {
            self.matrix(
                self.tensor(&format!("{stem}.weight"))?,
                part * WIDTH,
                WIDTH,
                WIDTH,
                &a.norm,
                dst,
                LinearMode::Overwrite,
            )?;
            self.add_rows(dst, &bias.view(part * WIDTH, WIDTH)?)?;
        }
        self.check(&all)?;
        for i in 0..n {
            let cos = a.rope.view(i * HEAD, HEAD / 2)?;
            let sin = a.rope.view(i * HEAD + HEAD / 2, HEAD / 2)?;
            let mut commands = CommandList::new();
            for part in [&q, &k] {
                for h in 0..HEADS {
                    commands.rope(
                        &part.view(i * WIDTH + h * HEAD, HEAD)?,
                        &cos,
                        &sin,
                        RopeLayout::SplitHalf,
                        false,
                    )?;
                }
            }
            self.submit(commands)?;
        }
        self.check(&all.view(0, 2 * n * WIDTH)?)?;
        self.fill(&a.norm, f32::NAN)?;
        for i in 0..n {
            let mut commands = CommandList::new();
            commands.image_attention(
                &a.norm.view(i * WIDTH, WIDTH)?,
                &q.view(i * WIDTH, WIDTH)?,
                &k,
                &v,
                HEADS,
            )?;
            self.submit(commands)?;
        }
        self.check(&a.norm)?;
        self.linear(&format!("{name}.attn_out"), &a.norm, &a.out, WIDTH, WIDTH)?;
        self.add(&a.hidden, &a.out, 1.)?;
        self.check(&a.hidden)?;
        self.norm(&format!("{name}.ln2"), &a.hidden, &a.norm, WIDTH)?;
        self.linear(&format!("{name}.ffn_up"), &a.norm, &a.wide, WIDTH, FFN)?;
        self.gelu(&a.wide, FFN, Gelu::Tanh)?;
        self.linear(&format!("{name}.ffn_down"), &a.wide, &a.out, FFN, WIDTH)?;
        self.add(&a.hidden, &a.out, 1.)?;
        self.check(&a.hidden)
    }

    fn merge(&mut self, slot: Option<usize>, out: &F32TensorView) -> Result<()> {
        let a = self.arena;
        let layer = slot.map(|i| DEEPSTACK[i]);
        let (norm, width, first, second) = match layer {
            Some(i) => (
                format!("v.deepstack.{i}.norm"),
                MERGED_WIDTH,
                format!("v.deepstack.{i}.fc1"),
                format!("v.deepstack.{i}.fc2"),
            ),
            None => ("v.post_ln".into(), WIDTH, "mm.0".into(), "mm.2".into()),
        };
        self.norm(&norm, &a.hidden, &a.norm, width)?;
        let up = a.wide.view(0, a.norm.len())?;
        self.linear(&first, &a.norm, &up, MERGED_WIDTH, MERGED_WIDTH)?;
        self.gelu(&up, MERGED_WIDTH, Gelu::Gaussian)?;
        self.linear(&second, &up, out, MERGED_WIDTH, PROJECTION)
    }

    fn read_features(&mut self, out: &F32TensorView) -> Result<Vec<f32>> {
        let mut result = Vec::new();
        result.try_reserve_exact(out.len())?;
        result.resize(out.len(), f32::NAN);
        for (i, row) in result.chunks_exact_mut(PROJECTION).enumerate() {
            (self.control)()?;
            self.device
                .read_f32_scratch(&out.view(i * PROJECTION, PROJECTION)?, row)?;
            ensure!(
                row.iter().all(|v| v.is_finite()),
                "nonfinite recorded vision feature"
            );
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use beholdd_backend::execution::CpuExecutionDevice;

    #[test]
    fn merge_order_and_aligned_corners_survive_rectangular_grids() -> Result<()> {
        for (width, height) in [(0, 32), (16, 32), (32, 48), (800, 768), (32, usize::MAX)] {
            assert!(Grid::new(width, height).is_err());
        }
        let grid = Grid::new(32, 32)?;
        assert_eq!(
            (0..4).flat_map(|i| grid.positions(i)).collect::<Vec<_>>(),
            [(0, 1.), (47, 1.), (2256, 1.), (2303, 1.)]
        );
        for (width, height) in [(64, 96), (96, 64), (768, 768)] {
            let grid = Grid::new(width, height)?;
            for i in 0..grid.count() {
                let mut total = 0.;
                let (x, y) = patch_coordinates(i, grid.width);
                let mut point = [0., 0.];
                for (index, weight) in grid.positions(i) {
                    assert!(index < 48 * 48 && (0.0..=1.).contains(&weight) && weight > 0.);
                    point[0] += (index % 48) as f32 * weight;
                    point[1] += (index / 48) as f32 * weight;
                    total += weight;
                }
                assert!((total - 1.).abs() < 1e-6);
                assert!((point[0] - (x * 47) as f32 / (grid.width - 1) as f32).abs() < 1e-5);
                assert!((point[1] - (y * 47) as f32 / (grid.height - 1) as f32).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn attention_and_feed_forward_share_only_dead_scratch() -> Result<()> {
        let grid = Grid::new(64, 64)?;
        let a = Arena::new(grid, &CpuExecutionDevice::new())?;
        let views = [&a.hidden, &a.norm, &a.out, &a.wide, &a.rope, &a.params];
        assert_eq!(
            views.iter().map(|v| v.len()).sum::<usize>(),
            grid.elements()
        );
        for (i, x) in views.iter().enumerate() {
            for y in &views[i + 1..] {
                assert!(!x.overlaps(y));
            }
        }
        assert!(a.wide.len() >= 3 * a.hidden.len());
        assert_eq!(a.norm.len(), 4 * MERGED_WIDTH);
        assert_eq!(a.params.len(), 2 * MERGED_WIDTH);
        let memory = grid.memory();
        assert_eq!(memory.tensor_bytes, 538_388);
        assert_eq!(memory.feature_bytes, 262_144);
        assert_eq!(
            memory.host_bytes,
            memory.feature_bytes
                + 4 * (2 * MERGED_WIDTH + SCAN + INPUT + HEAD + 2 * AXIS) as u64
                + beholdd_backend::cpu::Cpu::MATVEC_SCRATCH_BYTES
        );
        assert_eq!(memory.packed_bytes, 4_718_592);
        assert_eq!(memory.source_tile_bytes, memory.packed_bytes);
        let large = Grid::new(768, 768)?.memory();
        assert!(large.host_bytes >= large.feature_bytes + (2 * 48 * 48 * WIDTH * 4) as u64);
        assert_eq!(large.tensor_bytes, 72_216_852);
        Ok(())
    }
}
