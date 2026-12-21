//! Native Qwen3-VL and Qwen3.6 still-image encoder with profile-specific mergers.
//!
//! The encoder retains one encoded linear matrix at a time. It never builds a
//! full attention matrix or converts a matrix to a second, expanded format.
//! The source owns any additional weight caching.

use anyhow::{ensure, Context, Result};
use beholdd_backend::{Device, RopeLayout, Weight};
use beholdd_format::{CheckpointId, GgmlType};
use beholdd_kernel::vecops;
use beholdd_memory::{ResidentWeight, WeightAccess, WeightSource};

use super::{
    patch::patch_coordinates, Qwen3VlProjector, EPSILON, F32, FFN, HEADS, IMAGE_SIZE, LAYERS,
    MERGE, MERGED_WIDTH, PATCH, WIDTH,
};

const HEAD: usize = WIDTH / HEADS;
const AXIS: usize = HEAD / 4;
const QKV: usize = 3 * WIDTH;
const GRID_LIMIT: usize = IMAGE_SIZE / PATCH;
const MAX_PATCHES: usize = GRID_LIMIT * GRID_LIMIT;

type Control<'a> = dyn FnMut() -> Result<()> + Send + 'a;

/// The final image embeddings and the three earlier features for the text
/// decoder. Each slice is row-major with one 4,096-element row per 2×2 group.
#[derive(Debug)]
pub struct VisionFeatures {
    text_checkpoint_id: CheckpointId,
    width: usize,
    height: usize,
    merged: Vec<f32>,
    deepstack: [Vec<f32>; 3],
}

impl VisionFeatures {
    pub(super) fn from_device(
        text_checkpoint_id: CheckpointId,
        width: usize,
        height: usize,
        merged: Vec<f32>,
        deepstack: [Vec<f32>; 3],
    ) -> Self {
        Self {
            text_checkpoint_id,
            width,
            height,
            merged,
            deepstack,
        }
    }

    /// Identity of the language model paired with the visual encoder at bind time.
    pub fn text_checkpoint_id(&self) -> CheckpointId {
        self.text_checkpoint_id
    }

    /// Number of merged features across the image.
    pub fn grid_width(&self) -> usize {
        self.width
    }

    /// Number of merged features down the image.
    pub fn grid_height(&self) -> usize {
        self.height
    }

    /// Final merger output in raster order.
    pub fn merged(&self) -> &[f32] {
        &self.merged
    }

    /// Merger outputs after encoder blocks 8, 16 and 24, in that order.
    pub fn deepstack(&self) -> &[Vec<f32>; 3] {
        &self.deepstack
    }
}

impl Qwen3VlProjector {
    /// Encode one tightly packed RGB8 still in the same dimensions and
    /// orientation accepted by [`Self::project_rgb8`]. No resizing or padding
    /// is performed. A failed or cancelled operation returns no features.
    pub fn encode_rgb8(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut Control<'_>,
    ) -> Result<VisionFeatures> {
        self.encode_rgb8_observed(device, source, width, height, rgb, control, |_, _| Ok(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_rgb8_observed(
        &self,
        device: &dyn Device,
        source: &dyn WeightSource,
        width: usize,
        height: usize,
        rgb: &[u8],
        control: &mut Control<'_>,
        mut observe: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<VisionFeatures> {
        ensure!(
            source.checkpoint_id() == self.checkpoint_id(),
            "vision encoder source belongs to another checkpoint"
        );
        ensure!(
            device.supports(GgmlType(self.profile.linear())) && device.supports(GgmlType(F32)),
            "device does not support the visual encoder weight types"
        );
        let patches = self.embed_rgb8(device, source, width, height, rgb, control)?;
        let (w, h) = (patches.grid_width(), patches.grid_height());
        let mut hidden = patches.into_values();
        let count = grid_size(w, h)?;
        ensure!(hidden.len() == count * WIDTH, "invalid embedded patch grid");
        let mut encoder = Encoder {
            projector: self,
            device,
            source,
            control,
        };
        let mut deepstack = std::array::from_fn(|_| Vec::new());
        for layer in 0..LAYERS {
            encoder
                .block(layer, &mut hidden, w, h)
                .with_context(|| format!("encoding vision block {layer}"))?;
            observe(layer, &hidden).with_context(|| format!("observing vision block {layer}"))?;
            if let Some(slot) = self.profile.taps().iter().position(|&index| index == layer) {
                deepstack[slot] = encoder.merge(&hidden, Some(layer))?;
            }
        }
        let merged = encoder.merge(&hidden, None)?;
        let expected = count / (MERGE * MERGE) * self.profile.projection();
        ensure!(
            merged.len() == expected
                && deepstack
                    .iter()
                    .take(self.profile.taps().len())
                    .all(|rows| rows.len() == expected),
            "incomplete visual features"
        );
        (encoder.control)()?;
        Ok(VisionFeatures {
            text_checkpoint_id: self.text_checkpoint_id(),
            width: w / MERGE,
            height: h / MERGE,
            merged,
            deepstack,
        })
    }
}

// All transient state belongs to one call. The bound model remains immutable.
struct Encoder<'a, 'c> {
    projector: &'a Qwen3VlProjector,
    device: &'a dyn Device,
    source: &'a dyn WeightSource,
    control: &'a mut Control<'c>,
}

impl Encoder<'_, '_> {
    fn load(&mut self, name: &str, kind: u32, dims: &[u64]) -> Result<ResidentWeight> {
        let tensor = self
            .projector
            .encoder
            .get(name)
            .with_context(|| format!("unbound vision tensor {name}"))?;
        ensure!(
            tensor.kind().0 == kind && tensor.dims() == dims,
            "incorrect vision tensor layout for {name}"
        );
        (self.control)()?;
        let range = tensor.locator().whole_range();
        let weight = self
            .source
            .load_range(&range, WeightAccess::Cyclic)
            .with_context(|| format!("loading vision tensor {name}"))?;
        ensure!(
            weight.bytes().len() as u64 == tensor.nbytes(),
            "unexpected encoded length for {name}"
        );
        Ok(weight)
    }

    fn vector(&mut self, name: &str, width: usize) -> Result<Vec<f32>> {
        let bytes = self.load(name, F32, &[width as u64])?;
        let mut values = buffer(1, width)?;
        self.device.dequantize(
            &mut values,
            &Weight {
                kind: GgmlType(F32),
                bytes: bytes.bytes(),
                rows: 1,
                cols: width,
            },
        )?;
        finite(&values, name)?;
        Ok(values)
    }

    fn norm(&mut self, name: &str, input: &[f32], width: usize) -> Result<Vec<f32>> {
        let scale = self.vector(&format!("{name}.weight"), width)?;
        let bias = self.vector(&format!("{name}.bias"), width)?;
        layer_norm(input, &scale, &bias, self.control)
    }

    fn linear(&mut self, name: &str, input: &[f32], cols: usize, rows: usize) -> Result<Vec<f32>> {
        let count = row_count(input, cols)?;
        let bias = self.vector(&format!("{name}.bias"), rows)?;
        let kind = self.projector.profile.linear();
        let bytes = self.load(&format!("{name}.weight"), kind, &[cols as u64, rows as u64])?;
        let weight = Weight {
            kind: GgmlType(kind),
            bytes: bytes.bytes(),
            rows,
            cols,
        };
        let mut output = buffer(count, rows)?;
        for (x, y) in input.chunks_exact(cols).zip(output.chunks_exact_mut(rows)) {
            (self.control)()?;
            self.device.matvec(y, x, &weight)?;
            self.device.add_in_place(y, &bias)?;
            finite(y, name)?;
        }
        Ok(output)
    }

    fn block(
        &mut self,
        index: usize,
        hidden: &mut [f32],
        width: usize,
        height: usize,
    ) -> Result<()> {
        let block = format!("v.blk.{index}");
        {
            let input = self.norm(&format!("{block}.ln1"), hidden, WIDTH)?;
            let mut qkv = self.linear(&format!("{block}.attn_qkv"), &input, WIDTH, QKV)?;
            drop(input);
            rotate(self.device, &mut qkv, width, height, self.control)?;
            let attended = attention(self.device, &qkv, self.control)?;
            drop(qkv);
            let projection = self.linear(&format!("{block}.attn_out"), &attended, WIDTH, WIDTH)?;
            self.device.add_in_place(hidden, &projection)?;
            finite(hidden, "vision attention residual")?;
        }
        let input = self.norm(&format!("{block}.ln2"), hidden, WIDTH)?;
        let mut up = self.linear(&format!("{block}.ffn_up"), &input, WIDTH, FFN)?;
        drop(input);
        activate(&mut up, FFN, tanh_gelu, self.control)?;
        let down = self.linear(&format!("{block}.ffn_down"), &up, FFN, WIDTH)?;
        self.device.add_in_place(hidden, &down)?;
        finite(hidden, "vision MLP residual")
    }

    fn merge(&mut self, hidden: &[f32], layer: Option<usize>) -> Result<Vec<f32>> {
        // DeepStack centers and scales a whole 2×2 group. Only the last
        // merger normalizes each patch separately before concatenation.
        let (normalized, first, second) = if let Some(index) = layer {
            let stem = format!("v.deepstack.{index}");
            (
                self.norm(&format!("{stem}.norm"), hidden, MERGED_WIDTH)?,
                format!("{stem}.fc1"),
                format!("{stem}.fc2"),
            )
        } else {
            (
                self.norm("v.post_ln", hidden, WIDTH)?,
                "mm.0".into(),
                "mm.2".into(),
            )
        };
        let mut up = self.linear(&first, &normalized, MERGED_WIDTH, MERGED_WIDTH)?;
        drop(normalized);
        activate(&mut up, MERGED_WIDTH, gaussian_gelu, self.control)?;
        self.linear(
            &second,
            &up,
            MERGED_WIDTH,
            self.projector.profile.projection(),
        )
    }
}

fn finite(values: &[f32], stage: &str) -> Result<()> {
    ensure!(values.iter().all(|x| x.is_finite()), "nonfinite {stage}");
    Ok(())
}

fn grid_size(width: usize, height: usize) -> Result<usize> {
    ensure!(
        [width, height]
            .into_iter()
            .all(|n| (MERGE..=GRID_LIMIT).contains(&n) && n.is_multiple_of(MERGE)),
        "invalid vision patch grid"
    );
    Ok(width * height)
}

fn row_count(input: &[f32], width: usize) -> Result<usize> {
    ensure!(
        (1..=MERGED_WIDTH).contains(&width)
            && input.len().is_multiple_of(width)
            && (1..=MAX_PATCHES).contains(&(input.len() / width)),
        "invalid vision matrix shape"
    );
    Ok(input.len() / width)
}

fn buffer(rows: usize, cols: usize) -> Result<Vec<f32>> {
    ensure!(
        (1..=MAX_PATCHES).contains(&rows) && (1..=MERGED_WIDTH).contains(&cols),
        "vision buffer exceeds the bound geometry"
    );
    let len = rows
        .checked_mul(cols)
        .context("vision buffer length overflow")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .context("allocating vision buffer")?;
    values.resize(len, 0.0);
    Ok(values)
}

fn layer_norm(
    input: &[f32],
    scale: &[f32],
    bias: &[f32],
    control: &mut Control<'_>,
) -> Result<Vec<f32>> {
    let width = scale.len();
    ensure!(bias.len() == width, "vision LayerNorm bias width mismatch");
    let mut output = buffer(row_count(input, width)?, width)?;
    for (row, out) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        control()?;
        let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / width as f64;
        let variance = row
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / width as f64;
        let inv = (variance + f64::from(EPSILON)).sqrt().recip();
        for i in 0..width {
            out[i] = ((f64::from(row[i]) - mean) * inv) as f32 * scale[i] + bias[i];
        }
        finite(out, "vision LayerNorm")?;
    }
    Ok(output)
}

fn activate(
    values: &mut [f32],
    width: usize,
    gelu: fn(f32) -> f32,
    control: &mut Control<'_>,
) -> Result<()> {
    row_count(values, width)?;
    for row in values.chunks_exact_mut(width) {
        control()?;
        for x in row.iter_mut() {
            *x = gelu(*x);
        }
        finite(row, "vision GELU")?;
    }
    Ok(())
}

// Encoder MLPs use the tanh approximation, while all four patch mergers
// use the Gaussian CDF. Conflating these changes the projected features.
fn tanh_gelu(x: f32) -> f32 {
    let z = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + (z * (x + 0.044715 * x * x * x)).tanh())
}

fn gaussian_gelu(x: f32) -> f32 {
    // For |x| >= 8, replacing the tail by zero costs less than 6e-15
    // absolute error in GELU. Within that interval evaluate Phi(x)-1/2
    // as the normal density times x + x^3/3 + x^5/(3*5) + ... . The
    // terms have one sign, with a bounded recurrence and no factorials.
    if x.abs() >= 8.0 {
        return x.max(0.0);
    }
    let x = f64::from(x);
    let mut term = x;
    let mut sum = x;
    for k in 1..=128 {
        term *= x * x / f64::from(2 * k + 1);
        sum += term;
        if term.abs() <= f64::EPSILON * sum.abs() {
            break;
        }
    }
    let density = (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt();
    (x * (0.5 + sum * density)) as f32
}

fn rotate(
    device: &dyn Device,
    qkv: &mut [f32],
    width: usize,
    height: usize,
    control: &mut Control<'_>,
) -> Result<()> {
    ensure!(
        qkv.len() == grid_size(width, height)? * QKV,
        "incorrect spatial QKV shape"
    );
    // Each 72-wide head has 36 split-half pairs, with independent
    // frequencies for the first 18 (height) and last 18 (width).
    let frequencies: [f64; AXIS] =
        std::array::from_fn(|i| 10000.0_f64.powf(-(i as f64) / AXIS as f64));
    let mut cos = [0.0; 2 * AXIS];
    let mut sin = [0.0; 2 * AXIS];
    for (index, row) in qkv.chunks_exact_mut(QKV).enumerate() {
        control()?;
        let (x, y) = patch_coordinates(index, width);
        vecops::rope_at(&frequencies, y, &mut cos[..AXIS], &mut sin[..AXIS]);
        vecops::rope_at(&frequencies, x, &mut cos[AXIS..], &mut sin[AXIS..]);
        for head in row[..2 * WIDTH].chunks_exact_mut(HEAD) {
            device.rope(head, &cos, &sin, RopeLayout::SplitHalf, false)?;
        }
        finite(row, "vision rotary projection")?;
    }
    Ok(())
}

// Every patch attends to every patch of this still, including later patches.
// Iterate queries and heads while retaining only one row of scores.
fn attention(device: &dyn Device, qkv: &[f32], control: &mut Control<'_>) -> Result<Vec<f32>> {
    let count = row_count(qkv, QKV)?;
    let mut output = buffer(count, WIDTH)?;
    let mut scores = buffer(count, 1)?;
    let scale = (HEAD as f32).sqrt().recip();
    for (query, out) in qkv.chunks_exact(QKV).zip(output.chunks_exact_mut(WIDTH)) {
        for (head, dst) in out.chunks_exact_mut(HEAD).enumerate() {
            control()?;
            let start = head * HEAD;
            let q = &query[start..start + HEAD];
            for (score, row) in scores.iter_mut().zip(qkv.chunks_exact(QKV)) {
                let key = &row[WIDTH + start..WIDTH + start + HEAD];
                *score = q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            // Device softmax permits masked infinities, which never occur in
            // bidirectional still-image attention.
            finite(&scores, "vision attention score")?;
            device.softmax(&mut scores)?;
            for (&probability, row) in scores.iter().zip(qkv.chunks_exact(QKV)) {
                let value = &row[2 * WIDTH + start..2 * WIDTH + start + HEAD];
                for (acc, v) in dst.iter_mut().zip(value) {
                    *acc += probability * v;
                }
            }
        }
        finite(out, "vision attention output")?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::super::PROJECTION;
    use super::*;
    use beholdd_backend::cpu::Cpu;

    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_VL_MODEL pointing to the 8B language GGUF"]
    fn real_qwen3vl_image_admission_and_cancellation_precede_weight_reads() -> Result<()> {
        use beholdd_format::{Gguf, WeightRange};
        use beholdd_memory::WeightRequest;

        struct MetadataOnly(CheckpointId);
        impl WeightSource for MetadataOnly {
            fn checkpoint_id(&self) -> CheckpointId {
                self.0
            }

            fn load_range(&self, _: &WeightRange, _: WeightAccess) -> Result<ResidentWeight> {
                panic!("image admission must not load weights")
            }

            fn prefetch_phase(&self, _: &[WeightRequest]) -> Result<()> {
                panic!("image admission must not prefetch weights")
            }
        }

        let path = std::env::var_os("BEHOLDD_QWEN3_VL_MODEL")
            .context("set BEHOLDD_QWEN3_VL_MODEL to the 8B language GGUF")?;
        let text = Gguf::open(&path)?;
        let model = crate::QwenModel::load(&text)?;
        let cpu = Cpu::new();
        let source = MetadataOnly(text.checkpoint_id());
        let mut features = VisionFeatures {
            text_checkpoint_id: text.checkpoint_id(),
            width: 1,
            height: 1,
            merged: vec![0.0; PROJECTION],
            deepstack: std::array::from_fn(|_| vec![0.0; PROJECTION]),
        };
        let prompt = [151_652, 151_655, 151_653, 9707];
        // Zero steps still run admission, so a valid image span must be
        // accepted here and rejected by the ordinary text-only entry point.
        let admitted = model.greedy_decode_image(&cpu, &source, &prompt, &features, 0)?;
        assert_eq!(admitted.tokens, prompt);
        assert!(admitted.generated.is_empty() && admitted.step_logits.is_empty());
        let plain = model
            .greedy_decode(&cpu, &source, &prompt, 0, false)
            .unwrap_err();
        assert!(plain.to_string().contains("visual tokens"));

        let cancelled = model
            .generate_image_greedy_controlled(
                &cpu,
                &source,
                &prompt,
                &features,
                1,
                &[],
                || anyhow::bail!("cancel image prefill"),
                |_| panic!("cancelled prefill must not emit a token"),
            )
            .unwrap_err();
        assert_eq!(cancelled.root_cause().to_string(), "cancel image prefill");

        let invalid = |rows: &VisionFeatures| {
            model
                .greedy_decode_image(&cpu, &source, &prompt, rows, 1)
                .unwrap_err()
        };
        features.width = 2;
        assert!(invalid(&features).to_string().contains("image span"));
        features.width = 1;
        features.deepstack[2].pop();
        assert!(invalid(&features).to_string().contains("feature shape"));
        features.deepstack[2].push(0.0);

        // Opening the same path again produces a different locator identity.
        let other = MetadataOnly(Gguf::open(&path)?.checkpoint_id());
        assert_ne!(source.0, other.0);
        let wrong_source = model
            .greedy_decode_image(&cpu, &other, &prompt, &features, 1)
            .unwrap_err();
        assert!(wrong_source.to_string().contains("weight source"));
        features.text_checkpoint_id = other.0;
        assert!(invalid(&features).to_string().contains("paired Qwen3-VL"));
        Ok(())
    }

    #[test]
    fn rotary_uses_merge_order_axial_frequencies_and_split_halves() -> Result<()> {
        // A 4×2 grid in 2×2 groups. The fifth patch is at (2,0), not (0,1).
        let mut qkv = vec![0.0; 8 * QKV];
        for row in qkv.chunks_exact_mut(QKV) {
            row[0] = 1.0;
            row[AXIS] = 1.0;
            row[WIDTH + HEAD + AXIS + 9] = 1.0;
            row[2 * WIDTH] = 7.0;
        }
        rotate(&Cpu::new(), &mut qkv, 4, 2, &mut || Ok(()))?;
        for (row, (x, y)) in qkv.chunks_exact(QKV).zip([
            (0.0_f32, 0.0_f32),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 0.0),
            (3.0, 0.0),
            (2.0, 1.0),
            (3.0, 1.0),
        ]) {
            for (index, angle) in [(0, y), (AXIS, x), (WIDTH + HEAD + AXIS + 9, x / 100.0)] {
                assert!((row[index] - angle.cos()).abs() < 1e-6);
                assert!((row[index + HEAD / 2] - angle.sin()).abs() < 1e-6);
            }
            assert_eq!(row[2 * WIDTH], 7.0);
        }
        Ok(())
    }

    #[test]
    fn attention_sees_future_patches_and_scales_heads_independently() -> Result<()> {
        let mut qkv = vec![0.0; 2 * QKV];
        // First head's query 0 gets logits [0, ln(3)]. All other heads
        // and the second query have zero logits and take a simple mean.
        qkv[0] = (HEAD as f32).sqrt();
        qkv[QKV + WIDTH] = 3.0_f32.ln();
        qkv[2 * WIDTH] = 2.0;
        qkv[QKV + 2 * WIDTH] = 10.0;
        qkv[2 * WIDTH + HEAD] = -1.0;
        qkv[QKV + 2 * WIDTH + HEAD] = 5.0;
        let out = attention(&Cpu::new(), &qkv, &mut || Ok(()))?;
        assert!((out[0] - 8.0).abs() < 1e-5);
        assert_eq!(out[WIDTH], 6.0);
        assert_eq!(out[HEAD], 2.0);
        assert_eq!(out[WIDTH + HEAD], 2.0);
        qkv[0] = f32::INFINITY;
        assert!(attention(&Cpu::new(), &qkv, &mut || Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn normalization_uses_per_row_population_variance_and_affine_bias() -> Result<()> {
        let result = layer_norm(
            &[2.0, 4.0, 9.0, 9.0],
            &[2.0, 3.0],
            &[1.0, -2.0],
            &mut || Ok(()),
        )?;
        let inv = (1.0 + EPSILON).sqrt().recip();
        assert!((result[0] - (1.0 - 2.0 * inv)).abs() < 1e-6);
        assert!((result[1] - (3.0 * inv - 2.0)).abs() < 1e-6);
        assert_eq!(&result[2..], [1.0, -2.0]);
        assert!(layer_norm(&[0.0], &[1.0], &[], &mut || Ok(())).is_err());
        assert!(layer_norm(&[f32::NAN], &[1.0], &[0.0], &mut || Ok(())).is_err());
        Ok(())
    }

    #[test]
    fn mergers_use_a_different_gelu_from_the_block_mlp() {
        for (x, y) in [
            (-4.0, -0.00012668496),
            (-1.0, -0.15865526),
            (0.0, 0.0),
            (1.0, 0.8413448),
            (6.0, 6.0),
            (16.0, 16.0),
        ] {
            assert!((gaussian_gelu(x) - y).abs() < 1e-7);
        }
        assert!((tanh_gelu(1.0) - 0.841192).abs() < 1e-6);
    }

    #[test]
    fn invalid_shapes_are_refused_before_indexing_or_allocating() {
        assert_eq!(grid_size(48, 48).unwrap(), 2304);
        for (w, h) in [(0, 2), (2, 3), (50, 2), (2, usize::MAX)] {
            assert!(grid_size(w, h).is_err());
        }
        assert!(buffer(usize::MAX, 2).is_err());
        assert!(buffer(1, MERGED_WIDTH + 1).is_err());
        assert!(row_count(&[], 0).is_err());
        assert!(row_count(&[0.0], 2).is_err());
        assert!(rotate(&Cpu::new(), &mut [0.0], 2, 2, &mut || panic!()).is_err());
        assert!(attention(&Cpu::new(), &[0.0], &mut || panic!()).is_err());
    }

    #[test]
    fn interruption_stops_partial_attention_and_row_transforms() {
        let qkv = vec![0.0; 4 * QKV];
        let mut polls = 0;
        let result = attention(&Cpu::new(), &qkv, &mut || {
            polls += 1;
            ensure!(polls <= HEADS, "stop on second patch");
            Ok(())
        });
        assert!(result.unwrap_err().to_string().contains("second patch"));
        assert_eq!(polls, HEADS + 1);
        let mut cancel = || anyhow::bail!("cancel");
        assert!(rotate(&Cpu::new(), &mut qkv.clone(), 2, 2, &mut cancel).is_err());
        assert!(layer_norm(&[0.0], &[1.0], &[0.0], &mut cancel).is_err());
        assert!(activate(&mut [1.0], 1, gaussian_gelu, &mut cancel).is_err());
    }
}
