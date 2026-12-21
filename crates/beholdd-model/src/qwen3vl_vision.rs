//! Still-image projector shared by Qwen3-VL-8B and Qwen3.6-35B-A3B.
//!
//! Binding validates both halves of a model pair without reading tensor payloads.
//! It provides checked locators for individual operations and does not enable
//! multimodal serving.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::Value, CheckpointId, Gguf, GgufTensor};

use crate::{Config, QwenArchitecture, QwenModel};

pub mod encoder;
mod recorded;
pub use recorded::{DeviceVisionMemory, DeviceVisionPlan, ResidentVisionFeatures};
mod memory;
pub mod patch;

pub use memory::VisionMemory;

const IMAGE_SIZE: usize = 768;
const PATCH: usize = 16;
#[cfg(all(target_os = "linux", feature = "hag-native"))]
pub(crate) const MAX_MERGED_AXIS: usize = IMAGE_SIZE / PATCH / MERGE;
const MERGE: usize = 2;
const WIDTH: usize = 1152;
const HEADS: usize = 16;
const EPSILON: f32 = 1e-6;
const MERGED_WIDTH: usize = WIDTH * MERGE * MERGE;
const PROJECTION: usize = 4096;
const FFN: usize = 4304;
const LAYERS: usize = 27;
const DEEPSTACK: [usize; 3] = [8, 16, 24];
const MEAN: f32 = 0.5;
const STD: f32 = 0.5;

const F32: u32 = 0;
const F16: u32 = 1;
const BF16: u32 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Profile {
    Vl8,
    Moe35,
}

impl Profile {
    const fn projection(self) -> usize {
        match self {
            Self::Vl8 => PROJECTION,
            Self::Moe35 => 2048,
        }
    }
    const fn taps(self) -> &'static [usize] {
        match self {
            Self::Vl8 => &DEEPSTACK,
            Self::Moe35 => &[],
        }
    }
    const fn linear(self) -> u32 {
        match self {
            Self::Vl8 => F16,
            Self::Moe35 => BF16,
        }
    }
    const fn patch(self) -> u32 {
        match self {
            Self::Vl8 => F16,
            Self::Moe35 => F32,
        }
    }
}
const PATCH_0: &str = "v.patch_embd.weight";
const PATCH_1: &str = "v.patch_embd.weight.1";
const PATCH_BIAS: &str = "v.patch_embd.bias";
const POSITION: &str = "v.position_embd.weight";

/// The checked encoder geometry, packed weight sizes and tensor locations.
/// The caller retains the corresponding open GGUF and owns weight residency.
#[derive(Debug)]
pub struct Qwen3VlProjector {
    profile: Profile,
    text_checkpoint_id: CheckpointId,
    patch_weights: [GgufTensor; 2],
    patch_bias: GgufTensor,
    position_embedding: GgufTensor,
    encoder: BTreeMap<String, GgufTensor>,
    payload: u64,
    largest: u64,
}

impl Qwen3VlProjector {
    /// Verify a single-file visual projector alongside the bound 8B language model.
    /// Geometry and metadata checks do not authenticate the checkpoint contents.
    pub fn bind(projector: &Gguf, text: &QwenModel) -> Result<Self> {
        validate_text(text.architecture(), text.config())?;
        Self::bind_profile(projector, text.checkpoint_id(), Profile::Vl8)
    }

    pub(crate) fn bind_qwen36(
        projector: &Gguf,
        text: &crate::qwen35moe::Qwen36Model,
    ) -> Result<Self> {
        Self::bind_profile(projector, text.checkpoint_id(), Profile::Moe35)
    }

    fn bind_profile(
        projector: &Gguf,
        text_checkpoint_id: CheckpointId,
        profile: Profile,
    ) -> Result<Self> {
        ensure!(
            projector.shards().len() == 1,
            "expected one Qwen3-VL projector file"
        );
        validate_metadata(projector.metadata(), profile)?;
        let (payload, largest) = validate_manifest(profile, projector.len(), |name| {
            let tensor = projector.get(name)?;
            Some((tensor.kind().0, tensor.dims(), tensor.nbytes()))
        })?;
        let bind = |name: &str| {
            projector
                .get(name)
                .cloned()
                .with_context(|| format!("missing {name}"))
        };
        Ok(Self {
            text_checkpoint_id,
            profile,
            patch_weights: [bind(PATCH_0)?, bind(PATCH_1)?],
            patch_bias: bind(PATCH_BIAS)?,
            position_embedding: bind(POSITION)?,
            encoder: projector
                .names()
                .filter(|name| !matches!(*name, PATCH_0 | PATCH_1 | PATCH_BIAS | POSITION))
                .map(|name| Ok((name.to_owned(), bind(name)?)))
                .collect::<Result<_>>()?,
            payload,
            largest,
        })
    }

    /// Identity required of any weight source for this projector.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.position_embedding.checkpoint_id()
    }

    /// Identity of the open text checkpoint paired with this projector at bind time.
    pub fn text_checkpoint_id(&self) -> CheckpointId {
        self.text_checkpoint_id
    }

    /// Exact total encoded projector weight bytes, excluding GGUF metadata and alignment.
    pub fn weight_bytes(&self) -> u64 {
        self.payload
    }

    /// Largest single encoded tensor, excluding any simultaneous reads or scratch.
    pub fn largest_tensor_bytes(&self) -> u64 {
        self.largest
    }

    /// Feature width of each final or DeepStack merger output.
    pub const fn projection_width(&self) -> usize {
        self.profile.projection()
    }

    /// Zero-based encoder blocks selected by the checkpoint for DeepStack.
    pub const fn deepstack_layers(&self) -> [usize; 3] {
        DEEPSTACK
    }
}

pub(crate) fn validate_text(architecture: QwenArchitecture, cfg: &Config) -> Result<()> {
    ensure!(
        architecture == QwenArchitecture::Qwen3VlText
            && cfg.dim() == PROJECTION
            && cfg.n_layers() == 36
            && cfg.feed_forward_length() == 12288
            && cfg.n_heads() == 32
            && cfg.n_kv_heads() == 8
            && cfg.head_dim() == 128
            && cfg.vocab() == 151936
            && cfg.rope_base() == 5_000_000.0
            && cfg.eps() == 1e-6
            && cfg.context() == 262144,
        "requires the matching Qwen3-VL-8B text model"
    );
    Ok(())
}

fn profile(encoding: Profile) -> BTreeMap<&'static str, Value> {
    let channels = |value: f32| Value::Arr(vec![Value::F(value.into()); 3]);
    let selected = (0..LAYERS)
        .map(|i| Value::Bool(encoding.taps().contains(&i)))
        .collect();
    BTreeMap::from([
        ("general.architecture", Value::Str("clip".into())),
        ("general.type", Value::Str("mmproj".into())),
        (
            "general.name",
            Value::Str(
                match encoding {
                    Profile::Vl8 => "Qwen3-Vl-8B-Instruct",
                    Profile::Moe35 => "Qwen_Qwen3.6 35B A3B",
                }
                .into(),
            ),
        ),
        (
            "general.file_type",
            Value::U(match encoding {
                Profile::Vl8 => 1,
                Profile::Moe35 => 32,
            }),
        ),
        ("clip.has_vision_encoder", Value::Bool(true)),
        ("clip.projector_type", Value::Str("qwen3vl_merger".into())),
        ("clip.use_gelu", Value::Bool(true)),
        ("clip.vision.embedding_length", Value::U(WIDTH as u64)),
        (
            "clip.vision.projection_dim",
            Value::U(encoding.projection() as u64),
        ),
        ("clip.vision.image_size", Value::U(IMAGE_SIZE as u64)),
        ("clip.vision.patch_size", Value::U(PATCH as u64)),
        ("clip.vision.spatial_merge_size", Value::U(MERGE as u64)),
        ("clip.vision.block_count", Value::U(LAYERS as u64)),
        ("clip.vision.attention.head_count", Value::U(HEADS as u64)),
        ("clip.vision.feed_forward_length", Value::U(FFN as u64)),
        ("clip.vision.image_mean", channels(MEAN)),
        ("clip.vision.image_std", channels(STD)),
        (
            "clip.vision.attention.layer_norm_epsilon",
            Value::F(f64::from(EPSILON)),
        ),
        ("clip.vision.is_deepstack_layers", Value::Arr(selected)),
    ])
}

fn validate_metadata(metadata: &BTreeMap<String, Value>, encoding: Profile) -> Result<()> {
    let required = profile(encoding);
    for (key, value) in &required {
        ensure!(
            metadata.get(*key) == Some(value),
            "missing or unsupported projector {key}"
        );
    }
    for key in metadata.keys() {
        ensure!(
            key.starts_with("general.") || required.contains_key(key.as_str()),
            "unrecognized projector metadata {key}"
        );
    }
    Ok(())
}

// GGUF lists the fastest varying dimension first. A still frame uses the same
// RGB patch in both temporal slices of the patch embedding convolution.
fn manifest(encoding: Profile) -> BTreeMap<String, (u32, Vec<u64>)> {
    let mut expected = BTreeMap::new();
    let mut tensor = |name: &str, kind, dims: &[usize]| {
        expected.insert(
            name.to_owned(),
            (kind, dims.iter().map(|&n| n as u64).collect()),
        );
    };
    for name in [PATCH_0, PATCH_1] {
        tensor(name, encoding.patch(), &[PATCH, PATCH, 3, WIDTH]);
    }
    tensor(PATCH_BIAS, F32, &[WIDTH]);
    tensor(POSITION, F32, &[WIDTH, (IMAGE_SIZE / PATCH).pow(2)]);
    for suffix in ["weight", "bias"] {
        tensor(&format!("v.post_ln.{suffix}"), F32, &[WIDTH]);
    }
    for layer in 0..LAYERS {
        for norm in ["ln1", "ln2"] {
            for suffix in ["weight", "bias"] {
                tensor(&format!("v.blk.{layer}.{norm}.{suffix}"), F32, &[WIDTH]);
            }
        }
    }
    // DeepStack normalizes the concatenated four-patch feature. The final
    // merger's v.post_ln above instead operates on each individual patch.
    for layer in encoding.taps() {
        for suffix in ["weight", "bias"] {
            tensor(
                &format!("v.deepstack.{layer}.norm.{suffix}"),
                F32,
                &[MERGED_WIDTH],
            );
        }
    }
    let mut linear = |stem: &str, input, output| {
        tensor(
            &format!("{stem}.weight"),
            encoding.linear(),
            &[input, output],
        );
        tensor(&format!("{stem}.bias"), F32, &[output]);
    };
    for layer in 0..LAYERS {
        let prefix = format!("v.blk.{layer}");
        linear(&format!("{prefix}.attn_qkv"), WIDTH, 3 * WIDTH);
        linear(&format!("{prefix}.attn_out"), WIDTH, WIDTH);
        linear(&format!("{prefix}.ffn_up"), WIDTH, FFN);
        linear(&format!("{prefix}.ffn_down"), FFN, WIDTH);
    }
    linear("mm.0", MERGED_WIDTH, MERGED_WIDTH);
    linear("mm.2", MERGED_WIDTH, encoding.projection());
    for layer in encoding.taps() {
        let prefix = format!("v.deepstack.{layer}");
        linear(&format!("{prefix}.fc1"), MERGED_WIDTH, MERGED_WIDTH);
        linear(&format!("{prefix}.fc2"), MERGED_WIDTH, PROJECTION);
    }
    expected
}

fn validate_manifest<'a>(
    encoding: Profile,
    count: usize,
    lookup: impl Fn(&str) -> Option<(u32, &'a [u64], u64)>,
) -> Result<(u64, u64)> {
    let expected = manifest(encoding);
    ensure!(count == expected.len(), "unexpected projector tensor count");
    let mut payload = 0u64;
    let mut largest = 0;
    for (name, (kind, shape)) in expected {
        let (actual, dims, bytes) = lookup(&name).with_context(|| format!("missing {name}"))?;
        ensure!(
            actual == kind && dims == shape.as_slice(),
            "unexpected type or layout for {name}"
        );
        let element_bytes = if matches!(kind, F16 | BF16) {
            2u64
        } else {
            4u64
        };
        let required = dims
            .iter()
            .try_fold(element_bytes, |size, &d| size.checked_mul(d))
            .context("projector tensor size overflow")?;
        ensure!(bytes == required, "incorrect encoded byte count for {name}");
        payload = payload
            .checked_add(bytes)
            .context("projector payload overflow")?;
        largest = largest.max(bytes);
    }
    Ok((payload, largest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projector_needs_the_matching_text_profile_and_width() {
        let mut cfg = Config {
            n_layers: 36,
            dim: 4096,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            value_head_dim: 128,
            n_experts: 0,
            n_experts_used: 0,
            expert_ff: 12288,
            shared_expert_ff: 0,
            vocab: 151936,
            eps: 1e-6,
            rope_base: 5e6,
            context: 262144,
        };
        let vl = QwenArchitecture::Qwen3VlText;
        assert!(validate_text(vl, &cfg).is_ok());
        for other in [QwenArchitecture::Qwen3, QwenArchitecture::Qwen3Moe] {
            assert!(validate_text(other, &cfg).is_err());
        }
        cfg.dim = 2048;
        assert!(validate_text(vl, &cfg).is_err());
        cfg.dim = 4096;
        cfg.n_layers = 28;
        assert!(validate_text(vl, &cfg).is_err());
    }

    #[test]
    fn projector_rejects_unbound_metadata_normalization_and_deepstack_changes() {
        let mut values: BTreeMap<_, _> = profile(Profile::Vl8)
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        values.insert("general.license".into(), Value::Str("apache-2.0".into()));
        assert!(validate_metadata(&values, Profile::Vl8).is_ok());
        for (key, invalid) in [
            ("general.type", Value::Str("model".into())),
            ("clip.projector_type", Value::Str("mlp".into())),
            ("clip.has_vision_encoder", Value::Bool(false)),
            ("clip.vision.patch_size", Value::U(14)),
            ("clip.vision.spatial_merge_size", Value::U(1)),
            ("clip.vision.projection_dim", Value::U(2048)),
            ("clip.vision.attention.head_count", Value::U(12)),
            ("clip.vision.image_mean", Value::Arr(vec![Value::F(0.5); 1])),
            ("clip.vision.image_std", Value::Arr(vec![Value::F(0.0); 3])),
            (
                "clip.vision.attention.layer_norm_epsilon",
                Value::F(f64::NAN),
            ),
            (
                "clip.vision.is_deepstack_layers",
                Value::Arr(
                    (0..27)
                        .map(|i| Value::Bool([7, 16, 24].contains(&i)))
                        .collect(),
                ),
            ),
            (
                "clip.vision.is_deepstack_layers",
                Value::Arr(vec![Value::Bool(false); 26]),
            ),
            (
                "clip.vision.is_deepstack_layers",
                Value::Arr(vec![Value::U(1); 27]),
            ),
            ("clip.vision.rope.scaling.type", Value::Str("linear".into())),
        ] {
            let mut bad = values.clone();
            bad.insert(key.into(), invalid);
            assert!(
                validate_metadata(&bad, Profile::Vl8).is_err(),
                "accepted {key}"
            );
        }
        values.remove("clip.use_gelu");
        assert!(validate_metadata(&values, Profile::Vl8).is_err());
    }

    #[test]
    fn moe_projector_has_no_deepstack_and_uses_bf16_matrices() {
        let m = manifest(Profile::Moe35);
        assert_eq!(m.len(), 334);
        assert!(m.keys().all(|key| !key.starts_with("v.deepstack.")));
        assert_eq!(m["mm.2.weight"], (BF16, vec![4608, 2048]));
        assert_eq!(m[PATCH_0].0, F32);
        let meta = profile(Profile::Moe35)
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect();
        assert!(validate_metadata(&meta, Profile::Moe35).is_ok());
        assert!(validate_metadata(&meta, Profile::Vl8).is_err());
    }

    type Synthetic = BTreeMap<String, (u32, Vec<u64>, u64)>;

    fn synthetic() -> Synthetic {
        manifest(Profile::Vl8)
            .into_iter()
            .map(|(name, (kind, dims))| {
                let bytes = dims.iter().product::<u64>() * if kind == F16 { 2 } else { 4 };
                (name, (kind, dims, bytes))
            })
            .collect()
    }

    fn check(tensors: &Synthetic) -> Result<(u64, u64)> {
        validate_manifest(Profile::Vl8, tensors.len(), |name| {
            let (kind, dims, bytes) = tensors.get(name)?;
            Some((*kind, dims, *bytes))
        })
    }

    #[test]
    fn projector_layout_counts_both_temporal_filters_and_all_mergers() {
        let tensors = synthetic();
        assert_eq!(tensors.len(), 352);
        assert_eq!(check(&tensors).unwrap(), (1_159_009_216, 42_467_328));
        for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
            assert_eq!(tensors[name], (F16, vec![16, 16, 3, 1152], 1_769_472));
        }
        assert_eq!(tensors["v.position_embd.weight"].1, [1152, 2304]);
        for layer in [8, 16, 24] {
            assert_eq!(
                tensors[&format!("v.deepstack.{layer}.norm.weight")].1,
                [4608]
            );
            assert_eq!(
                tensors[&format!("v.deepstack.{layer}.fc2.weight")].1,
                [4608, 4096]
            );
        }
        assert_eq!(tensors["v.post_ln.weight"].1, [1152]);
        assert_eq!(tensors["v.blk.26.attn_qkv.weight"].1, [1152, 3456]);
    }

    #[test]
    fn projector_manifest_rejects_extra_missing_replaced_or_mistyped_weights() {
        let good = synthetic();
        let mut bad = good.clone();
        bad.insert("v.cls".into(), (F32, vec![1152], 4608));
        assert!(check(&bad).is_err());
        bad.remove(PATCH_1);
        assert!(check(&bad).is_err());
        bad.remove("v.cls");
        assert!(check(&bad).is_err());
        let mut bad = good.clone();
        bad.get_mut("v.blk.0.ffn_down.weight").unwrap().1.reverse();
        assert!(check(&bad).is_err());
        let mut bad = good.clone();
        bad.get_mut("v.deepstack.16.norm.bias").unwrap().0 = F16;
        assert!(check(&bad).is_err());
        let mut bad = good;
        bad.get_mut("mm.2.weight").unwrap().2 -= 1;
        assert!(check(&bad).is_err());
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_VL_MODEL and BEHOLDD_QWEN3_VL_PROJECTOR"]
    fn real_qwen3vl_projector_manifest() -> Result<()> {
        let open = |name: &str| {
            let path = std::env::var_os(name).with_context(|| format!("set {name}"))?;
            Gguf::open(std::path::PathBuf::from(path))
        };
        let text_file = open("BEHOLDD_QWEN3_VL_MODEL")?;
        let projector = open("BEHOLDD_QWEN3_VL_PROJECTOR")?;
        let text = QwenModel::load(&text_file)?;
        assert!(Qwen3VlProjector::bind(&text_file, &text).is_err());
        let bound = Qwen3VlProjector::bind(&projector, &text)?;
        assert_eq!(projector.len(), 352);
        assert_eq!(bound.checkpoint_id(), projector.checkpoint_id());
        assert_eq!(bound.text_checkpoint_id(), text_file.checkpoint_id());
        assert_ne!(bound.text_checkpoint_id(), bound.checkpoint_id());
        assert_eq!(bound.memory_plan(32, 32)?.working_set_bytes(), 42_601_472);
        assert_eq!(bound.weight_bytes(), 1_159_009_216);
        assert_eq!(bound.largest_tensor_bytes(), 42_467_328);
        assert_eq!(bound.projection_width(), text.config().dim());
        assert_eq!(bound.deepstack_layers(), [8, 16, 24]);
        assert_eq!(bound.patch_weights[0].dims(), [16, 16, 3, 1152]);
        assert_ne!(
            bound.patch_weights[0].offset(),
            bound.patch_weights[1].offset()
        );
        assert_eq!(bound.position_embedding.dims(), [1152, 2304]);
        Ok(())
    }
}
