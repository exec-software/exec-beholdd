//! Shared text execution for dense `qwen3`, dense `qwen3vl` and routed `qwen3moe` GGUF models.
//!
//! [`QwenModel`] dispatches only those exact architecture tags. The profiles share
//! GQA, per-head Q/K RMSNorm, split-half RoPE, residuals, final RMSNorm, and the language
//! model head. Dense Qwen3 uses one gated SwiGLU FFN per block; Qwen3-MoE uses full
//! softmax, stable top-k routing over expert SwiGLU FFNs, and selected-probability
//! renormalisation. Later families such as `qwen3next`, `qwen35`, and `qwen35moe` are
//! different architectures and are not aliases here.
//!
//! Qwen3-MoE was chosen as the first concrete architecture because its conventional
//! attention and routing made it a useful seam test. It is also not a toy target:
//! Qwen3-Coder-480B-A35B uses the routed profile, so the work transfers directly from a
//! 30B that fits in memory to a 480B that does not.
//!
//! # Two conventions that bite
//!
//! **GGUF dimensions are fastest-varying first**, the opposite of safetensors. So
//! `attn_q.weight [2048, 4096]` maps 2048 inputs to 4096 outputs — `dims[0]` is the
//! column count and `dims[1]` the row count. Reading them the other way round produces a
//! transposed matrix that is often still the right *shape*, and therefore still runs.
//!
//! **Routed experts are one 3-D tensor, not N tensors.** `ffn_gate_exps.weight
//! [2048, 768, 128]` is 128 contiguous slabs of a 768x2048 matrix. That is a gift for
//! streaming — an expert is one contiguous run at a computable offset, with no index to
//! consult — and it is why the loader records a stride rather than 128 names.
//!
//! # Semantics GGUF does not spell out
//!
//! The profiles are deliberately narrow and bias-free. Dense blocks require exactly
//! gate/up/down FFN weights. Routed blocks require exactly router and aggregate expert
//! gate/up/down weights and currently reject shared-expert branches. GGUF does not encode
//! every source-config semantic switch, so each binder accepts an architecture-specific
//! metadata whitelist and exact tensor manifest instead of silently ignoring behavior it
//! cannot execute.

use anyhow::{bail, Context, Result};
use beholdd_core::ggml_block_geometry;
use beholdd_format::{gguf::Value, CheckpointId, Gguf, GgufTensor};

mod forward;
pub(crate) use forward::{greedy_token, rope_at, rope_frequencies};
mod recorded_attention;
mod recorded_ffn;
mod recorded_model;
mod recorded_vocabulary;
mod vision;
pub(crate) use vision::{VisualLayout, VisualPrompt};

pub use forward::{
    BlockOutput, DecodeOutput, ForwardOutput, GenerateOutput, GenerationFinishReason, StepRoute,
};
pub use recorded_attention::{
    DenseAttentionLimits, DenseAttentionMemory, DenseAttentionPlan, PreparedDenseAttention,
    ResidentDenseAttention, MAX_ON_DEMAND_CAPACITY,
};
pub use recorded_ffn::{
    DenseFfnBlockLimits, DenseFfnBlockMemory, DenseFfnBlockPlan, DenseFfnLimits, DenseFfnMemory,
    DenseFfnPlan, PreparedDenseFfn, PreparedDenseFfnBlock,
};
pub use recorded_model::{DenseModelLimits, DenseModelMemory, DenseModelPlan, ResidentDenseModel};

pub use recorded_vocabulary::{
    PreparedVocabulary, VocabularyLimits, VocabularyMemory, VocabularyPlan, VocabularyTile,
};

/// Weight-memory facts needed to plan exact streaming without loading tensor payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightMemory {
    checkpoint_bytes: u64,
    largest_request_bytes: u64,
    largest_matvec_elements: u64,
}

impl WeightMemory {
    /// Sum of every encoded tensor payload in the checkpoint manifest.
    pub const fn checkpoint_bytes(self) -> u64 {
        self.checkpoint_bytes
    }

    /// Largest encoded-weight working set retained at one time by the current execution
    /// path.
    ///
    /// This is one range for ordinary projections and routed-expert execution. Dense
    /// Qwen3 retains gate, up, and down weights across the same position loop, so their
    /// checked sum is one live cohort even though it is obtained as three requests.
    /// The compatibility name predates that dense execution path.
    pub const fn largest_request_bytes(self) -> u64 {
        self.largest_request_bytes
    }

    /// Logical element count of the largest matrix-vector product.
    ///
    /// This reports operation geometry. The CPU backend decodes bounded blocks
    /// and accounts for its scratch storage separately.
    pub const fn largest_matvec_elements(self) -> u64 {
        self.largest_matvec_elements
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeedForwardProfile {
    Dense,
    DenseVlText,
    Routed,
}

impl FeedForwardProfile {
    const fn architecture(self) -> &'static str {
        match self {
            Self::Dense => "qwen3",
            Self::DenseVlText => "qwen3vl",
            Self::Routed => "qwen3moe",
        }
    }
}

/// GGUF architectures implemented by the shared Qwen execution core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenArchitecture {
    /// Dense Qwen3 with a gated SwiGLU feed-forward network in every block.
    Qwen3,
    /// Dense Qwen3-VL language weights. Visual inputs require the paired encoder API.
    Qwen3VlText,
    /// Qwen3-MoE with a softmax top-k routed feed-forward network in every block.
    Qwen3Moe,
}

const VL_CHAT_START: usize = 151_644;
const VL_CHAT_MARKERS: [&str; 2] = ["<|im_start|>", "<|im_end|>"];
const VISION_START: u32 = 151_652;
const VISION_CONTROLS: [&str; 5] = [
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
];

/// Identify a reserved visual marker even if it spans multiple Chat parts.
/// Text-only Qwen3-VL cannot give these markers their trained semantics.
pub fn contains_visual_control(text: &str) -> bool {
    VISION_CONTROLS.iter().any(|marker| text.contains(marker))
}

/// A text-only request or sampled token crossed into the visual vocabulary.
/// This is a protocol restriction, not an execution-device failure.
#[derive(Debug, thiserror::Error)]
#[error("qwen3vl text-only execution does not accept visual tokens")]
pub struct VisualTokenInText;

impl QwenArchitecture {
    /// Whether this ID is a visual delimiter or placeholder in the bound text profile.
    pub const fn is_media_token(self, id: u32) -> bool {
        matches!(self, Self::Qwen3VlText)
            && id >= VISION_START
            && id < VISION_START + VISION_CONTROLS.len() as u32
    }

    fn validate_text_tokens(self, tokens: &[u32]) -> Result<()> {
        if self == Self::Qwen3VlText && tokens.iter().any(|&id| self.is_media_token(id)) {
            return Err(VisualTokenInText.into());
        }
        Ok(())
    }
}

/// Shapes and hyperparameters, read from the checkpoint rather than assumed.
#[derive(Debug)]
pub struct Config {
    /// Transformer blocks.
    pub(crate) n_layers: usize,
    /// Hidden width.
    pub(crate) dim: usize,
    /// Query heads.
    pub(crate) n_heads: usize,
    /// Key/value heads. Fewer than `n_heads` means grouped-query attention.
    pub(crate) n_kv_heads: usize,
    /// Per-head width.
    pub(crate) head_dim: usize,
    /// Per-head value width. The first implementation requires this to equal
    /// [`Config::head_dim`] because the attention output is head-shaped.
    pub(crate) value_head_dim: usize,
    /// Routed experts per layer, or zero for dense Qwen3.
    pub(crate) n_experts: usize,
    /// Experts evaluated per token, or zero for dense Qwen3.
    pub(crate) n_experts_used: usize,
    /// Inner width of a dense FFN or one routed expert.
    pub(crate) expert_ff: usize,
    /// Inner width of a shared expert, or zero when the architecture has none.
    pub(crate) shared_expert_ff: usize,
    /// Vocabulary size.
    pub(crate) vocab: usize,
    /// RMSNorm epsilon.
    pub(crate) eps: f32,
    /// RoPE base frequency.
    pub(crate) rope_base: f64,
    /// Maximum positions the checkpoint claims.
    pub(crate) context: usize,
}

impl Config {
    /// Read from GGUF metadata. Semantic hyperparameters are required rather than
    /// guessed. The one exception is `expert_shared_feed_forward_length`: GGUF writers
    /// may omit it when the architecture has no shared expert, so absence means zero.
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        Self::from_gguf_profile(g, FeedForwardProfile::Routed)
    }

    fn from_gguf_profile(g: &Gguf, profile: FeedForwardProfile) -> Result<Config> {
        let arch = g.arch().context("checkpoint has no general.architecture")?;
        let expected_arch = profile.architecture();
        if arch != expected_arch {
            bail!("this loader is for {expected_arch}, checkpoint says {arch}");
        }
        validate_arch_metadata(g, arch, profile)?;
        let need = |k: &str| -> Result<u64> {
            g.kv(k)
                .and_then(|v| v.as_u64())
                .with_context(|| format!("missing {arch}.{k}"))
        };
        let need_usize = |k: &str| -> Result<usize> {
            let value = need(k)?;
            usize::try_from(value)
                .with_context(|| format!("{arch}.{k}={value} does not fit this host"))
        };
        let optional_usize = |k: &str| -> Result<usize> {
            let Some(value) = g.kv(k) else {
                return Ok(0);
            };
            let value = value
                .as_u64()
                .with_context(|| format!("{arch}.{k} must be an unsigned integer"))?;
            usize::try_from(value)
                .with_context(|| format!("{arch}.{k}={value} does not fit this host"))
        };
        let embedding = g
            .get("token_embd.weight")
            .context("no token_embd.weight to size the vocabulary from")?;
        if embedding.dims().len() != 2 {
            bail!(
                "token_embd.weight must be 2-D, checkpoint has {:?}",
                embedding.dims()
            );
        }
        let vocab = usize::try_from(embedding.dims()[1])
            .context("token_embd.weight vocabulary does not fit this host")?;
        let n_heads = need_usize("attention.head_count")?;
        let head_dim = need_usize("attention.key_length")?;
        let (n_experts, n_experts_used, expert_ff, shared_expert_ff) = match profile {
            FeedForwardProfile::Dense | FeedForwardProfile::DenseVlText => {
                (0, 0, need_usize("feed_forward_length")?, 0)
            }
            FeedForwardProfile::Routed => (
                need_usize("expert_count")?,
                need_usize("expert_used_count")?,
                need_usize("expert_feed_forward_length")?,
                optional_usize("expert_shared_feed_forward_length")?,
            ),
        };
        let cfg = Config {
            n_layers: need_usize("block_count")?,
            dim: need_usize("embedding_length")?,
            n_heads,
            n_kv_heads: need_usize("attention.head_count_kv")?,
            head_dim,
            value_head_dim: need_usize("attention.value_length")?,
            n_experts,
            n_experts_used,
            expert_ff,
            shared_expert_ff,
            vocab,
            eps: g
                .kv("attention.layer_norm_rms_epsilon")
                .and_then(|v| v.as_f64())
                .context("missing rms epsilon")? as f32,
            rope_base: g
                .kv("rope.freq_base")
                .and_then(|v| v.as_f64())
                .context("missing rope.freq_base")?,
            context: need_usize("context_length")?,
        };
        if cfg.n_layers == 0
            || cfg.dim == 0
            || cfg.expert_ff == 0
            || cfg.vocab == 0
            || cfg.context == 0
        {
            bail!("model dimensions, vocabulary and context must be non-zero");
        }
        if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
            bail!(
                "RMSNorm epsilon must be positive and finite, got {}",
                cfg.eps
            );
        }
        if !cfg.rope_base.is_finite() || cfg.rope_base <= 0.0 {
            bail!(
                "RoPE base must be positive and finite, got {}",
                cfg.rope_base
            );
        }
        if cfg.n_heads == 0 || cfg.n_kv_heads == 0 {
            bail!("attention head counts must be non-zero");
        }
        if !cfg.n_heads.is_multiple_of(cfg.n_kv_heads) {
            bail!(
                "{} query heads do not group evenly into {} kv heads",
                cfg.n_heads,
                cfg.n_kv_heads
            );
        }
        if cfg.head_dim == 0 || !cfg.head_dim.is_multiple_of(2) {
            bail!("attention head dimension must be positive and even");
        }
        if cfg.value_head_dim != cfg.head_dim {
            bail!(
                "{arch} value head dimension {} differs from key/query dimension {}; this attention path requires them equal",
                cfg.value_head_dim,
                cfg.head_dim
            );
        }
        if profile == FeedForwardProfile::Routed
            && (cfg.n_experts == 0 || cfg.n_experts_used == 0 || cfg.n_experts_used > cfg.n_experts)
        {
            bail!(
                "invalid expert routing: top-{} of {} experts",
                cfg.n_experts_used,
                cfg.n_experts
            );
        }
        if profile == FeedForwardProfile::Routed && cfg.shared_expert_ff != 0 {
            bail!(
                "qwen3moe checkpoint has a shared expert of width {}; shared experts are not implemented",
                cfg.shared_expert_ff
            );
        }
        if profile == FeedForwardProfile::DenseVlText {
            validate_vl_geometry(
                &cfg,
                g.kv("rope.dimension_sections"),
                need_usize("n_deepstack_layers")?,
            )?;
            validate_vl_tokenizer(g, cfg.vocab)?;
        }
        Ok(cfg)
    }

    /// Query heads sharing one key/value head.
    pub fn group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Transformer block count.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }
    /// Hidden width.
    pub fn dim(&self) -> usize {
        self.dim
    }
    /// Query-head count.
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }
    /// Key/value-head count.
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }
    /// Head width.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }
    /// Routed expert count, or zero for dense Qwen3.
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }
    /// Experts selected per token, or zero for dense Qwen3.
    pub fn n_experts_used(&self) -> usize {
        self.n_experts_used
    }
    /// One expert's inner width, or the dense FFN width for `qwen3`.
    pub fn expert_ff(&self) -> usize {
        self.expert_ff
    }
    /// Dense-FFN or per-expert inner width.
    pub fn feed_forward_length(&self) -> usize {
        self.expert_ff
    }
    /// Vocabulary size.
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// RMSNorm epsilon.
    pub fn eps(&self) -> f32 {
        self.eps
    }
    /// Rotary base frequency.
    pub fn rope_base(&self) -> f64 {
        self.rope_base
    }
    /// Maximum declared context.
    pub fn context(&self) -> usize {
        self.context
    }
}

// The VL rotary embedding interleaves temporal, height and width frequencies.
// All three axes have the same position for every text token, so the existing
// split-half rotary operation gives the same angles. DeepStack adds features
// only at visual positions, which this text profile explicitly refuses.
fn validate_vl_geometry(cfg: &Config, sections: Option<&Value>, deepstack: usize) -> Result<()> {
    let sections = sections
        .and_then(Value::as_arr)
        .context("missing or invalid qwen3vl.rope.dimension_sections")?;
    if cfg.head_dim != 128
        || cfg.n_heads.checked_mul(cfg.head_dim) != Some(cfg.dim)
        || !sections
            .iter()
            .map(Value::as_u64)
            .eq([Some(24), Some(20), Some(20), Some(0)])
    {
        bail!("unsupported qwen3vl text attention geometry or rotary sections");
    }
    if deepstack != 3 || deepstack > cfg.n_layers {
        bail!("unsupported qwen3vl.n_deepstack_layers");
    }
    Ok(())
}

fn validate_vl_tokenizer(g: &Gguf, vocab: usize) -> Result<()> {
    let meta = g.metadata();
    if meta.get("tokenizer.ggml.model").and_then(Value::as_str) != Some("gpt2")
        || meta.get("tokenizer.ggml.pre").and_then(Value::as_str) != Some("qwen2")
    {
        bail!("qwen3vl text execution requires a qwen2 GPT-2 tokenizer");
    }
    validate_vl_boundaries(
        meta.get("tokenizer.ggml.eos_token_id"),
        meta.get("tokenizer.ggml.add_bos_token"),
        meta.get("tokenizer.ggml.add_eos_token"),
    )?;
    let entries = |key: &str| {
        meta.get(key)
            .and_then(Value::as_arr)
            .filter(|entries| entries.len() == vocab)
            .with_context(|| format!("missing or mismatched qwen3vl {key}"))
    };
    let names = entries("tokenizer.ggml.tokens")?;
    let kinds = entries("tokenizer.ggml.token_type")?;
    for (start, expected) in [
        (VL_CHAT_START, &VL_CHAT_MARKERS[..]),
        (VISION_START as usize, &VISION_CONTROLS[..]),
    ] {
        let slots = start..start + expected.len();
        validate_vl_controls(
            names
                .get(slots.clone())
                .context("missing qwen3vl control slots")?,
            kinds.get(slots).context("missing qwen3vl control types")?,
            expected,
        )?;
    }
    Ok(())
}

fn validate_vl_boundaries(
    eos: Option<&Value>,
    add_bos: Option<&Value>,
    add_eos: Option<&Value>,
) -> Result<()> {
    // The pinned template already frames each turn. Automatic BOS/EOS
    // insertion would change both the prefix and the generated stop boundary.
    if eos.and_then(Value::as_u64) != Some((VL_CHAT_START + 1) as u64)
        || ![add_bos, add_eos]
            .iter()
            .all(|flag| matches!(flag, None | Some(Value::Bool(false))))
    {
        bail!("qwen3vl requires <|im_end|> as EOS and no automatic BOS/EOS insertion");
    }
    Ok(())
}

fn validate_vl_controls(names: &[Value], kinds: &[Value], expected: &[&str]) -> Result<()> {
    // Bind the guard to the tokenizer's actual control slots, not just to the
    // architecture tag. A different vocabulary needs a separate profile.
    if !names.iter().map(Value::as_str).eq(expected.iter().copied().map(Some))
        || kinds.len() != expected.len()
        // Both GGUF control and user-defined tokens are parsed as special IDs.
        || !kinds.iter().all(|kind| matches!(kind.as_u64(), Some(3 | 4)))
    {
        bail!("unexpected qwen3vl control IDs or token types");
    }
    Ok(())
}

/// Refuse architecture metadata whose semantics this implementation has not bound.
///
/// This is intentionally a whitelist. A future checkpoint that adds RoPE scaling,
/// router scaling, activation clamps, grouped routing or another architecture switch
/// must fail at bind time rather than be run as if that switch were absent.
fn validate_arch_metadata(g: &Gguf, arch: &str, profile: FeedForwardProfile) -> Result<()> {
    let prefix = format!("{arch}.");
    for key in g.metadata().keys().filter(|key| key.starts_with(&prefix)) {
        let suffix = &key[prefix.len()..];
        if !supports_arch_metadata(suffix, profile) {
            bail!("unsupported {arch} architecture metadata: {key}");
        }
    }
    Ok(())
}

fn supports_arch_metadata(suffix: &str, profile: FeedForwardProfile) -> bool {
    let common = matches!(
        suffix,
        "attention.head_count"
            | "attention.head_count_kv"
            | "attention.key_length"
            | "attention.layer_norm_rms_epsilon"
            | "attention.value_length"
            | "block_count"
            | "context_length"
            | "embedding_length"
            | "feed_forward_length"
            | "rope.freq_base"
    );
    common
        || (profile == FeedForwardProfile::DenseVlText
            && matches!(suffix, "rope.dimension_sections" | "n_deepstack_layers"))
        || (profile == FeedForwardProfile::Routed
            && matches!(
                suffix,
                "expert_count"
                    | "expert_feed_forward_length"
                    | "expert_shared_feed_forward_length"
                    | "expert_used_count"
            ))
}

/// A bound tensor: where its bytes are and what shape they make.
#[derive(Debug, Clone)]
struct Bound {
    /// Byte range within its shard.
    tensor: GgufTensor,
    /// Output rows.
    rows: usize,
    /// Input columns.
    cols: usize,
}

#[derive(Debug)]
enum FeedForward {
    Dense {
        gate: Bound,
        up: Bound,
        down: Bound,
    },
    Routed {
        router: Bound,
        gate_exps: Bound,
        up_exps: Bound,
        down_exps: Bound,
    },
}

/// One block's weights, located but not loaded.
#[derive(Debug)]
struct Layer {
    /// Pre-attention RMSNorm weight.
    pub attn_norm: Bound,
    /// Query projection.
    pub wq: Bound,
    /// Key projection.
    pub wk: Bound,
    /// Value projection.
    pub wv: Bound,
    /// Per-head query norm. Qwen3 normalises q and k per head before RoPE.
    pub q_norm: Bound,
    /// Per-head key norm.
    pub k_norm: Bound,
    /// Output projection.
    pub wo: Bound,
    /// Pre-FFN RMSNorm weight.
    pub ffn_norm: Bound,
    /// Dense or routed feed-forward weights.
    pub ffn: FeedForward,
}

/// Located Qwen execution core.
///
/// [`Qwen3Moe::load`] remains a strict routed-`qwen3moe` API. [`QwenModel`] also uses
/// this representation internally after binding either of its dense profiles.
#[derive(Debug)]
pub struct Qwen3Moe {
    architecture: QwenArchitecture,
    checkpoint_id: CheckpointId,
    /// Shapes and hyperparameters.
    cfg: Config,
    /// Per-block weights.
    layers: Vec<Layer>,
    /// Token embedding.
    embed: Bound,
    /// Final norm.
    out_norm: Bound,
    /// Output projection to logits.
    output: Bound,
    /// Sum of unique encoded tensor payloads in the GGUF manifest.
    checkpoint_bytes: u64,
}

/// Strict dispatcher for the Qwen architectures beholdd can execute.
///
/// Dispatch is driven only by `general.architecture`. Each branch then validates its
/// own metadata whitelist and exact tensor manifest; related names such as `qwen35`,
/// `qwen35moe`, and `qwen3next` are not aliases for any implemented architecture.
#[derive(Debug)]
pub struct QwenModel {
    architecture: QwenArchitecture,
    core: Qwen3Moe,
}

impl QwenModel {
    /// Bind the exact architecture declared by a GGUF checkpoint.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        let profile = match gguf
            .arch()
            .context("checkpoint has no general.architecture")?
        {
            "qwen3" => FeedForwardProfile::Dense,
            "qwen3vl" => FeedForwardProfile::DenseVlText,
            "qwen3moe" => FeedForwardProfile::Routed,
            other => bail!(
                "unsupported GGUF architecture {other:?}; implemented architectures are qwen3, qwen3vl (text only) and qwen3moe"
            ),
        };
        let core = Qwen3Moe::load_profile(gguf, profile)?;
        Ok(Self {
            architecture: core.architecture,
            core,
        })
    }

    /// Identity of the language checkpoint whose tensor ranges this model uses.
    pub fn checkpoint_id(&self) -> CheckpointId {
        self.core.checkpoint_id
    }

    /// Architecture selected from the checkpoint's exact GGUF tag.
    pub const fn architecture(&self) -> QwenArchitecture {
        self.architecture
    }

    /// Refuse visual inputs to the text-only profile before preparing weights.
    pub fn validate_text_tokens(&self, tokens: &[u32]) -> Result<()> {
        self.core.validate_text_tokens(tokens)
    }

    /// Validated, immutable model configuration.
    pub fn config(&self) -> &Config {
        self.core.config()
    }

    /// Encoded checkpoint size, maximum concurrent encoded-weight working set, and
    /// maximum individual matvec geometry.
    pub fn weight_memory(&self) -> Result<WeightMemory> {
        self.core.weight_memory()
    }

    // The external projection owns output.weight. No full-head request or
    // speculative read is issued on this CPU weight source.
    pub(crate) fn body_weight_bytes(&self) -> Result<u64> {
        Ok(self.core.weight_memory_for(false)?.largest_request_bytes())
    }

    /// Conservative logical bytes used by greedy decode buffers.
    pub fn greedy_decode_buffer_bytes(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<u64> {
        self.core
            .greedy_decode_buffer_bytes(prompt_tokens, max_new_tokens)
    }

    /// Conservative logical bytes used by serving-oriented greedy generation.
    pub fn greedy_generate_buffer_bytes(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<u64> {
        self.core
            .greedy_generate_buffer_bytes(prompt_tokens, max_new_tokens)
    }

    /// Total routed-expert bytes, or an error when this is a dense model.
    pub fn expert_bytes(&self) -> Result<u64> {
        self.core.expert_bytes()
    }

    /// Byte offset and encoded stride of one routed gate expert.
    pub fn gate_expert_slice(&self, layer: usize, expert: usize) -> Result<(u64, u64)> {
        self.core.gate_expert_slice(layer, expert)
    }
}

impl Qwen3Moe {
    fn validate_text_tokens(&self, tokens: &[u32]) -> Result<()> {
        self.architecture.validate_text_tokens(tokens)
    }

    /// Validated, immutable model configuration.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Encoded checkpoint size, maximum concurrent encoded-weight working set, and
    /// maximum individual matvec geometry.
    ///
    /// This is metadata-only: it performs no payload read or allocation proportional to
    /// model size. Expert aggregates are counted in `checkpoint_bytes`, while the
    /// routed execution's largest live cohort considers one expert slab because that is
    /// what it materialises at once. Dense execution accounts for all three FFN matrices
    /// retained concurrently across its position loop.
    pub fn weight_memory(&self) -> Result<WeightMemory> {
        self.weight_memory_for(true)
    }

    fn weight_memory_for(&self, include_output: bool) -> Result<WeightMemory> {
        let mut largest_request_bytes = 0u64;
        let mut largest_matvec_elements = 0u64;
        let mut consider = |bytes: u64, rows: usize, cols: usize| -> Result<()> {
            let elements = rows
                .checked_mul(cols)
                .context("weight request element count overflows")?;
            let elements =
                u64::try_from(elements).context("weight request elements do not fit u64")?;
            largest_request_bytes = largest_request_bytes.max(bytes);
            largest_matvec_elements = largest_matvec_elements.max(elements);
            Ok(())
        };

        let embedding_row_bytes = self
            .embed
            .tensor
            .nbytes()
            .checked_div(
                u64::try_from(self.embed.rows).context("embedding row count does not fit u64")?,
            )
            .context("embedding tensor has zero rows")?;
        consider(embedding_row_bytes, 1, self.embed.cols)?;
        consider(
            self.out_norm.tensor.nbytes(),
            self.out_norm.rows,
            self.out_norm.cols,
        )?;
        if include_output {
            consider(
                self.output.tensor.nbytes(),
                self.output.rows,
                self.output.cols,
            )?;
        }
        for layer in &self.layers {
            for bound in [
                &layer.attn_norm,
                &layer.wq,
                &layer.wk,
                &layer.wv,
                &layer.q_norm,
                &layer.k_norm,
                &layer.wo,
                &layer.ffn_norm,
            ] {
                consider(bound.tensor.nbytes(), bound.rows, bound.cols)?;
            }
            match &layer.ffn {
                FeedForward::Dense { gate, up, down } => {
                    for bound in [gate, up, down] {
                        consider(bound.tensor.nbytes(), bound.rows, bound.cols)?;
                    }
                    let live_dense_bytes = gate
                        .tensor
                        .nbytes()
                        .checked_add(up.tensor.nbytes())
                        .and_then(|bytes| bytes.checked_add(down.tensor.nbytes()))
                        .context("dense FFN live encoded-weight cohort overflows")?;
                    // The cohort contributes encoded residency but no simultaneous
                    // dequantized-matrix scratch: its three matvec calls are sequential.
                    consider(live_dense_bytes, 0, 0)?;
                }
                FeedForward::Routed {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                } => {
                    consider(router.tensor.nbytes(), router.rows, router.cols)?;
                    for bound in [gate_exps, up_exps, down_exps] {
                        let experts = u64::try_from(self.cfg.n_experts)
                            .context("expert count does not fit u64")?;
                        if bound.tensor.nbytes() % experts != 0 {
                            bail!(
                                "aggregate expert tensor has {} bytes, not divisible by {experts} experts",
                                bound.tensor.nbytes()
                            );
                        }
                        let bytes = bound
                            .tensor
                            .nbytes()
                            .checked_div(experts)
                            .context("expert tensor has zero experts")?;
                        consider(bytes, bound.rows, bound.cols)?;
                    }
                }
            }
        }
        Ok(WeightMemory {
            checkpoint_bytes: self.checkpoint_bytes,
            largest_request_bytes,
            largest_matvec_elements,
        })
    }

    /// Conservative logical bytes used by greedy-decode buffers for this model.
    ///
    /// The bound includes output token/logit storage, doubled KV payload for possible
    /// vector growth, every layer scratch vector as if they all coexisted, one prior
    /// forward result during step replacement, and attention-score scratch. The planner
    /// accounts separately for encoded weights from [`Self::weight_memory`] and the
    /// backend's matvec scratch. Add runtime headroom for allocator and container
    /// overhead, tokenizer and GGUF indexes, thread stacks, and executable mappings.
    pub fn greedy_decode_buffer_bytes(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<u64> {
        if prompt_tokens == 0 {
            bail!("greedy decode memory requires at least one prompt token");
        }
        let final_tokens = prompt_tokens
            .checked_add(max_new_tokens)
            .context("decode token count overflows")?;
        let evaluated_tokens = final_tokens.saturating_sub(usize::from(max_new_tokens > 0));
        if evaluated_tokens > self.cfg.context {
            bail!(
                "decode memory needs {evaluated_tokens} evaluated positions, exceeding checkpoint context {}",
                self.cfg.context
            );
        }
        let chunk = prompt_tokens.max(1) as u128;
        let dim = self.cfg.dim as u128;
        let q_width = (self.cfg.n_heads as u128)
            .checked_mul(self.cfg.head_dim as u128)
            .context("query width overflows")?;
        let kv_width = (self.cfg.n_kv_heads as u128)
            .checked_mul(self.cfg.head_dim as u128)
            .context("KV width overflows")?;
        let product = |values: &[u128]| -> Result<u128> {
            values.iter().try_fold(1u128, |total, &value| {
                total
                    .checked_mul(value)
                    .context("decode buffer element count overflows")
            })
        };
        let mut bytes = 0u128;
        let mut add = |elements: u128, element_bytes: u128, copies: u128| -> Result<()> {
            let addition = elements
                .checked_mul(element_bytes)
                .and_then(|value| value.checked_mul(copies))
                .context("decode buffer byte count overflows")?;
            bytes = bytes
                .checked_add(addition)
                .context("total decode buffer bytes overflow")?;
            Ok(())
        };

        // Long-lived result and token vectors.
        add(final_tokens as u128, 4, 1)?; // tokens
        add(max_new_tokens as u128, 4, 1)?; // generated
        add(
            (max_new_tokens as u128)
                .checked_mul(self.cfg.vocab as u128)
                .context("decode logit count overflows")?,
            4,
            1,
        )?;

        // K and V for every evaluated position and layer. Count twice again because a
        // growing Vec may briefly need its old and new allocations during reallocation.
        let kv_cache_elements = (evaluated_tokens as u128)
            .checked_mul(self.cfg.n_layers as u128)
            .and_then(|value| value.checked_mul(kv_width))
            .context("KV cache element count overflows")?;
        add(kv_cache_elements, 4, 4)?; // K + V, doubled for growth

        // One layer's deliberately over-counted f32 working vectors.
        add(product(&[chunk, dim])?, 4, 4)?; // hidden, attention input, FFN input, MoE output
        add(product(&[chunk, q_width])?, 4, 3)?; // q, q-normalised, attended
        add(product(&[chunk, kv_width])?, 4, 4)?; // k, v, k-normalised, cache append

        // Every architecture can tile its shared projections. Budget for the
        // widest eligible device even before device selection.
        let tile = chunk.min(beholdd_backend::MAX_MATVEC_BATCH as u128);
        if tile > 1 {
            add(
                beholdd_backend::cpu::Cpu::BATCH_ACCUMULATOR_BYTES as u128,
                1,
                1,
            )?;
        }
        add(dim, 4, tile + 1)?; // attention projection tile and final-normalised row
        add(product(&[chunk, self.cfg.n_experts as u128])?, 4, 1)?; // router probabilities
        add(product(&[chunk, self.cfg.n_experts_used as u128])?, 4, 2)?; // selected weights plus transient selection weights

        // Only dense FFNs share gate/up across positions. A routed expert
        // still consumes one position at a time, in the selected order.
        let ffn_tile = match self.architecture {
            QwenArchitecture::Qwen3 | QwenArchitecture::Qwen3VlText => tile,
            QwenArchitecture::Qwen3Moe => 1,
        };
        add(self.cfg.expert_ff as u128, 4, 2 * ffn_tile)?; // gate and up
        add(dim, 4, 3)?; // attention, FFN and output norm vectors
        add(self.cfg.head_dim as u128, 4, 2)?; // query and key norm vectors
        add(self.cfg.head_dim as u128, 4, 1)?; // cosine + sine combined
        add(self.cfg.head_dim as u128 / 2, 8, 1)?; // f64 frequencies
        add(self.cfg.vocab as u128, 4, 1)?; // current logits
        add(evaluated_tokens as u128, 4, 1)?; // attention scores

        // `output = forward_cached_chunk(...)` evaluates the new result before dropping
        // the prior one, so retain one extra hidden/logit result conservatively.
        add(product(&[chunk, dim])?, 4, 1)?;
        add(self.cfg.vocab as u128, 4, 1)?;

        // Reserve selected IDs for the layer and transient selections, plus the
        // expert-count capacity retained by the sort indices.
        let id_bytes = std::mem::size_of::<usize>() as u128;
        let selected = product(&[chunk, self.cfg.n_experts_used as u128])?;
        add(selected, id_bytes, 2)?;
        add(self.cfg.n_experts as u128, id_bytes, 1)?;
        // Even with speculative prefetch off, the layer retains each position's
        // near misses while stable_top_k returns one temporary row of its own.
        let near_misses = forward::near_miss_count(self.cfg.n_experts, self.cfg.n_experts_used);
        add(near_misses as u128, id_bytes, chunk + 1)?;

        u64::try_from(bytes).context("decode buffer byte bound does not fit u64")
    }

    /// Conservative logical bytes used by [`Qwen3Moe::generate_greedy`] buffers.
    ///
    /// This has the same scope and context checks as
    /// [`Qwen3Moe::greedy_decode_buffer_bytes`], except that incremental generation does
    /// not retain `max_new_tokens * vocabulary` logits. The decode bound's full token-ID
    /// allowance remains in this estimate to cover the generated IDs plus transient
    /// [`crate::ForwardOutput`] token vectors conservatively. Callback-owned storage is
    /// outside the model allocation and must be budgeted by its caller.
    pub fn greedy_generate_buffer_bytes(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
    ) -> Result<u64> {
        let decode_bytes = self.greedy_decode_buffer_bytes(prompt_tokens, max_new_tokens)?;
        let retained_logits_bytes = (max_new_tokens as u128)
            .checked_mul(self.cfg.vocab as u128)
            .and_then(|elements| elements.checked_mul(std::mem::size_of::<f32>() as u128))
            .context("generation logit-history byte count overflows")?;
        let retained_logits_bytes = u64::try_from(retained_logits_bytes)
            .context("generation logit-history bytes do not fit u64")?;
        decode_bytes
            .checked_sub(retained_logits_bytes)
            .context("generation buffer bound exceeds decode buffer bound")
    }

    /// Bind every tensor, checking each against the shape the config implies.
    ///
    /// Shape validation is the point of this pass. A tensor that is present but the
    /// wrong shape is the failure mode worth catching here rather than at the first
    /// matvec, and a tensor that is merely *absent* would otherwise read as zeros and
    /// still generate text.
    pub fn load(gguf: &Gguf) -> Result<Qwen3Moe> {
        Self::load_profile(gguf, FeedForwardProfile::Routed)
    }

    fn load_profile(gguf: &Gguf, profile: FeedForwardProfile) -> Result<Qwen3Moe> {
        let cfg = Config::from_gguf_profile(gguf, profile)?;
        let arch = profile.architecture();
        let checkpoint_bytes = gguf.names().try_fold(0u64, |total, name| {
            total
                .checked_add(
                    gguf.get(name)
                        .expect("a name from the GGUF index resolves")
                        .nbytes(),
                )
                .context("total encoded checkpoint bytes overflow")
        })?;
        for name in gguf.names() {
            if !supports_tensor_name(name, cfg.n_layers, profile) {
                bail!("unsupported {arch} tensor: {name}");
            }
        }
        let required_tensors = cfg
            .n_layers
            .checked_mul(match profile {
                FeedForwardProfile::Dense | FeedForwardProfile::DenseVlText => 11,
                FeedForwardProfile::Routed => 12,
            })
            .and_then(|count| count.checked_add(2))
            .with_context(|| format!("{arch} tensor count overflows"))?;
        let untied_tensors = required_tensors
            .checked_add(1)
            .with_context(|| format!("{arch} tensor count overflows"))?;
        let has_output = gguf.get("output.weight").is_some();
        let expected_tensors = if has_output {
            untied_tensors
        } else {
            required_tensors
        };
        if gguf.len() != expected_tensors {
            bail!(
                "{arch} with {} blocks needs exactly {required_tensors} tensors when output is tied to token embeddings, or {} with output.weight; checkpoint has {}",
                cfg.n_layers,
                untied_tensors,
                gguf.len()
            );
        }
        let d = cfg.dim;
        let q_out = cfg
            .n_heads
            .checked_mul(cfg.head_dim)
            .context("query projection width overflows")?;
        let kv_out = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .context("key/value projection width overflows")?;

        // `bind` reads a tensor and asserts its shape. GGUF stores dims fastest-first,
        // so dims[0] is the column count and dims[1] the row count.
        let bind = |name: &str, rows: usize, cols: usize| -> Result<Bound> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?
                .clone();
            let host_dim = |value: u64| -> Result<usize> {
                usize::try_from(value)
                    .with_context(|| format!("{name} dimension {value} does not fit this host"))
            };
            let (got_cols, got_rows) = match t.dims() {
                [cols] => (host_dim(*cols)?, 1usize),
                [cols, rows] => (host_dim(*cols)?, host_dim(*rows)?),
                _ => bail!(
                    "{name}: expected a 1-D or 2-D tensor, got dims {:?}",
                    t.dims()
                ),
            };
            if got_cols != cols || got_rows != rows {
                bail!(
                    "{name}: expected {rows}x{cols} (rows x cols), checkpoint has dims {:?}",
                    t.dims()
                );
            }
            validate_element_count(name, rows, cols, 1)?;
            Ok(Bound {
                tensor: t,
                rows,
                cols,
            })
        };
        // Experts are a 3-D tensor: [cols, rows, n_experts].
        let bind_exps = |name: &str, rows: usize, cols: usize| -> Result<Bound> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?
                .clone();
            if t.dims().len() != 3 {
                bail!(
                    "{name}: expected a 3-D expert tensor, got dims {:?}",
                    t.dims()
                );
            }
            let got_cols = usize::try_from(t.dims()[0])
                .with_context(|| format!("{name} column count does not fit this host"))?;
            let got_rows = usize::try_from(t.dims()[1])
                .with_context(|| format!("{name} row count does not fit this host"))?;
            let got_experts = usize::try_from(t.dims()[2])
                .with_context(|| format!("{name} expert count does not fit this host"))?;
            if got_cols != cols || got_rows != rows || got_experts != cfg.n_experts {
                bail!(
                    "{name}: expected [{cols}, {rows}, {}], got {:?}",
                    cfg.n_experts,
                    t.dims()
                );
            }
            validate_element_count(name, rows, cols, cfg.n_experts)?;
            Ok(Bound {
                tensor: t,
                rows,
                cols,
            })
        };

        let mut layers = Vec::new();
        layers.try_reserve_exact(cfg.n_layers).map_err(|error| {
            anyhow::anyhow!(
                "cannot allocate {arch} layer index for {} blocks: {error}",
                cfg.n_layers
            )
        })?;
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let ffn = match profile {
                FeedForwardProfile::Dense | FeedForwardProfile::DenseVlText => FeedForward::Dense {
                    gate: bind(&p("ffn_gate.weight"), cfg.expert_ff, d)?,
                    up: bind(&p("ffn_up.weight"), cfg.expert_ff, d)?,
                    down: bind(&p("ffn_down.weight"), d, cfg.expert_ff)?,
                },
                FeedForwardProfile::Routed => FeedForward::Routed {
                    router: bind(&p("ffn_gate_inp.weight"), cfg.n_experts, d)?,
                    gate_exps: bind_exps(&p("ffn_gate_exps.weight"), cfg.expert_ff, d)?,
                    up_exps: bind_exps(&p("ffn_up_exps.weight"), cfg.expert_ff, d)?,
                    down_exps: bind_exps(&p("ffn_down_exps.weight"), d, cfg.expert_ff)?,
                },
            };
            layers.push(Layer {
                attn_norm: bind(&p("attn_norm.weight"), 1, d)?,
                wq: bind(&p("attn_q.weight"), q_out, d)?,
                wk: bind(&p("attn_k.weight"), kv_out, d)?,
                wv: bind(&p("attn_v.weight"), kv_out, d)?,
                q_norm: bind(&p("attn_q_norm.weight"), 1, cfg.head_dim)?,
                k_norm: bind(&p("attn_k_norm.weight"), 1, cfg.head_dim)?,
                wo: bind(&p("attn_output.weight"), d, q_out)?,
                ffn_norm: bind(&p("ffn_norm.weight"), 1, d)?,
                ffn,
            });
        }

        let embed = bind("token_embd.weight", cfg.vocab, d)?;
        let output = if has_output {
            bind("output.weight", cfg.vocab, d)?
        } else {
            // Canonical Qwen GGUFs omit `output.weight` when logits share the token
            // embedding matrix. Keep the same immutable locator rather than inventing
            // a duplicate read or rejecting a valid tied checkpoint.
            embed.clone()
        };

        Ok(Qwen3Moe {
            architecture: match profile {
                FeedForwardProfile::Dense => QwenArchitecture::Qwen3,
                FeedForwardProfile::DenseVlText => QwenArchitecture::Qwen3VlText,
                FeedForwardProfile::Routed => QwenArchitecture::Qwen3Moe,
            },
            checkpoint_id: gguf.checkpoint_id(),
            embed,
            out_norm: bind("output_norm.weight", 1, d)?,
            output,
            cfg,
            layers,
            checkpoint_bytes,
        })
    }

    /// Byte offset and length of ONE expert inside a 3-D expert tensor.
    ///
    /// Experts are contiguous slabs, so this is arithmetic rather than a lookup — which
    /// is what makes streaming one expert a single positional read with no index to
    /// consult, and no six-way scatter to coalesce.
    fn expert_slice(&self, b: &Bound, expert: usize) -> Result<(u64, u64)> {
        if expert >= self.cfg.n_experts {
            bail!(
                "expert index {expert} is outside checkpoint expert count {}",
                self.cfg.n_experts
            );
        }
        let (elems, bytes) = ggml_block_geometry(b.tensor.kind().0).with_context(|| {
            format!(
                "cannot compute expert stride for {}",
                b.tensor.kind().name()
            )
        })?;
        if !b.cols.is_multiple_of(elems) {
            bail!(
                "expert row width {} is not a whole number of {elems}-element blocks",
                b.cols
            );
        }
        let stride = b
            .rows
            .checked_mul(b.cols / elems)
            .and_then(|blocks| blocks.checked_mul(bytes))
            .context("expert encoded byte stride overflows")?;
        let stride = u64::try_from(stride).context("expert stride does not fit u64")?;
        let expert = u64::try_from(expert).context("expert index does not fit u64")?;
        let relative = stride
            .checked_mul(expert)
            .context("expert byte offset overflows")?;
        let relative_end = relative
            .checked_add(stride)
            .context("expert byte range overflows")?;
        if relative_end > b.tensor.nbytes() {
            bail!(
                "expert byte range {relative}..{relative_end} is outside tensor span {}",
                b.tensor.nbytes()
            );
        }
        let absolute = b
            .tensor
            .offset()
            .checked_add(relative)
            .context("expert absolute byte offset overflows")?;
        absolute
            .checked_add(stride)
            .context("expert absolute byte range overflows")?;
        Ok((absolute, stride))
    }

    /// Absolute offset and encoded stride for a layer's gate expert.
    pub fn gate_expert_slice(&self, layer: usize, expert: usize) -> Result<(u64, u64)> {
        let layer = self
            .layers
            .get(layer)
            .with_context(|| format!("layer {layer} is outside {} layers", self.layers.len()))?;
        match &layer.ffn {
            FeedForward::Routed { gate_exps, .. } => self.expert_slice(gate_exps, expert),
            FeedForward::Dense { .. } => bail!("dense qwen3 has no routed expert slices"),
        }
    }

    /// Total bytes of routed-expert weight in the checkpoint.
    ///
    /// The number that decides whether a model streams or fits, so it is reported rather
    /// than estimated.
    pub fn expert_bytes(&self) -> Result<u64> {
        let mut total = 0u64;
        for layer in &self.layers {
            let FeedForward::Routed {
                gate_exps,
                up_exps,
                down_exps,
                ..
            } = &layer.ffn
            else {
                bail!("dense qwen3 has no routed-expert byte total");
            };
            for tensor in [&gate_exps.tensor, &up_exps.tensor, &down_exps.tensor] {
                total = total
                    .checked_add(tensor.nbytes())
                    .context("total routed-expert bytes overflow")?;
            }
        }
        Ok(total)
    }
}

fn validate_element_count(name: &str, rows: usize, cols: usize, copies: usize) -> Result<()> {
    rows.checked_mul(cols)
        .and_then(|count| count.checked_mul(copies))
        .with_context(|| format!("{name}: element count overflows"))?;
    Ok(())
}

/// Whether a tensor belongs to the selected exact bias-free dense or routed profile.
fn supports_tensor_name(name: &str, n_layers: usize, profile: FeedForwardProfile) -> bool {
    if matches!(
        name,
        "token_embd.weight" | "output_norm.weight" | "output.weight"
    ) {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer, suffix)) = rest.split_once('.') else {
        return false;
    };
    let Ok(layer_index) = layer.parse::<usize>() else {
        return false;
    };
    if layer != layer_index.to_string() || layer_index >= n_layers {
        return false;
    }
    let common = matches!(
        suffix,
        "attn_norm.weight"
            | "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_q_norm.weight"
            | "attn_k_norm.weight"
            | "attn_output.weight"
            | "ffn_norm.weight"
    );
    common
        || match profile {
            FeedForwardProfile::Dense | FeedForwardProfile::DenseVlText => {
                matches!(
                    suffix,
                    "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight"
                )
            }
            FeedForwardProfile::Routed => matches!(
                suffix,
                "ffn_gate_inp.weight"
                    | "ffn_gate_exps.weight"
                    | "ffn_up_exps.weight"
                    | "ffn_down_exps.weight"
            ),
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_size_is_heads_over_kv_heads() {
        let cfg = Config {
            n_layers: 48,
            dim: 2048,
            n_heads: 32,
            n_kv_heads: 4,
            head_dim: 128,
            value_head_dim: 128,
            n_experts: 128,
            n_experts_used: 8,
            expert_ff: 768,
            shared_expert_ff: 0,
            vocab: 151936,
            eps: 1e-6,
            rope_base: 1e7,
            context: 262144,
        };
        assert_eq!(cfg.group(), 8);
        // 32 heads over 4 kv heads is 8 queries sharing each key/value pair.
        assert_eq!(cfg.n_heads, cfg.group() * cfg.n_kv_heads);
    }

    #[test]
    fn architecture_metadata_whitelist_excludes_unimplemented_semantics() {
        for unsupported in [
            "rope.scaling.type",
            "rope.scale_linear",
            "expert_weights_scale",
            "expert_weights_norm",
            "expert_gating_func",
            "swiglu_clamp_exp",
            "attention.sliding_window",
        ] {
            assert!(
                !supports_arch_metadata(unsupported, FeedForwardProfile::Routed),
                "{unsupported} must remain an explicit refusal until implemented"
            );
        }
    }

    #[test]
    fn tensor_manifest_rejects_unimplemented_semantic_branches() {
        for supported in [
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.47.ffn_down_exps.weight",
        ] {
            assert!(
                supports_tensor_name(supported, 48, FeedForwardProfile::Routed),
                "{supported}"
            );
        }
        for unsupported in [
            "blk.0.attn_q.bias",
            "blk.0.attn_output.bias",
            "blk.0.ffn_gate_inp.bias",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.ffn_up_shexp.weight",
            "blk.0.ffn_down_shexp.weight",
            "blk.48.attn_q.weight",
            "blk.00.attn_q.weight",
        ] {
            assert!(
                !supports_tensor_name(unsupported, 48, FeedForwardProfile::Routed),
                "{unsupported} must be refused until its semantics are implemented"
            );
        }
    }

    #[test]
    fn qwen3vl_text_has_its_own_metadata_and_dense_tensor_manifest() {
        let vl = FeedForwardProfile::DenseVlText;
        assert_eq!(vl.architecture(), "qwen3vl");
        for key in ["rope.dimension_sections", "n_deepstack_layers"] {
            assert!(supports_arch_metadata(key, vl));
            assert!(!supports_arch_metadata(key, FeedForwardProfile::Dense));
            assert!(!supports_arch_metadata(key, FeedForwardProfile::Routed));
        }
        for key in [
            "expert_count",
            "rope.scaling.type",
            "vision.embedding_length",
        ] {
            assert!(!supports_arch_metadata(key, vl));
        }
        for name in [
            "blk.0.ffn_gate.weight",
            "blk.1.attn_q_norm.weight",
            "output.weight",
        ] {
            assert!(supports_tensor_name(name, 3, vl));
        }
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.1.attn_k.bias",
            "v.patch_embd.weight",
        ] {
            assert!(!supports_tensor_name(name, 3, vl));
        }
    }

    #[test]
    fn qwen3vl_rejects_unsupported_rotary_and_deepstack_geometry() {
        let mut cfg = Config {
            n_layers: 3,
            dim: 256,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 128,
            value_head_dim: 128,
            n_experts: 0,
            n_experts_used: 0,
            expert_ff: 512,
            shared_expert_ff: 0,
            vocab: 151936,
            eps: 1e-6,
            rope_base: 5e6,
            context: 512,
        };
        let sections = Value::Arr(vec![Value::I(24), Value::U(20), Value::U(20), Value::U(0)]);
        assert!(validate_vl_geometry(&cfg, Some(&sections), 3).is_ok());
        for bad in [
            Value::U(64),
            Value::Arr(vec![Value::U(24), Value::U(20), Value::U(20)]),
            Value::Arr(vec![Value::U(24), Value::U(19), Value::U(21), Value::U(0)]),
            Value::Arr(vec![
                Value::U(24),
                Value::F(20.0),
                Value::U(20),
                Value::U(0),
            ]),
        ] {
            assert!(validate_vl_geometry(&cfg, Some(&bad), 3).is_err());
        }
        assert!(validate_vl_geometry(&cfg, None, 3).is_err());
        assert!(validate_vl_geometry(&cfg, Some(&sections), 0).is_err());
        assert!(validate_vl_geometry(&cfg, Some(&sections), 4).is_err());
        assert!(validate_vl_geometry(&cfg, Some(&sections), usize::MAX).is_err());
        cfg.n_layers = 2;
        assert!(validate_vl_geometry(&cfg, Some(&sections), 3).is_err());
        cfg.n_layers = 3;
        cfg.n_heads = usize::MAX;
        assert!(validate_vl_geometry(&cfg, Some(&sections), 3).is_err());
        cfg.n_heads = 4;
        cfg.head_dim = 64;
        assert!(validate_vl_geometry(&cfg, Some(&sections), 3).is_err());
    }

    #[test]
    fn qwen3vl_requires_template_boundaries_and_stop_id() {
        let eos = Value::U(151_645);
        let off = Value::Bool(false);
        assert!(validate_vl_boundaries(Some(&eos), None, Some(&off)).is_ok());
        assert!(validate_vl_boundaries(None, None, None).is_err());
        assert!(validate_vl_boundaries(Some(&Value::U(151_643)), None, None).is_err());
        for bad in [Value::Bool(true), Value::U(0)] {
            assert!(validate_vl_boundaries(Some(&eos), Some(&bad), None).is_err());
            assert!(validate_vl_boundaries(Some(&eos), None, Some(&bad)).is_err());
        }
        let mut names = VL_CHAT_MARKERS.map(|name| Value::Str(name.to_owned()));
        let kinds = [Value::U(3), Value::U(3)];
        assert!(validate_vl_controls(&names, &kinds, &VL_CHAT_MARKERS).is_ok());
        names.swap(0, 1);
        assert!(validate_vl_controls(&names, &kinds, &VL_CHAT_MARKERS).is_err());
    }

    #[test]
    fn qwen3vl_refuses_media_ids_and_mismatched_tokenizer_slots() {
        let mut names = VISION_CONTROLS.map(|name| Value::Str(name.to_owned()));
        let mut kinds = vec![Value::I(3); names.len()];
        assert!(validate_vl_controls(&names, &kinds, &VISION_CONTROLS).is_ok());
        kinds[2] = Value::U(4);
        assert!(validate_vl_controls(&names, &kinds, &VISION_CONTROLS).is_ok());
        kinds[2] = Value::I(1);
        assert!(validate_vl_controls(&names, &kinds, &VISION_CONTROLS).is_err());
        kinds[2] = Value::I(3);
        names.swap(3, 4);
        assert!(validate_vl_controls(&names, &kinds, &VISION_CONTROLS).is_err());
        let vl = QwenArchitecture::Qwen3VlText;
        assert!(vl.validate_text_tokens(&[151_651, 151_657]).is_ok());
        for id in 151_652..=151_656 {
            let prompt = [9707, id, 0];
            assert!(vl
                .validate_text_tokens(&prompt)
                .unwrap_err()
                .is::<VisualTokenInText>());
            for other in [QwenArchitecture::Qwen3, QwenArchitecture::Qwen3Moe] {
                assert!(other.validate_text_tokens(&prompt).is_ok());
            }
        }
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN3_VL_MODEL pointing to Qwen3-VL-8B-Instruct GGUF"]
    fn real_qwen3vl_text_manifest_and_controls() -> Result<()> {
        let path = std::env::var_os("BEHOLDD_QWEN3_VL_MODEL")
            .context("set BEHOLDD_QWEN3_VL_MODEL to the Qwen3-VL-8B-Instruct GGUF")?;
        let checkpoint = Gguf::open(std::path::PathBuf::from(path))?;
        let model = QwenModel::load(&checkpoint)?;
        model.validate_device(&beholdd_backend::cpu::Cpu::new())?;
        assert_eq!(model.architecture(), QwenArchitecture::Qwen3VlText);
        assert_eq!(checkpoint.len(), 399);
        let cfg = model.config();
        assert_eq!(
            (cfg.n_layers(), cfg.dim(), cfg.feed_forward_length()),
            (36, 4096, 12288)
        );
        assert_eq!(
            (cfg.n_heads(), cfg.n_kv_heads(), cfg.head_dim()),
            (32, 8, 128)
        );
        assert_eq!(cfg.vocab(), 151936);
        let tokenizer = crate::Qwen2Tokenizer::from_gguf(&checkpoint)?;
        assert_eq!(tokenizer.eos_token_id(), 151645);
        assert!(!tokenizer.adds_bos_token());
        let hello = tokenizer.encode("Hello", true)?;
        assert_eq!(hello, [9707]);
        model.validate_text_tokens(&hello)?;
        for (index, control) in VISION_CONTROLS.iter().enumerate() {
            let ids = tokenizer.encode(control, true)?;
            assert_eq!(ids, [VISION_START + index as u32]);
            assert!(model.validate_text_tokens(&ids).is_err());
        }
        // Shared CPU arithmetic must not admit this checkpoint to the bounded
        // Qwen3 HAG graph, even for an otherwise valid short context.
        let failure = model
            .dense_model_plan_on_demand(8, 256)
            .err()
            .context("qwen3vl unexpectedly accepted as a dense HAG checkpoint")?;
        assert!(failure.to_string().contains("exact qwen3 architecture"));
        assert!(model.dense_attention_plan(0).is_err());
        assert!(model.dense_ffn_plan(0).is_err());
        assert!(model.vocabulary_plan(256).is_err());
        Ok(())
    }

    #[test]
    fn dense_and_routed_manifests_are_disjoint() {
        for dense in [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ] {
            assert!(supports_tensor_name(dense, 1, FeedForwardProfile::Dense));
            assert!(!supports_tensor_name(dense, 1, FeedForwardProfile::Routed));
        }
        for routed in [
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            assert!(supports_tensor_name(routed, 1, FeedForwardProfile::Routed));
            assert!(!supports_tensor_name(routed, 1, FeedForwardProfile::Dense));
        }
        assert!(!supports_arch_metadata(
            "expert_count",
            FeedForwardProfile::Dense
        ));
        assert!(supports_arch_metadata(
            "expert_count",
            FeedForwardProfile::Routed
        ));
    }
}
