//! Strict binder for `mimo2` checkpoints (MiMo-V2 family).
//!
//! A level-2 architecture of its own rather than a widening of the Qwen core, for the
//! reasons recorded in ADR-0002: values are narrower than keys, key/value head counts vary
//! per layer, a third of each head is rotated with one of two bases depending on the
//! layer's attention type, and routing is sigmoid with a scaling factor rather than
//! softmax top-k. The Qwen core already refuses `attention.sliding_window` and
//! `expert_gating_func` by name; this module is what those refusals were waiting for.
//!
//! This is gate G1 — binding only. Nothing here executes a block; `Config::from_gguf`
//! reads what the checkpoint declares and refuses, by name, whatever it cannot honour yet,
//! so that an unimplemented semantic is an error a person can act on rather than a wrong
//! number that decodes into plausible text.

use anyhow::{bail, Context, Result};
use beholdd_format::gguf::{Gguf, Value};

/// What binding needs from a checkpoint: its architecture tag, its architecture-scoped
/// metadata, and the shape of the embedding.
///
/// A seam rather than a direct `Gguf` dependency so that the refusals below can be tested
/// against transcribed headers. A `Gguf` is a file; the binder's job is arithmetic about
/// numbers in it, and that job should not require 156 GiB on disk to exercise.
pub trait Header {
    /// `general.architecture`.
    fn arch(&self) -> Option<&str>;
    /// A metadata value by its architecture-scoped suffix, e.g. `attention.head_count`.
    fn kv(&self, suffix: &str) -> Option<&Value>;
    /// Dimensions of `token_embd.weight`, fastest-varying first.
    fn embedding_dims(&self) -> Option<&[u64]>;
}

impl Header for Gguf {
    fn arch(&self) -> Option<&str> {
        Gguf::arch(self)
    }
    fn kv(&self, suffix: &str) -> Option<&Value> {
        Gguf::kv(self, suffix)
    }
    fn embedding_dims(&self) -> Option<&[u64]> {
        self.get("token_embd.weight").map(|t| t.dims())
    }
}

/// How a block attends: over everything, or over a fixed window with a sink bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    /// Every position attends to every earlier position.
    Full,
    /// Each position attends to the last `window` positions, plus a learned sink.
    SlidingWindow,
}

/// One block's attention shape. MiMo varies these per layer, which is the first reason
/// this cannot be a Qwen `Config` with extra fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    /// Which attention this block uses.
    pub attention: Attention,
    /// Key/value heads in this block. Query heads are constant across blocks.
    pub n_kv_heads: usize,
}

/// Shapes and hyperparameters, read from the checkpoint rather than assumed.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Per-block attention shape, in block order. Its length is the block count.
    pub blocks: Vec<Block>,
    /// Hidden width.
    pub dim: usize,
    /// Query heads, constant across blocks.
    pub n_heads: usize,
    /// Per-head key width.
    pub key_head_dim: usize,
    /// Per-head value width. Narrower than the key width in every MiMo V2 checkpoint.
    pub value_head_dim: usize,
    /// Rotated dimensions per head. The rest of the head carries no position.
    pub rope_dim: usize,
    /// RoPE base for full-attention blocks.
    pub rope_base: f64,
    /// RoPE base for sliding-window blocks. MiMo uses a much smaller one.
    pub rope_base_swa: f64,
    /// Attention window for sliding-window blocks.
    pub window: usize,
    /// Scale applied to attention values.
    pub value_scale: f32,
    /// Routed experts per block.
    pub n_experts: usize,
    /// Experts evaluated per token.
    pub n_experts_used: usize,
    /// Inner width of one routed expert.
    pub expert_ff: usize,
    /// Inner width of the dense feed-forward, where a block has one.
    pub feed_forward: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Maximum positions the checkpoint claims.
    pub context: usize,
}

/// The architecture tag this module binds.
pub const ARCHITECTURE: &str = "mimo2";

/// `expert_gating_func = 2` is sigmoid. Softmax (1) is the Qwen core's and is not this.
const GATING_SIGMOID: u64 = 2;

impl Config {
    /// Read from GGUF metadata. Every semantic hyperparameter is required: a MiMo
    /// checkpoint that omits one is not a MiMo checkpoint we can execute, and guessing a
    /// default here is how an architecture quietly computes something else.
    pub fn from_header(g: &impl Header) -> Result<Config> {
        let arch = g.arch().context("checkpoint has no general.architecture")?;
        if arch != ARCHITECTURE {
            bail!("this loader is for {ARCHITECTURE}, checkpoint says {arch}");
        }
        refuse_unimplemented(g)?;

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
        let need_f64 = |k: &str| -> Result<f64> {
            g.kv(k)
                .and_then(|v| v.as_f64())
                .with_context(|| format!("missing {arch}.{k}"))
        };

        let n_layers = need_usize("block_count")?;
        let n_heads = need_usize("attention.head_count")?;
        let key_head_dim = need_usize("attention.key_length")?;
        let value_head_dim = need_usize("attention.value_length")?;
        let rope_dim = need_usize("rope.dimension_count")?;
        if rope_dim > key_head_dim {
            bail!("{arch}.rope.dimension_count={rope_dim} exceeds the {key_head_dim}-wide key head");
        }
        if rope_dim % 2 != 0 {
            bail!("{arch}.rope.dimension_count={rope_dim} is odd; rotation takes pairs");
        }

        let kv_heads = per_layer(g, "attention.head_count_kv", n_layers)?;
        let pattern = per_layer(g, "attention.sliding_window_pattern", n_layers)?;
        let blocks = kv_heads
            .iter()
            .zip(pattern.iter())
            .map(|(&n_kv_heads, &windowed)| {
                if n_kv_heads == 0 {
                    bail!("{arch} declares a block with no key/value heads");
                }
                if n_heads % n_kv_heads != 0 {
                    bail!(
                        "{arch} block has {n_heads} query heads over {n_kv_heads} key/value heads, \
                         which do not group evenly"
                    );
                }
                Ok(Block {
                    // The pattern marks sliding-window blocks with 1 and full blocks with 0.
                    attention: if windowed == 1 { Attention::SlidingWindow } else { Attention::Full },
                    n_kv_heads,
                })
            })
            .collect::<Result<Vec<Block>>>()?;

        let dims = g
            .embedding_dims()
            .context("no token_embd.weight to size the vocabulary from")?;
        if dims.len() != 2 {
            bail!("token_embd.weight must be 2-D, checkpoint has {dims:?}");
        }
        let vocab = usize::try_from(dims[1])
            .context("token_embd.weight vocabulary does not fit this host")?;

        let gating = need("expert_gating_func")?;
        if gating != GATING_SIGMOID {
            bail!("{arch}.expert_gating_func={gating} is not the sigmoid routing this binds");
        }

        Ok(Config {
            blocks,
            dim: need_usize("embedding_length")?,
            n_heads,
            key_head_dim,
            value_head_dim,
            rope_dim,
            rope_base: need_f64("rope.freq_base")?,
            rope_base_swa: need_f64("rope.freq_base_swa")?,
            window: need_usize("attention.sliding_window")?,
            value_scale: need_f64("attention.value_scale")? as f32,
            n_experts: need_usize("expert_count")?,
            n_experts_used: need_usize("expert_used_count")?,
            expert_ff: need_usize("expert_feed_forward_length")?,
            feed_forward: need_usize("feed_forward_length")?,
            vocab,
            eps: need_f64("attention.layer_norm_rms_epsilon")? as f32,
            context: need_usize("context_length")?,
        })
    }

    /// Blocks in this checkpoint.
    pub fn n_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Query heads sharing each key/value pair in `layer`.
    pub fn group(&self, layer: usize) -> Result<usize> {
        let block = self
            .blocks
            .get(layer)
            .with_context(|| format!("layer {layer} is past the {} in this model", self.blocks.len()))?;
        Ok(self.n_heads / block.n_kv_heads)
    }

    /// The RoPE base `layer` rotates with. Sliding-window blocks use the shorter one.
    pub fn rope_base_for(&self, layer: usize) -> Result<f64> {
        let block = self
            .blocks
            .get(layer)
            .with_context(|| format!("layer {layer} is past the {} in this model", self.blocks.len()))?;
        Ok(match block.attention {
            Attention::Full => self.rope_base,
            Attention::SlidingWindow => self.rope_base_swa,
        })
    }

    /// Experts evaluated per token as a fraction of those stored — what makes streaming
    /// the routed weights worth the latency.
    pub fn activation(&self) -> f64 {
        if self.n_experts == 0 {
            return 1.0;
        }
        self.n_experts_used as f64 / self.n_experts as f64
    }
}

/// Read a per-layer integer array, accepting a single value as "the same for every block".
///
/// GGUF writers emit these as arrays for hybrid models and as scalars for uniform ones;
/// both are honest descriptions, and a binder that accepted only one shape would refuse
/// checkpoints it can execute.
fn per_layer(g: &impl Header, key: &str, n_layers: usize) -> Result<Vec<usize>> {
    let value = g.kv(key).with_context(|| format!("missing mimo2.{key}"))?;
    let values: Vec<usize> = match value {
        Value::Arr(items) => items
            .iter()
            .map(|item| {
                let raw = item
                    .as_u64()
                    .with_context(|| format!("mimo2.{key} holds a non-integer"))?;
                usize::try_from(raw).with_context(|| format!("mimo2.{key}={raw} does not fit this host"))
            })
            .collect::<Result<Vec<usize>>>()?,
        other => {
            let raw = other
                .as_u64()
                .with_context(|| format!("mimo2.{key} is neither an integer nor an array"))?;
            let one = usize::try_from(raw)
                .with_context(|| format!("mimo2.{key}={raw} does not fit this host"))?;
            vec![one; n_layers]
        }
    };
    if values.len() != n_layers {
        bail!(
            "mimo2.{key} describes {} blocks but the checkpoint has {n_layers}",
            values.len()
        );
    }
    Ok(values)
}

/// Metadata whose meaning this binder does not implement yet.
///
/// Presence is refused rather than ignored: a checkpoint carrying one of these computes
/// something this module would not, and silently binding it is how a model "works" while
/// answering differently. Each entry leaves with its own implementation.
fn refuse_unimplemented(g: &impl Header) -> Result<()> {
    const UNIMPLEMENTED: [&str; 6] = [
        "rope.scaling.type",
        "rope.scaling.factor",
        "expert_shared_feed_forward_length",
        "expert_weights_norm",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
    ];
    for key in UNIMPLEMENTED {
        if g.kv(key).is_some() {
            bail!("mimo2.{key} is present and this loader does not implement it yet");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A transcribed header. Everything the binder reads, and nothing it does not.
    struct Fixture {
        arch: String,
        meta: BTreeMap<String, Value>,
        embedding: Vec<u64>,
    }

    impl Header for Fixture {
        fn arch(&self) -> Option<&str> {
            Some(&self.arch)
        }
        fn kv(&self, suffix: &str) -> Option<&Value> {
            self.meta.get(suffix)
        }
        fn embedding_dims(&self) -> Option<&[u64]> {
            Some(&self.embedding)
        }
    }

    /// The real checkpoint's header, transcribed. Every number here was read out of
    /// MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf, so a change that would stop the model
    /// we actually have from binding fails here rather than after a 156 GiB load.
    fn mimo(n_layers: usize) -> Fixture {
        let windowed = |i: usize| u64::from(i % 5 != 0);
        let meta = [
            ("block_count", Value::U(n_layers as u64)),
            ("embedding_length", Value::U(4096)),
            ("feed_forward_length", Value::U(16384)),
            ("attention.head_count", Value::U(64)),
            (
                "attention.head_count_kv",
                Value::Arr((0..n_layers).map(|i| Value::U(if windowed(i) == 1 { 8 } else { 4 })).collect()),
            ),
            ("attention.key_length", Value::U(192)),
            ("attention.value_length", Value::U(128)),
            ("attention.sliding_window", Value::U(128)),
            (
                "attention.sliding_window_pattern",
                Value::Arr((0..n_layers).map(|i| Value::U(windowed(i))).collect()),
            ),
            ("attention.value_scale", Value::F(0.707)),
            ("attention.layer_norm_rms_epsilon", Value::F(1e-6)),
            ("rope.dimension_count", Value::U(64)),
            ("rope.freq_base", Value::F(1e7)),
            ("rope.freq_base_swa", Value::F(1e4)),
            ("expert_count", Value::U(256)),
            ("expert_used_count", Value::U(8)),
            ("expert_feed_forward_length", Value::U(2048)),
            ("expert_gating_func", Value::U(2)),
            ("context_length", Value::U(1_048_576)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        Fixture { arch: ARCHITECTURE.into(), meta, embedding: vec![4096, 152_576] }
    }

    fn with(n_layers: usize, key: &str, value: Value) -> Fixture {
        let mut f = mimo(n_layers);
        f.meta.insert(key.into(), value);
        f
    }

    #[test]
    fn the_real_checkpoints_header_binds() {
        let cfg = Config::from_header(&mimo(48)).expect("the checkpoint we have must bind");

        assert_eq!(cfg.n_layers(), 48);
        assert_eq!(cfg.key_head_dim, 192);
        assert_eq!(cfg.value_head_dim, 128, "values are narrower than keys");
        assert_eq!(cfg.rope_dim, 64, "a third of each head is rotated");
        assert_eq!(cfg.vocab, 152_576);
        assert_eq!(cfg.n_experts, 256);
        assert_eq!(cfg.n_experts_used, 8);
        assert!((cfg.activation() - 0.031_25).abs() < 1e-9);
        assert!((cfg.value_scale - 0.707).abs() < 1e-6);
        assert_eq!(cfg.window, 128);

        // Block 0 is full attention with 4 kv heads; block 1 is windowed with 8.
        assert_eq!(cfg.blocks[0], Block { attention: Attention::Full, n_kv_heads: 4 });
        assert_eq!(cfg.blocks[1], Block { attention: Attention::SlidingWindow, n_kv_heads: 8 });
        assert_eq!(cfg.group(0).unwrap(), 16);
        assert_eq!(cfg.group(1).unwrap(), 8);

        // The two bases are not interchangeable: a windowed block rotating at 1e7 would
        // attend over the wrong positions while looking entirely healthy.
        assert_eq!(cfg.rope_base_for(0).unwrap(), 1e7);
        assert_eq!(cfg.rope_base_for(1).unwrap(), 1e4);
    }

    #[test]
    fn a_uniform_scalar_describes_every_block() {
        let mut f = mimo(4);
        f.meta.insert("attention.head_count_kv".into(), Value::U(8));
        f.meta.insert("attention.sliding_window_pattern".into(), Value::U(1));
        let cfg = Config::from_header(&f).expect("a uniform checkpoint is still a checkpoint");
        assert!(cfg.blocks.iter().all(|b| b.attention == Attention::SlidingWindow));
        assert!(cfg.blocks.iter().all(|b| b.n_kv_heads == 8));
    }

    #[test]
    fn a_per_layer_array_of_the_wrong_length_is_refused() {
        let f = with(48, "attention.head_count_kv", Value::Arr(vec![Value::U(4); 47]));
        let error = Config::from_header(&f).expect_err("47 blocks described for 48 must not bind");
        assert!(format!("{error:#}").contains("describes 47 blocks"), "{error:#}");
    }

    #[test]
    fn softmax_routing_is_not_this_architecture() {
        let f = with(4, "expert_gating_func", Value::U(1));
        let error = Config::from_header(&f).expect_err("softmax gating must not bind as sigmoid");
        assert!(format!("{error:#}").contains("expert_gating_func=1"), "{error:#}");
    }

    #[test]
    fn heads_that_do_not_group_evenly_are_refused() {
        let f = with(4, "attention.head_count_kv", Value::Arr(vec![Value::U(5); 4]));
        let error = Config::from_header(&f).expect_err("64 query heads over 5 kv heads must not bind");
        assert!(format!("{error:#}").contains("do not group evenly"), "{error:#}");
    }

    #[test]
    fn rotating_more_than_the_head_is_refused() {
        let f = with(4, "rope.dimension_count", Value::U(256));
        let error = Config::from_header(&f).expect_err("rotating 256 of a 192-wide head must not bind");
        assert!(format!("{error:#}").contains("exceeds the 192-wide key head"), "{error:#}");
    }

    #[test]
    fn unimplemented_semantics_are_refused_by_name() {
        for key in ["rope.scaling.type", "expert_shared_feed_forward_length", "attention.kv_lora_rank"] {
            let f = with(4, key, Value::U(1));
            let error = Config::from_header(&f)
                .unwrap_err_or_else_panic(key);
            assert!(format!("{error:#}").contains(key), "{error:#}");
        }
    }

    #[test]
    fn a_missing_hyperparameter_is_an_error_not_a_default() {
        let mut f = mimo(4);
        f.meta.remove("attention.value_scale");
        let error = Config::from_header(&f).expect_err("a missing value scale must not default to 1.0");
        assert!(format!("{error:#}").contains("value_scale"), "{error:#}");
    }

    /// `expect_err` with a message naming the metadata key, so a regression says which
    /// refusal stopped holding rather than only that one did.
    trait UnwrapErr<T> {
        fn unwrap_err_or_else_panic(self, key: &str) -> anyhow::Error;
    }
    impl<T: std::fmt::Debug> UnwrapErr<T> for Result<T> {
        fn unwrap_err_or_else_panic(self, key: &str) -> anyhow::Error {
            match self {
                Ok(bound) => panic!("{key} must be refused, not ignored; it bound as {bound:?}"),
                Err(error) => error,
            }
        }
    }
}
