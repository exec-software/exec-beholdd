//! Header-only binding and cache sizing for Laguna S 2.1 GGUF.
//!
//! This gate validates the indexed tensor graph without reading weights.
//! A bound layout is suitable for CPU/GPU reference work, but does not
//! advertise generation support.

use anyhow::{bail, Context, Result};
use beholdd_format::{gguf::Value, Gguf};

pub mod ops;
pub mod reference;

/// Number of repeating attention blocks.
const BLOCKS: usize = 48;
const MODEL_WIDTH: u64 = 3072;
const HEAD_WIDTH: u64 = 128;
const KV_HEADS: u64 = 8;
const EXPERTS: usize = 256;
const ACTIVE_EXPERTS: usize = 10;
const ROUTED_SCALE: f32 = 2.5;
const EXPERT_WIDTH: u64 = 1024;
const DENSE_WIDTH: u64 = 12288;
const VOCABULARY: u64 = 100352;
const WINDOW: u64 = 512;

/// Layout of the checkpoint's vocabulary, attention and routed FFN tensors.
#[derive(Debug, PartialEq, Eq)]
pub struct LagunaLayout {
    /// Tokens declared by the checkpoint, rather than the model family maximum.
    pub context: u64,
    /// Number of full attention layers.
    pub full_layers: u64,
    /// Number of sliding attention layers.
    pub sliding_layers: u64,
    /// Width of each sliding attention layer's window.
    pub sliding_window: u64,
    /// Total packed tensor bytes across the checkpoint, excluding file headers and alignment.
    pub weight_bytes: u64,
}

/// KV layouts compared for sizing. These types do not select a runtime backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheEncoding {
    /// 16-bit floating-point keys and values.
    F16,
    /// Signed 8-bit values with one f16 scale per group of 32.
    Q8_0,
}

impl LagunaLayout {
    /// Verify the S 2.1 tensor graph described by the local GGUF.
    ///
    /// The full/sliding pattern, dimensions and routing settings are part of
    /// the specific serving graph. Other Laguna derivatives must qualify
    /// their own layouts instead of passing as S 2.1 on an architecture tag.
    pub fn bind(gguf: &Gguf) -> Result<Self> {
        if gguf.arch() != Some("laguna") {
            bail!("expected a laguna GGUF");
        }
        let integer = |field: &str| {
            gguf.kv(field)
                .and_then(|value| value.as_u64())
                .with_context(|| format!("missing integer laguna.{field}"))
        };
        for (field, expected) in [
            ("block_count", BLOCKS as u64),
            ("embedding_length", MODEL_WIDTH),
            ("attention.key_length", HEAD_WIDTH),
            ("attention.value_length", HEAD_WIDTH),
            ("attention.head_count_kv", KV_HEADS),
            ("attention.sliding_window", WINDOW),
            ("expert_count", EXPERTS as u64),
            ("expert_used_count", ACTIVE_EXPERTS as u64),
            ("expert_gating_func", 2),
            ("expert_feed_forward_length", EXPERT_WIDTH),
            ("expert_shared_feed_forward_length", EXPERT_WIDTH),
            ("leading_dense_block_count", 1),
            ("feed_forward_length", DENSE_WIDTH),
            ("rope.dimension_count", 64),
            ("rope.dimension_count_swa", HEAD_WIDTH),
            ("vocab_size", VOCABULARY),
        ] {
            let actual = integer(field)?;
            if actual != expected {
                bail!("Laguna S 2.1 expects laguna.{field}={expected}, found {actual}");
            }
        }
        let context = integer("context_length")?;
        if context == 0 {
            bail!("Laguna context must be positive");
        }
        if gguf.kv("expert_weights_norm") != Some(&Value::Bool(true))
            || gguf.kv("expert_weights_scale").and_then(Value::as_f64)
                != Some(f64::from(ROUTED_SCALE))
        {
            bail!(
                "Laguna S 2.1 needs normalized router weights and a routed scale of {ROUTED_SCALE}"
            );
        }
        if gguf.kv("attention.sliding_window_pattern").is_some() {
            bail!("this layout gate expects Laguna's default sliding layer pattern");
        }
        let heads = gguf
            .kv("attention.head_count")
            .and_then(|value| value.as_arr())
            .context("Laguna S 2.1 needs a query-head count for each block")?;
        if heads.len() != BLOCKS {
            bail!("Laguna query-head table must have {BLOCKS} entries");
        }

        let tensor = |name: &str, shape: &[u64]| -> Result<()> {
            let entry = gguf
                .get(name)
                .with_context(|| format!("missing Laguna tensor {name}"))?;
            if entry.dims() != shape {
                bail!(
                    "Laguna tensor {name} has shape {:?}, expected {shape:?}",
                    entry.dims()
                );
            }
            Ok(())
        };
        tensor("token_embd.weight", &[MODEL_WIDTH, VOCABULARY])?;
        tensor("output.weight", &[MODEL_WIDTH, VOCABULARY])?;
        tensor("output_norm.weight", &[MODEL_WIDTH])?;
        for (block, head_count) in heads.iter().enumerate() {
            let query_heads = if block % 4 == 0 { 48 } else { 72 };
            if head_count.as_u64() != Some(query_heads) {
                bail!("Laguna block {block} expects {query_heads} query heads");
            }
            let query_width = query_heads * HEAD_WIDTH;
            let kv_width = KV_HEADS * HEAD_WIDTH;
            let block_tensor =
                |name: &str, shape: &[u64]| tensor(&format!("blk.{block}.{name}"), shape);
            block_tensor("attn_norm.weight", &[MODEL_WIDTH])?;
            block_tensor("attn_q.weight", &[MODEL_WIDTH, query_width])?;
            block_tensor("attn_q_norm.weight", &[HEAD_WIDTH])?;
            block_tensor("attn_k.weight", &[MODEL_WIDTH, kv_width])?;
            block_tensor("attn_k_norm.weight", &[HEAD_WIDTH])?;
            block_tensor("attn_v.weight", &[MODEL_WIDTH, kv_width])?;
            block_tensor("attn_output.weight", &[query_width, MODEL_WIDTH])?;
            block_tensor("attn_gate.weight", &[MODEL_WIDTH, query_heads])?;
            block_tensor("ffn_norm.weight", &[MODEL_WIDTH])?;
            if block == 0 {
                block_tensor("ffn_gate.weight", &[MODEL_WIDTH, DENSE_WIDTH])?;
                block_tensor("ffn_up.weight", &[MODEL_WIDTH, DENSE_WIDTH])?;
                block_tensor("ffn_down.weight", &[DENSE_WIDTH, MODEL_WIDTH])?;
            } else {
                block_tensor("ffn_gate_inp.weight", &[MODEL_WIDTH, EXPERTS as u64])?;
                block_tensor("exp_probs_b.bias", &[EXPERTS as u64])?;
                block_tensor(
                    "ffn_gate_exps.weight",
                    &[MODEL_WIDTH, EXPERT_WIDTH, EXPERTS as u64],
                )?;
                block_tensor(
                    "ffn_up_exps.weight",
                    &[MODEL_WIDTH, EXPERT_WIDTH, EXPERTS as u64],
                )?;
                block_tensor(
                    "ffn_down_exps.weight",
                    &[EXPERT_WIDTH, MODEL_WIDTH, EXPERTS as u64],
                )?;
                block_tensor("ffn_gate_shexp.weight", &[MODEL_WIDTH, EXPERT_WIDTH])?;
                block_tensor("ffn_up_shexp.weight", &[MODEL_WIDTH, EXPERT_WIDTH])?;
                block_tensor("ffn_down_shexp.weight", &[EXPERT_WIDTH, MODEL_WIDTH])?;
            }
        }
        let weight_bytes = gguf
            .names()
            .try_fold(0u64, |total, name| {
                total.checked_add(gguf.get(name)?.nbytes())
            })
            .context("Laguna packed weight byte count overflow")?;
        let full_layers = BLOCKS as u64 / 4;
        Ok(Self {
            context,
            full_layers,
            sliding_layers: BLOCKS as u64 - full_layers,
            sliding_window: WINDOW,
            weight_bytes,
        })
    }

    /// One sequence of keys and values, with windowed layers retaining only
    /// their live window. Excludes padding, activations and allocator overhead.
    ///
    /// This is valid for a capacity estimate beyond `context`, but the
    /// checkpoint must match that context before such a request can run.
    pub fn cache_bytes(&self, tokens: u64, encoding: CacheEncoding) -> Option<u64> {
        self.cache_layers(tokens, encoding)?
            .into_iter()
            .try_fold(0u64, u64::checked_add)
    }

    /// One sequence's KV payload in model block order.
    pub fn cache_layers(&self, tokens: u64, encoding: CacheEncoding) -> Option<Vec<u64>> {
        let values_per_layer_token = KV_HEADS * HEAD_WIDTH * 2;
        let bytes_per_layer_token = match encoding {
            CacheEncoding::F16 => values_per_layer_token * 2,
            CacheEncoding::Q8_0 => values_per_layer_token / 32 * 34,
        };
        let full_bytes = tokens.checked_mul(bytes_per_layer_token)?;
        let window_bytes = tokens.min(self.sliding_window) * bytes_per_layer_token;
        Some(
            (0..BLOCKS)
                .map(|layer| {
                    if layer % 4 == 0 {
                        full_bytes
                    } else {
                        window_bytes
                    }
                })
                .collect(),
        )
    }
}
