//! Indexed GGUF layout for the DeepSeek V4 Flash text model.
//!
//! This module binds the local 43-layer, no-draft GGUF variant. It does not
//! register a generation runtime or load the model's weight payload.

use anyhow::{bail, Context, Result};
use beholdd_format::{gguf::Value, Gguf};

pub mod block;
pub mod csa;
pub mod dense_attention;
pub mod dense_block;
pub mod ffn;
pub mod first_token;
pub mod hca;
pub mod head;
mod hyper;
pub mod indexed_attention;
pub mod indexer;
pub mod model;
pub mod ops;
pub mod raw_block;
mod raw_swa;
mod weights;

const BLOCK_COUNT: usize = 43;
const HASH_LAYERS: usize = 3;
const WIDTH: u64 = 4096;
const HEADS: u64 = 64;
const HEAD_WIDTH: u64 = 512;
const INDEX_WIDTH: u64 = 128;
const QUERY_RANK: u64 = 1024;
const OUTPUT_WIDTH: u64 = 8192;
const EXPERT_WIDTH: u64 = 2048;
const EXPERT_COUNT: usize = 256;
const ROUTES: usize = 6;
const VOCABULARY: u64 = 129280;
const WINDOW: u64 = 128;
const INDEX_TOP_K: usize = 512;
const HYPER_STREAMS: u64 = 4;
const HYPER_WIDTH: u64 = WIDTH * HYPER_STREAMS;
const HYPER_MIX: u64 = HYPER_STREAMS * (HYPER_STREAMS + 2);
const ROUTED_SCALE: f32 = 1.5;

/// The attention graph a layer's compressed ratios select.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionKind {
    /// Recent uncompressed window.
    Window,
    /// Four-token compression with a learned sparse indexer.
    Indexed,
    /// 128-token compression with dense attention over compressed history.
    Compressed,
}

/// Bounded, metadata-only layout and memory inputs from the checkpoint.
#[derive(Debug)]
pub struct DeepSeek4Layout {
    /// Maximum sequence length advertised by the GGUF.
    pub context: u64,
    /// Attention per layer, from the GGUF compression ratio array.
    pub attention: [AttentionKind; BLOCK_COUNT],
    /// Packed weight payload size across shards.
    pub weight_bytes: u64,
}

impl DeepSeek4Layout {
    /// Verify the 43 serving layers' tensor shapes for the Flash text GGUF.
    pub fn bind(gguf: &Gguf) -> Result<Self> {
        if gguf.arch() != Some("deepseek4") {
            bail!("expected a deepseek4 GGUF");
        }
        let integer = |field: &str| {
            gguf.kv(field)
                .and_then(Value::as_u64)
                .with_context(|| format!("missing integer deepseek4.{field}"))
        };
        for (name, expected) in [
            ("block_count", BLOCK_COUNT as u64),
            ("embedding_length", WIDTH),
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", 1),
            ("attention.key_length", HEAD_WIDTH),
            ("attention.value_length", HEAD_WIDTH),
            ("attention.q_lora_rank", QUERY_RANK),
            ("attention.output_group_count", 8),
            ("attention.output_lora_rank", 1024),
            ("attention.sliding_window", WINDOW),
            ("attention.indexer.head_count", HEADS),
            ("attention.indexer.key_length", INDEX_WIDTH),
            ("attention.indexer.top_k", INDEX_TOP_K as u64),
            ("expert_count", EXPERT_COUNT as u64),
            ("expert_used_count", ROUTES as u64),
            ("expert_feed_forward_length", EXPERT_WIDTH),
            ("expert_shared_count", 1),
            ("expert_gating_func", 4),
            ("hash_layer_count", HASH_LAYERS as u64),
            ("hyper_connection.count", HYPER_STREAMS),
            ("hyper_connection.sinkhorn_iterations", 20),
            ("rope.dimension_count", 64),
        ] {
            let actual = integer(name)?;
            if actual != expected {
                bail!("DeepSeek V4 Flash expects deepseek4.{name}={expected}, found {actual}");
            }
        }
        if gguf.kv("expert_weights_norm") != Some(&Value::Bool(true))
            || gguf.kv("expert_weights_scale").and_then(Value::as_f64)
                != Some(f64::from(ROUTED_SCALE))
        {
            bail!("DeepSeek V4 Flash requires normalized routed weights with a 1.5 output scale");
        }
        if gguf.names().any(|name| name.contains(".nextn.")) {
            bail!("the DeepSeek V4 Flash layout gate does not bind speculative draft tensors");
        }
        let context = integer("context_length")?;
        if context == 0 {
            bail!("DeepSeek V4 Flash context must be positive");
        }
        let ratios = gguf
            .kv("attention.compress_ratios")
            .and_then(Value::as_arr)
            .context("DeepSeek V4 Flash requires per-layer compression ratios")?;
        if ratios.len() < BLOCK_COUNT
            || ratios[BLOCK_COUNT..]
                .iter()
                .any(|ratio| ratio.as_u64() != Some(0))
        {
            bail!("invalid DeepSeek V4 Flash compression ratio layer count");
        }
        let tensor = |name: &str, shape: &[u64]| -> Result<()> {
            let value = gguf
                .get(name)
                .with_context(|| format!("missing DeepSeek V4 tensor {name}"))?;
            if value.dims() != shape {
                bail!(
                    "DeepSeek V4 tensor {name} has shape {:?}, expected {shape:?}",
                    value.dims()
                );
            }
            Ok(())
        };
        tensor("token_embd.weight", &[WIDTH, VOCABULARY])?;
        tensor("output.weight", &[WIDTH, VOCABULARY])?;
        tensor("output_norm.weight", &[WIDTH])?;
        tensor("output_hc_fn.weight", &[HYPER_WIDTH, HYPER_STREAMS])?;
        tensor("output_hc_base.weight", &[HYPER_STREAMS])?;
        tensor("output_hc_scale.weight", &[1])?;

        let mut attention = [AttentionKind::Window; BLOCK_COUNT];
        for (layer, kind) in attention.iter_mut().enumerate() {
            let ratio = ratios[layer].as_u64().with_context(|| {
                format!("noninteger DeepSeek V4 compression ratio at layer {layer}")
            })?;
            *kind = match ratio {
                0 => AttentionKind::Window,
                4 => AttentionKind::Indexed,
                128 => AttentionKind::Compressed,
                _ => bail!("unsupported DeepSeek V4 compression ratio {ratio} at layer {layer}"),
            };
            let weight =
                |suffix: &str, dims: &[u64]| tensor(&format!("blk.{layer}.{suffix}"), dims);
            for (suffix, shape) in [
                ("attn_norm.weight", &[WIDTH][..]),
                ("attn_q_a.weight", &[WIDTH, QUERY_RANK]),
                ("attn_q_a_norm.weight", &[QUERY_RANK]),
                ("attn_q_b.weight", &[QUERY_RANK, HEADS * HEAD_WIDTH]),
                ("attn_kv.weight", &[WIDTH, HEAD_WIDTH]),
                ("attn_kv_a_norm.weight", &[HEAD_WIDTH]),
                ("attn_output_a.weight", &[WIDTH, OUTPUT_WIDTH]),
                ("attn_output_b.weight", &[OUTPUT_WIDTH, WIDTH]),
                ("attn_sinks.weight", &[HEADS]),
                ("ffn_norm.weight", &[WIDTH]),
                ("ffn_gate_inp.weight", &[WIDTH, EXPERT_COUNT as u64]),
                (
                    "ffn_gate_exps.weight",
                    &[WIDTH, EXPERT_WIDTH, EXPERT_COUNT as u64],
                ),
                (
                    "ffn_up_exps.weight",
                    &[WIDTH, EXPERT_WIDTH, EXPERT_COUNT as u64],
                ),
                (
                    "ffn_down_exps.weight",
                    &[EXPERT_WIDTH, WIDTH, EXPERT_COUNT as u64],
                ),
                ("ffn_gate_shexp.weight", &[WIDTH, EXPERT_WIDTH]),
                ("ffn_up_shexp.weight", &[WIDTH, EXPERT_WIDTH]),
                ("ffn_down_shexp.weight", &[EXPERT_WIDTH, WIDTH]),
                ("hc_attn_fn.weight", &[HYPER_WIDTH, HYPER_MIX]),
                ("hc_attn_base.weight", &[HYPER_MIX]),
                ("hc_attn_scale.weight", &[3]),
                ("hc_ffn_fn.weight", &[HYPER_WIDTH, HYPER_MIX]),
                ("hc_ffn_base.weight", &[HYPER_MIX]),
                ("hc_ffn_scale.weight", &[3]),
            ] {
                weight(suffix, shape)?;
            }
            if layer < HASH_LAYERS {
                let name = "ffn_gate_tid2eid.weight";
                weight(name, &[ROUTES as u64, VOCABULARY])?;
                let typed_name = format!("blk.{layer}.{name}");
                if gguf.get(&typed_name).map(|value| value.kind().0) != Some(26) {
                    bail!("DeepSeek V4 hash route tensor {typed_name} must contain i32 expert IDs");
                }
            } else {
                weight("exp_probs_b.bias", &[EXPERT_COUNT as u64])?;
            }
            if ratio != 0 {
                let packed_width = if ratio == 4 {
                    2 * HEAD_WIDTH
                } else {
                    HEAD_WIDTH
                };
                weight("attn_compressor_kv.weight", &[WIDTH, packed_width])?;
                weight("attn_compressor_gate.weight", &[WIDTH, packed_width])?;
                weight("attn_compressor_ape.weight", &[packed_width, ratio])?;
                weight("attn_compressor_norm.weight", &[HEAD_WIDTH])?;
            }
            if ratio == 4 {
                weight("indexer.proj.weight", &[WIDTH, HEADS])?;
                weight(
                    "indexer.attn_q_b.weight",
                    &[QUERY_RANK, HEADS * INDEX_WIDTH],
                )?;
                weight("indexer_compressor_kv.weight", &[WIDTH, 2 * INDEX_WIDTH])?;
                weight("indexer_compressor_gate.weight", &[WIDTH, 2 * INDEX_WIDTH])?;
                weight("indexer_compressor_ape.weight", &[2 * INDEX_WIDTH, ratio])?;
                weight("indexer_compressor_norm.weight", &[INDEX_WIDTH])?;
            }
        }
        let weight_bytes = gguf
            .names()
            .try_fold(0u64, |total, name| {
                total.checked_add(gguf.get(name)?.nbytes())
            })
            .context("DeepSeek V4 weight byte count overflow")?;
        Ok(Self {
            context,
            attention,
            weight_bytes,
        })
    }

    /// F16 storage for one sequence's shared K/V and compressed index keys.
    ///
    /// This is a payload estimate. It omits work buffers, alignments and
    /// in-progress compressor state. The raw window and compressed cache can
    /// contain overlapping token spans, so they are charged separately.
    pub fn f16_cache_bytes(&self, tokens: u64) -> Option<u64> {
        self.f16_cache_layers(tokens)?
            .into_iter()
            .try_fold(0u64, u64::checked_add)
    }

    /// One sequence's compressed F16 KV payload in model block order.
    pub fn f16_cache_layers(&self, tokens: u64) -> Option<Vec<u64>> {
        let raw = tokens.min(WINDOW) * HEAD_WIDTH;
        self.attention
            .iter()
            .map(|layer| {
                let compressed = match layer {
                    AttentionKind::Window => 0,
                    AttentionKind::Indexed => (tokens / 4).checked_mul(HEAD_WIDTH + INDEX_WIDTH)?,
                    AttentionKind::Compressed => (tokens / 128).checked_mul(HEAD_WIDTH)?,
                };
                raw.checked_add(compressed)?.checked_mul(2)
            })
            .collect()
    }
}
