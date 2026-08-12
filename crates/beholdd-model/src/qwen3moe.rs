//! `qwen3moe` — the plainest architecture we run, and the first one beholdd binds.
//!
//! Chosen deliberately as the first: GQA, RMSNorm, RoPE, SwiGLU, a top-k router, and
//! nothing else. No latent attention, no compressor, no hyper-connections, no hash
//! routing. If binding this is difficult, the difficulty is our seam being in the wrong
//! place rather than the architecture being hard — which is exactly the signal wanted
//! from a first implementation.
//!
//! It is also not a toy target: Qwen3-Coder-480B-A35B is this same architecture, so the
//! work transfers directly from a 30B that fits in memory to a 480B that does not.
//!
//! # Two conventions that bite
//!
//! **GGUF dimensions are fastest-varying first**, the opposite of safetensors. So
//! `attn_q.weight [2048, 4096]` maps 2048 inputs to 4096 outputs — `dims[0]` is the
//! column count and `dims[1]` the row count. Reading them the other way round produces a
//! transposed matrix that is often still the right *shape*, and therefore still runs.
//!
//! **Experts are one 3-D tensor, not N tensors.** `ffn_gate_exps.weight
//! [2048, 768, 128]` is 128 contiguous slabs of a 768x2048 matrix. That is a gift for
//! streaming — an expert is one contiguous run at a computable offset, with no index to
//! consult — and it is why the loader records a stride rather than 128 names.

use anyhow::{Context, Result, bail};
use beholdd_backend::Weight;
use beholdd_format::{Gguf, GgmlType, GgufTensor};
use beholdd_kernel::kquant;

/// Shapes and hyperparameters, read from the checkpoint rather than assumed.
#[derive(Debug, Clone)]
pub struct Config {
    /// Transformer blocks.
    pub n_layers: usize,
    /// Hidden width.
    pub dim: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads. Fewer than `n_heads` means grouped-query attention.
    pub n_kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Routed experts per layer.
    pub n_experts: usize,
    /// Experts evaluated per token.
    pub n_experts_used: usize,
    /// Inner width of one expert's FFN.
    pub expert_ff: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base frequency.
    pub rope_base: f64,
    /// Maximum positions the checkpoint claims.
    pub context: usize,
}

impl Config {
    /// Read from GGUF metadata. Every field is required: a defaulted hyperparameter is
    /// a model that runs and is quietly not the model on disk.
    pub fn from_gguf(g: &Gguf) -> Result<Config> {
        let arch = g.arch().context("checkpoint has no general.architecture")?;
        if arch != "qwen3moe" {
            bail!("this loader is for qwen3moe, checkpoint says {arch}");
        }
        let need = |k: &str| -> Result<u64> {
            g.kv(k)
                .and_then(|v| v.as_u64())
                .with_context(|| format!("missing {arch}.{k}"))
        };
        let n_heads = need("attention.head_count")? as usize;
        let head_dim = need("attention.key_length")? as usize;
        let cfg = Config {
            n_layers: need("block_count")? as usize,
            dim: need("embedding_length")? as usize,
            n_heads,
            n_kv_heads: need("attention.head_count_kv")? as usize,
            head_dim,
            n_experts: need("expert_count")? as usize,
            n_experts_used: need("expert_used_count")? as usize,
            expert_ff: need("expert_feed_forward_length")? as usize,
            vocab: g
                .get("token_embd.weight")
                .map(|t| t.dims[1] as usize)
                .context("no token_embd.weight to size the vocabulary from")?,
            eps: g
                .kv("attention.layer_norm_rms_epsilon")
                .and_then(|v| v.as_f64())
                .context("missing rms epsilon")? as f32,
            rope_base: g
                .kv("rope.freq_base")
                .and_then(|v| v.as_f64())
                .context("missing rope.freq_base")?,
            context: need("context_length")? as usize,
        };
        if !cfg.n_heads.is_multiple_of(cfg.n_kv_heads) {
            bail!(
                "{} query heads do not group evenly into {} kv heads",
                cfg.n_heads,
                cfg.n_kv_heads
            );
        }
        Ok(cfg)
    }

    /// Query heads sharing one key/value head.
    pub fn group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }
}

/// A bound tensor: where its bytes are and what shape they make.
#[derive(Debug, Clone)]
pub struct Bound {
    /// Byte range within its shard.
    pub tensor: GgufTensor,
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
}

/// One block's weights, located but not loaded.
#[derive(Debug, Clone)]
pub struct Layer {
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
    /// Router: dim -> n_experts.
    pub router: Bound,
    /// All experts' gate matrices, one 3-D tensor.
    pub gate_exps: Bound,
    /// All experts' up matrices.
    pub up_exps: Bound,
    /// All experts' down matrices.
    pub down_exps: Bound,
}

/// A located `qwen3moe` checkpoint.
#[derive(Debug)]
pub struct Qwen3Moe {
    /// Shapes and hyperparameters.
    pub cfg: Config,
    /// Per-block weights.
    pub layers: Vec<Layer>,
    /// Token embedding.
    pub embed: Bound,
    /// Final norm.
    pub out_norm: Bound,
    /// Output projection to logits.
    pub output: Bound,
    /// The open checkpoint.
    pub gguf: Gguf,
}

impl Qwen3Moe {
    /// Bind every tensor, checking each against the shape the config implies.
    ///
    /// Shape validation is the point of this pass. A tensor that is present but the
    /// wrong shape is the failure mode worth catching here rather than at the first
    /// matvec, and a tensor that is merely *absent* would otherwise read as zeros and
    /// still generate text.
    pub fn load(gguf: Gguf) -> Result<Qwen3Moe> {
        let cfg = Config::from_gguf(&gguf)?;
        let d = cfg.dim;
        let q_out = cfg.n_heads * cfg.head_dim;
        let kv_out = cfg.n_kv_heads * cfg.head_dim;

        // `bind` reads a tensor and asserts its shape. GGUF stores dims fastest-first,
        // so dims[0] is the column count and dims[1] the row count.
        let bind = |name: &str, rows: usize, cols: usize| -> Result<Bound> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?
                .clone();
            let (got_cols, got_rows) = match t.dims.len() {
                1 => (t.dims[0] as usize, 1usize),
                _ => (t.dims[0] as usize, t.dims[1] as usize),
            };
            if got_cols != cols || got_rows != rows {
                bail!(
                    "{name}: expected {rows}x{cols} (rows x cols), checkpoint has dims {:?}",
                    t.dims
                );
            }
            Ok(Bound { tensor: t, rows, cols })
        };
        // Experts are a 3-D tensor: [cols, rows, n_experts].
        let bind_exps = |name: &str, rows: usize, cols: usize| -> Result<Bound> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?
                .clone();
            if t.dims.len() != 3 {
                bail!("{name}: expected a 3-D expert tensor, got dims {:?}", t.dims);
            }
            if t.dims[0] as usize != cols
                || t.dims[1] as usize != rows
                || t.dims[2] as usize != cfg.n_experts
            {
                bail!(
                    "{name}: expected [{cols}, {rows}, {}], got {:?}",
                    cfg.n_experts,
                    t.dims
                );
            }
            Ok(Bound { tensor: t, rows, cols })
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            layers.push(Layer {
                attn_norm: bind(&p("attn_norm.weight"), 1, d)?,
                wq: bind(&p("attn_q.weight"), q_out, d)?,
                wk: bind(&p("attn_k.weight"), kv_out, d)?,
                wv: bind(&p("attn_v.weight"), kv_out, d)?,
                q_norm: bind(&p("attn_q_norm.weight"), 1, cfg.head_dim)?,
                k_norm: bind(&p("attn_k_norm.weight"), 1, cfg.head_dim)?,
                wo: bind(&p("attn_output.weight"), d, q_out)?,
                ffn_norm: bind(&p("ffn_norm.weight"), 1, d)?,
                router: bind(&p("ffn_gate_inp.weight"), cfg.n_experts, d)?,
                gate_exps: bind_exps(&p("ffn_gate_exps.weight"), cfg.expert_ff, d)?,
                up_exps: bind_exps(&p("ffn_up_exps.weight"), cfg.expert_ff, d)?,
                down_exps: bind_exps(&p("ffn_down_exps.weight"), d, cfg.expert_ff)?,
            });
        }

        Ok(Qwen3Moe {
            embed: bind("token_embd.weight", cfg.vocab, d)?,
            out_norm: bind("output_norm.weight", 1, d)?,
            output: bind("output.weight", cfg.vocab, d)?,
            cfg,
            layers,
            gguf,
        })
    }

    /// Byte offset and length of ONE expert inside a 3-D expert tensor.
    ///
    /// Experts are contiguous slabs, so this is arithmetic rather than a lookup — which
    /// is what makes streaming one expert a single positional read with no index to
    /// consult, and no six-way scatter to coalesce.
    pub fn expert_slice(&self, b: &Bound, expert: usize) -> Result<(u64, u64)> {
        let (elems, bytes) = kquant::block_geometry(b.tensor.kind.0).with_context(|| {
            format!("cannot compute expert stride for {}", b.tensor.kind.name())
        })?;
        let per = b.rows * b.cols;
        if !per.is_multiple_of(elems) {
            bail!("expert of {per} elements is not whole blocks of {elems}");
        }
        let stride = (per / elems * bytes) as u64;
        Ok((b.tensor.offset + stride * expert as u64, stride))
    }

    /// Total bytes of routed-expert weight in the checkpoint.
    ///
    /// The number that decides whether a model streams or fits, so it is reported rather
    /// than estimated.
    pub fn expert_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|l| l.gate_exps.tensor.nbytes + l.up_exps.tensor.nbytes + l.down_exps.tensor.nbytes)
            .sum()
    }

    /// A `Weight` view over bytes already read for this bound tensor.
    pub fn weight<'a>(&self, b: &Bound, bytes: &'a [u8]) -> Weight<'a> {
        Weight { bytes, kind: GgmlType(b.tensor.kind.0), rows: b.rows, cols: b.cols }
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
            n_experts: 128,
            n_experts_used: 8,
            expert_ff: 768,
            vocab: 151936,
            eps: 1e-6,
            rope_base: 1e7,
            context: 262144,
        };
        assert_eq!(cfg.group(), 8);
        // 32 heads over 4 kv heads is 8 queries sharing each key/value pair.
        assert_eq!(cfg.n_heads, cfg.group() * cfg.n_kv_heads);
    }
}
