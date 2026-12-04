//! Decode text with a real `mimo2` checkpoint, one block at a time.
//!
//! Gate G4 of ADR-0002. G3 showed that two blocks compute what the oracle says they should.
//! This stacks all 48 of them on a real prompt and reads what comes out, which is the first
//! thing in this series that can be wrong in a way the arithmetic gates cannot see: a
//! transposed projection or a misread expert produces perfectly finite numbers and gibberish
//! text, and only text says which.
//!
//! **Nothing is resident.** 155.87 GiB does not fit on this machine, so a block's weights are
//! read, used and dropped, and only the 8 experts of 256 that a token actually routes to are
//! ever read — 3.1% of the model. Layers run outermost and positions innermost so a
//! block is read once per pass rather than once per token.
//!
//! usage: cargo run -p beholdd-model --release --example real_mimo2_decode -- \
//!          <file.gguf> ["prompt"] [tokens]

use anyhow::{bail, ensure, Context, Result};
use beholdd_format::Gguf;
use beholdd_kernel::kquant::q8_0;
use beholdd_model::mimo2::block::{
    self, AttentionWeights, Cache, FfnWeights, RoutingWeights, Weights,
};
use beholdd_model::mimo2::streamed::ExpertReader;
use beholdd_model::mimo2::{Config, Ffn};
use beholdd_model::Qwen2Tokenizer;

const EXPERT_CACHE_BYTES: usize = 384 * 1024 * 1024;
const OUTPUT_READ_ROWS: usize = 128;

/// Read a whole tensor as `f32`.
fn read(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.get(name).with_context(|| format!("{name} is not in this checkpoint"))?;
    let count = usize::try_from(t.numel().context("no element count")?)?;
    let mut raw = vec![0u8; usize::try_from(t.nbytes())?];
    g.read_into(t, &mut raw)?;
    let mut out = vec![0.0f32; count];
    match t.kind().name().as_str() {
        "F32" => {
            for (value, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        "Q8_0" => q8_0::dequant(&raw, &mut out),
        other => bail!("{name} is {other}; this reads F32 and Q8_0"),
    }
    Ok(out)
}

/// Read one row of a `Q8_0` matrix without touching the rest of it.
///
/// The vocabulary is 152576 rows of 4096. Materialising it to look up six tokens would cost
/// 2.5 GB to read 100 KB.
fn read_q8_row(g: &Gguf, name: &str, row: usize, n_in: usize) -> Result<Vec<f32>> {
    let t = g
        .get(name)
        .with_context(|| format!("{name} is not in this checkpoint"))?;
    ensure!(
        t.kind().name() == "Q8_0" && n_in.is_multiple_of(q8_0::ELEMS),
        "{name} is not a packed Q8_0 matrix"
    );
    let bytes = n_in / q8_0::ELEMS * q8_0::BYTES;
    let at = (row * bytes) as u64;
    let mut raw = vec![0u8; bytes];
    g.read_tensor_slice_into(t, at..at + bytes as u64, &mut raw)?;
    let mut out = vec![0.0f32; n_in];
    q8_0::dequant(&raw, &mut out);
    Ok(out)
}

fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let inv = (1.0 / (ss / x.len() as f64 + eps as f64).sqrt()) as f32;
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

/// One block's attention weights, read and dropped with the block.
struct Attn {
    norm: Vec<f32>,
    qkv: Vec<f32>,
    out: Vec<f32>,
    sinks: Vec<f32>,
    ffn_norm: Vec<f32>,
}

fn attention_of(g: &Gguf, layer: usize, sink: bool) -> Result<Attn> {
    Ok(Attn {
        norm: read(g, &format!("blk.{layer}.attn_norm.weight"))?,
        qkv: read(g, &format!("blk.{layer}.attn_qkv.weight"))?,
        out: read(g, &format!("blk.{layer}.attn_output.weight"))?,
        sinks: if sink { read(g, &format!("blk.{layer}.attn_sinks.weight"))? } else { Vec::new() },
        ffn_norm: read(g, &format!("blk.{layer}.ffn_norm.weight"))?,
    })
}

/// Run every position of `xs` through one block, reading it once.
fn run_layer(
    g: &Gguf,
    cfg: &Config,
    layer: usize,
    xs: &mut [Vec<f32>],
    cache: &mut Cache,
) -> Result<()> {
    let block = cfg.blocks[layer];
    let attn = attention_of(g, layer, block.sink)?;

    match block.ffn {
        Ffn::Dense => {
            let gate = read(g, &format!("blk.{layer}.ffn_gate.weight"))?;
            let up = read(g, &format!("blk.{layer}.ffn_up.weight"))?;
            let down = read(g, &format!("blk.{layer}.ffn_down.weight"))?;
            let w = Weights {
                attn_norm: &attn.norm,
                qkv: &attn.qkv,
                attn_out: &attn.out,
                sinks: block.sink.then_some(attn.sinks.as_slice()),
                ffn_norm: &attn.ffn_norm,
                ffn: FfnWeights::Dense { gate: &gate, up: &up, down: &down },
            };
            for x in xs {
                block::forward(cfg, layer, &w, x, cache)?;
            }
        }
        Ffn::Routed { selection_bias } => {
            let router = read(g, &format!("blk.{layer}.ffn_gate_inp.weight"))?;
            let bias = selection_bias
                .then(|| read(g, &format!("blk.{layer}.exp_probs_b.bias")))
                .transpose()?;
            let mut experts = ExpertReader::open(g, cfg, layer, EXPERT_CACHE_BYTES)?;
            let attention = AttentionWeights {
                norm: &attn.norm,
                qkv: &attn.qkv,
                output: &attn.out,
                sinks: block.sink.then_some(attn.sinks.as_slice()),
            };
            let routing = RoutingWeights {
                norm: &attn.ffn_norm,
                router: &router,
                bias: bias.as_deref(),
            };
            for x in xs {
                block::forward_streamed(
                    cfg,
                    layer,
                    attention,
                    routing,
                    x,
                    cache,
                    |expert, input, weight, output| experts.apply(expert, input, weight, output),
                )?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("usage: real_mimo2_decode <file.gguf> [prompt] [tokens]")?;
    let prompt = args.next().unwrap_or_else(|| "The capital of France is".to_string());
    let want: usize = args.next().map_or(Ok(4), |a| a.parse())?;

    let g = Gguf::open(&path)?;
    let cfg = Config::from_header(&g)?;
    let tokenizer = Qwen2Tokenizer::from_gguf(&g)?;
    let mut ids = tokenizer.encode(&prompt, false)?;
    ensure!(
        !ids.is_empty()
            && ids
                .len()
                .checked_add(want)
                .is_some_and(|n| n <= cfg.context),
        "prompt and requested generation must fit the MiMo context"
    );
    println!("{path}");
    println!("  {} blocks, {} experts, {} active per token", cfg.n_layers(), cfg.n_experts, cfg.n_experts_used);
    println!("  prompt {prompt:?} -> {} tokens {ids:?}\n", ids.len());

    let output_norm = read(&g, "output_norm.weight")?;
    let output = g.get("output.weight").context("no output projection")?;
    ensure!(
        output.kind().name() == "Q8_0"
            && cfg.dim.is_multiple_of(q8_0::ELEMS)
            && output.dims() == [cfg.dim as u64, cfg.vocab as u64],
        "unexpected MiMo output projection"
    );
    let row_bytes = cfg.dim / q8_0::ELEMS * q8_0::BYTES;

    let mut caches: Vec<Cache> = (0..cfg.n_layers()).map(|_| Cache::new()).collect();
    let mut done = 0usize;
    let started = std::time::Instant::now();

    for step in 0..=want {
        // Embed only new positions. Earlier residuals already contributed to each layer's KV.
        let mut xs = ids[done..]
            .iter()
            .map(|&id| read_q8_row(&g, "token_embd.weight", id as usize, cfg.dim))
            .collect::<Result<Vec<_>>>()?;
        let pass = std::time::Instant::now();
        for (layer, cache) in caches.iter_mut().enumerate() {
            run_layer(&g, &cfg, layer, &mut xs, cache)?;
        }
        done = ids.len();

        let last = normed(
            xs.last().expect("at least one position"),
            &output_norm,
            cfg.eps,
        );
        let mut raw = vec![0u8; OUTPUT_READ_ROWS * row_bytes];
        let mut logits = vec![0.0f32; cfg.vocab];
        for (chunk, dest) in logits.chunks_mut(OUTPUT_READ_ROWS).enumerate() {
            let at = (chunk * raw.len()) as u64;
            let bytes = &mut raw[..dest.len() * row_bytes];
            g.read_tensor_slice_into(output, at..at + bytes.len() as u64, bytes)?;
            for (logit, row) in dest.iter_mut().zip(bytes.chunks_exact(row_bytes)) {
                *logit = q8_0::dot(row, &last);
            }
        }
        let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !top.is_finite() {
            bail!("the logits are not finite; the stack has diverged");
        }
        // Reported as log-probabilities, because that is what another implementation reports
        // and a raw logit is not comparable across two of them.
        let total: f64 = logits.iter().map(|z| ((z - top) as f64).exp()).sum();
        let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        println!("  step {step} in {:.1}s — top 8:", pass.elapsed().as_secs_f64());
        for &(token, logit) in ranked.iter().take(8) {
            let piece = tokenizer.decode(&[token as u32], false).unwrap_or_default();
            let logprob = (logit - top) as f64 - total.ln();
            println!("    {piece:>12?}  id {token:>6}  logprob {logprob:>8.4}  logit {logit:>8.3}");
        }
        let best = ranked[0].0 as u32;
        ids.push(best);
    }

    let text = tokenizer.decode(&ids, false)?;
    println!(
        "\n  {:.0}s total\n\n  {text:?}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
