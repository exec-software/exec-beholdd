//! Run block 0 of a real `mimo2` checkpoint, and check it against the f64 oracle.
//!
//! Gate G3 of ADR-0002. G2 proved the block's arithmetic against a reference on weights this
//! repository invented; the fixture could still have been quietly wrong about how the real
//! tensors are shaped and laid out. This reads them.
//!
//! Block 0 is the one to read: it is the model's only dense block, so every tensor it needs
//! is `Q8_0` or `F32` and nothing here depends on MXFP4 yet. That keeps a failure attributable
//! — a wrong answer is the block or the dequantiser, not the expert format that has its own
//! gate. About 1.2 GB of f32 is materialised, which is why this is an example and not part of
//! `cargo test`.
//!
//! usage: cargo run -p beholdd-model --release --example real_mimo2_block -- <file.gguf>

use anyhow::{bail, Context, Result};
use beholdd_format::Gguf;
use beholdd_kernel::kquant::q8_0;
use beholdd_model::mimo2::block::{self, Cache, FfnWeights, Weights};
use beholdd_model::mimo2::{oracle, Config, Ffn};

/// Read one tensor as `f32`, whatever it is stored as.
///
/// Only the two encodings block 0 actually uses are implemented, by name. A checkpoint that
/// stores it some other way should say so rather than be approximated.
fn read(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.get(name).with_context(|| format!("{name} is not in this checkpoint"))?;
    let count = t.numel().with_context(|| format!("{name} has no element count"))?;
    let count = usize::try_from(count)?;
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
        other => bail!("{name} is {other}; this gate reads F32 and Q8_0"),
    }
    Ok(out)
}

/// The same deterministic spread the synthetic fixture uses, so the input is not a
/// coincidence of one run.
fn token(dim: usize) -> Vec<f32> {
    let mut state = 900u64.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..dim)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            ((unit - 0.5) * 0.2) as f32
        })
        .collect()
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: real_mimo2_block <file.gguf>");
        std::process::exit(2)
    });
    let g = Gguf::open(&path)?;
    let cfg = Config::from_header(&g)?;
    let block = cfg.blocks[0];
    println!("{path}\n  block 0: {:?}, {} kv heads", block.attention, block.n_kv_heads);

    let Ffn::Dense = block.ffn else {
        bail!("block 0 of this checkpoint routes; this gate reads the dense one");
    };

    let t0 = std::time::Instant::now();
    let attn_norm = read(&g, "blk.0.attn_norm.weight")?;
    let qkv = read(&g, "blk.0.attn_qkv.weight")?;
    let attn_out = read(&g, "blk.0.attn_output.weight")?;
    let ffn_norm = read(&g, "blk.0.ffn_norm.weight")?;
    let gate = read(&g, "blk.0.ffn_gate.weight")?;
    let up = read(&g, "blk.0.ffn_up.weight")?;
    let down = read(&g, "blk.0.ffn_down.weight")?;
    let bytes = (qkv.len() + attn_out.len() + gate.len() + up.len() + down.len()) * 4;
    println!(
        "  read and dequantised {:.2} GB in {:.1}s",
        bytes as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );

    // The widths are the first independent check: `attn_qkv` is one tensor in the file and
    // the split into 12288 query + 768 key + 512 value is this loader's reading of it. If
    // the head counts were wrong the totals would not add up, and `forward` refuses before
    // it indexes anything.
    println!(
        "  qkv {} = {} query + {} key + {} value, over {} in",
        qkv.len() / cfg.dim,
        cfg.n_heads * cfg.key_head_dim,
        block.n_kv_heads * cfg.key_head_dim,
        block.n_kv_heads * cfg.value_head_dim,
        cfg.dim
    );

    let w = Weights {
        attn_norm: &attn_norm,
        qkv: &qkv,
        attn_out: &attn_out,
        sinks: None,
        ffn_norm: &ffn_norm,
        ffn: FfnWeights::Dense { gate: &gate, up: &up, down: &down },
    };

    let start = token(cfg.dim);
    let mut x = start.clone();
    let mut reference: Vec<f64> = start.iter().map(|v| *v as f64).collect();
    let mut cache = Cache::new();
    let mut reference_cache = oracle::Cache::new();

    let t1 = std::time::Instant::now();
    block::forward(&cfg, 0, &w, &mut x, &mut cache)?;
    let fast = t1.elapsed();
    let t2 = std::time::Instant::now();
    oracle::forward(&cfg, 0, &w, &mut reference, &mut reference_cache)?;
    println!("  block {:.3}s, oracle {:.3}s", fast.as_secs_f64(), t2.elapsed().as_secs_f64());

    let worst = x
        .iter()
        .zip(&reference)
        .map(|(got, want)| (*got as f64 - want).abs())
        .fold(0.0f64, f64::max);
    let scale = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    println!("  worst disagreement {worst:e} against a residual reaching {scale:e}");

    if !x.iter().all(|v| v.is_finite()) {
        bail!("the block produced a non-finite residual");
    }
    // Relative, unlike G2's absolute gate: this residual is not order one, and a bound that
    // ignored its scale would either pass anything or fail on arithmetic that is fine.
    //
    // Measured at 2.4e-6, which is what naive f32 accumulation over 4096 terms should cost.
    // The gate is twelve times that rather than four, because a bound this close to the
    // measurement would trip on a machine that sums in a different order and teach everyone
    // to ignore it. A real mistake here is orders of magnitude, not a factor of three.
    let relative = worst / scale.max(f64::MIN_POSITIVE);
    println!("  relative {relative:e}");
    if relative > 3e-5 {
        bail!("block and oracle disagree by {relative:e} of the residual's own scale");
    }
    println!("\n  G3 passed: the real block 0 computes what the oracle says it should.");
    Ok(())
}
