//! Strict shape and metadata binding for the two 14B Q8_0 exports.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use beholdd_format::{gguf::Value, Gguf, GgufTensor};

use super::{Block, Phi4Model, Profile, EPS, FFN, HEAD, HEADS, KV, KV_HEADS, LAYERS, VOCAB, WIDTH};

fn expected(profile: Profile) -> BTreeMap<&'static str, Value> {
    use Value::{Str, F, U};
    let (name, pad) = match profile {
        Profile::Base => ("Phi 4", 100_257),
        Profile::ReasoningPlus => ("Phi 4 Reasoning Plus", 100_349),
    };
    let mut fields = BTreeMap::from([
        ("general.architecture", Str("phi3".into())),
        ("general.type", Str("model".into())),
        ("general.name", Str(name.into())),
        ("general.file_type", U(7)),
        ("general.quantization_version", U(2)),
        ("phi3.context_length", U(profile.context() as u64)),
        (
            "phi3.rope.scaling.original_context_length",
            U(profile.context() as u64),
        ),
        ("phi3.rope.freq_base", F(profile.theta())),
        ("phi3.rope.dimension_count", U(HEAD as u64)),
        ("phi3.block_count", U(LAYERS as u64)),
        ("phi3.embedding_length", U(WIDTH as u64)),
        ("phi3.feed_forward_length", U(FFN as u64)),
        ("phi3.attention.head_count", U(HEADS as u64)),
        ("phi3.attention.head_count_kv", U(KV_HEADS as u64)),
        ("phi3.attention.sliding_window", U(0)),
        ("phi3.attention.layer_norm_rms_epsilon", F(f64::from(EPS))),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("dbrx".into())),
        ("tokenizer.ggml.bos_token_id", U(100_257)),
        ("tokenizer.ggml.eos_token_id", U(100_265)),
        ("tokenizer.ggml.padding_token_id", U(pad)),
    ]);
    if profile == Profile::ReasoningPlus {
        fields.insert("tokenizer.ggml.unknown_token_id", U(5809));
    }
    fields
}

fn metadata(meta: &BTreeMap<String, Value>) -> Result<Profile> {
    let profile = match meta.get("general.name").and_then(Value::as_str) {
        Some("Phi 4") => Profile::Base,
        Some("Phi 4 Reasoning Plus") => Profile::ReasoningPlus,
        _ => bail!("expected Phi 4 or Phi 4 Reasoning Plus"),
    };
    let fields = expected(profile);
    for (&name, value) in &fields {
        ensure!(meta.get(name) == Some(value), "invalid Phi-4 field {name}");
    }
    for key in meta.keys() {
        if key.starts_with("phi3.") || key.starts_with("tokenizer.ggml.") {
            ensure!(
                fields.contains_key(key.as_str())
                    || matches!(
                        key.as_str(),
                        "tokenizer.ggml.tokens"
                            | "tokenizer.ggml.token_type"
                            | "tokenizer.ggml.merges"
                    ),
                "unsupported Phi-4 field {key}"
            );
        }
    }
    Ok(profile)
}

fn check_vocabulary(meta: &BTreeMap<String, Value>, profile: Profile) -> Result<()> {
    let array = |name: &str, size: usize| {
        meta.get(name)
            .and_then(Value::as_arr)
            .filter(|a| a.len() == size)
            .with_context(|| format!("invalid Phi-4 {name}"))
    };
    let tokens = array("tokenizer.ggml.tokens", VOCAB)?;
    let types = array("tokenizer.ggml.token_type", VOCAB)?;
    array("tokenizer.ggml.merges", 100_000)?;
    let check = |id: usize, text: &str, kind: u64| -> Result<()> {
        ensure!(
            tokens[id].as_str() == Some(text) && types[id].as_u64() == Some(kind),
            "unexpected Phi-4 token {id}"
        );
        Ok(())
    };
    for (id, text) in [
        (100_257, "<|endoftext|>"),
        (100_264, "<|im_start|>"),
        (100_265, "<|im_end|>"),
        (100_266, "<|im_sep|>"),
    ] {
        check(id, text, 3)?;
    }
    match profile {
        Profile::Base => {
            check(100_350, "<|dummy_86|>", 3)?;
            check(100_351, "<|dummy_87|>", 3)?;
        }
        Profile::ReasoningPlus => {
            check(5809, "\u{fffd}", 3)?;
            check(100_349, "<|dummy_85|>", 3)?;
            check(100_350, "<think>", 3)?;
            check(100_351, "</think>", 3)?;
        }
    }
    Ok(())
}

impl Phi4Model {
    /// Bind all 243 tensors and the exact context/RoPE pair using only the
    /// GGUF header. Refuses Phi-3, Phi-4 Mini, split files, extra layers,
    /// missing output weights and quantizations outside the Q8_0 profile.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        ensure!(
            gguf.shards().len() == 1 && gguf.len() == LAYERS * 6 + 3,
            "expected one 243-tensor Phi-4 Q8_0 file"
        );
        let profile = metadata(gguf.metadata())?;
        check_vocabulary(gguf.metadata(), profile)?;
        let tensor = |name: &str, shape: &[u64]| -> Result<GgufTensor> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing Phi-4 tensor {name}"))?;
            // The binder supplies only fixed, aligned shapes. Every vector
            // is an F32 RMS scale. All matrices have Q8_0 rows of 32 values.
            let (kind, bytes) = match shape {
                [width] => (0, width * 4),
                [cols, rows] => (8, cols / 32 * 34 * rows),
                _ => bail!("invalid Phi-4 manifest rank"),
            };
            ensure!(
                t.kind().0 == kind && t.dims() == shape && t.nbytes() == bytes,
                "wrong Phi-4 shape, storage type or byte count for {name}"
            );
            Ok(t.clone())
        };
        let width = WIDTH as u64;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let bind = |component: &str, shape: &[u64]| {
                tensor(&format!("blk.{i}.{component}.weight"), shape)
            };
            blocks.push(Block {
                attn_norm: bind("attn_norm", &[width])?,
                qkv: bind("attn_qkv", &[width, (WIDTH + 2 * KV) as u64])?,
                attn_output: bind("attn_output", &[width, width])?,
                ffn_norm: bind("ffn_norm", &[width])?,
                gate_up: bind("ffn_up", &[width, (2 * FFN) as u64])?,
                down: bind("ffn_down", &[FFN as u64, width])?,
            });
        }
        Ok(Self {
            profile,
            embedding: tensor("token_embd.weight", &[width, VOCAB as u64])?,
            blocks,
            norm: tensor("output_norm.weight", &[width])?,
            output: tensor("output.weight", &[width, VOCAB as u64])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_requires_matching_context_theta_and_architecture_fields() -> Result<()> {
        for p in [Profile::Base, Profile::ReasoningPlus] {
            let mut meta: BTreeMap<String, Value> = expected(p)
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            assert_eq!(metadata(&meta)?, p);
            for (key, value) in [
                ("phi3.rope.freq_base", Value::F(10_000.)),
                ("phi3.rope.scaling.original_context_length", Value::U(4096)),
                ("phi3.attention.sliding_window", Value::U(512)),
                ("phi3.attention.head_count_kv", Value::U(40)),
                ("phi3.rope.scaling.attn_factor", Value::F(1.)),
                ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
                ("general.file_type", Value::U(2)),
            ] {
                let old = meta.insert(key.into(), value);
                assert!(metadata(&meta).unwrap_err().to_string().contains(key));
                if let Some(v) = old {
                    meta.insert(key.into(), v);
                } else {
                    meta.remove(key);
                }
            }
        }
        Ok(())
    }
}
