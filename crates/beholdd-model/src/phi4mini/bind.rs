//! Pin the single-file Mini export without reading any tensor data.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::Value, Gguf, GgufTensor, RangeReader};
use sha2::{Digest, Sha256};

use super::rotary::{ROTARY, SCALE, THETA};
use super::{Block, MiniModel, CONTEXT, FFN, HEADS, KV, KV_HEADS, LAYERS, ORIGINAL, VOCAB, WIDTH};

const FILE_BYTES: u64 = 4_084_611_168;
const HEADER: u64 = 8_251_098;
const KEYS: usize = 36;

fn fields() -> BTreeMap<&'static str, Value> {
    use Value::{Arr, Bool, Str, F, U};
    BTreeMap::from([
        ("general.architecture", Str("phi3".into())),
        ("general.type", Str("model".into())),
        ("general.name", Str("Phi 4 Mini Instruct".into())),
        ("general.finetune", Str("instruct".into())),
        ("general.basename", Str("Phi-4".into())),
        ("general.size_label", Str("mini".into())),
        ("general.license", Str("mit".into())),
        (
            "general.license.link",
            Str("https://huggingface.co/microsoft/Phi-4-mini-instruct/resolve/main/LICENSE".into()),
        ),
        (
            "general.tags",
            Arr(["nlp", "code", "text-generation"]
                .map(|s| Str(s.into()))
                .to_vec()),
        ),
        ("general.languages", Arr(vec![Str("multilingual".into())])),
        ("general.file_type", U(7)),
        ("general.quantization_version", U(2)),
        ("phi3.context_length", U(CONTEXT as u64)),
        (
            "phi3.rope.scaling.original_context_length",
            U(ORIGINAL as u64),
        ),
        ("phi3.rope.scaling.attn_factor", F(SCALE.into())),
        ("phi3.rope.freq_base", F(THETA.into())),
        ("phi3.rope.dimension_count", U(ROTARY as u64)),
        ("phi3.embedding_length", U(WIDTH as u64)),
        ("phi3.feed_forward_length", U(FFN as u64)),
        ("phi3.block_count", U(LAYERS as u64)),
        ("phi3.attention.head_count", U(HEADS as u64)),
        ("phi3.attention.head_count_kv", U(KV_HEADS as u64)),
        ("phi3.attention.layer_norm_rms_epsilon", F(1e-5_f32.into())),
        ("phi3.attention.sliding_window", U(262_144)),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("gpt-4o".into())),
        ("tokenizer.ggml.bos_token_id", U(199_999)),
        ("tokenizer.ggml.eos_token_id", U(199_999)),
        ("tokenizer.ggml.unknown_token_id", U(199_999)),
        ("tokenizer.ggml.padding_token_id", U(199_999)),
        ("tokenizer.ggml.add_bos_token", Bool(false)),
        ("tokenizer.ggml.add_eos_token", Bool(false)),
    ])
}

fn check_fields(meta: &BTreeMap<String, Value>) -> Result<()> {
    ensure!(meta.len() == KEYS, "unexpected Phi-4 Mini metadata count");
    for (k, v) in fields() {
        ensure!(meta.get(k) == Some(&v), "invalid Phi-4 Mini field {k}");
    }
    Ok(())
}

// The header capture hashes compact UTF-8 JSON arrays. Stream each item into
// the digest so checking tokenizer identity needs no second vocabulary copy.
fn array_hash(values: &[Value], integers: bool) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"[");
    for (i, item) in values.iter().enumerate() {
        if i > 0 {
            hash.update(b",");
        }
        if integers {
            serde_json::to_writer(
                &mut hash,
                &item.as_u64().context("invalid Mini token type")?,
            )?;
        } else {
            serde_json::to_writer(
                &mut hash,
                item.as_str().context("invalid Mini tokenizer string")?,
            )?;
        }
    }
    hash.update(b"]");
    Ok(format!("{:x}", hash.finalize()))
}

fn tokenizer(meta: &BTreeMap<String, Value>) -> Result<()> {
    for (key, count, integers, expected) in [
        (
            "tokenizer.ggml.tokens",
            VOCAB,
            false,
            "7c6fe2080f455ea2065be3722ed51d0d73f61250412219bcaea030bd221abc5a",
        ),
        (
            "tokenizer.ggml.token_type",
            VOCAB,
            true,
            "e93ffa27f35c6271584b60c2c891ac64b040a2cd74c9643dad259168d268a806",
        ),
        (
            "tokenizer.ggml.merges",
            199_742,
            false,
            "fc766c988d7596988ce0eab63936628c196119069ccdf139cea45ea40228472b",
        ),
    ] {
        let array = meta
            .get(key)
            .and_then(Value::as_arr)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            array.len() == count && array_hash(array, integers)? == expected,
            "invalid Phi-4 Mini {key}"
        );
    }
    let text = meta
        .get("tokenizer.chat_template")
        .and_then(Value::as_str)
        .context("missing Mini template")?;
    ensure!(
        text.len() == 423
            && format!("{:x}", Sha256::digest(text.as_bytes()))
                == "febf589225c9728ab791f52e8897d7607a823d45368f0a4c92fa68997b40cce9",
        "invalid Phi-4 Mini template"
    );
    Ok(())
}

impl MiniModel {
    /// Bind all 196 descriptors, including the only vocabulary matrix and
    /// both frequency factor vectors. The active factors are checked on use.
    pub fn load(file: &Gguf) -> Result<Self> {
        ensure!(
            file.shards().len() == 1
                && file.shard_len(0) == Some(FILE_BYTES)
                && file.shard_header(0) == Some((3, HEADER, KEYS))
                && file.len() == 4 + 6 * LAYERS,
            "expected the single-file Phi-4 Mini Instruct Q8_0 manifest"
        );
        check_fields(file.metadata())?;
        tokenizer(file.metadata())?;
        // The exported weights occur in this exact order without inter-tensor
        // padding. Every vector and packed row is already 32-byte aligned.
        let mut next = HEADER.next_multiple_of(32);
        let mut tensor = |name: &str, dims: &[u64]| -> Result<GgufTensor> {
            let (kind, bytes) = match dims {
                [width] => (0, width * 4),
                [columns, rows] => (8, columns / 32 * 34 * rows),
                _ => anyhow::bail!("bad Phi-4 Mini manifest rank"),
            };
            let t = file.get(name).with_context(|| format!("missing {name}"))?;
            ensure!(
                t.dims() == dims && t.kind().0 == kind && t.nbytes() == bytes && t.offset() == next,
                "wrong Phi-4 Mini geometry or offset for {name}"
            );
            next += bytes;
            Ok(t.clone())
        };
        let w = WIDTH as u64;
        let norm = tensor("output_norm.weight", &[w])?;
        let long = tensor("rope_factors_long.weight", &[(ROTARY / 2) as u64])?;
        let short = tensor("rope_factors_short.weight", &[(ROTARY / 2) as u64])?;
        let embedding = tensor("token_embd.weight", &[w, VOCAB as u64])?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let mut bind =
                |suffix: &str, dims: &[u64]| tensor(&format!("blk.{i}.{suffix}.weight"), dims);
            blocks.push(Block {
                attn_norm: bind("attn_norm", &[w])?,
                out: bind("attn_output", &[w, w])?,
                qkv: bind("attn_qkv", &[w, (WIDTH + 2 * KV) as u64])?,
                down: bind("ffn_down", &[FFN as u64, w])?,
                ffn_norm: bind("ffn_norm", &[w])?,
                gate_up: bind("ffn_up", &[w, (2 * FFN) as u64])?,
            });
        }
        ensure!(next == FILE_BYTES, "unexpected Phi-4 Mini payload end");
        Ok(Self {
            embedding,
            norm,
            short,
            long,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_profile_refuses_full_head_rope_wrong_scaling_and_extra_fields() -> Result<()> {
        let mut meta: BTreeMap<String, Value> = fields()
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        for key in [
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges",
            "tokenizer.chat_template",
        ] {
            meta.insert(key.into(), Value::Arr(vec![]));
        }
        check_fields(&meta)?;
        assert!(tokenizer(&meta).is_err());
        for (key, bad) in [
            ("phi3.rope.dimension_count", Value::U(128)),
            ("phi3.rope.scaling.attn_factor", Value::F(1.)),
            (
                "phi3.rope.scaling.original_context_length",
                Value::U(131_072),
            ),
            ("phi3.attention.head_count_kv", Value::U(24)),
            ("general.name", Value::Str("Phi 4".into())),
            ("phi3.rope.scaling.factor", Value::F(32.)),
        ] {
            let mut changed = meta.clone();
            changed.insert(key.into(), bad);
            assert!(check_fields(&changed).is_err());
        }
        Ok(())
    }

    #[test]
    fn vocabulary_hash_preserves_utf8_escapes_and_numeric_types() -> Result<()> {
        let values = [Value::Str("Ġ".into()), Value::Str("a\n".into())];
        assert_eq!(
            array_hash(&values, false)?,
            format!("{:x}", Sha256::digest(r#"["Ġ","a\n"]"#.as_bytes()))
        );
        assert!(array_hash(&values, true).is_err());
        let numbers = [Value::U(1), Value::I(3)];
        assert_eq!(
            array_hash(&numbers, true)?,
            format!("{:x}", Sha256::digest(b"[1,3]"))
        );
        assert!(array_hash(&numbers, false).is_err());
        Ok(())
    }
}
