//! Strict manifest for the unsharded Nano 4B Q8_0 conversion.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::Value, Gguf, GgufTensor};

use super::{
    Attention, Block, Mixer, NanoModel, Ssm, CONTEXT, EPS, FFN, HEAD_DIM, KV_HEADS, LAYERS, VOCAB,
    WIDTH,
};

const Q8: u32 = 8;
const F32: u32 = 0;

// M = Mamba2, - = dense squared ReLU, * = full attention.
// The two per-block GGUF arrays and all tensor names independently constrain this map.
const PATTERN: &[u8; LAYERS] = b"M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-";

fn metadata() -> BTreeMap<&'static str, Value> {
    use Value::{Arr, Bool, Str, F, I, U};
    let schedule = |kind, size| {
        Arr(PATTERN
            .iter()
            .map(|&k| I(if k == kind { size } else { 0 }))
            .collect())
    };
    BTreeMap::from([
        ("general.architecture", Str("nemotron_h".into())),
        ("general.type", Str("model".into())),
        ("general.quantization_version", U(2)),
        ("general.file_type", U(7)),
        ("nemotron_h.block_count", U(LAYERS as u64)),
        ("nemotron_h.context_length", U(CONTEXT as u64)),
        ("nemotron_h.embedding_length", U(WIDTH as u64)),
        ("nemotron_h.feed_forward_length", schedule(b'-', FFN as i64)),
        ("nemotron_h.attention.head_count", U(40)),
        (
            "nemotron_h.attention.head_count_kv",
            schedule(b'*', KV_HEADS as i64),
        ),
        ("nemotron_h.attention.layer_norm_rms_epsilon", F(EPS.into())),
        ("nemotron_h.attention.layer_norm_epsilon", F(EPS.into())),
        ("nemotron_h.vocab_size", U(VOCAB as u64)),
        // This exporter writes hidden_width / head_count even for a graph
        // with no rotary embedding. Never use 78 as the attention head width.
        ("nemotron_h.rope.dimension_count", U(78)),
        ("nemotron_h.rope.scaling.finetuned", Bool(false)),
        ("nemotron_h.ssm.conv_kernel", U(4)),
        ("nemotron_h.ssm.state_size", U(128)),
        ("nemotron_h.ssm.group_count", U(8)),
        ("nemotron_h.ssm.inner_size", U(7680)),
        ("nemotron_h.ssm.time_step_rank", U(96)),
        ("nemotron_h.attention.key_length", U(HEAD_DIM as u64)),
        ("nemotron_h.attention.value_length", U(HEAD_DIM as u64)),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("pixtral".into())),
        ("tokenizer.ggml.bos_token_id", U(1)),
        ("tokenizer.ggml.eos_token_id", U(11)),
        ("tokenizer.ggml.unknown_token_id", U(0)),
        ("tokenizer.ggml.padding_token_id", U(0)),
        ("tokenizer.ggml.add_bos_token", Bool(true)),
        ("tokenizer.ggml.add_eos_token", Bool(false)),
    ])
}

fn check_profile(meta: &BTreeMap<String, Value>) -> Result<()> {
    let expected = metadata();
    for (k, v) in &expected {
        ensure!(
            meta.get(*k) == Some(v),
            "Nemotron Nano metadata mismatch for {k}"
        );
    }
    for key in meta.keys().filter(|s| s.starts_with("nemotron_h.")) {
        ensure!(
            expected.contains_key(key.as_str()),
            "unsupported Nemotron Nano field {key}"
        );
    }
    Ok(())
}

fn check_vocabulary(meta: &BTreeMap<String, Value>) -> Result<()> {
    let entries = |key: &str| {
        meta.get(key)
            .and_then(Value::as_arr)
            .filter(|v| v.len() == VOCAB)
            .with_context(|| format!("invalid Nemotron Nano {key}"))
    };
    let tokens = entries("tokenizer.ggml.tokens")?;
    entries("tokenizer.ggml.token_type")?;
    for (id, text) in [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (10, "<|im_start|>"),
        (11, "<|im_end|>"),
    ] {
        ensure!(
            tokens[id].as_str() == Some(text),
            "unexpected Nemotron Nano token {id}"
        );
    }
    Ok(())
}

impl NanoModel {
    /// Validate all 263 tensor descriptors and the complete block schedule.
    /// This does not materialize weights or establish tokenizer or output parity.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        ensure!(
            gguf.shards().len() == 1 && gguf.len() == 263,
            "expected a single-file Nemotron Nano 4B Q8_0 checkpoint with 263 tensors"
        );
        check_profile(gguf.metadata())?;
        check_vocabulary(gguf.metadata())?;
        let tensor = |name: &str, kind: u32, shape: &[u64]| -> Result<GgufTensor> {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing Nemotron Nano tensor {name}"))?;
            // All shapes are fixed constants. Every Q8_0 row has whole 32-value blocks.
            let count = shape.iter().product::<u64>();
            let bytes = if kind == F32 {
                count * 4
            } else {
                count / 32 * 34
            };
            ensure!(
                t.kind().0 == kind && t.dims() == shape && t.nbytes() == bytes,
                "unexpected Nemotron Nano tensor {name}"
            );
            Ok(t.clone())
        };
        let mut blocks = Vec::with_capacity(LAYERS);
        for (index, kind) in PATTERN.iter().copied().enumerate() {
            let w = |suffix: &str, dtype, dims: &[u64]| {
                tensor(&format!("blk.{index}.{suffix}"), dtype, dims)
            };
            let mixer = match kind {
                b'M' => Mixer::Recurrent(Box::new(Ssm {
                    input: w("ssm_in.weight", Q8, &[3136, 17504])?,
                    convolution: w("ssm_conv1d.weight", F32, &[4, 9728])?,
                    bias: w("ssm_conv1d.bias", F32, &[9728])?,
                    dt_bias: w("ssm_dt.bias", F32, &[96])?,
                    a: w("ssm_a", F32, &[1, 96])?,
                    d: w("ssm_d", F32, &[1, 96])?,
                    norm: w("ssm_norm.weight", F32, &[960, 8])?,
                    output: w("ssm_out.weight", Q8, &[7680, 3136])?,
                })),
                b'*' => Mixer::Attention(Box::new(Attention {
                    query: w("attn_q.weight", Q8, &[3136, 5120])?,
                    key: w("attn_k.weight", Q8, &[3136, 1024])?,
                    value: w("attn_v.weight", Q8, &[3136, 1024])?,
                    output: w("attn_output.weight", Q8, &[5120, 3136])?,
                })),
                b'-' => Mixer::Dense {
                    up: w("ffn_up.weight", Q8, &[3136, 12544])?,
                    down: w("ffn_down.weight", Q8, &[12544, 3136])?,
                },
                _ => unreachable!("fixed block schedule"),
            };
            blocks.push(Block {
                norm: w("attn_norm.weight", F32, &[3136])?,
                mixer,
            });
        }
        Ok(Self {
            blocks,
            embedding: tensor("token_embd.weight", Q8, &[3136, 131072])?,
            norm: tensor("output_norm.weight", F32, &[3136])?,
            head: tensor("output.weight", Q8, &[3136, 131072])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_has_the_exact_profile_and_no_moe() {
        let count = |kind| PATTERN.iter().filter(|&&k| k == kind).count();
        assert_eq!((count(b'M'), count(b'*'), count(b'-')), (21, 4, 17));
        assert_eq!(
            PATTERN
                .iter()
                .enumerate()
                .filter_map(|(i, &k)| (k == b'*').then_some(i))
                .collect::<Vec<_>>(),
            [12, 17, 24, 32]
        );
        let original: BTreeMap<_, _> = metadata()
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        check_profile(&original).unwrap();
        for field in original.keys() {
            let mut changed = original.clone();
            changed.remove(field);
            assert!(check_profile(&changed).is_err(), "accepted missing {field}");
        }
        let mut changed = original.clone();
        changed.insert("nemotron_h.expert_count".into(), Value::U(512));
        assert!(check_profile(&changed).is_err());
        let mut changed = original.clone();
        changed.insert(
            "general.architecture".into(),
            Value::Str("nemotron_h_moe".into()),
        );
        assert!(check_profile(&changed).is_err());
        for key in [
            "nemotron_h.attention.head_count_kv",
            "nemotron_h.feed_forward_length",
        ] {
            let mut changed = original.clone();
            if let Some(Value::Arr(entries)) = changed.get_mut(key) {
                entries.rotate_right(1);
            }
            assert!(check_profile(&changed).is_err());
        }
    }
}
