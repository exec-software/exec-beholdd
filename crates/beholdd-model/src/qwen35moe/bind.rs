//! The single-file LM Studio Q8_0 export. Other quantizations and exports
//! containing additional speculative layers require their own manifests.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_format::{gguf::Value, Gguf, GgufTensor};

use crate::qwen35::config::{Attention, DeltaNet, FullAttention};

use super::{Block, Experts, Qwen36Model, LAYERS, VOCAB, WIDTH};

const F32: u32 = 0;
const Q8: u32 = 8;

fn profile() -> BTreeMap<&'static str, Value> {
    use Value::{Arr, Bool, Str, F, I, U};
    BTreeMap::from([
        ("general.architecture", Str("qwen35moe".into())),
        ("general.type", Str("model".into())),
        ("general.name", Str("Qwen_Qwen3.6 35B A3B".into())),
        ("general.file_type", U(7)),
        ("general.quantization_version", U(2)),
        ("qwen35moe.block_count", U(40)),
        ("qwen35moe.context_length", U(262144)),
        ("qwen35moe.embedding_length", U(2048)),
        ("qwen35moe.attention.head_count", U(16)),
        ("qwen35moe.attention.head_count_kv", U(2)),
        ("qwen35moe.attention.key_length", U(256)),
        ("qwen35moe.attention.value_length", U(256)),
        (
            "qwen35moe.attention.layer_norm_rms_epsilon",
            F(f64::from(1e-6_f32)),
        ),
        (
            "qwen35moe.rope.dimension_sections",
            Arr(vec![I(11), I(11), I(10), I(0)]),
        ),
        ("qwen35moe.rope.dimension_count", U(64)),
        ("qwen35moe.rope.freq_base", F(10_000_000.0)),
        ("qwen35moe.expert_count", U(256)),
        ("qwen35moe.expert_used_count", U(8)),
        ("qwen35moe.expert_feed_forward_length", U(512)),
        ("qwen35moe.expert_shared_feed_forward_length", U(512)),
        ("qwen35moe.ssm.conv_kernel", U(4)),
        ("qwen35moe.ssm.state_size", U(128)),
        ("qwen35moe.ssm.group_count", U(16)),
        ("qwen35moe.ssm.time_step_rank", U(32)),
        ("qwen35moe.ssm.inner_size", U(4096)),
        ("qwen35moe.full_attention_interval", U(4)),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("qwen35".into())),
        ("tokenizer.ggml.eos_token_id", U(248046)),
        ("tokenizer.ggml.bos_token_id", U(248044)),
        ("tokenizer.ggml.padding_token_id", U(248044)),
        ("tokenizer.ggml.add_bos_token", Bool(false)),
    ])
}

fn check_metadata(meta: &BTreeMap<String, Value>) -> Result<()> {
    let expected = profile();
    for (&key, value) in &expected {
        ensure!(
            meta.get(key) == Some(value),
            "expected Qwen3.6 metadata {key}"
        );
    }
    for key in meta.keys().filter(|k| k.starts_with("qwen35moe.")) {
        ensure!(
            expected.contains_key(key.as_str()),
            "unsupported Qwen3.6 field {key}"
        );
    }
    let get = |name: &str| {
        meta.get(name)
            .and_then(Value::as_arr)
            .filter(|entries| entries.len() == VOCAB)
            .with_context(|| format!("invalid Qwen3.6 {name}"))
    };
    let tokens = get("tokenizer.ggml.tokens")?;
    let types = get("tokenizer.ggml.token_type")?;
    for (id, token) in [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248053, "<|vision_start|>"),
        (248054, "<|vision_end|>"),
        (248055, "<|vision_pad|>"),
        (248056, "<|image_pad|>"),
        (248057, "<|video_pad|>"),
    ] {
        ensure!(
            tokens[id].as_str() == Some(token) && types[id].as_u64() == Some(3),
            "invalid Qwen3.6 control token {id}"
        );
    }
    Ok(())
}

fn layout(name: &str, expected_kind: u32, shape: &[u64], tensor: &GgufTensor) -> Result<()> {
    ensure!(
        tensor.kind().0 == expected_kind && tensor.dims() == shape,
        "invalid Qwen3.6 tensor {name}"
    );
    // All callers supply small, fixed shape constants from the manifest.
    let elems = shape.iter().product::<u64>();
    let bytes = if expected_kind == Q8 {
        elems / 32 * 34
    } else {
        elems * 4
    };
    ensure!(tensor.nbytes() == bytes, "wrong byte length for {name}");
    Ok(())
}

impl Qwen36Model {
    /// Validate every declared tensor without reading the weight payload.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        ensure!(
            gguf.shards().len() == 1 && gguf.len() == 733,
            "expected one 733-tensor Qwen3.6-35B-A3B Q8_0 file"
        );
        check_metadata(gguf.metadata())?;
        let bind = |name: &str, kind, shape: &[u64]| {
            let t = gguf
                .get(name)
                .with_context(|| format!("missing Qwen3.6 tensor {name}"))?;
            layout(name, kind, shape, t)?;
            Ok::<_, anyhow::Error>(t.clone())
        };
        let mut blocks = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let w =
                |name: &str, kind, shape: &[u64]| bind(&format!("blk.{layer}.{name}"), kind, shape);
            let attention = if layer % 4 == 3 {
                Attention::Full(FullAttention {
                    query_gate: w("attn_q.weight", Q8, &[2048, 8192])?,
                    key: w("attn_k.weight", Q8, &[2048, 512])?,
                    value: w("attn_v.weight", Q8, &[2048, 512])?,
                    query_norm: w("attn_q_norm.weight", F32, &[256])?,
                    key_norm: w("attn_k_norm.weight", F32, &[256])?,
                    output: w("attn_output.weight", Q8, &[4096, 2048])?,
                })
            } else {
                Attention::DeltaNet(DeltaNet {
                    qkv: w("attn_qkv.weight", Q8, &[2048, 8192])?,
                    gate: w("attn_gate.weight", Q8, &[2048, 4096])?,
                    alpha: w("ssm_alpha.weight", Q8, &[2048, 32])?,
                    beta: w("ssm_beta.weight", Q8, &[2048, 32])?,
                    conv: w("ssm_conv1d.weight", F32, &[4, 8192])?,
                    a: w("ssm_a", F32, &[32])?,
                    dt_bias: w("ssm_dt.bias", F32, &[32])?,
                    norm: w("ssm_norm.weight", F32, &[128])?,
                    output: w("ssm_out.weight", Q8, &[4096, 2048])?,
                })
            };
            blocks.push(Block {
                attention,
                pre: w("attn_norm.weight", F32, &[2048])?,
                post: w("post_attention_norm.weight", F32, &[2048])?,
                ffn: Experts {
                    router: w("ffn_gate_inp.weight", F32, &[2048, 256])?,
                    shared_gate: w("ffn_gate_inp_shexp.weight", F32, &[2048])?,
                    routed: [
                        w("ffn_gate_exps.weight", Q8, &[2048, 512, 256])?,
                        w("ffn_up_exps.weight", Q8, &[2048, 512, 256])?,
                        w("ffn_down_exps.weight", Q8, &[512, 2048, 256])?,
                    ],
                    shared: [
                        w("ffn_gate_shexp.weight", Q8, &[2048, 512])?,
                        w("ffn_up_shexp.weight", Q8, &[2048, 512])?,
                        w("ffn_down_shexp.weight", Q8, &[512, 2048])?,
                    ],
                },
            });
        }
        let shape = [WIDTH as u64, VOCAB as u64];
        Ok(Self {
            embedding: bind("token_embd.weight", Q8, &shape)?,
            output_norm: bind("output_norm.weight", F32, &[2048])?,
            output: bind("output.weight", Q8, &shape)?,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_altered_hybrid_schedule_before_tokenizer_arrays() {
        let mut meta: BTreeMap<_, _> = profile()
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        for key in [
            "qwen35moe.expert_count",
            "qwen35moe.full_attention_interval",
            "qwen35moe.rope.dimension_sections",
            "qwen35moe.ssm.group_count",
            "qwen35moe.nextn_predict_layers",
        ] {
            let old = meta.insert(key.into(), Value::U(1));
            assert!(check_metadata(&meta).unwrap_err().to_string().contains(key));
            if let Some(v) = old {
                meta.insert(key.into(), v);
            } else {
                meta.remove(key);
            }
        }
    }

    #[test]
    #[ignore = "requires BEHOLDD_QWEN36_MODEL and BEHOLDD_QWEN36_PROJECTOR, metadata only"]
    fn real_qwen36_pair_binds_and_cancels_before_payload_reads() -> Result<()> {
        use crate::{qwen35moe::Qwen36Projector, Qwen2Tokenizer};
        use beholdd_memory::ResidentSource;
        let file = Gguf::open_single(
            std::env::var_os("BEHOLDD_QWEN36_MODEL").context("set BEHOLDD_QWEN36_MODEL")?,
        )?;
        let visual = Gguf::open_single(
            std::env::var_os("BEHOLDD_QWEN36_PROJECTOR").context("set BEHOLDD_QWEN36_PROJECTOR")?,
        )?;
        let model = Qwen36Model::load(&file)?;
        let encoder = Qwen36Projector::bind(&visual, &model)?;
        assert_eq!(encoder.memory_plan(64, 64)?.feature_bytes(), 4 * 2048 * 4);
        assert!(Qwen36Projector::bind(&file, &model).is_err());
        let tok = Qwen2Tokenizer::from_gguf(&file)?;
        assert_eq!(tok.encode("Hello!", false)?, [9419, 0]);
        assert_eq!(tok.eos_token_id(), 248046);
        let span = "<|vision_start|><|image_pad|><|vision_end|>";
        assert_eq!(tok.encode(span, true)?, [248053, 248056, 248054]);
        assert_ne!(tok.encode(span, false)?, [248053, 248056, 248054]);
        assert_eq!(tok.decode(&[248053, 248056, 248054], true)?, span);
        let template = tok.chat_template().context("missing template")?;
        assert_eq!(template.len(), 7764);
        assert!(template.contains(span));
        let direct = ResidentSource::new(&file);
        for (source, prompt, why) in [
            (ResidentSource::new(&visual), vec![9419], "source mismatch"),
            (direct, vec![248056], "media controls"),
            (direct, vec![9419], "cancelled"),
        ] {
            let err = model
                .generate_greedy_controlled(
                    &source,
                    &prompt,
                    None,
                    1,
                    &[248046],
                    || anyhow::bail!("cancelled"),
                    |_| panic!("cancelled run emitted"),
                )
                .unwrap_err();
            assert!(format!("{err:#}").contains(why), "{err:#}");
        }
        Ok(())
    }
}
