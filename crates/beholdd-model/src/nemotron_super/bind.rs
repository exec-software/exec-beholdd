//! N1 metadata-only binder for LM Studio's Nemotron 3 Super Q4_K_M split,
//! revision 16410500b9bdc62081c34cc2dff52471e001f970. N0 payload checks and
//! independent numerical qualification are separate requirements.

use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use beholdd_core::ggml_block_geometry;
use beholdd_format::{gguf::Value, Gguf, GgufTensor, RangeReader};
use sha2::{Digest, Sha256};

use super::{Attention, Block, Mixer, Moe, Ssm, SuperModel, CONTEXT, EPS, LAYERS, VOCAB, WIDTH};

const F32: u32 = 0;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
const TENSORS: usize = 763;
const KEYS: usize = 52;
const W: u64 = WIDTH as u64;
const V: u64 = VOCAB as u64;

// Mamba2, latent experts, and full attention respectively. Neither array
// alone identifies the block kind. Do not infer the schedule from the file.
const PATTERN: &[u8; LAYERS] =
    b"MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME";
const HIGH_PRECISION_EXPERTS: [usize; 20] = [
    1, 3, 5, 8, 10, 19, 28, 34, 37, 43, 52, 61, 67, 70, 76, 79, 81, 83, 85, 87,
];

struct Shard {
    bytes: u64,
    header: u64,
    count: usize,
}

const SHARDS: [Shard; 3] = [
    Shard {
        bytes: 39_205_633_408,
        header: 7_893_863,
        count: 358,
    },
    Shard {
        bytes: 39_720_681_760,
        header: 22_282,
        count: 362,
    },
    Shard {
        bytes: 7_124_764_416,
        header: 2_798,
        count: 43,
    },
];

fn check_split(gguf: &Gguf) -> Result<()> {
    ensure!(
        gguf.shard_count() == SHARDS.len() && gguf.len() == TENSORS,
        "Nemotron Super Q4_K_M requires three shards and {TENSORS} tensors"
    );
    for (i, shard) in SHARDS.iter().enumerate() {
        let name = format!(
            "NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-{:05}-of-00003.gguf",
            i + 1
        );
        // Gguf validates the three split keys on every shard. No other
        // metadata is allowed on the continuations.
        let keys = if i == 0 { KEYS } else { 3 };
        ensure!(
            gguf.shards()[i].file_name().and_then(|s| s.to_str()) == Some(name.as_str())
                && gguf.shard_len(i) == Some(shard.bytes)
                && gguf.shard_header(i) == Some((3, shard.header, keys)),
            "unexpected Nemotron Super split header or length for {name}"
        );
    }
    Ok(())
}

fn profile() -> BTreeMap<&'static str, Value> {
    use Value::{Arr, Bool, Str, F, I, U};
    let schedule = |kind, size| {
        Arr(PATTERN
            .iter()
            .map(|&k| I(if k == kind { size } else { 0 }))
            .collect())
    };
    BTreeMap::from([
        ("general.architecture", Str("nemotron_h_moe".into())),
        ("general.type", Str("model".into())),
        ("general.sampling.top_p", F(0.95f32.into())),
        ("general.sampling.temp", F(1.0)),
        ("general.name", Str("Nemotron 3 Super 120B A12B".into())),
        ("general.size_label", Str("120B".into())),
        ("general.quantization_version", U(2)),
        ("general.file_type", U(15)),
        ("nemotron_h_moe.block_count", U(LAYERS as u64)),
        ("nemotron_h_moe.context_length", U(CONTEXT as u64)),
        ("nemotron_h_moe.embedding_length", U(W)),
        ("nemotron_h_moe.feed_forward_length", schedule(b'E', 2688)),
        ("nemotron_h_moe.attention.head_count", U(32)),
        ("nemotron_h_moe.attention.head_count_kv", schedule(b'*', 2)),
        ("nemotron_h_moe.rope.freq_base", F(10000.0)),
        (
            "nemotron_h_moe.attention.layer_norm_rms_epsilon",
            F(EPS.into()),
        ),
        ("nemotron_h_moe.attention.layer_norm_epsilon", F(EPS.into())),
        ("nemotron_h_moe.expert_used_count", U(22)),
        ("nemotron_h_moe.expert_group_count", U(1)),
        ("nemotron_h_moe.expert_group_used_count", U(1)),
        ("nemotron_h_moe.vocab_size", U(V)),
        ("nemotron_h_moe.rope.dimension_count", U(128)),
        ("nemotron_h_moe.ssm.conv_kernel", U(4)),
        ("nemotron_h_moe.ssm.state_size", U(128)),
        ("nemotron_h_moe.ssm.group_count", U(8)),
        ("nemotron_h_moe.ssm.inner_size", U(8192)),
        ("nemotron_h_moe.ssm.time_step_rank", U(128)),
        ("nemotron_h_moe.rope.scaling.finetuned", Bool(false)),
        ("nemotron_h_moe.attention.key_length", U(128)),
        ("nemotron_h_moe.attention.value_length", U(128)),
        ("nemotron_h_moe.expert_feed_forward_length", U(2688)),
        ("nemotron_h_moe.expert_shared_feed_forward_length", U(5376)),
        ("nemotron_h_moe.expert_count", U(512)),
        ("nemotron_h_moe.expert_shared_count", U(1)),
        ("nemotron_h_moe.expert_weights_norm", Bool(true)),
        ("nemotron_h_moe.expert_weights_scale", F(5.0)),
        ("nemotron_h_moe.moe_latent_size", U(1024)),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("pixtral".into())),
        ("tokenizer.ggml.bos_token_id", U(1)),
        ("tokenizer.ggml.eos_token_id", U(11)),
        ("tokenizer.ggml.unknown_token_id", U(0)),
        ("tokenizer.ggml.padding_token_id", U(11)),
        ("tokenizer.ggml.add_bos_token", Bool(false)),
        ("tokenizer.ggml.add_eos_token", Bool(false)),
        ("split.no", U(0)),
        ("split.count", U(3)),
        ("split.tensors.count", I(TENSORS as i64)),
    ])
}

fn check_profile(meta: &BTreeMap<String, Value>) -> Result<()> {
    ensure!(
        meta.len() == KEYS,
        "expected exactly {KEYS} Super metadata fields"
    );
    for (key, expected) in profile() {
        ensure!(
            meta.get(key) == Some(&expected),
            "missing or unexpected Nemotron Super metadata for {key}"
        );
    }
    Ok(())
}

// The independently captured header descriptors use compact UTF-8 JSON for
// each array. Hash one element at a time, without another vocabulary-sized copy.
fn array_digest(values: &[Value], integers: bool) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"[");
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            hash.update(b",");
        }
        if integers {
            let n = value.as_u64().context("invalid Super token type")?;
            serde_json::to_writer(&mut hash, &n)?;
        } else {
            serde_json::to_writer(
                &mut hash,
                value.as_str().context("expected tokenizer string")?,
            )?;
        }
    }
    hash.update(b"]");
    Ok(format!("{:x}", hash.finalize()))
}

const CONTROLS: [&str; 18] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
];

fn check_controls(tokens: &[Value], types: &[Value]) -> Result<()> {
    for (i, text) in CONTROLS.into_iter().enumerate() {
        let kind = if i < 12 { 3 } else { 4 };
        ensure!(
            tokens.get(i).and_then(Value::as_str) == Some(text)
                && types.get(i).and_then(Value::as_u64) == Some(kind),
            "unexpected Nemotron Super control {i}"
        );
    }
    Ok(())
}

fn check_tokenizer(meta: &BTreeMap<String, Value>) -> Result<()> {
    let array = |key: &str, len| {
        meta.get(key)
            .and_then(Value::as_arr)
            .filter(|a| a.len() == len)
            .with_context(|| format!("invalid Nemotron Super {key}"))
    };
    let tokens = array("tokenizer.ggml.tokens", VOCAB)?;
    let types = array("tokenizer.ggml.token_type", VOCAB)?;
    let merges = array("tokenizer.ggml.merges", 269_443)?;
    check_controls(tokens, types)?;
    for (key, entries, integers, digest) in [
        (
            "tokens",
            tokens,
            false,
            "22367a55be430911044b562da61ff5f97c538a9b238d9165d79d6ecac0e4b524",
        ),
        (
            "token_type",
            types,
            true,
            "43639400426ad04984c61e171d733f2d41e69ceecbf04a6db6ec741fe55f6730",
        ),
        (
            "merges",
            merges,
            false,
            "c1643c0176ce236a14d031bd8c5aaa07759e3d27dc77ccc1cb3ebe9127f0f37c",
        ),
    ] {
        ensure!(
            array_digest(entries, integers)? == digest,
            "unexpected Super tokenizer {key}"
        );
    }
    let template = meta
        .get("tokenizer.chat_template")
        .and_then(Value::as_str)
        .context("missing Super template")?;
    ensure!(
        template.len() == 10_771
            && format!("{:x}", Sha256::digest(template.as_bytes()))
                == "575fb74f54ed264df9047d0ecce3c98938aae953fb4f50356675706264cbb68a",
        "unexpected Nemotron Super chat template"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot<'a> {
    kind: u32,
    dims: &'a [u64],
    shard: usize,
    offset: u64,
    bytes: u64,
}

// Walk the frozen physical order, independent of the incoming tensor index.
// Blocks 41 and 83 cross shard boundaries immediately after exp_probs_b.bias.
// All expected dimensions below are constants in GGUF (fastest-first) order.
fn manifest(mut visit: impl FnMut(&str, Slot<'static>) -> Result<()>) -> Result<()> {
    let mut shard = 0;
    let mut in_shard = 0;
    let mut offset = SHARDS[0].header.next_multiple_of(32);
    let mut push = |name: &str, kind, dims: &'static [u64]| -> Result<()> {
        let split = SHARDS
            .get(shard)
            .context("Super manifest exceeds shard count")?;
        let (block, block_bytes) =
            ggml_block_geometry(kind).context("unknown Super tensor type")?;
        ensure!(
            dims[0].is_multiple_of(block as u64),
            "invalid Super row width for {name}"
        );
        let bytes = dims.iter().product::<u64>() / block as u64 * block_bytes as u64;
        visit(
            name,
            Slot {
                kind,
                dims,
                shard,
                offset,
                bytes,
            },
        )?;
        offset += bytes.next_multiple_of(32);
        in_shard += 1;
        if in_shard == split.count {
            ensure!(
                offset == split.bytes,
                "Super manifest length mismatch at shard {shard}"
            );
            shard += 1;
            in_shard = 0;
            if let Some(next) = SHARDS.get(shard) {
                offset = next.header.next_multiple_of(32);
            }
        }
        Ok(())
    };
    push("output.weight", Q6_K, &[W, V])?;
    push("output_norm.weight", F32, &[W])?;
    push("token_embd.weight", Q4_K, &[W, V])?;
    for (i, kind) in PATTERN.iter().copied().enumerate() {
        let mut w =
            |suffix: &str, ty, dims: &'static [u64]| push(&format!("blk.{i}.{suffix}"), ty, dims);
        if kind == b'*' {
            w("attn_k.weight", Q4_K, &[W, 256])?;
        }
        w("attn_norm.weight", F32, &[W])?;
        match kind {
            b'*' => {
                let value = if matches!(i, 7 | 36 | 69 | 78) {
                    Q6_K
                } else {
                    Q4_K
                };
                w("attn_output.weight", Q4_K, &[W, W])?;
                w("attn_q.weight", Q4_K, &[W, W])?;
                w("attn_v.weight", value, &[W, 256])?;
            }
            b'M' => {
                w("ssm_a", F32, &[1, 128])?;
                w("ssm_conv1d.bias", F32, &[10240])?;
                w("ssm_conv1d.weight", F32, &[4, 10240])?;
                w("ssm_d", F32, &[1, 128])?;
                w("ssm_dt.bias", F32, &[128])?;
                w("ssm_in.weight", Q4_K, &[W, 18560])?;
                w("ssm_norm.weight", F32, &[1024, 8])?;
                w("ssm_out.weight", Q4_K, &[8192, W])?;
            }
            b'E' => {
                let (routed, shared) = if HIGH_PRECISION_EXPERTS.contains(&i) {
                    (Q8_0, Q6_K)
                } else {
                    (Q5_0, Q4_K)
                };
                w("exp_probs_b.bias", F32, &[512])?;
                w("ffn_down_exps.weight", routed, &[2688, 1024, 512])?;
                w("ffn_down_shexp.weight", shared, &[5376, W])?;
                w("ffn_gate_inp.weight", F32, &[W, 512])?;
                w("ffn_latent_down.weight", Q4_K, &[W, 1024])?;
                w("ffn_latent_up.weight", Q4_K, &[1024, W])?;
                w("ffn_up_exps.weight", Q4_K, &[1024, 2688, 512])?;
                w("ffn_up_shexp.weight", Q4_K, &[W, 5376])?;
            }
            _ => unreachable!("constant Super schedule"),
        }
    }
    ensure!(shard == SHARDS.len(), "incomplete Super manifest");
    Ok(())
}

fn check_layout<'a>(lookup: impl Fn(&str) -> Option<Slot<'a>>) -> Result<()> {
    manifest(|name, expected| {
        let actual =
            lookup(name).with_context(|| format!("missing Nemotron Super tensor {name}"))?;
        ensure!(
            actual == expected,
            "incorrect Super layout for {name}: got {actual:?}, expected {expected:?}"
        );
        Ok(())
    })
}

impl SuperModel {
    /// Check the pinned Super Q4_K_M descriptor set. This operation reads only
    /// the already-parsed index and metadata. It cannot authenticate the payloads.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        check_split(gguf)?;
        let meta = gguf.metadata();
        check_profile(meta)?;
        check_tokenizer(meta)?;
        check_layout(|name| {
            gguf.get(name).map(|t| Slot {
                kind: t.kind().0,
                dims: t.dims(),
                shard: t.shard(),
                offset: t.offset(),
                bytes: t.nbytes(),
            })
        })?;

        let tensor = |name: &str| -> Result<GgufTensor> {
            gguf.get(name)
                .cloned()
                .with_context(|| format!("missing Super tensor {name}"))
        };
        let mut blocks = Vec::with_capacity(LAYERS);
        for (i, kind) in PATTERN.iter().copied().enumerate() {
            let w = |suffix: &str| tensor(&format!("blk.{i}.{suffix}"));
            let mixer = match kind {
                b'*' => Mixer::Attention(Attention {
                    q: w("attn_q.weight")?,
                    k: w("attn_k.weight")?,
                    v: w("attn_v.weight")?,
                    out: w("attn_output.weight")?,
                }),
                b'M' => Mixer::Ssm(Ssm {
                    input: w("ssm_in.weight")?,
                    conv: w("ssm_conv1d.weight")?,
                    bias: w("ssm_conv1d.bias")?,
                    a: w("ssm_a")?,
                    d: w("ssm_d")?,
                    dt: w("ssm_dt.bias")?,
                    norm: w("ssm_norm.weight")?,
                    out: w("ssm_out.weight")?,
                }),
                b'E' => Mixer::Moe(Moe {
                    router: w("ffn_gate_inp.weight")?,
                    bias: w("exp_probs_b.bias")?,
                    latent_down: w("ffn_latent_down.weight")?,
                    latent_up: w("ffn_latent_up.weight")?,
                    up: w("ffn_up_exps.weight")?,
                    down: w("ffn_down_exps.weight")?,
                    shared_up: w("ffn_up_shexp.weight")?,
                    shared_down: w("ffn_down_shexp.weight")?,
                }),
                _ => unreachable!("constant Super schedule"),
            };
            blocks.push(Block {
                norm: w("attn_norm.weight")?,
                mixer,
            });
        }
        Ok(Self {
            embedding: tensor("token_embd.weight")?,
            norm: tensor("output_norm.weight")?,
            output: tensor("output.weight")?,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_whitelist_and_independent_block_arrays() {
        let mut meta: BTreeMap<String, Value> = profile()
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        // These four fields have separate digest and length checks.
        for key in [
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges",
            "tokenizer.chat_template",
        ] {
            meta.insert(key.into(), Value::Arr(vec![]));
        }
        check_profile(&meta).unwrap();
        for (key, _) in profile() {
            let mut altered = meta.clone();
            altered.insert(key.into(), Value::I(-1));
            assert!(check_profile(&altered).is_err(), "accepted {key}");
        }
        for key in [
            "nemotron_h_moe.feed_forward_length",
            "nemotron_h_moe.attention.head_count_kv",
        ] {
            let mut altered = meta.clone();
            if let Some(Value::Arr(schedule)) = altered.get_mut(key) {
                schedule.rotate_right(1);
            }
            assert!(check_profile(&altered).is_err(), "accepted reordered {key}");
        }
        let mut unsigned_count = meta.clone();
        unsigned_count.insert("split.tensors.count".into(), Value::U(TENSORS as u64));
        assert!(check_profile(&unsigned_count).is_err());
        meta.insert("nemotron_h_moe.extra".into(), Value::U(0));
        assert!(check_profile(&meta).is_err());
    }

    #[test]
    fn compact_utf8_hash_and_control_types() {
        let values = [Value::Str("Ġ \n".into()), Value::Str("\"".into())];
        let compact = r#"["Ġ \n","\""]"#;
        assert_eq!(
            array_digest(&values, false).unwrap(),
            format!("{:x}", Sha256::digest(compact.as_bytes()))
        );
        assert!(array_digest(&values, true).is_err());
        assert!(array_digest(&[Value::I(-1)], true).is_err());
        assert_eq!(
            array_digest(&[Value::U(3), Value::I(4)], true).unwrap(),
            format!("{:x}", Sha256::digest(b"[3,4]"))
        );
        let mut tokens: Vec<_> = CONTROLS.iter().map(|s| Value::Str((*s).into())).collect();
        let mut types: Vec<_> = (0..18)
            .map(|i| Value::I(if i < 12 { 3 } else { 4 }))
            .collect();
        check_controls(&tokens, &types).unwrap();
        types[12] = Value::I(3);
        assert!(check_controls(&tokens, &types).is_err());
        types[12] = Value::I(4);
        tokens.swap(1, 11);
        assert!(check_controls(&tokens, &types).is_err());
    }

    #[test]
    fn pinned_split_boundaries_modes_and_layout_mutations() -> Result<()> {
        let mut slots = BTreeMap::new();
        let mut kinds = [0; 15];
        manifest(|name, slot| {
            kinds[slot.kind as usize] += 1;
            assert!(slots.insert(name.to_owned(), slot).is_none());
            Ok(())
        })?;
        assert_eq!(slots.len(), TENSORS);
        assert_eq!(
            (kinds[0], kinds[6], kinds[8], kinds[12], kinds[14]),
            (409, 20, 20, 289, 25)
        );
        check_layout(|name| slots.get(name).copied())?;
        for (name, shard, offset, kind) in [
            ("output.weight", 0, 7_893_888, Q6_K),
            ("blk.7.attn_k.weight", 0, 7_998_866_304, Q4_K),
            ("blk.41.exp_probs_b.bias", 0, 39_205_631_360, F32),
            ("blk.41.ffn_down_exps.weight", 1, 22_304, Q5_0),
            ("blk.83.exp_probs_b.bias", 1, 39_720_679_712, F32),
            ("blk.83.ffn_down_exps.weight", 2, 2_816, Q8_0),
        ] {
            let s = slots[name];
            assert_eq!((s.shard, s.offset, s.kind), (shard, offset, kind), "{name}");
        }
        for target in [
            "blk.0.ssm_in.weight",
            "blk.7.attn_v.weight",
            "blk.41.ffn_down_exps.weight",
        ] {
            let s = slots[target];
            for replacement in [
                None,
                Some(Slot { dims: &[W, W], ..s }),
                Some(Slot { kind: F32, ..s }),
                Some(Slot {
                    bytes: s.bytes - 1,
                    ..s
                }),
                Some(Slot {
                    shard: s.shard + 1,
                    ..s
                }),
                Some(Slot {
                    offset: s.offset + 32,
                    ..s
                }),
            ] {
                assert!(
                    check_layout(|name| {
                        if name == target {
                            replacement
                        } else {
                            slots.get(name).copied()
                        }
                    })
                    .is_err(),
                    "accepted mutation of {target}"
                );
            }
        }
        Ok(())
    }
}
