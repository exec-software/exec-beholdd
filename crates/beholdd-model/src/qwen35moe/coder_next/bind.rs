//! Metadata-only binding for LM Studio's split Qwen3-Coder-Next exports.
//! These two qwen3next layouts have their own schedule, fused BA projection,
//! BF16 shared gate and tokenizer. Payload provenance is checked separately.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use beholdd_core::ggml_block_geometry;
use beholdd_format::{gguf::Value, Gguf, GgufTensor, RangeReader};
use sha2::{Digest, Sha256};

use super::{
    CoderNextModel, NextAttention, NextBlock, NextDelta, CONTEXT, EPS, LAYERS, TOP, VOCAB, WIDTH,
};
use crate::{qwen35::config::FullAttention, qwen35moe::Experts};

const F32: u32 = 0;
const BF16: u32 = 30;
const TENSORS: usize = 843;
const KEYS: usize = 42;
const W: u64 = WIDTH as u64;
const V: u64 = VOCAB as u64;

struct Shard {
    bytes: u64,
    header: u64,
    count: usize,
}

#[derive(Clone, Copy)]
struct Export {
    label: &'static str,
    file_type: u64,
    kind: u32,
    shards: &'static [Shard],
}

impl Export {
    fn shard_name(self, index: usize) -> String {
        format!(
            "Qwen3-Coder-Next-{}-{:05}-of-{:05}.gguf",
            self.label,
            index + 1,
            self.shards.len()
        )
    }
}

const Q6_K: Export = Export {
    label: "Q6_K",
    file_type: 18,
    kind: 14,
    shards: &[
        Shard {
            bytes: 39_816_544_640,
            header: 5_967_735,
            count: 514,
        },
        Shard {
            bytes: 25_711_922_144,
            header: 20_958,
            count: 329,
        },
    ],
};
const Q8_0: Export = Export {
    label: "Q8_0",
    file_type: 7,
    kind: 8,
    shards: &[
        Shard {
            bytes: 39_835_340_000,
            header: 5_960_145,
            count: 394,
        },
        Shard {
            bytes: 39_746_147_936,
            header: 25_428,
            count: 400,
        },
        Shard {
            bytes: 5_230_570_144,
            header: 3_226,
            count: 49,
        },
    ],
};

const EXPORTS: [Export; 2] = [Q6_K, Q8_0];

fn check_split(gguf: &Gguf) -> Result<Export> {
    let file_type = gguf.metadata().get("general.file_type");
    let export = EXPORTS
        .into_iter()
        .find(|e| file_type == Some(&Value::U(e.file_type)))
        .context("expected the Q6_K or Q8_0 Coder-Next export")?;
    let count = export.shards.len();
    ensure!(
        gguf.shard_count() == count && gguf.len() == TENSORS,
        "Coder-Next {} requires {count} shards and {TENSORS} tensors",
        export.label
    );
    for (i, shard) in export.shards.iter().enumerate() {
        // The GGUF reader validates split.no, split.count and split.tensors.count
        // on every file. Continuations must have only those three fields.
        let keys = if i == 0 { KEYS } else { 3 };
        let name = export.shard_name(i);
        ensure!(
            gguf.shards()[i].file_name().and_then(|n| n.to_str()) == Some(name.as_str())
                && gguf.shard_len(i) == Some(shard.bytes)
                && gguf.shard_header(i) == Some((3, shard.header, keys)),
            "unexpected Coder-Next shard name, header or length for {name}"
        );
    }
    Ok(export)
}

fn profile(export: Export) -> BTreeMap<&'static str, Value> {
    use Value::{Bool, Str, F, I, U};
    BTreeMap::from([
        ("general.architecture", Str("qwen3next".into())),
        ("general.type", Str("model".into())),
        ("general.sampling.top_k", I(40)),
        ("general.sampling.top_p", F(0.95_f32.into())),
        ("general.sampling.temp", F(1.0)),
        ("general.name", Str("Qwen_Qwen3 Coder Next".into())),
        ("general.size_label", Str("80B".into())),
        ("general.quantization_version", U(2)),
        ("general.file_type", U(export.file_type)),
        ("qwen3next.block_count", U(LAYERS as u64)),
        ("qwen3next.context_length", U(CONTEXT as u64)),
        ("qwen3next.embedding_length", U(W)),
        ("qwen3next.feed_forward_length", U(5120)),
        ("qwen3next.attention.head_count", U(16)),
        ("qwen3next.attention.head_count_kv", U(2)),
        ("qwen3next.attention.key_length", U(256)),
        ("qwen3next.attention.value_length", U(256)),
        ("qwen3next.attention.layer_norm_rms_epsilon", F(EPS.into())),
        ("qwen3next.rope.freq_base", F(5_000_000.0)),
        ("qwen3next.rope.dimension_count", U(64)),
        ("qwen3next.expert_count", U(512)),
        ("qwen3next.expert_used_count", U(TOP as u64)),
        ("qwen3next.expert_feed_forward_length", U(512)),
        ("qwen3next.expert_shared_feed_forward_length", U(512)),
        ("qwen3next.ssm.conv_kernel", U(4)),
        ("qwen3next.ssm.state_size", U(128)),
        ("qwen3next.ssm.group_count", U(16)),
        ("qwen3next.ssm.time_step_rank", U(32)),
        ("qwen3next.ssm.inner_size", U(4096)),
        ("tokenizer.ggml.model", Str("gpt2".into())),
        ("tokenizer.ggml.pre", Str("qwen2".into())),
        ("tokenizer.ggml.eos_token_id", U(151_645)),
        ("tokenizer.ggml.padding_token_id", U(151_643)),
        ("tokenizer.ggml.bos_token_id", U(151_643)),
        ("tokenizer.ggml.add_bos_token", Bool(false)),
        ("split.no", U(0)),
        ("split.count", U(export.shards.len() as u64)),
        ("split.tensors.count", I(TENSORS as i64)),
    ])
}

fn check_profile(export: Export, meta: &BTreeMap<String, Value>) -> Result<()> {
    ensure!(
        meta.len() == KEYS,
        "expected {KEYS} Coder-Next metadata fields"
    );
    for (key, expected) in profile(export) {
        ensure!(
            meta.get(key) == Some(&expected),
            "missing or unexpected Coder-Next {key}"
        );
    }
    Ok(())
}

// The frozen header digests cover compact JSON encoded as UTF-8. Serialize
// individual entries directly into the hasher, without copying a vocabulary.
fn array_digest(entries: &[Value], integers: bool) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"[");
    for (i, entry) in entries.iter().enumerate() {
        if i != 0 {
            hash.update(b",");
        }
        if integers {
            let Value::I(kind) = entry else {
                anyhow::bail!("expected signed Coder-Next token type");
            };
            ensure!(
                matches!(*kind, 1 | 3 | 4 | 5),
                "invalid Coder-Next token type"
            );
            serde_json::to_writer(&mut hash, kind)?;
        } else {
            serde_json::to_writer(
                &mut hash,
                entry.as_str().context("expected tokenizer string")?,
            )?;
        }
    }
    hash.update(b"]");
    Ok(format!("{:x}", hash.finalize()))
}

fn check_tokenizer(meta: &BTreeMap<String, Value>) -> Result<()> {
    for (key, length, integers, digest) in [
        (
            "tokenizer.ggml.tokens",
            VOCAB,
            false,
            "40d4ea40d5a19d60f50b7acfd7c66026cfca9c0186b7b52a69e757fca65af538",
        ),
        (
            "tokenizer.ggml.token_type",
            VOCAB,
            true,
            "536de815c96740a876dbaaa0b181fc54b71e958de2063d4d1a7f425f8692cc16",
        ),
        (
            "tokenizer.ggml.merges",
            151_387,
            false,
            "24fa2ae2a398e50784a1fff678482094af4f63e6783d35686726abacda8dc371",
        ),
    ] {
        let entries = meta
            .get(key)
            .and_then(Value::as_arr)
            .filter(|arr| arr.len() == length)
            .with_context(|| format!("missing or wrong length for Coder-Next {key}"))?;
        ensure!(
            array_digest(entries, integers)? == digest,
            "unexpected Coder-Next {key}"
        );
    }
    let template = meta
        .get("tokenizer.chat_template")
        .and_then(Value::as_str)
        .context("missing Coder-Next chat template")?;
    ensure!(
        template.len() == 6_053
            && format!("{:x}", Sha256::digest(template.as_bytes()))
                == "702779c11cc81aad7a7e2f3d4390570f8918f86cc46adf8985cb795ed5287435",
        "unexpected Coder-Next chat template"
    );
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot<'a> {
    kind: u32,
    dims: &'a [u64],
    shard: usize,
    offset: u64,
    bytes: u64,
}

// Emit the frozen physical order, including splits inside blocks 29 (Q6_K)
// or 22 and 45 (Q8_0). Dimensions are in GGUF fastest-first order.
fn manifest(
    export: Export,
    mut visit: impl FnMut(&str, Slot<'static>) -> Result<()>,
) -> Result<()> {
    let mut shard = 0;
    let mut in_shard = 0;
    let mut offset = export.shards[0].header.next_multiple_of(32);
    let mut push = |name: &str, kind, dims: &'static [u64]| -> Result<()> {
        let part = export
            .shards
            .get(shard)
            .context("Coder-Next manifest exceeds shard count")?;
        let (block, stride) =
            ggml_block_geometry(kind).context("unknown Coder-Next tensor kind")?;
        ensure!(
            dims[0].is_multiple_of(block as u64),
            "invalid packed row for {name}"
        );
        // The product uses only the constant shapes below.
        let bytes = dims.iter().product::<u64>() / block as u64 * stride as u64;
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
        if in_shard == part.count {
            ensure!(
                offset == part.bytes,
                "Coder-Next manifest extent differs on shard {shard}"
            );
            shard += 1;
            in_shard = 0;
            if let Some(next) = export.shards.get(shard) {
                offset = next.header.next_multiple_of(32);
            }
        }
        Ok(())
    };
    let packed = export.kind;
    push("output.weight", packed, &[W, V])?;
    push("output_norm.weight", F32, &[W])?;
    push("token_embd.weight", packed, &[W, V])?;
    for layer in 0..LAYERS {
        let mut w = |suffix: &str, kind, dims: &'static [u64]| {
            push(&format!("blk.{layer}.{suffix}"), kind, dims)
        };
        let full = layer % 4 == 3;
        if full {
            w("attn_k.weight", packed, &[W, 512])?;
            w("attn_k_norm.weight", F32, &[256])?;
        } else {
            w("attn_gate.weight", packed, &[W, 4096])?;
        }
        w("attn_norm.weight", F32, &[W])?;
        if full {
            w("attn_output.weight", packed, &[4096, W])?;
            w("attn_q.weight", packed, &[W, 8192])?;
            w("attn_q_norm.weight", F32, &[256])?;
            w("attn_v.weight", packed, &[W, 512])?;
        } else {
            w("attn_qkv.weight", packed, &[W, 8192])?;
        }
        w("ffn_down_exps.weight", packed, &[512, W, 512])?;
        w("ffn_down_shexp.weight", packed, &[512, W])?;
        w("ffn_gate_exps.weight", packed, &[W, 512, 512])?;
        w("ffn_gate_inp.weight", F32, &[W, 512])?;
        w("ffn_gate_inp_shexp.weight", BF16, &[W])?;
        w("ffn_gate_shexp.weight", packed, &[W, 512])?;
        w("ffn_up_exps.weight", packed, &[W, 512, 512])?;
        w("ffn_up_shexp.weight", packed, &[W, 512])?;
        w("post_attention_norm.weight", F32, &[W])?;
        if !full {
            w("ssm_a", F32, &[32])?;
            w("ssm_ba.weight", packed, &[W, 64])?;
            w("ssm_conv1d.weight", F32, &[4, 8192])?;
            w("ssm_dt.bias", F32, &[32])?;
            w("ssm_norm.weight", F32, &[128])?;
            w("ssm_out.weight", packed, &[4096, W])?;
        }
    }
    ensure!(
        shard == export.shards.len(),
        "incomplete Coder-Next manifest"
    );
    Ok(())
}

fn check_layout<'a>(export: Export, lookup: impl Fn(&str) -> Option<Slot<'a>>) -> Result<()> {
    manifest(export, |name, expected| {
        let actual = lookup(name).with_context(|| format!("missing Coder-Next tensor {name}"))?;
        ensure!(
            actual == expected,
            "unexpected Coder-Next {name} layout: got {actual:?}, expected {expected:?}"
        );
        Ok(())
    })
}

impl CoderNextModel {
    /// Derive the complete, ordered Q6_K or Q8_0 split from its exact first
    /// filename. This performs no I/O, allowing storage preflight on every
    /// expected path before GGUF discovery or header parsing.
    pub fn shard_paths(first: &Path) -> Result<Vec<PathBuf>> {
        let name = first.file_name().and_then(|name| name.to_str());
        let export = EXPORTS
            .into_iter()
            .find(|e| name == Some(e.shard_name(0).as_str()))
            .context("expected the exact first Q6_K or Q8_0 Coder-Next shard filename")?;
        Ok((0..export.shards.len())
            .map(|i| first.with_file_name(export.shard_name(i)))
            .collect())
    }

    /// Bind a complete LM Studio Q6_K or Q8_0 indexed split. Checks parsed
    /// descriptors only. No payload is read or authenticated by this call.
    pub fn load(gguf: &Gguf) -> Result<Self> {
        let export = check_split(gguf)?;
        check_profile(export, gguf.metadata())?;
        check_tokenizer(gguf.metadata())?;
        check_layout(export, |name| {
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
                .with_context(|| format!("missing Coder-Next tensor {name}"))
        };
        let mut blocks = Vec::with_capacity(LAYERS);
        for layer in 0..LAYERS {
            let w = |suffix: &str| tensor(&format!("blk.{layer}.{suffix}"));
            let attention = if layer % 4 == 3 {
                NextAttention::Full(FullAttention {
                    query_gate: w("attn_q.weight")?,
                    key: w("attn_k.weight")?,
                    value: w("attn_v.weight")?,
                    query_norm: w("attn_q_norm.weight")?,
                    key_norm: w("attn_k_norm.weight")?,
                    output: w("attn_output.weight")?,
                })
            } else {
                NextAttention::Delta(NextDelta {
                    qkv: w("attn_qkv.weight")?,
                    gate: w("attn_gate.weight")?,
                    ba: w("ssm_ba.weight")?,
                    conv: w("ssm_conv1d.weight")?,
                    a: w("ssm_a")?,
                    dt_bias: w("ssm_dt.bias")?,
                    norm: w("ssm_norm.weight")?,
                    output: w("ssm_out.weight")?,
                })
            };
            blocks.push(NextBlock {
                pre: w("attn_norm.weight")?,
                post: w("post_attention_norm.weight")?,
                attention,
                ffn: Experts {
                    router: w("ffn_gate_inp.weight")?,
                    shared_gate: w("ffn_gate_inp_shexp.weight")?,
                    routed: [
                        w("ffn_gate_exps.weight")?,
                        w("ffn_up_exps.weight")?,
                        w("ffn_down_exps.weight")?,
                    ],
                    shared: [
                        w("ffn_gate_shexp.weight")?,
                        w("ffn_up_shexp.weight")?,
                        w("ffn_down_shexp.weight")?,
                    ],
                },
            });
        }
        Ok(Self {
            embedding: tensor("token_embd.weight")?,
            output_norm: tensor("output_norm.weight")?,
            output: tensor("output.weight")?,
            blocks,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_derives_only_pinned_siblings_from_the_exact_first_name() -> Result<()> {
        let q6 = [
            "stage/Qwen3-Coder-Next-Q6_K-00001-of-00002.gguf",
            "stage/Qwen3-Coder-Next-Q6_K-00002-of-00002.gguf",
        ]
        .map(PathBuf::from);
        let q8 = [
            "Qwen3-Coder-Next-Q8_0-00001-of-00003.gguf",
            "Qwen3-Coder-Next-Q8_0-00002-of-00003.gguf",
            "Qwen3-Coder-Next-Q8_0-00003-of-00003.gguf",
        ]
        .map(PathBuf::from);
        assert_eq!(CoderNextModel::shard_paths(&q6[0])?, q6);
        assert_eq!(CoderNextModel::shard_paths(&q8[0])?, q8);
        for continuation in [&q6[1], &q8[1], &q8[2]] {
            assert!(CoderNextModel::shard_paths(continuation).is_err());
        }
        for name in [
            "Qwen3-Coder-Next-Q6_K-00001-of-00003.gguf",
            "Qwen3-Coder-Next-Q8_0-00001-of-00002.gguf",
            "Qwen3-Coder-Next-Q8_0-00001-of-99999.gguf",
            "Qwen3-Coder-Next-Q8_0-1-of-3.gguf",
            "Qwen3-Coder-Next-Q8_0-00001-of-00003.gguf.part",
            "Qwen3-Coder-Next-Q4_K_M-00001-of-00002.gguf",
            "other-Q6_K-00001-of-00002.gguf",
            "Qwen3-Coder-Next-Q6_K.gguf",
            "",
        ] {
            assert!(
                CoderNextModel::shard_paths(Path::new(name)).is_err(),
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn profiles_are_closed_and_export_specific() -> Result<()> {
        for (export, other) in [(Q6_K, Q8_0), (Q8_0, Q6_K)] {
            let mut fields: BTreeMap<_, _> = profile(export)
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value))
                .collect();
            for key in [
                "tokenizer.ggml.tokens",
                "tokenizer.ggml.token_type",
                "tokenizer.ggml.merges",
                "tokenizer.chat_template",
            ] {
                fields.insert(key.into(), Value::Arr(vec![]));
            }
            check_profile(export, &fields)?;
            assert!(check_profile(other, &fields).is_err());
            assert!(check_tokenizer(&fields).is_err());
            for (key, value) in [
                ("general.architecture", Value::Str("qwen35moe".into())),
                ("general.sampling.top_k", Value::U(40)),
                ("split.tensors.count", Value::U(843)),
                ("qwen3next.expert_used_count", Value::U(8)),
                ("qwen3next.rope.freq_base", Value::F(10_000_000.0)),
                ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
                ("qwen3next.full_attention_interval", Value::U(4)),
            ] {
                let mut altered = fields.clone();
                altered.insert(key.into(), value);
                assert!(check_profile(export, &altered).is_err(), "accepted {key}");
            }
        }
        Ok(())
    }

    #[test]
    fn compact_json_keeps_utf8_escapes_and_signed_token_types() -> Result<()> {
        let entries = [Value::Str("Ġ \n".into()), Value::Str("\"".into())];
        assert_eq!(
            array_digest(&entries, false)?,
            format!("{:x}", Sha256::digest(r#"["Ġ \n","\""]"#.as_bytes()))
        );
        assert_eq!(
            array_digest(&[Value::I(3), Value::I(4)], true)?,
            format!("{:x}", Sha256::digest(b"[3,4]"))
        );
        assert!(array_digest(&[Value::U(3)], true).is_err());
        assert!(array_digest(&[Value::I(-1)], true).is_err());
        assert!(array_digest(&entries, true).is_err());
        assert!(array_digest(&[Value::I(1)], false).is_err());
        Ok(())
    }

    #[test]
    fn both_physical_orders_cross_blocks_at_the_recorded_boundaries() -> Result<()> {
        for (export, payload) in [(Q6_K, 65_522_478_080u64), (Q8_0, 84_806_069_248)] {
            let mut slots = BTreeMap::new();
            let mut counts = BTreeMap::new();
            manifest(export, |name, slot| {
                assert!(slots.insert(name.to_owned(), slot).is_none());
                *counts.entry(slot.kind).or_insert(0) += 1;
                Ok(())
            })?;
            assert_eq!(slots.len(), TENSORS);
            assert_eq!(
                counts,
                BTreeMap::from([(F32, 313), (BF16, 48), (export.kind, 482)])
            );
            assert_eq!(slots.values().map(|s| s.bytes).sum::<u64>(), payload);
            let boundaries: &[(&str, usize, u64)] = match export.kind {
                14 => &[
                    ("output.weight", 0, 5_967_744),
                    ("blk.29.attn_qkv.weight", 0, 39_802_782_080),
                    ("blk.29.ffn_down_exps.weight", 1, 20_960),
                    ("blk.47.post_attention_norm.weight", 1, 25_711_913_952),
                ],
                8 => &[
                    ("output.weight", 0, 5_960_160),
                    ("blk.22.ffn_down_shexp.weight", 0, 39_834_225_888),
                    ("blk.22.ffn_gate_exps.weight", 1, 25_440),
                    ("blk.45.attn_qkv.weight", 1, 39_728_322_144),
                    ("blk.45.ffn_down_exps.weight", 2, 3_232),
                    ("blk.47.post_attention_norm.weight", 2, 5_230_561_952),
                ],
                _ => unreachable!(),
            };
            for &(name, shard, offset) in boundaries {
                let slot = slots[name];
                assert_eq!((slot.shard, slot.offset), (shard, offset), "{name}");
            }
            for i in 0..LAYERS {
                let has = |suffix| slots.contains_key(&format!("blk.{i}.{suffix}"));
                assert_eq!(has("attn_q.weight"), i % 4 == 3);
                assert_eq!(has("ssm_ba.weight"), i % 4 != 3);
                assert_eq!(
                    slots[&format!("blk.{i}.ffn_gate_inp_shexp.weight")].kind,
                    BF16
                );
            }
            check_layout(export, |name| slots.get(name).copied())?;
            for name in [
                "blk.0.ssm_ba.weight",
                "blk.3.attn_k.weight",
                "blk.22.ffn_gate_inp_shexp.weight",
                "blk.29.ffn_down_exps.weight",
            ] {
                let slot = slots[name];
                for mutation in [
                    None,
                    Some(Slot { kind: F32, ..slot }),
                    Some(Slot {
                        dims: &[W, 32],
                        ..slot
                    }),
                    Some(Slot {
                        bytes: slot.bytes - 1,
                        ..slot
                    }),
                    Some(Slot {
                        offset: slot.offset + 32,
                        ..slot
                    }),
                    Some(Slot {
                        shard: slot.shard + 1,
                        ..slot
                    }),
                ] {
                    let lookup = |key: &str| {
                        if key == name {
                            mutation
                        } else {
                            slots.get(key).copied()
                        }
                    };
                    assert!(
                        check_layout(export, lookup).is_err(),
                        "accepted mutation of {name}"
                    );
                }
            }
        }
        Ok(())
    }
}
