# ADR-0002 — `mimo2` is a level-2 architecture of its own

**Status:** accepted 2026-09-23. Implementation in progress; no gate claimed.

## The question

MiMo-V2.6-Flash-RL is the first checkpoint we intend to serve first-rate that is not a
Qwen. It is 308.8B parameters, 14.2B of them active per token, and its experts are
**natively MXFP4** — the published weights are 4-bit with block scales, not a quantization
of an 8-bit release, so there is no higher-fidelity build to hold out for.

The cheap answer would be to widen `qwen3moe`'s shared core until MiMo fits through it.
This records why that is the wrong answer, and what the right one requires.

## What the checkpoint actually is

Read from `MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf`, not from a model card:

| | |
|---|---|
| blocks | 48 |
| embedding / expert FFN | 4096 / 2048 |
| heads | 64 query, **per-layer** KV counts `[4, 8, 8, 8, 8, 4, …]` |
| head widths | key **192**, value **128** |
| experts | 256 routed, 8 used, gating function 2, group routing 1×1 |
| attention | sliding window 128 on most layers, full on the rest, by `sliding_window_pattern` |
| | sink bias on the sliding-window layers |
| RoPE | 64 of 192 dimensions, base 10⁷ on full layers and 10⁴ on sliding-window layers |
| other | fused QKV projection, attention value scale 0.707 |
| context | 1,048,576 |

## Why it cannot extend the Qwen core

`qwen3moe::Config` is not merely missing fields; four of its invariants are false here.

1. **`value_head_dim == head_dim`.** The Qwen core requires it and says why: "the attention
   output is head-shaped". MiMo's values are 128 wide against 192-wide keys, so the output
   projection no longer has the shape the core assumes.
2. **One `n_kv_heads` for the model.** MiMo varies it per layer, because its full-attention
   and sliding-window layers are shaped differently.
3. **One RoPE base over the full head.** MiMo rotates a third of each head and uses a
   different base depending on the layer's attention type.
4. **Softmax top-k routing.** MiMo declares `expert_gating_func = 2` with a routed scaling
   factor and group routing.

The Qwen core already names `attention.sliding_window` and `expert_gating_func` in
`supports_arch_metadata` as **explicit refusals until implemented**. That list is the
architecture telling us, correctly, that this checkpoint is not one of its own. Widening it
would replace a refusal that is true with a binding that is approximately right, which is
the failure this codebase exists to avoid.

## Decision

`mimo2` becomes a level-2 architecture in its own module, sharing published operators with
the Qwen core where the mathematics is genuinely the same (RMSNorm, SwiGLU inside an expert,
the tokenizer) and owning what is not (attention shape, RoPE schedule, routing).

The `mtp-*.gguf` sidecar is bound as MTP heads for speculative decoding. This is the reason
the work belongs here rather than upstream: llama.cpp's `--spec-type draft-mtp` reads MTP
heads out of the main model and its `--spec-draft-model` expects a whole model, so the
sidecar ggml-org publishes cannot be attached at all — it fails on the missing
`blk.0.attn_q.weight` and takes the target down with it. We write the loader, so the heads
bind beside the weights the way the projector does.

## Gates

There is no small `mimo2` checkpoint to develop against. Every V2-family release — Flash,
Flash-Base, 2.5, 2.5-Pro, 2.5-DFlash — is ~300 GiB with the same 48×256 shape, and the one
small sibling (MiMo-V2.5-ASR, 29.89 GiB) is `qwen2`. So:

- **G1 — bind.** Config reads every hyperparameter above out of the real checkpoint header,
  and refuses, by name, anything it cannot honour. Costs a header read, not a load.
- **G2 — one block against an f64 oracle.** On a synthetic `mimo2` fixture small enough to
  transcribe independently (2 blocks, 4 experts, 128 wide), covering both attention types,
  the sink bias, the split RoPE schedule and sigmoid routing.
- **G3 — one real block.** The same comparison against one block read out of the 156 GiB
  checkpoint, so the fixture cannot be quietly wrong about the real tensor layout.
- **G4 — decode.** Coherent greedy decode of the real checkpoint through the streaming path,
  byte-identical between resident and streamed execution.
- **G5 — MTP.** Draft acceptance measured against the same prompt decoded without drafting;
  identical tokens, fewer forward passes.

Vision and audio (`mmproj`) stay out of scope here and keep their own roadmap entry: they
are a second checkpoint with a second set of operators, and `mimo2` must decode text before
being asked to see.
