# Native `nemotron_h_moe` plan and fixture provenance

**Super serving remains unsupported.** The offline N0 verifier, strict N1 binder
and [experimental Super CPU decoder](native-nemotron-super.md) are available for
qualification. Safe staging, real-checkpoint checks and numerical parity evidence
are pending. The serving dispatcher must reject `nemotron_h_moe` until every gate
below passes. The separate experimental
[Nemotron Nano](native-nemotron-nano.md) path uses `nemotron_h` and cannot load Super.

This record freezes checkpoint identities and the order of qualification. The immediate
target is NVIDIA Nemotron 3 Super 120B A12B Q4_K_M, a hybrid SSM/attention model with
latent sparse MoE. The existing Qwen serving path remains the control.

## Frozen checkpoint identities

All byte counts below are decimal bytes. A repository revision and every LFS object hash
are part of the fixture; a mutable branch name or model label is not enough.

### Operational parity fixture: LM Studio Q4_K_M

- Repository: `lmstudio-community/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF`
- Revision: `16410500b9bdc62081c34cc2dff52471e001f970`
- Variant total: `86,051,079,584` bytes
- Pinned model card:
  [README at `16410500`](https://huggingface.co/lmstudio-community/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF/blob/16410500b9bdc62081c34cc2dff52471e001f970/README.md)
- Pinned file/LFS manifest:
  [model API at `16410500`](https://huggingface.co/api/models/lmstudio-community/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF/revision/16410500b9bdc62081c34cc2dff52471e001f970?blobs=true)

| shard | bytes | SHA-256 |
|---|---:|---|
| `NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00001-of-00003.gguf` | 39,205,633,408 | `2cf8e99b9b71babc5932eb594b1fe1f9b9e407a460a5b49b0625f0c25e0ba799` |
| `NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00002-of-00003.gguf` | 39,720,681,760 | `770b505e6fe3b19b422b5b0dd06201b07218d0af99e72e69086208983fe54219` |
| `NVIDIA-Nemotron-3-Super-120B-A12B-Q4_K_M-00003-of-00003.gguf` | 7,124,764,416 | `7420107ccfc77230deaf57971ae84a58a18c4e6e035aa99cf0e25fbbc4c7614a` |

On 2026-09-19, files with exactly those names and sizes were present under
`/mnt/weights/lmstudio-community/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF/`. That mount is
the read-only CIFS share `//releases.example.invalid/weights`, so it is deliberately unsafe
storage under beholdd's normal preflight policy. Size equality is not an integrity check:
the local share copies have not yet been rehashed against the LFS digests above.

The same directory contains `.goutputstream-3C9IR3`, a `1,472,200,704`-byte unrelated
partial/temporary file. It is not a model shard and must never enter discovery, totals, or
parity. The fixture is the exact three-name manifest above.

Before any native parity run, copy those three files to local solid-state storage, verify
all three SHA-256 values, and pass the first shard path to the split-GGUF reader. Do not
set `allow_unsafe_storage: true` merely to make the CIFS copy run.

### Historical Antimatter fixture: Unsloth Q8_0

Antimatter's archived Model Hub record says this variant completed and was registered with
the external llama.cpp/Vulkan service. It also records the native bundled engine's honest
refusal: `nemotron_h_moe` was outside its `qwen3moe` boundary. The record is at
`/home/nathan/.config/antimatter/hub-downloads.json.bak-minimax`, lines 53-119; its former
catalog entry is in `sources.json.bak-minimax`, lines 98-102.

- Repository: `unsloth/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF`
- Revision: `036038fb30334a2d56a146c6f0d4871ab5edccbb`
- Variant total: `128,472,991,680` bytes
- Historical Antimatter model ID: `nvidia-nemotron-3-super-120b-a12b-q8_0`
- Pinned model card:
  [README at `036038fb`](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF/blob/036038fb30334a2d56a146c6f0d4871ab5edccbb/README.md)
- Pinned file/LFS manifest:
  [model API at `036038fb`](https://huggingface.co/api/models/unsloth/NVIDIA-Nemotron-3-Super-120B-A12B-GGUF/revision/036038fb30334a2d56a146c6f0d4871ab5edccbb?blobs=true)

| shard | bytes | SHA-256 |
|---|---:|---|
| `Q8_0/NVIDIA-Nemotron-3-Super-120B-A12B-Q8_0-00001-of-00004.gguf` | 7,872,576 | `7efc3a9c77a65929897e2fed1d1d670d514297508485f80996e77004f5e81332` |
| `Q8_0/NVIDIA-Nemotron-3-Super-120B-A12B-Q8_0-00002-of-00004.gguf` | 49,004,160,864 | `1dd0a70006703d67ab63a07b49c5ef97cf3081b94549daef6eb792ce225a48b9` |
| `Q8_0/NVIDIA-Nemotron-3-Super-120B-A12B-Q8_0-00003-of-00004.gguf` | 49,284,659,200 | `31dea2f2172a5ce5456ee5d55f4d4cc2bf18e5ddc6c3e6d512281fe65163deba` |
| `Q8_0/NVIDIA-Nemotron-3-Super-120B-A12B-Q8_0-00004-of-00004.gguf` | 30,176,299,040 | `4962476f3703a5f9e613b431b866d0344ac361ccae61a0e7e21ed8f8b47b5d3b` |

This is historical provenance, not the operational fixture. The archived record says
`state: "ready"` and `bytesDone == bytesTotal` at the time, but its recorded cache path
is absent now and the current Antimatter download registry is empty. Do not use that old
state as proof that Q8_0 bytes are still available.

### Upstream BF16 oracle variant

The same pinned Unsloth revision publishes BF16 GGUF shards. It publishes no variant named
F16 or FP16, so this record must not relabel BF16 as FP16.

| shard | bytes | SHA-256 |
|---|---:|---|
| `BF16/NVIDIA-Nemotron-3-Super-120B-A12B-BF16-00001-of-00005.gguf` | 49,202,224,160 | `779f10f641a71f6e6b75b24444e4f08835d8f8e0deffa5def34843d8488baa29` |
| `BF16/NVIDIA-Nemotron-3-Super-120B-A12B-BF16-00002-of-00005.gguf` | 47,901,185,376 | `52d26fc6b5dac39e02e362a9f67b10c3de26fbca1316b5e76e5ab0401d3763bb` |
| `BF16/NVIDIA-Nemotron-3-Super-120B-A12B-BF16-00003-of-00005.gguf` | 47,829,865,504 | `1e081132b7c548b8b25b64e57f710674d1c25222b1279456f1801f148ae6e928` |
| `BF16/NVIDIA-Nemotron-3-Super-120B-A12B-BF16-00004-of-00005.gguf` | 47,901,185,376 | `e41fe65c67184e7d82096691de718b2c8c5f3e1c3b383d0e48e22ae6fd32c9d0` |
| `BF16/NVIDIA-Nemotron-3-Super-120B-A12B-BF16-00005-of-00005.gguf` | 48,684,199,008 | `a7d93452654ca274571703d2b7b7b6296bacda394e27e078a3a2d0e0d3786fdd` |

The BF16 total is `241,518,659,424` bytes. It is upstream evidence and a possible
high-precision oracle source, not a local checkpoint and not a prerequisite for the first
Q4_K_M native gate. A smaller independent implementation may provide the numerical oracle
as long as the reference, inputs, intermediates, and tolerances are frozen before comparing
beholdd.

## License evidence

The two conversion repositories expose different license labels. Preserve that distinction
rather than normalizing it away:

- The pinned LM Studio Q4 model card declares `license: other`,
  `license_name: nvidia-open-model-license`, and links the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
- The pinned Unsloth Q8_0/BF16 model card declares `license: other`,
  `license_name: nvidia-nemotron-open-model-license`, and links the
  [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
- Both cards identify `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` as the base model.

These are provenance facts, not a legal conclusion. A release that redistributes weights
must review the license named by the exact chosen artifact revision; a downloader should
show and preserve that source/license identity.

## Observed Q4_K_M GGUF contract

The current beholdd GGUF reader opens the split Q4_K_M fixture as metadata, without
claiming execution support. It observes 3 shards, 763 tensors, 52 metadata keys, and
`general.file_type = 15` with quantization version 2. Encoded tensor payloads total about
86.04 decimal GB:

| GGML type | tensors | payload bytes, approximately |
|---|---:|---:|
| F32 | 409 | 0.35 GB |
| Q4_K | 289 | 35.57 GB |
| Q5_0 | 20 | 19.38 GB |
| Q6_K | 25 | 0.81 GB |
| Q8_0 | 20 | 29.95 GB |

The architecture metadata says:

- `general.architecture = "nemotron_h_moe"`, name `Nemotron 3 Super 120B A12B`;
- 88 numbered blocks, hidden width 4,096, vocabulary 131,072, context 1,048,576;
- 8 full-attention blocks at indices `7, 16, 25, 36, 47, 58, 69, 78`, with 32 query
  heads, 2 KV heads where attention is present, and 128-wide keys/values;
- 40 SSM blocks, with convolution width 4, state size 128, 8 groups, inner size 8,192,
  and time-step rank 128;
- 40 latent-MoE blocks, with 512 routed experts, 22 selected experts, expert width 2,688,
  latent width 1,024, one shared expert of width 5,376, normalized expert weights, and
  routing scale 5.0.

The repository API reports 120,668,707,840 parameter elements. That number is neither an
artifact byte count nor the amount of memory a native execution plan may assume.

## Staged native gates

The stages are intentionally ordered so a metadata parser, one correct operator, or one
coherent completion cannot silently become a support claim.

### N0 — Provenance and safe staging

1. Stage the exact three Q4_K_M shards on local solid-state storage.
2. Match all three byte counts and SHA-256 values above before GGUF binding.
3. Freeze the checkpoint revision, tokenizer/chat-template bytes, reference runtime and
   commit, prompts, token IDs, state/intermediate captures, logits, and tolerances.
4. Prove that a missing, reordered, truncated, foreign, or extra shard is refused. The
   `.goutputstream-*` file is a specific negative fixture.

**Gate N0:** a checked manifest identifies one local checkpoint byte-for-byte, and the
existing storage policy accepts it without an unsafe override. This gate says nothing
about architecture execution.

#### Offline staging check

Use a dedicated directory on local solid-state storage containing only the three pinned
LM Studio shards. Pass the directory as the sole argument to the
[verifier](../../crates/beholdd-runtime/examples/nemotron_super_verify.rs). For example,
after staging the files and scheduling the full 86 GB read, run the following from the
workspace root with the locked dependencies cached locally.

```sh
cargo run --offline --locked --release -p beholdd-runtime \
  --example nemotron_super_verify -- /path/to/dedicated-staging-directory
```

The verifier checks the directory and the three retained Linux file descriptors with
`require_safe_checkpoint_storage`. There is no override. Missing names, additional entries
(including hidden temporary files), symlink shards, duplicate file identities and
incorrect lengths fail before hashing. It hashes each open file in manifest order with
one reusable 1 MiB buffer and compares its SHA-256 to the digest for that exact name.
It rechecks the directory entries, path and handle identities, lengths, and modification
and change timestamps before reporting the revision, per-shard hashes and total size.

Keep the staged directory immutable. The check catches ordinary edits and replacement
during verification. It cannot prevent a later change or qualify a future reopen. The
no-flag command stops after hashing. All three modes run offline.

The small synthetic fixtures exercise filename, identity, extent, replacement and
digest checks without reading any model. They test the file checks independently of the
host's storage class. To run them during qualification, use the following command.

```sh
cargo test --offline --locked -p beholdd-runtime --example nemotron_super_verify
```

#### Optional binding and numeric capture

Every invocation hashes the full split again. To check the GGUF and tokenizer after
hashing, use `--bind DIR`. To collect a candidate trace for later comparison, use
`--trace DIR NEW_CAPTURE STEPS ID [ID ...]`. For example, these two independent runs
each read all 86 GB before binding.

```sh
cargo run --offline --locked --release -p beholdd-runtime \
  --example nemotron_super_verify -- --bind /path/to/stage
cargo run --offline --locked --release -p beholdd-runtime \
  --example nemotron_super_verify -- --trace /path/to/stage /path/to/output/super.bin 2 1 10
```

The sample IDs illustrate the syntax. Freeze the actual prompt IDs and reference
runtime before a comparison. Both options check each reopened handle against the
corresponding hashed file before parsing its header. They bind all 763 tensors and
load the Pixtral tokenizer, checking special tokens and disabled automatic BOS/EOS.
`--bind` ends there. The trace consumes 1–16 literal vocabulary IDs in 0–131071 and
samples 1–4 greedy steps, stopping at ID 11 or 2. It never adds prompt framing.

Trace admission requires the model's generation buffer estimate plus 512 MiB of
headroom to fit both current host/cgroup availability and a 2 GiB process budget
after accounting for current RSS. The runner monitors peak RSS and rechecks the
files during execution. Use an external resource and thermal guard for qualification.
The direct-read source fetches bounded checkpoint ranges. Choose a new file outside
the staging directory on local solid-state storage. After flushing and syncing a
private sibling file, the runner rechecks the source and publishes by hard link,
without overwriting an existing file. A forced exit can leave a hidden `.part` file.

#### Binary trace format v1

Fields appear in the order listed, without alignment padding. Tags and revision
bytes are literal ASCII without terminators. All other fields are little-endian
`u32` except the explicitly marked IEEE 754 `f32` arrays.

| Record | Fields in order |
|---|---|
| Header | `NHSUv001` (8 bytes), pinned revision (40 bytes), input count, step limit, 88 layers, width 4096, vocabulary size 131072, input IDs |
| Block | `BLK1`, position, layer, expert count, expert IDs in router rank order, 4096 post-residual hidden values (`f32`) |
| Logits | `LOG1`, position, 131072 raw scores in token-ID order (`f32`) |
| Footer | `DONE`, evaluated position count, generated content count, stop ID or `0xffffffff` on step limit, generated content IDs |

Each zero-based position contains layers 0 through 87, then one logits record.
The 40 MoE layers each carry 22 distinct IDs in 0–511. Other layers carry none.
Every prompt position contributes a row. The final prompt row makes the first
selection. Subsequent rows evaluate previously selected content IDs with cached
state. The footer excludes a sampled stop from the generated IDs. The expected row
count equals the input count plus the number of selections (including a stop)
minus one. Reject missing, reordered, non-finite or trailing data. Captures contain
prompt IDs and model outputs and should be treated as private.

#### Comparing a Super trace

Create the reference independently from the same verified split, input IDs
and step limit. Freeze the absolute and relative tolerances before collecting
candidate output. Run the [streaming comparator](../../tools/compare_nemotron_super.py)
against the two captures.

```sh
python3 tools/compare_nemotron_super.py reference.bin super.bin --atol "$ATOL" --rtol "$RTOL"
```

The comparator checks the revision, schedule, router order, greedy choices
and termination exactly. Each hidden value and score must differ by at most
`atol + rtol × abs(reference)`. A comparison between two candidate runs checks
repeatability only. Independent expected values are still required.

### N1 — Strict binder and tensor manifest

The separate `nemotron_h_moe` binder validates the complete metadata whitelist,
per-block arrays, tokenizer and template digests, and all 763 tensor names, shapes,
types, offsets and shard placements. A nearby `nemotron_h` checkpoint must fail.

**Gate N1:** the pinned Q4_K_M fixture binds metadata-only; adversarial changes to every
architecture-defining dimension and each of the three block kinds fail before tensor
payload execution. The public serving registry remains `unverified` and capability-free.

### N2 — Independent sublayer oracles

Implement and compare the distinct semantics independently:

1. recurrent SSM state, convolution, time-step transform, normalization, and residual;
2. sparse full-attention positions, unrotated GQA, causal masking, and incremental KV state;
3. latent router projections, expert probability bias, stable top-22 selection,
   normalization/scale, shared expert, routed experts, and caller-order reduction.

Reuse quantization decoders and generic operators where their existing contracts match,
but do not infer Nemotron semantics from Qwen tensor names. Each sublayer gate requires an
independent implementation or frozen reference trace, finite-value checks, exact selected
expert IDs, declared numerical tolerances, and repeatability.

**Gate N2:** every distinct sublayer matches its frozen oracle on synthetic edge cases and
real Q4_K_M weights. No full-model or serving claim follows yet.

### N3 — Mixed-block execution and state ownership

Compose the 40 SSM, 8 attention, and 40 MoE blocks in the exact metadata order. The model
state must distinguish recurrent SSM state from attention KV state, support prefill and
one-token decode, and make reset/sequence ownership explicit. Streaming phases must expose
only checked ranges and may reveal routed experts only after the router barrier.

**Gate N3:** selected block-boundary states from a real prompt match the frozen reference;
fresh and incremental execution agree at predeclared boundaries; reset, cancellation, and
two independent sequences cannot leak SSM or KV state.

### N4 — Full logits and token parity

Bind the exact tokenizer and template captured in N0, then compare full-model prefill and
incremental decode against the pinned reference. Compare complete selected logit rows
before using greedy token identity as the final visible check. Q4_K_M quantized execution
needs tolerances justified against the reference arithmetic; a coherent sentence alone is
not evidence.

**Gate N4:** at least two fresh beholdd processes produce repeatable logits and greedy
tokens for the fixed prompt set, meet the predeclared reference tolerance at every captured
row, and stay inside an explicit memory/thermal envelope.

### N5 — Resident/streaming and serving qualification

Run the same checked Q4_K_M bytes through resident and streaming sources where the host
budgets permit, with complete state/logit comparison. Then exercise the existing embedded,
HTTP, SSE, cancellation, model-switch, and liveness gates. The 1,048,576-token metadata
limit is not a promise that the first implementation allocates or serves that context;
advertised capacity must come from the tested runtime plan.

Only after N0-N5 pass may `nemotron_h_moe` enter the public implemented-architecture set
or advertise `completion`. Vulkan/HIP acceleration can follow through the same execution
seam; it is not allowed to replace the CPU/reference correctness gate.

## Decision line

Until all gates pass, beholdd must return its explicit unsupported-architecture error
for `nemotron_h_moe`. The offline staging check grants no runtime capability.
