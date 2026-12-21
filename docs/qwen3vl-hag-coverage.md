# Qwen3-VL-8B GPU migration

The first candidate is the untied output head after the final language
RMSNorm. It takes one 4,096-element vector and produces 151,936 scores. It
has no KV state, image coordinates or dependencies on earlier GPU operators.
The existing `Qwen35Probe` library can express its Q6_K matrix in row tiles.
This is an operator plan. The server still uses CPU for Qwen3-VL.

## Reproduce the report without a GPU

Use the [paired GGUFs](development.md#qwen3-vl-8b-text-and-patch-checks) and
set both checkpoint environment variables to their absolute paths. The
example checks the two manifests. It does not hash checkpoint contents,
open a render node or create a GPU queue.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo test --locked -p beholdd-model --features hag-native --example qwen3vl_hag_coverage
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --locked --release -p beholdd-model --features hag-native --example qwen3vl_hag_coverage
python3 tools/run_dev_guarded.py -- "$CARGO_TARGET_DIR/release/examples/qwen3vl_hag_coverage" \
  "$BEHOLDD_QWEN3_VL_MODEL" "$BEHOLDD_QWEN3_VL_PROJECTOR" --check-head
```

Omit `--check-head` for header-only inspection. The optional check reads the
head and retains a full packed copy during the resident test. It compares the
512-row CPU command schedule against a separate 64-row CPU traversal using
the same arithmetic. One pass streams tiles. Another records all tiles in
one batch and replays it with two different input vectors. All destinations
start as NaNs so an omitted write fails. These tests cover scheduling,
row boundaries and ownership. On the paired 8B checkpoint all 151,936
finite scores matched bit for bit on the streamed pass and on each of the two
resident replays. GPU numerical accuracy and timing need live measurements.

## Operator inventory

The language checkpoint contains 399 tensors totaling 5,142,740,992 encoded
bytes. The projector contains 352 tensors totaling 1,159,009,216 bytes.
These counts exclude GGUF headers and alignment.

| Component | Tensors | Encoded bytes | Current operator coverage |
| --- | ---: | ---: | --- |
| Text Q4_K | 153 | 2,808,446,976 | Tiled matrix products and selected embedding row |
| Text Q6_K | 56 | 1,418,833,920 | Tiled matrix products, including output |
| Text Q5_K | 25 | 591,134,720 | No packed operator in the profile |
| Text IQ4_XS | 20 | 323,092,480 | No packed operator in the profile |
| Text F32 | 145 | 1,232,896 | Norm parameters, counted separately |
| Vision F16 | 118 | 1,146,544,128 | Missing F16 projections and patch filters |
| Vision F32 | 234 | 12,465,088 | Position table, normalization and bias parameters |

The profile can cover 209 of the 254 language matrices, totaling
4,227,280,896 encoded bytes. One position
using a vocabulary projection would read 3,877,222,656 bytes for the eligible
operators under the proposed streamed schedule, including only one embedding
row. It would issue 2,941 physical dispatches for those matrix products
and lookup alone. The JSON groups every tensor by operator and type.
Covering a large fraction of bytes does not imply the same fraction of
execution time.

The resident dense model planner requires `qwen3` with a tied Q8_0 vocabulary.
It rejects this graph. DenseQwen3's BF16 shader cannot decode F16. Completing
the language graph also requires the missing quantizers, slicing the
12,288-wide SwiGLU activation, interleaved multimodal rotary coordinates and
DeepStack additions. A GPU encoder needs F16 patch and linear operations,
position interpolation, affine LayerNorm, GELU and noncausal attention.

## Isolated head costs

Each Q6_K row is 3,360 bytes. The 297 tiles comprise 296 full 512-row tiles
and 384 final rows. One packed read peaks at 1,720,320 bytes in either
schedule. The input needs 16,384 bytes and the destination needs 607,744
bytes. A CPU consumer reading all logits transfers that entire destination
each step. Reusing a resident head avoids uploading 510,504,960 bytes on
each subsequent step. It still executes 297 physical dispatches per step.

HAG's allocation estimator gives the following figures for this build on
x86-64 Linux. Each alternative includes a 4,096-byte auxiliary arena, shaders,
the command page, guard pages and page rounding.

| Head schedule | GPU charge in bytes | Estimated host recording bytes | Logical submissions per token |
| --- | ---: | ---: | ---: |
| Stream one tile at a time | 2,400,256 | 6,758 | 297 |
| Replay one resident batch | 511,184,896 | 524,462 | 1 |

A native submission still waits for each dispatch fence. Host staging, the
checkpoint page cache, driver-private allocations, all other activations and
KV state need separate budgets. A single HAG weight arena is bounded at 1 GiB.
Even the text checkpoint alone exceeds that limit.

The next hardware test should compare both projected score vectors and
greedy IDs against the CPU reference, check repeated input changes and
fences, and record upload, score readback and per-token latency before
choosing a production route. A passing small-model lifecycle gate cannot
qualify this head.
