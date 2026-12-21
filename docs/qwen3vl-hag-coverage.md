# Qwen3-VL-8B GPU migration

The first candidate is the untied output head after the final language
RMSNorm. It takes one 4,096-element vector and produces 151,936 scores. It
has no KV state, image coordinates or dependencies on earlier GPU operators.
The existing `Qwen35Probe` library can express its Q6_K matrix in row tiles.
The [projection backend](../crates/beholdd-model/src/qwen3vl_head.rs)
accepts a caller-supplied execution device. The server still uses CPU for
Qwen3-VL. The new binding and its hardware behavior await qualification.

## Use the projection backend

Bind `HeadPlan::bind(&model, &language)` with the same open GGUF used by
`QwenModel::load`. The plan checks the 8B language profile, checkpoint
identity, untied output tensor, Q6_K type, dimensions and packed extent.
Planning reads no payloads. Pick a schedule before reserving device memory.

- `HeadSchedule::Streamed` uses `prepare_streamed`. Each call reads,
  uploads and fences one tile at a time. Completed tiles retire before
  the next source read.
- `HeadSchedule::Resident` uses `prepare_resident`. Preparation reads
  each tile once. The immutable recording keeps the weights alive after
  the source is dropped. Each projection submits the complete recording
  and waits for completion. A cancellation arriving during the batch is
  observed after it retires.

`plan.memory(schedule)` returns four logical payload requirements. Check
these against the application budget and pass the independent limits as
`HeadMemory` to preparation. On Linux with `hag-native`, use
`plan.hag_requirements(schedule)` to size an isolated Qwen35Probe queue
and account for its recording metadata. Reserve additional space for the
checkpoint cache, backend transfers, host input and retained score vectors.
Neither planning call opens a render node or selects a device.

`PreparedHead::project` takes one finite vector after the language
model's final RMSNorm and a cancellation callback. Both input and output
are private. Each call overwrites stale destinations with NaNs and
returns a vector only after every score has been written and checked.
A failed or cancelled call publishes no scores. Device transport errors
propagate to the caller. Use `stats()` to distinguish the initial resident
uploads from repeated submissions. The caller owns queue serialization
and sequence state.

## Run the CPU language model with a prepared head

For a development text request, use
`PreparedHead::generate_text_greedy_controlled`. Prepare the head on a
caller-supplied execution device once. The CPU owns the embeddings, all
36 decoder blocks, final RMSNorm, KV cache and greedy token selection.
Only the last normalized hidden row of each cached forward is sent to
the prepared device. The CPU body skips both speculative and direct reads
of `output.weight`. Streaming still requests its tiles from the source
bound to the head. Resident replay retains the original recording.

Use `plan.text_working_bytes(&model, prompt.len(), max_new_tokens)` to
check the direct-read host working set against the application budget.
Pass the allowed bytes to generation. The estimate covers generation
buffers, the KV cache, score rows, CPU matvec scratch, and the larger of
a head tile or the largest simultaneous body weights. Dense gate, up and
down projections are counted together. The prepared queue, recording,
transfer staging, source caches, page cache, tokenizer, allocator and
callback-owned buffers still need independent budgets.

The model, CPU body source and prepared head must come from the same
open language checkpoint. Supply EOS and any other accepted text stops
as token IDs. The call refuses visual markers. Cancellation, failed
projections and callback errors abort the request. The affected projection
cannot fall back to the CPU. Stop tokens are withheld from the callback.
A new call starts with an empty KV cache and reuses the prepared weights.
This API does not select a device or change the server's generation path.

## Reproduce the report without a GPU

Use the [paired GGUFs](development.md#qwen3-vl-8b-text-and-patch-checks) and
set both checkpoint environment variables to their absolute paths. The
example checks the two manifests. It does not hash checkpoint contents,
open a render node or create a GPU queue.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo test --locked -p beholdd-model --features hag-native --lib qwen3vl_head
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
row boundaries and ownership. The earlier example-only CPU rehearsal on
the paired 8B checkpoint matched all 151,936 finite scores bit for bit on
the streamed pass and both resident replays. Repeat it through the new
binding before using those results to assess a device. GPU numerical
accuracy and timing need live measurements.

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
each step. The checked projection also writes 607,744 bytes of sentinel
values before each step to catch unwritten rows. Reusing a resident head
avoids uploading 510,504,960 bytes on each subsequent step. It still
executes 297 physical dispatches per step.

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

## Deferred native output-head check

The Linux-only [development probe](../crates/beholdd-model/examples/hag_qwen3vl_head_probe.rs)
uses the real `Qwen35Probe` queue. The coverage example and its CPU
rehearsal have no route to this entry point. No live qualification is
claimed. Freeze the build revision, binary and both GGUF digests externally.
The probe checks the binding identities, shapes, tensor counts and encoded
extents. It also checks that both files retain the same device, inode, size
and timestamps across the CPU and GPU traversals. Those checks do not
authenticate the files.

Use the [development supervisor](development.md#optional-linux-resource-supervisor)
for the whole process. Set `BEHOLDD_HAG_RENDER_NODE` to the specific
approved `/dev/dri/renderDNNN` path. The probe rejects aliases, missing
arguments and tracing settings other than exactly `0`. HAG checks the
opened descriptor for AMDGPU, PCI device `0x1586`, family 150, GC 11.5.1
and compute ring 0. It never searches for an alternative device. The
180-second cooperative limit cannot interrupt an in-flight native wait.
The supervisor must enforce the hard deadline, temperature and memory caps.

Build separately and run the CPU rehearsal above before the hardware pass.

```sh
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --locked --release -p beholdd-model --features hag-native \
  --example hag_qwen3vl_head_probe
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$CARGO_TARGET_DIR/release/examples/hag_qwen3vl_head_probe" \
  --native "${BEHOLDD_HAG_RENDER_NODE:?set an explicit render node}" streamed \
  "$BEHOLDD_QWEN3_VL_MODEL" "$BEHOLDD_QWEN3_VL_PROJECTOR"
```

Review a successful streamed receipt before issuing a separate run with
`resident` in place of `streamed`. Stop on any refusal, mismatch, timeout or
cleanup failure. The queue budget is 4 MiB for streaming and 512 MiB for
residency. Recording metadata is capped at 1 MiB. The process checks host
and cgroup headroom before computing the two CPU references and again before
opening the queue. Its forecast includes the packed head in file cache,
queue charge, source and transfer buffers, recording, input and score vectors,
and another 512 MiB for overhead.

Each run uses two synthetic inputs whose CPU greedy IDs must differ. A
64-row CPU traversal computes all scores before the first device check.
The GPU projects both inputs in 512-row tiles. Each pass must match all
151,936 finite scores bit for bit and preserve the first maximum. The probe
checks uploads, reads, tensor initialization and sentinel writes, arena
usage and queue health at each stage. Two passes must complete 594 fenced
dispatches with 594 streamed submissions or two resident submissions.
A zero queue budget after drop is required for success.

The JSON receipt includes CPU reference time, queue open and preparation
times, and wall time for each complete projection in microseconds.
Projection time includes writes, dispatches, waits and score readback.
Streaming also includes source reads and uploads. Resident upload time is
part of preparation. Transfer byte counts are reported separately. A pass
covers this single output head only. Serving and full-graph qualification
remain separate.

## Deferred two-step text check

After the isolated projection check, use the same supervised executable
with the explicit `--native-text` flag. Both schedules use the same device
identity, trace policy, thermal supervision, queue limits, checks for
checkpoint changes and cleanup requirements as `--native`.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$CARGO_TARGET_DIR/release/examples/hag_qwen3vl_head_probe" \
  --native-text "${BEHOLDD_HAG_RENDER_NODE:?set an explicit render node}" streamed \
  "$BEHOLDD_QWEN3_VL_MODEL" "$BEHOLDD_QWEN3_VL_PROJECTOR"
```

This mode tokenizes the fixed raw prompt `Hello!` and requires IDs
`[9707, 0]`. Before opening the GPU it runs the ordinary controlled CPU
generator and checks the [previously measured first ID](development.md#local-cpu-results-for-the-paired-checkpoints)
of 358. It then repeats the prompt with the prepared device head, including
one cached decode step. Both runs honor the tokenizer's EOS. The probe
checks greedy IDs, callback order, finish reason and any withheld stop,
plus the same two projections' traffic, dispatch and retirement totals.
The receipt reports cumulative time to delivered tokens and total mixed
generation time. Source and upload counters refer to the output head only.
Use the isolated check for bitwise score comparisons.

The fixed prompt has separate ceilings of 512 MiB for the ordinary CPU
working set and 192 MiB for the CPU body with the prepared head. The
additional queue, file cache and overhead allowances still apply. Run
`resident` separately after a successful streamed check. Neither mode
enables GPU serving or qualifies other model operators.

## Q5_K shader candidate

The 25 Q5_K matrices are the next group after the output head. The
[wave64 matvec source](../crates/beholdd-backend/src/hag/kernels/q5_k_matvec_gfx1151.s)
keeps the existing eight-vector-register layout. Each 176-byte block has
two half factors, twelve packed scale and minimum bytes, 32 high-plane
bytes and 128 low-plane bytes. Each of eight groups reads a different
bit from the same high plane. One lane owns a complete row and adds the
products in increasing column order.

The candidate is kept in test code. The profile continues to reject Q5_K.
The scalar check sweeps all 32 code values at every column in two adjacent
blocks and compares with the CPU packed dot product. The LLVM check assembles
the source, compares all 904 bytes including instruction-fetch padding and
inspects the disassembly for bounds, lane masking and high-bit extraction.
The optional checkpoint test compares the first 65 rows and the last row of
each Q5_K matrix, covering a full wave plus one lane in the CPU layout model.
Set the LLVM directory to one containing all three tools with gfx1151 support.

```sh
python3 tools/run_dev_guarded.py -- cargo test --locked -p beholdd-backend \
  --features hag-native --lib hag::kernels::kquant
python3 tools/run_dev_guarded.py -- env BEHOLDD_LLVM_BIN=/usr/lib/llvm-18/bin \
  cargo test --locked -p beholdd-backend --features hag-native --lib \
  llvm_kquant_sources_match_embedded_words -- --ignored
python3 tools/run_dev_guarded.py -- env BEHOLDD_QWEN3_VL_MODEL="$BEHOLDD_QWEN3_VL_MODEL" \
  cargo test --locked -p beholdd-backend --features hag-native --lib \
  real_qwen3vl_q5_candidate -- --ignored
```

Hardware acceptance still requires guarded native dispatch against the CPU
reference with partial waves, distinct rows and canaries. Keep the candidate
out of serving until that comparison, resource accounting and lifecycle
qualification pass.

## IQ4_XS shader candidate

The [IQ4_XS matvec](../crates/beholdd-backend/src/hag/kernels/iq4_xs_matvec_gfx1151.s)
targets the other 20 language matrices. Like Q5_K it is compiled only
for tests. Each 136-byte block contains one half-precision factor, eight
six-bit scales biased by 32 and 128 bytes of nonlinear codes. The kernel
selects a signed byte from four packed scalar registers using the four-bit
index. It reads the low nibbles before the high nibbles to keep additions
in column order. The table comes from the same
[MIT-licensed values](../crates/beholdd-kernel/src/iquant_tables.rs)
as the CPU decoder.

The LLVM test above also checks this 864-byte program. The scalar test
covers all 64 scale codes and 16 signed table values. To compare 66 rows
from each real IQ4_XS matrix with the production CPU dot product, run

```sh
python3 tools/run_dev_guarded.py -- env BEHOLDD_QWEN3_VL_MODEL="$BEHOLDD_QWEN3_VL_MODEL" \
  cargo test --locked -p beholdd-backend --features hag-native --lib \
  real_qwen3vl_iq4_candidate -- --ignored
```

With both prototypes, every packed language matrix format has shader
source. The current profile can still schedule only the original 209
matrices. Neither prototype is registered for device dispatch.
