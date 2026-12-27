# Qwen3-VL-8B GPU migration

The [streamed text path](#stream-the-language-matrices) covers all 254 packed
language matrices in development. The [device FFN option](#keep-feed-forward-activations-on-the-device)
retains intermediate gate and up values through the down projection.
The [resident text graph](#resident-text-graph) runs all decoder blocks
and keeps the KV cache on the selected device. The [single-image path](#single-image-hag-path)
adds an F16 visual encoder, multimodal rotary positions and DeepStack.
The [unified queue](#unified-image-queue) passes the four feature matrices
directly to the decoder on the same device. Both resident text and image
graphs support [bounded weight reuse](#packed-weight-cache) and
[optional row batching](#sharing-fences-across-independent-rows).
The isolated head path below can still
exercise just the untied output projection after the final language
RMSNorm. It takes one 4,096-element vector and produces 151,936 scores. It
has no KV state, image coordinates or dependencies on earlier GPU operators.
The existing `Qwen35Probe` library can express its Q6_K matrix in row tiles.
The [projection backend](../crates/beholdd-model/src/qwen3vl_head.rs)
accepts a caller-supplied execution device. CPU remains the default for
Qwen3-VL. The [synthetic GPU checks](hag-backend.md#gpu-synthetic-checks)
passed for packed Q5_K/IQ4_XS, SwiGLU and incremental attention. The latter
two use the synchronous one-shot path, including finite checks. The
[GPU text comparison](#gpu-text-comparison) and
[eight-score profile](#eight-score-decode-profile) also checked full-model
scores and token choices for two short prompts. Neither exercised a listener,
image input, long contexts or sustained generation.

## GPU text comparison

On 2026-12-27, the [pinned checkpoint and projector](development.md#qwen3-vl-8b-text-and-patch-checks)
matched their SHA-256 digests on local NVMe before and after the run.
Only the text path executed. The projector was bound for identity.
The CPU head rehearsal and the streamed and resident native head tests
matched every one of 151,936 scores per projection bit for bit. Resident
replay reduced two passes from 594 submissions to two, still 594 dispatches.
Both mixed CPU-body/HAG-head schedules also passed.

For `Hello!` (IDs `[9707, 0]`), every text schedule produced `[358, 2776]`
in order and finished at the two-token limit without a stop token. Each
full decoder schedule first passed a bitwise CPU rehearsal. The native
packed-matrix baseline matched all 303,872 logits bit for bit. The device
FFN and resident variants each passed the preselected per-score bound
`0.002 + 0.0002 * abs(reference)`; their maximum absolute errors were
0.00004387 and 0.00004292, respectively. No CPU fallback occurred.

| HAG schedule | First score (s) | Next score interval (s) | Generation (s) | Submissions |
| --- | ---: | ---: | ---: | ---: |
| Packed matrices, host activation and attention | 5.312 | 2.971 | 8.283 | 10,641 |
| Device FFN, host attention | 5.572 | 2.904 | 8.476 | 11,289 |
| Resident activations and KV | 6.003 | 3.291 | 9.294 | 20,835 |
| Resident + packed cache | 6.004 | 3.285 | 9.289 | 20,835 |
| Cached + row batching | 5.051 | 3.273 | 8.325 | 18,675 |
| Cached + batching + one-tile read-ahead | 4.643 | 2.949 | 7.592 | 18,675 |
| Same, repeated | 4.649 | 2.939 | 7.588 | 18,675 |

Times include schedule preparation and score checks, not CPU reference
generation or opening the queue. The files had already been read. These
are single short, warm-file comparisons, not steady-state token rates.
The 64/32 MiB cache split saved 98,910,208 bytes of uploads but barely
changed elapsed time. Batching saved 2,160 fences during prefill without
changing the 39,233 dispatches. Read-ahead used 6,660 and 6,663 of 6,666
hints on the two runs, with the same 7,372 physical reads as direct mode.
The combined runs took about 18.3% less time than cached serial execution.
The [eight-score profile](#eight-score-decode-profile) below separates
first-score latency from seven cached intervals on a different prompt.

The device, build inputs and supervisor were as in the
[synthetic checks](hag-backend.md#gpu-synthetic-checks), with inner
timeouts of 195 seconds for head checks and 255 seconds for full decoder
checks. Peak supervised process memory was 539.7 MiB with zero swap;
maximum sampled Tctl was 54.5°C. The largest HAG charge was 511,184,896
bytes for the isolated or mixed resident head. Each queue released its
charge. A fresh crash watcher ran 18:04:25–18:09:59 UTC, stopped cleanly
and captured no dumps. No GPU fault, reset or OOM appeared in the kernel
journal. Release binary SHA-256:

```text
184157392498f463b3cbecadca3c82c5af145915a4e44b0b0d4e71ff3cbdb052  qwen3vl_hag_coverage
44a85025ac3fcee27a446fabda7cc365ec0b452ebd2495b9101c3c52d5020b69  hag_qwen3vl_head_probe
```

## Eight-score decode profile

Use the [same pinned pair, device and external supervision](#deferred-native-output-head-check)
as the shorter checks. The [decode probe](../crates/beholdd-model/examples/hag_qwen3vl_head_probe/resident/decode.rs)
uses a four-token prompt (`Hello, world!`, IDs `[9707, 11, 1879, 0]`),
one batched prefill and seven cached forwards. The final sample is selected
but never fed back. Capacity is eleven positions, the packed prefix budgets
are 64 MiB for the body and 32 MiB for the head, and the queue ceiling is
128 MiB. The image encoder is not run.

Build `hag_qwen3vl_head_probe` as below. Use absolute paths. Run these
commands **separately**, reviewing each result before continuing. Repeat
the CPU command with `--prefetch-next-tile` appended before testing either
reader on hardware. Preselect the numerical limits and arm a fresh crash
watcher before native execution. Repeat the native command with the same
trailing flag only after the direct run succeeds. The examples below use
the limits from the GPU text run. Stop on any failure.

```sh
probe="$CARGO_TARGET_DIR/release/examples/hag_qwen3vl_head_probe"
python3 tools/run_dev_guarded.py -- "$probe" --cpu-decode \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" --batch-rows

python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  timeout --kill-after=5s 255s "$probe" --native-decode "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol 0.002 --rtol 0.0002 --batch-rows
```

The CPU path compares all 1,215,488 scores bitwise. The native path
recomputes the CPU reference before touching the device and requires exact
greedy choices and termination. The fixed schedule checks 144,367 dispatches,
137,887 fences, 70,451 logical submissions and 3,760 finite checks. It
also checks 28,854 source reads (37,640,467,200 bytes including norms),
an empty visible KV suffix, no wasted worker reads and full retirement.

The [timing contract](adr/0004-synchronous-queue-timing.md) separates
preparation, prefill and seven decode intervals. In `transport_timing`,
`submit_wait_us` includes synchronous submission through guard verification;
`read_us` and `write_us` measure explicit queue transfers. `other_us` is
remaining wall time, including score comparisons. Values are truncated to
microseconds separately. `cpu_forward_us` covers only reference forwards.
For decode tokens/s, divide seven by the elapsed seconds between the first
and eighth score. Do not count the first token as a cached evaluation.

### GPU decode results

On 2026-12-27 we compared the original per-byte guard scan with a bulk
comparison using one fixed scratch buffer. Both builds checked the full
front guard, alignment padding and rear guard after each successful fence
and context check. No shaders, fence boundaries or reader defaults changed.
These are warm-file runs of one short text fixture on the
[same GC 11.5.1 device](hag-backend.md#gpu-synthetic-checks).

| Guard check / tile reader | First score (s) | Cached s/token | Submit + wait s/token | Generation (s) |
| --- | ---: | ---: | ---: | ---: |
| Per byte / direct | 8.496 | 3.2396 | 3.0226 | 31.173 |
| Bulk / direct | 7.875 | 2.9953 | 2.7783 | 28.842 |
| Per byte / read-ahead | 7.958 | 2.8641 | 2.7730 | 28.007 |
| Bulk / read-ahead | 7.155 | 2.6437 | 2.5525 | 25.662 |
| Bulk / read-ahead, repeated | 6.958 | 2.6435 | 2.5518 | 25.463 |

First score includes preparation. Both per-token columns average the seven
cached intervals. Bulk verification cut cached latency by 7.5% with direct
reads and 7.7% with read-ahead. The two bulk read-ahead runs reached
0.378 cached tokens/s. This does not measure steady-state throughput.

All four CPU rehearsals matched every score bitwise. All five GPU runs
passed the same bound for all 1,215,488 scores; maximum absolute error was
0.00004292, and no score used more than 1.60% of its allowed error.
All nine runs reached the token limit with IDs
`[358, 1079, 264, 220, 17, 15, 4666, 6284]` and identical source read counts
and bytes. Each native run matched the dispatch and fence counts above,
used no CPU fallback and returned its 106,303,488-byte queue charge.

With bulk verification and read-ahead, about 96.5% of cached time was
inside synchronous submission and completion, **including** kernel work
and guard checks. Each cached token still required 13,334 submissions.
The [per-head Q/K transforms](../crates/beholdd-model/src/qwen3vl_body/resident/attention.rs)
account for 4,320 (36 layers × 40 heads × normalization, weighting and
rotation); [attention](../crates/beholdd-backend/src/hag/native_execution/attention.rs)
accounts for 3,456 (36 × 32 heads × three stages). Together these are
58.3% of the count, not necessarily of the time. Test grouping independent
heads next, keeping dependencies and scratch regions explicit.

The supervised runs peaked at 543.9 MiB and 58.875°C with zero swap.
The watchers ran 18:35:38–18:38:38 and 18:43:02–18:47:29 UTC; both
stopped with zero dumps. There were no kernel GPU fault, reset or OOM
matches. Both checkpoint digests matched again after the runs.
Release probe SHA-256 and [source identity](hag-backend.md#gpu-synthetic-checks):

```text
6220b47ac1e9f36a6a87b98c5ebbd16fc16ffc17f0454b297f0b361bc8988e81  per-byte probe
74b6c72346bbd87af1393eec1bdd79eff36e5c147909163770d973c264393ec3  bulk probe
ae2d2a8e6c29b278cd90656f0a7a70695f50f92b5bf123c4fe1bb747740bca35  bulk source
```

### Four-head normalization

To compare [independent weighted RMSNorm rows](adr/0005-independent-rmsnorm-rows.md),
run the eight-score commands above with `--batch-heads` immediately after
`--batch-rows` and before optional `--prefetch-next-tile`. Keep the reader
identical in both arms. Run CPU checks for both configurations before GPU
execution. Only the decode probe accepts this flag; the plain control has
`batch_heads: false` in its receipt.

The grouped fixture still requires 144,367 dispatches, 3,760 finite checks
and the same packed reads and uploads. It requires 58,571 logical submissions,
114,127 completed fences (35,909 prefill and 11,174 per cached position),
30,240 saved fences and 37,762,752,688 host-write bytes. The reduction in
host writes comes from sharing one epsilon per quartet. Rotation and the
three attention stages keep their existing synchronization.

On 2026-12-27, we ran the two CPU rehearsals and then four GPU tests
in the order below. Each used the same release probe, pinned warm files,
four-position prefill, 64/32 MiB packed cache, projection row batching and
one-tile read-ahead. Only `--batch-heads` changed between GPU modes.

| Q/K normalization | First score (s) | Cached s/token | Fences per cached token | Generation (s) |
| --- | ---: | ---: | ---: | ---: |
| Serial | 7.106 | 2.6391 | 13,334 | 25.580 |
| Four heads | 6.915 | 2.5736 | 11,174 | 24.930 |
| Four heads | 6.937 | 2.5664 | 11,174 | 24.902 |
| Serial | 7.183 | 2.6241 | 13,334 | 25.551 |

Across 14 cached intervals per mode, grouping reduced the mean from 2.632
to 2.570 s/token (2.34%), versus a 16.2% reduction in completed fences.
Mean submit-through-completion time fell from 2.535 to 2.479 s/token.
The count alone is a poor predictor of time saved. Measure the separate
costs of packed projections, per-head work and attention before choosing
the next kernel or scheduling change. These short text runs do not
qualify serving or establish sustained throughput.

All six runs chose the same eight IDs as the earlier profile. Both CPU
rehearsals matched bitwise. Each GPU run passed all 1,215,488 score checks
with maximum absolute error 0.00004292 and no fallback. Every queue
released its 106,303,488-byte charge. The probes peaked at 544 MiB and
58.625°C, with no swap. The crash watcher ran 19:02:08–19:07:16 UTC,
stopped cleanly and captured no dumps. No GPU fault, reset or OOM matched
in the kernel log. SHA-256 identities at probe build time:

```text
b51b76bf23af1b361e11fc3b0db757e9fc2b5b03c4a671c807363d61b349ac06  probe source
e5b1def81eabdde39c9e990cbed62611a6d7b7de1eac4a755551463a396820ce  release probe
```

## Experimental text serving

The Linux-only [native owner](../crates/beholdd-runtime/src/native_qwen3vl.rs)
is for supervised development. The ordinary build and `hag-native` alone
cannot select it. Build `beholdd-cli` or `beholdd-embed` with
`--no-default-features --features hag-qwen3vl` and use the explicit
[example profile](../config.hag-qwen3vl.example.yaml) only after reviewing
the device and process limits. Set `HAG_TRACE_SUBMISSION=0` exactly.
This feature is not a qualification of the Q5_K or IQ4_XS programs.
Do not switch production traffic or an existing listener to it.

The example reserves 128 evaluated positions, a 256 MiB device ceiling
and a **combined** 7 GiB process ceiling. It requires the single 5,148,699,488-byte
[pinned language checkpoint](development.md#qwen3-vl-8b-text-and-patch-checks).
No projector is opened. Planning can read tokenizer metadata; only generation
can prepare a queue. Admission counts the full checkpoint, page-rounded queue,
recordings, scratch, transfer staging and headroom before hashing the retained
file handle. The checkpoint must stay immutable. There is no CPU fallback.

The `hag_qwen3vl` mapping controls these choices:

- `prefill_tokens` selects one, two (default) or four prompt positions per
  body upload. Short tails take the largest fitting width; decode stays
  scalar. With no device prefix, a four-token prompt at width four saves one
  4,280,942,592-byte body upload versus width two, not counting embeddings
  or the output head. This is a traffic forecast, not a latency result.
- `batch_rows: true` groups independent overwrite projections at width two
  or four under a single fence. The default is false. Scaled residuals
  remain serial and the GPU program never shares a fence across weights.
- `batch_heads: true` groups [four Q or K heads](#four-head-normalization)
  per normalization and weighting stage during both prefill and decode.
  This defaults to false and also works with scalar prefill or row batching
  disabled. It does not change the number of positions evaluated.
- `body_cache_bytes` and `head_cache_bytes` reserve complete device tile
  prefixes (at most 64 and 32 MiB respectively). Both default to zero.
- `prefetch_next_tile: true` enables [one-tile read-ahead](#one-tile-read-ahead)
  during both prefill and decode. The default is direct reads. Keep the
  general model-level cache and prefetch settings at zero in either case.

The remaining packed weights stream on every chunk. KV and activations stay on the device. A serialized
owner binds the fixed layer, cache and arena costs once per request. Before
each emitted token, including on warm requests, it checks fenced dispatches and
transfers against the expected cumulative schedule for that prefix. The
forecast uses constant space and no per-position table. The owner checks the empty KV prefix
and live allocations after cancellation. Uncertain cleanup disables HAG
process-wide until restart.

For source and header checks without opening a GPU, run the following from
the repository root. The ignored test uses the actual GGUF metadata, deliberately
undersized budgets and a nonexistent node. The guard's 3 GiB cap is for
these checks, **not** for a full serving run.

```sh
python3 tools/run_dev_guarded.py -- cargo test --locked -p beholdd-memory --lib
python3 tools/run_dev_guarded.py -- cargo test --locked --no-default-features \
  -p beholdd-model --features hag-native --lib read_ahead
python3 tools/run_dev_guarded.py -- cargo test --locked --no-default-features \
  -p beholdd-model --features hag-native --example hag_qwen3vl_head_probe
python3 tools/run_dev_guarded.py -- cargo test --locked --no-default-features \
  -p beholdd-runtime --features hag-qwen3vl,test-fault-injection --lib qwen3vl
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  BEHOLDD_QWEN3_VL_MODEL="${BEHOLDD_QWEN3_VL_MODEL:?}" \
  cargo test --locked --no-default-features -p beholdd-runtime --features hag-qwen3vl \
  --lib real_header_forecasts_both_cache_policies -- --ignored
```

Before qualification, compare the isolated kernels and complete score rows
with CPU on the approved hardware. Then check cold and warm JSON/SSE, stop
tokens, cancellation, retry, unload/reload, shutdown and memory recovery on
an isolated listener under thermal and memory supervision. Record time to
first token and decode rate separately for each cache and batching policy.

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
binding before using those results to assess a device.

## Stream the language matrices

[TextPlan](../crates/beholdd-model/src/qwen3vl_body.rs) sends the selected
Q4_K embedding row, every query, key, value, attention output, gate, up
and down projection, and the untied Q6_K head to a caller-selected
execution device. The dedicated `Qwen3VlProbe` HAG library adds Q5_K and
IQ4_XS matvec programs. These additions are confined to the development
profile. The older `Qwen35Probe` and dense serving profile keep their own
format checks and program slots.

The schedule covers all 254 packed language matrices in the pinned 8B
UD-Q4_K_XL export. In the hybrid schedules the CPU handles normalization, rotary positions,
attention, KV updates, residuals and greedy selection. SwiGLU runs on the
host by default and can run on the selected execution device. There is no
image input to this diagnostic. The experimental HTTP and embedded paths use
the resident schedule only. The text comparison above bypasses both.

1. Call `TextPlan::bind(&model, &language)` with the same open GGUF used
   to construct the model. Binding validates the language geometry,
   tensor inventory, matrix shapes and encoding counts by operator.
2. Use `with_prefill_size(2)` or `with_prefill_size(4)` to reuse uploads
   across consecutive prompt tokens. The default is one. A three-token
   tail uses two positions followed by one. Embeddings and cached decode
   always process a single row at a time.
3. Optionally select `with_device_ffn()`. Check `memory()`, `working_bytes()`
   and, for HAG, `hag_requirements()` for that schedule.
   Budget the source cache, native staging, caller-owned data, allocator
   and driver overhead separately. Set up an explicit, serialized queue.
4. Call `prepare_streamed` with the source, queue, ceilings and cancellation
   callback, then `generate_with_scores`. The score observer sees every
   selected row including a matched stop. The emitter only sees content
   IDs. Calls share the prepared device and use independent CPU KV caches.

The scheduler avoids CPU matrix prefetch for offloaded layers. Each packed
tile is read and uploaded once per chunk. Scalar applications have disjoint
input and output views. Each application waits for its own fence before the
next dispatch. Scratch destinations start with NaNs and are checked for
finite results before use. A cancelled read, recording error, failed wait,
invalid score or callback failure ends the request. No CPU retry is issued.
The normal device quarantine policy still applies.

### Planned transfers

The table gives calculated logical costs for this checkpoint. A body pass
covers all 36 blocks. Only positions that select a token need a head pass.
The report's `streamed_text` field keeps these counts separate from the
earlier Qwen35 operator inventory. Its `prefill_chunks` array compares
one, two and four rows per upload. The `block_probe.traffic` totals include
both head passes and the one-time initialization of the persistent views.

| Work | Packed bytes read and uploaded | Distinct tiles | Fenced applications |
| --- | ---: | ---: | ---: |
| One position, including embedding | 4,280,944,896 | 3,349 | 3,349 |
| Two prompt positions sharing projection tiles | 4,280,947,200 | 3,350 | 6,698 |
| One output head | 510,504,960 | 297 | 297 |
| Two-token prefill and one cached position, with two head passes | 9,582,902,016 | 7,293 | 10,641 |

A 4,096-column matrix uses 512-row tiles. A 12,288-column down projection
uses 170-row tiles to keep the decoded equivalent within 8 MiB. The largest
packed tile is 1,720,320 bytes. Two persistent head views use 624,128 bytes.
With host SwiGLU each concurrent position needs another 65,536 bytes of device
tensor capacity. The selected-row dispatch also binds a four-byte dummy
parameter. The HAG arena plan reserves one auxiliary page.

The two-token prefill saves one 4,280,942,592-byte upload of the body
projections. Fence count is unchanged. Peak footprint and actual throughput
must be measured separately. The next larger transfer reduction would
come from retaining more weights or activations on the device.

### Deferred packed language checks

Use the [development supervisor](development.md#optional-linux-resource-supervisor)
and the device and checkpoint requirements in the [head procedure](#deferred-native-output-head-check).
Run the commands below only on an approved host.
Build the examples first. Use a common target directory for all commands.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --locked --offline --release --no-default-features -p beholdd-model \
  --features hag-native --example hag_qwen3vl_quant_probe \
  --example hag_qwen3vl_head_probe --example qwen3vl_hag_coverage
examples="$CARGO_TARGET_DIR/release/examples"
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_quant_probe" --cpu
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-blocks \
  "$BEHOLDD_QWEN3_VL_MODEL" "$BEHOLDD_QWEN3_VL_PROJECTOR"
```

The [quantization probe](../crates/beholdd-model/examples/hag_qwen3vl_quant_probe.rs)
uses no checkpoints. It checks 16 synthetic cases with 1, 63, 64 and 65
rows at widths 4,096 and 12,288, two inputs per recording and canaries
around each destination. The CPU-only modes never inspect a render node.
The [block comparison](../crates/beholdd-model/examples/hag_qwen3vl_head_probe/blocks.rs)
uses two prompt IDs and requests two selections. It compares the streamed
schedule against ordinary CPU decode, including both complete vocabulary
rows, callback order and termination. The matching F16 projector is bound
for identity. No vision weights are executed.

Review the CPU results, then run each native command separately. Stop
after any failure. Use only the explicit guarded render node.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_quant_probe" --native "${BEHOLDD_HAG_RENDER_NODE:?}"
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-blocks "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "$BEHOLDD_QWEN3_VL_MODEL" "$BEHOLDD_QWEN3_VL_PROJECTOR"
```

The synthetic check expects 1,544 bitwise matches and 32 fenced dispatches.
The block check uses two-row prefill and requires bitwise equality for
303,872 finite logits, matching greedy IDs, 10,641 physical dispatches,
9,650,343,180 host-write bytes and 18,074,624 host-read bytes. The checks
also enforce queue counters, zero live resources after teardown and a
released memory budget. Their queue ceilings are 2 and 4 MiB respectively.
The respective 60- and 240-second cooperative limits cannot interrupt an
in-flight device wait. Keep external hard time, thermal and memory limits.

## Keep feed-forward activations on the device

Select `TextPlan::with_device_ffn()` before querying memory or preparing
the queue. The option is independent of prefill width. The default schedule
still runs SwiGLU on the host. Both modes keep normalization, rotary positions,
attention, KV, residuals and sampling on the host.

The [device FFN](../crates/beholdd-model/src/qwen3vl_body/projection/ffn.rs)
uploads the 4,096-element normalized input once. The gate and up projections
write two separate 12,288-element views. A device check validates each
projection before use. Three consecutive 4,096-element SwiGLU commands
update the gate in place, with a fence after each command. A third check
validates that result before the down projection. The original input view
is now free for reuse. The scheduler fills it with NaNs, projects down into
it and reads back just the 4,096-element result. It publishes the chunk
only after checking every result and polling cancellation.

Each layer needs 114,688 temporary tensor bytes per concurrent token.
The permanent views are the two head tensors plus one 276-byte checker.
Preparation requires an explicit finite-check capability. HAG program 13
scans the view in place and returns only the 256-byte lane status. A missing
write, nonfinite value, failed fence or cancellation terminates the request.
The CPU rehearsal uses the same execution interface and a bounded host
snapshot. Both modes reserve space for the larger checker scratch allowance.
The memory planner accounts separately for packed weights and activations.

### Device FFN transfer estimates

The following totals cover two prompt tokens sharing uploads, one cached
position and both vocabulary projections. They include the initial head and
checker writes. The header-only report lists the alternative under
`streamed_text.device_ffn`. The original `streamed_text.block_probe` stays
the host SwiGLU baseline.

| Logical work | Host SwiGLU | Device SwiGLU |
| --- | ---: | ---: |
| Packed weight bytes | 9,582,902,016 | 9,582,902,016 |
| Host writes in bytes | 9,650,343,180 | 9,634,502,720 |
| Host reads in bytes | 18,074,624 | 7,540,736 |
| Peak tensor bytes | 755,200 | 853,780 |
| Fenced dispatches | 10,641 | 11,289 |

The device path removes 10,533,888 bytes of host reads. It adds 324
status checks and 324 activation dispatches for 108 layer-token pairs.
The packed weights still dominate transfers. The GPU checks matched
these calculated costs for the two-step text fixture.

### Deferred device FFN checks

First follow the [packed projection procedure](#deferred-packed-language-checks)
for build paths, host limits, model prerequisites and baseline comparisons.
Keep the same external supervision and run each step separately. Stop
on any failure. These CPU rehearsals do not open a render node.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_quant_probe" --cpu-activation
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-ffn \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
```

The activation probe needs no checkpoint. It uses two input pairs and
guards both ends of each view. It checks all 24,576 gate outputs and
verifies unchanged up inputs. The full FFN comparison covers all 36
layers and both vocabulary rows. CPU rehearsals require bitwise agreement.

Native SwiGLU uses approximate exponential and reciprocal instructions.
Set separate absolute and relative tolerances for the activation and
end-to-end comparisons **before** inspecting the results. Both values
must be finite and between zero and one inclusive. No default is supplied.
For every value require `abs(actual - reference) <= atol + rtol * abs(reference)`.
The original packed projection and host SwiGLU comparisons remain bitwise.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_quant_probe" --native-activation "${BEHOLDD_HAG_RENDER_NODE:?}" \
  --atol "${ACTIVATION_ATOL:?}" --rtol "${ACTIVATION_RTOL:?}"
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-ffn "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${LOGIT_ATOL:?}" --rtol "${LOGIT_RTOL:?}"
```

The native activation check expects six finite checks and six activation
dispatches. The full comparison also requires identical greedy IDs,
callback order, withheld stop handling and termination across all 303,872
finite scores. Both checks verify queue counters and resource retirement.
An accepted diagnostic does not enable GPU serving or image input.

## Resident text graph

The [resident schedule](../crates/beholdd-model/src/qwen3vl_body/resident.rs)
keeps the hidden state, attention, KV cache, RMSNorm weights, residuals and
SwiGLU on one execution device for all 36 transformer blocks. The host
supplies text rotary coefficients, streams uncached matrix tiles, checks
status and selects greedy tokens from complete vocabulary rows. Only the
status packets and vocabulary scores need host readback on HAG.
This is a development path for text. The default server continues to use CPU.

Bind the same model and open language file with
`TextPlan::bind(&model, &language)?.with_prefill_size(2)?.into_resident(&model, &language, capacity)?`.
The capacity must cover the prompt plus at most `steps - 1` cached positions.
The supported range is 1 through the smaller of 2,048 and the checkpoint
context. Check `memory()`, `working_bytes()` and, on HAG, `hag_requirements()`
before `prepare`. Preparation uploads the 145 F32 normalization tensors
once. The caller owns the device and source for the lifetime of the binding.

`generate_with_scores` processes each prompt chunk through every layer.
It takes the largest permitted width of four, two or one that fits the
remaining prompt. Only the last prompt row needs the output head. Decode
then appends one position at a time. Keys and values go directly into
the current layer's suffix. Attention can see only the populated prefix
and applies a causal mask within the new chunk. A chunk commits after its
last layer. Every request starts at position zero, including after an
interrupted append. The next request overwrites each suffix before use.
KV positions are private to a request. The graph never falls back to a second device.

### Cache and transfer estimates

The header-only report lists separate queue plans under
`streamed_text.resident_text.alternatives`. Each position reserves
294,912 bytes for 36 pairs of 1,024-element F32 key and value rows.
A 2,048-position cache consumes 576 MiB. The two-row probe reserves only
three positions, or 884,736 bytes. The same 870,912-byte scratch tensor
serves the attention and feed-forward phases at different times.
The graph also retains 1,232,896 bytes of normalization weights and a
276-byte finite checker. The largest packed tile is 1,720,320 bytes.

Each standalone HAG attention recording now retains one fixed-size plan.
For this model that replaces a host list of 96 dispatch descriptors per
layer for cached decode or 384 for a four-position prompt chunk. Each
16-head image query similarly avoids a list of 48 descriptors. These
lists were transient, not simultaneous across layers. The conservative
host estimate still budgets for the expanded lists. GPU scratch, transfers
and fence counts are unchanged.

The resident decoder, encoder and shared packed-row executor use the
backend's [synchronous one-shot interface](adr/0003-one-shot-execution.md)
for work that is never replayed.
For example, the 36 layers each normalize and rotate 32 query and eight
key heads. That removes 2,880 transient batch handles per evaluated
position for those operations alone. It does not combine kernels or
remove the scratch and scalar reservations for weighted normalization.
Each chunk keeps its one, two or four rotary view pairs on the stack.

On little-endian HAG the decoder reads all 151,936 F32 scores directly
into its private host row. That avoids a second 607,744-byte staging
allocation per sample; the transfer size, finite checks, tie-breaking
and observer input are unchanged. Failed reads discard the row. The
process forecast retains its transfer allowance. These are reductions
in host allocation work, not measured throughput results.

For a CPU execution device, the logical device arenas also consume host
RAM. The decoder reuses one host row sized to the larger of the vocabulary
and one rotary table. Device fills initialize the destinations directly,
including the wider prefill activations. The host allowance also covers
the larger of finite-check scratch and CPU attention snapshots, including
the cached prefix. At width four and capacity 2,048 those snapshots
can take 16,916,480 bytes. Separately
allow for transfer staging, recording metadata, file caches, allocator and
driver overhead, and data retained by callbacks.

These projections include initialization, the two-token prompt, one cached
position and two vocabulary projections. They exclude driver traffic.

| Logical work | Device FFN | Resident text |
| --- | ---: | ---: |
| Packed weight bytes | 9,582,902,016 | 9,582,902,016 |
| Host writes in bytes | 9,634,502,720 | 9,618,813,832 |
| Host reads in bytes | 7,540,736 | 1,456,128 |
| Peak tensor bytes | 853,780 | 2,988,820 |
| Fenced dispatches | 11,289 | 39,233 |

The resident schedule reads 940 status packets of 256 bytes and 303,872
F32 scores. Host reads drop by about 81%, while the dispatch count more
than triples. The 20,835 logical submissions include separate per-head
normalizations and rotations. Packed uploads still dominate traffic.
See the [measured two-step comparison](#gpu-text-comparison).

### Deferred resident text checks

Follow the [packed language procedure](#deferred-packed-language-checks)
for the build, supervision and file requirements. Run each step separately
and stop on any failure. Review the CPU comparisons before any native run.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_quant_probe" --cpu-attention
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-resident \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
```

The [attention probe](../crates/beholdd-model/examples/hag_qwen3vl_quant_probe/attention.rs)
needs no weights. It appends two rows and then one cached row, leaving a
fourth row guarded. It compares all 12,288 outputs with a full-sequence
CPU reference. The [text probe](../crates/beholdd-model/examples/hag_qwen3vl_head_probe/resident.rs)
uses the pinned pair, binds the projector for identity only and compares both
full vocabulary rows with ordinary CPU decode. It also checks greedy IDs,
callback order, stop handling and resource retirement. CPU comparisons
require bitwise equality.

Choose separate absolute and relative tolerances for each native comparison
in advance. The [device FFN acceptance rule](#deferred-device-ffn-checks)
applies to each value. Token and stop decisions must match exactly.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_quant_probe" --native-attention "${BEHOLDD_HAG_RENDER_NODE:?}" \
  --atol "${ATTENTION_ATOL:?}" --rtol "${ATTENTION_RTOL:?}"
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-resident "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${RESIDENT_ATOL:?}" --rtol "${RESIDENT_RTOL:?}"
```

The attention check expects 10 submissions and 296 dispatches. The text
check uses an 8 MiB queue ceiling and checks cumulative counts after
preparation and each sampled row. This ceiling applies only to the fixed
three-position diagnostic. Neither check enables GPU serving.

### One-tile read-ahead

The serialized text server and resident comparison reuse fixed host buffers.
Direct mode allocates one 1,720,320-byte slot at preparation. Read-ahead
allocates two (3,440,640 bytes total). The foreground slot is already
included in the graph's working set. Both modes read each requested range
anew, including the small F32 norms and the last partial tile of a matrix.
Only the requested bytes are exposed. A slot cannot be refilled while a
returned view or any clone still uses it. An oversized demand or a lack
of free slots fails without allocating a replacement. These limits are
specific to the serialized reader, not the general streaming cache.

The shared [packed-row executor](../crates/beholdd-model/src/qwen35/recorded_weights.rs)
can ask a dedicated [streaming source](../crates/beholdd-memory/src/lib.rs)
for the next uncached tile of the same matrix just before uploading the
current tile. This lets the read overlap upload, recording and execution.
The last pinned tile can start the first suffix read before recording. There
are no hints for eager pinning, a single embedding row or after the last
tile. The worker reads bytes only: the foreground still uploads, submits,
waits and retires one device tile at a time. A late demand takes over a
queued read or joins an in-flight one. It does not issue a duplicate read.
While waiting on the dedicated reader, demand rechecks request control at
250 ms wait timeouts without holding either source lock. The last cancelled
waiter detaches the read; if another consumer is waiting, it keeps the read.
This does not interrupt a synchronous foreground read or a GPU fence.

On the pinned 8B profile, admission adds **3,883,008 host bytes**:
1,720,320 for one speculative tile, 2 MiB for the fixed worker stack and
64 KiB for metadata and guard space. There is no additional GPU allocation
or retained host weight cache. The fixed slots remain allocated while the
graph is loaded. Cancellation discards queued or ready work;
one read already in the kernel can finish under the same reservation. Its
result cannot serve another request. Unload joins the reader. A failed
reader probe, a leftover attached tile or an unexpected foreground byte
count prevents further publication.

For a supervised comparison after the baseline passes, repeat the identical
`--cpu-resident` or `--cpu-cached` command with `--prefetch-next-tile` last
(after `--batch-rows`, if used). Then apply the same comparison to the
corresponding native probe on approved hardware. This probe uses the fixed
two-token prompt; the [eight-score profile](#eight-score-decode-profile)
tests a four-token chunk independently of the server.
The ordinary CPU reference always reads directly. On an uninterrupted run
the probe requires exact physical read counts and bytes in both modes,
including norms and the initial prefix, with no wasted reads. The JSON
`tile_read_ahead` object separates fixed `tile_buffer_bytes` from the
largest active speculative payload (`peak_reserved_bytes`). It also
reports worker overlap, foreground waits and late and useful hints.
Late and useful can overlap. Compare time to the first
score and the interval to the second score as well: hidden I/O time alone
does not establish a throughput improvement.

### Packed weight cache

The [cache planner](../crates/beholdd-model/src/qwen3vl_body/resident/cache.rs)
selects immutable packed tiles for reuse on one prepared graph. A sequential
decoder visits the same matrices in the same order. Keeping a fixed prefix
prevents the end of one traversal from evicting the start of the next.

```rust
let plan = TextPlan::bind(&model, &language)?
    .with_prefill_size(2)?
    .into_resident(&model, &language, capacity)?
    .with_weight_cache(64 << 20, 32 << 20)?;
let cache = plan.weight_cache();
let memory = plan.memory();
```

The first ceiling applies to decoder projections, in layer order and then
query, key, value, output, gate, up and down order. The second applies to
the untied vocabulary head. Each stops at the first tile that exceeds its
remaining budget. A short final tile is eligible. Each reservation rounds
up to a multiple of four bytes. Passing zero for either budget disables
that prefix. Both budgets default to zero. Token embeddings still fetch
one selected row per text position.

Use the selected plan for all subsequent memory and queue checks. The
packed arena holds the two prefixes plus the largest remaining streamed
tile, including embeddings. The source still needs room for the largest
single read during preparation. Host working memory includes the pinned
handle arrays. Allow separately for native allocation and recording
metadata, staging, caches and driver overhead. HAG checks the complete
packed arena against its 1 GiB limit. A cache budget alone does not
guarantee admission.

Preparation uploads normalization weights and both packed prefixes once.
Each application records the current activation views. By default each
dispatch waits for its own fence. Failed preparation drops every partial allocation. Cancelling
generation clears the visible KV prefix and leaves immutable weights
available for a new request on a healthy device. Dropping the prepared
graph releases the weights. In the unified image path prepare the decoder
after encoding, when the image scratch and weight arena are free. The
four image feature matrices stay live in the tensor arena.

The coverage report lists `resident_weight_cache.alternatives` for both
the two-token text fixture and the unified 64×64 image fixture. The
alternatives use 64/32, 512/0, 0/512 and 512/512 MiB body/head ceilings.
These are independent forecasts for one fresh graph each. Exact prefix
sizes come from the supplied headers. With `B` body payload bytes and
`H` head payload bytes, cold preparation adds `B + H` bytes. Each body
pass then saves `B` and each sampled row saves `H` in both source reads
and packed uploads.

| Cold pass through two scores | Body passes | Net packed bytes saved |
| --- | ---: | ---: |
| Text with one two-token prompt chunk and one append | 2 | B + H |
| Unified image with two four-token chunks and one append | 3 | 2B + H |

Subsequent requests on the same binding avoid the preparation cost.
The number of dispatches, finite checks and score reads stays the same.
The text comparison above covers one split. The best allocation across
longer requests and the image path remain open.

### Deferred weight cache checks

Start with the [resident text checks](#deferred-resident-text-checks) and
use the [unified checks](#deferred-unified-checks) before the image variant.
The cached diagnostics reserve up to 64 MiB for the body and 32 MiB for
the head. The latter holds 19 full Q6_K tiles, or 32,686,080 bytes. The
body selection depends on the block's packed formats. The independent
header walk checks the expected prefix, including part of the first
block's up projection. Each cached diagnostic has a 128 MiB queue ceiling.

Run each command separately. Review the CPU result for bitwise agreement
on all 303,872 scores and stop if any check fails.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-cached \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-unified-cached \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
```

Choose tolerances for the text and image comparisons before opening the
device. Native checks require the same greedy IDs and stop behavior as
the CPU reference. Inspect the preparation and score counters, then
verify that the weight allocations retire with the decoder and the
queue releases its full charge.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-cached "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${CACHE_ATOL:?}" --rtol "${CACHE_RTOL:?}"
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-unified-cached "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${IMAGE_CACHE_ATOL:?}" --rtol "${IMAGE_CACHE_RTOL:?}"
```

### Sharing fences across independent rows

Append `--batch-rows` once, at the end of a resident, cached, vision,
unified or unified-cached probe command. The default schedule stays
serial. In Rust, call `with_row_batching()` on the `ResidentPlan` and
`DeviceVisionPlan` before querying requirements. Use the new recording
estimate when budgeting host metadata. The packed cache and device
arena sizes are unchanged.

For one packed tile, two or four overwrite projections share one HAG
command buffer, submission and completion fence. Every row still has
its own dispatch. Inputs may overlap. Each destination must be disjoint
from every input and every other destination. The queue checks the full
group before submission. Cancellation takes effect between groups. A
failed native submission poisons the queue and receives no completion
credit. The CPU comparison executes the same overwrites in order.

Text and vision tiles use the same direct one-shot interface. The native
batch stores one checked weight region, the row pairs and one reference
per distinct allocation. Callers that need replay can still record these
descriptors and read current tensor values. The decoder borrows an existing
view for one position and builds the two- or four-position slices on the stack.
These host-side changes neither alter the fence counts below nor establish
a measured speedup.

With `--batch-rows` alone, only Q, K, V, gate and up projections
participate in the decoder. [Head batching](#four-head-normalization)
is a separate option.
In the vision encoder this covers the first temporal filter and F16
overwrite projections in all 27 blocks and four mergers. Groups of four
are followed by a pair or a single row as needed. Residual updates, the
second temporal filter, attention, finite checks, feature copies and
single-token decode keep their existing synchronization.

The `row_batching` section of `qwen3vl_hag_coverage` compares the same
headers with streaming and with 64/32 MiB cache budgets. The table
gives forecasts for the 8B fixture. Both decoder cases include a cached
position and two score rows. These counts do not predict latency.

| Work | Physical dispatches and serial fences | Batched fences | Fences saved | Batched logical submissions |
| --- | ---: | ---: | ---: | ---: |
| Two-token text prompt | 39,233 | 37,073 | 2,160 | 18,675 |
| 64×64 encoder alone | 50,463 | 42,447 | 8,016 | 8,703 |
| Eight-position image prompt, split decoder alone | 115,112 | 102,152 | 12,960 | 46,854 |
| Same image and prompt on one queue | 165,579 | 144,603 | 20,976 | 55,561 |

Each decoder row saved per chunk removes one wait on each of 2,160
eligible tiles. The encoder saves 12 waits on each of 651 patch tiles
and three waits on each of 68 merger tiles. The four device copies in
the unified schedule still require four fences.

#### Deferred row batching checks

Use the [weight cache procedure](#deferred-weight-cache-checks) to
compare the serial baseline with these runs on the same inputs. Start
with CPU, then compare the two native schedules with fixed tolerances.
The native report must show the same `fenced_dispatches`, transfer
counts, and greedy IDs in both runs. Check `completed_fences` and
`shared_fence_savings` separately. Use split vision mode to also
compare all intermediate feature rows.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-unified-cached \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" --batch-rows
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-unified-cached "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${IMAGE_CACHE_ATOL:?}" --rtol "${IMAGE_CACHE_RTOL:?}" --batch-rows
```

## Single-image HAG path

The development path accepts one tightly packed RGB8 still. Both dimensions
must be multiples of 32 from 32 through 768. It uses the pinned Qwen3-VL-8B
language file and F16 projector pair. Image decoding, resizing, chat formatting
and serving remain separate. The default server still uses CPU.

The following split procedure exposes the intermediate features for
comparison. Use the [unified procedure](#unified-image-queue) to keep them
on the device.

1. Bind the pair with `Qwen3VlProjector::bind`. Call
   `device_plan(width, height)` and check the returned memory limits before
   reading projector weights. The [recorded encoder](../crates/beholdd-model/src/qwen3vl_vision/recorded.rs)
   needs an execution device with the F16 vision operators. On HAG use
   `Qwen3VlVisionProbe` and its own `hag_requirements()`.
2. Call `encode` with the matching projector source, pixels, approved
   limits and a cancellation callback. The host provides planar normalized
   pixels, position-table indices, interpolation weights and axial rotary
   coefficients. The device applies both temporal filters to each patch,
   adds the bias once and accumulates the learned position offset.
3. All 27 image blocks keep activations on the device. Matrix tiles contain
   up to 512 output rows. Each upload serves every spatial row. Q, K and V
   use disjoint ranges of one packed projection. Each 72-wide query head
   attends to every patch, including later ones. Encoder MLPs use tanh GELU.
   The mergers after blocks 8, 16 and 24 normalize 2×2 patch groups together.
   The final merger normalizes patches individually. All four use Gaussian GELU.
4. The encoder returns the final embedding and three DeepStack matrices
   through host memory. It releases all device allocations before the
   diagnostic closes the vision queue. The decoder then opens a separate
   `Qwen3VlProbe` queue. The two charges never overlap in this diagnostic.
5. Call `generate_image_with_scores` on the resident decoder. The prompt
   must contain exactly one delimited image span with one placeholder for
   every merged cell. Each placeholder receives its own embedding. The
   decoder adds the three corresponding residual rows after language blocks
   0, 1 and 2. The rotary positions use the image's temporal, height and
   width coordinates. Subsequent text advances by the longer grid axis,
   while KV counts every token. Cached decode retains this offset.

The header-only report lists independent encoder plans in
`device_vision.alternatives` and the language-side comparison in
`streamed_text.resident_image`. The encoder counts all 118 F16 matrices.
The largest packed tile is 4,718,592 bytes. It also needs host space for
one source tile, work buffers, the four feature matrices and the original
pixels. The encoder reserves 9,216 F32 values (36,864 bytes) for vector
decoding. Filling destinations no longer needs a 65,536-value staging
row. The cancellation interval and finite-check limit remain 65,536
values. Account for transfer staging, queue metadata, file caching and
allocator or driver overhead separately. For recorded CPU execution, the
logical device arenas use host RAM too.

### Estimated single-image traffic

These counts describe the existing [64×64 RGB fixture](development.md#qwen3-vl-image-conditioned-decoding).
It produces 16 patches and four merged cells. The input sequence places
two image cells in each four-token prompt chunk. One cached step follows.
The vision encoder reads back 65,536 feature values and 369 status packets.
The language decoder returns two complete rows of 151,936 scores and
1,421 status packets. These are predicted transfers and dispatch counts.
No timing or hardware accuracy claim follows from them.

| Work including initialization | Vision encoder | Resident decoder |
| --- | ---: | ---: |
| Packed upload bytes | 1,146,544,128 | 13,863,849,216 |
| Host writes in bytes | 1,173,784,684 | 13,962,517,024 |
| Host reads in bytes | 356,608 | 1,579,264 |
| Peak tensor bytes | 538,388 | 5,021,460 |
| Logical submissions | 16,719 | 59,814 |
| Physical dispatches | 50,463 | 115,112 |

Large frames can require millions of synchronized dispatches. The maximum
grid is a geometry limit. Practical latency, wide-grid numerical agreement
and memory behavior still need measurement.

### Deferred single-image checks

Use the [packed language build and supervisor](#deferred-packed-language-checks),
the [paired checkpoint prerequisites](#deferred-native-output-head-check)
and the [resident text checks](#deferred-resident-text-checks) first.
The [image diagnostic](../crates/beholdd-model/examples/hag_qwen3vl_head_probe/vision.rs)
generates its RGB pattern internally. It verifies the pinned CPU winners
50,994 and 2,428 before opening any native queue. The CPU-only mode
requires bitwise agreement for all four feature matrices and both score rows.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-vision \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
```

Review the CPU results before the supervised native comparison. Set the
absolute and relative tolerances in advance. This invocation applies the
same limits to each feature and score using the [elementwise acceptance
rule](#deferred-device-ffn-checks). HAG attention uses F64 reductions
where the immediate CPU image encoder accumulates in F32. Native GELU
and normalization also have distinct rounding behavior. Greedy IDs,
callback order, stop handling, queue counters and retirement must agree
exactly. Both queues have separate 16 MiB ceilings for this fixture.
A 240-second cooperative deadline covers the comparison. Keep the external
supervisor in place and stop on any failure.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-vision "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${VISION_ATOL:?}" --rtol "${VISION_RTOL:?}"
```

### Unified image queue

The `Qwen3VlMultimodalProbe` profile combines the language and vision
programs and a bitwise F32 row copy. The original two profiles keep their
own kernel tables. The unified profile is an explicit development option.

1. Bind both plans to the same language checkpoint. Choose a prompt chunk
   width and KV capacity before calling
   `decoder.hag_unified_requirements(&vision)`. Reserve the returned
   capacities, page-rounded profile charge and host recording estimate.
   The KV capacity must fit all placeholders, both delimiters, any other
   prompt tokens and subsequent cache appends.
2. On the fresh device call `vision.encode_resident` with
   `vision.resident_memory()` as the admission requirement. It allocates
   one contiguous region for the four outputs before allocating scratch.
   Each merger writes to its final view. The encoder checks the results
   for finiteness and releases scratch and checker storage before returning.
3. Prepare the decoder on the same device. Call
   `generate_resident_image_with_scores` with a reference to the returned
   features. Binding checks the checkpoint, raster size, image span and
   device ownership before consuming any row. Each placeholder uses a
   device copy. The first three blocks add their DeepStack rows directly.
   Host and device inputs use the same multimodal rotary positions.
4. Retain the features through the final score and drop them when finished.
   The [planner](../crates/beholdd-model/src/qwen3vl_body/resident/unified.rs)
   forecasts a single fresh pass. Its `hag_unified_expected` snapshots use
   `None` after encoding, `Some(0)` after decoder preparation and
   `Some(n)` after the nth score. A cancelled request may have completed
   a prefix of the work. Discard its counters when comparing fresh passes.

For the same 64×64 fixture, the header report's `unified_image` entry
forecasts 4,718,592 weight bytes, 5,283,604 tensor bytes and 16,388
auxiliary bytes. Including page rounding, the shader library, command page
and guards, the queue charge is 10,067,968 bytes. The tensor capacity
includes the 262,144-byte feature allocation once plus the larger of the
two scratch and persistent storage requirements. Allocate the encoder
outputs first so the space after them can be reused as one contiguous
region. Host execution of this schedule uses host RAM for device storage.

| Cumulative forecast through both score rows | Unified | Change from both split phases |
| --- | ---: | ---: |
| Packed upload bytes | 15,010,393,344 | 0 |
| Host writes in bytes | 15,136,301,724 | +16 |
| Host reads in bytes | 1,673,728 | −262,144 |
| Logical submissions | 76,537 | +4 |
| Physical dispatches | 165,579 | +4 |

The encoder skips all four feature readbacks. The decoder skips the four
matrices' worth of host uploads. Zero-initializing their storage costs
the same number of writes as those uploads, and each of the four device
copies needs a four-byte parameter. Explicit reads consist of 1,790
status packets and two vocabulary rows. The host still supplies matrix
tiles and rotary coefficients and selects tokens. These are predictions.
Latency and numerical agreement require supervised runs.

### Deferred unified checks

Use the [split image checks](#deferred-single-image-checks) first for
independent validation of the four feature matrices. Both unified modes
use the same built-in pattern, prompt and CPU reference. They compare all
303,872 scores and check the generated IDs, stop handling and callback
order. The unified result records `vision.comparison` as `null` because
there is no intermediate feature readback.

```sh
python3 tools/run_dev_guarded.py -- "$examples/hag_qwen3vl_head_probe" --cpu-unified \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}"
```

Review the bitwise CPU result and choose native score tolerances before
opening the render node. The [native diagnostic](../crates/beholdd-model/examples/hag_qwen3vl_head_probe/vision/unified.rs)
checks cumulative traffic after encoding, decoder preparation and each
score. It also checks that dropping the decoder leaves only the features,
then that all allocations and the queue budget retire. The fixture keeps
the 16 MiB queue ceiling and 240-second cooperative deadline. Use the
external supervisor throughout.

```sh
python3 tools/run_dev_guarded.py -- env HAG_TRACE_SUBMISSION=0 \
  "$examples/hag_qwen3vl_head_probe" --native-unified "${BEHOLDD_HAG_RENDER_NODE:?}" \
  "${BEHOLDD_QWEN3_VL_MODEL:?}" "${BEHOLDD_QWEN3_VL_PROJECTOR:?}" \
  --atol "${UNIFIED_ATOL:?}" --rtol "${UNIFIED_RTOL:?}"
```

## Operator inventory

The language checkpoint contains 399 tensors totaling 5,142,740,992 encoded
bytes. The projector contains 352 tensors totaling 1,159,009,216 bytes.
These counts exclude GGUF headers and alignment.

| Component | Tensors | Encoded bytes | Qwen35Probe operator coverage |
| --- | ---: | ---: | --- |
| Text Q4_K | 153 | 2,808,446,976 | Tiled matrix products and selected embedding row |
| Text Q6_K | 56 | 1,418,833,920 | Tiled matrix products, including output |
| Text Q5_K | 25 | 591,134,720 | No packed operator in the profile |
| Text IQ4_XS | 20 | 323,092,480 | No packed operator in the profile |
| Text F32 | 145 | 1,232,896 | Norm parameters, counted separately |
| Vision F16 | 118 | 1,146,544,128 | Missing F16 projections and patch filters |
| Vision F32 | 234 | 12,465,088 | Position table, normalization and bias parameters |

The older Qwen35Probe profile can cover 209 of the 254 language matrices, totaling
4,227,280,896 encoded bytes. One position
using a vocabulary projection would read 3,877,222,656 bytes for the eligible
operators under the proposed streamed schedule, including only one embedding
row. It would issue 2,941 physical dispatches for those matrix products
and lookup alone. The JSON groups every tensor by operator and type.
Covering a large fraction of bytes does not imply the same fraction of
execution time.

The resident dense model planner requires `qwen3` with a tied Q8_0 vocabulary.
It rejects this graph. DenseQwen3's BF16 shader cannot decode F16. The separate
vision profile supplies the F16 operators for the image diagnostic. The
original eligibility table above applies only to Qwen35Probe.

## Isolated head costs

Each Q6_K row is 3,360 bytes. The 297 tiles comprise 296 full 512-row tiles
and 384 final rows. One packed read peaks at 1,720,320 bytes in either
schedule. The input needs 16,384 bytes and the destination needs 607,744
bytes. A CPU consumer reading all logits transfers that entire destination
each step. The checked projection also writes 607,744 bytes of sentinel
values before each step to catch unwritten rows. Native fills reuse a
64 KiB NaN block, avoiding a second score-sized host allocation for that
write without reducing the bytes sent to the queue. Reusing a resident head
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
rehearsal have no route to this entry point. Freeze the build revision,
binary and both GGUF digests externally.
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

Only the explicit Qwen3VlProbe development profile accepts Q5_K matvecs.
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
out of production serving until that comparison, resource accounting and lifecycle
qualification pass.

## IQ4_XS shader candidate

The [IQ4_XS matvec](../crates/beholdd-backend/src/hag/kernels/iq4_xs_matvec_gfx1151.s)
targets the other 20 language matrices through Qwen3VlProbe. Each 136-byte block contains one half-precision factor, eight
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

Both shaders are registered for explicit development dispatch. Keep them
out of production serving until the supervised comparisons and lifecycle checks pass.
