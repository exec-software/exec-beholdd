# Qwen3-Coder-Next CPU decoder

The [experimental registry](../../config.experimental-text.example.yaml)
can opt into `qwen3-coder-next` for greedy text. This entry has its own
`qwen3next` decoder. It never selects the older Qwen3 Coder graph, calls
another server or evaluates template code. Neither export has been
qualified against real-weight score rows.

## Input files

The [binder](../../crates/beholdd-model/src/qwen35moe/coder_next/bind.rs)
recognizes two LM Studio GGUF v3 exports. Keep all files of the same export
together on local solid-state storage. Configure the exact first filename.

| First file | Shards | Tensor counts by shard |
| --- | ---: | --- |
| `Qwen3-Coder-Next-Q6_K-00001-of-00002.gguf` | 2 | 514, 329 |
| `Qwen3-Coder-Next-Q8_0-00001-of-00003.gguf` | 3 | 394, 400, 49 |

The runtime checks every expected path before reading headers. The binder
checks all 843 tensor names, types, dimensions, placements and extents, the
42 first-header fields, split headers and the tokenizer and template digests.
This detects incompatible layouts. Separately verify the complete file
hashes before comparing numerical results.

## Execution

The [model configuration](https://huggingface.co/Qwen/Qwen3-Coder-Next/blob/main/config.json)
and the [GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py#L369-L447)
describe the 48-block schedule and the packed projection order. The
[decoder](../../crates/beholdd-model/src/qwen35moe/coder_next.rs) processes one
position at a time at width 2,048.

* Every fourth block runs gated full attention with 16 query heads, two KV
  heads and 256 coordinates per head. It rotates 64 coordinates with base
  5,000,000. The 12 KV caches cost 49,152 bytes per evaluated position.
* The other 36 blocks run gated DeltaNet with a four-tap convolution. Each
  128-wide query and key head serves two adjacent value heads. Each of the
  16 groups stores two beta projections followed by two alpha projections
  in the [fused projection](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3next.cpp#L375-L474).
  The separate Qwen3.6 profile retains tiled head order.
* Each layer selects ten of 512 experts, normalizes their selected softmax
  weights and sums the weighted outputs in ascending expert ID order, following
  the [reference reduction](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L813-L826).
  Only the selected Q6_K or Q8_0 planes are read. A separate BF16 gate
  scales the shared SwiGLU branch.

The checkpoint declares 262,144 positions. The request budget covers
per-call recurrent state, KV, scratch buffers, score rows and separate
headroom. Repeated requests start with fresh state.

## Text contract and later checks

The Qwen2 BPE vocabulary has 151,936 entries. The renderer uses the
6,053-byte template fingerprint shared by these two exports. A single
question `Q` produces `<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n`,
where each `\n` represents one LF. An absent system turn adds no text.
An explicitly empty system turn still emits its frame. Chat rejects tools,
reasoning inputs and reserved markers. Output is literal. Stop IDs are
151645, 151643, 151662, 151663 and 151664.

For each quantization, [capture full score rows](../development.md#mini-and-coder-next-score-captures)
and compare against an independent reference using the same packed bytes.
Check the first two positions of a recurrent block and the first full
attention block, the last expert plane, the shared gate and a cached
continuation against a fresh prefix. Verify rejection of mixed shards,
missing continuations and mismatched templates before opening an SSE stream.
