# Nemotron 3 Super CPU decoder

Beholdd has an experimental, offline numeric decoder for the LM Studio
Nemotron 3 Super 120B A12B Q4_K_M split. No HTTP or embedded serving entry
enables Super. The [three-shard verifier and qualification gates](native-nemotron-h-moe.md)
cover provenance, binding and later comparisons. This implementation has
no real-model accuracy, memory or throughput results yet.

## Checkpoint contract

The [binder](../../crates/beholdd-model/src/nemotron_super/bind.rs) checks
the GGUF version, unpadded header sizes, split metadata, 52 first-shard
fields and a manifest of 763 tensors. Each tensor must occupy its expected
shard, absolute offset and extent with the declared shape and packing.
The first two shards end inside expert blocks. Treating whole blocks as
shard-local would read incorrect data.

The template fingerprint covers the complete UTF-8 bytes. Vocabulary,
token-type and merge fingerprints each cover one compact UTF-8 JSON array.
The verifier also authenticates the full file contents against the pinned
manifest. Runtime tensor reads use the retained GGUF handles.

Super and Nano both use Pixtral BPE. The Super export has automatic BOS and
EOS insertion disabled and uses padding ID 11. The numeric decoder never
inserts prompt tokens. The trace program uses the GGUF end-of-turn ID 11
and the alternate end ID 2. The [source configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/main/config.json)
lists EOS 2 and 262,144 positions. The GGUF declares a 1,048,576-position
format bound. Neither figure establishes a practical context budget.

## Execution

Each input position visits 88 pre-normalized residual blocks at width 4,096.
The [native graph](../../crates/beholdd-model/src/nemotron_super/mod.rs)
shares the Mamba2 scan and causal attention implementation with Nano.
The [NVIDIA implementation](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/main/modeling_nemotron_h.py)
defines the operations and the order of the gates.

| Blocks | Operation | Persistent state per block |
| ---: | --- | --- |
| 40 | Mamba2 with 128 heads, 64 channels per head and eight groups | 8,192 × 128 F32 state values and three previous samples for each of 10,240 convolved channels |
| 8 | Unrotated causal attention with 32 query heads and two KV heads of width 128 | 512 F32 key and value coordinates per position |
| 40 | Latent experts plus one shared expert | None |

The scan applies the four-tap convolution and SiLU, updates state and
gates each output before group RMS normalization. The [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/nemotron.py)
stores the transformed decay rates directly. Applying a second exponential
to those weights would change the recurrence. The rotary metadata is
validated for checkpoint identity. The attention graph uses raw Q and K.

The [expert path](../../crates/beholdd-model/src/nemotron_super/moe.rs)
ranks 512 sigmoid scores with a selection bias. It normalizes the 22 selected
unbiased scores with a 1e-20 denominator adjustment and scales them by five.
Lower expert IDs break exact ties. Each selected expert operates on the
same 1,024-coordinate latent input. Reduction follows expert ID order.
The graph expands the mixture once and adds the full-width shared branch.
Both branches use squared ReLU. The routed down projections switch between
Q5_0 and Q8_0 according to the pinned layer schedule.

## Memory and later comparison

The caller checks `generate_buffer_bytes` before weight reads. The 40
recurrent states use 172,687,360 bytes. The eight attention caches together
add 16,384 bytes per evaluated position. The estimate also includes the
score row, token IDs and working buffers. A projection reads at most 512
rows, 4 MiB encoded and 8 MiB expanded per tile. Process overhead, source
caches, metadata and retained trace data require separate headroom.

A normal generation projects the last prompt position and each evaluated
continuation. The diagnostic path also projects earlier prompt positions.
Matched stops are observed in the trace and withheld from emitted tokens.
Each call owns a fresh sequence. A cancellation, failed read or callback
error drops both types of state.

For later qualification, compare every post-residual row, ordered expert
list and vocabulary row against a frozen independent implementation on the
same quantized bytes. Compare cached continuations with freshly replayed
prefixes. Include repeated prompts, cancellation, stop IDs and memory
pressure. Freeze numeric tolerances and expected IDs before collecting the
candidate results. Keep the serving entry disabled until the
[staged gates](native-nemotron-h-moe.md#staged-native-gates) pass.
