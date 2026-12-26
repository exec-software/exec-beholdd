# Nemotron 3 Nano 4B on CPU

The experimental `nemotron-3-nano-4b` text profile targets a single
`NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf` from LM Studio. Its GGUF architecture
is `nemotron_h`. [Nemotron Super](native-nemotron-h-moe.md) uses a separate
`nemotron_h_moe` graph and remains outside this implementation. This work
has no GPU kernels or external inference dependency.

The inspected file was 4,233,677,952 bytes. Inspection covered only GGUF
metadata and tensor descriptors. Neither size nor a successful bind
establishes weight integrity. Numeric parity, serving and performance
qualification remain pending. Use the experimental route only for
development and keep existing deployments unchanged.

## Model contract

The [binder](../../crates/beholdd-model/src/nemotron/bind.rs) checks the
per-block attention and MLP arrays, 263 named tensors, their shapes and
their original storage types. Every projection and both vocabulary
matrices use Q8_0. Normalization and recurrent parameters use F32.
There are 42 pre-normalized residual blocks at width 3,136.

| Block | Count | Operation |
| --- | ---: | --- |
| Mamba2 | 21 | 96 heads of width 80, 128 state coordinates, eight B/C groups and four convolution taps |
| Attention | 4 | Blocks 12, 17, 24 and 32 use 40 query heads and eight KV heads, each 128 wide |
| Dense | 17 | 12,544 intermediate values with squared ReLU |

The shape and activation choices follow the
[NVIDIA model configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/main/config.json)
and [model implementation](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/main/modeling_nemotron_h.py).
Attention uses unrotated queries and keys. The export's
`rope.dimension_count = 78` is a metadata check only. The
[GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/nemotron.py)
has already transformed the stored decay rates to negative exponentials.
Each recurrent layer keeps three previous convolution inputs per channel.
The scan uses positive softplus time steps, a per-head skip term and a
SiLU gate before RMS normalization over each 960-channel group.

The [numeric API](../../crates/beholdd-model/src/nemotron/mod.rs) expects
already framed token IDs. It adds no special tokens. The GGUF declares a
Pixtral pretokenizer, BOS 1 and EOS 11. The source BF16 configuration
instead lists EOS 2. Preserve this distinction during comparisons.
The GGUF's 1,048,576 context field is a format bound. NVIDIA's source
configuration lists 262,144 positions. Neither is a measured context
limit on this implementation.

## Admission and diagnostics

Each request owns all recurrent and attention state. A failed or cancelled
request discards both. The four F32 KV caches add 32,768 bytes per evaluated
position. Recurrent memory is fixed at 21 × (7,680 × 128 + 3 × 9,728) F32
values. The model plan also counts scores, generated IDs and scratch.
The caller budgets checkpoint metadata, source caches and process headroom
separately. Weight reads are tiled and check cancellation between tiles.

For later numerical qualification, stage a verified file on local
solid-state storage. Set `NEMOTRON_NANO_GGUF` to its absolute path. The
[diagnostic](../../crates/beholdd-model/examples/nemotron_nano.rs) accepts
one to sixteen explicit IDs and requires a new capture path.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --release --locked -p beholdd-model --example nemotron_nano
out="$(mktemp -d)"
python3 tools/run_dev_guarded.py -- "$CARGO_TARGET_DIR/release/examples/nemotron_nano" \
  "$NEMOTRON_NANO_GGUF" "$out/scores.bin" 1 10
```

Captures begin with the eight ASCII bytes `NH4Bv001`, then the position
count, vocabulary width and input IDs as little-endian u32. Each position
has 131,072 little-endian F32 logits. Reject a short or overlong capture.
Compare every row with an independent reference using the same quantized
weights, then check cached continuation, stop IDs, tokenizer behavior,
memory use and cancellation before relying on generated text.
