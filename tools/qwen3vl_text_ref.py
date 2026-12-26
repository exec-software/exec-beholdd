#!/usr/bin/env python3
"""Independent float64 reference for text-only Qwen3-VL 8B GGUF.

Run under the development supervisor with a local checkpoint, for example

    python3 tools/qwen3vl_text_ref.py MODEL.gguf OUT.npz --tokens 9707 0

The default IDs represent Hello! without chat framing. All tokens have equal
temporal and spatial coordinates, so every rotary frequency uses the same
position and no visual DeepStack features are injected. The NPZ contains
token_ids, last-position residuals after each block (layer_hidden), the last
residual before normalization (residual), the normalized head input (hidden)
and the complete final logits. This tool neither tokenizes nor samples.
"""

import argparse
import math
import os
from pathlib import Path
import struct

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


WIDTH, FFN, LAYERS = 4096, 12288, 36
HEADS, KV_HEADS, HEAD_DIM = 32, 8, 128
VOCAB = 151936
MAX_TOKENS = 8
TILE_ELEMENTS = 1 << 19  # 4 MiB of expanded float64 weights at most
HEADER_LIMIT = 128 << 20
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
          7: "?", 10: "Q", 11: "q", 12: "d"}
F32, Q4_K, Q5_K, Q6_K, IQ4_XS = 0, 12, 13, 14, 23
BLOCK_BYTES = {Q4_K: 144, Q5_K: 176, Q6_K: 210, IQ4_XS: 136}
# The standard IQ4 nonlinear reconstruction levels in index order.
IQ4_LEVELS = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                       1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_index(source):
    """Read a bounded, single-shard GGUF index. Skip the tokenizer arrays."""
    limit = min(HEADER_LIMIT, os.fstat(source.fileno()).st_size)

    def read(size):
        require(size <= limit - source.tell(), "truncated or oversized GGUF header")
        raw = source.read(size)
        require(len(raw) == size, "short GGUF header read")
        return raw

    def number(fmt):
        return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

    def string(keep=True):
        size = number("Q")
        require(size <= 16 << 20, "GGUF string too large")
        raw = read(size)
        return raw.decode("utf-8") if keep else None

    def value(kind, keep):
        if kind == 8:
            return string(keep)
        if kind == 9:
            element, count = number("I"), number("Q")
            require(element in SCALAR or element == 8, "invalid GGUF array element type")
            require(count <= (1024 if keep else 1 << 20), "oversized GGUF array")
            if keep:
                return [value(element, True) for _ in range(count)]
            if element == 8:
                for _ in range(count):
                    string(False)
            else:
                read(count * struct.calcsize("<" + SCALAR[element]))
            return None
        require(kind in SCALAR, f"unsupported GGUF field type {kind}")
        return number(SCALAR[kind])

    require(read(4) == b"GGUF" and number("I") in (2, 3), "expected a GGUF v2/v3 file")
    count, fields = number("Q"), number("Q")
    require(count == 11 * LAYERS + 3 and fields <= 4096, "unexpected GGUF index size")
    meta, seen = {}, set()
    for _ in range(fields):
        key = string()
        require(key not in seen and len(key) <= 4096, "invalid or duplicate metadata key")
        seen.add(key)
        keep = key.startswith("qwen3vl.") or key in ("general.architecture", "general.alignment")
        entry = value(number("I"), keep)
        if keep:
            meta[key] = entry

    alignment = meta.get("general.alignment", 32)
    require(type(alignment) is int and 0 < alignment <= 4096 and
            alignment & (alignment - 1) == 0, "invalid GGUF alignment")
    tensors = {}
    for _ in range(count):
        name, rank = string(), number("I")
        require(name not in tensors and len(name) <= 4096 and rank in (1, 2),
                "invalid or duplicate GGUF tensor")
        dims = tuple(number("Q") for _ in range(rank))
        kind, offset = number("I"), number("Q")
        require(offset % alignment == 0, f"misaligned tensor {name}")
        tensors[name] = (dims, kind, offset)
    base = (source.tell() + alignment - 1) // alignment * alignment
    return meta, {name: (dims, kind, base + offset)
                  for name, (dims, kind, offset) in tensors.items()}


def check_index(source, meta, tensors):
    require(meta.get("general.architecture") == "qwen3vl", "expected qwen3vl")
    expected = {
        "embedding_length": WIDTH, "block_count": LAYERS, "feed_forward_length": FFN,
        "attention.head_count": HEADS, "attention.head_count_kv": KV_HEADS,
        "attention.key_length": HEAD_DIM, "attention.value_length": HEAD_DIM,
        "rope.freq_base": 5000000, "rope.dimension_sections": [24, 20, 20, 0],
        "n_deepstack_layers": 3, "context_length": 262144,
    }
    for key, target in expected.items():
        require(meta.get("qwen3vl." + key) == target, f"unexpected {key}")
    require(math.isclose(meta["qwen3vl.attention.layer_norm_rms_epsilon"], 1e-6, rel_tol=1e-6),
            "unexpected RMSNorm epsilon")
    require(not any(k.startswith("qwen3vl.rope.scaling.") for k in meta),
            "scaled rotary embeddings are outside this reference")

    # GGUF lists the contiguous (column) dimension first.
    shapes = {"token_embd.weight": (WIDTH, VOCAB), "output.weight": (WIDTH, VOCAB),
              "output_norm.weight": (WIDTH,)}
    for layer in range(LAYERS):
        for key, shape in {
            "attn_norm": (WIDTH,), "attn_q_norm": (HEAD_DIM,), "attn_k_norm": (HEAD_DIM,),
            "attn_q": (WIDTH, HEADS * HEAD_DIM), "attn_k": (WIDTH, KV_HEADS * HEAD_DIM),
            "attn_v": (WIDTH, KV_HEADS * HEAD_DIM), "attn_output": (HEADS * HEAD_DIM, WIDTH),
            "ffn_norm": (WIDTH,), "ffn_gate": (WIDTH, FFN), "ffn_up": (WIDTH, FFN),
            "ffn_down": (FFN, WIDTH),
        }.items():
            shapes[f"blk.{layer}.{key}.weight"] = shape
    require(tensors.keys() == shapes.keys(), "unexpected Qwen3-VL tensor names")
    size = os.fstat(source.fileno()).st_size
    end = 0
    for name, (dims, kind, offset) in sorted(tensors.items(), key=lambda pair: pair[1][2]):
        require(dims == shapes[name], f"incorrect dimensions for {name}")
        require(kind == F32 if len(dims) == 1 else kind in BLOCK_BYTES,
                f"unexpected quantization {kind} for {name}")
        require(offset >= end, f"overlapping tensor {name}")
        end = offset + row_bytes(kind, dims[0]) * math.prod(dims[1:])
        require(end <= size, f"truncated tensor {name}")


def row_bytes(kind, columns):
    if kind == F32:
        return 4 * columns
    require(kind in BLOCK_BYTES and columns % 256 == 0, "invalid packed row")
    return columns // 256 * BLOCK_BYTES[kind]


def nibbles(packed, lanes):
    """Unpack a plane of low nibbles followed by its paired high plane."""
    pairs = packed.reshape(len(packed), -1, lanes)
    values = np.empty((len(packed), pairs.shape[1], 2, lanes), dtype=np.uint8)
    np.bitwise_and(pairs, 15, out=values[:, :, 0])
    np.right_shift(pairs, 4, out=values[:, :, 1])
    return values.reshape(len(packed), 256)


def decode(raw, kind):
    """Reconstruct a tile in element order from the GGUF bit planes."""
    if kind == F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float64)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES[kind])
    n = len(b)

    def half(offset):
        return b[:, offset:offset + 2].view("<f2").astype(np.float64)

    if kind in (Q4_K, Q5_K):
        # Eight groups of 32, each with a 6-bit multiplier and a 6-bit offset.
        first, second, shared = b[:, 4:8], b[:, 8:12], b[:, 12:16]
        scales = np.concatenate((first & 63, ((first >> 6) << 4) | (shared & 15)), axis=1)
        minima = np.concatenate((second & 63, ((second >> 6) << 4) | (shared >> 4)), axis=1)
        codes = nibbles(b[:, -128:], 32).reshape(n, 8, 32)
        if kind == Q5_K:
            high = b[:, None, 16:48] >> np.arange(8, dtype=np.uint8)[:, None]
            codes |= (high & 1) << 4
        weights = codes * (half(0) * scales)[:, :, None]
        weights -= (half(2) * minima)[:, :, None]
    elif kind == Q6_K:
        # Each half of the block shares 32 high-plane bytes across four groups.
        codes = nibbles(b[:, :128], 64).reshape(n, 2, 4, 32)
        high = b[:, 128:192].reshape(n, 2, 1, 32) >> np.arange(0, 8, 2, dtype=np.uint8)[:, None]
        codes |= (high & 3) << 4
        centered = codes.view(np.int8).reshape(n, 16, 16)
        centered -= 32
        scales = half(208) * b[:, 192:208].view(np.int8)
        weights = centered * scales[:, :, None]
    else:  # IQ4_XS
        # The signed group scales use four low bits and two bits from a shared word.
        low = np.empty((n, 8), dtype=np.uint8)
        low[:, 0::2], low[:, 1::2] = b[:, 4:8] & 15, b[:, 4:8] >> 4
        high = b[:, 2:4].view("<u2") >> np.arange(0, 16, 2, dtype=np.uint16)
        scales = half(0) * ((low | ((high & 3) << 4)).astype(np.int16) - 32)
        indices = nibbles(b[:, 8:], 16).reshape(n, 8, 32)
        weights = IQ4_LEVELS[indices] * scales[:, :, None]
    return weights.reshape(-1)


def forward(source, meta, tensors, tokens, *, image=None):
    """Full causal evaluation, optionally conditioned by a checked still image."""
    def tile(name, first, count):
        dims, kind, offset = tensors[name]
        stride = row_bytes(kind, dims[0])
        require(0 <= first and first + count <= math.prod(dims[1:]) and
                0 < count * dims[0] <= TILE_ELEMENTS, f"invalid tile for {name}")
        source.seek(offset + first * stride)
        raw = source.read(count * stride)
        require(len(raw) == count * stride, f"short read in {name}")
        return decode(raw, kind).reshape(count, dims[0])

    def project(name, x):
        columns, rows = tensors[name][0]
        result = np.empty((len(x), rows), dtype=np.float64)
        step = TILE_ELEMENTS // columns
        for first in range(0, rows, step):
            count = min(step, rows - first)
            result[:, first:first + count] = x @ tile(name, first, count).T
        require(np.isfinite(result).all(), f"nonfinite projection in {name}")
        return result

    def norm(name, x):
        eps = meta["qwen3vl.attention.layer_norm_rms_epsilon"]
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * tile(name, 0, 1)[0]

    n = len(tokens)
    x = np.concatenate([tile("token_embd.weight", token, 1) for token in tokens])
    frequency = meta["qwen3vl.rope.freq_base"] ** (-np.arange(0, HEAD_DIM, 2) / HEAD_DIM)
    if image is None:
        angles = np.arange(n)[:, None, None] * frequency
    else:
        image.replace_embeddings(x)
        angles = image.pair_positions()[:, None, :] * frequency
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(states):
        lo, hi = np.split(states, 2, axis=-1)
        return np.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)

    # The reference uses all prompt positions at once. A triangular mask
    # enforces the same causal visibility that an incremental cache must have.
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    layers = np.empty((LAYERS, WIDTH), dtype=np.float64)
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        h = norm(prefix + "attn_norm.weight", x)
        q = project(prefix + "attn_q.weight", h).reshape(n, HEADS, HEAD_DIM)
        k = project(prefix + "attn_k.weight", h).reshape(n, KV_HEADS, HEAD_DIM)
        v = project(prefix + "attn_v.weight", h).reshape(n, KV_HEADS, HEAD_DIM)
        q = rotate(norm(prefix + "attn_q_norm.weight", q))
        k = rotate(norm(prefix + "attn_k_norm.weight", k))
        k = np.repeat(k, HEADS // KV_HEADS, axis=1)
        v = np.repeat(v, HEADS // KV_HEADS, axis=1)
        scores = np.einsum("thd,shd->hts", q, k) / math.sqrt(HEAD_DIM)
        scores[:, mask] = -np.inf
        probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        context = np.einsum("hts,shd->thd", probabilities, v).reshape(n, WIDTH)
        x += project(prefix + "attn_output.weight", context)
        h = norm(prefix + "ffn_norm.weight", x)
        gate = project(prefix + "ffn_gate.weight", h)
        up = project(prefix + "ffn_up.weight", h)
        activated = gate * np.exp(-np.logaddexp(0.0, -gate)) * up
        x += project(prefix + "ffn_down.weight", activated)
        if image is not None:
            image.after_block(layer, x)
        layers[layer] = x[-1]
        if (layer + 1) % 6 == 0:
            print(f"completed {layer + 1}/{LAYERS} layers", flush=True)

    hidden = norm("output_norm.weight", x[-1:])
    logits = project("output.weight", hidden)
    return dict(token_ids=np.asarray(tokens, dtype=np.int64), layer_hidden=layers,
                residual=x[-1], hidden=hidden[0], logits=logits[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[9707, 0])
    args = parser.parse_args()
    require(1 <= len(args.tokens) <= MAX_TOKENS, f"expected 1 to {MAX_TOKENS} text token IDs")
    require(all(0 <= t < VOCAB and not 151652 <= t <= 151656 for t in args.tokens),
            "invalid or visual token ID")
    require(not args.output.exists(), "choose a new output file")
    with args.model.open("rb") as source, np.errstate(over="raise", invalid="raise", divide="raise"):
        meta, tensors = read_index(source)
        check_index(source, meta, tensors)
        result = forward(source, meta, tensors, args.tokens)
    with args.output.open("xb") as target:
        np.savez(target, **result)
    logits = result["logits"]
    for rank, token in enumerate(np.argsort(-logits, kind="stable")[:5], 1):
        print(f"{rank}: token {int(token):6d} logit {logits[token]:.10f}")


if __name__ == "__main__":
    main()
