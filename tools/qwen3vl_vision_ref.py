#!/usr/bin/env python3
"""NumPy float64 oracle for the Qwen3-VL 8B F16 GGUF still-image projector.

    python3 tools/qwen3vl_vision_ref.py mmproj-F16.gguf new-reference.npz

One fixed 32x32 RGB8 frame exercises four patches and one spatial merge group.
The NPZ contains merged [1,4096] and deepstack [3,1,4096] in block order
8, 16, 24. The only external dependency is NumPy. Run under the development
supervisor. The full encoder and four mergers read over 1 GiB of weights.
"""

import argparse
from functools import cache
import math
import os
from pathlib import Path
import struct

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


WIDTH, FFN, HEADS, LAYERS = 1152, 4304, 16, 27
HEAD_DIM = WIDTH // HEADS
PATCH, GRID, MERGE = 16, 48, 2
GROUP = MERGE * MERGE
CONCAT, OUTPUT = GROUP * WIDTH, 4096
DEEPSTACK = (8, 16, 24)
EPSILON = 1e-6
TILE = 1 << 18  # at most 2 MiB per expanded float64 weight tile
F32, F16 = 0, 1
DTYPE = {F32: np.dtype("<f4"), F16: np.dtype("<f2")}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest():
    """GGUF dimensions in contiguous-first order, before flattening the filters."""
    patch = (F16, (PATCH, PATCH, 3, WIDTH))
    tensors = {
        "v.patch_embd.weight": patch,
        "v.patch_embd.weight.1": patch,
        "v.patch_embd.bias": (F32, (WIDTH,)),
        "v.position_embd.weight": (F32, (WIDTH, GRID * GRID)),
    }

    def affine(name, width, inputs=None):
        tensors[name + ".bias"] = (F32, (width,))
        tensors[name + ".weight"] = ((F32, (width,)) if inputs is None
                                     else (F16, (inputs, width)))

    for layer in range(LAYERS):
        prefix = f"v.blk.{layer}."
        affine(prefix + "ln1", WIDTH)
        affine(prefix + "ln2", WIDTH)
        affine(prefix + "attn_qkv", 3 * WIDTH, WIDTH)
        affine(prefix + "attn_out", WIDTH, WIDTH)
        affine(prefix + "ffn_up", FFN, WIDTH)
        affine(prefix + "ffn_down", WIDTH, FFN)
    for layer in DEEPSTACK:
        prefix = f"v.deepstack.{layer}."
        affine(prefix + "norm", CONCAT)
        affine(prefix + "fc1", CONCAT, CONCAT)
        affine(prefix + "fc2", OUTPUT, CONCAT)
    affine("v.post_ln", WIDTH)
    affine("mm.0", CONCAT, CONCAT)
    affine("mm.2", OUTPUT, CONCAT)
    return tensors


def check_profile(meta):
    expected = {
        "general.architecture": "clip", "general.type": "mmproj",
        "general.name": "Qwen3-Vl-8B-Instruct", "general.file_type": F16,
        "clip.has_vision_encoder": True, "clip.projector_type": "qwen3vl_merger",
        "clip.use_gelu": True, "clip.vision.embedding_length": WIDTH,
        "clip.vision.projection_dim": OUTPUT, "clip.vision.image_size": GRID * PATCH,
        "clip.vision.patch_size": PATCH, "clip.vision.spatial_merge_size": MERGE,
        "clip.vision.block_count": LAYERS, "clip.vision.attention.head_count": HEADS,
        "clip.vision.feed_forward_length": FFN, "clip.vision.image_mean": [0.5] * 3,
        "clip.vision.image_std": [0.5] * 3,
        "clip.vision.attention.layer_norm_epsilon": float(np.float32(EPSILON)),
        "clip.vision.is_deepstack_layers": [i in DEEPSTACK for i in range(LAYERS)],
    }
    for key, value in expected.items():
        require(meta.get(key) == value, f"missing or incompatible {key}")
    for key in meta:
        require(key.startswith("general.") or key in expected, f"unsupported metadata {key}")


def read_index(source):
    """Bound the index, check the entire F16 manifest and verify disjoint ranges."""
    size = os.fstat(source.fileno()).st_size
    limit = min(size, 4 << 20)

    def read(n):
        require(n <= limit - source.tell(), "oversized or truncated GGUF header")
        data = source.read(n)
        require(len(data) == n, "short header read")
        return data

    def number(code):
        return struct.unpack("<" + code, read(struct.calcsize("<" + code)))[0]

    def string():
        length = number("Q")
        require(length <= 65536, "GGUF string too long")
        return read(length).decode("utf-8")

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            item, count = number("I"), number("Q")
            require(item != 9 and count <= 1024, "unsupported GGUF metadata array")
            return [value(item) for _ in range(count)]
        require(kind in SCALARS, f"unsupported GGUF metadata type {kind}")
        return number(SCALARS[kind])

    require(read(4) == b"GGUF" and number("I") in (2, 3), "expected GGUF v2 or v3")
    expected = manifest()
    count, fields = number("Q"), number("Q")
    require(count == len(expected) and fields <= 4096, "unexpected projector index size")
    meta = {}
    for _ in range(fields):
        key = string()
        require(key not in meta, f"duplicate metadata {key}")
        meta[key] = value(number("I"))
    check_profile(meta)
    alignment = meta.get("general.alignment", 32)
    require(type(alignment) is int and 0 < alignment <= 4096 and
            alignment & (alignment - 1) == 0, "invalid GGUF alignment")
    offsets = {}
    for _ in range(count):
        name, rank = string(), number("I")
        require(name in expected and name not in offsets, f"unexpected tensor {name}")
        kind, dims = expected[name]
        require(rank == len(dims) and tuple(number("Q") for _ in dims) == dims,
                f"incorrect dimensions for {name}")
        require(number("I") == kind, f"incorrect storage type for {name}")
        offsets[name] = number("Q")

    base = (source.tell() + alignment - 1) // alignment * alignment
    tensors, end = {}, base
    for name, relative in sorted(offsets.items(), key=lambda pair: pair[1]):
        kind, dims = expected[name]
        start = base + relative
        require(start % alignment == 0 and start >= end, f"bad or overlapping range for {name}")
        end = start + math.prod(dims) * DTYPE[kind].itemsize
        require(end <= size, f"truncated tensor {name}")
        rows = dims[-1] if len(dims) > 1 else 1
        tensors[name] = (start, DTYPE[kind], rows, math.prod(dims) // rows)
    return tensors


class Weights:
    def __init__(self, source):
        self.source = source
        self.index = read_index(source)

    def tile(self, name, first=0, count=1):
        offset, dtype, rows, cols = self.index[name]
        require(first >= 0 and first + count <= rows and 0 < count * cols <= TILE,
                f"invalid tile in {name}")
        stride = dtype.itemsize * cols
        self.source.seek(offset + first * stride)
        raw = self.source.read(count * stride)
        require(len(raw) == count * stride, f"short read in {name}")
        return np.frombuffer(raw, dtype=dtype).astype(np.float64).reshape(count, cols)

    def project(self, name, x):
        _, _, rows, cols = self.index[name]
        require(x.shape[1] == cols, f"input width mismatch in {name}")
        result = np.empty((len(x), rows), dtype=np.float64)
        step = TILE // cols
        for first in range(0, rows, step):
            count = min(step, rows - first)
            result[:, first:first + count] = x @ self.tile(name, first, count).T
        require(np.isfinite(result).all(), f"nonfinite projection in {name}")
        return result

    def linear(self, name, x):
        return self.project(name + ".weight", x) + self.tile(name + ".bias")

    def norm(self, name, x):
        centered = x - x.mean(axis=1, keepdims=True)
        variance = (centered * centered).mean(axis=1, keepdims=True)
        normalized = centered / np.sqrt(variance + EPSILON)
        return normalized * self.tile(name + ".weight") + self.tile(name + ".bias")


def pattern(height, width):
    i = np.arange(height * width * 3)
    return ((i * 37 + i // 11 + 13) % 256).astype(np.uint8).reshape(height, width, 3)


def image_patches(rgb=None):
    """Pack one planar RGB row per patch, grouped by 2x2 spatial neighborhood."""
    if rgb is None:
        rgb = pattern(32, 32)
    require(rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8,
            "expected RGB8 pixels")
    side = PATCH * MERGE
    height, width = rgb.shape[:2]
    # The reference computes full attention, so bound it to small test frames.
    require(all(side <= d <= 128 and d % side == 0 for d in (height, width)),
            "expected image dimensions divisible by 32 in 32..128")
    pixels = rgb.astype(np.float64) / 127.5 - 1.0
    blocks = pixels.reshape(height // side, MERGE, PATCH, width // side, MERGE, PATCH, 3)
    return blocks.transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, 3 * PATCH * PATCH)


def patch_coordinates(rows, cols):
    """Return (y, x) in the same merge order as the packed pixel rows."""
    groups = np.indices((rows // MERGE, cols // MERGE)).reshape(2, -1).T
    within = np.indices((MERGE, MERGE)).reshape(2, -1).T
    return (MERGE * groups[:, None, :] + within).reshape(-1, 2)


def positions(weights, rows, cols, coordinates):
    # Map the outer samples to the learned grid's corners. Interpolate first
    # across each contributing row, then between the two row values.
    @cache
    def sample(y, x):
        return weights.tile("v.position_embd.weight", y * GRID + x)[0]

    result = []
    for y, x in (coordinates * (GRID - 1)) / np.array([rows - 1, cols - 1]):
        y0, x0 = math.floor(y), math.floor(x)
        y1, x1 = math.ceil(y), math.ceil(x)
        dy, dx = y - y0, x - x0
        top = (1.0 - dx) * sample(y0, x0) + dx * sample(y0, x1)
        bottom = (1.0 - dx) * sample(y1, x0) + dx * sample(y1, x1)
        result.append((1.0 - dy) * top + dy * bottom)
    return np.stack(result)


def embed(weights, pixels, learned):
    # A still image duplicates the frame along the two temporal filter slices.
    patches = weights.project("v.patch_embd.weight", pixels)
    patches += weights.project("v.patch_embd.weight.1", pixels)
    patches += weights.tile("v.patch_embd.bias")
    return patches + learned


def rotary_factors(coordinates=None):
    # Eighteen frequencies per axis, row first. Pair columns i and i+36.
    if coordinates is None:
        coordinates = patch_coordinates(MERGE, MERGE)
    n = HEAD_DIM // 4
    frequency = 10000.0 ** (-np.arange(n, dtype=np.float64) / n)
    angle = (coordinates[:, :, None] * frequency).reshape(len(coordinates), 1, 2 * n)
    return np.cos(angle), np.sin(angle)


def rotate(x, cosine, sine):
    left, right = np.split(x, 2, axis=-1)
    return np.concatenate((left * cosine - right * sine, right * cosine + left * sine), axis=-1)


def attention(qkv, factors):
    # Every patch can attend to every other patch within this frame.
    q, k, v = qkv.reshape(len(qkv), 3, HEADS, HEAD_DIM).transpose(1, 0, 2, 3)
    q = rotate(q, *factors).transpose(1, 0, 2)
    k = rotate(k, *factors).transpose(1, 2, 0)
    scores = (q @ k) / math.sqrt(HEAD_DIM)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities = exp / exp.sum(axis=-1, keepdims=True)
    attended = probabilities @ v.transpose(1, 0, 2)
    return attended.transpose(1, 0, 2).reshape(len(qkv), WIDTH)


def encoder_gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * x * (1.0 + 0.044715 * x * x)))


def merger_gelu(x):
    # The projection heads use exact GELU. erfc avoids cancellation in the left tail.
    cdf = np.fromiter((math.erfc(t) for t in (-x / math.sqrt(2.0)).flat),
                      dtype=np.float64, count=x.size)
    return 0.5 * x * cdf.reshape(x.shape)


def merge(weights, x, layer=None):
    if layer is None:
        z = weights.norm("v.post_ln", x).reshape(-1, CONCAT)
        up, down = "mm.0", "mm.2"
    else:
        prefix = f"v.deepstack.{layer}."
        z = weights.norm(prefix + "norm", x.reshape(-1, CONCAT))
        up, down = prefix + "fc1", prefix + "fc2"
    out = weights.linear(down, merger_gelu(weights.linear(up, z)))
    require(out.shape == (len(x) // GROUP, OUTPUT) and np.isfinite(out).all(), f"invalid merger at {down}")
    return out


def forward(weights, rgb=None):
    if rgb is None:
        rgb = pattern(32, 32)
    pixels = image_patches(rgb)
    rows, cols = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    coordinates = patch_coordinates(rows, cols)
    x = embed(weights, pixels, positions(weights, rows, cols, coordinates))
    factors = rotary_factors(coordinates)
    stack = []
    for layer in range(LAYERS):
        prefix = f"v.blk.{layer}."
        qkv = weights.linear(prefix + "attn_qkv", weights.norm(prefix + "ln1", x))
        x += weights.linear(prefix + "attn_out", attention(qkv, factors))
        up = weights.linear(prefix + "ffn_up", weights.norm(prefix + "ln2", x))
        x += weights.linear(prefix + "ffn_down", encoder_gelu(up))
        if layer in DEEPSTACK:
            stack.append(merge(weights, x, layer))
            print(f"completed DeepStack block {layer}", flush=True)
    return {"merged": merge(weights, x), "deepstack": np.stack(stack)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projector", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "choose a new output file")
    with args.projector.open("rb") as source, np.errstate(over="raise", invalid="raise", divide="raise"):
        result = forward(Weights(source))
    with args.output.open("xb") as dest:
        np.savez(dest, **result)
    for key, array in result.items():
        print(f"{key} {array.shape} L2={np.linalg.norm(array):.10f}")


if __name__ == "__main__":
    main()
