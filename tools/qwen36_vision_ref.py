"""Qwen3.6 BF16 merger and interleaved rotary reference used by qwen36_ref."""

import argparse
import math
from pathlib import Path

if __package__:
    from . import qwen35_block_ref as hybrid, qwen3vl_vision_ref as visual
else:
    import qwen35_block_ref as hybrid
    import qwen3vl_vision_ref as visual

import numpy as np

require = hybrid.require
TOKENS = [248053, 248056, 248056, 248056, 248056, 248054, 9419]


class Projector(visual.Weights):
    def __init__(self, checkpoint):
        self.index = {}
        self.source = checkpoint.file
        require(checkpoint.meta.get("general.architecture") == "clip"
                and len(checkpoint.tensors) == 334, "expected 334-tensor BF16 projector")
        for name, (kind, shape) in visual.manifest().items():
            if name.startswith("v.deepstack."):
                continue
            if name.startswith("mm.2."):
                shape = (*shape[:-1], 2048)
            kind = 0 if kind == 0 or name.startswith("v.patch_embd.") else 30
            entry = checkpoint.tensors[name]
            require(entry.dims == shape and entry.kind == kind, f"unexpected {name}")
            rows = shape[-1] if len(shape) > 1 else 1
            dtype = np.dtype("<f4" if kind == 0 else "<u2")
            self.index[name] = entry.offset, dtype, rows, math.prod(shape) // rows

    def tile(self, name, first=0, count=1):
        offset, dtype, rows, cols = self.index[name]
        if dtype.kind != "u":
            return super().tile(name, first, count)
        require(first >= 0 and first + count <= rows and 0 < count * cols <= visual.TILE,
                "invalid BF16 tile")
        size = count * cols * 2
        self.source.seek(offset + first * cols * 2)
        raw = self.source.read(size)
        require(len(raw) == size, "short BF16 tile")
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return hybrid.finite(bits.view(np.float32).astype(np.float64).reshape(count, cols), name)


def features(checkpoint, observe=None):
    w = Projector(checkpoint)
    pixels = visual.image_patches(visual.pattern(64, 64))
    coords = visual.patch_coordinates(4, 4)
    x = visual.embed(w, pixels, visual.positions(w, 4, 4, coords))
    factors = visual.rotary_factors(coords)
    for block in range(27):
        stem = f"v.blk.{block}."
        qkv = w.linear(stem + "attn_qkv", w.norm(stem + "ln1", x))
        x += w.linear(stem + "attn_out", visual.attention(qkv, factors))
        up = w.linear(stem + "ffn_up", w.norm(stem + "ln2", x))
        x += w.linear(stem + "ffn_down", visual.encoder_gelu(up))
        if observe is not None:
            observe(block, x)
    z = w.norm("v.post_ln", x).reshape(4, visual.CONCAT)
    return hybrid.finite(w.linear("mm.2", visual.merger_gelu(w.linear("mm.0", z))), "merged")


def rotate(x):
    # The 4x4 patch grid merges to 2x2. Last text positions are compressed
    # by two positions relative to their physical KV indices.
    coords = np.array([[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1],
                       [1, 2, 2], [3, 3, 3], [4, 4, 4]])
    angle = coords[:, np.arange(32) % 3] * 1e7 ** (-np.arange(32) / 32)
    cosine, sine = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
    a, b = x[..., :32], x[..., 32:64]
    return np.concatenate((a * cosine - b * sine, b * cosine + a * sine, x[..., 64:]), axis=-1)


def full(w, c, x, emit):
    del emit
    n = len(x)
    qg = w.project("attn_q.weight", x).reshape(n, c.heads, 2 * c.head_dim)
    k = w.project("attn_k.weight", x).reshape(n, c.kv_heads, c.head_dim)
    v = w.project("attn_v.weight", x).reshape(n, c.kv_heads, c.head_dim)
    q = rotate(hybrid.rmsnorm(qg[..., :c.head_dim], w.vector("attn_q_norm.weight"), c.eps))
    k = rotate(hybrid.rmsnorm(k, w.vector("attn_k_norm.weight"), c.eps))
    kv = np.arange(c.heads) // (c.heads // c.kv_heads)
    scores = np.einsum("thd,shd->hts", q, k[:, kv]) / math.sqrt(c.head_dim)
    scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
    probabilities = np.exp(scores - scores.max(axis=2, keepdims=True))
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    out = np.einsum("hts,shd->thd", probabilities, v[:, kv])
    out *= hybrid.sigmoid(qg[..., c.head_dim:])
    return w.project("attn_output.weight", out.reshape(n, -1))


def main():
    parser = argparse.ArgumentParser(description="Capture 27 BF16 encoder residual grids and merger")
    parser.add_argument("projector", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), "choose a fresh output")
    checkpoint = hybrid.GGUF(args.projector)
    grids = []

    def observe(block, rows):
        require(block == len(grids) and rows.shape == (16, 1152), "unexpected visual grid")
        grids.append(hybrid.finite(rows, f"vision block {block}").copy())

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            merged = features(checkpoint, observe)
        require(len(grids) == 27 and merged.shape == (4, 2048), "incomplete encoder")
        with args.output.open("xb") as out:
            np.savez(out, encoder=np.stack(grids), merged=merged)
        print("PASS: captured the float64 grids for all 27 Qwen3.6 vision blocks")
    finally:
        checkpoint.close()


if __name__ == "__main__":
    main()
