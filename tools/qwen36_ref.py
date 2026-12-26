#!/usr/bin/env python3
"""Float64 oracle for the 40-block Qwen3.6-35B-A3B Q8_0 GGUF.

The Python model recomputes a complete prefix. It uses the independent NumPy
DeltaNet and gated attention equations, never the Rust cache or router.
No checkpoint is opened on import. Run inside the development supervisor.
"""
import argparse
import math
import struct
from pathlib import Path

if __package__:
    from . import qwen35_block_ref as hybrid, qwen36_vision_ref as vision
else:
    import qwen35_block_ref as hybrid, qwen36_vision_ref as vision

import numpy as np

require, finite = hybrid.require, hybrid.finite
WIDTH, FFN, EXPERTS, TOP, LAYERS, VOCAB = 2048, 512, 256, 8, 40, 248320
Q8, F32 = 8, 0
TILE_ELEMENTS = 1 << 20


def q8(raw):
    require(len(raw) > 0 and len(raw) % 34 == 0, "partial Q8_0 block")
    packed = np.frombuffer(raw, dtype=[("d", "<f2"), ("v", "i1", 32)])
    return finite(packed["d"].astype(np.float64)[:, None] * packed["v"], "Q8_0 block").ravel()


def routes(logits):
    finite(logits, "router")
    ids = np.argsort(-logits, kind="stable", axis=1)[:, :TOP]
    selected = np.take_along_axis(logits, ids, axis=1)
    probs = np.exp(selected - selected[:, :1])
    return ids, probs / probs.sum(axis=1, keepdims=True)


class Layer:
    def __init__(self, checkpoint, prefix):
        self.checkpoint, self.prefix = checkpoint, prefix

    def vector(self, name):
        t = self.checkpoint.tensors[self.prefix + name]
        require(t.kind == F32 and math.prod(t.dims) <= 32768, f"unexpected {name}")
        return hybrid.decode(self.checkpoint.read(t.offset, t.nbytes()), F32).reshape(t.dims[::-1])

    def project(self, name, x, expert=None, token=None):
        t = self.checkpoint.tensors[self.prefix + name]
        cols, rows = t.dims[:2]
        require(0 < rows <= VOCAB and 0 < cols <= 8192 and cols % 32 == 0,
                f"bad matrix shape for {name}")
        require(t.kind == (F32 if name == "ffn_gate_inp.weight" else Q8), f"bad type in {name}")
        stride = cols * 4 if t.kind == F32 else cols // 32 * 34
        pos = t.offset
        if expert is not None:
            require(0 <= expert < EXPERTS and t.dims[2:] == (EXPERTS,), "invalid expert")
            pos += int(expert) * stride * rows
        else:
            require(len(t.dims) == 2, "expected a matrix")
        if token is not None:
            require(t.dims == (WIDTH, VOCAB) and 0 <= token < rows, "bad embedding row")
            return q8(self.checkpoint.read(pos + int(token) * stride, stride))
        require(x.shape[1] == cols, "wrong input shape")
        out = np.empty((len(x), rows), dtype=np.float64)
        step = TILE_ELEMENTS // cols
        for start in range(0, rows, step):
            n = min(step, rows - start)
            raw = self.checkpoint.read(pos + start * stride, n * stride)
            values = hybrid.decode(raw, F32) if t.kind == F32 else q8(raw)
            out[:, start:start+n] = x @ values.reshape(n, cols).T
        return finite(out, name)

    def expert(self, x, expert=None):
        def project(part, value):
            suffix = "shexp" if expert is None else "exps"
            return self.project(f"ffn_{part}_{suffix}.weight", value, expert)
        return project("down", hybrid.silu(project("gate", x)) * project("up", x))

    def moe(self, x):
        ids, probs = routes(self.project("ffn_gate_inp.weight", x))
        gate = hybrid.sigmoid(x @ self.vector("ffn_gate_inp_shexp.weight"))
        out = self.expert(x) * gate[:, None]
        # Evaluate each selected expert once for all positions that need it.
        for index in np.unique(ids):
            batch, rank = np.where(ids == index)
            out[batch] += self.expert(x[batch], index) * probs[batch, rank, None]
        return finite(out, "MoE"), ids


def decode_piece(piece, kind):
    if kind == 1:
        # GPT-2's byte alphabet passes visible characters through and maps
        # the remaining bytes in order starting at U+0100.
        visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        table = {chr(i): i for i in visible}
        table.update((chr(256 + j), i)
                     for j, i in enumerate(i for i in range(256) if i not in visible))
        return bytes(table[ch] for ch in piece)
    if kind in (2, 3, 4):
        return piece.encode("utf8")
    if kind == 5:
        return b""
    require(kind == 6 and len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"),
            "bad byte token")
    return bytes.fromhex(piece[3:5])


def decoded(checkpoint, winners):
    """Re-read just the winning vocabulary pieces and their GGUF token types."""
    checkpoint.file.seek(16)
    keys = checkpoint._number("Q")
    require(keys <= 4096, "bad metadata length")
    ids = set(map(int, winners))
    pieces, types = {}, {}
    for _ in range(keys):
        key = checkpoint._string(limit=4096)
        kind = checkpoint._number("I")
        if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type"):
            require(kind == 9, "expected a GGUF array")
            elem = checkpoint._number("I")
            require(checkpoint._number("Q") == VOCAB, "bad vocabulary size")
            if key.endswith(".tokens"):
                require(elem == 8, "expected a GGUF string array")
                for i in range(VOCAB):
                    piece = checkpoint._string(i in ids, limit=4096)
                    if i in ids:
                        pieces[i] = piece
            else:
                require(elem == 5, "expected I32 token types")
                data = np.frombuffer(checkpoint._read(VOCAB * 4), dtype="<i4")
                types = {i: data[i] for i in ids}
        else:
            checkpoint._value(kind, False)
        if pieces and types:
            break
    require(pieces.keys() == types.keys() == ids, "missing vocabulary")
    out = bytearray()
    for token in winners:
        raw = decode_piece(pieces[token], types[token])
        out.extend(struct.pack("<I", len(raw)))
        out.extend(raw)
    return np.frombuffer(out, dtype=np.uint8)


def forward(checkpoint, tokens, merged=None):
    require(checkpoint.meta.get("general.architecture") == "qwen35moe"
            and len(checkpoint.tensors) == 733, "expected Qwen3.6-35B-A3B")
    require(0 < len(tokens) <= 8 and all(0 <= t < VOCAB for t in tokens), "bad input IDs")
    root = Layer(checkpoint, "")
    if merged is not None:
        require(tokens == vision.TOKENS and merged.shape == (4, WIDTH), "expected pinned 64x64 image")
    x = np.stack([merged[i-1] if merged is not None and 1 <= i <= 4 else
                  root.project("token_embd.weight", None, token=t) for i, t in enumerate(tokens)])
    hidden, selected = [], []
    for i in range(LAYERS):
        w = Layer(checkpoint, f"blk.{i}.")
        c = hybrid.Config(WIDTH, FFN, 16, 2, 256, 64, 1e7, 1e-6, 16, 32, 128, 4096, i % 4 == 3)
        norm = hybrid.rmsnorm(x, w.vector("attn_norm.weight"), c.eps)
        attn = hybrid.full_attention if c.full_attention else hybrid.delta_attention
        if merged is not None and c.full_attention:
            attn = vision.full
        x += attn(w, c, norm, finite_stage)
        out, ids = w.moe(hybrid.rmsnorm(x, w.vector("post_attention_norm.weight"), c.eps))
        x += out
        hidden.append(x.copy())
        selected.append(ids)
        if i % 5 == 4:
            print(f"completed {i+1}/40", flush=True)
    norm = hybrid.rmsnorm(x, root.vector("output_norm.weight"), 1e-6)
    result = {"tokens": np.array(tokens), "hidden": np.array(hidden), "routes": np.array(selected),
              "logits": root.project("output.weight", norm)}
    result["decoded"] = decoded(checkpoint, result["logits"].argmax(axis=1))
    if merged is not None:
        result["merged"] = merged
    return result


def finite_stage(name, values):
    finite(values, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument("--projector", type=Path, help="run the 64x64 image fixture")
    fixture.add_argument("--decode", action="store_true", help="check cached continuation from Hello")
    args = parser.parse_args()
    require(not args.output.exists(), "choose a fresh output")
    checkpoint = hybrid.GGUF(args.model)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if args.projector:
                projector = hybrid.GGUF(args.projector)
                try:
                    result = forward(checkpoint, vision.TOKENS, vision.features(projector))
                finally:
                    projector.close()
            elif args.decode:
                result = forward(checkpoint, [9419, 11])
                require(result["logits"][0].argmax() == 11, "unexpected first continuation")
            else:
                result = forward(checkpoint, [9419, 0])
        with args.output.open("xb") as out:
            np.savez(out, **result)
        print("greedy", result["logits"].argmax(axis=1))
    finally:
        checkpoint.close()


if __name__ == "__main__":
    main()
