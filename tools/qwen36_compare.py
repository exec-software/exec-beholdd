#!/usr/bin/env python3
"""Validate all Qwen3.6 trace rows, routes, and the optional BF16 visual merger."""

import argparse
from pathlib import Path
import struct

import numpy as np

if __package__:
    from .qwen36_ref import require, LAYERS, TOP, WIDTH, VOCAB
else:
    from qwen36_ref import require, LAYERS, TOP, WIDTH, VOCAB


def capture(path):
    with path.open("rb") as stream:
        header = stream.read(8)
        require(header in (b"BHDQ36V1", b"BHDQ36E1"), "incorrect trace header")

        def array(dtype, *shape):
            size = int(np.prod(shape))
            data = np.fromfile(stream, dtype=dtype, count=size)
            require(data.size == size and np.isfinite(data).all(), "incomplete or invalid trace")
            return data.reshape(shape)

        if header == b"BHDQ36E1":
            result = {"encoder": array("<f4", 27, 16, 1152), "merged": array("<f4", 4, WIDTH)}
            require(not stream.read(1), "unexpected trailing data")
            return result

        size = stream.read(4)
        require(len(size) == 4, "truncated trace length")
        count = struct.unpack("<I", size)[0]
        require(count in (2, 7), "expected the pinned text or visual trace")
        result = {"tokens": array("<u4", count),
                  "routes": array("<u4", count, LAYERS, TOP).transpose(1, 0, 2),
                  "hidden": array("<f4", count, LAYERS, WIDTH).transpose(1, 0, 2),
                  "logits": array("<f4", count, VOCAB)}
        if count == 7:
            result["merged"] = array("<f4", 4, WIDTH)
        decoded = bytearray()
        for _ in range(count):
            size = stream.read(4)
            require(len(size) == 4, "missing decoded length")
            length = struct.unpack("<I", size)[0]
            require(length <= 4096, "oversized decoded token")
            raw = stream.read(length)
            require(len(raw) == length, "truncated decoded token")
            decoded.extend(size)
            decoded.extend(raw)
        result["decoded"] = np.frombuffer(decoded, dtype=np.uint8)
        require(not stream.read(1), "unexpected trailing data")
        return result


def check(oracle, native):
    require(set(oracle) == set(native), "different trace kinds")
    for key, values in native.items():
        expected = oracle[key]
        require(expected.shape == values.shape and np.isfinite(expected).all(),
                f"unexpected {key} shape or nonfinite oracle")
        if key in ("tokens", "routes", "decoded"):
            if not np.array_equal(values, expected):
                i = tuple(np.argwhere(values != expected)[0])
                raise ValueError(f"mismatched {key} at {i}: {values[i]} vs {expected[i]}")
            print(f"{key}: {values.size} identical entries")
            continue
        require(expected.dtype == np.float64, f"expected float64 {key}")
        actual = values.astype(np.float64)
        diff = actual - expected
        maximum = np.max(np.abs(diff))
        rms = np.sqrt(np.mean(diff**2, axis=-1)).max()
        norm = np.linalg.norm(expected, axis=-1)
        require(np.all(norm > 0), "empty reference row")
        rel = (np.linalg.norm(diff, axis=-1) / norm).max()
        print(f"{key}: max_abs={maximum:.9g} max_rms={rms:.9g} max_relative_l2={rel:.9g}")
        require(rel <= 0.001, f"large relative error for {key}")
        if key == "logits":
            choices = actual.argmax(axis=1)
            print(f"greedy={choices.tolist()}")
            require(np.array_equal(choices, expected.argmax(axis=1)), "greedy mismatch")
            require(maximum <= 0.02 and rms <= 0.002, "logits exceed absolute or RMS tolerance")
    if "encoder" in native:
        print("PASS: Qwen3.6 residuals at 27 visual blocks and final merged image features")
    else:
        print("PASS: Qwen3.6 routes, layer activations, full logits, greedy choices and decoded bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    with np.load(args.reference, allow_pickle=False) as oracle:
        check(oracle, capture(args.capture))
