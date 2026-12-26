#!/usr/bin/env python3
"""Compare all Qwen3-VL merger outputs for the fixed 32×32 RGB8 fixture."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, artifact):
    capture = json.loads(artifact.read_text())
    with np.load(reference, allow_pickle=False) as oracle:
        for key, count in (("deepstack", 3), ("merged", 1)):
            expected = oracle[key]
            actual = np.asarray(capture[key])
            shape = (count, 4096) if count == 3 else (4096,)
            if (expected.shape != (*shape[:-1], 1, 4096) or expected.dtype != np.float64
                    or actual.shape != shape or actual.dtype.kind != "f"
                    or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
                raise ValueError(f"bad {key} feature shape, dtype or values")
            for i, (a, b) in enumerate(zip(actual.reshape(count, -1), expected.reshape(count, -1))):
                scale = np.linalg.norm(b)
                norm = np.linalg.norm(a)
                if not (scale > 0 and norm > 0):
                    raise ValueError("empty feature vector")
                maximum = np.abs(a - b).max()
                rms = np.sqrt(np.mean((a - b)**2))
                relative = np.linalg.norm(a - b) / scale
                cosine = np.dot(a, b) / (norm * scale)
                print(f"{key}[{i}] max_abs={maximum:.9g}, rms={rms:.9g}, "
                      f"relative_l2={relative:.9g}, cosine={cosine:.12f}")
                if not (relative <= 0.001 and cosine >= 0.999999):
                    raise ValueError(f"{key}[{i}] exceeds FP64 acceptance limits")
    print("PASS: 27-layer vision encoder and all 16,384 merged features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.artifact)
