#!/usr/bin/env python3
"""Check every streamed FP32 score against the independent Qwen3-VL FP64 reference."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .compare_logits import HEADER_LEN, read_capture
else:
    from compare_logits import HEADER_LEN, read_capture


def compare(reference, artifact):
    capture = read_capture(artifact)
    with np.load(reference, allow_pickle=False) as oracle:
        expected = oracle["logits"]
        inputs = oracle["token_ids"]
    if (expected.dtype != np.float64 or expected.shape != (151936,) or
            not np.isfinite(expected).all() or not np.array_equal(inputs, capture.prompt_ids)
            or capture.step_count != 1 or capture.vocab != len(expected)):
        raise ValueError("expected one complete Qwen3-VL reference row with identical prompt IDs")
    offset = HEADER_LEN + 4 * (capture.prompt_len + capture.step_count)
    actual = np.frombuffer(capture.data, "<f4", count=capture.vocab, offset=offset).astype(np.float64)
    diff = actual - expected
    maximum = np.abs(diff).max()
    rms = np.sqrt(np.mean(diff**2))
    cosine = np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected))
    greedy = int(expected.argmax())
    print(f"vocabulary={len(expected)}, prompt={capture.prompt_ids}, "
          f"greedy={capture.generated_ids[0]}, reference={greedy}, "
          f"max_abs={maximum:.9g}, rms={rms:.9g}, cosine={cosine:.12f}")
    if not (capture.generated_ids == (greedy,) and maximum <= 0.02 and rms <= 0.002
            and cosine >= 0.999999):
        raise ValueError("native logits or greedy ID differ from the FP64 acceptance limits")
    print("PASS: complete Qwen3-VL text logits and greedy token")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.artifact)
