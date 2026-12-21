#!/usr/bin/env python3
"""Check every streamed FP32 score against the independent Qwen3-VL FP64 reference."""

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .compare_logits import HEADER_LEN, read_capture
else:
    from compare_logits import HEADER_LEN, read_capture


def compare(reference, artifact, continuation=None):
    capture = read_capture(artifact)
    references = [reference] if continuation is None else [reference, continuation]
    if capture.step_count != len(references):
        raise ValueError("one independent reference is required for each generated token")
    for step, path in enumerate(references):
        compare_step(path, capture, step)
    print(f"PASS: {len(references)} complete Qwen3-VL score row(s) and greedy IDs")


def compare_step(reference, capture, step):
    # A cache append must match a fresh full prefix, including earlier greedy IDs.
    prefix = capture.prompt_ids + capture.generated_ids[:step]
    with np.load(reference, allow_pickle=False) as oracle:
        expected = oracle["logits"]
        inputs = oracle["token_ids"]
    if (expected.dtype != np.float64 or expected.shape != (151936,) or
            not np.isfinite(expected).all() or not np.array_equal(inputs, prefix)
            or capture.vocab != len(expected)):
        raise ValueError("expected one complete Qwen3-VL reference row with identical prompt IDs")
    offset = HEADER_LEN + 4 * (capture.prompt_len + capture.step_count + step * capture.vocab)
    actual = np.frombuffer(capture.data, "<f4", count=capture.vocab, offset=offset).astype(np.float64)
    diff = actual - expected
    maximum = np.abs(diff).max()
    rms = np.sqrt(np.mean(diff**2))
    cosine = np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected))
    greedy = int(expected.argmax())
    print(f"vocabulary={len(expected)}, prompt={prefix}, "
          f"greedy={capture.generated_ids[step]}, reference={greedy}, "
          f"max_abs={maximum:.9g}, rms={rms:.9g}, cosine={cosine:.12f}")
    if not (capture.generated_ids[step] == greedy and maximum <= 0.02 and rms <= 0.002
            and cosine >= 0.999999):
        raise ValueError("native logits or greedy ID differ from the FP64 acceptance limits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--continuation", type=Path,
                        help="full-prefix reference for the second, cached score row")
    args = parser.parse_args()
    compare(args.reference, args.artifact, args.continuation)
