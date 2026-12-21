#!/usr/bin/env python3
"""Independent float64 Qwen3-VL 8B still-image and language forward pass.

Run under the development supervisor with a paired local GGUF and projector.

    python3 tools/qwen3vl_multimodal_ref.py TEXT.gguf mmproj-F16.gguf OUT.npz \
        --fixture pattern --tokens 151652 151655 151655 151655 151655 151653 9707

The output uses the text reference's capture schema plus position_ids in
[sequence, 3] order. Inputs are explicit GGUF vocabulary IDs. The reference
computes the final score row without a tokenizer, cache or sampler.
"""

import argparse
from pathlib import Path

if __package__:
    from . import qwen3vl_text_ref as text, qwen3vl_vision_ref as vision
else:
    import qwen3vl_text_ref as text
    import qwen3vl_vision_ref as vision

import numpy as np


START, END, IMAGE = 151652, 151653, 151655
MAX_TOKENS = 64
FIXTURES = ("pattern", "wide", "red", "blue")


def fixture(name):
    if name in ("pattern", "wide"):
        return vision.pattern(64, 96 if name == "wide" else 64)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[:, :, {"red": 0, "blue": 2}[name]] = 255
    return rgb


def layout(tokens, rows, cols):
    """Check one contiguous media span and assign time, row, column positions."""
    text.require(0 < len(tokens) <= MAX_TOKENS and
                 all(type(t) is int and 0 <= t < text.VOCAB for t in tokens),
                 "invalid prompt length or token ID")
    text.require(1 <= rows <= 4 and 1 <= cols <= 4, "invalid merged image geometry")
    controls = [(i, t) for i, t in enumerate(tokens) if START <= t <= 151656]
    count = rows * cols
    text.require(len(controls) == count + 2, "wrong number of visual controls")
    begin = controls[0][0]
    expected = [START] + [IMAGE] * count + [END]
    text.require(controls == list(enumerate(expected, begin)), "malformed single-image prompt")

    first = begin + 1
    slots = slice(first, first + count)
    coords = np.repeat(np.arange(len(tokens))[:, None], 3, axis=1)
    for offset in range(count):
        row, col = divmod(offset, cols)
        coords[first + offset] = first, first + row, first + col
    # The closing marker and all subsequent text, including a token decoded
    # from cache, continue one step beyond the largest image coordinate.
    coords[slots.stop:] -= count - max(rows, cols)
    return slots, coords


class Still:
    """A checked image span and the visual states projected into text width."""

    def __init__(self, slots, coords, features):
        self.slots = slots
        self.coords = coords
        self.merged = features["merged"]
        self.deepstack = features["deepstack"]
        shape = (slots.stop - slots.start, text.WIDTH)
        for array, dims in ((self.merged, shape), (self.deepstack, (3, *shape))):
            text.require(array.shape == dims and array.dtype == np.float64
                         and np.isfinite(array).all(), "bad projected feature rows")

    def pair_positions(self):
        # 64 split-half pairs use 24 time, 20 row and 20 column frequencies.
        # The 20 complete triplets are followed by four time-only pairs.
        axes = np.array([0, 1, 2] * 20 + [0] * 4)
        return self.coords[:, axes]

    def replace_embeddings(self, hidden):
        hidden[self.slots] = self.merged

    def after_block(self, layer, hidden):
        # The three early vision taps augment the residual *after* text
        # attention and the feed-forward network for blocks zero through two.
        if layer < len(self.deepstack):
            hidden[self.slots] += self.deepstack[layer]


def forward(language, projector, tokens, rgb):
    side = vision.PATCH * vision.MERGE
    slots, coords = layout(tokens, rgb.shape[0] // side, rgb.shape[1] // side)
    meta, tensors = text.read_index(language)
    text.check_index(language, meta, tensors)
    features = vision.forward(vision.Weights(projector), rgb)
    image = Still(slots, coords, features)
    result = text.forward(language, meta, tensors, tokens, image=image)
    result["position_ids"] = coords
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", type=Path)
    parser.add_argument("projector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixture", choices=FIXTURES, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    args = parser.parse_args()
    text.require(not args.output.exists(), "choose a new output file")
    with args.language.open("rb") as language, args.projector.open("rb") as projector, \
            np.errstate(over="raise", invalid="raise", divide="raise"):
        result = forward(language, projector, args.tokens, fixture(args.fixture))
    with args.output.open("xb") as output:
        np.savez(output, **result)
    logits = result["logits"]
    for rank, token in enumerate(np.argsort(-logits, kind="stable")[:5], 1):
        print(f"{rank}: token {int(token):6d} logit {logits[token]:.10f}")


if __name__ == "__main__":
    main()
