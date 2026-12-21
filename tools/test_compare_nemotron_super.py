"""Checkpoint-free fixtures for the Super trace comparator."""

from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import compare_nemotron_super as tool
else:
    import compare_nemotron_super as tool


EXPERT_LAYERS = {
    1, 3, 5, 8, 10, 12, 14, 17, 19, 21, 23, 26, 28, 30, 32, 34, 37, 39, 41, 43,
    45, 48, 50, 52, 54, 56, 59, 61, 63, 65, 67, 70, 72, 74, 76, 79, 81, 83, 85, 87,
}


def trace(prompt=(100,), choices=(9,), steps=1):
    data = bytearray(b"NHSUv00116410500b9bdc62081c34cc2dff52471e001f970")
    data += struct.pack("<5I", len(prompt), steps, 88, 4096, 131072)
    data += struct.pack(f"<{len(prompt)}I", *prompt)
    # A prefix may favor a stop before the first sampled position.
    rows = (11,) * (len(prompt) - 1) + choices
    for pos, winner in enumerate(rows):
        for layer in range(88):
            ids = range(490, 512) if layer in EXPERT_LAYERS else ()
            data += struct.pack("<4s3I", b"BLK1", pos, layer, len(ids))
            data += struct.pack(f"<{len(ids)}I", *ids)
            data += struct.pack("<f", 2.0) + bytes(4095 * 4)
        data += struct.pack("<4sI", b"LOG1", pos)
        logits = bytearray(131072 * 4)
        struct.pack_into("<f", logits, winner * 4, 1.0)
        data += logits
    stop = choices[-1] if choices[-1] in (2, 11) else 0xFFFFFFFF
    content = choices if stop == 0xFFFFFFFF else choices[:-1]
    data += struct.pack("<4s3I", b"DONE", len(rows), len(content), stop)
    data += struct.pack(f"<{len(content)}I", *content)
    return data


class SuperComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ref = Path(tmp.name) / "reference"
        self.got = Path(tmp.name) / "candidate"

    def check(self, data, other=None, *, atol=0, rtol=0):
        self.ref.write_bytes(data)
        self.got.write_bytes(data if other is None else other)
        return tool.compare(self.ref, self.got, atol=atol, rtol=rtol)

    def test_cached_decode_stop_and_step_limit(self):
        self.assertIn("positions=3", self.check(trace((20, 21), (8, 2), 4)))
        self.assertIn("positions=1", self.check(trace(choices=(11,), steps=4)))
        self.assertIn("positions=2", self.check(trace(choices=(7, 8), steps=2)))

    def test_asymmetric_tolerance_and_last_coordinate(self):
        data = trace()
        other = data.copy()
        struct.pack_into("<f", other, 72 + 16, 1.0)
        self.check(data, other, rtol=0.5)
        with self.assertRaisesRegex(ValueError, r"layer 0 hidden\[0\]"):
            self.check(other, data, rtol=0.5)
        struct.pack_into("<f", other, data.index(b"LOG1") - 4, 0.25)
        with self.assertRaisesRegex(ValueError, r"layer 87 hidden\[4095\]"):
            self.check(data, other, rtol=0.5)
        self.check(data, other, rtol=0.5, atol=0.25)

    def test_greedy_tie_break_and_last_logit(self):
        data = trace()
        row = data.index(b"LOG1") + 8
        other = data.copy()
        struct.pack_into("<f", other, row + 8 * 4, 1.0)
        with self.assertRaisesRegex(ValueError, "greedy ID mismatch"):
            self.check(data, other, atol=1)
        for value in (-0.01, float("nan"), float("inf")):
            other = data.copy()
            struct.pack_into("<f", other, row + 131071 * 4, value)
            with self.assertRaisesRegex(ValueError, r"logit\[131071\]"):
                self.check(data, other)

    def test_even_identical_corruption_fails(self):
        data = trace()
        first = 72
        second = first + 16 + 4096 * 4
        footer = data.index(b"DONE")
        for offset, value in (
            (0, 0), (8, 0), (48, 17), (52, 5), (56, 87), (68, 131072),
            (first + 4, 1), (first + 8, 1), (first + 12, 22), (first + 16, 0x7F800000),
            (second + 12, 0), (second + 16, 512), (second + 16, 491),
            (data.index(b"LOG1") + 4, 1), (footer + 4, 2), (footer + 8, 0xFFFFFFFF),
            (footer + 12, 11), (footer + 16, 7),
        ):
            bad = data.copy()
            struct.pack_into("<I", bad, offset, value)
            with self.subTest(offset=offset, value=value), self.assertRaises(ValueError):
                self.check(bad)
        for bad in (data[:-1], data + b"x"):
            with self.assertRaises(ValueError):
                self.check(bad)

    def test_matching_prompt_and_ordered_routes_required(self):
        data = trace()
        with self.assertRaisesRegex(ValueError, "prompt"):
            self.check(data, trace(prompt=(101,)))
        other = data.copy()
        struct.pack_into("<II", other, 72 + 16 + 4096 * 4 + 16, 491, 490)
        with self.assertRaisesRegex(ValueError, "layer 1 ordered expert"):
            self.check(data, other)

    def test_refuse_oversized_nonregular_and_unsafe_tolerances(self):
        self.ref.touch()
        with self.assertRaisesRegex(ValueError, "distinct"):
            tool.compare(self.ref, self.ref, atol=0, rtol=0)
        with self.ref.open("wb") as stream:
            stream.truncate(tool.MAX_BYTES + 1)
        for path in (self.ref, self.ref.parent):
            with self.assertRaisesRegex(ValueError, "regular trace"):
                tool.compare(path, self.got, atol=0, rtol=0)
        for bad in (-1, float("inf"), float("nan")):
            for atol, rtol in ((bad, 0), (0, bad)):
                with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                    tool.compare(self.ref, self.got, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
