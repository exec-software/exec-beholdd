"""Synthetic binary fixtures for the offline CPU score comparator."""

from contextlib import redirect_stderr
import io
import math
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import compare_native_text as tool
else:
    import compare_native_text as tool


WIDTH = {b"PHI4v001": 100352, b"P4MNv001": 200064, b"Q3CNv001": 151936, b"NH4Bv001": 131072}


def fixture(magic=b"P4MNv001", *, context=16384, prompt=(1, 2), choices=(3,)):
    width = WIDTH[magic]
    data = bytearray(magic)
    if magic == b"PHI4v001":
        data += struct.pack("<I", context)
    if magic == b"NH4Bv001":
        data += struct.pack("<II", len(prompt), width)
        choices = [None] * len(prompt)
    else:
        data += struct.pack("<III", len(prompt), len(choices), width)
    for token in prompt:
        data += struct.pack("<I", token)
    for choice in choices:
        if choice is not None:
            data += struct.pack("<I", choice)
        start = len(data)
        data += bytes(width * 4)
        if choice is not None and choice < width:
            struct.pack_into("<f", data, start + 4 * choice, 4.0)
    return data


class NativeTextComparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.reference = Path(tmp.name) / "reference"
        self.candidate = Path(tmp.name) / "candidate"

    def compare(self, a, b, *, atol=0, rtol=0):
        self.reference.write_bytes(a)
        self.candidate.write_bytes(b)
        return tool.compare(self.reference, self.candidate, atol=atol, rtol=rtol)

    def test_refuses_the_same_capture_through_an_alias(self):
        self.reference.write_bytes(fixture())
        self.candidate.hardlink_to(self.reference)
        with self.assertRaisesRegex(ValueError, "distinct capture files"):
            tool.compare(self.reference, self.candidate, atol=0, rtol=0)

    def test_all_layouts_and_final_stops(self):
        for magic, stop in [(b"PHI4v001", 100257), (b"P4MNv001", 200020),
                            (b"Q3CNv001", 151663), (b"NH4Bv001", None)]:
            with self.subTest(magic=magic):
                data = fixture(magic, choices=(3, stop))
                self.assertIn("rows=2", self.compare(data, data))

    def test_rejects_mismatched_headers_even_when_identical_shape(self):
        for other, field in [
            (fixture(b"Q3CNv001"), "magic"),
            (fixture(prompt=(1, 8)), "prompt"),
            (fixture(choices=(3, 4)), "rows"),
        ]:
            with self.assertRaisesRegex(ValueError, f"different {field}"):
                self.compare(fixture(), other)
        with self.assertRaisesRegex(ValueError, "different context"):
            self.compare(fixture(b"PHI4v001"), fixture(b"PHI4v001", context=32768))

    def test_exact_sizes_and_bounded_counts(self):
        data = fixture()
        for invalid in [data[:6], data[:-1], data + b"x", fixture(b"PHI4v001", context=0),
                        fixture(prompt=(200064,)), fixture(choices=(200064,))]:
            with self.assertRaises(ValueError):
                self.compare(data, invalid)
        for offset, value in [(8, 0), (8, 17), (12, 0), (12, 5), (16, 1), (16, 0xffffffff)]:
            other = data.copy()
            struct.pack_into("<I", other, offset, value)
            with self.assertRaises(ValueError):
                self.compare(other, other)

    def test_bad_choices_and_nonterminal_stops(self):
        tied = fixture(choices=(3,))
        struct.pack_into("<f", tied, 32, 4.0)  # Token 0 wins a tie with token 3.
        with self.assertRaisesRegex(ValueError, "greedy argmax 0"):
            self.compare(tied, tied)
        for stop in (151645, 151643, 151662, 151663, 151664):
            data = fixture(b"Q3CNv001", choices=(stop, 7))
            with self.assertRaisesRegex(ValueError, "rows after stop"):
                self.compare(data, data)
        with self.assertRaisesRegex(ValueError, "first chosen ID mismatch: position 1"):
            self.compare(fixture(), fixture(choices=(199999,)), atol=10)

    def test_reference_relative_tolerance_and_worst_late_error(self):
        ref = fixture(b"NH4Bv001")
        got = ref.copy()
        struct.pack_into("<f", ref, len(ref) - 4, -1.0)
        struct.pack_into("<f", got, 24 + 4 * 7, 0.25)
        struct.pack_into("<f", got, len(got) - 4, -2.0)
        # Absolute + relative exactly equals the error on the last score.
        self.assertIn("outside_tolerance=0", self.compare(ref, got, atol=0.25, rtol=0.75))
        with self.assertRaises(ValueError) as failure:
            self.compare(ref, got, atol=0.25, rtol=0.5)
        report = str(failure.exception)
        self.assertIn("first score difference: position 0, token 7", report)
        self.assertIn("first score outside tolerance: position 1, token 131071", report)
        self.assertIn("max_abs=1 at position 1, token 131071", report)
        self.assertIn("max_rel=inf at position 0, token 7", report)

    def test_nonfinite_scores_invalid_tolerances_and_irregular_input(self):
        ref = fixture(b"PHI4v001", choices=(3, 4))
        for value in (math.nan, math.inf, -math.inf):
            bad = ref.copy()
            struct.pack_into("<f", bad, len(bad) - 4, value)
            with self.assertRaisesRegex(ValueError, "non-finite score at position 2, token 100351"):
                self.compare(bad, ref)
        for value in (-1, math.nan, math.inf, -math.inf):
            for kwargs in ({"atol": value, "rtol": 0}, {"atol": 0, "rtol": value}):
                with self.assertRaisesRegex(ValueError, "nonnegative and finite"):
                    tool.compare(self.reference, self.candidate, **kwargs)
        with self.assertRaisesRegex(ValueError, "regular file"):
            tool.compare(self.reference.parent, self.candidate, atol=0, rtol=0)
        for option in ("--atol", "--rtol"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                tool.main(["ref", "got", option, "0"])


if __name__ == "__main__":
    unittest.main()
