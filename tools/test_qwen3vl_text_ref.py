"""Hardware-free checks for the small numerical reference and score comparison."""

from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import compare_logits as capture, compare_qwen3vl as comparison, qwen3vl_text_ref as ref
else:
    import compare_logits as capture
    import compare_qwen3vl as comparison
    import qwen3vl_text_ref as ref

import numpy as np


class TextReference(unittest.TestCase):
    def test_q4_and_q5_scale_planes_and_minima(self):
        for kind in [ref.Q4_K, ref.Q5_K]:
            block = bytearray(ref.BLOCK_BYTES[kind])
            struct.pack_into("<ee", block, 0, 0.5, 0.25)
            # Group six takes its scale high bits from byte 6 and offset high bits from 10.
            block[6], block[10], block[14] = 0x80, 0x40, 0x73
            block[-32 + 5] = 0xA9
            block[16 + 5] |= (1 << 6) if kind == ref.Q5_K else 0
            values = ref.decode(block * 2, kind).reshape(2, 8, 32)
            q = 25 if kind == ref.Q5_K else 9
            self.assertTrue(np.all(values[:, 6, 5] == 0.5 * 35 * q - 0.25 * 23))
            self.assertTrue(np.all(values[:, 6, 6] == -0.25 * 23))
            self.assertTrue(np.all(values[:, 7] == 0))

    def test_q6_high_bits_follow_the_low_plane_for_each_half(self):
        block = bytearray(ref.BLOCK_BYTES[ref.Q6_K])
        struct.pack_into("<e", block, 208, 0.5)
        block[64 + 32 + 13] = 0x74
        block[128 + 32 + 13] = 0b11001000
        block[192 + 10] = 2
        block[192 + 14] = 253
        rows = ref.decode(block, ref.Q6_K).reshape(2, 4, 32)
        self.assertEqual(rows[1, 1, 13], 4)
        self.assertEqual(rows[1, 3, 13], -1.5 * (48 + 7 - 32))
        self.assertTrue(np.all(rows[0] == 0))

    def test_iq4_signed_scale_and_nonlinear_levels(self):
        block = bytearray(ref.BLOCK_BYTES[ref.IQ4_XS])
        struct.pack_into("<eH", block, 0, 0.25, 3 << 10)
        block[6] = 0x41
        block[8 + 5 * 16 + 3] = 0xF0
        values = ref.decode(block, ref.IQ4_XS).reshape(8, 32)
        self.assertEqual(values[4, 0], 0.25 * (-31) * (-127))
        self.assertEqual(values[5, 3], 0.25 * 20 * (-127))
        self.assertEqual(values[5, 19], 0.25 * 20 * 113)

    def test_cached_row_needs_matching_full_prefix_and_all_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, second, artifact = root / "one.npz", root / "two.npz", root / "steps.bin"
            scores = np.linspace(-1, 1, ref.VOCAB, dtype="<f4")
            prompt, generated = (9707, 0), (ref.VOCAB - 1, 0)
            body = struct.pack("<IIII", *prompt, *generated) + scores.tobytes() + (-scores).tobytes()
            header = capture.HEADER.pack(capture.MAGIC, capture.VERSION, capture.HEADER_LEN, 1,
                                         2, 2, ref.VOCAB, ref.VOCAB * 2, len(body), 0)
            footer = capture.FOOTER.pack(len(header) + len(body) + capture.FOOTER_LEN,
                                         capture.FOOTER_MAGIC)
            artifact.write_bytes(header + body + footer)
            values = scores.astype(np.float64)
            np.savez(first, token_ids=prompt, logits=values)
            np.savez(second, token_ids=prompt + generated[:1], logits=-values)
            comparison.compare(first, artifact, second)
            with self.assertRaisesRegex(ValueError, "each generated token"):
                comparison.compare(first, artifact)
            with self.assertRaisesRegex(ValueError, "identical prompt"):
                comparison.compare(first, artifact, first)
            values[100] += 0.1
            np.savez(second, token_ids=prompt + generated[:1], logits=-values)
            with self.assertRaisesRegex(ValueError, "acceptance limits"):
                comparison.compare(first, artifact, second)

    def test_full_score_validation_rejects_wrong_prompt_and_nonwinning_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            artifact, oracle = Path(temp) / "scores.bin", Path(temp) / "reference.npz"
            scores = np.linspace(-2.0, 2.0, ref.VOCAB, dtype="<f4")
            body = struct.pack("<III", 9707, 0, ref.VOCAB - 1) + scores.tobytes()
            header = capture.HEADER.pack(capture.MAGIC, capture.VERSION, capture.HEADER_LEN, 1,
                                         2, 1, ref.VOCAB, ref.VOCAB, len(body), 0)
            footer = capture.FOOTER.pack(len(header) + len(body) + capture.FOOTER_LEN,
                                         capture.FOOTER_MAGIC)
            artifact.write_bytes(header + body + footer)
            result = scores.astype(np.float64)
            np.savez(oracle, token_ids=[9707, 0], logits=result)
            comparison.compare(oracle, artifact)
            np.savez(oracle, token_ids=[9707, 1], logits=result)
            with self.assertRaisesRegex(ValueError, "identical prompt"):
                comparison.compare(oracle, artifact)
            result[10] += 0.05
            np.savez(oracle, token_ids=[9707, 0], logits=result)
            with self.assertRaisesRegex(ValueError, "acceptance limits"):
                comparison.compare(oracle, artifact)


if __name__ == "__main__":
    unittest.main()
