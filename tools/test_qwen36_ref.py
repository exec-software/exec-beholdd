"""Small, checkpoint-free tests for the Qwen3.6 CPU trace oracle."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

if __package__:
    from . import qwen36_compare as compare, qwen36_ref as ref
else:
    import qwen36_compare as compare, qwen36_ref as ref


class Qwen36Reference(unittest.TestCase):
    def test_selected_expert_reads_only_its_signed_q8_blocks(self):
        checkpoint = Mock()
        checkpoint.tensors = {"x": ref.hybrid.Tensor(ref.Q8, (32, 2, 256), 500)}
        checkpoint.read.return_value = (struct.pack("<e", 0.5) + bytes([255] * 32) +
                                        struct.pack("<e", -2) + bytes([3] * 32))
        x = np.ones((1, 32))
        layer = ref.Layer(checkpoint, "")
        np.testing.assert_array_equal(layer.project("x", x, 255), [[-16, -192]])
        checkpoint.read.assert_called_once_with(500 + 255 * 68, 68)
        for expert in (-1, 256, None):
            with self.assertRaises(ValueError):
                layer.project("x", x, expert)
        with self.assertRaisesRegex(ValueError, "partial"):
            ref.q8(checkpoint.read.return_value[:-1])

    def test_independent_byte_decoder(self):
        self.assertEqual(ref.decode_piece("ĠHiĊ", 1), b" Hi\n")
        self.assertEqual(ref.decode_piece("<|im_end|>", 3), b"<|im_end|>")
        self.assertEqual(ref.decode_piece("<0xFF>", 6), b"\xff")
        self.assertEqual(ref.decode_piece("unused", 5), b"")

    def test_router_is_stable_and_normalizes_only_selected_mass(self):
        values = np.zeros((2, 256))
        values[0, 254] = np.log(2)
        values[1, 10] = 800
        ids, weights = ref.routes(values)
        np.testing.assert_array_equal(ids[0], [254, 0, 1, 2, 3, 4, 5, 6])
        np.testing.assert_allclose(weights[0], np.array([2, 1, 1, 1, 1, 1, 1, 1]) / 9)
        self.assertEqual(weights[1, 0], 1)
        values[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ref.routes(values)

    def test_bf16_rows_and_three_rotary_axes(self):
        w = ref.vision.Projector.__new__(ref.vision.Projector)
        w.index = {"m": (3, np.dtype("<u2"), 2, 2)}
        w.source = io.BytesIO(b"hdr" + struct.pack("<4H", 0, 0, 0x3FC0, 0xC020))
        np.testing.assert_array_equal(w.tile("m", 1), [[1.5, -2.5]])
        with self.assertRaisesRegex(ValueError, "invalid BF16 tile"):
            w.tile("m", 2)
        x = np.zeros((7, 1, 256))
        x[..., :3] = 1
        x[..., 64:] = 3
        y = ref.vision.rotate(x)
        freq = 1e7 ** (-np.arange(3) / 32)
        for pos, coords in ((2, [1, 1, 2]), (3, [1, 2, 1]), (6, [4, 4, 4])):
            np.testing.assert_allclose(y[pos, 0, 32:35], np.sin(freq * coords))
        np.testing.assert_array_equal(y[..., 64:], x[..., 64:])

    def test_encoder_capture_checks_each_visual_residual_even_if_merger_matches(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "capture"
            with path.open("wb") as file:
                file.write(b"BHDQ36E1")
                np.ones((27, 16, 1152), dtype="<f4").tofile(file)
                np.ones((4, 2048), dtype="<f4").tofile(file)
            native = compare.capture(path)
            oracle = {k: v.astype(float) for k, v in native.items()}
            compare.check(oracle, native)
            native["encoder"][26, 15, -1] = 0
            with self.assertRaisesRegex(ValueError, "relative error for encoder"):
                compare.check(oracle, native)

    def test_trace_rejects_truncation_trailing_data_and_changed_results(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "capture"
            prefix = struct.pack("<8sIII", b"BHDQ36V1", 2, 9419, 0)
            path.write_bytes(prefix)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                compare.capture(path)
            with path.open("ab") as file:
                np.tile(np.arange(8, dtype="<u4"), (2, 40, 1)).tofile(file)
                np.ones((2, 40, 2048), dtype="<f4").tofile(file)
                np.ones((2, 248320), dtype="<f4").tofile(file)
                file.write(struct.pack("<I1s", 1, b"!") * 2)
            native = compare.capture(path)
            oracle = {k: v.astype(float if v.dtype.kind == "f" else int)
                      for k, v in native.items()}
            compare.check(oracle, native)
            for key in native:
                changed = native[key].copy()
                changed.flat[1] += 1
                with self.assertRaises(ValueError, msg=key):
                    compare.check(oracle, {**native, key: changed})
            with path.open("ab") as file:
                file.write(b"x")
            with self.assertRaisesRegex(ValueError, "trailing"):
                compare.capture(path)


if __name__ == "__main__":
    unittest.main()
