"""Hardware-free checks for the single-image Qwen3-VL reference."""

import io
import unittest
from unittest.mock import patch

if __package__:
    from . import qwen3vl_multimodal_ref as mm
else:
    import qwen3vl_multimodal_ref as mm

import numpy as np


class ImageConditioning(unittest.TestCase):
    def test_rectangular_layout_and_interleaved_frequency_axes(self):
        prompt = [9707, mm.START] + [mm.IMAGE] * 6 + [mm.END, 0, 100]
        slots, coords = mm.layout(prompt, 2, 3)
        self.assertEqual(slots, slice(2, 8))
        np.testing.assert_array_equal(coords, [
            [0, 0, 0], [1, 1, 1],
            [2, 2, 2], [2, 2, 3], [2, 2, 4],
            [2, 3, 2], [2, 3, 3], [2, 3, 4],
            [5, 5, 5], [6, 6, 6], [7, 7, 7],
        ])
        image = mm.Still(slots, coords, {"merged": np.zeros((6, 4096)),
                                         "deepstack": np.zeros((3, 6, 4096))})
        positions = image.pair_positions()
        self.assertEqual(positions.shape, (11, 64))
        np.testing.assert_array_equal(positions[7, :60].reshape(20, 3),
                                      np.tile([2, 3, 4], (20, 1)))
        np.testing.assert_array_equal(positions[7, 60:], [2, 2, 2, 2])
        self.assertTrue((positions[8] == 5).all())
        # The same number of placeholders in a taller grid also resumes at 5.
        _, tall = mm.layout(prompt, 3, 2)
        np.testing.assert_array_equal(tall[7:9], [[2, 4, 3], [5, 5, 5]])

    def test_reject_unpaired_discontinuous_and_unexpected_visual_controls(self):
        valid = [mm.START, mm.IMAGE, mm.END]
        for tokens in ([], valid * 2, valid[1:], valid[:-1], [mm.START, mm.IMAGE, 0, mm.END],
                       [mm.START, 151654, mm.END], [mm.START, 151656, mm.END],
                       valid + [-1], valid + [mm.text.VOCAB], valid + [1] * 62):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                mm.layout(tokens, 1, 1)
        with self.assertRaisesRegex(ValueError, "visual controls"):
            mm.layout(valid, 2, 2)

    def test_each_feature_row_changes_only_its_own_image_slot(self):
        slots, coords = mm.layout([mm.START, mm.IMAGE, mm.IMAGE, mm.END, 1], 1, 2)
        rows = np.repeat([[8.0], [9.0]], 4096, axis=1)
        taps = np.stack([rows * scale for scale in (1, 10, 100)])
        features = {"merged": rows, "deepstack": taps}
        image = mm.Still(slots, coords, features)
        x = np.ones((5, 4096))
        image.replace_embeddings(x)
        for index, value in enumerate((1, 2, 12, 112, 112)):
            np.testing.assert_array_equal(x[slots], rows * value)
            self.assertTrue((x[[0, 3, 4]] == 1).all())
            image.after_block(index, x)
        with self.assertRaisesRegex(ValueError, "bad projected"):
            mm.Still(slots, coords, dict(features, merged=rows[:1]))
        taps[1, 0, 11] = np.nan
        with self.assertRaisesRegex(ValueError, "bad projected"):
            mm.Still(slots, coords, features)

    def test_non_square_patch_order_and_bilinear_positions(self):
        vision = mm.vision
        rgb = mm.fixture("wide")
        self.assertEqual(rgb.shape, (64, 96, 3))
        patches = vision.image_patches(rgb)
        coords = vision.patch_coordinates(4, 6)
        expected = [(by + dy, bx + dx) for by in (0, 2) for bx in (0, 2, 4)
                    for dy in (0, 1) for dx in (0, 1)]
        np.testing.assert_array_equal(coords, expected)
        for index, (y, x) in enumerate(expected):
            patch = rgb[16 * y:16 * y + 16, 16 * x:16 * x + 16]
            np.testing.assert_allclose(patches[index].reshape(3, 16, 16),
                                       patch.transpose(2, 0, 1) / 127.5 - 1)

        class Grid:
            def tile(self, name, index):
                y, x = divmod(index, 48)
                return np.array([[y, x, y * x]], dtype=np.float64)

        samples = vision.positions(Grid(), 4, 6, coords)
        for i, (y, x) in enumerate(expected):
            sy, sx = y * 47 / 3, x * 47 / 5
            np.testing.assert_allclose(samples[i], [sy, sx, sy * sx])

    def test_fixture_pixels_and_normalization(self):
        pixels = mm.fixture("pattern").reshape(-1)
        self.assertEqual(len(pixels), 64 * 64 * 3)
        for i in (0, 11, 1023, len(pixels) - 1):
            self.assertEqual(pixels[i], (i * 37 + i // 11 + 13) % 256)
        for color, channels in (("red", [1., -1., -1.]), ("blue", [-1., -1., 1.])):
            rows = mm.vision.image_patches(mm.fixture(color)).reshape(4, 3, 256)
            np.testing.assert_array_equal(rows, np.broadcast_to(np.array(channels)[:, None], rows.shape))
        for shape in ((32, 16, 3), (17, 32, 3), (160, 32, 3), (32, 32, 4)):
            with self.assertRaises(ValueError):
                mm.vision.image_patches(np.zeros(shape, dtype=np.uint8))

    def test_decoder_applies_taps_after_the_complete_residual_block(self):
        # Identity SwiGLU projections and zero attention isolate each residual.
        # Signed taps would change the nonlinear output if injected at block entry.
        width = 128
        store = io.BytesIO()
        tensors = {}

        def save(name, value):
            tensors[name] = (value.shape[::-1], mm.text.F32, store.tell())
            store.write(value.astype("<f4").tobytes())

        save("token_embd.weight", np.ones((3, width)))
        save("output_norm.weight", np.ones(width))
        save("output.weight", np.eye(width))
        for index in range(4):
            prefix = f"blk.{index}."
            for name in ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"):
                save(prefix + name + ".weight", np.ones(width))
            for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
                save(prefix + name + ".weight", np.zeros((width, width)))
            for name in ("ffn_gate", "ffn_up", "ffn_down"):
                save(prefix + name + ".weight", np.eye(width))

        epsilon = 1e-6
        meta = {"qwen3vl.attention.layer_norm_rms_epsilon": epsilon,
                "qwen3vl.rope.freq_base": 5e6}
        # Put a projected row last to inspect the reference's layer captures
        # directly. The actual CLI separately enforces image delimiters.
        features = {"merged": np.full((1, width), 2.0),
                    "deepstack": np.stack([np.full((1, width), v) for v in (-4., 2., -3.)])}
        with patch.multiple(mm.text, LAYERS=4, HEADS=1, KV_HEADS=1, WIDTH=width):
            image = mm.Still(slice(2, 3), np.zeros((3, 3)), features)
            result = mm.text.forward(store, meta, tensors, [0, 1, 2], image=image)
        value = 2.0
        for index, increment in enumerate((-4., 2., -3., 0.)):
            normalized = value / np.sqrt(value ** 2 + epsilon)
            value += normalized ** 2 / (1 + np.exp(-normalized)) + increment
            np.testing.assert_allclose(result["layer_hidden"][index], value, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
