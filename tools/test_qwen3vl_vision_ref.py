"""Small synthetic checks for the independent Qwen3-VL still-image oracle."""

import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import qwen3vl_vision_ref as ref
    from . import compare_qwen3vl_vision as comparison
else:
    import qwen3vl_vision_ref as ref
    import compare_qwen3vl_vision as comparison

import numpy as np


class VisionReference(unittest.TestCase):
    def test_projector_manifest_and_tiled_half_precision_rows(self):
        tensors = ref.manifest()
        self.assertEqual(len(tensors), 352)
        self.assertEqual(sum(ref.DTYPE[k].itemsize * math.prod(d) for k, d in tensors.values()),
                         1_159_009_216)
        matrix = np.array([[1, -2], [0.5, 3], [4, -0.25]], dtype="<f2")
        weights = ref.Weights.__new__(ref.Weights)
        weights.source = io.BytesIO(b"head" + matrix.tobytes())
        weights.index = {"matrix": (4, matrix.dtype, 3, 2)}
        with patch.object(ref, "TILE", 4):
            x = np.array([[2., -1.], [-3., 4.]])
            np.testing.assert_array_equal(weights.project("matrix", x), x @ matrix.astype(float).T)
            with self.assertRaisesRegex(ValueError, "invalid tile"):
                weights.tile("matrix", 0, 3)
            weights.source.truncate(15)
            with self.assertRaisesRegex(ValueError, "short read"):
                weights.project("matrix", x)

    def test_rgb8_planar_patch_order(self):
        patches = ref.image_patches()
        self.assertEqual(patches.shape, (4, 768))
        for p, (y, x) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16))):
            for c in range(3):
                for dy, dx in ((0, 0), (3, 7), (15, 15)):
                    i = ((y + dy) * 32 + x + dx) * 3 + c
                    byte = (i * 37 + i // 11 + 13) % 256
                    self.assertAlmostEqual(patches[p, c * 256 + dy * 16 + dx], 2 * byte / 255 - 1)

    def test_axial_split_half_rotation_and_noncausal_attention(self):
        factors = ref.rotary_factors()
        x = np.zeros((4, 1, 72))
        x[:, :, [0, 9, 18]] = 1
        y = ref.rotate(x, *factors)
        np.testing.assert_allclose(y[:, 0, 36], [0, 0, math.sin(1), math.sin(1)])
        np.testing.assert_allclose(y[:, 0, 45], [0, 0, math.sin(0.01), math.sin(0.01)])
        np.testing.assert_allclose(y[:, 0, 54], [0, math.sin(1), 0, math.sin(1)])
        qkv = np.zeros((4, 3 * 1152))
        qkv[-1, -1] = 12
        result = ref.attention(qkv, factors)
        np.testing.assert_array_equal(result[:, -1], [3, 3, 3, 3])
        self.assertFalse(result[:, :-1].any())

    def test_encoder_and_merger_use_distinct_gelu_functions(self):
        x = np.array([1.0])
        self.assertAlmostEqual(ref.encoder_gelu(x)[0], 0.8411919906082768, places=14)
        self.assertAlmostEqual(ref.merger_gelu(x)[0], 0.8413447460685429, places=14)

    def test_post_block_taps_and_merger_normalization_order(self):
        # Every encoder block contributes 2 via attention and 3 via the MLP.
        # Keep a copy of each merger input before subsequent residual updates.
        inputs = {}

        class Synthetic:
            def project(self, name, pixels):
                return np.full((4, 1152), {"v.patch_embd.weight": 1.,
                                          "v.patch_embd.weight.1": 2.}[name])

            def tile(self, name, first=0):
                value = {"v.patch_embd.bias": 4, "v.position_embd.weight": first}[name]
                return np.full((1, 1152), value, dtype=np.float64)

            def norm(self, name, x):
                if not name.startswith("v.blk."):
                    inputs[name] = x.copy()
                return x

            def linear(self, name, x):
                if name.endswith("attn_qkv"):
                    return np.zeros((4, 3456))
                if name.endswith("attn_out"):
                    return np.full((4, 1152), 2.)
                if name.endswith("ffn_up"):
                    return np.zeros((4, 4304))
                if name.endswith("ffn_down"):
                    return np.full((4, 1152), 3.)
                if name.endswith("fc1") or name == "mm.0":
                    return x
                return x[:, :4096]

        result = ref.forward(Synthetic())
        self.assertEqual(result["merged"].shape, (1, 4096))
        self.assertEqual(result["deepstack"].shape, (3, 1, 4096))
        start = np.array([0, 47, 2256, 2303]) + 7
        for index, layer in enumerate([8, 16, 24]):
            value = inputs[f"v.deepstack.{layer}.norm"]
            self.assertEqual(value.shape, (1, 4608))
            np.testing.assert_array_equal(value[0, ::1152], start + (layer + 1) * 5)
            self.assertEqual(result["deepstack"][index, 0, 0], 7 + (layer + 1) * 5)
        self.assertEqual(inputs["v.post_ln"].shape, (4, 1152))
        np.testing.assert_array_equal(inputs["v.post_ln"][:, 0], start + 27 * 5)

    def test_comparison_checks_every_merger_and_rejects_nonfinite_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            oracle = Path(directory) / "reference.npz"
            artifact = Path(directory) / "capture.json"
            merged = np.linspace(0.5, 1.5, 4096).reshape(1, 4096)
            stack = np.stack([merged, -merged, 2 * merged])
            np.savez(oracle, merged=merged, deepstack=stack)
            capture = {"merged": merged[0].astype(np.float32).tolist(),
                       "deepstack": stack[:, 0].astype(np.float32).tolist()}
            artifact.write_text(json.dumps(capture))
            comparison.compare(oracle, artifact)

            for index, row in enumerate([*capture["deepstack"], capture["merged"]]):
                with self.subTest(row=index):
                    original = row[-1]
                    row[-1] += 1.0
                    artifact.write_text(json.dumps(capture))
                    with self.assertRaisesRegex(ValueError, "acceptance limits"):
                        comparison.compare(oracle, artifact)
                    row[-1] = original

            capture["deepstack"][2][0] = math.nan
            artifact.write_text(json.dumps(capture))
            with self.assertRaisesRegex(ValueError, "bad deepstack"):
                comparison.compare(oracle, artifact)
            capture["deepstack"][2][0] = float(stack[2, 0, 0])
            artifact.write_text(json.dumps(capture))
            merged[0, 2] = math.nan
            np.savez(oracle, merged=merged, deepstack=stack)
            with self.assertRaisesRegex(ValueError, "bad merged"):
                comparison.compare(oracle, artifact)


if __name__ == "__main__":
    unittest.main()
