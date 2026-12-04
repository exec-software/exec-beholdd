"""Hardware-free audio request/export tests; no model downloads or network."""
import tempfile
from pathlib import Path
import unittest
import wave
import numpy as np
from audio_worker import MODELS, export_wav, parse_request


class AudioContractTests(unittest.TestCase):
    def test_each_kind_keeps_its_own_parameters(self):
        for kind, model in MODELS.items():
            parsed, _ = parse_request({"kind": kind, "model": model, "prompt": " test "})
            self.assertEqual(parsed["kind"], kind)
            self.assertEqual(parsed["prompt"], "test")
        for kind, extra in [("music", {"seconds": 9}), ("effects", {"lyrics": "sing"}), ("speech", {"seconds": 10}), ("music", {"steps": True}), ("speech", {"voice": "../../secret"}), ("effects", {"seconds": float("nan")})]:
            with self.assertRaises(ValueError):
                parse_request({"kind": kind, "model": MODELS[kind], "prompt": "test", **extra})

    def test_fractional_tempo_survives(self):
        parsed, _ = parse_request({"kind":"music", "model":MODELS["music"], "prompt":"jazz", "bpm":120.5})
        self.assertEqual(parsed["bpm"], 120.5)

    def test_real_pcm_export_and_invalid_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            data = np.sin(np.arange(48000) * 0.1).astype(np.float32)[None, :]
            output = export_wav(data, 48000, path)
            self.assertEqual(output["seconds"], 1)
            with wave.open(str(path), "rb") as stream:
                self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()), (1, 2, 48000, 48000))
            for invalid in [np.zeros((1, 100)), np.full((1, 100), 1e-10), np.full((1, 100), float("nan")), np.ones((3, 100)), np.ones((1, 0))]:
                with self.assertRaises(RuntimeError):
                    export_wav(invalid, 48000, path)


if __name__ == "__main__":
    unittest.main()
