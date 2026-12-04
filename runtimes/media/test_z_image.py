"""Image worker contracts require no GPU, PyTorch import, or downloaded checkpoint."""

import io
import json
from pathlib import Path
import tempfile
import unittest

from worker import serve
from z_image import parse_request, sampling_progress


class ImageTests(unittest.TestCase):
    def test_defaults(self):
        settings, notes = parse_request({"prompt": " coast "})
        self.assertEqual(settings, {"prompt": "coast", "width": 1024, "height": 1024, "steps": 9, "seed": None})
        self.assertEqual(notes, [])

    def test_rejects_invalid_requests(self):
        for patch in [{"width": 257}, {"height": 4096}, {"steps": 1}, {"steps": True}, {"seed": None},
                      {"seed": -1}, {"seed": 2**32}, {"mask": "path"}, {"guidance": 7}, {"prompt": ""}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse_request({"prompt": "coast", **patch})

    def test_final_model_evaluation_moves_to_decode_phase(self):
        self.assertEqual(sampling_progress(0, 8), (13, "generating"))
        self.assertEqual(sampling_progress(6, 8), (79, "generating"))
        self.assertEqual(sampling_progress(7, 8), (90, "decoding"))
        self.assertEqual(sampling_progress(1, 2), (90, "decoding"))

    def test_image_protocol_uses_png_and_keeps_request_paths_private(self):
        class Fake:
            def render(self, settings, directory, progress, cancellation):
                (directory / "image.png").write_bytes(b"PNG fixture")
                return {"width": 1024, "height": 1024, "seed": 42, "format": "png"}

        with tempfile.TemporaryDirectory() as directory:
            # A fake input blocks at EOF until the render completes, just like a live pipe.
            class Input:
                count = 0
                def readline(self, limit):
                    self.count += 1
                    if self.count == 1:
                        return b'{"type":"render","id":"image_fixture","request":{"prompt":"coast"}}\n'
                    import time
                    for _ in range(1000):
                        if '"type": "result"' in output.getvalue():
                            return b''
                        time.sleep(.001)
                    raise AssertionError("worker did not finish")

            output = io.StringIO()
            worker = serve(Fake(), Path(directory), Input(), output,
                           parse=parse_request, filename="image.png", media_limit=32 * 1024 * 1024)
            if worker.thread:
                worker.thread.join(1)
            records = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(records[-1]["path"], "image_fixture/image.png")
            self.assertEqual(records[-1]["output"]["format"], "png")


if __name__ == "__main__":
    unittest.main()
