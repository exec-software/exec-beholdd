"""CPU-only contract tests; no third-party imports, weights, downloads, or GPU work."""

import importlib.util
import io
import json
import math
import resource
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wan
import worker

installer_path = (
    Path(__file__).resolve().parents[2] / "tools" / "install-media-runtime.py"
)
spec = importlib.util.spec_from_file_location("media_installer", installer_path)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class RequestTests(unittest.TestCase):
    def test_defaults_and_duration(self):
        request, notes = wan.parse_request({"prompt": "  Ocean  "})
        self.assertEqual(request["prompt"], "Ocean")
        self.assertEqual(request["frames"], 97)
        self.assertEqual(request["guidance"], 5)
        self.assertEqual(request["steps"], 50)
        self.assertEqual((request["width"], request["height"]), (1280, 704))
        self.assertEqual(notes, [])

    def test_dimension_alignment_and_seed(self):
        request, notes = wan.parse_request(
            {"prompt": "Ocean", "width": 1280, "height": 720, "seed": 2**32 - 1}
        )
        self.assertEqual((request["width"], request["height"]), (1280, 704))
        self.assertEqual(request["seed"], 2**32 - 1)
        self.assertEqual(len(notes), 1)

    def test_portrait_and_unsupported_resolutions(self):
        request, _ = wan.parse_request(
            {"prompt": "Ocean", "width": 720, "height": 1280}
        )
        self.assertEqual((request["width"], request["height"]), (704, 1280))
        for width, height in [(640, 384), (832, 480), (1279, 701), (704, 704)]:
            with (
                self.subTest(width=width, height=height),
                self.assertRaisesRegex(ValueError, "requires 1280×704"),
            ):
                wan.parse_request({"prompt": "Ocean", "width": width, "height": height})

    def test_invalid_fields(self):
        for patch_values in [
            {"width": True},
            {"height": 8192},
            {"seconds": float("nan")},
            {"steps": 0},
            {"steps": 1000},
            {"frames": 6},
            {"frames": 125},
            {"seed": 2**32},
            {"guidance": float("inf")},
            {"firstFrame": "/file"},
            {"prompt": ""},
            {"negative": "x" * 4001},
            {"fps": 0},
        ]:
            with self.subTest(patch_values=patch_values), self.assertRaises(ValueError):
                wan.parse_request({"prompt": "Ocean", **patch_values})

    def test_small_frame_override(self):
        result, _ = wan.parse_request({"prompt": "Ocean", "frames": 5, "steps": 2})
        self.assertEqual(result["frames"], 5)

    def test_manifest_exact_files(self):
        model = wan.MANIFEST["model"]
        self.assertEqual(len(model["files"]), 20)
        self.assertEqual(sum(model["files"].values()), 34_201_418_400)
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "checkpoint is missing"),
        ):
            wan.verify_model(Path(directory))


class LimitTests(unittest.TestCase):
    def test_raise_soft_only(self):
        with (
            patch("resource.getrlimit", return_value=(1024, 1048576)),
            patch("resource.setrlimit") as change,
        ):
            wan.prepare_file_descriptors()
            change.assert_called_once_with(resource.RLIMIT_NOFILE, (65536, 1048576))

    def test_low_hard_warns(self):
        with (
            patch("resource.getrlimit", return_value=(1024, 2048)),
            patch("resource.setrlimit") as change,
            patch("sys.stderr", new_callable=io.StringIO) as output,
        ):
            wan.prepare_file_descriptors()
            change.assert_called_once_with(resource.RLIMIT_NOFILE, (2048, 2048))
            self.assertIn("hard limit", output.getvalue())

    def test_preserve_larger_or_infinite_limit(self):
        for soft in (100000, resource.RLIM_INFINITY):
            with (
                patch(
                    "resource.getrlimit", return_value=(soft, resource.RLIM_INFINITY)
                ),
                patch("resource.setrlimit") as change,
            ):
                wan.prepare_file_descriptors()
                change.assert_not_called()

    def test_adjustment_failure_warns(self):
        with (
            patch("resource.getrlimit", side_effect=OSError("denied")),
            patch("sys.stderr", new_callable=io.StringIO) as output,
        ):
            wan.prepare_file_descriptors()
            self.assertIn("denied", output.getvalue())


class FrameArray:
    shape = (5, 384, 640, 3)
    values = (0.25,) * 5

    def __len__(self):
        return 5

    def __iter__(self):
        return iter([[value] for value in self.values])


class VaeDecodeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("sys.stderr", new_callable=io.StringIO))

    def fixture(self, hip="7.14.1", architecture="gfx1151:sramecc+:xnack-"):
        class Tensor:
            def __init__(self, device="cpu", dtype="float32"):
                self.device, self.dtype = device, dtype

            def to(self, device=None, dtype=None):
                return Tensor(device or self.device, dtype or self.dtype)

        class Module(Tensor):
            def to(self, device=None, dtype=None):
                self.device, self.dtype = device or self.device, dtype or self.dtype
                return self

        class Vae:
            def __init__(self):
                self.encoder = Module()
                self.post_quant_conv = Module()
                self.decoder = Module()
                self.inputs = []
                self.observed_miopen = []
                self.tiled = False
                self.failure = None

            @property
            def dtype(self):
                return self.encoder.dtype

            @property
            def device(self):
                return self.encoder.device

            def enable_tiling(self):
                self.tiled = True

            def to(self, **kwargs):
                for module in (self.encoder, self.post_quant_conv, self.decoder):
                    module.to(**kwargs)

            def decode(self, z, return_dict=True):
                self.inputs.append(z)
                self.observed_miopen.append(torch.backends.cudnn.enabled)
                if self.failure:
                    raise self.failure
                return types.SimpleNamespace(sample=z) if return_dict else (z,)

        pipe = types.SimpleNamespace(
            transformer=types.SimpleNamespace(device="cuda:0"), vae=Vae()
        )
        torch = types.SimpleNamespace(
            float32="float32",
            bfloat16="bfloat16",
            version=types.SimpleNamespace(hip=hip),
            backends=types.SimpleNamespace(cudnn=types.SimpleNamespace(enabled=True)),
            cuda=types.SimpleNamespace(
                get_device_properties=lambda _: types.SimpleNamespace(
                    gcnArchName=architecture
                )
            ),
        )
        return pipe, torch, Tensor

    def test_explicit_gpu_decode_preserves_normalization_and_output_dtype(self):
        pipe, torch, Tensor = self.fixture()
        self.assertEqual(
            wan.configure_vae_decode(pipe, torch, "rocm-bf16"), "rocm-bf16"
        )
        self.assertTrue(pipe.vae.tiled)
        self.assertEqual((pipe.vae.device, pipe.vae.dtype), ("cpu", "float32"))
        for module in (pipe.vae.post_quant_conv, pipe.vae.decoder):
            self.assertEqual((module.device, module.dtype), ("cuda:0", "bfloat16"))
        original = Tensor()
        for return_dict in (True, False):
            result = pipe.vae.decode(z=original, return_dict=return_dict)
            decoded = result.sample if return_dict else result[0]
            self.assertEqual((decoded.device, decoded.dtype), ("cuda:0", "float32"))
            consumed = pipe.vae.inputs[-1]
            self.assertEqual((consumed.device, consumed.dtype), ("cuda:0", "bfloat16"))
            self.assertEqual((original.device, original.dtype), ("cpu", "float32"))
            self.assertTrue(torch.backends.cudnn.enabled)
        self.assertEqual(pipe.vae.observed_miopen, [False, False])

    def test_auto_keeps_cpu_baseline_on_every_architecture(self):
        for hip, arch in [
            (None, "gfx1151"),
            ("7.14.1", "gfx1151"),
            ("7.14.1", "gfx1100"),
            ("7.14.1", ""),
        ]:
            with self.subTest(hip=hip, architecture=arch):
                pipe, torch, Tensor = self.fixture(hip, arch)
                self.assertEqual(
                    wan.configure_vae_decode(pipe, torch, "auto"), "cpu-fp32"
                )
                self.assertEqual(pipe.vae.decode(Tensor()).sample.dtype, "float32")
                self.assertEqual(pipe.vae.decoder.device, "cpu")

    def test_explicit_baseline_override_uses_environment(self):
        pipe, torch, _ = self.fixture()
        with patch.dict("os.environ", {"BEHOLDD_WAN_VAE_DECODE": "cpu-fp32"}):
            self.assertEqual(wan.configure_vae_decode(pipe, torch), "cpu-fp32")
        self.assertEqual(pipe.vae.decoder.dtype, "float32")

    def test_explicit_gpu_mode_rejects_unsupported_device(self):
        pipe, torch, _ = self.fixture(architecture="gfx1100")
        with self.assertRaisesRegex(RuntimeError, "supports only ROCm gfx1151"):
            wan.configure_vae_decode(pipe, torch, "rocm-bf16")

    def test_invalid_mode_and_gpu_failure_remain_visible(self):
        pipe, torch, Tensor = self.fixture()
        with self.assertRaisesRegex(ValueError, "must be"):
            wan.configure_vae_decode(pipe, torch, "fp16")
        wan.configure_vae_decode(pipe, torch, "rocm-bf16")
        pipe.vae.failure = RuntimeError("GPU allocation failed")
        for previous in (True, False):
            torch.backends.cudnn.enabled = previous
            with self.assertRaisesRegex(RuntimeError, "GPU allocation failed"):
                pipe.vae.decode(Tensor())
            self.assertEqual(torch.backends.cudnn.enabled, previous)
        self.assertEqual(pipe.vae.decoder.device, "cuda:0")


class EngineTests(unittest.TestCase):
    def engine(self, callback=None):
        engine = wan.WanEngine(Path("/unused"))
        self.calls, self.exports = [], []

        class Generator:
            def __init__(inner, **kwargs):
                self.calls.append(kwargs)

            def manual_seed(inner, value):
                self.calls.append(value)
                return inner

        class Pipeline:
            transformer = types.SimpleNamespace(device="cuda:0")

            def __call__(inner, **kwargs):
                self.calls.append(kwargs)
                if callback:
                    callback(kwargs)
                kwargs["callback_on_step_end"](inner, 0, None, {})
                return types.SimpleNamespace(frames=[FrameArray()])

        engine.pipe = Pipeline()
        engine.torch = types.SimpleNamespace(
            Generator=Generator,
            cuda=types.SimpleNamespace(empty_cache=lambda: None),
            from_numpy=lambda value: value,
            isfinite=lambda value: types.SimpleNamespace(
                all=lambda: all(math.isfinite(number) for number in value)
            ),
        )
        return engine

    def export(self, frames, path, fps):
        self.exports.append((frames, fps))
        Path(path).write_bytes(b"video")

    def test_progress_and_measured_output(self):
        engine = self.engine()
        events = []
        request, _ = wan.parse_request(
            {"prompt": "Ocean", "steps": 1, "seed": 2**32 - 1}
        )
        modules = {
            "diffusers.utils": types.SimpleNamespace(export_to_video=self.export)
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, modules),
        ):
            result = engine.render(
                request,
                Path(directory),
                lambda p, s: events.append((p, s)),
                threading.Event(),
            )
        self.assertEqual(result["seconds"], 5 / 24)
        self.assertEqual((result["width"], result["height"]), (640, 384))
        self.assertEqual(result["seed"], 2**32 - 1)
        self.assertEqual(
            events, [(2, "generating"), (90, "decoding"), (96, "exporting")]
        )
        self.assertEqual(len(self.exports), 1)

    def test_nonfinite_pixels_fail_before_export(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                engine = self.engine()
                request, _ = wan.parse_request({"prompt": "Ocean"})
                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch.object(FrameArray, "values", (0.25, value, 0.25, 0.25, 0.25)),
                    patch.dict(
                        sys.modules,
                        {
                            "diffusers.utils": types.SimpleNamespace(
                                export_to_video=self.export
                            )
                        },
                    ),
                    self.assertRaisesRegex(
                        RuntimeError, "non-finite pixels in frame 1"
                    ),
                ):
                    engine.render(
                        request, Path(directory), lambda *_: None, threading.Event()
                    )
                self.assertEqual(self.exports, [])

    def test_cancellation_during_step_prevents_export(self):
        cancelled = threading.Event()
        engine = self.engine(lambda _: cancelled.set())
        request, _ = wan.parse_request({"prompt": "Ocean"})
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                sys.modules,
                {"diffusers.utils": types.SimpleNamespace(export_to_video=self.export)},
            ),
            self.assertRaises(wan.Cancelled),
        ):
            engine.render(request, Path(directory), lambda *_: None, cancelled)
        self.assertFalse(self.exports)

    def test_cancelled_before_load(self):
        event = threading.Event()
        event.set()
        engine = wan.WanEngine(Path("/unused"))
        with patch.object(engine, "load") as load, self.assertRaises(wan.Cancelled):
            engine.render({}, Path("/unused"), lambda *_: None, event)
        load.assert_not_called()

    def test_no_cpu_fallback(self):
        with (
            patch.object(wan, "verify_model"),
            patch.object(wan, "prepare_file_descriptors"),
            patch.dict(
                sys.modules,
                {
                    "torch": types.SimpleNamespace(
                        cuda=types.SimpleNamespace(is_available=lambda: False)
                    ),
                    "diffusers": types.SimpleNamespace(WanPipeline=None),
                },
            ),
            self.assertRaisesRegex(RuntimeError, "requires a working GPU"),
        ):
            wan.WanEngine(Path("/unused")).load()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.events = []
        self.entered, self.release = threading.Event(), threading.Event()
        test = self

        class Engine:
            def render(self, request, directory, progress, cancelled):
                test.entered.set()
                test.release.wait(2)
                if cancelled.is_set():
                    raise wan.Cancelled("Stopped")
                progress(96, "exporting")
                (directory / "video.mp4").write_bytes(b"video")
                return {
                    "width": 640,
                    "height": 384,
                    "fps": 24,
                    "frames": 5,
                    "seconds": 5 / 24,
                    "audio": False,
                    "seed": 42,
                }

        self.worker = worker.Worker(
            Engine(), Path(self.directory.name), self.events.append
        )
        self.addCleanup(self.release.set)

    def render(self, identifier="job-test"):
        self.worker.handle(
            {"type": "render", "id": identifier, "request": {"prompt": "Ocean"}}
        )
        self.assertTrue(self.entered.wait(2))

    def finish(self):
        self.release.set()
        self.worker.thread.join(2)
        self.assertFalse(self.worker.thread.is_alive())

    def test_result_and_duplicate_refusal(self):
        self.render()
        self.finish()
        self.assertEqual(self.events[-1]["path"], "job-test/video.mp4")
        with self.assertRaisesRegex(ValueError, "already used"):
            self.render()

    def test_one_active_render(self):
        self.render()
        with self.assertRaisesRegex(ValueError, "active render"):
            self.worker.handle(
                {"type": "render", "id": "second", "request": {"prompt": "Ocean"}}
            )
        self.finish()

    def test_cancel_cleans_output(self):
        self.render()
        self.worker.handle({"type": "cancel", "id": "job-test"})
        self.finish()
        self.assertEqual(self.events[-1]["type"], "cancelled")
        self.assertFalse((Path(self.directory.name) / "job-test").exists())

    def test_cancel_other_job_does_not_interrupt(self):
        self.render()
        self.worker.handle({"type": "cancel", "id": "another"})
        self.finish()
        self.assertEqual(self.events[-1]["type"], "result")

    def test_shutdown_cancels_active(self):
        self.render()
        self.worker.handle({"type": "shutdown"})
        self.finish()
        self.assertEqual(self.events[-1]["type"], "cancelled")
        self.assertTrue(self.worker.closed)

    def test_invalid_identifiers(self):
        for identifier in ("../elsewhere", "/tmp/x", "", "a.b", "x" * 129):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                self.worker.handle(
                    {"type": "render", "id": identifier, "request": {"prompt": "Ocean"}}
                )

    def test_protocol_rejects_nonfinite_and_oversized(self):
        for raw in (
            b'{"type":"render","id":"bad","request":{"seconds":NaN}}\n',
            b"x" * (worker.MAX_LINE + 1),
        ):
            outgoing = io.StringIO()
            worker.serve(None, Path(self.directory.name), io.BytesIO(raw), outgoing)
            events = [json.loads(line) for line in outgoing.getvalue().splitlines()]
            self.assertEqual(events[0], {"type": "ready"})
            self.assertEqual(events[-1]["type"], "error")

    def test_native_and_python_diagnostics_cannot_corrupt_protocol(self):
        import subprocess

        source = str(Path(worker.__file__).parent)
        code = "\n".join(
            [
                "import sys,os,json",
                f"sys.path.insert(0,{source!r})",
                "import worker",
                "output=worker.isolate_protocol_output()",
                "os.write(1,b'native diagnostic\\n')",
                "print('python diagnostic')",
                "output.write(json.dumps({'type':'ready'})+'\\n')",
                "output.flush()",
            ]
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(result.stdout), {"type": "ready"})
        self.assertIn("native diagnostic", result.stderr)
        self.assertIn("python diagnostic", result.stderr)


class InstallerTests(unittest.TestCase):
    def test_destination_preflight_rejects_noexec_and_low_space(self):
        import os

        with (
            patch(
                "os.statvfs",
                return_value=types.SimpleNamespace(
                    f_flag=os.ST_NOEXEC, f_bavail=10**9, f_frsize=4096
                ),
            ),
            self.assertRaisesRegex(ValueError, "mounted noexec"),
        ):
            installer.preflight_destination(Path("/unused"))
        with (
            patch(
                "os.statvfs",
                return_value=types.SimpleNamespace(
                    f_flag=0, f_bavail=1024, f_frsize=4096
                ),
            ),
            self.assertRaisesRegex(ValueError, "Insufficient runtime storage"),
        ):
            installer.preflight_destination(Path("/unused"))
        with patch(
            "os.statvfs",
            return_value=types.SimpleNamespace(f_flag=0, f_bavail=10**9, f_frsize=4096),
        ):
            installer.preflight_destination(Path("/unused"))

    def test_resume_preserves_verified_files_and_repairs_same_size_corruption(self):
        import base64
        import hashlib
        import stat

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            site = root / "source/lib/python3.12/site-packages"
            dist = site / "sample-1.0.dist-info"
            dist.mkdir(parents=True)
            payload = b"VALUE=1\n"
            checksum = (
                base64.urlsafe_b64encode(hashlib.sha256(payload).digest())
                .decode()
                .rstrip("=")
            )
            (dist / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
            (site / "sample.py").write_bytes(payload)
            (site / "sample.py").chmod(0o755)
            (dist / "RECORD").write_text(
                f"sample.py,sha256={checksum},{len(payload)}\nsample-1.0.dist-info/METADATA,,\nsample-1.0.dist-info/RECORD,,\n"
            )
            target = root / "target"
            installer.adopt_packages(root / "source", target, {"sample": "1.0"})
            original_inode = (target / "sample.py").stat().st_ino
            installer.adopt_packages(
                root / "source", target, {"sample": "1.0"}, resume=True
            )
            self.assertEqual(original_inode, (target / "sample.py").stat().st_ino)
            (target / "sample.py").write_bytes(b"VALUE=2\n")
            installer.adopt_packages(
                root / "source", target, {"sample": "1.0"}, resume=True
            )
            self.assertEqual((target / "sample.py").read_bytes(), payload)
            self.assertTrue((target / "sample.py").stat().st_mode & stat.S_IXUSR)
            (target / "bad.pth").write_text("/unwanted/project\n")
            with self.assertRaisesRegex(ValueError, "startup hook"):
                installer.adopt_packages(
                    root / "source", target, {"sample": "1.0"}, resume=True
                )

    def test_adoption_copies_owned_packages_without_editable_hooks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            site = root / "source/lib/python3.12/site-packages"
            dist = site / "sample-1.0.dist-info"
            dist.mkdir(parents=True)
            (dist / "METADATA").write_text("Name: sample\nVersion: 1.0\n")
            (site / "sample.py").write_text("VALUE=1\n")
            (site / "bad.pth").write_text("/private/project\n")
            (dist / "RECORD").write_text(
                "sample.py,,\nsample-1.0.dist-info/METADATA,,\nsample-1.0.dist-info/RECORD,,\nbad.pth,,\n../../../bin/project,,\n"
            )
            target = root / "target"
            count = installer.adopt_packages(root / "source", target, {"sample": "1.0"})
            self.assertEqual(count, 3)
            self.assertFalse((target / "bad.pth").exists())
            (site / "sample.py").write_text("VALUE=2\n")
            self.assertEqual((target / "sample.py").read_text(), "VALUE=1\n")
            with self.assertRaisesRegex(ValueError, "sample==2.0"):
                installer.adopt_packages(
                    root / "source", root / "mismatch", {"sample": "2.0"}
                )

    def test_copied_interpreter_has_independent_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            python, site = installer.make_environment(Path(temporary))
            import subprocess

            prefix = subprocess.check_output(
                [str(python), "-I", "-c", "import sys;print(sys.prefix)"], text=True
            ).strip()
            self.assertEqual(prefix, str(Path(temporary) / "venv"))
            self.assertTrue(site.is_dir())
            self.assertFalse(python.is_symlink())


if __name__ == "__main__":
    unittest.main()
