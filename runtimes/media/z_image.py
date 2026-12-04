"""Offline Z-Image Turbo inference owned by Beholdd, with bounded input and finite output."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets

from wan import Cancelled, prepare_file_descriptors

MANIFEST = json.loads(Path(__file__).with_name("z-image-manifest.json").read_text())


def verify_model(root: Path) -> None:
    """Verify required local paths and sizes; the downloader verifies pinned SHA-256 hashes."""
    root = root.resolve()
    for name, metadata in MANIFEST["files"].items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe Z-Image file: {name}")
        if path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Z-Image file has an unexpected size: {name}")


def parse_request(value: object) -> tuple[dict, list]:
    if not isinstance(value, dict) or set(value) - {"prompt", "width", "height", "steps", "seed"}:
        raise ValueError("Unsupported image request fields.")
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("Prompt must contain 1–4000 characters.")
    settings = {"prompt": prompt.strip()}
    for key, fallback, lower, upper in [("width", 1024, 256, 1536), ("height", 1024, 256, 1536), ("steps", 9, 2, 20)]:
        number = value.get(key, fallback)
        if type(number) is not int or not lower <= number <= upper:
            raise ValueError(f"{key} must be an integer between {lower} and {upper}.")
        settings[key] = number
    if settings["width"] % 16 or settings["height"] % 16:
        raise ValueError("Image dimensions must be multiples of 16.")
    seed = value.get("seed")
    if "seed" in value and (type(seed) is not int or not 0 <= seed <= 2**32 - 1):
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    settings["seed"] = seed
    return settings, []


def sampling_progress(index: int, total: int) -> tuple[float, str]:
    """Use the scheduler's actual evaluations, then name the decoder work that follows."""
    completed = index + 1
    return min(90, 2 + 88 * completed / max(total, 1)), "decoding" if completed >= total else "generating"


class ZImageEngine:
    """Keep the model warm across requests; the owning Rust process controls cancellation."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.pipe = None
        self.torch = None

    def load(self):
        verify_model(self.model_dir)
        prepare_file_descriptors()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        import torch
        from diffusers import ZImagePipeline

        if not torch.cuda.is_available():
            raise RuntimeError("Z-Image requires the installed GPU runtime; CPU generation was not started.")
        pipe = ZImagePipeline.from_pretrained(
            str(self.model_dir), local_files_only=True, low_cpu_mem_usage=True, device_map="cuda",
            dtype={"transformer": torch.bfloat16, "text_encoder": torch.bfloat16, "vae": torch.float32},
        )
        # gfx1151 MIOpen convolution has returned non-finite pixels in media qualification.
        # Limit the workaround to this model's decoder and restore the backend flag afterward.
        properties = torch.cuda.get_device_properties(0)
        if torch.version.hip and str(getattr(properties, "gcnArchName", "")).split(":")[0] == "gfx1151":
            decode = pipe.vae.decode

            def finite_decode(*args, **kwargs):
                with torch.backends.cudnn.flags(enabled=False):
                    return decode(*args, **kwargs)

            pipe.vae.decode = finite_decode
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.torch = pipe, torch

    def render(self, settings: dict, directory: Path, progress, cancellation) -> dict:
        def check():
            if cancellation.is_set():
                raise Cancelled("This image generation was cancelled.")

        check()
        if self.pipe is None:
            progress(0, "loading")
            self.load()
        check()
        pipe, torch = self.pipe, self.torch
        seed = settings["seed"] if settings["seed"] is not None else secrets.randbelow(2**32)

        def step(_pipe, index, _timestep, values):
            check()
            progress(*sampling_progress(index, len(_pipe.scheduler.timesteps)))
            return values

        progress(2, "generating")
        with torch.inference_mode():
            result = pipe(
                prompt=settings["prompt"], width=settings["width"], height=settings["height"],
                num_inference_steps=settings["steps"], guidance_scale=0.0,
                generator=torch.Generator(device=pipe.transformer.device).manual_seed(seed),
                output_type="pt", callback_on_step_end=step, callback_on_step_end_tensor_inputs=[],
            )
        check()
        pixels = result.images
        if pixels.shape != (1, 3, settings["height"], settings["width"]) or not bool(torch.isfinite(pixels).all()):
            raise RuntimeError("Z-Image returned invalid dimensions or non-finite pixels; no image was exported.")
        progress(96, "exporting")
        image = pipe.image_processor.pt_to_numpy(pixels)
        pipe.image_processor.numpy_to_pil(image)[0].save(directory / "image.png")
        check()
        return {"width": settings["width"], "height": settings["height"], "seed": seed, "format": "png"}
