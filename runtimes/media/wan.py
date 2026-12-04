"""Beholdd's lazy, offline Wan 2.2 video model adapter."""

from __future__ import annotations

import json
import math
import os
import secrets
import sys
from functools import wraps
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("wan-manifest.json").read_text())
DEFAULT_NEGATIVE = "low quality, blurry, distorted, watermark, text, subtitles, logo"


class Cancelled(RuntimeError):
    pass


def prepare_file_descriptors() -> None:
    """ROCm expandable GPU allocations retain a descriptor per DMA-BUF segment."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft == resource.RLIM_INFINITY or soft >= 65536:
            return
        target = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        if target < 65536:
            print(
                "Beholdd: low open-file hard limit may exhaust ROCm GPU buffer handles; increase the application limit to 65536.",
                file=sys.stderr,
            )
    except (ImportError, OSError, ValueError) as error:
        print(
            f"Beholdd: could not prepare GPU descriptor limit: {error}",
            file=sys.stderr,
        )


def verify_model(directory: Path) -> None:
    for name, size in MANIFEST["model"]["files"].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(
                f"Wan checkpoint is missing or incomplete: {name}. No download was started."
            )


def _number(value, name, minimum, maximum, integer=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number.")
    if not minimum <= value <= maximum or integer and int(value) != value:
        raise ValueError(
            f"{name} must be {'an integer ' if integer else ''}between {minimum} and {maximum}."
        )
    return int(value) if integer else value


def parse_request(value: object) -> tuple[dict, list[str]]:
    if not isinstance(value, dict):
        raise TypeError("Render request must be an object.")
    allowed = {
        "generatorId",
        "prompt",
        "negative",
        "width",
        "height",
        "seconds",
        "fps",
        "seed",
        "steps",
        "guidance",
        "frames",
    }
    if set(value) - allowed:
        raise ValueError("Unsupported render request field.")
    prompt = value.get("prompt")
    negative = value.get("negative", DEFAULT_NEGATIVE)
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("Prompt must contain 1–4000 characters.")
    if not isinstance(negative, str) or len(negative) > 4000:
        raise ValueError("Negative prompt must contain at most 4000 characters.")
    width = _number(value.get("width", 1280), "width", 320, 1280, True)
    height = _number(value.get("height", 704), "height", 320, 1280, True)
    if width * height > 1280 * 720:
        raise ValueError("Wan draft resolution must not exceed 1280×720 pixels.")
    notes = []
    aligned_width, aligned_height = width // 32 * 32, height // 32 * 32
    if (aligned_width, aligned_height) not in {(1280, 704), (704, 1280)}:
        raise ValueError(
            "Wan 2.2 TI2V-5B requires 1280×704 landscape or 704×1280 portrait video after 32-pixel alignment."
        )
    if (aligned_width, aligned_height) != (width, height):
        notes.append(
            f"Aligned video dimensions to {aligned_width}×{aligned_height} for Wan."
        )
    fps = _number(value.get("fps", 24), "fps", 1, 60, True)
    seconds = _number(value.get("seconds", 4), "seconds", 1 / 60, 5)
    frames = value.get(
        "frames", max(5, min(121, math.ceil((seconds * fps - 1) / 4) * 4 + 1))
    )
    frames = _number(frames, "frames", 5, 121, True)
    if frames % 4 != 1:
        raise ValueError("Wan frame count must be 4n+1.")
    seed = value.get("seed")
    if seed is not None:
        seed = _number(seed, "seed", 0, 2**32 - 1, True)
    return {
        "prompt": prompt.strip(),
        "negative": negative,
        "width": aligned_width,
        "height": aligned_height,
        "frames": frames,
        "fps": fps,
        "steps": _number(value.get("steps", 50), "steps", 1, 50, True),
        "guidance": _number(value.get("guidance", 5), "guidance", 0, 10),
        "seed": seed,
    }, notes


def configure_vae_decode(pipe, torch, mode: str | None = None) -> str:
    """Keep normalization/encoding FP32 and gate experimental decoder targets."""
    mode = (
        (mode if mode is not None else os.environ.get("BEHOLDD_WAN_VAE_DECODE", "auto"))
        .strip()
        .lower()
    )
    if mode not in {"auto", "cpu-fp32", "rocm-bf16"}:
        raise ValueError("BEHOLDD_WAN_VAE_DECODE must be auto, cpu-fp32, or rocm-bf16.")
    device = pipe.transformer.device
    supported_target = False
    if mode == "rocm-bf16" and getattr(torch.version, "hip", None):
        properties = torch.cuda.get_device_properties(device)
        architecture = getattr(properties, "gcnArchName", "").split(":", 1)[0]
        supported_target = architecture == "gfx1151"
    if mode == "rocm-bf16" and not supported_target:
        raise RuntimeError(
            "Experimental rocm-bf16 VAE decode supports only ROCm gfx1151. "
            "Use BEHOLDD_WAN_VAE_DECODE=cpu-fp32 for the baseline decoder."
        )

    vae = pipe.vae
    vae.enable_tiling()
    # The pipeline uses vae.dtype/device for latent normalization. Keep its encoder
    # (the first registered module) FP32 on CPU, including with GPU decode enabled.
    vae.to(device="cpu", dtype=torch.float32)
    selected = "cpu-fp32"
    if supported_target:
        vae.post_quant_conv.to(device=device, dtype=torch.bfloat16)
        vae.decoder.to(device=device, dtype=torch.bfloat16)
        original_decode = vae.decode

        @wraps(original_decode)
        def decode(z, *args, **kwargs):
            # This conversion occurs after the pipeline applies FP32 mean/std.
            # MIOpen BF16 Conv3d produced non-finite tiles on the pinned gfx1151
            # runtime. Scope its bypass to VAE decode and preserve the caller's flag.
            previous_miopen = torch.backends.cudnn.enabled
            try:
                torch.backends.cudnn.enabled = False
                result = original_decode(
                    z.to(device=device, dtype=torch.bfloat16), *args, **kwargs
                )
            finally:
                torch.backends.cudnn.enabled = previous_miopen
            if isinstance(result, tuple):
                return (result[0].to(dtype=torch.float32), *result[1:])
            result.sample = result.sample.to(dtype=torch.float32)
            return result

        vae.decode = decode
        selected = "rocm-bf16"
    print(f"Beholdd: Wan VAE decode profile: {selected}.", file=sys.stderr)
    return selected


class WanEngine:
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
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from diffusers import WanPipeline

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Wan requires a working GPU runtime. Check the installed media runtime and GPU driver; CPU inference was not started."
            )
        # Stream shards directly to GPU. Staging all weights on CPU can exhaust system RAM.
        pipe = WanPipeline.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            low_cpu_mem_usage=True,
            device_map="cuda",
            dtype={
                "transformer": torch.bfloat16,
                "text_encoder": torch.bfloat16,
                "vae": torch.float32,
            },
        )
        configure_vae_decode(pipe, torch)
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.torch = pipe, torch

    def render(self, settings: dict, directory: Path, progress, cancellation) -> dict:
        def check():
            if cancellation.is_set():
                raise Cancelled("This render was cancelled.")

        check()
        if self.pipe is None:
            progress(0, "loading")
            self.load()
        check()
        from diffusers.utils import export_to_video

        pipe, torch = self.pipe, self.torch
        seed = (
            settings["seed"]
            if settings["seed"] is not None
            else secrets.randbelow(2**32)
        )
        generator = torch.Generator(device=pipe.transformer.device).manual_seed(seed)

        def step(_pipe, index, _timestep, values):
            check()
            progress(
                min(90, 2 + int(88 * (index + 1) / settings["steps"])),
                "decoding" if index + 1 == settings["steps"] else "generating",
            )
            return values

        progress(2, "generating")
        torch.cuda.empty_cache()
        try:
            result = pipe(
                prompt=settings["prompt"],
                negative_prompt=settings["negative"],
                width=settings["width"],
                height=settings["height"],
                num_frames=settings["frames"],
                num_inference_steps=settings["steps"],
                guidance_scale=settings["guidance"],
                generator=generator,
                output_type="np",
                return_dict=True,
                callback_on_step_end=step,
                callback_on_step_end_tensor_inputs=[],
            )
        finally:
            torch.cuda.empty_cache()
        check()
        frames = result.frames[0]
        count, height, width = len(frames), int(frames.shape[1]), int(frames.shape[2])
        if not 1 <= count <= 121 or not 1 <= width <= 1280 or not 1 <= height <= 1280:
            raise RuntimeError("Wan returned unsupported output dimensions.")
        # Check one CPU frame at a time: a full-length boolean mask can consume
        # hundreds of MiB. NaNs must never become an apparently successful black clip.
        for index, frame in enumerate(frames):
            if not bool(torch.isfinite(torch.from_numpy(frame)).all()):
                raise RuntimeError(
                    f"Wan VAE decode returned non-finite pixels in frame {index}. No video was exported."
                )
        progress(96, "exporting")
        export_to_video(frames, str(directory / "video.mp4"), fps=settings["fps"])
        check()
        return {
            "width": width,
            "height": height,
            "frames": count,
            "fps": settings["fps"],
            "seconds": count / settings["fps"],
            "audio": False,
            "seed": seed,
        }
