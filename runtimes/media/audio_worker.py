"""Private, owned audio generation worker. No HTTP, exec-movie, or hosted inference dependency."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import secrets
import resource
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wan import Cancelled
from worker import isolate_protocol_output, serve

MODELS = {
    "music": "ACE-Step/acestep-v15-xl-turbo-diffusers",
    "effects": "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
    "speech": "hexgrad/Kokoro-82M",
}
VOICES = ("af_heart", "am_michael", "bf_emma", "bm_george")


def parse_request(value):
    if not isinstance(value, dict) or value.get("model") != MODELS.get(value.get("kind")):
        raise ValueError("Unknown audio model or kind.")
    kind = value["kind"]
    supported = {"model", "kind", "prompt"} | ({"voice"} if kind == "speech" else {"seconds", "steps", "seed"})
    if kind == "music":
        supported |= {"bpm", "lyrics"}
    if set(value) - supported:
        raise ValueError("Unsupported field for this audio model.")
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 4000:
        raise ValueError("Prompt must contain 1–4000 characters.")
    result = dict(value, prompt=prompt.strip())
    if kind == "speech":
        if value.get("voice", "af_heart") not in VOICES:
            raise ValueError("Unknown voice.")
        result["voice"] = value.get("voice", "af_heart")
    else:
        seconds = value.get("seconds", 30 if kind == "music" else 10)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not (10 if kind == "music" else 1) <= seconds <= (120 if kind == "music" else 30):
            raise ValueError("Invalid audio duration.")
        steps = value.get("steps", 8 if kind == "music" else 100)
        if type(steps) is not int or not 1 <= steps <= (20 if kind == "music" else 100):
            raise ValueError("Invalid audio steps.")
        result.update(seconds=seconds, steps=steps)
    seed = value.get("seed", secrets.randbits(32))
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Invalid seed.")
    result["seed"] = seed
    if "bpm" in value and (isinstance(value["bpm"], bool) or not isinstance(value["bpm"], (int, float)) or not 30 <= value["bpm"] <= 300):
        raise ValueError("Invalid BPM.")
    if "lyrics" in value and (not isinstance(value["lyrics"], str) or len(value["lyrics"]) > 4096):
        raise ValueError("Invalid lyrics.")
    return result, []


def verify_model(directory):
    # Installation verifies SHA-256. At startup verify the pinned manifest's file sizes.
    for kind in MODELS:
        manifest = json.loads(Path(__file__).with_name(f"audio-{kind}-manifest.json").read_text())
        if all((directory / name).is_file() and (directory / name).stat().st_size == entry["bytes"] for name, entry in manifest["files"].items()):
            return kind
    raise ValueError("Audio checkpoint is incomplete; run download-audio-model.py for the selected kind.")


def export_wav(audio, rate, target):
    import numpy as np
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None, :]
    if audio.ndim != 2 or not 1 <= audio.shape[0] <= 2 or not 0 < audio.shape[1] <= rate * 300 or not np.isfinite(audio).all():
        raise RuntimeError("Audio model returned invalid or non-finite samples.")
    if not np.any(audio):
        raise RuntimeError("Audio model returned only silence.")
    samples = (np.clip(audio.T, -1, 1) * 32767).round().astype("<i2")
    if not np.any(samples):
        raise RuntimeError("Audio quantized to silence; no audible samples were generated.")
    with wave.open(str(target), "wb") as stream:
        stream.setnchannels(audio.shape[0])
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples.tobytes())
    return {"seconds": audio.shape[1] / rate, "sample_rate": rate, "channels": audio.shape[0], "format": "wav"}


class AudioEngine:
    def __init__(self, model_dir, kind):
        self.model_dir, self.kind, self.pipeline = model_dir, kind, None

    def load(self):
        import torch
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        if self.kind != "speech" and not torch.cuda.is_available():
            raise RuntimeError("Music and sound effects require the installed GPU runtime.")
        if self.kind == "music":
            from diffusers import AceStepPipeline
            self.pipeline = AceStepPipeline.from_pretrained(str(self.model_dir), dtype={"default": torch.bfloat16, "vae": torch.float32}, device_map="cuda", local_files_only=True, low_cpu_mem_usage=True)
            self.pipeline.vae.enable_tiling()
            self.pipeline.set_progress_bar_config(disable=True)
        elif self.kind == "effects":
            from moss_soundeffect_v2 import MossSoundEffectPipeline
            self.pipeline = MossSoundEffectPipeline.from_pretrained(str(self.model_dir), torch_dtype=torch.bfloat16, device="cuda", local_files_only=True)
            self.pipeline.engine.eval()
        else:
            from kokoro import KModel, KPipeline
            model = KModel(config=str(self.model_dir / "config.json"), model=str(self.model_dir / "kokoro-v1_0.pth"), disable_complex=True).to("cpu").eval()
            self.pipeline = {"a": KPipeline(lang_code="a", model=model), "b": KPipeline(lang_code="b", model=model)}
        if self.kind != "speech" and getattr(torch.version, "hip", None):
            # gfx1151 MIOpen has produced NaNs in media decoders. Scope fallback to VAE.
            decode = self.pipeline.vae.decode
            def stable_decode(*args, **kwargs):
                if args and isinstance(args[0], torch.Tensor):
                    dtype = next(self.pipeline.vae.parameters()).dtype
                    args = (args[0].to(dtype=dtype), *args[1:])
                with torch.backends.cudnn.flags(enabled=False), torch.autocast("cuda", enabled=False):
                    return decode(*args, **kwargs)
            self.pipeline.vae.decode = stable_decode

    def render(self, settings, directory, progress, cancel):
        import torch
        if settings["kind"] != self.kind:
            raise ValueError("Worker checkpoint does not match request kind.")
        def check():
            if cancel.is_set():
                raise Cancelled("Audio generation cancelled.")
        check()
        progress(0, "loading")
        if self.pipeline is None:
            self.load()
        check()
        progress(5, "generating")
        with torch.inference_mode():
            if self.kind == "music":
                def callback(pipeline, index, timestep, values):
                    check()
                    progress(5 + 80 * (index + 1) / settings["steps"], "generating")
                    return values
                audio = self.pipeline(prompt=settings["prompt"], lyrics=settings.get("lyrics") or "[Instrumental]", audio_duration=settings["seconds"], num_inference_steps=settings["steps"], generator=torch.Generator(device="cuda").manual_seed(settings["seed"]), bpm=settings.get("bpm"), callback_on_step_end=callback).audios[0]
                rate = self.pipeline.sample_rate
            elif self.kind == "effects":
                def steps(iterator, **kwargs):
                    total = len(iterator)
                    for index, item in enumerate(iterator):
                        check()
                        progress(5 + 80 * index / max(1, total), "generating")
                        yield item
                audio = self.pipeline(prompt=settings["prompt"], seconds=math.ceil(settings["seconds"] * 10) / 10, num_inference_steps=settings["steps"], seed=settings["seed"], progress_bar_cmd=steps)[0]
                rate = self.pipeline.sample_rate
            else:
                voice = settings["voice"]
                chunks = []
                for result in self.pipeline[voice[0]](settings["prompt"], voice=str(self.model_dir / "voices" / f"{voice}.pt")):
                    check()
                    chunks.append(result.audio)
                    if sum(chunk.numel() for chunk in chunks) > 24000 * 300:
                        raise ValueError("Narration exceeds five minutes; split it into clips.")
                if not chunks:
                    raise ValueError("No spoken text was generated.")
                audio, rate = torch.cat(chunks), 24000
        check()
        progress(95, "exporting")
        if self.kind != "speech":
            audio = audio[..., :round(settings["seconds"] * rate)]
        output = export_wav(audio, rate, directory / "audio.wav")
        output["seed"] = settings["seed"]
        if self.kind != "speech":
            # Retain model weights, but give other media workers unused allocator pages back.
            torch.cuda.empty_cache()
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.model_dir.is_absolute() or not args.output_dir.is_absolute() or args.output_dir.is_symlink():
        parser.error("Runtime paths must be absolute; output must not be a symlink.")
    kind = verify_model(args.model_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.umask(0o077)
    outgoing = isolate_protocol_output()
    serve(AudioEngine(args.model_dir.resolve(), kind), args.output_dir.resolve(), sys.stdin.buffer, outgoing, parse=parse_request, filename="audio.wav", media_limit=64 * 1024 * 1024)


if __name__ == "__main__":
    main()
