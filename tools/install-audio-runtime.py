#!/usr/bin/env python3
"""Install Beholdd's pinned audio overlay over an existing managed ROCm media runtime.

The base runtime is shared read-only and must remain installed. This avoids duplicating
multi-gigabyte GPU libraries and never changes Image/Wan dependencies. Model weights are
installed independently by download-audio-model.py.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-runtime", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    args = parser.parse_args()
    base = args.base_runtime.expanduser().resolve()
    destination = args.runtime_dir.expanduser().absolute()
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        parser.error("This profile requires Linux and Python 3.12.")
    if destination.exists() or destination.is_symlink():
        parser.error("Choose a new runtime directory; existing installations are never overwritten.")
    site = base / "venv/lib/python3.12/site-packages"
    if not site.is_dir() or not (base / "lib").is_dir():
        parser.error("The base must be a complete managed media runtime.")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "runtimes/media/audio-runtime-manifest.json").read_text())
    # Check versions without importing GPU modules or allocating weights.
    code = "import importlib.metadata as m,json;print(json.dumps({n:m.version(n) for n in ['torch','diffusers','transformers']}))"
    actual = json.loads(subprocess.check_output([str(base / "venv/bin/python"), "-I", "-c", code], text=True))
    if actual != manifest["base_runtime"]:
        parser.error("Base package versions do not match audio-runtime-manifest.json.")
    destination.mkdir(parents=True)
    venv.create(destination / "venv", with_pip=True)
    overlay = destination / "venv/lib/python3.12/site-packages"
    (overlay / "media-base.pth").write_text(str(site) + "\n")
    (destination / "lib").symlink_to(base / "lib", target_is_directory=True)
    python = str(destination / "venv/bin/python")
    def run(*command):
        subprocess.run(command, check=True)
    run(python, "-m", "pip", "install", "--no-deps", *[f"{name}=={version}" for name, version in manifest["packages"].items()])
    run(python, "-m", "pip", "install", "--no-deps", f"torchaudio=={manifest['torchaudio']['version']}", "--index-url", manifest["torchaudio"]["index"])
    run(python, "-m", "pip", "install", "--no-deps", manifest["english_model"])
    source = destination / "sources/moss"
    source.parent.mkdir()
    run("git", "init", str(source))
    run("git", "-C", str(source), "remote", "add", "origin", manifest["moss"]["repository"])
    run("git", "-C", str(source), "sparse-checkout", "set", manifest["moss"]["subdirectory"])
    run("git", "-C", str(source), "fetch", "--depth", "1", "origin", manifest["moss"]["revision"])
    run("git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD")
    run(python, "-m", "pip", "install", "--no-deps", str(source / manifest["moss"]["subdirectory"]))
    env = dict(os.environ, LD_LIBRARY_PATH=str(destination / "lib"), HF_HUB_OFFLINE="1")
    subprocess.run([python, "-I", "-c", "from kokoro import KModel; from diffusers import AceStepPipeline; from moss_soundeffect_v2 import MossSoundEffectPipeline; print('Audio runtime imports verified')"], check=True, env=env)
    (destination / "runtime.json").write_text(json.dumps({"profile":"audio-rocm","base_runtime":str(base),"manifest":manifest}, indent=2) + "\n")
    print(f"Audio runtime installed at {destination}")


if __name__ == "__main__":
    main()
