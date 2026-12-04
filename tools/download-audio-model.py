#!/usr/bin/env python3
"""Download and verify Beholdd's pinned audio checkpoint; no runtime code is fetched."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=["music", "effects", "speech"])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(
        (Path(__file__).resolve().parents[1] / f"runtimes/media/audio-{args.kind}-manifest.json").read_text()
    )
    root = args.model_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def fetch(entry):
        name, metadata = entry
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe model path: {name}")
        if path.is_file() and path.stat().st_size == metadata["bytes"] and digest(path) == metadata["sha256"]:
            print(f"Verified {name}", flush=True)
            return
        if args.verify_only:
            raise ValueError(f"Missing or invalid model file: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".download")
        if temporary.is_symlink():
            raise ValueError(f"Unsafe temporary path: {name}")
        url = f"https://huggingface.co/{manifest['model']}/resolve/{manifest['revision']}/{name}"
        for attempt in range(4):
            try:
                offset = temporary.stat().st_size if temporary.exists() else 0
                if offset > metadata["bytes"]:
                    temporary.unlink()
                    offset = 0
                if offset < metadata["bytes"]:
                    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        if offset and response.status != 206:
                            offset = 0
                        with temporary.open("ab" if offset else "wb") as output:
                            for block in iter(lambda: response.read(4 * 1024 * 1024), b""):
                                offset += len(block)
                                if offset > metadata["bytes"]:
                                    raise ValueError(f"Response too large: {name}")
                                output.write(block)
                            output.flush()
                            os.fsync(output.fileno())
                if temporary.stat().st_size != metadata["bytes"] or digest(temporary) != metadata["sha256"]:
                    temporary.unlink(missing_ok=True)
                    raise ValueError(f"Checksum mismatch: {name}")
                temporary.replace(path)
                print(f"Downloaded and verified {name}", flush=True)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fetch, manifest["files"].items()))
    print(f"Ready: {manifest['model']} at {manifest['revision']}", flush=True)


if __name__ == "__main__":
    main()
