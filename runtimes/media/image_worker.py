"""Beholdd's private Z-Image worker entry point. Uses the shared bounded JSONL protocol."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from worker import isolate_protocol_output, serve
from z_image import ZImageEngine, parse_request, verify_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if not args.model_dir.is_absolute() or not args.output_dir.is_absolute():
        parser.error("Model and output directories must be absolute.")
    verify_model(args.model_dir)
    if args.output_dir.is_symlink():
        parser.error("Output directory cannot be a symbolic link.")
    args.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.umask(0o077)
    outgoing = isolate_protocol_output()
    serve(ZImageEngine(args.model_dir.resolve()), args.output_dir.resolve(), sys.stdin.buffer, outgoing,
          parse=parse_request, filename="image.png", media_limit=32 * 1024 * 1024)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
