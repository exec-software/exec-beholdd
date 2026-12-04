"""Private JSONL process protocol for Beholdd's owned media runtime."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import threading
from collections import deque
from pathlib import Path

# -I intentionally excludes working-directory and user-site imports. Only this shipped code
# directory is added; installed third-party packages come from the owned virtual environment.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wan import Cancelled, WanEngine, parse_request, verify_model

MAX_LINE = 32 * 1024
MAX_MEDIA = 512 * 1024 * 1024
JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class Worker:
    def __init__(self, engine, output_dir: Path, emit, parse=parse_request, filename="video.mp4", media_limit=MAX_MEDIA):
        self.engine, self.output_dir, self.emit = engine, output_dir, emit
        self.parse, self.filename, self.media_limit = parse, filename, media_limit
        self.lock = threading.RLock()
        self.active = None
        self.thread = None
        self.closed = False
        self.seen = deque(maxlen=256)

    def handle(self, message: object):
        if not isinstance(message, dict):
            raise TypeError("Command must be an object.")
        kind = message.get("type")
        if kind == "shutdown":
            if set(message) != {"type"}:
                raise ValueError("Invalid shutdown command.")
            self.close()
            return
        job_id = message.get("id")
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid job identifier.")
        if kind == "cancel":
            if set(message) != {"type", "id"}:
                raise ValueError("Invalid cancellation command.")
            with self.lock:
                if self.active and self.active[0] == job_id:
                    self.active[1].set()
            return
        if kind != "render" or set(message) != {"type", "id", "request"}:
            raise ValueError("Unsupported command.")
        settings, notes = self.parse(message["request"])
        with self.lock:
            if self.closed:
                raise ValueError("Media worker is stopping.")
            if self.active:
                raise ValueError("Media worker already has an active render.")
            if job_id in self.seen:
                raise ValueError("This job identifier was already used.")
            self.seen.append(job_id)
            cancellation = threading.Event()
            self.active = job_id, cancellation
            self.thread = threading.Thread(
                target=self._render,
                args=(job_id, settings, notes, cancellation),
                daemon=True,
            )
            self.thread.start()

    def _render(self, job_id, settings, notes, cancellation):
        directory = self.output_dir / job_id
        created = False
        try:
            directory.mkdir(mode=0o700, exist_ok=False)
            created = True
            output = self.engine.render(
                settings,
                directory,
                lambda value, phase: self.emit(
                    {
                        "type": "progress",
                        "id": job_id,
                        "progress": value,
                        "phase": phase,
                    }
                ),
                cancellation,
            )
            if cancellation.is_set():
                raise Cancelled("This render was cancelled.")
            video = directory / self.filename
            if (
                video.is_symlink()
                or not video.is_file()
                or not 0 < video.stat().st_size <= self.media_limit
            ):
                raise RuntimeError(
                    "The media runtime did not produce a bounded media file."
                )
            terminal = {
                "type": "result",
                "id": job_id,
                "path": f"{job_id}/{self.filename}",
                "output": output,
                "notes": notes,
            }
        except Exception as error:  # noqa: BLE001 - backend failures are job protocol errors
            if created:
                shutil.rmtree(directory, ignore_errors=True)
            terminal = {
                "type": "cancelled"
                if cancellation.is_set() or isinstance(error, Cancelled)
                else "error",
                "id": job_id,
                "message": str(error)[:2000] or "Media generation failed.",
            }
        # Clear active before terminal delivery so the next command can be accepted immediately.
        with self.lock:
            if terminal["type"] == "result" and cancellation.is_set():
                shutil.rmtree(directory, ignore_errors=True)
                terminal = {
                    "type": "cancelled",
                    "id": job_id,
                    "message": "This render was cancelled.",
                }
            self.active = None
            self.emit(terminal)

    def close(self):
        with self.lock:
            self.closed = True
            if self.active:
                self.active[1].set()


def serve(engine, output_dir: Path, incoming, outgoing, **options):
    lock = threading.Lock()

    def emit(value):
        with lock:
            outgoing.write(json.dumps(value, allow_nan=False, ensure_ascii=True) + "\n")
            outgoing.flush()

    worker = Worker(engine, output_dir, emit, **options)
    emit({"type": "ready"})
    try:
        while not worker.closed:
            raw = incoming.readline(MAX_LINE + 1)
            if not raw:
                break
            if len(raw) > MAX_LINE:
                emit(
                    {
                        "type": "error",
                        "id": None,
                        "message": "Media command exceeded 32 KiB.",
                    }
                )
                break
            message = None
            try:
                message = json.loads(
                    raw,
                    parse_constant=lambda value: (_ for _ in ()).throw(
                        ValueError(f"Invalid number: {value}")
                    ),
                )
                worker.handle(message)
            except (ValueError, TypeError, UnicodeError) as error:
                job_id = message.get("id") if isinstance(message, dict) else None
                if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
                    job_id = None
                emit({"type": "error", "id": job_id, "message": str(error)[:2000]})
    finally:
        worker.close()
    return worker


def isolate_protocol_output():
    """Reserve a separate pipe handle; redirect Python and native diagnostics to stderr."""
    sys.stdout.flush()
    outgoing = os.fdopen(
        os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="utf-8"
    )
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return outgoing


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
    protocol_output = isolate_protocol_output()
    serve(
        WanEngine(args.model_dir.resolve()),
        args.output_dir.resolve(),
        sys.stdin.buffer,
        protocol_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
