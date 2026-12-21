#!/usr/bin/env python3
"""Exercise the standalone server with the pinned Qwen3 fixture and an empty PATH.

Pass an already-built executable and a local checkpoint. This starts a disposable
loopback-only CPU server, never contacts another server, and leaves the user's
home and service configuration alone. Run inside the development supervisor.
"""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import selectors
import socket
import subprocess
import tempfile

CHECKPOINT = "e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c"
MODEL = "native-cpu-smoke"
HOST = "127.0.0.1"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(port, path, payload=None):
    connection = http.client.HTTPConnection(HOST, port, timeout=90)
    try:
        body = json.dumps(payload) if payload is not None else None
        connection.request("POST" if body is not None else "GET", path, body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read().decode("utf-8")
        require(response.status == 200, f"{path} returned {response.status}: {data[:500]}")
        if not (payload or {}).get("stream"):
            return json.loads(data)
        require(response.getheader("Content-Type", "").startswith("text/event-stream"),
                "expected SSE response")
        events = [line[5:].lstrip() for line in data.splitlines() if line.startswith("data:")]
        require(events and events.pop() == "[DONE]", "missing final SSE marker")
        return [json.loads(event) for event in events]
    finally:
        connection.close()


def check_server(port):
    info = request(port, "/v1/beholdd/info")
    require(info["runtime"] == "native" and info["execution_backends"] == ["cpu"],
            "unexpected runtime identity")

    def check_model(loaded):
        models = request(port, "/v1/models")["data"]
        require(len(models) == 1 and models[0]["id"] == MODEL and
                models[0]["execution_backend"] == "cpu" and models[0]["loaded"] is loaded,
                "unexpected model route or residency")

    check_model(False)
    payload = {"model": MODEL, "prompt": "Hello", "max_tokens": 1, "temperature": 0}
    raw = request(port, "/v1/completions", payload)
    require(raw["choices"][0]["text"] == " Answer" and raw["usage"]["completion_tokens"] == 1,
            "known Qwen3 greedy token changed")
    check_model(True)
    chunks = request(port, "/v1/completions", {**payload, "stream": True})
    require("".join(item["choices"][0]["text"] for item in chunks) == " Answer" and
            chunks[-1]["usage"] == raw["usage"], "raw JSON/SSE mismatch")

    chat = {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}],
            "enable_thinking": False, "max_tokens": 1, "temperature": 0}
    reply = request(port, "/v1/chat/completions", chat)
    chunks = request(port, "/v1/chat/completions", {**chat, "stream": True})
    require(chunks[0]["choices"][0]["delta"]["role"] == "assistant",
            "missing initial assistant role")
    text = "".join(item["choices"][0]["delta"].get("content", "") for item in chunks)
    require(text and text == reply["choices"][0]["message"]["content"] and
            chunks[-1]["usage"] == reply["usage"], "chat JSON/SSE mismatch")
    for _ in range(2):
        request(port, f"/v1/models/{MODEL}/unload", {})
    check_model(False)
    require(request(port, "/v1/completions", payload)["choices"] == raw["choices"],
            "greedy output changed after reload")


def run(binary, checkpoint):
    binary = binary.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT,
                "expected the pinned Qwen3-0.6B-Q8_0.gguf fixture")
    with tempfile.TemporaryDirectory(prefix="beholdd-native-") as temp:
        root = Path(temp)
        empty = root / "empty"
        empty.mkdir()
        config = root / "config.yaml"
        config.write_text(json.dumps({
            "memory_budget_bytes": 2 * 1024**3,
            "runtime_headroom_bytes": 128 * 1024**2,
            "models": [{"id": MODEL, "path": os.fspath(checkpoint), "execution_backend": "cpu",
                        "weight_mode": "resident", "fit_policy": "exact"}],
        }), encoding="utf-8")
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen(
            [binary, "serve", "--config", config, "--host", HOST, "--port", str(port)],
            env={"HOME": temp, "BEHOLDD_HOME": temp, "PATH": os.fspath(empty)},
            cwd=root, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        try:
            # Wait for this process to claim the listener before sending any traffic.
            with selectors.DefaultSelector() as selector:
                selector.register(process.stderr, selectors.EVENT_READ)
                require(selector.select(timeout=10), "server startup timed out")
                line = process.stderr.readline().strip()
            require(line == f"beholdd v2 listening on http://{HOST}:{port}",
                    f"unexpected startup message: {line!r}")
            check_server(port)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
            finally:
                process.stderr.close()
        require(process.returncode == 0, f"unclean shutdown ({process.returncode})")
    print("PASS: native CPU, empty PATH, lazy load, raw and Chat JSON/SSE, unload, reload, SIGTERM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.binary, args.checkpoint)
