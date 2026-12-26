#!/usr/bin/env python3
"""Exercise the standalone server with the pinned Qwen3 fixture and an empty PATH.

Pass an already-built executable and a local checkpoint. This starts a disposable
loopback-only CPU server, never contacts another server, and leaves the user's
home and service configuration alone. Run inside the development supervisor.
"""

import argparse
from contextlib import contextmanager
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


def request(port, path, payload=None, *, expected_status=200, timeout=90):
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        body = json.dumps(payload) if payload is not None else None
        connection.request("POST" if body is not None else "GET", path, body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read().decode("utf-8")
        require(response.status == expected_status,
                f"{path} returned {response.status}, expected {expected_status}: {data[:500]}")
        if expected_status != 200 or not (payload or {}).get("stream"):
            return json.loads(data)
        require(response.getheader("Content-Type", "").startswith("text/event-stream"),
                "expected SSE response")
        events = [line[5:].lstrip() for line in data.splitlines() if line.startswith("data:")]
        require(events and events.pop() == "[DONE]", "missing final SSE marker")
        return [json.loads(event) for event in events]
    finally:
        connection.close()


def check_registry(port, tasks, active=None):
    """Check routes by ID, including cold entries after eviction or unload."""
    models = request(port, "/v1/models")["data"]
    require(len(models) == len(tasks) and {entry["id"] for entry in models} == set(tasks),
            "configured model IDs differ")
    for entry in models:
        model = entry["id"]
        task = tasks[model]
        loaded = model == active
        require(entry["execution_backend"] == "cpu" and entry.get("task", "completion") == task,
                f"unexpected route for {model}: {entry}")
        require(entry["loaded"] is loaded and
                entry["compatibility"] == ("compatible" if loaded else "unverified") and
                entry["capabilities"] == ([task] if loaded else []),
                f"unexpected residency or capabilities for {model}: {entry}")


def greedy_completion(port, *, stream=False):
    result = request(port, "/v1/completions", {
        "model": MODEL, "prompt": "Hello", "max_tokens": 1, "temperature": 0, "stream": stream,
    })
    if not stream:
        require(result["model"] == MODEL and result["choices"][0]["text"] == " Answer" and
                result["usage"]["completion_tokens"] == 1, "known Qwen3 greedy token changed")
    return result


def check_server(port):
    tasks = {MODEL: "completion"}
    check_registry(port, tasks)
    raw = greedy_completion(port)
    check_registry(port, tasks, MODEL)
    chunks = greedy_completion(port, stream=True)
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
    check_registry(port, tasks)
    require(greedy_completion(port)["choices"] == raw["choices"],
            "greedy output changed after reload")


def completion_model(checkpoint):
    checkpoint = checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT,
                "expected the pinned Qwen3-0.6B-Q8_0.gguf fixture")
    return {"id": MODEL, "path": os.fspath(checkpoint), "execution_backend": "cpu",
            "weight_mode": "resident", "fit_policy": "exact", "memory_budget_bytes": 2 * 1024**3}


@contextmanager
def isolated_server(binary, models):
    """Run a disposable native CPU listener with no other backends on PATH."""
    binary = binary.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="beholdd-native-") as temp:
        root = Path(temp)
        empty = root / "empty"
        empty.mkdir()
        config = root / "config.yaml"
        config.write_text(json.dumps({
            "memory_budget_bytes": max(model["memory_budget_bytes"] for model in models),
            "runtime_headroom_bytes": 128 * 1024**2,
            "models": models,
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
            info = request(port, "/v1/beholdd/info")
            require(info["runtime"] == "native" and info["execution_backends"] == ["cpu"],
                    "unexpected runtime identity")
            yield port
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


def run(binary, checkpoint):
    with isolated_server(binary, [completion_model(checkpoint)]) as port:
        check_server(port)
    print("PASS: native CPU, empty PATH, lazy load, raw and Chat JSON/SSE, unload, reload, SIGTERM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.binary, args.checkpoint)
