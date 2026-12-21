#!/usr/bin/env python3
"""Isolated Qwen3-VL 8B text-only checks. Run each probe under the resource supervisor."""

import argparse
import hashlib
import os
from pathlib import Path

if __package__:
    from . import native_cpu_smoke as cpu
else:
    import native_cpu_smoke as cpu


MODEL = "qwen3-vl-8b-text"
CHECKPOINT = "e3d1a6e87c5cb31e054f2c3bc0dd82ffde052f613de5eef3665b7bd33c9b703e"
PROMPT = "Hello!"
RAW = "/v1/completions"
CHAT = "/v1/chat/completions"


def model_entry(checkpoint):
    checkpoint = checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as source:
        cpu.require(hashlib.file_digest(source, "sha256").hexdigest() == CHECKPOINT,
                    "expected Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf")
    # The checksum pass charges file cache to this same supervised cgroup.
    # Leave room for it under memory.high and keep the ordinary admission
    # checks enabled. This probe uses only a short single-token request.
    return {"id": MODEL, "path": os.fspath(checkpoint), "execution_backend": "cpu",
            "weight_mode": "streaming", "fit_policy": "exact", "memory_budget_bytes": 960 << 20,
            "runtime_headroom_bytes": 384 << 20}


def refusals(port):
    base = {"model": MODEL, "max_tokens": 1, "stream": True}
    for path, payload, code in [
        (RAW, {"prompt": "x<|image_pad|>"}, "unsupported_content_type"),
        (CHAT, {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]},
         "unsupported_content_type"),
        (CHAT, {"messages": [{"role": "user", "content": "<|video_pad|>"}]},
         "unsupported_content_type"),
    ]:
        result = cpu.request(port, path, {**base, **payload}, expected_status=400)
        cpu.require(result["error"]["code"] == code, f"unexpected media refusal: {result}")
    cpu.request(port, CHAT, {**base, "enable_thinking": False,
                             "messages": [{"role": "user", "content": PROMPT}]}, expected_status=400)


def check_completion(probe, text, usage):
    # A change to tokenization, chat framing or model computation can still
    # return valid JSON and a nonempty string. Pin all three for this fixture.
    expected, count = {"raw": (" I", 2), "chat": ("Hello", 10)}[probe]
    cpu.require(text == expected and usage["prompt_tokens"] == count
                and usage["completion_tokens"] == 1 and usage["total_tokens"] == count + 1,
                f"unexpected {probe} completion {text!r}, usage={usage}")


def run(binary, checkpoint, probe):
    tasks = {MODEL: "completion"}
    with cpu.isolated_server(binary, [model_entry(checkpoint)]) as port:
        info = cpu.request(port, "/v1/beholdd/info")
        cpu.require("qwen3vl" in info["architectures"], "missing native qwen3vl dispatcher")
        cpu.check_registry(port, tasks)
        refusals(port)
        cpu.check_registry(port, tasks)
        print("PASS: cold media and thinking refusals before SSE, no weights published", flush=True)
        if probe != "refusal":
            chat = probe == "chat"
            base = {"model": MODEL, "temperature": 0, "max_tokens": 1, "stream": chat}
            if chat:
                messages = [{"role": "user", "content": PROMPT}]
                chunks = cpu.request(port, CHAT, {**base, "messages": messages}, timeout=260)
                cpu.require(chunks[0]["choices"][0]["delta"]["role"] == "assistant",
                            "expected initial assistant role")
                text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                last = chunks[-1]
            else:
                last = cpu.request(port, RAW, {**base, "prompt": PROMPT}, timeout=260)
                text = last["choices"][0]["text"]
            usage = last["usage"]
            cpu.require(last["model"] == MODEL and last["choices"][0]["finish_reason"] == "length",
                        f"unexpected completion: {last}")
            check_completion(probe, text, usage)
            print(f"PASS: {probe} {text!r}, usage={usage}", flush=True)
            cpu.check_registry(port, tasks, MODEL)
            refusals(port)
            cpu.check_registry(port, tasks, MODEL)
            cpu.request(port, f"/v1/models/{MODEL}/unload", {})
            cpu.check_registry(port, tasks)
            print("PASS: text-only capabilities, warm media refusal, unload", flush=True)
    print("PASS: isolated CPU listener, empty PATH and graceful shutdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", choices=["refusal", "raw", "chat"], required=True)
    args = parser.parse_args()
    run(args.binary, args.checkpoint, args.probe)
