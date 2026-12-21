#!/usr/bin/env python3
"""Isolated PNG/JPEG POST and residency checks. Pillow builds test inputs only."""

import argparse
import base64
import io
from pathlib import Path

from PIL import Image

if __package__:
    from .native_cpu_smoke import isolated_server, request, require
else:
    from native_cpu_smoke import isolated_server, request, require


MODEL = "local-vision"
CHAT = "/v1/chat/completions"


def config(language, projector):
    return {"id": MODEL, "path": str(language.resolve(strict=True)),
            "vision_projector_path": str(projector.resolve(strict=True)),
            "execution_backend": "cpu", "weight_mode": "streaming", "fit_policy": "exact",
            "memory_budget_bytes": 1536 << 20, "runtime_headroom_bytes": 512 << 20}


def fixture(color, kind):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=color).save(buf, format=kind)
    return buf.getvalue()


def data_url(kind, data):
    return "data:image/" + kind + ";base64," + base64.b64encode(data).decode("ascii")


def question(url):
    return {"model": MODEL, "temperature": 0, "max_tokens": 3, "stream": False,
            "messages": [{"role": "system", "content": "Answer briefly."},
                         {"role": "user", "content": [
                             {"type": "text", "text": "Red or blue? One word only."},
                             {"type": "image_url", "image_url": {"url": url}}]}]}


def registry(port, loaded):
    entries = request(port, "/v1/models")["data"]
    require(len(entries) == 1 and entries[0]["id"] == MODEL, "wrong registry")
    entry = entries[0]
    require(entry["execution_backend"] == "cpu" and entry["loaded"] is loaded and
            entry["compatibility"] == ("compatible" if loaded else "unverified") and
            entry["capabilities"] == (["completion", "vision"] if loaded else []),
            f"unexpected registry {entry}")


def refusals(port):
    png = fixture("blue", "png")
    for url, code in [
        ("https://invalid.invalid/photo.png", "unsupported_content_type"),
        ("file:///private/photo.jpg", "unsupported_content_type"),
        ("data:image/png;base64,AB==", "invalid_image"),
        (data_url("jpeg", png), "invalid_image"),
        (data_url("png", png[:16]), "invalid_image"),
    ]:
        error = request(port, CHAT, question(url), expected_status=400)["error"]
        require(error["code"] == code and url not in error["message"], "image refusal changed")
    req = question(data_url("png", png))
    request(port, CHAT, {**req, "stream": True}, expected_status=400)
    req["messages"][1]["content"][0]["text"] = "<|image_pad|>"
    request(port, CHAT, req, expected_status=400)
    literal = {"model": MODEL, "stream": True, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "<|image_"}, {"type": "text", "text": "pad|>"}]}]}
    error = request(port, CHAT, literal, expected_status=400)["error"]
    require(error["code"] == "unsupported_content_type", "text-only marker was accepted")
    print("PASS: no remote fetch, local paths, MIME substitution, truncated image or marker injection")


def run(args):
    with isolated_server(args.binary, [config(args.model, args.projector)]) as port:
        registry(port, False)
        refusals(port)
        registry(port, False)
        if args.probe == "refusal":
            return
        if args.probe == "text":
            result = request(port, "/v1/completions", {"model": MODEL, "prompt": "Hello!",
                             "temperature": 0, "max_tokens": 1}, timeout=260)
            require(result["choices"][0]["text"] == " I" and result["usage"]["prompt_tokens"] == 2,
                    "paired text result changed")
            print("PASS: paired model accepts ordinary text and returns pinned greedy response")
        else:
            color = "red" if args.probe == "png" else "blue"
            url = data_url(args.probe, fixture(color, args.probe))
            result = request(port, CHAT, question(url), timeout=270)
            choice = result["choices"][0]
            usage = result["usage"]
            actual = choice["message"]["content"].strip().lower().rstrip(".!")
            require(actual == color, f"expected {color}, got {actual!r}")
            require(choice["message"]["role"] == "assistant" and choice["finish_reason"] == "stop"
                    and usage["completion_tokens"] in (1, 2) and usage["prompt_tokens"] > 10
                    and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
                    f"unexpected stop or usage {choice} {usage}")
            print(f"PASS: {args.probe} -> {actual} {usage}", flush=True)
        registry(port, True)
        refusals(port)
        registry(port, True)
        request(port, f"/v1/models/{MODEL}/unload", {})
        registry(port, False)
        print("PASS: cold validation, bound capability, warm refusal and explicit unload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "projector", "binary"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--probe", choices=("refusal", "png", "jpeg", "text"), required=True)
    run(parser.parse_args())
