#!/usr/bin/env python3
"""Compare native Demiurge HTTP output with a trusted local CPU worker setup.

Run under the development supervisor. Only --python needs PyTorch and PyYAML.
The reference worker imports the implementation named by --config. The native
server runs separately with an empty PATH and a disposable configuration.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import native_cpu_smoke as cpu
else:
    import native_cpu_smoke as cpu


WORKER = Path(__file__).resolve().parents[1] / "runtimes/byte_model/worker.py"
WINDOW = 512
SHORT = ("Once upon a time", 8)
# Trimming this prompt splits the first UTF-8 scalar. Generating the second byte
# then requires a forward pass over a shifted, full 512-byte window.
ROLLOVER = ("é" + " ".join(f"line{i}" for i in range(100))[-511:], 2)


def reference_outputs(python, root, entry, cases, env):
    entry = {"max_output_bytes": 320, **entry}
    checkpoint = (root / entry["checkpoint"]).resolve(strict=True)
    implementation = (root / entry["implementation"]).resolve(strict=True)
    model = {
        "id": entry["id"], "path": os.fspath(checkpoint), "execution_backend": "cpu",
        "weight_mode": "resident", "fit_policy": "exact", "memory_budget_bytes": 256 * 1024**2,
        "demiurge": {key: entry[key] for key in ("display_name", "sha256", "max_output_bytes")},
    }
    cpu.require(all(limit <= entry["max_output_bytes"] for _, limit in cases),
                "reference profile caps output below the smoke request")
    payload = "".join(json.dumps({"prompt": list(prompt.encode()[-WINDOW:]), "max_bytes": limit})
                      + "\n" for prompt, limit in cases)
    result = subprocess.run(
        [python, "-I", "-B", WORKER, "--checkpoint", checkpoint, "--sha256", entry["sha256"],
         "--implementation", implementation],
        cwd=env["HOME"], env=env, input=payload.encode(), stdout=subprocess.PIPE,
        check=True, timeout=90,
    )
    events = iter(json.loads(line) for line in result.stdout.splitlines())
    cpu.require(next(events) == {"event": "ready", "sha256": entry["sha256"],
                                 "architecture": "moeoe_block_n4_group_weighted",
                                 "context_bytes": WINDOW}, f"unexpected worker for {entry['id']}")
    outputs = {}
    for prompt, limit in cases:
        frames = [next(events) for _ in range(limit)]
        done = next(events)
        cpu.require(all(frame["event"] == "byte" for frame in frames) and done["event"] == "done",
                    f"invalid worker frames for {entry['id']}")
        text = "".join(frame["text"] for frame in frames) + done["tail"]
        # Pick fixtures whose bytes round-trip. Distinct malformed sequences
        # can collapse to the same replacement text on the HTTP interface.
        raw = bytes(frame["value"] for frame in frames)
        cpu.require(text.encode("utf-8") == raw, "reference bytes do not round-trip through HTTP")
        outputs[prompt, limit] = raw
    cpu.require(next(events, None) is None, "unexpected trailing worker output")
    return model, outputs


def references(python, config):
    config = config.resolve(strict=True)
    # Preserve the venv interpreter path, which may be a symlink to system Python.
    python = python.absolute()
    with tempfile.TemporaryDirectory(prefix="beholdd-reference-") as home:
        env = {
            "HOME": home, "PATH": os.defpath, "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
        }
        parse = "import json,sys,yaml; print(json.dumps(yaml.safe_load(sys.stdin.buffer)['byte_models']))"
        entries = json.loads(subprocess.run(
            [python, "-I", "-B", "-c", parse], cwd=home, env=env, input=config.read_bytes(),
            stdout=subprocess.PIPE, check=True, timeout=10,
        ).stdout)
        cpu.require(entries and len({entry["id"] for entry in entries}) == len(entries),
                    "expected nonempty byte_models with distinct IDs")
        return [reference_outputs(python, config.parent, entry,
                                  [SHORT, ROLLOVER] if i == 0 else [SHORT], env)
                for i, entry in enumerate(entries)]


def check_completion(port, model, case, expected, *, chat=False, stream=False):
    prompt, limit = case
    path = "/v1/chat/completions" if chat else "/v1/completions"
    payload = {"model": model, "max_tokens": limit, "temperature": 0, "stream": stream}
    if chat:
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    result = cpu.request(port, path, payload)
    chunks = result if stream else [result]
    choices = [item["choices"][0] for item in chunks]
    label = f"{model} {path} stream={stream} prompt_bytes={len(prompt.encode())}"
    if chat and stream:
        cpu.require(choices[0]["delta"]["role"] == "assistant", f"{label}: missing initial role")
        text = "".join(choice["delta"].get("content", "") for choice in choices)
    elif chat:
        text = choices[0]["message"]["content"]
    else:
        text = "".join(choice["text"] for choice in choices)
    count = min(WINDOW, len(prompt.encode()))
    usage = {"prompt_tokens": count, "completion_tokens": limit, "total_tokens": count + limit}
    cpu.require(text.encode("utf-8") == expected,
                f"{label}: native {text!r} differs from worker {expected!r}")
    cpu.require(all(chunk["model"] == model for chunk in chunks) and
                choices[-1]["finish_reason"] == "length" and chunks[-1]["usage"] == usage,
                f"{label}: unexpected model, finish reason or byte usage: {chunks[-1]}")


def run(binary, python, config):
    fixtures = references(python, config)
    models = [model for model, _ in fixtures]
    bad = {**models[0], "id": "wrong-pin", "demiurge": {**models[0]["demiurge"], "sha256": "0" * 64}}
    routes = [*models, bad]
    tasks = {model["id"]: "completion" for model in routes}
    with cpu.isolated_server(binary, routes) as port:
        info = cpu.request(port, "/v1/beholdd/info")
        cpu.require("moeoe-byte" in info["architectures"] and "pytorch-pt" in info["model_formats"],
                    "missing native Demiurge descriptor")
        cpu.check_registry(port, tasks)
        cards = {item["id"]: item for item in cpu.request(port, "/v1/models")["data"]}
        for model in routes:
            card = cards[model["id"]]
            profile = model["demiurge"]
            cpu.require(card["tokenizer_unit"] == "byte" and card["context_length"] == WINDOW and
                        card["display_name"] == profile["display_name"] and
                        card["max_output_bytes"] == profile["max_output_bytes"] and
                        card["checkpoint_sha256"] == profile["sha256"], f"unexpected card: {card}")
        error = cpu.request(port, "/v1/completions", {
            "model": bad["id"], "prompt": "Hello", "max_tokens": 1,
        }, expected_status=500)["error"]
        cpu.require(error["code"] == "inference_error" and "SHA-256 mismatch" in error["message"],
                    f"unexpected failure for wrong digest: {error}")
        cpu.check_registry(port, tasks)
        for model, outputs in fixtures:
            name = model["id"]
            for chat in (False, True):
                for stream in (False, True):
                    check_completion(port, name, SHORT, outputs[SHORT], chat=chat, stream=stream)
            if ROLLOVER in outputs:
                check_completion(port, name, ROLLOVER, outputs[ROLLOVER])
            cpu.check_registry(port, tasks, name)
            print(f"PASS: {name} CPU worker vs native raw and Chat JSON/SSE", flush=True)
        cpu.request(port, f"/v1/models/{models[-1]['id']}/unload", {})
        cpu.check_registry(port, tasks)
    print("PASS: empty PATH, SHA rejection, byte window rollover, residency, unload, SIGTERM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.binary, args.python, args.config)
