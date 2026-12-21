#!/usr/bin/env python3
"""Compare an isolated Beholdd CPU server with an independent f64 Nomic encoder.

Run inside the development supervisor with Python 3.11+, NumPy, the built CLI
and a local copy of nomic-embed-text-v1.5.f16.gguf. No downloads or model SDK.

References:
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/blob/main/config.json
  https://huggingface.co/nomic-ai/nomic-bert-2048/blob/main/modeling_hf_nomic_bert.py
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#usage
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/blob/main/nomic-embed-text-v1.5.f16.gguf
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import socket
import subprocess
import tempfile

# Keep the reference CPU cost bounded even on hosts with threaded BLAS.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

if __package__:
    from .native_cpu_smoke import HOST, request, require
    from .qwen3moe_ref import read_gguf
else:
    from native_cpu_smoke import HOST, request, require
    from qwen3moe_ref import read_gguf

CHECKPOINT = "f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb"
MODEL = "nomic-embed"
WIDTH = 768
HEADS = 12
HEAD_WIDTH = WIDTH // HEADS
# Known BERT word pieces avoid sharing tokenizer logic with the server.
CASES = (
    ("hello world", [101, 7592, 2088, 102]),
    ("Good morning!", [101, 2204, 2851, 999, 102]),
)


def encode(tensors, ids):
    """Noncausal, post-normalized Nomic BERT. All arithmetic is f64."""
    def norm(x, key):
        shifted = x - x.mean(axis=-1, keepdims=True)
        variance = np.mean(shifted ** 2, axis=-1, keepdims=True)
        return shifted / np.sqrt(variance + 1e-12) * tensors(key + ".weight") + tensors(key + ".bias")

    phase = np.outer(np.arange(len(ids)), 1000.0 ** (-np.arange(0, HEAD_WIDTH, 2) / HEAD_WIDTH))
    cosine, sine = np.cos(phase), np.sin(phase)

    def rotate(t):
        left, right = np.split(t, 2, axis=-1)
        return np.concatenate((left * cosine - right * sine, left * sine + right * cosine), axis=-1)

    tokens = tensors("token_embd.weight")[ids].astype(np.float64)
    hidden = norm(tokens + tensors("token_types.weight")[0], "token_embd_norm")
    for layer in range(12):
        prefix = f"blk.{layer}."

        def project(x, key):
            return x @ tensors(prefix + key + ".weight").astype(np.float64).T

        packed = project(hidden, "attn_qkv").reshape(len(ids), 3, HEADS, HEAD_WIDTH)
        q, k, v = packed.transpose(1, 2, 0, 3)
        scores = rotate(q) @ rotate(k).swapaxes(-2, -1) / np.sqrt(HEAD_WIDTH)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        context = (probs @ v).transpose(1, 0, 2).reshape(len(ids), WIDTH)
        hidden = norm(hidden + project(context, "attn_output"), prefix + "attn_output_norm")

        gate = project(hidden, "ffn_gate")
        swiglu = project(hidden, "ffn_up") * (gate / (1.0 + np.exp(-gate)))
        hidden = norm(hidden + project(swiglu, "ffn_down"), prefix + "layer_output_norm")

    # Each sequence is evaluated separately. Both special tokens participate.
    return hidden.mean(axis=0)


def reference(checkpoint):
    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT,
                "expected the pinned Nomic Embed Text v1.5 F16 GGUF checkpoint")
    stream, meta, table = read_gguf(checkpoint)
    with stream:
        require(meta["general.architecture"] == "nomic-bert" and len(table) == 112,
                "expected the 12-layer Nomic BERT layout")
        vocab = meta["tokenizer.ggml.tokens"]
        for (_, ids), words in zip(CASES, (["▁hello", "▁world"], ["▁good", "▁morning", "▁!"])):
            require([vocab[i] for i in ids] == ["[CLS]", *words, "[SEP]"],
                    "fixture token identities differ")

        def tensors(name):
            kind, dims, offset = table[name]
            return np.memmap(stream, mode="r", offset=offset, dtype={0: "<f4", 1: "<f2"}[kind],
                             shape=tuple(reversed(dims)))

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return [encode(tensors, ids) for _, ids in CASES]


def normalized(pooled, dimensions):
    if dimensions < WIDTH:
        # The scalar divisor of a full-width layer norm cancels under L2 normalization.
        pooled = (pooled - pooled.mean())[:dimensions]
    return pooled / np.linalg.norm(pooled)


def compare(port, reference_vectors, indices, dimensions=None):
    texts = [CASES[i][0] for i in indices]
    payload = {"model": MODEL, "input": texts[0] if len(texts) == 1 else texts}
    if dimensions is not None:
        payload["dimensions"] = dimensions
    response = request(port, "/v1/embeddings", payload)
    require(response["object"] == "list" and response["model"] == MODEL and
            len(response["data"]) == len(indices), "incorrect embedding response shape")
    count = sum(len(CASES[i][1]) for i in indices)
    usage = response["usage"]
    require(usage["prompt_tokens"] == usage["total_tokens"] == count, "token usage differs")
    width = dimensions if dimensions is not None else WIDTH
    for position, (item, index) in enumerate(zip(response["data"], indices)):
        require(item["index"] == position and item["object"] == "embedding", "incorrect result order")
        actual = np.asarray(item["embedding"], dtype=np.float64)
        expected = normalized(reference_vectors[index], width)
        require(actual.shape == (width,) and np.isfinite(actual).all(), "invalid embedding vector")
        magnitude = np.linalg.norm(actual)
        require(abs(magnitude - 1.0) <= 2e-5, f"output L2 norm differs: {magnitude}")
        maximum = np.max(np.abs(actual - expected))
        cosine = (actual @ expected) / magnitude
        summary = f"case={index} dimensions={width} max_abs={maximum:.7g} cosine={cosine:.10f}"
        require(maximum < 2e-4 and cosine > 0.999999, "Nomic reference mismatch: " + summary)
        print(summary)


def check_server(port, reference_vectors):
    def check_model(loaded):
        models = request(port, "/v1/models")["data"]
        require(len(models) == 1 and models[0]["id"] == MODEL and
                models[0]["task"] == "embedding" and models[0]["execution_backend"] == "cpu" and
                models[0]["loaded"] is loaded,
                "unexpected model route or residency")
        if loaded:
            require(models[0]["capabilities"] == ["embedding"], "unexpected bound capabilities")

    check_model(False)
    compare(port, reference_vectors, [0])
    check_model(True)
    # Different sequence lengths and reversed fixture order exercise batching.
    compare(port, reference_vectors, [1, 0], dimensions=31)
    request(port, f"/v1/models/{MODEL}/unload", {})
    check_model(False)


def run(binary, checkpoint):
    binary = binary.resolve(strict=True)
    checkpoint = checkpoint.resolve(strict=True)
    vectors = reference(checkpoint)
    with tempfile.TemporaryDirectory(prefix="beholdd-embedding-") as temp:
        root = Path(temp)
        empty = root / "empty"
        empty.mkdir()
        config = root / "config.yaml"
        config.write_text(json.dumps({
            "memory_budget_bytes": 1024**3, "runtime_headroom_bytes": 128 * 1024**2,
            "models": [{"id": MODEL, "path": os.fspath(checkpoint), "task": "embedding",
                        "execution_backend": "cpu", "weight_mode": "resident", "fit_policy": "exact"}],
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
            with selectors.DefaultSelector() as selector:
                selector.register(process.stderr, selectors.EVENT_READ)
                require(selector.select(timeout=10), "server startup timed out")
                line = process.stderr.readline().strip()
            require(line == f"beholdd v2 listening on http://{HOST}:{port}",
                    f"unexpected startup message: {line!r}")
            check_server(port, vectors)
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
    print("PASS: Nomic f64 reference, native CPU, empty PATH, lazy load, batch, dimensions, unload, SIGTERM")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.binary, args.checkpoint)
