#!/usr/bin/env python3
"""Compare an isolated Beholdd CPU server with an independent f64 Nomic encoder.

Run inside the development supervisor with Python 3.11+, NumPy, the built CLI
and a local copy of nomic-embed-text-v1.5.f16.gguf. Pass --completion-checkpoint
with the pinned Qwen3-0.6B Q8_0 file to verify switching in a single server.
No downloads or model SDK.

References:
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/blob/main/config.json
  https://huggingface.co/nomic-ai/nomic-bert-2048/blob/main/modeling_hf_nomic_bert.py
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#usage
  https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/blob/main/nomic-embed-text-v1.5.f16.gguf
"""

import argparse
import hashlib
import os
from pathlib import Path

# Keep the reference CPU cost bounded even on hosts with threaded BLAS.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

if __package__:
    from . import native_cpu_smoke as cpu
    from .qwen3moe_ref import read_gguf
else:
    import native_cpu_smoke as cpu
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
        cpu.require(hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT,
                    "expected the pinned Nomic Embed Text v1.5 F16 GGUF checkpoint")
    stream, meta, table = read_gguf(checkpoint)
    with stream:
        cpu.require(meta["general.architecture"] == "nomic-bert" and len(table) == 112,
                    "expected the 12-layer Nomic BERT layout")
        vocab = meta["tokenizer.ggml.tokens"]
        for (_, ids), words in zip(CASES, (["▁hello", "▁world"], ["▁good", "▁morning", "▁!"])):
            cpu.require([vocab[i] for i in ids] == ["[CLS]", *words, "[SEP]"],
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
    response = cpu.request(port, "/v1/embeddings", payload)
    cpu.require(response["object"] == "list" and response["model"] == MODEL and
                len(response["data"]) == len(indices), "incorrect embedding response shape")
    count = sum(len(CASES[i][1]) for i in indices)
    usage = response["usage"]
    cpu.require(usage["prompt_tokens"] == usage["total_tokens"] == count, "token usage differs")
    width = dimensions if dimensions is not None else WIDTH
    for position, (item, index) in enumerate(zip(response["data"], indices)):
        cpu.require(item["index"] == position and item["object"] == "embedding",
                    "incorrect result order")
        actual = np.asarray(item["embedding"], dtype=np.float64)
        expected = normalized(reference_vectors[index], width)
        cpu.require(actual.shape == (width,) and np.isfinite(actual).all(), "invalid embedding vector")
        magnitude = np.linalg.norm(actual)
        cpu.require(abs(magnitude - 1.0) <= 2e-5, f"output L2 norm differs: {magnitude}")
        maximum = np.max(np.abs(actual - expected))
        cosine = (actual @ expected) / magnitude
        summary = f"case={index} dimensions={width} max_abs={maximum:.7g} cosine={cosine:.10f}"
        cpu.require(maximum < 2e-4 and cosine > 0.999999, "Nomic reference mismatch: " + summary)
        print(summary)


def rejected(port, path, payload, param, code):
    # A rejected stream must still be a JSON HTTP error, before SSE opens.
    reply = cpu.request(port, path, payload, expected_status=400)
    error = reply["error"]
    cpu.require(error["type"] == "invalid_request_error" and error["param"] == param
                and error["code"] == code and "data" not in reply and "choices" not in reply,
                f"{path} returned the wrong error: {reply}")


def check_server(port, reference_vectors, mixed):
    tasks = {MODEL: "embedding"}
    if mixed:
        tasks[cpu.MODEL] = "completion"
    cpu.check_registry(port, tasks)

    rejected(port, "/v1/completions", {"model": MODEL, "prompt": "Hello", "stream": True},
             "model", "model_task_mismatch")
    rejected(port, "/v1/chat/completions",
             {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]},
             "model", "model_task_mismatch")
    for fields, param, code in [
        ({"input": []}, "input", "invalid_value"),
        ({"input": ["hello", "  "]}, "input", "invalid_value"),
        ({"input": ["hello"] * 33}, "input", "invalid_value"),
        ({"dimensions": 0}, "dimensions", "invalid_value"),
        ({"dimensions": WIDTH + 1}, "dimensions", "invalid_value"),
        ({"encoding_format": "base64"}, "encoding_format", "unsupported_value"),
    ]:
        rejected(port, "/v1/embeddings", {"model": MODEL, "input": "hello", **fields}, param, code)
    cpu.check_registry(port, tasks)
    compare(port, reference_vectors, [0])
    cpu.check_registry(port, tasks, MODEL)

    if mixed:
        rejected(port, "/v1/embeddings", {"model": cpu.MODEL, "input": "hello"},
                 "model", "model_task_mismatch")
        cpu.check_registry(port, tasks, MODEL)
        cpu.greedy_completion(port)
        cpu.check_registry(port, tasks, cpu.MODEL)

    # The second item exceeds 2048 positions once CLS and SEP are counted.
    # Preflight must reject the whole batch without evicting a resident decoder.
    rejected(port, "/v1/embeddings", {"model": MODEL, "input": ["hello", "hello " * 2047]},
             "input", "context_length_exceeded")
    cpu.check_registry(port, tasks, cpu.MODEL if mixed else MODEL)
    compare(port, reference_vectors, [1, 0], dimensions=31)
    cpu.check_registry(port, tasks, MODEL)
    cpu.request(port, f"/v1/models/{MODEL}/unload", {})
    cpu.check_registry(port, tasks)


def run(binary, checkpoint, completion_checkpoint=None):
    checkpoint = checkpoint.resolve(strict=True)
    models = [{"id": MODEL, "path": os.fspath(checkpoint), "task": "embedding",
               "execution_backend": "cpu", "weight_mode": "resident", "fit_policy": "exact",
               "memory_budget_bytes": 1024**3}]
    if completion_checkpoint is not None:
        models.append(cpu.completion_model(completion_checkpoint))
    vectors = reference(checkpoint)
    with cpu.isolated_server(binary, models) as port:
        check_server(port, vectors, completion_checkpoint is not None)
    print("PASS: Nomic f64 reference, error handling, batch, dimensions, unload, SIGTERM"
          + (", Nomic/Qwen3 switching" if completion_checkpoint is not None else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--completion-checkpoint", type=Path,
                        help="also exercise the pinned Qwen3-0.6B Q8_0 model on the same listener")
    args = parser.parse_args()
    run(args.binary, args.checkpoint, args.completion_checkpoint)
