# Demiurge in Antimatter

Beholdd publishes the configured display name and checkpoint SHA-256 in
`GET /v1/models`. Antimatter discovers the card through an OpenAI-compatible
source. The Demiurge test server on Beholder listens at
`http://127.0.0.1:6791/v1`. Select **Demiurge** in the model library for
the raw-Matrix baseline, **Demiurge (Matrix dose)** for the earlier
checkpoint, or **Demiurge (+2k raw Matrix)** for the continuation. Each
model ID is pinned to a specific checkpoint for reproducible comparisons.

Demiurge is a base byte model. For direct continuation, supply a story
opening or the beginning of a Matrix file. A single user prompt with no
tools is passed through verbatim. Multi-turn requests and tool results use
short role labels. Generation is greedy, with a sliding window of 512 bytes
and a default cap of 320 output bytes. Usage counts bytes. An incomplete or
malformed UTF-8 sequence is displayed with a replacement character.

## Standalone CPU serving

Use [config.demiurge.example.yaml](../config.demiurge.example.yaml) with the
standalone CLI or the embedded runtime. Set `path` to the original local
checkpoint and `demiurge.sha256` to its complete lowercase SHA-256 digest.
The example pins the baseline. Use a distinct ID and digest for each variant.

```sh
beholdd serve --config ./config.demiurge.example.yaml
```

To migrate an existing `byte_models` entry, put its `id` under `models` and
rename `checkpoint` to `path`. Move `display_name`, `sha256`, optional
`max_output_bytes` (1–512) and optional `metrics_path` into the nested
`demiurge` mapping. Drop the interpreter, implementation and worker paths.
Select CPU completion, resident weights, exact fit and zero streaming caches.
Remove the old entry to avoid duplicate model IDs. Relative paths resolve
beside the configuration file.

Beholdd reads a single snapshot of the original 17,130,905-byte grouped,
weighted MoEoE archive. It verifies the digest, ZIP layout, opaque metadata,
checksums and 46 finite FP32 storages. It never interprets pickle or launches
a worker. Other PyTorch layouts are rejected. The native decoder shares
admission and eviction with GGUF and Nomic, with a 48 MiB loading allowance
and 16 MiB workspace in addition to runtime headroom. It caches attention
only within one request. When the window slides it recomputes the remaining
prefix, so long completions from a full window are expensive. Start with
a short prompt and `max_tokens` of 8 to verify a deployment.

The optional [reference comparison](development.md#demiurge-checkpoint-comparison)
uses the previous worker to check outputs. Serving needs only the executable,
configuration and checkpoint.

Antimatter can supply MCP tool definitions and tool results through its
standard connector. Beholdd includes the offered tool names and the tool
history in the byte prompt. It buffers tool-enabled replies for validation
before returning their output. To test against a known tool result, include
the result in the conversation.

## Human and MCP-assisted evaluations

Set `metrics_path` to a dedicated JSONL file to record a request ID,
checkpoint hash, elapsed time, byte counts, tool counts and finish status.
The test deployment uses `~/.local/state/beholdd/demiurge/requests.jsonl`.
Omit the field to disable the journal. Use a regular file in an existing
private directory. The writer refuses symlinks, hard links, unrecognized
records and incomplete final lines. A journal error is reported to stderr
and leaves inference available. Prompts, completions,
arguments, and tool results stay out of this journal. Find the ID in the
HTTP response or the journal. Record an outcome with a case label from
the Beholdd repository.

```sh
python3 runtimes/byte_model/feedback.py <request-id> matrix-webview-01 partial --mcp observed
```

Use `--mcp verified` when you have confirmed that the tool result supports
the answer. Outcomes go to `feedback.jsonl` in the same state directory.
Both files can be joined on `request_id`. The fixed end-of-training reports
and sampled continuations stay in the MoEoE repository.

## Legacy worker configuration

Source builds with `managed-workers` retain the previous CPU worker. Add an entry under `byte_models` in the server configuration. Each entry has
an `id`, `display_name`, `checkpoint`, `sha256`, `python` interpreter,
`worker`, and `implementation` pointing to the MoEoE source root. Use
`metrics_path` to opt into the request journal and `max_output_bytes` to set
the generation limit. The worker verifies the digest before safe CPU loading
and reuses one loaded checkpoint at a time. Use a new model ID for a new
checkpoint so that a recorded evaluation can always be replayed.
