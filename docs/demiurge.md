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
short role labels. Beholdd gives the CPU worker a sliding window of 512
bytes and emits up to 320 bytes per request by default. Generation is greedy.
Completion usage counts bytes. A full-window, 320-byte CPU smoke test took
about 165 seconds. Shorter completions are faster to test.

Antimatter can supply MCP tool definitions and tool results through its
standard connector. Beholdd includes the offered tool names and the tool
history in the byte prompt. It buffers tool-enabled replies for validation
before returning their output. To test against a known tool result, include
the result in the conversation.

## Human and MCP-assisted evaluations

Beholdd writes a request ID, checkpoint hash, elapsed time, byte counts,
tool counts, and finish status to
`~/.local/state/beholdd/demiurge/requests.jsonl`. Prompts, completions,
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

## Serving another checkpoint

Add an entry under `byte_models` in the server configuration. Each entry has
an `id`, `display_name`, `checkpoint`, `sha256`, `python` interpreter,
`worker`, and `implementation` pointing to the MoEoE source root. Use
`metrics_path` to opt into the request journal and `max_output_bytes` to set
the generation limit. The worker verifies the digest before safe CPU loading
and reuses one loaded checkpoint at a time. Use a new model ID for a new
checkpoint so that a recorded evaluation can always be replayed.
