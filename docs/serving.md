# Native serving

beholdd v2 now has one path from an HTTP or embedded request to its native kernels. This
M3 slice is implemented. Real-checkpoint serving, SSE, tool translation and execution,
worker-liveness, embedded/HTTP parity, and product-client result replay gates have passed
for the documented local Qwen3-Coder-30B path. This is a scoped integration result, not a
claim of production throughput or a clean service-lifecycle test.

The current native boundary is intentionally narrow:

- GGUF checkpoints with `general.architecture: qwen3moe` only;
- CPU execution through beholdd's own model, memory, backend, and kernel crates;
- exact resident or exact streamed checkpoint bytes, selected explicitly;
- lazy model loading and process-observed `loaded` state;
- OpenAI-compatible health, model-list, and chat-completion routes;
- deterministic Qwen3-Coder chat and native tool-call translation; and
- the same `NativeRuntime` available in process through `beholdd-embed`.

There is no subprocess or compatibility fallback. An unsupported architecture, unsafe
storage device, impossible memory plan, unsupported request value, or malformed native
tool call is an error.

## Start the server

Place the checkpoint at the path named by `config.example.yaml`, or copy the example and
change its path. Relative checkpoint paths resolve relative to the configuration file,
not the process working directory.

```sh
beholdd serve --config ./config.example.yaml
```

The complete command is:

```text
beholdd serve [--config PATH] [--host HOST] [--port PORT]
```

When `--config` is omitted, beholdd reads `$BEHOLDD_HOME/config.yaml`, or
`$HOME/.beholdd/config.yaml` when `BEHOLDD_HOME` is unset. The default listener is
`127.0.0.1:6768`. Port 6768 is deliberate: the legacy v1 `exec-bog` service remained
untouched on 6767 during the completed v2 gate. Use explicit overrides when another
isolated listener is needed:

```sh
beholdd serve --config ./config.example.yaml --host 127.0.0.1 --port 6770
```

Creating the runtime registers configured IDs but does not open or allocate a model. The
first `/v1/chat/completions` request for an ID performs storage checks, binds the GGUF and
tokenizer, makes a fit plan, and materializes the configured weight source. With the
resident example that first request reads the full 32.48 GB checkpoint, so startup
latency belongs to that request. `/v1/models` reports `loaded: false` before it and probes
the live bound model/weight source for `loaded: true` afterward.

M3 keeps at most one model bound in a `NativeRuntime`. Before a request loads or uses its
selected ID, the runtime evicts every other bound model (including resident weights,
streaming caches, and prefetch workers). Switching IDs therefore reloads the model on its
next request. This explicit policy prevents independently forecast per-model budgets from
stacking into an unaccounted process-wide allocation; multi-model concurrent residency
requires a future global reservation scheduler.

## Configuration

Configuration is strict YAML. Unknown fields, duplicate model IDs, invalid enum values,
inconsistent prefetch limits, and resident configurations with nonzero streaming caches
are rejected. The root fields are:

| field | required/default | meaning |
|---|---|---|
| `models` | default `[]` | Models exposed by this process. |
| `memory_budget_bytes` | optional | Default hard execution budget for each model. A model entry may override it. If neither is set, the runtime uses half of the currently available memory. |
| `runtime_headroom_bytes` | default `4294967296` (4 GiB) | Default allowance for indexes, stacks, executable mappings, and allocator overhead. |

Each `models` entry accepts exactly these fields:

| field | required/default | meaning |
|---|---|---|
| `id` | required | Stable string used by the API and embedded requests. IDs must be unique, nonempty, and have no surrounding whitespace. |
| `path` | required | Only GGUF file, or first shard of a split GGUF. Relative paths resolve beside the YAML file. |
| `weight_mode` | default `streaming` | `streaming` reads exact weight ranges on demand; `resident` materializes every encoded weight before generation. |
| `fit_policy` | default `exact` | One of `exact`, `degrade`, or `refuse`. The current serving target uses `exact`; if semantic degradation would be required, the runtime still refuses because no degradation executor is present. |
| `memory_budget_bytes` | optional | Per-model hard budget, overriding the root value. The runtime also refuses a budget larger than memory currently available to the process. |
| `runtime_headroom_bytes` | optional | Per-model override of the root runtime allowance. |
| `allow_unsafe_storage` | default `false` | When false, refuse network, rotational, mixed, or unidentified checkpoint storage. Set true only as an explicit acceptance of that I/O risk. |
| `pinned_cache_bytes` | default `0` | Streaming cache for the repeated cyclic weight prefix. |
| `demand_cache_bytes` | default `0` | Streaming LRU cache for data-dependent reads such as routed experts. |
| `prefetch_bytes` | default `0` | Bytes reserved for speculative reads. |
| `prefetch_queue_depth` | default `0` | Maximum outstanding speculative requests. |
| `prefetch_workers` | default `0` | Maximum concurrent speculative reads. |
| `near_miss_prefetch` | default `false` | Enable the measured experimental near-miss expert prefetch policy. |

`prefetch_bytes`, `prefetch_queue_depth`, and `prefetch_workers` must be either all zero or
all nonzero. In `resident` mode every streaming cache and prefetch field must be zero. In
`streaming` mode those byte limits are requested maxima: the exact fit planner can cap
them to the remaining authorized budget.

The checked-in example is deliberately explicit:

```yaml
# Proven inside a separate 48 GiB no-swap service cap.
memory_budget_bytes: 40000000000
runtime_headroom_bytes: 4294967296 # 4 GiB

models:
  - id: qwen3-coder-30b
    path: models/qwen3-coder-30b/Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf
    weight_mode: resident
    fit_policy: exact
    allow_unsafe_storage: false
    pinned_cache_bytes: 0
    demand_cache_bytes: 0
    prefetch_bytes: 0
    prefetch_queue_depth: 0
    prefetch_workers: 0
    near_miss_prefetch: false
```

The model is labelled 30B parameters, just below the preferred 32B–120B testing band,
and its Q8_0 checkpoint occupies 32,483,934,528 bytes. It is currently the only validated
native-serving checkpoint. Qwen3.6 (`qwen35moe`), Qwen3-Coder-Next (`qwen3next`), and
GPT-OSS (`gpt-oss`) are different architectures and are rejected today.

## HTTP API

The server currently exposes three routes:

| method and path | result |
|---|---|
| `GET /health` | `{"status":"ok"}`; does not load a model. |
| `GET /v1/models` | OpenAI-style model list with beholdd's observed `loaded` boolean on each entry. |
| `POST /v1/chat/completions` | Non-streaming JSON or SSE chat completion. The first request lazily loads its model. |

Check health and configured residency:

```sh
curl -s http://127.0.0.1:6768/health
curl -s http://127.0.0.1:6768/v1/models
```

Make a deterministic non-streaming completion:

```sh
curl -s http://127.0.0.1:6768/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen3-coder-30b",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

`temperature` must be omitted or exactly `0`; sampling is not yet implemented.
`max_tokens` defaults to 512 and must be between 1 and 8192. Message content is currently
a string or null, not a multimodal content array.

For SSE, add `stream: true` and keep curl's output unbuffered:

```sh
curl -N http://127.0.0.1:6768/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen3-coder-30b",
    "messages": [{"role": "user", "content": "Count from one to five."}],
    "max_tokens": 64,
    "stream": true
  }'
```

Text deltas are emitted as `chat.completion.chunk` events. A final chunk carries the
finish reason, followed by `data: [DONE]`; a keepalive comment is sent every ten seconds
while generation is quiet. Tool generations are validated as a complete native tool
block before their translated tool-call delta is emitted.

## Tools

Clients send standard OpenAI function definitions. beholdd validates their supported
JSON Schema subset and renders the exact Qwen3-Coder native template. The real-checkpoint
gate pins the selected GGUF's 6,722-byte
`tokenizer.chat_template` (FNV-1a64 `a72a487d0e223214`) in addition to the checkpoint's
documented SHA-256. A different Qwen-family template is not assumed wire-compatible.

The model's native call grammar is:

```text
<tool_call>
<function=function_name>
<parameter=argument_name>
argument value
</parameter>
</function>
</tool_call>
```

Definitions are rendered inside Qwen's `<tools>` block, and subsequent tool results are
rendered as `<tool_response>` blocks. Native output is parsed, checked against the
requested function name and schema, and returned as OpenAI `tool_calls`; malformed or
unknown calls never fall through as ordinary prose.

```sh
curl -s http://127.0.0.1:6768/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen3-coder-30b",
    "messages": [{"role": "user", "content": "What is the weather in Detroit?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string", "description": "City name"}
          },
          "required": ["city"],
          "additionalProperties": false
        }
      }
    }],
    "max_tokens": 128,
    "temperature": 0
  }'
```

The accepted schema keywords are `type`, `description`, `enum`, `properties`, `items`,
`additionalProperties`, and `required`. The top-level parameter schema must have
`type: object`. After executing a returned call, append the assistant message containing
its `tool_calls` and then a `role: tool` message with the matching `tool_call_id` before
asking for the final response.

### Recorded product-client gate

On 2026-08-25, pushed beholdd code HEAD `c75a9a8` served the documented resident
`qwen3-coder-30b` checkpoint from local NVMe to disposable Stringboard `a737bfd`.
The tool loop used non-streaming `provider.complete()`; Stringboard exposed Imagine's
own event stream over SSE, while beholdd's native SSE route was validated separately.
Imagine made exactly one `write_file` call: `path` was `smoke.txt` and `content` was
`"beholdd v2 timeout fixed\n"`. The client wrote 25 bytes, replayed the result, received
`Done.`, and completed one build in 1,622,970 ms. A rerun with port 6768 down reused
that result in 2 ms without a model call or any artifact or ledger change. The full
artifact identity, containment record, and M3.1/M3.2 evidence are in
[the roadmap](../ROADMAP.md#m3--serving).

This narrow two-completion smoke barely fit a 30-minute guard. The inference/build result
completed, but the guarded service then reached `RuntimeMax` and exited with timeout
status 143; do not treat that supervisor lifecycle as a clean pass. At this CPU speed, a
worst-case default 24-round workflow is not viable. The gate covers the loopback-local
server and the schema subset documented above, not a broader deployment surface.

## In-process embedding

`beholdd-embed` wraps the same `NativeRuntime`; it does not start a daemon, bind a port,
or use HTTP. Embedded requests therefore share model loading, storage refusal, fit
planning, serialization, token generation, and observed residency with the server.

```rust
use std::path::Path;

use anyhow::Result;
use beholdd_embed::{Embed, GenerateRequest};

fn run() -> Result<()> {
    let runtime = Embed::from_config_path(Path::new("config.example.yaml"))?;
    let request = GenerateRequest {
        model: "qwen3-coder-30b".into(),
        prompt: concat!(
            "<|im_start|>user\n",
            "Reply with one short sentence.<|im_end|>\n",
            "<|im_start|>assistant\n"
        )
        .into(),
        max_new_tokens: 64,
    };

    let generation = runtime.generate_with(request, |text| {
        print!("{text}");
        Ok(())
    })?;
    eprintln!("\n{} completion tokens", generation.completion_tokens);
    Ok(())
}
```

The embedded boundary accepts an already-rendered prompt. Chat and tool protocol
translation remains owned by `beholdd-server`; embedders that need that protocol should
render it explicitly rather than sending HTTP back into the same process.
