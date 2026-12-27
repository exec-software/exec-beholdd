# Beholdd

Beholdd runs language models locally on Linux. Start an HTTP server for
clients that use OpenAI-compatible chat completions, or embed the same
inference engine in a Rust application. The CPU backend runs dense and
mixture-of-experts Qwen3 models from GGUF checkpoints. It also supports
[embeddings](docs/serving.md#text-embeddings), [image questions](docs/serving.md#image-chat)
and [Demiurge byte completion](docs/demiurge.md).

Choose how much memory a model may use and whether to keep its weights in
memory or read them on demand. If a request cannot run within those limits,
Beholdd reports the reason. It does not silently reduce precision or send
the request to another inference service.

[Serving guide](docs/serving.md) · [Rust embedding](docs/serving.md#in-process-embedding) ·
[Development guide](docs/development.md) ·
[Support Execute Software on Ko-fi](https://ko-fi.com/execsoftware)

## Start a local server

Use Linux, a current stable Rust toolchain with Cargo, and a native C compiler
and linker. The CPU build needs no GPU SDK. Run these commands from the
repository root to start the server with the small Qwen3 configuration.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
cargo build --release --locked -p beholdd-cli --no-default-features
"$CARGO_TARGET_DIR/release/beholdd" serve --config ./config.dev.example.yaml
```

This standalone build runs without Python or media workers. You can check
the service before downloading any weights. In a second terminal, run

```sh
curl --fail http://127.0.0.1:6768/health
curl --fail http://127.0.0.1:6768/v1/beholdd/info
curl --fail http://127.0.0.1:6768/v1/models
```

The health response is `{"status":"ok"}`. The CPU architecture list includes
`qwen3`, `qwen3moe` and `qwen3vl`. The model registry lists `qwen3-0.6b`
as unloaded and unverified until the first completion binds the checkpoint.
Keep the listener on loopback unless you provide authentication and network
access controls.

## Send a chat request

Obtain a **Qwen3-0.6B Q8_0 GGUF** checkpoint under its own license.
Beholdd does not download weights. Stop the server, copy the example to a
local configuration, and set the model’s `path` to your file.

```sh
mkdir -p .beholdd/models
cp -n config.dev.example.yaml .beholdd/config.yaml
```

Paths resolve relative to the YAML file. With the example unchanged, place
the checkpoint at `.beholdd/models/Qwen3-0.6B-Q8_0.gguf`. The example uses a
3 GiB execution budget including 1 GiB of headroom. Use local, non-rotational
storage that passes the [storage checks](docs/serving.md#configuration).

Restart the server in the same shell.

```sh
"$CARGO_TARGET_DIR/release/beholdd" serve --config .beholdd/config.yaml
```

In the second terminal, request a short reply.

```sh
curl --fail-with-body http://127.0.0.1:6768/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b",
    "messages": [{"role": "user", "content": "What is a byte?"}],
    "max_tokens": 64,
    "temperature": 0
  }'
```

The first request includes loading time. Set `"stream": true` and use
`curl -N` to receive server-sent events. The [HTTP reference](docs/serving.md#http-api)
covers [raw completions](docs/serving.md#raw-text-completions), request
limits and unloading. The [tool guide](docs/serving.md#tools)
explains how a client can process and return tool results.

## Choose a runtime

| Use case | Configuration |
| --- | --- |
| Small CPU example | [Qwen3-0.6B](config.dev.example.yaml) loads resident weights on first use. |
| Larger coding model | [Qwen3-Coder-30B](config.example.yaml) specifies a 40 GB execution budget for a 32.48 GB checkpoint. Check available memory before use. |
| Qwen3-VL-8B-Instruct text | Use the [text configuration](config.qwen3vl-text.example.yaml) and [matching GGUF profile](docs/serving.md#qwen3-vl-8b-text-only). |
| Image chat | Pair the [8B language model and F16 projector](config.vision.example.yaml) for [one inline PNG or JPEG](docs/serving.md#image-chat). |
| Text generation and embeddings | Serve Qwen3 and [Nomic Embed Text v1.5 F16](config.embedding.example.yaml) on the same listener. |
| Byte completion | Point [the Demiurge configuration](config.demiurge.example.yaml) at the original hash-pinned `.pt` checkpoint. The native Rust reader and decoder run on CPU. |
| Keep fewer weights resident | Set `weight_mode: streaming` and configure [cache and prefetch budgets](docs/serving.md#configuration). |
| Call from Rust | [`beholdd-embed`](crates/beholdd-embed) exposes `Embed::from_config_path`, `generate`, and `generate_with` without an HTTP listener. |

The [memory policy](docs/adr/0001-fit-contract.md) accounts for weights,
caches, generation buffers, temporary backend storage, and headroom.
The runtime checks available memory, cgroup limits and storage before
admitting a model. The default `exact` policy preserves checkpoint precision.
Use `refuse` to report a shortfall. A `degrade` request that would require a
change in model semantics still fails because that executor is unavailable.

Choose a GGUF file with a supported architecture tag. Beholdd uses its own
tokenizers and kernels for GGUF generation and embeddings.
No llama.cpp executable or library is required. See the
[IQ codebook attribution](crates/beholdd-kernel/src/iquant_tables.rs).
The [format reader](crates/beholdd-format) also understands Safetensors.

### Other CPU profiles

The [offline image command](docs/serving.md#offline-image-questions) also
reads local PPM and BMP files. The experimental Qwen3.6-35B-A3B image pair
requires its own Q8_0 language model and BF16 projector. Both pairs run on
CPU and accept still images only.

The [experimental text configuration](config.experimental-text.example.yaml)
covers Phi-4 14B, Phi-4 Reasoning Plus, Phi-4 Mini Instruct, Nemotron 3 Nano 4B,
Qwen3-Coder-Next and Qwen3.6-35B-A3B without a projector. All six
[CPU profiles](docs/serving.md#experimental-text-profiles) await qualification.
Separate research covers MiMo correctness and an
[offline Nemotron Super CPU decoder](docs/research/native-nemotron-super.md).

### Moving off the legacy server

Start Beholdd with its own configuration on port 6768. The older supervisor
on port 6767 uses a different schema and may launch external backends.
Move one model at a time. Check its `execution_backend` in `/v1/models`,
send a completion or embedding request, then verify the observed `loaded`
state before retiring the previous deployment. For an isolated check with
a pinned fixture and an empty executable search path, follow the
[standalone CPU smoke test](docs/development.md#standalone-cpu-smoke-test).

### Optional backends and media

- [HAG](docs/hag-backend.md) provides experimental native AMDGPU execution.
  Add `--features hag-native` to the build and explicitly select HAG for
  a matching device, model and request profile. A legacy backend name
  alone cannot select HAG. See the [configuration example](config.hag.example.yaml) and
  [tested configurations](docs/hag-qualification.md#public-source-scope).
- For [legacy byte](docs/demiurge.md), [image](docs/image-generation.md),
  [video](docs/wan-video.md) or [audio](docs/audio-generation.md) workers,
  omit `--no-default-features` to enable the default `managed-workers`
  feature. The same choice applies when building `beholdd-embed` separately.
  Follow the [media setup guide](runtimes/media/README.md) for dependencies,
  weights, and resource requirements.
- [Vulkan operators](docs/research/native-acceleration.md) and
  [HIP benchmarks](tools/hip/README.md) measure individual operations.
  They do not establish end-to-end serving performance. Vulkan also has
  bounded routed-MoE tests. The HIP wrappers require explicit `ROCM_CORE`
  and `ROCWMMA_INCLUDE` paths and the documented toolchain.

### HAG experiments and qualification

Follow the [HAG qualification procedure](docs/hag-qualification.md) before
moving traffic. The dense Qwen3 results apply only to the tested fixtures,
devices, context positions and requests. The 16k admission and attention
checks do not establish full-context serving. OpenMythos and Qwen3.5 remain
experimental. Some historical Antimatter profiles require unavailable client
commits. The [public source scope](docs/hag-qualification.md#public-source-scope)
identifies standalone profiles that run independently of that history.

Qwen3-VL defaults to CPU. The opt-in [experimental HAG text profile](docs/qwen3vl-hag-coverage.md#experimental-text-serving)
exposes the resident decoder for supervised HTTP and embedded tests.
The [measured text comparisons](docs/qwen3vl-hag-coverage.md#gpu-decode-results)
do not establish serving or image qualification.

- The [8B probe](docs/qwen3vl-hag-coverage.md#stream-the-language-matrices)
  streams 254 packed language matrices. The [device FFN](docs/qwen3vl-hag-coverage.md#keep-feed-forward-activations-on-the-device)
  keeps intermediate activations on the device. The [resident text graph](docs/qwen3vl-hag-coverage.md#resident-text-graph)
  also keeps attention, normalization, residuals and the KV cache there.
- The [single-image diagnostic](docs/qwen3vl-hag-coverage.md#single-image-hag-path)
  pairs the F16 encoder with the resident decoder and can compare intermediate
  features with CPU results. The [unified queue](docs/qwen3vl-hag-coverage.md#unified-image-queue)
  keeps the merged embedding and all three DeepStack matrices on one queue.
- The [weight cache](docs/qwen3vl-hag-coverage.md#packed-weight-cache) reuses
  decoder and vocabulary tiles across prompt chunks, tokens and requests on
  a prepared graph. With [`--batch-rows`](docs/qwen3vl-hag-coverage.md#sharing-fences-across-independent-rows),
  two or four independent projections share a single fence.

The [recorded CPU client test](docs/serving.md#recorded-product-client-gate)
took about 27 minutes to generate two replies and process a tool result.
The service then hit its runtime limit. The test left shutdown behavior
and production latency unverified.

## Development and tests

Run the Rust library tests without a checkpoint or GPU. The `--lib` flag
keeps optional hardware examples out of this build.

```sh
cargo test --workspace --locked --lib
```

For changes to the Python tools, run
`python3 -m unittest discover -s tools -p 'test_*.py'` with Python 3.11 or
newer and NumPy installed. The [release build](tools/release/python-wheel.json)
pins NumPy 2.4.6 for Python 3.12.

Some ignored tests require specific checkpoints, devices, or resource limits.
Choose an individual test using the [development guide](docs/development.md)
and its optional Linux resource supervisor. Supply the documented fixtures
and resource limits before setting `BEHOLDD_QWEN3_DENSE_MODEL` or
`BEHOLDD_QWEN3_CODER_MODEL` for real-checkpoint tests.

The repository includes a [vendored HAG snapshot](vendor/exec-hag).
A normal build needs no sibling checkout.
See the [sync procedure](docs/hag-backend.md#source-ownership-and-reproducibility)
before updating it.

The manual [Linux build](docs/public-release-build.md) produces separate CPU
and HAG artifacts from a clean commit with hardware-free checks, an older
glibc toolchain and dependency notices. Publication and hardware qualification
are separate steps. See the [test records](docs/research/README.md),
[project notebook](notebook/Index.md) and [roadmap](ROADMAP.md) for scope,
results and outstanding checks.

### [Workspace crates](Cargo.toml)

| Crate | Responsibility |
| --- | --- |
| `beholdd-core` | Tensor and quantization types |
| `beholdd-format` | Checkpoint parsing and validated weight ranges |
| `beholdd-kernel` | Numerical operators |
| `beholdd-backend` | CPU and experimental device execution |
| `beholdd-model` | Model binding, tokenization and forward execution |
| `beholdd-memory` | Fit planning, residency, caches and storage inspection |
| `beholdd-runtime` | Configuration, model registry and generation scheduling |
| `beholdd-server` | HTTP protocol and native tool-call translation |
| `beholdd-embed` | In-process inference |
| `beholdd-cli` | Server executable |

## Contributing and license

[Contributing](CONTRIBUTING.md) · [Contributors](CONTRIBUTORS.md) ·
[Security](SECURITY.md)

Beholdd is available under the [Apache License 2.0](LICENSE).
Model checkpoints retain their own licenses.

[Enterprise licensing and support](mailto:admin@executesoftware.com)

## Source package

[Package Beholdd with Djinn](docs/djinn.md).
