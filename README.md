# Beholdd

Beholdd runs language models locally on Linux. Start an HTTP server for
clients that use OpenAI-compatible chat completions, or embed the same
inference engine in a Rust application. The CPU backend runs dense and
mixture-of-experts Qwen3 models from GGUF checkpoints.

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
cargo build --release --locked -p beholdd-cli
"$CARGO_TARGET_DIR/release/beholdd" serve --config ./config.dev.example.yaml
```

You can check the service before downloading any weights. In a second
terminal, run

```sh
curl --fail http://127.0.0.1:6768/health
curl --fail http://127.0.0.1:6768/v1/beholdd/info
curl --fail http://127.0.0.1:6768/v1/models
```

The health response is `{"status":"ok"}`. The CPU build reports `qwen3` and
`qwen3moe` in its architecture list. The model registry lists `qwen3-0.6b`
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
covers request limits and unloading. The [tool guide](docs/serving.md#tools)
explains how a client can process and return tool results.

## Choose a runtime

| Use case | Configuration |
| --- | --- |
| Small CPU example | [Qwen3-0.6B](config.dev.example.yaml) loads resident weights on first use. |
| Larger coding model | [Qwen3-Coder-30B](config.example.yaml) specifies a 40 GB execution budget for a 32.48 GB checkpoint. Check available memory before use. |
| Keep fewer weights resident | Set `weight_mode: streaming` and configure [cache and prefetch budgets](docs/serving.md#configuration). |
| Call from Rust | [`beholdd-embed`](crates/beholdd-embed) exposes `Embed::from_config_path`, `generate`, and `generate_with` without an HTTP listener. |

The [memory policy](docs/adr/0001-fit-contract.md) accounts for weights,
caches, generation buffers, temporary backend storage, and headroom.
The runtime checks available memory and enforces the configured limit.
For native text serving, use GGUF files with a supported architecture tag.
The [format reader](crates/beholdd-format) also understands Safetensors.

### Optional backends and media

- [HAG](docs/hag-backend.md) provides experimental native AMDGPU execution.
  It requires an explicit feature and a matching device, model, and request
  profile. See the [configuration example](config.hag.example.yaml) and
  [tested configurations](docs/hag-qualification.md#public-source-scope).
- [Image](docs/image-generation.md), [video](docs/wan-video.md), and
  [audio](docs/audio-generation.md) generation use separately configured
  workers. Follow the [media setup guide](runtimes/media/README.md) for
  dependencies, weights, and resource requirements.
- [Vulkan operators](docs/research/native-acceleration.md) and
  [HIP benchmarks](tools/hip/README.md) measure individual operations.
  They do not establish end-to-end serving performance.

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
Choose an individual test using the [development guide](docs/development.md).
The repository includes a [vendored HAG snapshot](vendor/exec-hag).
See the [sync procedure](docs/hag-backend.md#source-ownership-and-reproducibility)
before updating it.

For implementation details, start with the [workspace crates](Cargo.toml),
[public build process](docs/public-release-build.md), [test records](docs/research/README.md),
and [roadmap](ROADMAP.md).

## Contributing and license

[Contributing](CONTRIBUTING.md) · [Contributors](CONTRIBUTORS.md) ·
[Security](SECURITY.md)

Beholdd is available under the [Apache License 2.0](LICENSE).
Model checkpoints retain their own licenses.

[Enterprise licensing and support](mailto:admin@executesoftware.com)
