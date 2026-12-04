# Beholdd media runtime

This directory contains Beholdd's Wan 2.2 video and Z-Image Turbo image backends.
[Image generation setup and API](../../docs/image-generation.md) uses the same pinned GPU
environment and bounded process protocol through `image_worker.py`. The sections below describe Wan.
 Wan currently executes using
Diffusers/PyTorch under a worker supervised by Beholdd. The worker has a private JSONL process
interface; the Beholdd server exposes the video job API to clients such as Antimatter's Movie
universe. Client applications do not start the model process or need a companion project.

Wan's checkpoint loads on the first render and stays resident for later jobs. The pinned profile
uses a GPU for denoising and BF16 transformer/text-encoder weights. VAE decoding defaults to tiled
FP32 on CPU. It requires a working GPU runtime and fails visibly instead of silently starting
CPU inference. Downloads never occur during generation.

`BEHOLDD_WAN_VAE_DECODE` controls the decoder when Beholdd starts its worker:

- `auto` (default): tiled FP32 CPU decode until a full video GPU decoder profile is qualified.
- `cpu-fp32`: force the FP32 CPU baseline. Denoising still uses the GPU.
- `rocm-bf16`: explicitly opt into the experimental ROCm gfx1151 GPU decoder; an unsupported
  device is an error. MIOpen is disabled only during VAE decode because its BF16 3D convolutions
  produced non-finite tiles on real video latents. The caller's backend flag is restored afterward,
  including on errors. This mode remains experimental while broader video qualification continues.

Only `post_quant_conv` and `decoder` weights are converted to BF16. Latents are converted after
FP32 mean/std normalization, and decoded outputs return to FP32. GPU allocation or decode failures
surface as job errors; they do not silently switch to CPU. Changing this environment variable
requires restarting the owned worker. Every frame must contain only finite values before export;
invalid decoder output fails the job rather than becoming a black or corrupted video. A small
RGB-chart comparison alone did not establish full video decoder correctness.

## Installation

The current pinned dependency profile is **Linux x86_64, CPython 3.12, AMD gfx1151 / ROCm 7.14.1**.
Other GPU profiles need their own dependency qualification. Run from the source checkout or an
installed resources directory containing `tools/` and `runtimes/`:

```sh
python3 tools/install-media-runtime.py --runtime-dir /absolute/path/to/wan-runtime
```

The runtime destination must allow executable files and native-library mappings, with at least
7 GiB free for a fresh installation. The installer checks these requirements before copying.
A share mounted `noexec` is suitable for model weights and generated media, but not this Python
environment. It does not change mount options. Resume staging must also be executable and on the
same filesystem as its final destination.

This installs the exact third-party versions and archive hashes in
`requirements-rocm-gfx1151.txt`. To reuse an already tested environment without downloading its
dependencies again:

```sh
python3 tools/install-media-runtime.py \
  --runtime-dir /absolute/path/to/wan-runtime \
  --adopt-env /absolute/path/to/existing-python-environment
```

Adoption requires every pinned package at the expected version and copies only files listed by
those distributions. It excludes editable packages, import hooks, project code, environment
entrypoints, and bytecode. Files are copied rather than linked, so removing the source environment
does not affect Beholdd. Installation uses a staging directory and preserves an existing target
by refusing to overwrite it. `runtime.json` records the installed package set and manifest digest.

Adoption uses bounded parallel copies without timestamp or extended-attribute preservation, which
keeps network-mounted runtime folders practical. Payloads are checked against their installed-file
hashes and sizes. If adoption is interrupted, its staging directory is preserved; resume it with
the same command plus `--resume-staging /absolute/path/printed-by-installer`. Already copied files
are reused only after hash and size verification. `--workers` controls concurrency from 1 to 32
(default 16). The source environment is never changed.

The runtime directory contains `venv/bin/python` and any required native loader aliases in `lib/`.
The copied interpreter remains dependent on the host's Python 3.12 standard library and Linux
system libraries; this is an installation on the current machine, not a portable binary package.

Configure the complete downloaded checkpoint folder in Beholdd's video settings. The manifest pins
`Wan-AI/Wan2.2-TI2V-5B-Diffusers` revision
`b8fff7315c768468a5333511427288870b2e9635` and the expected sizes of its 20 runtime files. The
installer neither downloads nor moves model weights. Size validation detects incomplete downloads;
it is not a cryptographic integrity check of the checkpoint.

## Process contract

`worker.py --model-dir ABSOLUTE_PATH --output-dir ABSOLUTE_PATH` runs under the owned interpreter
with `-I -u`. Its stdout is JSONL only, including native-library diagnostics being redirected to
stderr. Messages are limited to 32 KiB. Only one render can be active.

- `render`: `{ "type": "render", "id": "job-id", "request": { ... } }`
- `cancel`: `{ "type": "cancel", "id": "job-id" }`
- `shutdown`: `{ "type": "shutdown" }`

The request accepts prompt, negative prompt, width, height, seconds, fps, seed, steps, and guidance.
A bounded `frames` override permits short runtime qualification jobs. The model supports
1280×704 landscape or 704×1280 portrait dimensions after 32-pixel alignment; other resolutions
are rejected. The default is 1280×704 with 50 denoising steps and guidance 5, following the
[Wan TI2V-5B model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers).
Frames follow Wan's `4n + 1` requirement. Lower step counts and guidance remain explicit advanced
options; guidance at or below 1 disables classifier-free guidance and negative conditioning.
Passing a transport or short-clip smoke test alone does not establish visual generation quality.

The worker emits `ready`, then job-scoped `progress` events, and one terminal `result`, `error`, or
`cancelled` event. Error events carry `message`. A result contains a relative media path
`<job-id>/video.mp4`, actual dimensions/frame count/rate/duration/seed, and adjustment notes.
Beholdd validates the owned output path and size before exposing its content through the video API.
The Movie client then attaches the clip to a shot or its one-off library.

Cancellation is checked between denoising steps and before/after export. An ongoing checkpoint
load or VAE decode reaches its next safe boundary first; Beholdd can terminate its owned worker
after its cancellation deadline. Closing a client does not stop the inference server.

ROCm expandable allocations retain DMA-BUF file descriptors. The worker raises its soft open-file
limit toward 65,536 within the existing hard limit and warns if the host prevents that. A low
descriptor limit can otherwise appear as a GPU memory error despite available VRAM.

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s runtimes/media -p 'test_*.py' -v
```

These tests use fake pipelines and temporary directories. They cover request validation, output
metadata, cancellation, serial execution, protocol isolation, descriptor preparation, and independent
dependency adoption without loading weights or using a GPU.

The process envelope can support later image-model adapters; image documents, layers, masks, and
editing operations belong to their own universe rather than Movie's shot/take storage.
