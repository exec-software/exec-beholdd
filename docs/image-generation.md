# Image generation

Beholdd serves **Z-Image Turbo** through a managed Diffusers/PyTorch GPU worker. The image
queue uses the same bounded, persistent process lifecycle as video, with its own configuration,
output directory, model catalog, and cancellation. This backend does not claim native HAG
arithmetic or native text allocator accounting.

The [official checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is a 6B Apache-2.0
text-to-image model. Its default nine scheduler steps produce eight model evaluations, with
guidance fixed at zero. It generates new images; it does **not** implement instruction editing,
inpainting, reference images, or masks. Antimatter's layer editor supplies conventional editing.

## Installation

Install the [pinned media environment](../runtimes/media/README.md). An existing Beholdd Wan
environment can be reused by this worker; it already contains the required ZImagePipeline.
Keep executable libraries on an executable filesystem. Model files can live on a separate data
volume. No weights or third-party Python code are fetched while serving requests.

Download the pinned model, with resumable transfers and SHA-256 verification:

```sh
python3 tools/download-image-model.py --model-dir /absolute/path/to/Z-Image-Turbo
python3 tools/download-image-model.py --model-dir /absolute/path/to/Z-Image-Turbo --verify-only
```

The manifest pins revision `f332072aa78be7aecdf3ee76d5c247082da564a6` and 20 files totaling
32,848,319,217 bytes. Transformer and text weights execute in BF16; the image VAE stays FP32.
The worker streams loading directly to GPU to avoid staging the whole checkpoint in system RAM.

```yaml
models: []
image:
  model: Tongyi-MAI/Z-Image-Turbo
  python: /absolute/path/to/media-runtime/venv/bin/python
  worker: /absolute/path/to/beholdd/runtimes/media/image_worker.py
  model_dir: /absolute/path/to/Z-Image-Turbo
  output_dir: /absolute/path/to/private-image-jobs
  steps: 9
```

Start on an unused local port, or add the image section to an existing server configuration:

```sh
beholdd serve --config /absolute/path/to/config.yaml --host 127.0.0.1 --port 6781
```

An omitted image section leaves image generation disabled. The model loads on its first request
and stays warm. Image and video workers have independent allocators; budget GPU memory for both
before using them concurrently. No other model or server is automatically unloaded.

## API

| Request | Response |
| --- | --- |
| `GET /v1/images/models` | Configured image models, defaults, and bounds. |
| `POST /v1/images` | HTTP 202 with the persisted queued job. |
| `GET /v1/images/{id}` | Status, phase, progress, output metadata, or error. |
| `DELETE /v1/images/{id}` | Cancels only that job. |
| `GET /v1/images/{id}/content` | Completed PNG, at most 32 MiB. |

```json
{
  "model": "Tongyi-MAI/Z-Image-Turbo",
  "prompt": "A quiet coastline at sunrise, natural colors, gentle waves",
  "width": 1024,
  "height": 1024,
  "steps": 9,
  "seed": 42
}
```

Dimensions must be multiples of 16, between 256 and 1536. Steps range from 2 to 20; 9 is the
quality default. Seed is optional and must be an unsigned 32-bit integer. Prompts contain at most
4,000 characters. Unsupported fields are rejected instead of silently ignored.

Statuses are `queued`, `in_progress`, `completed`, `failed`, and `cancelled`. Progress phases
include `loading`, `generating`, `decoding`, and `exporting`. Completed output contains
`width`, `height`, `seed`, and `format: "png"`. Image models stay separate from `/v1/models`.

The queue accepts eight active jobs, runs one at a time, and retains 100 completed records.
Restarted interrupted jobs fail visibly and are never resubmitted without a new request.
Cancellation signals the model, then terminates only its owned process if it fails to respond.
The worker checks finite decoded pixels before exporting, and the server checks confined paths,
PNG dimensions, and output metadata before exposing a file.

On ROCm gfx1151, the VAE decoder temporarily disables MIOpen convolution, following the
non-finite-pixel issue found during Wan qualification. The backend flag is restored afterward;
the transformer's normal attention backend is unchanged.

## Qualification

A real 1024×1024, nine-step, seed-42 generation passed through the public asynchronous API on
ROCm gfx1151. The decoded PNG contained finite pixels, its actual size matched the requested
size, and visual inspection showed a coherent sunlit studio with the requested sea view, art
supplies, plant, and natural colors. Cold loading the pinned checkpoint from an SMB volume took
340 seconds; generation, decoding, and export then took approximately 48 seconds. This is one
qualification run, not a steady-state performance benchmark. Later requests reuse the loaded
model. Queued cancellation and repeated cancellation were also verified without disturbing the
active generation.
