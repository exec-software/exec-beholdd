# Wan video generation

Beholdd can serve Wan 2.2 TI2V-5B alongside its native text API. Beholdd owns the video queue,
job records, model process, cancellation, and generated files. Its initial video execution backend
is `diffusers-rocm`; see [runtime installation](../runtimes/media/README.md) for the pinned GPU
environment and checkpoint. Video execution uses PyTorch's allocator and is separate from the
native text runtime's `memory_budget_bytes` accounting. It does not unload text models for you.

Add an optional `video` section to the server configuration:

```yaml
models: []  # Existing text model entries can remain here.
video:
  model: Wan-AI/Wan2.2-TI2V-5B-Diffusers
  python: /absolute/path/to/wan-runtime/venv/bin/python
  worker: /absolute/path/to/beholdd/runtimes/media/worker.py
  model_dir: /absolute/path/to/Wan2.2-TI2V-5B-Diffusers
  output_dir: /absolute/path/to/private-video-jobs
  steps: 50
  guidance: 5.0
```

`models: []` runs a video-only server. Omitting `video` preserves the existing text-only behavior.
Use an unused loopback port when testing beside another server:

```sh
beholdd serve --config /absolute/path/to/config.yaml --host 127.0.0.1 --port 6780
```

The checkpoint loads lazily on the first render and is reused for subsequent jobs. Startup does
not allocate the GPU or download weights. Initial model loading can take several minutes.
Configure filesystem paths on the server; clients submit model IDs and generation settings.

## API

| Request | Result |
| --- | --- |
| `GET /v1/videos/models` | Configured video models and their execution backend. |
| `POST /v1/videos` | A queued job, returned with HTTP 202. |
| `GET /v1/videos/{id}` | Status, phase, progress, measured output, or an error. |
| `DELETE /v1/videos/{id}` | Cancellation of that job only. |
| `GET /v1/videos/{id}/content` | The completed MP4. |

Video models are separate from `/v1/models` and cannot be selected for chat completions.
`/v1/beholdd/info` also describes the configured video backend.

```json
{
  "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
  "prompt": "A quiet coastline at sunrise, gentle waves, fixed camera",
  "negative_prompt": "titles, watermarks",
  "size": "1280x704",
  "seconds": 4,
  "fps": 24,
  "steps": 50,
  "guidance": 5,
  "seed": 42
}
```

Requests may use numeric or string seconds. The default profile is 1280×704, 50 steps, and guidance
5. Wan TI2V-5B supports landscape 1280×704 and portrait 704×1280, matching its
[upstream supported sizes](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/__init__.py).
Dimensions are aligned down to the model's 32-pixel stride: a 1280×720 request produces 1280×704
and an adjustment note. Other resolutions return a client error; the server never silently
upscales a smaller request into a more expensive render.

Output records carry the actual dimensions, frame count, frame rate, duration, and seed. Frame
counts are aligned to the model's requirements, so actual duration can differ slightly from the
request. A brief integration check can use `size: "1280x704"`, `frames: 5`, and `steps: 2`; this
checks the runtime and media transport, not final visual quality. Requests below 33 frames include
a note recommending at least 33 frames for quality evaluation; their frame count is preserved.
Our local qualification used 1280×704, 33 frames, 50 steps, guidance 5, and seed 42 for a coastline
scene. All frames decoded to finite values and passed FFmpeg decoding; the first and last frames
showed coherent natural colors on visual inspection. Five-frame renders of the same scene were unsuitable for judging
quality. This is measured qualification guidance, not a universal model minimum. Explicit
per-request sampling settings and configured defaults remain supported.

The queue is serial, accepts eight active jobs, and keeps 100 finished job records. Each render
has a two-hour deadline. Cancellation first signals a safe model boundary, then terminates the
owned worker if necessary. Interrupted jobs are marked failed after a server restart and require
explicit resubmission. Output files are retained independently of history pruning.

In Antimatter, select the saved Beholdd connection in Movie's Wan settings. The client sends jobs,
shows progress, and saves clips into the one-off library or the selected shot. Closing the client
does not stop a separately managed Beholdd server.
