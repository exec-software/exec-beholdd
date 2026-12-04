# Audio generation

Beholdd owns asynchronous music, sound-effect, and narration generation. These are separate
operations from chat inference. The first implementation uses managed Python/PyTorch with
ROCm for music and sound effects and CPU inference for narration; it does not claim native
HAG audio kernels. No exec-movie service or hosted inference subscription is required.

| Kind | Model | Model license | Output |
| --- | --- | --- | --- |
| Music and instrumentals | [ACE-Step XL Turbo](https://huggingface.co/ACE-Step/acestep-v15-xl-turbo-diffusers) | MIT | 48 kHz stereo WAV |
| Sound effects and ambience | [MOSS SoundEffect v2](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) | Apache-2.0 | 48 kHz mono WAV |
| Speech and narration | [Kokoro 82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 | 24 kHz mono WAV |

Model licenses remain separate from Beholdd's license. The downloader pins official model
revisions and checks SHA-256 for every downloaded file. It downloads weights and configuration,
not executable remote model code. The MOSS implementation is installed from a pinned upstream
Git revision. Kokoro and MOSS tensor checkpoints are loaded by their managed dependencies.

## Installation

First install the managed ROCm media runtime described in [Wan video](wan-video.md). The audio
overlay shares its large GPU libraries read-only, with separate audio dependencies. Keep the
base runtime installed. On Linux x86-64/Python 3.12:

```sh
python3 tools/install-audio-runtime.py --base-runtime /srv/beholdd/media-runtime --runtime-dir /srv/beholdd/audio-runtime
python3 tools/download-audio-model.py --kind music --model-dir /srv/models/ace-step-xl
python3 tools/download-audio-model.py --kind effects --model-dir /srv/models/moss-soundeffect
python3 tools/download-audio-model.py --kind speech --model-dir /srv/models/kokoro
```

Weights total approximately 22 GB. They may live on a network share; Python and native libraries
must live on an executable local filesystem. Cold loading over network storage can take several
minutes. Each worker keeps its own model warm after completion. The music and effects workers
need sufficient GPU memory in addition to any running image, video, or chat models. Native text
memory limits do not constrain Python allocations. Each model has a bounded queue; clients should
serialize generation when operating near the GPU memory limit.

Configure the architectures you have installed. Every model needs a unique output directory:

```yaml
models: []
audio:
  models:
    - model: ACE-Step/acestep-v15-xl-turbo-diffusers
      python: /srv/beholdd/audio-runtime/venv/bin/python
      worker: /srv/beholdd/source/runtimes/media/audio_worker.py
      model_dir: /srv/models/ace-step-xl
      output_dir: /var/lib/beholdd/audio/music
    - model: OpenMOSS-Team/MOSS-SoundEffect-v2.0
      python: /srv/beholdd/audio-runtime/venv/bin/python
      worker: /srv/beholdd/source/runtimes/media/audio_worker.py
      model_dir: /srv/models/moss-soundeffect
      output_dir: /var/lib/beholdd/audio/effects
    - model: hexgrad/Kokoro-82M
      python: /srv/beholdd/audio-runtime/venv/bin/python
      worker: /srv/beholdd/source/runtimes/media/audio_worker.py
      model_dir: /srv/models/kokoro
      output_dir: /var/lib/beholdd/audio/speech
```

Bind to loopback unless an authenticated gateway protects access. Workers run offline and clients
cannot select Python executables, model filesystem paths, or output directories.

## API

- `GET /v1/audio/models`: installed audio models, supported kinds/fields, limits, and voices.
- `POST /v1/audio/generations`: validate and enqueue; returns HTTP 202 and a job record.
- `GET /v1/audio/generations/{id}`: poll status and progress.
- `DELETE /v1/audio/generations/{id}`: cancel queued or running work.
- `GET /v1/audio/generations/{id}/content`: download the completed `audio/wav`.

```json
{"model":"ACE-Step/acestep-v15-xl-turbo-diffusers","kind":"music","prompt":"Warm jazz trio with piano, upright bass and brushed drums","seconds":30,"steps":8,"bpm":96,"seed":42}
```

All requests require `model`, `kind`, and `prompt` (1–4,000 characters). Music supports `seconds`
(10–120), `steps` (1–20, default 8), `seed` (unsigned 32-bit), `bpm` (finite numeric tempo, 30–300, including fractional BPM), and optional `lyrics`
(up to 4,096 characters). Empty lyrics select instrumental generation. Effects support `seconds`
(1–30), `steps` (1–100, default 100), and `seed`. Speech uses `prompt` as the spoken text and accepts
only `voice`: `af_heart` (default), `am_michael`, `bf_emma`, or `bm_george`. Narration duration follows
the text and is bounded to five minutes; split longer scripts into clips. Parameters belonging to
other kinds are rejected rather than silently ignored.

Job statuses are `queued`, `in_progress`, `completed`, `failed`, and `cancelled`. Progress is 0–100,
with `loading`, `generating`, and `exporting` phases. Completed metadata is:

```json
{"seconds":30,"sample_rate":48000,"channels":2,"seed":42,"format":"wav"}
```

The exporter checks finite, non-silent samples and writes bounded PCM16 WAV. The server validates
RIFF headers against metadata, confines outputs to private directories, rejects symbolic links,
and streams downloads with bounded buffering. Cancelling stops only the owned worker if it does
not cooperate; it never stops independent text, image, or video services. Restarted unfinished
jobs are marked failed and require explicit resubmission. Completed jobs remain available within the latest 100 terminal jobs per model. When older records
expire, their owned output directories are removed after the replacement job state is saved; active
and queued jobs are preserved. Clients should copy completed clips into their project library.
Project copies are independent of server retention. Cleanup failures are logged for the operator.

## Verification

```sh
cargo test -p beholdd-runtime -p beholdd-server audio
/path/to/audio-runtime/venv/bin/python -m unittest discover -s runtimes/media -p test_audio.py
```

Tests cover model/kind restrictions, bounded numbers and text, voice/path rejection, finite audio
export, model discovery, async completion, and actual PCM content responses. Hardware qualification
requires generating and decoding one real clip for each installed architecture; an HTTP health
response alone does not establish model readiness.
