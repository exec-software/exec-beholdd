# Native Qwen3.6 vision replacement plan

**Product qualification remains open.** The experimental CPU route now has a
separate 40-layer hybrid model, BF16 encoder and merger, and [bounded image
chat](../serving.md#image-chat). A model advertises vision only after binding
the pair and admitting the request. The independently checked Qwen3-VL-8B
results do not qualify the 35B model or justify switching Antimatter.

This plan targets the deployed Qwen3.6-35B-A3B pair: a `qwen35moe` text GGUF and a
separate vision projector whose GGUF metadata identifies a `clip` vision encoder and a
`qwen3vl_merger`. It is a native beholdd implementation plan. It must not proxy, spawn, or
silently fall back to llama.cpp.

## Why the wire change is not the implementation

Antimatter sends an OpenAI chat message whose `content` is an ordered array containing a
text part followed by an `image_url` data URL. Parsing that array is necessary, but the
text generation interface accepts only an already-rendered `prompt: String`.
The separate `ImageQuestion` keeps pixels and the two text runs distinct. Flattening the text and
discarding the image would be a false success. Advertising vision before image bytes,
placement, and position metadata reach an executable model would be a false capability
claim.

## 1. Qwen3.6 text execution

The [Qwen3.6 binder](../../crates/beholdd-model/src/qwen35moe/bind.rs)
checks the exact single-file, 733-tensor Q8_0 export. It rejects exports with
additional speculative layers. The CPU path uses 30 Gated DeltaNet layers
and ten gated full-attention layers, with a shared expert and eight selected
experts in each block. The tokenizer must match the checkpoint's special
IDs and the renderer recognizes the exact chat template. Image answers use
the template's non-thinking option.

Tests compare intermediate residuals, ordered route IDs, complete vocabulary
scores, greedy IDs and decoded bytes. The paired serving profile uses exact
streaming. A resident 35B serving mode remains outside this profile.

## 2. Vision encoder, merger, and positions

The observed projector is about 861 MiB and contains BF16/F32 tensors for a 27-layer
vision transformer, patch embeddings, learned position embeddings, attention/FFN blocks,
normalization, and the `qwen3vl_merger`. Its relevant metadata includes a 768-pixel image
size, 16-pixel patches, spatial merge size 2, and a 2,048-wide projection into the text
model. Loader validation must check those facts against the text checkpoint rather than
trusting a filename.

The checks cover the following operations.

- deterministic image decode, orientation, color conversion, resize, normalization, and
  patchification matching the chosen reference implementation;
- batched matrix multiplication, LayerNorm (including bias where specified), GELU,
  non-causal vision attention, patch embedding, and merger operators with independent CPU
  oracles before optimized backends are used;
- the complete 27-layer encoder and Qwen3-VL merger, with projector output width checked
  against the text model's hidden width;
- replacement of visual placeholder tokens with projected embeddings at the exact message
  position; and
- Qwen3.6 multimodal RoPE indices across text and the spatial/temporal image axes. Ordinary
  text positions and cache continuation must remain unchanged when no image is present.

The projector cannot be treated as a preprocessing convenience outside the fit contract.
Its weights, decoded pixels, patch activations, attention scratch, merged embeddings, and
multimodal KV/recurrent state all count toward admission and peak-memory accounting.

## 3. Runtime, configuration, and HTTP boundary

The [paired API](../serving.md#image-chat) keeps the optional system message,
user text before and after the image and compressed bytes in one request.
Raw text callers cannot insert media control tokens. Text-only registrations
reject structured images in the runtime and over HTTP.

The per-model `vision_projector_path` resolves beside the YAML, just like the
language checkpoint. The two-file binder checks storage policy, architecture,
the `qwen3vl_merger` type, hidden width and tensor formats. Admission takes
the larger working set of the encoder and the decoder plus the retained
features and includes runtime headroom. The pair becomes visible after the
runtime binds and admits it. Unload removes both files from the registry's
active state.

HTTP accepts one inline PNG or JPEG, up to 8 MiB compressed and 12 MiB
for the full JSON body. Requests never trigger a file open or network fetch
for the image. Image decoding bounds the raster to 8,192 pixels per side
and 16,777,216 pixels total. Antimatter can accept larger source files, so
the client must fit its transmitted image to the wire limit. Product testing
must also measure latency on real prompts.

## Removal gates

The Antimatter compatibility path may be removed only when all of these pass on the exact
deployed artifacts:

1. **Text gate:** Qwen3.6 text-only intermediate values, selected full logits, greedy
   tokens, and decoded bytes match a pinned independent reference; resident and streamed
   modes agree exactly.
2. **Projector gate:** preprocessing fixtures and selected outputs from all 27 vision
   layers plus the merger match a pinned independent reference within stated tolerances.
3. **Multimodal gate:** image-token placement, multimodal RoPE indices, first-token logits,
   and a multi-token greedy completion match the reference for fixed real images and
   prompts; the text-only result remains unchanged.
4. **Resource gate:** admission includes both files and all image/prefill scratch; boundary
   cases for body bytes, decoded bytes, pixels, and image count fail before inference and
   stay under the declared memory limit.
5. **Protocol gate:** the exact Antimatter request shape succeeds through non-streaming
   `/v1/chat/completions`; malformed, remote, unsupported, and oversized image inputs use
   stable OpenAI error envelopes; cancellation is observed during decode, projector, and
   text prefill.
6. **Product gate:** Antimatter discovers the exact model through per-model capabilities,
   performs its real image-description flow against beholdd, and no request reaches
   llama.cpp. Only then may the legacy `/props` probe and direct llama endpoint be removed.

This closes only the vision-specific compatibility path. Replacing the legacy service's
arbitrary GGUF path loading still requires native architecture/quantization coverage and a
separate model-registration/lifecycle decision; this document makes no such claim.

## CPU comparison results

The Q8_0 language file contains 36,903,139,168 bytes. The BF16 projector
contains 902,822,016 bytes. These runs used a local copy of the projector and
a sparse copy of the exact language-file ranges read by the reference. The
trace reader rejected any access outside the recorded ranges. The sparse
file is a diagnostic fixture and must never be used for serving.

| Fixture | Input positions | Identical ordered expert IDs | Scores checked | Maximum absolute score error | Worst row RMS error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hello!` | 2 | 640 | 496,640 | 0.000089849 | 0.000017158 |
| `Hello` and one generated token | 2 | 640 | 496,640 | 0.000089849 | 0.000017158 |
| 64×64 RGB pattern | 7 | 2,240 | 1,738,240 | 0.000105824 | 0.000010498 |

All three probes matched the reference greedy choice and decoded bytes at
every position. The cached continuation emitted token 11 (a comma), fed
it back through all 40 layers and suppressed stop token 271. Across the
27 encoder blocks, the worst relative L2 error for a patch row was
0.000003226. The encoder comparison covers all 497,664 components
of the 16-patch grids. The worst relative L2 error across the 280 post-FFN
residual rows of the image prefix was 0.000023651. The largest absolute
difference across the 8,192 merged visual components was 0.000000327.
Each row of scores describes a fixed prefix. Seven such rows do not
constitute seven generated continuation tokens.

## Reproduce the experimental CPU checks

Use the single-file LM Studio Qwen3.6-35B-A3B Q8_0 export and its
`mmproj-Qwen3.6-35B-A3B-BF16.gguf` on local storage. Set
`BEHOLDD_QWEN36_MODEL` and `BEHOLDD_QWEN36_PROJECTOR` to their absolute
paths. The reference needs NumPy. The model and the server have no Python
dependency for this operation. Each trace writes to a new file.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/beholdd/target}"
out="$(mktemp -d)"
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  cargo build --locked --release -p beholdd-model --example qwen36_trace --example qwen36_encoder_trace
python3 tools/run_dev_guarded.py -- env CARGO_TARGET_DIR="$CARGO_TARGET_DIR" \
  BEHOLDD_QWEN36_MODEL="$BEHOLDD_QWEN36_MODEL" \
  BEHOLDD_QWEN36_PROJECTOR="$BEHOLDD_QWEN36_PROJECTOR" \
  cargo test --locked --no-default-features -p beholdd-model \
  -p beholdd-runtime -p beholdd-server --lib -- real_qwen36 --ignored
python3 tools/run_dev_guarded.py -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 tools/qwen36_vision_ref.py "$BEHOLDD_QWEN36_PROJECTOR" "$out/encoder.npz"
python3 tools/run_dev_guarded.py -- "$CARGO_TARGET_DIR/release/examples/qwen36_encoder_trace" \
  "$BEHOLDD_QWEN36_MODEL" "$BEHOLDD_QWEN36_PROJECTOR" "$out/encoder.bin"
python3 tools/run_dev_guarded.py -- python3 tools/qwen36_compare.py "$out/encoder.npz" "$out/encoder.bin"
for fixture in text decode image; do
  set --
  case "$fixture" in
    decode) set -- --decode ;;
    image) set -- --projector "$BEHOLDD_QWEN36_PROJECTOR" ;;
  esac
  python3 tools/run_dev_guarded.py -- env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python3 tools/qwen36_ref.py "$BEHOLDD_QWEN36_MODEL" "$out/$fixture.npz" "$@" || break
  python3 tools/run_dev_guarded.py -- "$CARGO_TARGET_DIR/release/examples/qwen36_trace" \
    "$BEHOLDD_QWEN36_MODEL" "$out/$fixture.bin" "$@" || break
  python3 tools/run_dev_guarded.py -- python3 tools/qwen36_compare.py \
    "$out/$fixture.npz" "$out/$fixture.bin" || break
done
```

The encoder check compares 27 complete residual grids and the merger.
The three language probes check a two-token text prefix, a greedy continuation
and a 64×64 synthetic still. Compare each post-FFN residual, exact router
choices, all vocabulary scores, greedy IDs and decoded bytes. The visual
probe also checks the final merger. These fixtures exercise a small subset
of the model and cannot establish product latency or general visual quality.
