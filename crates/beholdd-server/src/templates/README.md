# Supported checkpoint chat templates

These files are exact `tokenizer.chat_template` metadata bytes, including their
original final-newline state. Runtime selection matches the full template or its
pinned length and digest. Model names and architecture tags do not select a
renderer. The two original Qwen
template files are from Qwen models distributed under Apache-2.0. See the included
[license text](LICENSE-APACHE-2.0), copied from the local system's standard
Apache-2.0 license, and the official upstream licenses for
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE) and
[Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/LICENSE).
Those upstream license files were checked on 2026-10-08. The template bytes below
remain unchanged; this attribution does not claim that today's upstream tokenizer
configuration equals the templates embedded in the qualified GGUF artifacts.
Both upstream license files retain the notice: Copyright 2024 Alibaba Cloud.

- `qwen3-0.6b.jinja`: the locally qualified `Qwen3-0.6B-Q8_0.gguf`, read from
  `$BEHOLDD_MODEL_DIR/qwen3-0.6b-draft/` on 2026-10-08 using only GGUF
  metadata. Length 4,905 bytes; SHA-256
  `5da44855ab7e0641774d5ed0ff0b4f89671d01df7d316e54d06557a962211cb4`.
  Text and function-tool messages support `enable_thinking`. Omitting it or
  setting it to true keeps the default generation prefix. False appends the
  template's empty thinking block before generation.
  Tool definitions use the Transformers v4.51.3 `tojson` filter semantics
  (insertion order, Unicode, and spaces after commas/colons); historical argument
  strings are inserted verbatim after validation. Generated calls use JSON,
  separately from the Coder XML dialect. The independent Jinja
  [oracle fixtures](../../tests/fixtures/qwen3-tools/README.md) pin that contract.
- Qwen3-VL-8B-Instruct text Chat uses the 5,292-byte template from the local
  `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf`. Only its SHA-256 is stored here,
  `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4`.
  The text renderer shares the Qwen3 JSON tool grammar and preserves assistant
  text literally, including any `<think>` tags. It rejects thinking overrides,
  separate reasoning fields, developer messages, vision placeholders and
  non-text content. The ignored `real_qwen3_vl_template_selects_literal_history_and_json_only`
  test reads metadata from the file named by `BEHOLDD_QWEN3_VL_MODEL`.
- `qwen3-coder-30b.jinja`: [the qualified Qwen3-Coder-30B-A3B-Instruct-Q8_0 artifact](https://huggingface.co/lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/1f4ceb1041258b3fbfe59e1175d1321c6b41863b/Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf).
  An 8-MiB metadata-prefix request recovered the exact 6,722-byte template;
  SHA-256 `672e747c77e990320152343b0a4951222e40de5645297905d89afba05586d827`.
  It matches the existing native-parity fixture fingerprint
  `a72a487d0e223214` (FNV-1a64). The repository's LFS metadata associates this
  artifact with checkpoint SHA-256
  `a4a0207f4653bfece73d9818c83acf714f5593525fe3aab7026347fd73090fcc`;
  this extraction did not download or rehash the full checkpoint.
- `openmythos-27b.jinja`: exact local OpenMythos-27B-Q4_K.gguf metadata,
  8,057 bytes; SHA-256
  `55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c`.
  The unchanged bytes also match the public
  [upstream template](https://huggingface.co/build-small-hackathon/OpenMythos/blob/2d43d02d7772c916d48bf12b5bbc261211ee60a3/chat_template.jinja).
  Its pinned [model card](https://huggingface.co/build-small-hackathon/OpenMythos/blob/2d43d02d7772c916d48bf12b5bbc261211ee60a3/README.md)
  declares Apache-2.0 and identifies Qwen3.6-27B as its base; that base's
  [license](https://huggingface.co/Qwen/Qwen3.6-27B/blob/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9/LICENSE)
  retains Copyright 2026 Alibaba Cloud. The included Apache-2.0 license applies.
  The [quantized checkpoint's public metadata](https://huggingface.co/jabbatheduck/OpenMythos-GGUF/blob/4a1a1f97fbfc621d6f33cebc9f3ecc5c12e8c7d7/OpenMythos-27B-Q4_K.gguf)
  matches the recorded 16,547,399,872-byte artifact and SHA-256
  `d3c3398ba8b512aa59074efcaa34d7dcabed7381b68a05ae6bcce77e14d7db45`.
  These metadata and template checks were repeated on 2026-11-05 UTC without
  downloading or rehashing the complete checkpoint.
  Its text-only protocol retains separate `reasoning_content`, default thinking
  and history preservation from the pinned alternate-host llama deployment. It uses XML
  tool calls, ordered arguments, ASCII whitespace trimming and the pinned C++
  JSON numeric spelling. It also accepts `enable_thinking`. The `preserve_thinking` request
  option, developer instructions and assistant `reasoning_content` are scoped
  to this exact template. Image/audio/video input remains unsupported. Recognition
  does not qualify a checkpoint for native execution or establish its vocabulary
  stop IDs; those are separate runtime admission requirements.

The experimental profiles recognize the SHA-256 of the complete UTF-8
template from each supported local GGUF. The repository stores the digests below.
The [text renderer](../protocol/experimental_text.rs) reads the fixed
Reasoning Plus system turn as literal text only after a full digest match.

| Profile | Bytes | SHA-256 |
| --- | ---: | --- |
| Phi-4 Mini Instruct | 423 | `febf589225c9728ab791f52e8897d7607a823d45368f0a4c92fa68997b40cce9` |
| Qwen3-Coder-Next Q6_K and Q8_0 | 6,053 | `702779c11cc81aad7a7e2f3d4390570f8918f86cc46adf8985cb795ed5287435` |
| Phi-4 14B | 462 | `fe4120415a3858b873955c92ce3a103a95bc97c2cb00b72e62659aaf0f891ee5` |
| Phi-4 Reasoning Plus 14B | 1,767 | `4e88dcaabb2b09ddb706f789a9ca66bc60dc4cb05fc142ae20b418b46198829e` |
| Nemotron 3 Nano 4B | 10,504 | `ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862` |
| Qwen3.6-35B-A3B | 7,764 | `e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259` |

Phi, Nano and Coder-Next emit literal chat text. All Phi variants and
Coder-Next reject thinking options. Nano accepts omitted thinking options or `enable_thinking: false`.
The Qwen3.6 subset uses the OpenMythos reasoning grammar and excludes tools,
developer messages and the history preservation option.

The Rust renderer never evaluates checkpoint-provided Jinja.
Unknown or missing native templates are refused. The existing Coder rendering
is preserved; this does not extend its supported tool-schema subset.

Tool definitions and Qwen3 JSON arguments reject duplicate keys and integer
literals outside the exact i64/u64 range. Floating-point numbers must be finite;
integer `-0` follows Python JSON normalization to `0`, while `-0.0` stays a float.
OpenMythos and the Qwen3.6 text subset accept assistant `reasoning_content`. The original Qwen3 template
accepts `enable_thinking` and the Coder and VL templates reject both thinking options. OpenMythos admits signed-i64 integers and
finite floats in `[-2^63,2^63)` for its pinned renderer's numeric conversion domain.
Its six-significant-digit prompt formatting does not modify the request JSON or
the actual values returned in generated tool calls.
