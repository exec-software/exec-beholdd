# Phi-4 Mini Instruct Q8_0 CPU decoder

[MiniModel](../../crates/beholdd-model/src/phi4mini/mod.rs) is an experimental CPU decoder for a single Phi-4 Mini Instruct conversion. It accepts numeric token IDs and caller-supplied stops. The [opt-in text profile](../serving.md#experimental-text-profiles) selects it with `experimental_text: phi4-mini-instruct`. No profile enables Mini acceleration. Model qualification remains open.

## Text contract

The tokenizer follows the [o200k_base Unicode word alternatives](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py#L87-L112) with the GGUF's own byte vocabulary and 199,742 merge ranks. The splitter preserves input bytes, keeps contractions attached and groups numbers in runs of up to three. The runtime checks the spelling and IDs of the role and end markers. No BOS or EOS is inserted automatically.

A user question `Q` becomes `<|user|>Q<|end|><|assistant|>`. An optional system turn uses the same format. Chat accepts plain text and returns literal generated text. Both stop IDs below are suppressed. Use the [offline capture procedure](../development.md#mini-and-coder-next-score-captures) to compare full score rows independently of the tokenizer.

## Checkpoint contract

The observed `Phi-4-mini-instruct-Q8_0.gguf` is a single GGUF v3 file of 4,084,611,168 bytes, with an 8,251,098-byte unpadded header, 36 metadata keys and 196 tensors. [Binding](../../crates/beholdd-model/src/phi4mini/bind.rs) checks the header, tokenizer array and template digests, and every tensor name, type, shape, size and offset. This identifies the expected layout. A full payload integrity check is still required before numerical qualification.

Although the export uses the `phi3` architecture tag, Mini has its own graph. The 32 blocks have width 3,072, fused QKV with 24 query heads and 8 KV heads, and fused gate/up SwiGLU with intermediate width 8,192. The 200,064-row Q8_0 embedding table also projects the final normalized hidden state to logits. No independent output matrix is present. These dimensions and tied weights follow [Microsoft's configuration](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/config.json).

The [generation configuration](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/generation_config.json) names both `200020` (`<|end|>`) and `199999` (`<|endoftext|>`) as stop IDs. The GGUF EOS field alone records only the latter. The caller chooses the stop set. The score callback gets the entire row selecting a stop, while the output callback receives only non-stop IDs.

## LongRoPE and cache lifetime

For each 128-wide query and key, Mini rotates the first 96 coordinates in split-half pairs and leaves 32 untouched. Values bypass rotation. For pair index `i`, the inverse frequency is `1 / (factor[i] * 10000^(i/48))`. Multiply both sine and cosine by the header scale `1.1902381` in both regimes. The [Transformers LongRoPE implementation](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/modeling_rope_utils.py#L242-L280) derives this scale from the ratio between 131,072 and 4,096 positions. The [GGUF conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/phi.py#L164-L191) stores the two factor tables as F32 vectors. The decoder validates the active table against Microsoft's configuration before using it.

[Microsoft's model](https://huggingface.co/microsoft/Phi-4-mini-instruct/blob/main/modeling_phi3.py) selects a single table for the whole evaluated prefix. Prompts exceeding 4,096 positions start with long factors. When generation crosses that boundary, the decoder releases every short KV cache and evaluates the complete prefix again using long factors. This adds one full prefix evaluation at the transition. Earlier scores and tokens are never emitted twice. Each call owns its caches, which also drop on cancellation or a callback failure.

## Budgets and remaining checks

The decoder evaluates `prompt length + requested output length - 1` positions at most. The final sampled ID needs no subsequent evaluation. F32 K/V costs 262,144 bytes per position, reaching 32 GiB at the 131,072-position limit. Only one set of caches is live during a transition. The caller must budget model storage and process headroom separately from `generate_buffer_bytes`. CPU matrix reads are limited to 512 rows, 4 MiB encoded and 8 MiB expanded per tile. Cancellation runs before each bounded read.

The deferred synthetic fixtures cover partial rotation, both factor tables, three-query GQA groups, scoring across the replay boundary, memory arithmetic, greedy ties and malformed metadata. Real-checkpoint execution and numerical parity remain unverified. Qualification should compare independent logits for short and long prompts, include the 4,096-to-4,097 transition, and compare the replay result with a fresh long prefill of the same prefix.
