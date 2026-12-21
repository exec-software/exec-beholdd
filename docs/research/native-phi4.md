# Native Phi-4 CPU backend

The experimental text route is opt-in through `experimental_text`. These
profiles are candidates for later checkpoint qualification. The implementation
uses only Beholdd's GGUF reader, weight source, in-process CPU kernels and
per-request sequence state. It does not open a GPU or launch another server.

| Single-file Q8_0 export | GGUF name | Context | RoPE base |
| --- | --- | ---: | ---: |
| `phi-4-Q8_0.gguf` | Phi 4 | 16,384 | 250,000 |
| `Phi-4-reasoning-plus-Q8_0.gguf` | Phi 4 Reasoning Plus | 32,768 | 500,000 |

Both carry the `phi3` architecture tag. The [binder](../../crates/beholdd-model/src/phi4/bind.rs)
checks the metadata, vocabulary controls and all 243 tensors before payload
reads. Phi-4 Mini has a different width, tokenizer, partial rotary embedding
and frequency factors. It needs a separate profile.

The [decoder](../../crates/beholdd-model/src/phi4/mod.rs) reads one Q8_0
embedding row and runs 40 pre-normalized blocks. The fused attention
projection splits into 5,120 query, 1,280 key and 1,280 value coordinates.
Each group of four query heads shares a key and value head. The decoder
rotates the two halves of each 128-wide query and key head before causal
attention. A second RMS normalization precedes a fused 35,840-wide projection
with gate rows first, then up rows. SwiGLU and the down projection complete
the residual update. A separate final norm and output matrix produce 100,352
scores at each sampling step.

The sequence reserves 409,600 bytes of F32 KV per evaluated position.
The number of positions is the prompt length plus the output limit minus
one. The last sampled ID needs no further forward pass. Matrix reads use
at most 512 rows, 4 MiB of encoded bytes and 8 MiB of decoded tile storage.
`generate_buffer_bytes` counts these buffers, activations, scores, IDs
and KV. The runtime separately budgets metadata, process headroom and
any source cache. Every tile read polls for cancellation. Greedy ties
select the lower token ID and matched stops never reach the output sink.

## Deferred checks

From the repository root, run the synthetic tests and repeat the metadata
check with `BEHOLDD_PHI4_MODEL` set to each local file's absolute path.

```sh
python3 tools/run_dev_guarded.py -- cargo test --locked -p beholdd-model --lib phi4::
python3 tools/run_dev_guarded.py -- env BEHOLDD_PHI4_MODEL="$BEHOLDD_PHI4_MODEL" \
  cargo test --locked -p beholdd-model --lib real_phi4_profile_binds -- --ignored
```

The second command checks binding and cancellation before weight reads.
For numerical qualification, use `generate_with_scores` to compare all
logits, exact greedy IDs and emitted bytes with an independent reference
for each export. Compare a cached continuation with a fresh replay of the
extended prefix. Verify the tokenizer and prompt format separately, then
exercise cancellation, unload, reuse and memory limits through the opt-in
route. Checkpoint inference, timing and product qualification remain open.
