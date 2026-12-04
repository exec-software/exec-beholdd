# Laguna S 2.1 native CPU reference

The Laguna S 2.1 reference validates the full 48-layer S 2.1 tensor layout and
reads original quantized weights by offset. It walks the layers without keeping
the checkpoint resident. Shared attention and FFN projections reuse one packed
matrix across all positions in the current chunk. Routed FFN projections read
only the selected expert's partition. The path
implements global and sliding attention, grouped query/key RMS normalization,
per-layer rotary settings, per-head output gating, the dense first FFN and the
routed/shared FFNs in succeeding layers. `ReferenceSequence` retains per-layer
KV state across chunks up to 32 total positions. `reference::logits` runs with a
fresh sequence. These diagnostics do not register an inference endpoint.

Reproduce the four-position fixture with the original checkpoint's numeric IDs:

```sh
cargo run --release -p beholdd-model --example real_laguna_reference -- \
  /path/to/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf 48 --split-at 2 2 17650 383 17
```

The example does not add a tokenizer or template. `--split-at 2` compares all
raw logits bit for bit after a cached append against a fresh four-token replay.
For a two-layer oracle, run
with `2` instead of `48`. A two-layer comparison engine must use the same
embedding, blocks 0 and 1, final normalization and output matrix. Its metadata
must set the block count to 2 and retain only the first two per-layer head
counts. The original `laguna` conversion has 48 layers and describes 12 global
layers and 36 sliding layers of 512 positions. The reduced diagnostic fixture
does not establish language quality.

The CPU reference and an independently written FP64 tensor graph using the
installed ggml dequantizers agreed on the order of all ten leading tokens. The
largest absolute difference in unnormalized logits was 1.41e-5 for two blocks
and 7.01e-5 for all 48 blocks on four positions. The all-layer reference also
reached the same greedy token as the resident Vulkan runner and shared eight
of its top ten token IDs. The maximum absolute difference between their common
tokens' log probabilities was 1.59. Kernel choice, activation quantization and
KV representation differ between these CPU and Vulkan paths. The Vulkan
comparison leaves tight GPU numerical parity open.

For the four-position, full-layer fixture, the GGUF tensor extents account for
23.45 GB of logical checkpoint reads with per-position projections and 12.29 GB
with chunk reuse. The 11.15 GB difference measures reads avoided at the format
boundary. Actual disk traffic and wall time depend on the host page cache.

Moving this graph to production requires a tokenizer and tool template that
match Laguna, production KV state management, HAG kernels for IQ3_S and IQ4_XS matrix
arithmetic and grouped attention, per-layer-type RoPE, and verified model
admission. Long contexts must retain one short ring per sliding layer and use
incremental attention over separately budgeted global keys and values. KV
sizing and short-prompt tests in a large allocation are separate from quality
and throughput at that context length.
