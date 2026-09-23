# `mimo2` — G2 oracle gate record

**Date:** 2026-09-23. **Result:** passed. One block, synthetic weights, no real tensor read.

## What was run

```
cargo test -p beholdd-model mimo2
```

Two blocks, six positions, every step compared against an f64 transcription of the same
block. Worst disagreement across the whole residual stream:

```
worst disagreement over six positions: 3.39398e-7
```

The gate is set at `1e-5`, thirty times that.

## What the fixture is

`dim 128`, 4 query heads, key 24 / value 16 per head, 8 of each head rotated, window 3,
4 experts of which 2 run, expert width 32, dense width 64.

Two blocks is the fewest that covers what makes this architecture its own:

| | block 0 | block 1 |
|---|---|---|
| attention | full | sliding window 3 |
| kv heads | 2 (group 2) | 4 (group 1) |
| RoPE base | 1e7 | 1e4 |
| sink | no | yes |
| feed-forward | dense | routed, biased selection |

That is the real model's shape in miniature: block 0 of MiMo-V2.6-Flash really is the dense,
full-attention one, and block 1 really is windowed, sinked and routed. Six positions against
a window of three means the mask drops positions on the later tokens rather than merely being
present.

## Why an oracle rather than a golden file

There is no small `mimo2` checkpoint, and a golden vector taken from this implementation
would only prove the implementation had not changed — not that it was ever right. The oracle
is written from `modeling_mimo_v2.py` in the published repository rather than from the module
it checks, in f64, with no kernel calls and nothing fused. Where the reference is a one-line
tensor expression, the oracle's loop order is the order that expression implies.

Both sides are handed the **same f32 weights**. Giving the oracle wider weights would have
made the comparison a test of the cast.

## Whether the gate bites

A gate that cannot fail is decoration. Nine deliberate mistakes, each a thing a person could
plausibly write, were applied to the block and the suite re-run:

| mistake | caught |
|---|---|
| RoPE base always the full-attention one | yes |
| rotate the trailing dimensions, not the leading ones | yes |
| interleaved rope pairs instead of split-half | yes |
| value scale dropped | yes |
| attention scale from the value width, not the key width | yes |
| query heads grouped by remainder, not by quotient | yes |
| window off by one | yes |
| sink summed into the output instead of dropped after the softmax | yes |
| selection bias folded into the expert's weight | yes |

Every one missed the tolerance by orders of magnitude. A tenth attempt —
`rope_dim.min(key_head_dim)` — was caught by nothing, because `8.min(24)` is 8 and the
mutation was a no-op. Worth recording: a mutation that does not mutate proves nothing about
the test, and it looked like a gap until it was read.

## What this does not claim

No real tensor has been read. The weights here are a deterministic spread of small numbers,
not MXFP4 experts, and nothing has been quantised, streamed or cached across a re-entry.

The two facts most likely to be wrong are the two the oracle cannot check, because both
sides were written from the same reading of the reference: the **fused QKV order** (query,
then key, then value) and the **expert-major layout** of the stacked expert tensors. Reading
a real block, as G3 does below, checks the *widths* against the file but not the order within
them — an oracle handed the same slices agrees about them whichever way round they are. Only
a decode compared against another implementation settles that.

## G3 — the same block, read out of the real checkpoint

```
cargo run -p beholdd-model --release --example real_mimo2_block -- \
  /home/nathan/.beholdd/models-local/mimo-v26-flash/MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf

  block 0: Full, 4 kv heads
  read and dequantised 1.16 GB in 0.3s
  qkv 13568 = 12288 query + 768 key + 512 value, over 4096 in
  block 0.121s, oracle 0.157s
  worst disagreement 9.508e-7 against a residual reaching 3.949e-1
  relative 2.407e-6
```

Block 0 is the one to read first because it is the model's only dense block: every tensor it
needs is `Q8_0` or `F32`, so a wrong answer is the block or the dequantiser and never the
expert format, which has its own gate. The gate is relative rather than absolute — this
residual is not order one — and set at `3e-5`, twelve times the measurement rather than four,
because a bound that close to its own measurement trips on a machine that sums in a different
order and teaches everyone to ignore it.

The `13568 = 12288 + 768 + 512` line is the part that could not be checked against invented
weights. `attn_qkv` is one tensor in the file, and 64 query heads of 192, 4 key heads of 192
and 4 value heads of 128 adding to exactly its width is the checkpoint agreeing with the
binder about the head counts, the two head widths and the fused projection.

**Still not checked by this:** block 0 has no sink and does not route, so the sink path and
the routed path have only ever run on weights this repository invented. And the *order*
inside the fused QKV — query, then key, then value — remains the same reading on both sides
of the comparison, because both were written from the same reference. Only a decode compared
against another implementation settles that, which is G4.

Remaining: G4 (coherent decode, resident and streamed identical), G5 (MTP drafting).
