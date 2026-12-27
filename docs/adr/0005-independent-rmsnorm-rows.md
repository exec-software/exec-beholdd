# ADR-0005 — Share fences across independent weighted RMSNorm rows

**Status:** accepted 2026-12-27 for opt-in development.

## Problem

The [eight-score profile](../qwen3vl-hag-coverage.md#gpu-decode-results)
measured 13,334 synchronous submissions per cached position. Prompt row
batching cannot help a single position. Its query and key heads, however,
can be normalized independently. In the pinned decoder, each of 36 layers
has 32 query and eight key heads. Each head previously waited once for
normalization and again for weighting, before rotating its coordinates.

## Decision

Add a sealed, backend-neutral four-row weighted RMSNorm command list.
The CPU runs the four ordinary commands. On the two VL language profiles,
the [native planner](../../crates/beholdd-backend/src/hag/native_execution/rms_rows.rs)
validates every command, allocation, scalar and contiguous range before
writing scratch. Rows are 1–256 elements. The input and weight may share
read-only storage; no output may alias either, including across rows.

Reuse the existing HAG independent-overwrite contract twice:

1. Normalize four inputs into four disjoint scratch rows with one epsilon.
   Wait for completion and validation of the entire group.
2. Multiply those rows by the shared weight into four disjoint outputs.
   Wait again before any consumer can run.

Use one recording and one queue lock. Replays read current tensor values.
Each successful stage credits four dispatches and three saved fences, but
only completion of both stages credits a logical submission. An uncertain
fence poisons the queue, with no retry or fallback. Cancellation is checked
around the complete group, including after lowering and before submission.

## Tradeoffs

Keep Q and K separate and never cross a position boundary. Run leftover
heads serially. In-place RoPE reads its own destination and cannot use the
overwrite contract. Attention still reuses scratch across heads. This
choice leaves those waits in place without introducing new shaders, an
asynchronous lifetime or an inter-dispatch visibility assumption.

Four scratch rows fit within the existing full-width scratch bound. Budget
for four semantic commands even at prefill width one. Each quartet avoids
six fences, three logical submissions and twelve host-write bytes, but no
dispatches, packed transfers or finite checks. Grouping coarsens polling
granularity, so both the plan and the experimental server default to off.

## Verification

Run the backend, model and probe tests with `hag-native` and the runtime
tests with `hag-qwen3vl`. Exercise physical alias refusal, both uncertain
fences, scalar allocation failure, cancellation, replay, partial groups,
nonzero KV suffixes and scalar prefill. Check the real-header forecast
without opening a GPU. Then compare the [supervised decode modes](../qwen3vl-hag-coverage.md#four-head-normalization)
on one build with the same inputs, score limits and reader. Validate each
prefix independently of the planner and retire the entire queue.
