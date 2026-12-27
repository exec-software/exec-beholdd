# ADR-0004 — Measure synchronous HAG work at the transport boundary

**Status:** accepted 2026-12-27 for supervised development.

## The question

The two-score Qwen3-VL fixture has only one cached forward. Its end-to-end
time combines preparation, prompt processing, packed transfers and many
small synchronous submissions. A logical attention command can issue
hundreds of physical dispatches, while independent projection rows can
share a fence. Neither the logical count nor the dispatch count tells us
how long the caller spent inside the transport.

## Decision

Expose opt-in cumulative timing on the [native execution device](../../crates/beholdd-backend/src/hag/native_execution.rs).
Record host reads, host writes and submit-through-completion calls separately.
Keep timing out of `NativeExecutionStats`: the latter is a deterministic
contract checked against a forecast. Clock reads are disabled by default.
One physical submission contributes one observation even when rows share
its fence. Returned failures are counted; timing never grants completion
credit or makes a poisoned queue reusable.

The [decode profile](../qwen3vl-hag-coverage.md#eight-score-decode-profile)
uses a private queue. Snapshot it after preparation and each verified score.
Use checked differences, and reject a successful receipt if the submission
count differs from the number of completed fences. Check the pinned geometry,
all logits, token decisions, transfer totals and retirement independently
of the timing data.

On the standalone HAG side, compare the intact guard regions in bulk
using a bounded scratch buffer. Search for an exact byte offset only on
a mismatch. Retain the full front guard, alignment padding and rear guard
checks after every successful fence and context check.

## Consequences

The timing includes command encoding, driver work, GPU execution, waiting
and post-fence validation. It is not a measurement of kernel time alone.
The remainder includes host work and score verification; background reads
can overlap it. Profiling adds clock overhead and cannot apportion concurrent
users of one queue. The guard change uses 8 KiB of stack rather than a
4 KiB prefix and a heap allocation for each suffix. It does not relax
submission ordering, change shader code or remove a fence.

## Gates

1. Run the standalone HAG all-features suite. Check intact page boundaries,
   padding and exact corruption offsets, poisoned queues and quarantine.
   Refresh and [verify the source snapshot](../hag-backend.md#source-ownership-and-reproducibility).
2. Run the guarded `beholdd-backend` library tests with `hag-native` and
   the `hag_qwen3vl_head_probe` tests. Include disabled timing, grouped
   rows, returned errors, decreasing counters and incomplete intervals.
3. Run both reader modes on the same pinned pair with CPU rehearsals first.
   Compare identical schedules before and after the guard change. Separate
   first-score latency from subsequent decode intervals and retain all
   safety checks. A short text diagnostic does not qualify serving.
