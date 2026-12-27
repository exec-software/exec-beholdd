# ADR-0003 — Separate one-shot execution from replay

**Status:** accepted 2026-12-27 for the execution interface. Hardware
qualification remains specific to each model, schedule and fixture.

## The question

The streamed decoder consumes most weight tiles once. It also normalizes
and rotates individual heads whose views change on the next position.
Creating a replayable batch and a completion handle for every such call
adds host work even though native HAG already waits for its fences before
returning. A private vocabulary row also used to need a second staging
buffer solely to preserve its previous contents on a failed read.

Can the caller declare those lifetimes without duplicating the backend's
operator validation or weakening the contract for clients that need replay?

## Decision

Use [`ExecutionDevice::execute_once`](../../crates/beholdd-backend/src/execution.rs)
for a command list, linear tile or group of independent rows whose result
must be ready before returning. Backends can use the default record, submit
and wait sequence. [Native HAG](../../crates/beholdd-backend/src/hag/native_execution.rs)
shares lowering with replay, keeps the operands alive through the fence and
does not export a batch or completion handle. Keep recordings for work that
will be replayed, such as a resident output head.

After successful lowering, poll for cancellation once outside the backend
lock, then recheck queue health before submitting. Cancellation at this point
can follow an auxiliary upload but cannot dispatch a kernel. An uncertain
device failure still quarantines the affected allocations.

Only callers that discard the entire destination on error may use
`read_f32_scratch`. Little-endian HAG can read directly into that private
slice. The ordinary `read_f32` contract still preserves the destination
on failure.

## Consequences

The interface is model-independent. It removes transient handles and, for
the 151,936-score Qwen3-VL row, 607,744 bytes of duplicate staging. It does
not remove a device fence, reduce weight traffic or authorize a smaller
admission budget. A one-shot call cannot later be replayed or waited on by
another consumer. Timing must be measured independently of correctness.

## Gates

1. Run the [guarded](../development.md#optional-linux-resource-supervisor)
   `cargo test --locked --offline -p beholdd-backend --features hag-native --lib`
   suite. Check replay equivalence, foreign operands, cancellation, partial
   failure, grouped rows, scratch read errors and retirement.
2. Compare the [synthetic activation and attention probes](../hag-backend.md#gpu-synthetic-checks)
   with their CPU references. Require unchanged guards and input views,
   the expected dispatch counts and a zero final device charge.
3. Follow the [checkpoint procedure](../qwen3vl-hag-coverage.md#deferred-native-output-head-check)
   and the separate streamed, FFN and resident text checks. Compare both
   complete score rows, token and stop decisions, traffic and retirement.
   Freeze tolerances before each native comparison. Stop on any refusal,
   mismatch, timeout, GPU fault or cleanup failure.
