# ADR-0001 — The fit contract

**Status:** accepted for beholdd v2. Carried forward from `exec-bog`'s ADR-001
(proposed 2026-08-04), which was never implemented because v1 proxied to subprocesses
that made their own fit decisions.

## The question

Every inference server hits the case where the model does not fit. There are exactly
three things you can give up, and you must give up one:

| give up | you get | who does this |
|---|---|---|
| **fidelity** | it runs, fast, answering differently | most servers, silently |
| **latency** | it runs, slowly, answering identically | streaming engines |
| **the run** | an error you can act on | almost nobody |

The decision is not which is best. It is that **the choice must be named, and be the same
one every time** — a user who cannot tell whether today's worse answer is the model or the
fit policy cannot debug their own product.

## Decision

```rust
pub enum FitPolicy {
    Exact,      // never change what the model computes; stream if it does not fit
    Degrade,    // reduce ctx/offload to fit — but say so, in the plan AND the response
    Refuse,     // do not start; name the shortfall and the ways out
}
```

**`Exact` is the default.** v1's ADR proposed defaulting to `Refuse` because `Exact` was
not implementable there. It is implementable here: streaming is what this engine is for,
and the DeepSeek-V4 work demonstrated a 291 B model running on a 94 GB box at 1.2 s/token
with byte-identical arithmetic.

A `Degrade` run must be **identifiable from its own output**. The plan's rationale reaches
the caller, not the log.

## Why latency is the right thing to trade

From the Kimi-K3 measurements: 8.2 GB → 32 s/token, 128 GB → ~20 s/token, 224 GB → no
faster than 128. **Sixteen times the memory buys 1.6× the speed, and the last 96 GB buys
nothing.**

If memory barely buys latency, then trading fidelity for fit gives up the expensive thing
to save the cheap one.

## Consequences

- The fit planner must produce a plan a human can read, including what it would cost to
  make the model fit.
- `Exact` obliges beholdd to have a streaming path for every backend, including GPU ones.
  That is a real constraint on `beholdd-backend` and it is intentional.
- Refusing is a supported outcome, not an error path bolted on. It gets the same care as
  a successful load.

## Related

- Residency is observed, not remembered — `loaded` comes from probing, never bookkeeping.
- Forecast, refuse, measure, quote the measurement — report actual resident bytes next to
  the forecast so the forecast becomes calibratable.
