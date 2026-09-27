# Native HAG backend status

HAG is the intended replacement for Vulkan. Its canonical implementation is the
standalone [`exec-software/exec-hag`](https://github.com/exec-software/exec-hag)
repository, not the older `exec-bog/crates/exec-hag` inference prototype. Beholdd
continues to own models, packed weight formats, inference and scheduling.

## What works now

- The optional `beholdd-backend/hag` feature links the standalone HAG library.
- HAG has hardware-free tested shared memory budgets and Linux AMDGPU resource
  discovery, queries, GEM allocation, owned device lifetime and bounded host access.
- Its separate opt-in `native-probe` implements one fixed shader submission with
  finite completion, exact byte/guard verification and uncertain-resource
  quarantine. One live dispatch has passed on the allowlisted GC `11.5.1` device.
  Beholdd's `hag` feature does not enable or invoke that probe;
  see [the probe's scope and live-validation status](../vendor/exec-hag/docs/native-probe.md).
- `beholdd_backend::hag::preflight()` reports native memory support, discovered
  devices and rejected-node diagnostics without allocating buffers or running work.
- `require_compute()` explicitly refuses general native inference selection. No
  implicit CPU/Vulkan fallback, model load or serving-backend registration exists.
- Separate `hag-native` opt-in code provides small packed BF16/Q8_0 kernels and a
  bounded experimental `ExecutionDevice`. The packed single-operator suite has
  passed on GC 11.5.1, as has one small resident-composition chain. Neither result
  qualifies full model execution or serving.
- A subsequent SwiGLU/scaled-residual extension is being qualified separately;
  the earlier linear-only live passes do not validate its new programs.

The native serving runtime remains **CPU-only**. Its `/v1/beholdd/info`
`execution_backends` list correctly remains `["cpu"]` even in a development build
containing HAG. The Vulkan feature remains a separately tested prototype; it is
not pulled in by `hag`. GPU/shader dependencies are not required for a HAG build.

## Build and verify

```sh
cargo test -p beholdd-backend --features hag --locked
cargo check -p beholdd-backend --all-targets --features hag --locked
python3 tools/test_sync_hag.py
python3 tools/sync-hag.py --source /path/to/exec-hag --check
```

Read-only discovery (deliberately exits nonzero because compute is unavailable):

```sh
cargo run -p beholdd-backend --features hag --example hag_preflight --locked
```

Ordinary tests do not access devices. No existing inference process, model default,
release manifest or Antimatter package is changed by this integration.

The existing Vulkan prototype also now refuses physical devices below its Vulkan
1.2 shader target. Submission/wait failure or a panic poisons the shared queue
before any caller can reuse its buffers or commands. If cleanup cannot establish
idle (success or device loss), it deliberately retains the affected GPU resources
and loader until process exit rather than freeing possibly active memory. This is
fail-closed quarantine, not automatic recovery; a fresh process is required to
reclaim a quarantined context. Hardware-free fault-injection tests cover these
decisions; they do not constitute live GPU qualification.

## Source ownership and reproducibility

`vendor/exec-hag` is an exact, checked source snapshot, not a fork. This keeps a
fresh Beholdd checkout buildable without a sibling directory or an unpublished
Cargo package. `provenance.json` records source revision, working-tree state and
per-file content hashes; a dirty snapshot is explicitly identified, not represented
as a published immutable revision.

Edit the canonical HAG repository, run its tests, then refresh and verify:

```sh
python3 tools/sync-hag.py --source /path/to/exec-hag
python3 tools/sync-hag.py --source /path/to/exec-hag --check
```

The sync tool only accepts its explicit source list, rejects unexpected Rust files
and unsafe destination entries, and preserves unrelated files rather than deleting
them. Before publishing a release, commit HAG and refresh the snapshot so the
provenance records the clean source commit. No source commit/push or package release
is implied by this development change.

## Remaining replacement gates

1. Broaden native memory, repeatability and failure qualification beyond the tested
   GC 11.5.1 device/fixtures; unknown ISA/device combinations remain refused.
2. Broaden composed resident-operation qualification through the bounded
   `ExecutionDevice` adapter beyond the first passing BF16-to-Q8_0 chain.
   Reusable queues, packed kernels and ownership checks are not full-model execution.
3. Expand numerical/shape coverage and add model operators/MoE with CPU parity.
4. Extend the owned execution seam beyond synchronous per-operator fences, with
   model-scale budgeting and safe in-flight retirement. Avoid hidden expanded
   checkpoints or per-operator tensor transfers through the host.
5. Qualify full model execution and end-to-end serving before changing defaults or
   removing the Vulkan prototype.

Anomalous is the intended kernel-level target for memory/queue/isolation services.
The current `std`-based Linux DRM transport is not an Anomalous kernel ABI. Keep
model semantics above the kernel boundary and define the native transport with
Anomalous's ADR process rather than leaking Linux FDs/ioctls into that contract.

Future architecture-specialized engines stay above HAG. The shared
[exact-inference contract](../vendor/exec-hag/docs/exact-inference.md) separates
bitwise, numerical, distributional and quality parity, with explicit memory/I/O
accounting and end-to-end latency gates. It makes no model-scale speed promises.

## Foundation verification — 2026-09-26

- Standalone HAG: 25 hardware-free tests plus the separately enabled C-header ABI
  check passed; strict Clippy, formatting and standalone Cargo package verification
  passed. The dependency-free build's 10 tests also passed.
- Beholdd workspace with HAG, Vulkan and memory fault injection: **352 passed,
  0 failed, 8 ignored**. The eight opt-in cases require live GPUs/checkpoints and
  were not run. Existing compiler deprecation/unused-dependency warnings remain.
- HAG-only all-target compilation passed with `GLSLC` pointing to a nonexistent
  compiler. Its dependency tree contains no `ash`/Vulkan path.
- Source-snapshot drift verification and all 24 vendoring-tool tests passed.
- Read-only preflight opened `/dev/dri/renderD128` and received AMDGPU device
  `0x1586`, family `150`, 40 compute units. Result: `MemoryOnly`, with an explicit
  native-compute refusal. It created no GPU allocation and submitted no GPU work.

Logs are under `/Execute/Logs/exec-beholdd/hag-foundation-workspace-tests.log`,
`/Execute/Logs/exec-beholdd/hag-only-check.log`,
`/Execute/Logs/exec-beholdd/hag-preflight.log` and
`/Execute/Logs/exec-hag/native-foundation-tests.log` on the development host.
Builds were isolated under `/Execute/Builds`; running inference services and
shipped releases were left untouched. This is foundation validation, not a
GPU-inference performance or numerical-parity claim.

### Fixed-probe extension — 2026-09-26

The source snapshot also includes the closed `native-probe` example and its
hardware-free lifecycle, packet and UAPI tests: 44 HAG tests and both Linux
C-header ABI checks passed, as did strict all-target Clippy and formatting.
The 17-file snapshot drift check and all 24 sync-tool tests passed. The complete
Beholdd workspace suite above was not rerun for this extension.
Read-only discovery matches the probe's narrow identity gate. Initial live
attempts were deferred because the host reached approximately 100°C under
unrelated workloads. No running service,
backend default or inference-capability advertisement was changed.

The follow-up attempt fixed the benchmark thermal supervisor's pre-launch gap:
hot or invalid sensor readings now prevent child creation. All 27 supervisor
tests passed, including process-tree cleanup regressions. The host briefly cooled
to 68°C for a harmless command check, then heated again; the guarded HAG rebuild
refused at 84.625°C before spawning Cargo. Actual execution cgroup limits were
verified with a harmless command. Those attempts did not launch the GPU proof;
see the vendored
[supervision recipe and logs](../vendor/exec-hag/docs/native-probe.md).

The operator subsequently authorized bypassing the software temperature cutoff.
The rebuilt probe then **passed one live native dispatch**: 16,384 output bytes
matched exactly, 8,192 guard bytes stayed intact, fence sequence was 1, and all
32,768 allocated bytes were released (`budget_after=0`). The child exited zero;
the limited unit reported success without timeout/OOM. Whole-probe wall time was
4,876 microseconds, including setup and cleanup, not a kernel benchmark. No GPU
fault/reset messages appeared in the checked kernel-journal window.

Firmware/kernel thermal protections and running services were unchanged. This is
one fixed GTT buffer-fill validation, not an `ExecutionDevice` or GPU inference
backend. Beholdd's advertised serving capabilities and defaults remain unchanged.

### Reusable queue and packed arithmetic prototype

The optional `hag-native` feature now includes a trusted-shader serial HAG queue
and original BF16/Q8_0 matrix-vector shaders. The queue retains all five buffers,
VA mappings, context and BO list across dispatches, uses explicit GPU cache sync,
and permanently poisons/quarantines after uncertain completion or guard damage.
Beholdd owns packed formats, static shader assets and independent CPU references;
HAG contains no model-specific operator semantics. Shader code is immutable.

The first correctness suite is bounded to 64 rows by 256 columns, one wave64
group, serial F32 multiply/add, and complete Q8_0 blocks. It validates bitwise
serial results separately from the optimized CPU oracle, input immutability,
inactive outputs, allocation guards and stable resident memory charge. It is
not a throughput kernel or a `Device`/`ExecutionDevice` implementation.

Hardware-free verification passed: 56 standalone HAG tests, both C-header ABI
checks, strict all-target HAG Clippy, 52 Beholdd backend tests with `hag-native`,
the explicit LLVM shader check, and all 24 source-sync tool tests. The 21-file
snapshot matches the canonical dirty source. Logs are under
`/Execute/Logs/exec-hag/native-compute-*.log` and
`/Execute/Logs/exec-beholdd/hag-packed-linear-*.log` on the development host.

**The initial live attempt failed before arithmetic qualification.** At 21:00:36 EDT,
AMDGPU reset and recovered `comp_1.1.1`; the outer runner exited 124 and no fixture
passed. The host-tested lifecycle correctly refused reuse and retained resources.
The first dump expired before capture. A subsequent supervised, single-fixture
diagnostic captured the complete dump and identified a CPF execute-permission
fault at the command buffer's exact VA (`0x11000`). The IB had been mapped R-only.
The targeted fix maps it RX, retaining shader RX and data RW. No shader arithmetic
or register values changed. All 58 current hardware-free HAG tests and strict
Clippy pass, including mapping-permission and diagnostic-quarantine regressions.
The corrected path first passed one supervised BF16 1x1 dispatch at 23:05 EDT: exact
scalar/CPU output, intact guards and inputs, successful fence/context checks,
73,728 allocated bytes fully released, and process exit 0. The checked driver-log
window contains no AMDGPU/DRM entries. The 8-ms service runtime includes setup,
tracing and cleanup, not a throughput measurement.

At 23:14 EDT the same binary passed the separately authorized **16-case,
32-dispatch BF16/Q8_0 suite**, including 604 bitwise-checked output rows and
changed-input queue reuse. Optimized-CPU error was zero for the finite fixtures.
All input/weight, inactive-output and allocation-guard checks passed, and memory
accounting returned to zero after both queues closed. Process exit was 0; the
81-ms service runtime includes tracing and CPU verification, not a benchmark.
No AMDGPU/DRM entries appeared in the checked post-run journal window; the
diagnostic watcher expired normally without producing a crash dump.
This is bounded small-kernel correctness on the tested GC 11.5.1 device, not
general numerical, performance, larger-matrix or full-model qualification.

See the vendored [queue contract and validation record](../vendor/exec-hag/docs/native-compute.md)
and the [shader ABI](../crates/beholdd-backend/src/hag/kernels/README.md).
The normal `hag` feature still enables only discovery/preflight, and runtime
capabilities remain CPU-only. No service, model default, package or release changed.

### Resident execution adapter — 2026-09-27

`hag::native_execution::NativeExecutionDevice` implements the existing owned
execution interface under the explicit `hag-native` feature. It supports only
BF16 and complete-block GGML Q8_0 `LinearMode::Overwrite`, with 1..64 rows and
1..256 columns. `ScaledAdd`, SwiGLU and overlapping input/output views are refused
at recording, before any output is changed. No CPU fallback exists in this adapter.

One HAG queue holds both immutable programs, a packed-weight arena and an F32 tensor
arena. `NativeExecutionConfig` sets each capacity (1 byte through 1 MiB); the shared
`MemoryBudget` includes page rounding, guards, shader/IB and the reserved third
slot. Weight preparation aliases the original packed upload without expansion.
Four-byte-aligned free ranges are reclaimed only when every owning handle/batch/
submission releases them, and never after uncertain completion. Logical arena
reclamation does not release the queue's preallocated hardware charge.

Cloned devices share an owner and serialize queue access. Immutable recorded
batches retain all referenced allocations. Submission executes commands in order,
waiting for one physical fence per operator; the completed token retains its batch
and repeated waits do not resubmit. Device-resident intermediates are rebound as
inputs without host staging. Unsupported/foreign resources are rejected, and
transport failures permanently poison the adapter. Underlying HAG uncertainty
retains the complete hardware ownership chain instead of freeing in-flight memory.

`stats()` separates actual allocation charge, live/peak aligned arena reservations,
packed uploads, explicit host transfers, physical dispatch attempts/completions and
completed logical submissions. Host-transfer counters exclude IB uploads and HAG
guard/padding checks. `HAG_TRACE_SUBMISSION=1` is refused because payload tracing
would read numerical intermediates back to the host.

The explicit `hag_execution_probe` records BF16 32x32 -> Q8_0 4x32 and reuses the
two-command batch for three changed inputs. Its independent exact-integer oracle
is checked against the CPU executor before native access. It retains 2,184 packed
bytes and 272 tensor bytes, checks no adapter host transfers during submission,
reads only four final F32 values per round, and requires budget usage to return to
zero after dropping all owners. This composed path passed its own bounded live
test below; the earlier 32-dispatch single-operator suite alone did not establish it.

Hardware-free checks (these do not launch the example):

```sh
cargo test -p beholdd-backend --features hag-native --locked
cargo test -p beholdd-backend --features hag-native --example hag_execution_probe --locked
```

This stage does not enable serving, change model defaults or restart services.
Parallel reductions, asynchronous batches, additional operators, VRAM placement
and full-model execution remain separate work.

Offline verification for this extension:

- Beholdd workspace with `hag-native`, Vulkan and memory fault injection:
  **376 passed, 0 failed, 9 ignored**. Live GPU/checkpoint cases remained ignored;
  the separately invoked LLVM source/embedded-byte check passed.
- The 14 resident-adapter mock tests cover all 16 packed fixtures, dependent chains,
  immutable recording, foreign/forged handles, partial overlap, arena exhaustion
  and reclamation, concurrent cloned devices, transfer errors, partial dispatch
  failure, panic, completion-token retention and quarantined budgets.
- The example's two independent CPU-oracle tests passed. The binary builds and
  `--help` is nonexecuting; a tracing-enabled invocation against a nonexistent
  device path was refused before device access, as required.
- HAG passes 65 offline tests, both explicit C-header checks, strict Clippy and
  formatting. Its portable no-feature build passes 10 tests. Both projects' API
  documentation builds pass the strict broken-link check.
- All 24 source-sync tests and the 21-file snapshot check pass. Modified Rust files
  pass formatting and whitespace checks. Beholdd's pre-existing workspace-wide
  formatting drift and neighboring lint warnings remain; no unrelated files were
  reformatted to hide those failures. The new adapter/example have no Clippy warnings.

Logs on the development host are under
`/Execute/Logs/exec-beholdd/hag-resident-*-20260927.log` and
`/Execute/Logs/exec-hag/native-resident-*-20260927.log`. The built proof is
`/Execute/Builds/exec-beholdd/hag-foundation/debug/examples/hag_execution_probe`.
The live-tested binary was preserved before rebuilding subsequent extensions at
`/Execute/Builds/exec-beholdd/hag_execution_probe-resident-20260927-1be60e82`;
its SHA-256 is
`1be60e82a618401af85cca21bf114351b126a95e60018f3f372c1ffea932819a`.

### First resident-chain live pass — 2026-09-27, 12:28 EDT

With a fresh user-armed root crash watcher, one supervised process passed all three
changed-input rounds: **6 dispatches, 12 bitwise-exact final values, 48 verification
readback bytes, and zero budget after cleanup**. Packed uploads stayed at 2,184
bytes; logical tensor reservations stayed at 272 bytes; the fixed hardware charge
was 45,056 bytes. The intermediate stayed GPU-addressable in GTT, not necessarily
VRAM, and neither numerical tensor readback nor host staging occurred during
submission. IB updates and guard/padding reads remain part of HAG's synchronous
transport and are excluded from the adapter's tensor-transfer counters.

`HAG_TRACE_SUBMISSION=0` preserved that condition. Each operator retained its own
physical submission/fence; the test did not fuse commands into one IB. All batch,
clone, repeated-wait and accounting assertions passed. Process exit was zero;
the bounded runner reported success, 14-ms service runtime, 12-ms CPU, 2.0-MiB
peak memory and no swap. These timings include the CPU oracle/setup/cleanup and
are not a throughput measurement. The requested limits remained 256 MiB, no swap,
32 tasks, 50%-CPU, 15-second service and 10-second child with no-new-privileges.

No AMDGPU/DRM messages appeared in the checked 12:28:17–12:30:00 EDT kernel-journal
window, and no GPU devcoredump was present during the post-run check. The root
watcher was still active; its eventual termination status is separate from the
successful proof. No inference service, model default or serving capability changed.
This run checked final results, not a complete readback of intermediate tensors or
unchanged input/weight bytes. It is a bounded composition proof, not full inference.

See the vendored [resident-chain validation record](../vendor/exec-hag/docs/native-compute.md#bounded-resident-chain-validation--1228-edt)
for qualification limits and evidence. The live run log is
`/Execute/Logs/exec-beholdd/hag-resident-live-20260927-1228.log` with SHA-256
`dc1a64d995d06b5be00c2f59a7e1ae1e387854e835384501dbbebb563c2ffbdc`.

### SwiGLU and residual extension — 2026-09-27

The next bounded operator slice adds in-place `SwiGlu` and BF16/Q8_0
`LinearMode::ScaledAdd`. These new programs are not covered by the earlier live
linear proofs. Serving remains CPU-only while this extension is qualified.

SwiGLU accepts up to 64 elements, requires disjoint gate/up regions, and treats
an empty view as a retained no-op. A positive finite limit clamps gate from above
only and up in both directions; zero disables clamping. Residual accumulation
keeps the original matvec kernels intact: a matvec writes a private resident
scratch vector, then a separate multiply/add kernel applies
`output = output + scale * scratch` with no FMA. Scale must be finite. Linear
input/output overlap remains refused, including for scaled accumulation.

The third HAG data slot becomes a fixed 4-KiB auxiliary arena for immutable
parameters and private scratch. It occupies the same page-rounded hardware charge
as the previous one-byte reserved slot. Auxiliary live/peak reservations are
reported separately from packed weights and public tensors. Full-list validation
precedes recording-time allocations/uploads; failed capacity admission reclaims
completed auxiliary reservations without changing public tensors. Transport
failure still poisons the queue and follows HAG's uncertain-resource retention.

Recorded batch length counts semantic commands. Physical dispatch counters count
each actual native operation, so one scaled linear uses two dispatches/fences.
Parameters and scratch are allocated while recording, never staged between
operators during submission. Clones serialize complete batches, and reusable
batches retain their private scratch rather than sharing it with another batch.

The explicit `hag_ffn_probe` exercises gate/up BF16 projections, SwiGLU, and a Q8_0
down projection accumulated into a residual. Its f64 mathematical reference and
CPU executor checks are independent of the shader implementation. Unlike the
earlier dyadic linear fixture, nonlinear results require a declared numerical
tolerance; passing this gate must not be reported as bitwise, token-distribution,
model-quality or lossless full-inference parity. See the shared
[exact-inference contract](../vendor/exec-hag/docs/exact-inference.md).

The first live gate will isolate the new SwiGLU program before the complete
feed-forward suite. Both invocations require explicit CLI execution flags and
bounded supervision with crash capture; ordinary tests never access a GPU.

The full probe records three four-command batches (unclamped positive scale,
clamped negative scale, and clamped zero scale), reusing each for two changed
inputs/residuals. It expects six logical submissions and 30 physical dispatches,
5,184 packed bytes, 512 public tensor bytes and 408 private auxiliary bytes.
It checks all 576 activated-gate/up/final values after completed submissions,
requiring 2,304 explicit verification-readback bytes; submit/wait must not change
the adapter's tensor-transfer counters. The acceptance bounds are
`2e-5 + 2e-5 * abs(f64_reference)` for the activation/up stage and
`3e-4 + 3e-5 * abs(f64_reference)` for final residuals. Nonfinite results,
wrong-sign nonzero values and mismatched signed zeros are rejected separately;
the finite zero-scale fixture must preserve the residual bitwise. These checks
are preregistered, not adjusted after seeing native output.

Offline verification completed before any execution of these new programs:

- Workspace with `hag-native`, Vulkan and memory fault injection:
  **389 passed, 0 failed, 9 ignored**. This includes 21 adapter mock tests for
  allocation rollback, immutable batches, concurrent private-scratch reuse,
  retention and partial-failure quarantine. Ignored live tests were not run.
- All five FFN CPU/oracle tests and both earlier linear-probe CPU tests pass.
  Arithmetic-model edge tests are not physical SFU qualification.
- LLVM 18 independently assembled and matched all four immutable instruction
  payloads byte-for-byte; original BF16/Q8_0 payloads remain unchanged.
- Scoped formatting, whitespace, strict documentation-link checks and targeted
  Clippy pass. Clippy retains explicit allowances for pre-existing deprecation
  and `chunks_exact_to_as_chunks` dependency warnings; unrelated workspace
  formatting drift and manifest warnings were not changed.
- Standalone HAG's 65 offline tests, strict Clippy and formatting pass; its
  transport code and ABI are unchanged. All 24 source-sync tests and the exact
  21-file snapshot check pass.
- Both explicit probe modes refuse tracing-enabled execution before opening a
  nonexistent device; `--help` and test targets never open a GPU.

The ready probe is
`/Execute/Builds/exec-beholdd/hag-foundation/debug/examples/hag_ffn_probe`, SHA-256
`9ec3ce8b862543b8a3071b81328ca7b5cc8733caeb7cee75a75ef678b366dd52`.
Logs are under `/Execute/Logs/exec-beholdd/hag-ffn-*-20260927.log` and
`/Execute/Logs/exec-hag/native-ffn-*-20260927.log`; the checksum record is
`/Execute/Logs/exec-beholdd/hag-ffn-probe-20260927.sha256`.
**No new GPU dispatch has been performed for this extension.** A fresh root crash
watcher must be armed before its one-dispatch `--diagnose-first` gate; the full
30-dispatch `--execute` gate follows only after the isolated result is validated.
