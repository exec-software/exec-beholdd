# Experimental reusable native queues

`native-compute` adds a serial `linux::compute::ComputeQueue` on the same narrowly
allowlisted GC 11.5.1 device as the fixed probe. It is not a general inference
backend or an Anomalous kernel ABI. Model formats and arithmetic kernels remain
in Beholdd; HAG provides the hardware resource and command lifetime.

## Resource contract

One queue owns a dedicated render connection, normal-priority context, immutable
shader page, reusable command buffer, three resident data slots and one BO list.
Each data slot has a logical capacity of 1 byte through 1 MiB. All five GTT
allocations are page-rounded and charged to the caller's shared memory budget.
Every data slot includes a 4-KiB prefix, alignment padding and a 4-KiB suffix
checked after each dispatch. Shader and IB storage are 4 KiB each.

Host reads/writes and dispatch require `&mut self`; no handles, GPU addresses,
mapped pointers or borrowed storage escape. Every buffer is initialized/mapped
before its first GPU access. Kernel code is never overwritten after upload.
Data and command storage can be updated only while the queue is ready.
Shader and command-buffer GPU mappings are read/execute; data mappings are
read/write and non-executable. Command fetch requires execute permission even
though the IB contains PM4 rather than shader ISA. No mapping is GPU RWX.

Submission changes state before the one-shot CS ioctl. Only a real fence,
completed finite wait, healthy context and intact guards make the queue ready
again. Any uncertainty or a caught submission panic permanently poisons it;
later reads, writes and dispatches refuse. Drop retains the complete device,
context, mapping, BO and budget ownership chain until process exit. Explicit
`close()` reports cleanup failures and stops at the first uncertain release.
Timeout/process termination is not GPU cancellation or guaranteed reset isolation.

## Trusted shader boundary

Both construction and dispatch are `unsafe`: independently audited code must
match `GFX1151_SERIAL_ABI`, its bounded indexing and termination contracts. Generic
shape/length checks cannot validate arbitrary shader semantics. Do not feed
untrusted model/user bytes or arbitrary command packets into this API.

The fixed wave64 ABI has three raw byte-buffer descriptors in s0..s11, two scalar
arguments in s12/s13, group X in s14 and packed local ID in v0. HAG publishes the
register/descriptor/thread contract; Beholdd checks it before uploading its
static programs. Descriptor lengths must fit their slots; scalar values are
1..65536 and group X is 1..64. Kernel providers apply tighter semantic bounds.

`open_programs()` packs one through eight trusted programs into the same 4-KiB
shader page, with 256-byte-aligned entry points. Each program must include its
audited instruction-fetch padding, and the complete packed set must fit the page.
The existing `open()` API still selects one program at entry zero. Neither API
permits code replacement after construction; multiple entries require no extra
hardware allocation.

`dispatch_regions()` selects an immutable program and three `BufferRegion`
descriptors. Each region names a data slot, logical byte offset and nonzero length;
guards are not part of its addressable range. Descriptors may occupy disjoint
regions of the same slot. Out-of-bounds regions, overlapping descriptors and any
overlap with the complete shader page are rejected before command-buffer mutation.
Alignment and semantic shape restrictions beyond this raw-byte ABI belong to the
trusted kernel provider. The old `dispatch()` API retains program zero and the
three slot prefixes.

This is still one synchronous physical submission and fence per dispatch, not a
multi-operation command-buffer compiler. Completed outputs may become inputs to
the next dispatch without host tensor staging. Ordinary dispatch reads allocation
guards/padding, not numerical payloads. Payload tracing is an explicit exception;
resident adapters must reject `payload_tracing_enabled()` to preserve that promise.

Every reused IB sets `AMDGPU_IB_FLAG_EMIT_MEM_SYNC`. Linux's
`amdgpu_ib_schedule()` requests a pre-IB cache synchronization; the GFX11 ring's
ACQUIRE_MEM invalidates relevant caches so host-rewritten data is not stale.
Its completion fence provides device writeback before host readback. CPU fences
alone do not replace those GPU-side operations.

## Beholdd's first packed operators

The separately selected `beholdd-backend/hag-native` feature adds a bounded
`hag_linear_probe` example with original BF16 and GGML Q8_0 matrix-vector shaders.
Weights stay packed and only the current element is widened in shader registers.
These intentionally simple kernels use one 64-thread group, at most 64 rows and
256 columns, serial F32 multiply/add, and no FMA or reordered reduction. Q8_0
requires complete 32-element blocks (F16 scale plus 32 signed bytes).

The harness reuses one queue per format across changing shapes, weights and
inputs. It poisons output, compares every result bit with an independent serial
reference, separately bounds differences from the optimized CPU oracle, and
checks full input/weight storage plus inactive output and allocation guards.
The fixtures are finite small values, not complete floating-point edge coverage.
Encoding tests assemble the checked-in ISA sources with LLVM and compare every
embedded instruction byte; production builds do not require an assembler.

The ordinary `hag` feature still exposes discovery/preflight only. The separate
`hag-native` feature also provides a bounded experimental `ExecutionDevice` for
resident linear chains, with SwiGLU/residual extensions under separate qualification;
it is not registered with the serving runtime.
No serving capability or model default is changed by either proof.

## Validation and next gates

Normal tests are hardware-free. They inject syscalls and verify resource reuse,
descriptor updates, cache-sync flags, bad-argument refusal, fault/panic poisoning
and uncertain cleanup. Explicit Linux-header and LLVM tests remain opt-in.
Live examples must run under fixed memory/process/runtime limits. The development
host operator authorized omitting the software thermal cutoff; that does not
disable firmware/kernel protections or other isolation limits.

Multiple resident kernels, subregion bindings and Beholdd's bounded owned execution
adapter are implemented; one composed chain has passed the bounded live proof below.
Next are broader numerical/shape qualification, additional model operators and
efficient parallel reductions. Asynchronous retirement, VRAM transfer,
concurrency, device-loss recovery and real-model parity remain separate gates.
These kernels make no throughput or huge-model real-time claim.

## Packed-operator qualification — 2026-09-26

The standalone crate passes 58 hardware-free tests, both explicit C-header ABI
checks and strict all-target Clippy. Beholdd's complete backend suite with
`hag-native` passes 52 tests, including 15 HAG tests with independent packed/scalar
oracles; its separate LLVM assembly, extraction and disassembly check passes for
both shaders. All 24 source-sync tool tests and the 21-file snapshot check pass.

**The first arithmetic live test did not pass.** The initial BF16 fixture returned
incomplete fence status; no per-case PASS was printed. HAG poisoned/quarantined
the queue, and the outer process timeout exited 124 at approximately ten seconds.
The AMDGPU kernel log reports a `comp_1.1.1` timeout at 21:00:36 EDT, followed by a
successful compute-ring reset/recovery. No GPU VM-fault message appeared in that
captured window. This is a hardware bring-up failure, not numerical parity.

Further live attempts were stopped until privileged diagnostic capture was ready.
The initial root-readable dump expired before it could be copied. A second,
single-fixture diagnostic at 22:45:02 EDT reproduced the timeout, with successful
`comp_1.2.1` reset/recovery, and preserved the complete 6,064,631-byte dump.

That dump identifies a **command-buffer execute-permission defect**:

- Fault VA `0x11000` exactly matches the submitted IB, previously mapped R-only.
- Cached fault `0x700880` decodes to VMID 7, client 4 (CPF), permission fault 8,
  read access, and no mapping/walker error.
- The failed HQD has IB base `0x11000` and `CP_HQD_ERROR=0x200`
  (`IB_UTCL1_ERROR`).
- All 288 uploaded IB bytes and the full shader page match the intended stream.

[Linux's fault decoder](https://docs.kernel.org/gpu/amdgpu/debugging.html#decoding-a-gpuvm-page-fault)
defines permission bit 3 as missing execute, and the
[GC 11.5 client table](https://github.com/torvalds/linux/blob/v6.17/drivers/gpu/drm/amd/amdgpu/gfxhub_v11_5_0.c)
identifies client 4 as the command processor frontend. The fix adds execute
permission to the IB only (R to RX); shader RX and data RW stay unchanged.
An injected mapping-permission test now asserts that exact matrix. No shader,
resource register, arithmetic or cache-sync changes were made for this defect.
The corrected path passed the single-case validation below. Post-reset ring
contents from the failure are not a snapshot of the stalled shader PC.

### Corrected single-case validation — 23:05 EDT

One explicitly supervised `--diagnose-first` process passed BF16 1x1 with the
same shader, IB bytes, arguments and VA layout as the failing diagnostic. The IB
mapping is now RX. Sequence 1 completed (`wait.status=0`, context flags 0), the
output matched the ordered scalar reference bitwise and the CPU oracle exactly,
and input, inactive output and allocation guards were unchanged. All 73,728
allocated bytes were released (`budget_after=0`). The process exited 0; the
runner reported success, 8 ms service runtime, 992 KiB peak memory and no swap.
The runtime includes setup/tracing/verification/cleanup; it is not a benchmark.

The launch requested the existing 256-MiB memory, no-swap, 32-task, 50%-CPU,
15-second service and 10-second child limits with no-new-privileges. The transient
unit was already unloaded before the post-run property query; its absent-unit
default properties are not evidence about applied limits. The runner's successful
exit and resource report are retained in the log. There were no AMDGPU/DRM journal
entries in the checked 23:05:07–23:05:59 EDT window.

This initial run confirmed one BF16 case after the transport fix, not Q8_0,
broader shapes, queue reuse, model execution or throughput. It submitted only
one dispatch; the separately authorized broader suite is recorded below.
The tested binary SHA-256 is
`de048fd52e620b330fa7ca18a05c91a58e56a6320fdbabe0f67779c09c5db5ea`.

### Bounded packed-suite validation — 23:14 EDT

The same fixed binary passed the full finite fixture suite in one supervised
`--execute` process, with root crash capture still armed and the same requested
resource/runtime limits. There were no retries or changes between cases.

- 16 cases: 10 BF16 and 6 GGML Q8_0, bounded to 64 rows and 256 columns.
- 32 dispatches: each case ran twice with changed input, using one resident
  queue per format. BF16 fence sequences were 1–20; Q8_0 sequences were 1–12.
- 604 output rows matched the independent ordered scalar reference bitwise;
  the optimized CPU comparison also had zero observed absolute error for these
  finite fixtures. This is not coverage of all floating-point inputs/edge cases.
- Every completed wait and context check passed, as did full input/weight
  immutability, inactive-output poison, allocation guards and stable memory
  accounting. Resident charges were 73,728 bytes (BF16) and 61,440 bytes (Q8_0).
  Both queues closed successfully and final budget usage was zero.
- The process exited 0. The runner reported success, 81 ms service runtime,
  75 ms CPU time, 1.2 MiB reported peak memory and no swap. Timing includes
  setup, verbose trace output, CPU references, readback and cleanup; it is not
  a kernel or inference benchmark.
- No AMDGPU/DRM journal entries appeared in the checked 23:14:05–23:15:53 EDT
  window. The root capture watcher reached its existing ten-minute deadline
  without a dump (`dump_bytes=0`, `dump_read_completed=no`). Its TERM status 143
  describes the diagnostic watcher expiring, not the successful GPU test.

This establishes packed-kernel correctness and synchronous queue reuse only for
the tested fixtures/device. It does not establish general floating-point parity,
larger matrices, concurrency, device-loss recovery, model execution or serving.
At this stage the next gates were broader numerical coverage and composed
device-resident operations through Beholdd's owned execution interface. The
subsequent bounded composition result is recorded below; it does not change
advertised runtime capabilities.

Evidence on the development host:

- `/Execute/Logs/exec-beholdd/hag-packed-linear-live-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-packed-linear-driver-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-diagnostic-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-capture-20260926.WMLAPv/`
- `/Execute/Logs/exec-beholdd/hag-linear-fixed-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-fixed-driver-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-suite-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-suite-20260926.sha256`
- `/Execute/Logs/exec-beholdd/hag-linear-suite-driver-20260926.log`
- `/Execute/Logs/exec-beholdd/hag-linear-suite-capture-status-20260926.txt`

The captured dump SHA-256 is
`0bbd687529c1c437d7760537f7b4e18ce0fea7087773888812f800768c8803d4`.

For explicitly supervised diagnostics only, `HAG_TRACE_SUBMISSION=1` snapshots
idle mapped bytes and VA/descriptor/IB metadata before submission, then records
sequence, wait and context state. It can expose workload bytes; retain logs
privately. It never reads mapped buffers after uncertain completion or clears
poison. The Beholdd example's `--diagnose-first` option submits only BF16 1x1
once while retaining the original queue capacities and VA layout. It is not the
full parity suite and does not qualify Q8_0 or queue reuse.

The fixed fill, single BF16 case and bounded packed suite are scoped proofs.
Serving/defaults remain unchanged.

## Resident composition extension — 2026-09-27

The multi-program/region extension passes 65 hardware-free tests, both explicit
Linux C-header ABI checks, strict all-target Clippy and formatting. Regressions
cover packing/alignment, admission before allocation, remapped adjacent regions,
program switching, rejection before buffer mutation and original ownership/failure
behavior. The prior packed-suite result does not qualify these new bindings.

Beholdd's `hag_execution_probe` is the explicit next live gate: a resident BF16
32x32 operation feeds Q8_0 4x32, repeated for three changed inputs. It checks
immutable recorded-batch ownership, packed-byte accounting, no adapter payload
traffic during submission, exact final results and final budget release. This
composed path passed the supervised run below. It is not model inference, a
throughput benchmark or a claim that several operators share one physical fence.

### Bounded resident-chain validation — 12:28 EDT

At 12:28:47 EDT one process passed BF16 32x32 -> Q8_0 4x32 on the same allowlisted
GC 11.5.1 device. The immutable two-command batch was reused for three changed
inputs: six physical dispatches and 12 finite final values matched the independent
exact oracle bitwise. The CPU executor had independently passed the same fixture
before native access. There were no retries or program changes during the run.

The queue retained 2,184 packed-weight bytes and 272 logical tensor bytes inside
45,056 charged bytes, including arena page rounding, shader/IB, guards and the
reserved slot. Preparing weights did not expand or reupload them. Original source
commands, weight handles, intermediate handle and device were dropped before reuse;
the recorded batch and cloned device retained their resources. Repeated waits on
cloned completion tokens did not resubmit work. Final budget usage returned to zero.

The intermediate remained in GPU-addressable GTT storage between the operators;
this is not a claim of on-chip/VRAM residency. Adapter host-read/write counters did
not change during submit/wait. Only four final F32 values per round were explicitly
read back for validation (48 bytes total). HAG still uploads the small IB and reads
guard/padding regions per dispatch; those are not numerical tensor staging. Payload
tracing was disabled (`HAG_TRACE_SUBMISSION=0`).

The checked binary SHA-256 was
`1be60e82a618401af85cca21bf114351b126a95e60018f3f372c1ffea932819a`.
That binary is archived on the development host at
`/Execute/Builds/exec-beholdd/hag_execution_probe-resident-20260927-1be60e82`
so rebuilding later extensions does not overwrite the qualified baseline.
The runner requested 256-MiB memory, no swap, 32 tasks, 50%-CPU, a 15-second service
limit and 10-second child limit with no-new-privileges. It reported success/exit 0,
14-ms service runtime, 12-ms CPU, 2.0-MiB peak memory and zero swap. These include
CPU-oracle checking, setup and cleanup; they are not inference throughput results.
The user-armed root diagnostic watcher was active, and no devcoredump appeared
during the check. No AMDGPU/DRM entries occurred in the inspected
12:28:17–12:30:00 EDT kernel-journal window; unrelated host audit entries were present.

Evidence on the development host:

- `/Execute/Logs/exec-beholdd/hag-resident-live-20260927-1228.log`
- `/Execute/Logs/exec-beholdd/hag-resident-driver-20260927-1228.log`
- `/Execute/Logs/exec-beholdd/hag-resident-unit-20260927-1228.log`
- `/Execute/Logs/exec-beholdd/hag-execution-probe-20260927.sha256`

The live log SHA-256 is
`dc1a64d995d06b5be00c2f59a7e1ae1e387854e835384501dbbebb563c2ffbdc`.
This validates one small resident chain on this device, not arbitrary values,
full models, optimized reductions, asynchronous execution or serving readiness.
The composed proof checks final outputs, not every intermediate element or every
unchanged input/weight byte; the earlier isolated suite's immutability checks are
separate evidence, not assertions made by this new run.
Broader shapes/numerics and additional model operators remain the next gates.

## Subsequent feed-forward extension — not yet live-qualified

Beholdd is extending its bounded executor with SwiGLU and scaled residual addition.
The same immutable-library, three-disjoint-descriptor transport carries these
operators; HAG gains no model-specific semantics or raw-argument exceptions.
Beholdd uses the third resident slot for immutable F32 parameters and private
matvec scratch. Parameters and scratch are prepared during recording; a scaled
linear operation lowers to a packed matvec plus an elementwise multiply/add, each
with its own physical submission/fence. Numerical tensor intermediates stay in GTT.

These are new trusted programs requiring new live evidence. In particular,
SwiGLU's exponential and reciprocal need explicit numerical error bounds and
special-value handling; they are not covered by the previous linear suite's
bitwise dyadic fixtures. The first planned test isolates SwiGLU, followed by a
small gate/up/activation/down/residual block. This does not enable model inference
or alter serving defaults. See Beholdd's `docs/hag-backend.md` for operator bounds,
scratch accounting, test configuration and qualification status.

Its hardware-free integration checks now pass: Beholdd workspace 389 passed,
zero failed, nine ignored; five independent FFN CPU/oracle tests; all four
assembly/embedded-byte matches; and the 21 adapter mock tests. Standalone HAG
still passes 65 offline tests, strict Clippy and formatting with no transport or
ABI change. Those results do not establish hardware execution of the new
programs. The prepared `hag_ffn_probe` SHA-256 is
`9ec3ce8b862543b8a3071b81328ca7b5cc8733caeb7cee75a75ef678b366dd52`;
the new live gate remains pending a freshly armed crash watcher.
