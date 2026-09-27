# Closed native submission proof

The opt-in `native-probe` feature adds one fixed AMD/IGT GFX11 buffer-fill
shader. It does not enable an inference backend, accept arbitrary kernels or
change `implementation_status().native_compute` / `require_native_compute()`.

The recipe is adapted only from IGT's **positive** memset dispatch, pinned at
`691cc6fd50d5a3f6f2b5805c9698af1df28f6830`. The full IGT dispatch suite also
contains deliberate hangs, resets and scheduler-mask changes: **do not run that
suite to reproduce this proof**. HAG does none of those operations. Its ordinary
tests use an injected driver, not live device nodes.

## What it tests

A dedicated render-node connection owns one normal-priority compute context,
three GTT buffers, queried-range GPU virtual-address mappings, a BO list and a
single indirect command buffer. The fixed shader writes 16 KiB of `0x22`; a CPU
reference checks every output byte and both 4-KiB canary guards. Shader and IB
storage add 8 KiB, for 32 KiB of charged GPU allocations in total. All output is
initialized and mapped before submission, so first-map initialization cannot
overwrite a device result during readback.

The device gate requires the local AMD device/family and physical discovery
version `11.5.1`, plus the kernel's compatible command-interface version and ring
zero. An unknown device, IP version, VA range, alignment or host page size is a
refusal, not a guessed target. Other GFX11 devices are not automatically qualified.
On this GPU the kernel reports interface `11.0` while discovery reports physical
IP `11.5.1`: `gfx_v11_0_ip_block` is shared across those hardware revisions.
The gate checks both values and never derives an ISA solely from the PCI family.

CS is issued once, never replayed on EINTR. The finite completion deadline is an
absolute `CLOCK_MONOTONIC` timestamp constrained below `i64::MAX`; larger values
are an infinite-wait sentinel in the AMDGPU driver. A returned fence must be a
real sequence, not zero or the latest-sequence sentinel. Readback requires both
completed wait status and a clean context-state query.

An uncertain submission, wait, VA operation or cleanup quarantines its complete
ownership chain and budget until process exit. This prevents stale memory reuse;
it does **not** cancel submitted GPU work. The fixed, bounded shader has no loops.
The kernel driver remains responsible for scheduling and hardware fault handling.

## Reproduction and safety

Build and run all **hardware-free** checks first:

```sh
cargo test --locked --all-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features linux::submission_uapi::tests::submission_matches_installed_linux_headers -- --ignored --exact
cargo build --locked --features native-probe --example native_probe
```

Inspect only (no allocation or submission):

```sh
target/debug/examples/native_probe /dev/dri/renderD128
```

Actual execution is an explicit operation:

```sh
target/debug/examples/native_probe --execute /dev/dri/renderD128
```

Do not run the execution command unattended or bare during bring-up. Place it
under a hard memory/process cgroup and a process timeout, following the operator's
explicit thermal policy. Do not stop another user's
workload, change clocks, reset the GPU or change driver/scheduler settings to
make the test pass. Without operator approval for a busy/hot host, defer live work.

The two-second bound applies to the fence completion wait, not every driver ioctl.
A process timeout and thermal supervisor cannot guarantee cancellation of GPU
work or prevent a shared-GPU reset. Run on an appropriate development machine;
the host display and other GPU clients may share the same hardware.

Successful output must say `PASS native shader`, verify 16,384 output bytes and
8,192 guard bytes, and report `budget_after=0`. Wall time includes discovery,
allocation and cleanup; it is **not** a kernel benchmark or tokens/second.

### Execute development-host supervision

Build the current example into `/Execute/Builds/exec-hag/native-probe` before
using it. Do not compile inside the 256-MiB execution limit below. For the current
Strix Halo development host, the operator explicitly authorized bypassing our
software temperature cutoff. The successful run below omitted the thermal-guard
wrapper while retaining every process/memory/time limit. No firmware/kernel
thermal protection, fan, clock, scheduler or system-wide service was changed.

The following is a host-specific, explicitly opt-in recipe, not a portable HAG
dependency. Adjust the checkout, binary and log paths to the verified local
locations. A working systemd user manager with delegated cgroup limits is
required. Verify the actual cgroup limits with a harmless command before GPU work;
do not fall back to an unrestricted launch if supervision cannot be established.

```sh
systemd-run --user --pipe --wait --collect --expand-environment=no \
  --property=MemoryMax=256M --property=MemorySwapMax=0 \
  --property=TasksMax=32 --property=CPUQuota=50% \
  --property=RuntimeMaxSec=15s --property=TimeoutStopSec=1s \
  --property=KillMode=control-group --property=NoNewPrivileges=yes \
  /usr/bin/timeout --kill-after=1s 10s \
  /Execute/Builds/exec-hag/native-probe/debug/examples/native_probe \
  --execute /dev/dri/renderD128
```

For a host requiring a software thermal cutoff, insert Beholdd's
`tools/thermal_guard.py` before `timeout`, with explicit thresholds and a log
path. It checks Tctl **before spawning**, refusing hot or invalid sensor readings.
Its `process_started=false` / `abort_phase=preflight` means no probe was launched,
not a failed shader and not a completed hardware qualification. Preserve the
command's exit status and output alongside the thermal log. These CPU/process
limits complement HAG's fixed GPU allocation budget; they do not limit every
driver-internal allocation or guarantee recovery from a GPU fault.

## Next gates

Even a successful live run establishes a small command/completion proof only.
Reusable owned queues,
asynchronous retirement, explicit residency and transfer accounting, packed
BF16/Q8 arithmetic, model-level parity and end-to-end serving remain separate
gates. See [exact inference](exact-inference.md) for the no-loss and measurement
contract, and [the backend roadmap](native-backend.md).

## Local validation status — 2026-09-26

All 44 hardware-free unit tests and both separately enabled Linux C-header ABI
checks passed. Strict all-target Clippy and formatting checks also passed.
The injected-driver tests cover the complete command lifecycle, interrupted and
failed submissions, finite-wait failures, context faults, output/guard corruption,
cleanup failures and panic quarantine. Packet golden tests and installed-header
ABI checks run without a GPU. Offline LLVM assembly for `gfx1151` reproduces the
pinned shader bytes; that is an encoding check, not hardware execution.

Read-only inspection of `/dev/dri/renderD128` reports device `0x1586`, family `150`,
interface `11.0`, physical discovery `0x0b0501` and ring mask `0xf`, passing the
narrow identity gate. The initial attempts were deferred because the development
host reached approximately 100°C under other workloads. Existing workloads and
running inference services were left untouched.

The follow-up supervision check verified real cgroup limits of 256 MiB memory,
zero swap, 32 tasks and 50% of one CPU. The corrected thermal supervisor passed
27 hardware-free tests. A harmless `/usr/bin/true` run succeeded at 68°C, but the
host quickly heated again; the subsequent guarded rebuild refused at 84.625°C
before spawning Cargo (`process_started=false`, `abort_phase=preflight`). This
brief cooling interval was not a stable window for first hardware qualification.
No GPU probe was launched during those initial attempts. Their development-host logs are
`/Execute/Logs/exec-hag/native-probe-thermal-preflight-20260926.log` and
`/Execute/Logs/exec-hag/native-probe-build-20260926.log`; supervisor regression
results are in `/Execute/Logs/exec-beholdd/hag-thermal-preflight-tests.log`.

### Successful live proof

After the operator authorized bypassing the software temperature cutoff, the
current example was rebuilt and executed once on 2026-09-26 at 20:40 EDT. It
returned:

```text
PASS native shader: 16384 output bytes exact; 8192 guard bytes intact; fence=1; allocation=32768 bytes; budget_after=0; wall_time_us=4876
```

The child exited zero and the unit reported success without a timeout, OOM or
signal termination. Successful return required completed fence status, clean
context state, exact readback and successful resource teardown. The accessible
kernel journal covering 20:39:44–20:41:04 contained no matching AMDGPU/reset,
ring-timeout, VM-fault or OOM messages. This is one positive GTT-backed fill,
not a stress/failure test, kernel-only benchmark or inference-capability claim.
`implementation_status().native_compute` remains false.

The host ran Linux `6.17.0-1024-oem`; the debug binary was built using Rust
`1.100.0-nightly (809936eac 2026-09-12)`. Source was an explicitly dirty working
tree based on `1ae8cc26c516baf3ef1641239abb8137a3c381f3`, not a published release.
Binary SHA-256:
`1a3e08f935de695f8c370e4bf2d752299854d040924fef3c1601d174629afd7e`.

Development-host evidence:

- `/Execute/Logs/exec-hag/native-probe-live-20260926.log`
- `/Execute/Logs/exec-hag/native-probe-build-unblocked-20260926.log`
- `/Execute/Logs/exec-hag/native-probe-identity-20260926.log` (source/binary hashes)
- `/Execute/Logs/exec-hag/native-probe-kernel-window-20260926.log` (filtered journal check)
