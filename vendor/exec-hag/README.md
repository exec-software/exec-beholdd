# HAG — native hardware for Beholdd and Anomalous

This repository is the standalone Rust home of `exec-hag`. HAG is intended to
replace Beholdd's Vulkan transport with native hardware access, and eventually
use Anomalous kernel services for memory and command execution.

**Current status: native memory and bounded reusable compute, not a working
inference backend.**
Linux AMDGPU discovery, information queries, budgeted GEM allocation and bounded
host access are implemented. The experimental `native-probe` feature adds a closed
single-shader submission/completion test. The separate `native-compute` feature
adds an experimental reusable serial queue with immutable program selection and
resident subregion bindings; it is not a qualified general execution backend.
Successful discovery/allocation or a fixed proof must never be
reported as successful GPU inference. HAG refuses compute rather than selecting
CPU or Vulkan behind the caller's back.

The fixed proof passed one supervised live dispatch on the allowlisted AMD
`0x1586` / GC `11.5.1` development device. See its [validation record](docs/native-probe.md)
for exact output, cleanup, execution limits and remaining qualification gates.

The first Beholdd packed-arithmetic attempts exposed missing execute permission
on the command buffer and triggered recovered compute-ring resets. After that
mapping fix, the supervised BF16/Q8_0 fixture suite passed: 16 bounded cases,
32 dispatches and 604 bitwise-checked rows, including changed-input queue reuse,
guards and cleanup. **This is small-kernel correctness, not production inference
or throughput qualification.** See [the experimental queue status](docs/native-compute.md)
for exact coverage and remaining gates.

Beholdd's new resident execution adapter composes those packed operators through
its owned `ExecutionDevice` interface. One supervised BF16-to-Q8_0 chain passed
three changed-input rounds with resident GTT intermediates and no host tensor
staging. This remains a small synchronous proof, not model/serving qualification.

## Boundaries

- **Beholdd:** model formats, packed weights, operator semantics, inference,
  scheduling, residency policy and CPU numerical references.
- **HAG:** device discovery, allocation ownership, accounting, and bounded native
  command submission/completion. No tokenizer or model loader.
- **Linux transport:** DRM render nodes and AMDGPU UAPI, isolated in `src/linux`.
  No Vulkan, SPIR-V, Mesa, ROCm or libdrm userspace runtime is required.
- **Anomalous target:** kernel-level memory, queue, isolation and completion
  mechanisms behind a separate transport. Linux file descriptors/ioctls must not
  become the portable contract. This crate currently uses Rust `std`; it is not
  a kernel/no_std library and defines no Anomalous kernel ABI yet.

The older C tree remains in `legacy/` for reference. The Rust prototype embedded
in `exec-bog/crates/exec-hag` is also historical: it mixes model serving with an
implicit Vulkan path and is **not** the library built here. We are not importing
its shader pipeline, expanded-f32 weight cache, global GPU context or CPU fallback.

## Build and test

```sh
cargo test --locked --no-default-features
cargo test --locked --features linux-drm
cargo test --locked --all-features
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo fmt --check
```

Tests do not need a GPU or a model and never dispatch GPU work. The optional
`linux-drm` feature enables native Linux discovery/memory APIs; without it the
portable budget and implementation-status APIs have no dependencies.

`implementation_status()` describes compiled functionality, not the machine.
`require_native_compute()` currently returns a typed error on every platform.
Linux `AmdGpuDevice::discover_report()` provides device and rejection diagnostics
without allocating GPU buffers. Buffer creation is separate and requires an
explicit shared memory budget.

See [the opt-in native probe](docs/native-probe.md) before executing any GPU work.
Ordinary example invocation only inspects the device; `--execute` is a separate,
supervised operation, never part of normal tests or Beholdd startup.

The design target includes architecture-specialized engines and no-loss memory/I/O
optimization. [Exact inference](docs/exact-inference.md) defines the preservation
and end-to-end measurement contract; it makes no real-time throughput promises.

## Safety rules

Memory budgets use checked atomic admission and owned, non-cloneable reservation
guards. A zero-byte limit means zero capacity; unlimited accounting is explicit.
Allocations reserve their page-rounded footprint before reaching the kernel and
release it after cleanup. Buffers retain their device connection, keep GEM handles
and mappings private, and reject overflowing/out-of-range host accesses.
GTT storage is initialized before its first host access. `Buffer::close()` reports
cleanup errors; `Drop` records them through the device's cleanup-failure counter.
If unmapping or releasing a handle fails, the device owner and budget charge are
conservatively retained until process exit. No uncertain release credits the budget.

No guessed ISA support or automatic heap/backend fallback is allowed. Linux
memory management alone does not prove that a particular GPU can execute a
kernel. See [the native backend roadmap](docs/native-backend.md) for the remaining
gates and the known limits of this foundation.

## Versioning and license

`VERSION` is the Execute rolling repository version (`v1 → v2 → …`), bumped
mechanically with a default-branch commit. Cargo's `0.1.0` describes API
compatibility independently. MIT; see [LICENSE](LICENSE) and
[thirdparty.md](thirdparty.md).
