# Native backend gates

## What this change establishes

The standalone `exec-hag` crate is the source of truth. Beholdd consumes hardware
services rather than another inference runtime. The initial Linux implementation
corrects the prototype's malformed AMDGPU queries, GEM allocation/close commands,
borrowed-FD lifetime and mutable public mapping state. Its shared budget removes
the prototype's check-then-increment race and manual release leaks.

Linux uses render nodes only, not privileged card/master access. Query data is
kernel-reported, not guessed from PCI IDs or an unrelated KFD topology node.
Memory operations are explicit; discovery never loads a model or initializes a
compute pipeline. General native compute is unavailable and selection fails closed.
The separate [native probe](native-probe.md) now implements one closed experimental
shader dispatch with checked submission/completion; it is not a serving backend.
One live dispatch passed on the allowlisted GC `11.5.1` device, including exact
output/guard verification and cleanup. That result does not qualify other heaps,
architectures, concurrency, reusable queues or inference operators.
The new [serial queue prototype](native-compute.md) is hardware-free tested.
Its command-buffer permission fault is corrected and the supervised BF16/Q8_0
fixture suite passes exact output/guard/cleanup checks across 16 small shapes and
32 reused-queue dispatches. One resident BF16-to-Q8_0 chain also passes through
Beholdd's owned execution seam without intermediate host tensor staging. Subsequent
SwiGLU/residual programs require their own qualification. Wider numerical coverage, larger operators and full
model execution remain open; it is not a working inference backend.
Host-visible memory is explicitly initialized. Cleanup failures quarantine the
device owner and reservation until process exit; explicit `Buffer::close()` returns
the OS error and the device's counter also records failures from implicit `Drop`.
This deliberately sacrifices reclaimability rather than guessing that the kernel
released storage. It is not automatic recovery.

The old prototype's Vulkan loader lifetime, descriptor exhaustion and readback
usage bugs are not carried into this library: it has no Vulkan path at all. The
old `exec-bog` source is not repaired by this migration and must not be substituted
for the standalone crate.

## Gates still required before replacing Vulkan

1. **Hardware-qualified memory.** Under explicit resource/thermal limits, verify
   information queries, GTT/VRAM allocation, mapping and cleanup against actual
   supported devices. Mocked syscall tests and header parity are necessary but
   do not establish device support or memory coherency under GPU access.
2. **Native submission.** Extend the fixed proof's initial live pass with repeated
   and failure-path qualification of mapping, submission and completion, then generalize to
   reusable validated kernel objects and bounded command queues. Identify the
   ISA from reliable device information and refuse unsupported architectures.
   Never construct a graphics-API fallback behind this API.
3. **Resource lifetime under failure.** Prove that cancelled, dropped and failed
   submissions retain allocations until hardware is finished or safely isolated.
   Validate device-loss behavior and concurrent calls before sharing queues.
4. **Packed kernels.** Start with BF16 and Q8 linear operations. Keep checkpoint
   bytes packed, account for every device allocation and staging buffer, and
   compare numerical output with Beholdd's CPU reference. Then implement the
   remaining model operators, including the routed-MoE path.
5. **Beholdd execution integration.** Extend the bounded owned-resource
   `ExecutionDevice` adapter beyond its small resident proofs: preserve foreign-resource
   rejection, shape/bounds checks, immutable batches and completion lifetime. Add model-level
   integration without per-operator host readbacks or an expanded full checkpoint.
6. **Serving/release qualification.** Run model parity, bounded performance and
   end-to-end tests before advertising `hag` in runtime capabilities or changing
   Antimatter's shipped defaults. Keep CPU as the reference and leave the existing
   Vulkan bring-up path available until the replacement clears these gates.

## Anomalous boundary

The target includes kernel-level support in Anomalous. Memory placement, DMA
isolation, queue scheduling and completion are kernel mechanisms; model formats,
tensor semantics and token generation remain above that boundary. The proposed
Anomalous ADR 0009 describes this separation but is not an accepted implementation.

This Linux transport is a development host, not the future Anomalous ABI. Do not
export DRM handles, file descriptors, Linux errno values or process addresses as
portable kernel identifiers. Design that ABI with Anomalous's own ADR process
when the first real submission/lifetime contract is known. The current crate is
`std`-based, not ready for linking into a kernel.

Architecture-specific inference engines remain above this boundary. Their no-loss
optimization and measurement requirements are recorded in [exact inference](exact-inference.md).
