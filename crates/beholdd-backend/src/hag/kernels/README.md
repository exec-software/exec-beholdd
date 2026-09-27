# Native GFX1151 packed matvec and elementwise proof kernels

These are original, Apache-2.0-licensed, deliberately small correctness kernels, not
production throughput kernels. They retain packed BF16 or GGML Q8_0 weights and
widen only the current element inside the shader. No expanded checkpoint, Vulkan,
HIP, ROCm runtime, or runtime shader compiler is involved.

## Shared ABI

One dispatch, one workgroup, 64 threads in wave64 mode. `s_version 0x2006` matches
GFX11 wave64; the host must select wave64 as well. Every lane handles its own
output row or element. Matvec admission requires `1 <= rows <= 64`, `1 <= cols <= 256`, exact
buffer lengths, and complete 32-element blocks for Q8_0. The shader also refuses
invalid geometry and workgroup IDs other than zero, without accessing memory.

The immutable program library has four entries: BF16 (adapter ID 0), Q8_0 (1),
SwiGLU (2) and scaled-add (3). Each includes its own 256-byte instruction-fetch
padding. Their payload lengths are 468, 540, 552 and 396 bytes; packing at
256-byte-aligned offsets 0, 512, 1280 and 2048 ends at byte 2444. All four share
the existing single 4096-byte shader allocation. The two matvec payloads are
unchanged by the elementwise extension.

### Packed matvec bindings

| Registers | Meaning |
| --- | --- |
| `s[0:3]` | Packed weights, raw byte-addressed SRD |
| `s[4:7]` | F32 input vector, raw byte-addressed SRD |
| `s[8:11]` | F32 output vector, raw byte-addressed SRD |
| `s12`, `s13` | Columns, rows |
| `s14` | System-supplied workgroup X ID; must be zero |
| `s15..s19` | Shader scratch; no host initialization |
| `v0` | Packed local work-item ID; low ten bits are X |
| `v1..v6` | Shader scratch |

### Elementwise bindings

| Registers | SwiGLU | Scaled-add |
| --- | --- | --- |
| `s[0:3]` | One F32 finite clamp limit | One F32 finite scale |
| `s[4:7]` | F32 up vector | F32 input/scratch vector |
| `s[8:11]` | Read-write F32 gate vector | Read-write F32 residual vector |
| `s12`, `s13` | Element count, constant 1 | Element count, constant 1 |
| `s14` | System workgroup X ID, zero | System workgroup X ID, zero |
| `v0..v7` | Lane, byte offset, scratch | Lane, byte offset, scratch |

Elementwise host admission requires `1 <= count <= 64`, scalar 1 in `s13`, one
group, four-byte-aligned addresses, an exact four-byte parameter descriptor and
exact `count * 4` byte input/output descriptors. The three descriptor extents
must be disjoint. Reading and writing the destination through SRD2 is intentional;
aliasing SRD1 with SRD2 is not permitted. All parameter and vector loads complete
before arithmetic, and stores complete before termination. No scratch/LDS, atomics,
barriers or data-dependent memory addressing are used.

The SRDs use base address low/high, stride zero, exact byte length in word 2, and
word 3 `0x30016fac`: XYZW selection, GFX11 format 32_FLOAT (22), raw bounds mode
(3), buffer type zero, no swizzle or resource-level bit. Unformatted load/store
instructions address bytes and do not perform format conversion. See Mesa's
[raw descriptor builder](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/common/ac_descriptors.c)
and [GFX11 resource fields](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/registers/gfx11-rsrc.json).

Required compute register values:

- `COMPUTE_PGM_RSRC1 = 0x408f0001`: eight VGPRs, reserved SGPR-count bits zero,
  nearest-even rounding, preserve FP32 and FP16 denormals, IEEE mode, no DX10 NaN
  clamp, CU mode, ordered memory.
- `COMPUTE_PGM_RSRC2 = 0x9c`: 14 user SGPRs and system workgroup-X ID; no scratch,
  traps, LDS, extra work-item dimensions, or exceptions.
- `COMPUTE_PGM_RSRC3 = 0`: no shared VGPRs or startup prefetch requirement.
- Thread dimensions `[64, 1, 1]`, group dimensions `[1, 1, 1]`, dispatch initiator
  `1` (compute enabled, wave64).

These fields follow the [LLVM AMDGPU register documentation](https://llvm.org/docs/AMDGPUUsage.html#code-object-v3-kernel-descriptor).
There are explicit VMEM load/store completion waits and conservative eight-cycle
NOP spacing between dependent vector operations. These stalls are intentional in
the first proof and must not be optimized away without numerical validation.

## Numerical contracts

### Packed matvec

Both kernels accumulate from positive zero in increasing-column order, with
separate F32 multiply and add instructions (no FMA or reassociation). BF16 widening
is the exact bit shift by 16. Each Q8_0 block is 34 bytes: a little-endian F16 scale
followed by 32 signed I8 values. Q8_0 first computes `f32(scale) * f32(quant)`, then
multiplies by the input and adds to the accumulator. Scale reads at offsets
`row_stride + block*34` remain two-byte aligned even at non-four-byte boundaries.

The matching Beholdd CPU references are `bf16::dot_bytes_scalar` and
`kquant::q8_0::dot`. Compare against those separately from an accelerated CPU
backend, which may use FMA and a different reduction order. NaN payload identity
is not a portable cross-device promise. The surrounding proof must distinguish
its finite test coverage from full model/inference qualification.

### Scaled-add

Each lane computes `product = scale * input`, then `output = old_output + product`
with separate round-to-nearest F32 instructions. There is no FMA or reassociation.
The old output is loaded before the store. The host requires a finite scale;
this does not qualify all possible input/output bit patterns or NaN payloads.

### SwiGLU

For a positive finite limit, gate is clamped only above and up is clamped to
`[-limit, limit]`. Ordered comparisons/selects deliberately implement Rust's
distinct semantics: a NaN gate becomes the positive limit (`f32::min`), while a
NaN up is retained (`f32::clamp`). The shader disables clamping for limits <= 0;
the public execution contract rejects negative or nonfinite limits before recording.

The activation uses `exp2((-gate) * f32(log2(e)))` and reciprocal multiplication
to approximate `(gate / (1 + exp(-gate))) * up`. This is not bitwise-equivalent
to the CPU library exponential/division. AMD documents one-ULP exp2/reciprocal
instructions with denormal flushing in the [RDNA3 ISA, sections 16.8/16.12](https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content).
For denominators above `2^96`, the shader evaluates
`(gate * rcp(denominator * 2^-32)) * 2^-32` before multiplying up. This avoids
premature reciprocal flushing near gate = -88, where a large up could magnify
the otherwise-lost result. No FMA is used.

Hardware-free staged tests cover a moderate finite grid with `|gate| <= 20`,
`|up| <= 20`, and limits 0, 0.5, 2, 10 and 20 using the explicit acceptance bound
`abs_error <= 2e-5 + 2e-5 * abs(f64_reference)`. They perturb modeled normal SFU
outputs by -1/0/+1 representable values. Separate regressions exercise gate near
-88 with up = 1e38, adjacent F32 values around exp overflow at -88.72284, clamp
asymmetry, zero signs and NaN/infinity classification. These are arithmetic-model
checks, not GPU emulation or proof of a global error bound. Physical SFU behavior
at overflow/underflow boundaries, exceptional values and arbitrary inputs remains
unqualified; no full-model or lossless inference claim follows from these tests.

## Offline verification

The four arrays in `mod.rs` are compiled from the adjacent `.s` files with LLVM 18.1.3
for `gfx1151`, explicitly enabling wave64. Each includes 64 `s_code_end` padding
words, fits within one 4096-byte shader allocation, and contains no relocations.
The assembler is a developer verification tool, not a Cargo build dependency.

From the Beholdd repository:

```sh
BEHOLDD_LLVM_BIN=/usr/lib/llvm-18/bin cargo test -p beholdd-backend --features hag-native \
  hag::kernels::tests::llvm_sources_match_embedded_words -- --ignored --exact
```

This test assembles, extracts the `.text` section, compares every byte with the
embedded words and decodes the resulting object. It never opens a GPU or loads a
model. Ordinary tests check bounds, register fields and fixed instruction shape.

Queues must upload shader bytes once and keep them immutable, retain all BOs and
VAs until confirmed completion, use native cache invalidation before consuming
host-rewritten inputs/IBs, and reject output on timeout or reset. A source/encoding
match does not prove live hardware stability or model correctness.

The supervised 2026-09-26 finite fixture suite passed 16 BF16/Q8_0 cases across
32 reused-queue dispatches, with 604 bitwise-checked output rows, unchanged
inputs/guards and complete cleanup. This does not qualify arbitrary numerical
inputs, larger shapes, throughput or model execution. See the authoritative
[HAG validation record](../../../../../vendor/exec-hag/docs/native-compute.md).
That prior live evidence does not cover the new elementwise programs or a composed
FFN; those require their own bounded, supervised validation record.
