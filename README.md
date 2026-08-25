# beholdd

A modular inference engine and server, built from the ground up in Rust.

beholdd runs large models on the hardware you actually have, and tells you the truth about
what it is doing. It is not a wrapper. There is no `llama.cpp` underneath, no vLLM, no
Ollama, no lemonade — every token beholdd produces comes out of our own arithmetic.

Developed in-house, for in-house use: daily development work both local and hosted,
embedded in game projects, and as the substrate for our transformer research and for Liz.
Intended to be open-sourced once it has earned it.

**Status: M3 native serving is implemented; all four scoped M3 validation gates have
passed.**
The storage formats and CPU arithmetic
are implemented; one
real Qwen3-MoE block agrees with an independent f64 oracle to 8.56e-7 relative L2, and the
full 48-layer model greedily decodes coherent text with incremental KV caches. Exact-byte
streaming now has bounded cyclic/demand caches, checked fit planning, cgroup-aware memory
budgets, measured RSS/I/O reporting, and default refusal of unsafe checkpoint storage.
GGUF and Safetensors now feed those memory modes through the same checked, format-neutral
weight-range contract.
A 257 GB Qwen3-Coder-480B checkpoint decodes coherently, and 8.60% faster per generated
token with prefetch on than off across three paired, byte-identical trials, inside a hard
32 GiB no-swap cgroup on a 94 GiB-RAM host -- 2.73x physical RAM, closing the literal
several-times-larger-than-physical-RAM gate. Streamed and resident execution are also
byte-identical on the 30B checkpoint. The
[model-agnostic streaming program](docs/research/model-streaming.md) now has its Qwen
baseline; Kimi K3 (2.8T parameters, a 1.56 TB checkpoint) is the next stress target for the
same substrate, not a separate implementation. The first native runtime, HTTP/SSE server,
Qwen tool translation, CLI, and in-process embedding path are now wired through that same
arithmetic. Real-checkpoint non-streaming, SSE, native-to-OpenAI tool translation, literal
worker liveness, embedded/HTTP parity, and Stringboard-driven tool execution/replay gates
have run successfully under hard memory and thermal containment. The bounded
product-client smoke completed its tool turn and final replay in 1,622,970 ms (about
27m03s) before the guarded service subsequently reached its configured 30-minute
`RuntimeMax` and exited with timeout status 143. The inference/build result passed; the
service lifecycle did not pass cleanly. The previous generation (`exec-bog`) remained
untouched on port 6767 while v2 used the isolated port 6768.

---

## Why this exists

We already wrote an inference server. It works, and it is a wrapper: `beholdd-engine`
spawns `llama-server`, `k3-serve` and `glm5-serve` as subprocesses and proxies HTTP to
them. An audit in August 2026 confirmed it and found something worse underneath —

> An engine *was* written. `exec-hag` is 3,588 lines of real AMDGPU DRM driver, real
> Vulkan compute pipeline, GGUF loader, forward pass. **And nothing routed to it.** Every
> model in the config said `backend: auto | kimi | glm`. Not one said `hag`. The library
> compiled; its tests did not, because nothing ran them.

That is the failure this project is designed against. Not "we never wrote an engine" —
we did — but **the product path routed around it to something that already worked, and
the unused thing rotted in place.** Any architecture that permits that will suffer it
again.

So the first rule is structural:

> **There is exactly one path from a request to arithmetic, and it goes through our
> kernels.** When beholdd cannot run something, it refuses and says why. It does not
> shell out to a program that can.

That is a real cost. It means beholdd supports fewer models than llama.cpp on day one,
and possibly forever. It buys the only thing that matters here: every optimisation we
make is on the path that actually runs, and every regression is on the path that is
actually tested.

## What we already know

beholdd v2 starts with measurements, not intentions. Each of these came from running
something and looking, and each one shaped the design.

**A performance number is meaningless without naming the device it came off.** The same
expert-shaped 12 MB reads measured 131.6 MB/s from a USB spinning disk and 4,928 MB/s
from an NVMe. A DeepSeek-V4 decode went from 33.5 s/token to 1.84 s/token with no code
change at all — the checkpoint had simply been moved to the wrong disk, and nothing in
any log connected "the model is slow" to "the model is on rust". *beholdd reports the
device and the achieved rate for every model it loads.*

**Parallel-region granularity beats thread count.** OpenMP defaults to every logical CPU.
On a 16-core SMT2 box that default cost **9.5×** — 1.25 s/token at 16 threads against
11.85 s/token at 32, identical I/O, byte-identical output. The tell was that the lm_head,
one big region over 129,280 rows, was unchanged at 0.020 s while attention — many small
regions — went 24.8× slower. The penalty is per fork/join barrier, not per flop. A
follow-up probe on the shared kernels confirmed the mechanism transfers, and found the
inverse too: the one-big-region control ran **22% faster** on 32 threads. *SMT is not bad
for this arithmetic. It is bad for regions too small to amortise a barrier.* beholdd
therefore treats region granularity as a first-class scheduling concern, not a detail.

**Most of a quantised matmul is not the matmul.** Profiling `k3_matmul_mxfp4` found that
**83% of its time is a scalar loop expanding 4-bit nibbles into a float scratch array**
before the vector unit does anything. AVX-512's `vpermps` performs a 16-entry float table
lookup across a whole register in one instruction, and E2M1 has exactly 16 values — so
the decode can happen in-register with no table walk and no scratch. Measured: 43.1 →
**179.2 GFLOP/s, 4.2×**, at a numerical difference of 4.7e-07 relative against weights
that carry two mantissa bits. *Decode belongs in the register file.*

**Sixteen times the memory buys 1.6× the speed.** From the K3 work: 8.2 GB → 32 s/token,
128 GB → ~20 s/token, 224 GB → no faster than 128. Memory is not the lever people assume.
Which means trading fidelity for fit is giving up the expensive thing to save the cheap
one.

**LRU returns exactly zero on a cyclic scan.** An engine walks layers 0→N in the same
order every token, so by the time layer 0 comes round again it is the least recently used
thing and has always just been evicted. Pinning the first N gives a deterministic N/93 —
96.8% at N=90. But this holds *only* for cyclic scans: model residency is demand-driven
and LRU is defensible there. Getting these the wrong way round is its own bug.

## What beholdd promises

### It never silently changes the answer

Every inference server hits the case where the model does not fit, and there are exactly
three things to give up: fidelity, latency, or the run. The choice must be **named, and
the same one every time** — a user who cannot tell whether today's worse answer is the
model or the fit policy cannot debug their own product.

```rust
pub enum FitPolicy {
    /// Never change what the model computes. If it does not fit resident, stream it.
    /// Slower, byte-identical.
    Exact,
    /// Reduce context or offload to fit. Permitted — but the plan says so, and the
    /// response carries it. A degraded run is identifiable from its own output.
    Degrade,
    /// Refuse to start, naming the shortfall and the ways out.
    Refuse,
}
```

Inherited from [ADR-001](docs/adr/0001-fit-contract.md). `Exact` is the default, because
streaming is what this engine is for.

### Residency is observed, not remembered

`loaded` is answered by probing the thing, never by consulting our record that we started
it. v1 shipped a bug where a dead worker reported healthy because liveness was
bookkeeping; the primitive it used would have returned `true` for a zombie anyway. With
many models resident at once — which is the point — the chance one has died is N× worse,
and it is silent until something routes to it.

### Forecast, refuse, measure, quote the measurement

A fit plan is a forecast. It omits the index, reports requested budgets rather than actual
reservations, and cannot see fragmentation. So beholdd also measures actual resident bytes
after load and reports **that**, labelled, next to the forecast. The forecast becomes
calibratable against reality instead of being believed.

### Speed never costs intelligence

Lossless wins are taken first and taken hard: better layouts, better kernels, better
scheduling, fewer copies. Requantising below the precision a checkpoint shipped at is the
lossy line, and it stays last and stays explicit. The point of running a large model is
that it is smart.

---

## Architecture

Modularity here means **every layer is replaceable without touching the ones above it**,
and each is independently testable with no model, no GPU, and no network.

```
  beholdd-cli ────────┐
  beholdd-server ─────┤  surfaces
  beholdd-embed ──────┘        (HTTP/OpenAI, in-process library for games and Liz)
         │
  beholdd-runtime               .beholdd home, config, registry, scheduling, fit policy
         │
  beholdd-model                 architectures — declarative specs + composed modules
         │
  beholdd-memory                residency, streaming, caches, pinning
         │
  beholdd-backend               device abstraction — cpu, vulkan, hag
         │
  beholdd-kernel                the arithmetic, per ISA
         │
  beholdd-core + beholdd-format tensors, dtypes, quant formats; safetensors, GGUF
```

| crate | owns | explicitly does not own |
|---|---|---|
| `beholdd-core` | tensor/shape/dtype vocabulary, quant formats (MXFP4, FP8-E4M3, E8M0, bf16) | any I/O, any arithmetic |
| `beholdd-format` | checkpoint readers — safetensors, GGUF — and tensor discovery | what the tensors mean |
| `beholdd-kernel` | matmul, matvec, norms, rope, softmax, per ISA (AVX-512, NEON, scalar) | scheduling, threading policy |
| `beholdd-backend` | the `Device` trait and its implementations — `cpu`, `vulkan`, `hag` | which model is running |
| `beholdd-model` | the concrete Qwen3-MoE architecture today; common composed/declarative architecture interfaces are planned | where weights come from |
| `beholdd-memory` | residency, bounded weight-range caches, phase-aware prefetch and the fit contract | model semantics |
| `beholdd-runtime` | `.beholdd` layout, config, registry, request scheduling | HTTP |
| `beholdd-server` | OpenAI-compatible HTTP, SSE, tool-call translation | inference |
| `beholdd-embed` | in-process API for games and Liz — no server, no ports | anything requiring a daemon |
| `beholdd-cli` | the `beholdd` binary | logic worth testing |

Three consequences worth stating, because they are the reason for the split:

**A new architecture is a module in `beholdd-model`, not a fork.** Adding DeepSeek-V4 to
the previous engine meant a compressor state machine, a DSA indexer, hyper-connections and
hash routing — all genuinely new. Adding Qwen3-MoE next to it should be assembly: GQA,
RMSNorm, RoPE, SwiGLU, a top-k router, all of which already exist. If it is not assembly,
the seam is in the wrong place. See [Architectures are the extension point](#architectures-are-the-extension-point).

**A new backend does not touch model code.** Every backend implements the same `Device`
trait, and a model is written once. The order they arrive in:

| backend | role | when |
|---|---|---|
| **cpu** | the correctness reference, and a real target on unified-memory parts | first, and permanent |
| **vulkan** | the first accelerated backend | first backend built |
| **hag** | our own AMDGPU DRM + compute path — GEM allocate, mmap, dmabuf, raw ioctls | fundamental; developed alongside, lands after Vulkan |

`hag` is not a fallback or an experiment. It is a fundamental part of this project and the
reason the `Device` trait exists at all: going under the graphics API is where the control
we actually want lives — explicit residency, our own allocator, no driver-side heuristics
deciding what is on the device. Vulkan comes first because it is the shorter path to a
working accelerated backend, and because having two real implementations of `Device` is
what proves the seam is in the right place. A trait with one implementation is a guess.

The CPU path is never deleted. It is the oracle every other backend is checked against —
the discipline that made the DeepSeek-V4 engine trustworthy was an f64 reference to diff
against, and a GPU backend with no reference is a GPU backend nobody can debug.

**`beholdd-embed` is not an afterthought.** Liz and the game projects need inference
in-process, with no daemon and no port. If the server is the only way in, those uses get
served by a copy of the engine that drifts — which is the rot described at the top of this
file, arriving by a different road.

### Architectures are the extension point

Most inference servers treat architectures as a closed set: a big `match` on
`general.architecture`, one branch per model family the maintainers have heard of. That is
fine if your job is to run other people's models. It is the wrong shape for us, because
**the architectures we care most about do not exist yet.**

Liz is not a transformer. The next general experiment will not be either. If defining a
novel architecture means forking the engine, then research runs on a fork, the fork
diverges from the optimised path, and we are back to the rot at the top of this file — an
engine nobody routes to.

So the primary case is an architecture **we** wrote, and running a Qwen or a DeepSeek is
the same mechanism used for a model that happens to be public. Three levels, in order of
how much work a new architecture should cost:

**1. Declarative — a spec file, no code.** A conventional stack (embed → N blocks of
{norm, attention, norm, FFN} → norm → head) is a configuration of pieces beholdd already
has. It should be describable in `.beholdd/archs/*.yaml` and run at full speed with
nothing compiled. Most public models land here, and so do ablations: changing a norm
placement or a router for an experiment should be an edit, not a build.

**2. Composed — a module built from published operators.** When the shape is novel but the
pieces are not, the architecture is Rust that assembles `beholdd-kernel` operators. This is
where DeepSeek-V4's compressor and DSA indexer would live, and where a reservoir with a
trained low-rank correction lives. Full speed, ordinary code, no engine changes.

**3. Novel operator — a new kernel.** Only when the arithmetic itself is new. A new
operator is added to `beholdd-kernel` behind the same trait every other operator uses, gets
the same per-ISA treatment, and immediately becomes available to levels 1 and 2.

The test of whether this is real: **an architecture defined at level 1 or 2 must be
indistinguishable, in performance and in tooling, from one that ships in-tree.** Same
profiler, same fit policy, same residency reporting, same kernels. If in-house
architectures are second-class, researchers will route around beholdd, and they will be
right to.

Out-of-tree dynamic loading is deliberately *not* in the initial design. It is a plausible
level 4 and a large surface — versioning, ABI, unsafe boundaries — and levels 1–3 cover
everything we currently need.

### The runtime folder

One place, `~/.beholdd`, organised and documented:

```
.beholdd/
  config.yaml        models, policies, server settings
  models/            checkpoints
  archs/             architecture specs, including ones that ship with no code
  cache/             derived artefacts — packed trunks, tokenizer indices, fit calibration
  logs/
  run/               sockets, pidfiles
```

`BEHOLDD_HOME` overrides the root. Nothing is written outside it.

### Platform

Linux is the primary target and the one that must always work. macOS and Windows are
supported for the embedded and CLI paths. Nothing platform-specific may live above
`beholdd-backend`.

## Native serving

The native serving slice is available with a strict YAML configuration:

```sh
beholdd serve --config ./config.example.yaml
```

It binds `127.0.0.1:6768` by default; `--host` and `--port` override either value. The
completed M3 client gate used 6768 so the legacy v1 service on 6767 remained untouched.
Models are registered without opening their checkpoints and load lazily on the first
completion. The native runtime serializes generation process-wide and keeps only the
selected model bound;
switching model IDs evicts the previously bound model before loading the next one.
Today the native runtime accepts only GGUF checkpoints whose `general.architecture` is
`qwen3moe`, and it refuses unsafe checkpoint storage unless the configuration explicitly
opts in.

See [Native serving](docs/serving.md) for the complete configuration schema, resident and
streaming modes, OpenAI-compatible curl examples, Qwen-native tool calls, SSE, and the
in-process `beholdd-embed` entry point. The checked-in
[`config.example.yaml`](config.example.yaml) selects the 32,483,934,528-byte
Qwen3-Coder-30B Q8_0 checkpoint used for the real-model and product-client M3 gates.
Those gates cover a loopback-local server and the documented narrow tool-schema subset;
this remains the only currently validated native-serving checkpoint. The measured CPU
path is not viable for a worst-case default 24-round client workflow: even the bounded
two-completion smoke barely fit its 30-minute guard.

---

## Non-goals

- **Being llama.cpp.** Breadth of model support is not the goal; depth on the models we
  actually run is.
- **Training.** beholdd is inference. Liz's training lives elsewhere.
- **Beating a datacentre.** The target is one workstation with unified memory, running
  models several times larger than its RAM, at a speed that makes them usable.

## Open questions

These are undecided, and should be decided by measurement rather than by argument.

1. **How much of `exec-hag` is carried versus rewritten?** HAG is fundamental and is being
   developed alongside this, so the question is not whether but how: its 3,588 lines of
   AMDGPU DRM work are ours and real, and its tests do not currently compile. Reconnect
   and verify is cheaper than rewriting — *if* it verifies.
2. **How much does a hand-rolled weight-range cache beat the page cache?** The kernel's
   LRU over `mmap` is the incumbent and it is not stupid. Routed experts are the first
   demand-driven workload, not a special cache type. Ours must be measured on a model
   several times larger than RAM before it earns its complexity.
3. **Where does the threading abstraction live?** The region-granularity result says the
   scheduler must know about region size. That may belong in `beholdd-kernel` rather than
   above it.
4. **GGUF or our own on-disk format?** A purpose-built layout could make expert fetches
   one seek instead of two and put the scales where they are wanted. That is a real win
   and also a conversion step and a compatibility burden.
5. **How far does the declarative architecture spec reach before it becomes a programming
   language?** Level 1 is worth having only if it stays a description. The moment it needs
   control flow it should have been level 2, and pretending otherwise produces a bad
   language nobody chose to design.

## Repository

```
crates/          the workspace
docs/adr/        architecture decision records — what was decided, and what it cost
docs/            design notes
config.example.yaml  strict native-runtime example configuration
```

Engineering notes and measurements live in the `exec-bog` notebook until this project has
its own.
