# Architecture Principles

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** Repo-wide

This page defines repository policy for crate ownership, dependency direction, device tiers and clean-room development. The rules below specify requirements for code changes. [Development guidelines](development-guidelines.md) cover coding and test discipline.

---

## Hexagonal Architecture and Unsafe Isolation

Core crates and the composition root must declare `#![forbid(unsafe_code)]`. Domain logic, binary parsing, memory planning, routing and HTTP framing use safe Rust with checked sizes and offsets.

Only `major-metal-metal` may contain Objective-C or Metal FFI, `mmap`, `madvise`, `mlock`, uncached filesystem calls and macOS memory or dispatch bindings. It must expose safe ports defined by `major-metal-core` and validate every range, alignment and lifetime before entering `unsafe`.

### What goes where

| Concern | Layer | `unsafe` policy |
|---|---|---|
| Domain entities, typed IDs, explicit limits, unit newtypes, `MemoryBudget` | Core (`major-metal-core`) | `#![forbid(unsafe_code)]` |
| GGUF v3, `FV51MAC1`, `IKV1`, and `IRX1` binary decoders and encoders (slice-based, bounds-checked) | Core (`major-metal-format`) | `#![forbid(unsafe_code)]` |
| GPT-4o byte-level BPE tokenizer, `tokenizer.json` loader, Unicode tables, Inkling and Neutrino-2 chat and tool codec | Core (`major-metal-text`) | `#![forbid(unsafe_code)]` |
| Inference scheduler, looped `inkling2_loop` graph builder, KV/sparse/slab planner, sampler, Router v2 | Core (`major-metal-runtime`) | `#![forbid(unsafe_code)]` |
| Apple Metal compute device, runtime MSL compiler, zero-copy `mmap` buffer wrapper, `sysctl` memory probes | GPU & OS Adapter (`major-metal-metal`) | Isolated `unsafe` with `// SAFETY:` proofs |
| In-memory deterministic CPU mock GPU adapter for unit and property tests | Test Adapter (`major-metal-runtime` dev-deps) | `#![forbid(unsafe_code)]` |
| CLI argument parsing, OpenAI-compatible HTTP/SSE server, signal and memory-pressure wiring | Composition Root (`major-metal-cli`) | `#![forbid(unsafe_code)]` |

---

## Workspace Layout

The workspace policy assigns responsibilities to the following paths. The tree shows required boundaries, independent of which crates have landed.

```text
major-metal/
├── .specs/                     (policies and package specifications)
├── Cargo.toml                  (workspace manifest)
├── crates/
│   ├── major-metal-core/       (entities, ports, units, limits, errors)
│   ├── major-metal-format/     (GGUF v3, trellis metadata, FV51MAC1, IKV1, IRX1, BLAKE3)
│   ├── major-metal-text/       (BPE tokenizer, Unicode tables, Inkling and Neutrino-2 chat/tool codec)
│   ├── major-metal-runtime/    (inkling2_loop engine, KV/sparse/slab planner, Router v2, sampler)
│   ├── major-metal-metal/      (objc2-metal FFI, mmap zero-copy buffers, MSL shaders)
│   └── major-metal-cli/        (binary composition root: CLI + OpenAI HTTP/SSE server)
└── shaders/                    (MSL source tree embedded into major-metal-metal at compile time)
```

### Crate roles

- **`major-metal-core`** — Owns domain types, unit newtypes (`Bytes`, `Tokens`, `Pages`, `LayerSlot`), named limits, errors and domain ports. These include `ComputeBackend`, `MappedFile`, `CartridgeStore`, `SystemMemoryProbe` and `MemoryPressureObserver`. Only `std` is allowed as a production dependency.
- **`major-metal-format`** — Parses and validates GGUF v3 headers, bitshift-trellis tensor descriptors, `FV51MAC1` containers, `IKV1` KV cartridges, and `IRX1` BLAKE3-verified router indexes from immutable byte slices without raw pointer casts. May use `serde_json` for the `FV51MAC1` header.
- **`major-metal-text`** — Implements the byte-level BPE tokenizer, GPT-4o regex/Unicode pre-tokenizer, the bounded `tokenizer.json` loader, and the Inkling and Neutrino-2 chat/reasoning/tool-call wire codec. May use `serde` for typed deserialization.
- **`major-metal-runtime`** — Drives the 24-physical / 48-executed `inkling2_loop` forward schedule, continuous batching lanes, `WHT-KV4` / `KvPageWht2` / `e-means` IVF / paged LRU slab planning, Router v2 retrieval, and token sampling through `ComputeBackend`.
- **`major-metal-metal`** — Sole crate permitted to use `unsafe`. Wraps `objc2-metal` (`MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, `MTLComputePipelineState`, `MTLBuffer`), compiles embedded MSL shaders at runtime via `newLibraryWithSource` (requiring zero Xcode `MetalToolchain` CLI), detects Metal 3 vs. Metal 4 capabilities, and exposes safe RAII handles over page-aligned `mmap` no-copy buffers.
- **`major-metal-cli`** — Composition root. Parses CLI flags, builds the `MemoryBudget`, wires `major-metal-metal` into `major-metal-runtime`, and hosts the OpenAI-compatible HTTP/SSE server. Contains zero inference or routing math.

---

## Dependency Graph

Each arrow grants permission for a direct dependency. All crates outside `major-metal-core` may depend on it directly.

```text
major-metal-cli ──> major-metal-runtime ──> major-metal-format
                ├─> major-metal-metal
                └─> major-metal-text

major-metal-{cli,runtime,format,metal,text} ──> major-metal-core ──> std
```

Rules:

- Dependencies point strictly downward; cycles are forbidden.
- `major-metal-runtime` never depends on `major-metal-metal`. It drives GPU work exclusively through traits declared in `major-metal-core`, enabling deterministic in-memory unit tests without Apple GPU hardware.
- `major-metal-metal` never imports `major-metal-runtime` or `major-metal-cli`.
- Third-party crates are minimized and audited. Core crates prefer pure `std` Rust; vendor error types (`objc2` `NSError`, `std::io::Error`) are translated into crate-local typed error enums at adapter boundaries.

---

## Apple Silicon Hardware Tiering Policy

The support policy covers two compute paths across the target `8 GB` to `192 GB` memory range.

| Capability Tier | Apple Silicon Chips | Prefill GEMM Path | Runtime Shader Compilation |
|---|---|---|---|
| **Metal 3 Baseline** | All supported families, including `M5+` fallback | `simdgroup_matrix` FP16 tiled GEMM + in-threadgroup trellis/Q4_K decode | `MTLLanguageVersion::Version3_1` / `3_2` via `MTLDevice::newLibraryWithSource` |
| **Metal 4 Accelerated** | `M5` family and newer | `MetalPerformancePrimitives` `matmul2d` neural accelerators + register epilogues | `MTLLanguageVersion::Version4_0` after successful capability and pipeline checks |

Rules:

- **Universal Metal 3 floor.** All supported weight families, KV formats and paging strategies require a Metal 3 path. Every run must still pass memory admission for its model, context and concurrency. A hardware tier alone cannot establish fit.
- **Dynamic tier selection.** Enable Metal 4 acceleration only when the required language, tensor operations and pipelines are available. Use the Metal 3 path on other supported devices and when `MAJOR_METAL_TIER=metal3` is set.
- **Unified memory budgeting.** Reserve host, mapped, GPU and scratch allocations against one physical pool. Account for the probed working set and wired limit before allocating GPU buffers. Reject oversized plans with typed errors.

---

## Clean-Room Licensing Boundary

`major-metal` is dual-licensed under **Apache-2.0 OR MIT**.

- Authors must derive Rust and MSL implementations from published specifications, mathematical descriptions and black-box numerical tests. This covers GGUF, trellis transforms, looped inference, KV compression, sparse retrieval, cartridges, indexes and paged slabs.
- Zero source files, shader kernels, or code fragments are copied from GPL-licensed repositories (`Eriskii/erisinky`, `antstanley/inky-lambda`).
- The FV51 layout was derived from the published file and numerical comparison with the Apache-2.0 Inkling-2-Mini weights. No Fermion Research source or compiled package was read or run. The repository contains no Neutrino-2 weights, lookup tables or template text beyond the interface strings that the codec must emit. Tests generate their own lookup tables.
- Claim binary compatibility with `GGUF v3`, `IKV1` or `IRX1` only after verifying documented layouts against independent reference artifacts.

---

## Cross-Cutting Conventions

### Errors
Every fallible operation returns `Result<T, E>` where `E` is a crate-local typed error enum. Adapter crates convert OS and Metal errors into domain error variants at the boundary. CLI and HTTP boundaries map domain errors to `ErrorEnvelope` (`canonical-types.schema.json`).

### Units and Integer Widths
File, wire and GPU integer fields use explicit widths and the signedness their formats require. Lengths, tensor byte offsets and KV byte offsets use checked `u64` arithmetic. Convert to `usize` only for validated host indexing. Domain quantities use newtypes such as `Bytes(u64)`, `Tokens(u64)` and `Pages(u32)`.

### Determinism and Observability
Greedy decoding (`temperature == 0.0`) must reproduce token choices within the documented numerical test contract. Each memory, context, concurrency or queue limit must produce an observable diagnostic and a typed error or backpressure signal.

---

## Per-Package Specs

Per-package specifications layer under `.specs/<package>/specs/` (indexed in [`.specs/README.md`](README.md)) and inherit every rule on this page without restating it. Pending design deltas live under `.specs/changes/` until implemented and merged.

---

## Assumptions and open questions

**Assumptions**

- Target hosts run macOS on Apple Silicon (`aarch64-apple-darwin`) with the system `Metal.framework` and `Foundation.framework` available at runtime.
- Model files (`Majorana-1.gguf`, `Majorana-1-1.5bpw.gguf`, `Inkling-2-Mini-Q4_K_M.gguf`, and `neutrino-2-mac.weights` with its `tokenizer.json`) and optional `.ikv` cartridges reside on local APFS/NVMe storage.
- `objc2` and `objc2-metal` provide sound Objective-C reference-counting bindings on stable Rust (`1.100+`).

**Decisions**

- *Unsafe quarantine.* **Single adapter crate (`major-metal-metal`) with `#![forbid(unsafe_code)]` everywhere else.** Concentrating Metal FFI and `mmap` in one small leaf crate keeps security audits and `// SAFETY:` proofs localized and keeps the domain logic testable through safe mock adapters.
- *Runtime MSL compilation.* **`MTLDevice::newLibraryWithSource` over offline `.metallib` builds.** Requiring `xcrun metal` blocks macOS machines that lack the separate Xcode `MetalToolchain` component (verified on local Apple M2); runtime source compilation uses the built-in OS Metal framework with zero extra install steps.
- *Universal Metal 3 baseline.* **Support Metal 3 (`simdgroup_matrix`) on M1–M4 alongside optional Metal 4 (`matmul2d`) on M5+.** Dual dispatch preserves the baseline on older devices and during capability fallback.
- *Clean-room permissive licensing.* **Apache-2.0 OR MIT with zero copied GPL code.** Matches standard Rust ecosystem licensing and `SyzygyResearch/Majorana-1` (`Apache-2.0`) while preserving interoperability with `GGUF`, `IKV1`, and `IRX1` data artifacts.
- *64-bit tensor and KV offsets.* **Mandatory `u64` byte offsets across all buffer and format APIs.** Prevents silent 32-bit wraparound on multi-million-token KV caches and multi-gigabyte `mmap` model files.

**Open questions**

- *Implementation evidence.* Which reference artifacts and device runs establish format compatibility, greedy parity and the memory combinations that fit the `8 GB` baseline? See the [M2 checks and remaining validation](../docs/validation.md).
- *HTTP server dependency.* Should `major-metal-cli` implement a minimal zero-dependency `std::net::TcpListener` HTTP/1.1 + SSE parser (matching `inky-lambda`'s tiny binary footprint) or adopt a small audited crate such as `tiny_http` or `axum`?
- *Error derivation crate.* Should crates outside the `std`-only core adopt `thiserror` or implement `Display` and `std::error::Error` by hand?
