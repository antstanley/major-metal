# Architecture Principles

**Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** Repo-wide

This document defines the adopted structural policy for `major-metal`: how crates are organized, where `unsafe` code is permitted, how domain logic stays isolated from Apple Metal and filesystem adapters, and how clean-room licensing boundaries are enforced. Coding conventions and Tiger Style rules live in [`development-guidelines.md`](development-guidelines.md).

---

## Hexagonal Architecture and Unsafe Isolation

`major-metal` follows a strict hexagonal (ports-and-adapters) architecture paired with a single-crate `unsafe` quarantine. Every core crate declares `#![forbid(unsafe_code)]` at its crate root so memory safety, tensor-offset arithmetic, GGUF/IKV/IRX binary parsing, KV-cache planning, routing, and HTTP framing are verified entirely in safe Rust.

All Objective-C / Metal FFI (`objc2-metal`), page-aligned `mmap` / `madvise` / `mlock`, and macOS memory-pressure `sysctl` / Grand Central Dispatch bindings live inside one leaf adapter crate (`major-metal-metal`). That adapter implements narrow traits (ports) defined by `major-metal-core` and validates every buffer offset, alignment, and byte bound before crossing into `unsafe`.

### What goes where

| Concern | Layer | `unsafe` policy |
|---|---|---|
| Domain entities, typed IDs, explicit limits, unit newtypes, `MemoryBudget` | Core (`major-metal-core`) | `#![forbid(unsafe_code)]` |
| GGUF v3, `IKV1`, and `IRX1` binary decoders and encoders (slice-based, bounds-checked) | Core (`major-metal-format`) | `#![forbid(unsafe_code)]` |
| GPT-4o byte-level BPE tokenizer, Unicode tables, Inkling chat and tool codec | Core (`major-metal-text`) | `#![forbid(unsafe_code)]` |
| Inference scheduler, looped `inkling2_loop` graph builder, KV/sparse/slab planner, sampler, Router v2 | Core (`major-metal-runtime`) | `#![forbid(unsafe_code)]` |
| Apple Metal compute device, runtime MSL compiler, zero-copy `mmap` buffer wrapper, `sysctl` memory probes | GPU & OS Adapter (`major-metal-metal`) | Isolated `unsafe` with `// SAFETY:` proofs |
| In-memory deterministic CPU mock GPU adapter for unit and property tests | Test Adapter (`major-metal-runtime` dev-deps) | `#![forbid(unsafe_code)]` |
| CLI argument parsing, OpenAI-compatible HTTP/SSE server, signal and memory-pressure wiring | Composition Root (`major-metal-cli`) | `#![forbid(unsafe_code)]` |

---

## Workspace Layout

The adopted Rust workspace layout separates pure domain crates from the Metal/OS adapter and the binary entry point. No Rust source crates exist in the branch yet; the layout below is the adopted target structure that forthcoming change specs populate.

```text
major-metal/
├── .specs/
│   ├── README.md
│   ├── architecture-principles.md
│   ├── development-guidelines.md
│   ├── canonical-types.schema.json
│   ├── engine/
│   │   ├── README.md
│   │   └── specs/
│   │       ├── 00-overview.md
│   │       └── canonical-types.schema.json
│   └── changes/
│       └── YYYY-MM-DD-*.md
├── Cargo.toml                  (workspace manifest — not yet checked in)
├── rust-toolchain.toml         (pinned stable Rust — not yet checked in)
├── crates/
│   ├── major-metal-core/       (entities, ports, units, limits, errors)
│   ├── major-metal-format/     (GGUF v3, trellis metadata, IKV1, IRX1, BLAKE3)
│   ├── major-metal-text/       (BPE tokenizer, Unicode tables, Inkling chat/tool codec)
│   ├── major-metal-runtime/    (inkling2_loop engine, KV/sparse/slab planner, Router v2, sampler)
│   ├── major-metal-metal/      (objc2-metal FFI, mmap zero-copy buffers, MSL shaders)
│   └── major-metal-cli/        (binary composition root: CLI + OpenAI HTTP/SSE server)
└── shaders/                    (MSL source tree embedded into major-metal-metal at compile time)
```

### Crate roles

- **`major-metal-core`** — Defines domain types, unit newtypes (`Bytes`, `Tokens`, `Pages`, `LayerSlot`), named limit constants, typed error enums, and the `ComputeBackend`, `MappedFile`, `CartridgeStore`, and `SystemMemoryProbe` traits. Depends on `std` only.
- **`major-metal-format`** — Parses and validates GGUF v3 headers, bitshift-trellis tensor descriptors, `IKV1` KV cartridges, and `IRX1` BLAKE3-verified router indexes from immutable byte slices without raw pointer casts.
- **`major-metal-text`** — Implements the byte-level BPE tokenizer, GPT-4o regex/Unicode pre-tokenizer, and Inkling chat/reasoning/tool-call wire codec.
- **`major-metal-runtime`** — Drives the 24-physical / 48-executed `inkling2_loop` forward schedule, continuous batching lanes, `WHT-KV4` / `KvPageWht2` / `e-means` IVF / paged LRU slab planning, Router v2 retrieval, and token sampling through `ComputeBackend`.
- **`major-metal-metal`** — Sole crate permitted to use `unsafe`. Wraps `objc2-metal` (`MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, `MTLComputePipelineState`, `MTLBuffer`), compiles embedded MSL shaders at runtime via `newLibraryWithSource` (requiring zero Xcode `MetalToolchain` CLI), detects Metal 3 vs. Metal 4 capabilities, and exposes safe RAII handles over page-aligned `mmap` no-copy buffers.
- **`major-metal-cli`** — Composition root. Parses CLI flags, builds the `MemoryBudget`, wires `major-metal-metal` into `major-metal-runtime`, and hosts the OpenAI-compatible HTTP/SSE server. Contains zero inference or routing math.

---

## Dependency Graph

```text
                    +-------------------+
                    |  major-metal-cli  |  (composition root; forbids unsafe)
                    +----+----+----+----+
                         |    |    |
           +-------------+    |    +------------------+
           v                  v                       v
+--------------------+  +--------------------+  +--------------------+
| major-metal-runtime|  | major-metal-metal  |  |  major-metal-text  |
|  (forbids unsafe)  |  | (isolated unsafe)  |  |  (forbids unsafe)  |
+---------+----------+  +---------+----------+  +---------+----------+
          |                       |                       |
          v                       |                       |
+--------------------+            |                       |
| major-metal-format |            |                       |
|  (forbids unsafe)  |            |                       |
+---------+----------+            |                       |
          |                       |                       |
          +-----------+-----------+-----------+-----------+
                      v
             +------------------+
             | major-metal-core |  (std-only; forbids unsafe)
             +------------------+
```

Rules:

- Dependencies point strictly downward; cycles are forbidden.
- `major-metal-runtime` never depends on `major-metal-metal`. It drives GPU work exclusively through traits declared in `major-metal-core`, enabling deterministic in-memory unit tests without Apple GPU hardware.
- `major-metal-metal` never imports `major-metal-runtime` or `major-metal-cli`.
- Third-party crates are minimized and audited. Core crates prefer pure `std` Rust; vendor error types (`objc2` `NSError`, `std::io::Error`) are translated into crate-local typed error enums at adapter boundaries.

---

## Apple Silicon Hardware Tiering Policy

Apple Silicon devices span two distinct Metal compute tiers and a `24x` unified-memory range (`8 GB` to `192 GB`):

| Capability Tier | Apple Silicon Chips | Prefill GEMM Path | Runtime Shader Compilation |
|---|---|---|---|
| **Metal 3 Baseline** | `M1`, `M2`, `M3`, `M4` families | `simdgroup_matrix` FP16 tiled GEMM + in-threadgroup trellis/Q4_K decode | `MTLLanguageVersion::Version3_1` / `3_2` via `MTLDevice::newLibraryWithSource` |
| **Metal 4 Accelerated** | `M5` family and newer | `MetalPerformancePrimitives` `matmul2d` neural accelerators + register epilogues | `MTLLanguageVersion::Version4_0` selected dynamically when device supports Metal 4 |

Rules:

- **Universal Metal 3 floor.** Every model format (`Majorana-1`, `Majorana-1S`, `Inkling-2-Mini Q4_K_M`) and every KV mode (`fp16`, `kv8`, `wht_kv4`, `sparse`, `host-paged`) runs on the Metal 3 baseline so an `8 GB` Apple M2 runs the full engine without hardware exclusion.
- **Dynamic tier selection.** Metal 4 acceleration is selected at device initialization by probing `MTLDevice` family/language support, with an explicit override (`MAJOR_METAL_TIER=metal3`) for parity testing.
- **Unified memory budgeting.** On macOS, GPU wired allocations compete with the OS inside a single unified pool governed by `recommendedMaxWorkingSetSize` and `iogpu.wired_limit_mb`. Every weight map, KV pool, and prefill arena allocation passes through a deterministic `MemoryBudget` check before requesting `MTLBuffer` pages.

---

## Clean-Room Licensing Boundary

`major-metal` is dual-licensed under **Apache-2.0 OR MIT**.

- All Rust code and MSL shaders are authored clean-room from published architecture specifications, mathematical definitions (GGUF v3, bitshift-trellis + Paley/Walsh-Hadamard transforms, `inkling2_loop`, `WHT-KV4`, Split-SoA `KvPageWht2`, `e-means` IVF `arXiv:2611.09501`, `IKV1`, `IRX1`, MFlashKV-style paged slabs), and black-box numerical parity tests.
- Zero source files, shader kernels, or code fragments are copied from GPL-licensed repositories (`Eriskii/erisinky`, `antstanley/inky-lambda`).
- Binary format compatibility (`GGUF v3`, `IKV1`, `IRX1`) is achieved purely by implementing the documented byte layouts and verifying parity against reference outputs.

---

## Cross-Cutting Conventions

### Errors
Every fallible operation returns `Result<T, E>` where `E` is a crate-local typed error enum. Adapter crates convert OS and Metal errors into domain error variants at the boundary. CLI and HTTP boundaries map domain errors to `ErrorEnvelope` (`canonical-types.schema.json`).

### Units and Integer Widths
All binary formats, wire schemas, and tensor offsets use explicit fixed-width unsigned integers (`u32`, `u64`), never `usize`, to prevent 32-bit overflow past `1.97M` tokens (a failure mode observed in `inky-lambda` at `u32::MAX` KV byte offsets). Domain quantities wrap units in newtypes (`Bytes(u64)`, `Tokens(u64)`, `Pages(u32)`).

### Determinism and Observability
Inference math is deterministic under greedy decoding (`temperature == 0.0`) within documented floating-point reduction tolerances. Reaching any memory, context, concurrency, or queue limit emits a structured diagnostic event and returns an explicit typed error or backpressure signal.

---

## Per-Package Specs

Per-package specifications layer under `.specs/<package>/specs/` (indexed in [`.specs/README.md`](README.md)) and inherit every rule on this page without restating it. Pending design deltas live under `.specs/changes/` until implemented and merged.

---

## Assumptions and open questions

**Assumptions**

- Target hosts run macOS on Apple Silicon (`aarch64-apple-darwin`) with the system `Metal.framework` and `Foundation.framework` available at runtime.
- Model files (`Majorana-1.gguf`, `Majorana-1-1.5bpw.gguf`, `Inkling-2-Mini-Q4_K_M.gguf`) and optional `.ikv` cartridges reside on local APFS/NVMe storage.
- `objc2` and `objc2-metal` provide sound Objective-C reference-counting bindings on stable Rust (`1.100+`).

**Decisions**

- *Unsafe quarantine.* **Single adapter crate (`major-metal-metal`) with `#![forbid(unsafe_code)]` everywhere else.** Concentrating Metal FFI and `mmap` in one small leaf crate keeps security audits and `// SAFETY:` proofs localized while allowing 90%+ of the engine to run under pure safe Rust and deterministic mock tests.
- *Runtime MSL compilation.* **`MTLDevice::newLibraryWithSource` over offline `.metallib` builds.** Requiring `xcrun metal` blocks macOS machines that lack the separate Xcode `MetalToolchain` component (verified on local Apple M2); runtime source compilation uses the built-in OS Metal framework with zero extra install steps.
- *Universal Metal 3 baseline.* **Support Metal 3 (`simdgroup_matrix`) on M1–M4 alongside optional Metal 4 (`matmul2d`) on M5+.** Restricting the engine to Metal 4 excludes M1–M4 hardware, including the target 8 GB M2 laptop; dual dispatch keeps M5 speed without sacrificing older Apple Silicon.
- *Clean-room permissive licensing.* **Apache-2.0 OR MIT with zero copied GPL code.** Matches standard Rust ecosystem licensing and `SyzygyResearch/Majorana-1` (`Apache-2.0`) while preserving interoperability with `GGUF`, `IKV1`, and `IRX1` data artifacts.
- *64-bit tensor and KV offsets.* **Mandatory `u64` byte offsets across all buffer and format APIs.** Prevents silent 32-bit wraparound on multi-million-token KV caches and multi-gigabyte `mmap` model files.

**Open questions**

- *Workspace crate granularity.* Should `major-metal-format` and `major-metal-text` start as modules inside `major-metal-core` or separate workspace crates on initial `Cargo.toml` creation?
- *HTTP server dependency.* Should `major-metal-cli` implement a minimal zero-dependency `std::net::TcpListener` HTTP/1.1 + SSE parser (matching `inky-lambda`'s tiny binary footprint) or adopt a small audited crate such as `tiny_http` or `axum`?
- *Error derivation crate.* Should crates write hand-implemented `Display` / `std::error::Error` impls (zero proc-macro compile time) or adopt `thiserror`?
