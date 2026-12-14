# major-metal — Engine Design Overview

**Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*

**Read first:** This spec set layers on top of [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Global layering, `#![forbid(unsafe_code)]` boundaries, Tiger Style rules, and clean-room licensing are defined there and not restated here.

The **major-metal engine** (`crates/*`) is a clean-room safe-Rust and Apple Metal inference runtime for **Syzygy Research Majorana-1 (`1.716 bpw`)**, **Majorana-1S (`1.500 bpw`)**, and **Thinking Machines Inkling 2 Mini (`inkling2_loop`, `Q4_K_M`)** on Apple Silicon (`M1` through `M5+`, `8 GB` to `192 GB` unified memory).

This document is the canonical entry point for the engine specification. Because this repository is greenfield with no Rust crates checked in yet, this page records the problem statement, canonical architectural boundaries, system shape, and pointers to the proposed design change specs under [`.specs/changes/`](../../README.md#change-specs).

---

## Problem

Running Thinking Machines' `Inkling 2 Mini` (`26.07B` text parameters, `3.4B` active per token, `24` physical layers looped to `48` executions, `40` SWA + `8` NoPE global layers) locally on Apple Silicon currently splits across incompatible tools:

- **`Eriskii/erisinky`** achieves high Apple Silicon speed via hand-fused Metal 4 kernels, `WHT-KV4`, and `.ikv` cartridges, but requires an `M5` GPU (excluding `M1`–`M4`), supports `Q4_K_M` (`16.28 GiB`, unusable on `8 GB`–`16 GB` Macs) rather than sub-2-bit bitshift-trellis weights, and is licensed `GPL-3.0-or-later`.
- **`antstanley/inky-lambda`** adds native `Majorana-1` (`5.32 GiB`) / `Majorana-1S` (`4.67 GiB`) bitshift-trellis kernels, Lossless #3 Split-SoA sparse attention, `e-means` IVF, `IKV1` cartridges, `Router v2` (`IRX1`), and stacked paged-KV Macro-RAG, but targets NVIDIA CUDA exclusively and concentrates `~7,500` lines into a single `engine.rs` file.
- **`SyzygyResearch/llama.cpp-mach`** runs `Majorana-1` on Apple Metal, but lacks `WHT-KV4` orthogonal KV compression, `KvPageWht2` sparse page indexing, position-free `IKV1` cartridges, `SharedPrefix`, and `Router v2` Macro-RAG.

`major-metal` specifies a single clean-room, Apache-2.0 / MIT, Tiger Style safe-Rust + Metal engine that unifies these capabilities across `M1`–`M5+` Macs starting from an `8 GB` unified-memory floor.

---

## Goals

What the canonical repository baseline establishes today:

1. **Enforceable safe-Rust and Tiger Style contract.** Locks `#![forbid(unsafe_code)]` across all core crates, single-crate `unsafe` quarantine (`major-metal-metal`), explicit named bounds, assertion discipline, and `jj` VCS rules before a single line of code is written.
2. **Buildable, review-verified design change specs.** Organizes the complete engine design into four coherent, independently reviewable change specs covering GGUF/trellis loading, Metal 3 & Metal 4 execution, `WHT-KV4` / sparse / `IKV1` / Macro-RAG, and CLI / OpenAI HTTP serving.
3. **Explicit `8 GB` Apple Silicon floor.** Anchors every proposed subsystem to concrete unified-memory budgets (`Majorana-1S` `4.67 GiB` fits inside macOS's default `~5.33 GiB` wired GPU cap on an `8 GB` M2; `Majorana-1` `5.32 GiB` runs with explicit wired-limit guidance or on `16 GB+` Macs).

## Non-goals

- **NVIDIA CUDA, ROCm, or Vulkan support.** `major-metal` targets Apple Silicon (`aarch64-apple-darwin`) and Apple Metal exclusively; CUDA lives in `inky-lambda`.
- **Vision tower or multimodal projector execution.** `Majorana-1` and `Majorana-1S` GGUFs contain text parameters only; vision encoders are out of scope.
- **Model training, fine-tuning, or GGUF re-quantization.** `major-metal` is an inference, cartridge-packing, and retrieval-serving runtime.
- **Copying GPL source code.** No code or shader source is ported verbatim from `erisinky` or `inky-lambda`; all implementations are clean-room.

---

## System shape

```text
+-----------------------------------------------------------------------------+
|                        major-metal-cli (forbids unsafe)                     |
|   CLI: run | chat | bench | pack | check | serve | serve-pool               |
|   HTTP/SSE: /v1/chat/completions  /v1/completions  /v1/models  /info /health|
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                     major-metal-runtime (forbids unsafe)                    |
|  +----------------------+  +----------------------+  +-------------------+  |
|  | inkling2_loop Engine |  | KV / Sparse / Slab   |  | Router v2 + Pool  |  |
|  | 24->48 looped MoE    |  | FP16 / KV8 / WHT-KV4 |  | IRX1 BLAKE3 index |  |
|  | Multi-lane batching  |  | KvPageWht2 8L/4L/IVF |  | IKV1 chunk cache  |  |
|  | LoopCD + Sampler     |  | Paged LRU + 3-bit V  |  | Unified RAM + SSD |  |
|  +----------+-----------+  +----------+-----------+  +---------+---------+  |
+-------------|-------------------------|------------------------|------------+
              |                         |                        |
              v                         v                        v
+---------------------------+  +--------------------+  +----------------------+
| major-metal-format        |  | major-metal-text   |  | major-metal-metal    |
| (forbids unsafe)          |  | (forbids unsafe)   |  | (isolated unsafe)    |
| GGUF v3 + trellis meta    |  | GPT-4o BPE + UTF-8 |  | objc2-metal + mmap   |
| IKV1 + IRX1 + BLAKE3      |  | Inkling chat/tools |  | Metal 3 & Metal 4    |
+-------------+-------------+  +---------+----------+  +----------+-----------+
              |                          |                        |
              +--------------------------+------------------------+
                                         v
                      +------------------------------------+
                      | major-metal-core (forbids unsafe)  |
                      | Entities, Ports, Units, Limits     |
                      +------------------------------------+
```

- **`major-metal-core`** defines pure entities, unit newtypes, named bounds, and backend/storage port traits (`ComputeBackend`, `MappedFile`, `CartridgeStore`, `SystemMemoryProbe`).
- **`major-metal-format`** validates and decodes binary files (`GGUF v3`, `IKV1`, `IRX1`) from checked byte slices.
- **`major-metal-text`** encodes and decodes BPE token streams and Inkling chat/reasoning/tool transcripts.
- **`major-metal-runtime`** schedules the 48-layer looped MoE graph, manages KV compression, sparse indexing, paged slabs, and Router v2 chunk selection over abstract ports.
- **`major-metal-metal`** encapsulates all `objc2-metal` FFI, zero-copy page-aligned `mmap` buffers, runtime MSL compilation, and Metal 3 / Metal 4 kernel dispatch.
- **`major-metal-cli`** parses flags, enforces macOS memory-pressure guards, and serves local CLI or OpenAI-compatible HTTP endpoints.

---

## Detail pages

| Page | Status | Topic |
|---|---|---|
| [`../../architecture-principles.md`](../../architecture-principles.md) | Canonical (Draft) | Hexagonal layering, `#![forbid(unsafe_code)]`, Metal 3/4 tiers, licensing |
| [`../../development-guidelines.md`](../../development-guidelines.md) | Canonical (Draft) | Tiger Style, safe Rust + MSL conventions, `jj` workflow, Definition of Done |
| [`canonical-types.schema.json`](canonical-types.schema.json) | Canonical (empty `$defs`) | Engine domain JSON Schema populated as change specs merge |
| [`../../changes/2026-12-14-domain_model_gguf_and_tokenizer.md`](../../changes/2026-12-14-domain_model_gguf_and_tokenizer.md) | Proposed change spec | Adds `01-domain-model.md` and `02-gguf-and-tokenizer.md` |
| [`../../changes/2026-12-14-metal_trellis_and_inkling_runtime.md`](../../changes/2026-12-14-metal_trellis_and_inkling_runtime.md) | Proposed change spec | Adds `03-metal-trellis-runtime.md` |
| [`../../changes/2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md`](../../changes/2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md) | Proposed change spec | Adds `04-kv-sparse-and-ikv.md` and `05-macro-rag-and-router.md` |
| [`../../changes/2026-12-14-cli_and_openai_http_server.md`](../../changes/2026-12-14-cli_and_openai_http_server.md) | Proposed change spec | Adds `06-cli-and-http-server.md` |

---

## Scope summary

| Area | Current branch state | Proposed specification |
|---|---|---|
| Repo-wide architecture & coding policy | Adopted in `.specs/architecture-principles.md` and `.specs/development-guidelines.md` | Enforced once workspace crates are created |
| Domain model, GGUF/trellis loader, tokenizer, memory budget | Not yet implemented | `2026-12-14-domain_model_gguf_and_tokenizer.md` |
| Metal 3 / Metal 4 runtime, trellis & Q4_K kernels, sampler, parity harness | Not yet implemented | `2026-12-14-metal_trellis_and_inkling_runtime.md` |
| `WHT-KV4`, Lossless #3 sparse, 4L/IVF, `IKV1` cartridges, `Router v2` Macro-RAG | Not yet implemented | `2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md` |
| CLI subcommands, OpenAI HTTP/SSE server, macOS memory-pressure guard | Not yet implemented | `2026-12-14-cli_and_openai_http_server.md` |

---

## Assumptions and open questions

**Assumptions**

- Empirical baselines from `inky-lambda` (`Majorana-1` `5.32 GiB`, `Majorana-1S` `4.67 GiB`, `4.94 GiB` bare-metal floor, `5.23 GiB` `16.74M` Macro-RAG floor, exact 32/32 parity with `llama.cpp-mach`) transfer to Apple Silicon unified memory subject to macOS wired-memory caps.
- `SyzygyResearch/Majorana-1-GGUF` (`main` and `1.5bpw` branches) and `thinkingmachines/Inkling-2-Mini` GGUF distributions remain stable in tensor naming and `trellis.*` metadata keys.

**Decisions**

- *Greenfield spec layering.* **Canonical policies in `.specs/` plus proposed engine design in `.specs/changes/`.** Keeps every canonical page strictly faithful to the empty greenfield branch while giving `spec-planner` and `spec-builder` complete, reviewable merged-form contracts for every subsystem.
- *Unified engine scope.* **Support both bitshift-trellis (`Majorana-1`/`1S`) and standard `Q4_K_M`/`Q6_K` (`Inkling-2-Mini`) in one engine.** Both share identical `inkling2_loop` layer topology, KV cache layouts, and `.ikv` cartridges, enabling cross-quant cartridge mounting and parity cross-checks.

**Open questions**

- *Implementation sequencing.* Should `spec-planner` implement the four change specs strictly in order (`domain/gguf` -> `metal runtime` -> `kv/sparse/macro-rag` -> `cli/http`), or land a minimal `run` CLI early alongside the Metal runtime for interactive validation on the 8 GB M2?
- *DSpark speculative decoding.* `Majorana-1` supports Inkling 2 Mini's official DSpark drafter (`mtp.safetensors`) in `llama.cpp-mach`; should DSpark speculative decoding become a fifth change spec after the base runtime lands?
