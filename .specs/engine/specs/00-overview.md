# major-metal — Engine Design Overview

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Read first:** This spec set layers on top of [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Global layering, `#![forbid(unsafe_code)]` boundaries, Tiger Style rules, and clean-room licensing are defined there and not restated here.

This page is the entry point for the Apple Silicon inference engine specification. Pages 01–06 define the contracts for the Rust workspace and embedded Metal shaders. The scope table records the implementation status of each area.

---

## Problem

The target is local text inference and retrieval on Apple Silicon with a shared memory pool. Weight storage competes with the KV cache, scratch space, corpus pages and macOS. The specifications cover Syzygy Research Majorana-1 (`1.716 bpw`), Majorana-1S (`1.500 bpw`), Thinking Machines Inkling 2 Mini (`inkling2_loop`, `Q4_K_M`) and Fermion Research Neutrino-2 (`fermion_v51_mac_v1`, `1.486 bpw`, text only).

The design problem is to support different weight formats across `M1` through `M5+` hosts while isolating device-specific operations and keeping memory limits explicit. Reference systems include `Eriskii/erisinky`, `antstanley/inky-lambda` and `SyzygyResearch/llama.cpp-mach`. Their performance and compatibility require separate verification on each target.

---

## Goals

1. Establish shared architectural and development policy for the engine.
2. Hold the engine design in numbered canonical pages, state the implementation status of each area, and identify the dependencies between pages.
3. Record the `8 GB` entry-level target separately from measured model and context fit.

## Non-goals

- **NVIDIA CUDA, ROCm, or Vulkan support.** `major-metal` targets Apple Silicon (`aarch64-apple-darwin`) and Apple Metal exclusively; CUDA lives in `inky-lambda`.
- **Vision tower or multimodal projector execution.** `Majorana-1` and `Majorana-1S` GGUFs contain text parameters only; vision encoders are out of scope.
- **Model training, fine-tuning, or GGUF re-quantization.** The scope covers inference, cartridge packing and retrieval.
- **Copying GPL source code.** No code or shader source is ported verbatim from `erisinky` or `inky-lambda`; all implementations are clean-room.

---

## System shape

The current specification is organized around the following dependencies. Arrows indicate which specifications supply contracts to later work. The [dependency graph](../../architecture-principles.md#dependency-graph) governs crate imports.

```text
Architecture policy + development rules + shared schema
  └─ Engine overview + engine schema
       └─ Domain model, GGUF, tokenizer and memory planning
            └─ Compute adapter, scheduler and sampler
                 └─ KV, cartridges and retrieval
                      └─ CLI and HTTP
```

---

## Detail pages

| Page | Status | Topic |
|---|---|---|
| [`../../architecture-principles.md`](../../architecture-principles.md) | Canonical (Draft) | Hexagonal layering, `#![forbid(unsafe_code)]`, Metal 3/4 tiers, licensing |
| [`../../development-guidelines.md`](../../development-guidelines.md) | Canonical (Draft) | Tiger Style, safe Rust + MSL conventions, `jj` workflow, Definition of Done |
| [`canonical-types.schema.json`](canonical-types.schema.json) | Canonical (Draft) | Engine entity shapes for pages 01–06 |
| [`01-domain-model.md`](01-domain-model.md) | Canonical (Draft) | Domain entities and session lifecycle |
| [`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md) | Canonical (Draft) | Loader, memory budget and tokenizer |
| [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md) | Canonical (Draft) | Metal dispatch, scheduler, sampling and parity |
| [`04-kv-sparse-and-ikv.md`](04-kv-sparse-and-ikv.md) | Canonical (Draft) | KV formats, sparse attention and cartridge mounts |
| [`05-macro-rag-and-router.md`](05-macro-rag-and-router.md) | Canonical (Draft) | Routing and paged retrieval |
| [`06-cli-and-http-server.md`](06-cli-and-http-server.md) | Canonical (Draft) | CLI, HTTP/SSE and pressure handling |

---

## Scope summary

| Area | Current branch state | Specification |
|---|---|---|
| Repo-wide architecture & coding policy | Adopted | [Architecture](../../architecture-principles.md) and [development](../../development-guidelines.md) |
| Domain model, GGUF/trellis loader, tokenizer, memory budget | Implemented, Majorana-1S fixture checked | [`01-domain-model.md`](01-domain-model.md), [`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md) |
| Metal 3 / Metal 4 runtime, trellis & Q4_K kernels, sampler, parity harness | Implemented, M2 tested. Larger models and M5 execution pending | [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md) |
| Neutrino-2 (`fv51`) loader, kernels, tokenizer and chat profile | Implemented, M2 tested with the published file | [`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md), [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md) |
| `WHT-KV4`, Lossless #3 sparse, 4L/IVF, `IKV1` cartridges, `Router v2` Macro-RAG | Implemented, local cartridge round trips tested. Independent writer validation pending | [`04-kv-sparse-and-ikv.md`](04-kv-sparse-and-ikv.md), [`05-macro-rag-and-router.md`](05-macro-rag-and-router.md) |
| CLI subcommands, OpenAI HTTP/SSE server, macOS memory-pressure guard | Implemented, M2 loopback and pressure tests | [`06-cli-and-http-server.md`](06-cli-and-http-server.md) |

---

## Assumptions and open questions

**Assumptions**

- The `4.67 GiB` and `5.32 GiB` trellis models, the `4.51 GiB` `fv51` model and the `16.28 GiB` block-quantized model are planning inputs. Host fit includes additional allocations and requires device validation.
- `SyzygyResearch/Majorana-1-GGUF` (`main` and `1.5bpw` branches) and `thinkingmachines/Inkling-2-Mini` GGUF distributions remain stable in tensor naming and `trellis.*` metadata keys.

- Neutrino-2 weights are under the Fermion Community License 1.1, which is separate from the licence of this repository.

**Decisions**

- *Design-first canonical pages.* Each page carries an implementation line. [Validation notes](../../../docs/validation.md) record the test inputs, measured results and remaining hardware checks.
- *Model scope.* **One specification for trellis and block quantization.** Their common loop topology motivates shared contracts. Cartridge interoperability needs independent verification.

**Open questions**

- *Hardware validation.* Which model, cache and context combinations fit the entry-level target in measured runs?
- *Neutrino-2 variants.* Should a later change cover the speculative draft head (`Neutrino-2-Draft`)? The NVIDIA file (`neutrino-2-server.weights`) is out of scope.
- *DSpark speculative decoding.* `Majorana-1` supports Inkling 2 Mini's official DSpark drafter (`mtp.safetensors`) in `llama.cpp-mach`; should DSpark speculative decoding become a change spec after the base runtime lands?
