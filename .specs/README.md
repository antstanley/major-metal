# Specifications Index (`.specs/`)

Canonical design specifications, repo-wide policies, and change specs for `major-metal`.

## Global Specs (Repo-Wide)

| File | Description |
|---|---|
| [`architecture-principles.md`](architecture-principles.md) | Hexagonal crate layout, `#![forbid(unsafe_code)]` quarantine, Metal 3/4 hardware tiers, clean-room Apache-2.0 / MIT boundary |
| [`development-guidelines.md`](development-guidelines.md) | Tiger Style discipline, safe Rust + MSL conventions, explicit bounds, `jj` workflow, testing pyramid, Definition of Done |
| [`canonical-types.schema.json`](canonical-types.schema.json) | Shared Draft 2020-12 contracts for typed UUIDv7 `Id`, UTC `Timestamp`, `NonEmptyString`, `Bytes`, `Tokens`, `Milliseconds`, `Blake3Hex` and `ErrorEnvelope` |

Schema consumers enable `date-time` format validation and preserve unsigned integers through `2^64 − 1`. The schema IDs identify local resources. Resolve references against the two checked-in sidecars.

## Per-Package Specs

| Package | Index | Overview |
|---|---|---|
| `engine` (`crates/*`) | [`engine/README.md`](engine/README.md) | [`engine/specs/00-overview.md`](engine/specs/00-overview.md) · pages `01`–`06` · [Engine schema](engine/specs/canonical-types.schema.json) |

## Change Specs

No change specs are pending. New design deltas go under `changes/`. The table lists merged history in merge order. These four were merged into engine pages 01–06 ahead of implementation; they do not establish that code exists.

| Change Spec | Status | Target | Summary |
|---|---|---|---|
| [`changes/merged/2026-12-14-domain_model_gguf_and_tokenizer.md`](changes/merged/2026-12-14-domain_model_gguf_and_tokenizer.md) | `Merged` | `crates/*` | Engine domain model, safe GGUF v3 / trellis loader, GPT-4o BPE tokenizer, Inkling chat codec, and Apple Silicon `MemoryBudget` |
| [`changes/merged/2026-12-14-metal_trellis_and_inkling_runtime.md`](changes/merged/2026-12-14-metal_trellis_and_inkling_runtime.md) | `Merged` | `crates/*` | Isolated `major-metal-metal` adapter, Metal 3 & Metal 4 bitshift-trellis and `Q4_K` MSL kernels, `inkling2_loop` scheduler, batching, sampler, parity harness |
| [`changes/merged/2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md`](changes/merged/2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md) | `Merged` | `crates/*` | `WHT-KV4`, `KvPageWht2` Lossless #3 sparse + 4L + `e-means` IVF, `IKV1` cartridges, `SharedPrefix`, `Router v2` (`IRX1`), Apple Silicon Paged-KV slab |
| [`changes/merged/2026-12-14-cli_and_openai_http_server.md`](changes/merged/2026-12-14-cli_and_openai_http_server.md) | `Merged` | `crates/*` | `major-metal-cli` composition root, OpenAI HTTP/SSE server, bounded limits, and macOS memory-pressure guard |
