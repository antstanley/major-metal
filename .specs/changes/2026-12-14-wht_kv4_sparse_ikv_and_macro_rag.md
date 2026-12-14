# Change: WHT-KV4 Compression, Lossless Sparse & e-means IVF, IKV1 Cartridges, and Apple Silicon Macro-RAG

**Status:** Proposed · **Date:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

Introduce orthogonal `WHT-KV4` KV cache compression, Split-SoA `KvPageWht2` Lossless #3 sparse attention with 4-leader cross-pass basin-lock sharing and GPU `e-means` subblock IVF, position-free `IKV1` context cartridges with zero-copy `SharedPrefix` (`04-kv-sparse-and-ikv.md`), and stacked Tier-1 `Router v2` (`IRX1` BLAKE3 binary index) plus Tier-2 Paged-KV GPU LRU Slab Macro-RAG adapted for Apple Silicon unified memory and APFS/NVMe storage (`05-macro-rag-and-router.md`).

---

## Motivation

`Inkling 2 Mini`'s hybrid topology — `40` sliding-window layers (`1,024`-token ring) and `8` position-free (NoPE) global layers — enables three capabilities that standard `llama.cpp-mach` lacks on macOS: `3.76x` smaller KV cache via orthogonal `WHT-KV4` (`8.500 KiB/tok`), constant-speed multi-million-token attention via Split-SoA sparse page scoring, and instant-mount position-free `.ikv` cartridges.

Empirical `inky-lambda` benchmarks proved that flat single-context attention under `Majorana-1` (`1.716 bpw`) hits a needle-retrieval dilution wall past `1M` tokens (`top_k=64` covering `< 0.25%` of pages), whereas stacking `Router v2` with a compact GPU LRU slab (`128–256` pages/head) serves `16.74M` live tokens at `90%–100%` Q&A recall in `5.23–6.24 GiB` total GPU memory — bringing multi-million-token retrieval onto `8 GB`–`192 GB` Apple Silicon Macs.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| Adds `.specs/engine/specs/04-kv-sparse-and-ikv.md` | Create `WHT-KV4`, `KvPageWht2` Lossless #3, `4L` leader sharing, `e-means` IVF, `IKV1` cartridges, and `SharedPrefix` spec |
| Adds `.specs/engine/specs/05-macro-rag-and-router.md` | Create Tier-1 `Router v2` (`IRX1` + BLAKE3) and Tier-2 Apple Silicon unified-memory / NVMe Paged-KV LRU slab spec |
| [`.specs/engine/specs/00-overview.md`](../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `04-kv-sparse-and-ikv.md` and `05-macro-rag-and-router.md` |
| [`.specs/engine/specs/canonical-types.schema.json`](../engine/specs/canonical-types.schema.json) | Add `$defs` for `KvCacheConfig`, `SparseIndexConfig`, `IkvCartridgeHeader`, `SharedPrefixMount`, `RouterIndexHeader`, `ChunkPoolConfig`, `RouteDecision`, and `SlabCacheStats` |

---

## Proposed changes

### `.specs/engine/specs/04-kv-sparse-and-ikv.md` (Add — New Page)

> # 04 — KV Compression, Sparse Attention, and IKV1 Cartridges
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in `01-domain-model.md` and Metal execution in `03-metal-trellis-runtime.md`.
>
> This page defines KV cache modes (`fp16`, `kv8`, `wht_kv4`), `KvPageWht2` Lossless #3 sparse indexing with 4-leader sharing and `e-means` subblock IVF, position-free `IKV1` binary cartridges, and zero-copy `SharedPrefix` multi-lane cascade.
>
> ---
>
> ## Responsibilities
>
> 1. Manage demand-grown KV buffers (`64`-token increments) with 64-bit byte offsets across `40` SWA ring slots (`EXT = 1024`) and `8` NoPE global slots (`NKV = 8`, `HD = 128`).
> 2. Compress and dequantize KV vectors using `FP16` (`32.0 KiB/tok`), `KV8` (`16.0 KiB/tok`), or orthogonal Walsh-Hadamard 4-bit `WHT-KV4` (`8.500 KiB/tok`, `68` bytes per `128`-dim head vector).
> 3. Maintain head-major Split-SoA `KvPageWht2` page summaries (`128`-token pages, `8x16`-token WHT 2-bit Lloyd-Max sketches plus optional `PageMeanWht4` background centroids) and execute exact split-K Top-K selection (`Lossless #3`) or `e-means` subblock IVF routing.
> 4. Pack, validate, and mount position-free `IKV1` cartridges (with `8`-token offline BOS-stripping) and share mounted prefix buffers zero-copy across concurrent lanes via online log-sum-exp `SharedPrefix` cascade.
>
> This component does **not** own: multi-chunk corpus routing or disk/RAM LRU chunk eviction (`05-macro-rag-and-router.md`).
>
> ---
>
> ## Contract and limits
>
> ### Named limits (`major-metal-core::limits`)
>
> | Constant | Value | Domain bounded |
> |---|---|---|
> | `KV_GROW_STEP_TOKENS` | `64` | Lazy KV buffer growth quantum |
> | `KV_SWA_WINDOW_TOKENS` | `1024` | Fixed sliding-window ring length (`40` SWA layers) |
> | `KV_WHT4_ROW_BYTES` | `68` | Bytes per `128`-dim vector in `WHT-KV4` (`64` nibbles + `4` FP32/FP16 scale metadata) |
> | `SPARSE_PAGE_TOKENS` | `128` | Tokens per `KvPageWht2` page |
> | `SPARSE_TOP_K_PAGES_DEFAULT` | `64` | Default far pages attended per global head (`8,192` far tokens) |
> | `SPARSE_TOP_K_PAGES_MAX` | `256` | Hard upper bound on selected far pages per head |
> | `SPARSE_PIN_HEADER_PAGES` | `2` | Leading sink/header pages always attended |
> | `EMEANS_CLUSTERS_MAX` | `1024` | Maximum IVF cluster count (`K`) per KV head stream |
> | `EMEANS_NPROBE_MAX` | `128` | Maximum IVF clusters probed per decode step |
> | `IKV_HEADER_BYTES` | `4096` | Fixed page-aligned `IKV1` header size |
> | `IKV_BOS_STRIP_DEFAULT` | `8` | Leading sink tokens stripped during offline `pack` |
> | `IKV_LABEL_BYTES_MAX` | `256` | Maximum UTF-8 cartridge label byte length |
>
> ### Configuration and entities
>
> - **`KvCacheConfig`**: selects `kv_mode` (`fp16`, `kv8`, `wht_kv4`), `max_context_tokens`, `grow_step_tokens` (`64`), and `kv_disk_spill` (optional uncached SSD spill for exact `fp16` on low-RAM Macs).
> - **`SparseIndexConfig`**: selects `enabled`, `page_tokens` (`128`), `top_k_pages` (`64`), `local_window_tokens` (`1024`), `pin_header_pages` (`2`), `leader_mode` (`full_8`, `basin_4`, `cross_pass_4`), `use_centroids`, and optional `ivf_clusters` / `ivf_nprobe`.
> - **`IkvCartridgeHeader`** (`ikv_`): validated representation of the `4096`-byte `IKV1` header (`magic = "IKV1\0\0\0\0"`, `version = 1`, `kv_mode`, `n_tokens`, `swa_len`, `bos_stripped`, `n_swa = 40`, `n_full = 8`, `row_bytes`, `content_hash_u64`, 4096-byte aligned section offsets `kv_full_off`, `kv_swa_off`, `cs_off`, `toks_off`, and `label`). Exact disk formula for `WHT-KV4`: `8,708 B * n_tokens + 46.16 MiB`.
> - **`SharedPrefixMount`** (`pfx_`): read-only GPU buffer handle over one mounted `IkvCartridgeHeader` shared zero-copy across `1..=16` concurrent decode lanes (`shared_lanes_count`, `prefix_tokens`, `prefix_vram_bytes`).
>
> ### Leader-sharing schedule (`SparseLeaderMode`)
>
> Global execution order across the 3-pass looped model is `L5(0) -> L11p1(1) -> L17p1(2) -> L11p2(4) -> L17p2(5) -> L11p3(6) -> L17p3(7) -> L23(3)`:
>
> | Mode | Scoring leaders | Reusing followers | Index size vs. `full_8` |
> |---|---|---|---|
> | `full_8` | All 8 global executions | None | `1.00x` (`0.203 KiB/tok`) |
> | `basin_4` | `L5`, `L11p1`, `L17p1`, `L11p2` | `L17p2`, `L11p3`, `L17p3`, `L23` reuse `L11p2` | `0.67x` (`0.137 KiB/tok`) |
> | `cross_pass_4` | `L5`, `L11p1`, `L11p2`, `L17p2` | `L17p1 <- L11p1`; `L11p3, L23 <- L11p2`; `L17p3 <- L17p2` | `0.67x` (non-clobbering dual aux slots) |
>
> ### Cross-quant cartridge interoperability
>
> Because `Majorana-1`, `Majorana-1S`, and `Inkling-2-Mini Q4_K_M` share the `inkling2_loop` hidden geometry and `IKV1` layout, `major-metal` mounts existing `Q4_K_M`-packed `.ikv` cartridges directly under `Majorana-1` or `Majorana-1S` without recompilation, while also supporting native `Majorana-1` packing (`pack`) for maximum sparse slab locality.
>
> ---
>
> ## Flow
>
> ```text
> [Pack]   Source text -> prepend 8 BOS-strip tokens -> chunked prefill (WHT-KV4)
>            -> drop first 8 full-KV positions -> write 4096-aligned IKV1 file
>            -> re-read and assert header offsets + content_hash_u64
>
> [Mount]  IKV1 path -> validate header in major-metal-format -> map or read buffers
>            -> build Split-SoA KvPageWht2 summaries once -> bind SharedPrefixMount
>            -> per-lane attention fuses SharedPrefix + per-lane suffix via online LSE
> ```
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-format/src/{ikv.rs}
> crates/major-metal-runtime/src/{kv_cache.rs, sparse.rs, emeans.rs, shared_prefix.rs}
> shaders/{kv_wht4.metal, sparse_wht2.metal, emeans_ivf.metal}
> ```
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - `IKV1` v1 binary compatibility with `inky-lambda` allows existing S3/local cartridge archives (`105` chunks, `140.53 GiB`) to be mounted directly on Apple Silicon Macs.
>
> **Decisions**
> - *16-token subblock sketches for `e-means` IVF.* **Cluster 16-token subblock sketches rather than 128-token page means.** Live `inky-lambda` ablations proved 128-token page clustering diluted 10-token needles (`1/3` NIAH), whereas 16-token subblock sketches restored full recall.
> - *Default `full_8` leaders on multi-chunk retrieval.* **Default to `full_8` (`--sparse-leaders 8`) for retrieval accuracy and offer `basin_4` as an explicit low-VRAM or long-context speed opt-in.** Live `Complex-30` ablations showed `basin_4` degrades past `k=2` distractor density while saving index memory on tight `8 GB` configurations.
>
> **Open questions**
> - *`IKV1` optional BLAKE3 trailer.* Should `major-metal` preserve exact `IKV1` v1 FNV-1a `content_hash_u64` compatibility while recording full BLAKE3 chunk digests inside `IRX1` (`router.idx`) rather than bumping `IKV1` to version 2?

### `.specs/engine/specs/05-macro-rag-and-router.md` (Add — New Page)

> # 05 — Stacked Macro-RAG (`Router v2` + Apple Silicon Paged-KV Slab)
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). KV cartridges and sparse attention live in `04-kv-sparse-and-ikv.md`.
>
> This page defines Tier-1 lexical/structural routing (`Router v2` backed by the BLAKE3-verified `IRX1` binary index) stacked over Tier-2 Paged-KV GPU LRU Slab execution adapted for Apple Silicon unified memory and APFS/NVMe storage.
>
> ---
>
> ## Responsibilities
>
> 1. Build, verify, and load compact binary `IRX1` router indexes (`router.idx`) using pure-Rust BLAKE3 (`major-metal-format`) with zero JSON parsing on cold boot.
> 2. Route incoming zero-filename and two-hop queries in `< 5 ms` CPU time using char-bounded full-body Markdown passages, symmetric `camelCase` (`split.max(whole)`), quote-safe procedural suffix cleanup, single-link hub credit (`FLAG_HUB_LINE`), and `u128` uncovered-term complementary multi-chunk selection.
> 3. Manage a bounded LRU cache of `.ikv` chunks across Apple Silicon unified RAM (`ram_budget_bytes`) backed by uncached APFS/NVMe `pread` (`F_NOCACHE`) so `140+ GiB` (`16.74M`-token) corpora serve cleanly even on `8 GB`–`24 GB` Macs.
> 4. Execute Tier-2 Paged-KV attention using a fixed-footprint GPU LRU working-set slab (`128`–`512` pages/head/slot, `~136–544 MiB`), precomputed per-chunk `KvPageWht2` summary cards, optional asymmetric 3-bit far-V compression (`far_v_u3`), and zero-copy unified-memory page gather inside one Metal command buffer.
>
> This component does **not** own: HTTP endpoint framing (`06-cli-and-http-server.md`) or single-stream model weight loading (`02-gguf-and-tokenizer.md`).
>
> ---
>
> ## Contract and limits
>
> ### Named limits (`major-metal-core::limits`)
>
> | Constant | Value | Domain bounded |
> |---|---|---|
> | `IRX_VERSION_REQUIRED` | `1` | Accepted `IRX1` binary router index version |
> | `ROUTER_PASSAGE_CHARS_MAX` | `4096` | Upper character bound per Markdown passage region |
> | `ROUTER_QUERY_TERMS_MAX` | `128` | Exact bit width of the `u128` uncovered-term coverage mask |
> | `ROUTER_TOP_CHUNKS_MAX` | `12` | Hard upper bound on dynamic chunks stitched per query (`default = 2`) |
> | `ROUTER_COMPLEMENTARY_IDF_GATE_PCT` | `14` | Minimum uncovered query IDF share required to add a second complementary chunk |
> | `SLAB_PAGES_MIN` / `MAX` | `64` / `1024` | Bounded GPU LRU slab capacity per head (`default = 256`; `8 GB` floor = `128`) |
> | `SLAB_ACTIVE_CHUNKS_MAX` | `16` | Maximum chunk descriptors in `PagedChunkDesc` table per query |
> | `POOL_STAGING_RING_BYTES` | `67_108_864` (`64 MiB`) | Fixed bounded I/O staging buffer when reading `.ikv` chunks from NVMe |
>
> ### Entities and storage port
>
> - **`RouterIndexHeader`** (`irx_`): validated header of binary `IRX1` (`magic = "IRX1\0\0\0\0"`, `version = 1`, `corpus_label`, `chunk_count`, `note_count`, `region_count`, `term_count`, `index_blake3` (`Blake3Hex`), and per-chunk BLAKE3 digests checked against on-disk `.ikv` headers at boot).
> - **`ChunkPoolConfig`**: configures `ikv_dir`, `router_index_path`, `anchor_chunk_label`, `top_chunks` (`1..=12`), `max_active_tokens`, `ram_budget_bytes`, `paged_slab_enabled`, `slab_pages` (`128`, `256`, `512`), `far_v_u3`, and `preload_chunks`.
> - **`RouteDecision`**: structured output of `Router v2` containing `tier` (`tier0_filename`, `tier1_primary`, `tier2_complementary`), `selected_chunks`, `effective_query`, `stripped_suffixes`, `primary_idf_coverage`, `routing_ms`, and `postings_examined`.
> - **`SlabCacheStats`**: per-query telemetry carrying `decode_slab_hits`, `decode_slab_misses`, `decode_hit_ratio`, `prefill_hit_ratio`, `fault_bytes_per_token`, `active_kv_and_index_bytes`, and `nvme_cache_misses`.
>
> ```rust
> pub trait CartridgeStore: Send + Sync {
>     fn read_header(&self, chunk_name: &str) -> Result<IkvCartridgeHeader, StoreError>;
>     fn read_slice_uncached(&self, chunk_name: &str, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError>;
>     fn chunk_blake3(&self, chunk_name: &str) -> Result<Blake3Digest, StoreError>;
> }
> ```
>
> ### Apple Silicon memory profiles (`16.74M`-token / `105`-chunk corpus)
>
> | Mac Unified RAM | Model & Mode | `ram_budget_bytes` | `slab_pages` / `leaders` / `far_v_u3` | GPU Working Set | Chunk Residency |
> |---|---|---|---|---:|---|
> | **`8 GB` M1–M3** | `Majorana-1S` (`4.67 GiB`, `wired_limit_mb=6144`) | `1.0 GiB` (NVMe LRU, `F_NOCACHE`) | `128` / `basin_4` (`no-cent`) / `true` | `~5.23 GiB` | On-demand NVMe LRU + `239 MiB` KV+idx |
> | **`16–24 GB` M1–M4** | `Majorana-1` (`5.32 GiB`) | `6–12 GiB` (NVMe LRU) | `256` / `full_8` / `false` | `~6.15 GiB` | Hot working set in RAM + NVMe LRU (`456 MiB` KV+idx) |
> | **`64–128 GB` Max** | `Majorana-1` or `Q4_K_M` | `40–100 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | `30–75%` of `140.5 GiB` corpus hot in RAM |
> | **`192 GB` Ultra** | `Majorana-1` or `Q4_K_M` | `150 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | `105/105` chunks (`100%`) hot in unified RAM |
>
> ---
>
> ## Flow
>
> ```text
> User Query ──> Router v2 (CPU, IRX1 BLAKE3, ~2-4 ms)
>                  │ selects anchor + k=1..2 dynamic chunks
>                  v
>        Chunk Cache (Unified RAM LRU backed by F_NOCACHE APFS/NVMe)
>                  │ ensures precomputed KvPageWht2 summary cards + local tail
>                  v
>        Metal Command Buffer (single unbroken decode step):
>          1. k_sparse_score_pages (8L or 4L leader over compact summaries)
>          2. k_slab_plan (exact threadgroup-memory LRU; zero live-page eviction)
>          3. k_slab_gather_wht4 (coalesced unified-memory gather for misses only;
>                                 optional 3-bit far-V decode when far_v_u3=true)
>          4. k_attn_sparse_paged (local_kv + vram_slab + optional PageMeanWht4)
> ```
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-format/src/{blake3.rs, irx.rs}
> crates/major-metal-runtime/src/{router_v2.rs, cartridge_pool.rs, paged_slab.rs}
> shaders/{slab_lru.metal}
> ```
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - On Apple Silicon unified memory, `MTLResourceOptions::StorageModeShared` buffers allocated from host RAM are readable directly by GPU gather kernels without PCIe DMA staging, eliminating the host-to-device copy penalty measured on discrete PCIe GPUs.
> - Apple APFS SSDs sustain `2.5–7.0 GB/s` sequential uncached `pread` (`F_NOCACHE`), loading a `1.34 GiB` `.ikv` chunk on cold miss in `~0.2–0.5 s`.
>
> **Decisions**
> - *Uncached `F_NOCACHE` NVMe reads for cold `.ikv` chunks.* **Prevent APFS page-cache bloat from evicting wired Metal weight buffers on `8–24 GB` Macs.** Mirrors the `POSIX_FADV_DONTNEED` lesson from `inky-lambda`'s `8 GiB` Lambda container.
> - *Pure-Rust BLAKE3 inside `major-metal-format`.* **Zero external crypto crate dependencies for `IRX1` integrity verification.** Keeps the core format crate `std`-only and deterministic.
>
> **Open questions**
> - *Unified-memory direct page-table read vs. GPU LRU slab.* On Apple Silicon unified memory, does gathering missed pages into a contiguous `256`-page GPU working slab still outperform direct scattered reads from `StorageModeShared` chunk buffers by improving SLC/L2 locality and allowing `ram_budget_bytes` eviction without unbinding GPU addresses? (Keep the slab as the baseline and benchmark direct gather on M2/M4 once implemented.)

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

> Replace the `2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md` row in `Detail pages` with direct links to [`04-kv-sparse-and-ikv.md`](04-kv-sparse-and-ikv.md) and [`05-macro-rag-and-router.md`](05-macro-rag-and-router.md).

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

> Update the `WHT-KV4, Lossless #3 sparse, 4L/IVF, IKV1 cartridges, Router v2 Macro-RAG` row in `Scope summary` from `Not yet implemented` to `Implemented in major-metal-format, major-metal-runtime, and shaders/`.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Fold the eight `$defs` from `Type changes` below into `.specs/engine/specs/canonical-types.schema.json`.

---

## Type changes

```json
{
  "$comment": "Fragment for 2026-12-14-wht_kv4_sparse_ikv_and_macro_rag. Folds into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "KvCacheConfig": {
      "type": "object",
      "required": ["kv_mode", "max_context_tokens", "grow_step_tokens", "kv_disk_spill"],
      "additionalProperties": false,
      "properties": {
        "kv_mode": { "type": "string", "enum": ["fp16", "kv8", "wht_kv4"] },
        "max_context_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "grow_step_tokens": { "type": "integer", "const": 64 },
        "kv_disk_spill": { "type": "boolean" }
      }
    },
    "SparseIndexConfig": {
      "type": "object",
      "required": [
        "enabled",
        "page_tokens",
        "top_k_pages",
        "local_window_tokens",
        "pin_header_pages",
        "leader_mode",
        "use_centroids"
      ],
      "additionalProperties": false,
      "properties": {
        "enabled": { "type": "boolean" },
        "page_tokens": { "type": "integer", "const": 128 },
        "top_k_pages": { "type": "integer", "minimum": 1, "maximum": 256 },
        "local_window_tokens": { "type": "integer", "const": 1024 },
        "pin_header_pages": { "type": "integer", "minimum": 0, "maximum": 16 },
        "leader_mode": { "type": "string", "enum": ["full_8", "basin_4", "cross_pass_4"] },
        "use_centroids": { "type": "boolean" },
        "ivf_clusters": { "type": "integer", "minimum": 1, "maximum": 1024 },
        "ivf_nprobe": { "type": "integer", "minimum": 1, "maximum": 128 }
      }
    },
    "IkvCartridgeHeader": {
      "type": "object",
      "required": [
        "id",
        "version",
        "kv_mode",
        "n_tokens",
        "swa_len",
        "bos_stripped",
        "n_swa",
        "n_full",
        "row_bytes",
        "content_hash_u64",
        "kv_full_off",
        "kv_swa_off",
        "cs_off",
        "toks_off",
        "label"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "version": { "type": "integer", "const": 1 },
        "kv_mode": { "type": "string", "enum": ["fp16", "kv8", "wht_kv4"] },
        "n_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "swa_len": { "type": "integer", "minimum": 0, "maximum": 1024 },
        "bos_stripped": { "type": "integer", "minimum": 0, "maximum": 64 },
        "n_swa": { "type": "integer", "const": 40 },
        "n_full": { "type": "integer", "const": 8 },
        "row_bytes": { "type": "integer", "enum": [68, 128, 256] },
        "content_hash_u64": { "type": "integer", "minimum": 0 },
        "kv_full_off": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "kv_swa_off": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "cs_off": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "toks_off": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "label": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" }
      }
    },
    "SharedPrefixMount": {
      "type": "object",
      "required": ["id", "cartridge_id", "prefix_tokens", "prefix_vram_bytes", "shared_lanes_count"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "cartridge_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "prefix_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "prefix_vram_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "shared_lanes_count": { "type": "integer", "minimum": 1, "maximum": 16 }
      }
    },
    "RouterIndexHeader": {
      "type": "object",
      "required": [
        "id",
        "version",
        "corpus_label",
        "chunk_count",
        "note_count",
        "region_count",
        "term_count",
        "index_blake3"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "version": { "type": "integer", "const": 1 },
        "corpus_label": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "chunk_count": { "type": "integer", "minimum": 1 },
        "note_count": { "type": "integer", "minimum": 1 },
        "region_count": { "type": "integer", "minimum": 1 },
        "term_count": { "type": "integer", "minimum": 1 },
        "index_blake3": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Blake3Hex" }
      }
    },
    "ChunkPoolConfig": {
      "type": "object",
      "required": [
        "ikv_dir",
        "router_index_path",
        "top_chunks",
        "max_active_tokens",
        "ram_budget_bytes",
        "paged_slab_enabled",
        "slab_pages",
        "far_v_u3",
        "preload_chunks"
      ],
      "additionalProperties": false,
      "properties": {
        "ikv_dir": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "router_index_path": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "anchor_chunk_label": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "top_chunks": { "type": "integer", "minimum": 1, "maximum": 12 },
        "max_active_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "ram_budget_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "paged_slab_enabled": { "type": "boolean" },
        "slab_pages": { "type": "integer", "minimum": 64, "maximum": 1024 },
        "far_v_u3": { "type": "boolean" },
        "preload_chunks": { "type": "boolean" }
      }
    },
    "RouteDecision": {
      "type": "object",
      "required": [
        "tier",
        "selected_chunks",
        "effective_query",
        "stripped_suffixes",
        "primary_idf_coverage",
        "routing_ms",
        "postings_examined"
      ],
      "additionalProperties": false,
      "properties": {
        "tier": { "type": "string", "enum": ["tier0_filename", "tier1_primary", "tier2_complementary"] },
        "selected_chunks": {
          "type": "array",
          "minItems": 1,
          "maxItems": 12,
          "items": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" }
        },
        "effective_query": { "type": "string" },
        "stripped_suffixes": {
          "type": "array",
          "items": { "type": "string" }
        },
        "primary_idf_coverage": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "routing_ms": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Milliseconds" },
        "postings_examined": { "type": "integer", "minimum": 0 }
      }
    },
    "SlabCacheStats": {
      "type": "object",
      "required": [
        "decode_slab_hits",
        "decode_slab_misses",
        "decode_hit_ratio",
        "prefill_hit_ratio",
        "fault_bytes_per_token",
        "active_kv_and_index_bytes",
        "nvme_cache_misses"
      ],
      "additionalProperties": false,
      "properties": {
        "decode_slab_hits": { "type": "integer", "minimum": 0 },
        "decode_slab_misses": { "type": "integer", "minimum": 0 },
        "decode_hit_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "prefill_hit_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "fault_bytes_per_token": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "active_kv_and_index_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "nvme_cache_misses": { "type": "integer", "minimum": 0 }
      }
    }
  }
}
```

---

## Implementation notes

```text
1. Add crates/major-metal-format/src/{blake3.rs, ikv.rs, irx.rs} (#![forbid(unsafe_code)]):
   - Implement clean-room BLAKE3-256 verified against official BLAKE3 test vectors.
   - Implement IKV1 and IRX1 round-trip encoders/decoders with proptest boundary tests.
2. Author shaders/{kv_wht4.metal, sparse_wht2.metal, emeans_ivf.metal, slab_lru.metal}:
   - Verify WHT-KV4 quantization error, Split-SoA Top-K exactness, and threadgroup LRU zero-live-eviction invariant via GPU unit tests.
3. Add crates/major-metal-runtime/src/{kv_cache.rs, sparse.rs, emeans.rs, shared_prefix.rs, router_v2.rs, cartridge_pool.rs, paged_slab.rs}:
   - Add leader causality and non-clobbering unit test for SparseLeaderMode::CrossPass4.
   - Add Router v2 regression tests for camelCase splitting, hub credit, procedural cleanup, and u128 complementary selection.
4. Implement F_NOCACHE uncached APFS CartridgeStore adapter inside crates/major-metal-metal.
```

---

## Merge plan

1. Create `.specs/engine/specs/04-kv-sparse-and-ikv.md` and `.specs/engine/specs/05-macro-rag-and-router.md` from the `Proposed changes` blocks above.
2. Apply the `Detail pages` and `Scope summary` modifications to `.specs/engine/specs/00-overview.md` and bump its `**Date:**`.
3. Fold all eight `$defs` from `Type changes` into `.specs/engine/specs/canonical-types.schema.json`.
4. Update `.specs/engine/README.md` to list `04-kv-sparse-and-ikv.md` and `05-macro-rag-and-router.md` (and append `ikv_`, `pfx_`, `irx_` to `01-domain-model.md` once merged).
5. Flip this file's `**Status:**` to `Merged`, stamp `**Merged:** YYYY-MM-DD`, move it to `.specs/changes/merged/`, and update `.specs/README.md`.

---

## Assumptions and open questions

**Assumptions**

- `IKV1` files produced by `inky-lambda` on Linux x86_64/aarch64 are little-endian and 4096-byte aligned, matching Apple Silicon `aarch64-apple-darwin`.

**Decisions**

- *Include `far_v_u3` 3-bit far values alongside `slab_pages = 128`.* **Enables `16.74M`-token Macro-RAG within `~5.23 GiB` total GPU working set on `8 GB` Apple Silicon Macs.** Verified empirically at `20/20` `REG-20` recall in `inky-lambda`.
- *Keep `IRX1` binary format identical to `inky-lambda`.* **Allows a pre-built `router.idx` + `.ikv` corpus directory to be rsynced straight from S3/Linux onto a Mac with zero re-indexing.**

**Open questions**

- *`kv_disk_spill` priority.* Should exact FP16 SSD streaming (`--kv-disk`, inspired by `erisinky`) be implemented alongside `WHT-KV4`, or is `WHT-KV4` + Paged-KV slab sufficient for all low-RAM Macs?
