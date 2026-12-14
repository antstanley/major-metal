# Change: WHT-KV4 Compression, Lossless Sparse & e-means IVF, IKV1 Cartridges, and Apple Silicon Macro-RAG

**Status:** Merged · **Date:** 2026-12-14 · **Merged:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

**Merge note:** Merged into the canonical engine pages ahead of implementation by owner decision. No code has shipped. The `Scope summary` replacement rows that read "Implemented in …" and the global-page blocks that remove "absent from this branch" statements were not applied; they take effect when the code lands. The `development-guidelines.md` → Limits and bounds block was applied.

Introduce orthogonal `WHT-KV4` KV cache compression, Split-SoA `KvPageWht2` Lossless #3 sparse attention with 4-leader cross-pass basin-lock sharing and GPU `e-means` subblock IVF, position-free `IKV1` context cartridges with zero-copy `SharedPrefix` (`04-kv-sparse-and-ikv.md`), and stacked Tier-1 `Router v2` (`IRX1` BLAKE3 binary index) plus Tier-2 Paged-KV GPU LRU Slab Macro-RAG adapted for Apple Silicon unified memory and APFS/NVMe storage (`05-macro-rag-and-router.md`).

---

## Motivation

The proposed engine uses `40` sliding-window executions with a `1,024`-token ring and `8` position-free global executions. The unbounded part of a dense FP16 cache costs `32 KiB` per token. WHT-KV4 reduces that component to `8.5 KiB` per token before indexing, padding and staging.

A `16.74M`-token reference corpus motivates a two-stage search. The router narrows the active chunks before sparse attention selects pages. Recall, latency and working set require separate measurements for each model and device.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| Adds `.specs/engine/specs/04-kv-sparse-and-ikv.md` | Create `WHT-KV4`, `KvPageWht2` Lossless #3, `4L` leader sharing, `e-means` IVF, `IKV1` cartridges, and `SharedPrefix` spec |
| Adds `.specs/engine/specs/05-macro-rag-and-router.md` | Create Tier-1 `Router v2` (`IRX1` + BLAKE3) and Tier-2 Apple Silicon unified-memory / NVMe Paged-KV LRU slab spec |
| [`.specs/engine/specs/00-overview.md`](../../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `04-kv-sparse-and-ikv.md` and `05-macro-rag-and-router.md` |
| [`.specs/engine/specs/canonical-types.schema.json`](../../engine/specs/canonical-types.schema.json) | Add `$defs` for `KvCacheConfig`, `SparseIndexConfig`, `IkvCartridgeHeader`, `SharedPrefixMount`, `RouterIndexHeader`, `ChunkPoolConfig`, `RouteDecision`, `SlabCacheStats` |

---

## Proposed changes

Merge after the domain and runtime proposals (pages 01–03). Paths for new pages are relative to `.specs/engine/specs/`. Links below resolve from this proposal until the merge step rebases them.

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
> | `KV_WHT4_ROW_BYTES` | `68` | `128` nibbles packed into `64` bytes plus `4` bytes of scale metadata |
> | `SPARSE_PAGE_TOKENS` | `128` | Tokens per `KvPageWht2` page |
> | `SPARSE_TOP_K_PAGES_DEFAULT` | `64` | Default far pages attended per global head (`8,192` far tokens) |
> | `SPARSE_TOP_K_PAGES_MAX` | `256` | Hard upper bound on selected far pages per head |
> | `SPARSE_PIN_HEADER_PAGES` | `2` | Leading sink/header pages always attended |
> | `EMEANS_CLUSTERS_MAX` | `1024` | Maximum IVF cluster count (`K`) per KV head stream |
> | `EMEANS_NPROBE_MAX` | `128` | Maximum IVF clusters probed per decode step |
> | `IKV_HEADER_BYTES` | `4096` | Fixed header and on-disk alignment independent of host page size |
> | `IKV_BOS_STRIP_DEFAULT` | `8` | Leading sink tokens stripped during offline `pack` |
> | `IKV_LABEL_BYTES_MAX` | `256` | Maximum UTF-8 cartridge label byte length |
> | `IKV_BOS_STRIP_MAX` | `64` | Maximum leading tokens removed at pack time |
>
> ### Configuration and entities
>
> - **`KvCacheConfig`** selects `kv_mode`, positive `max_context_tokens`, `grow_step_tokens = 64` and a `kv_disk_spill` flag. Only FP16 supports disk spill. Its uncached reads share the admission and staging rules of page 05.
> - **`SparseIndexConfig`**: selects `enabled`, `page_tokens` (`128`), `top_k_pages` (`64`), `local_window_tokens` (`1024`), `pin_header_pages` (`2`), `leader_mode` (`full_8`, `basin_4`, `cross_pass_4`), `use_centroids`, and optional `ivf_clusters` / `ivf_nprobe`.
> - **`IkvCartridgeHeader`** (`ikv_`) describes a validated `4096`-byte header. Fields are `magic` (`IKV1` plus four zero bytes), `version = 1`, `kv_mode`, `n_tokens` after stripping, `swa_len`, `bos_stripped`, `n_swa = 40`, `n_full = 8`, `row_bytes`, `content_hash_u64`, section offsets `kv_full_off`, `kv_swa_off`, `cs_off`, `toks_off` and a nonempty `label` up to `256` UTF-8 bytes.
> - **`SharedPrefixMount`** (`pfx_`) identifies an immutable mount by `cartridge_id` (`ikv_`), `prefix_tokens`, `prefix_vram_bytes` and `shared_lanes_count` (`1..=16`). A mount retains the underlying data until all lanes and in-flight batches release it. The prefix length must match the validated cartridge.
>
> Validate IVF settings as a pair on enabled sparse attention with `1 <= ivf_nprobe <= min(128, ivf_clusters)`. Count pinned header pages separately from the far-page selection and local window. Deduplicate overlapping pages and mask incomplete final pages. Select at most the available far pages, breaking score ties by ascending logical page number.
>
> For FP16, KV8 and WHT-KV4 the corresponding row widths are `256`, `128` and `68` bytes. Global KV occupies `2 × 8 × 8 × row_bytes × n_tokens` bytes. SWA occupies `2 × 40 × 8 × row_bytes × swa_len` bytes. Validate `swa_len <= min(n_tokens, 1024)`. The WHT global rows plus token IDs cost `8,708` bytes per token before header, SWA, convolution state and padding.
>
> Check all little-endian offsets and lengths using `u64` arithmetic. Each section starts on a `4096`-byte boundary after the header. Reject overlap, truncation, malformed labels or mismatched v1 FNV-1a `content_hash_u64`. Check the independent index digests under page 05. Host mappings must separately satisfy the probed OS alignment. Use checked copies for incompatible spans.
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
> Validate geometry, tokenizer identity, layout and the supported source and target quantization pair against independently verified compatibility fixtures. Accept a `Q4_K_M` cartridge under `Majorana-1` or `Majorana-1S` only for a validated pairing. Reject unknown provenance or incompatible state before mounting. Geometry alone cannot establish numerical equivalence.
>
> ---
>
> ## Flow
>
> ```text
> [Pack]   Prefill with the configured leading tokens (default 8)
>            -> remove the prefix from stored tokens and global KV
>            -> retain the corresponding valid SWA tail and convolution state
>            -> write aligned sections, re-read and verify ranges and v1 checksum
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
> - Independent `IKV1` v1 fixtures and layout documentation are available for byte-level verification.
>
> **Decisions**
> - *16-token subblock sketches for `e-means` IVF.* **Cluster 16-token subblock sketches rather than 128-token page means.** Live `inky-lambda` ablations proved 128-token page clustering diluted 10-token needles (`1/3` NIAH), whereas 16-token subblock sketches restored full recall.
> - *Default `full_8` leaders on multi-chunk retrieval.* **Default to `full_8` (`--sparse-leaders 8`) for retrieval accuracy and offer `basin_4` as an explicit low-VRAM or long-context speed opt-in.** Live `Complex-30` ablations showed `basin_4` degrades past `k=2` distractor density while saving index memory on tight `8 GB` configurations.
>
> **Open questions**
> - *Integrity extensions.* Would a future version benefit from a full embedded BLAKE3 digest for standalone cartridges?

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
> 2. Target `< 5 ms` CPU routing time for zero-filename and two-hop queries using char-bounded full-body Markdown passages, symmetric `camelCase` (`split.max(whole)`), quote-safe procedural suffix cleanup, single-link hub credit (`FLAG_HUB_LINE`), and `u128` uncovered-term complementary multi-chunk selection.
> 3. Bound resident chunks and page ranges by `ram_budget_bytes`. Use uncached APFS reads through the storage adapter when a selected range is absent.
> 4. Execute sparse attention over a bounded GPU LRU slab and precomputed summary cards. Gather GPU-visible pages directly. Stage storage misses through the host before resuming GPU work.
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
> | `SLAB_PAGES_MIN` / `MAX` | `64` / `1024` | Capacity per head and global slot (default `256`) |
> | `SLAB_ACTIVE_CHUNKS_MAX` | `16` | Maximum chunk descriptors in `PagedChunkDesc` table per query |
> | `POOL_STAGING_RING_BYTES` | `67_108_864` (`64 MiB`) | Fixed bounded I/O staging buffer when reading `.ikv` chunks from NVMe |
> | `ROUTER_POSTINGS_MAX` | `1_048_576` | Maximum examined postings per query |
>
> ### Entities and storage port
>
> - **`RouterIndexHeader`** (`irx_`) projects the validated `IRX1` header and integrity table. It contains `magic` (`IRX1` plus four zero bytes), `version = 1`, `corpus_label`, positive `u32` counts `chunk_count`, `note_count`, `region_count` and `term_count`, `index_blake3` and the ordered `chunk_blake3` array of `Blake3Hex` digests. Require exactly one digest per chunk. Runtime IDs are separate from file bytes.
> - **`ChunkPoolConfig`** sets `ikv_dir`, `router_index_path`, optional `anchor_chunk_label`, `top_chunks` (`1..=12`), positive `max_active_tokens`, `ram_budget_bytes`, `paged_slab_enabled`, `slab_pages` (`64..=1024`), `far_v_u3` and `preload_chunks`. Require paged WHT-KV4 for 3-bit far values.
> - **`RouteDecision`**: structured output of `Router v2` containing `tier` (`tier0_filename`, `tier1_primary`, `tier2_complementary`), `selected_chunks`, `effective_query`, `stripped_suffixes`, `primary_idf_coverage`, `routing_ms`, and `postings_examined`.
> - **`SlabCacheStats`**: per-query telemetry carrying `decode_slab_hits`, `decode_slab_misses`, `decode_hit_ratio`, `prefill_hit_ratio`, `fault_bytes_per_token`, `active_kv_and_index_bytes`, and `nvme_cache_misses`.
>
> Verify the index digest over the v1 covered bytes and validate all section counts and ranges before allocating or indexing. At first load, check each selected chunk against its indexed BLAKE3 digest using bounded reads. Bind verification to the immutable file instance and invalidate on replacement. Reject a missing or mismatched digest. A header-only comparison cannot verify a full-file digest.
>
> Reject excess terms or postings with a typed limit error. `selected_chunks` lists one to `top_chunks` distinct dynamic chunks. Exclude the optional anchor from that list and count it once when building the active set. At most `13` entries are active, below the `16` descriptor cap. Check the sum of active prefix lengths and prompt and generation reservations before binding. Reject excess active tokens without truncating any chunk.
>
> With paging enabled, require sparse indexing and `slab_pages >= top_k_pages`. The far-page selection spans the whole active set per head and slot. Reserve pinned header pages and the local window separately. Keep live slab pages pinned until GPU completion. Serialize overlapping lane work or apply backpressure whenever the union of retained and requested pages exceeds capacity.
>
> ```rust
> pub trait CartridgeStore: Send + Sync {
>     fn open(&self, chunk_name: &str) -> Result<Box<dyn CartridgeReader>, StoreError>;
> }
>
> pub trait CartridgeReader: Send + Sync {
>     fn len_bytes(&self) -> Bytes;
>     fn read_slice_uncached(&self, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError>;
> }
> ```
>
> Both traits live in `major-metal-core`. Opening an indexed name returns a reader pinned to one immutable file instance. Use that reader for header bytes, digest verification and every subsequent page read. Reject changes to the backing data and discard cached state before reopening. The OS adapter provides exact bounded reads. The runtime passes those bytes to `major-metal-format` for parsing and incremental BLAKE3 validation.
>
> ### Apple Silicon memory profiles (`16.74M`-token / `105`-chunk corpus)
>
> | Mac Unified RAM | Model & Mode | `ram_budget_bytes` | `slab_pages` / `leaders` / `far_v_u3` | GPU Working Set | Chunk Residency |
> |---|---|---|---|---:|---|
> | **`8 GB` M1–M3** | `Majorana-1S` (`4.67 GiB`, `wired_limit_mb=6144`) | `1.0 GiB` (NVMe LRU, `F_NOCACHE`) | `128` / `basin_4` (`no-cent`) / `true` | `~5.23 GiB` | On-demand NVMe LRU + `239 MiB` KV+idx |
> | **`16–24 GB` M1–M4** | `Majorana-1` (`5.32 GiB`) | `6–12 GiB` (NVMe LRU) | `256` / `full_8` / `false` | `~6.15 GiB` | Hot working set in RAM + NVMe LRU (`456 MiB` KV+idx) |
> | **`64–128 GB` Max** | `Majorana-1` | `40–100 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | Bounded hot subset |
> | **`192 GB` Ultra** | `Majorana-1` | `150 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | Entire corpus only after admission |
> | **`64–192 GB`** | `Q4_K_M` | Remaining admitted host budget | `256` / `full_8` / `false` | `16.28 GiB` weights plus buffers | As permitted by the shared budget |
>
> These are sizing examples. Apply the page 02 memory plan including OS, runtime, caches, staging, live pages, summary cards and scratch. Count a GPU-visible shared buffer once against both applicable ceilings. With WHT-KV4 rows and no far-value compression, each slab page per head and slot costs `2 × 68 × 128` bytes. Across `8 × 8` streams, `128` pages cost `136 MiB` before metadata.
>
> ---
>
> ## Flow
>
> ```text
> User query -> bound and score terms -> select dynamic chunks + optional anchor
>            -> verify chunks and admit summary cards, local tail and pinned headers
>            -> k_sparse_score_pages -> k_slab_plan
>               resident sources: gather directly in the same command buffer
>               cold sources: wait for the plan, read and stage bounded slices,
>                             then encode a new batch
>            -> k_slab_gather_wht4 -> k_attn_sparse_paged -> release after completion
> ```
>
> In the cold path, inspect the completed plan on the CPU. Split reads into slices no larger than `POOL_STAGING_RING_BYTES`. Require exact reads, bound-check each offset, and wait for transfer completion before reusing a slice. A short read fails the request and leaves the affected page invalid.
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-core/src/ports.rs
> crates/major-metal-format/src/{blake3.rs, irx.rs}
> crates/major-metal-metal/src/cartridge_store.rs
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
> - *BLAKE3 ownership.* **Verify digests in `major-metal-format`.** Keeping the algorithm independent of storage allows the same checks on memory and files.
>
> **Open questions**
> - *Unified-memory direct page-table read vs. GPU LRU slab.* On Apple Silicon unified memory, does gathering missed pages into a contiguous `256`-page GPU working slab still outperform direct scattered reads from `StorageModeShared` chunk buffers by improving SLC/L2 locality and allowing `ram_budget_bytes` eviction without unbinding GPU addresses? (Keep the slab as the baseline and benchmark direct gather on M2/M4 once implemented.)

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

Replace the row for `2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md` with the following.

> | `04-kv-sparse-and-ikv.md` | Canonical (Draft) | KV formats, sparse attention and cartridge mounts |
> | `05-macro-rag-and-router.md` | Canonical (Draft) | Routing and paged retrieval |

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

Replace the row for `2026-12-14-wht_kv4_sparse_ikv_and_macro_rag.md` with the following.

> | `WHT-KV4`, Lossless #3 sparse, 4L/IVF, `IKV1` cartridges, `Router v2` Macro-RAG | Implemented in `major-metal-core`, `major-metal-format`, `major-metal-runtime`, `major-metal-metal` and `shaders/` | `04-kv-sparse-and-ikv.md`, `05-macro-rag-and-router.md` |

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Add the 8 definitions in `Type changes` to the engine schema. Preserve existing definitions.

---

## Type changes

The fragment uses Draft 2020-12. Structural validation precedes the semantic checks in the proposed contracts. Trait signatures and internal GPU handles are Rust interfaces outside the JSON schema.

```json
{
  "$comment": "Draft 2020-12. Fold into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "KvCacheConfig": {
      "type": "object",
      "required": ["kv_mode", "max_context_tokens", "grow_step_tokens", "kv_disk_spill"],
      "additionalProperties": false,
      "properties": {
        "kv_mode": { "type": "string", "enum": ["fp16", "kv8", "wht_kv4"] },
        "max_context_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens", "minimum": 1 },
        "grow_step_tokens": { "type": "integer", "const": 64 },
        "kv_disk_spill": { "type": "boolean" }
      },
      "if": { "properties": {"kv_disk_spill": {"const": true}} },
      "then": { "properties": {"kv_mode": {"const": "fp16"}} }
    },
    "SparseIndexConfig": {
      "type": "object",
      "required": ["enabled", "page_tokens", "top_k_pages", "local_window_tokens", "pin_header_pages", "leader_mode", "use_centroids"],
      "additionalProperties": false,
      "properties": {
        "enabled": { "type": "boolean" },
        "page_tokens": { "type": "integer", "const": 128 },
        "top_k_pages": { "type": "integer", "minimum": 1, "maximum": 256 },
        "local_window_tokens": { "type": "integer", "const": 1024 },
        "pin_header_pages": { "const": 2 },
        "leader_mode": { "type": "string", "enum": ["full_8", "basin_4", "cross_pass_4"] },
        "use_centroids": { "type": "boolean" },
        "ivf_clusters": { "type": "integer", "minimum": 1, "maximum": 1024 },
        "ivf_nprobe": { "type": "integer", "minimum": 1, "maximum": 128 }
      },
      "dependentRequired": { "ivf_clusters": ["ivf_nprobe"], "ivf_nprobe": ["ivf_clusters"] },
      "if": { "required": ["ivf_clusters"] },
      "then": { "properties": {"enabled": {"const": true}} }
    },
    "IkvCartridgeHeader": {
      "type": "object",
      "required": [
        "id",
        "magic",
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
        "magic": { "const": "IKV1\u0000\u0000\u0000\u0000" },
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^ikv_" },
        "version": { "type": "integer", "const": 1 },
        "kv_mode": { "type": "string", "enum": ["fp16", "kv8", "wht_kv4"] },
        "n_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens", "minimum": 1 },
        "swa_len": { "type": "integer", "minimum": 0, "maximum": 1024 },
        "bos_stripped": { "type": "integer", "minimum": 0, "maximum": 64 },
        "n_swa": { "type": "integer", "const": 40 },
        "n_full": { "type": "integer", "const": 8 },
        "row_bytes": { "type": "integer", "enum": [68, 128, 256] },
        "content_hash_u64": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "kv_full_off": {
          "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes",
          "minimum": 4096,
          "multipleOf": 4096
        },
        "kv_swa_off": {
          "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes",
          "minimum": 4096,
          "multipleOf": 4096
        },
        "cs_off": {
          "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes",
          "minimum": 4096,
          "multipleOf": 4096
        },
        "toks_off": {
          "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes",
          "minimum": 4096,
          "multipleOf": 4096
        },
        "label": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString", "maxLength": 256 }
      },
      "oneOf": [
        { "properties": {"kv_mode": {"const": "wht_kv4"}, "row_bytes": {"const": 68}} },
        { "properties": {"kv_mode": {"const": "kv8"}, "row_bytes": {"const": 128}} },
        { "properties": {"kv_mode": {"const": "fp16"}, "row_bytes": {"const": 256}} }
      ]
    },
    "SharedPrefixMount": {
      "type": "object",
      "required": ["id", "cartridge_id", "prefix_tokens", "prefix_vram_bytes", "shared_lanes_count"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^pfx_" },
        "cartridge_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^ikv_" },
        "prefix_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens", "minimum": 1 },
        "prefix_vram_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "shared_lanes_count": { "type": "integer", "minimum": 1, "maximum": 16 }
      }
    },
    "RouterIndexHeader": {
      "type": "object",
      "required": [
        "id",
        "magic",
        "version",
        "corpus_label",
        "chunk_count",
        "note_count",
        "region_count",
        "term_count",
        "index_blake3",
        "chunk_blake3"
      ],
      "additionalProperties": false,
      "properties": {
        "magic": { "const": "IRX1\u0000\u0000\u0000\u0000" },
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^irx_" },
        "version": { "type": "integer", "const": 1 },
        "corpus_label": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "chunk_count": { "type": "integer", "minimum": 1, "maximum": 4294967295 },
        "note_count": { "type": "integer", "minimum": 1, "maximum": 4294967295 },
        "region_count": { "type": "integer", "minimum": 1, "maximum": 4294967295 },
        "term_count": { "type": "integer", "minimum": 1, "maximum": 4294967295 },
        "index_blake3": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Blake3Hex" },
        "chunk_blake3": {
          "type": "array",
          "minItems": 1,
          "maxItems": 4294967295,
          "items": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Blake3Hex" }
        }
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
        "max_active_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens", "minimum": 1 },
        "ram_budget_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "paged_slab_enabled": { "type": "boolean" },
        "slab_pages": { "type": "integer", "minimum": 64, "maximum": 1024 },
        "far_v_u3": { "type": "boolean" },
        "preload_chunks": { "type": "boolean" }
      },
      "if": { "properties": {"far_v_u3": {"const": true}} },
      "then": { "properties": {"paged_slab_enabled": {"const": true}} }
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
          "items": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
          "uniqueItems": true
        },
        "effective_query": { "type": "string" },
        "stripped_suffixes": { "type": "array", "items": {"type": "string"} },
        "primary_idf_coverage": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "routing_ms": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Milliseconds" },
        "postings_examined": { "type": "integer", "minimum": 0, "maximum": 1048576 }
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
        "decode_slab_hits": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "decode_slab_misses": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "decode_hit_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "prefill_hit_ratio": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
        "fault_bytes_per_token": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "active_kv_and_index_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "nvme_cache_misses": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 }
      }
    }
  }
}
```

---

## Implementation notes

```text
1. Add crates/major-metal-format/src/{blake3.rs, ikv.rs, irx.rs} (#![forbid(unsafe_code)]):
   - Require independent binary fixtures for offsets, hash coverage, encoding, trailing padding and cross-quant validation before claiming compatibility.
   - Implement clean-room BLAKE3-256 verified against official BLAKE3 test vectors.
   - Implement IKV1 and IRX1 round-trip encoders/decoders with proptest boundary tests.
2. Author shaders/{kv_wht4.metal, sparse_wht2.metal, emeans_ivf.metal, slab_lru.metal}:
   - Verify WHT-KV4 quantization error, Split-SoA Top-K exactness, and threadgroup LRU zero-live-eviction invariant via GPU unit tests.
3. Add crates/major-metal-runtime/src/{kv_cache.rs, sparse.rs, emeans.rs, shared_prefix.rs, router_v2.rs, cartridge_pool.rs, paged_slab.rs}:
   - Add leader causality and non-clobbering unit test for SparseLeaderMode::CrossPass4.
   - Add Router v2 regression tests for camelCase splitting, hub credit, procedural cleanup, and u128 complementary selection.
4. Implement F_NOCACHE uncached APFS CartridgeStore adapter inside crates/major-metal-metal.
   - Test cold reads across a ring wrap, short reads, pinned eviction, insufficient slab capacity and an anchor plus 12 dynamic chunks.
```

---

## Merge plan

1. After implementation verification and `Implemented` status, create the declared new pages from their quoted blocks. Remove quote markers, stamp the merge date and rebase global links from `../` to `../../`. Rebase the engine schema to its local filename. Link only existing sibling pages and retain later page names as plain text until those pages exist.
2. Apply both replacement rows to `00-overview.md`. Link each new filename to its sibling page and stamp the merge date. Add those pages to the engine index and the global index under the engine package.
3. Fold the fragment into the engine schema's `$defs` without overwrites. Validate all references, constraints and examples against the shared and combined schemas.
4. Set this proposal to `Merged`, add `**Merged:** YYYY-MM-DD` and move it to `.specs/changes/merged/`. Rebase its relative links one directory deeper. Replace the pending index row with a history link.
5. Check all links, package status rows and the dependency references of remaining proposals.

## Assumptions and open questions

**Assumptions**

- The proposed v1 interoperability contract assumes little-endian `IKV1` files with `4096`-byte section alignment. The OS mapping alignment is independent.

**Decisions**

- *Compact slab.* **Offer `far_v_u3` with a `128`-page profile.** Reduced far-value traffic targets low-memory hosts. Actual fit and retrieval quality require measurements.
- *Binary interoperability.* **Target the existing `IRX1` layout.** Trusted reference fixtures make cross-platform reuse testable.

**Open questions**

- *Format verification.* Which independent v1 layout documents and golden files establish the exact convolution-state size, checksum byte ranges, per-chunk digest scope and permitted cross-quant pairings before acceptance?
