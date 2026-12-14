# 05 — Stacked Macro-RAG (`Router v2` + Apple Silicon Paged-KV Slab)

**Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** The runtime and format crates implement the local IRX1 profile. Multi-million-token corpus sizing remains unverified. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). KV cartridges and sparse attention live in [`04-kv-sparse-and-ikv.md`](04-kv-sparse-and-ikv.md).

This page defines Tier-1 lexical/structural routing (`Router v2` backed by the BLAKE3-verified `IRX1` binary index) stacked over Tier-2 Paged-KV GPU LRU Slab execution adapted for Apple Silicon unified memory and APFS/NVMe storage.

---

## Responsibilities

1. Build, verify, and load compact binary `IRX1` router indexes (`router.idx`) using pure-Rust BLAKE3 (`major-metal-format`) with zero JSON parsing on cold boot.
2. Target `< 5 ms` CPU routing time for zero-filename and two-hop queries using char-bounded full-body Markdown passages, symmetric `camelCase` (`split.max(whole)`), quote-safe procedural suffix cleanup, single-link hub credit (`FLAG_HUB_LINE`), and `u128` uncovered-term complementary multi-chunk selection.
3. Bound resident chunks and page ranges by `ram_budget_bytes`. Use uncached APFS reads through the storage adapter when a selected range is absent.
4. Execute sparse attention over a bounded GPU LRU slab and precomputed summary cards. Gather GPU-visible pages directly. Stage storage misses through the host before resuming GPU work.

This component does **not** own: HTTP endpoint framing ([`06-cli-and-http-server.md`](06-cli-and-http-server.md)) or single-stream model weight loading ([`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md)).

---

## Contract and limits

### Named limits (`major-metal-core::limits`)

| Constant | Value | Domain bounded |
|---|---|---|
| `IRX_VERSION_REQUIRED` | `1` | Accepted `IRX1` binary router index version |
| `ROUTER_PASSAGE_CHARS_MAX` | `4096` | Upper character bound per Markdown passage region |
| `ROUTER_QUERY_TERMS_MAX` | `128` | Exact bit width of the `u128` uncovered-term coverage mask |
| `ROUTER_TOP_CHUNKS_MAX` | `12` | Hard upper bound on dynamic chunks stitched per query (`default = 2`) |
| `ROUTER_COMPLEMENTARY_IDF_GATE_PCT` | `14` | Minimum uncovered query IDF share required to add a second complementary chunk |
| `SLAB_PAGES_MIN` / `MAX` | `64` / `1024` | Capacity per head and global slot (default `256`) |
| `SLAB_ACTIVE_CHUNKS_MAX` | `16` | Maximum chunk descriptors in `PagedChunkDesc` table per query |
| `POOL_STAGING_RING_BYTES` | `67_108_864` (`64 MiB`) | Fixed bounded I/O staging buffer when reading `.ikv` chunks from NVMe |
| `ROUTER_POSTINGS_MAX` | `1_048_576` | Maximum examined postings per query |

### Entities and storage port

- **`RouterIndexHeader`** (`irx_`) projects the validated `IRX1` header and integrity table. It contains `magic` (`IRX1` plus four zero bytes), `version = 1`, `corpus_label`, positive `u32` counts `chunk_count`, `note_count`, `region_count` and `term_count`, `index_blake3` and the ordered `chunk_blake3` array of `Blake3Hex` digests. Require exactly one digest per chunk. Runtime IDs are separate from file bytes.
- **`ChunkPoolConfig`** sets `ikv_dir`, `router_index_path`, optional `anchor_chunk_label`, `top_chunks` (`1..=12`), positive `max_active_tokens`, `ram_budget_bytes`, `paged_slab_enabled`, `slab_pages` (`64..=1024`), `far_v_u3` and `preload_chunks`. Require paged WHT-KV4 for 3-bit far values.
- **`RouteDecision`**: structured output of `Router v2` containing `tier` (`tier0_filename`, `tier1_primary`, `tier2_complementary`), `selected_chunks`, `effective_query`, `stripped_suffixes`, `primary_idf_coverage`, `routing_ms`, and `postings_examined`.
- **`SlabCacheStats`**: per-query telemetry carrying `decode_slab_hits`, `decode_slab_misses`, `decode_hit_ratio`, `prefill_hit_ratio`, `fault_bytes_per_token`, `active_kv_and_index_bytes`, and `nvme_cache_misses`.

Verify the index digest over the v1 covered bytes and validate all section counts and ranges before allocating or indexing. At first load, check each selected chunk against its indexed BLAKE3 digest using bounded reads. Bind verification to the immutable file instance and invalidate on replacement. Reject a missing or mismatched digest. A header-only comparison cannot verify a full-file digest.

Reject excess terms or postings with a typed limit error. `selected_chunks` lists one to `top_chunks` distinct dynamic chunks. Exclude the optional anchor from that list and count it once when building the active set. At most `13` entries are active, below the `16` descriptor cap. Check the sum of active prefix lengths and prompt and generation reservations before binding. Reject excess active tokens without truncating any chunk.

With paging enabled, require sparse indexing and `slab_pages >= top_k_pages`. The far-page selection spans the whole active set per head and slot. Reserve pinned header pages and the local window separately. Keep live slab pages pinned until GPU completion. Serialize overlapping lane work or apply backpressure whenever the union of retained and requested pages exceeds capacity.

```rust
pub trait CartridgeStore: Send + Sync {
    fn open(&self, chunk_name: &str) -> Result<Box<dyn CartridgeReader>, StoreError>;
}

pub trait CartridgeReader: Send + Sync {
    fn len_bytes(&self) -> Bytes;
    fn read_slice_uncached(&self, offset: Bytes, out: &mut [u8]) -> Result<(), StoreError>;
}
```

Both traits live in `major-metal-core`. Opening an indexed name returns a reader pinned to one immutable file instance. Use that reader for header bytes, digest verification and every subsequent page read. Reject changes to the backing data and discard cached state before reopening. The OS adapter provides exact bounded reads. The runtime passes those bytes to `major-metal-format` for parsing and incremental BLAKE3 validation.

### Local IRX1 byte profile

Use an 84-byte little-endian header. Magic and u32 version occupy the first 12 bytes.
Next come u32 counts for chunks, notes, regions, body terms, metadata terms and stems,
two f32 average lengths, the u64 payload length and the 32-byte BLAKE3 of the payload.
The last two counts and second average are zero. Body regions include filename metadata.
Files that only bind cartridge header hashes cannot supply the required chunk digests.

The payload starts with the corpus label. Strings use a u32 byte count followed by UTF-8.
Chunks store label, basename and a raw full-file digest. Notes store filename and u32 chunk
index. Regions store u32 note index, token count and single-link target note index
(u32 maximum means absent). Lexicographically ordered terms store the term string,
u32 posting count and pairs of u32 region index and u16 frequency in ascending region order.
The disk profile caps the index at 128 MiB with 65,536 chunks, 1,048,576 notes,
1,048,576 regions, 1,048,576 distinct terms and 8,388,608 total postings. Each string
is at most 4096 bytes. The per-query postings limit still applies independently.

### Apple Silicon memory profiles (`16.74M`-token / `105`-chunk corpus)

| Mac Unified RAM | Model & Mode | `ram_budget_bytes` | `slab_pages` / `leaders` / `far_v_u3` | GPU Working Set | Chunk Residency |
|---|---|---|---|---:|---|
| **`8 GB` M1–M3** | `Majorana-1S` (`4.67 GiB`, `wired_limit_mb=6144`) | `1.0 GiB` (NVMe LRU, `F_NOCACHE`) | `128` / `basin_4` (`no-cent`) / `true` | `~5.23 GiB` | On-demand NVMe LRU + `239 MiB` KV+idx |
| **`16–24 GB` M1–M4** | `Majorana-1` (`5.32 GiB`) | `6–12 GiB` (NVMe LRU) | `256` / `full_8` / `false` | `~6.15 GiB` | Hot working set in RAM + NVMe LRU (`456 MiB` KV+idx) |
| **`64–128 GB` Max** | `Majorana-1` | `40–100 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | Bounded hot subset |
| **`192 GB` Ultra** | `Majorana-1` | `150 GiB` | `256` / `full_8` / `false` | `~6.2 GiB` | Entire corpus only after admission |
| **`64–192 GB`** | `Q4_K_M` | Remaining admitted host budget | `256` / `full_8` / `false` | `16.28 GiB` weights plus buffers | As permitted by the shared budget |

These are sizing examples. Apply the page 02 memory plan including OS, runtime, caches, staging, live pages, summary cards and scratch. Count a GPU-visible shared buffer once against both applicable ceilings. With WHT-KV4 rows and no far-value compression, each slab page per head and slot costs `2 × 68 × 128` bytes. Across `8 × 8` streams, `128` pages cost `136 MiB` before metadata.

---

## Flow

```text
User query -> bound and score terms -> select dynamic chunks + optional anchor
           -> verify chunks and admit summary cards, local tail and pinned headers
           -> k_sparse_score_pages -> k_slab_plan
              resident sources: gather directly in the same command buffer
              cold sources: wait for the plan, read and stage bounded slices,
                            then encode a new batch
           -> k_slab_gather_wht4 -> k_attn_sparse_paged -> release after completion
```

In the cold path, inspect the completed plan on the CPU. Split reads into slices no larger than `POOL_STAGING_RING_BYTES`. Require exact reads, bound-check each offset, and wait for transfer completion before reusing a slice. A short read fails the request and leaves the affected page invalid.

---

## Implementation layout

```text
crates/major-metal-core/src/ports.rs
crates/major-metal-format/src/{blake3.rs, irx.rs}
crates/major-metal-metal/src/cartridge_store.rs
crates/major-metal-runtime/src/{router_v2.rs, cartridge_pool.rs, paged_slab.rs}
shaders/{slab_lru.metal}
```

---

## Assumptions and open questions

**Assumptions**
- On Apple Silicon unified memory, `MTLResourceOptions::StorageModeShared` buffers allocated from host RAM are readable directly by GPU gather kernels without PCIe DMA staging, eliminating the host-to-device copy penalty measured on discrete PCIe GPUs.
- Apple APFS SSDs sustain `2.5–7.0 GB/s` sequential uncached `pread` (`F_NOCACHE`), loading a `1.34 GiB` `.ikv` chunk on cold miss in `~0.2–0.5 s`.

**Decisions**
- *Uncached `F_NOCACHE` NVMe reads for cold `.ikv` chunks.* **Prevent APFS page-cache bloat from evicting wired Metal weight buffers on `8–24 GB` Macs.** Mirrors the `POSIX_FADV_DONTNEED` lesson from `inky-lambda`'s `8 GiB` Lambda container.
- *BLAKE3 ownership.* **Verify digests in `major-metal-format`.** Keeping the algorithm independent of storage allows the same checks on memory and files.

**Open questions**
- *Unified-memory direct page-table read vs. GPU LRU slab.* On Apple Silicon unified memory, does gathering missed pages into a contiguous `256`-page GPU working slab still outperform direct scattered reads from `StorageModeShared` chunk buffers by improving SLC/L2 locality and allowing `ram_budget_bytes` eviction without unbinding GPU addresses? (Keep the slab as the baseline and benchmark direct gather on M2/M4 once implemented.)
