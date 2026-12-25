# 04 — KV Compression, Sparse Attention, and IKV1 Cartridges

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** The runtime and format crates implement the local IKV1 profile. Independent writer verification remains open. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md) and Metal execution in [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md).

This page defines KV cache modes (`fp16`, `kv8`, `wht_kv4`), `KvPageWht2` Lossless #3 sparse indexing with 4-leader sharing and `e-means` subblock IVF, position-free `IKV1` binary cartridges, and zero-copy `SharedPrefix` multi-lane cascade.

---

## Responsibilities

1. Manage demand-grown KV buffers (`64`-token increments) with 64-bit byte offsets across `40` SWA ring slots (`EXT = 1024`) and `8` NoPE global slots (`NKV = 8`, `HD = 128`).
2. Compress and dequantize KV vectors using `FP16` (`32.0 KiB/tok`), `KV8` (`16.0 KiB/tok`), or orthogonal Walsh-Hadamard 4-bit `WHT-KV4` (`8.500 KiB/tok`, `68` bytes per `128`-dim head vector).
3. Maintain head-major Split-SoA `KvPageWht2` page summaries (`128`-token pages, `8x16`-token WHT 2-bit Lloyd-Max sketches plus optional `PageMeanWht4` background centroids) and execute exact split-K Top-K selection (`Lossless #3`) or `e-means` subblock IVF routing.
4. Pack, validate, and mount position-free `IKV1` cartridges (with `8`-token offline BOS-stripping) and share mounted prefix buffers zero-copy across concurrent lanes via online log-sum-exp `SharedPrefix` cascade.

This component does **not** own: multi-chunk corpus routing or disk/RAM LRU chunk eviction ([`05-macro-rag-and-router.md`](05-macro-rag-and-router.md)).

---

## Contract and limits

### Named limits (`major-metal-core::limits`)

| Constant | Value | Domain bounded |
|---|---|---|
| `KV_GROW_STEP_TOKENS` | `64` | Lazy KV buffer growth quantum |
| `KV_SWA_WINDOW_TOKENS` | `1024` | Fixed sliding-window ring length (`40` SWA layers) |
| `KV_WHT4_ROW_BYTES` | `68` | `128` nibbles packed into `64` bytes plus `4` bytes of scale metadata |
| `SPARSE_PAGE_TOKENS` | `128` | Tokens per `KvPageWht2` page |
| `SPARSE_TOP_K_PAGES_DEFAULT` | `64` | Default far pages attended per global head (`8,192` far tokens) |
| `SPARSE_TOP_K_PAGES_MAX` | `256` | Hard upper bound on selected far pages per head |
| `SPARSE_PIN_HEADER_PAGES` | `2` | Leading sink/header pages always attended |
| `EMEANS_CLUSTERS_MAX` | `1024` | Maximum IVF cluster count (`K`) per KV head stream |
| `EMEANS_NPROBE_MAX` | `128` | Maximum IVF clusters probed per decode step |
| `IKV_HEADER_BYTES` | `4096` | Fixed header and on-disk alignment independent of host page size |
| `IKV_BOS_STRIP_DEFAULT` | `8` | Leading sink tokens stripped during offline `pack` |
| `IKV_LABEL_BYTES_MAX` | `256` | Maximum UTF-8 cartridge label byte length |
| `IKV_BOS_STRIP_MAX` | `64` | Maximum leading tokens removed at pack time |

### Configuration and entities

- **`KvCacheConfig`** selects `kv_mode`, positive `max_context_tokens`, `grow_step_tokens = 64` and a `kv_disk_spill` flag. Only FP16 supports disk spill. Its uncached reads share the admission and staging rules of page 05. The CLI enables it with `--kv-disk-spill --sparse` for an unmounted generation lane. The `SpillFile` port extends `CartridgeReader` with exact, sequential page appends to private storage.
- **`SparseIndexConfig`**: selects `enabled`, `page_tokens` (`128`), `top_k_pages` (`64`), `local_window_tokens` (`1024`), `pin_header_pages` (`2`), `leader_mode` (`full_8`, `basin_4`, `cross_pass_4`), `use_centroids`, and optional `ivf_clusters` / `ivf_nprobe`.
- **`IkvCartridgeHeader`** (`ikv_`) describes a validated `4096`-byte header. Fields are `magic` (`IKV1` plus four zero bytes), `version = 1`, `kv_mode`, `n_tokens` after stripping, `swa_len`, `bos_stripped`, `n_swa = 40`, `n_full = 8`, `row_bytes`, `content_hash_u64`, section offsets `kv_full_off`, `kv_swa_off`, `cs_off`, `toks_off` and a nonempty `label` up to `256` UTF-8 bytes.
- **`SharedPrefixMount`** (`pfx_`) identifies an immutable mount by `cartridge_id` (`ikv_`), `prefix_tokens`, `prefix_vram_bytes` and `shared_lanes_count` (`1..=16`). A mount retains the underlying data until all lanes and in-flight batches release it. The prefix length must match the validated cartridge.

Validate IVF settings as a pair on enabled sparse attention with `1 <= ivf_nprobe <= min(128, ivf_clusters)`. Count pinned header pages separately from the far-page selection and local window. Deduplicate overlapping pages and mask incomplete final pages. Select at most the available far pages, breaking score ties by ascending logical page number.

For FP16, KV8 and WHT-KV4 the corresponding row widths are `256`, `128` and `68` bytes. Global KV occupies `2 × 8 × 8 × row_bytes × n_tokens` bytes. SWA occupies `2 × 40 × 8 × row_bytes × swa_len` bytes. Validate `swa_len <= min(n_tokens, 1024)`. The WHT global rows plus token IDs cost `8,708` bytes per token before header, SWA, convolution state and padding.

Check all little-endian offsets and lengths using `u64` arithmetic. Each section starts on a `4096`-byte boundary after the header. Reject overlap, truncation, malformed labels or mismatched v1 FNV-1a `content_hash_u64`. Check the independent index digests under page 05. Host mappings must separately satisfy the probed OS alignment. Use checked copies for incompatible spans.

### Local IKV1 byte profile

The following fixes the disk representation for this implementation. A matching magic alone
does not imply compatibility with another writer. All offsets below are byte offsets. Integers
are little-endian. Runtime IDs never go on disk.

| Start | Encoding |
|---|---|
| 0 | Magic (8 bytes), version (u32), mode (u32, FP16 0, KV8 1, WHT-KV4 2) |
| 16 | Stored token count (u64) |
| 24 | Six u32s for SWA length, stripped count, SWA slots, full slots, row width and label length |
| 48 | FNV-1a-64 over the entire file with bytes 48 through 55 treated as zero |
| 56 | Four u64 offsets for global rows, SWA rows, convolution history and token IDs |
| 88 | UTF-8 label followed by zero bytes through offset 343 |
| 344 | Layout tag `MMKV0001`, then the 32 raw bytes of the source fingerprint |
| 384 | Zero padding up to the first section |

Each section starts at the next 4096-byte boundary. The token array ends at EOF.
Global and SWA rows are chronological, then slot, K before V, then head.
The convolution section stores the last three unnormalized inputs, oldest first,
each with 48 executions of 6656 little-endian f32 values. Missing rows are zero.
Token IDs are u32.

The source fingerprint covers vocabulary, merges and weights. For a GGUF, it is the BLAKE3 digest of the full file. For `fv51`, it is the BLAKE3 digest of 83 bytes: the 18 ASCII bytes `major-metal/fv51/1` followed by one zero byte, the 32 raw BLAKE3 bytes of the weights file and the 32 raw BLAKE3 bytes of `tokenizer.json`. A cartridge therefore cannot be mounted with another vocabulary.

The parser keeps this evidence separate from the public header projection. A different
digest requires independently established compatibility. No cross-model pairs ship enabled.

### Leader-sharing schedule (`SparseLeaderMode`)

Global execution order across the 3-pass looped model is `L5(0) -> L11p1(1) -> L17p1(2) -> L11p2(4) -> L17p2(5) -> L11p3(6) -> L17p3(7) -> L23(3)`:

| Mode | Scoring leaders | Reusing followers | Index size vs. `full_8` |
|---|---|---|---|
| `full_8` | All 8 global executions | None | `1.00x` (`0.203 KiB/tok`) |
| `basin_4` | `L5`, `L11p1`, `L17p1`, `L11p2` | `L17p2`, `L11p3`, `L17p3`, `L23` reuse `L11p2` | `0.67x` (`0.137 KiB/tok`) |
| `cross_pass_4` | `L5`, `L11p1`, `L11p2`, `L17p2` | `L17p1 <- L11p1`; `L11p3, L23 <- L11p2`; `L17p3 <- L17p2` | `0.67x` (non-clobbering dual aux slots) |

### Cross-quant cartridge interoperability

Validate geometry, tokenizer identity, layout and the supported source and target quantization pair against independently verified compatibility fixtures. Accept a `Q4_K_M` cartridge under `Majorana-1` or `Majorana-1S` only for a validated pairing. Reject unknown provenance or incompatible state before mounting. Geometry alone cannot establish numerical equivalence.

---

## Flow

```text
[Pack]   Prefill with the configured leading tokens (default 8)
           -> remove the prefix from stored tokens and global KV
           -> retain the corresponding valid SWA tail and convolution state
           -> write aligned sections, re-read and verify ranges and v1 checksum

[Mount]  IKV1 path -> validate header in major-metal-format -> map or read buffers
           -> build Split-SoA KvPageWht2 summaries once -> bind SharedPrefixMount
           -> per-lane attention fuses SharedPrefix + per-lane suffix via online LSE
```

---

## Implementation layout

```text
crates/major-metal-format/src/{ikv.rs}
crates/major-metal-runtime/src/{kv_cache.rs, sparse.rs, emeans.rs, shared_prefix.rs}
shaders/{kv_wht4.metal, sparse_wht2.metal, emeans_ivf.metal}
```

---

## Assumptions and open questions

**Assumptions**
- Independent `IKV1` v1 fixtures and layout documentation are available for byte-level verification.

**Decisions**
- *16-token subblock sketches for `e-means` IVF.* **Cluster 16-token subblock sketches rather than 128-token page means.** Live `inky-lambda` ablations proved 128-token page clustering diluted 10-token needles (`1/3` NIAH), whereas 16-token subblock sketches restored full recall.
- *Default `full_8` leaders on multi-chunk retrieval.* **Default to `full_8` (`--sparse-leaders 8`) for retrieval accuracy and offer `basin_4` as an explicit low-VRAM or long-context speed opt-in.** Live `Complex-30` ablations showed `basin_4` degrades past `k=2` distractor density while saving index memory on tight `8 GB` configurations.

**Open questions**
- *Integrity extensions.* Would a future version benefit from a full embedded BLAKE3 digest for standalone cartridges?
