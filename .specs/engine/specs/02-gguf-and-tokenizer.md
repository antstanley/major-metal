# 02 — GGUF / Trellis Loader, Memory Budget, and Tokenizer

**Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** Implemented across core, format and text. The published Majorana-1S file is covered by live tests. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md).

This page defines `major-metal-format`'s GGUF v3 and trellis parser, `major-metal-core`'s Apple Silicon `MemoryBudget` planner, and `major-metal-text`'s BPE tokenizer and Inkling chat/tool codec.

---

## Responsibilities

1. Parse and validate GGUF v3 headers, KV metadata, tensor directory entries, and `trellis.*` tables from an immutable `&[u8]` slice in pure safe Rust (`#![forbid(unsafe_code)]`).
2. Validate GGUF v3 `general.alignment` as a positive multiple of eight, using `32` only when absent. Resolve tensor offsets relative to the aligned data section and validate absolute ranges against `file_size_bytes` with checked `u64` arithmetic.
3. Compute a deterministic `MemoryBudget` against `AppleSiliconDevice` before allocating Metal buffers, rejecting configurations that exceed safe wired headroom with actionable diagnostics.
4. Tokenize UTF-8 prompts and format Inkling reasoning (`--effort`) and tool-call turns deterministically, matching `llama-tokenize` token-for-token.

This component does **not** own: `mmap` syscalls or `MTLBuffer` creation (owned by `major-metal-metal`), nor GPU kernel execution (owned by [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md)).

---

## Contract and limits

### Named limits (`major-metal-core::limits`)

| Constant | Value | Domain bounded |
|---|---|---|
| `GGUF_VERSION_REQUIRED` | `3` | Accepted GGUF binary version |
| `GGUF_TENSORS_MAX` | `8192` | Maximum tensor directory entries parsed from one file |
| `GGUF_KV_PAIRS_MAX` | `4096` | Maximum metadata KV entries parsed from one file |
| `GGUF_STRING_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum single GGUF metadata string length |
| `TRELLIS_TENSORS_MAX` | `512` | Maximum `trellis.weight_names` entries |
| `TRELLIS_BIT_RATE_MIN` / `MAX` | `1` / `4` | Valid trellis tile bit rates |
| `TRELLIS_HEAD_GROUPS_MAX` | `8` | Maximum variable-rate LM head groups (`3` in Majorana-1) |
| `MEM_OS_RESERVE_BYTES_MIN` | `1_073_741_824` (`1 GiB`) | Minimum unified RAM kept free for macOS |
| `MEM_METAL_RUNTIME_RESERVE_BYTES` | `134_217_728` (`128 MiB`) | Fixed Metal driver and pipeline state reserve subtracted from working-set cap |
| `BPE_TOKEN_BYTES_MAX` | `4096` | Maximum single vocabulary token length |
| `BPE_MERGE_STEPS_MAX` | `65536` | Explicit loop bound per pre-tokenized piece |
| `GGUF_ARRAY_DEPTH_MAX` | `8` | Maximum nested metadata array depth |
| `GGUF_ARRAY_ITEMS_MAX` | `1_048_576` | Maximum items per metadata array |

Reject duplicate keys, overlapping tensor payloads, unsupported byte order, zero or invalid dimensions and inconsistent block sizes before binding weights. Check array counts against remaining bytes and bound total allocation by the host budget. No cast to a host index precedes a checked conversion.

Select `trellis` only with complete metadata, exactly `201` named tensors and the required output groups and row scales. Validate each descriptor range, rotation divisibility, supported kind and `bit_rate_min <= bit_rate_max`. The `block_quant` family has no trellis descriptors. Validate vocabulary counts against the manifest and every control ID against the usable token range. Exclude padded IDs from output. Return a typed error on BPE bound exhaustion.

### Port traits (`major-metal-core::ports`)

```rust
pub trait MappedFile: std::any::Any + Send + Sync {
    fn len_bytes(&self) -> Bytes;
    fn as_slice(&self) -> &[u8];
    fn page_size_bytes(&self) -> u32;
}

pub trait SystemMemoryProbe: Send + Sync {
    fn probe_device(&self) -> Result<AppleSiliconDevice, CoreError>;
}
```

A mapping exposes only its logical file length. The backend checks the concrete mapping type through `Any` before using adapter-specific no-copy guarantees.

### Unified-memory chunk sizing tiers (`MemoryBudget`)

| `effective_wired_cap_bytes` | Default `prefill_chunk_tokens` (trellis) | Default `prefill_chunk_tokens` (`block_quant`) | Target Apple Silicon examples |
|---|---:|---:|---|
| `<= 6 GiB` | `32` | `64` | `8 GB` M1/M2/M3 default wired cap (`~5.33 GiB`) |
| `> 6 GiB` and `<= 12 GiB` | `64` | `128` | `8 GB` with `wired_limit_mb=6656`, `16 GB` M1–M4 (`~10.7 GiB`) |
| `> 12 GiB` and `<= 32 GiB` | `256` | `512` | `24 GB`–`36 GB` Pro Macs |
| `> 32 GiB` | `512` | `1024` | `48 GB`–`192 GB` Pro/Max/Ultra Macs |

Set `base_cap` to the nonzero wired override or the recommended working set. Reserve `MEM_OS_RESERVE_BYTES_MIN` and `MEM_METAL_RUNTIME_RESERVE_BYTES` from physical memory. The effective GPU cap is the lesser of (a) `base_cap` minus the runtime reserve and (b) the remaining physical memory minus all host-only reservations, including tokenizer tables, queues, RAM caches and I/O staging. Use checked `u64` arithmetic throughout. Reject underflow, overflow and invalid probe values.

Charge every physical allocation once, including page rounding. GPU-visible buffers count against the wired cap, including shared mappings. Count copied controls in `params_bytes`, model mappings in `weights_bytes`, all lanes, slab and indexes in `kv_and_index_bytes`, and transient GPU arenas in `prefill_scratch_bytes`. The sum must fit the effective cap. `headroom_bytes` equals the cap minus that sum. Repeat admission before growth, new lanes or changed reservations.

For example, `5.33 GiB` less `128 MiB` leaves about `5.21 GiB` before any tighter physical constraint. A `5.23 GiB` request fails. Return `BudgetError::ExceedsWiredCap { required_bytes, cap_bytes, suggested_wired_limit_mb }` before allocation. A suggestion is optional and only valid when the entire plan fits physical memory with reserves. Compute it by rounding the requirement plus runtime reserve up to whole MiB. Otherwise recommend a smaller workload. The engine never changes system settings.

---

## Flow

```text
GGUF path ──> major-metal-metal::open_mmap (page-aligned read-only)
                    │
                    v
         major-metal-format::parse_gguf(&[u8])
           1. Check magic "GGUF", version == 3, counts <= limits
           2. Parse KV table -> validate inkling2_loop invariants
           3. Parse tensor directory -> check u64 bounds & alignment
           4. Bind the validated trellis or block-quantized family
                    │
                    v
         major-metal-core::MemoryBudget::plan(&device, &manifest, &cfg)
           5. Compute exact weights + params + KV + scratch bytes
           6. Reject deterministically if > effective_wired_cap_bytes
                    │
                    v
         major-metal-text::Tokenizer::from_gguf(&kv)
           7. Build hash-indexed vocab & merge rank table
           8. Expose encode / decode + Inkling chat/tool codec
```

---

## Implementation layout

```text
crates/major-metal-core/src/{lib.rs, ids.rs, units.rs, limits.rs, memory_budget.rs, ports.rs, error.rs}
crates/major-metal-format/src/{lib.rs, cursor.rs, gguf.rs, trellis_meta.rs, error.rs}
crates/major-metal-text/src/{lib.rs, tokenizer.rs, unicode_tables.rs, chat_codec.rs, error.rs}
```

---

## Assumptions and open questions

**Assumptions**
- The supported model profile uses little-endian GGUF v3. Alignment follows the [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md).
- `Majorana-1` and `Majorana-1S` share the exact `Inkling-2-Mini` GPT-4o byte-level BPE tokenizer metadata embedded in the GGUF.

**Decisions**
- *Slice decoder.* **Use checked slice access and little-endian conversion.** Truncated or hostile files return typed errors without pointer casts.
- *Upfront admission.* **Validate the whole workload before allocating GPU buffers.** This catches configurations where the weights fit but the runtime cannot reserve enough memory.

**Open questions**
- *Unicode table generation.* Should `crates/major-metal-text/src/unicode_tables.rs` be generated from the Unicode Character Database via a checked-in pure-Rust `xtask` script so it remains 100% clean-room?
