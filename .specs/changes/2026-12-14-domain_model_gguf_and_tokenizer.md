# Change: Engine Domain Model, GGUF/Trellis Loader, Tokenizer, and Unified-Memory Budget

**Status:** Proposed · **Date:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

Introduce the core domain model (`01-domain-model.md`), the safe-Rust zero-copy GGUF v3 and bitshift-trellis metadata loader, the GPT-4o byte-level BPE tokenizer and Inkling chat/tool codec (`02-gguf-and-tokenizer.md`), and the Apple Silicon unified-memory budget planner (`8 GB` to `192 GB`) in `major-metal-core`, `major-metal-format`, and `major-metal-text`.

---

## Motivation

Every downstream engine component — Metal kernel dispatch, KV-cache allocation, sparse page indexing, cartridge mounting, and HTTP serving — depends on an immutable, bounds-checked description of the loaded GGUF model, its quantization topology (`Majorana-1` `1.716 bpw`, `Majorana-1S` `1.500 bpw`, or `Inkling-2-Mini` `Q4_K_M`/`Q6_K`), the tokenized prompt stream, and the Apple Silicon host's wired-memory ceiling.

On `8 GB` Apple Silicon Macs (such as an `8 GB` M2), macOS caps default wired Metal GPU allocations at roughly `5.33 GiB` (`iogpu.wired_limit_mb == 0`). Validating model footprints, alignment, and KV/scratch reservations upfront in pure safe Rust prevents silent truncation, `u32` offset overflow, and opaque Metal allocation failures before a single GPU buffer is requested.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| Adds `.specs/engine/specs/01-domain-model.md` | Create engine domain model: ID scheme, core entities, relationships, session lifecycle, and query/access patterns |
| Adds `.specs/engine/specs/02-gguf-and-tokenizer.md` | Create GGUF v3 / trellis loader, `MemoryBudget` planner, BPE tokenizer, and Inkling chat/tool codec spec |
| [`.specs/engine/specs/00-overview.md`](../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `01-domain-model.md` and `02-gguf-and-tokenizer.md` |
| [`.specs/engine/specs/canonical-types.schema.json`](../engine/specs/canonical-types.schema.json) | Add `$defs` for `AppleSiliconDevice`, `MemoryBudget`, `ModelManifest`, `TrellisTensorDesc`, `QuantTensorDesc`, `TokenizerVocab`, `ChatTurn`, and `SessionState` |

---

## Proposed changes

### `.specs/engine/specs/01-domain-model.md` (Add — New Page)

> # 01 — Domain Model
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global conventions live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Wire and storage shapes are formalized in [`canonical-types.schema.json`](canonical-types.schema.json).
>
> This page defines the core entities managed by `major-metal-core`, `major-metal-format`, and `major-metal-text`, their identifiers, relationships, lifecycles, and explicit domain limits.
>
> ---
>
> ## ID scheme
>
> Persistent and runtime-tracked entities carry a typed identifier of the form `<prefix>_<uuid7>` matching global `$defs/Id`. Prefixes are stable and never reused.
>
> | Prefix | Entity |
> |---|---|
> | `dev_` | `AppleSiliconDevice` |
> | `bud_` | `MemoryBudget` |
> | `mdl_` | `ModelManifest` |
> | `tok_` | `TokenizerVocab` |
> | `ses_` | `SessionState` |
>
> ---
>
> ## Entities
>
> ### `AppleSiliconDevice` (`dev_`)
>
> Describes the probed macOS Apple Silicon GPU and unified-memory host limits returned by `SystemMemoryProbe`.
>
> Carries:
> - `id` — `dev_<uuid7>`
> - `name` — non-empty Apple GPU model string (for example, `Apple M2`, `Apple M5 Pro`)
> - `unified_memory_bytes` — total host unified memory (`Bytes`)
> - `recommended_working_set_bytes` — `MTLDevice.recommendedMaxWorkingSetSize` (`Bytes`)
> - `wired_limit_override_bytes` — value read from `sysctl iogpu.wired_limit_mb` converted to bytes (`0` when unset)
> - `max_threadgroup_memory_bytes` — device per-threadgroup memory ceiling (`Bytes`, typically `32768`)
> - `supports_metal4` — boolean indicating `MTLLanguageVersion::Version4_0` and neural-accelerator tensor ops availability
> - `page_size_bytes` — OS virtual page size (`16384` on Apple Silicon)
>
> ### `MemoryBudget` (`bud_`)
>
> Deterministic unified-memory reservation plan computed before GPU buffer allocation.
>
> Carries:
> - `id` — `bud_<uuid7>`
> - `device_id` — `dev_<uuid7>` reference to `AppleSiliconDevice`
> - `effective_wired_cap_bytes` — computed safe GPU ceiling (`Bytes`)
> - `weights_bytes` — mapped model weight footprint (`Bytes`)
> - `params_bytes` — resident F32/BF16 small control tensors (`Bytes`)
> - `kv_and_index_bytes` — reserved KV cache plus sparse index or slab ceiling (`Bytes`)
> - `prefill_scratch_bytes` — transient chunked-prefill activation arena (`Bytes`)
> - `headroom_bytes` — remaining margin below `effective_wired_cap_bytes` (`Bytes`)
> - `prefill_chunk_tokens` — selected chunk width (`32`, `64`, `128`, `256`, or `512`)
>
> ### `ModelManifest` (`mdl_`)
>
> Validated, immutable description of a loaded `inkling2_loop` GGUF v3 file.
>
> Carries:
> - `id` — `mdl_<uuid7>`
> - `file_path` — validated filesystem path (`NonEmptyString`)
> - `file_size_bytes` — total file length (`Bytes`)
> - `gguf_version` — must equal `3`
> - `architecture` — must equal `inkling2_loop`
> - `weight_family` — `trellis` (`Majorana-1` / `Majorana-1S`) or `block_quant` (`Q4_K_M` / `Q6_K`)
> - `bits_per_weight` — effective average weight bit rate (for example, `1.716`, `1.500`, `4.850`)
> - `block_count` — physical layer count (`24`)
> - `loop_start` / `loop_end` / `loop_count` — loop execution range (`6`, `18`, `3`, producing `48` layer executions)
> - `embedding_dim` — hidden size (`2304`)
> - `head_count` / `kv_head_count` / `head_dim` — attention geometry (`24`, `8`, `128`)
> - `expert_count` / `expert_used_count` / `expert_ffn_dim` — MoE geometry (`128`, `8`, `1152`)
> - `vocab_size_padded` / `vocab_size_unpadded` — vocabulary bounds (`201024`, `200058`)
> - `trellis_tensors` — array of `TrellisTensorDesc` (`201` entries for `Majorana-1`/`1S`; empty for `block_quant`)
> - `quant_tensors` — array of `QuantTensorDesc` (standard `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `BF16`, `F32` tensors)
>
> ### `TrellisTensorDesc` (embedded value object)
>
> Bounds-checked metadata for one bitshift-trellis matrix or MoE expert tensor group in GGUF.
>
> Carries:
> - `weight_name` — logical tensor name from `trellis.weight_names` (for example, `blk.0.attn_q.weight`, `output.weight`)
> - `rot_in` — input Hadamard block size (`256`, `384`, `768`, `3072`)
> - `rot_out` — output Hadamard block size (`1`, `32`, `384`, `768`, `1024`, `3072`)
> - `codes_offset_bytes` / `codes_bytes` — `I16` packed trellis code stream range (`u64`)
> - `desc_offset_bytes` — `I32[8, N]` tile descriptor range (`u64`)
> - `gamma_offset_bytes` / `signs_offset_bytes` / `scale_offset_bytes` — per-tile scale, sign-bit, and tensor-scale byte offsets (`u64`)
> - `rbs_offset_bytes` — optional `F32` row-block scale offset for 3-group LM head (`u64`, `0` when absent)
> - `kind` — trellis encoding kind (`hash = 0`, `nvfp4 = 2`, `vhash = 3`)
> - `bit_rate_min` / `bit_rate_max` — minimum and maximum per-tile/per-expert integer bit rates across `desc_offset_bytes` (`1..=4`, `bit_rate_min <= bit_rate_max`)
>
> ### `QuantTensorDesc` (embedded value object)
>
> Bounds-checked metadata for one non-trellis GGUF tensor (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`).
>
> Carries:
> - `name` — GGUF tensor name
> - `ggml_type` — validated GGML dtype enum (`f32`, `f16`, `bf16`, `q4_k`, `q6_k`, `q8_0`, `q5_0`)
> - `dims` — 1 to 4 positive `u64` dimensions
> - `data_offset_bytes` — 64-bit byte offset relative to file start (`u64`)
> - `byte_length` — exact checked payload size (`Bytes`)
>
> ### `TokenizerVocab` (`tok_`)
>
> Immutable byte-level BPE vocabulary and merge table extracted from GGUF metadata.
>
> Carries:
> - `id` — `tok_<uuid7>`
> - `vocab_size` — total token count (`u32`)
> - `bos_token_id` / `eos_token_id` / `eot_token_id` — control token IDs (`u32`)
> - `think_start_token_id` / `think_end_token_id` — Inkling reasoning delimiter IDs (`u32`)
> - `merge_count` — number of BPE merge rules (`u32`)
> - `pre_tokenizer` — pre-tokenizer profile (`gpt4o_bpe`)
>
> ### `ChatTurn` (embedded value object)
>
> Single structured turn in an Inkling chat or tool-use conversation.
>
> Carries:
> - `role` — `system`, `user`, `assistant`, or `tool`
> - `content` — UTF-8 text payload
> - `thinking` — optional reasoning trace string (assistant turns)
> - `tool_calls` — optional list of structured tool-call objects
>
> ### `SessionState` (`ses_`)
>
> Lifecycle state of a single interactive or batch inference sequence.
>
> Carries:
> - `id` — `ses_<uuid7>`
> - `model_id` — `mdl_<uuid7>` reference to `ModelManifest`
> - `phase` — `idle`, `prefilling`, `decoding`, `paused`, `closed`, or `failed`
> - `context_tokens` — tokens currently materialized in KV cache (`Tokens`)
> - `max_context_tokens` — hard ceiling for this session (`Tokens`)
> - `turns` — ordered array of `ChatTurn`
> - `created_at` — UTC `Timestamp`
>
> ---
>
> ## Relationships
>
> ```text
> AppleSiliconDevice (1) ──< (1..*) MemoryBudget
> ModelManifest      (1) ──  (1)    TokenizerVocab
> ModelManifest      (1) ──< (0..201) TrellisTensorDesc
> ModelManifest      (1) ──< (1..*) QuantTensorDesc
> ModelManifest      (1) ──< (0..*) SessionState
> SessionState       (1) ──< (0..*) ChatTurn
> ```
>
> ---
>
> ## Lifecycle / state machine
>
> ```text
>   [idle] ──(submit_prompt)──> [prefilling] ──(prefill_done)──> [decoding]
>     ^                             |                                |
>     |                       (budget/io err)                  (eos | max_tok)
>     |                             v                                v
>     +───────(reset)─────────── [failed] <──(gpu/oom err)─────── [paused]
>                                   |                                |
>                               (close)                           (close)
>                                   v                                v
>                               [closed] <───────────────────────────+
> ```
>
> - **`idle`**: session allocated with zero KV tokens; ready for initial prompt or `.ikv` mount.
> - **`prefilling`**: chunked prompt ingestion advancing `context_tokens` in bounded `prefill_chunk_tokens` steps.
> - **`decoding`**: token-by-token generation; transitions to `paused` on EOS, stop sequence, or `max_tokens`.
> - **`paused`**: retains KV state for multi-turn continuation via `submit_prompt`, or `reset` back to `idle`.
> - **`failed`**: terminal error state carrying a typed `ErrorEnvelope`; requires `reset` or `close`.
> - **`closed`**: all per-session KV and scratch slots released.
>
> ---
>
> ## Required query patterns
>
> | Query | Access pattern |
> |---|---|
> | Resolve tensor byte range by name | `O(1)` hash lookup in `ModelManifest` map |
> | Resolve trellis tensor by `(layer_idx, slot)` | `O(1)` fixed array index `[24]` |
> | Encode UTF-8 string to `Vec<u32>` token IDs | Single-pass GPT-4o pre-tokenizer + bounded BPE merge loop |
> | Compute `MemoryBudget` before allocation | Pure deterministic arithmetic over `AppleSiliconDevice` and `ModelManifest` |
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - All Apple Silicon hosts have a `16384`-byte OS virtual page size.
> - `inkling2_loop` layer geometry (`24` physical -> `48` executed, `40` SWA + `8` global) is invariant across `Majorana-1`, `Majorana-1S`, and `Inkling-2-Mini Q4_K_M`.
>
> **Decisions**
> - *Typed ID prefixes.* **Five stable 3-letter prefixes (`dev_`, `bud_`, `mdl_`, `tok_`, `ses_`) paired with UUIDv7.** Prevents cross-entity ID swaps and provides time-ordered diagnostics.
> - *Embedded descriptor value objects.* **`TrellisTensorDesc`, `QuantTensorDesc`, and `ChatTurn` carry no standalone IDs.** They are immutable sub-records owned by `ModelManifest` and `SessionState`.
>
> **Open questions**
> - (None at this stage.)

### `.specs/engine/specs/02-gguf-and-tokenizer.md` (Add — New Page)

> # 02 — GGUF / Trellis Loader, Memory Budget, and Tokenizer
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md).
>
> This page defines `major-metal-format`'s GGUF v3 and trellis parser, `major-metal-core`'s Apple Silicon `MemoryBudget` planner, and `major-metal-text`'s BPE tokenizer and Inkling chat/tool codec.
>
> ---
>
> ## Responsibilities
>
> 1. Parse and validate GGUF v3 headers, KV metadata, tensor directory entries, and `trellis.*` tables from an immutable `&[u8]` slice in pure safe Rust (`#![forbid(unsafe_code)]`).
> 2. Verify every tensor byte offset and byte length against `file_size_bytes` with checked `u64` arithmetic and 32-byte GGUF data alignment.
> 3. Compute a deterministic `MemoryBudget` against `AppleSiliconDevice` before allocating Metal buffers, rejecting configurations that exceed safe wired headroom with actionable diagnostics.
> 4. Tokenize UTF-8 prompts and format Inkling reasoning (`--effort`) and tool-call turns deterministically, matching `llama-tokenize` token-for-token.
>
> This component does **not** own: `mmap` syscalls or `MTLBuffer` creation (owned by `major-metal-metal`), nor GPU kernel execution (owned by `03-metal-trellis-runtime.md`).
>
> ---
>
> ## Contract and limits
>
> ### Named limits (`major-metal-core::limits`)
>
> | Constant | Value | Domain bounded |
> |---|---|---|
> | `GGUF_VERSION_REQUIRED` | `3` | Accepted GGUF binary version |
> | `GGUF_TENSORS_MAX` | `8192` | Maximum tensor directory entries parsed from one file |
> | `GGUF_KV_PAIRS_MAX` | `4096` | Maximum metadata KV entries parsed from one file |
> | `GGUF_STRING_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum single GGUF metadata string length |
> | `TRELLIS_TENSORS_MAX` | `512` | Maximum `trellis.weight_names` entries |
> | `TRELLIS_BIT_RATE_MIN` / `MAX` | `1` / `4` | Valid trellis tile bit rates |
> | `TRELLIS_HEAD_GROUPS_MAX` | `8` | Maximum variable-rate LM head groups (`3` in Majorana-1) |
> | `MEM_OS_RESERVE_BYTES_MIN` | `1_073_741_824` (`1 GiB`) | Minimum unified RAM kept free for macOS |
> | `MEM_METAL_RUNTIME_RESERVE_BYTES` | `134_217_728` (`128 MiB`) | Fixed Metal driver and pipeline state reserve subtracted from working-set cap |
> | `BPE_TOKEN_BYTES_MAX` | `4096` | Maximum single vocabulary token length |
> | `BPE_MERGE_STEPS_MAX` | `65536` | Explicit loop bound per pre-tokenized piece |
>
> ### Port traits (`major-metal-core::ports`)
>
> ```rust
> pub trait MappedFile: Send + Sync {
>     fn len_bytes(&self) -> Bytes;
>     fn as_slice(&self) -> &[u8];
>     fn page_size_bytes(&self) -> u32;
> }
>
> pub trait SystemMemoryProbe: Send + Sync {
>     fn probe_device(&self) -> Result<AppleSiliconDevice, CoreError>;
> }
> ```
>
> ### Unified-memory chunk sizing tiers (`MemoryBudget`)
>
> | `effective_wired_cap_bytes` | Default `prefill_chunk_tokens` (trellis) | Default `prefill_chunk_tokens` (`block_quant`) | Target Apple Silicon examples |
> |---|---:|---:|---|
> | `<= 6 GiB` | `32` | `64` | `8 GB` M1/M2/M3 default wired cap (`~5.33 GiB`) |
> | `> 6 GiB` and `<= 12 GiB` | `64` | `128` | `8 GB` with `wired_limit_mb=6656`, `16 GB` M1–M4 (`~10.7 GiB`) |
> | `> 12 GiB` and `<= 32 GiB` | `256` | `512` | `24 GB`–`36 GB` Pro Macs |
> | `> 32 GiB` | `512` | `1024` | `48 GB`–`192 GB` Pro/Max/Ultra Macs |
>
> `effective_wired_cap_bytes` is computed as `min(base_cap, unified_memory_bytes - MEM_OS_RESERVE_BYTES_MIN).saturating_sub(MEM_METAL_RUNTIME_RESERVE_BYTES)`, where `base_cap` is `wired_limit_override_bytes` when non-zero or `recommended_working_set_bytes` otherwise. On an `8 GB` M2 (`recommended_working_set_bytes ≈ 5.33 GiB`), this yields `~5.21 GiB`, fitting `Majorana-1S` (`4.94 GiB` total) under default macOS settings without `sysctl` changes.
>
> When `weights_bytes + params_bytes + kv_and_index_bytes + prefill_scratch_bytes > effective_wired_cap_bytes`, `MemoryBudget::plan` returns `Err(BudgetError::ExceedsWiredCap { required_bytes, cap_bytes, suggested_wired_limit_mb })` without allocating GPU memory. On an `8 GB` Mac loading `Majorana-1` (`5.32 GiB`) or `16.74M` Macro-RAG (`5.23 GiB`), `suggested_wired_limit_mb` reports `6144`–`6656` (keeping `>= 1 GiB` for macOS) or recommends `Majorana-1S` short context.
>
> ---
>
> ## Flow
>
> ```text
> GGUF path ──> major-metal-metal::open_mmap (page-aligned read-only)
>                     │
>                     v
>          major-metal-format::parse_gguf(&[u8])
>            1. Check magic "GGUF", version == 3, counts <= limits
>            2. Parse KV table -> validate inkling2_loop invariants
>            3. Parse tensor directory -> check u64 bounds & alignment
>            4. Detect trellis.weight_names -> build 201 TrellisTensorDesc
>               and validate 3-group output.trellis_*_{0,1,2} + rbs
>                     │
>                     v
>          major-metal-core::MemoryBudget::plan(&device, &manifest, &cfg)
>            5. Compute exact weights + params + KV + scratch bytes
>            6. Reject deterministically if > effective_wired_cap_bytes
>                     │
>                     v
>          major-metal-text::Tokenizer::from_gguf(&kv)
>            7. Build hash-indexed vocab & merge rank table
>            8. Expose encode / decode + Inkling chat/tool codec
> ```
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-core/src/{lib.rs, ids.rs, units.rs, limits.rs, memory_budget.rs, ports.rs, error.rs}
> crates/major-metal-format/src/{lib.rs, cursor.rs, gguf.rs, trellis_meta.rs, error.rs}
> crates/major-metal-text/src/{lib.rs, tokenizer.rs, unicode_tables.rs, chat_codec.rs, error.rs}
> ```
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - GGUF files are little-endian and 32-byte aligned per the upstream GGUF v3 specification.
> - `Majorana-1` and `Majorana-1S` share the exact `Inkling-2-Mini` GPT-4o byte-level BPE tokenizer metadata embedded in the GGUF.
>
> **Decisions**
> - *Slice-cursor safe decoder.* **All GGUF decoding operates on `&[u8]` with checked `split_at` and `from_le_bytes`, never pointer casts.** Guarantees zero UB on hostile or truncated `.gguf` files under `#![forbid(unsafe_code)]`.
> - *Upfront `MemoryBudget` rejection.* **Fail fast before `MTLBuffer` allocation when unified-memory headroom is violated.** Prevents macOS jetsam/swap stalls on `8 GB` Macs and gives the user exact `sysctl iogpu.wired_limit_mb` or `Majorana-1S` guidance.
>
> **Open questions**
> - *Unicode table generation.* Should `crates/major-metal-text/src/unicode_tables.rs` be generated from the Unicode Character Database via a checked-in pure-Rust `xtask` script so it remains 100% clean-room?

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

> Replace the `2026-12-14-domain_model_gguf_and_tokenizer.md` row in `Detail pages` with direct links to [`01-domain-model.md`](01-domain-model.md) and [`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md).

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

> Update the `Domain model, GGUF/trellis loader, tokenizer, memory budget` row in `Scope summary` from `Not yet implemented` to `Implemented in major-metal-core, major-metal-format, major-metal-text`.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Fold the eight entity and value-object `$defs` from `Type changes` below into `.specs/engine/specs/canonical-types.schema.json`.

---

## Type changes

```json
{
  "$comment": "Fragment for 2026-12-14-domain_model_gguf_and_tokenizer. Folds into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "AppleSiliconDevice": {
      "type": "object",
      "required": [
        "id",
        "name",
        "unified_memory_bytes",
        "recommended_working_set_bytes",
        "wired_limit_override_bytes",
        "max_threadgroup_memory_bytes",
        "supports_metal4",
        "page_size_bytes"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "unified_memory_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "recommended_working_set_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "wired_limit_override_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "max_threadgroup_memory_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "supports_metal4": { "type": "boolean" },
        "page_size_bytes": { "type": "integer", "enum": [4096, 16384] }
      }
    },
    "MemoryBudget": {
      "type": "object",
      "required": [
        "id",
        "device_id",
        "effective_wired_cap_bytes",
        "weights_bytes",
        "params_bytes",
        "kv_and_index_bytes",
        "prefill_scratch_bytes",
        "headroom_bytes",
        "prefill_chunk_tokens"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "device_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "effective_wired_cap_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "weights_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "params_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "kv_and_index_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "prefill_scratch_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "headroom_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "prefill_chunk_tokens": { "type": "integer", "enum": [32, 64, 128, 256, 512, 1024] }
      }
    },
    "TrellisTensorDesc": {
      "type": "object",
      "required": [
        "weight_name",
        "rot_in",
        "rot_out",
        "codes_offset_bytes",
        "codes_bytes",
        "desc_offset_bytes",
        "gamma_offset_bytes",
        "signs_offset_bytes",
        "scale_offset_bytes",
        "rbs_offset_bytes",
        "kind",
        "bit_rate_min",
        "bit_rate_max"
      ],
      "additionalProperties": false,
      "properties": {
        "weight_name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "rot_in": { "type": "integer", "minimum": 1 },
        "rot_out": { "type": "integer", "minimum": 1 },
        "codes_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "codes_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "desc_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "gamma_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "signs_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "scale_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "rbs_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "kind": { "type": "string", "enum": ["hash", "nvfp4", "vhash"] },
        "bit_rate_min": { "type": "integer", "minimum": 1, "maximum": 4 },
        "bit_rate_max": { "type": "integer", "minimum": 1, "maximum": 4 }
      }
    },
    "QuantTensorDesc": {
      "type": "object",
      "required": ["name", "ggml_type", "dims", "data_offset_bytes", "byte_length"],
      "additionalProperties": false,
      "properties": {
        "name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "ggml_type": { "type": "string", "enum": ["f32", "f16", "bf16", "q4_k", "q6_k", "q8_0", "q5_0"] },
        "dims": {
          "type": "array",
          "minItems": 1,
          "maxItems": 4,
          "items": { "type": "integer", "minimum": 1 }
        },
        "data_offset_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "byte_length": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" }
      }
    },
    "ModelManifest": {
      "type": "object",
      "required": [
        "id",
        "file_path",
        "file_size_bytes",
        "gguf_version",
        "architecture",
        "weight_family",
        "bits_per_weight",
        "block_count",
        "loop_start",
        "loop_end",
        "loop_count",
        "embedding_dim",
        "head_count",
        "kv_head_count",
        "head_dim",
        "expert_count",
        "expert_used_count",
        "expert_ffn_dim",
        "vocab_size_padded",
        "vocab_size_unpadded",
        "trellis_tensors",
        "quant_tensors"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "file_path": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "file_size_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes" },
        "gguf_version": { "type": "integer", "const": 3 },
        "architecture": { "type": "string", "const": "inkling2_loop" },
        "weight_family": { "type": "string", "enum": ["trellis", "block_quant"] },
        "bits_per_weight": { "type": "number", "exclusiveMinimum": 0 },
        "block_count": { "type": "integer", "const": 24 },
        "loop_start": { "type": "integer", "const": 6 },
        "loop_end": { "type": "integer", "const": 18 },
        "loop_count": { "type": "integer", "const": 3 },
        "embedding_dim": { "type": "integer", "const": 2304 },
        "head_count": { "type": "integer", "const": 24 },
        "kv_head_count": { "type": "integer", "const": 8 },
        "head_dim": { "type": "integer", "const": 128 },
        "expert_count": { "type": "integer", "const": 128 },
        "expert_used_count": { "type": "integer", "const": 8 },
        "expert_ffn_dim": { "type": "integer", "const": 1152 },
        "vocab_size_padded": { "type": "integer", "minimum": 1 },
        "vocab_size_unpadded": { "type": "integer", "minimum": 1 },
        "trellis_tensors": {
          "type": "array",
          "items": { "$ref": "#/$defs/TrellisTensorDesc" }
        },
        "quant_tensors": {
          "type": "array",
          "items": { "$ref": "#/$defs/QuantTensorDesc" }
        }
      }
    },
    "TokenizerVocab": {
      "type": "object",
      "required": [
        "id",
        "vocab_size",
        "bos_token_id",
        "eos_token_id",
        "eot_token_id",
        "think_start_token_id",
        "think_end_token_id",
        "merge_count",
        "pre_tokenizer"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "vocab_size": { "type": "integer", "minimum": 1 },
        "bos_token_id": { "type": "integer", "minimum": 0 },
        "eos_token_id": { "type": "integer", "minimum": 0 },
        "eot_token_id": { "type": "integer", "minimum": 0 },
        "think_start_token_id": { "type": "integer", "minimum": 0 },
        "think_end_token_id": { "type": "integer", "minimum": 0 },
        "merge_count": { "type": "integer", "minimum": 0 },
        "pre_tokenizer": { "type": "string", "const": "gpt4o_bpe" }
      }
    },
    "ChatTurn": {
      "type": "object",
      "required": ["role", "content"],
      "additionalProperties": false,
      "properties": {
        "role": { "type": "string", "enum": ["system", "user", "assistant", "tool"] },
        "content": { "type": "string" },
        "thinking": { "type": "string" },
        "tool_calls": {
          "type": "array",
          "items": { "type": "object", "additionalProperties": true }
        }
      }
    },
    "SessionState": {
      "type": "object",
      "required": [
        "id",
        "model_id",
        "phase",
        "context_tokens",
        "max_context_tokens",
        "turns",
        "created_at"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "model_id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "phase": {
          "type": "string",
          "enum": ["idle", "prefilling", "decoding", "paused", "closed", "failed"]
        },
        "context_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "max_context_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "turns": {
          "type": "array",
          "items": { "$ref": "#/$defs/ChatTurn" }
        },
        "created_at": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Timestamp" }
      }
    }
  }
}
```

---

## Implementation notes

```text
1. Initialize root Cargo.toml workspace, rust-toolchain.toml, rustfmt.toml (max_width=100), and clippy.toml.
2. Create crates/major-metal-core (#![forbid(unsafe_code)]): ids, units, limits, memory_budget, ports, error.
   - Add unit + boundary tests for MemoryBudget on 8 GB M2 (default cap and wired_limit_mb=6656), 16 GB, and 48 GB.
3. Create crates/major-metal-format (#![forbid(unsafe_code)]): checked ByteCursor, GGUF v3 reader, trellis_meta binder.
   - Add negative-space & proptest fuzz tests: truncated headers, u64 offset overflow, bad magic, missing trellis_rbs.
4. Create crates/major-metal-text (#![forbid(unsafe_code)]): GPT-4o pre-tokenizer, BPE encoder/decoder, Inkling chat/tool codec.
   - Verify token-for-token parity against llama-tokenize on code and markdown fixtures.
```

---

## Merge plan

1. Create `.specs/engine/specs/01-domain-model.md` and `.specs/engine/specs/02-gguf-and-tokenizer.md` from the `Proposed changes` blocks above.
2. Apply the `Detail pages` and `Scope summary` modifications to `.specs/engine/specs/00-overview.md` and bump its `**Date:**`.
3. Fold all eight `$defs` from `Type changes` into `.specs/engine/specs/canonical-types.schema.json`.
4. Update `.specs/engine/README.md` to list `01-domain-model.md` and `02-gguf-and-tokenizer.md`.
5. Flip this file's `**Status:**` to `Merged`, stamp `**Merged:** YYYY-MM-DD`, move it to `.specs/changes/merged/`, and update `.specs/README.md`.

---

## Assumptions and open questions

**Assumptions**

- All `Majorana-1` and `Majorana-1S` GGUFs preserve `trellis.weight_names` (`201` entries), `trellis.rot_in`, `trellis.rot_out`, and `output.trellis_*_{0,1,2}` naming.

**Decisions**

- *Separate format and text crates.* **Split `major-metal-format` and `major-metal-text` from `major-metal-runtime`.** Keeps binary parsers and BPE tables independently fuzzable and fast to recompile without pulling Metal or inference scheduler code.
- *Explicit `suggested_wired_limit_mb` error payload.* **Include actionable `sysctl` guidance in `BudgetError::ExceedsWiredCap`.** Gives `8 GB` Mac users an immediate, exact remedy when loading `Majorana-1` (`5.32 GiB`) against macOS's `5.33 GiB` default cap.

**Open questions**

- *Model integrity hash.* Should `ModelManifest` optionally compute and cache a fast BLAKE3 header/metadata fingerprint (first `64 MiB` + header) to detect swapped GGUF files against `.ikv` cartridges without hashing `5.7 GB` on every startup?
