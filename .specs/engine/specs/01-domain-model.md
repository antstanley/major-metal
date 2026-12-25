# 01 — Domain Model

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** Domain types, ports and lifecycle checks live in `major-metal-core`. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global conventions live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Wire and storage shapes are formalized in [`canonical-types.schema.json`](canonical-types.schema.json).

This page defines the core entities managed by `major-metal-core`, `major-metal-format`, and `major-metal-text`, their identifiers, relationships, lifecycles, and explicit domain limits.

---

## ID scheme

Persistent and runtime-tracked entities use `<prefix>_<uuid7>` matching the shared `Id` definition. The table covers this page. Other pages register additional prefixes beside their entities. Each entity kind owns a unique prefix. References use the target kind’s prefix.

| Prefix | Entity |
|---|---|
| `dev_` | `AppleSiliconDevice` |
| `bud_` | `MemoryBudget` |
| `mdl_` | `ModelManifest` |
| `tok_` | `TokenizerVocab` |
| `ses_` | `SessionState` |

---

## Entities

### `AppleSiliconDevice` (`dev_`)

Describes the probed macOS Apple Silicon GPU and unified-memory host limits returned by `SystemMemoryProbe`.

Carries:
- `id` — `dev_<uuid7>`
- `name` — non-empty Apple GPU model string (for example, `Apple M2`, `Apple M5 Pro`)
- `unified_memory_bytes` — total host unified memory (`Bytes`)
- `recommended_working_set_bytes` — `MTLDevice.recommendedMaxWorkingSetSize` (`Bytes`)
- `wired_limit_override_bytes` — value read from `sysctl iogpu.wired_limit_mb` converted to bytes (`0` when unset)
- `max_threadgroup_memory_bytes` — device per-threadgroup memory ceiling (`Bytes`, typically `32768`)
- `supports_metal4` — boolean indicating `MTLLanguageVersion::Version4_0` and neural-accelerator tensor ops availability
- `page_size_bytes` — probed virtual page size (`4096` or `16384` bytes)

### `MemoryBudget` (`bud_`)

Deterministic unified-memory reservation plan computed before GPU buffer allocation.

Carries:
- `id` — `bud_<uuid7>`
- `device_id` — `dev_<uuid7>` reference to `AppleSiliconDevice`
- `effective_wired_cap_bytes` — computed safe GPU ceiling (`Bytes`)
- `weights_bytes` — mapped model weight footprint (`Bytes`)
- `params_bytes` — resident F32/BF16 small control tensors (`Bytes`)
- `kv_and_index_bytes` — reserved KV cache plus sparse index or slab ceiling (`Bytes`)
- `prefill_scratch_bytes` — transient chunked-prefill activation arena (`Bytes`)
- `headroom_bytes` — remaining margin below `effective_wired_cap_bytes` (`Bytes`)
- `prefill_chunk_tokens` — configured chunk capacity (`32`, `64`, `128`, `256`, `512` or `1024`) selected by the sizing table

### `ModelManifest` (`mdl_`)

Validated, immutable description of a loaded `inkling2_loop` model file (GGUF v3 or `FV51MAC1`).

Carries:
- `id` — `mdl_<uuid7>`
- `file_path` — validated filesystem path (`NonEmptyString`)
- `file_size_bytes` — total file length (`Bytes`)
- `gguf_version` — always `3` for the GGUF families; absent for `fv51`
- `architecture` — must equal `inkling2_loop`
- `weight_family` — `trellis` (`Majorana-1` / `Majorana-1S`), `block_quant` (`Q4_K_M` / `Q6_K`) or `fv51` (`Neutrino-2`)
- `bits_per_weight` — effective average weight bit rate (for example, `1.716`, `1.500`, `4.850`). For `fv51`, file bytes × 8 / 26,070,742,528, the same formula as `block_quant` (`1.486` for the published file)
- `block_count` — physical layer count (`24`)
- `loop_start` / `loop_end` / `loop_count` — loop execution range (`6`, `18`, `3`, producing `48` layer executions)
- `embedding_dim` — hidden size (`2304`)
- `head_count` / `kv_head_count` / `head_dim` — attention geometry (`24`, `8`, `128`)
- `expert_count` / `expert_used_count` / `expert_ffn_dim` — MoE geometry (`128`, `8`, `1152`)
- `vocab_size_padded` / `vocab_size_unpadded` — vocabulary bounds (`201024`, `200058`)
- `trellis_tensors` — array of `TrellisTensorDesc` (`201` entries for `Majorana-1`/`1S`; empty for `block_quant` and `fv51`)
- `quant_tensors` — one or more `QuantTensorDesc` records for standard tensors, including floating-point controls. For `fv51`, these are the 510 `F32` and `F16` control tensors under their canonical names. Packed payloads are addressed through the tensor directory only.

### `TrellisTensorDesc` (embedded value object)

Bounds-checked metadata for one bitshift-trellis matrix or MoE expert tensor group in GGUF.

Carries:
- `weight_name` — logical tensor name from `trellis.weight_names` (for example, `blk.0.attn_q.weight`, `output.weight`)
- `rot_in` — input Hadamard block size (`256`, `384`, `768`, `3072`)
- `rot_out` — output Hadamard block size (`1`, `32`, `384`, `768`, `1024`, `3072`)
- `codes_offset_bytes` / `codes_bytes` — `I16` packed trellis code stream range (`u64`)
- `desc_offset_bytes` — `I32[8, N]` tile descriptor range (`u64`)
- `gamma_offset_bytes` / `signs_offset_bytes` / `scale_offset_bytes` — per-tile scale, sign-bit, and tensor-scale byte offsets (`u64`)
- `rbs_offset_bytes` — optional `F32` row-block scale offset for 3-group LM head (`u64`, `0` when absent)
- `kind` — trellis encoding kind (`hash = 0`, `nvfp4 = 2`, `vhash = 3`)
- `bit_rate_min` / `bit_rate_max` — minimum and maximum per-tile/per-expert integer bit rates across `desc_offset_bytes` (`1..=4`, `bit_rate_min <= bit_rate_max`)

### `QuantTensorDesc` (embedded value object)

Bounds-checked metadata for one non-trellis tensor (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`).

Carries:
- `name` — GGUF tensor name. An `fv51` control uses the GGUF name that it maps to.
- `ggml_type` — validated GGML dtype enum (`f32`, `f16`, `bf16`, `q4_k`, `q6_k`, `q8_0`, `q5_0`)
- `dims` — 1 to 4 positive `u64` dimensions
- `data_offset_bytes` — 64-bit byte offset relative to file start (`u64`). For a converted `fv51` control, this is the offset of its source tensor in the file.
- `byte_length` — exact checked payload size (`Bytes`)

### `TokenizerVocab` (`tok_`)

Immutable byte-level BPE vocabulary and merge table extracted from GGUF metadata or from `tokenizer.json`.

Carries:
- `id` — `tok_<uuid7>`
- `vocab_size` — total token count (`u32`)
- `bos_token_id` / `eos_token_id` / `eot_token_id` — control token IDs (`u32`)
- `think_start_token_id` / `think_end_token_id` — Inkling reasoning delimiter IDs (`u32`)
- `merge_count` — number of BPE merge rules (`u32`)
- `pre_tokenizer` — pre-tokenizer profile (`gpt4o_bpe`)

### `ChatTurn` (embedded value object)

Single structured turn in a chat or tool-use conversation.

Carries:
- `role` — `system`, `user`, `assistant`, or `tool`
- `content` — UTF-8 text payload
- `thinking` — optional reasoning trace string (assistant turns)
- `tool_calls` — optional assistant-only array of 1–128 function calls. Each has a unique string `id`, `type = function` and a `function` with a nonempty `name` and JSON-encoded `arguments` string.
- `tool_call_id` — required only for `tool` replies. It identifies an outstanding assistant call and may be answered once.

### `SessionState` (`ses_`)

Lifecycle state of a single interactive or batch inference sequence.

Carries:
- `id` — `ses_<uuid7>`
- `model_id` — `mdl_<uuid7>` reference to `ModelManifest`
- `phase` — `idle`, `prefilling`, `decoding`, `paused`, `closed`, or `failed`
- `context_tokens` — tokens currently materialized in KV cache (`Tokens`)
- `max_context_tokens` — hard ceiling for this session (`Tokens`)
- `turns` — ordered array of `ChatTurn`
- `created_at` — UTC `Timestamp`
- `error` — shared `ErrorEnvelope` present exactly when `phase = failed`

Session validation enforces `context_tokens <= max_context_tokens` and a positive maximum. Idle and closed sessions have zero materialized tokens. A reset clears the error, token count, turns and prior lane state before reuse.

---

## Relationships

```text
AppleSiliconDevice (1) ──< (0..*) MemoryBudget
ModelManifest      (1) ──  (1)    TokenizerVocab
ModelManifest      (1) ──< (0 or 201) TrellisTensorDesc
ModelManifest      (1) ──< (1..*) QuantTensorDesc
ModelManifest      (1) ──< (0..*) SessionState
SessionState       (1) ──< (0..*) ChatTurn
```

---

## Lifecycle / state machine

```text
idle or paused   --submit_prompt--> prefilling --prefill_done--> decoding
decoding         --eos, stop or token limit--> paused
prefilling or decoding --budget, I/O, GPU or memory error--> failed
paused or failed --reset--> idle
any live phase   --close, cancel and drain--> closed
```

- **`idle`**: session allocated with zero KV tokens; ready for initial prompt or `.ikv` mount.
- **`prefilling`**: chunked prompt ingestion advancing `context_tokens` in bounded `prefill_chunk_tokens` steps.
- **`decoding`**: token-by-token generation; transitions to `paused` on EOS, stop sequence, or `max_tokens`.
- **`paused`**: retains KV state for multi-turn continuation via `submit_prompt`, or `reset` back to `idle`.
- **`failed`** retains a typed `ErrorEnvelope` until `reset` or `close`.
- **`closed`**: all per-session KV and scratch slots released.

---

## Required query patterns

| Query | Access pattern |
|---|---|
| Resolve tensor byte range by name | `O(1)` hash lookup in `ModelManifest` map |
| Resolve trellis tensor by `(layer_idx, slot)` | `O(1)` fixed array index `[24]` |
| Encode UTF-8 string to `Vec<u32>` token IDs | Single-pass GPT-4o pre-tokenizer + bounded BPE merge loop |
| Compute `MemoryBudget` before allocation | Checked arithmetic over device, manifest and validated workload reservations |

---

## Assumptions and open questions

**Assumptions**
- A successful host probe supplies a supported page size and positive device limits.
- `inkling2_loop` layer geometry (`24` physical -> `48` executed, `40` SWA + `8` global) is invariant across `Majorana-1`, `Majorana-1S`, `Inkling-2-Mini Q4_K_M` and `Neutrino-2`.

**Decisions**
- *Typed ID prefixes.* **Five stable 3-letter prefixes (`dev_`, `bud_`, `mdl_`, `tok_`, `ses_`) paired with UUIDv7.** Prevents cross-entity ID swaps and provides time-ordered diagnostics.
- *Embedded descriptor value objects.* **`TrellisTensorDesc`, `QuantTensorDesc`, and `ChatTurn` carry no standalone IDs.** They are immutable sub-records owned by `ModelManifest` and `SessionState`.

**Open questions**
- (None at this stage.)
