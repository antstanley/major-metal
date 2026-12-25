# 02 — GGUF / Trellis Loader, Memory Budget, and Tokenizer

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** Implemented across core, format and text. The published Majorana-1S and Neutrino-2 files are covered by live tests. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md).

This page defines `major-metal-format`'s GGUF v3, trellis and `FV51MAC1` parsers, `major-metal-core`'s Apple Silicon `MemoryBudget` planner, and `major-metal-text`'s BPE tokenizer and Inkling and Neutrino-2 chat/tool codec.

---

## Responsibilities

1. Parse and validate GGUF v3 headers, KV metadata, tensor directory entries, and `trellis.*` tables, and the `FV51MAC1` container, from an immutable `&[u8]` slice in pure safe Rust (`#![forbid(unsafe_code)]`).
2. Validate GGUF v3 `general.alignment` as a positive multiple of eight, using `32` only when absent. Resolve tensor offsets relative to the aligned data section and validate absolute ranges against `file_size_bytes` with checked `u64` arithmetic.
3. Compute a deterministic `MemoryBudget` against `AppleSiliconDevice` before allocating Metal buffers, rejecting configurations that exceed safe wired headroom with actionable diagnostics.
4. Tokenize UTF-8 prompts and format Inkling and Neutrino-2 reasoning (`--effort`) and tool-call turns deterministically. GGUF vocabularies match `llama-tokenize` token-for-token. `tokenizer.json` follows the rules in Tokenizer sources.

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
| `FV51_HEADER_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum JSON header length |
| `FV51_ENTRIES_MAX` | `2048` | Maximum tensor entries in one file |
| `FV51_NAME_BYTES_MAX` | `96` | Maximum tensor name length |
| `FV51_DATA_OFFSET_BYTES` | `4_194_304` (`4 MiB`) | Fixed start of tensor data |
| `FV51_RATE_MIN` / `FV51_RATE_MAX` | `4` / `8` | Trellis bits per four-weight step |
| `FV51_CONVERTED_BYTES` | `1_703_936` | Size of the GPU buffer for controls whose stored order differs |
| `FV51_ORTHOGONALITY_MAX` | `1e-3` | Largest entry of `abs(QQᵀ - I)` for a mixing matrix |
| `TOKENIZER_JSON_BYTES_MAX` | `67_108_864` (`64 MiB`) | Maximum `tokenizer.json` size (the published file has 26,178,678 bytes) |

Reject duplicate keys, overlapping tensor payloads, unsupported byte order, zero or invalid dimensions and inconsistent block sizes before binding weights. Check array counts against remaining bytes and bound total allocation by the host budget. No cast to a host index precedes a checked conversion.

Select `trellis` only with complete metadata, exactly `201` named tensors and the required output groups and row scales. Validate each descriptor range, rotation divisibility, supported kind and `bit_rate_min <= bit_rate_max`. The `block_quant` family has no trellis descriptors. Validate vocabulary counts against the manifest and every control ID against the usable token range. Exclude padded IDs from output. Return a typed error on BPE bound exhaustion.

### FV51 container

`App::open` reads the first eight bytes of the mapped file. `FV51MAC1` and `FERMV510` select the `fv51` parser. Any other value selects the GGUF parser, which keeps its own errors.

`major-metal-format::fv51` parses the container from an immutable slice in safe Rust. All integers are little-endian.

| Bytes | Content |
|---|---|
| `0..8` | Magic `FV51MAC1` |
| `8..16` | `u64` header length `H`, `1..=FV51_HEADER_BYTES_MAX` |
| `16..16+H` | UTF-8 JSON header |
| up to `4 MiB` | Padding |
| `4 MiB..` | Tensor data |

The header is a JSON object. The loader reads the keys below and ignores all others. The parser accepts JSON of at most 128 nesting levels, which is the `serde_json` default.

| Key | Required value |
|---|---|
| `format` | `fermion_v51_mac_v1` |
| `config.model_type` | `inkling2_loop` |
| `config.text_config` | `hidden_size` 2304, `num_hidden_layers` 24, `vocab_size` 201024, `unpadded_vocab_size` 200058, `num_attention_heads` 24, `num_key_value_heads` 8, `head_dim` 128, `d_rel` 16, `rel_extent` 1024, `sconv_kernel_size` 4, `sliding_window_size` 1024, `n_layers_per_attn_res_block` 6, `n_routed_experts` 128, `num_experts_per_tok` 8, `intermediate_size` 1152, `final_logit_softcapping` 30, `mlp_gate_softcap` 4, `mlp_up_softcap` 25, `route_scale` 8, `log_scaling_n_floor` 8192, `log_scaling_alpha` 0.1, and `local_layer_ids` equal to every layer with `N % 6 != 5` |
| `config.text_config.loop_config` | `core_start` 6, `core_end` 18, `num_passes` 3, `gate_rank` 64 |
| `attn_bits` | Exactly 144 keys `LNN.{q,k,v,o,og,rel}`. Each value is `4`, except `5` for `k` and `v` in layers 6–17 |
| `head_meta` | `n4` 32768, `n3` 65536, `nt` 101696, `n0` 58 |
| `embed_meta` | `tail_r` 7, `q4_g` 128, `q3_g` 128 |
| `entries` | Array of `1..=FV51_ENTRIES_MAX` tensor entries (1149 in the published file) |

Each entry has `name`, `offset` (absolute), `nbytes`, `dtype` (`<f4`, `<f2`, `<u4`, `|u1` or `|i1`) and a row-major `shape`. All five fields are required. The loader rejects duplicate names, zero dimensions, ranks outside `1..=4`, a byte count that disagrees with dtype and shape, an offset that is below `4 MiB` or not a multiple of 16, overlapping ranges and ranges past the end of the file. Gaps between ranges are allowed.

The loader records each tensor with reversed dimensions, so that the contiguous dimension comes first as in GGUF. For the convolution kernels `[C,1,4]`, it also drops the middle dimension, which gives `[4,C]`. It then requires the exact set of tensors below, with exact shapes. `N` is the layer without padding, `NN` is the layer with two digits, and shapes are row-major.

| Source tensor | dtype and shape | Canonical name |
|---|---|---|
| `router_bias` | `f32 [24,128]` | row `N`, at byte offset `512·N` → `blk.N.exp_probs_b.bias` |
| `side.layers.N.input_layernorm.weight` (local) | `f32 [2304]` | `blk.N.attn_norm.weight` |
| `side.layers.N.{q,k,v}_input_layernorm.weight` (global) | `f32 [2304]` | `blk.N.attn_{q,k,v}_inp_norm.weight` |
| `side.layers.N.attention_input.query` (not layer 0) | `f32 [2304]` local, `[3,2304]` global | `blk.N.attn_res_query.weight` |
| `side.layers.N.mlp_input.query` | `f32 [2304]` | `blk.N.ffn_res_query.weight` |
| `side.layers.N.post_attention_layernorm.weight` | `f32 [2304]` | `blk.N.ffn_norm.weight` |
| `side.layers.N.post_{attention,mlp}_convolution.conv1d.weight` | `f32 [2304,1,4]` | `blk.N.{attn,ffn}_post_conv.weight` |
| `side.layers.N.self_attn.{k,v}_proj.sconv.conv1d.weight` (local) | `f32 [1024,1,4]` | `blk.N.attn_{k,v}_conv.weight` |
| `side.layers.N.self_attn.{k,v}_proj.sconv.static_weight` (global) | `f32 [4,1024]` | `blk.N.attn_{k,v}_conv.weight`, converted |
| `side.layers.N.self_attn.{k,v}_proj.sconv.weight_proj.weight` (global) | `f32 [32,2304]` | `blk.N.attn_{k,v}_conv_proj.weight` |
| `side.layers.N.self_attn.q_proj.norm.scale` | `f32 [24,128]` | `blk.N.attn_q_clip.weight` |
| `side.layers.N.self_attn.relative_position_bias.norm.scale` | `f32 [24,16]` | `blk.N.attn_rel_clip.weight` |
| `side.layers.N.self_attn.relative_position_bias.proj` | `f32 [16,1024]` | `blk.N.attn_rel_bias.weight`, converted |
| `side.layers.N.self_attn.sink_proj.weight` | `f32 [24,2304]` | `blk.N.attn_sink_proj.weight` |
| `side.layers.N.mlp.gate.weight` | `f16 [128,2304]` | `blk.N.ffn_gate_inp.weight` |
| `side.message_input.query` | `f32 [12,4,2304]` | matrix `N-6`, at byte offset `36,864·(N-6)` → `blk.N.loop_msg_query.weight`, `N` in `6..18` |
| `side.layers.N.{q,k,v,mlp}_message_gate.down_proj.weight` (`N` in `6..18`) | `f16 [64,4608]` | `blk.N.loop_{q,k,v,ffn}_ctrl_down.weight` |
| `side.layers.N.{q,k,v,mlp}_message_gate.{forget,message}_gate_proj.weight` (`N` in `6..18`) | `f16 [2304,64]` | `blk.N.loop_{q,k,v,ffn}_ctrl_{forget,gain}.weight` (`forget` → `forget`, `message` → `gain`) |
| `side.embed_tokens.embed_norm.weight`, `side.norm.weight`, `side.final_input.query` | `f32 [2304]` | `token_embd_norm`, `output_norm`, `output_res_query` (`.weight`) |

Local layers are those with `N % 6 != 5`; the others are global. Two kinds of tensor are stored in another order and are converted once at load into one `FV51_CONVERTED_BYTES` buffer. In row-major terms, `relative_position_bias.proj` is transposed to `[1024,16]`. `sconv.static_weight` is transposed to `[1024,4]` and its four taps are reversed, so that `out[c][t] = in[3-t][c]`. The local `conv1d` kernels already have this tap order (oldest input first) and are not converted.

The converted buffer holds 32 tensors in layer order: `attn_rel_bias` for each layer (65,536 bytes), and before it `attn_k_conv` and `attn_v_conv` in layers 5, 11, 17 and 23 (16,384 bytes each). The loader returns two directories. One holds offsets in the file, and the other holds offsets in the converted buffer.

Packed tensors keep their source names. Page 03 defines their contents.

| Source tensor | dtype and shape |
|---|---|
| `LNN.sg.{attn_in,o_in,gu,dn}`, `embed.sg`, `head.sg` | `f32 [2304]`, `[3072]`, `[2304]`, `[1152]`, `[2304]`, `[2304]` |
| `LNN.Q.{attn_in,o_in,gu,dn}`, `embed.Q`, `head.Q` | `f32 [9,9]`, except `o_in` `[3,3]` |
| `LNN.attn.{q,k,v,o,og,rel}.pay` / `.sc` | flat `u8 [rows·cols·bits/8]` / flat `f16 [rows·cols/group]`, with rows, columns and column group from page 03 |
| `LNN.attn.{q,o}.eora_A` / `.eora_B` (`NN` in `6..18`) | `f16 [out,32]` / `f16 [32,in]` |
| `LNN.moe.{gu,dn}_pay` / `LNN.moe.{gu,dn}_al` | flat `u8`, length from `meta` / `f16 [128,2304]` row scales |
| `LNN.moe.meta` | `u32 [128,4]`: `gu` rate, `dn` rate, `gu` byte offset, `dn` byte offset |
| `embed.{tier_of_tok,row_of_tok}` | `u8 [200058]`, `u32 [200058]` |
| `embed.{q4_q,q4_sc}` | `u8 [16384,1152]`, `f16 [16384,18]` |
| `embed.{q3_q,q3_sc}` | `u8 [32768,864]`, `f16 [32768,18]` |
| `embed.{tail_p,tail_al}` | `u8 [150848,4,126]`, `f16 [150848]` |
| `embed.t0_w` | `f32 [58,2304]` |
| `head.{t1_pay,t1_sc}`, `head.{t2_pay,t2_sc}` | 4-bit codes for `[32768,2304]`, 3-bit codes for `[65536,2304]`, flat arrays as for `attn` |
| `head.{t3_pay,t3_al}` | flat `u8 [58576896]` (trellis rate 8 for `[101696,2304]`), `f16 [101696]` row scales |
| `head.t0_w`, `head.inv_perm` | `f16 [58,2304]`, `u32 [200058]` |
| `exp_lut_i8`, `vocab_lut_i8` | `i8 [1024,4]` |

`exp_cb128k` and `vocab_cb128k` (`f16`) expand the two lookup tables. They may be present and are not read. Any other tensor name is an error.

The loader checks every value that a shader uses as an index or a selector:

- Each `moe.meta` rate is in `FV51_RATE_MIN..=FV51_RATE_MAX`. An expert payload has `2304 × 2304 × rate / 32` bytes for `gu` and `2304 × 1152 × rate / 32` bytes for `dn`. The payloads are contiguous in expert order, start at zero and exactly fill `gu_pay` and `dn_pay`.
- Each `tier_of_tok` value is `0..=3`, and each `row_of_tok` value is below the row count of its tier (`16384`, `32768`, `150848`, `58`).
- `inv_perm` is a permutation of `0..200058`.
- Every sign is `+1` or `-1`, and every mixing matrix `Q` satisfies `max|QQᵀ - I| <= FV51_ORTHOGONALITY_MAX`. A NaN fails both checks.

The loader does not scan the other floating-point values. As for GGUF, a non-finite value can only produce a non-finite result, not an invalid memory access.

| Condition | `major-metal-format::Error` |
|---|---|
| Server magic `FERMV510` | `Unsupported` |
| Header or tensor range past the end of the file | `Truncated` |
| Header length, entry count or name length outside its limit | `Limit` |
| Header is not UTF-8 JSON, or a value has the wrong JSON type | `Encoding` |
| Missing header key, entry field or required tensor | `Missing` |
| Other `format` value | `Version` |
| Wrong `config`, `attn_bits`, `head_meta` or `embed_meta` value, or an unknown tensor name | `Geometry` |
| Duplicate name / overlap / misplaced offset / arithmetic overflow | `Duplicate` / `Overlap` / `Alignment` / `Overflow` |
| Unknown or unexpected dtype | `Type` |
| Wrong shape, rank or byte count | `Shape` |
| Rate outside `FV51_RATE_MIN..=FV51_RATE_MAX` | `Rate` |
| Bad expert offset, tier, row, permutation, sign or mixing matrix | `Integrity` |

The CLI reports `Unsupported` as `invalid_format` with the message `This is the Neutrino-2 server file. Download neutrino-2-mac.weights instead.` This check comes before memory admission, so it does not depend on the file size.

### Tokenizer sources

A GGUF holds its own vocabulary. The `fv51` container does not. For `fv51`, `App::open` maps `tokenizer.json` from the parent directory of the path that the user gave. It does not resolve symbolic links first. A path without a directory part uses the current directory.

`Tokenizer::from_json` accepts a file of `1..=TOKENIZER_JSON_BYTES_MAX` bytes that meets all of these rules:

- `model.type` is `BPE`, and `model.dropout`, `model.unk_token`, `model.continuing_subword_prefix`, `model.end_of_word_suffix` and `normalizer` are null.
- `pre_tokenizer` is a `Sequence` of a `Split` with the exact GPT-4o expression (`behavior` `Isolated`, `invert` false) and a `ByteLevel` with `add_prefix_space` false and `use_regex` false.
- `model.vocab` and `added_tokens` together give each ID in `0..200058` exactly once, with no duplicate text. A token has `1..=BPE_TOKEN_BYTES_MAX` bytes.
- `added_tokens` holds exactly the tokens of the form `<|…|>`.
- `model.merges` has `1..=GGUF_ARRAY_ITEMS_MAX` entries, each a pair of strings or one string with a single space. Array order is merge rank.

The loader checks the file size before it reads the content. The parser deserializes into typed collections and stops at the first limit. It does not build a JSON value tree, because a hostile 64 MiB file could then exceed the 512 MiB host reservation. It releases the mapping after construction.

Control IDs come from literals: `<|begin_of_text|>` for BOS (the same token that the engine uses for a GGUF without a BOS key), `<|content_model_end_sampling|>` for EOS and end of turn, and `<|content_thinking|>` and `<|end_message|>` for the thinking span. The result passes through the same validation and merge table as the GGUF vocabulary.

`model.ignore_merges` is `true` in the published file. When it is true, a pre-tokenized piece that equals an ordinary vocabulary token encodes to that token before any merge. This matters: merges alone do not rebuild 337 of the tokens. For example, `kwargs` is one token. The GGUF path is unchanged.

A missing `tokenizer.json` is an `invalid_argument` error with the message `Place tokenizer.json in the same directory as the weights file.` Error messages do not contain local paths. Any other violation is an `invalid_text` error.

### Chat profiles

`ChatProfile` selects the published chat template. `Tokenizer::from_json` sets `neutrino2`. `Tokenizer::from_gguf` sets `inkling`.

| Rule | `inkling` | `neutrino2` |
|---|---|---|
| Effort levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) | `0`, `0.1`, `0.2`, `0.7`, `0.9`, `0.99` | `0`, `0.1`, `0.2`, `0.45`, `0.8`, `0.95` |
| Default effort | `high` | `medium` |
| No system turn | Nothing is added | Emit the default identity as a system frame after any tool declaration and before the effort frame |
| First system turn | Unchanged | If its text is blank after trimming, use the default identity. Otherwise, if it does not contain `neutrino` in any letter case, emit the default identity, `\n\n` and the original text in one frame. Otherwise, leave it unchanged |
| Effort `none` and the last turn is not from the assistant | Nothing is added | End the prompt with `<\|message_model\|><\|content_text\|>` so that the reply starts as answer text |

The default identity is `You are Neutrino-2, an AI assistant by Fermion Research.` Only the first system turn changes; later ones are emitted as written. Tool declarations, tool calls, replies and the position of the effort frame are the same in both profiles. The API still accepts only the `system`, `user`, `assistant` and `tool` roles with string content, so the template rules for `developer` and content arrays do not apply. The reply decoder already reads leading text tokens as answer text, so it needs no profile.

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

The `trellis` column also applies to `fv51`. For `fv51`, `params_bytes` includes `FV51_CONVERTED_BYTES` once, rounded up to whole pages.

Set `base_cap` to the nonzero wired override or the recommended working set. Reserve `MEM_OS_RESERVE_BYTES_MIN` and `MEM_METAL_RUNTIME_RESERVE_BYTES` from physical memory. The effective GPU cap is the lesser of (a) `base_cap` minus the runtime reserve and (b) the remaining physical memory minus all host-only reservations, including tokenizer tables, queues, RAM caches and I/O staging. Use checked `u64` arithmetic throughout. Reject underflow, overflow and invalid probe values.

Charge every physical allocation once, including page rounding. GPU-visible buffers count against the wired cap, including shared mappings. Count copied controls in `params_bytes`, model mappings in `weights_bytes`, all lanes, slab and indexes in `kv_and_index_bytes`, and transient GPU arenas in `prefill_scratch_bytes`. The sum must fit the effective cap. `headroom_bytes` equals the cap minus that sum. Repeat admission before growth, new lanes or changed reservations.

For example, `5.33 GiB` less `128 MiB` leaves about `5.21 GiB` before any tighter physical constraint. A `5.23 GiB` request fails. Return `BudgetError::ExceedsWiredCap { required_bytes, cap_bytes, suggested_wired_limit_mb }` before allocation. A suggestion is optional and only valid when the entire plan fits physical memory with reserves. Compute it by rounding the requirement plus runtime reserve up to whole MiB. Otherwise recommend a smaller workload. The engine never changes system settings.

---

## Flow

```text
Model path ─> major-metal-metal::open_mmap (page-aligned read-only)
                    │
                    v
         major-metal-format::parse_gguf(&[u8]) or parse_fv51(&[u8])
           1. Select by magic, then check the version, counts and limits
           2. Parse KV table or JSON header -> validate inkling2_loop invariants
           3. Parse tensor directory -> check u64 bounds & alignment
           4. Bind the validated trellis, block-quantized or fv51 family
                    │
                    v
         major-metal-core::MemoryBudget::plan(&device, &manifest, &cfg)
           5. Compute exact weights + params + KV + scratch bytes
           6. Reject deterministically if > effective_wired_cap_bytes
                    │
                    v
         major-metal-text::Tokenizer::from_gguf(&kv) or from_json(&[u8])
           7. Build hash-indexed vocab & merge rank table
           8. Expose encode / decode + chat/tool codec of the model's profile
```

---

## Implementation layout

```text
crates/major-metal-core/src/{lib.rs, ids.rs, units.rs, limits.rs, memory_budget.rs, ports.rs, error.rs}
crates/major-metal-format/src/{lib.rs, cursor.rs, gguf.rs, trellis_meta.rs, fv51.rs, fv51/layout.rs, error.rs}
crates/major-metal-text/src/{lib.rs, tokenizer.rs, tokenizer_json.rs, unicode_tables.rs, chat_codec.rs, error.rs}
```

---

## Assumptions and open questions

**Assumptions**
- The GGUF model profile uses little-endian GGUF v3. Alignment follows the [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The `fv51` profile uses the little-endian `FV51MAC1` container.
- `Majorana-1`, `Majorana-1S` and `Neutrino-2` share the `Inkling-2-Mini` GPT-4o byte-level BPE vocabulary and merges. The GGUF files embed them. Neutrino-2 supplies them in `tokenizer.json`.
- The publisher keeps the pinned Neutrino-2 revision available. A later revision with the same `format` value has the same layout.

**Decisions**
- *Slice decoder.* **Use checked slice access and little-endian conversion.** Truncated or hostile files return typed errors without pointer casts.
- *Upfront admission.* **Validate the whole workload before allocating GPU buffers.** This catches configurations where the weights fit but the runtime cannot reserve enough memory.

- *Native FV51 loading.* **Read the published container instead of converting it.** No existing family can hold these codes without loss or a much larger file.
- *Separate tokenizer file.* **Require `tokenizer.json` beside the weights.** Embedding a vocabulary would add a large file to the binary, and borrowing one from another model would hide a mismatch.
- *Whole-piece lookup.* **Follow `ignore_merges` for `tokenizer.json` only.** The published setting asks for it. Changing the GGUF path would alter existing token sequences and needs its own check.

**Open questions**
- *Whole-piece lookup for GGUF.* Should the GGUF path also match whole pieces before merges? The same 337 tokens are affected there, and `llama-tokenize` is the reference.
- *Unicode table generation.* Should `crates/major-metal-text/src/unicode_tables.rs` be generated from the Unicode Character Database via a checked-in pure-Rust `xtask` script so it remains 100% clean-room?
