# Change: Support Neutrino-2 (`fermion_v51_mac_v1` weights)

**Status:** Merged · **Date:** 2026-12-25 · **Merged:** 2026-12-25 · **Owner:** antstanley · **Target:** crates/*, shaders/, docs/

`major-metal` will load and run [Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/), Fermion Research's low-bit derivative of Inkling-2-Mini, directly from its published Apple silicon file `neutrino-2-mac.weights`. The model has the same `inkling2_loop` topology that the engine runs today, so the change adds a third weight family, `fv51`, below the existing scheduler: a container parser, six Metal kernels, a tokenizer loader for `tokenizer.json`, and the Neutrino-2 chat profile. Every existing command, KV mode, cartridge feature and server route will work with it, except `check`, which has no reference engine for this family.

---

## Motivation

Neutrino-2 packs the 26 B-parameter model into 4,841,920,896 bytes (about 1.49 bits per parameter). That is smaller than Majorana-1S, so it suits the 8 GB entry-level target. Its publisher ships no GGUF. The weights use a container, a rotation and a trellis codebook that the engine cannot read.

Conversion does not solve this. The `trellis` family has a different codebook and state layout, and re-quantizing to `Q4_K` would produce a file of about 17.5 GB. Reading the published file keeps the original numbers and the small footprint.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| [`00-overview.md`](../../engine/specs/00-overview.md) | Add Neutrino-2 to the problem statement, scope table and assumptions |
| [`01-domain-model.md`](../../engine/specs/01-domain-model.md) | Add the `fv51` weight family to `ModelManifest`, `QuantTensorDesc`, `TokenizerVocab` and the assumptions |
| [`02-gguf-and-tokenizer.md`](../../engine/specs/02-gguf-and-tokenizer.md) | Add the `FV51MAC1` container contract, `tokenizer.json` loader, limits and chat profiles |
| [`03-metal-trellis-runtime.md`](../../engine/specs/03-metal-trellis-runtime.md) | Add the FV51 weight mathematics, payload layouts and `shaders/fv51.metal` kernels |
| [`04-kv-sparse-and-ikv.md`](../../engine/specs/04-kv-sparse-and-ikv.md) | Define the source fingerprint for a model with a separate tokenizer file |
| [`06-cli-and-http-server.md`](../../engine/specs/06-cli-and-http-server.md) | Add the catalog entry, licence confirmation, effort default and `check` behaviour |
| [`canonical-types.schema.json`](../../engine/specs/canonical-types.schema.json) | Add `fv51` to three `weight_family` enums; make `gguf_version` conditional |
| [`engine/README.md`](../../engine/README.md) | Add the FV51 container to the description of page 02 |
| [`architecture-principles.md`](../../architecture-principles.md) | Widen the `major-metal-format` role; add the model files; record how the FV51 format was derived |
| [`development-guidelines.md`](../../development-guidelines.md) | Add `FV51MAC1` and `tokenizer.json` to the disk boundary, and the FV51 rate range to the GPU boundary |

User documentation changes in the same pull request: `README.md`, `docs/getting-started.md`, `docs/cli-reference.md`, `docs/config-reference.md`, `docs/server-and-api.md`, `docs/memory-and-cartridges.md` and `docs/validation.md`.

---

## Proposed changes

### `01-domain-model.md` → `ModelManifest` (Modify)

> Validated, immutable description of a loaded `inkling2_loop` model file (GGUF v3 or `FV51MAC1`).
>
> - `gguf_version` — always `3` for the GGUF families; absent for `fv51`
> - `weight_family` — `trellis` (`Majorana-1` / `Majorana-1S`), `block_quant` (`Q4_K_M` / `Q6_K`) or `fv51` (`Neutrino-2`)
> - `bits_per_weight` — for `fv51`, file bytes × 8 / 26,070,742,528, the same formula as `block_quant` (`1.486` for the published file)
> - `trellis_tensors` — array of `TrellisTensorDesc` (`201` entries for `Majorana-1`/`1S`; empty for `block_quant` and `fv51`)
> - `quant_tensors` — one or more `QuantTensorDesc` records for standard tensors, including floating-point controls. For `fv51`, these are the 510 `F32` and `F16` control tensors under their canonical names. Packed payloads are addressed through the tensor directory only.

### `01-domain-model.md` → `QuantTensorDesc` (Modify)

> Bounds-checked metadata for one non-trellis tensor (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`).
>
> - `name` — GGUF tensor name. An `fv51` control uses the GGUF name that it maps to.
> - `data_offset_bytes` — 64-bit byte offset relative to file start (`u64`). For a converted `fv51` control, this is the offset of its source tensor in the file.

### `01-domain-model.md` → `TokenizerVocab` (Modify)

> Immutable byte-level BPE vocabulary and merge table extracted from GGUF metadata or from `tokenizer.json`.

### `01-domain-model.md` → Assumptions and open questions (Modify)

> - `inkling2_loop` layer geometry (`24` physical -> `48` executed, `40` SWA + `8` global) is invariant across `Majorana-1`, `Majorana-1S`, `Inkling-2-Mini Q4_K_M` and `Neutrino-2`.

### `02-gguf-and-tokenizer.md` → Responsibilities (Modify)

> 1. Parse and validate GGUF v3 headers, KV metadata, tensor directory entries, and `trellis.*` tables, and the `FV51MAC1` container, from an immutable `&[u8]` slice in pure safe Rust (`#![forbid(unsafe_code)]`).
> 4. Tokenize UTF-8 prompts and format Inkling and Neutrino-2 reasoning (`--effort`) and tool-call turns deterministically. GGUF vocabularies match `llama-tokenize` token-for-token. `tokenizer.json` follows the rules in Tokenizer sources.

### `02-gguf-and-tokenizer.md` → Named limits (`major-metal-core::limits`) (Add)

> | Constant | Value | Domain bounded |
> |---|---|---|
> | `FV51_HEADER_BYTES_MAX` | `1_048_576` (`1 MiB`) | Maximum JSON header length |
> | `FV51_ENTRIES_MAX` | `2048` | Maximum tensor entries in one file |
> | `FV51_NAME_BYTES_MAX` | `96` | Maximum tensor name length |
> | `FV51_DATA_OFFSET_BYTES` | `4_194_304` (`4 MiB`) | Fixed start of tensor data |
> | `FV51_RATE_MIN` / `FV51_RATE_MAX` | `4` / `8` | Trellis bits per four-weight step |
> | `FV51_CONVERTED_BYTES` | `1_703_936` | Size of the GPU buffer for controls whose stored order differs |
> | `FV51_ORTHOGONALITY_MAX` | `1e-3` | Largest entry of `abs(QQᵀ - I)` for a mixing matrix |
> | `TOKENIZER_JSON_BYTES_MAX` | `67_108_864` (`64 MiB`) | Maximum `tokenizer.json` size (the published file has 26,178,678 bytes) |

### `02-gguf-and-tokenizer.md` → FV51 container (Add)

> `App::open` reads the first eight bytes of the mapped file. `FV51MAC1` and `FERMV510` select the `fv51` parser. Any other value selects the GGUF parser, which keeps its present errors.
>
> `major-metal-format::fv51` parses the container from an immutable slice in safe Rust. All integers are little-endian.
>
> | Bytes | Content |
> |---|---|
> | `0..8` | Magic `FV51MAC1` |
> | `8..16` | `u64` header length `H`, `1..=FV51_HEADER_BYTES_MAX` |
> | `16..16+H` | UTF-8 JSON header |
> | up to `4 MiB` | Padding |
> | `4 MiB..` | Tensor data |
>
> The header is a JSON object. The loader reads the keys below and ignores all others. The parser accepts JSON of at most 128 nesting levels, which is the `serde_json` default.
>
> | Key | Required value |
> |---|---|
> | `format` | `fermion_v51_mac_v1` |
> | `config.model_type` | `inkling2_loop` |
> | `config.text_config` | `hidden_size` 2304, `num_hidden_layers` 24, `vocab_size` 201024, `unpadded_vocab_size` 200058, `num_attention_heads` 24, `num_key_value_heads` 8, `head_dim` 128, `d_rel` 16, `rel_extent` 1024, `sconv_kernel_size` 4, `sliding_window_size` 1024, `n_layers_per_attn_res_block` 6, `n_routed_experts` 128, `num_experts_per_tok` 8, `intermediate_size` 1152, `final_logit_softcapping` 30, `mlp_gate_softcap` 4, `mlp_up_softcap` 25, `route_scale` 8, `log_scaling_n_floor` 8192, `log_scaling_alpha` 0.1, and `local_layer_ids` equal to every layer with `N % 6 != 5` |
> | `config.text_config.loop_config` | `core_start` 6, `core_end` 18, `num_passes` 3, `gate_rank` 64 |
> | `attn_bits` | Exactly 144 keys `LNN.{q,k,v,o,og,rel}`. Each value is `4`, except `5` for `k` and `v` in layers 6–17 |
> | `head_meta` | `n4` 32768, `n3` 65536, `nt` 101696, `n0` 58 |
> | `embed_meta` | `tail_r` 7, `q4_g` 128, `q3_g` 128 |
> | `entries` | Array of `1..=FV51_ENTRIES_MAX` tensor entries (1149 in the published file) |
>
> Each entry has `name`, `offset` (absolute), `nbytes`, `dtype` (`<f4`, `<f2`, `<u4`, `|u1` or `|i1`) and a row-major `shape`. All five fields are required. The loader rejects duplicate names, zero dimensions, ranks outside `1..=4`, a byte count that disagrees with dtype and shape, an offset that is below `4 MiB` or not a multiple of 16, overlapping ranges and ranges past the end of the file. Gaps between ranges are allowed.
>
> The loader records each tensor with reversed dimensions, so that the contiguous dimension comes first as in GGUF. For the convolution kernels `[C,1,4]`, it also drops the middle dimension, which gives `[4,C]`. It then requires the exact set of tensors below, with exact shapes. `N` is the layer without padding, `NN` is the layer with two digits, and shapes are row-major.
>
> | Source tensor | dtype and shape | Canonical name |
> |---|---|---|
> | `router_bias` | `f32 [24,128]` | row `N`, at byte offset `512·N` → `blk.N.exp_probs_b.bias` |
> | `side.layers.N.input_layernorm.weight` (local) | `f32 [2304]` | `blk.N.attn_norm.weight` |
> | `side.layers.N.{q,k,v}_input_layernorm.weight` (global) | `f32 [2304]` | `blk.N.attn_{q,k,v}_inp_norm.weight` |
> | `side.layers.N.attention_input.query` (not layer 0) | `f32 [2304]` local, `[3,2304]` global | `blk.N.attn_res_query.weight` |
> | `side.layers.N.mlp_input.query` | `f32 [2304]` | `blk.N.ffn_res_query.weight` |
> | `side.layers.N.post_attention_layernorm.weight` | `f32 [2304]` | `blk.N.ffn_norm.weight` |
> | `side.layers.N.post_{attention,mlp}_convolution.conv1d.weight` | `f32 [2304,1,4]` | `blk.N.{attn,ffn}_post_conv.weight` |
> | `side.layers.N.self_attn.{k,v}_proj.sconv.conv1d.weight` (local) | `f32 [1024,1,4]` | `blk.N.attn_{k,v}_conv.weight` |
> | `side.layers.N.self_attn.{k,v}_proj.sconv.static_weight` (global) | `f32 [4,1024]` | `blk.N.attn_{k,v}_conv.weight`, converted |
> | `side.layers.N.self_attn.{k,v}_proj.sconv.weight_proj.weight` (global) | `f32 [32,2304]` | `blk.N.attn_{k,v}_conv_proj.weight` |
> | `side.layers.N.self_attn.q_proj.norm.scale` | `f32 [24,128]` | `blk.N.attn_q_clip.weight` |
> | `side.layers.N.self_attn.relative_position_bias.norm.scale` | `f32 [24,16]` | `blk.N.attn_rel_clip.weight` |
> | `side.layers.N.self_attn.relative_position_bias.proj` | `f32 [16,1024]` | `blk.N.attn_rel_bias.weight`, converted |
> | `side.layers.N.self_attn.sink_proj.weight` | `f32 [24,2304]` | `blk.N.attn_sink_proj.weight` |
> | `side.layers.N.mlp.gate.weight` | `f16 [128,2304]` | `blk.N.ffn_gate_inp.weight` |
> | `side.message_input.query` | `f32 [12,4,2304]` | matrix `N-6`, at byte offset `36,864·(N-6)` → `blk.N.loop_msg_query.weight`, `N` in `6..18` |
> | `side.layers.N.{q,k,v,mlp}_message_gate.down_proj.weight` (`N` in `6..18`) | `f16 [64,4608]` | `blk.N.loop_{q,k,v,ffn}_ctrl_down.weight` |
> | `side.layers.N.{q,k,v,mlp}_message_gate.{forget,message}_gate_proj.weight` (`N` in `6..18`) | `f16 [2304,64]` | `blk.N.loop_{q,k,v,ffn}_ctrl_{forget,gain}.weight` (`forget` → `forget`, `message` → `gain`) |
> | `side.embed_tokens.embed_norm.weight`, `side.norm.weight`, `side.final_input.query` | `f32 [2304]` | `token_embd_norm`, `output_norm`, `output_res_query` (`.weight`) |
>
> Local layers are those with `N % 6 != 5`; the others are global. Two kinds of tensor are stored in another order and are converted once at load into one `FV51_CONVERTED_BYTES` buffer. In row-major terms, `relative_position_bias.proj` is transposed to `[1024,16]`. `sconv.static_weight` is transposed to `[1024,4]` and its four taps are reversed, so that `out[c][t] = in[3-t][c]`. The local `conv1d` kernels already have this tap order (oldest input first) and are not converted.
>
> The converted buffer holds 32 tensors in layer order: `attn_rel_bias` for each layer (65,536 bytes), and before it `attn_k_conv` and `attn_v_conv` in layers 5, 11, 17 and 23 (16,384 bytes each). The loader returns two directories. One holds offsets in the file, and the other holds offsets in the converted buffer.
>
> Packed tensors keep their source names. Page 03 defines their contents.
>
> | Source tensor | dtype and shape |
> |---|---|
> | `LNN.sg.{attn_in,o_in,gu,dn}`, `embed.sg`, `head.sg` | `f32 [2304]`, `[3072]`, `[2304]`, `[1152]`, `[2304]`, `[2304]` |
> | `LNN.Q.{attn_in,o_in,gu,dn}`, `embed.Q`, `head.Q` | `f32 [9,9]`, except `o_in` `[3,3]` |
> | `LNN.attn.{q,k,v,o,og,rel}.pay` / `.sc` | flat `u8 [rows·cols·bits/8]` / flat `f16 [rows·cols/group]`, with rows, columns and column group from page 03 |
> | `LNN.attn.{q,o}.eora_A` / `.eora_B` (`NN` in `6..18`) | `f16 [out,32]` / `f16 [32,in]` |
> | `LNN.moe.{gu,dn}_pay` / `LNN.moe.{gu,dn}_al` | flat `u8`, length from `meta` / `f16 [128,2304]` row scales |
> | `LNN.moe.meta` | `u32 [128,4]`: `gu` rate, `dn` rate, `gu` byte offset, `dn` byte offset |
> | `embed.{tier_of_tok,row_of_tok}` | `u8 [200058]`, `u32 [200058]` |
> | `embed.{q4_q,q4_sc}` | `u8 [16384,1152]`, `f16 [16384,18]` |
> | `embed.{q3_q,q3_sc}` | `u8 [32768,864]`, `f16 [32768,18]` |
> | `embed.{tail_p,tail_al}` | `u8 [150848,4,126]`, `f16 [150848]` |
> | `embed.t0_w` | `f32 [58,2304]` |
> | `head.{t1_pay,t1_sc}`, `head.{t2_pay,t2_sc}` | 4-bit codes for `[32768,2304]`, 3-bit codes for `[65536,2304]`, flat arrays as for `attn` |
> | `head.{t3_pay,t3_al}` | flat `u8 [58576896]` (trellis rate 8 for `[101696,2304]`), `f16 [101696]` row scales |
> | `head.t0_w`, `head.inv_perm` | `f16 [58,2304]`, `u32 [200058]` |
> | `exp_lut_i8`, `vocab_lut_i8` | `i8 [1024,4]` |
>
> `exp_cb128k` and `vocab_cb128k` (`f16`) expand the two lookup tables. They may be present and are not read. Any other tensor name is an error.
>
> The loader checks every value that a shader uses as an index or a selector:
>
> - Each `moe.meta` rate is in `FV51_RATE_MIN..=FV51_RATE_MAX`. An expert payload has `2304 × 2304 × rate / 32` bytes for `gu` and `2304 × 1152 × rate / 32` bytes for `dn`. The payloads are contiguous in expert order, start at zero and exactly fill `gu_pay` and `dn_pay`.
> - Each `tier_of_tok` value is `0..=3`, and each `row_of_tok` value is below the row count of its tier (`16384`, `32768`, `150848`, `58`).
> - `inv_perm` is a permutation of `0..200058`.
> - Every sign is `+1` or `-1`, and every mixing matrix `Q` satisfies `max|QQᵀ - I| <= FV51_ORTHOGONALITY_MAX`. A NaN fails both checks.
>
> The loader does not scan the other floating-point values. As for GGUF, a non-finite value can only produce a non-finite result, not an invalid memory access.
>
> | Condition | `major-metal-format::Error` |
> |---|---|
> | Server magic `FERMV510` | `Unsupported` (new variant) |
> | Header or tensor range past the end of the file | `Truncated` |
> | Header length, entry count or name length outside its limit | `Limit` |
> | Header is not UTF-8 JSON, or a value has the wrong JSON type | `Encoding` |
> | Missing header key, entry field or required tensor | `Missing` |
> | Other `format` value | `Version` |
> | Wrong `config`, `attn_bits`, `head_meta` or `embed_meta` value, or an unknown tensor name | `Geometry` |
> | Duplicate name / overlap / misplaced offset / arithmetic overflow | `Duplicate` / `Overlap` / `Alignment` / `Overflow` |
> | Unknown or unexpected dtype | `Type` |
> | Wrong shape, rank or byte count | `Shape` |
> | Rate outside `FV51_RATE_MIN..=FV51_RATE_MAX` | `Rate` |
> | Bad expert offset, tier, row, permutation, sign or mixing matrix | `Integrity` |
>
> The CLI reports `Unsupported` as `invalid_format` with the message `This is the Neutrino-2 server file. Download neutrino-2-mac.weights instead.` This check comes before memory admission, so it does not depend on the file size.

### `02-gguf-and-tokenizer.md` → Tokenizer sources (Add)

> A GGUF holds its own vocabulary. The `fv51` container does not. For `fv51`, `App::open` maps `tokenizer.json` from the parent directory of the path that the user gave. It does not resolve symbolic links first. A path without a directory part uses the current directory.
>
> `Tokenizer::from_json` accepts a file of `1..=TOKENIZER_JSON_BYTES_MAX` bytes that meets all of these rules:
>
> - `model.type` is `BPE`, and `model.dropout`, `model.unk_token`, `model.continuing_subword_prefix`, `model.end_of_word_suffix` and `normalizer` are null.
> - `pre_tokenizer` is a `Sequence` of a `Split` with the exact GPT-4o expression (`behavior` `Isolated`, `invert` false) and a `ByteLevel` with `add_prefix_space` false and `use_regex` false.
> - `model.vocab` and `added_tokens` together give each ID in `0..200058` exactly once, with no duplicate text. A token has `1..=BPE_TOKEN_BYTES_MAX` bytes.
> - `added_tokens` holds exactly the tokens of the form `<|…|>`.
> - `model.merges` has `1..=GGUF_ARRAY_ITEMS_MAX` entries, each a pair of strings or one string with a single space. Array order is merge rank.
>
> The loader checks the file size before it reads the content. The parser deserializes into typed collections and stops at the first limit. It does not build a JSON value tree, because a hostile 64 MiB file could then exceed the 512 MiB host reservation. It releases the mapping after construction.
>
> Control IDs come from literals: `<|begin_of_text|>` for BOS (the same token that the engine uses for a GGUF without a BOS key), `<|content_model_end_sampling|>` for EOS and end of turn, and `<|content_thinking|>` and `<|end_message|>` for the thinking span. The result passes through the same validation and merge table as the GGUF vocabulary.
>
> `model.ignore_merges` is `true` in the published file. When it is true, a pre-tokenized piece that equals an ordinary vocabulary token encodes to that token before any merge. This matters: merges alone do not rebuild 337 of the tokens. For example, `kwargs` is one token. The GGUF path is unchanged.
>
> A missing `tokenizer.json` is an `invalid_argument` error with the message `Place tokenizer.json in the same directory as the weights file.` Error messages do not contain local paths. Any other violation is an `invalid_text` error.

### `02-gguf-and-tokenizer.md` → Chat profiles (Add)

> `ChatProfile` selects the published chat template. `Tokenizer::from_json` sets `neutrino2`. `Tokenizer::from_gguf` sets `inkling`.
>
> | Rule | `inkling` | `neutrino2` |
> |---|---|---|
> | Effort levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) | `0`, `0.1`, `0.2`, `0.7`, `0.9`, `0.99` | `0`, `0.1`, `0.2`, `0.45`, `0.8`, `0.95` |
> | Default effort | `high` | `medium` |
> | No system turn | Nothing is added | Emit the default identity as a system frame after any tool declaration and before the effort frame |
> | First system turn | Unchanged | If its text is blank after trimming, use the default identity. Otherwise, if it does not contain `neutrino` in any letter case, emit the default identity, `\n\n` and the original text in one frame. Otherwise, leave it unchanged |
> | Effort `none` and the last turn is not from the assistant | Nothing is added | End the prompt with `<\|message_model\|><\|content_text\|>` so that the reply starts as answer text |
>
> The default identity is `You are Neutrino-2, an AI assistant by Fermion Research.` Only the first system turn changes; later ones are emitted as written. Tool declarations, tool calls, replies and the position of the effort frame are the same in both profiles. The API still accepts only the `system`, `user`, `assistant` and `tool` roles with string content, so the template rules for `developer` and content arrays do not apply. The reply decoder already reads leading text tokens as answer text, so it needs no profile.

### `02-gguf-and-tokenizer.md` → Flow and Implementation layout (Modify)

> - Step 1 checks the magic and selects `parse_gguf` or `fv51::parse`. Step 7 uses `Tokenizer::from_gguf` or `Tokenizer::from_json`.
> - `crates/major-metal-format/src/` gains `fv51.rs`.

### `02-gguf-and-tokenizer.md` → Assumptions and open questions (Modify)

> - The GGUF model profile uses little-endian GGUF v3. Alignment follows the [GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The `fv51` profile uses the little-endian `FV51MAC1` container.
> - `Majorana-1`, `Majorana-1S` and `Neutrino-2` share the `Inkling-2-Mini` GPT-4o byte-level BPE vocabulary and merges. The GGUF files embed them. Neutrino-2 supplies them in `tokenizer.json`.

### `03-metal-trellis-runtime.md` → Responsibilities (Modify)

> 3. Execute the `inkling2_loop` 24-physical / 48-executed forward pass (`L0..L5`, 3x `L6..L17` with low-rank loop controllers, `L18..L23`) for `trellis` (`Majorana-1`/`1S`), `block_quant` (`Q4_K_M`/`Q6_K`) and `fv51` (`Neutrino-2`) models.
> 5. Check exact greedy token agreement and bounded logit and KL differences against `SyzygyResearch/llama.cpp-mach` for trellis models and `llama.cpp` for block quantization. No reference engine is defined for `fv51`.

### `03-metal-trellis-runtime.md` → FV51 weights (Add)

> **Projection.** An `fv51` matrix `W` acts on rotated input: `y = Ŵx'`, with `x' = (Q ⊗ H_k)(s ∘ x)`. `s` is the sign vector, `H_k` is the orthonormal Sylvester Hadamard matrix and `Q` is an `n × n` orthogonal matrix, so `x'[a·k + j] = Σ_b Q[a,b] · (H_k (s ∘ x)[b·k..(b+1)·k])[j]`. `H_k[i,j] = (-1)^popcount(i & j) / √k`, and `Q` is stored row-major. There is no output rotation.
>
> | Rotation | `n × k` | Matrices |
> |---|---|---|
> | `attn_in` | `9 × 256` | `q` 3072, `k` 1024, `v` 1024, `og` (output gate) 3072, `rel` 384 rows |
> | `o_in` | `3 × 1024` | `o` 2304 rows |
> | `gu` | `9 × 256` | 128 experts, rows `0..1152` gate, `1152..2304` up |
> | `dn` | `9 × 128` | 128 experts, 2304 rows |
> | `embed`, `head` | `9 × 256` | embedding rows, output rows |
>
> The rows are in the same order as in the GGUF families, so the kernels after each projection do not change.
>
> **Low-rank correction.** In layers 6–17, `q` and `o` add `A(Bx)`, where `A` is `eora_A`, `B` is `eora_B` and `x` is the input before rotation. Two `F16` projections and `k_sum` compute this term.
>
> **Scalar codes.** A 3-, 4- or 5-bit code indexes an ascending symmetric table (code 0 is the most negative level), the Lloyd-Max quantizer levels for a unit normal distribution. The level is multiplied by an `f16` scale that is shared by one row and one column group.
>
> | Bits | Positive levels | Column group |
> |---|---|---|
> | 3 | `0.2451 0.7560 1.3439 2.1519` | 128 |
> | 4 | `0.1284 0.3880 0.6568 0.9423 1.2562 1.6180 2.0690 2.7326` | 128 |
> | 5 | `0.0659 0.1981 0.3314 0.4667 0.6049 0.7471 0.8946 1.0488 1.2118 1.3863 1.5762 1.7872 2.0287 2.3177 2.6911 3.2607` | 64 |
>
> Projection payloads are tiled by 32 rows. Tiles are in row order. Within a tile, chunks are in column order. Within a block, all 32 rows are stored in order. Scales are ordered by tile, then column group, then row: `scale[(tile · groups + group) · 32 + row]`.
>
> | Bits | Chunk | Bytes per row in each chunk |
> |---|---|---|
> | 4 | 32 columns, 512 bytes | 16 bytes of codes, low nibble first |
> | 5 | 64 columns, 1280 bytes | Two 512-byte blocks of 32 columns that hold the low nibbles, then 8 bytes per row of high bits, least significant bit first |
> | 3 | 128 columns, 1536 bytes | Two 512-byte blocks of 64 columns that hold the low two bits, least significant pair first, then 16 bytes per row of high bits, least significant bit first |
>
> Embedding codes are not tiled: 4-bit rows store the low nibble first, and 3-bit rows are one bit stream, least significant bit first. Their scales are row-major `[rows,18]`.
>
> **Trellis codes.** One step encodes four weights with `R` bits. A block of 576 weights is a cyclic bit stream of `144R` bits, most significant bit first. The 16-bit state `s` of step `t` (`0..144`) is the window of 16 bits that ends just before bit `R(t+1)`, modulo `144R`. The first bit of the window is the most significant bit of `s`. Row value = row scale × `w`:
>
> ```text
> h = s ^ (s >> 8);  h = h * 0x88b5 mod 2^16;  h ^= h >> 7;  h = h * 0xdb2d mod 2^16;  h ^= h >> 9
> w[d] = (-1)^bit(h, 10 + d) * lut[h & 1023][(d + (h >> 14)) & 3] / 36      d = 0..3
> ```
>
> `exp_lut_i8` serves the experts, and `vocab_lut_i8` serves the embedding tail and the output tail. The mixer constants are a public-domain 16-bit hash.
>
> Expert and output payloads are tiled by 32 rows and chunks of 64 columns. A chunk holds `R` 16-bit units for each row. They are split into parts of 8, 4, 2 and 1 units, one for each bit set in `R`, in that order. Each part is stored for all 32 rows before the next part. Parts of two or more units are little-endian `u32` words whose high half comes first in the stream. A one-unit part is a little-endian `u16`. Nine consecutive chunks of one row, joined in column order, form the bit stream of one 576-weight block. The embedding tail has `R = 7` and stores each 126-byte block as plain big-endian bytes.
>
> **Embedding.** `tier_of_tok` selects the table: `0` is 4-bit (`q4_*`), `1` is 3-bit (`q3_*`), `2` is trellis (`tail_*`) and `3` is plain (`t0_w`). `row_of_tok` selects the row. The first three hold rotated rows, so the embedding is `s ∘ (Qᵀ ⊗ H_256) row`. The plain `f32` row is used as stored.
>
> **Output.** Output rows are ordered as 4-bit `[0,32768)`, 3-bit `[32768,98304)`, trellis `[98304,200000)` and plain `f16` `[200000,200058)`. The plain rows use the input before rotation and run on the existing `F16` projection kernel. `inv_perm[token]` is the row of a token. `logit[token] = 30 · tanh(y[inv_perm[token]] / 30)`.

### `03-metal-trellis-runtime.md` → Clean-room MSL kernel inventory (`shaders/`) (Add)

> | Shader file | Kernel entry points | Purpose |
> |---|---|---|
> | `shaders/fv51.metal` | `k_fv51_rot`, `k_fv51_mm_b1`, `k_fv51_mm_tiled`, `k_fv51_moe`, `k_fv51_embed`, `k_fv51_gather` | Neutrino-2 input rotation, dense scalar and output-tail projection, routed trellis experts, tiered embedding, and output gather with softcap |
>
> In `k_fv51_mm_*` and `k_fv51_moe`, one SIMD group owns a tile of 32 output rows, and each lane owns one row. This matches the payload tiling, so a group reads one contiguous range. Each lane adds its columns in ascending order in FP32. The order does not depend on the batch, so a projection gives bit-identical results at every batch size.
>
> `k_fv51_mm_b1` serves one input row. `k_fv51_mm_tiled` decodes each weight once for up to eight input rows, and larger batches use more groups. They are separate pipelines, because one pipeline for both cases lowers the SIMD occupancy. `k_fv51_moe` decodes each routed slot on its own. Its rate can differ between experts.
>
> The eight `gu` slots of a token share one rotated input, so `fv51` does not dispatch `k_expand`. Each slot writes 1152 gate values and then 1152 up values, the input layout of `k_situ`. Each `dn` slot has its own rotated input.
>
> Low-rank and control matrices use `k_q4k_mm_dec` at every batch size. They never use `k_q4k_gemm_prefill`, because its half-precision inputs would make a 16-row tile differ from scalar execution.
>
> The kernels have one code path for the Metal 3 and Metal 4 tiers. An out-of-range token ID, expert ID, tier or row writes zero and reads nothing.

### `03-metal-trellis-runtime.md` → Execution flow and Implementation layout (Modify)

> - The embedding step reads `Embed (trellis, Q4_K or FV51)`. The projection step for `fv51` is `rot_in -> FV51`, with no `rot_out`. The output step reads `3-Group Trellis / Q6_K / FV51 LM Head`.
> - `crates/major-metal-runtime/src/` gains `fv51_ops.rs`, and `shaders/` gains `fv51.metal`.

### `02-gguf-and-tokenizer.md` → Unified-memory chunk sizing tiers (Modify)

> The `trellis` column also applies to `fv51`. For `fv51`, `params_bytes` includes `FV51_CONVERTED_BYTES` once, rounded up to whole pages.

### `04-kv-sparse-and-ikv.md` → Local IKV1 byte profile (Modify)

> | 344 | Layout tag `MMKV0001`, then the 32 raw bytes of the source fingerprint |
>
> The source fingerprint covers vocabulary, merges and weights. For a GGUF, it is the BLAKE3 digest of the full file. For `fv51`, it is the BLAKE3 digest of 83 bytes: the 18 ASCII bytes `major-metal/fv51/1` followed by one zero byte, the 32 raw BLAKE3 bytes of the weights file and the 32 raw BLAKE3 bytes of `tokenizer.json`. A cartridge therefore cannot be mounted with another vocabulary.

### `06-cli-and-http-server.md` → CLI subcommands (`CliSubcommand`) (Modify)

> | `chat` | Interactive multi-turn REPL preserving KV cache | `-m`, `-c`, `--kv4`, `--system`, `--hide-thinking`, `--effort` |
> | `check` | Numerical parity verifier against `llama.cpp-mach` / `llama.cpp` reference dumps (GGUF families only) | `-m`, `--ref`, `--max-kl` |

### `06-cli-and-http-server.md` → CLI subcommands (`CliSubcommand`) (Add)

> **Neutrino-2 in `init`.** The catalog lists Neutrino-2 as download `4`, after the unrestricted models, followed by the local file (`5`, the default) and settings (`6`) options. The entry pins these files from the Hugging Face repository `FermionResearch/Neutrino-2` at revision `8b242b071c7ff77d34a57c42deb4450d36ce7c27`:
>
> | File | Bytes | SHA-256 |
> |---|---:|---|
> | `tokenizer.json` | 26,178,678 | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
> | `neutrino-2-mac.weights` | 4,841,920,896 | `08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2` |
>
> - `init` stores both files in `models/Neutrino-2/`. It downloads and verifies them in the order shown, each through its own temporary file. It reuses a verified file and never overwrites a file that fails verification.
> - If a download fails, `init` keeps any file that it already verified, removes the directory if it is empty and leaves the config unchanged. The next run continues with the missing file.
> - The menu shows the sum of both sizes as the download size. The memory estimate uses the weights file and `FV51_CONVERTED_BYTES`.
> - `init` never marks a model with restricted terms as `Recommended`. The recommendation is the largest unrestricted model that fits.
> - Before it downloads a restricted model, `init` prints the licence summary and link and asks for confirmation. The default answer is no, which returns to the menu. This question comes after the over-budget question, if both apply. `init` skips it when both verified files already exist.
> - The local file option accepts a GGUF or `neutrino-2-mac.weights`. For a path that ends in `.weights`, `init` reminds the user to place `tokenizer.json` beside it if that file is absent.
>
> **Effort.** `chat --effort` and `/generate` use the default of the loaded chat profile when the caller sets no effort. `/v1/chat/completions` always uses that default. `run` without `--effort` still means raw continuation.
>
> **`check`.** After the command validates its flags, it reads only the magic of the model file. It rejects an `fv51` file with `invalid_argument` and the message `check has no reference engine for Neutrino-2.` It does this before it opens the reference file, loads the model or creates a Metal device.
>
> `/info` and `/v1/models` report `weight_family = "fv51"`.

### `architecture-principles.md` → What goes where, Workspace Layout and Crate roles (Modify)

> - The `major-metal-format` layer row, tree comment and role add the `FV51MAC1` container. The crate may use `serde_json` for its header.
> - The `major-metal-text` role adds the `tokenizer.json` loader and the Neutrino-2 chat profile. The crate may use `serde` for typed deserialization.

### `architecture-principles.md` → Clean-Room Licensing Boundary (Add)

> - The FV51 layout was derived from the published file and numerical comparison with the Apache-2.0 Inkling-2-Mini weights. No Fermion Research source or compiled package was read or run. The repository contains no Neutrino-2 weights, lookup tables or template text beyond the interface strings that the codec must emit. Tests generate their own lookup tables.

### `architecture-principles.md` → Assumptions and open questions (Modify)

> - Model files (`Majorana-1.gguf`, `Majorana-1-1.5bpw.gguf`, `Inkling-2-Mini-Q4_K_M.gguf`, and `neutrino-2-mac.weights` with its `tokenizer.json`) and optional `.ikv` cartridges reside on local APFS/NVMe storage.

### `development-guidelines.md` → Where to validate (Modify)

> | Disk / `mmap` GGUF, `FV51MAC1`, `IKV1`, `IRX1` read | Magic, format version, alignment, range overlap, checked offsets and format-specific integrity fields | Validate every read using checked slices in `major-metal-format`, including files produced locally |
> | Disk `tokenizer.json` read | File size, entry counts, token length, contiguous IDs and the exact pre-tokenizer | Validate while deserializing into typed collections in `major-metal-text` |
> | Core → GPU kernel arguments | Non-zero dimensions, tile bounds, valid quant/trellis bit-rate tags (`R in 1..=4`, or `4..=8` per four-weight step for `fv51`) | Compile-time struct size assertions (`size_of::<Args>()`) paired with runtime precondition checks before dispatch |

### `engine/README.md` → Engine Spec Set, page 02 row (Modify)

> GGUF v3 / trellis and `FV51MAC1` loaders, `MemoryBudget` planner, BPE tokenizer and Inkling and Neutrino-2 chat/tool codec

### `00-overview.md` → Problem, Scope summary and Assumptions (Modify)

> - **Problem.** The specifications cover Syzygy Research Majorana-1 (`1.716 bpw`), Majorana-1S (`1.500 bpw`), Thinking Machines Inkling 2 Mini (`inkling2_loop`, `Q4_K_M`) and Fermion Research Neutrino-2 (`fermion_v51_mac_v1`, `1.486 bpw`, text only).
> - **Scope summary.** Add a row: `Neutrino-2 (fv51) loader, kernels, tokenizer and chat profile`, with the tested hardware as its state and links to pages 02 and 03.
> - **Assumptions.** The `4.51 GiB` `fv51` model is also a planning input. Neutrino-2 weights are under the Fermion Community License 1.1, which is separate from the licence of this repository. The NVIDIA file (`neutrino-2-server.weights`) and the speculative draft head are out of scope.

---

## Type changes

```json
{
  "$comment": "Fragment for 2026-12-25-add_neutrino_2_support. Folds into engine canonical-types.schema.json on merge. Objects merge by key; arrays and scalar values replace the existing value. allOf is new. The existing if/then/else of ModelManifest stays unchanged and already requires an empty trellis_tensors for fv51.",
  "$defs": {
    "ModelManifest": {
      "required": [
        "id", "file_path", "file_size_bytes", "architecture", "weight_family",
        "bits_per_weight", "block_count", "loop_start", "loop_end", "loop_count",
        "embedding_dim", "head_count", "kv_head_count", "head_dim", "expert_count",
        "expert_used_count", "expert_ffn_dim", "vocab_size_padded",
        "vocab_size_unpadded", "trellis_tensors", "quant_tensors"
      ],
      "properties": {
        "weight_family": { "type": "string", "enum": ["trellis", "block_quant", "fv51"] }
      },
      "allOf": [
        {
          "if": { "properties": { "weight_family": { "const": "fv51" } } },
          "then": { "not": { "required": ["gguf_version"] } },
          "else": { "required": ["gguf_version"] }
        }
      ]
    },
    "ServerInfo": {
      "properties": { "weight_family": { "enum": ["trellis", "block_quant", "fv51"] } }
    },
    "ModelList": {
      "properties": {
        "data": {
          "items": {
            "properties": { "weight_family": { "enum": ["trellis", "block_quant", "fv51"] } }
          }
        }
      }
    }
  }
}
```

---

## Implementation notes

1. **Core.** Add `WeightFamily::Fv51` (`crates/major-metal-core/src/model.rs:6`), the limits, the chunk tier (`memory_budget.rs:151`) and the kernel signatures (`Args::signature` in `abi.rs`). Compute every footprint with `u64` arithmetic. Extend the family loop in `tests/invariants.rs:64`.
2. **Format.** Add `fv51.rs` and `Error::Unsupported` (`lib.rs`), and add `serde_json` to the crate manifest. Return `Fv51 { manifest, directory, converted, bytes }`, where `bytes` is the borrowed input slice. Return a second directory for the converted buffer. Make `validate_controls` (`gguf.rs`) visible to the crate and run it on the canonical names, including converted ones.
3. **Text.** Add `Tokenizer::from_json`, `ChatProfile` and `Tokenizer::default_effort` (`chat_codec.rs`, `tokenizer.rs`), and add `serde` to the crate manifest. `TokenizerData` borrows its strings, so `from_json` needs owned merge strings that live until the merge table is built. Make `Effort::level` depend on the profile and remove `Default` from `Effort`. Its callers are `handlers.rs:282`, `handlers.rs:307` and the `default_value` of `chat --effort` in `cli.rs`, which becomes an `Option`.
4. **Runtime.** Add a bind path for `fv51` beside `Weights::bind` (`compute.rs`). The present provenance check uses a token borrowed from the GGUF. For `fv51`, check that `bytes` is exactly the mapped slice. Copy the converted controls into one shared buffer, and make `Weights::tensor` choose the handle and the bound by region. Add `ProjWeight::Fv51` and `fv51_ops.rs`.
   - Extend the family matches at `compute.rs:78`, `engine.rs:287`, `engine.rs:322`, `prefill.rs:476`, `q4k_ops.rs:120` and `parity.rs:85`. `check_dump` returns `Error::Reference` for `fv51`.
   - Replace the two-way expansion choice at `engine.rs:219` and `prefill.rs:375` with an exhaustive family match that skips `k_expand` for `fv51`.
   - Make `quant_resolved` (`q4k_ops.rs`) skip the `k_q4k_gemm_prefill` branch for `fv51`. The loop controllers, router, sink and convolution projections all pass through it.
5. **Metal.** Add `shaders/fv51.metal` to `SOURCE` and the kernels to `KERNELS` (`compiler.rs`).
6. **CLI, loading.** Detect the container by magic in `load.rs` before the first `MemoryBudget::admit` call, which now assumes `WeightFamily::Trellis` (`load.rs:55`). Add `FV51_CONVERTED_BYTES` to `params_bytes` there and in the `init` estimates. Hash `tokenizer.json` while it is mapped and keep the digest in `Weights`. Use one fingerprint helper in `Weights::fingerprint` and `Setup::prepare` (`pool.rs`), whose `model: &[u8]` parameter becomes a function that returns the fingerprint. Extend `telemetry.rs:8` and `family()` (`http.rs:229`). Make `check` (`main.rs`) test the magic before it opens the reference.
7. **CLI, `init`.** Give `Model` (`init/catalog.rs`) a list of files, a subdirectory and an optional licence notice. `rposition` over all models no longer gives the recommendation, and the "Smallest first" comment and its test apply only to the unrestricted models. Change `install` (`init/download.rs`) to handle each file. Update the menu, the prompt and its GGUF wording (`init.rs`).
8. **Packaging test.** Update `scripts/test-install.py`. Scripted menu answers `4` and `5` become `5` and `6`. The `curl` stub must also match `tokenizer.json` and `*.weights`. Extend `test_corrupt_models_never_replace_config` with Neutrino-2, including the licence answer and the check that `models/` is empty.
9. **Docs.** Update the pages listed above. State near the model entry that Neutrino-2 is licensed separately, who may use it without a commercial licence, and "Powered by Neutrino, Fermion Research". Take this text from the licence file at the pinned revision. Record both effort tables and defaults, the `tokenizer.json` requirement, and the new menu numbers.

**Tests.**

| Level | Coverage |
|---|---|
| Format unit tests | A generated minimal container and one negative case for each row of the error table and each value check, plus a truncation property test. The converted buffer matches a hand-written transpose and tap reversal |
| Text unit tests | `from_json` acceptance and each rejection, including a deeply nested and an oversized file; whole-piece lookup with `ignore_merges` true and false; golden token sequences for both profiles, covering no system turn, a blank one, one with and one without `NEUTRINO`, two system turns, tools, and effort `none` with each kind of last turn |
| ABI unit tests | Footprints at, below and above each bound |
| GPU vectors | Each `k_fv51_*` kernel against an FP64 Rust reference: scalar widths, rates 4–8, block wrap-around, all embedding tiers, repeated experts, invalid IDs, and bit-identical dense projections for batches of 1, 2, 8, 9 and 16. Low-rank and control projections are also bit-identical at 16 rows |
| CLI tests | Menu numbering, licence refusal, recommendation never on Neutrino-2, two-file verification and resume, missing `tokenizer.json`, server-file message, `check` rejection with an absent reference file, cartridge rejection after a `tokenizer.json` change |
| Live tests (`#[ignore]`) | Published file parses; `from_json` gives the vocabulary and merges of the Majorana-1S GGUF; 16-row prefill and scalar decoding give the same greedy tokens and logits within 0.05; a fixed public-domain passage of at least 512 tokens, scored with the same KV mode, has a mean negative log-likelihood within 0.15 nats per token of Majorana-1S; greedy answers to at least five factual questions listed in the test |

**Acceptance.** The repository checks pass. The live tests pass on the 8 GB M2 with `--kv4 -c 4096`. The trellis scale question below is closed. `docs/validation.md` records the measured likelihood and speed.

---

## Merge plan

1. Apply each block in `Proposed changes` to its canonical page and set that page's date to the merge date.
2. Fold the `Type changes` fragment into the engine schema.
3. Set this file's status to `Merged`, add the merge date and move it to `.specs/changes/merged/`.
4. Update the `Change Specs` section of `.specs/README.md`.

The implementing pull request performs the merge, because repository policy requires canonical pages to change with the code.

---

## Assumptions and open questions

**Assumptions**

- The Hugging Face API reports both sizes and SHA-256 values for the pinned revision, and the licence summary follows `LICENSE.md` at that revision. This was checked on 2026-12-25.
- The publisher keeps revision `8b242b071c7ff77d34a57c42deb4450d36ce7c27` available. A later revision with the same `format` value has the same layout.
- `tokenizer.json` matches the Majorana-1S GGUF vocabulary and merges entry for entry. This was checked on the downloaded files.

**Decisions**

- *Native loading.* **Read the published container instead of converting it.** No existing family can hold these codes without loss or a much larger file.
- *Separate tokenizer file.* **Require `tokenizer.json` beside the weights.** Embedding a vocabulary would add a large file to the binary, and borrowing one from another model would hide a mismatch.
- *Whole-piece lookup.* **Follow `ignore_merges` for `tokenizer.json` only.** The published setting asks for it. Changing the GGUF path would alter existing token sequences and needs its own check.
- *FP32 projections.* **Share decoded weights across rows in FP32 instead of adding half-precision tile kernels.** Batch and scalar execution then agree exactly.
- *Expert slots.* **Decode each slot, without grouping equal experts first.** On the M2, a version that elected one group for each expert was slower with realistic routing, because few of the 128 slots in a tile share an expert.
- *Lookup tables.* **Read them from the user's file.** They are part of the licensed materials.
- *Menu position.* **List Neutrino-2 last and never recommend it automatically.** Its licence limits commercial use, so the user must choose it knowingly.
- *Catalog context.* **Keep the engine context limit.** The publisher states support for 131,072 tokens, while the file header declares 1,048,576. The documentation gives the tested value.

**Open questions**

- *Trellis scale constant.* Is the divisor 36 right for the experts and the output tail? It reproduces the embedding tail: the fitted gain is 1.0000 with a row spread below 0.0002. For the other two, the codes were fitted with feedback, so a comparison with the base weights cannot settle it. The mean best-fit gain is 0.78–0.95 for the experts, rising with the rate, and 0.89 for the output tail. The main alternative is a divisor that gives each table unit RMS: 37.00 for `exp_lut_i8` and 36.13 for `vocab_lut_i8`. A likelihood sweep over 35 to 38 was run on 2026-12-25. It cannot separate 36 from 37: the change to 37 lowers the expert score by 0.005 nats on one text, and the same relative change moves Majorana-1S, whose scale is known, by 0.014 to 0.019 nats in either direction. The implementation keeps 36, and page 03 carries the question forward.
- *Whole-piece lookup for GGUF.* Should the GGUF path also match whole pieces before merges? The same 337 tokens are affected there, and `llama-tokenize` is the reference.
- *Independent logits.* Which independent reference can provide logits for a `check` gate on this family?
- *Draft head.* Should `Neutrino-2-Draft` be covered with DSpark in a later change?
