# Change: Metal 3 & Metal 4 Compute Adapter, Bitshift-Trellis & Inkling Runtime, and Parity Harness

**Status:** Merged · **Date:** 2026-12-14 · **Merged:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

**Merge note:** Merged into the canonical engine pages ahead of implementation by owner decision. No code has shipped. The `Scope summary` replacement rows that read "Implemented in …" and the global-page blocks that remove "absent from this branch" statements were not applied; they take effect when the code lands. The `development-guidelines.md` → Limits and bounds block was applied.

Introduce the isolated `major-metal-metal` GPU adapter (`objc2-metal`, zero-copy page-aligned `mmap`, runtime MSL compilation), the dual Metal 3 (`simdgroup_matrix`) and Metal 4 (`matmul2d` neural accelerator) bitshift-trellis and `Q4_K`/`Q6_K` compute kernels, the `inkling2_loop` 24-to-48 looped hybrid MoE forward scheduler, multi-lane continuous batching, LoopCD, token sampler, and numerical parity verification (`03-metal-trellis-runtime.md`).

---

## Motivation

`Majorana-1` (`1.716 bpw`) and `Majorana-1S` (`1.500 bpw`) cut active decode weight traffic by `2.82x` versus `Q4_K_M` (`~0.73 GB/token` vs. `~2.06 GB/token`), making memory-bandwidth-limited Apple Silicon laptops (`100 GB/s` M2 through `546 GB/s` M4/M5 Max) ideal targets. Achieving full hardware utilization requires hand-fused Metal kernels for Paley/Walsh-Hadamard rotations (`FWHT-256`), variable-rate 12-bit state-transition trellis tile decode, dynamic MoE expert batching, and the 3-group LM head with row-block scales (`rbs`).

Unlike `erisinky` (which mandates Metal 4 / M5) and `inky-lambda` (which targets NVIDIA CUDA), `major-metal` must run every kernel on Metal 3 (`M1`–`M4`) while transparently upgrading prefill GEMMs and FlashAttention to Metal 4 neural accelerators on `M5+`, with all `unsafe` Objective-C and `mmap` operations strictly quarantined inside `major-metal-metal`.

---

## Affected spec pages

| Canonical page | Nature of change |
|---|---|
| Adds `.specs/engine/specs/03-metal-trellis-runtime.md` | Create Metal adapter, MSL kernel suite, `inkling2_loop` execution schedule, continuous batching, sampler, and parity harness spec |
| [`.specs/engine/specs/00-overview.md`](../../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `03-metal-trellis-runtime.md` |
| [`.specs/architecture-principles.md`](../../architecture-principles.md) | Remove the GPU adapter from the components listed as absent from the branch |
| [`.specs/development-guidelines.md`](../../development-guidelines.md) | Remove shaders from the artifacts listed as absent from the branch |
| [`.specs/engine/specs/canonical-types.schema.json`](../../engine/specs/canonical-types.schema.json) | Add `$defs` for `MetalCapabilityTier`, `KernelDispatchPlan`, `SamplingParams`, `PrefillStats`, `DecodeStepStats`, `ParityReport` |

---

## Proposed changes

Merge after the domain, GGUF and tokenizer proposal (pages 01–02). Paths for new pages are relative to `.specs/engine/specs/`. Links below resolve from this proposal until the merge step rebases them.

### `.specs/engine/specs/03-metal-trellis-runtime.md` (Add — New Page)

> # 03 — Metal 3 / Metal 4 Runtime and Bitshift-Trellis Kernels
>
> **Status:** Draft · **Date:** 2026-12-14 · **Owner:** antstanley · **Scope:** crates/*
>
> **Read first:** Global unsafe quarantine, Metal tiering, and Tiger Style MSL rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in `01-domain-model.md`.
>
> This page defines the `major-metal-metal` GPU adapter, the MSL shader suite for bitshift-trellis and `Q4_K`/`Q6_K` weights, the `inkling2_loop` 48-layer forward schedule in `major-metal-runtime`, multi-lane continuous batching, sampling, and the reference parity harness.
>
> ---
>
> ## Responsibilities
>
> 1. Wrap `objc2-metal` (`MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, `MTLComputePipelineState`, `MTLBuffer`) and page-aligned `mmap` zero-copy weight buffers behind safe RAII handles in `major-metal-metal`.
> 2. Compile embedded MSL source files at runtime via `newLibraryWithSource` using `MTLLanguageVersion::Version3_1` / `3_2` (Metal 3) or `Version4_0` with `-DMAJOR_METAL_V4` (Metal 4 on `M5+`).
> 3. Execute the `inkling2_loop` 24-physical / 48-executed forward pass (`L0..L5`, 3x `L6..L17` with low-rank loop controllers, `L18..L23`) for both `trellis` (`Majorana-1`/`1S`) and `block_quant` (`Q4_K_M`/`Q6_K`) models.
> 4. Allow up to two ordered greedy decode command buffers in flight when all inputs are resident and GPU-side dependencies are satisfied. Support `1..=16` concurrent lanes. Host sampling, cancellation and cold-page I/O require explicit completion points.
> 5. Check exact greedy token agreement and bounded logit and KL differences against `SyzygyResearch/llama.cpp-mach` for trellis models and `llama.cpp` for block quantization.
>
> This component does **not** own: GGUF parsing (`02-gguf-and-tokenizer.md`), `WHT-KV4` / sparse indexing / `.ikv` cartridges (`04-kv-sparse-and-ikv.md`), or HTTP serving (`06-cli-and-http-server.md`).
>
> ---
>
> ## Contract and limits
>
> ### Named limits (`major-metal-core::limits`)
>
> | Constant | Value | Domain bounded |
> |---|---|---|
> | `METAL_THREADGROUP_BYTES_MAX` | `32_768` (`32 KiB`) | Engine ceiling for static plus dynamic threadgroup memory |
> | `METAL_BUFFER_BINDINGS_MAX` | `31` | Maximum direct buffer slots per dispatch |
> | `METAL_INFLIGHT_CMDBUFS_MAX` | `2` | Maximum pipelined greedy decode command buffers in flight |
> | `BATCH_LANES_MAX` | `16` | Maximum concurrent continuous-batching decode lanes |
> | `MOE_TILE_SIMT_THRESHOLD` | `16` | Token-tile cutoff dispatching `k_trellis_mm_moe_simt` (`< 16`) vs. tiled GEMM (`>= 16`) |
> | `FWHT_SIMD_RADIX` | `32` | First 5 Hadamard butterfly stages executed register-only via `simd_shuffle_xor` |
> | `SAMPLER_TOP_K_MAX` | `1024` | Maximum nonzero top-k request. A disabled filter uses the bounded unpadded vocabulary. |
> | `LOOPCD_OMEGA_MIN` / `MAX` | `0.0` / `2.0` | Valid LoopCD contrastive decoding weight range |
> | `PARITY_MAX_LOGIT_DIFF_F32` | `0.05` | Maximum tolerated logit delta on short prefill parity tests |
> | `PARITY_MAX_KL_DIVERGENCE` | `0.01` | Maximum tolerated KL divergence on reference parity dumps |
>
> ### `ComputeBackend` port (`major-metal-core::ports`)
>
> ```rust
> pub trait ComputeBackend: Send + Sync {
>     fn capability_tier(&self) -> MetalCapabilityTier;
>     fn alloc_shared(&self, len: Bytes) -> Result<BufferHandle, BackendError>;
>     fn write_shared(&self, dst: &BufferHandle, offset: Bytes, src: &[u8])
>         -> Result<(), BackendError>;
>     fn read_shared(&self, src: &BufferHandle, offset: Bytes, dst: &mut [u8])
>         -> Result<(), BackendError>;
>     fn wrap_mmap_nocopy(&self, file: std::sync::Arc<dyn MappedFile>)
>         -> Result<BufferHandle, BackendError>;
>     fn begin_command_batch(&self) -> Result<CommandBatchId, BackendError>;
>     fn encode_dispatch(
>         &self, batch: CommandBatchId, plan: &KernelDispatchPlan,
>         bindings: &[BufferBinding],
>     ) -> Result<(), BackendError>;
>     fn encode_barrier(&self, batch: CommandBatchId) -> Result<(), BackendError>;
>     fn commit_async(&self, batch: CommandBatchId) -> Result<(), BackendError>;
>     fn wait_batch(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
>     fn commit_and_wait(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
>     fn discard_uncommitted(&self, batch: CommandBatchId) -> Result<(), BackendError>;
> }
>
> pub struct BufferBinding {
>     pub handle: BufferHandle,
>     pub offset_bytes: Bytes,
>     pub extent_bytes: Bytes,
> }
> ```
>
> `BufferBinding` is a transient Rust argument. Its slice position identifies the direct buffer slot, including any uniform buffer. Only the count belongs to the serializable plan. The host validates each dispatch before encoding and returns `BackendError` on failure.
>
> 1. Verify the kernel signature, slot count, access rights and alignment. Reject unknown or stale handles and any write to a read-only weight mapping.
> 2. Require `bindings.len() == plan.buffer_binding_count`. Each nonempty range covers the kernel's checked access footprint and ends at or before the logical buffer length using checked addition.
> 3. Check nonzero grid axes separately from per-axis and product limits on the threadgroup. Check the sum of static and dynamic memory against both the named cap and the device. Guard partial tiles without diverging around barriers.
>
> Only adapter-owned immutable mappings with verified page-aligned spans, stable backing and lifetime guarantees qualify for no-copy use. Validate the actual backing in the adapter. An arbitrary safe `MappedFile` implementation cannot establish those guarantees. Use a budgeted copy or a typed error for unsupported mappings. Page rounding never extends the logical readable range.
>
> Use `write_shared` for input tokens and uniforms and `read_shared` for CPU sampling and telemetry. Each method checks handle ownership, access permissions and the entire byte range with checked arithmetic. Serialize CPU access against GPU use. Reject a conflicting in-flight access. Neither method exposes a raw pointer or an outstanding host borrow.
>
> A buffer handle retains its mapping. An encoded batch retains each bound handle until discarded before submission or drained to completion, including on cancellation and failed submissions. A committed batch cannot be discarded. CPU reads wait for completion, and the scheduler never recycles in-flight slots. An earlier EOS or cancellation suppresses speculative output and KV updates for that lane.
>
> ### Runtime entities and telemetry
>
> - **`MetalCapabilityTier`** is the selected execution profile. Use `metal4_tensor_ops` only after capability and pipeline checks succeed. Forced Metal 3, unavailable acceleration or failed optional compilation select `metal3_simdgroup`. Failure to build the baseline produces a typed error.
> - **`KernelDispatchPlan`** (`dsp_`): validated compute dispatch descriptor (`kernel_name`, `grid_size`, `threadgroup_size`, `threadgroup_memory_bytes`, `buffer_binding_count`).
> - **`SamplingParams`**: validated decoding configuration (`temperature`, `top_p`, `top_k`, `seed`, `loopcd_omega`).
> - **`PrefillStats`** records `prompt_tokens`, configured `chunk_tokens` from the memory plan, `prefill_ms` and `prefill_tok_s`. A short last chunk leaves the reported capacity unchanged.
> - **`DecodeStepStats`**: single-stream or multi-lane generation telemetry (`generated_tokens`, `active_lanes`, `decode_ms`, `decode_tok_s`, `agg_decode_tok_s`).
> - **`ParityReport`** (`par_`): reference verification output (`reference_engine`, `tokens_checked`, `exact_argmax_matches`, `max_logit_diff`, `max_kl_divergence`, `passed`).
>
> `SamplingParams` requires finite numbers and a `u64` seed. Temperature zero selects argmax with ties resolved by the lowest usable token ID. Positive temperature uses the seeded sampler. A zero `top_k` disables the top-k filter. Apply top-p to the surviving distribution. LoopCD uses `(1 + omega) * pass3 - omega * pass2` on comparable logits before sampling. Skip the extra projection at zero weight.
>
> `ParityReport.passed` requires positive `tokens_checked`, matching `exact_argmax_matches`, finite metrics, `max_logit_diff <= 0.05` and `max_kl_divergence <= 0.01`. Measure the largest absolute logit difference and KL from reference to candidate probabilities over the same unpadded vocabulary and identical token prefixes. Reject impossible counts. A supplemental `erisinky` comparison records its own report.
>
> ### Clean-room MSL kernel inventory (`shaders/`)
>
> | Shader file | Kernel entry points | Purpose |
> |---|---|---|
> | `shaders/common_abi.h` | *(shared structs + `static_assert`)* | `#[repr(C)]`-mirrored uniform structs and model geometry constants (`E=2304`, `NH=24`, `NKV=8`, `HD=128`, `NEXP=128`, `TOPK=8`, `FF=1152`) |
> | `shaders/fwht.metal` | `k_trellis_rot_in`, `k_trellis_rot_in_grp`, `k_trellis_rot_out`, `k_trellis_rot_out_grp` | Orthonormal block-diagonal FWHT (radix-12 / radix-20 Paley factors + 32-lane `simd_shuffle_xor` butterfly) with sign vectors |
> | `shaders/trellis_decode.metal` | `k_trellis_embed`, `k_trellis_mm_dec_grp`, `k_trellis_mm_hash_b1`, `k_trellis_mm_moe_b1`, `k_trellis_mm_head_b1`, `k_trellis_moe_comb_dec` | Zero-spill `B=1` trellis GEMV: grouped QKV/gate/rel/sink, output projection, dynamic-grid variable-rate MoE, and 3-group LM head with `rbs` |
> | `shaders/trellis_prefill.metal` | `k_trellis_mm_moe_simt`, `k_trellis_mm_moe_tiled`, `k_trellis_wdec_fp16`, `k_trellis_gemm_f16`, `k_trellis_head_dense`, `k_trellis_head_gather` | Dual MoE dispatch (`< 16` SIMT for multi-lane decode; `>= 16` tiled FP16 `simdgroup_matrix` on Metal 3 or `matmul2d` on Metal 4) |
> | `shaders/quant_q4k.metal` | `k_q4k_embed`, `k_q4k_mm_dec`, `k_q4k_moe_dec`, `k_q4k_gemm_prefill`, `k_q6k_head` | Clean-room `Q4_K`/`Q6_K`/`Q8_0`/`Q5_0`/`BF16` decode and prefill kernels for standard `Inkling-2-Mini` |
> | `shaders/inkling_ops.metal` | `k_depth_mix`, `k_conv4_kv_clip`, `k_attn_swa_dec`, `k_attn_full_dec`, `k_attn_prefill`, `k_situ_moe_route`, `k_loop_ctrl`, `k_argmax` | Core `inkling2_loop` operators: block attention residuals, width-4 causal convs, QK/rel clipping, sigmoid output gating, SiTU (`beta=4.0`, `lambda=25.0`), loop gating, logit softcapping (`30.0`), and GPU argmax |
>
> ---
>
> ## Execution flow
>
> ```text
> Token IDs ──> [Embed (trellis or Q4_K)] ──> Block Attn-Res History
>                                                    │
>              +────────────── Repeat 48 layer executions ──────────────+
>              │ (L0..L5, 3x [L6..L17 + loop_ctrl on pass 2,3], L18..23)│
>              │  1. k_depth_mix (RMSNorm + learned block softmax)      │
>              │  2. Attention proj: rot_in -> trellis/Q4K -> rot_out   │
>              │  3. k_conv4_kv_clip + SWA(1024) or NoPE Global Attn    │
>              │  4. wo proj + attn_post_conv + residual add            │
>              │  5. Router BF16 -> top-8 sigmoid + exp_bias            │
>              │  6. MoE gate_up -> SiTU -> down -> weighted combine    │
>              +────────────────────────────────────────────────────────+
>                                                    │
>                                                    v
>          [Final RMSNorm -> 3-Group Trellis / Q6_K LM Head -> Softcap 30.0]
>                                                    │
>                         +──────────────────────────┴──────────────────+
>                         v                                             v
>           [Greedy: GPU k_argmax (2-in-flight)]         [Sampled: CPU top-k/top-p/temp]
> ```
>
> ---
>
> ## Implementation layout
>
> ```text
> crates/major-metal-core/src/ports.rs
> crates/major-metal-metal/src/{lib.rs, device.rs, buffer.rs, mmap.rs, compiler.rs, dispatch.rs, sysctl.rs, error.rs}
> crates/major-metal-runtime/src/{lib.rs, engine.rs, schedule.rs, trellis_ops.rs, q4k_ops.rs, lanes.rs, sampler.rs, parity.rs, error.rs}
> shaders/{common_abi.h, fwht.metal, trellis_decode.metal, trellis_prefill.metal, quant_q4k.metal, inkling_ops.metal}
> ```
>
> ---
>
> ## Assumptions and open questions
>
> **Assumptions**
> - Apple Silicon GPUs expose a 32-thread SIMD width (`simd_shuffle_xor` across 32 lanes) across all M1–M5+ generations.
> - No-copy eligibility depends on the probed OS page size and the [Metal buffer contract](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29).
>
> **Decisions**
> - *Dual MoE prefill and batching dispatch.* **Route `tile < 16` to `k_trellis_mm_moe_simt` and `tile >= 16` to tiled `simdgroup_matrix` / `matmul2d`.** Empirical L40S benchmarks in `inky-lambda` showed tiled Tensor-Core MoE sped prefill `2.3x` while padding small `B=2..16` multi-lane batches regressed decode; splitting at `MOE_TILE_SIMT_THRESHOLD = 16` captures both wins.
> - *Threadgroup memory.* **Use the smaller of the device limit and `32 KiB`.** This bounds each tile even when static and dynamic storage coexist.
> - *Optional LoopCD.* **Use Pass 2 and Pass 3 logits.** A zero weight preserves the ordinary decoding path.
>
> **Open questions**
> - *M1–M4 split-K output projection tuning.* Should `wo` (`k_trellis_mm_hash_b1`) default to `n_split = 1` on base `M1`/`M2` (`8–10` GPU cores) and `n_split = 2` on `Pro`/`Max`/`Ultra` (`>= 16` GPU cores) after micro-benchmarking?
> - *Metal 4 shader verification.* Since local development hardware is an `M2` (Metal 3), should Metal 4 (`-DMAJOR_METAL_V4`) compilation and parity be gated by an explicit `#[ignore]` hardware test suite run on `M5` runners?

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

Replace the row for `2026-12-14-metal_trellis_and_inkling_runtime.md` with the following.

> | `03-metal-trellis-runtime.md` | Canonical (Draft) | Metal dispatch, scheduler, sampling and parity |

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

Replace the row for `2026-12-14-metal_trellis_and_inkling_runtime.md` with the following.

> | Metal 3 / Metal 4 runtime, trellis & Q4_K kernels, sampler, parity harness | Implemented in `major-metal-core`, `major-metal-metal`, `major-metal-runtime` and `shaders/` | `03-metal-trellis-runtime.md` |

### `.specs/architecture-principles.md` → opening paragraph (Modify)

Remove `GPU adapter` from the sentence listing the components absent from the branch. After the pages 01–02 merge, the sentence then reads as follows.

> The binaries are absent from this branch.

### `.specs/development-guidelines.md` → opening paragraphs (Modify)

Remove `shaders` from the sentence listing what the branch lacks. After the pages 01–02 merge, the sentence then reads as follows.

> The branch contains no generated code, hooks or CI workflows.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Add the 6 definitions in `Type changes` to the engine schema. Preserve existing definitions.

---

## Type changes

The fragment uses Draft 2020-12. Structural validation precedes the semantic checks in the proposed contracts. Trait signatures and internal GPU handles are Rust interfaces outside the JSON schema.

```json
{
  "$comment": "Draft 2020-12. Fold into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "MetalCapabilityTier": { "type": "string", "enum": ["metal3_simdgroup", "metal4_tensor_ops"] },
    "KernelDispatchPlan": {
      "type": "object",
      "required": ["id", "kernel_name", "grid_size", "threadgroup_size", "threadgroup_memory_bytes", "buffer_binding_count"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^dsp_" },
        "kernel_name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "grid_size": {
          "type": "array",
          "minItems": 3,
          "maxItems": 3,
          "items": { "type": "integer", "minimum": 1, "maximum": 4294967295 }
        },
        "threadgroup_size": {
          "type": "array",
          "minItems": 3,
          "maxItems": 3,
          "items": { "type": "integer", "minimum": 1, "maximum": 4294967295 }
        },
        "threadgroup_memory_bytes": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Bytes", "maximum": 32768 },
        "buffer_binding_count": { "type": "integer", "minimum": 1, "maximum": 31 }
      }
    },
    "SamplingParams": {
      "type": "object",
      "required": ["temperature", "top_p", "top_k", "seed", "loopcd_omega"],
      "additionalProperties": false,
      "properties": {
        "temperature": { "type": "number", "minimum": 0.0 },
        "top_p": { "type": "number", "exclusiveMinimum": 0.0, "maximum": 1.0 },
        "top_k": { "type": "integer", "minimum": 0, "maximum": 1024 },
        "seed": { "type": "integer", "minimum": 0, "maximum": 18446744073709551615 },
        "loopcd_omega": { "type": "number", "minimum": 0.0, "maximum": 2.0 }
      }
    },
    "PrefillStats": {
      "type": "object",
      "required": ["prompt_tokens", "chunk_tokens", "prefill_ms", "prefill_tok_s"],
      "additionalProperties": false,
      "properties": {
        "prompt_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "chunk_tokens": {
          "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens",
          "enum": [32, 64, 128, 256, 512, 1024]
        },
        "prefill_ms": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Milliseconds" },
        "prefill_tok_s": { "type": "number", "minimum": 0.0 }
      }
    },
    "DecodeStepStats": {
      "type": "object",
      "required": ["generated_tokens", "active_lanes", "decode_ms", "decode_tok_s", "agg_decode_tok_s"],
      "additionalProperties": false,
      "properties": {
        "generated_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "active_lanes": { "type": "integer", "minimum": 1, "maximum": 16 },
        "decode_ms": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Milliseconds" },
        "decode_tok_s": { "type": "number", "minimum": 0.0 },
        "agg_decode_tok_s": { "type": "number", "minimum": 0.0 }
      }
    },
    "ParityReport": {
      "type": "object",
      "required": ["id", "reference_engine", "tokens_checked", "exact_argmax_matches", "max_logit_diff", "max_kl_divergence", "passed"],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id", "pattern": "^par_" },
        "reference_engine": { "type": "string", "enum": ["llama_cpp_mach", "llama_cpp", "erisinky"] },
        "tokens_checked": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens", "minimum": 1 },
        "exact_argmax_matches": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "max_logit_diff": { "type": "number", "minimum": 0.0 },
        "max_kl_divergence": { "type": "number", "minimum": 0.0 },
        "passed": { "type": "boolean" }
      },
      "if": { "properties": {"passed": {"const": true}} },
      "then": {
        "properties": {
          "max_logit_diff": { "maximum": 0.05 },
          "max_kl_divergence": { "maximum": 0.01 },
          "exact_argmax_matches": { "minimum": 1 }
        }
      }
    }
  }
}
```

---

## Implementation notes

```text
1. Define the backend port in crates/major-metal-core/src/ports.rs and implement crates/major-metal-metal:
   - Probe MTLDevice + sysctl iogpu.wired_limit_mb (sysctl.rs).
   - Implement safe RAII page-aligned mmap wrapper (mmap.rs) with // SAFETY: proofs.
   - Implement runtime MSL compiler (compiler.rs) targeting Metal 3.1/3.2 and Metal 4.0.
   - Test an early mapping drop, unsupported backing, invalid bindings, overflow, partial tiles, forced fallback and cancellation before and after commit.
2. Author clean-room MSL shaders under shaders/ with static_assert ABI parity against Rust #[repr(C)] args.
   - Write per-kernel GPU golden-vector unit tests comparing FWHT-256, trellis decode, SiTU, and attention against pure safe-Rust FP64 reference functions.
3. Implement crates/major-metal-runtime (#![forbid(unsafe_code)]):
   - Split inkling2_loop schedule into small (<70 LOC) functions across engine.rs, schedule.rs, trellis_ops.rs, q4k_ops.rs, lanes.rs, and sampler.rs.
   - Add deterministic mock-backend integration tests verifying 48-layer dispatch ordering and lane isolation.
4. Implement parity.rs comparing greedy token streams and logits against llama.cpp-mach (Majorana-1S / Majorana-1) on Apple M2.
```

---

## Merge plan

1. After implementation verification and `Implemented` status, create the declared new pages from their quoted blocks. Remove quote markers, stamp the merge date and rebase global links from `../` to `../../`. Rebase the engine schema to its local filename. Link only existing sibling pages and retain later page names as plain text until those pages exist.
2. Apply both replacement rows to `00-overview.md`. Link each new filename to its sibling page and stamp the merge date. Add those pages to the engine index and the global index under the engine package. Apply the global-page blocks and stamp those pages with the merge date.
3. Fold the fragment into the engine schema's `$defs` without overwrites. Validate all references, constraints and examples against the shared and combined schemas.
4. Set this proposal to `Merged`, add `**Merged:** YYYY-MM-DD` and move it to `.specs/changes/merged/`. Rebase its relative links one directory deeper. Replace the pending index row with a history link.
5. Check all links, package status rows and the dependency references of remaining proposals.

## Assumptions and open questions

**Assumptions**

- `objc2-metal` (`0.3+`) exposes `MTLDevice::newLibraryWithSource_options_error`, `newBufferWithBytesNoCopy_length_options_deallocator`, and `MTLComputeCommandEncoder::memoryBarrierWithScope`.
- Reference dumps from `SyzygyResearch/llama.cpp-mach` are available locally for golden parity verification (`32/32` raw greedy tokens on `"The capital of France is"`).

**Decisions**

- *Split runtime modules instead of a monolithic `engine.rs`.* **Divide scheduler, trellis ops, Q4_K ops, lanes, sampler, and parity into distinct `<70`-line-function modules.** Directly remedies the maintenance cost of multi-thousand-line engine files while honoring Tiger Style function limits.
- *Runtime IDs.* **Register `dsp_` and `par_` beside their entities on page 03.** The schema enforces unique prefixes without requiring a second edit to the domain page.

**Open questions**

- *Indirect bindings.* Do argument buffers improve throughput over the direct slot contract enough to justify a separate adapter path?
