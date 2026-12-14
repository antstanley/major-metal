# Change: Metal 3 & Metal 4 Compute Adapter, Bitshift-Trellis & Inkling Runtime, and Parity Harness

**Status:** Proposed · **Date:** 2026-12-14 · **Owner:** antstanley · **Target:** crates/*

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
| [`.specs/engine/specs/00-overview.md`](../engine/specs/00-overview.md) | Update `Detail pages` and `Scope summary` to list `03-metal-trellis-runtime.md` |
| [`.specs/engine/specs/canonical-types.schema.json`](../engine/specs/canonical-types.schema.json) | Add `$defs` for `MetalCapabilityTier`, `KernelDispatchPlan`, `SamplingParams`, `PrefillStats`, `DecodeStepStats`, and `ParityReport` |

---

## Proposed changes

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
> 4. Pipeline up to two command buffers in flight during greedy decode (`temperature == 0.0`) with zero CPU-GPU round-trips, and support continuous batched decode across `1..=16` concurrent lanes.
> 5. Verify exact greedy token and logit KL parity against `SyzygyResearch/llama.cpp-mach` (`Majorana-1`/`1S`) and `llama.cpp` (`Q4_K_M`).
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
> | `METAL_THREADGROUP_BYTES_MAX` | `32_768` (`32 KiB`) | Hard Apple Silicon threadgroup memory cap per kernel |
> | `METAL_INFLIGHT_CMDBUFS_MAX` | `2` | Maximum pipelined greedy decode command buffers in flight |
> | `BATCH_LANES_MAX` | `16` | Maximum concurrent continuous-batching decode lanes |
> | `MOE_TILE_SIMT_THRESHOLD` | `16` | Token-tile cutoff dispatching `k_trellis_mm_moe_simt` (`< 16`) vs. tiled GEMM (`>= 16`) |
> | `FWHT_SIMD_RADIX` | `32` | First 5 Hadamard butterfly stages executed register-only via `simd_shuffle_xor` |
> | `SAMPLER_TOP_K_MAX` | `1024` | Explicit upper bound on top-k candidate sorting |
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
>     fn wrap_mmap_nocopy(&self, file: &dyn MappedFile) -> Result<BufferHandle, BackendError>;
>     fn begin_command_batch(&self) -> Result<CommandBatchId, BackendError>;
>     fn encode_dispatch(&self, batch: CommandBatchId, plan: &KernelDispatchPlan) -> Result<(), BackendError>;
>     fn encode_barrier(&self, batch: CommandBatchId) -> Result<(), BackendError>;
>     fn commit_async(&self, batch: CommandBatchId) -> Result<(), BackendError>;
>     fn wait_batch(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
>     fn commit_and_wait(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
> }
> ```
>
> Every `encode_dispatch` implementation inside `major-metal-metal` asserts:
> 1. `plan.threadgroup_memory_bytes <= device.max_threadgroup_memory_bytes`.
> 2. Every buffer binding satisfies `offset_bytes.checked_add(extent_bytes) <= buffer_len_bytes`.
> 3. `grid_size` and `threadgroup_size` are non-zero and within device threadgroup caps.
>
> ### Runtime entities and telemetry
>
> - **`MetalCapabilityTier`**: device execution profile enum (`metal3_simdgroup` on `M1`–`M4`, `metal4_tensor_ops` on `M5+`).
> - **`KernelDispatchPlan`** (`dsp_`): validated compute dispatch descriptor (`kernel_name`, `grid_size`, `threadgroup_size`, `threadgroup_memory_bytes`, `buffer_binding_count`).
> - **`SamplingParams`**: validated decoding configuration (`temperature`, `top_p`, `top_k`, `seed`, `loopcd_omega`).
> - **`PrefillStats`**: chunked prompt ingestion telemetry (`prompt_tokens`, `chunk_tokens`, `prefill_ms`, `prefill_tok_s`).
> - **`DecodeStepStats`**: single-stream or multi-lane generation telemetry (`generated_tokens`, `active_lanes`, `decode_ms`, `decode_tok_s`, `agg_decode_tok_s`).
> - **`ParityReport`** (`par_`): reference verification output (`reference_engine`, `tokens_checked`, `exact_argmax_matches`, `max_logit_diff`, `max_kl_divergence`, `passed`).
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
> - `MTLResourceOptions::StorageModeShared` provides coherent unified CPU/GPU visibility for zero-copy mmapped GGUF weight buffers when pointer and length are `16384`-byte page-aligned.
>
> **Decisions**
> - *Dual MoE prefill and batching dispatch.* **Route `tile < 16` to `k_trellis_mm_moe_simt` and `tile >= 16` to tiled `simdgroup_matrix` / `matmul2d`.** Empirical L40S benchmarks in `inky-lambda` showed tiled Tensor-Core MoE sped prefill `2.3x` while padding small `B=2..16` multi-lane batches regressed decode; splitting at `MOE_TILE_SIMT_THRESHOLD = 16` captures both wins.
> - *Unified `32 KiB` threadgroup budget.* **Cap every MSL kernel's static threadgroup memory at `32 KiB`.** CUDA's `40 KiB` WMMA MoE tile exceeds Apple Silicon's `32 KiB` threadgroup limit; sizing the MSL MoE tile to `32x64` (`<= 24 KiB` threadgroup memory) ensures full occupancy across M1–M5+.
> - *Optional LoopCD (`--loopcd omega`).* **Support contrastive decoding between Pass 2 and Pass 3 logits in `major-metal-runtime`.** Reuses existing looped-transformer pass activations at ~`12%` decode overhead.
>
> **Open questions**
> - *M1–M4 split-K output projection tuning.* Should `wo` (`k_trellis_mm_hash_b1`) default to `n_split = 1` on base `M1`/`M2` (`8–10` GPU cores) and `n_split = 2` on `Pro`/`Max`/`Ultra` (`>= 16` GPU cores) after micro-benchmarking?
> - *Metal 4 shader verification.* Since local development hardware is an `M2` (Metal 3), should Metal 4 (`-DMAJOR_METAL_V4`) compilation and parity be gated by an explicit `#[ignore]` hardware test suite run on `M5` runners?

### `.specs/engine/specs/00-overview.md` → Detail pages (Modify)

> Replace the `2026-12-14-metal_trellis_and_inkling_runtime.md` row in `Detail pages` with a direct link to [`03-metal-trellis-runtime.md`](03-metal-trellis-runtime.md).

### `.specs/engine/specs/00-overview.md` → Scope summary (Modify)

> Update the `Metal 3 / Metal 4 runtime, trellis & Q4_K kernels, sampler, parity harness` row in `Scope summary` from `Not yet implemented` to `Implemented in major-metal-metal and major-metal-runtime`.

### `.specs/engine/specs/canonical-types.schema.json` → `$defs` (Add)

> Fold the six `$defs` from `Type changes` below into `.specs/engine/specs/canonical-types.schema.json`.

---

## Type changes

```json
{
  "$comment": "Fragment for 2026-12-14-metal_trellis_and_inkling_runtime. Folds into .specs/engine/specs/canonical-types.schema.json on merge.",
  "$defs": {
    "MetalCapabilityTier": {
      "type": "string",
      "enum": ["metal3_simdgroup", "metal4_tensor_ops"]
    },
    "KernelDispatchPlan": {
      "type": "object",
      "required": [
        "id",
        "kernel_name",
        "grid_size",
        "threadgroup_size",
        "threadgroup_memory_bytes",
        "buffer_binding_count"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "kernel_name": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/NonEmptyString" },
        "grid_size": {
          "type": "array",
          "minItems": 3,
          "maxItems": 3,
          "items": { "type": "integer", "minimum": 1 }
        },
        "threadgroup_size": {
          "type": "array",
          "minItems": 3,
          "maxItems": 3,
          "items": { "type": "integer", "minimum": 1 }
        },
        "threadgroup_memory_bytes": {
          "type": "integer",
          "minimum": 0,
          "maximum": 32768
        },
        "buffer_binding_count": {
          "type": "integer",
          "minimum": 1,
          "maximum": 31
        }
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
        "seed": { "type": "integer", "minimum": 0 },
        "loopcd_omega": { "type": "number", "minimum": 0.0, "maximum": 2.0 }
      }
    },
    "PrefillStats": {
      "type": "object",
      "required": ["prompt_tokens", "chunk_tokens", "prefill_ms", "prefill_tok_s"],
      "additionalProperties": false,
      "properties": {
        "prompt_tokens": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "chunk_tokens": { "type": "integer", "minimum": 32, "maximum": 4096 },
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
      "required": [
        "id",
        "reference_engine",
        "tokens_checked",
        "exact_argmax_matches",
        "max_logit_diff",
        "max_kl_divergence",
        "passed"
      ],
      "additionalProperties": false,
      "properties": {
        "id": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Id" },
        "reference_engine": { "type": "string", "enum": ["llama_cpp_mach", "llama_cpp", "erisinky"] },
        "tokens_checked": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "exact_argmax_matches": { "$ref": "https://major-metal.dev/schemas/canonical-types.schema.json#/$defs/Tokens" },
        "max_logit_diff": { "type": "number", "minimum": 0.0 },
        "max_kl_divergence": { "type": "number", "minimum": 0.0 },
        "passed": { "type": "boolean" }
      }
    }
  }
}
```

---

## Implementation notes

```text
1. Implement crates/major-metal-metal:
   - Probe MTLDevice + sysctl iogpu.wired_limit_mb (sysctl.rs).
   - Implement safe RAII page-aligned mmap wrapper (mmap.rs) with // SAFETY: proofs.
   - Implement runtime MSL compiler (compiler.rs) targeting Metal 3.1/3.2 and Metal 4.0.
   - Enforce pre-dispatch bounds assertions in dispatch.rs.
2. Author clean-room MSL shaders under shaders/ with static_assert ABI parity against Rust #[repr(C)] args.
   - Write per-kernel GPU golden-vector unit tests comparing FWHT-256, trellis decode, SiTU, and attention against pure safe-Rust FP64 reference functions.
3. Implement crates/major-metal-runtime (#![forbid(unsafe_code)]):
   - Split inkling2_loop schedule into small (<70 LOC) functions across engine.rs, schedule.rs, trellis_ops.rs, q4k_ops.rs, lanes.rs, and sampler.rs.
   - Add deterministic mock-backend integration tests verifying 48-layer dispatch ordering and lane isolation.
4. Implement parity.rs comparing greedy token streams and logits against llama.cpp-mach (Majorana-1S / Majorana-1) on Apple M2.
```

---

## Merge plan

1. Create `.specs/engine/specs/03-metal-trellis-runtime.md` from the `Proposed changes` block above.
2. Apply the `Detail pages` and `Scope summary` modifications to `.specs/engine/specs/00-overview.md` and bump its `**Date:**`.
3. Fold all six `$defs` from `Type changes` into `.specs/engine/specs/canonical-types.schema.json`.
4. Update `.specs/engine/README.md` to list `03-metal-trellis-runtime.md` (and append `dsp_` and `par_` to `01-domain-model.md`'s ID prefix table once merged).
5. Flip this file's `**Status:**` to `Merged`, stamp `**Merged:** YYYY-MM-DD`, move it to `.specs/changes/merged/`, and update `.specs/README.md`.

---

## Assumptions and open questions

**Assumptions**

- `objc2-metal` (`0.3+`) exposes `MTLDevice::newLibraryWithSource_options_error`, `newBufferWithBytesNoCopy_length_options_deallocator`, and `MTLComputeCommandEncoder::memoryBarrierWithScope`.
- Reference dumps from `SyzygyResearch/llama.cpp-mach` are available locally for golden parity verification (`32/32` raw greedy tokens on `"The capital of France is"`).

**Decisions**

- *Split runtime modules instead of a monolithic `engine.rs`.* **Divide scheduler, trellis ops, Q4_K ops, lanes, sampler, and parity into distinct `<70`-line-function modules.** Directly remedies the maintenance cost of multi-thousand-line engine files while honoring Tiger Style function limits.
- *Explicit `dsp_` and `par_` ID prefixes.* **Add `dsp_` (`KernelDispatchPlan`) and `par_` (`ParityReport`) alongside the `01-domain-model.md` prefix table when merged.** Keeps every traceable entity uniquely typed.

**Open questions**

- *Buffer binding table layout.* Should `major-metal-metal` use Metal argument buffers (`MTLArgumentEncoder`) for indirect MoE/paged-KV descriptors or direct `setBuffer_offset_atIndex` slots (up to `31` slots)?
- *`01-domain-model.md` prefix table sync.* When this change spec merges after `2026-12-14-domain_model_gguf_and_tokenizer.md`, remember to append `dsp_` and `par_` to `01-domain-model.md`'s ID prefix table as a follow-up edit.
