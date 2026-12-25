# 03 — Metal 3 / Metal 4 Runtime and Bitshift-Trellis Kernels

**Status:** Draft · **Date:** 2026-12-25 · **Owner:** antstanley · **Scope:** crates/*

**Implementation:** Implemented in runtime, the Metal adapter and shaders. The M2 ran the Metal 3 path and compiled Metal 4 source. M5 execution remains unverified. The [scope summary](00-overview.md#scope-summary) tracks implementation status.

**Read first:** Global unsafe quarantine, Metal tiering, and Tiger Style MSL rules live in [`.specs/architecture-principles.md`](../../architecture-principles.md) and [`.specs/development-guidelines.md`](../../development-guidelines.md). Domain entities live in [`01-domain-model.md`](01-domain-model.md).

This page defines the `major-metal-metal` GPU adapter, the MSL shader suite for bitshift-trellis, `Q4_K`/`Q6_K` and FV51 weights, the `inkling2_loop` 48-layer forward schedule in `major-metal-runtime`, multi-lane continuous batching, sampling, and the reference parity harness.

---

## Responsibilities

1. Wrap `objc2-metal` (`MTLDevice`, `MTLCommandQueue`, `MTLLibrary`, `MTLComputePipelineState`, `MTLBuffer`) and page-aligned `mmap` zero-copy weight buffers behind safe RAII handles in `major-metal-metal`.
2. Compile embedded MSL source files at runtime via `newLibraryWithSource` using `MTLLanguageVersion::Version3_1` / `3_2` (Metal 3) or `Version4_0` with `-DMAJOR_METAL_V4` (Metal 4 on `M5+`).
3. Execute the `inkling2_loop` 24-physical / 48-executed forward pass (`L0..L5`, 3x `L6..L17` with low-rank loop controllers, `L18..L23`) for `trellis` (`Majorana-1`/`1S`), `block_quant` (`Q4_K_M`/`Q6_K`) and `fv51` (`Neutrino-2`) models.
4. Allow up to two ordered greedy decode command buffers in flight when all inputs are resident and GPU-side dependencies are satisfied. Support `1..=16` concurrent lanes. Host sampling, cancellation and cold-page I/O require explicit completion points.
5. Check exact greedy token agreement and bounded logit and KL differences against `SyzygyResearch/llama.cpp-mach` for trellis models and `llama.cpp` for block quantization. No reference engine is defined for `fv51`.

This component does **not** own: GGUF parsing ([`02-gguf-and-tokenizer.md`](02-gguf-and-tokenizer.md)), `WHT-KV4` / sparse indexing / `.ikv` cartridges ([`04-kv-sparse-and-ikv.md`](04-kv-sparse-and-ikv.md)), or HTTP serving ([`06-cli-and-http-server.md`](06-cli-and-http-server.md)).

---

## Contract and limits

### Named limits (`major-metal-core::limits`)

| Constant | Value | Domain bounded |
|---|---|---|
| `METAL_THREADGROUP_BYTES_MAX` | `32_768` (`32 KiB`) | Engine ceiling for static plus dynamic threadgroup memory |
| `METAL_BUFFER_BINDINGS_MAX` | `31` | Maximum direct buffer slots per dispatch |
| `METAL_INFLIGHT_CMDBUFS_MAX` | `2` | Maximum pipelined greedy decode command buffers in flight |
| `BATCH_LANES_MAX` | `16` | Maximum concurrent continuous-batching decode lanes |
| `MOE_TILE_SIMT_THRESHOLD` | `16` | Token-tile cutoff dispatching `k_trellis_mm_moe_simt` (`< 16`) vs. tiled GEMM (`>= 16`) |
| `FWHT_SIMD_RADIX` | `32` | First 5 Hadamard butterfly stages executed register-only via `simd_shuffle_xor` |
| `SAMPLER_TOP_K_MAX` | `1024` | Maximum nonzero top-k request. A disabled filter uses the bounded unpadded vocabulary. |
| `LOOPCD_OMEGA_MIN` / `MAX` | `0.0` / `2.0` | Valid LoopCD contrastive decoding weight range |
| `PARITY_MAX_LOGIT_DIFF_F32` | `0.05` | Maximum tolerated logit delta on short prefill parity tests |
| `PARITY_MAX_KL_DIVERGENCE` | `0.01` | Maximum tolerated KL divergence on reference parity dumps |

### `ComputeBackend` port (`major-metal-core::ports`)

```rust
pub trait ComputeBackend: Send + Sync {
    fn capability_tier(&self) -> MetalCapabilityTier;
    fn alloc_shared(&self, len: Bytes) -> Result<BufferHandle, BackendError>;
    fn write_shared(&self, dst: &BufferHandle, offset: Bytes, src: &[u8])
        -> Result<(), BackendError>;
    fn read_shared(&self, src: &BufferHandle, offset: Bytes, dst: &mut [u8])
        -> Result<(), BackendError>;
    fn wrap_mmap_nocopy(&self, file: std::sync::Arc<dyn MappedFile>)
        -> Result<BufferHandle, BackendError>;
    fn begin_command_batch(&self) -> Result<CommandBatchId, BackendError>;
    fn encode_dispatch(
        &self, batch: CommandBatchId, plan: &KernelDispatchPlan,
        bindings: &[BufferBinding],
    ) -> Result<(), BackendError>;
    fn encode_barrier(&self, batch: CommandBatchId) -> Result<(), BackendError>;
    fn commit_async(&self, batch: CommandBatchId) -> Result<(), BackendError>;
    fn wait_batch(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
    fn commit_and_wait(&self, batch: CommandBatchId) -> Result<Milliseconds, BackendError>;
    fn discard_uncommitted(&self, batch: CommandBatchId) -> Result<(), BackendError>;
}

pub struct BufferBinding {
    pub handle: BufferHandle,
    pub offset_bytes: Bytes,
    pub extent_bytes: Bytes,
}
```

`BufferBinding` is a transient Rust argument. Its slice position identifies the direct buffer slot, including any uniform buffer. Only the count belongs to the serializable plan. The host validates each dispatch before encoding and returns `BackendError` on failure.

1. Verify the kernel signature, slot count, access rights and alignment. Reject unknown or stale handles and any write to a read-only weight mapping.
2. Require `bindings.len() == plan.buffer_binding_count`. Each nonempty range covers the kernel's checked access footprint and ends at or before the logical buffer length using checked addition.
3. Check nonzero grid axes separately from per-axis and product limits on the threadgroup. Check the sum of static and dynamic memory against both the named cap and the device. Guard partial tiles without diverging around barriers.

Only adapter-owned immutable mappings with verified page-aligned spans, stable backing and lifetime guarantees qualify for no-copy use. Validate the actual backing in the adapter. An arbitrary safe `MappedFile` implementation cannot establish those guarantees. Use a budgeted copy or a typed error for unsupported mappings. Page rounding never extends the logical readable range.

Use `write_shared` for input tokens and uniforms and `read_shared` for CPU sampling and telemetry. Each method checks handle ownership, access permissions and the entire byte range with checked arithmetic. Serialize CPU access against GPU use. Reject a conflicting in-flight access. Neither method exposes a raw pointer or an outstanding host borrow.

A buffer handle retains its mapping. An encoded batch retains each bound handle until discarded before submission or drained to completion, including on cancellation and failed submissions. A committed batch cannot be discarded. CPU reads wait for completion, and the scheduler never recycles in-flight slots. An earlier EOS or cancellation suppresses speculative output and KV updates for that lane.

### Runtime entities and telemetry

- **`MetalCapabilityTier`** is the selected execution profile. Use `metal4_tensor_ops` only after capability and pipeline checks succeed. Forced Metal 3, unavailable acceleration or failed optional compilation select `metal3_simdgroup`. Failure to build the baseline produces a typed error.
- **`KernelDispatchPlan`** (`dsp_`): validated compute dispatch descriptor (`kernel_name`, `grid_size`, `threadgroup_size`, `threadgroup_memory_bytes`, `buffer_binding_count`).
- **`SamplingParams`**: validated decoding configuration (`temperature`, `top_p`, `top_k`, `seed`, `loopcd_omega`).
- **`PrefillStats`** records `prompt_tokens`, configured `chunk_tokens` from the memory plan, `prefill_ms` and `prefill_tok_s`. A short last chunk leaves the reported capacity unchanged.
- **`DecodeStepStats`**: single-stream or multi-lane generation telemetry (`generated_tokens`, `active_lanes`, `decode_ms`, `decode_tok_s`, `agg_decode_tok_s`).
- **`ParityReport`** (`par_`): reference verification output (`reference_engine`, `tokens_checked`, `exact_argmax_matches`, `max_logit_diff`, `max_kl_divergence`, `passed`).

`SamplingParams` requires finite numbers and a `u64` seed. Temperature zero selects argmax with ties resolved by the lowest usable token ID. Positive temperature uses the seeded sampler. A zero `top_k` disables the top-k filter. Apply top-p to the surviving distribution. LoopCD uses `(1 + omega) * pass3 - omega * pass2` on comparable logits before sampling. Skip the extra projection at zero weight.

`ParityReport.passed` requires positive `tokens_checked`, matching `exact_argmax_matches`, finite metrics, `max_logit_diff <= 0.05` and `max_kl_divergence <= 0.01`. Measure the largest absolute logit difference and KL from reference to candidate probabilities over the same unpadded vocabulary and identical token prefixes. Reject impossible counts. A supplemental `erisinky` comparison records its own report.

### Clean-room MSL kernel inventory (`shaders/`)

| Shader file | Kernel entry points | Purpose |
|---|---|---|
| `shaders/common_abi.h` | *(shared structs + `static_assert`)* | `#[repr(C)]`-mirrored uniform structs and model geometry constants (`E=2304`, `NH=24`, `NKV=8`, `HD=128`, `NEXP=128`, `TOPK=8`, `FF=1152`) |
| `shaders/fwht.metal` | `k_trellis_rot_in`, `k_trellis_rot_in_grp`, `k_trellis_rot_out`, `k_trellis_rot_out_grp` | Orthonormal block-diagonal FWHT (radix-12 / radix-20 Paley factors + 32-lane `simd_shuffle_xor` butterfly) with sign vectors |
| `shaders/trellis_decode.metal` | `k_trellis_embed`, `k_trellis_mm_dec_grp`, `k_trellis_mm_hash_b1`, `k_trellis_mm_moe_b1`, `k_trellis_mm_head_b1`, `k_trellis_moe_comb_dec` | Zero-spill `B=1` trellis GEMV: grouped QKV/gate/rel/sink, output projection, dynamic-grid variable-rate MoE, and 3-group LM head with `rbs` |
| `shaders/trellis_prefill.metal` | `k_trellis_mm_moe_simt`, `k_trellis_mm_moe_tiled`, `k_trellis_wdec_fp16`, `k_trellis_gemm_f16`, `k_trellis_head_dense`, `k_trellis_head_gather` | Dual MoE dispatch (`< 16` SIMT for multi-lane decode; `>= 16` tiled FP16 `simdgroup_matrix` on Metal 3 or `matmul2d` on Metal 4) |
| `shaders/quant_q4k.metal` | `k_q4k_embed`, `k_q4k_mm_dec`, `k_q4k_moe_dec`, `k_q4k_gemm_prefill`, `k_q6k_head` | Clean-room `Q4_K`/`Q6_K`/`Q8_0`/`Q5_0`/`BF16` decode and prefill kernels for standard `Inkling-2-Mini` |
| `shaders/inkling_ops.metal` | `k_depth_mix`, `k_conv4_kv_clip`, `k_attn_swa_dec`, `k_attn_full_dec`, `k_attn_prefill`, `k_situ_moe_route`, `k_loop_ctrl`, `k_argmax` | Core `inkling2_loop` operators: block attention residuals, width-4 causal convs, QK/rel clipping, sigmoid output gating, SiTU (`beta=4.0`, `lambda=25.0`), loop gating, logit softcapping (`30.0`), and GPU argmax |
| `shaders/fv51.metal` | `k_fv51_rot`, `k_fv51_mm_b1`, `k_fv51_mm_tiled`, `k_fv51_moe`, `k_fv51_embed`, `k_fv51_gather` | Neutrino-2 input rotation, dense scalar and output-tail projection, routed trellis experts, tiered embedding, and output gather with softcap |

In `k_fv51_mm_*` and `k_fv51_moe`, one SIMD group owns a tile of 32 output rows, and each lane owns one row. This matches the payload tiling, so a group reads one contiguous range. Each lane adds its columns in ascending order in FP32. The order does not depend on the batch, so a projection gives bit-identical results at every batch size.

`k_fv51_mm_b1` serves one input row. `k_fv51_mm_tiled` decodes each weight once for up to eight input rows, and larger batches use more groups. They are separate pipelines, because one pipeline for both cases lowers the SIMD occupancy. `k_fv51_moe` decodes each routed slot on its own. Its rate can differ between experts.

The eight `gu` slots of a token share one rotated input, so `fv51` does not dispatch `k_expand`. Each slot writes 1152 gate values and then 1152 up values, the input layout of `k_situ`. Each `dn` slot has its own rotated input.

Low-rank and control matrices use `k_q4k_mm_dec` at every batch size. They never use `k_q4k_gemm_prefill`, because its half-precision inputs would make a 16-row tile differ from scalar execution.

The kernels have one code path for the Metal 3 and Metal 4 tiers. An out-of-range token ID, expert ID, tier or row writes zero and reads nothing.

### FV51 weights

**Projection.** An `fv51` matrix `W` acts on rotated input: `y = Ŵx'`, with `x' = (Q ⊗ H_k)(s ∘ x)`. `s` is the sign vector, `H_k` is the orthonormal Sylvester Hadamard matrix and `Q` is an `n × n` orthogonal matrix, so `x'[a·k + j] = Σ_b Q[a,b] · (H_k (s ∘ x)[b·k..(b+1)·k])[j]`. `H_k[i,j] = (-1)^popcount(i & j) / √k`, and `Q` is stored row-major. There is no output rotation.

| Rotation | `n × k` | Matrices |
|---|---|---|
| `attn_in` | `9 × 256` | `q` 3072, `k` 1024, `v` 1024, `og` (output gate) 3072, `rel` 384 rows |
| `o_in` | `3 × 1024` | `o` 2304 rows |
| `gu` | `9 × 256` | 128 experts, rows `0..1152` gate, `1152..2304` up |
| `dn` | `9 × 128` | 128 experts, 2304 rows |
| `embed`, `head` | `9 × 256` | embedding rows, output rows |

The rows are in the same order as in the GGUF families, so the kernels after each projection do not change.

**Low-rank correction.** In layers 6–17, `q` and `o` add `A(Bx)`, where `A` is `eora_A`, `B` is `eora_B` and `x` is the input before rotation. Two `F16` projections and `k_sum` compute this term.

**Scalar codes.** A 3-, 4- or 5-bit code indexes an ascending symmetric table (code 0 is the most negative level), the Lloyd-Max quantizer levels for a unit normal distribution. The level is multiplied by an `f16` scale that is shared by one row and one column group.

| Bits | Positive levels | Column group |
|---|---|---|
| 3 | `0.2451 0.7560 1.3439 2.1519` | 128 |
| 4 | `0.1284 0.3880 0.6568 0.9423 1.2562 1.6180 2.0690 2.7326` | 128 |
| 5 | `0.0659 0.1981 0.3314 0.4667 0.6049 0.7471 0.8946 1.0488 1.2118 1.3863 1.5762 1.7872 2.0287 2.3177 2.6911 3.2607` | 64 |

Projection payloads are tiled by 32 rows. Tiles are in row order. Within a tile, chunks are in column order. Within a block, all 32 rows are stored in order. Scales are ordered by tile, then column group, then row: `scale[(tile · groups + group) · 32 + row]`.

| Bits | Chunk | Bytes per row in each chunk |
|---|---|---|
| 4 | 32 columns, 512 bytes | 16 bytes of codes, low nibble first |
| 5 | 64 columns, 1280 bytes | Two 512-byte blocks of 32 columns that hold the low nibbles, then 8 bytes per row of high bits, least significant bit first |
| 3 | 128 columns, 1536 bytes | Two 512-byte blocks of 64 columns that hold the low two bits, least significant pair first, then 16 bytes per row of high bits, least significant bit first |

Embedding codes are not tiled: 4-bit rows store the low nibble first, and 3-bit rows are one bit stream, least significant bit first. Their scales are row-major `[rows,18]`.

**Trellis codes.** One step encodes four weights with `R` bits. A block of 576 weights is a cyclic bit stream of `144R` bits, most significant bit first. The 16-bit state `s` of step `t` (`0..144`) is the window of 16 bits that ends just before bit `R(t+1)`, modulo `144R`. The first bit of the window is the most significant bit of `s`. Row value = row scale × `w`:

```text
h = s ^ (s >> 8);  h = h * 0x88b5 mod 2^16;  h ^= h >> 7;  h = h * 0xdb2d mod 2^16;  h ^= h >> 9
w[d] = (-1)^bit(h, 10 + d) * lut[h & 1023][(d + (h >> 14)) & 3] / 36      d = 0..3
```

`exp_lut_i8` serves the experts, and `vocab_lut_i8` serves the embedding tail and the output tail. The mixer constants are a public-domain 16-bit hash.

Expert and output payloads are tiled by 32 rows and chunks of 64 columns. A chunk holds `R` 16-bit units for each row. They are split into parts of 8, 4, 2 and 1 units, one for each bit set in `R`, in that order. Each part is stored for all 32 rows before the next part. Parts of two or more units are little-endian `u32` words whose high half comes first in the stream. A one-unit part is a little-endian `u16`. Nine consecutive chunks of one row, joined in column order, form the bit stream of one 576-weight block. The embedding tail has `R = 7` and stores each 126-byte block as plain big-endian bytes.

**Embedding.** `tier_of_tok` selects the table: `0` is 4-bit (`q4_*`), `1` is 3-bit (`q3_*`), `2` is trellis (`tail_*`) and `3` is plain (`t0_w`). `row_of_tok` selects the row. The first three hold rotated rows, so the embedding is `s ∘ (Qᵀ ⊗ H_256) row`. The plain `f32` row is used as stored.

**Output.** Output rows are ordered as 4-bit `[0,32768)`, 3-bit `[32768,98304)`, trellis `[98304,200000)` and plain `f16` `[200000,200058)`. The plain rows use the input before rotation and run on the existing `F16` projection kernel. `inv_perm[token]` is the row of a token. `logit[token] = 30 · tanh(y[inv_perm[token]] / 30)`.

---

## Execution flow

```text
Token IDs ──> [Embed (trellis, Q4_K or FV51)] ──> Block Attn-Res History
                                                   │
             +────────────── Repeat 48 layer executions ──────────────+
             │ (L0..L5, 3x [L6..L17 + loop_ctrl on pass 2,3], L18..23)│
             │  1. k_depth_mix (RMSNorm + learned block softmax)      │
             │  2. Attention proj: rot_in -> trellis/Q4K -> rot_out   │
             │     (FV51: rot_in -> FV51, no rot_out)                 │
             │  3. k_conv4_kv_clip + SWA(1024) or NoPE Global Attn    │
             │  4. wo proj + attn_post_conv + residual add            │
             │  5. Router BF16 -> top-8 sigmoid + exp_bias            │
             │  6. MoE gate_up -> SiTU -> down -> weighted combine    │
             +────────────────────────────────────────────────────────+
                                                   │
                                                   v
         [Final RMSNorm -> 3-Group Trellis / Q6_K / FV51 LM Head -> Softcap 30.0]
                                                   │
                        +──────────────────────────┴──────────────────+
                        v                                             v
          [Greedy: GPU k_argmax (2-in-flight)]         [Sampled: CPU top-k/top-p/temp]
```

---

## Implementation layout

```text
crates/major-metal-core/src/ports.rs
crates/major-metal-metal/src/{lib.rs, device.rs, buffer.rs, mmap.rs, compiler.rs, dispatch.rs, sysctl.rs, error.rs}
crates/major-metal-runtime/src/{lib.rs, engine.rs, schedule.rs, trellis_ops.rs, q4k_ops.rs, fv51_ops.rs, lanes.rs, sampler.rs, parity.rs, error.rs}
shaders/{common_abi.h, fwht.metal, trellis_decode.metal, trellis_prefill.metal, quant_q4k.metal, fv51.metal, inkling_ops.metal}
```

---

## Assumptions and open questions

**Assumptions**
- Apple Silicon GPUs expose a 32-thread SIMD width (`simd_shuffle_xor` across 32 lanes) across all M1–M5+ generations.
- No-copy eligibility depends on the probed OS page size and the [Metal buffer contract](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29).

**Decisions**
- *Dual MoE prefill and batching dispatch.* **Route `tile < 16` to `k_trellis_mm_moe_simt` and `tile >= 16` to tiled `simdgroup_matrix` / `matmul2d`.** Empirical L40S benchmarks in `inky-lambda` showed tiled Tensor-Core MoE sped prefill `2.3x` while padding small `B=2..16` multi-lane batches regressed decode; splitting at `MOE_TILE_SIMT_THRESHOLD = 16` captures both wins.
- *Threadgroup memory.* **Use the smaller of the device limit and `32 KiB`.** This bounds each tile even when static and dynamic storage coexist.
- *Optional LoopCD.* **Use Pass 2 and Pass 3 logits.** A zero weight preserves the ordinary decoding path.

- *FV51 projections.* **Share decoded weights across rows in FP32 instead of adding half-precision tile kernels.** Batch and scalar execution then agree exactly.
- *FV51 expert slots.* **Decode each slot, without grouping equal experts first.** On the M2, a version that elected one group for each expert was slower with realistic routing, because few of the 128 slots in a tile share an expert.
- *FV51 lookup tables.* **Read them from the user's file.** They are part of the licensed materials.
- *Trellis scale constant.* **Divide both lookup tables by 36.** It reproduces the embedding tail: the fitted gain is 1.0000 with a row spread below 0.0002. Both tables have the same construction, so the experts and the output tail use the same value.

**Open questions**
- *Independent FV51 logits.* Which independent reference can provide logits for a `check` gate on this family? They would also confirm the divisor 36 for the experts and the output tail. A likelihood sweep over 35 to 38 cannot separate 36 from 37, because Majorana-1S, whose scale is known, shifts by a similar amount under the same change. The [validation notes](../../../docs/validation.md#trellis-scale) give the values.
- *M1–M4 split-K output projection tuning.* Should `wo` (`k_trellis_mm_hash_b1`) default to `n_split = 1` on base `M1`/`M2` (`8–10` GPU cores) and `n_split = 2` on `Pro`/`Max`/`Ultra` (`>= 16` GPU cores) after micro-benchmarking?
- *Metal 4 shader verification.* Since local development hardware is an `M2` (Metal 3), should Metal 4 (`-DMAJOR_METAL_V4`) compilation and parity be gated by an explicit `#[ignore]` hardware test suite run on `M5` runners?
