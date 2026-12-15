kernel void k_trellis_head_dense(device float *dst [[buffer(0)]],
    device const float *x [[buffer(1)]], device const float *w [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    for (uint i = lane; i < MM_EMBED_DIM; i += MM_SIMD) {
        sum += x[i] * w[row * MM_EMBED_DIM + i];
    }
    float total = simd_sum(sum);
    if (lane == 0) { dst[row] = total; }
}

kernel void k_trellis_head_gather(device float *dst [[buffer(0)]],
    device const float *first [[buffer(1)]], device const float *second [[buffer(2)]],
    device const float *third [[buffer(3)]], device const float *dense [[buffer(4)]],
    device const float *scale [[buffer(5)]], device const uint *idx [[buffer(6)]],
    constant Args &a [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= MM_VOCAB) { return; }
    uint k = idx[i];
    float x = 0;
    if (k < 138224) { x = first[k]; }
    else if (k < 170768) { x = second[k - 138224]; }
    else if (k < 200000) { x = third[k - 170768]; }
    else if (k < MM_VOCAB) { x = dense[k - 200000]; }
    if (k < 200000) { x *= scale[k]; }
    dst[i] = 30 * tanh(x / 30);
}

#ifdef MAJOR_METAL_V4
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
typedef uint Accumulator;
#else
#include <metal_simdgroup_matrix>
struct Accumulator { simdgroup_float8x8 lo, hi; };
#endif

struct Tile {
    half x[128];
    half w[256];
    float y[128];
};
static inline void clear_tile(threadgroup Tile &tile, thread Accumulator &acc, uint lane) {
#ifdef MAJOR_METAL_V4
    for (uint i = lane; i < 128; i += 32) { tile.y[i] = 0; }
#else
    acc.lo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc.hi = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
}

static inline void product(threadgroup Tile &tile, thread Accumulator &acc) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef MAJOR_METAL_V4
    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto desc = matmul2d_descriptor(8, 16, 16, false, false, false, mode);
    matmul2d<desc, execution_simdgroup> op;
    auto x = tensor(&tile.x[0], extents<int, 16, 8>{});
    auto w = tensor(&tile.w[0], extents<int, 16, 16>{});
    auto y = tensor(&tile.y[0], extents<int, 16, 8>{});
    op.run(x, w, y);
#else
    simdgroup_half8x8 lhs, rhs;
    for (uint offset = 0; offset < 16; offset += 8) {
        simdgroup_load(lhs, tile.x + offset, 16);
        simdgroup_load(rhs, tile.w + offset * 16, 16);
        simdgroup_multiply_accumulate(acc.lo, lhs, rhs, acc.lo);
        simdgroup_load(rhs, tile.w + offset * 16 + 8, 16);
        simdgroup_multiply_accumulate(acc.hi, lhs, rhs, acc.hi);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void finish_tile(threadgroup Tile &tile, thread Accumulator &acc) {
#ifndef MAJOR_METAL_V4
    simdgroup_store(acc.lo, tile.y, 16);
    simdgroup_store(acc.hi, tile.y + 8, 16);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void k_trellis_wdec_fp16(device half *out [[buffer(0)]],
    device const ushort *codes [[buffer(1)]], device const uint *d [[buffer(2)]],
    device const half *gamma [[buffer(3)]], device const float *gain [[buffer(4)]],
    device const half *lut [[buffer(5)]], device const float *rbs [[buffer(6)]],
    constant Args &a [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (!valid_codes(d, a)) { return; }
    Quad q = locate_quad(d[0], d[1], row, lane * 4);
    device half4 *dst = (device half4 *)(out + row * a.width);
    for (uint k = lane * 4; k < a.width; k += MM_SIMD * 4) {
        float4 v = trellis_quad(codes + d[2], d, gamma, lut, rbs, a, row, k, q);
        dst[k / 4] = half4(v * gain[0]);
    }
}

kernel void k_trellis_gemm_f16(device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]], device const half *w [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Tile tile;
    Accumulator acc;
    clear_tile(tile, acc, lane);
    for (uint k = 0; k < a.width; k += 16) {
        for (uint i = lane; i < 256; i += 32) {
            if (i < 128) {
                tile.x[i] = half(x[(g.y * 8 + i / 16) * a.width + k + i % 16]);
            }
            tile.w[i] = w[(g.x * 16 + i % 16) * a.width + k + i / 16];
        }
        product(tile, acc);
    }
    finish_tile(tile, acc);
    for (uint i = lane; i < 128; i += 32) {
        out[(g.y * 8 + i / 16) * a.height + g.x * 16 + i % 16] = tile.y[i];
    }
}

// Elect one dispatch per eight occurrences of an expert. The election and
// partial-tile mask are uniform across the group, including during barriers.
static inline uint route_rows(constant Args &a, device const uint *ids, uint y,
    thread uint *rows, thread uint &matrix) {
    if (a.experts == 1) {
        matrix = 0;
        for (uint i = 0; i < 8; i++) { rows[i] = y * 8 + i; }
        return min(8u, a.batch - 8 * y);
    }
    matrix = matrix_id(a, ids, y);
    if (matrix >= a.experts * a.parts) { return 0; }
    uint count = 0;
    for (uint i = y % a.parts; i < y; i += a.parts) {
        count += uint(matrix_id(a, ids, i) == matrix);
    }
    if (count % 8) { return 0; }
    count = 0;
    for (uint i = y; i < a.batch * a.parts && count < 8; i += a.parts) {
        if (matrix_id(a, ids, i) == matrix) { rows[count++] = i; }
    }
    return count;
}

kernel void k_trellis_mm_moe_tiled(device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]], device const ushort *codes [[buffer(2)]],
    device const uint *desc [[buffer(3)]], device const half *scales [[buffer(4)]],
    device const float *gain [[buffer(5)]], device const half *lut [[buffer(6)]],
    device const float *rbs [[buffer(7)]], device const uint *ids [[buffer(8)]],
    constant Args &a [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint m, rows[8];
    uint n = route_rows(a, ids, g.y, rows, m);
    if (!n) { return; }
    device const uint *d = desc + 8 * m;
    if (!valid_codes(d, a)) { return; }
    device const half *gamma = scales + m * ((a.width + a.height) / 16);
    // Each lane fills two groups of four weights in a transposed 16x16 tile.
    uint row = g.x * 16 + lane % 16;
    uint col = (lane / 16) * 4;
    Quad lo = locate_quad(d[0], d[1], row, col);
    Quad hi = locate_quad(d[0], d[1], row, col + 8);
    threadgroup Tile tile;
    Accumulator acc;
    clear_tile(tile, acc, lane);
    for (uint k = 0; k < a.width; k += 16) {
        float4 first = trellis_quad(codes + d[2], d, gamma, lut, rbs, a, row, k + col, lo);
        float4 last = trellis_quad(codes + d[2], d, gamma, lut, rbs, a, row, k + col + 8, hi);
        for (uint j = 0; j < 4; j++) {
            uint r = col + j;
            uint i = r * 16 + lane % 16;
            tile.x[i] = r < n ? half(x[rows[r] * a.width + k + lane % 16]) : half(0);
            tile.w[i] = half(first[j]);
            tile.w[i + 128] = half(last[j]);
        }
        product(tile, acc);
    }
    finish_tile(tile, acc);
    for (uint i = lane; i < 16 * n; i += 32) {
        out[rows[i / 16] * a.height + g.x * 16 + i % 16] = tile.y[i] * gain[m];
    }
}

kernel void k_q4k_gemm_prefill(device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device const uint *ids [[buffer(3)]], constant Args &a [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint m, rows[8];
    uint n = route_rows(a, ids, g.y, rows, m);
    if (!n) { return; }
    threadgroup Tile tile;
    Accumulator acc;
    clear_tile(tile, acc, lane);
    for (uint k = 0; k < a.width; k += 16) {
        for (uint i = lane; i < 256; i += 32) {
            uint r = i / 16;
            if (r < 8) {
                tile.x[i] = r < n ? half(x[rows[r] * a.width + k + i % 16]) : half(0);
            }
            ulong row = ulong(m) * a.height + g.x * 16 + i % 16;
            tile.w[i] = half(quant_at(w + row * a.length, a.tag, k + r));
        }
        product(tile, acc);
    }
    finish_tile(tile, acc);
    for (uint i = lane; i < 16 * n; i += 32) {
        out[rows[i / 16] * a.height + g.x * 16 + i % 16] = tile.y[i];
    }
}
