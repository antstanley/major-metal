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
using MatmulV4 = matmul2d<
    matmul2d_descriptor(
        8, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroup>;
using TileTensorX = tensor<threadgroup half, extents<int, 16, 8>, tensor_inline>;
using TileTensorW = tensor<threadgroup half, extents<int, 16, 16>, tensor_inline>;
using Accumulator = MatmulV4::cooperative_tensor_destination_t<TileTensorX, TileTensorW, float>;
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
    (void)tile;
    (void)lane;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) { acc[i] = 0.0f; }
    }
#else
    acc.lo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc.hi = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
}

static inline void product(threadgroup Tile &tile, thread Accumulator &acc) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef MAJOR_METAL_V4
    MatmulV4 op;
    auto x = tensor(&tile.x[0], extents<int, 16, 8>{});
    auto w = tensor(&tile.w[0], extents<int, 16, 16>{});
    op.run(x, w, acc);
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
#ifdef MAJOR_METAL_V4
    auto y = tensor(&tile.y[0], extents<int, 16, 8>{});
    acc.store(y);
#else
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
    device half4 *dst = (device half4 *)(out + row * a.width);
    if (!valid_codes(d, a)) {
        for (uint k = lane * 4; k < a.width; k += MM_SIMD * 4) {
            dst[k / 4] = half4(0);
        }
        return;
    }
    Quad q = locate_quad(d[0], d[1], row, lane * 4);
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
            uint row = i / 16;
            uint col = i % 16;
            if (i < 128) {
                tile.x[i] = half(x[(g.y * 8 + row) * a.width + k + col]);
            }
            tile.w[col * 16 + row] = w[(g.x * 16 + row) * a.width + k + col];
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
    thread uint *rows, thread uint &matrix, uint lane) {
    if (a.experts == 1) {
        matrix = 0;
        for (uint i = 0; i < 8; i++) { rows[i] = y * 8 + i; }
        return min(8u, a.batch - 8 * y);
    }
    matrix = matrix_id(a, ids, y);
    if (matrix >= a.experts * a.parts) { return 0; }
    uint count = 0;
    // Each group is one SIMD. Count earlier occurrences in parallel, then
    // consume the masks in lane order so the row ordering stays stable.
    uint slot = y / a.parts;
    for (uint start = 0; start < slot; start += MM_SIMD) {
        uint i = start + lane;
        count += uint(i < slot && ids[i] == matrix / a.parts);
    }
    if (simd_sum(count) % 8) { return 0; }
    count = 0;
    for (uint start = slot; start < a.batch && count < 8; start += MM_SIMD) {
        uint i = start + lane;
        uint mask = simd_sum(i < a.batch && ids[i] == matrix / a.parts ? 1u << lane : 0u);
        for (uint j = 0; j < 8 && mask && count < 8; j++) {
            rows[count++] = (start + ctz(mask)) * a.parts + y % a.parts;
            mask &= mask - 1;
        }
    }
    return count;
}

// A tile with a single routed row needs no padding or matrix barriers.
// Two lanes cover each output, splitting sixteen columns into two halves.
template<uint kind>
static inline float single_tile(device const float *x, device const ushort *codes,
    device const uint *d, device const half *gamma, device const half *lut,
    device const float *rbs, constant Args &a, uint row, uint col) {
    Quad lo = locate_quad(kind, d[1], row, col);
    Quad hi = locate_quad(kind, d[1], row, col + 4);
    device const float4 *v = (device const float4 *)x;
    float sum = 0;
    for (uint k = col; k < a.width; k += 16) {
        half4 w0 = half4(trellis_quad(codes, d, gamma, lut, rbs, a, row, k, lo));
        half4 w1 = half4(trellis_quad(codes, d, gamma, lut, rbs, a, row, k + 4, hi));
        sum += dot(float4(w0), float4(half4(v[k / 4])));
        sum += dot(float4(w1), float4(half4(v[k / 4 + 1])));
    }
    return sum + simd_shuffle_xor(sum, 16);
}

template<uint kind>
static inline void routed_tile(device float *out, device const float *x,
    device const ushort *codes, device const uint *d, device const half *gamma, float gain,
    device const half *lut, device const float *rbs, constant Args &a, thread const uint *rows,
    uint n, uint column, uint lane, threadgroup Tile &tile) {
    // Each lane fills two groups of four weights in a transposed 16x16 tile.
    uint row = column + lane % 16;
    if (n == 1) {
        device const float *src = x + rows[0] * a.width;
        float sum = single_tile<kind>(src, codes, d, gamma, lut, rbs, a, row, (lane / 16) * 8);
        if (lane < 16) { out[rows[0] * a.height + row] = sum * gain; }
        return;
    }
    uint col = (lane / 16) * 4;
    Quad lo = locate_quad(kind, d[1], row, col);
    Quad hi = locate_quad(kind, d[1], row, col + 8);
    Accumulator acc;
    clear_tile(tile, acc, lane);
    for (uint k = 0; k < a.width; k += 16) {
        float4 first = trellis_quad(codes, d, gamma, lut, rbs, a, row, k + col, lo);
        float4 last = trellis_quad(codes, d, gamma, lut, rbs, a, row, k + col + 8, hi);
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
        out[rows[i / 16] * a.height + column + i % 16] = tile.y[i] * gain;
    }
}

kernel void k_trellis_mm_moe_tiled(device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]], device const ushort *codes [[buffer(2)]],
    device const uint *desc [[buffer(3)]], device const half *scales [[buffer(4)]],
    device const float *gain [[buffer(5)]], device const half *lut [[buffer(6)]],
    device const float *rbs [[buffer(7)]], device const uint *ids [[buffer(8)]],
    constant Args &a [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint m, rows[8];
    uint n = route_rows(a, ids, g.y, rows, m, lane);
    if (!n) {
        if (m >= a.experts * a.parts && lane < 16) {
            out[g.y * a.height + g.x * 16 + lane] = 0.0f;
        }
        return;
    }
    device const uint *d = desc + 8 * m;
    if (!valid_codes(d, a)) {
        for (uint i = lane; i < 16 * n; i += 32) {
            out[rows[i / 16] * a.height + g.x * 16 + i % 16] = 0.0f;
        }
        return;
    }
    device const half *gamma = scales + m * ((a.width + a.height) / 16);
    threadgroup Tile tile;
    device const ushort *base = codes + d[2];
    if (d[0] == 3) {
        routed_tile<3>(out, x, base, d, gamma, gain[m], lut, rbs, a, rows, n, g.x * 16, lane, tile);
    } else if (d[0] == 2) {
        routed_tile<2>(out, x, base, d, gamma, gain[m], lut, rbs, a, rows, n, g.x * 16, lane, tile);
    } else {
        routed_tile<0>(out, x, base, d, gamma, gain[m], lut, rbs, a, rows, n, g.x * 16, lane, tile);
    }
}

template<uint tag>
static inline void q4k_gemm_run(device float *out, device const float *x,
    device const uchar *w, constant Args &a, thread const uint *rows,
    uint m, uint n, uint column, uint lane, threadgroup Tile &tile) {
    Accumulator acc;
    clear_tile(tile, acc, lane);
    uint col = lane & 15;
    uint pair = lane >> 4;
    uint leader = pair << 4;
    ulong row_base = ulong(m) * a.height + column;
    for (uint k = 0; k < a.width; k += 16) {
        for (uint i = lane; i < 128; i += 32) {
            uint r = i / 16;
            tile.x[i] = r < n ? half(x[rows[r] * a.width + k + (i & 15)]) : half(0);
        }
        for (uint rr = 0; rr < 16; rr += 2) {
            uint r_out = rr + pair;
            device const uchar *row_ptr = w + (row_base + r_out) * a.length;
            float val = 0.0f;
            if (tag == 0) {
                val = ((device const float *)row_ptr)[k + col];
            } else if (tag == 1) {
                val = float(((device const half *)row_ptr)[k + col]);
            } else if (tag == 30) {
                val = as_type<float>(uint(((device const ushort *)row_ptr)[k + col]) << 16);
            } else if (tag == 8) {
                device const uchar *b = row_ptr + 34 * (k / 32);
                float d = simd_shuffle(col == 0 ? read_half(b) : 0.0f, leader);
                val = d * float(as_type<char>(b[2 + (k % 32) + col]));
            } else if (tag == 6) {
                device const uchar *b = row_ptr + 22 * (k / 32);
                float d = simd_shuffle(col == 0 ? read_half(b) : 0.0f, leader);
                uint off = (k % 32) + col;
                uint low = b[6 + col] >> (4 * (off >> 4));
                uint high = b[2 + (off >> 3)] >> (off & 7);
                val = d * float(int((low & 15) + 16 * (high & 1)) - 16);
            } else if (tag == 12) {
                device const uchar *b = row_ptr + 144 * (k / 256);
                uint sub = k % 256;
                uint grp = sub / 32;
                float sc = 0.0f, mn = 0.0f;
                if (col == 0) {
                    device const uchar *meta = b + 4;
                    uint s = grp < 4 ? (meta[grp] & 63) :
                        ((meta[grp + 4] & 15) | ((meta[grp - 4] >> 6) << 4));
                    uint mv = grp < 4 ? (meta[grp + 4] & 63) :
                        ((meta[grp + 4] >> 4) | ((meta[grp] >> 6) << 4));
                    sc = read_half(b) * float(s);
                    mn = read_half(b + 2) * float(mv);
                }
                sc = simd_shuffle(sc, leader);
                mn = simd_shuffle(mn, leader);
                uint q = b[16 + (grp / 2) * 32 + (sub % 32) + col];
                val = sc * float((q >> (4 * (grp & 1))) & 15) - mn;
            } else if (tag == 14) {
                device const uchar *b = row_ptr + 210 * (k / 256);
                uint sub = k % 256;
                uint h = sub / 128;
                uint grp = (sub / 32) % 4;
                uint off32 = (sub % 32) + col;
                float sc = col == 0 ?
                    (read_half(b + 208) * float(as_type<char>(b[192 + sub / 16]))) : 0.0f;
                sc = simd_shuffle(sc, leader);
                uint low = b[h * 64 + (grp & 1) * 32 + off32] >> (4 * (grp >> 1));
                uint high = b[128 + h * 32 + off32] >> (2 * grp);
                int q = int((low & 15) + ((high & 3) << 4)) - 32;
                val = sc * float(q);
            } else {
                val = quant_at(row_ptr, a.tag, k + col);
            }
            tile.w[col * 16 + r_out] = half(val);
        }
        product(tile, acc);
    }
    finish_tile(tile, acc);
    for (uint i = lane; i < 16 * n; i += 32) {
        out[rows[i / 16] * a.height + column + i % 16] = tile.y[i];
    }
}

kernel void k_q4k_gemm_prefill(device float *out [[buffer(0)]],
    device const float *x [[buffer(1)]], device const uchar *w [[buffer(2)]],
    device const uint *ids [[buffer(3)]], constant Args &a [[buffer(4)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint m, rows[8];
    uint n = route_rows(a, ids, g.y, rows, m, lane);
    if (!n) {
        if (m >= a.experts * a.parts && lane < 16) {
            out[g.y * a.height + g.x * 16 + lane] = 0.0f;
        }
        return;
    }
    threadgroup Tile tile;
    switch (a.tag) {
        case 0: q4k_gemm_run<0>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 1: q4k_gemm_run<1>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 30: q4k_gemm_run<30>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 6: q4k_gemm_run<6>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 8: q4k_gemm_run<8>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 12: q4k_gemm_run<12>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        case 14: q4k_gemm_run<14>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
        default: q4k_gemm_run<99>(out, x, w, a, rows, m, n, g.x * 16, lane, tile); break;
    }
}
