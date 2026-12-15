// sqrt(2) * cos(pi * k / 18) for the inverse 9-way embedding transform.
constant float MM_DCT[36] = {
    1.4142135624f, 1.3927284806f, 1.3289260488f, 1.2247448714f,
    1.0833504408f, 0.9090389553f, 0.7071067812f, 0.4836895253f,
    0.2455756079f, 0, -0.2455756079f, -0.4836895253f,
    -0.7071067812f, -0.9090389553f, -1.0833504408f, -1.2247448714f,
    -1.3289260488f, -1.3927284806f, -1.4142135624f, -1.3927284806f,
    -1.3289260488f, -1.2247448714f, -1.0833504408f, -0.9090389553f,
    -0.7071067812f, -0.4836895253f, -0.2455756079f, 0,
    0.2455756079f, 0.4836895253f, 0.7071067812f, 0.9090389553f,
    1.0833504408f, 1.2247448714f, 1.3289260488f, 1.3927284806f,
};
kernel void k_trellis_embed(device float *dst [[buffer(0)]],
    device const uint *ids [[buffer(1)]], device const ushort *codes [[buffer(2)]],
    device const uint *rows [[buffer(3)]], device const uint *descs [[buffer(4)]],
    device const half *scale [[buffer(5)]], device const uchar *signs [[buffer(6)]],
    device const half *lut [[buffer(7)]], constant Args &a [[buffer(8)]],
    uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float v[256];
    uint i = g.x * 256 + t;
    uint id = ids[g.y];
    if (id >= MM_VOCAB) {
        dst[g.y * MM_EMBED_DIM + i] = 0.0f;
        return;
    }
    uint word = rows[2 * id], index = rows[2 * id + 1];
    if (index >= 4) {
        dst[g.y * MM_EMBED_DIM + i] = 0.0f;
        return;
    }
    device const uint *d = descs + 8 * index;
    uint bits = d[1];
    if (bits < 1 || bits > 4 || d[3] > 381 || ulong(word) + 144 * bits > a.length / 2) {
        dst[g.y * MM_EMBED_DIM + i] = 0.0f;
        return;
    }
    float x = 0;
    for (uint j = 0; j < 9; j++) {
        uint state = stream_state(codes + word + j * 16 * bits, 16 * bits, t * bits);
        float basis = j == 0 ? 1.0f : MM_DCT[(2 * g.x + 1) * j % 36];
        x += basis * float(lut[d[3] + scalar_index(state, d)]);
    }
    v[t] = butterfly(x, t % MM_SIMD, MM_SIMD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    higher(v, 256, 256, t);
    dst[g.y * MM_EMBED_DIM + i] = v[t] * float(scale[id]) * sign_at(signs, i) / 48;
}

// Four consecutive NV4 weights occupy one aligned word and share a scale.
static inline float4 nv4_quad(device const ushort *codes, uint count, uint i) {
    constexpr float values[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6};
    uint4 bits = (uint4(codes[i / 4]) >> uint4(0, 4, 8, 12)) & 15;
    uint s = ((device const uchar *)codes)[count / 2 + i / 16];
    float scale = ldexp(float((s & 7) + (s >= 8 ? 8 : 0)), max(1, int(s >> 3)) - 10);
    return scale * float4(values[bits.x], values[bits.y], values[bits.z], values[bits.w]);
}

// Four adjacent columns share one vector state or four overlapping scalar states.
// Each iteration advances by whole 16x16 tiles, so the same word offsets apply.
struct Quad {
    uint words, first, second, third, shift, kind, bits;
};

static inline Quad locate_quad(uint kind, uint bits, uint row, uint col) {
    if (kind == 2) { return {0, 0, 0, 0, 0, 2, 0}; }
    bool vec = kind == 3;
    uint words = bits * (vec ? 4 : 16);
    uint k = (row % 16) * 16 + col % 16;
    uint bit = (vec ? k / 4 : k) * bits;
    uint first = bit / 16;
    uint second = first + 1 == words ? 0 : first + 1;
    uint third = second + 1 == words ? 0 : second + 1;
    return {words, first, second, third, bit % 16, kind, bits};
}

static inline uint4 quad_indices(device const ushort *tile, device const uint *d, Quad q) {
    uint pair = (uint(tile[q.first]) << 16) | tile[q.second];
    uint window = pair << q.shift;
    if (q.kind == 3) {
        uint state = window >> 16;
        uint p = state * d[4], r = state * d[5];
        return (uint4(p, p, r, r) >> uint4(16, 24, 16, 24)) & 255;
    }
    // Only 3-bit groups can cross two boundaries (12 + 3*3 + 16 > 32 bits).
    if (q.bits == 3) { window |= uint(tile[q.third]) >> (16 - q.shift); }
    uint4 shifts = 16 - uint4(0, 1, 2, 3) * q.bits;
    uint4 s = (uint4(window) >> shifts) & 65535;
    return (((s * d[4]) & 65535) >> 10) + (((s * d[5]) & 65535) >> 10);
}

static inline bool valid_codes(device const uint *d, constant Args &a) {
    ulong count = ulong(a.width) * a.height;
    ulong words;
    switch (d[0]) {
        case 0:
            if (d[1] < 1 || d[1] > 4 || d[3] > 1145) { return false; }
            words = count * d[1] / 16;
            break;
        case 2:
            words = count / 4 + count / 32;
            break;
        case 3:
            if (d[1] < 2 || d[1] > 10 || d[3] > 1016) { return false; }
            words = count * d[1] / 64;
            break;
        default: return false;
    }
    return ulong(d[2]) + words <= a.length / 2;
}

static inline float4 trellis_quad(device const ushort *codes, device const uint *d,
    device const half *gamma, device const half *lut, device const float *rbs,
    constant Args &a, uint row, uint col, Quad q) {
    if (q.kind == 2) {
        return nv4_quad(codes, a.width * a.height, row * a.width + col);
    }
    uint x = col / 16, y = row / 16;
    uint columns = a.width / 16;
    // The complete stream is bounded by a.length / 2 (at most 2^29 words).
    uint tile = y * columns + x;
    uint4 idx = quad_indices(codes + tile * q.words, d, q);
    device const half *table = lut + d[3];
    float4 w = float4(table[idx.x], table[idx.y], table[idx.z], table[idx.w]);
    uint wave = (a.height / 16 + columns - 1) - (x + y) - uint(x + y >= columns);
    w *= float(gamma[d[6] == 1 ? x : wave]);
    if (a.flags & 2) { w *= rbs[row * (a.width / 256) + col / 256]; }
    return w;
}

// Specialize the inner loop once per matrix, including the variable-rate experts.
template<uint kind, uint bits = 0>
static inline float project_lane(device const float *input, device const ushort *codes,
    device const uint *d, device const half *gamma, device const half *lut,
    device const float *rbs, constant Args &a, uint2 group, uint lane) {
    uint row = group.x;
    Quad q = locate_quad(kind, bits ? bits : d[1], row, lane * 4);
    // The ABI guarantees 16-byte alignment and widths divisible by 16. Each lane
    // accumulates four-column dots in increasing order, then we reduce once.
    device const float4 *src = (device const float4 *)(input + group.y * a.width);
    float acc = 0;
    for (uint i = lane * 4; i < a.width; i += MM_SIMD * 4) {
        float4 w = trellis_quad(codes + d[2], d, gamma, lut, rbs, a, row, i, q);
        acc += dot(w, src[i / 4]);
    }
    return acc;
}

// Reuse decoded weights across up to four adjacent tokens for dense batches,
// preserving the exact dot and reduction order of the single-row kernel.
template<uint kind, uint bits = 0>
static inline void project_shared(device float *out, device const float *input,
    device const ushort *codes, device const uint *d, device const half *gamma, float gain,
    device const half *lut, device const float *rbs, constant Args &a, uint2 group, uint lane) {
    constexpr uint rows = 4;
    uint base = rows * group.y;
    uint count = min(rows, a.batch - base);
    Quad q = locate_quad(kind, bits ? bits : d[1], group.x, lane * 4);
    device const float4 *x = (device const float4 *)(input + base * a.width);
    float acc[rows] = {};
    for (uint i = lane * 4; i < a.width; i += MM_SIMD * 4) {
        float4 w = trellis_quad(codes + d[2], d, gamma, lut, rbs, a, group.x, i, q);
        #pragma unroll
        for (uint j = 0; j < rows; j++) {
            if (j < count) { acc[j] += dot(w, x[(j * a.width + i) / 4]); }
        }
    }
    for (uint j = 0; j < count; j++) {
        float total = simd_sum(acc[j]);
        if (lane == 0) { out[(base + j) * a.height + group.x] = gain * total; }
    }
}

static inline void project(device float *out, device const float *input,
    device const ushort *codes, device const uint *desc, device const half *scales,
    device const float *gain, device const half *lut, device const float *rbs,
    device const uint *ids, constant Args &a, uint2 group, uint lane) {
    if (a.batch > 1 && a.parts == 1 && a.experts == 1) {
        device const uint *d = desc;
        if (!valid_codes(d, a)) {
            uint base = 4 * group.y;
            uint count = min(4u, a.batch - base);
            if (lane == 0) {
                for (uint j = 0; j < count; j++) {
                    out[(base + j) * a.height + group.x] = 0.0f;
                }
            }
            return;
        }
        if (d[0] == 0 && d[1] == 4) {
            project_shared<0, 4>(out, input, codes, d, scales, gain[0], lut, rbs, a, group, lane);
        } else if (d[0] == 0 && d[1] == 2) {
            project_shared<0, 2>(out, input, codes, d, scales, gain[0], lut, rbs, a, group, lane);
        } else if (d[0] == 0) {
            project_shared<0>(out, input, codes, d, scales, gain[0], lut, rbs, a, group, lane);
        } else if (d[0] == 2) {
            project_shared<2>(out, input, codes, d, scales, gain[0], lut, rbs, a, group, lane);
        } else {
            project_shared<3>(out, input, codes, d, scales, gain[0], lut, rbs, a, group, lane);
        }
        return;
    }
    uint m = matrix_id(a, ids, group.y);
    if (m >= a.parts * a.experts) {
        if (lane == 0) { out[group.y * a.height + group.x] = 0.0f; }
        return;
    }
    device const uint *d = desc + 8 * m;
    if (!valid_codes(d, a)) {
        if (lane == 0) { out[group.y * a.height + group.x] = 0.0f; }
        return;
    }
    device const half *gamma = scales + m * ((a.width + a.height) / 16);
    float acc;
    // All attention matrices use four bits. The largest head group uses two.
    if (d[0] == 0 && d[1] == 4) {
        acc = project_lane<0, 4>(input, codes, d, gamma, lut, rbs, a, group, lane);
    } else if (d[0] == 0 && d[1] == 2) {
        acc = project_lane<0, 2>(input, codes, d, gamma, lut, rbs, a, group, lane);
    } else if (d[0] == 0) {
        acc = project_lane<0>(input, codes, d, gamma, lut, rbs, a, group, lane);
    } else if (d[0] == 2) {
        acc = project_lane<2>(input, codes, d, gamma, lut, rbs, a, group, lane);
    } else {
        acc = project_lane<3>(input, codes, d, gamma, lut, rbs, a, group, lane);
    }
    float total = simd_sum(acc);
    if (lane == 0) {
        out[group.y * a.height + group.x] = gain[m] * total;
    }
}

#define MM_PROJECT(NAME)                                                        \
kernel void NAME(device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const ushort *c [[buffer(2)]], device const uint *d [[buffer(3)]],    \
    device const half *s [[buffer(4)]], device const float *gain [[buffer(5)]],  \
    device const half *lut [[buffer(6)]], device const float *rbs [[buffer(7)]], \
    device const uint *ids [[buffer(8)]], constant Args &a [[buffer(9)]],         \
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    project(out, x, c, d, s, gain, lut, rbs, ids, a, g, lane);                   \
}
MM_PROJECT(k_trellis_mm_dec_grp)
MM_PROJECT(k_trellis_mm_hash_b1)
MM_PROJECT(k_trellis_mm_moe_b1)
MM_PROJECT(k_trellis_mm_head_b1)
MM_PROJECT(k_trellis_mm_moe_simt)
