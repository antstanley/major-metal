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
    uint id = ids[g.y];
    if (id >= MM_VOCAB) { return; }
    uint word = rows[2 * id], index = rows[2 * id + 1];
    if (index >= 4) { return; }
    device const uint *d = descs + 8 * index;
    uint bits = d[1];
    if (bits < 1 || bits > 4 || d[3] > 381 || ulong(word) + 144 * bits > a.length / 2) {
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
    uint i = g.x * 256 + t;
    dst[g.y * MM_EMBED_DIM + i] = v[t] * float(scale[id]) * sign_at(signs, i) / 48;
}

static inline float nv4(device const uchar *bytes, uint count, uint i) {
    constexpr float magnitudes[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    uint bits = (bytes[i / 2] >> ((i % 2) * 4)) & 15;
    uint s = bytes[count / 2 + i / 16];
    float scale = ldexp(float((s & 7) + (s >= 8 ? 8 : 0)), max(1, int(s >> 3)) - 10);
    return scale * (bits & 8 ? -1 : 1) * magnitudes[bits & 7];
}

// The stream wraps inside a 16 by 16 tile. Products have modular 32-bit arithmetic.
static inline float decode_one(device const ushort *codes, device const uint *d,
    device const half *lut, uint tile, uint k) {
    bool vector = d[0] == 3;
    uint count = d[1] * (vector ? 4 : 16);
    uint bit = (vector ? k / 4 : k) * d[1];
    uint s = stream_state(codes + ulong(tile) * count, count, bit);
    uint index = scalar_index(s, d);
    if (vector) {
        uint mult = k % 4 < 2 ? d[4] : d[5];
        index = ((s * mult) >> (16 + (k % 2) * 8)) & 255;
    }
    return float(lut[d[3] + index]);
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

static inline float trellis_weight(device const ushort *codes, device const uint *d,
    device const half *gamma, device const half *lut, device const float *rbs,
    constant Args &a, uint row, uint col) {
    if (d[0] == 2) {
        return nv4((device const uchar *)codes, a.width * a.height, row * a.width + col);
    }
    uint x = col / 16, y = row / 16;
    uint columns = a.width / 16;
    uint tile = y * columns + x;
    uint wave = (a.height / 16 + columns - 1) - (x + y) - uint(x + y >= columns);
    float w = decode_one(codes, d, lut, tile, row % 16 * 16 + col % 16);
    w *= float(gamma[d[6] == 1 ? x : wave]);
    if (a.flags & 2) { w *= rbs[row * (a.width / 256) + col / 256]; }
    return w;
}

static inline void project(device float *out, device const float *input,
    device const ushort *codes, device const uint *desc, device const half *scales,
    device const float *gain, device const half *lut, device const float *rbs,
    device const uint *ids, constant Args &a, uint2 group, uint lane) {
    uint m = matrix_id(a, ids, group.y);
    if (m >= a.parts * a.experts) { return; }
    device const uint *d = desc + 8 * m;
    if (!valid_codes(d, a)) { return; }
    device const half *gamma = scales + m * ((a.width + a.height) / 16);
    float acc = 0;
    // Fixed lane-strided reduction, including wo. No state spans two SIMD groups.
    for (uint i = lane; i < a.width; i += MM_SIMD) {
        float w = trellis_weight(codes + d[2], d, gamma, lut, rbs, a, group.x, i);
        acc += w * input[group.y * a.width + i];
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
