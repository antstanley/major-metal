// Signs of the symmetric order-12 transform, measured with basis vectors.
constant uint H12[12] = {
    0xffd, 0x554, 0xc37, 0x691, 0x0df, 0xa45,
    0x373, 0x919, 0xdc3, 0x469, 0x70f, 0x1a5
};

static inline float factor(uint n, uint i, uint j) {
    if (n == 12) {
        return (H12[i] >> j & 1) ? 1.0f : -1.0f;
    }
    if (i == 0 || j == 0) { return 1; }
    // Paley construction over F19, with a negative diagonal.
    uint d = (i + 19 - j) % 19;
    for (uint k = 1; k <= 9; k++) {
        if (k * k % 19 == d) { return 1; }
    }
    return -1;
}

static inline float butterfly(float x, uint lane, uint size) {
    for (uint step = 1; step < size; step *= 2) {
        float other = simd_shuffle_xor(x, step);
        x = other + (lane & step ? -x : x);
    }
    return x;
}

// Each pair is owned by one thread. A barrier separates successive butterfly stages.
static inline void higher(threadgroup float *v, uint n, uint radix, uint tid) {
    for (uint step = 32; step < radix; step *= 2) {
        for (uint p = tid; p < n / 2; p += 256) {
            uint a = p + (p / step) * step;
            float x = v[a], y = v[a + step];
            v[a] = x + y;
            v[a + step] = x - y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Majorana-1S uses these fixed radices. Let the compiler fold the order,
// butterfly stages and sign matrix, retaining a generic path for other sizes.
template<uint fixed_block>
static inline void rotate(device float *dst, device const float *src,
    device const uchar *signs, device const float *io, device const uint *desc,
    device const uint *ids, constant Args &a, uint2 group, uint tid,
    threadgroup float *v, bool out) {
    uint m = matrix_id(a, ids, group.y);
    uint n = fixed_block ? fixed_block : a.block, len = out ? a.height : a.width;
    uint start = group.x * n, base = group.y * len + start;
    if (m >= a.experts * a.parts) {
        for (uint i = tid; i < n; i += 256) { dst[base + i] = 0.0f; }
        return;
    }
    uint sign_base = (a.width + a.height) * m + (out ? a.width : 0) + start;
    if (n == 1 || desc[8 * m] == 2) {
        for (uint i = tid; i < n; i += 256) { dst[base + i] = src[base + i]; }
        return;
    }
    uint order = n % 12 == 0 ? 12 : (n % 20 == 0 ? 20 : 1);
    uint radix = n / order;
    for (uint i = tid; i < n; i += 256) {
        float x = src[base + i];
        if (!out) {
            x *= sign_at(signs, sign_base + i);
            if (a.flags & 1) { x *= io[sign_base + i]; }
        }
        // An order-20 block of 320 has two independent butterflies per SIMD group.
        v[i] = butterfly(x, tid % MM_SIMD, min(radix, uint(MM_SIMD)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    higher(v, n, radix, tid);
    for (uint i = tid; i < n; i += 256) {
        float x = v[i];
        if (order > 1) {
            x = 0;
            for (uint j = 0; j < order; j++) {
                x += factor(order, i / radix, j) * v[j * radix + i % radix];
            }
        }
        if (out) {
            x *= sign_at(signs, sign_base + i);
            if (a.flags & 1) { x *= io[sign_base + i]; }
        }
        dst[base + i] = x * rsqrt(float(n));
    }
}

#define MM_ROT(NAME, OUT)                                                       \
kernel void NAME(device float *dst [[buffer(0)]],                               \
    device const float *src [[buffer(1)]], device const uchar *signs [[buffer(2)]], \
    device const float *io [[buffer(3)]], device const uint *d [[buffer(4)]],    \
    device const uint *ids [[buffer(5)]], constant Args &a [[buffer(6)]],        \
    uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) { \
    threadgroup float v[3072];                                                  \
    if (a.block == 384) { rotate<384>(dst, src, signs, io, d, ids, a, g, t, v, OUT); } \
    else if (a.block == 768) { rotate<768>(dst, src, signs, io, d, ids, a, g, t, v, OUT); } \
    else if (a.block == 3072) { rotate<3072>(dst, src, signs, io, d, ids, a, g, t, v, OUT); } \
    else if (a.block == 1024) { rotate<1024>(dst, src, signs, io, d, ids, a, g, t, v, OUT); } \
    else if (a.block == 32) { rotate<32>(dst, src, signs, io, d, ids, a, g, t, v, OUT); } \
    else { rotate<0>(dst, src, signs, io, d, ids, a, g, t, v, OUT); }                       \
}
MM_ROT(k_trellis_rot_in, false)
MM_ROT(k_trellis_rot_in_grp, false)
MM_ROT(k_trellis_rot_out, true)
MM_ROT(k_trellis_rot_out_grp, true)
