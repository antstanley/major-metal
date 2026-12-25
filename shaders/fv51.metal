// Neutrino-2 weights. Inputs are rotated once, then each SIMD group owns one tile of 32
// output rows and each lane owns one row. A lane reads its packed words in stream order.
// FP32 sums run in column order for every batch size, so batching never changes a result.
#define MM_FV51_TILE 32
#define MM_FV51_ROWS 8
#define MM_FV51_LUT_SCALE 36.0f

constant float FV51_L3[8] = {
    -2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f
};
constant float FV51_L4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
    0.1284f, 0.3880f, 0.6568f, 0.9423f, 1.2562f, 1.6180f, 2.0690f, 2.7326f
};
constant float FV51_L5[32] = {
    -3.2607f, -2.6911f, -2.3177f, -2.0287f, -1.7872f, -1.5762f, -1.3863f, -1.2118f,
    -1.0488f, -0.8946f, -0.7471f, -0.6049f, -0.4667f, -0.3314f, -0.1981f, -0.0659f,
    0.0659f, 0.1981f, 0.3314f, 0.4667f, 0.6049f, 0.7471f, 0.8946f, 1.0488f,
    1.2118f, 1.3863f, 1.5762f, 1.7872f, 2.0287f, 2.3177f, 2.6911f, 3.2607f
};

template<uint bits>
static inline float fv51_level(uint code) {
    return bits == 3 ? FV51_L3[code & 7] : (bits == 4 ? FV51_L4[code & 15] : FV51_L5[code & 31]);
}

// Map a 16-bit state to four signed table values.
static inline float4 fv51_quad(device const uint *lut, uint s) {
    s ^= s >> 8;
    s = (s * 0x88b5) & 65535;
    s ^= s >> 7;
    s = (s * 0xdb2d) & 65535;
    s ^= s >> 9;
    uint4 sign = (uint4(s) << uint4(21, 20, 19, 18)) & 0x80000000u;
    uint entry = rotate(lut[s & 1023], (32 - 8 * (s >> 14)) & 31);
    return as_type<float4>(as_type<uint4>(float4(as_type<char4>(entry))) ^ sign);
}

// A chunk splits its rate into parts of 8, 4, 2 and 1 units. Units of a longer part
// are swapped in pairs, because the publisher stores them as little-endian words.
template<uint rate>
static inline void fv51_units(device const ushort *chunk, uint row, thread uint *h) {
    uint start = 0;
    #pragma unroll
    for (uint size = 8; size > 0; size /= 2) {
        if (rate & size) {
            #pragma unroll
            for (uint j = 0; j < size; j++) {
                h[start + j] = chunk[start * MM_FV51_TILE + row * size + (size > 1 ? j ^ 1 : j)];
            }
            start += size;
        }
    }
}

template<uint rate, uint cap>
static inline void fv51_trellis(device float *out, device const float *x,
    device const ushort *codes, device const half *gain, device const uint *lut,
    constant Args &a, uint src, uint dst, uint n, uint row, uint lane) {
    // Constant loop bounds keep the sums in registers. Absent rows repeat the last one.
    device const float4 *v[cap];
    for (uint r = 0; r < cap; r++) {
        v[r] = (device const float4 *)(x + (src + min(r, n - 1)) * a.width);
    }
    const uint stride = MM_FV51_TILE * rate;
    float4 sum[cap];
    for (uint r = 0; r < cap; r++) { sum[r] = 0; }
    device const ushort *tile = codes + (row / MM_FV51_TILE) * (a.width / 64) * stride;
    uint h[9], last[8];
    h[rate] = 0;
    for (uint k = 0; k < a.width; k += 64) {
        device const ushort *chunk = tile + (k / 64) * stride;
        if (k % 576 == 0) {
            // Each block of 576 weights is cyclic, so it starts with its own last unit.
            fv51_units<rate>(chunk + 8 * stride, lane, last);
            h[0] = last[rate - 1];
        } else {
            h[0] = h[rate];
        }
        fv51_units<rate>(chunk, lane, h + 1);
        #pragma unroll
        for (uint t = 0; t < 16; t++) {
            const uint end = rate * (t + 1), i = (end + 15) / 16;
            uint state = (((h[i - 1] << 16) | h[i]) >> (16 * i - end)) & 65535;
            float4 w = fv51_quad(lut, state);
            #pragma unroll
            for (uint r = 0; r < cap; r++) { sum[r] = fma(w, v[r][k / 4 + t], sum[r]); }
        }
    }
    float scale = float(gain[row]) / MM_FV51_LUT_SCALE;
    for (uint r = 0; r < min(n, cap); r++) {
        out[(dst + r) * a.height + row] = dot(sum[r], float4(1)) * scale;
    }
}

// Scalar codes keep 16 bytes of low bits per row in every block of a chunk. Three- and
// five-bit codes add one plane of high bits after two blocks.
template<uint bits, uint cap>
static inline void fv51_scalar(device float *out, device const float *x,
    device const uchar *codes, device const half *scales, constant Args &a, uint first, uint n,
    uint row, uint lane) {
    device const float4 *v[cap];
    for (uint r = 0; r < cap; r++) {
        v[r] = (device const float4 *)(x + (first + min(r, n - 1)) * a.width);
    }
    const uint low = bits == 3 ? 2 : 4, block = 128 / low;
    const uint chunk = bits == 4 ? 32 : (bits == 5 ? 64 : 128);
    const uint bytes = bits == 4 ? 512 : (bits == 5 ? 1280 : 1536);
    const uint group = bits == 5 ? 64 : 128;
    const uint4 shift = uint4(0, 1, 2, 3);
    float4 sum[cap], part[cap];
    for (uint r = 0; r < cap; r++) { sum[r] = 0; part[r] = 0; }
    uint t = row / MM_FV51_TILE;
    device const uchar *tile = codes + ulong(t) * (a.width / chunk) * bytes;
    device const half *scale = scales + t * (a.width / group) * MM_FV51_TILE + lane;
    for (uint k = 0; k < a.width; k += block) {
        device const uchar *c = tile + (k / chunk) * bytes;
        uint4 lo = *(device const uint4 *)(c + (k % chunk) / block * 512 + lane * 16);
        uint2 hi = 0;
        if (bits != 4) {
            hi = *(device const uint2 *)(c + 1024 + lane * chunk / 8 + (k % chunk) / 64 * 8);
        }
        #pragma unroll
        for (uint j = 0; j < block; j += 4) {
            uint4 q = (uint4(lo[j * low / 32]) >> (j * low % 32 + shift * low)) & ((1u << low) - 1);
            if (bits != 4) {
                uint at = (k + j) % 64;
                q |= ((uint4(hi[at / 32]) >> (at % 32 + shift)) & 1) << low;
            }
            float4 w = float4(fv51_level<bits>(q.x), fv51_level<bits>(q.y),
                fv51_level<bits>(q.z), fv51_level<bits>(q.w));
            #pragma unroll
            for (uint r = 0; r < cap; r++) { part[r] = fma(w, v[r][(k + j) / 4], part[r]); }
        }
        if ((k + block) % group == 0) {
            float s = scale[(k / group) * MM_FV51_TILE];
            for (uint r = 0; r < cap; r++) { sum[r] = fma(part[r], s, sum[r]); part[r] = 0; }
        }
    }
    for (uint r = 0; r < min(n, cap); r++) {
        out[(first + r) * a.height + row] = dot(sum[r], float4(1));
    }
}

template<uint cap>
static inline void fv51_mm(device float *out, device const float *x, device const uchar *codes,
    device const half *scales, device const uint *lut, constant Args &a, uint2 g, uint lane) {
    uint y = g.y * cap, row = g.x * MM_FV51_TILE + lane;
    if (y >= a.batch || row >= a.height) { return; }
    uint n = min(cap, a.batch - y);
    device const ushort *units = (device const ushort *)codes;
    switch (a.tag) {
        case 3: fv51_scalar<3, cap>(out, x, codes, scales, a, y, n, row, lane); break;
        case 4: fv51_scalar<4, cap>(out, x, codes, scales, a, y, n, row, lane); break;
        case 5: fv51_scalar<5, cap>(out, x, codes, scales, a, y, n, row, lane); break;
        case 8: fv51_trellis<8, cap>(out, x, units, scales, lut, a, y, y, n, row, lane); break;
        default: for (uint r = 0; r < n; r++) { out[(y + r) * a.height + row] = 0; }
    }
}

// Separate pipelines keep the single-row path free of the register cost of eight rows.
#define MM_FV51_MM(NAME, CAP)                                                   \
kernel void NAME(device float *out [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const uchar *codes [[buffer(2)]], device const half *scales [[buffer(3)]], \
    device const uint *lut [[buffer(4)]], constant Args &a [[buffer(5)]],       \
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    fv51_mm<CAP>(out, x, codes, scales, lut, a, g, lane);                       \
}
MM_FV51_MM(k_fv51_mm_b1, 1)
MM_FV51_MM(k_fv51_mm_tiled, MM_FV51_ROWS)

// param[0] selects the gate/up (0) or down (1) stage. Bit 0 of flags means that the eight
// slots of a token share one input row. Decoding once per slot is faster than grouping
// slots by expert, because few slots of a tile select the same expert.
kernel void k_fv51_moe(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uchar *codes [[buffer(2)]], device const half *gains [[buffer(3)]],
    device const uint4 *meta [[buffer(4)]], device const uint *lut [[buffer(5)]],
    device const uint *ids [[buffer(6)]], constant Args &a [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint m = ids[g.y], y = g.y, row = g.x * MM_FV51_TILE + lane;
    uint src = a.flags & 1 ? y / MM_TOP_K : y;
    uint rate = 0, start = 0;
    if (m < a.experts) {
        rate = meta[m][a.param[0] & 1];
        start = meta[m][2 + (a.param[0] & 1)];
    }
    bool valid = rate >= 4 && rate <= 8 && start % 4 == 0
        && ulong(start) + ulong(a.height) * a.width * rate / 32 <= a.length;
    if (!valid) {
        out[y * a.height + row] = 0;
        return;
    }
    device const ushort *units = (device const ushort *)(codes + start);
    device const half *gain = gains + m * a.height;
    switch (rate) {
        case 4: fv51_trellis<4, 1>(out, x, units, gain, lut, a, src, y, 1, row, lane); break;
        case 5: fv51_trellis<5, 1>(out, x, units, gain, lut, a, src, y, 1, row, lane); break;
        case 6: fv51_trellis<6, 1>(out, x, units, gain, lut, a, src, y, 1, row, lane); break;
        case 7: fv51_trellis<7, 1>(out, x, units, gain, lut, a, src, y, 1, row, lane); break;
        default: fv51_trellis<8, 1>(out, x, units, gain, lut, a, src, y, 1, row, lane); break;
    }
}

// Rotate one row: signs, a Hadamard transform inside each block, then the mix across blocks.
kernel void k_fv51_rot(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *signs [[buffer(2)]], device const float *mix [[buffer(3)]],
    constant Args &a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[3072];
    uint n = a.width / a.block, base = g.y * a.width;
    for (uint i = tid; i < a.width; i += 256) {
        v[i] = butterfly(x[base + i] * signs[i], tid % MM_SIMD, MM_SIMD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    higher(v, a.width, a.block, tid);
    for (uint i = tid; i < a.width; i += 256) {
        float sum = 0;
        for (uint b = 0; b < n; b++) {
            sum = fma(mix[i / a.block * n + b], v[b * a.block + i % a.block], sum);
        }
        out[base + i] = sum * rsqrt(float(a.block));
    }
}

// The embedding tail stores each cyclic block of 576 weights as 126 big-endian bytes.
static inline float fv51_tail(device const uchar *codes, device const uint *lut, uint i) {
    device const uchar *p = codes + i / 576 * 126;
    uint bit = (7 * (i % 576 / 4 + 1) + 1008 - 16) % 1008, at = bit / 8;
    uint word = uint(p[at]) << 16 | uint(p[(at + 1) % 126]) << 8 | p[(at + 2) % 126];
    return fv51_quad(lut, (word >> (8 - bit % 8)) & 65535)[i % 4] / MM_FV51_LUT_SCALE;
}

static inline float fv51_packed3(device const uchar *codes, uint i) {
    uint at = 3 * i / 8, word = codes[at];
    if (3 * i % 8 > 5) { word |= uint(codes[at + 1]) << 8; }
    return fv51_level<3>(word >> (3 * i % 8));
}

kernel void k_fv51_embed(device float *out [[buffer(0)]], device const uint *ids [[buffer(1)]],
    device const uchar *tiers [[buffer(2)]], device const uint *rows [[buffer(3)]],
    device const uchar *q4 [[buffer(4)]], device const half *s4 [[buffer(5)]],
    device const uchar *q3 [[buffer(6)]], device const half *s3 [[buffer(7)]],
    device const uchar *tail [[buffer(8)]], device const half *gain [[buffer(9)]],
    device const float *plain [[buffer(10)]], device const uint *lut [[buffer(11)]],
    device const float *signs [[buffer(12)]], device const float *mix [[buffer(13)]],
    constant Args &a [[buffer(14)]], uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[MM_EMBED_DIM];
    const uint4 limits = uint4(16384, 32768, 150848, 58);
    uint id = ids[g.y], base = g.y * MM_EMBED_DIM;
    uint tier = id < MM_VOCAB ? tiers[id] : 4;
    uint row = tier < 4 ? rows[id] : 0;
    bool valid = tier < 4 && row < limits[tier & 3];
    if (!valid || tier == 3) {
        for (uint i = tid; i < MM_EMBED_DIM; i += 256) {
            out[base + i] = valid ? plain[row * MM_EMBED_DIM + i] : 0;
        }
        return;
    }
    for (uint i = tid; i < MM_EMBED_DIM; i += 256) {
        float w;
        if (tier == 0) {
            w = fv51_level<4>(q4[row * 1152 + i / 2] >> (4 * (i % 2))) * s4[row * 18 + i / 128];
        } else if (tier == 1) {
            w = fv51_packed3(q3 + row * 864, i) * s3[row * 18 + i / 128];
        } else {
            w = fv51_tail(tail + row * 504, lut, i) * gain[row];
        }
        v[i] = butterfly(w, tid % MM_SIMD, MM_SIMD);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    higher(v, MM_EMBED_DIM, 256, tid);
    for (uint i = tid; i < MM_EMBED_DIM; i += 256) {
        float sum = 0;
        for (uint b = 0; b < 9; b++) { sum = fma(mix[b * 9 + i / 256], v[b * 256 + i % 256], sum); }
        out[base + i] = sum * signs[i] / 16;
    }
}

kernel void k_fv51_gather(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
    device const uint *rows [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= MM_VOCAB) { return; }
    uint row = rows[i];
    out[i] = row < MM_VOCAB ? 30 * tanh(x[row] / 30) : 0;
}
