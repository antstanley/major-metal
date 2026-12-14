static inline float read_half(device const uchar *p) {
    return float(as_type<half>(ushort(p[0] | uint(p[1]) << 8)));
}

static inline float q4k(device const uchar *p, uint i) {
    uint group = i / 32;
    device const uchar *meta = p + 4;
    uint s = group < 4 ? meta[group] & 63 :
        (meta[group + 4] & 15) | ((meta[group - 4] >> 6) << 4);
    uint m = group < 4 ? meta[group + 4] & 63 :
        (meta[group + 4] >> 4) | ((meta[group] >> 6) << 4);
    uint q = p[16 + (group / 2) * 32 + i % 32];
    return read_half(p) * s * ((q >> (4 * (group % 2))) & 15) - read_half(p + 2) * m;
}

static inline float q6k(device const uchar *p, uint i) {
    uint h = i / 128, g = (i / 32) % 4, lane = i % 32;
    uint low = p[h * 64 + (g % 2) * 32 + lane] >> (4 * (g / 2));
    uint high = p[128 + h * 32 + lane] >> (2 * g);
    int value = int((low & 15) + ((high & 3) << 4)) - 32;
    return read_half(p + 208) * as_type<char>(p[192 + i / 16]) * value;
}

static inline float quant_at(device const uchar *p, uint tag, uint i) {
    switch (tag) {
        case 0: return ((device const float *)p)[i];
        case 1: return read_half(p + i * 2);
        case 30: return as_type<float>(uint(((device const ushort *)p)[i]) << 16);
        case 12: return q4k(p + 144 * (i / 256), i % 256);
        case 14: return q6k(p + 210 * (i / 256), i % 256);
        case 8: {
            device const uchar *b = p + 34 * (i / 32);
            return read_half(b) * as_type<char>(b[2 + i % 32]);
        }
        case 6: {
            device const uchar *b = p + 22 * (i / 32);
            uint low = b[6 + i % 16] >> (4 * ((i / 16) % 2));
            uint high = b[2 + (i / 8) % 4] >> (i % 8);
            return read_half(b) * (int((low & 15) + 16 * (high & 1)) - 16);
        }
        default: return 0;
    }
}

kernel void k_q4k_embed(device float *dst [[buffer(0)]],
    device const uint *ids [[buffer(1)]], device const uchar *w [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    uint id = ids[g.y];
    if (id < MM_VOCAB && g.x < a.width) {
        dst[g.y * a.width + g.x] = quant_at(w + a.length * id, a.tag, g.x);
    }
}

static inline void quant_mm(device float *dst, device const float *x, device const uchar *w,
    device const uint *ids, constant Args &a, uint2 g, uint lane) {
    uint expert = a.experts == 1 ? 0 : ids[g.y];
    if (expert >= a.experts) { return; }
    device const uchar *row = w + (ulong(expert) * a.height + g.x) * a.length;
    float total = 0;
    device const float *v = x + g.y * a.width;
    // The router and loop controls use FP32 throughout. Keep their lane order.
    if (a.tag == 0) {
        device const float *f = (device const float *)row;
        #pragma unroll 4
        for (uint i = lane; i < a.width; i += MM_SIMD) {
            total += v[i] * f[i];
        }
    } else {
        for (uint i = lane; i < a.width; i += MM_SIMD) {
            total += v[i] * quant_at(row, a.tag, i);
        }
    }
    float value = simd_sum(total);
    if (lane == 0) {
        dst[g.y * a.height + g.x] = value;
    }
}

#define MM_QUANT(NAME)                                                        \
kernel void NAME(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const uchar *w [[buffer(2)]], device const uint *ids [[buffer(3)]],   \
    constant Args &a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],   \
    uint lane [[thread_index_in_simdgroup]]) {                                 \
    quant_mm(dst, x, w, ids, a, g, lane);                                      \
}
MM_QUANT(k_q4k_mm_dec)
MM_QUANT(k_q4k_moe_dec)
MM_QUANT(k_q6k_head)
