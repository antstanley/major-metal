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
    if (g.x < a.width) {
        uint id = ids[g.y];
        dst[g.y * a.width + g.x] = id < MM_VOCAB ? quant_at(w + a.length * id, a.tag, g.x) : 0.0f;
    }
}

static inline void quant_mm(device float *dst, device const float *x, device const uchar *w,
    device const uint *ids, constant Args &a, uint2 g, uint lane) {
    uint expert = a.experts == 1 ? 0 : ids[g.y];
    if (expert >= a.experts) {
        if (lane == 0) { dst[g.y * a.height + g.x] = 0.0f; }
        return;
    }
    device const uchar *row = w + (ulong(expert) * a.height + g.x) * a.length;
    float total = 0;
    device const float *v = x + g.y * a.width;
    // Specialize once per tag and decode block headers once per block/superblock.
    // The router and loop controls use FP32 throughout; keep their lane order.
    switch (a.tag) {
        case 0: {
            device const float *f = (device const float *)row;
            #pragma unroll 4
            for (uint i = lane; i < a.width; i += MM_SIMD) {
                total += v[i] * f[i];
            }
            break;
        }
        case 1: {
            device const half *f = (device const half *)row;
            #pragma unroll 4
            for (uint i = lane; i < a.width; i += MM_SIMD) {
                total += v[i] * float(f[i]);
            }
            break;
        }
        case 30: {
            device const ushort *f = (device const ushort *)row;
            #pragma unroll 4
            for (uint i = lane; i < a.width; i += MM_SIMD) {
                total += v[i] * as_type<float>(uint(f[i]) << 16);
            }
            break;
        }
        case 8: {
            for (uint blk = 0; blk < a.width; blk += 32) {
                device const uchar *b = row + (blk / 32) * 34;
                float d = simd_broadcast(lane == 0 ? read_half(b) : 0.0f, 0);
                total += v[blk + lane] * (d * float(as_type<char>(b[2 + lane])));
            }
            break;
        }
        case 6: {
            uint low_idx = 6 + (lane & 15);
            uint low_shift = 4 * (lane >> 4);
            uint hi_idx = 2 + (lane >> 3);
            uint hi_shift = lane & 7;
            for (uint blk = 0; blk < a.width; blk += 32) {
                device const uchar *b = row + (blk / 32) * 22;
                float d = simd_broadcast(lane == 0 ? read_half(b) : 0.0f, 0);
                uint low = b[low_idx] >> low_shift;
                uint high = b[hi_idx] >> hi_shift;
                total += v[blk + lane] * (d * float(int((low & 15) + 16 * (high & 1)) - 16));
            }
            break;
        }
        case 12: {
            for (uint sb = 0; sb < a.width; sb += 256) {
                device const uchar *b = row + (sb / 256) * 144;
                float d_all = simd_broadcast(lane == 0 ? read_half(b) : 0.0f, 0);
                float m_all = simd_broadcast(lane == 0 ? read_half(b + 2) : 0.0f, 0);
                float g_scale = 0.0f, g_min = 0.0f;
                if (lane < 8) {
                    device const uchar *meta = b + 4;
                    uint s = lane < 4 ? (meta[lane] & 63) :
                        ((meta[lane + 4] & 15) | ((meta[lane - 4] >> 6) << 4));
                    uint m = lane < 4 ? (meta[lane + 4] & 63) :
                        ((meta[lane + 4] >> 4) | ((meta[lane] >> 6) << 4));
                    g_scale = d_all * float(s);
                    g_min = m_all * float(m);
                }
                for (uint grp = 0; grp < 8; grp += 2) {
                    uint q = b[16 + (grp / 2) * 32 + lane];
                    float sc0 = simd_broadcast(g_scale, grp);
                    float mn0 = simd_broadcast(g_min, grp);
                    total += v[sb + grp * 32 + lane] * (sc0 * float(q & 15) - mn0);
                    float sc1 = simd_broadcast(g_scale, grp + 1);
                    float mn1 = simd_broadcast(g_min, grp + 1);
                    total += v[sb + (grp + 1) * 32 + lane] * (sc1 * float((q >> 4) & 15) - mn1);
                }
            }
            break;
        }
        case 14: {
            uint half_lane = lane >> 4;
            for (uint sb = 0; sb < a.width; sb += 256) {
                device const uchar *b = row + (sb / 256) * 210;
                float d_all = simd_broadcast(lane == 0 ? read_half(b + 208) : 0.0f, 0);
                float sc16 = lane < 16 ? (d_all * float(as_type<char>(b[192 + lane]))) : 0.0f;
                for (uint h = 0; h < 2; h++) {
                    uint hi_byte = b[128 + h * 32 + lane];
                    uint lo0 = b[h * 64 + lane];
                    uint lo1 = b[h * 64 + 32 + lane];
                    for (uint grp = 0; grp < 4; grp++) {
                        uint lo_byte = (grp & 1) ? lo1 : lo0;
                        uint low = lo_byte >> (4 * (grp >> 1));
                        uint high = hi_byte >> (2 * grp);
                        int val = int((low & 15) + ((high & 3) << 4)) - 32;
                        float sc = simd_shuffle(sc16, h * 8 + grp * 2 + half_lane);
                        total += v[sb + (h * 4 + grp) * 32 + lane] * (sc * float(val));
                    }
                }
            }
            break;
        }
        default: {
            for (uint i = lane; i < a.width; i += MM_SIMD) {
                total += v[i] * quant_at(row, a.tag, i);
            }
            break;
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
