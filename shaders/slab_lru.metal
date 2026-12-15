// Tags hold page + 1 and the last logical step. Protect all hits before
// assigning misses, including a hit that occurs late in the selected list.
#define SLAB_HIT 0x80000000u
#define SLAB_PIN 11u
static inline uint slab_fixed(uint p, uint length) {
    uint boundary = length > 1024 ? (length - 1024) / 128 : 0;
    if (p < 2) { return p; }
    if (p >= boundary) { return 2 + p % 9; }
    return UINT_MAX;
}
kernel void k_slab_plan(device uint2 *result [[buffer(0)]],
    device const uint *ids [[buffer(1)]], device const uint2 *old [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 stags[1035];
    threadgroup uint2 sres[267];
    uint base = g.y * a.width;
    device uint2 *tags = result + 8 * a.width + g.y * a.height;
    uint limit = uint((a.offset + 127) / 128);
    uint step = uint(a.length);
    for (uint j = lane; j < a.height; j += 32) {
        stags[j] = old[g.y * a.height + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < a.width; i++) {
        uint p = (a.flags & 1) ? ids[base + i] : i;
        uint line = UINT_MAX;
        if (p < limit) {
            uint fixed = slab_fixed(p, step);
            if (fixed != UINT_MAX) {
                if (fixed < a.height && stags[fixed].x == p + 1) {
                    if (lane == 0) { stags[fixed].y = step; }
                    line = fixed | SLAB_HIT;
                }
            } else {
                uint found = UINT_MAX;
                for (uint j = SLAB_PIN + lane; j < a.height; j += 32) {
                    if (stags[j].x == p + 1) { found = j; break; }
                }
                uint hit = simd_min(found);
                if (hit < a.height) {
                    if (lane == 0) { stags[hit].y = step; }
                    line = hit | SLAB_HIT;
                }
            }
        }
        if (lane == 0) { sres[i] = uint2(p, line); }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < a.width; i++) {
        uint2 entry = sres[i];
        if (entry.y != UINT_MAX || entry.x >= limit) { continue; }
        uint line = slab_fixed(entry.x, step);
        if (line == UINT_MAX) {
            uint best_time = step;
            uint best_j = UINT_MAX;
            for (uint j = SLAB_PIN + lane; j < a.height; j += 32) {
                uint t = stags[j].y;
                if (t < best_time) { best_time = t; best_j = j; }
            }
            uint min_time = simd_min(best_time);
            if (min_time < step) {
                line = simd_min(best_time == min_time ? best_j : UINT_MAX);
            }
        }
        if (line >= a.height) { continue; }
        if (lane == 0) {
            stags[line] = uint2(entry.x + 1, step);
            sres[i].y = line;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = lane; i < a.width; i += 32) { result[base + i] = sres[i]; }
    for (uint j = lane; j < a.height; j += 32) { tags[j] = stags[j]; }
}

static inline uint value_bytes(constant Args &a, uint line) {
    return (a.flags & 2) && line >= SLAB_PIN ? 52u : a.tag;
}
static inline ulong slab_row(constant Args &a, uint h, uint line, uint t) {
    uint stride = a.tag + value_bytes(a, SLAB_PIN);
    uint pinned = SLAB_PIN * 2 * a.tag;
    uint width = pinned + (a.height - SLAB_PIN) * stride;
    uint start = line < SLAB_PIN ? 2 * a.tag * line : pinned + (line - SLAB_PIN) * stride;
    return (ulong(h) * width + start) * 128 + t * (a.tag + value_bytes(a, line));
}

static inline void compress_v(device uchar *dst, device const uchar *src) {
    device const uint *src_u = (device const uint *)src;
    device uint *dst_u = (device uint *)dst;
    for (uint q4 = 0; q4 < 4; q4++) {
        uint p[4];
        for (uint g = 0; g < 4; g++) {
            uint word = src_u[q4 * 4 + g];
            uint packed = 0;
            for (uint i = 0; i < 8; i++) {
                uint nibble = (word >> (4 * i)) & 15;
                uint code = uint(clamp(rint((float(nibble) - 8) * 0.5f) + 4, 0.0f, 7.0f));
                packed |= code << (3 * i);
            }
            p[g] = packed;
        }
        dst_u[3 * q4 + 0] = p[0] | (p[1] << 24);
        dst_u[3 * q4 + 1] = (p[1] >> 8) | (p[2] << 16);
        dst_u[3 * q4 + 2] = (p[2] >> 16) | (p[3] << 8);
    }
    ((device float *)dst)[12] = ((device const float *)src)[16] * 2;
}
static inline float4 slab_v3_coords(device const uchar *src, uint lane) {
    uint i = 3 * (lane / 2);
    uint bits = uint(src[i]) | (uint(src[i + 1]) << 8) | (uint(src[i + 2]) << 16);
    bits >>= 12 * (lane % 2);
    uint4 codes = uint4(bits, bits >> 3, bits >> 6, bits >> 9) & 7;
    return (float4(codes) - 4) * ((device const float *)src)[12];
}

kernel void k_slab_gather_wht4(device uchar *slab [[buffer(0)]],
    device const uint2 *plan [[buffer(1)]], device const uchar *source [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    uint head = a.param[1] + g.y;
    uint2 item = plan[head * a.width + g.x];
    if (item.y >= a.height || item.x >= (a.offset + 127) / 128) { return; }
    uint pos = item.x * 128 + t;
    if (pos >= a.offset) { return; }
    ulong row = a.param[0] ? 2 * ((g.y * a.width + g.x) * 128 + t) :
        (ulong(pos) * 8 + a.experts) * 16 + head;
    device const uchar *k = source + row * a.tag;
    device const uchar *v = k + (a.param[0] ? 1 : 8) * a.tag;
    device uchar *dst = slab + slab_row(a, head, item.y, t);
    uint words = a.tag / 4;
    device uint *dst_u = (device uint *)dst;
    device const uint *k_u = (device const uint *)k;
    for (uint i = 0; i < words; i++) { dst_u[i] = k_u[i]; }
    if (value_bytes(a, item.y) == 52) {
        compress_v(dst + a.tag, v);
    } else {
        device const uint *v_u = (device const uint *)v;
        for (uint i = 0; i < words; i++) { dst_u[words + i] = v_u[i]; }
    }
}

template<bool transformed>
static inline AttentionPartial paged_attention(device const float4 *q,
    device const float *rel, device const float *bias, device const float *sink,
    device const uchar *cache, device const uint2 *plan, device const uchar *slab,
    device const float *bg, constant Args &a, uint h, uint lane, uint part, uint parts) {
    uint kv = h / 3;
    float4 query = q[h * 32 + lane], acc = 0;
    if (transformed) { query = wht128(query, lane); }
    float peak = part == 0 ? 0.0f : -INFINITY, total = part == 0 ? 1.0f : 0.0f;
    if ((a.flags & 4) && part == 0) {
        peak = bg[h * 130 + 128]; total = bg[h * 130 + 129];
        for (uint j = 0; j < 4; j++) { acc[j] = bg[h * 130 + lane * 4 + j]; }
        if (transformed) { acc = wht128(acc, lane); }
    }
    for (uint i = part; i < a.width * 128; i += parts) {
        uint2 map = plan[kv * a.width + i / 128];
        if (map.x >= (a.length + 127) / 128) { continue; }
        uint pos = map.x * 128 + i % 128;
        if (pos >= a.length) { continue; }
        float4 key, val;
        if (pos < a.offset) {
            uint line = map.y & ~SLAB_HIT;
            if (line >= a.height) { continue; }
            device const uchar *k = slab + slab_row(a, kv, line, i % 128);
            key = transformed ? load_coordinates(k, 68, lane) : load_row(k, a.tag, lane);
            if (value_bytes(a, line) == 52) {
                float4 vc = slab_v3_coords(k + a.tag, lane);
                val = transformed ? vc : wht128(vc, lane);
            } else {
                val = transformed ? load_coordinates(k + 68, 68, lane) :
                    load_row(k + a.tag, a.tag, lane);
            }
        } else {
            ulong row = ((pos - a.offset) * 8 + a.experts) * 16 + kv;
            device const uchar *k = cache + row * a.tag;
            key = transformed ? load_coordinates(k, 68, lane) : load_row(k, a.tag, lane);
            val = transformed ? load_coordinates(k + 8 * 68, 68, lane) :
                load_row(k + 8 * a.tag, a.tag, lane);
        }
        uint distance = uint(a.length) - pos - 1;
        float b = distance < 1024 && lane < 16 ?
            bias[distance * 16 + lane] * rel[h * 16 + lane] : 0;
        float z = simd_sum(dot(query, key)) * rsqrt(128.0f) + simd_sum(b) - sink[h];
        float next = max(peak, z);
        float r = exp(peak - next), w = exp(z - next);
        acc = r * acc + w * val;
        total = r * total + w;
        peak = next;
    }
    return {acc, peak, total};
}

kernel void k_attn_sparse_paged(device float4 *dst [[buffer(0)]],
    device const float4 *q [[buffer(1)]], device const float *rel [[buffer(2)]],
    device const float *bias [[buffer(3)]], device const float *sink [[buffer(4)]],
    device const uchar *cache [[buffer(5)]], device const uint2 *plan [[buffer(6)]],
    device const uchar *slab [[buffer(7)]], device const float *bg [[buffer(8)]],
    constant Args &a [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]],
    uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float4 values[8 * MM_SIMD];
    threadgroup float2 stats[8];
    uint h = g.y;
    AttentionPartial p;
    if (a.tag == 68) {
        p = paged_attention<true>(q, rel, bias, sink, cache, plan, slab, bg, a, h, lane, part, parts);
    } else {
        p = paged_attention<false>(q, rel, bias, sink, cache, plan, slab, bg, a, h, lane, part, parts);
    }
    float4 result = merge_attention(p, values, stats, part, lane, parts);
    if (part == 0) {
        if (a.tag == 68) { result = wht128(result, lane); }
        dst[h * 32 + lane] = result;
    }
}
