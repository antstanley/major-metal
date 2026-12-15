// One online softmax per partition. Only partition zero contributes the sink.
struct AttentionPartial {
    float4 value;
    float peak, total;
};

template<bool transformed>
static inline AttentionPartial attention(device const float4 *q,
    device const float *rel, device const float *bias, device const float *sink,
    device const uchar *cache, device const uchar *prefix, device const uint *selected,
    device const float *bg, constant Args &a, uint head, uint lane, uint part, uint parts) {
    uint kv = head / 3;
    uint count = uint(a.offset) + a.width;
    uint begin = a.parts == 40 && count > 1024 ? count - 1024 : 0;
    uint end = a.flags ? a.height * 128 : count;
    float4 query = q[head * 32 + lane];
    // The normalized WHT is orthogonal. Rotate Q once and invert the final
    // weighted sum of compressed values instead of rotating every cache row.
    if (transformed) { query = wht128(query, lane); }
    float4 acc = 0;
    float peak = part == 0 ? 0.0f : -INFINITY, total = part == 0 ? 1.0f : 0.0f;
    if (a.flags == 2 && part == 0) {
        uint base = head * 130;
        peak = bg[base + 128];
        total = bg[base + 129];
        for (uint i = 0; i < 4; i++) { acc[i] = bg[base + lane * 4 + i]; }
        if (transformed) { acc = wht128(acc, lane); }
    }
    for (uint i = begin + part; i < end; i += parts) {
        uint p = a.flags ? selected[kv * a.height + i / 128] : i / 128;
        if (p >= (count + 127) / 128) { continue; }
        uint pos = p * 128 + i % 128;
        if (pos >= count) { continue; }
        bool shared = pos < a.offset;
        uint index = shared ? pos : (uint(a.length) - a.width + (pos - uint(a.offset))) % a.width;
        device const uchar *base = shared ? prefix : cache;
        ulong row = (ulong(index) * a.parts + a.experts) * 16 + kv;
        device const uchar *k = base + row * a.tag;
        float4 key = transformed ? load_coordinates(k, 68, lane) : load_row(k, a.tag, lane);
        device const uchar *v = k + 8 * a.tag;
        float4 val = transformed ? load_coordinates(v, 68, lane) : load_row(v, a.tag, lane);
        uint distance = count - 1 - pos;
        float b = distance < 1024 && lane < 16 ?
            bias[distance * 16 + lane] * rel[head * 16 + lane] : 0;
        float z = simd_sum(dot(query, key)) * rsqrt(128.0f) + simd_sum(b) - sink[head];
        float next = max(peak, z);
        float r = exp(peak - next), w = exp(z - next);
        acc = r * acc + w * val;
        total = r * total + w;
        peak = next;
    }
    return {acc, peak, total};
}

static inline float4 merge_attention(AttentionPartial p, threadgroup float4 *values,
    threadgroup float2 *stats, uint part, uint lane, uint parts) {
    if (parts == 1) { return p.value / p.total; }
    values[part * MM_SIMD + lane] = p.value;
    if (lane == 0) { stats[part] = float2(p.peak, p.total); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) { return 0; }
    float peak = stats[0].x;
    for (uint i = 1; i < parts; i++) {
        if (stats[i].y > 0.0f) { peak = max(peak, stats[i].x); }
    }
    float4 acc = 0;
    float total = 0;
    for (uint i = 0; i < parts; i++) {
        if (stats[i].y > 0.0f) {
            float scale = exp(stats[i].x - peak);
            acc += values[i * MM_SIMD + lane] * scale;
            total += stats[i].y * scale;
        }
    }
    return acc / total;
}

#define MM_ATTN(NAME)                                                           \
kernel void NAME(device float4 *out [[buffer(0)]], device const float4 *q [[buffer(1)]], \
    device const float *r [[buffer(2)]], device const float *bias [[buffer(3)]], \
    device const float *sink [[buffer(4)]], device const uchar *kv [[buffer(5)]], \
    device const uchar *prefix [[buffer(6)]], device const uint *idx [[buffer(7)]], \
    constant Args &a [[buffer(8)]], uint h [[threadgroup_position_in_grid]],     \
    uint lane [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]], \
    uint parts [[simdgroups_per_threadgroup]]) {                               \
    threadgroup float4 values[8 * MM_SIMD];                                    \
    threadgroup float2 stats[8];                                                \
    AttentionPartial p;                                                                  \
    if (a.tag == 68) {                                                          \
        p = attention<true>(q, r, bias, sink, kv, prefix, idx, sink, a, h, lane, part, parts); \
    } else {                                                                    \
        p = attention<false>(q, r, bias, sink, kv, prefix, idx, sink, a, h, lane, part, parts); \
    }                                                                           \
    float4 result = merge_attention(p, values, stats, part, lane, parts);         \
    if (part == 0) {                                                             \
        if (a.tag == 68) { result = wht128(result, lane); }                     \
        out[h * MM_SIMD + lane] = result;                                        \
    }                                                                           \
}
MM_ATTN(k_attn_swa_dec)
MM_ATTN(k_attn_full_dec)
MM_ATTN(k_attn_prefill)

kernel void k_attn_sparse(device float4 *out [[buffer(0)]], device const float4 *q [[buffer(1)]],
    device const float *r [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const float *sink [[buffer(4)]], device const uchar *kv [[buffer(5)]],
    device const uchar *prefix [[buffer(6)]], device const uint *idx [[buffer(7)]],
    device const float *bg [[buffer(8)]], constant Args &a [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float4 values[8 * MM_SIMD];
    threadgroup float2 stats[8];
    AttentionPartial p;
    if (a.tag == 68) {
        p = attention<true>(q, r, bias, sink, kv, prefix, idx, bg, a, h, lane, part, parts);
    } else {
        p = attention<false>(q, r, bias, sink, kv, prefix, idx, bg, a, h, lane, part, parts);
    }
    float4 result = merge_attention(p, values, stats, part, lane, parts);
    if (part == 0) {
        if (a.tag == 68) { result = wht128(result, lane); }
        out[h * MM_SIMD + lane] = result;
    }
}
