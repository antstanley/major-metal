// A zero-logit sink seeds the online log-sum-exp. Prefix and suffix share the
// same accumulator. Each SIMD group reduces one head in logical token order.
static inline void attention(device float4 *dst, device const float4 *q,
    device const float *rel, device const float *bias, device const float *sink,
    device const uchar *cache, device const uchar *prefix, device const uint *selected,
    device const float *bg, constant Args &a, uint head, uint lane) {
    uint kv = head / 3;
    uint count = uint(a.offset) + a.width;
    uint begin = a.parts == 40 && count > 1024 ? count - 1024 : 0;
    uint end = a.flags ? a.height * 128 : count;
    float4 query = q[head * 32 + lane];
    float4 acc = 0;
    float peak = 0, total = 1;
    if (a.flags == 2) {
        uint base = head * 130;
        peak = bg[base + 128];
        total = bg[base + 129];
        for (uint i = 0; i < 4; i++) { acc[i] = bg[base + lane * 4 + i]; }
    }
    for (uint i = begin; i < end; i++) {
        uint p = a.flags ? selected[kv * a.height + i / 128] : i / 128;
        if (p >= (count + 127) / 128) { continue; }
        uint pos = p * 128 + i % 128;
        if (pos >= count) { continue; }
        bool shared = pos < a.offset;
        uint index = shared ? pos : (uint(a.length) - a.width + (pos - uint(a.offset))) % a.width;
        device const uchar *base = shared ? prefix : cache;
        ulong row = (ulong(index) * a.parts + a.experts) * 16 + kv;
        device const uchar *k = base + row * a.tag;
        float4 key = load_row(k, a.tag, lane);
        float4 val = load_row(k + 8 * a.tag, a.tag, lane);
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
    dst[head * 32 + lane] = acc / total;
}

#define MM_ATTN(NAME)                                                           \
kernel void NAME(device float4 *out [[buffer(0)]], device const float4 *q [[buffer(1)]], \
    device const float *r [[buffer(2)]], device const float *bias [[buffer(3)]], \
    device const float *sink [[buffer(4)]], device const uchar *kv [[buffer(5)]], \
    device const uchar *prefix [[buffer(6)]], device const uint *idx [[buffer(7)]], \
    constant Args &a [[buffer(8)]], uint h [[threadgroup_position_in_grid]],     \
    uint lane [[thread_index_in_simdgroup]]) {                                   \
    attention(out, q, r, bias, sink, kv, prefix, idx, sink, a, h, lane);                \
}
MM_ATTN(k_attn_swa_dec)
MM_ATTN(k_attn_full_dec)
MM_ATTN(k_attn_prefill)

kernel void k_attn_sparse(device float4 *out [[buffer(0)]], device const float4 *q [[buffer(1)]],
    device const float *r [[buffer(2)]], device const float *bias [[buffer(3)]],
    device const float *sink [[buffer(4)]], device const uchar *kv [[buffer(5)]],
    device const uchar *prefix [[buffer(6)]], device const uint *idx [[buffer(7)]],
    device const float *bg [[buffer(8)]], constant Args &a [[buffer(9)]],
    uint h [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    attention(out, q, r, bias, sink, kv, prefix, idx, bg, a, h, lane);
}
