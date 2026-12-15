// All three queries of one KV head vote on the coarse clusters.
kernel void k_emeans_ivf(device uint *out [[buffer(0)]], device const float4 *q [[buffer(1)]],
    device const float4 *centers [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float scores[1024];
    threadgroup float top_scores[8];
    threadgroup uint top_ids[8];
    float4 x[3];
    for (uint i = 0; i < 3; i++) { x[i] = wht128(q[(g.y * 3 + i) * 32 + lane], lane); }
    uint base = g.y * a.param[0];
    for (uint c = part; c < a.param[0]; c += parts) {
        float4 k = centers[(base + c) * 32 + lane];
        float best = -INFINITY;
        for (uint i = 0; i < 3; i++) { best = max(best, simd_sum(dot(k, x[i]))); }
        if (!lane) { scores[c] = best; out[base + c] = 0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint tid = part * MM_SIMD + lane;
    uint stride = parts * MM_SIMD;
    for (uint i = 0; i < a.param[1]; i++) {
        float best = -INFINITY;
        uint id = UINT_MAX;
        for (uint j = tid; j < a.param[0]; j += stride) {
            float s = scores[j];
            if (s > best) { best = s; id = j; }
        }
        float s_best = simd_max(best);
        uint s_id = simd_min(s_best == best ? id : UINT_MAX);
        if (!lane) { top_scores[part] = s_best; top_ids[part] = s_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            float v = lane < parts ? top_scores[lane] : -INFINITY;
            uint cid = lane < parts ? top_ids[lane] : UINT_MAX;
            float score = simd_max(v);
            uint c = simd_min(score == v ? cid : UINT_MAX);
            if (!lane && c < a.param[0]) { out[base + c] = 1; scores[c] = -INFINITY; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
