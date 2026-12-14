// All three queries of one KV head vote on the coarse clusters.
kernel void k_emeans_ivf(device uint *out [[buffer(0)]], device const float4 *q [[buffer(1)]],
    device const float4 *centers [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[1024];
    float4 x[3];
    for (uint i = 0; i < 3; i++) { x[i] = wht128(q[(g.y * 3 + i) * 32 + lane], lane); }
    uint base = g.y * a.param[0];
    for (uint c = 0; c < a.param[0]; c++) {
        float4 k = centers[(base + c) * 32 + lane];
        float best = -INFINITY;
        for (uint i = 0; i < 3; i++) { best = max(best, simd_sum(dot(k, x[i]))); }
        if (!lane) { scores[c] = best; out[base + c] = 0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < a.param[1]; i++) {
        float best = -INFINITY;
        uint id = UINT_MAX;
        for (uint j = lane; j < a.param[0]; j += 32) {
            if (scores[j] > best) { best = scores[j]; id = j; }
        }
        float score = simd_max(best);
        uint c = simd_min(score == best ? id : UINT_MAX);
        if (!lane && c < a.param[0]) { out[base + c] = 1; scores[c] = -INFINITY; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
