kernel void k_trellis_head_dense(device float *dst [[buffer(0)]],
    device const float *x [[buffer(1)]], device const float *w [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    for (uint i = lane; i < MM_EMBED_DIM; i += MM_SIMD) {
        sum += x[i] * w[row * MM_EMBED_DIM + i];
    }
    float total = simd_sum(sum);
    if (lane == 0) { dst[row] = total; }
}

kernel void k_trellis_head_gather(device float *dst [[buffer(0)]],
    device const float *first [[buffer(1)]], device const float *second [[buffer(2)]],
    device const float *third [[buffer(3)]], device const float *dense [[buffer(4)]],
    device const float *scale [[buffer(5)]], device const uint *idx [[buffer(6)]],
    constant Args &a [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= MM_VOCAB) { return; }
    uint k = idx[i];
    float x = 0;
    if (k < 138224) { x = first[k]; }
    else if (k < 170768) { x = second[k - 138224]; }
    else if (k < 200000) { x = third[k - 170768]; }
    else if (k < MM_VOCAB) { x = dense[k - 200000]; }
    if (k < 200000) { x *= scale[k]; }
    dst[i] = 30 * tanh(x / 30);
}
