// The lowest usable ID wins every tie, including signed zero.
kernel void k_argmax(
    device uint *result [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best = -INFINITY;
    uint token = MM_VOCAB;
    bool bad = false;
    for (uint i = lane; i < MM_VOCAB; i += MM_SIMD) {
        float x = logits[i];
        bad |= !isfinite(x);
        if (x > best) {
            best = x;
            token = i;
        }
    }
    float top = simd_max(best);
    uint id = simd_min(best == top ? token : uint(MM_VOCAB));
    bool invalid = simd_any(bad);
    if (lane == 0) {
        result[0] = invalid ? uint(MM_VOCAB) : id;
    }
}
