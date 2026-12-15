// The lowest usable ID wins every tie, including signed zero.
kernel void k_argmax(
    device uint *result [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float best = -INFINITY;
    uint token = MM_VOCAB;
    bool bad = false;
    constexpr uint quads = MM_VOCAB / 4;
    device const float4 *v = (device const float4 *)logits;
    for (uint q = lane; q < quads; q += MM_SIMD) {
        float4 x = v[q];
        uint base = q * 4;
        bad |= !(isfinite(x.x) && isfinite(x.y) && isfinite(x.z) && isfinite(x.w));
        if (x.x > best) { best = x.x; token = base; }
        if (x.y > best) { best = x.y; token = base + 1; }
        if (x.z > best) { best = x.z; token = base + 2; }
        if (x.w > best) { best = x.w; token = base + 3; }
    }
    uint tail = quads * 4 + lane;
    if (tail < MM_VOCAB) {
        float x = logits[tail];
        bad |= !isfinite(x);
        if (x > best) { best = x; token = tail; }
    }
    float top = simd_max(best);
    uint id = simd_min(best == top ? token : uint(MM_VOCAB));
    bool invalid = simd_any(bad);
    if (lane == 0) {
        result[0] = invalid ? uint(MM_VOCAB) : id;
    }
}

kernel void k_rms(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *gain [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint gain_row = a.parts ? (g.y % a.parts) : g.y;
    if (a.width == 128) {
        uint idx = g.y * 32 + lane;
        uint gidx = gain_row * 32 + lane;
        float4 xv = ((device const float4 *)x)[idx];
        float4 gv = (a.tag == 0 || a.tag == 2) ? ((device const float4 *)gain)[gidx] : float4(1.0f);
        float4 tv = a.tag == 2 ? xv * gv : xv;
        float ss = simd_sum(dot(tv, tv));
        float cap = sqrt(512.0f);
        float s = a.tag >= 2 ? cap / max(sqrt(ss), cap) : rsqrt(ss / 128.0f + 1e-6f);
        if (a.flags != 0) {
            s *= 1.0f + 0.1f * log(max(1.0f, float(a.offset + 1) / 8192.0f));
        }
        ((device float4 *)dst)[idx] = xv * s * gv;
        return;
    }
    if (a.width == 16) {
        uint idx = g.y * 16 + lane;
        uint gidx = gain_row * 16 + lane;
        float xv = lane < 16 ? x[idx] : 0.0f;
        float gv = (lane < 16 && (a.tag == 0 || a.tag == 2)) ? gain[gidx] : 1.0f;
        float tv = a.tag == 2 ? xv * gv : xv;
        float ss = simd_sum(tv * tv);
        float s = a.tag >= 2 ? 8.0f / max(sqrt(ss), 8.0f) : rsqrt(ss / 16.0f + 1e-6f);
        if (a.flags != 0) {
            s *= 1.0f + 0.1f * log(max(1.0f, float(a.offset + 1) / 8192.0f));
        }
        if (lane < 16) { dst[idx] = xv * s * gv; }
        return;
    }
    uint quads = a.width / 4;
    device const float4 *x4 = (device const float4 *)(x + g.y * a.width);
    device const float4 *g4 = (device const float4 *)(gain + gain_row * a.width);
    device float4 *d4 = (device float4 *)(dst + g.y * a.width);
    float sum = 0;
    for (uint j = lane; j < quads; j += 32) {
        float4 t = x4[j] * (a.tag == 2 ? g4[j] : float4(1.0f));
        sum += dot(t, t);
    }
    float ss = simd_sum(sum);
    float cap = sqrt(512.0f);
    float s = a.tag >= 2 ? cap / max(sqrt(ss), cap) : rsqrt(ss / a.width + 1e-6f);
    if (a.flags != 0) {
        s *= 1.0f + 0.1f * log(max(1.0f, float(a.offset + 1) / 8192.0f));
    }
    for (uint j = lane; j < quads; j += 32) {
        d4[j] = x4[j] * s * ((a.tag == 0 || a.tag == 2) ? g4[j] : float4(1.0f));
    }
}

kernel void k_depth_mix(device float *dst [[buffer(0)]], device const float *query [[buffer(1)]],
    device const float *a0 [[buffer(2)]], device const float *a1 [[buffer(3)]],
    device const float *a2 [[buffer(4)]], device const float *a3 [[buffer(5)]],
    device const float *a4 [[buffer(6)]], constant Args &a [[buffer(7)]],
    uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scores[5];
    threadgroup float inverse[5];
    device const float *inputs[5] = {a0, a1, a2, a3, a4};
    uint r = t / 32;
    if (r < a.width) {
        float sum = 0, dot = 0;
        for (uint i = t % 32; i < MM_EMBED_DIM; i += 32) {
            float x = inputs[r][i];
            sum += x * x;
            dot += x * query[g.y * MM_EMBED_DIM + i];
        }
        float s = rsqrt(simd_sum(sum) / MM_EMBED_DIM + 1e-6f);
        float z = simd_sum(dot) * s / 48;
        if (t % 32 == 0) {
            scores[r] = z;
            inverse[r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = scores[0], total = 0;
    float weight[5];
    for (uint j = 1; j < a.width; j++) { top = max(top, scores[j]); }
    for (uint j = 0; j < a.width; j++) {
        float p = exp(scores[j] - top);
        total += p;
        weight[j] = p * inverse[j];
    }
    for (uint i = t; i < MM_EMBED_DIM; i += 256) {
        float acc = 0;
        for (uint j = 0; j < a.width; j++) { acc += weight[j] * inputs[j][i]; }
        dst[g.y * MM_EMBED_DIM + i] = acc / total;
    }
}

kernel void k_loop_ctrl(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *msg [[buffer(2)]], device const float *forget [[buffer(3)]],
    device const float *gain [[buffer(4)]], constant Args &a [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i < MM_EMBED_DIM) { dst[i] = (1 - tanh(forget[i])) * x[i] + tanh(gain[i]) * msg[i]; }
}

kernel void k_concat(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *y [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i < MM_EMBED_DIM) {
        dst[i] = x[i];
        dst[i + MM_EMBED_DIM] = y[i];
    }
}

kernel void k_copy(device uint *dst [[buffer(0)]], device const uint *x [[buffer(1)]],
    constant Args &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < a.width) { dst[i] = x[i]; }
}

kernel void k_sum(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *y [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint2 g [[thread_position_in_grid]]) {
    if (g.x < a.width) {
        uint i = g.y * a.width + g.x;
        dst[i] = x[i] + y[i];
    }
}

kernel void k_gate(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *y [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint2 g [[thread_position_in_grid]]) {
    if (g.x < a.width) {
        uint i = g.y * a.width + g.x;
        dst[i] = x[i] / (1 + exp(-y[i]));
    }
}

kernel void k_expand(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    constant Args &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x < MM_EMBED_DIM) {
        dst[g.y * MM_EMBED_DIM + g.x] = x[(g.y / a.height) * MM_EMBED_DIM + g.x];
    }
}

kernel void k_conv4_kv_clip(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    device const float *filter [[buffer(2)]], device const float *a1 [[buffer(3)]],
    device const float *a2 [[buffer(4)]], device const float *a3 [[buffer(5)]],
    device const float *extra [[buffer(6)]], constant Args &a [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= a.width) { return; }
    float4 v = float4(a3[i], a2[i], a1[i], x[i]);
    float4 w = ((device const float4 *)filter)[i];
    if (a.flags == 1) {
        uint h = i / MM_HEAD_DIM;
        w += ((device const float4 *)extra)[h].wzyx;
    }
    dst[i] = (dot(v, w) + x[i]) * (a.flags == 1 ? 1.0f / 3 : rsqrt(5.0f));
}

kernel void k_situ_moe_route(device uint *dst [[buffer(0)]],
    device const float *logits [[buffer(1)]], device const float *bias [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    // One SIMD group owns all 128 scores. Keep the top eight in descending
    // order, resolving ties to the lowest expert index.
    device const float *row_logits = logits + g.y * MM_EXPERTS;
    device uint *row_dst = dst + g.y * (2 * MM_TOP_K);
    float4 scores, values;
    for (uint j = 0; j < 4; j++) {
        uint i = t + j * MM_SIMD;
        values[j] = 1 / (1 + exp(-row_logits[i]));
        scores[j] = values[j] + bias[i];
    }
    float sum = 0, selected = 0;
    for (uint k = 0; k < MM_TOP_K; k++) {
        uint best = 0;
        for (uint j = 1; j < 4; j++) {
            if (scores[j] > scores[best]) { best = j; }
        }
        float top = simd_max(scores[best]);
        uint id = simd_min(scores[best] == top ? t + best * MM_SIMD : uint(MM_EXPERTS));
        float weight = simd_broadcast(values[best], id % MM_SIMD);
        if (t == 0) { row_dst[k] = id; }
        if (t == k) { selected = weight; }
        if (t == id % MM_SIMD) { scores[best] = -INFINITY; }
        sum += weight;
    }
    if (t < MM_TOP_K) {
        row_dst[MM_TOP_K + t] = as_type<uint>(8 * selected / max(sum, 1e-20f));
    }
}

kernel void k_situ(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    constant Args &a [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    uint i = g.y * 2 * MM_FF + g.x;
    float gate = x[i], up = x[i + MM_FF];
    dst[g.y * MM_FF + g.x] = (4 * tanh(gate / 4) / (1 + exp(-gate))) * (25 * tanh(up / 25));
}

kernel void k_trellis_moe_comb_dec(device float *dst [[buffer(0)]],
    device const float *y [[buffer(1)]], device const float *route [[buffer(2)]],
    constant Args &a [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    float sum = 0;
    uint rbase = g.y * 2 * MM_TOP_K + MM_TOP_K;
    uint ybase = g.y * MM_TOP_K * MM_EMBED_DIM + g.x;
    for (uint k = 0; k < MM_TOP_K; k++) { sum += route[rbase + k] * y[ybase + MM_EMBED_DIM * k]; }
    dst[g.y * MM_EMBED_DIM + g.x] = sum;
}

kernel void k_softcap(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
    constant Args &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < MM_VOCAB) { dst[i] = 30 * tanh(x[i] / 30); }
}
