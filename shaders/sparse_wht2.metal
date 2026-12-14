// One page contains eight subblocks. Codes and scales have separate planes.
// Each has one contiguous run per head for coalesced subblock scans.
static inline float4 sketch(device const uchar *data, uint index, uint rows,
    uint sub, uint lane) {
    uint x = data[index * 256 + sub * 32 + lane];
    uint4 code = uint4(x, x >> 2, x >> 4, x >> 6) & 3;
    float4 mag = select(float4(0.45278f), float4(1.51042f), (code == 0) | (code == 3));
    float scale = ((device const float *)(data + rows * 256))[index * 8 + sub];
    return select(-mag, mag, code >= 2) * scale;
}

kernel void k_sparse_score_pages(device float *dst [[buffer(0)]],
    device const float4 *q [[buffer(1)]], device const uchar *front [[buffer(2)]],
    device const uchar *tail [[buffer(3)]], device const uint *probe [[buffer(4)]],
    constant Args &a [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint page = g.x, head = g.y;
    bool shared = page < a.parts;
    device const uchar *data = shared ? front : tail;
    uint stride = shared ? a.parts : a.block;
    uint index = head * stride + (shared ? page : page - a.parts);
    uint rows = 8 * stride;
    float4 x[3];
    for (uint i = 0; i < 3; i++) { x[i] = wht128(q[(head * 3 + i) * 32 + lane], lane); }
    float best = -INFINITY;
    for (uint sub = 0; sub < 8; sub++) {
        if (a.param[0]) {
            uint base = (288 + 136 * a.flags) * rows;
            uint id = ((device const ushort *)(data + base))[8 * index + sub];
            if (id >= a.param[0] || !probe[head * a.param[0] + id]) { continue; }
        }
        float4 k = sketch(data, index, rows, sub, lane);
        for (uint i = 0; i < 3; i++) { best = max(best, simd_sum(dot(k, x[i]))); }
    }
    if (!lane) { dst[head * a.width + page] = best; }
}

// Each split writes a sorted run. Equal scores are ordered by logical page.
kernel void k_sparse_split(device uint2 *runs [[buffer(0)]],
    device const float *scores [[buffer(1)]], constant Args &a [[buffer(2)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint previous = 0;
    float ceiling = INFINITY;
    uint count = min(a.experts, (a.width + 29 - min(g.x, a.width - 2)) / 32);
    for (uint rank = 0; rank < a.experts; rank++) {
        float best = -INFINITY;
        uint id = UINT_MAX;
        if (rank < count) {
            for (uint p = 2 + g.x + lane * 32; p < a.width; p += 1024) {
                float s = scores[g.y * a.width + p];
                if (s > ceiling || (s == ceiling && p <= previous)) { continue; }
                if (s > best || (s == best && p < id)) { best = s; id = p; }
            }
        }
        ceiling = simd_max(best);
        previous = simd_min(best == ceiling ? id : UINT_MAX);
        if (!lane) {
            runs[(g.y * 32 + g.x) * a.experts + rank] = uint2(previous, as_type<uint>(ceiling));
        }
    }
}

kernel void k_sparse_top(device uint *out [[buffer(0)]], device const uint2 *runs [[buffer(1)]],
    constant Args &a [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint base = g.y * a.height;
    uint cursor = 0;
    if (lane < 2) { out[base + lane] = lane; }
    for (uint i = 0; i < a.experts; i++) {
        uint2 entry = runs[(g.y * 32 + lane) * a.experts + cursor];
        float score = as_type<float>(entry.y);
        float best = simd_max(score);
        uint page = simd_min(score == best ? entry.x : UINT_MAX);
        if (entry.x == page) { cursor++; }
        if (!lane) { out[base + 2 + i] = page; }
    }
    uint local_start = 2 + a.experts;
    if (local_start + lane < a.height) {
        out[base + local_start + lane] = a.width + lane;
    }
}

// Fold unselected pages into the online softmax with a multiplicity of 128.
kernel void k_sparse_background(device float *out [[buffer(0)]],
    device const float4 *q [[buffer(1)]], device const uchar *front [[buffer(2)]],
    device const uchar *tail [[buffer(3)]], device const uint *ids [[buffer(4)]],
    device const float *sink [[buffer(5)]], constant Args &a [[buffer(6)]],
    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = g.y, kv = h / 3;
    float4 query = q[h * 32 + lane], acc = 0;
    float peak = 0, total = 1;
    for (uint page = 2; page < a.width; page++) {
        bool skip = false;
        for (uint i = lane; i < a.experts; i += 32) {
            skip |= ids[kv * a.height + 2 + i] == page;
        }
        if (simd_any(skip)) { continue; }
        bool shared = page < a.parts;
        uint stride = shared ? a.parts : a.block;
        uint index = kv * stride + (shared ? page : page - a.parts);
        device const uchar *base = (shared ? front : tail) + 8 * stride * 288 + index * 136;
        float4 key = load_row(base, 68, lane);
        float4 val = load_row(base + 68, 68, lane);
        float z = simd_sum(dot(query, key)) * rsqrt(128.0f) - sink[h] + log(128.0f);
        float next = max(peak, z);
        float r = exp(peak - next), w = exp(z - next);
        acc = r * acc + w * val;
        total = r * total + w;
        peak = next;
    }
    uint base = h * 130;
    for (uint i = 0; i < 4; i++) { out[base + lane * 4 + i] = acc[i]; }
    if (!lane) { out[base + 128] = peak; out[base + 129] = total; }
}
