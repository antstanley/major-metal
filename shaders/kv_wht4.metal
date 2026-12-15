// Four adjacent coordinates per lane. These two local butterfly stages commute
// with the five cross-lane stages. The normalized transform is its own inverse.
static inline float4 wht128(float4 v, uint lane) {
    float4 a = v.xzxz + float4(v.y, v.w, -v.y, -v.w);
    float4 b = float4(a.x + a.y, a.z + a.w, a.x - a.y, a.z - a.w);
    for (uint s = 1; s < 32; s *= 2) {
        float4 other = simd_shuffle_xor(b, s);
        b = other + (lane & s ? -b : b);
    }
    return b * rsqrt(128.0f);
}

kernel void k_kv_wht4_pack(device uchar *dst [[buffer(0)]], device const float4 *k [[buffer(1)]],
    device const float4 *v [[buffer(2)]], constant Args &a [[buffer(3)]],
    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float4 x = (g < 8 ? k : v)[(g % 8) * 32 + lane];
    device uchar *row = dst + g * a.tag;
    if (a.tag == 256) {
        ((device half4 *)row)[lane] = half4(x);
    } else if (a.tag == 128) {
        ((device char4 *)row)[lane] = char4(rint(clamp(x * 16, -127.0f, 127.0f)));
    } else {
        x = wht128(x, lane);
        float4 mag = abs(x);
        float peak = simd_max(max(max(mag.x, mag.y), max(mag.z, mag.w)));
        float step = peak > 0 ? peak / 7 : 1;
        uint4 q = uint4(clamp(rint(x / step) + 8, 0.0f, 15.0f));
        ((device ushort *)row)[lane] = ushort(q.x | q.y << 4 | q.z << 8 | q.w << 12);
        if (lane == 0) { ((device float *)row)[16] = step; }
    }
}

static inline float4 load_coordinates(device const uchar *row, uint tag, uint lane) {
    if (tag == 256) { return float4(((device const half4 *)row)[lane]); }
    if (tag == 128) { return float4(((device const char4 *)row)[lane]) / 16; }
    uint packed = ((device const ushort *)row)[lane];
    uint4 q = uint4(packed, packed >> 4, packed >> 8, packed >> 12) & 15;
    return (float4(q) - 8) * ((device const float *)row)[16];
}

static inline float4 load_row(device const uchar *row, uint tag, uint lane) {
    float4 coords = load_coordinates(row, tag, lane);
    return tag == 68 ? wht128(coords, lane) : coords;
}
