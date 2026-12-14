#include <metal_stdlib>
using namespace metal;
#define MM_EMBED_DIM 2304
#define MM_HEADS 24
#define MM_KV_HEADS 8
#define MM_HEAD_DIM 128
#define MM_EXPERTS 128
#define MM_TOP_K 8
#define MM_FF 1152
#define MM_VOCAB 200058
#define MM_SIMD 32

struct Args {
    uint32_t width, height, batch, tag;
    uint32_t parts, experts, flags, block;
    uint32_t param[4];
    uint64_t length, offset;
};
static_assert(sizeof(Args) == 64, "Args");
static_assert(__builtin_offsetof(Args, length) == 48, "length");

static inline float sign_at(device const uchar *bits, uint i) {
    return (bits[i / 8] & (128u >> (i % 8))) ? 1.0f : -1.0f;
}

static inline uint stream_state(device const ushort *words, uint count, uint bit) {
    uint i = bit / 16;
    uint pair = (uint(words[i]) << 16) | words[(i + 1) % count];
    return (pair >> (16 - bit % 16)) & 65535;
}

static inline uint scalar_index(uint s, device const uint *d) {
    return (((s * d[4]) & 65535) >> 10) + (((s * d[5]) & 65535) >> 10);
}

static inline uint matrix_id(constant Args &a, device const uint *ids, uint y) {
    uint slot = y / a.parts;
    uint expert = a.experts == 1 ? 0 : ids[slot];
    return expert < a.experts ? expert * a.parts + y % a.parts : a.experts * a.parts;
}
