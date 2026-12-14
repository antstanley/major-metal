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
