// src/kernels/cuda/gqa_prompt_common.cuh - what the prompt kernels of gqa_attn.cu share: the unsigned mma, the packing
// and copy helpers, the exponential and the warp and quad reductions.
#pragma once

#include "gqa_common.cuh"
#include "gqa_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
#ifdef USE_MACA
    // MACA scalar fallback: unsigned A x signed B byte dot into each int accumulator.
        const unsigned aw[4] = {a0, a1, a2, a3}, bw[2] = {b0, b1};
    #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int acc = c[i];
    #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc += static_cast<unsigned char>((aw[i] >> (8*k)) & 0xff) * static_cast<signed char>((bw[i >> 1] >> (8*k)) & 0xff);
            c[i] = acc;
        }
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
#ifdef USE_MACA
    if (ok) *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
#ifdef USE_MACA
    if (ok) *reinterpret_cast<float2*>(dst) = *reinterpret_cast<const float2*>(src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
#endif
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) {   // 2^x, -inf -> 0
    float y;
#ifdef USE_MACA
        y = exp2f(x);
#else
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
#endif
    return y;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, basalt_shfl_xor(v, o, 32));
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, basalt_shfl_xor(v, 1, 32));
    return fmaxf(v, basalt_shfl_xor(v, 2, 32));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += basalt_shfl_xor(v, 1, 32);
    return v + basalt_shfl_xor(v, 2, 32);
}

}  // namespace
}  // namespace basalt::kernels
