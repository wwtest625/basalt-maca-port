// src/kernels/cuda/gqa_mma.cuh - the tensor-core helpers of gqa_attn.cu: shared-memory addresses, ldmatrix and the
// mma wrappers.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt: shared helpers
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
#ifdef USE_MACA
    r0 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p));
        r1 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef USE_MACA
    r0 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p));
        r1 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 1);
        r2 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 2);
        r3 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef USE_MACA
    r0 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p));
        r1 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 1);
        r2 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 2);
        r3 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#ifdef USE_MACA
    // MACA scalar fallback: pairwise fp16 dot of the packed words into each accumulator.
        const unsigned aw[4] = {a0, a1, a2, a3}, bw[2] = {b0, b1};
    #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 ah = *reinterpret_cast<const __half2*>(&aw[i]);
            const __half2 bh = *reinterpret_cast<const __half2*>(&bw[i >> 1]);
            const float2 av = __half22float2(ah), bv = __half22float2(bh);
            c[i] += av.x * bv.x + av.y * bv.y;
        }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
#ifdef USE_MACA
    // MACA scalar fallback: fp16 accumulate, stored back as packed half2.
        const unsigned aw[4] = {a0, a1, a2, a3}, bw[2] = {b0, b1};
    #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const __half2 ah = *reinterpret_cast<const __half2*>(&aw[2*i]);
            const __half2 bh = *reinterpret_cast<const __half2*>(&bw[i]);
            const float2 av = __half22float2(ah), bv = __half22float2(bh);
            const float2 cv = __half22float2(*reinterpret_cast<const __half2*>(&c[i]));
            const __half2 rh = __floats2half2_rn(cv.x + av.x*bv.x, cv.y + av.y*bv.y);
            c[i] = *reinterpret_cast<const unsigned*>(&rh);
        }
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
#ifdef USE_MACA
    // MACA scalar fallback: signed byte dot into each int accumulator.
        const unsigned aw[4] = {a0, a1, a2, a3}, bw[2] = {b0, b1};
    #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int acc = c[i];
    #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc += static_cast<signed char>((aw[i] >> (8*k)) & 0xff) * static_cast<signed char>((bw[i >> 1] >> (8*k)) & 0xff);
            c[i] = acc;
        }
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
#ifdef USE_MACA
    r0 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p));
        r1 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
#endif
}

}  // namespace
}  // namespace basalt::kernels
