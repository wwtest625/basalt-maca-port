// include/basalt/maca/maca_compat.cuh - Cross-architecture Warp & MACA compatibility primitives.
//
// NVIDIA GPUs execute 32 threads per warp (mask 0xffffffffU), while MetaX MACA GPUs natively execute
// 64 threads per wavefront/warp (mask 0xffffffffffffffffULL). All warp-level shuffles, ballots, and
// reductions should go through these helpers rather than hardcoding 32 or 0xffffffff.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#ifdef USE_MACA
// TODO(MACA-ACCURACY): CUDA driver TMA descriptor types are unavailable on MACA.  These are
// compile-through shims; tensor-map descriptor creation and TMA loads must be replaced with
// mcBLAS/MATLASS or ordinary loads before GPU deployment.
// Minimal driver-API shims.  cu-bridge already supplies CUresult/cuuint*_t, so only add
// what is missing; CUtensorMap itself is null on the MACA toolchain.
struct CUtensorMap { alignas(64) unsigned char opaque[128]; };
#define __grid_constant__
using CUtensorMapDataType = int;
using CUtensorMapInterleave = int;
using CUtensorMapSwizzle = int;
using CUtensorMapL2promotion = int;
using CUtensorMapFloatOOBfill = int;
#define CU_TENSOR_MAP_DATA_TYPE_UINT8 0
#define CU_TENSOR_MAP_DATA_TYPE_UINT16 1
#define CU_TENSOR_MAP_INTERLEAVE_NONE 0
#define CU_TENSOR_MAP_SWIZZLE_NONE 0
#define CU_TENSOR_MAP_SWIZZLE_64B 1
#define CU_TENSOR_MAP_SWIZZLE_128B 2
#define CU_TENSOR_MAP_L2_PROMOTION_NONE 0
#define CU_TENSOR_MAP_L2_PROMOTION_L2_128B 1
#define CU_TENSOR_MAP_L2_PROMOTION_L2_256B 2
#define CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE 0

#define BASALT_WARP_SIZE 64
#define BASALT_FULL_MASK 0xffffffffffffffffULL
using basalt_lane_mask_t = uint64_t;
#else
#define BASALT_WARP_SIZE 32
#define BASALT_FULL_MASK 0xffffffffU
using basalt_lane_mask_t = uint32_t;
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)

template <typename T>
__device__ __forceinline__ T basalt_shfl_xor(T val, int lane_mask, int width = BASALT_WARP_SIZE,
                                             basalt_lane_mask_t mask = BASALT_FULL_MASK) {
    return __shfl_xor_sync(mask, val, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T basalt_shfl_down(T val, unsigned int delta, int width = BASALT_WARP_SIZE,
                                              basalt_lane_mask_t mask = BASALT_FULL_MASK) {
    return __shfl_down_sync(mask, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T basalt_shfl_up(T val, unsigned int delta, int width = BASALT_WARP_SIZE,
                                            basalt_lane_mask_t mask = BASALT_FULL_MASK) {
    return __shfl_up_sync(mask, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T basalt_shfl(T val, int src_lane, int width = BASALT_WARP_SIZE,
                                         basalt_lane_mask_t mask = BASALT_FULL_MASK) {
    return __shfl_sync(mask, val, src_lane, width);
}

__device__ __forceinline__ basalt_lane_mask_t basalt_ballot(int predicate,
                                                            basalt_lane_mask_t mask = BASALT_FULL_MASK) {
    return static_cast<basalt_lane_mask_t>(__ballot_sync(mask, predicate));
}

// A 32-bit ballot for algorithms that partition a MACA 64-thread wavefront into two logical 32-lane
// sub-warps (lane = threadIdx.x & 31).  The shift selects the calling sub-warp's half of the 64-bit
// ballot so bit i keeps the CUDA meaning "lane i of my warp voted true".
__device__ __forceinline__ uint32_t basalt_ballot32(int predicate) {
#ifdef USE_MACA
    return static_cast<uint32_t>(__ballot_sync(BASALT_FULL_MASK, predicate) >> (threadIdx.x & 32));
#else
    return __ballot_sync(0xffffffffU, predicate);
#endif
}

template <typename T>
__device__ __forceinline__ T basalt_warp_reduce_sum(T val) {
#pragma unroll
    for (int offset = BASALT_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += basalt_shfl_xor(val, offset, BASALT_WARP_SIZE);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T basalt_warp_reduce_max(T val) {
#pragma unroll
    for (int offset = BASALT_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const T other = basalt_shfl_xor(val, offset, BASALT_WARP_SIZE);
        val = other > val ? other : val;
    }
    return val;
}

// Logical 32-lane sub-warp reductions: safe on both 32-thread CUDA warps and 64-thread MACA wavefronts
// where algorithms partition data into 32-element tiles (e.g., Q8_0 / K-quant blocks).
template <typename T>
__device__ __forceinline__ T basalt_subwarp32_reduce_sum(T val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += basalt_shfl_xor(val, offset, 32);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T basalt_subwarp32_reduce_max(T val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const T other = basalt_shfl_xor(val, offset, 32);
        val = other > val ? other : val;
    }
    return val;
}

#endif  // __CUDACC__ || __HIPCC__

#ifdef USE_MACA
#define BASALT_MACA_UNSUPPORTED(feature) \
    throw std::runtime_error(std::string("basalt[MACA]: unsupported feature: ") + (feature))
#else
#define BASALT_MACA_UNSUPPORTED(feature) ((void)0)
#endif

// ---------------------------------------------------------------------------
// MACA fallbacks for NVIDIA tensor-core / async-copy PTX.
// These are COMPILE-THROUGH substitutes, NOT numerically equivalent to warp-
// cooperative MMA or cp.async pipelines.  Every use is registered in
// /home/maca_accuracy_todo.md as a TODO(MACA-ACCURACY) item and must be
// replaced with mcBLAS / mcBLASLt / mcFlashAttn / MATLASS before GPU deployment.
// ---------------------------------------------------------------------------
#ifdef USE_MACA

// Byte-wise signed dot (s8 x s8) into an int accumulator word (4 bytes).
__device__ __forceinline__ int basalt_dot_s8_s8_word(unsigned a, unsigned b) {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        acc += static_cast<signed char>((a >> (8*k)) & 0xff) * static_cast<signed char>((b >> (8*k)) & 0xff);
    return acc;
}

// Byte-wise unsigned A x signed B dot into an int accumulator word.
__device__ __forceinline__ int basalt_dot_u8_s8_word(unsigned a, unsigned b) {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
        acc += static_cast<unsigned char>((a >> (8*k)) & 0xff) * static_cast<signed char>((b >> (8*k)) & 0xff);
    return acc;
}

// Generic m16n8k32 s8.s8.s32 shapes used across mmvq/iq/tile kernels: 4 A words x 2 B words -> 4 ints.
template <typename C4, typename A4>
__device__ __forceinline__ void basalt_mma_s8(C4 (&c)[4], const A4 (&a)[4], unsigned b0, unsigned b1) {
    const unsigned bw[2] = {b0, b1};
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] += basalt_dot_s8_s8_word(a[i], bw[i >> 1]);
}
template <typename C4, typename A4>
__device__ __forceinline__ void basalt_mma_u8s8(C4 (&c)[4], const A4 (&a)[4], unsigned b0, unsigned b1) {
    const unsigned bw[2] = {b0, b1};
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] += basalt_dot_u8_s8_word(a[i], bw[i >> 1]);
}

// fp16 / bf16 packed-word dot into fp32 accumulators (compile-through fallback for mma f16/bf16.f32).
__device__ __forceinline__ float basalt_dot_f16_word(unsigned a, unsigned b) {
    const __half2 ah = *reinterpret_cast<const __half2*>(&a);
    const __half2 bh = *reinterpret_cast<const __half2*>(&b);
    const float2 av = __half22float2(ah), bv = __half22float2(bh);
    return av.x * bv.x + av.y * bv.y;
}
template <typename C4, typename A4>
__device__ __forceinline__ void basalt_mma_f16(C4 (&c)[4], const A4 (&a)[4], unsigned b0, unsigned b1) {
    const unsigned bw[2] = {b0, b1};
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] += basalt_dot_f16_word(a[i], bw[i >> 1]);
}

// Pointer-form overload for callers holding a float* accumulator and packed uint32_t* A operands.
__device__ __forceinline__ void basalt_mma_f16(float* c, const uint32_t* a, unsigned b0, unsigned b1) {
    const unsigned bw[2] = {b0, b1};
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] += basalt_dot_f16_word(a[i], bw[i >> 1]);
}

// ldmatrix-style shared reads: pack the first 4 half2 words of p into the output registers.
template <typename R0, typename R1>
__device__ __forceinline__ void basalt_ldmatrix2(R0& r0, R1& r1, const void* p) {
    r0 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p));
    r1 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 1);
}
template <typename R0, typename R1, typename R2, typename R3>
__device__ __forceinline__ void basalt_ldmatrix4(R0& r0, R1& r1, R2& r2, R3& r3, const void* p) {
    basalt_ldmatrix2(r0, r1, p);
    r2 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 2);
    r3 = *reinterpret_cast<const unsigned*>(static_cast<const __half2*>(p) + 3);
}

// cp.async-style copies: direct shared stores; synchronize at stage boundaries via __syncthreads().
__device__ __forceinline__ void basalt_cp16(void* dst, const void* src) {
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
}
__device__ __forceinline__ void basalt_cp8(void* dst, const void* src) {
    *reinterpret_cast<float2*>(dst) = *reinterpret_cast<const float2*>(src);
}
__device__ __forceinline__ void basalt_cp4(void* dst, const void* src) {
    *reinterpret_cast<unsigned*>(dst) = *reinterpret_cast<const unsigned*>(src);
}
__device__ __forceinline__ void basalt_cp_commit() { __syncthreads(); }
__device__ __forceinline__ void basalt_cp_wait() { __syncthreads(); }

// TODO(MACA-ACCURACY): FP8 e4m3x2 -> half2 conversion is not available on MACA; return 0.
// Replace with a correct e4m3 decode (or MATLASS FP8 kernel) before GPU deployment.
__device__ __forceinline__ unsigned basalt_fp8x2_to_half2(unsigned /*w*/) { return 0; }

#endif  // USE_MACA
