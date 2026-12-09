// SPDX-License-Identifier: MIT
// The int8 tensor-core tiles and instructions the MMQ kernels use, from ggml-cuda/mma.cuh of llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d (https://github.com/ggml-org/llama.cpp), trimmed to the I-major int32
// tiles.  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
//
// A tile is a row-major matrix of I rows and J columns, J counted in physical 32 bit elements, spread over a warp;
// get_i and get_j give the position of the lth element of a thread.  A @ B = C with A row-major M x K, B
// column-major K x N and C column-major M x N.  Pointers for load_ldmatrix point to shared memory, 16 byte aligned.
#pragma once

#include "basalt/maca/maca_compat.cuh"

#include "mmq_common.cuh"

namespace ggml_cuda_mma {

    template <int I_, int J_, typename T>
    struct tile {
        static constexpr int I = I_;
        static constexpr int J = J_;

        static constexpr int ne = I * J / 32;
        T x[ne] = {0};

        static __device__ __forceinline__ int get_i(const int l) {
            if constexpr (I == 8 && J == 4) {
                return threadIdx.x / 4;
            } else if constexpr (I == 8 && J == 8) {
                return threadIdx.x / 4;
            } else if constexpr (I == 16 && J == 8) {
                return ((l / 2) * 8) + (threadIdx.x / 4);
            } else {
                static_assert(I == -1, "unsupported tile");
                return -1;
            }
        }

        static __device__ __forceinline__ int get_j(const int l) {
            if constexpr (I == 8 && J == 4) {
                return threadIdx.x % 4;
            } else if constexpr (I == 8 && J == 8) {
                return (l * 4) + (threadIdx.x % 4);
            } else if constexpr (I == 16 && J == 8) {
                return ((threadIdx.x % 4) * 2) + (l % 2);
            } else {
                static_assert(I == -1, "unsupported tile");
                return -1;
            }
        }
    };

    template <int I, int J, typename T>
    static __device__ __forceinline__ void load_generic(tile<I, J, T> & t, const T * __restrict__ xs0, const int stride) {
#pragma unroll
        for (int l = 0; l < t.ne; ++l) {
            t.x[l] = xs0[t.get_i(l)*stride + t.get_j(l)];
        }
    }

    template <typename T>
    static __device__ __forceinline__ void load_ldmatrix(
            tile<8, 8, T> & t, const T * __restrict__ xs0, const int stride) {
        int * xi = (int *) t.x;
        const int * xs = (const int *) xs0 + (threadIdx.x % t.I) * stride + ((threadIdx.x / t.I) * (t.J / 2)) % t.J;
        #ifdef USE_MACA
        // TODO(MACA-ACCURACY): scalar ldmatrix fallback; replace with MATLASS.
        basalt_ldmatrix2(xi[0], xi[1], xs);
        #else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
            : "=r"(xi[0]), "=r"(xi[1])
            : "l"(xs));
        #endif
    }

    template <typename T>
    static __device__ __forceinline__ void load_ldmatrix(
            tile<16, 4, T> & t, const T * __restrict__ xs0, const int stride) {
        int * xi = (int *) t.x;
        const int * xs = (const int *) xs0 + (threadIdx.x % t.I) * stride;
        #ifdef USE_MACA
        // TODO(MACA-ACCURACY): scalar ldmatrix fallback; replace with MATLASS.
        basalt_ldmatrix2(xi[0], xi[1], xs);
        #else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];"
            : "=r"(xi[0]), "=r"(xi[1])
            : "l"(xs));
        #endif
    }

    template <typename T>
    static __device__ __forceinline__ void load_ldmatrix(
            tile<16, 8, T> & t, const T * __restrict__ xs0, const int stride) {
        int * xi = (int * ) t.x;
        const int * xs = (const int *) xs0 + (threadIdx.x % t.I) * stride + (threadIdx.x / t.I) * (t.J / 2);
        #ifdef USE_MACA
        // TODO(MACA-ACCURACY): scalar ldmatrix fallback; replace with MATLASS.
        basalt_ldmatrix4(xi[0], xi[1], xi[2], xi[3], xs);
        #else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
            : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
            : "l"(xs));
        #endif
    }

    static __device__ __forceinline__ void mma(
            tile<16, 8, int> & D, const tile<16, 4, int> & A, const tile<8, 4, int> & B) {
        #ifdef USE_MACA
        // TODO(MACA-ACCURACY): scalar s8 MMA fallback; replace with mcBLAS/MATLASS.
        { const unsigned aw[4] = {A.x[0], A.x[1], 0, 0};
          basalt_mma_s8(D.x, aw, B.x[0], 0); }
        #else
        asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
            : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(B.x[0]));
        #endif
    }

    static __device__ __forceinline__ void mma(
            tile<16, 8, int> & D, const tile<16, 8, int> & A, const tile<8, 8, int> & B) {
        #ifdef USE_MACA
        // TODO(MACA-ACCURACY): scalar MMA fallback; replace with mcBLAS/MATLASS.
        { const unsigned aw[4] = {A.x[0], A.x[1], A.x[2], A.x[3]}; const unsigned bw[2] = {B.x[0], B.x[1]};
          int d_[4] = {0,0,0,0}; basalt_mma_s8(d_, aw, bw[0], bw[1]);
          D.x[0] = d_[0];
          D.x[1] = d_[1];
          D.x[2] = d_[2];
          D.x[3] = d_[3];
        }
        #else
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
            : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
        #endif
    }
}
