// src/kernels/cuda/fp8_gemm.cu - MACA port: real mcBLAS FP8 (row-scaled E4M3) projection.
#ifdef USE_MACA
// Row-scaled E4M3(x) times row-scaled E4M3(w), computed exactly by:
//   (a) software IEEE E4M3FN encode/decode kernels (no FP8 tensor cores on MACA),
//   (b) libmcblas cublasGemmEx with BF16 operands and FP32 accumulate,
//   (c) exact epilogues applying the two row scales and the requested output form.
// No tensor-map / mma.sync path is used; original CUDA code is preserved in the #else branch.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cublas_v2.h>
#include <mutex>
#include <type_traits>
#include "basalt/kernels/maca_capture.hpp"

namespace basalt::kernels {
namespace {

constexpr int kMaxDev = 16;
constexpr int kMaxStreams = 64;
struct Fp8StreamCtx {
    uintptr_t stream_key = 0;
    bool used = false;
    cublasHandle_t handle = nullptr;
    std::uint16_t* xbuf = nullptr;   // decoded x [tokens][k] BF16
    std::uint16_t* wbuf = nullptr;   // decoded w [rows][k] BF16
    float* prod = nullptr;           // products [tokens][rows] FP32
    size_t xbytes = 0, wbytes = 0, pbytes = 0;
};
std::mutex g_fp8_mu[kMaxDev];
Fp8StreamCtx g_fp8_ctx[kMaxDev][kMaxStreams] = {};

void fp8_buf(cudaStream_t st, std::uint16_t*& buf, size_t& have, size_t need) {
    if (buf == nullptr || have < need) {
        RelaxedCapture relaxed;   // the first call may arrive inside a graph capture
        if (buf) {
            cudaStreamSynchronize(st);
            cudaFree(buf);
        }
        if (cudaMalloc(reinterpret_cast<void**>(&buf), need) != cudaSuccess) {
            basalt::log::error("basalt", "fp8 gemm: scratch allocation failed (%zu bytes)", need);
            std::exit(1);
        }
        have = need;
    }
}

Fp8StreamCtx& fp8_ctx_for(int dev, cudaStream_t st, size_t xneed, size_t wneed, size_t pneed) {
    std::lock_guard<std::mutex> lock(g_fp8_mu[dev]);
    const uintptr_t key = reinterpret_cast<uintptr_t>(st);
    Fp8StreamCtx* found = nullptr;
    for (int i = 0; i < kMaxStreams; ++i) {
        if (g_fp8_ctx[dev][i].used && g_fp8_ctx[dev][i].stream_key == key) {
            found = &g_fp8_ctx[dev][i];
            break;
        }
    }
    if (found == nullptr) {
        for (int i = 0; i < kMaxStreams; ++i) {
            if (!g_fp8_ctx[dev][i].used) {
                found = &g_fp8_ctx[dev][i];
                found->used = true;
                found->stream_key = key;
                break;
            }
        }
        if (found == nullptr) {
            found = &g_fp8_ctx[dev][0];
            cublasSetStream(found->handle, st);
        }
    }
    Fp8StreamCtx& ctx = *found;
    {
        RelaxedCapture relaxed;   // the first call may arrive inside a graph capture
        if (ctx.handle == nullptr) {
            const cublasStatus_t cs = cublasCreate(&ctx.handle);
            if (cs != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "fp8 gemm: cublasCreate: status %d", (int) cs);
                std::exit(1);
            }
            cublasSetStream(ctx.handle, st);
        }
        fp8_buf(st, ctx.xbuf, ctx.xbytes, xneed);
        fp8_buf(st, ctx.wbuf, ctx.wbytes, wneed);
        if (ctx.prod == nullptr || ctx.pbytes < pneed) {
            if (ctx.prod) {
                cudaStreamSynchronize(st);
                cudaFree(ctx.prod);
            }
            if (cudaMalloc(reinterpret_cast<void**>(&ctx.prod), pneed) != cudaSuccess) {
                basalt::log::error("basalt", "fp8 gemm: prod allocation failed (%zu bytes)", pneed);
                std::exit(1);
            }
            ctx.pbytes = pneed;
        }
    }
    return ctx;
}

// IEEE E4M3FN: sign(1) exp(4, bias 7) mant(3); exp field 15 with mant 7 is the only NaN and
// is never produced (saturated to 0x7e = 448).  Mantissa rounding is round-to-nearest-even.
__device__ __forceinline__ std::uint8_t e4m3_encode(float v) {
    const std::uint32_t u = __float_as_uint(v);
    const unsigned sign = (u >> 24) & 0x80u;
    const unsigned bias_exp = (u >> 23) & 0xffu;
    const std::uint32_t mant = u & 0x7fffffu;
    if (bias_exp == 0xffu) return (std::uint8_t) (sign | 0x7eu);   // Inf / NaN -> max finite
    int e = (int) bias_exp - 127;
    if (e > 8) return (std::uint8_t) (sign | 0x7eu);               // > 448
    if (e >= -6) {
        // 23-bit mantissa -> 3 bits, RNE: bias 0x7ffff + tie-to-even bit.
        std::uint32_t r = (mant + 0x7ffffu + ((mant >> 20) & 1u)) >> 20;
        if (r >= 8) { r >>= 1; ++e; }                               // mantissa carry
        if (e > 8) return (std::uint8_t) (sign | 0x7eu);
        if (e == 8 && r >= 7) return (std::uint8_t) (sign | 0x7eu); // exp=15,m=7 is NaN -> saturate
        return (std::uint8_t) (sign | ((unsigned) (e + 7) << 3) | (r & 7u));
    }
    // subnormal: value / 2^-9 = |v| * 512, rounded to nearest even integer in 0..7.
    const float scaled = fabsf(v) * 512.0f;
    unsigned m;
    if (scaled >= 7.5f) m = 8;                                      // carry to min normal (0x08)
    else if (scaled >= 6.5f) m = 7;
    else if (scaled >= 5.5f) m = 6;
    else if (scaled >= 4.5f) m = 5;
    else if (scaled >= 3.5f) m = 4;
    else if (scaled >= 2.5f) m = 3;
    else if (scaled >= 1.5f) m = 2;
    else if (scaled >= 0.5f) m = 1;
    else m = 0;
    if (m >= 8) return (std::uint8_t) (sign | 0x08u);               // min normal exp=1,m=0
    return (std::uint8_t) (sign | m);
}

__device__ __forceinline__ float e4m3_decode(std::uint8_t c) {
    const unsigned sign = c & 0x80u, e = (c >> 3) & 0x0fu, m = c & 7u;
    if (e == 0) {
        const float v = (float) m * 0.001953125f;  // m * 2^-9 (E4M3FN subnormal)
        return sign ? -v : v;
    }
    if (e == 15 && m == 7) return 0.0f;           // NaN -> 0 (clamp never produces it)
    const float p = (1.0f + (float) m * 0.125f) * __int_as_float(((int) (e - 7) + 127) << 23);
    return sign ? -p : p;
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

template <class T>
__global__ void fp8_quantize_kernel(const T* __restrict__ x, int k, std::uint8_t* __restrict__ codes,
                                    float* __restrict__ scales) {
    const int row = blockIdx.x;
    const T* xr = x + (int64_t) row * k;
    auto as_float = [](T val) -> float {
        if constexpr (std::is_same_v<T, std::uint16_t>)
            return bf16_to_f32(val);  // BF16 raw bits, not an integer value
        else
            return (float) val;
    };
    float amax = 0.0f;
    for (int c = threadIdx.x; c < k; c += blockDim.x)
        amax = fmaxf(amax, fabsf(as_float(xr[c])));
    // block reduce
    __shared__ float red[256];
    const int t = threadIdx.x;
    red[t] = amax;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (t < o) red[t] = fmaxf(red[t], red[t + o]);
        __syncthreads();
    }
    amax = red[0];
    const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
    if (t == 0) scales[row] = scale;
    for (int c = t; c < k; c += blockDim.x)
        codes[(int64_t) row * k + c] = e4m3_encode(as_float(xr[c]) * inv);
}

__global__ void fp8_decode_kernel(const std::uint8_t* __restrict__ codes, std::uint16_t* __restrict__ out,
                                  int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(e4m3_decode(codes[i]));
}

__global__ void fp8_epilogue_kernel(const float* __restrict__ prod, const float* __restrict__ xs,
                                    const std::uint16_t* __restrict__ ws, void* __restrict__ y,
                                    int rows, int k_tokens, int mode, const float* __restrict__ beta,
                                    const float* __restrict__ routed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) k_tokens * rows;
    if (i >= total) return;
    const int r = (int) (i % rows), t = (int) (i / rows);
    const float scale = xs[t] * bf16_to_f32(ws[r]);
    float v = __fmul_rn(prod[i], scale);
    if (mode == 0) {                                   // Store BF16
        reinterpret_cast<__nv_bfloat16*>(y)[i] = __float2bfloat16_rn(v);
    } else if (mode == 1) {                            // Store FP32
        static_cast<float*>(y)[i] = v;
    } else if (mode == 2) {                            // SwiGLU: rows = gate|up, out width = rows/2
        const int width = rows / 2;
        if (r >= width) return;
        const float gate = v;
        const float up = __fmul_rn(prod[(int64_t) t * rows + r + width], xs[t] * bf16_to_f32(ws[r + width]));
        const float silu = gate / (1.0f + expf(-gate));
        reinterpret_cast<__nv_bfloat16*>(y)[(int64_t) t * width + r] = __float2bfloat16_rn(__fmul_rn(silu, up));
    } else {                                           // SharedDown: y = (routed?routed:0) + beta[t]*prod
        const float base = routed ? routed[i] : 0.0f;
        static_cast<float*>(y)[i] = __fadd_rn(base, __fmul_rn(beta[t], v));
    }
}

void run_epilogue(const float* prod, const Fp8A8Gemm& g, void* y, int mode, const float* beta,
                  const float* routed, cudaStream_t st) {
    const int64_t total = (int64_t) g.tokens * g.rows;
    const int block = 256;
    fp8_epilogue_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, st>>>(
        prod, g.x_scales, g.w_scales, y, g.rows, g.tokens, mode, beta, routed);
}

void fp8_product(const Fp8A8Gemm& g, void* out, int mode, const float* beta, const float* routed, void* stream) {
    if (g.tokens <= 0 || g.rows <= 0 || g.k <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev) dev = 0;
    const size_t xn = (size_t) g.tokens * g.k, wn = (size_t) g.rows * g.k;
    const size_t pn = (size_t) g.tokens * g.rows;
    Fp8StreamCtx& ctx = fp8_ctx_for(dev, st, xn * sizeof(std::uint16_t), wn * sizeof(std::uint16_t), pn * sizeof(float));
    std::uint16_t *xb = ctx.xbuf, *wb = ctx.wbuf;
    float* prod = ctx.prod;
    const int block = 256;
    fp8_decode_kernel<<<(unsigned) ((xn + block - 1) / block), block, 0, st>>>(g.x, xb, xn);
    fp8_decode_kernel<<<(unsigned) ((wn + block - 1) / block), block, 0, st>>>(g.w, wb, wn);
    const float alpha = 1.0f, zero = 0.0f;
    const cublasStatus_t cs = cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, g.rows, g.tokens, g.k,
                                           &alpha, wb, CUDA_R_16BF, g.k, xb, CUDA_R_16BF, g.k, &zero, prod,
                                           CUDA_R_32F, g.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: cublasGemmEx: status %d", (int) cs);
        std::exit(1);
    }
    run_epilogue(prod, g, out, mode, beta, routed, st);
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    if (tokens <= 0 || k <= 0) return;
    fp8_quantize_kernel<<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
}
void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    if (tokens <= 0 || k <= 0) return;
    fp8_quantize_kernel<<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
}
void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) { fp8_product(g, y, 0, nullptr, nullptr, stream); }
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) { fp8_product(g, y, 1, nullptr, nullptr, stream); }
void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) { fp8_product(g, y, 2, nullptr, nullptr, stream); }
void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    fp8_product(g, y, 3, beta, routed, stream);
}

}  // namespace basalt::kernels

#else  // !USE_MACA
// src/kernels/cuda/fp8_gemm.cu - see include/basalt/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda.h>

#include <type_traits>

namespace basalt::kernels {
namespace fp8_tma {

namespace {
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}
}  // namespace

TmaMap fp8_tma_map(const std::uint8_t* pointer, int rows, int k, int block_rows, int block_k) {
    CUtensorMap result{};
    const cuuint64_t dimensions[]{static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(rows)};
    const cuuint64_t strides[]{static_cast<cuuint64_t>(k)};
    const cuuint32_t box[]{static_cast<cuuint32_t>(block_k), static_cast<cuuint32_t>(block_rows)};
    const cuuint32_t steps[]{1, 1};
    const auto swizzle = block_k == 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const EncodeFn f = encode_fn();
    // Copy the represented E4M3 bytes; the row scales remain explicit epilogue operands.
    if (f == nullptr || f(&result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<std::uint8_t*>(pointer), dimensions,
                          strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        basalt::log::error("basalt", "fp8 gemm: FP8 TMA descriptor for [%d x %d] (box %d x %d) failed", rows, k, block_rows,
                     block_k);
        std::abort();
    }
    TmaMap m;
    std::memcpy(&m, &result, sizeof m);
    return m;
}

}  // namespace fp8_tma

namespace {
using namespace fp8_tma;

template <class In>
__device__ __forceinline__ float2 load_pair(const In* x, std::int64_t pair) {
    if constexpr (std::is_same_v<In, float>)
        return reinterpret_cast<const float2*>(x)[pair];
    else
        return bf16x2_bits_to_float2(reinterpret_cast<const std::uint32_t*>(x)[pair]);
}

// ninfer fp8_a8_quantize_kernel: one CTA a token, amax / 448 as the token's scale, E4M3 codes saturated.
template <class In, int Threads>
__global__ __launch_bounds__(Threads, 2) void fp8_a8_quantize_kernel(const In* __restrict__ input, int k,
                                                                     std::uint8_t* __restrict__ codes,
                                                                     float* __restrict__ scales) {
    constexpr int warps = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;
    const int token = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pairs_per_token = k / 2;
    const std::int64_t base = static_cast<std::int64_t>(token) * pairs_per_token;
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(codes + static_cast<std::int64_t>(token) * k);
    float maximum = 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) token_scale = maximum > 0.0F ? maximum / 448.0F : 0.0F;
    }
    __syncthreads();
    const float scale = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    for (int pair = tid; pair < pairs_per_token; pair += Threads) {
        const float2 v = load_pair(input, base + pair);
        output_pairs[pair] = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}

struct LinearF32Output {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// The plain projection: NInfer's RTX 5090 tile tiers (32x64 for short windows, 64x128 mid, 128x128 bulk).
using Thin = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using Mid = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using Bulk = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
// Bulk with exactly 256 rows into FP32 (the hyper-connection down product): 64-token tiles on four consumer warps, two
// CTAs a SM, a token tile's two row tiles launched next to each other (the second can find the activations in L2); the
// same K order per output
using Narrow = Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 2, Fp8MmaRaster::RowFast>;

template <class Output>
void gemm(const Fp8A8Gemm& g, Output out, cudaStream_t s) {
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    if (g.tokens <= 32 || g.rows % 128 != 0)
        launch_fp8_a8_tma_mma<Thin>(p, out, LinearIdentityEpilogue{}, s);
    else if (g.tokens <= 256)
        launch_fp8_a8_tma_mma<Mid>(p, out, LinearIdentityEpilogue{}, s);
    else if constexpr (std::is_same_v<Output, LinearF32Output>) {
        if (g.rows == 256)
            launch_fp8_a8_tma_mma<Narrow>(p, out, LinearIdentityEpilogue{}, s);
        else
            launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
    } else
        launch_fp8_a8_tma_mma<Bulk>(p, out, LinearIdentityEpilogue{}, s);
}

void check(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 128 != 0 || g.rows % 64 != 0) {
        basalt::log::error("basalt", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}
}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<__nv_bfloat16, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    fp8_a8_quantize_kernel<float, 256><<<tokens, 256, 0, (cudaStream_t) stream>>>(x, k, codes, scales);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    check(g);
    gemm(g, LinearBf16Output{reinterpret_cast<__nv_bfloat16*>(y), g.rows}, (cudaStream_t) stream);
}

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check(g);
    gemm(g, LinearF32Output{y, g.rows}, (cudaStream_t) stream);
}

void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const LinearBf16Output out{reinterpret_cast<__nv_bfloat16*>(y), g.rows / 2};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, SwiGluTokenMajorMmaRows<S>{});
        return;
    }
    const auto launch = [&]<class Schedule> {
        using S = Schedule;
        launch_fp8_a8_tma_mma<S>(p, out, SwiGluTokenMajorMmaEpilogue{}, stream, nullptr, SwiGluTokenMajorMmaRows<S>{});
    };
    if (g.tokens <= 256)
        launch.template operator()<Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 2, 2>>();
    else if (g.tokens <= 512)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 4, 2, 2>>();
    else if (g.tokens < 2048)
        launch.template operator()<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>();
    else
        launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 4, 4, 2, 1>>();
}

void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream_) {
    check(g);
    const auto stream = (cudaStream_t) stream_;
    const Fp8A8Operands p{g.x, g.x_scales, g.w, reinterpret_cast<const __nv_bfloat16*>(g.w_scales), g.rows, g.k, g.tokens};
    const SharedF32Output out{y, beta, routed, g.rows};
    if (g.tokens <= 64) {
        using S = Fp8A8T16R64K128;
        launch_fp8_a8_mma<S>(p, out, SharedA8Epilogue{}, stream);
    } else if (g.tokens <= 256) {
        using S = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    } else {
        using S = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>;
        launch_fp8_a8_tma_mma<S>(p, out, SharedA8Epilogue{}, stream, nullptr);
    }
}

}  // namespace basalt::kernels

#endif  // USE_MACA
