// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu}.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#ifdef USE_MACA
#include "basalt/maca/maca_compat.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#endif
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template<int BlockSize>
__global__ void norm(const float* input, const float* __restrict__ gamma, float* output,
                     int n_cols, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row_offset = std::size_t(blockIdx.x) * n_cols;
    input += row_offset; output += row_offset;
    float partial = 0.0f;
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
        const float x = input[col];
        partial += x * x;
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    // All reads of input for the reduction precede this barrier. Afterwards,
    // each thread reads/writes only its own elements, allowing exact in-place use.
    __syncthreads();
    partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize)
        output[col] = scale * input[col] * gamma[col];
}
__device__ __forceinline__ float gate_value(const float attn, const float raw) {
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    return attn * sigmoid;
}
__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,
                     int n_head, int head_dim) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_head) * head_dim) return;
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    output[i] = gate_value(attn[i], raw);
}
#ifdef USE_MACA
__global__ void zero_rows(uint8_t* base, size_t pitch, size_t width, size_t rows) {
    for (size_t row = blockIdx.x; row < rows; row += gridDim.x)
        for (size_t i = threadIdx.x; i < width; i += blockDim.x) base[row * pitch + i] = 0;
}

struct QsaQ81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(QsaQ81Block) == 36, "Q8_1 layout");
static_assert(offsetof(QsaQ81Block, qs) == 4, "Q8_1 quantized-value offset");

__device__ __forceinline__ float maca_warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x += basalt_shfl_xor(x, offset, 32);
    return x;
}
__device__ __forceinline__ float maca_warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x = fmaxf(x, basalt_shfl_xor(x, offset, 32));
    return x;
}
__global__ void gate_q8_1(const float* attn, const float* __restrict__ q_full, QsaQ81Block* output,
                          int head_dim, std::size_t total) {
    pdl_launch_dependents();
    pdl_wait();
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float gated = gate_value(attn[i], raw);
    const float amax = maca_warp_max(fabsf(gated));
    const float sum = maca_warp_sum(gated);
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = basalt::kernels::q8_1_quant(gated, d, amax);
    output[i / 32].qs[i % 32] = q;
    if ((i & 31) == 0) output[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
}
#endif
std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 || std::uint64_t(cols) * rows > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native QSA requires positive bounded dimensions");
    return std::size_t(cols) * rows;
}
bool valid(const void* ptr, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return ptr && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes,
             float* output, void* stream) {
    if (!stream || !valid(input, in_bytes) || !valid(weight, weight_bytes) || !valid(output, in_bytes) ||
        overlap(input, in_bytes, weight, weight_bytes) || overlap(output, in_bytes, weight, weight_bytes) ||
        (input != output && overlap(input, in_bytes, output, in_bytes)))
        throw std::invalid_argument("native QSA requires a stream, aligned spans, and disjoint buffers or exact input/output alias");
}
void check_launch() {
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("native QSA launch: ") + cudaGetErrorString(result));
}
} // namespace


void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream) {
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
    buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    if (n_cols < 1024)
        norm<256><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    else
        norm<1024><<<unsigned(n_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    check_launch();
}
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream) {
    const auto count = elements(head_dim, n_head);
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    gate<<<unsigned((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output, n_head, head_dim);
    check_launch();
}
#ifdef USE_MACA
void maca_qsa_zero_rows(void* base, size_t pitch, size_t width, size_t rows, void* stream) {
    // mcMemset2DAsync validates the entire span against the first VMM allocation.
    // Device stores instead follow each mapping of the contiguous virtual range.
    if (!rows || !width) return;
    const unsigned blocks = rows > 65535 ? 65535 : (unsigned) rows;
    zero_rows<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<uint8_t*>(base), pitch, width, rows);
    check_launch();
}

void native_qsa_gate_q8_1(const float* attn, const float* q_full, void* output,
                          int n_head, int head_dim, int n_rows, void* stream) {
    const auto row_size = elements(head_dim, n_head);
    const auto count = elements(int(row_size), n_rows);
    constexpr std::size_t block_bytes = sizeof(QsaQ81Block);
    const auto output_bytes = count / 32 * block_bytes;
    if (row_size % 32 != 0 || !stream || !valid(attn, count * sizeof(float)) ||
        !valid(q_full, count * 2 * sizeof(float)) || !valid(output, output_bytes) ||
        overlap(attn, count * sizeof(float), q_full, count * 2 * sizeof(float)) ||
        overlap(attn, count * sizeof(float), output, output_bytes) ||
        overlap(q_full, count * 2 * sizeof(float), output, output_bytes))
        throw std::invalid_argument("native QSA fused gate/Q8_1 requires aligned disjoint buffers and 32-value rows");
    constexpr int threads = 256;
    const auto blocks = unsigned((count + threads - 1) / threads);
    launch_pdl(gate_q8_1, dim3(blocks), dim3(threads), 0, static_cast<cudaStream_t>(stream),
               attn, q_full, static_cast<QsaQ81Block*>(output), head_dim, count);
    check_launch();
}
#endif
} // namespace basalt::kernels
