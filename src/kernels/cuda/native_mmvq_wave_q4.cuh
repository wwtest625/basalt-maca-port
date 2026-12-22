#pragma once

#ifdef USE_MACA
namespace basalt::kernels {
namespace {

// Read the aligned header in one vector. Each group of four lanes handles two 32-value subblocks.
__device__ __forceinline__ Q4KTraits::W wave_weight(const Q4KBlock* w, int lane) {
    const uint4 header = *reinterpret_cast<const uint4*>(w);
    const int group = lane >> 2;
    const int shift = (group & 1) * 16;
    const unsigned scale = header.y >> shift, minimum = header.z >> shift, high = header.w >> shift;
    Q4KTraits::W r;
    r.dm = *reinterpret_cast<const half2*>(&header.x);
    r.aux[0] = group < 2 ? scale & 0x3f3f : (high & 0x0f0f) | ((scale & 0xc0c0) >> 2);
    r.aux[1] = group < 2 ? minimum & 0x3f3f : ((high >> 4) & 0x0f0f) | ((minimum & 0xc0c0) >> 2);
    r.bq8_offset = group * 2;
    const int* codes = reinterpret_cast<const int*>(w->qs) + group * 8 + (lane & 3);
    r.v[0] = codes[0];
    r.v[1] = codes[4];
    return r;
}

// Each half-wave owns two of the four original warp accumulators. Do not combine them in pairs:
// the single-column reference adds warp 1, then 2, then 3 before the 32-lane butterfly.
template<int Cols, int Rows>
__device__ __forceinline__ void wave_q4(const Q4KBlock* w, const Q81Block* x, float* y,
                                       int blocks, int out, int row, int lane) {
    if (row >= out) return;
    float acc[Rows][Cols][2] = {};
    const int sub = lane & 15;
    for (int k = lane / 16; k < blocks; k += 8) {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int b = k + 4 * part;
            if (b >= blocks) continue;
            Q4KTraits::W r[Rows];
#pragma unroll
            for (int j = 0; j < Rows; ++j)
                r[j] = wave_weight(w + size_t(row + j) * blocks + b, sub);
#pragma unroll
            for (int c = 0; c < Cols; ++c) {
                const Q81Block* a = x + (c * blocks + b) * 8;
#pragma unroll
                for (int j = 0; j < Rows; ++j)
                    acc[j][c][part] += Q4KTraits::apply(r[j], a, sub * 2);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const float a = acc[j][c][0], b = acc[j][c][1];
            float v = a + basalt_shfl_xor(a, 32, 64);
            v += b;
            v += basalt_shfl_xor(b, 32, 64);
            v = warp_sum(v);
            if (lane == 0) y[c * out + row + j] = v;
        }
    }
}

template<int Cols, int Rows>
__global__ void wave_q4_kernel(const Q4KBlock* w, const Q81Block* x, float* y, int blocks, int out) {
    const int col = blockIdx.y * Cols;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * Rows;
    wave_q4<Cols, Rows>(w, x + col * blocks * 8, y + col * out, blocks, out, row, threadIdx.x);
}

} // namespace

void maca_q4_k_wave(const void* weights, const void* activation, float* y, int in, int out, int cols, void* stream) {
    validate_quant_shape(in, cols, QK);
    validate_pointer(weights);
    validate_pointer(activation);
    validate_pointer(y);
    validate_stream(stream);
    if (out <= 0 || reinterpret_cast<uintptr_t>(weights) % 16) throw std::invalid_argument("invalid wave Q4_K matrix");
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(activation);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(64, 2);
    const int blocks = in / QK;
    if (cols >= 8) {
        const int tiles = cols / 8;
        wave_q4_kernel<8, 1><<<dim3((out + 1) / 2, tiles), threads, 0, s>>>(w, x, y, blocks, out);
        launch_check();
        x += tiles * 8 * blocks * 8;
        y += size_t(tiles) * 8 * out;
        cols %= 8;
    }
    if (!cols) return;
    const int grid = (out + 1) / 2;
    if (cols == 1 && out % 2 == 0) {
        wave_q4_kernel<1, 2><<<(out + 3) / 4, threads, 0, s>>>(w, x, y, blocks, out);
    } else if (cols == 3) {
        wave_q4_kernel<3, 1><<<grid, threads, 0, s>>>(w, x, y, blocks, out);
    } else if (cols == 4) {
        wave_q4_kernel<4, 1><<<grid, threads, 0, s>>>(w, x, y, blocks, out);
    } else {
        native_q4_k_mmvq(w, x, y, in, out, cols, stream);
        return;
    }
    launch_check();
}
} // namespace basalt::kernels
#endif
