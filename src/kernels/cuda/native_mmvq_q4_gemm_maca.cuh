#pragma once
#ifdef USE_MACA

// Included beside the packed Q4_K decode kernel. Each wave owns one parity of K blocks
// and one pair of 32-value subblocks. An instruction yields four prompt rows per lane.
using MmaPair = int __attribute__((ext_vector_type(2)));
using MmaQuad = int __attribute__((ext_vector_type(4)));

template<int Blocks, int Tile>
__device__ __forceinline__ void q4_gemm_tile(const int2* __restrict__ codes, const uint2* __restrict__ meta,
                                             const WaveInput* __restrict__ input, float* y, int out,
                                             float (&parts)[8][Tile][64]) {
    const int lane = threadIdx.x, wave = threadIdx.y, index = lane % 16, quarter = lane / 16;
    const int first = blockIdx.x * 16, col = blockIdx.y * Tile;
    constexpr int stride = Blocks * 16, groups = Tile == 16 ? 4 : 1, cols = Tile / groups;
    static_assert(Blocks % 2 == 0 && (Tile == 16 || Tile == 4 || Tile == 2 || Tile == 1));
    const int base = Tile == 16 ? col + 4 * quarter : col;
    float combined[Tile] = {};
#pragma unroll 1
    for (int warp = 0; warp < 4; ++warp) {
        float acc[Tile] = {};
        for (int b = 2 * warp; b < Blocks; b += 8) {
            const int k = b * 16 + wave * 4;
            const int2 v = codes[first * stride + (k + quarter) * 16 + index];
            const uint2 m = meta[first * (stride / 4) + k * 4 + index];
            const auto x = input[(col + index % Tile) * stride + k + quarter].codes;
            constexpr int mask = 0x0f0f0f0f;
            const MmaPair low = {v.x & mask, v.y & mask};
            const MmaPair high = {(v.x >> 4) & mask, (v.y >> 4) & mask};
            // Isolate each eight-byte dot before scaling. A single unmasked K=32 dot
            // would round four partials together and change the Q8_1 quantization downstream.
#pragma unroll
            for (int j = 0; j < groups; ++j) {
                // Short tiles replicate the inputs, assigning one K quarter to each four-row group.
                const bool active = (Tile == 16 ? j : index / 4) == quarter;
                const auto a = __builtin_mxc_mma_16x16x32i8(active ? MmaPair{x.x, x.y} : MmaPair{}, low, MmaQuad{});
                const auto z = __builtin_mxc_mma_16x16x32i8(active ? MmaPair{x.z, x.w} : MmaPair{}, high, MmaQuad{});
#pragma unroll
                for (int c = 0; c < cols; ++c) {
                    const auto& value = input[(base + c) * stride + k + (Tile == 16 ? j : quarter)];
                    acc[j * cols + c] += wave_scale(a[c], z[c], m, value);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < Tile; ++j) combined[j] += acc[j];
    }
#pragma unroll
    for (int j = 0; j < Tile; ++j) parts[wave][j][lane] = combined[j];
    __syncthreads();
    if (wave >= cols) return;
    // Transpose the wave dimension, then replay the decode XOR tree (16,8,4,2,1).
    float sum[8][groups];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
#pragma unroll
        for (int j = 0; j < groups; ++j) sum[w][j] = parts[w][j * cols + wave][lane];
    }
#pragma unroll
    for (int s = 4; s; s /= 2) {
#pragma unroll
        for (int i = 0; i < s; ++i) {
#pragma unroll
            for (int j = 0; j < groups; ++j) sum[i][j] += sum[i + s][j];
        }
    }
    float result = sum[0][0];
    if constexpr (Tile == 16) {
        result = (result + sum[0][2]) + (sum[0][1] + sum[0][3]);
    } else {
        result += basalt_shfl_xor(result, 32, 64);
        result += basalt_shfl_xor(result, 16, 64);
        if (quarter) return;
    }
    y[(base + wave) * out + first + index] = result;
}

template<int Blocks, int Tile>
__global__ void q4_gemm_kernel(const int2* codes, const uint2* meta, const WaveInput* input, float* y, int out) {
    __shared__ float parts[8][Tile][64];
    q4_gemm_tile<Blocks>(codes, meta, input, y, out, parts);
}
#endif
