#pragma once

#ifdef USE_MACA
namespace basalt::kernels {
namespace {

struct alignas(16) WaveInput {
    int4 codes;
    float2 scale;
    int2 sums;
};
static_assert(sizeof(WaveInput) == 32);

__global__ void pack_q4_weights(const Q4KBlock* src, int2* codes, uint2* meta, int blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i / 16 >= blocks) return;
    const auto r = Q4KTraits::load(src + i / 16, (i % 16) * 2);
    codes[i] = make_int2(r.v[0], r.v[1]);
    if (i % 4 == 0) {
        const unsigned dm = __half_as_ushort(__low2half(r.dm)) | (unsigned(__half_as_ushort(__high2half(r.dm))) << 16);
        meta[i / 4] = make_uint2(dm, pack_scale_min(r.aux));
    }
}

__global__ void pack_q4_input(const Q81Block* x, WaveInput* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto* pair = x + (i / 4) * 2;
    const auto* a = reinterpret_cast<const int*>(pair[0].qs) + i % 4;
    const auto* b = reinterpret_cast<const int*>(pair[1].qs) + i % 4;
    constexpr int ones = 0x01010101;
    dst[i] = {make_int4(a[0], a[4], b[0], b[4]), make_float2(__low2float(pair[0].ds), __low2float(pair[1].ds)),
              make_int2(DP4A(ones, a[4], DP4A(ones, a[0], 0)), DP4A(ones, b[4], DP4A(ones, b[0], 0)))};
}

__device__ __forceinline__ float wave_dot(int2 v, uint2 m, const WaveInput& x) {
    constexpr int mask = 0x0f0f0f0f;
    const int a = DP4A(v.y & mask, x.codes.y, DP4A(v.x & mask, x.codes.x, 0));
    const int b = DP4A((v.y >> 4) & mask, x.codes.w, DP4A((v.x >> 4) & mask, x.codes.z, 0));
    // Match q4_q8_dot_impl's two successive updates, including the first product's rounding.
    float d = 0.f, t = 0.f;
    d += x.scale.x * (a * int(packed_byte(m.y, 0)));
    t += x.scale.x * (x.sums.x * int(packed_byte(m.y, 2)));
    d += x.scale.y * (b * int(packed_byte(m.y, 1)));
    t += x.scale.y * (x.sums.y * int(packed_byte(m.y, 3)));
    return __half2float(__ushort_as_half(m.x & 0xffff)) * d - __half2float(__ushort_as_half(m.x >> 16)) * t;
}

template<int Blocks, int Cols>
__global__ void wave_q4_kernel(const int2* __restrict__ codes, const uint2* __restrict__ meta,
                               const WaveInput* __restrict__ input, float* y, int out) {
    constexpr int rows = 4, stride = Blocks * 16;
    const int lane = threadIdx.x, first = (blockIdx.x * blockDim.y + threadIdx.y) * rows;
    const int col = blockIdx.y * Cols;
    if (first >= out) return;
    float acc[rows][Cols][2] = {};
#pragma unroll 2
    for (int i = 0; i < Blocks; i += 4) {
        const int k = i * 16 + lane;
        if (k >= stride) continue;
        int2 v[rows];
        uint2 m[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int index = (first + r) * stride + k;
            v[r] = codes[index];
            m[r] = meta[index / 4];
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const auto x = input[(col + c) * stride + k];
#pragma unroll
            for (int r = 0; r < rows; ++r) acc[r][c][i / 4 % 2] += wave_dot(v[r], m[r], x);
        }
    }
    // The two half-waves own reference warps 0/1 and 2/3. Add in ascending order.
#pragma unroll
    for (int r = 0; r < rows; ++r) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const float a = acc[r][c][0], b = acc[r][c][1];
            float v = a + basalt_shfl_xor(a, 32, 64);
            v += b;
            v += basalt_shfl_xor(b, 32, 64);
            v = warp_sum(v);
            if (!lane) y[(col + c) * out + first + r] = v;
        }
    }
}

template<int Blocks>
void wave_tiles(const int2* w, const uint2* m, const WaveInput* x, float* y, int out, int cols, cudaStream_t s) {
    const int grid = (out + 7) / 8;
    const dim3 threads(64, 2);
    if (cols >= 4) {
        wave_q4_kernel<Blocks, 4><<<dim3(grid, cols / 4), threads, 0, s>>>(w, m, x, y, out);
        launch_check();
        const int done = cols / 4 * 4;
        x += done * Blocks * 16;
        y += size_t(done) * out;
    }
    if (cols % 4) {
        wave_q4_kernel<Blocks, 1><<<dim3(grid, cols % 4), threads, 0, s>>>(w, m, x, y, out);
        launch_check();
    }
}
} // namespace

void maca_q4_pack_weights(const void* src, void* codes, void* meta, int blocks, void* stream) {
    validate_stream(stream);
    if (!src || !codes || !meta || blocks < 1 || blocks > INT32_MAX / 16 ||
        (uintptr_t(src) % 4) || (uintptr_t(codes) % 8) || (uintptr_t(meta) % 8))
        throw std::invalid_argument("invalid Q4_K packing buffers");
    pack_q4_weights<<<(blocks + 15) / 16, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q4KBlock*>(src), static_cast<int2*>(codes), static_cast<uint2*>(meta), blocks);
    launch_check();
}

void maca_q4_pack_input(const void* q81, void* packed, int in, int cols, void* stream) {
    validate_quant_shape(in, cols, QK);
    validate_pointer(q81);
    validate_stream(stream);
    if (!packed || uintptr_t(packed) % 16 || in / 16 > (INT32_MAX - 255) / cols)
        throw std::invalid_argument("invalid Q4_K input buffer");
    const int count = in / 16 * cols;
    pack_q4_input<<<(count + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81Block*>(q81), static_cast<WaveInput*>(packed), count);
    launch_check();
}

void maca_q4_k_wave(const void* codes, const void* meta, const void* packed, float* y,
                    int in, int out, int cols, void* stream) {
    validate_quant_shape(in, cols, QK);
    validate_pointer(y);
    validate_stream(stream);
    if (!codes || !meta || !packed || uintptr_t(codes) % 8 || uintptr_t(meta) % 8 || uintptr_t(packed) % 16 ||
        out <= 0 || out % 4 || out > INT32_MAX / (in / 16) || out > INT32_MAX / cols)
        throw std::invalid_argument("invalid packed Q4_K matrix");
    const auto* w = static_cast<const int2*>(codes);
    const auto* m = static_cast<const uint2*>(meta);
    const auto* x = static_cast<const WaveInput*>(packed);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (in / QK) {
        case 16: return wave_tiles<16>(w, m, x, y, out, cols, s);
        case 26: return wave_tiles<26>(w, m, x, y, out, cols, s);
        case 78: return wave_tiles<78>(w, m, x, y, out, cols, s);
        default: throw std::invalid_argument("unsupported packed Q4_K width");
    }
}
} // namespace basalt::kernels
#endif
