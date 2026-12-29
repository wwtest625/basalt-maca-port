#pragma once

#ifdef USE_MACA
namespace basalt::kernels {
namespace {

struct alignas(16) WaveInput {
    int4 codes;
    float2 scale;
    float2 sums;
};
static_assert(sizeof(WaveInput) == 32);

__global__ void pack_q4_weights(const Q4KBlock* src, int2* codes, uint2* meta, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / stride, k = i % stride;
    const int base = row / 16 * stride;
    const auto r = Q4KTraits::load(src + i / 16, (i % 16) * 2);
    codes[(base + k) * 16 + row % 16] = make_int2(r.v[0], r.v[1]);
    if (i % 4 == 0) {
        const unsigned dm = __half_as_ushort(__low2half(r.dm)) | (unsigned(__half_as_ushort(__high2half(r.dm))) << 16);
        meta[(base + k) * 4 + row % 16] = make_uint2(dm, pack_scale_min(r.aux));
    }
}

__global__ void pack_q4_input(const Q81Block* x, WaveInput* dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto* pair = x + (i / 4) * 2;
    const auto* a = reinterpret_cast<const int*>(pair[0].qs) + i % 4;
    const auto* b = reinterpret_cast<const int*>(pair[1].qs) + i % 4;
    constexpr int ones = 0x01010101;
    const float2 scale = make_float2(__low2float(pair[0].ds), __low2float(pair[1].ds));
    // An eight-byte sum has at most 11 significant bits. Its product with a half is exact in float.
    dst[i] = {make_int4(a[0], a[4], b[0], b[4]), scale,
              make_float2(scale.x * DP4A(ones, a[4], DP4A(ones, a[0], 0)),
                          scale.y * DP4A(ones, b[4], DP4A(ones, b[0], 0)))};
}

__device__ __forceinline__ float wave_scale(int a, int b, uint2 m, const WaveInput& x) {
    // The six-bit multiplier times the integer dot is exact. Match the oracle's three FMAs,
    // rounding the min term before subtraction even when the compiler unrolls the K loop.
    const float d = __builtin_fmaf(x.scale.y, float(b) * packed_byte(m.y, 1),
                                  x.scale.x * (float(a) * packed_byte(m.y, 0)));
    const float t = __builtin_fmaf(x.sums.y, float(packed_byte(m.y, 3)), x.sums.x * packed_byte(m.y, 2));
    const float offset = __half2float(__ushort_as_half(m.x >> 16)) * t;
    return __builtin_fmaf(__half2float(__ushort_as_half(m.x & 0xffff)), d, -offset);
}

#include "native_mmvq_q4_gemm_maca.cuh"

template<int Blocks, int Tile = 16>
void wave_tiles(const int2* w, const uint2* m, const WaveInput* x, float* y, int out, int cols, cudaStream_t s) {
    if (cols >= Tile) {
        q4_gemm_kernel<Blocks, Tile><<<dim3(out / 16, cols / Tile), dim3(64, 8), 0, s>>>(w, m, x, y, out);
        launch_check();
        const int done = cols / Tile * Tile;
        x += done * Blocks * 16;
        y += size_t(done) * out;
        cols -= done;
    }
    if constexpr (Tile > 1)
        if (cols) wave_tiles<Blocks, Tile == 16 ? 4 : Tile / 2>(w, m, x, y, out, cols, s);
}
} // namespace

void maca_q4_pack_weights(const void* src, void* codes, void* meta, int in, int out, void* stream) {
    validate_stream(stream);
    if (!src || !codes || !meta || in <= 0 || in % QK || out <= 0 || out % 16 || out > INT32_MAX / (in / 16) ||
        (uintptr_t(src) % 4) || (uintptr_t(codes) % 8) || (uintptr_t(meta) % 8))
        throw std::invalid_argument("invalid Q4_K packing buffers");
    pack_q4_weights<<<(in / QK) * (out / 16), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q4KBlock*>(src), static_cast<int2*>(codes), static_cast<uint2*>(meta), in / 16);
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
        out <= 0 || out % 16 || out > INT32_MAX / (in / 16) || out > INT32_MAX / cols)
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
