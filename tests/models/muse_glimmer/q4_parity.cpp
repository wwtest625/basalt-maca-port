#ifdef USE_MACA
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffers {
    std::vector<void*> owned;
    template<class T> T* take(size_t count) {
        void* p = nullptr;
        check(cudaMalloc(&p, count * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    ~Buffers() { for (auto p : owned) cudaFree(p); }
};

// Independent scalar GGML dequantization for a sample of rows on the first column.
void check_cpu(const unsigned char* w, const signed char* q, const float* ref, int in, int out) {
    auto fp16 = [](const void* ptr) {
        half h;
        std::memcpy(&h, ptr, 2);
        return double(__half2float(h));
    };
    double abs_max = 0, rel_max = 0;
    for (int row = 0; row < out; row += std::max(1, out / 64)) {
        double sum = 0, magnitude = 0;
        for (int j = 0; j < in; ++j) {
            auto b = w + (size_t(row) * in + j) / 256 * 144;
            auto a = q + j / 32 * 36;
            const int g = j / 32 % 8;
            const auto* s = b + 4;
            const int d = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            const int m = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            const int code = (b[16 + g / 2 * 32 + j % 32] >> (g % 2 * 4)) & 15;
            const double value = (fp16(b) * d * code - fp16(b + 2) * m) * fp16(a) * a[4 + j % 32];
            sum += value;
            magnitude += std::abs(value);
        }
        const double err = std::abs(ref[row] - sum);
        if (err > 1e-5 * std::max(1., magnitude)) throw std::runtime_error("scalar Q4_K reference failed");
        abs_max = std::max(abs_max, err);
        rel_max = std::max(rel_max, err / std::max(1e-12, std::abs(sum)));
    }
    std::printf("K=%d M=%d CPU sampled max_abs=%g max_rel=%g\n", in, out, abs_max, rel_max);
}

void test(int in, int out, cudaStream_t stream, int rows = 64) {
    using namespace basalt::kernels;
    const size_t bytes = size_t(in / 256) * 144 * out;
    std::mt19937 rng(4321);
    std::vector<unsigned char> w(bytes);
    for (size_t i = 0; i < bytes; i += 144) {
        for (int j = 0; j < 144; ++j) w[i + j] = static_cast<unsigned char>(rng());
        // Finite binary16 scales, random mantissas and packed high bits of all eight subblocks.
        w[i + 1] = 0x10 + rng() % 20;
        w[i + 3] = 0x18 + rng() % 20;
    }
    std::vector<float> x(rows * in), ref(rows * out), got(rows * out);
    for (auto& value : x) value = (int(rng() % 2049) - 1024) / 128.f;
    Buffers buf;
    auto dw = buf.take<unsigned char>(bytes);
    auto dx = buf.take<float>(x.size());
    auto q = buf.take<unsigned char>(rows * (in / 32) * 36);
    auto y = buf.take<float>(got.size());
    const int blocks = in / 256 * out;
    auto codes = buf.take<unsigned char>(blocks * 128);
    auto meta = buf.take<unsigned char>(blocks * 32);
    auto packed = buf.take<unsigned char>(rows * in * 2);
    check(cudaMemcpyAsync(dw, w.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    native_quantize_q8_1(dx, q, in, rows, stream);
    maca_q4_pack_weights(dw, codes, meta, in, out, stream);
    auto project = [&](int n) {
        maca_q4_pack_input(q, packed, in, n, stream);
        maca_q4_k_wave(codes, meta, packed, y, in, out, n, stream);
    };
    for (int c = 0; c < rows; ++c)
        native_q4_k_mmvq(dw, q + c * (in / 32) * 36, y + c * out, in, out, 1, stream);
    check(cudaMemcpyAsync(ref.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("invalid oracle");
    std::vector<signed char> qhost(in / 32 * 36);
    check(cudaMemcpy(qhost.data(), q, qhost.size(), cudaMemcpyDeviceToHost));
    check_cpu(w.data(), qhost.data(), ref.data(), in, out);
    for (int n : {1, 2, 3, 4, 7, 8, 9, 11, 12, 15, 16, 17, 31, 32, 33, 53, 63, 64}) {
        if (n > rows) break;
        check(cudaMemsetAsync(y, 0xff, got.size() * sizeof(float), stream));
        project(n);
        check(cudaMemcpyAsync(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < rows * out; ++i) {
            if (i < n * out ? std::memcmp(&ref[i], &got[i], sizeof(float)) != 0 : !std::isnan(got[i])) {
                std::printf("mismatch K=%d M=%d T=%d index=%d ref=%a got=%a\n", in, out, n, i, ref[i], got[i]);
                throw std::runtime_error("Q4_K parity failed");
            }
        }
    }
    using Clock = std::chrono::steady_clock;
    auto warm = Clock::now();
    do {
        project(1);
        check(cudaStreamSynchronize(stream));
    } while (Clock::now() - warm < std::chrono::milliseconds(500));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int n : {1, 3, 4, 8, 16, 64}) {
        if (n > rows) break;
        for (bool candidate : {false, true}) {
            constexpr int reps = 30;
            check(cudaEventRecord(begin, stream));
            for (int i = 0; i < reps; ++i) {
                if (candidate) project(n);
                else native_mmvq(12, dw, q, y, in, out, n, stream);
            }
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, begin, end));
            std::printf("K=%d M=%d T=%d %s %.2f us unique weights %.2f GB/s\n", in, out, n,
                        candidate ? "wave" : "native", 1000.0 * ms / reps, double(bytes) * reps / (ms * 1e6));
        }
    }
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(begin));
}
} // namespace

int main() {
    try {
        cudaStream_t s;
        check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        test(4096, 6656, s);
        test(6656, 4096, s);
        test(6656, 256, s);
        test(6656, 19968, s);
        test(19968, 6656, s);
        test(6656, 202048, s, 1);
        check(cudaStreamDestroy(s));
        std::puts("Q4_K BITWISE_PASS");
        return 0;
    } catch (const std::exception& e) {
        std::puts(e.what());
        return 1;
    }
}
#endif
