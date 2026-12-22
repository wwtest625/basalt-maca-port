#ifdef USE_MACA
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>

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

void test(int in, int out, cudaStream_t stream) {
    using namespace basalt::kernels;
    constexpr int rows = 64;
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
    check(cudaMemcpyAsync(dw, w.data(), bytes, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    native_quantize_q8_1(dx, q, in, rows, stream);
    for (int c = 0; c < rows; ++c)
        native_q4_k_mmvq(dw, q + c * (in / 32) * 36, y + c * out, in, out, 1, stream);
    check(cudaMemcpyAsync(ref.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (float v : ref) if (!std::isfinite(v)) throw std::runtime_error("invalid oracle");
    for (int n : {1, 2, 3, 4, 7, 8, 9, 11, 12, 33, 53, 64}) {
        check(cudaMemsetAsync(y, 0xff, got.size() * sizeof(float), stream));
        maca_q4_k_wave(dw, q, y, in, out, n, stream);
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
        maca_q4_k_wave(dw, q, y, in, out, 1, stream);
        check(cudaStreamSynchronize(stream));
    } while (Clock::now() - warm < std::chrono::milliseconds(500));
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int n : {1, 3, 4, 8, 64}) {
        for (bool candidate : {false, true}) {
            constexpr int reps = 30;
            check(cudaEventRecord(begin, stream));
            for (int i = 0; i < reps; ++i) {
                if (candidate) maca_q4_k_wave(dw, q, y, in, out, n, stream);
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
        test(6656, 256, s);
        test(6656, 19968, s);
        test(19968, 6656, s);
        check(cudaStreamDestroy(s));
        std::puts("Q4_K BITWISE_PASS");
        return 0;
    } catch (const std::exception& e) {
        std::puts(e.what());
        return 1;
    }
}
#endif
