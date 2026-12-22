#pragma once

#include <cstdint>

namespace basalt::models::muse_glimmer {

inline constexpr int D = 6656, F = 19968, V = 202048, L = 52, H = 128, Q = 4096, K = 256;
inline constexpr int Window = 2048, Context = 1048576;
inline constexpr int Batch = 64, Ring = Window + Batch - 1;
inline constexpr bool sliding(int layer) { return layer % 4 != 3; }

#ifdef USE_MACA
struct Matrix {
    void* codes = nullptr;
    const void* meta = nullptr;
    Matrix() = default;
    Matrix(void* ptr) : codes(ptr) {}
};
#else
using Matrix = const void*;
#endif

struct Layer {
    Matrix q, k, v, gate, o, ff_gate, up, down;
    const float *pre_attn, *post_attn, *pre_ff, *post_ff, *qn, *kn;
};

struct Weights {
    const uint8_t* embedding;
    Matrix head;
    const float* norm;
    Layer layers[L];
};

// Optional target features for a future block drafter. All buffers are device rows.
struct Features {
    float* raw_embedding;
    float* residuals[5]; // after 1, 13, 25, 37 and 49 completed layers
};

struct Scratch {
#ifdef USE_MACA
    // A bounded strip of split scores. Longer prefixes carry the online state to the next strip.
    static constexpr int Strip = 2048;
    float scores[Batch * (Q / H) * Strip];
    float state[Batch * (Q / H) * 2];
    alignas(16) uint8_t packed[Batch * F / 16 * 32];
#endif
    float x[Batch * D], norm[Batch * D], projected[Batch * D];
    float q[Batch * Q], k[Batch * K], v[Batch * K], gate[Batch * Q], attn[Batch * Q];
    float ff_gate[Batch * F], up[Batch * F];
    alignas(16) uint8_t quant[Batch * F / 32 * 36];
    int32_t ids[Batch];
    float logits[V];
};

void forward(const Weights& w, Scratch* buf, uint16_t* cache, int capacity, int pos, const int32_t* tokens, int rows,
             bool head, void* stream, const Features* features = nullptr);

} // namespace basalt::models::muse_glimmer
