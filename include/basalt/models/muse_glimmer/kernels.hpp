#pragma once

#include <cstdint>

namespace basalt::models::muse_glimmer {

inline constexpr int D = 6656, F = 19968, V = 202048, L = 52, H = 128, Q = 4096, K = 256;
inline constexpr int Window = 2048, Context = 1048576;
inline constexpr bool sliding(int layer) { return layer % 4 != 3; }

struct Layer {
    const void *q, *k, *v, *gate, *o, *ff_gate, *up, *down;
    const float *pre_attn, *post_attn, *pre_ff, *post_ff, *qn, *kn;
};

struct Weights {
    const uint8_t* embedding;
    const void* head;
    const float* norm;
    Layer layers[L];
};

// Optional target features for a future block drafter. All buffers are device rows.
struct Features {
    float* raw_embedding;
    float* residuals[5]; // after 1, 13, 25, 37 and 49 completed layers
};

struct Scratch {
    float x[D], norm[D], projected[D], q[Q], k[K], v[K], gate[Q], attn[Q], ff_gate[F], up[F];
    alignas(16) uint8_t quant[F / 32 * 36];
    float logits[V];
};

void forward(const Weights& w, Scratch* buf, uint16_t* cache, int capacity, int pos, int token,
             bool head, void* stream, const Features* features = nullptr);

} // namespace basalt::models::muse_glimmer
