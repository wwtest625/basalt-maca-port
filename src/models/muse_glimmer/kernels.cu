#include "basalt/models/muse_glimmer/kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#ifdef USE_MACA
#include "basalt/maca/maca_compat.cuh"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace basalt::models::muse_glimmer {
namespace {

template<int N>
__device__ float sum(float v, float* tmp) {
    int i = threadIdx.x;
    tmp[i] = v;
    __syncthreads();
    for (int s = N / 2; s; s /= 2) {
        if (i < s) tmp[i] += tmp[i + s];
        __syncthreads();
    }
    return tmp[0];
}

// GGUF already stores (1 + centered weight). Post-norm precedes residual addition.
__global__ void rms(const float* x, const float* w, float* y, bool residual) {
    x += blockIdx.x * D;
    y += blockIdx.x * D;
    __shared__ float tmp[256];
    float ss = 0;
    for (int i = threadIdx.x; i < D; i += 256) ss += x[i] * x[i];
    float inv = rsqrtf(sum<256>(ss, tmp) / D + (residual ? 1e-8f : 1e-5f));
    for (int i = threadIdx.x; i < D; i += 256) {
        float z = x[i] * inv * (w ? w[i] : 1.f);
        y[i] = residual ? y[i] + z : z;
    }
}

// The release uses adjacent RoPE pairs and encodes the Q multiplier in qn, not in SDPA.
__global__ void prepare(float* q, const float* k, const float* v, const float* qn, const float* kn,
                        half* kv, int cells, int pos, bool rope) {
    pos += blockIdx.y;
    q += blockIdx.y * Q;
    k += blockIdx.y * K;
    v += blockIdx.y * K;
    half* cell = kv + (pos % cells) * (2 * K);
    __shared__ float tmp[H], a[H];
    int i = threadIdx.x, h = blockIdx.x;
    bool key = h >= Q / H;
    int j = (key ? h - Q / H : h) * H + i;
    float x = key ? k[j] : q[j];
    a[i] = x * rsqrtf(sum<H>(x * x, tmp) / H + 1e-5f) * (key ? kn[i] : qn[i]);
    __syncthreads();
    float y = a[i];
    if (rope) {
        float angle = pos * powf(500000.f, -float(i & ~1) / H);
        y = a[i] * cosf(angle) + ((i & 1) ? a[i - 1] : -a[i + 1]) * sinf(angle);
    }
    if (key) {
        cell[j] = __float2half(y);
        cell[K + j] = __float2half(v[j]);
    } else q[j] = y;
}

#ifdef USE_MACA
#include "attention_maca.cuh"
#else
// One block per query head. Online softmax over tiles of 128 causal positions; no context-sized scratch.
__global__ void attend(const half* kv, int cells, bool rope, int pos, const float* q, const float* gate, float* out) {
    pos += blockIdx.y;
    int begin = rope && pos >= Window ? pos + 1 - Window : 0;
    __shared__ float query[H], scores[H], tmp[H];
    int i = threadIdx.x, j = blockIdx.y * Q + blockIdx.x * H + i;
    kv += (blockIdx.x / 16) * H;
    query[i] = q[j];
    float acc = 0, denom = 0, mx = -INFINITY;
    for (int base = begin; base <= pos; base += H) {
        __syncthreads();
        int n = min(H, pos + 1 - base);
        float score = -INFINITY;
        if (i < n) {
            const half* key = kv + ((base + i) % cells) * (2 * K);
            float dot = 0;
            for (int d = 0; d < H; ++d) dot += query[d] * __half2float(key[d]);
            score = dot * rsqrtf(float(H));
        }
        tmp[i] = score;
        __syncthreads();
        for (int s = H / 2; s; s /= 2) {
            if (i < s) tmp[i] = fmaxf(tmp[i], tmp[i + s]);
            __syncthreads();
        }
        float next = fmaxf(mx, tmp[0]);
        float scale = expf(mx - next);
        mx = next;
        scores[i] = expf(score - mx);
        __syncthreads();
        denom = denom * scale + sum<H>(scores[i], tmp);
        acc *= scale;
        for (int t = 0; t < n; ++t)
            acc += scores[t] * __half2float(kv[((base + t) % cells) * (2 * K) + K + i]);
    }
    out[j] = (acc / denom) / (1.f + expf(-gate[j]));
}
#endif

__global__ void softcap(float* logits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) logits[i] = 20.f * tanhf(logits[i] * 0.19611613513818404f / 20.f);
}

} // namespace

void forward(const Weights& w, Scratch* b, uint16_t* cache, int capacity, int pos, const int32_t* tokens, int rows,
             bool head, void* stream, const Features* features) {
    auto s = static_cast<cudaStream_t>(stream);
    if (rows < 1 || rows > Batch || (rows != 1 && (head || features))) throw std::invalid_argument("invalid forward rows");
    auto quant = [&](const float* x, int n) {
        kernels::native_quantize_q8_1(x, b->quant, n, rows, s);
#ifdef USE_MACA
        kernels::maca_q4_pack_input(b->quant, b->packed, n, rows, s);
#endif
    };
    auto project = [&](const Matrix& mat, float* y, int in, int out) {
#ifdef USE_MACA
        if (mat.meta) kernels::maca_q4_k_wave(mat.codes, mat.meta, b->packed, y, in, out, rows, s);
        else kernels::native_mmvq(12, mat.codes, b->quant, y, in, out, rows, s);
#else
        kernels::native_mmvq(12, mat, b->quant, y, in, out, rows, s);
#endif
    };
    auto capture = [&](float* dst) {
        if (dst) cudaMemcpyAsync(dst, b->x, D * sizeof(float), cudaMemcpyDeviceToDevice, s);
    };
    constexpr int stride = D / 256 * 144;
    if (rows == 1) {
        kernels::iq_dequant_f32(12, w.embedding + size_t(*tokens) * stride, D, b->x, s);
    } else {
        if (cudaMemcpyAsync(b->ids, tokens, rows * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
            throw std::runtime_error("prompt token upload failed");
        kernels::iq_embed_rows(12, w.embedding, stride, b->ids, rows, D, b->x, s);
    }
    if (features) capture(features->raw_embedding);
    rms<<<rows, 256, 0, s>>>(b->x, nullptr, b->x, false);
    auto kv = reinterpret_cast<half*>(cache);
    for (int l = 0; l < L; ++l) {
        const Layer& a = w.layers[l];
        rms<<<rows, 256, 0, s>>>(b->x, a.pre_attn, b->norm, false);
        quant(b->norm, D);
        project(a.q, b->q, D, Q);
        project(a.k, b->k, D, K);
        project(a.v, b->v, D, K);
        project(a.gate, b->gate, D, Q);
        // A batch writes all keys first. Its last write must not evict the first query's oldest key.
        int cells = sliding(l) ? Ring : capacity;
        prepare<<<dim3((Q + K) / H, rows), H, 0, s>>>(b->q, b->k, b->v, a.qn, a.kn, kv, cells, pos, sliding(l));
#ifdef USE_MACA
        split_attention(kv, b, cells, sliding(l), pos, rows, s);
#else
        attend<<<dim3(Q / H, rows), H, 0, s>>>(kv, cells, sliding(l), pos, b->q, b->gate, b->attn);
#endif
        kv += cells * (2 * K);
        quant(b->attn, Q);
        project(a.o, b->projected, Q, D);
        rms<<<rows, 256, 0, s>>>(b->projected, a.post_attn, b->x, true);
        rms<<<rows, 256, 0, s>>>(b->x, a.pre_ff, b->norm, false);
        quant(b->norm, D);
        project(a.ff_gate, b->ff_gate, D, F);
        project(a.up, b->up, D, F);
        kernels::native_swiglu_quantize_q8_1(b->ff_gate, b->up, b->quant, F, rows, s);
#ifdef USE_MACA
        kernels::maca_q4_pack_input(b->quant, b->packed, F, rows, s);
#endif
        project(a.down, b->projected, F, D);
        rms<<<rows, 256, 0, s>>>(b->projected, a.post_ff, b->x, true);
        if (features && l % 12 == 0) capture(features->residuals[l / 12]);
    }
    if (head) {
        rms<<<1, 256, 0, s>>>(b->x, w.norm, b->norm, false);
        quant(b->norm, D);
        project(w.head, b->logits, D, V);
        softcap<<<(V + 255) / 256, 256, 0, s>>>(b->logits);
    }
}

} // namespace basalt::models::muse_glimmer
