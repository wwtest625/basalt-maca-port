#pragma once
#ifdef USE_MACA

// A wave pipelines eight keys through eight consecutive 16-channel stages. Each stage takes
// its predecessor's running dot, not an independently rounded partial sum. One group of
// eight lanes finishes a score per iteration after the pipeline fills.
__device__ __forceinline__ void score_tile(const half* kv, const float* q, float* scores,
                                          int cells, int begin, int count, int lane) {
    const int stage = lane & 7, group = lane >> 3;
    float query[16];
#pragma unroll
    for (int d = 0; d < 16; ++d) query[d] = q[stage * 16 + d];
    float dot = 0.f;
    const int rounds = (count + 7) / 8;
    for (int tick = 0; tick < rounds + 7; ++tick) {
        const int index = (tick - stage) * 8 + group;
        const bool valid = index >= 0 && index < count;
        const int cell = valid ? (begin + index) % cells : 0;
        const half* key = kv + cell * (2 * K) + stage * 16;
        const float previous = basalt_shfl_up(dot, 1, 64);
        dot = stage ? previous : 0.f;
        if (valid) {
#pragma unroll
            for (int d = 0; d < 16; ++d) dot += query[d] * __half2float(key[d]);
            if (stage == 7) scores[index] = dot * rsqrtf(float(H));
        }
    }
}

__global__ void split_keys(const half* kv, const float* q, float* scores, int cells, bool local, int start, int strip) {
    const int pos = start + blockIdx.z;
    const int first = local && pos >= Window ? pos + 1 - Window : 0;
    const int offset = blockIdx.x * H;
    const int base = first + strip + offset;
    if (base > pos) return;
    const int head = blockIdx.z * (Q / H) + blockIdx.y;
    score_tile(kv + blockIdx.y / 16 * H, q + head * H, scores + head * Scratch::Strip + offset,
               cells, base, min(H, pos + 1 - base), threadIdx.x);
}

// Preserve the reference 128-key online softmax: the first tree level pairs lanes i and i+64.
// V is streamed in token order; only the two channels per lane are independent.
__device__ __forceinline__ void merge_values(const half* kv, const float* scores, float* state,
                                            const float* gate, float* out, float* tile, int cells,
                                            int first, int pos, int strip, int lane) {
    const int begin = first + strip;
    if (begin > pos) return;
    float mx = strip ? state[0] : -INFINITY, denom = strip ? state[1] : 0.f;
    float lo = strip ? out[lane] : 0.f, hi = strip ? out[lane + 64] : 0.f;
    const int count = min(Scratch::Strip, pos + 1 - begin);
    for (int offset = 0; offset < count; offset += H) {
        const int n = min(H, count - offset);
        float a = lane < n ? scores[offset + lane] : -INFINITY;
        float b = lane + 64 < n ? scores[offset + lane + 64] : -INFINITY;
        float high = fmaxf(a, b);
#pragma unroll
        for (int s = 32; s; s /= 2) high = fmaxf(high, basalt_shfl_xor(high, s, 64));
        const float next = fmaxf(mx, high);
        const float scale = expf(mx - next);
        mx = next;
        a = expf(a - mx);
        b = expf(b - mx);
        float total = a + b;
#pragma unroll
        for (int s = 32; s; s /= 2) total += basalt_shfl_xor(total, s, 64);
        // The reference rounds the rescaled denominator before adding the next tile.
        denom = __fmul_rn(denom, scale) + total;
        __syncthreads();
        tile[lane] = a;
        tile[lane + 64] = b;
        __syncthreads();
        lo *= scale;
        hi *= scale;
        int cell = (begin + offset) % cells;
#pragma unroll 8
        for (int i = 0; i < n; ++i) {
            const half* v = kv + cell * (2 * K) + K + lane;
            lo += tile[i] * __half2float(v[0]);
            hi += tile[i] * __half2float(v[64]);
            if (++cell == cells) cell = 0;
        }
    }
    if (begin + count <= pos) {
        if (!lane) {
            state[0] = mx;
            state[1] = denom;
        }
        out[lane] = lo;
        out[lane + 64] = hi;
    } else {
        out[lane] = (lo / denom) / (1.f + expf(-gate[lane]));
        out[lane + 64] = (hi / denom) / (1.f + expf(-gate[lane + 64]));
    }
}

__global__ void merge_keys(const half* kv, Scratch* b, int cells, bool local, int start, int strip) {
    __shared__ float tile[H];
    const int head = blockIdx.y * (Q / H) + blockIdx.x;
    const int pos = start + blockIdx.y;
    const int first = local && pos >= Window ? pos + 1 - Window : 0;
    merge_values(kv + blockIdx.x / 16 * H, b->scores + head * Scratch::Strip, b->state + head * 2,
                 b->gate + head * H, b->attn + head * H, tile, cells, first, pos, strip, threadIdx.x);
}

void split_attention(const half* kv, Scratch* b, int cells, bool local, int pos, int rows, cudaStream_t s) {
    static_assert(Scratch::Strip % H == 0 && H == 128);
    const int length = local && pos + rows > Window ? Window : pos + rows;
    for (int strip = 0; strip < length; strip += Scratch::Strip) {
        const int count = std::min(Scratch::Strip, length - strip);
        split_keys<<<dim3((count + H - 1) / H, Q / H, rows), 64, 0, s>>>(kv, b->q, b->scores, cells, local, pos, strip);
        merge_keys<<<dim3(Q / H, rows), 64, 0, s>>>(kv, b, cells, local, pos, strip);
    }
}
#endif
