// --exp maca_gr: bit 0 pairs the residual write with the cached-xn up, bit 1 specializes down.
constexpr bool kShortGr = N == 2048 && LR == 256;
int maca_gr_mode() {
    if constexpr (!kShortGr) return 0;
    static const double mode = basalt::core::exp_flag("maca_gr");
    return mode == 1 || mode == 2 || mode == 3 ? (int) mode : 0;
}

// Each stream starts on a thread-stride boundary. Keep both float4s across the
// reduction so an in-place residual update never needs to reread its input.
template <int Width>
__global__ void __launch_bounds__(THREADS) gr_norm_cached_kernel(GrMulti m) {
    static_assert(Width == 2 * THREADS * 4);
    pdl_wait();
    __shared__ float part[WARPS];
    __shared__ float scale;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y, t = threadIdx.x;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[2];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int d = (t + q * THREADS) * 4;
        float4 v = *reinterpret_cast<const float4*>(a.R + c * Width + d);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            v.x = fmaf(b.x, gw, v.x); v.y = fmaf(b.y, gw, v.y);
            v.z = fmaf(b.z, gw, v.z); v.w = fmaf(b.w, gw, v.w);
        }
        r[q] = v;
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        ss += sq;
    }
    const float sum = warp_sum(ss);
    if ((t & 31) == 0) part[t >> 5] = sum;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        scale = rsqrtf(s / (float) Width + a.eps);
        a.rs[c] = scale;
    }
    __syncthreads();
    float* xn = m.xn + (size_t) blockIdx.x * D;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int i = c * Width + (t + q * THREADS) * 4;
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        const float4 v = r[q];
        if (a.apply) {
            a.R_out[i] = v.x; a.R_out[i + 1] = v.y;
            a.R_out[i + 2] = v.z; a.R_out[i + 3] = v.w;
        }
        *reinterpret_cast<float4*>(xn + i) = make_float4(v.x * g.x * scale, v.y * g.y * scale,
                                                        v.z * g.z * scale, v.w * g.w * scale);
    }
}

// Rank 256: a lane reuses the same eight activations for every row it owns.
// Publish the dot products, then process adjacent output columns together.
template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_cached_kernel(GrMulti m) {
    pdl_wait();
    __shared__ float dots[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    float lo[T][8];
#pragma unroll
    for (int k = 0; k < T; ++k) {
#pragma unroll
        for (int j = 0; j < 8; ++j) lo[k][j] = m.a[k].lo[lane * 8 + j];
    }
#pragma unroll 2
    for (int j = 0; j < HC * UPM_COLS / WARPS; ++j) {
        const int r = warp + j * WARPS;
        const int c = r / UPM_COLS, col = r % UPM_COLS;
        const uint4* w = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) (c * N + d0 + col) * LR);
        const uint4 weight = __ldg(w + lane);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(dot8(weight, lo[k]));
            if (lane == k) dots[k][c][col] = v;
        }
    }
    __syncthreads();
    if (t < T * UPM_COLS) {
        const int k = t / UPM_COLS, col = t % UPM_COLS;
        const float* xn = m.xn + (size_t) k * D + d0 + col;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            // The original shared-memory store rounded this product before the sum.
            s += __fmul_rn(xn[c * N], sigmoidf_(dots[k][c][col]));
        }
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Single-buffered low-register gr_down for MACA: drops the software cp.async ring (saving 48+ regs/thread)
// and uses fewer warps per block (2 or 4) to expand the grid from 33 blocks to 65..130 blocks on C600-A.
// Each lane's dot8v and warp_sum reduction order is bitwise identical to gr_down_staged_kernel.
template <int MAX_T, int BLOCK_WARPS, int TILE = H_TILE>
__global__ void __launch_bounds__(BLOCK_WARPS * 32) gr_down_maca_kernel(GrMulti m) {
    constexpr int BTHREADS = BLOCK_WARPS * 32;
    constexpr int DBLOCKS = LR / BLOCK_WARPS;
    static_assert(D % TILE == 0 && TILE % 256 == 0);
    constexpr int rounds = TILE / 256;
    extern __shared__ __align__(16) float4 hbuf[];      // 1 buffer: [T][2][TILE/8] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = MAX_T == kFusedGrMaxT ? m.T : MAX_T;
    const bool inject_block = int(blockIdx.x) >= DBLOCKS;
    const int row = inject_block ? ((int(blockIdx.x) - DBLOCKS) * BLOCK_WARPS + warp)
                                 : (int(blockIdx.x) * BLOCK_WARPS + warp);
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || row >= HC));
    const uint16_t* weights = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const uint4* w4 = active ? reinterpret_cast<const uint4*>(weights + (size_t) row * D) : nullptr;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    pdl_wait();
#pragma unroll 1
    for (int h = 0; h < D / TILE; ++h) {
        for (int i = t; i < T * (TILE / 4); i += BTHREADS) {
            const int k = i / (TILE / 4), s4 = i - k * (TILE / 4);
            const float* src = m.xn + (size_t) k * D + (size_t) h * TILE + (size_t) s4 * 4;
            hbuf[(size_t) k * (TILE / 4) + (s4 & 1) * (TILE / 8) + (s4 >> 1)] =
                *reinterpret_cast<const float4*>(src);
        }
        __syncthreads();
        if (active) {
            uint4 wv[rounds];
#pragma unroll
            for (int q = 0; q < rounds; ++q) wv[q] = __ldg(w4 + h * (TILE / 8) + lane + 32 * q);
#pragma unroll
            for (int q = 0; q < rounds; ++q) {
                const int j = lane + 32 * q;
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (k < T) {
                        const float4* pk = hbuf + (size_t) k * (TILE / 4);
                        acc[k] += dot8v(wv[q], pk[j], pk[TILE / 8 + j]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// 0-smem, 0-sync, 65-block (4 warps/block) bit-exact gr_down for MACA (C600-A):
// xn (32 KB/tok) stays hot in L1/L2, eliminating shared-memory staging and barriers while
// preserving the exact 32-lane dot8v and warp_sum accumulation order of gr_down_multi_kernel.
template <int T>
__global__ void __launch_bounds__(128) gr_down_maca_nosmem_kernel(GrMulti m) {
    constexpr int BWARPS = 4;
    constexpr int DBLOCKS = LR / BWARPS;
    static_assert(LR % BWARPS == 0 && HC == BWARPS);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const bool inject_block = int(blockIdx.x) == DBLOCKS;
    if (inject_block && m.a[0].w_inject == nullptr) return;
    const int row = inject_block ? warp : (int(blockIdx.x) * BWARPS + warp);
    const uint16_t* weights = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const uint4* w4 = reinterpret_cast<const uint4*>(weights + (size_t) row * D);
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
    pdl_wait();
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4* x4 = reinterpret_cast<const float4*>(m.xn + (size_t) k * D);
            const float4 x0 = __ldg(x4 + j * 2);
            const float4 x1 = __ldg(x4 + j * 2 + 1);
            acc[k] += dot8v(wv, x0, x1);
        }
    }
    float s[T];
#pragma unroll
    for (int k = 0; k < T; ++k) s[k] = warp_sum(acc[k]);
#pragma unroll
    for (int k = 0; k < T; ++k) {
        if (lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

template <int T>
void launch_maca_short_down(const GrMulti& m, cudaStream_t st) {
    launch_pdl(gr_down_maca_nosmem_kernel<T>, dim3(LR / 4 + 1), dim3(128), 0, st, m);
}

template <int MT>
void launch_maca_down(int block_warps, const GrMulti& c, int ct, cudaStream_t st) {
    const size_t smem = (size_t) ct * H_TILE * sizeof(float);
    if (block_warps == 4) {
        const unsigned blocks = unsigned(LR / 4 + (HC + 3) / 4);
        launch_pdl(gr_down_maca_kernel<MT, 4>, dim3(blocks), dim3(128), smem, st, c);
    } else if (block_warps == 8) {
        const unsigned blocks = unsigned(LR / 8 + (HC + 7) / 8);
        launch_pdl(gr_down_maca_kernel<MT, 8>, dim3(blocks), dim3(256), smem, st, c);
    } else {
        const unsigned blocks = unsigned(LR / 2 + (HC + 1) / 2);
        launch_pdl(gr_down_maca_kernel<MT, 2>, dim3(blocks), dim3(64), smem, st, c);
    }
}
