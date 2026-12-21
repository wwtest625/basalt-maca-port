namespace {
// Single-block (512-thread) fused GDN recurrence + gated RMS norm + Q8_1 quantization for MACA:
// Placed under #ifndef FZ_DEV_ONLY so dec_moe.cu / mid_chain.cu do not recompile it.
template<int T>
struct MacaFusedRecSmem {
    float qn[T][S], kn[T][S];
    float v[T][S];
    float oc[T][S];
    float red_kv[4][RG][32], red_o[4][RG][32];
    float part[2][T][RG];
    float g[T], b[T];
    float wsum[T][4][32];
    uint4 wab[2][256];
};

template<int T>
__global__ void __launch_bounds__(512) maca_rec_fused_short(DecRecArgs a) {
    __shared__ MacaFusedRecSmem<T> sm;
    constexpr int N_EMBD = 2048, HK = 16, HV = 32, C = 8192, VDIM = S * HV;
    const int tid = threadIdx.x;
    const int rank = tid >> 7;        // 0..3 (column group)
    const int ltid = tid & 127;       // 0..127 (within column group)
    const int rg = ltid >> 5;         // 0..3 (row group)
    const int lane = ltid & 31;       // 0..31
    const int col = rank * 32 + lane; // 0..127
    const int head = blockIdx.x;      // 0..31
    const int qh = head & (HK - 1);
    const int qk = S * HK;
    a.n_embd = N_EMBD; a.h_k = HK; a.h_v = HV; a.C = C;
    a.nk = 0; a.tree_parent = nullptr; a.qkv_out = nullptr; a.single_in_place = false;

    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t row_stride = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    const int wr = tid >> 8, wk = tid & 255;
    sm.wab[wr][wk] = reinterpret_cast<const uint4*>((wr ? a.w_beta : a.w_alpha) + (size_t) head * N_EMBD)[wk];

    const float* hist = a.state + (size_t) S * HV * S;
    const int cq = qh * S + ltid, ck = qk + qh * S + ltid, cv = 2 * qk + head * S + col;
    float wq[4], wk_c[4], wv[4], hq[3], hk_c[3], hv[3];
    if (rank == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk_c[j] = a.conv_w[ck * 4 + j]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk_c[j] = hist[ck * 3 + j]; }
    }
    if (rg == 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
    }
    const float gam = rg == 0 ? a.gamma[col] : 0.0f;
    const float dt = a.dt[head], sa = a.ssm_a[head];
    if (a.early_trigger) pdl_launch_dependents();
    __syncthreads();

    const int warp_id = tid >> 5;
    if (warp_id < T) {
        float al, be;
        ab_pair<8>(a, sm.wab, warp_id, lane, dt, sa, al, be);
        if (lane == 0) { sm.g[warp_id] = al; sm.b[warp_id] = be; }
    }
    pdl_wait();

    float xq[T], xk[T], xv[T], zz[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        xq[t] = rank == 0 ? a.qkv[(size_t) t * C + cq] : 0.0f;
        xk[t] = rank == 0 ? a.qkv[(size_t) t * C + ck] : 0.0f;
        xv[t] = rg == 1 ? a.qkv[(size_t) t * C + cv] : 0.0f;
        zz[t] = rg == 0 ? a.z[(size_t) t * VDIM + head * S + col] : 0.0f;
    }

    float yq[T], yk[T];
    if (rank == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            yq[t] = conv_silu<T>(hq, wq, xq, t);
            yk[t] = conv_silu<T>(hk_c, wk_c, xk, t);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) {
                sq += basalt_shfl_xor(sq, o, 32);
                sk += basalt_shfl_xor(sk, o, 32);
            }
            if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        }
    }
    if (rg == 1) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float yv = conv_silu<T>(hv, wv, xv, t);
            sm.v[t][col] = yv;
            a.h[(size_t) t * C + cv] = yv;
        }
    }
    __syncthreads();

    if (rank == 0) {
        const bool write_qk = head < HK;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            yq[t] *= rsqrtf(ssq + a.eps);
            yk[t] *= rsqrtf(ssk + a.eps);
            sm.qn[t][ltid] = yq[t];
            sm.kn[t][ltid] = yk[t];
            if (write_qk) {
                a.h[(size_t) t * C + cq] = yq[t];
                a.h[(size_t) t * C + ck] = yk[t];
            }
        }
    }
    if (tid < T) {
        a.gate[(size_t) tid * HV + head] = sm.g[tid];
        a.beta[(size_t) tid * HV + head] = sm.b[tid];
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[rank][rg][lane] = kv;
        __syncthreads();
        const float kv_col = sm.red_kv[rank][0][lane] + sm.red_kv[rank][1][lane] +
                             sm.red_kv[rank][2][lane] + sm.red_kv[rank][3][lane];
        const float delta = (sm.v[t][col] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[rank][rg][lane] = o;
        __syncthreads();
        if (rg == 0) {
            const float oc = __fmul_rn(sm.red_o[rank][0][lane] + sm.red_o[rank][1][lane] +
                                       sm.red_o[rank][2][lane] + sm.red_o[rank][3][lane],
                                       rsqrtf((float) S));
            sm.oc[t][col] = oc;
            sm.wsum[t][rank][lane] = sq32(oc);
        }
    }
    __syncthreads();

    if (rg == 0) {
        for (int t = 0; t < T; ++t) {
            const float ss = sm.wsum[t][0][lane] + sm.wsum[t][1][lane] + sm.wsum[t][2][lane] + sm.wsum[t][3][lane];
            norm_q8(a, t, head, HV, rank, lane, sm.oc[t][col], ss, gam, zz[t]);
        }
    }
}

// Cached device scratch for the exact split+norm path (the split kernel writes the raw output to a.o).
std::mutex g_gdn_scratch_mu;
float* g_gdn_scratch = nullptr;
size_t g_gdn_scratch_floats = 0;
float* gdn_split_scratch(size_t need) {
    std::lock_guard<std::mutex> lock(g_gdn_scratch_mu);
    if (g_gdn_scratch == nullptr || g_gdn_scratch_floats < need) {
        const size_t alloc = std::max<size_t>(need, (size_t) 32 * 64 * S);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        if (g_gdn_scratch) cudaFree(g_gdn_scratch);
        const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&g_gdn_scratch), alloc * sizeof(float));
        if (swapped) cudaThreadExchangeStreamCaptureMode(&mode);
        if (err != cudaSuccess) {
            basalt::log::error("basalt", "dec_gdn_rec: split scratch allocation failed (%s)", cudaGetErrorString(err));
            std::exit(1);
        }
        g_gdn_scratch_floats = alloc;
    }
    return g_gdn_scratch;
}
}  // namespace
