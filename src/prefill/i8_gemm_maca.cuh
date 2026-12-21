namespace {
constexpr int kMaxDev = 16;
constexpr int kMaxStreams = 64;
struct I8StreamCtx {
    uintptr_t stream_key = 0;
    bool used = false;
    cublasHandle_t handle = nullptr;
    int8_t* scratch = nullptr;
    size_t scratch_bytes = 0;
};
std::mutex g_i8_mu[kMaxDev];
I8StreamCtx g_i8_ctx[kMaxDev][kMaxStreams] = {};

I8StreamCtx& i8_ctx_for(int dev, cudaStream_t st, size_t need_i32) {
    std::lock_guard<std::mutex> lock(g_i8_mu[dev]);
    const uintptr_t key = reinterpret_cast<uintptr_t>(st);
    I8StreamCtx* found = nullptr;
    for (int i = 0; i < kMaxStreams; ++i) {
        if (g_i8_ctx[dev][i].used && g_i8_ctx[dev][i].stream_key == key) {
            found = &g_i8_ctx[dev][i];
            break;
        }
    }
    if (found == nullptr) {
        for (int i = 0; i < kMaxStreams; ++i) {
            if (!g_i8_ctx[dev][i].used) {
                found = &g_i8_ctx[dev][i];
                found->used = true;
                found->stream_key = key;
                break;
            }
        }
        if (found == nullptr) {
            found = &g_i8_ctx[dev][0];
            cublasSetStream(found->handle, st);
        }
    }
    I8StreamCtx& ctx = *found;
    {
        kernels::RelaxedCapture relaxed;   // the first call may arrive inside a graph capture
        if (ctx.handle == nullptr) {
            const cublasStatus_t cs = cublasCreate(&ctx.handle);
            if (cs != CUBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "i8 gemm: cublasCreate: status %d", (int) cs);
                std::exit(1);
            }
            cublasSetStream(ctx.handle, st);
        }
        const size_t bytes = need_i32 * sizeof(int);
        if (bytes > 0 && (ctx.scratch == nullptr || ctx.scratch_bytes < bytes)) {
            if (ctx.scratch) {
                cudaStreamSynchronize(st);
                cudaFree(ctx.scratch);
            }
            if (cudaMalloc(reinterpret_cast<void**>(&ctx.scratch), bytes) != cudaSuccess) {
                basalt::log::error("basalt", "i8 gemm: scratch allocation failed (%zu bytes)", bytes);
                std::exit(1);
            }
            ctx.scratch_bytes = bytes;
        }
    }
    return ctx;
}

// dst[t * ld + r] = (float) sum[t * rows + r] * sa[t] * sw[r], exactly in the order the contract fixes.
__global__ void i8_epilogue_kernel(const int* __restrict__ sums, const float* __restrict__ sa,
                                   const float* __restrict__ sw, void* __restrict__ dst, int64_t ld,
                                   int rows, int tokens, int epi) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows * tokens;
    if (idx >= total) return;
    const int r = (int) (idx % (int64_t) rows);
    const int t = (int) (idx / (int64_t) rows);
    const float v = __fmul_rn(__fmul_rn((float) sums[idx], sa[t]), sw[r]);
    if (epi == (int) Epilogue::StoreBF16)
        static_cast<__nv_bfloat16*>(dst)[t * ld + r] = __float2bfloat16_rn(v);
    else if (epi == (int) Epilogue::Add) {
        float* out = static_cast<float*>(dst) + t * ld + r;
        *out = __fadd_rn(*out, v);
    } else
        static_cast<float*>(dst)[t * ld + r] = v;
}

// row_ids form: one int32 dot per (token, row), row_id < 0 -> row 0.  A 32-lane sub-warp reads
// 16-byte chunks with int4 and accumulates four signed bytes per DP4A; int32 addition is assoc-
// iative modulo 2^32, so the reduction order change is bit-identical to the original byte loop.
// The scalar fallback keeps the exact result on misaligned inputs.
__global__ void i8_rowids_kernel(const int8_t* __restrict__ w, const int32_t* __restrict__ ids,
                                 const int8_t* __restrict__ act, int cols, int tokens,
                                 const float* __restrict__ sa, const float* __restrict__ sw,
                                 void* __restrict__ dst, int64_t ld, int rows, int epi, int scale_outside) {
    const int64_t total = (int64_t) rows * tokens;
    const bool aligned = (((uintptr_t) w | (uintptr_t) act) & 15) == 0 && (cols & 15) == 0;
    const int lane = threadIdx.x & 31;
    const int64_t row0 = ((int64_t) blockIdx.x * 4 + (threadIdx.x >> 5));
    const int64_t stride = (int64_t) gridDim.x * 4;
    for (int64_t row = row0; row < total; row += stride) {
        const int r = (int) (row % (int64_t) rows), t = (int) (row / (int64_t) rows);
        const int id = ids ? ids[r] : r;
        const int wr = id >= 0 ? id : 0;
        const int8_t* wrp = w + (int64_t) wr * cols;
        const int8_t* ap = act + (int64_t) t * cols;
        int acc = 0;
        if (aligned) {
            const int4* qw = reinterpret_cast<const int4*>(wrp);
            const int4* qa = reinterpret_cast<const int4*>(ap);
            for (int k = lane; k < (cols >> 4); k += 32) {
                const int4 wv = qw[k], av = qa[k];
                acc = DP4A(wv.x, av.x, acc);
                acc = DP4A(wv.y, av.y, acc);
                acc = DP4A(wv.z, av.z, acc);
                acc = DP4A(wv.w, av.w, acc);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += basalt_shfl_xor(acc, off, 32);
        } else {
            if (lane == 0) {
                for (int k = 0; k < cols; ++k) acc += (int) wrp[k] * (int) ap[k];
            }
        }
        if (lane == 0) {
            float v;
            if (scale_outside)
                v = (float) acc;
            else
                // The output row r reads weight row wr (row_ids[r]) and that row's scale sw[wr].
                v = __fmul_rn(__fmul_rn((float) acc, sa[t]), sw[wr]);
            if (epi == (int) Epilogue::StoreBF16)
                static_cast<__nv_bfloat16*>(dst)[t * ld + r] = __float2bfloat16_rn(v);
            else if (epi == (int) Epilogue::Add) {
                float* out = static_cast<float*>(dst) + t * ld + r;
                *out = __fadd_rn(*out, v);
            } else
                static_cast<float*>(dst)[t * ld + r] = v;
        }
    }
}

// Multi-token weight-sharing variant of i8_rowids_kernel (aligned inputs): one 32-lane sub-warp
// loads each weight row once and accumulates NT tokens simultaneously via DP4A (exact int32).
template <int NT>
__global__ void i8_rowids_multi_kernel(const int8_t* __restrict__ w, const int32_t* __restrict__ ids,
                                       const int8_t* __restrict__ act, int cols, int t0,
                                       const float* __restrict__ sa, const float* __restrict__ sw,
                                       void* __restrict__ dst, int64_t ld, int rows, int epi, int scale_outside) {
    const int lane = threadIdx.x & 31;
    const int64_t row0 = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * 4;
    const int cols16 = cols >> 4;
    for (int64_t r64 = row0; r64 < rows; r64 += stride) {
        const int r = (int) r64;
        const int id = ids ? ids[r] : r;
        const int wr = id >= 0 ? id : 0;
        const int4* qw = reinterpret_cast<const int4*>(w + (int64_t) wr * cols);
        int acc[NT];
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) acc[ti] = 0;
        for (int k = lane; k < cols16; k += 32) {
            const int4 wv = qw[k];
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                const int4* qa = reinterpret_cast<const int4*>(act + (int64_t) (t0 + ti) * cols);
                const int4 av = qa[k];
                acc[ti] = DP4A(wv.x, av.x, acc[ti]);
                acc[ti] = DP4A(wv.y, av.y, acc[ti]);
                acc[ti] = DP4A(wv.z, av.z, acc[ti]);
                acc[ti] = DP4A(wv.w, av.w, acc[ti]);
            }
        }
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[ti] += basalt_shfl_xor(acc[ti], off, 32);
        }
        if (lane == 0) {
            const float sw_r = scale_outside ? 1.0f : sw[wr];
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                const int t = t0 + ti;
                const float v = scale_outside ? (float) acc[ti] : __fmul_rn(__fmul_rn((float) acc[ti], sa[t]), sw_r);
                if (epi == (int) Epilogue::StoreBF16)
                    static_cast<__nv_bfloat16*>(dst)[t * ld + r] = __float2bfloat16_rn(v);
                else if (epi == (int) Epilogue::Add) {
                    float* out = static_cast<float*>(dst) + t * ld + r;
                    *out = __fadd_rn(*out, v);
                } else
                    static_cast<float*>(dst)[t * ld + r] = v;
            }
        }
    }
}

void i8_epilogue(const int* sums, const float* sa, const float* sw, void* dst, int64_t ld, int rows,
                 int tokens, Epilogue epi, cudaStream_t st) {
    const int64_t total = (int64_t) rows * tokens;
    const int block = 256;
    i8_epilogue_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, st>>>(
        sums, sa, sw, dst, ld, rows, tokens, (int) epi);
}

// Contiguous K=2048 decode head. Each eight-lane group owns one row, sharing
// its weight loads across tokens. Only the exact int32 reduction changes order.
template<int NT>
__global__ void i8_head_2048_kernel(const int4* __restrict__ w, const int4* __restrict__ x,
                                    const float* __restrict__ sa, const float* __restrict__ sw,
                                    float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 7, row = blockIdx.x * 16 + (threadIdx.x >> 3);
    int acc[NT] = {};
#pragma unroll
    for (int i = 0; i < 128; i += 8) {
        const int4 v = w[row * 128 + i + lane];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int4 a = x[t * 128 + i + lane];
            acc[t] = DP4A(v.x, a.x, acc[t]);
            acc[t] = DP4A(v.y, a.y, acc[t]);
            acc[t] = DP4A(v.z, a.z, acc[t]);
            acc[t] = DP4A(v.w, a.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc[t] += basalt_shfl_xor(acc[t], off, 32);
        if (lane == t) y[t * rows + row] = __fmul_rn(__fmul_rn((float) acc[t], sa[t]), sw[row]);
    }
}

void i8_maca_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens,
                       Epilogue epi, void* stream) {
    if (tokens <= 0 || nseg < 1) return;
    if (nseg > kMaxSegments || w_cols <= 0 || w_cols % 16 != 0) {
        basalt::log::error("basalt", "i8 gemm: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDev) dev = 0;
    const float* a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    for (int i = 0; i < nseg; ++i) {
        const Segment& sg = seg[i];
        const int rows = (int) sg.rows;
        if (rows <= 0) {
            basalt::log::error("basalt", "i8 gemm: weight rows %lld (must be > 0)", (long long) sg.rows);
            std::exit(1);
        }
        const float* w_scale = sg.scales ? sg.scales : plane_scales(const_cast<void*>(sg.w), sg.rows, w_cols);

        // Contiguous segments take mcBLAS's INT8 GEMM above
        // kGemvMaxT tokens.  Batch windows are kept on the dot kernel: mcBLAS GEMM under an mcGraph
        // capture with several slots stalls the batch path.  Merged windows can exceed kGemvMaxT
        // (R = 9..20 at --max-running 5 --spec 4), so force the dot kernel whenever the stream is
        // being captured -- mcBLAS GEMM inside mcGraph capture hangs the batch path.
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing =
            (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
        if (sg.row_ids || tokens <= kGemvMaxT || capturing) {
            const int block = 128;   // four 32-lane sub-warps
            const bool aligned = (((uintptr_t) sg.w | (uintptr_t) act) & 15) == 0 && (w_cols & 15) == 0;
            if (aligned && w_cols == 2048 && rows >= 4096 && (rows & 15) == 0 && rows / 16 <= 65535 &&
                !sg.row_ids && sg.ld_dst == rows && epi == Epilogue::Store && tokens <= 4) {
                const auto* w = static_cast<const int4*>(sg.w);
                const auto* x = static_cast<const int4*>(act);
                auto* y = static_cast<float*>(sg.dst);
                const unsigned grid = (unsigned) rows / 16;
                switch (tokens) {
                    case 1: i8_head_2048_kernel<1><<<grid, block, 0, st>>>(w, x, a_scale, w_scale, y, rows); break;
                    case 2: i8_head_2048_kernel<2><<<grid, block, 0, st>>>(w, x, a_scale, w_scale, y, rows); break;
                    case 3: i8_head_2048_kernel<3><<<grid, block, 0, st>>>(w, x, a_scale, w_scale, y, rows); break;
                    case 4: i8_head_2048_kernel<4><<<grid, block, 0, st>>>(w, x, a_scale, w_scale, y, rows); break;
                }
                continue;
            }
            if (aligned && tokens > 1) {
                const unsigned grid = (unsigned) std::min<int64_t>(65535, ((int64_t) rows + 3) / 4);
                for (int t0 = 0; t0 < (int) tokens; t0 += 4) {
                    const int nt = std::min(4, (int) tokens - t0);
                    if (nt == 1) {
                        i8_rowids_multi_kernel<1><<<grid, block, 0, st>>>(
                            static_cast<const int8_t*>(sg.w), sg.row_ids, static_cast<const int8_t*>(act),
                            (int) w_cols, t0, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) epi, 0);
                    } else if (nt == 2) {
                        i8_rowids_multi_kernel<2><<<grid, block, 0, st>>>(
                            static_cast<const int8_t*>(sg.w), sg.row_ids, static_cast<const int8_t*>(act),
                            (int) w_cols, t0, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) epi, 0);
                    } else if (nt == 3) {
                        i8_rowids_multi_kernel<3><<<grid, block, 0, st>>>(
                            static_cast<const int8_t*>(sg.w), sg.row_ids, static_cast<const int8_t*>(act),
                            (int) w_cols, t0, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) epi, 0);
                    } else {
                        i8_rowids_multi_kernel<4><<<grid, block, 0, st>>>(
                            static_cast<const int8_t*>(sg.w), sg.row_ids, static_cast<const int8_t*>(act),
                            (int) w_cols, t0, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) epi, 0);
                    }
                }
            } else {
                const int64_t total = (int64_t) rows * tokens;
                const unsigned grid = (unsigned) std::min<int64_t>(65535, (total + 3) / 4);
                i8_rowids_kernel<<<grid, block, 0, st>>>(
                    static_cast<const int8_t*>(sg.w), sg.row_ids, static_cast<const int8_t*>(act), (int) w_cols,
                    (int) tokens, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) epi, 0);
            }
            continue;
        }

        // W^T[N,T] = A^T[K,T] * W[K,N]: no row map, exact int32 product from mcBLAS then a scaled epilogue.
        I8StreamCtx& ctx = i8_ctx_for(dev, st, (size_t) rows * (size_t) tokens);
        int* tmp = reinterpret_cast<int*>(ctx.scratch);
        const int alpha = 1, beta = 0;
        const cublasStatus_t cs = cublasGemmEx(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, (int) tokens,
                                               (int) w_cols, &alpha, sg.w, CUDA_R_8I, (int) w_cols, act, CUDA_R_8I,
                                               (int) w_cols, &beta, tmp, CUDA_R_32I, rows, CUBLAS_COMPUTE_32I,
                                               CUBLAS_GEMM_DEFAULT);
        if (cs != CUBLAS_STATUS_SUCCESS) {
            basalt::log::error("basalt", "i8 gemm: cublasGemmEx: status %d", (int) cs);
            std::exit(1);
        }
        i8_epilogue(tmp, a_scale, w_scale, sg.dst, sg.ld_dst, rows, (int) tokens, epi, st);
    }
}

}  // namespace

Route route(const Segment*, int, int64_t, int64_t, Epilogue, size_t) { return Route{}; }

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi,
                    void* stream, void*, size_t) {
    i8_maca_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
}

void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi,
                    void* stream) {
    i8_maca_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
}

void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    const Segment s{w, w_rows, dst, ld_dst, nullptr};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream, nullptr, 0);
}
