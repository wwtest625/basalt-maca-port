void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
#ifdef USE_MACA
    if (n_tok >= 1 && n_tok <= 4 && a.n_embd == 2048 && a.h_k == 16 && a.h_v == 32 && a.C == 8192 && a.nk == 0 &&
        !a.tree_parent && !a.qkv_out && !a.single_in_place && a.o == nullptr) {
        const cudaStream_t s = (cudaStream_t) stream;
        const dim3 grid(32), block(512);
        switch (n_tok) {
        case 1: launch_pdl(maca_rec_fused_short<1>, grid, block, 0, s, a); break;
        case 2: launch_pdl(maca_rec_fused_short<2>, grid, block, 0, s, a); break;
        case 3: launch_pdl(maca_rec_fused_short<3>, grid, block, 0, s, a); break;
        case 4: launch_pdl(maca_rec_fused_short<4>, grid, block, 0, s, a); break;
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    // TODO(MACA-ACCURACY): CTA clusters are unavailable on MACA.  Run the documented bit-identical
    // split kernel + gated RMS norm instead: no silent empty output, no cluster barrier.
    DecRecArgs sa = a;
    if (sa.o == nullptr) {
        const size_t need = (size_t) n_tok * (size_t) mapped_heads(a) * (size_t) S;
        sa.o = gdn_split_scratch(need);
    }
    dec_gdn_rec_split(sa, n_tok, stream);   // conv + gates + recurrence (exact SPLIT sums)
    dec_gdn_rec_norm(sa, n_tok, stream);    // gated RMS norm + q8_1, writes a.yq / a.y
#else
    const bool wide_dense = a.n_embd == 5120 && n_tok <= 32;
    if (n_tok < 1 || (n_tok > kDecMaxT && !wide_dense) || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > 16 && a.n_embd == 5120) {
        constexpr size_t smem = sizeof(RecSmem<20, 32>);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(rec_tree32_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set = true;
        }
        launch_pdl(rec_tree32_kernel<20>, grid, block, smem, s, a, n_tok);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
#endif
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
#ifdef USE_MACA
    // TODO(MACA-ACCURACY): CTA clusters unavailable; compute the exact gates then run the bit-identical
    // 3-launch segmented split path (conv + recurrence + norm), writing the same segment outputs.
    const int n_tok = max_n;
    const size_t gbytes = (size_t) 2 * n_tok * a.h_v * sizeof(float);
    static float* g_gates = nullptr; static size_t g_gates_n = 0;
    if (g_gates == nullptr || g_gates_n < gbytes / sizeof(float)) {
        if (g_gates) cudaFree(g_gates);
        cudaMalloc(reinterpret_cast<void**>(&g_gates), gbytes);
        g_gates_n = gbytes / sizeof(float);
    }
    DecRecArgs ga = a;
    ga.gate = g_gates; ga.beta = g_gates + (size_t) n_tok * a.h_v;
    // the segment window's gates come from the caller's a.x; use the existing gate kernel per row via a temp table
    // (n_rows may differ from n_tok, so run the exact split path with the segment table's own gates).
    dec_gdn_rec_seg_split(ga, rows, state_off, n_rows, max_n, n_tok, stream, dst, off_c, off_hv, g_gates);
    return;
#else
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, rows, state_off, dst, off_c, off_hv); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg: %s", cudaGetErrorString(e)); std::exit(1); }
#endif
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) launch_pdl(gates_kernel<20>, grid, dim3(128), 0, s, a, n_tok, gates);
    else if (a.n_embd == 2048) launch_pdl(gates_kernel<8>, grid, dim3(128), 0, s, a, n_tok, gates);
    else launch_pdl(gates_kernel<10>, grid, dim3(128), 0, s, a, n_tok, gates);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_gates: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg_split: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16>);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg_split: %s", cudaGetErrorString(e)); std::exit(1); }
    dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
#ifdef USE_MACA
    if (n_tok <= 4 && a.n_embd == 2048 && a.h_k == 16 && a.h_v == 32 && a.C == 8192 && a.nk == 0 &&
        !a.tree_parent && !a.qkv_out && !a.single_in_place) {
        switch (n_tok) {
        case 1: launch_pdl(maca_rec_short<1>, grid, block, 0, s, a); break;
        case 2: launch_pdl(maca_rec_short<2>, grid, block, 0, s, a); break;
        case 3: launch_pdl(maca_rec_short<3>, grid, block, 0, s, a); break;
        case 4: launch_pdl(maca_rec_short<4>, grid, block, 0, s, a); break;
        }
    } else
#endif
    by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}
