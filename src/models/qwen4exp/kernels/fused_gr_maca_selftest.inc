            if (maca_gr_mode() && apply && T <= 4 && ok_variant[kHcStaged] && ok) {
                // Compare the in-place layer and final mixer with an independent out-of-place read.
                for (bool head : {false, true}) {
                    if (!ok || !ok_variant[kHcStaged]) break;
                    for (int v : {0, 2}) {
                        GrMulti m{};
                        m.T = T;
                        m.xn = set[v].xn;
                        const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                        ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;
                        if (v == 2) {
                            ok = ok && cudaMemcpyAsync(set[v].R_out, d_R, (size_t) T * D * sizeof(float),
                                                       cudaMemcpyDeviceToDevice, st) == cudaSuccess;
                        }
                        for (int k = 0; k < T; ++k) {
                            m.a[k] = a[v][k];
                            if (v == 2) m.a[k].R = m.a[k].R_out;
                            if (head) m.a[k].w_inject = nullptr;
                        }
                        if (ok) launch_multi(m, v == 0 ? kHcPlain : kHcStaged, st, nullptr, 0);
                    }
                    if (!ok || cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                        why[0] = "in-place GR check failed";
                        ok = false;
                        break;
                    }
                    if (!all_same(set[0], set[2], T, apply, why[3]) ||
                        !same(set[0].xn, set[2].xn, (size_t) T * D, "xn", T, apply, why[3])) {
                        why[3] = (head ? "in-place head: " : "in-place layer: ") + why[3];
                        ok_variant[kHcStaged] = false;
                    }
                }
            }
