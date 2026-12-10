# MetaX MACA Port (`feat/maca-port`)

## 1. Overview

This branch adds a **MetaX MACA** backend port to **Basalt**, adapting the inference pipeline originally targeting NVIDIA Blackwell (`sm_120` / `sm_121`) to the MetaX MACA architecture (Wave64, `cu-bridge`, `mcBLAS` / `mcBLASLt`, `mxcc`).

- **Initial target model**: `Qwen4-35B-A3B` (`qwen4exp`), running directly on the official `NVFP4` `.basalt` package without weight re-quantization.
- **Validation target**: Single-stream numerical parity (no NaN/Inf) and multi-concurrency (5–10 concurrent requests) end-to-end throughput/latency benchmarking.

---

## 2. Design Principles & Upstream Boundary

All changes follow the repository's upstream maintenance and platform-boundary conventions:

- **Platform boundary compliance**: Passes `tools/check_platform_boundary.sh`.
- **Zero NVIDIA CUDA regression**: Every `#ifdef USE_MACA` block preserves the original `#else` CUDA implementation intact.
- **Frozen Blackwell TMA headers**: `include/basalt/kernels/fp8_tma/` remains untouched (0 diff).
- **Exact fallbacks only**: Hardware features unavailable on MACA (e.g., TMA, Thread Block Clusters, Blackwell MMA) are replaced with mathematically equivalent kernels or standard `mcBLAS` / `mcBLASLt` calls rather than silent no-op stubs.

---

## 3. Technical Architecture

| Area | Porting Summary | Key Paths |
| :--- | :--- | :--- |
| **Build & Wave64 Compatibility** | Added MACA toolchain configuration (`BASALT_MACA_ARCH`, defaulting to `xcore1500` for C600 series) and Wave64 primitives (`BASALT_WARP_SIZE=64`, `BASALT_FULL_MASK`, `basalt_ballot32`, `basalt_shfl_*`). | `cmake/maca.cmake`<br>`include/basalt/maca/maca_compat.cuh` |
| **Prefill GEMM & Quantization** | Routed BF16 / FP16 / INT8 / FP8 / Q8 prefill GEMMs through `mcBLAS` / `mcBLASLt` (`cublasGemmEx` / `cublasLtMatmul`) with exact E4M3FN dequantization and epilogues. MoE expert computation dequantizes to FP16 and runs on `mcBLAS`. | `src/prefill/`<br>`src/models/qwen4exp/prefill/` |
| **Attention & Linear Attention** | Removed Blackwell cluster and MMA dependencies from GQA, GDN, and QSA kernels, providing exact FP32 fallback kernels. | `src/kernels/cuda/gqa_attn.cu`<br>`src/kernels/cuda/gdn_prompt.cu`<br>`src/kernels/cuda/gdn_window.cu` |
| **Decode GEMV & Hardware Dot Product** | Wired `basalt_dp4a` to the MACA hardware instruction `__mckl_sdot4` (inlined, non-saturating semantics). Disabled wide MMA decode kernels and sliced quantized GEMV columns onto exact DP4A paths. | `include/basalt/kernels/dp4a.hpp`<br>`src/kernels/cuda/native_mmvq.cu`<br>`src/models/qwen4exp/kernels/q80_vhead.cu` |
| **Graph Capture & Eager Fallback** | Added full eager execution fallbacks for single-stream and batched Verifier paths (defaulting to eager for bring-up stability; set `BASALT_MACA_GRAPH=1` to test `mcGraph` capture/launch). | `src/models/qwen4exp/decode/verify/` |
| **Wave64 Mask Audit** | Replaced hardcoded 32-lane warp masks (`0xffffffff`) across active `qwen4exp` kernel paths with Wave64-safe helpers. | `src/models/qwen4exp/kernels/`<br>`src/kernels/cuda/` |

---

## 4. Build & Verification

### Prerequisites
- MetaX MACA SDK (`mxcc`, `cu-bridge`, `cmake_maca` / `make_maca`, `mcBLAS` / `mcBLASLt`)
- CMake and a standard C++20 host compiler
- Python 3.12+ (for `basalt serve`)

### Build & Boundary Check

```bash
# 1. Configure with MACA backend enabled (defaulting to xcore1500; override with -DBASALT_MACA_ARCH=...)
cmake_maca -B build-maca -DUSE_MACA=ON -DBASALT_MODELS=qwen4exp -DBASALT_MACA_ARCH=xcore1500

# 2. Build core binaries and prefill libraries
make_maca -C build-maca prefill_q8 prefill_fp8 basalt-device basalt basalt-bench -j16

# 3. Verify upstream platform boundary rules
bash tools/check_platform_boundary.sh
```

### Current Verification Status
- **Full build & link**: `basalt`, `basalt-bench`, `basalt-device`, `prefill_q8`, and `prefill_fp8` compile and link cleanly with zero missing shared-library dependencies (`ldd`) and inlined `__mckl_sdot4`.
- **Platform boundary**: `tools/check_platform_boundary.sh` passes.
- **Device self-test**: `basalt-device --selftest` passes on MetaX C600-A (`xcore1500`, 72 GiB VRAM).

---

## 5. Pending On-Device Validation

- End-to-end model load and numerical parity check against the CUDA baseline (verifying no NaN/Inf and output quality).
- On-device stability test of Decode MoE cross-CTA doorbell synchronization (`pk_ring` / persistent kernels).
- Validation of `mcGraph` capture/launch (`BASALT_MACA_GRAPH=1`) and speculative decoding paths (MTP / DFlash).
- Single-stream and multi-concurrency (5–10 concurrent) throughput, TTFT, and TPOT benchmarks.

---

## 6. Upstream Contribution Plan

Once on-device numerical parity and benchmark numbers are collected:

1. Open an upstream Issue / RFC to align on platform abstractions and maintenance scope.
2. Split changes into clean, reviewable PRs:
   - **PR 1**: Build configuration (`cmake/maca.cmake`) and Wave64 compatibility primitives (`maca_compat.cuh`, `dp4a.hpp`).
   - **PR 2**: Exact fallback kernels and `qwen4exp` backend integration.
3. Run a full native NVIDIA CUDA build regression check before PR submission (including verifying the `#else` branch of `src/prefill/q8_gemm.cu` and auditing Wave64 masks in inactive peripheral files).
