// include/basalt/kernels/maca_capture.hpp - Relaxed capture-mode guard for the MACA lazy-init paths.
//
// A lazy cuBLAS handle or scratch buffer can be created on the first call, which may arrive while the
// caller is recording an mcGraph.  Stream capture forbids those calls in ThreadLocal mode, so the
// creation has to run in Relaxed mode and put the previous mode back before returning.  The guard
// keeps the restore on every normal exit path.
#pragma once

#ifdef USE_MACA
#include <cuda_runtime.h>

namespace basalt::kernels {

/// Switches the calling thread to Relaxed stream capture for the guard's lifetime and restores the
/// previous mode on destruction.  Use around lazy handle creation or scratch allocation that may
/// happen inside a capture; the allocation itself is still a normal host call, not a graph node.
class RelaxedCapture {
public:
    RelaxedCapture() {
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        swapped_ = cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
        previous_ = mode;
    }
    ~RelaxedCapture() {
        if (swapped_) (void) cudaThreadExchangeStreamCaptureMode(&previous_);
    }
    RelaxedCapture(const RelaxedCapture&) = delete;
    RelaxedCapture& operator=(const RelaxedCapture&) = delete;

private:
    cudaStreamCaptureMode previous_ = cudaStreamCaptureModeGlobal;
    bool swapped_ = false;
};

}  // namespace basalt::kernels
#endif
