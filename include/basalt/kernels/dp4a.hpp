// include/basalt/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>

// DP4A(a, b, c): signed 8-bit x4 dot product with 32-bit accumulate, i.e.
//   c + sum_i sign_extend_byte(a, i) * sign_extend_byte(b, i)   (mod 2^32)
// CUDA has this as the __dp4a PTX instruction; MACA's mxcc has no __dp4a
// builtin, so use a correct software equivalent (the native sdot4 device
// library call would need -D_MACA_KERN_FUNC plus device-lib linking).
#ifdef USE_MACA
__device__ __forceinline__ int basalt_dp4a(int a, int b, int c) {
    int sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int>(static_cast<signed char>((a >> (i * 8)) & 0xff));
        const int sb = static_cast<int>(static_cast<signed char>((b >> (i * 8)) & 0xff));
        sum += sa * sb;
    }
    return sum;
}
#define DP4A(a, b, c) basalt_dp4a((a), (b), (c))
#else
#define DP4A(a, b, c) __dp4a((a), (b), (c))
#endif

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
    __nanosleep(100);
}
