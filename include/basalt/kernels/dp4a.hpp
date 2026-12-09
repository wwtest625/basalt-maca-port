// include/basalt/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>

// DP4A(a, b, c): signed 8-bit x4 dot product with 32-bit accumulate, i.e.
//   c + sum_i sign_extend_byte(a, i) * sign_extend_byte(b, i)   (mod 2^32)
// CUDA has this as the __dp4a PTX instruction.  MACA/mxcc exposes the same
// operation as the device-library builtin __mckl_sdot4(char4, char4, int, bool);
// verified to compile with mxcc from <common/__clang_maca_mckl_lib_header.h>
// (the project does not define _MACA_KERN_FUNC, so MC_KERN_FUNC(sdot4) expands
// to the __mckl_ prefixed name).  The bool is the saturate flag: false keeps
// the non-saturating __dp4a semantics.  Reinterpreting the int as char4 is a
// bit-identical 4-byte signed-lane view (no UB: char can alias any object).
#ifdef USE_MACA
#include <common/__clang_maca_mckl_lib_header.h>
__device__ __forceinline__ int basalt_dp4a(int a, int b, int c) {
    const char4 av = *reinterpret_cast<const char4*>(&a);
    const char4 bv = *reinterpret_cast<const char4*>(&b);
    return __mckl_sdot4(av, bv, c, false);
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
