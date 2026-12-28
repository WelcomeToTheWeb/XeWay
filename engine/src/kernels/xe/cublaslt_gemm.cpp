// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/cublaslt_gemm.cpp - legacy cuBLASLt entry points, pruned for XeWay (Intel Arc only).
// Stage A vendor pruning removed the NVIDIA cublasLt implementation; these no-op stubs keep the shared callers
// linkable and always report the path unavailable on Intel Arc.
#include "strata/kernels/cublaslt_gemm.hpp"

namespace strata::kernels {

bool cublaslt_usable(void*) { return false; }
bool cublaslt_fp8_usable(void*) { return false; }
bool cublaslt_dense_f32(bool, const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, bool,
                        void*) {
    return false;
}
bool cublaslt_dense_f16(const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, bool, void*) {
    return false;
}
bool cublaslt_fp8_gemm(const uint8_t*, const uint8_t*, void*, int64_t, int64_t, int64_t, int64_t, bool, const float*,
                       const float*, void*) {
    return false;
}

}  // namespace strata::kernels
