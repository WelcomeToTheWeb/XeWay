// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// src/kernels/hy4kv_q8_parity.cpp - Hy4.1-Flash INT8 KV cache kernels (hy4flash.hpp's _q8 variants) against host
// references.  Verifies:
//   1. hy4flash_kv_store_q8: codes and scales are BITWISE equal to the host reference (same f16_from_f32 rounding);
//      the rope tail matches the FP32 hy4flash_kv_store's rope output rounded to FP16.
//   2. hy4flash_kv_dequant_q8: BITWISE equal to the host dequantization of those codes.
//   3. hy4flash_gather_rows_q8: BITWISE equal to gathering the host-dequantized rows.
//   4. Against the FP32 path, the INT8 values differ by at most half a quantization step of their group plus the
//      fp16 rounding of both sides.
#include "strata/kernels/hy4flash.hpp"
#include "strata/kernels/f16_bits.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace K = strata::kernels;

std::mt19937& rng() {
    static std::mt19937 r(8484);   // fixed: a failure repeats
    return r;
}

int g_fail = 0;

void check_bits(const char* what, const void* got, const void* want, size_t bytes) {
    if (std::memcmp(got, want, bytes) != 0) {
        std::printf("  %-40s *** BITWISE MISMATCH ***\n", what);
        ++g_fail;
    } else {
        std::printf("  %-40s bitwise ok\n", what);
    }
}

}  // namespace

int main() {
    strata::parity::Device dev;
    const int64_t R = 512, P = 64, KW = R + P;
    const int64_t NG = R / K::HY4KV_Q8_GROUP;
    const int64_t cells = 32, T = 8;
    const float eps = 1e-5f, freq_base = 10000.0f;

    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> raw((size_t) (T * KW)), w((size_t) R);
    for (auto& x : raw) x = nd(rng());
    for (auto& x : w) x = 0.5f + 0.5f * std::fabs(nd(rng()));
    for (int64_t t = 0; t < T; ++t) {
        const float s = (t % 3 == 0) ? 1e-3f : (t % 3 == 1 ? 40.0f : 1.0f);
        for (int64_t d = 0; d < KW; ++d) raw[(size_t) (t * KW + d)] *= s;
    }
    std::vector<int32_t> pos((size_t) T);
    for (int64_t t = 0; t < T; ++t) pos[(size_t) t] = (int32_t) (t * 3 + 1);

    float* d_raw = dev.upload(raw);
    float* d_w = dev.upload(w);
    int32_t* d_pos = dev.upload(pos);

    // FP32 reference store
    float* d_fp32 = dev.alloc<float>((size_t) (cells * KW));
    K::hy4flash_kv_store(d_raw, d_w, eps, d_pos, freq_base, d_fp32, cells, R, P, T, nullptr);
    std::vector<float> h_fp32((size_t) (cells * KW));
    strata::parity::copy_out(h_fp32.data(), d_fp32, h_fp32.size());

    // INT8 store
    int8_t* d_codes = dev.alloc<int8_t>((size_t) (cells * R));
    uint16_t* d_scales = dev.alloc<uint16_t>((size_t) (cells * NG));
    uint16_t* d_rope = dev.alloc<uint16_t>((size_t) (cells * P));
    K::hy4flash_kv_store_q8(d_raw, d_w, eps, d_pos, freq_base, d_codes, d_scales, d_rope, cells, R, P, T, nullptr);

    std::vector<int8_t> h_codes((size_t) (cells * R));
    std::vector<uint16_t> h_scales((size_t) (cells * NG));
    std::vector<uint16_t> h_rope((size_t) (cells * P));
    strata::parity::copy_out(h_codes.data(), d_codes, h_codes.size());
    strata::parity::copy_out(h_scales.data(), d_scales, h_scales.size());
    strata::parity::copy_out(h_rope.data(), d_rope, h_rope.size());

    // Host reference: same arithmetic as the kernel
    std::vector<int8_t> ref_codes((size_t) (cells * R), 0);
    std::vector<uint16_t> ref_scales((size_t) (cells * NG), 0);
    std::vector<uint16_t> ref_rope((size_t) (cells * P), 0);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t cell = pos[(size_t) t] % cells;
        const float* r = raw.data() + t * KW;
        double ss = 0.0;
        for (int64_t i = 0; i < R; ++i) ss += (double) r[i] * r[i];
        const float inv = 1.0f / std::sqrt((float) (ss / R) + eps);
        for (int64_t g = 0; g < NG; ++g) {
            const int64_t base = g * K::HY4KV_Q8_GROUP;
            float amax = 0.0f;
            for (int i = 0; i < K::HY4KV_Q8_GROUP; ++i) {
                const float v = r[base + i] * inv * w[base + i];
                amax = std::max(amax, std::fabs(v));
            }
            const uint16_t sbits = K::f16_from_f32(amax / 127.0f);
            const float sf = K::f32_from_f16(sbits);
            ref_scales[(size_t) (cell * NG + g)] = sbits;
            for (int i = 0; i < K::HY4KV_Q8_GROUP; ++i) {
                const float v = r[base + i] * inv * w[base + i];
                int q = 0;
                if (sf > 0.0f) {
                    q = (int) std::rint(v / sf);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                }
                ref_codes[(size_t) (cell * R + base + i)] = (int8_t) q;
            }
        }
        for (int64_t i = 0; i < P; ++i)
            ref_rope[(size_t) (cell * P + i)] = K::f16_from_f32(h_fp32[(size_t) (cell * KW + R + i)]);
    }

    std::printf("hy4kv_q8_parity: rank %lld rope %lld cells %lld T %lld\n",
                (long long) R, (long long) P, (long long) cells, (long long) T);
    check_bits("kv_store_q8 codes", h_codes.data(), ref_codes.data(), h_codes.size());
    check_bits("kv_store_q8 scales", h_scales.data(), ref_scales.data(), h_scales.size() * 2);
    check_bits("kv_store_q8 rope_tail", h_rope.data(), ref_rope.data(), h_rope.size() * 2);

    // Dequantize: GPU vs host reference
    float* d_deq = dev.alloc<float>((size_t) (cells * KW));
    K::hy4flash_kv_dequant_q8(d_codes, d_scales, d_rope, R, P, cells, d_deq, nullptr);
    std::vector<float> h_deq((size_t) (cells * KW));
    strata::parity::copy_out(h_deq.data(), d_deq, h_deq.size());

    std::vector<float> ref_deq((size_t) (cells * KW), 0.0f);
    for (int64_t c = 0; c < cells; ++c) {
        for (int64_t d = 0; d < R; ++d) {
            const float s = K::f32_from_f16(ref_scales[(size_t) (c * NG + d / K::HY4KV_Q8_GROUP)]);
            ref_deq[(size_t) (c * KW + d)] = (float) ref_codes[(size_t) (c * R + d)] * s;
        }
        for (int64_t d = 0; d < P; ++d)
            ref_deq[(size_t) (c * KW + R + d)] = K::f32_from_f16(ref_rope[(size_t) (c * P + d)]);
    }
    check_bits("kv_dequant_q8", h_deq.data(), ref_deq.data(), h_deq.size() * 4);

    // Gather: rows 5, 2, 7
    const std::vector<int32_t> gather_ids = {5, 2, 7};
    int32_t* d_gids = dev.upload(gather_ids);
    float* d_gather = dev.alloc<float>((size_t) (3 * KW));
    K::hy4flash_gather_rows_q8(d_codes, d_scales, d_rope, d_gids, 3, R, P, d_gather, nullptr);
    std::vector<float> h_gather((size_t) (3 * KW));
    strata::parity::copy_out(h_gather.data(), d_gather, h_gather.size());
    bool gather_ok = true;
    for (int j = 0; j < 3; ++j) {
        for (int64_t d = 0; d < KW; ++d) {
            if (h_gather[(size_t) (j * KW + d)] != ref_deq[(size_t) (gather_ids[(size_t) j] * KW + d)]) {
                gather_ok = false;
                break;
            }
        }
    }
    std::printf("  %-40s %s\n", "gather_rows_q8", gather_ok ? "ok" : "*** FAIL ***");
    if (!gather_ok) ++g_fail;

    // Error bound vs FP32: half a step + fp16 rounding
    double worst_rel = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t cell = pos[(size_t) t] % cells;
        for (int64_t g = 0; g < NG; ++g) {
            const float sf = K::f32_from_f16(ref_scales[(size_t) (cell * NG + g)]);
            if (sf <= 0.0f) continue;
            for (int i = 0; i < K::HY4KV_Q8_GROUP; ++i) {
                const int64_t d = g * K::HY4KV_Q8_GROUP + i;
                const float fp32_v = h_fp32[(size_t) (cell * KW + d)];
                const float q8_v = h_deq[(size_t) (cell * KW + d)];
                const double err = std::fabs((double) fp32_v - q8_v);
                const double bound = (double) sf / 2.0 + (double) sf * 0.001 + 1e-10;
                if (err > bound) {
                    std::printf("  error bound exceeded at cell %lld dim %lld: err %.3g > bound %.3g\n",
                                (long long) cell, (long long) d, err, bound);
                    ++g_fail;
                }
                worst_rel = std::max(worst_rel, err / std::max(1.0, (double) std::fabs(fp32_v)));
            }
        }
    }
    std::printf("  %-40s worst rel %.2e\n", "error bound vs FP32", worst_rel);

    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
