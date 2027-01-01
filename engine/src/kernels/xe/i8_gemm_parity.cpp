// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/i8_gemm_parity.cpp - kernels::i8_gemm_bf16 (CUTLASS's kernels on NVIDIA GPUs, comfy-kitchen's on AMD
// GPUs with WMMA) against the library's int8 product (prefill::Gemm::i8, int32 sums) scaled on the host (GPU,
// synthetic, no model).
//
//   The products the image models make (MOSS-Image's 3072 and 16384, Mage-Flow's 12288, Anima's 2048 and 8192,
//   SeedVR2's 2560 and 10240) at rows that take each kernel and its edges (1024, 2047, 2048, a tile's part over:
//   4115), and one of two contexts' rows (8230); with a bias and without.  Every value is checked: within BF16's
//   rounding of the scaled sum (2^-8 of it, and 1%), so a tile, a row's or a column's scale out of place is far past
//   it.
//   Skipped (77) where the GPU takes no such kernel or the library has no int8 product.
#include "strata/kernels/autoround4.hpp"
#include "strata/kernels/autoround_g64.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/mxfp4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"
#include "../parity_device.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

struct Case {
    int64_t T, N, K;
    bool bias;
    int64_t ldy = 0;   // 0: N
};

// The values out of BF16's rounding of the reference (the worst ratio of error to bound kept in `worst`).
int64_t check_vals(const std::vector<uint16_t>& y, const std::vector<int32_t>& sums, const std::vector<float>& sx,
                   const std::vector<float>& sw, const std::vector<float>& b, const Case& c, double& worst) {
    using namespace strata;
    const int64_t ldy = c.ldy > 0 ? c.ldy : c.N;
    int64_t bad = 0;
    for (int64_t t = 0; t < c.T; ++t)
        for (int64_t n = 0; n < c.N; ++n) {
            const size_t yi = (size_t) (t * ldy + n);
            const size_t si = (size_t) (t * c.N + n);
            const double want = (double) sums[si] * sx[(size_t) t] * sw[(size_t) n] + (c.bias ? b[(size_t) n] : 0.0);
            // half BF16's step at the bottom of the value's binade is 2^-8 of it, and the rounding reaches it (the
            // worst error is the whole bound); 1% over it for FP32's order of the epilogue's products
            const double bound = std::fabs(want) * std::ldexp(1.0, -8) * 1.01 + 1e-6;
            const double err = std::fabs((double) kernels::f32_from_bf16(y[yi]) - want);
            worst = std::max(worst, err / bound);
            if (err > bound) ++bad;
        }
    return bad;
}

int64_t check(const Case& c, std::mt19937& rng, double& worst) {
    using namespace strata;
    const int64_t ldy = c.ldy > 0 ? c.ldy : c.N;
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> sc(1e-4f, 2e-2f), bv(-4.f, 4.f);
    std::vector<int8_t> x((size_t) (c.T * c.K)), w((size_t) (c.N * c.K));
    for (auto& v : x) v = (int8_t) q(rng);
    for (auto& v : w) v = (int8_t) q(rng);
    std::vector<float> sx((size_t) c.T), sw((size_t) c.N), b((size_t) c.N);
    for (auto& v : sx) v = sc(rng);
    for (auto& v : sw) v = sc(rng);
    for (auto& v : b) v = bv(rng);
    parity::Device dev;
    const int8_t* dx = dev.upload(x);
    const int8_t* dw = dev.upload(w);
    const float* dsx = dev.upload(sx);
    const float* dsw = dev.upload(sw);
    const float* db = c.bias ? dev.upload(b) : nullptr;
    auto* dy = dev.alloc<uint16_t>((size_t) (c.T * ldy));
    auto* di = dev.alloc<int32_t>((size_t) (c.T * c.N));
    void* s = parity::stream();
    if (!kernels::i8_gemm_bf16(dx, dsx, dw, dsw, db, dy, c.T, c.N, c.K, c.ldy, s)) {
        std::printf("  %lld x %lld x %lld: no kernel took it\n", (long long) c.T, (long long) c.N, (long long) c.K);
        return 1;
    }
    prefill::Gemm::i8(dx, dw, di, c.T, c.N, c.K, c.N, s);
    parity::sync();
    std::vector<uint16_t> y((size_t) (c.T * ldy));
    std::vector<int32_t> sums((size_t) (c.T * c.N));
    parity::copy_out(y.data(), dy, y.size());
    parity::copy_out(sums.data(), di, sums.size());
    int64_t bad = check_vals(y, sums, sx, sw, b, c, worst);

    // Also verify prepared A (x_prepared + reuse) and packed B (w_prepared) when the device supports them.
    const size_t x_prep_bytes = kernels::i8_gemm_prepare_x_bytes(c.T, c.K, s);
    const bool can_pack_w = kernels::i8_gemm_can_pack_w(c.N, c.K, s);
    if (x_prep_bytes > 0 || can_pack_w) {
        bool x_prep = false;
        const int8_t* xp = kernels::i8_gemm_prepare_x_scratch(dx, c.T, c.K, false, x_prep, s);
        bool x_prep_reuse = false;
        const int8_t* xp2 = kernels::i8_gemm_prepare_x_scratch(dx, c.T, c.K, true, x_prep_reuse, s);
        if (xp != xp2 || x_prep != x_prep_reuse) {
            std::printf("  %lld x %lld x %lld: prepare_x_scratch reuse mismatch\n", (long long) c.T, (long long) c.N,
                        (long long) c.K);
            return bad + 1;
        }
        int8_t* dw_packed = can_pack_w ? dev.alloc<int8_t>((size_t) (c.N * c.K)) : nullptr;
        const bool w_packed = can_pack_w && kernels::i8_gemm_pack_w(dw, dw_packed, c.N, c.K, s);
        if (!kernels::i8_gemm_bf16_ex(xp2, dsx, w_packed ? dw_packed : dw, dsw, db, dy, c.T, c.N, c.K, c.ldy,
                                      x_prep_reuse, w_packed, s)) {
            std::printf("  %lld x %lld x %lld: i8_gemm_bf16_ex declined prepared operands\n", (long long) c.T,
                        (long long) c.N, (long long) c.K);
            return bad + 1;
        }
        parity::sync();
        parity::copy_out(y.data(), dy, y.size());
        bad += check_vals(y, sums, sx, sw, b, c, worst);
    }
    return bad;
}

int check_onednn_mxfp4(std::mt19937& rng) {
    using namespace strata;
    void* s = parity::stream();
    int fails = 0;
    // Verify bucket ladder monotonicity and alignment.
    if (kernels::onednn_woq_m_bucket(1) != 16 || kernels::onednn_woq_m_bucket(16) != 16 ||
        kernels::onednn_woq_m_bucket(17) != 32 || kernels::onednn_woq_m_bucket(37) != 48 ||
        kernels::onednn_woq_m_bucket(64) != 64 || kernels::onednn_woq_m_bucket(137) != 160 ||
        kernels::onednn_woq_m_bucket(300) != 320 || kernels::onednn_woq_m_bucket(1200) != 1280) {
        std::printf("  onednn_woq_m_bucket: unexpected bucket values (FAIL)\n");
        return 1;
    }
    const bool ok_f16 = kernels::onednn_mxfp4_ok(s, false);
    const bool ok_bf16 = kernels::onednn_mxfp4_ok(s, true);
    std::printf("  onednn_mxfp4_ok: f16=%d bf16=%d\n", (int) ok_f16, (int) ok_bf16);
    if (!ok_f16 && !ok_bf16) return 0;

    // Exercise background warm-up + wait before running cases.
    kernels::onednn_mxfp4_warm_async({{false, 0, 640, 2560}, {false, 0, 2560, 640}, {true, 0, 2560, 640}},
                                     {37, 64, 128, 137}, s);
    kernels::onednn_dense_warm_wait();

    struct MCase {
        int type;      // kNativeMxfp4, kNativeMxfp4X4, or -1 for ERNIE direct even_low + scale transpose
        int64_t M, N, K;
        bool a_bf16;
        int out_kind;  // 0=f32, 1=bf16, 2=f16
        int64_t ldy;   // 0 -> N
        bool accumulate;
    };
    const std::vector<MCase> mcases = {
        {kernels::kNativeMxfp4, 64, 640, 2560, false, 0, 0, false},
        {kernels::kNativeMxfp4, 37, 640, 2560, false, 0, 0, false},          // ragged M -> M-bucket 48
        {kernels::kNativeMxfp4X4, 128, 2560, 640, false, 0, 0, false},
        {kernels::kNativeMxfp4X4, 137, 2560, 640, false, 0, 2624, true},    // ragged M -> 160, ldy > N, accumulate
        {kernels::kNativeMxfp4X4, 64, 2560, 640, true, 0, 0, true},         // exact bucket, bf16 act, accumulate
        {kernels::kNativeMxfp4X4, 37, 640, 2560, true, 1, 704, true},       // ragged M, bf16 out, ldy > N, accumulate
        {kernels::kNativeMxfp4X4, 37, 640, 2560, false, 2, 704, true},      // ragged M, f16 out, ldy > N, accumulate
        {-1, 53, 1280, 1024, true, 0, 0, false},                            // ERNIE 5.5 even_low + mxfp4_scales_to_onednn
    };
    std::uniform_real_distribution<float> adist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> ndist(0, 15);
    std::uniform_int_distribution<int> edist(124, 129);
    for (const auto& mc : mcases) {
        if (mc.a_bf16 ? !ok_bf16 : !ok_f16) continue;
        const int64_t ldy = mc.ldy > 0 ? mc.ldy : mc.N;
        const int64_t n_grp = mc.K / 32;
        std::vector<float> hWf((size_t) mc.N * (size_t) mc.K);
        std::vector<uint8_t> hblk, hW_direct, hS_nk;
        const bool is_direct = (mc.type < 0);
        const bool x4 = (mc.type == kernels::kNativeMxfp4X4);
        if (is_direct) {
            hW_direct.resize((size_t) mc.N * (size_t) (mc.K / 2));
            hS_nk.resize((size_t) mc.N * (size_t) n_grp);
            for (int64_t n = 0; n < mc.N; ++n) {
                for (int64_t g = 0; g < n_grp; ++g) {
                    const uint8_t sc = (uint8_t) edist(rng);
                    hS_nk[(size_t) n * (size_t) n_grp + (size_t) g] = sc;
                    const float sf = kernels::mxfp4::e8m0(sc);
                    for (int64_t j = 0; j < 16; ++j) {
                        const uint8_t lo = (uint8_t) ndist(rng), hi = (uint8_t) ndist(rng);
                        hW_direct[(size_t) n * (size_t) (mc.K / 2) + (size_t) g * 16 + (size_t) j] =
                            (uint8_t) (lo | (hi << 4));
                        const int64_t k0 = g * 32 + 2 * j;
                        hWf[(size_t) n * (size_t) mc.K + (size_t) k0] = kernels::mxfp4::kE2M1[lo] * sf;
                        hWf[(size_t) n * (size_t) mc.K + (size_t) (k0 + 1)] = kernels::mxfp4::kE2M1[hi] * sf;
                    }
                }
            }
        } else {
            const int64_t blk_k = x4 ? 128 : 256;
            const int64_t nsub = x4 ? 4 : 8;
            const size_t row_b =
                (size_t) (mc.K / blk_k) * (x4 ? sizeof(kernels::mxfp4::BlockX4) : sizeof(kernels::mxfp4::BlockX8));
            hblk.resize((size_t) mc.N * row_b);
            for (int64_t n = 0; n < mc.N; ++n) {
                uint8_t* row = hblk.data() + (size_t) n * row_b;
                for (int64_t b = 0; b < mc.K / blk_k; ++b) {
                    uint8_t* e_ptr = x4 ? (reinterpret_cast<kernels::mxfp4::BlockX4*>(row) + b)->e
                                        : (reinterpret_cast<kernels::mxfp4::BlockX8*>(row) + b)->e;
                    uint8_t* qs_ptr = x4 ? (reinterpret_cast<kernels::mxfp4::BlockX4*>(row) + b)->qs
                                         : (reinterpret_cast<kernels::mxfp4::BlockX8*>(row) + b)->qs;
                    for (int64_t i = 0; i < nsub; ++i) {
                        const uint8_t sc = (uint8_t) edist(rng);
                        e_ptr[i] = sc;
                        const float sf = kernels::mxfp4::e8m0(sc);
                        for (int64_t j = 0; j < 16; ++j) {
                            const uint8_t lo = (uint8_t) ndist(rng), hi = (uint8_t) ndist(rng);
                            qs_ptr[i * 16 + j] = (uint8_t) (lo | (hi << 4));
                            const int64_t k0 = b * blk_k + i * 32 + j;
                            hWf[(size_t) n * (size_t) mc.K + (size_t) k0] = kernels::mxfp4::kE2M1[lo] * sf;
                            hWf[(size_t) n * (size_t) mc.K + (size_t) (k0 + 16)] = kernels::mxfp4::kE2M1[hi] * sf;
                        }
                    }
                }
            }
        }
        std::vector<uint16_t> hA((size_t) mc.M * (size_t) mc.K);
        std::vector<float> hAf((size_t) mc.M * (size_t) mc.K);
        for (size_t i = 0; i < hA.size(); ++i) {
            const float v = adist(rng);
            if (mc.a_bf16) {
                const uint32_t u = std::bit_cast<uint32_t>(v);
                const uint16_t bf = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                hA[i] = bf;
                hAf[i] = std::bit_cast<float>((uint32_t) bf << 16);
            } else {
                const sycl::half h(v);
                hA[i] = std::bit_cast<uint16_t>(h);
                hAf[i] = (float) h;
            }
        }
        const size_t y_elems = (size_t) mc.M * (size_t) ldy;
        const float init_val = mc.accumulate ? 1.5f : 0.0f;
        const float canary_val = -7.25f;
        parity::Device dev;
        auto* dW = dev.alloc<uint8_t>((size_t) mc.N * (size_t) (mc.K / 2));
        auto* dS = dev.alloc<uint8_t>((size_t) n_grp * (size_t) mc.N);
        auto* dA = dev.alloc<uint16_t>(hA.size());
        parity::copy_in(dA, hA.data(), hA.size());
        if (is_direct) {
            auto* dS_nk = dev.alloc<uint8_t>(hS_nk.size());
            parity::copy_in(dW, hW_direct.data(), hW_direct.size());
            parity::copy_in(dS_nk, hS_nk.data(), hS_nk.size());
            if (!kernels::mxfp4_scales_to_onednn(dS_nk, mc.N, mc.K, dS, s)) {
                std::printf("  onednn_mxfp4 direct %lldx%lldx%lld: scale transpose failed\n", (long long) mc.M,
                            (long long) mc.N, (long long) mc.K);
                ++fails;
                continue;
            }
        } else {
            auto* dblk = dev.alloc<uint8_t>(hblk.size());
            parity::copy_in(dblk, hblk.data(), hblk.size());
            if (!kernels::mxfp4_blocks_to_onednn(mc.type, dblk, mc.N, mc.K, dW, dS, s)) {
                std::printf("  onednn_mxfp4 %lldx%lldx%lld: unpack failed\n", (long long) mc.M, (long long) mc.N,
                            (long long) mc.K);
                ++fails;
                continue;
            }
        }
        void* dY = nullptr;
        std::vector<float> hY32;
        std::vector<uint16_t> hY16;
        if (mc.out_kind == 0) {
            hY32.assign(y_elems, init_val);
            for (int64_t m = 0; m < mc.M; ++m)
                for (int64_t c = mc.N; c < ldy; ++c) hY32[(size_t) m * (size_t) ldy + (size_t) c] = canary_val;
            auto* p = dev.alloc<float>(y_elems);
            parity::copy_in(p, hY32.data(), y_elems);
            dY = p;
        } else {
            const uint16_t iv = mc.out_kind == 1 ? kernels::bf16_from_f32(init_val) : kernels::f16_from_f32(init_val);
            const uint16_t cv =
                mc.out_kind == 1 ? kernels::bf16_from_f32(canary_val) : kernels::f16_from_f32(canary_val);
            hY16.assign(y_elems, iv);
            for (int64_t m = 0; m < mc.M; ++m)
                for (int64_t c = mc.N; c < ldy; ++c) hY16[(size_t) m * (size_t) ldy + (size_t) c] = cv;
            auto* p = dev.alloc<uint16_t>(y_elems);
            parity::copy_in(p, hY16.data(), y_elems);
            dY = p;
        }
        if (!kernels::onednn_mxfp4_gemm(mc.a_bf16, dA, dW, dS, dY, mc.out_kind, mc.M, mc.N, mc.K, ldy, mc.accumulate,
                                        s)) {
            std::printf("  onednn_mxfp4 %lldx%lldx%lld: unexpectedly declined (FAIL)\n", (long long) mc.M,
                        (long long) mc.N, (long long) mc.K);
            ++fails;
            continue;
        }
        parity::sync();
        if (mc.out_kind == 0) parity::copy_out(hY32.data(), static_cast<const float*>(dY), y_elems);
        else parity::copy_out(hY16.data(), static_cast<const uint16_t*>(dY), y_elems);
        auto read_y = [&](int64_t m, int64_t n) -> float {
            const size_t idx = (size_t) m * (size_t) ldy + (size_t) n;
            if (mc.out_kind == 0) return hY32[idx];
            return mc.out_kind == 1 ? kernels::f32_from_bf16(hY16[idx]) : kernels::f32_from_f16(hY16[idx]);
        };
        double max_abs = 0.0;
        const int64_t m_samples[2] = {0, std::max<int64_t>(0, mc.M - 4)};
        for (int sidx = 0; sidx < 2; ++sidx) {
            for (int64_t m = m_samples[sidx]; m < std::min<int64_t>(mc.M, m_samples[sidx] + 4); ++m) {
                for (int64_t n = 0; n < std::min<int64_t>(mc.N, 32); ++n) {
                    double ref = mc.accumulate ? (double) init_val : 0.0;
                    for (int64_t k = 0; k < mc.K; ++k)
                        ref += (double) hAf[(size_t) m * (size_t) mc.K + (size_t) k] *
                               (double) hWf[(size_t) n * (size_t) mc.K + (size_t) k];
                    max_abs = std::max(max_abs, std::fabs((double) read_y(m, n) - ref));
                }
            }
        }
        bool canary_ok = true;
        for (int64_t m = 0; m < mc.M && canary_ok; ++m)
            for (int64_t c = mc.N; c < ldy; ++c)
                if (std::fabs(read_y(m, c) - canary_val) > 1e-3f) canary_ok = false;
        const double tol = mc.out_kind == 1 ? 1.5 : (mc.a_bf16 ? 0.5 : (mc.out_kind == 2 ? 0.2 : 0.05));
        const bool ok = canary_ok && max_abs < tol;
        std::printf("  onednn_mxfp4 %-7s %s out=%d %lldx%lldx%lld ldy=%lld acc=%d: max_abs=%.5f canary=%d (%s)\n",
                    is_direct ? "ERNIE" : (x4 ? "BlockX4" : "BlockX8"), mc.a_bf16 ? "bf16" : "f16", mc.out_kind,
                    (long long) mc.M, (long long) mc.N, (long long) mc.K, (long long) ldy, (int) mc.accumulate, max_abs,
                    (int) canary_ok, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    return fails;
}

int check_onednn_s4_group(std::mt19937& rng) {
    using namespace strata;
    void* s = parity::stream();
    int fails = 0;
    const bool ok128_f16 = kernels::onednn_s4_group_ok(s, 128, false);
    const bool ok128_bf16 = kernels::onednn_s4_group_ok(s, 128, true);
    const bool ok64_f16 = kernels::onednn_s4_group_ok(s, 64, false);
    std::printf("  onednn_s4_group_ok: g128(f16=%d,bf16=%d) g64(f16=%d)\n", (int) ok128_f16, (int) ok128_bf16,
                (int) ok64_f16);
    if (!ok128_f16 && !ok128_bf16 && !ok64_f16) return 0;

    kernels::onednn_s4_group_warm_async(
        {{false, 0, 640, 2560, 128}, {false, 0, 2560, 640, 128}, {false, 0, 2048, 2048, 64}}, {37, 64, 128, 137}, s);
    kernels::onednn_dense_warm_wait();

    struct SCase {
        int type;      // autoround4::kType (g128) or autoround_g64::kType (g64)
        int64_t M, N, K;
        bool a_bf16;
        int out_kind;  // 0=f32, 1=bf16, 2=f16
        int64_t ldy;
        bool accumulate;
    };
    const std::vector<SCase> scases = {
        {kernels::autoround4::kType, 64, 640, 2560, false, 0, 0, false},
        {kernels::autoround4::kType, 37, 640, 2560, false, 0, 0, false},          // ragged M -> 48
        {kernels::autoround4::kType, 128, 2560, 640, false, 0, 0, false},
        {kernels::autoround4::kType, 137, 2560, 640, false, 0, 2624, true},       // ragged M -> 160, ldy > N, acc
        {kernels::autoround4::kType, 64, 2560, 640, true, 0, 0, true},            // bf16 act, exact bucket, acc
        {kernels::autoround4::kType, 37, 640, 2560, true, 1, 704, true},          // ragged M, bf16 out
        {kernels::autoround4::kType, 37, 640, 2560, false, 2, 704, true},         // ragged M, f16 out
        {kernels::autoround_g64::kType, 64, 2048, 2048, false, 0, 0, false},      // g64 exact
        {kernels::autoround_g64::kType, 53, 2048, 2048, false, 0, 2112, true},    // g64 ragged + ldy + acc
    };
    std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.15f);
    std::uniform_int_distribution<int> ndist(0, 15);
    for (const auto& sc : scases) {
        const bool g128 = (sc.type == kernels::autoround4::kType);
        const int64_t grp = g128 ? kernels::autoround4::kGroup : kernels::autoround_g64::kGroup;
        const size_t blk_bytes = g128 ? (size_t) kernels::autoround4::kBlockBytes
                                      : (size_t) kernels::autoround_g64::kBlockBytes;
        const size_t code_bytes = (size_t) (grp / 2);
        if (g128 ? (sc.a_bf16 ? !ok128_bf16 : !ok128_f16) : !ok64_f16) continue;

        const int64_t ldy = sc.ldy > 0 ? sc.ldy : sc.N;
        const int64_t n_grp = sc.K / grp;
        const size_t row_bytes = (size_t) n_grp * blk_bytes;
        std::vector<uint8_t> hblk((size_t) sc.N * row_bytes);
        std::vector<float> hWf((size_t) sc.N * (size_t) sc.K);
        for (int64_t n = 0; n < sc.N; ++n) {
            for (int64_t g = 0; g < n_grp; ++g) {
                uint8_t* blk = hblk.data() + (size_t) n * row_bytes + (size_t) g * blk_bytes;
                const uint16_t s16 = kernels::f16_from_f32(sdist(rng));
                const float sf = kernels::f32_from_f16(s16);
                blk[code_bytes] = (uint8_t) (s16 & 0xFFu);
                blk[code_bytes + 1] = (uint8_t) (s16 >> 8);
                for (size_t j = 0; j < code_bytes; ++j) {
                    const uint8_t lo = (uint8_t) ndist(rng), hi = (uint8_t) ndist(rng);
                    blk[j] = (uint8_t) (lo | (hi << 4));
                    const int64_t k0 = g * grp + (int64_t) (2 * j);
                    hWf[(size_t) n * (size_t) sc.K + (size_t) k0] = (float) ((int) lo - 8) * sf;
                    hWf[(size_t) n * (size_t) sc.K + (size_t) (k0 + 1)] = (float) ((int) hi - 8) * sf;
                }
            }
        }
        std::vector<uint16_t> hA((size_t) sc.M * (size_t) sc.K);
        std::vector<float> hAf((size_t) sc.M * (size_t) sc.K);
        for (size_t i = 0; i < hA.size(); ++i) {
            const float v = adist(rng);
            if (sc.a_bf16) {
                const uint16_t bf = kernels::bf16_from_f32(v);
                hA[i] = bf;
                hAf[i] = kernels::f32_from_bf16(bf);
            } else {
                const uint16_t hf = kernels::f16_from_f32(v);
                hA[i] = hf;
                hAf[i] = kernels::f32_from_f16(hf);
            }
        }
        const size_t y_elems = (size_t) sc.M * (size_t) ldy;
        const float init_val = sc.accumulate ? 1.25f : 0.0f;
        const float canary_val = -5.5f;
        parity::Device dev;
        auto* dblk = dev.alloc<uint8_t>(hblk.size());
        auto* dW = dev.alloc<uint8_t>((size_t) sc.N * (size_t) (sc.K / 2));
        auto* dS = dev.alloc<uint16_t>((size_t) n_grp * (size_t) sc.N);
        auto* dA = dev.alloc<uint16_t>(hA.size());
        parity::copy_in(dblk, hblk.data(), hblk.size());
        parity::copy_in(dA, hA.data(), hA.size());
        if (!kernels::autoround4_blocks_to_onednn(sc.type, dblk, sc.N, sc.K, dW, dS, s)) {
            std::printf("  onednn_s4_group g%lld %lldx%lldx%lld: unpack failed\n", (long long) grp, (long long) sc.M,
                        (long long) sc.N, (long long) sc.K);
            ++fails;
            continue;
        }
        void* dY = nullptr;
        std::vector<float> hY32;
        std::vector<uint16_t> hY16;
        if (sc.out_kind == 0) {
            hY32.assign(y_elems, init_val);
            for (int64_t m = 0; m < sc.M; ++m)
                for (int64_t c = sc.N; c < ldy; ++c) hY32[(size_t) m * (size_t) ldy + (size_t) c] = canary_val;
            auto* p = dev.alloc<float>(y_elems);
            parity::copy_in(p, hY32.data(), y_elems);
            dY = p;
        } else {
            const uint16_t iv = sc.out_kind == 1 ? kernels::bf16_from_f32(init_val) : kernels::f16_from_f32(init_val);
            const uint16_t cv =
                sc.out_kind == 1 ? kernels::bf16_from_f32(canary_val) : kernels::f16_from_f32(canary_val);
            hY16.assign(y_elems, iv);
            for (int64_t m = 0; m < sc.M; ++m)
                for (int64_t c = sc.N; c < ldy; ++c) hY16[(size_t) m * (size_t) ldy + (size_t) c] = cv;
            auto* p = dev.alloc<uint16_t>(y_elems);
            parity::copy_in(p, hY16.data(), y_elems);
            dY = p;
        }
        if (!kernels::onednn_s4_group_gemm(sc.a_bf16, dA, dW, dS, dY, sc.out_kind, sc.M, sc.N, sc.K, ldy, grp,
                                           sc.accumulate, s)) {
            std::printf("  onednn_s4_group g%lld %lldx%lldx%lld: unexpectedly declined (FAIL)\n", (long long) grp,
                        (long long) sc.M, (long long) sc.N, (long long) sc.K);
            ++fails;
            continue;
        }
        parity::sync();
        if (sc.out_kind == 0) parity::copy_out(hY32.data(), static_cast<const float*>(dY), y_elems);
        else parity::copy_out(hY16.data(), static_cast<const uint16_t*>(dY), y_elems);
        auto read_y = [&](int64_t m, int64_t n) -> float {
            const size_t idx = (size_t) m * (size_t) ldy + (size_t) n;
            if (sc.out_kind == 0) return hY32[idx];
            return sc.out_kind == 1 ? kernels::f32_from_bf16(hY16[idx]) : kernels::f32_from_f16(hY16[idx]);
        };
        double max_abs = 0.0;
        const int64_t m_samples[2] = {0, std::max<int64_t>(0, sc.M - 4)};
        for (int sidx = 0; sidx < 2; ++sidx) {
            for (int64_t m = m_samples[sidx]; m < std::min<int64_t>(sc.M, m_samples[sidx] + 4); ++m) {
                for (int64_t n = 0; n < std::min<int64_t>(sc.N, 32); ++n) {
                    double ref = sc.accumulate ? (double) init_val : 0.0;
                    for (int64_t k = 0; k < sc.K; ++k)
                        ref += (double) hAf[(size_t) m * (size_t) sc.K + (size_t) k] *
                               (double) hWf[(size_t) n * (size_t) sc.K + (size_t) k];
                    max_abs = std::max(max_abs, std::fabs((double) read_y(m, n) - ref));
                }
            }
        }
        bool canary_ok = true;
        for (int64_t m = 0; m < sc.M && canary_ok; ++m)
            for (int64_t c = sc.N; c < ldy; ++c)
                if (std::fabs(read_y(m, c) - canary_val) > 1e-3f) canary_ok = false;
        const double tol = sc.out_kind == 1 ? 0.5 : (sc.a_bf16 ? 0.2 : (sc.out_kind == 2 ? 0.1 : 0.02));
        const bool ok = canary_ok && max_abs < tol;
        std::printf("  onednn_s4_group g%-3lld %s out=%d %lldx%lldx%lld ldy=%lld acc=%d: max_abs=%.5f canary=%d (%s)\n",
                    (long long) grp, sc.a_bf16 ? "bf16" : "f16", sc.out_kind, (long long) sc.M, (long long) sc.N,
                    (long long) sc.K, (long long) ldy, (int) sc.accumulate, max_abs, (int) canary_ok,
                    ok ? "ok" : "FAIL");
        fails += !ok;
    }
    return fails;
}

}  // namespace

int main() {
    using namespace strata;
    void* s = parity::stream();
    if (!kernels::i8_gemm_ok(s) || !prefill::Gemm::i8_usable(s)) {
        std::printf("i8_gemm_parity: no int8 product with scaled outputs on this GPU (skipped)\n");
        return 77;
    }
    const std::vector<Case> cases = {
        {64, 3072, 3072, true},     {256, 3072, 3072, false},  {512, 12288, 3072, true},
        {512, 3072, 3072, false, 3200},
        {4115, 3072, 3072, true},   {4115, 16384, 3072, false}, {4115, 3072, 16384, true},  {8230, 3072, 16384, false},
        {1024, 3072, 3072, false},  {2047, 3072, 3072, true},   {2048, 9216, 3072, false},  {4352, 12288, 3072, true},
        {4352, 3072, 12288, false}, {4115, 2048, 2048, true},   {4115, 8192, 2048, false},  {2047, 2048, 8192, true},
        {4115, 2560, 2560, false},  {4115, 10240, 2560, true},  {1024, 2560, 10240, false},
    };
    std::mt19937 rng(7);   // NOLINT(bugprone-random-generator-seed): a fixed seed keeps the inputs reproducible
    int failed = 0;
    for (const Case& c : cases) {
        double worst = 0;
        const int64_t bad = check(c, rng, worst);
        std::printf("  %lld x %lld x %lld%s: %lld out of bound, worst error %.2f of the bound\n", (long long) c.T,
                    (long long) c.N, (long long) c.K, c.bias ? " (bias)" : "", (long long) bad, worst);
        failed += bad != 0;
    }
    failed += check_onednn_mxfp4(rng);
    failed += check_onednn_s4_group(rng);
    std::printf("i8_gemm_parity: %s\n", failed ? "FAILED" : "passed");
    return failed ? 1 : 0;
}
