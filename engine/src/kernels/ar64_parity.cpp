// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// src/kernels/ar64_parity.cpp - synthetic checks for the AutoRoundG64Rot128 dense kernels:
//   * CPU row-to-float and Q8_0 row products;
//   * GPU native_mmvq (1, 3, 8, 16 columns);
//   * GPU NemoChonk MMQ prompt product (nc_mmq_quantize + nc_mmq_grouped);
//   * the H128 activation rotation against an explicit host Hadamard.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/autoround_g64.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "parity_device.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace P = strata::parity;

int g_fail = 0;
void report(const std::string& what, bool ok) {
    std::printf("  %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::vector<uint8_t> make_weights(int rows, int cols, std::mt19937& rng) {
    const int groups = cols / K::autoround_g64::kGroup;
    std::vector<uint8_t> w((size_t) rows * groups * K::autoround_g64::kBlockBytes);
    for (size_t i = 0; i < w.size(); i += K::autoround_g64::kBlockBytes) {
        for (int j = 0; j < 32; ++j) w[i + j] = (uint8_t) (rng() & 0xFF);
        // a fixed finite fp16 scale (0x2200 ~ 0.015625), little-endian
        w[i + 32] = 0x00;
        w[i + 33] = 0x22;
    }
    return w;
}

std::vector<float> dequant_rows(const std::vector<uint8_t>& w, int rows, int cols) {
    std::vector<float> out((size_t) rows * cols);
    const size_t rb = K::autoround_g64::row_bytes(cols);
    for (int r = 0; r < rows; ++r)
        if (!K::cpu::native_row_to_float(K::autoround_g64::kType, w.data() + (size_t) r * rb,
                                         out.data() + (size_t) r * cols, cols))
            throw std::runtime_error("native_row_to_float failed for AutoRoundG64");
    return out;
}

// iq_mmq_quantize's activation layout: int8 codes [rows, cols], f32 scales [rows, cols/32], f32 sums.
std::vector<float> dequant_mmq_act(const std::vector<uint8_t>& q, int rows, int cols) {
    std::vector<float> x((size_t) rows * cols);
    const int8_t* codes = reinterpret_cast<const int8_t*>(q.data());
    const float* scales = reinterpret_cast<const float*>(q.data() + (size_t) rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 32; ++b) {
            const float s = scales[(size_t) r * (cols / 32) + (size_t) b];
            for (int j = 0; j < 32; ++j)
                x[(size_t) r * cols + (size_t) b * 32 + (size_t) j] =
                    s * (float) codes[(size_t) r * cols + (size_t) b * 32 + (size_t) j];
        }
    return x;
}

double rel_error(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9;
        num += std::fabs((double) got[i] - (double) want[i]);
        den += std::fabs((double) want[i]);
    }
    return num / (den + 1e-300);
}

void host_hadamard128(float* v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
    constexpr float s = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void check_cpu() {
    std::mt19937 rng(12345);
    const int rows = 9, cols = 256;
    const auto w = make_weights(rows, cols, rng);
    const auto wf = dequant_rows(w, rows, cols);
    std::vector<uint8_t> q((size_t) rows * (cols / 32) * 34);
    std::vector<float> x((size_t) cols);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    K::cpu::native_vec_quant(K::autoround_g64::kType, x.data(), q.data(), cols);
    // decode the Q8_0 activation and compare the CPU row product to double
    std::vector<float> xq(cols);
    for (int b = 0; b < cols / 32; ++b) {
        const uint16_t sh = (uint16_t) (q[(size_t) b * 34] | ((uint16_t) q[(size_t) b * 34 + 1] << 8));
        const float s = strata::fp16_to_fp32(sh);
        for (int j = 0; j < 32; ++j)
            xq[(size_t) b * 32 + j] = s * (float) (int8_t) q[(size_t) b * 34 + 2 + j];
    }
    std::vector<float> y((size_t) rows, 0.0f);
    const void* acts[1] = {q.data()};
    float* outs[1] = {y.data()};
    K::cpu::native_vec_rows_multi(K::autoround_g64::kType, w.data(), K::autoround_g64::row_bytes(cols),
                                  cols, 0, rows, acts, 1, outs);
    std::vector<float> want((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        double ref = 0;
        for (int c = 0; c < cols; ++c) ref += (double) wf[(size_t) r * cols + c] * xq[c];
        want[(size_t) r] = (float) ref;
    }
    report("CPU native_vec_rows_multi AutoRoundG64 vs double", rel_error(y, want) < 1e-5);
}

void check_gpu(P::Device& dev) {
    std::mt19937 rng(67890);
    const int rows = 17, cols = 256;
    const auto w = make_weights(rows, cols, rng);
    const auto wf = dequant_rows(w, rows, cols);
    const uint8_t* dw = dev.upload(w);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int ncols = 16;
    std::vector<float> x((size_t) ncols * cols);
    for (float& v : x) v = nd(rng);
    const float* dx = dev.upload(x);
    uint8_t* dxq = dev.alloc<uint8_t>((size_t) ncols * (cols / 32) * 36);
    float* dy = dev.alloc<float>((size_t) ncols * rows);
    for (int nc : {1, 3, 8, 16}) {
        K::quantize_q8_1(dx, dxq, cols, nc, K::Q81Rule::Decode, P::stream());
        K::native_mmvq(K::autoround_g64::kType, dw, dxq, dy, cols, rows, nc, P::stream());
        P::sync();
        std::vector<uint8_t> q((size_t) nc * (cols / 32) * 36);
        P::copy_out(q.data(), dxq, q.size());
        std::vector<float> got((size_t) nc * rows);
        P::copy_out(got.data(), dy, got.size());
        // dequantize q8_1 (fp16 d, fp16 sum, 32 int8) and dot with the exact AutoRound weights
        std::vector<float> xq((size_t) nc * cols);
        for (size_t b = 0; b < (size_t) nc * cols / 32; ++b) {
            const uint16_t sh = (uint16_t) (q[b * 36] | ((uint16_t) q[b * 36 + 1] << 8));
            const float s = strata::fp16_to_fp32(sh);
            for (int j = 0; j < 32; ++j)
                xq[(b * 32 + (size_t) j)] = s * (float) (int8_t) q[b * 36 + 4 + (size_t) j];
        }
        std::vector<float> want((size_t) nc * rows);
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < rows; ++r) {
                double ref = 0;
                for (int i = 0; i < cols; ++i)
                    ref += (double) wf[(size_t) r * cols + i] * xq[(size_t) c * cols + i];
                want[(size_t) c * rows + r] = (float) ref;
            }
        report("MMVQ AutoRoundG64 " + std::to_string(nc) + " columns vs double", rel_error(got, want) < 1e-5);
    }

    // NemoChonk MMQ prompt product: 12 rows > the 8-row decode window (T=12), one matrix.
    const int T = 12;
    std::vector<float> xm((size_t) T * cols);
    for (float& v : xm) v = nd(rng);
    const float* dxm = dev.upload(xm);
    const size_t act_bytes = K::nc_mmq_act_bytes(T, cols);
    uint8_t* xqm = dev.alloc<uint8_t>(act_bytes);
    int32_t* dio = dev.alloc<int32_t>((size_t) T);
    std::vector<int32_t> io((size_t) T);
    for (int i = 0; i < T; ++i) io[(size_t) i] = i;
    P::copy_in(dio, io.data(), io.size() * 4);
    // bounds: the pair at offset 2*T is {0, T}
    std::vector<int32_t> pb((size_t) (2 * (T + 1)), 0);
    for (int r = 0; r <= T; ++r) {
        pb[(size_t) (2 * r)] = 0;
        pb[(size_t) (2 * r + 1)] = r;
    }
    int32_t* dpb = dev.alloc<int32_t>(pb.size());
    P::copy_in(dpb, pb.data(), pb.size() * 4);
    float* dym = dev.alloc<float>((size_t) T * rows);
    K::nc_mmq_quantize(K::autoround_g64::kType, dxm, nullptr, xqm, cols, T, P::stream());
    K::nc_mmq_grouped(K::autoround_g64::kType, dw, 0, rows, cols, 1, xqm, T, dpb + 2 * T, T, dio, dym,
                      P::stream());
    P::sync();
    std::vector<uint8_t> qm(act_bytes);
    P::copy_out(qm.data(), xqm, act_bytes);
    std::vector<float> gotm((size_t) T * rows);
    P::copy_out(gotm.data(), dym, gotm.size());
    const auto xq = dequant_mmq_act(qm, T, cols);
    std::vector<float> wantm((size_t) T * rows);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int i = 0; i < cols; ++i)
                ref += (double) wf[(size_t) r * cols + i] * xq[(size_t) t * cols + (size_t) i];
            wantm[(size_t) t * rows + r] = (float) ref;
        }
    report("MMQ AutoRoundG64 T=12 vs double", rel_error(gotm, wantm) < 1e-5);

    // H128 rotation kernel against the explicit host Sylvester Hadamard.
    const int W = 256, R = 3;
    std::vector<float> hx((size_t) R * W);
    for (float& v : hx) v = nd(rng);
    const float* dhx = dev.upload(hx);
    float* dhy = dev.alloc<float>(hx.size());
    K::hadamard_rows(dhx, dhy, R, W, 128, nullptr, P::stream());
    P::sync();
    std::vector<float> hy(hx.size());
    P::copy_out(hy.data(), dhy, hy.size());
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < W; b += 128) host_hadamard128(&hx[(size_t) r * W + (size_t) b]);
    report("hadamard_rows block 128 vs host H128", rel_error(hy, hx) < 1e-5);
}

}  // namespace

int main() try {
    check_cpu();
    P::Device dev;
    check_gpu(dev);
    std::printf("ar64_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "ar64_parity: %s\n", e.what());
    return 1;
}
