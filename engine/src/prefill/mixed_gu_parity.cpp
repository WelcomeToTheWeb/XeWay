// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/mixed_gu_parity.cpp - the prompt's products of a layer whose gate and up experts are of different types
// (llama-quantize's _M files: Q4_K gate, Q6_K up), on synthetic ggml-quantized weights.  No model.
//
//   mixed_gu_parity GATE+UP/DOWN[@HxFF] ...   (ggml's type names, e.g. q4_K+q6_K/q6_K@2048x512)
//
// Three experts of 5, 40 and 1 rows: the int8 products (mmq::act_type, run_gu) with the experts read in place, gathered
// one at a time and gathered together, the three the same bits; their output against the float reference; and the FP16
// path's dequantized weights against ggml's to_float, every value.  The activations' buffer starts as NaNs, so sums
// nobody wrote (a type that reads them beside one that does not) show.
#include "../kernels/parity_device.hpp"

#include "ggml.h"
#include "strata/core/runtime.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace par = strata::parity;
namespace mmq = strata::prefill::mmq;
namespace cpu = strata::kernels::cpu;

namespace {
int type_of(const std::string& n) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t)
        if (ggml_get_type_traits((ggml_type) t)->type_name && n == ggml_get_type_traits((ggml_type) t)->type_name) return t;
    return -1;
}

double rel(const std::vector<float>& a, const std::vector<float>& ref) {
    double d = 0, n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += ((double) a[i] - ref[i]) * ((double) a[i] - ref[i]);
        n += (double) ref[i] * ref[i];
    }
    return std::sqrt(d / std::max(n, 1e-300));
}

template<class T> T* up(const std::vector<T>& v) {
    auto* p = static_cast<T*>(par::alloc_bytes(v.size() * sizeof(T)));
    par::copy_bytes_in(p, v.data(), v.size() * sizeof(T));
    return p;
}

int check(const std::string& arg) {
    int64_t H = 2048, FF = 512;
    const size_t at = arg.find('@'), plus = arg.find('+'), slash = arg.find('/');
    if (at != std::string::npos && std::sscanf(arg.c_str() + at, "@%ldx%ld", &H, &FF) != 2) return 2;
    if (plus == std::string::npos || slash == std::string::npos || plus > slash) return 2;
    const int gt = type_of(arg.substr(0, plus)), ut = type_of(arg.substr(plus + 1, slash - plus - 1));
    const int dt = type_of(arg.substr(slash + 1, at == std::string::npos ? at : at - slash - 1));
    cpu::NativeFmt f;
    std::string err;
    if (gt < 0 || ut < 0 || dt < 0 || !cpu::native_fmt(gt, dt, H, FF, f, err, ut)) {
        std::printf("%s: not a layer's types (%s)\n", arg.c_str(), err.c_str());
        return 2;
    }
    void* s = nullptr;   // the device's own in-order queue
    constexpr int NE = 3;
    const std::vector<int32_t> bounds = {0, 5, 45, 46};
    const int64_t R = bounds[NE];
    std::mt19937 rng(7);
    std::normal_distribution<float> nw(0.f, 0.05f), nx(0.f, 1.f);
    const std::vector<float> imatrix((size_t) std::max(H, FF), 1.0f);
    // the experts: blobs as a pack's, and their weights as ggml reads them
    std::vector<std::vector<uint8_t>> blob(NE, std::vector<uint8_t>(f.bytes));
    std::vector<std::vector<float>> G(NE), U(NE), D(NE);
    for (int e = 0; e < NE; ++e) {
        const auto part = [&](int t, size_t off, int64_t rows, int64_t cols, std::vector<float>& out) {
            std::vector<float> w((size_t) (rows * cols));
            for (auto& v : w) v = nw(rng);
            uint8_t* dst = blob[(size_t) e].data() + off;
            ggml_quantize_chunk((ggml_type) t, w.data(), dst, 0, rows, cols,
                                ggml_quantize_requires_imatrix((ggml_type) t) ? imatrix.data() : nullptr);
            out.resize(w.size());
            const size_t rb = ggml_row_size((ggml_type) t, cols);
            for (int64_t r = 0; r < rows; ++r)
                ggml_get_type_traits((ggml_type) t)->to_float(dst + (size_t) r * rb, out.data() + r * cols, cols);
        };
        part(gt, 0, FF, H, G[(size_t) e]);
        part(ut, f.up_off, FF, H, U[(size_t) e]);
        part(dt, f.down_off, H, FF, D[(size_t) e]);
    }
    std::vector<float> x((size_t) (R * H)), ref((size_t) (R * H));
    for (auto& v : x) v = nx(rng);
    for (int e = 0; e < NE; ++e)
        for (int64_t r = bounds[(size_t) e]; r < bounds[(size_t) e + 1]; ++r) {
            std::vector<double> h((size_t) FF);
            const auto dot = [&](const std::vector<float>& w, int64_t row) {
                double a = 0;
                for (int64_t i = 0; i < H; ++i) a += (double) w[(size_t) (row * H + i)] * x[(size_t) (r * H + i)];
                return a;
            };
            for (int64_t k = 0; k < FF; ++k) {
                const double g = dot(G[(size_t) e], k);
                h[(size_t) k] = g / (1.0 + std::exp(-g)) * dot(U[(size_t) e], k);
            }
            for (int64_t o = 0; o < H; ++o) {
                double a = 0;
                for (int64_t k = 0; k < FF; ++k) a += (double) D[(size_t) e][(size_t) (o * FF + k)] * h[(size_t) k];
                ref[(size_t) (r * H + o)] = (float) a;
            }
        }
    int failures = 0;
    // the FP16 path's weights: gate and up rows interleaved, then down
    {
        auto* d_gu = static_cast<uint16_t*>(par::alloc_bytes((size_t) (2 * FF * H) * 2));
        auto* d_d = static_cast<uint16_t*>(par::alloc_bytes((size_t) (FF * H) * 2));
        const uint8_t* b = up(blob[0]);
        for (int fused = 0; fused < 2; ++fused) {
            if (fused) strata::kernels::iq_dequant_expert_f16(gt, b, b + f.up_off, FF, H, d_gu, dt, b + f.down_off, d_d, s, ut);
            else strata::kernels::iq_dequant_gu_f16(gt, b, b + f.up_off, FF, H, d_gu, s, ut);
            par::sync();
            std::vector<uint16_t> got((size_t) (2 * FF * H));
            par::copy_bytes_out(got.data(), d_gu, got.size() * 2);
            size_t bad = 0;
            for (int64_t r = 0; r < FF; ++r)
                for (int64_t i = 0; i < H; ++i) {
                    bad += got[(size_t) (2 * r * H + i)] != ggml_fp32_to_fp16(G[0][(size_t) (r * H + i)]);
                    bad += got[(size_t) ((2 * r + 1) * H + i)] != ggml_fp32_to_fp16(U[0][(size_t) (r * H + i)]);
                }
            std::printf("  %-28s FP16 weights (%s): %zu of %zu values differ from ggml's  %s\n", arg.c_str(),
                        fused ? "expert" : "gate/up", bad, got.size(), bad ? "*** FAIL ***" : "ok");
            failures += bad != 0;
        }
    }
    if (!mmq::supported(gt) || !mmq::supported(ut) || !mmq::supported(dt) || !(mmq::built() || mmq::built_dp4a())) {
        std::printf("  %-28s no int8 products here\n", arg.c_str());
        return failures;
    }
    // the int8 products
    const size_t gub = mmq::gu_bytes(f), db = mmq::matrix_bytes(dt, H, FF);
    std::vector<const uint8_t*> tab;
    for (const auto& b : blob) tab.push_back(up(b));
    const auto* wtab = reinterpret_cast<const uint8_t* const*>(up(tab));
    std::vector<int32_t> ident((size_t) R);
    for (size_t i = 0; i < ident.size(); ++i) ident[i] = (int32_t) i;
    const int32_t *d_bounds = up(bounds), *d_ident = up(ident);
    const float* dx = up(x);
    auto* xq = static_cast<uint8_t*>(par::alloc_bytes(2 * mmq::q8_bytes(R, H)));
    auto* hq = static_cast<uint8_t*>(par::alloc_bytes(2 * mmq::q8_bytes(R, FF)));
    auto* gu = static_cast<float*>(par::alloc_bytes((size_t) (R * 2 * FF) * 4));
    auto* hh = static_cast<float*>(par::alloc_bytes((size_t) (R * FF) * 4));
    auto* dn = static_cast<float*>(par::alloc_bytes((size_t) (R * H) * 4));
    auto* grp_gu = static_cast<uint8_t*>(par::alloc_bytes(NE * gub));
    auto* grp_d = static_cast<uint8_t*>(par::alloc_bytes(NE * db));
    mmq::Context ctx;
    std::vector<float> first;
    const char* forms[] = {"in place", "gathered", "gathered together"};
    for (int form = 0; form < 3; ++form) {
        const std::vector<uint8_t> junk(2 * mmq::q8_bytes(R, H), 0xff);
        par::copy_bytes_in(xq, junk.data(), junk.size());
        mmq::quantize(dx, nullptr, xq, mmq::act_type(f), H, H, R, s);
        if (form == 1)
            for (int e = 0; e < NE; ++e)
                mmq::gather_native(tab[(size_t) e], f.up_off, tab[(size_t) e] + f.up_off, gub - f.up_off,
                                   tab[(size_t) e] + f.down_off, db, grp_gu + (size_t) e * gub, grp_d + (size_t) e * db, s);
        if (form == 2) {
            mmq::GatherGroup gg;
            for (int e = 0; e < NE; ++e) gg.blob[e] = tab[(size_t) e];
            gg.n = NE;
            if (!mmq::gather_native_group(gg, f.up_off, gub - f.up_off, f.down_off, db, grp_gu, gub, grp_d, db, s)) {
                std::printf("  %-28s not 16-byte aligned: gathered one at a time\n", arg.c_str());
                continue;
            }
        }
        mmq::Product a;
        a.type = gt; a.w_rows = 2 * FF; a.w_cols = H; a.expert_bytes = gub; a.n = NE; a.xq = xq; a.bounds = d_bounds;
        a.ids = d_ident; a.total_rows = R; a.max_rows = 40; a.rows = R; a.dst = gu; a.ld_dst = 2 * FF;
        if (form == 0) a.wtab = wtab;
        else a.w = grp_gu;
        mmq::run_gu(ctx, a, f, s);
        mmq::swiglu(gu, hh, R, FF, false, s);
        mmq::quantize(hh, nullptr, hq, dt, FF, FF, R, s);
        mmq::Product b;
        b.type = dt; b.w_rows = H; b.w_cols = FF; b.expert_bytes = db; b.n = NE; b.xq = hq; b.bounds = d_bounds;
        b.ids = d_ident; b.total_rows = R; b.max_rows = 40; b.rows = R; b.dst = dn; b.ld_dst = H;
        if (form == 0) { b.wtab = wtab; b.woff = f.down_off; }
        else b.w = grp_d;
        ctx.run(b, s);
        par::sync();
        std::vector<float> got((size_t) (R * H));
        par::copy_bytes_out(got.data(), dn, got.size() * 4);
        if (form == 0) first = got;
        const double r = rel(got, ref);
        const bool same = std::memcmp(first.data(), got.data(), got.size() * 4) == 0, ok = r < 3e-2 && same;
        std::printf("  %-28s int8 products, %s: rel %.2e%s  %s\n", arg.c_str(), forms[form], r,
                    same ? "" : ", other bits than in place", ok ? "ok" : "*** FAIL ***");
        failures += !ok;
    }
    return failures;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: mixed_gu_parity GATE+UP/DOWN[@HxFF] ...\n"); return 2; }
    ggml_init_params p{1 << 20, nullptr, true};   // the FP16 tables
    ggml_free(ggml_init(p));
    int failures = 0;
    for (int i = 1; i < argc; ++i) failures += check(argv[i]);
    std::printf("mixed_gu_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
