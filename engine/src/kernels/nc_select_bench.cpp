// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// nc_select_bench: NemoChonk's decode-window indexer top-k (nc_topk_rows) on one GPU - synthetic scores, no model.
// Times the call at 1K-131K cells for 1 and 3 rows (a verify window's consecutive positions) and checks the
// selection against a CPU reference of the exact contract: the scores as unsigned keys in the floats' order, the
// keys above the threshold plus the lowest cells at it while the budget lasts, the output ascending by cell, and
// sel[0] = -1 when a row's causal count fits in top.
//
//   ONEAPI_DEVICE_SELECTOR=level_zero:2 nc_select_bench [iters=200]
//   ONEAPI_DEVICE_SELECTOR=level_zero:2 nc_select_bench scores [iters=100]
//     the scores mode times nc_index_scores at the same cell ladder (IH=4, ID=128, T=3) and prints an FNV-1a hash
//     of the whole scores buffer, so two runs (default against NC_IDX_PAIR=0) compare bit-for-bit.
#include "strata/kernels/nemochonk.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;

// the CPU reference of nc_topk_rows' contract
static void topk_ref(const float* row, int64_t n, int top, int32_t* out) {
    if (n <= top) {
        out[0] = -1;
        return;
    }
    auto key = [&](int64_t c) {
        uint32_t u;
        std::memcpy(&u, row + c, 4);
        return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
    };
    std::vector<int64_t> idx((size_t) n);
    for (int64_t c = 0; c < n; ++c) idx[(size_t) c] = c;
    std::sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
        const uint32_t ka = key(a), kb = key(b);
        return ka != kb ? ka > kb : a < b;
    });
    idx.resize((size_t) top);
    std::sort(idx.begin(), idx.end());
    for (int j = 0; j < top; ++j) out[j] = (int32_t) idx[(size_t) j];
}

static uint64_t fnv1a(const void* data, size_t bytes) {
    const unsigned char* p = static_cast<const unsigned char*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// the scores mode: nc_index_scores timed at the cell ladder, with a hash of the whole output buffer
static int scores_mode(int iters) {
    const int IH = 4, ID = 128, T = 3;
    const int64_t ld = 131072;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    g::Stream st = g::stream_create();
    std::vector<float> iq((size_t) T * IH * ID), iw((size_t) T * IH), sc((size_t) T * ld, 0.0f);
    for (auto& x : iq) x = nd(rng);
    for (auto& x : iw) x = nd(rng);
    float *d_iq = nullptr, *d_iw = nullptr, *d_sc = nullptr;
    uint16_t* d_ik = nullptr;
    g::alloc_device(&d_iq, iq.size() * 4);
    g::alloc_device(&d_iw, iw.size() * 4);
    g::alloc_device(&d_sc, sc.size() * 4);
    g::alloc_device(&d_ik, (size_t) 131072 * ID * 2);
    g::copy(d_iq, iq.data(), iq.size() * 4);
    g::copy(d_iw, iw.data(), iw.size() * 4);
    std::printf("cells  scores us/call  hash\n");
    for (int64_t cells : {8192, 32768, 65536, 131072}) {
        std::vector<sycl::half> ikh((size_t) cells * ID);
        for (auto& x : ikh) x = sycl::half(nd(rng));
        g::copy(d_ik, ikh.data(), ikh.size() * 2);
        g::copy(d_sc, sc.data(), sc.size() * 4);   // zeroed: the hash covers the unwritten tail too
        const int64_t pos0 = cells - T;
        auto call = [&] { k::nc_index_scores(d_iq, d_iw, d_ik, d_sc, T, pos0, ld, IH, ID, st); };
        for (int i = 0; i < 10; ++i) call();
        g::stream_sync(st);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) call();
        g::stream_sync(st);
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        g::copy(sc.data(), d_sc, sc.size() * 4);
        std::printf("%6lld %14.1f  %016llx\n", (long long) cells, us,
                    (unsigned long long) fnv1a(sc.data(), sc.size() * 4));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (strata::core::Runtime::count() < 1) {
        std::printf("nc_select_bench: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "scores")
        return scores_mode(argc > 2 ? std::atoi(argv[2]) : 100);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int top = 2048;
    const int64_t ld = 131072;   // the scores row stride, as the engine's cells
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    g::Stream st = g::stream_create();
    float* d_sc = nullptr;
    int32_t* d_sel = nullptr;
    g::alloc_device(&d_sc, (size_t) 8 * ld * 4);
    g::alloc_device(&d_sel, (size_t) 8 * top * 4);
    std::printf("cells  rows  topk us/call  per-row us  check\n");
    for (int64_t cells : {1024, 8192, 32768, 65536, 131072}) {
        for (int rows : {1, 3}) {
            if (cells < rows) continue;
            // rows at consecutive positions, as a verify window's: row t sees n = pos0 + t + 1 cells
            std::vector<float> sc((size_t) rows * ld);
            for (auto& x : sc) x = nd(rng);
            for (int i = 0; i < 64; ++i)   // exact ties, as repeated text produces
                sc[(size_t) ((i * 977) % (int64_t) sc.size())] = sc[(size_t) ((i * 31) % (int64_t) sc.size())];
            g::copy(d_sc, sc.data(), sc.size() * 4);
            const int64_t pos0 = cells - rows;
            auto call = [&] { k::nc_topk_rows(d_sc, d_sel, rows, pos0, ld, top, st); };
            for (int i = 0; i < 10; ++i) call();
            g::stream_sync(st);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) call();
            g::stream_sync(st);
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            std::vector<int32_t> got((size_t) rows * top);
            g::copy(got.data(), d_sel, got.size() * 4);
            int bad = 0;
            for (int t = 0; t < rows; ++t) {
                const int64_t n = pos0 + t + 1;
                std::vector<int32_t> ref((size_t) top);
                topk_ref(sc.data() + (size_t) t * ld, n, top, ref.data());
                const int64_t cmp = n <= top ? 1 : top;   // only sel[0] is defined when the row fits
                for (int64_t j = 0; j < cmp; ++j)
                    if (got[(size_t) t * top + j] != ref[(size_t) j]) {
                        if (bad++ < 3)
                            std::printf("MISMATCH cells=%lld row=%d j=%lld: %d vs ref %d\n", (long long) cells, t,
                                        (long long) j, got[(size_t) t * top + j], ref[(size_t) j]);
                    }
            }
            std::printf("%6lld %5d %12.1f %11.1f  %s\n", (long long) cells, rows, us, us / rows,
                        bad ? "MISMATCH" : "ok");
        }
    }
    return 0;
}
