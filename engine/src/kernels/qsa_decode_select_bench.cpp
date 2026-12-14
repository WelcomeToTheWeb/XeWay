// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// qsa_decode_select_bench: the decode window's QSA indexer at long context on one GPU - qsa_block_scores_rows (one
// launch for the window's rows) and qsa_block_topk (a work-group a row) timed apart, per call, for 1-4 rows at
// 32K-192K cells (synthetic keys and queries, no model).
//
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 qsa_decode_select_bench [iters=200]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;

int main(int argc, char** argv) {
    if (strata::core::Runtime::count() < 1) { std::printf("qsa_decode_select_bench: no GPU\n"); return 77; }
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t ID = s.idx_dim, IQ = s.idx_n_head;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    g::Stream st = g::stream_create();
    std::printf("cells  rows  scores_rows us  topk us  (per call; %d iterations)\n", iters);
    for (int64_t cells : {32768, 65536, 98304, 131072, 196608}) {
        const int64_t mb = cells / s.idx_block + 2;
        std::vector<float> pooled((size_t) mb * ID), dead((size_t) ID), q((size_t) 8 * IQ * ID);
        for (auto& x : pooled) x = nd(rng);
        for (auto& x : dead) x = nd(rng);
        for (auto& x : q) x = nd(rng);
        float *d_pool = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_sc = nullptr;
        int32_t *d_st = nullptr, *d_ids = nullptr;
        g::alloc_device(&d_pool, pooled.size() * 4);
        g::alloc_device(&d_dead, dead.size() * 4);
        g::alloc_device(&d_q, q.size() * 4);
        g::alloc_device(&d_sc, (size_t) 8 * mb * 4);
        g::alloc_device(&d_st, (size_t) 8 * k::kStepCount * 4);
        g::alloc_device(&d_ids, (size_t) 8 * cap * 4);
        g::copy(d_pool, pooled.data(), pooled.size() * 4);
        g::copy(d_dead, dead.data(), dead.size() * 4);
        g::copy(d_q, q.data(), q.size() * 4);
        for (int rows : {1, 2, 3, 4}) {
            std::vector<int32_t> steps((size_t) rows * k::kStepCount);
            for (int r = 0; r < rows; ++r) {   // consecutive positions, as a window's rows
                const int64_t pos = cells - rows + r, n_kv = pos + 1;
                int32_t* p = steps.data() + (size_t) r * k::kStepCount;
                p[k::kStepPos] = (int32_t) pos;
                p[k::kStepNKv] = (int32_t) n_kv;
                p[k::kStepNBid] = (int32_t) (n_kv / s.idx_block);
                p[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
            }
            g::copy(d_st, steps.data(), steps.size() * 4);
            auto timed = [&](auto&& f) {
                for (int i = 0; i < 10; ++i) f();
                g::stream_sync(st);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) f();
                g::stream_sync(st);
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
            };
            const double us_sc = timed([&] { k::qsa_block_scores_rows(d_pool, d_dead, d_q, d_st, rows, mb, s, d_sc, st); });
            const double us_tk = timed([&] { k::qsa_block_topk(d_sc, d_st, rows, mb, cap, s, d_ids, st); });
            // the ids against the reference top-k's, row by row over each row's width
            std::vector<int32_t> got((size_t) rows * cap), ref((size_t) rows * cap);
            g::copy(got.data(), d_ids, got.size() * 4);
            k::qsa_block_topk_ref(d_sc, d_st, rows, mb, cap, s, d_ids, st);
            g::stream_sync(st);
            g::copy(ref.data(), d_ids, ref.size() * 4);
            for (int r = 0; r < rows; ++r) {
                const int64_t w = steps[(size_t) r * k::kStepCount + k::kStepWidth];
                for (int64_t j = 0; j < w; ++j)
                    if (got[(size_t) r * cap + j] != ref[(size_t) r * cap + j]) {
                        std::printf("MISMATCH: %lld cells, row %d, id %lld: %d against the reference's %d\n",
                                    (long long) cells, r, (long long) j, got[(size_t) r * cap + j],
                                    ref[(size_t) r * cap + j]);
                        return 1;
                    }
            }
            std::printf("%6lld  %4d  %14.1f  %7.1f\n", (long long) cells, rows, us_sc, us_tk);
        }
        for (void* p : {(void*) d_pool, (void*) d_dead, (void*) d_q, (void*) d_sc, (void*) d_st, (void*) d_ids}) g::free(p);
    }
    return 0;
}
