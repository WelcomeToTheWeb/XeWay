// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// nc_select_bench: NemoChonk's decode-window indexer top-k (nc_topk_rows) on one GPU - synthetic scores, no model.
// Times the call at 1K-131K cells for 1 and 3 rows (a verify window's consecutive positions) and checks the
// selection against a CPU reference of the exact contract: the scores as unsigned keys in the floats' order, the
// keys above the threshold plus the lowest cells at it while the budget lasts, the output ascending by cell, and
// sel[0] = -1 when a row's causal count fits in top.
//
//   nc_select_bench self-test
//     runs the CPU reference's edge-case checks without opening a GPU.
//   ONEAPI_DEVICE_SELECTOR=level_zero:2 nc_select_bench [iters=200]
//   ONEAPI_DEVICE_SELECTOR=level_zero:2 nc_select_bench scores [iters=100] [ID=128] [T=3]
//     the scores mode times nc_index_scores at the same cell ladder (IH=4, T=3 by default) and prints FNV-1a hashes
//     of the whole scores buffer and its top-k selections, so two runs (default against NC_IDX_SLM=1) compare bit-for-bit.
//     ID need not be a multiple of the kernel's 32-wide slices.  NC_SCORES_OUT=PREFIX also writes PREFIX.CELLS.f32.
//   ONEAPI_DEVICE_SELECTOR=level_zero:2 nc_select_bench scatter
//     compares gather and scatter quantization byte for byte on shuffled route maps, and checks invalid routes and
//     slots.
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "ggml.h"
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

// Keep the oracle's edge cases executable without a GPU.  The GPU benchmark below uses this same reference.
static int reference_self_test() {
    int failures = 0;
    auto check = [&](const char* name, const std::vector<float>& row, int64_t n, int top,
                     const std::vector<int32_t>& expected) {
        std::vector<int32_t> got((size_t) top, -2);
        topk_ref(row.data(), n, top, got.data());
        const size_t count = n <= top ? 1 : (size_t) top;
        bool ok = true;
        for (size_t j = 0; j < count; ++j) ok = ok && got[j] == expected[j];
        std::printf("  %-42s %s\n", name, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    };
    check("causal row fits in top", {0.25f, -1.0f}, 2, 2, {-1});
    check("threshold ties take the lowest cells", {5.0f, 1.0f, 5.0f, 5.0f, 0.0f}, 5, 2, {0, 2});
    check("output is ascending by cell", {1.0f, 3.0f, 3.0f, 2.0f, 0.0f}, 5, 3, {1, 2, 3});
    check("negative scores retain float order", {-4.0f, -1.0f, -3.0f, -2.0f}, 4, 2, {1, 3});
    std::printf("nc_select_reference: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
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

// the scores mode: nc_index_scores timed at the cell ladder, with hashes of the scores and their top-k selections
static int scores_mode(int iters, int ID, int T) {
    const int IH = 4, top = 2048;
    if (ID <= 0 || iters <= 0 || T <= 0) {
        std::printf("nc_select_bench scores: positive iters, ID and T required\n");
        return 2;
    }
    const int64_t ld = 131072;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    g::Stream st = g::stream_create();
    std::vector<float> iq((size_t) T * IH * ID), iw((size_t) T * IH), sc((size_t) T * ld, 0.0f);
    std::vector<int32_t> sel((size_t) T * top);
    for (auto& x : iq) x = nd(rng);
    for (auto& x : iw) x = nd(rng);
    float *d_iq = nullptr, *d_iw = nullptr, *d_sc = nullptr;
    uint16_t* d_ik = nullptr;
    int32_t* d_sel = nullptr;
    g::alloc_device(&d_iq, iq.size() * 4);
    g::alloc_device(&d_iw, iw.size() * 4);
    g::alloc_device(&d_sc, sc.size() * 4);
    g::alloc_device(&d_ik, (size_t) 131072 * ID * 2);
    g::alloc_device(&d_sel, sel.size() * 4);
    g::copy(d_iq, iq.data(), iq.size() * 4);
    g::copy(d_iw, iw.data(), iw.size() * 4);
    std::printf("cells  scores us/call  hash             sel_hash\n");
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
        std::fill(sel.begin(), sel.end(), 0);
        g::copy(d_sel, sel.data(), sel.size() * 4);
        k::nc_topk_rows(d_sc, d_sel, T, pos0, ld, top, st);
        g::stream_sync(st);
        g::copy(sel.data(), d_sel, sel.size() * 4);
        if (const char* prefix = std::getenv("NC_SCORES_OUT")) {
            const std::string path = std::string(prefix) + "." + std::to_string((long long) cells) + ".f32";
            std::FILE* f = std::fopen(path.c_str(), "wb");
            if (f == nullptr || std::fwrite(sc.data(), 4, sc.size(), f) != sc.size()) {
                std::fprintf(stderr, "nc_select_bench scores: cannot write %s\n", path.c_str());
                if (f != nullptr) std::fclose(f);
                return 1;
            }
            std::fclose(f);
        }
        std::printf("%6lld %14.1f  %016llx  %016llx\n", (long long) cells, us,
                    (unsigned long long) fnv1a(sc.data(), sc.size() * 4),
                    (unsigned long long) fnv1a(sel.data(), sel.size() * 4));
    }
    return 0;
}

// The scatter A/B uses the same route inverse as moe_route_lists: entry[grouped] is the original t*K+k assignment,
// rows[grouped] is its token, and slot[original] is the grouped destination.  Invalid routes own no row (-1).
static int scatter_mode() {
    constexpr int T = 3, K = 2, cols = 256, rows = T * K;
    const size_t bytes = k::nc_mmq_act_bytes(rows, cols);
    std::mt19937 rng(19);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * cols);
    for (auto& v : x) v = nd(rng);
    g::Stream st = g::stream_create();
    float* d_x = nullptr;
    int32_t *d_rows = nullptr, *d_slot = nullptr;
    uint8_t *d_gather = nullptr, *d_scatter = nullptr;
    g::alloc_device(&d_x, x.size() * sizeof(float));
    g::alloc_device(&d_rows, rows * sizeof(int32_t));
    g::alloc_device(&d_slot, rows * sizeof(int32_t));
    g::alloc_device(&d_gather, bytes);
    g::alloc_device(&d_scatter, bytes);
    g::copy(d_x, x.data(), x.size() * sizeof(float));
    const std::vector<uint8_t> zeros(bytes, 0);
    int failures = 0, types_run = 0;
    for (int type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        if (!k::nc_mmq_type_ok(type)) continue;
        ++types_run;
        bool ok = true;
        for (int trial = 0; trial < 8; ++trial) {
            std::vector<int32_t> entry(rows), route_rows(rows), slot(rows);
            for (int i = 0; i < rows; ++i) entry[(size_t) i] = i;
            std::shuffle(entry.begin(), entry.end(), rng);
            for (int grouped = 0; grouped < rows; ++grouped) {
                route_rows[(size_t) grouped] = entry[(size_t) grouped] / K;
                slot[(size_t) entry[(size_t) grouped]] = grouped;
            }
            g::copy(d_rows, route_rows.data(), route_rows.size() * sizeof(int32_t));
            g::copy(d_slot, slot.data(), slot.size() * sizeof(int32_t));
            g::copy(d_gather, zeros.data(), bytes);   // unwritten sum rows stay identical too
            g::copy(d_scatter, zeros.data(), bytes);
            k::nc_mmq_quantize(type, d_x, d_rows, d_gather, cols, rows, st);
            k::nc_mmq_quantize_scatter(type, d_x, d_slot, d_scatter, cols, T, K, st);
            g::stream_sync(st);
            std::vector<uint8_t> gather(bytes), scatter(bytes);
            g::copy(gather.data(), d_gather, bytes);
            g::copy(scatter.data(), d_scatter, bytes);
            if (std::memcmp(gather.data(), scatter.data(), bytes) != 0) {
                std::printf("nc_mmq_scatter: MISMATCH type=%d trial=%d\n", type, trial);
                ok = false;
            }
        }
        std::printf("nc_mmq_scatter type=%d: %s (8 permutations, %zu bytes)\n", type, ok ? "ok" : "MISMATCH", bytes);
        failures += ok ? 0 : 1;
    }
    if (types_run == 0) {
        std::printf("nc_mmq_scatter: no supported test type\n");
        return 1;
    }

    // The route builder itself must normalize every invalid assignment to -1, including IDs outside [0, E).
    {
        constexpr int E = 4;
        const int32_t idx[rows] = {0, -1, 2, 7, 1, -3};
        const int32_t want_bounds[E + 1] = {0, 1, 2, 3, 3};
        const int32_t want_slot[rows] = {0, -1, 2, -1, 1, -1};
        const int32_t want_rows[3] = {0, 2, 1};
        int32_t *d_idx = nullptr, *d_bounds = nullptr, *d_rrows = nullptr, *d_cursor = nullptr;
        g::alloc_device(&d_idx, sizeof(idx));
        g::alloc_device(&d_bounds, (E + 1) * sizeof(int32_t));
        g::alloc_device(&d_rrows, rows * sizeof(int32_t));
        g::alloc_device(&d_cursor, E * sizeof(int32_t));
        g::copy(d_idx, idx, sizeof(idx));
        k::moe_route_lists(d_idx, nullptr, T, K, E, d_bounds, d_rrows, nullptr, d_cursor, st, d_slot);
        g::stream_sync(st);
        int32_t bounds[E + 1], slot[rows], route_rows[rows];
        g::copy(bounds, d_bounds, sizeof(bounds));
        g::copy(slot, d_slot, sizeof(slot));
        g::copy(route_rows, d_rrows, sizeof(route_rows));
        const bool ok = std::memcmp(bounds, want_bounds, sizeof(bounds)) == 0 &&
                        std::memcmp(slot, want_slot, sizeof(slot)) == 0 &&
                        std::memcmp(route_rows, want_rows, sizeof(want_rows)) == 0;
        std::printf("nc_mmq_scatter invalid routes: %s\n", ok ? "ok" : "MISMATCH");
        failures += ok ? 0 : 1;
    }

    // No invalid slot may write row 0, another valid row, or outside the activation allocation.
    {
        constexpr size_t guard = 256;
        const std::vector<int32_t> invalid(rows, -1);
        const std::vector<uint8_t> sentinel(bytes + 2 * guard, 0xa5);
        uint8_t* d_canary = nullptr;
        g::alloc_device(&d_canary, sentinel.size());
        g::copy(d_slot, invalid.data(), invalid.size() * sizeof(int32_t));
        g::copy(d_canary, sentinel.data(), sentinel.size());
        k::nc_mmq_quantize_scatter(GGML_TYPE_Q8_0, d_x, d_slot, d_canary + guard, cols, T, K, st);
        g::stream_sync(st);
        std::vector<uint8_t> got(sentinel.size());
        g::copy(got.data(), d_canary, got.size());
        const bool ok = got == sentinel;
        std::printf("nc_mmq_scatter invalid-slot canary: %s\n", ok ? "ok" : "CORRUPTED");
        failures += ok ? 0 : 1;
    }
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "self-test") return reference_self_test();
    if (strata::core::Runtime::count() < 1) {
        std::printf("nc_select_bench: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "scatter") return scatter_mode();
    if (argc > 1 && std::string(argv[1]) == "scores")
        return scores_mode(argc > 2 ? std::atoi(argv[2]) : 100, argc > 3 ? std::atoi(argv[3]) : 128,
                           argc > 4 ? std::atoi(argv[4]) : 3);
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
    int failures = 0;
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
            failures += bad;
        }
    }
    return failures ? 1 : 0;
}
