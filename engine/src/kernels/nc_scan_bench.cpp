// SPDX-License-Identifier: LGPL-3.0-or-later
//
// nc_scan_bench: NemoChonk's gated delta product on synthetic rows, with hashes of the state, output and optional
// per-token snapshots.  Run once with the default kernel and once with NC_SCAN_SHARE=1; the hashes and optional
// NC_SCAN_OUT files must match at every width.  Widths through 16 must stay on the original scan even when
// the experiment is enabled.
//
//   ONEAPI_DEVICE_SELECTOR=level_zero:0 nc_scan_bench [iters=10]
//   NC_SCAN_SHARE=1 NC_SCAN_OUT=/tmp/scan-pair ONEAPI_DEVICE_SELECTOR=level_zero:0 nc_scan_bench [iters=10]
#include "strata/kernels/nemochonk.hpp"
#include "strata/core/gpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;

static uint64_t fnv1a(const void* data, size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static bool write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const bool ok = bytes == 0 || std::fwrite(data, 1, bytes, f) == bytes;
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 10;
    if (iters <= 0) {
        std::fprintf(stderr, "nc_scan_bench: positive iters required\n");
        return 2;
    }
    constexpr int H = 24, D = 128, V = 64, R = 3;
    constexpr int64_t QW = (int64_t) H * D, KW = QW * R;
    constexpr int64_t C = QW + KW + (int64_t) R * H * V;
    constexpr int64_t HVD = (int64_t) H * V * D;
    constexpr int64_t max_t = 1024, snap_t = 17;
    const float scale = 1.0f / std::sqrt((float) D);
    g::Stream st = g::stream_create();
    if (st == nullptr) {
        std::fprintf(stderr, "nc_scan_bench: no stream: %s\n", g::last_error());
        return 1;
    }
    float *d_state = nullptr, *d_mixed = nullptr, *d_beta = nullptr, *d_g = nullptr, *d_o = nullptr, *d_snap = nullptr;
    const size_t state_bytes = (size_t) HVD * 4, mixed_bytes = (size_t) max_t * C * 4;
    const size_t beta_bytes = (size_t) max_t * H * R * 4, g_bytes = (size_t) max_t * H * 4;
    const size_t out_bytes = (size_t) max_t * H * V * 4, snap_bytes = (size_t) snap_t * HVD * 4;
    if (!g::alloc_device(&d_state, state_bytes) || !g::alloc_device(&d_mixed, mixed_bytes) ||
        !g::alloc_device(&d_beta, beta_bytes) || !g::alloc_device(&d_g, g_bytes) ||
        !g::alloc_device(&d_o, out_bytes) || !g::alloc_device(&d_snap, snap_bytes)) {
        std::fprintf(stderr, "nc_scan_bench: allocation failed: %s\n", g::last_error());
        return 1;
    }
    std::vector<float> state0((size_t) HVD), state((size_t) HVD), mixed((size_t) max_t * C),
        beta((size_t) max_t * H * R), g((size_t) max_t * H), out((size_t) max_t * H * V),
        snap((size_t) snap_t * HVD);
    const char* prefix = std::getenv("NC_SCAN_OUT");
    std::printf("T  us/call  state_hash       out_hash         snap_hash\n");
    for (int64_t T : {1, 3, 8, 16, 17, 64, 256, 1024}) {
        std::mt19937 rng(123 + (unsigned) T);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (auto& x : state0) x = nd(rng) * 0.1f;
        for (int64_t i = 0; i < T * C; ++i) mixed[(size_t) i] = nd(rng);
        for (int64_t i = 0; i < T * H * R; ++i) beta[(size_t) i] = ud(rng);
        for (int64_t i = 0; i < T * H; ++i) g[(size_t) i] = -ud(rng) * 2.0f;
        std::fill(out.begin(), out.end(), 12345.0f);
        std::fill(snap.begin(), snap.end(), 54321.0f);
        const bool with_snap = T <= snap_t;
        if (!g::copy(d_state, state0.data(), state_bytes) ||
            !g::copy(d_mixed, mixed.data(), (size_t) T * C * 4) ||
            !g::copy(d_beta, beta.data(), (size_t) T * H * R * 4) ||
            !g::copy(d_g, g.data(), (size_t) T * H * 4) ||
            !g::copy(d_o, out.data(), (size_t) T * H * V * 4) ||
            (with_snap && !g::copy(d_snap, snap.data(), (size_t) T * HVD * 4))) {
            std::fprintf(stderr, "nc_scan_bench: input copy failed: %s\n", g::last_error());
            return 1;
        }
        auto call = [&] {
            k::nc_gdp_scan(d_state, d_mixed, d_beta, d_g, d_o, T, C, H, D, V, R, scale, st,
                           with_snap ? d_snap : nullptr);
        };
        call();
        if (!g::stream_sync(st) || !g::copy(state.data(), d_state, state_bytes) ||
            !g::copy(out.data(), d_o, (size_t) T * H * V * 4) ||
            (with_snap && !g::copy(snap.data(), d_snap, (size_t) T * HVD * 4))) {
            std::fprintf(stderr, "nc_scan_bench: output copy failed: %s\n", g::last_error());
            return 1;
        }
        const uint64_t state_hash = fnv1a(state.data(), state_bytes);
        const uint64_t out_hash = fnv1a(out.data(), (size_t) T * H * V * 4);
        const uint64_t snap_hash = with_snap ? fnv1a(snap.data(), (size_t) T * HVD * 4) : 0;
        if (prefix != nullptr) {
            const std::string base = std::string(prefix) + "." + std::to_string((long long) T);
            if (!write_bytes(base + ".state.f32", state.data(), state_bytes) ||
                !write_bytes(base + ".out.f32", out.data(), (size_t) T * H * V * 4) ||
                (with_snap && !write_bytes(base + ".snap.f32", snap.data(), (size_t) T * HVD * 4))) {
                std::fprintf(stderr, "nc_scan_bench: cannot write %s\n", base.c_str());
                return 1;
            }
        }
        if (!g::copy(d_state, state0.data(), state_bytes)) return 1;
        call();
        if (!g::stream_sync(st) || !g::copy(d_state, state0.data(), state_bytes)) return 1;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) call();
        if (!g::stream_sync(st)) {
            std::fprintf(stderr, "nc_scan_bench: kernel failed: %s\n", g::last_error());
            return 1;
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        std::printf("%4lld %8.1f  %016llx  %016llx  %016llx\n", (long long) T, us,
                    (unsigned long long) state_hash, (unsigned long long) out_hash, (unsigned long long) snap_hash);
    }
    g::stream_destroy(st);
    return 0;
}
