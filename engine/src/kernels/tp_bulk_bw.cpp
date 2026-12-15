// SPDX-FileCopyrightText: 2026 MistVVK and the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// tp_bulk_bw - the prompt path's `tp_allreduce_bulk` at the prefill chunk's sizes: one exchange carries a
// layer-half's `bo`, T x n_embd floats (FP32 4 B a float; BF16 halves the link's bytes).  X = a chunk's worth of
// exchanges (96: every layer's mixer and MoE half) queued back to back on both GPUs, timed per exchange after a
// warm-up; reports the per-direction line rate (each GPU moves n * 4 bytes each way every exchange).  The small
// sizes (rows of 2048 floats) are bound by one host thread queueing both GPUs (~15 us an exchange), not by the link:
// xe/tp_exchange.cpp's header quotes the in-graph rates for those.  B70 pair, card 1 on PCIe 4.0 x4 (2026-12-15):
// 3.2 GB/s per direction from 2.6 MB up, FP32 and BF16 alike - 313 / 157 ms per 1,024-token chunk.  Run it with
// the engine stopped and LD_LIBRARY_PATH=<release>/engine/lib.
// One GPU, or a pair whose kernels do not see the host memory: skipped (exit 77).
#include "strata/kernels/tp_exchange.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

int main(int argc, char** argv) {
    if (core::Runtime::count() < 2) {
        std::printf("tp_bulk_bw: one GPU, skipped\n");
        return 77;
    }
    const int dev[2] = {0, 1};
    const size_t n_embd = 2560;              // the compiled geometry's flash-next width
    // rows of 2048 floats calibrate against tp_exchange.cpp's header; then 256..2048 tokens of `bo`
    std::vector<size_t> sizes = {2048, 8192, 256 * n_embd, 512 * n_embd, 1024 * n_embd, 2048 * n_embd};
    if (argc > 1) {                          // optional: only these token counts of n_embd
        sizes.clear();
        for (int i = 1; i < argc; ++i) sizes.push_back((size_t) std::stoul(argv[i]) * n_embd);
    }
    for (const size_t n : sizes) {
        std::string err;
        k::TpRing ring;
        if (!k::tp_ring_open(ring, n, dev[0], dev[1], err) || !k::tp_ring_bulk_prepare(ring, dev[0], dev[1], err)) {
            std::printf("tp_bulk_bw: n %zu: %s, skipped\n", n, err.c_str());
            continue;
        }
        g::Stream st[2];
        float* v[2];
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            st[c] = g::stream_create();
            g::alloc_device(&v[c], n * 4 + 64);
            float* vc = v[c];
            const float fillv = c ? 2.0f / 3.0f : 1.0f / 3.0f;
            core::Runtime::get().stream(st[c]).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vc[i] = fillv; });
        }
        for (const int bf16 : {0, 1}) {
            const int X = 96, warm = 8, rounds = 3;
            double best = 1e30;
            bool failed = false;
            for (int r = 0; r < warm + rounds; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int x = 0; x < X; ++x)
                    for (int c = 0; c < 2; ++c) {
                        const core::OnDevice on(dev[c]);
                        k::tp_allreduce_bulk(v[c], n, c, ring, st[c], bf16);
                    }
                for (int c = 0; c < 2; ++c) {
                    const core::OnDevice on(dev[c]);
                    g::stream_sync(st[c]);
                }
                const double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0).count() / X;
                if (r >= warm) best = std::min(best, us);
                if (k::tp_ring_failed(ring)) { failed = true; break; }
            }
            if (failed) { std::printf("n %zu %s: the ring failed\n", n, bf16 ? "BF16" : "FP32"); break; }
            const double bytes_dir = (double) n * (bf16 ? 2.0 : 4.0);   // per GPU, per direction, per exchange
            std::printf("%s n %zu (%.2f MB a GPU a direction): %8.1f us an exchange, %6.2f GB/s per direction, "
                        "%7.2f ms for 96 (a chunk's worth)\n",
                        bf16 ? "BF16" : "FP32", n, bytes_dir / 1e6, best, bytes_dir / best / 1e3, best * 96 / 1e3);
            k::tp_ring_reset(ring, dev[0], dev[1]);
            ring.host_k[0] = ring.host_k[1] = 0;
        }
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice on(dev[c]);
            g::free(v[c]);
            g::stream_destroy(st[c]);
        }
        k::tp_ring_close(ring, dev[0], dev[1]);
    }
    return 0;
}
