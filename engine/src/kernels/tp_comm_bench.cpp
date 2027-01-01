// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/tp_comm_bench.cpp - Multi-GPU collective benchmark comparing TpRing (2-GPU), TpComm(HostRing, 2..8 GPUs),
// and TpComm(OneCcl 2022.x, 2..8 GPUs) on real Intel Arc hardware.
//
// Measures:
//   1. In-graph SYCL command_graph decode AllReduce (n = 2048, 4096, 8192, 16384 floats; FP32 & BF16).
//   2. Eager prefill bulk AllReduceBulk (256..2048 tokens x 2560 floats; FP32 & BF16 HostRing vs FP32 oneCCL).
//   3. AllGather and ReduceScatter (prefill-scale tensor slices; HostRing vs oneCCL).
//   4. Uneven MoE Expert Parallel AllToAllV (256 & 512 tokens x top-8 skewed Zipf routing x hidden=2048).
//
// Usage:
//   tp_comm_bench [--nranks K] [--json PATH]
//     --nranks K: benchmark only K distinct GPUs (default: every K in 2..min(avail, 8))
#include "strata/kernels/tp_comm.hpp"
#include "strata/kernels/tp_exchange.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

namespace {

struct BenchRow {
    int nranks = 0;
    std::string op;
    std::string backend;
    std::string dtype;
    size_t elems = 0;
    double mb_per_rank = 0.0;
    double us_per_op = 0.0;
    double gbps_dir = 0.0;
    double ms_96 = 0.0;
};

double bench_graph_allreduce_tpring(const std::vector<int>& devs, size_t n) {
    std::string err;
    k::TpRing ring;
    if (!k::tp_ring_open(ring, n, devs[0], devs[1], err)) return -1.0;
    g::Stream st[2]{};
    float* v[2]{};
    g::Graph* gr[2]{};
    constexpr int X = 80;
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        st[r] = g::stream_create();
        g::alloc_device(&v[r], n * sizeof(float) + 64);
        g::memset(v[r], 0, n * sizeof(float));
        g::begin_capture(st[r]);
        for (int x = 0; x < X; ++x) k::tp_allreduce(v[r], n, r, ring, st[r]);
        g::end_capture(st[r], &gr[r]);
    }
    double best = 1e30;
    for (int rep = 0; rep < 10; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(devs[static_cast<size_t>(r)]);
            g::graph_launch(gr[r], st[r]);
        }
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(devs[static_cast<size_t>(r)]);
            g::stream_sync(st[r]);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 3) best = std::min(best, us);
    }
    const bool fail = k::tp_ring_failed(ring);
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::graph_destroy(gr[r]);
        g::free(v[r]);
        g::stream_destroy(st[r]);
    }
    k::tp_ring_close(ring, devs[0], devs[1]);
    return fail ? -1.0 : best;
}

double bench_graph_allreduce_tpcomm(const std::vector<int>& devs, size_t n) {
    const int nr = static_cast<int>(devs.size());
    k::TpCommConfig cfg;
    cfg.devices = devs;
    cfg.cap_floats = n;
    cfg.backend = k::TpBackend::HostRing;
    cfg.enable_bulk = false;
    k::TpComm comm;
    std::string err;
    if (!comm.open(cfg, err)) return -1.0;

    std::vector<g::Stream> st(static_cast<size_t>(nr), nullptr);
    std::vector<float*> v(static_cast<size_t>(nr), nullptr);
    std::vector<g::Graph*> gr(static_cast<size_t>(nr), nullptr);
    constexpr int X = 80;
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        st[static_cast<size_t>(r)] = g::stream_create();
        g::alloc_device(&v[static_cast<size_t>(r)], n * sizeof(float) + 64);
        g::memset(v[static_cast<size_t>(r)], 0, n * sizeof(float));
        g::begin_capture(st[static_cast<size_t>(r)]);
        for (int x = 0; x < X; ++x) comm.allreduce(v[static_cast<size_t>(r)], n, r, st[static_cast<size_t>(r)]);
        g::end_capture(st[static_cast<size_t>(r)], &gr[static_cast<size_t>(r)]);
    }
    double best = 1e30;
    for (int rep = 0; rep < 10; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(devs[static_cast<size_t>(r)]);
            g::graph_launch(gr[static_cast<size_t>(r)], st[static_cast<size_t>(r)]);
        }
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(devs[static_cast<size_t>(r)]);
            g::stream_sync(st[static_cast<size_t>(r)]);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 3) best = std::min(best, us);
    }
    const bool fail = comm.failed();
    comm.close();
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::graph_destroy(gr[static_cast<size_t>(r)]);
        g::free(v[static_cast<size_t>(r)]);
        g::stream_destroy(st[static_cast<size_t>(r)]);
    }
    return fail ? -1.0 : best;
}

double bench_bulk_allreduce_tpring(const std::vector<int>& devs, size_t n, int bf16) {
    std::string err;
    k::TpRing ring;
    if (!k::tp_ring_open(ring, n, devs[0], devs[1], err) || !k::tp_ring_bulk_prepare(ring, devs[0], devs[1], err))
        return -1.0;
    g::Stream st[2]{};
    float* v[2]{};
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        st[r] = g::stream_create();
        g::alloc_device(&v[r], n * sizeof(float) + 64);
        g::memset(v[r], 0, n * sizeof(float));
    }
    constexpr int X = 32;
    double best = 1e30;
    for (int rep = 0; rep < 6; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int x = 0; x < X; ++x) {
            for (int r = 0; r < 2; ++r) {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                k::tp_allreduce_bulk(v[r], n, r, ring, st[r], bf16);
            }
        }
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(devs[static_cast<size_t>(r)]);
            g::stream_sync(st[r]);
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 2) best = std::min(best, us);
    }
    const bool fail = k::tp_ring_failed(ring);
    for (int r = 0; r < 2; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::free(v[r]);
        g::stream_destroy(st[r]);
    }
    k::tp_ring_close(ring, devs[0], devs[1]);
    return fail ? -1.0 : best;
}

double bench_bulk_allreduce_tpcomm(k::TpComm& comm, const std::vector<int>& devs, const std::vector<g::Stream>& st,
                                   size_t n, int bf16, bool threaded) {
    const int nr = static_cast<int>(devs.size());
    std::vector<float*> v(static_cast<size_t>(nr), nullptr);
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::alloc_device(&v[static_cast<size_t>(r)], n * sizeof(float) + 64);
        g::memset(v[static_cast<size_t>(r)], 0, n * sizeof(float));
    }
    const int X = (n >= 2048u * 2560u) ? 16 : 32;
    double best = 1e30;
    for (int rep = 0; rep < 6; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (threaded) {
            std::vector<std::thread> th;
            for (int r = 0; r < nr; ++r) {
                th.emplace_back([&, r] {
                    const core::OnDevice on(devs[static_cast<size_t>(r)]);
                    for (int x = 0; x < X; ++x)
                        comm.allreduce_bulk(v[static_cast<size_t>(r)], n, r, st[static_cast<size_t>(r)], bf16);
                    g::stream_sync(st[static_cast<size_t>(r)]);
                });
            }
            for (auto& t : th) t.join();
        } else {
            for (int x = 0; x < X; ++x) {
                for (int r = 0; r < nr; ++r) {
                    const core::OnDevice on(devs[static_cast<size_t>(r)]);
                    comm.allreduce_bulk(v[static_cast<size_t>(r)], n, r, st[static_cast<size_t>(r)], bf16);
                }
            }
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                g::stream_sync(st[static_cast<size_t>(r)]);
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 2) best = std::min(best, us);
    }
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::free(v[static_cast<size_t>(r)]);
    }
    return comm.failed() ? -1.0 : best;
}

double bench_allgather_tpcomm(k::TpComm& comm, const std::vector<int>& devs, const std::vector<g::Stream>& st,
                              size_t count) {
    const int nr = static_cast<int>(devs.size());
    std::vector<float*> s(static_cast<size_t>(nr), nullptr), d(static_cast<size_t>(nr), nullptr);
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::alloc_device(&s[static_cast<size_t>(r)], count * sizeof(float) + 64);
        g::alloc_device(&d[static_cast<size_t>(r)], static_cast<size_t>(nr) * count * sizeof(float) + 64);
        g::memset(s[static_cast<size_t>(r)], 0, count * sizeof(float));
    }
    constexpr int X = 20;
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                for (int x = 0; x < X; ++x)
                    comm.allgather(s[static_cast<size_t>(r)], d[static_cast<size_t>(r)], count, r, st[static_cast<size_t>(r)]);
                g::stream_sync(st[static_cast<size_t>(r)]);
            });
        }
        for (auto& t : th) t.join();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 2) best = std::min(best, us);
    }
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::free(s[static_cast<size_t>(r)]);
        g::free(d[static_cast<size_t>(r)]);
    }
    return comm.failed() ? -1.0 : best;
}

double bench_reducescatter_tpcomm(k::TpComm& comm, const std::vector<int>& devs, const std::vector<g::Stream>& st,
                                  size_t recv_count) {
    const int nr = static_cast<int>(devs.size());
    std::vector<float*> s(static_cast<size_t>(nr), nullptr), d(static_cast<size_t>(nr), nullptr);
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::alloc_device(&s[static_cast<size_t>(r)], static_cast<size_t>(nr) * recv_count * sizeof(float) + 64);
        g::alloc_device(&d[static_cast<size_t>(r)], recv_count * sizeof(float) + 64);
        g::memset(s[static_cast<size_t>(r)], 0, static_cast<size_t>(nr) * recv_count * sizeof(float));
    }
    constexpr int X = 20;
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                for (int x = 0; x < X; ++x)
                    comm.reduce_scatter(s[static_cast<size_t>(r)], d[static_cast<size_t>(r)], recv_count, r,
                                        st[static_cast<size_t>(r)]);
                g::stream_sync(st[static_cast<size_t>(r)]);
            });
        }
        for (auto& t : th) t.join();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 2) best = std::min(best, us);
    }
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::free(s[static_cast<size_t>(r)]);
        g::free(d[static_cast<size_t>(r)]);
    }
    return comm.failed() ? -1.0 : best;
}

// Simulates MoE Expert-Parallel AllToAllV: `tokens` per rank, top-k=8 routed with skewed Zipf weights across nr ranks.
double bench_alltoallv_tpcomm(k::TpComm& comm, const std::vector<int>& devs, const std::vector<g::Stream>& st,
                              size_t tokens_per_rank, size_t hidden, size_t& avg_send_elems) {
    const int nr = static_cast<int>(devs.size());
    constexpr size_t topk = 8;
    const size_t total_dispatches = tokens_per_rank * topk;
    // Zipf-like skew: rank 0 gets ~1.5x hot experts, rank nr-1 gets fewer
    std::vector<double> w(static_cast<size_t>(nr), 1.0);
    double wsum = 0.0;
    for (int d = 0; d < nr; ++d) {
        w[static_cast<size_t>(d)] = 1.0 / std::pow(static_cast<double>(d + 1), 0.45);
        wsum += w[static_cast<size_t>(d)];
    }
    std::vector<std::vector<size_t>> sc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
    std::vector<std::vector<size_t>> rc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
    for (int s = 0; s < nr; ++s) {
        size_t rem = total_dispatches;
        for (int d = 0; d < nr; ++d) {
            const size_t tok = (d + 1 == nr) ? rem : static_cast<size_t>(std::llround(total_dispatches * w[static_cast<size_t>(d)] / wsum));
            const size_t clamped = std::min(rem, tok);
            rem -= clamped;
            sc[static_cast<size_t>(s)][static_cast<size_t>(d)] = clamped * hidden;
            rc[static_cast<size_t>(d)][static_cast<size_t>(s)] = clamped * hidden;
        }
    }
    avg_send_elems = total_dispatches * hidden;
    std::vector<float*> sbuf(static_cast<size_t>(nr), nullptr), rbuf(static_cast<size_t>(nr), nullptr);
    for (int r = 0; r < nr; ++r) {
        const auto plan = k::compute_alltoall_plan(nr, sc[static_cast<size_t>(r)].data(), rc[static_cast<size_t>(r)].data());
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::alloc_device(&sbuf[static_cast<size_t>(r)], std::max<size_t>(1, plan.total_send) * sizeof(float) + 64);
        g::alloc_device(&rbuf[static_cast<size_t>(r)], std::max<size_t>(1, plan.total_recv) * sizeof(float) + 64);
        if (plan.total_send > 0) g::memset(sbuf[static_cast<size_t>(r)], 0, plan.total_send * sizeof(float));
    }
    constexpr int X = 20;
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                for (int x = 0; x < X; ++x)
                    comm.alltoallv(sbuf[static_cast<size_t>(r)], sc[static_cast<size_t>(r)].data(),
                                   rbuf[static_cast<size_t>(r)], rc[static_cast<size_t>(r)].data(), r,
                                   st[static_cast<size_t>(r)]);
                g::stream_sync(st[static_cast<size_t>(r)]);
            });
        }
        for (auto& t : th) t.join();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / X;
        if (rep >= 2) best = std::min(best, us);
    }
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::free(sbuf[static_cast<size_t>(r)]);
        g::free(rbuf[static_cast<size_t>(r)]);
    }
    return comm.failed() ? -1.0 : best;
}

void print_row(const BenchRow& r) {
    std::printf("  [nr=%d] %-16s %-10s %-4s n=%-8zu (%6.2f MB/rank): %8.1f us/op | %6.2f GB/s | %7.2f ms (x96)\n",
                r.nranks, r.op.c_str(), r.backend.c_str(), r.dtype.c_str(), r.elems, r.mb_per_rank, r.us_per_op,
                r.gbps_dir, r.ms_96);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int only_nranks = 0;
    std::string json_path;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--nranks") == 0 && i + 1 < argc) only_nranks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    }
    const int avail = core::Runtime::count();
    if (avail < 2) {
        std::printf("tp_comm_bench: need >= 2 GPUs, found %d (skipped)\n", avail);
        return 77;
    }
    std::printf("tp_comm_bench: %d GPU(s) visible:\n", avail);
    for (int d = 0; d < avail; ++d) {
        const auto info = core::device_info(d);
        std::printf("  gpu %d: %s (pci=%s, ip=0x%08x/%s, vram=%.1f GiB)\n", d, info.name.c_str(), info.pci.c_str(),
                    info.ip_version, core::xe_gen_name(info.xe_gen),
                    static_cast<double>(info.total_bytes) / 1073741824.0);
    }
    int ccl_ver = 0;
    std::string ccl_why;
    const bool ccl_avail = k::oneccl_runtime_available(&ccl_ver, &ccl_why);
    std::printf("oneCCL runtime: %s (ver=%d%s%s)\n", ccl_avail ? "available" : "unavailable", ccl_ver,
                ccl_why.empty() ? "" : ", ", ccl_why.c_str());

    std::vector<int> rank_counts;
    if (only_nranks >= 2) {
        if (only_nranks > avail) {
            std::printf("tp_comm_bench: requested --nranks %d > avail %d\n", only_nranks, avail);
            return 1;
        }
        rank_counts.push_back(only_nranks);
    } else {
        for (int nr = 2; nr <= std::min(avail, k::kTpCommMaxRanks); ++nr) rank_counts.push_back(nr);
    }

    std::vector<BenchRow> rows;
    auto record = [&](int nr, const char* op, const char* backend, const char* dtype, size_t elems, double bytes_rank,
                      double us) {
        if (us <= 0.0) return;
        BenchRow r;
        r.nranks = nr;
        r.op = op;
        r.backend = backend;
        r.dtype = dtype;
        r.elems = elems;
        r.mb_per_rank = bytes_rank / 1e6;
        r.us_per_op = us;
        r.gbps_dir = (bytes_rank / us) / 1e3;
        r.ms_96 = us * 96.0 / 1e3;
        print_row(r);
        rows.push_back(std::move(r));
    };

    for (int nr : rank_counts) {
        std::vector<int> devs(static_cast<size_t>(nr));
        std::iota(devs.begin(), devs.end(), 0);
        std::printf("\n=== N = %d distinct Arc GPUs ===\n", nr);

        // 1. In-graph decode AllReduce (command_graph replay)
        std::printf("-- Decode in-graph AllReduce (command_graph replay) --\n");
        for (size_t n : {static_cast<size_t>(2048), static_cast<size_t>(4096), static_cast<size_t>(8192),
                         static_cast<size_t>(16384)}) {
            if (nr == 2) {
                const double us = bench_graph_allreduce_tpring(devs, n);
                record(nr, "graph_allreduce", "TpRing", "FP32", n, static_cast<double>(n) * 4.0, us);
            }
            const double us = bench_graph_allreduce_tpcomm(devs, n);
            record(nr, "graph_allreduce", "HostRing", "FP32", n, static_cast<double>(n) * 4.0, us);
        }

        // 2. Eager prefill bulk AllReduce + AllGather + ReduceScatter + MoE EP AllToAllV
        constexpr size_t n_embd = 2560;
        const size_t max_bulk = 2048u * n_embd;   // 5,242,880 floats = 20.97 MB
        std::vector<k::TpBackend> backends = {k::TpBackend::HostRing};
        if (ccl_avail) backends.push_back(k::TpBackend::OneCcl);

        std::printf("-- Prefill bulk AllReduce (T x 2560) --\n");
        if (nr == 2) {
            for (size_t toks : {static_cast<size_t>(256), static_cast<size_t>(512), static_cast<size_t>(1024),
                                static_cast<size_t>(2048)}) {
                const size_t n = toks * n_embd;
                record(nr, "bulk_allreduce", "TpRing", "FP32", n, static_cast<double>(n) * 4.0,
                       bench_bulk_allreduce_tpring(devs, n, 0));
                record(nr, "bulk_allreduce", "TpRing", "BF16", n, static_cast<double>(n) * 2.0,
                       bench_bulk_allreduce_tpring(devs, n, 1));
            }
        }

        for (k::TpBackend bk : backends) {
            k::TpCommConfig cfg;
            cfg.devices = devs;
            cfg.cap_floats = max_bulk;
            cfg.backend = bk;
            cfg.enable_bulk = true;
            k::TpComm comm;
            std::string err;
            if (!comm.open(cfg, err)) {
                std::printf("  [nr=%d %s] open failed: %s\n", nr, k::tp_backend_name(bk), err.c_str());
                continue;
            }
            const char* bname = (bk == k::TpBackend::OneCcl) ? "oneCCL" : "HostRing";
            std::vector<g::Stream> st(static_cast<size_t>(nr), nullptr);
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                st[static_cast<size_t>(r)] = g::stream_create();
            }

            const bool threaded = (bk == k::TpBackend::OneCcl);
            for (size_t toks : {static_cast<size_t>(256), static_cast<size_t>(512), static_cast<size_t>(1024),
                                static_cast<size_t>(2048)}) {
                const size_t n = toks * n_embd;
                record(nr, "bulk_allreduce", bname, "FP32", n, static_cast<double>(n) * 4.0,
                       bench_bulk_allreduce_tpcomm(comm, devs, st, n, 0, threaded));
                if (bk == k::TpBackend::HostRing) {
                    record(nr, "bulk_allreduce", bname, "BF16", n, static_cast<double>(n) * 2.0,
                           bench_bulk_allreduce_tpcomm(comm, devs, st, n, 1, false));
                }
            }

            // AllGather & ReduceScatter
            for (size_t total_toks : {static_cast<size_t>(512), static_cast<size_t>(1024)}) {
                const size_t cnt = (total_toks * n_embd) / static_cast<size_t>(nr);
                record(nr, "allgather", bname, "FP32", cnt, static_cast<double>(cnt) * 4.0,
                       bench_allgather_tpcomm(comm, devs, st, cnt));
                record(nr, "reduce_scatter", bname, "FP32", cnt, static_cast<double>(cnt) * 4.0,
                       bench_reducescatter_tpcomm(comm, devs, st, cnt));
            }

            // MoE Expert Parallel uneven AllToAllV (Zipf top-8 routing, hidden=2048)
            for (size_t ep_toks : {static_cast<size_t>(64), static_cast<size_t>(256)}) {
                size_t send_el = 0;
                const double us = bench_alltoallv_tpcomm(comm, devs, st, ep_toks, 2048, send_el);
                record(nr, "moe_alltoallv", bname, "FP32", send_el, static_cast<double>(send_el) * 4.0, us);
            }

            comm.close();
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(devs[static_cast<size_t>(r)]);
                g::stream_destroy(st[static_cast<size_t>(r)]);
            }
        }
    }

    if (!json_path.empty()) {
        std::ofstream f(json_path);
        f << "{\n  \"avail_gpus\": " << avail << ",\n  \"oneccl_available\": " << (ccl_avail ? "true" : "false")
          << ",\n  \"oneccl_version\": " << ccl_ver << ",\n  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            f << "    {\"nranks\": " << r.nranks << ", \"op\": \"" << r.op << "\", \"backend\": \"" << r.backend
              << "\", \"dtype\": \"" << r.dtype << "\", \"elems\": " << r.elems << ", \"mb_per_rank\": " << r.mb_per_rank
              << ", \"us_per_op\": " << r.us_per_op << ", \"gbps_dir\": " << r.gbps_dir << ", \"ms_96\": " << r.ms_96
              << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        f << "  ]\n}\n";
        std::printf("\nWrote JSON results to %s\n", json_path.c_str());
    }
    return 0;
}
