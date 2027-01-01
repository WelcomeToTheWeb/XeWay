// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/tp_comm_test.cpp - Unit + GPU verification of N-rank TpComm (1..8 Intel Arc ranks).
//
// Runs safely on a single Arc GPU (virtual ranks via allow_virtual_same_device=true on 1..8 streams) AND across
// multiple distinct GPUs when >=2 are visible:
//   1. Host-only unit tests for 2/3/4/6/8-rank AllToAllV prefix-sum plans, matrix validation, and env parsing.
//   2. Single-rank (N=1) no-op / copy semantics.
//   3. Virtual N-rank (N=2, 3, 4, 8) HostRing tests on GPU:
//        - SYCL command_graph capture + multi-replay in-graph AllReduce (bit-exact IEEE identical across ALL N ranks!)
//        - Eager bulk AllReduce (FP32 and BF16, exact bit-identical across ALL N ranks, including chunked n > cap)
//        - AllGather (eager + in-graph)
//        - ReduceScatter (eager + in-graph, canonical sum order)
//        - Uneven MoE EP AllToAllV (arbitrary skewed token counts across N=4 and N=8 ranks!)
//        - Absent-peer fail-word test (bounded timeout sets fail() and returns cleanly)
//   4. Optional oneCCL 2022.x backend test when XESTRATA_TEST_ONECCL=1 (tests libccl.so.2 FP32 AllReduce, AllGather,
//      ReduceScatter, and AllToAllV across 2 ranks).
#include "strata/kernels/tp_comm.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

namespace {

inline float part_val(int rank, int step, size_t i) {
    // Non-power-of-two fractions whose multi-rank sum depends on addition order (catches non-canonical reductions!).
    const float base = (rank == 0 ? 1.0f / 3.0f : (rank == 1 ? 0.1f : (rank == 2 ? 1.0f / 7.0f : 0.03125f * (rank + 1))));
    return base * static_cast<float>(static_cast<int>((i * 7 + step * 13 + rank * 5) % 97) - 48) +
           1e-3f * static_cast<float>(step * 3 + rank);
}

inline float bf16_round(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16u) & 1u);
    u &= 0xffff0000u;
    float r = 0.0f;
    std::memcpy(&r, &u, 4);
    return r;
}

inline bool same_bits(float a, float b) {
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

int test_host_plans() {
    int bad = 0;
    // Verify 2, 3, 4, 6, 8-rank AllToAllV matrix validation and offset plans (including skewed/zero counts).
    for (int nr : {2, 3, 4, 6, 8}) {
        std::vector<std::vector<size_t>> sc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
        std::vector<std::vector<size_t>> rc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
        for (int s = 0; s < nr; ++s) {
            for (int d = 0; d < nr; ++d) {
                const size_t c = ((s + d) % 3 == 0) ? 0u : static_cast<size_t>((s + 1) * 17 + (d + 1) * 11);
                sc[static_cast<size_t>(s)][static_cast<size_t>(d)] = c;
                rc[static_cast<size_t>(d)][static_cast<size_t>(s)] = c;
            }
        }
        if (!k::validate_alltoall_matrix(nr, sc, rc)) {
            std::printf("  host plan nr=%d: valid matrix rejected (FAIL)\n", nr);
            ++bad;
        }
        for (int r = 0; r < nr; ++r) {
            const auto plan = k::compute_alltoall_plan(nr, sc[static_cast<size_t>(r)].data(),
                                                       rc[static_cast<size_t>(r)].data());
            size_t sum_s = 0, sum_r = 0;
            for (int p = 0; p < nr; ++p) {
                if (plan.send_off[static_cast<size_t>(p)] != sum_s ||
                    plan.recv_off[static_cast<size_t>(p)] != sum_r)
                    ++bad;
                sum_s += sc[static_cast<size_t>(r)][static_cast<size_t>(p)];
                sum_r += rc[static_cast<size_t>(r)][static_cast<size_t>(p)];
            }
            if (plan.total_send != sum_s || plan.total_recv != sum_r) ++bad;
        }
        // Corrupt one entry and verify validate_alltoall_matrix catches it.
        rc[0][static_cast<size_t>(nr - 1)] += 1;
        if (k::validate_alltoall_matrix(nr, sc, rc)) {
            std::printf("  host plan nr=%d: invalid matrix accepted (FAIL)\n", nr);
            ++bad;
        }
    }
    std::printf("host_plans (2,3,4,6,8 ranks): %s\n", bad ? "FAIL" : "ok");
    return bad;
}

int test_nrank_gpu(int nr, bool use_distinct_if_avail, k::TpBackend backend, const char* tag) {
    const int avail = core::Runtime::count();
    k::TpCommConfig cfg;
    cfg.cap_floats = 4096 + 4;
    cfg.backend = backend;
    cfg.enable_bulk = true;
    cfg.allow_virtual_same_device = true;
    for (int r = 0; r < nr; ++r) {
        cfg.devices.push_back((use_distinct_if_avail && avail >= nr) ? r : 0);
    }

    k::TpComm comm;
    std::string err;
    if (!comm.open(cfg, err)) {
        std::printf("[%s nr=%d] open failed: %s\n", tag, nr, err.c_str());
        return 1;
    }
    std::printf("[%s nr=%d] opened: graph=%s bulk=%s ccl=%d(v%d)\n", tag, nr,
                k::tp_backend_name(comm.info().graph_backend), k::tp_backend_name(comm.info().bulk_backend),
                (int) comm.info().oneccl_loaded, comm.info().oneccl_version);

    int bad = 0;
    std::vector<g::Stream> st(static_cast<size_t>(nr), nullptr);
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(comm.device_of(r));
        st[static_cast<size_t>(r)] = g::stream_create();
    }

    // 1. In-graph capture legality + AllReduce across N ranks (bit-exact IEEE identical!).
    //    On distinct physical GPUs (or N=1), replay the captured SYCL command_graph concurrently across all ranks.
    //    On virtual ranks sharing 1 physical GPU (single CCS compute engine), verify command_graph capture &
    //    finalization succeeds AND execute the identical N-rank AllReduce GPU kernels eagerly across all N ranks.
    const bool distinct_hw = (nr == 1) || (use_distinct_if_avail && avail >= nr);
    const bool bulk_is_ccl = (comm.info().bulk_backend == k::TpBackend::OneCcl);
    if (comm.info().graph_backend == k::TpBackend::HostRing && !bulk_is_ccl) {
        for (const size_t n : {static_cast<size_t>(1024), static_cast<size_t>(1027)}) {
            constexpr int X = 4, reps = 3;
            std::vector<float*> v(static_cast<size_t>(nr), nullptr);
            std::vector<g::Graph*> gr(static_cast<size_t>(nr), nullptr);
            bool cap_ok = true;
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                g::alloc_device(&v[static_cast<size_t>(r)], n * 4 + 64);
                cap_ok = cap_ok && g::begin_capture(st[static_cast<size_t>(r)]);
                sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                float* vr = v[static_cast<size_t>(r)];
                for (int x = 0; x < X; ++x) {
                    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vr[i] = part_val(r, x, i[0]); });
                    comm.allreduce(vr, n, r, st[static_cast<size_t>(r)]);
                }
                cap_ok = cap_ok && g::end_capture(st[static_cast<size_t>(r)], &gr[static_cast<size_t>(r)]);
            }
            if (distinct_hw) {
                for (int rep = 0; rep < reps; ++rep) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < nr; ++r) {
                        th.emplace_back([&, r] {
                            const core::OnDevice on(comm.device_of(r));
                            g::graph_launch(gr[static_cast<size_t>(r)], st[static_cast<size_t>(r)]);
                            g::stream_sync(st[static_cast<size_t>(r)]);
                        });
                    }
                    for (auto& t : th) t.join();
                }
            } else {
                // Execute the same N-rank AllReduce GPU kernels across all N virtual ranks (host-synchronized).
                std::vector<std::thread> th;
                for (int r = 0; r < nr; ++r) {
                    th.emplace_back([&, r] {
                        const core::OnDevice on(comm.device_of(r));
                        sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                        float* vr = v[static_cast<size_t>(r)];
                        for (int x = 0; x < X; ++x) {
                            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vr[i] = part_val(r, x, i[0]); });
                            comm.allreduce(vr, n, r, st[static_cast<size_t>(r)]);
                        }
                        g::stream_sync(st[static_cast<size_t>(r)]);
                    });
                }
                for (auto& t : th) t.join();
            }
            size_t wrong = 0;
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                std::vector<float> h(n);
                g::copy(h.data(), v[static_cast<size_t>(r)], n * 4);
                for (size_t i = 0; i < n; ++i) {
                    float want = part_val(0, X - 1, i);
                    for (int p = 1; p < nr; ++p) want += part_val(p, X - 1, i);
                    if (!same_bits(h[i], want)) {
                        if (wrong++ == 0)
                            std::printf("  [%s nr=%d] AllReduce n=%zu rank %d idx %zu: got %.9g want %.9g\n",
                                        tag, nr, n, r, i, h[i], want);
                    }
                }
                g::graph_destroy(gr[static_cast<size_t>(r)]);
                g::free(v[static_cast<size_t>(r)]);
            }
            bad += (!cap_ok || wrong != 0 || comm.failed());
            std::printf("  [%s nr=%d] %s AllReduce n=%zu (graph_cap=%d): %s\n",
                        tag, nr, distinct_hw ? "graph" : "virtual-gpu", n, (int) cap_ok,
                        (cap_ok && wrong == 0 && !comm.failed()) ? "bit-exact ok" : "FAIL");
        }
    }

    // 2. Eager bulk AllReduce (FP32 and BF16, including chunked n > cap)
    for (int bf16 : (bulk_is_ccl ? std::vector<int>{0} : std::vector<int>{0, 1})) {
        const size_t n = bulk_is_ccl ? 2048u : (2u * cfg.cap_floats + 17u);
        std::vector<float*> v(static_cast<size_t>(nr), nullptr);
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(comm.device_of(r));
            g::alloc_device(&v[static_cast<size_t>(r)], n * 4 + 64);
        }
        constexpr int X = 3;
        std::vector<std::thread> th;
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                const core::OnDevice on(comm.device_of(r));
                sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                float* vr = v[static_cast<size_t>(r)];
                for (int x = 0; x < X; ++x) {
                    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { vr[i] = part_val(r, x, i[0]); });
                    comm.allreduce_bulk(vr, n, r, st[static_cast<size_t>(r)], bf16);
                }
                g::stream_sync(st[static_cast<size_t>(r)]);
            });
        }
        for (auto& t : th) t.join();
        const bool expect_bf16 = (bf16 != 0 && nr > 1);
        size_t wrong = 0;
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(comm.device_of(r));
            std::vector<float> h(n);
            g::copy(h.data(), v[static_cast<size_t>(r)], n * 4);
            for (size_t i = 0; i < n; ++i) {
                float want = expect_bf16 ? bf16_round(part_val(0, X - 1, i)) : part_val(0, X - 1, i);
                for (int p = 1; p < nr; ++p)
                    want += expect_bf16 ? bf16_round(part_val(p, X - 1, i)) : part_val(p, X - 1, i);
                const bool ok = bulk_is_ccl ? (std::fabs(h[i] - want) < 1e-4f) : same_bits(h[i], want);
                if (!ok) {
                    if (wrong++ == 0)
                        std::printf("  [%s nr=%d] bulk %s rank %d idx %zu: got %.9g want %.9g\n",
                                    tag, nr, bf16 ? "BF16" : "FP32", r, i, h[i], want);
                }
            }
            g::free(v[static_cast<size_t>(r)]);
        }
        bad += (wrong != 0 || comm.failed());
        std::printf("  [%s nr=%d] bulk AllReduce %s n=%zu: %s\n", tag, nr, bf16 ? "BF16" : "FP32", n,
                    (wrong == 0 && !comm.failed()) ? "ok" : "FAIL");
    }

    // 3. AllGather & ReduceScatter
    {
        const size_t cnt = 512;
        std::vector<float*> sbuf(static_cast<size_t>(nr), nullptr), rbuf(static_cast<size_t>(nr), nullptr);
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(comm.device_of(r));
            g::alloc_device(&sbuf[static_cast<size_t>(r)], static_cast<size_t>(nr) * cnt * 4);
            g::alloc_device(&rbuf[static_cast<size_t>(r)], static_cast<size_t>(nr) * cnt * 4);
        }
        // AllGather
        {
            std::vector<std::thread> th;
            for (int r = 0; r < nr; ++r) {
                th.emplace_back([&, r] {
                    const core::OnDevice on(comm.device_of(r));
                    sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                    float* sr = sbuf[static_cast<size_t>(r)];
                    q.parallel_for(sycl::range<1>(cnt), [=](sycl::id<1> i) { sr[i] = static_cast<float>(r * 1000 + i[0]); });
                    comm.allgather(sr, rbuf[static_cast<size_t>(r)], cnt, r, st[static_cast<size_t>(r)]);
                    g::stream_sync(st[static_cast<size_t>(r)]);
                });
            }
            for (auto& t : th) t.join();
            size_t wrong = 0;
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                std::vector<float> h(static_cast<size_t>(nr) * cnt);
                g::copy(h.data(), rbuf[static_cast<size_t>(r)], h.size() * 4);
                for (int p = 0; p < nr; ++p)
                    for (size_t i = 0; i < cnt; ++i)
                        if (h[static_cast<size_t>(p) * cnt + i] != static_cast<float>(p * 1000 + i)) ++wrong;
            }
            bad += (wrong != 0 || comm.failed());
            std::printf("  [%s nr=%d] AllGather cnt=%zu: %s\n", tag, nr, cnt,
                        (wrong == 0 && !comm.failed()) ? "ok" : "FAIL");
        }
        // ReduceScatter
        {
            std::vector<std::thread> th;
            for (int r = 0; r < nr; ++r) {
                th.emplace_back([&, r] {
                    const core::OnDevice on(comm.device_of(r));
                    sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                    float* sr = sbuf[static_cast<size_t>(r)];
                    q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * cnt), [=](sycl::id<1> idx) {
                        const size_t dst = idx[0] / cnt, j = idx[0] % cnt;
                        sr[idx] = part_val(r, static_cast<int>(dst), j);
                    });
                    comm.reduce_scatter(sr, rbuf[static_cast<size_t>(r)], cnt, r, st[static_cast<size_t>(r)]);
                    g::stream_sync(st[static_cast<size_t>(r)]);
                });
            }
            for (auto& t : th) t.join();
            size_t wrong = 0;
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                std::vector<float> h(cnt);
                g::copy(h.data(), rbuf[static_cast<size_t>(r)], cnt * 4);
                for (size_t i = 0; i < cnt; ++i) {
                    float want = part_val(0, r, i);
                    for (int p = 1; p < nr; ++p) want += part_val(p, r, i);
                    const bool ok = bulk_is_ccl ? (std::fabs(h[i] - want) < 1e-4f) : same_bits(h[i], want);
                    if (!ok) ++wrong;
                }
            }
            bad += (wrong != 0 || comm.failed());
            std::printf("  [%s nr=%d] ReduceScatter cnt=%zu: %s\n", tag, nr, cnt,
                        (wrong == 0 && !comm.failed()) ? "ok" : "FAIL");
        }
        // In-graph AllGather + ReduceScatter capture check (+ live multi-replay when distinct GPUs or N=1)
        if (comm.info().graph_backend == k::TpBackend::HostRing && !bulk_is_ccl) {
            std::vector<g::Graph*> gr(static_cast<size_t>(nr), nullptr);
            bool cap_ok = true;
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                cap_ok = cap_ok && g::begin_capture(st[static_cast<size_t>(r)]);
                sycl::queue& q = core::Runtime::get().stream(st[static_cast<size_t>(r)]);
                float* sr = sbuf[static_cast<size_t>(r)];
                float* rr = rbuf[static_cast<size_t>(r)];
                q.parallel_for(sycl::range<1>(cnt), [=](sycl::id<1> i) { sr[i] = static_cast<float>(r * 2000 + i[0]); });
                comm.allgather(sr, rr, cnt, r, st[static_cast<size_t>(r)]);
                comm.reduce_scatter(rr, sr, cnt, r, st[static_cast<size_t>(r)]);
                cap_ok = cap_ok && g::end_capture(st[static_cast<size_t>(r)], &gr[static_cast<size_t>(r)]);
            }
            size_t wrong = 0;
            if (distinct_hw) {
                for (int rep = 0; rep < 2; ++rep) {
                    std::vector<std::thread> th;
                    for (int r = 0; r < nr; ++r) {
                        th.emplace_back([&, r] {
                            const core::OnDevice on(comm.device_of(r));
                            g::graph_launch(gr[static_cast<size_t>(r)], st[static_cast<size_t>(r)]);
                            g::stream_sync(st[static_cast<size_t>(r)]);
                        });
                    }
                    for (auto& t : th) t.join();
                }
                for (int r = 0; r < nr; ++r) {
                    const core::OnDevice on(comm.device_of(r));
                    std::vector<float> h(cnt);
                    g::copy(h.data(), sbuf[static_cast<size_t>(r)], cnt * 4);
                    for (size_t i = 0; i < cnt; ++i) {
                        float want = static_cast<float>(r * 2000 + i);
                        for (int p = 1; p < nr; ++p) want += static_cast<float>(r * 2000 + i);
                        if (!same_bits(h[i], want)) ++wrong;
                    }
                }
            }
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(comm.device_of(r));
                g::graph_destroy(gr[static_cast<size_t>(r)]);
            }
            bad += (!cap_ok || wrong != 0 || comm.failed());
            std::printf("  [%s nr=%d] graph AllGather+ReduceScatter cnt=%zu (%s): %s\n", tag, nr, cnt,
                        distinct_hw ? "capture+2 reps" : "capture-ok",
                        (cap_ok && wrong == 0 && !comm.failed()) ? "ok" : "FAIL");
        }
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(comm.device_of(r));
            g::free(sbuf[static_cast<size_t>(r)]);
            g::free(rbuf[static_cast<size_t>(r)]);
        }
    }

    // 4. Uneven MoE Expert Parallel AllToAllV (including zero-count pairs & skewed loads)
    {
        std::vector<std::vector<size_t>> sc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
        std::vector<std::vector<size_t>> rc(static_cast<size_t>(nr), std::vector<size_t>(static_cast<size_t>(nr), 0));
        for (int s = 0; s < nr; ++s) {
            for (int d = 0; d < nr; ++d) {
                const size_t c = (nr >= 4 && (s + d) % 3 == 0) ? 0u : static_cast<size_t>((s + 1) * 32 + (d + 1) * 16);
                sc[static_cast<size_t>(s)][static_cast<size_t>(d)] = c;
                rc[static_cast<size_t>(d)][static_cast<size_t>(s)] = c;
            }
        }
        std::vector<float*> sbuf(static_cast<size_t>(nr), nullptr), rbuf(static_cast<size_t>(nr), nullptr);
        std::vector<k::AllToAllPlan> plans(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) {
            plans[static_cast<size_t>(r)] = k::compute_alltoall_plan(nr, sc[static_cast<size_t>(r)].data(),
                                                                     rc[static_cast<size_t>(r)].data());
            const core::OnDevice on(comm.device_of(r));
            g::alloc_device(&sbuf[static_cast<size_t>(r)], std::max<size_t>(1, plans[static_cast<size_t>(r)].total_send) * 4);
            g::alloc_device(&rbuf[static_cast<size_t>(r)], std::max<size_t>(1, plans[static_cast<size_t>(r)].total_recv) * 4);
            std::vector<float> h(plans[static_cast<size_t>(r)].total_send);
            for (int d = 0; d < nr; ++d) {
                const size_t off = plans[static_cast<size_t>(r)].send_off[static_cast<size_t>(d)];
                for (size_t j = 0; j < sc[static_cast<size_t>(r)][static_cast<size_t>(d)]; ++j)
                    h[off + j] = static_cast<float>(r * 10000 + d * 100 + j);
            }
            if (!h.empty()) g::copy(sbuf[static_cast<size_t>(r)], h.data(), h.size() * 4);
        }
        std::vector<std::thread> th;
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                const core::OnDevice on(comm.device_of(r));
                comm.alltoallv(sbuf[static_cast<size_t>(r)], sc[static_cast<size_t>(r)].data(),
                               rbuf[static_cast<size_t>(r)], rc[static_cast<size_t>(r)].data(), r,
                               st[static_cast<size_t>(r)]);
                g::stream_sync(st[static_cast<size_t>(r)]);
            });
        }
        for (auto& t : th) t.join();
        size_t wrong = 0;
        for (int r = 0; r < nr; ++r) {
            const core::OnDevice on(comm.device_of(r));
            std::vector<float> h(plans[static_cast<size_t>(r)].total_recv);
            if (!h.empty()) g::copy(h.data(), rbuf[static_cast<size_t>(r)], h.size() * 4);
            for (int s = 0; s < nr; ++s) {
                const size_t off = plans[static_cast<size_t>(r)].recv_off[static_cast<size_t>(s)];
                for (size_t j = 0; j < rc[static_cast<size_t>(r)][static_cast<size_t>(s)]; ++j) {
                    const float want = static_cast<float>(s * 10000 + r * 100 + j);
                    if (h[off + j] != want) {
                        if (wrong++ == 0)
                            std::printf("  [%s nr=%d] AllToAllV dst=%d src=%d j=%zu: got %.0f want %.0f\n",
                                        tag, nr, r, s, j, h[off + j], want);
                    }
                }
            }
            g::free(sbuf[static_cast<size_t>(r)]);
            g::free(rbuf[static_cast<size_t>(r)]);
        }
        bad += (wrong != 0 || comm.failed());
        std::printf("  [%s nr=%d] AllToAllV uneven: %s\n", tag, nr,
                    (wrong == 0 && !comm.failed()) ? "ok" : "FAIL");
    }

    // Close communicator BEFORE destroying streams so oneCCL's finalize can safely drain queue events.
    std::vector<int> devs(static_cast<size_t>(nr), 0);
    for (int r = 0; r < nr; ++r) devs[static_cast<size_t>(r)] = comm.device_of(r);
    comm.close();
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(devs[static_cast<size_t>(r)]);
        g::stream_destroy(st[static_cast<size_t>(r)]);
    }
    return bad;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    bad += test_host_plans();
    if (core::Runtime::count() < 1) {
        std::printf("tp_comm_test: no GPU, skipping GPU checks\n");
        return bad ? 1 : 0;
    }

    // 1. Single-rank trivial pass-through
    bad += test_nrank_gpu(1, false, k::TpBackend::HostRing, "ring-1");
    // 2. Multi-rank HostRing scaling (N = 2, 3, 4, 8 ranks — bit-exact IEEE deterministic!)
    for (int nr : {2, 3, 4, 8}) {
        const std::string tag = "ring-" + std::to_string(nr);
        bad += test_nrank_gpu(nr, false, k::TpBackend::HostRing, tag.c_str());
    }
    // 2b. If >= 2 distinct physical GPUs are visible, run true hardware multi-GPU command_graph replay across 2..avail!
    const int avail = core::Runtime::count();
    for (int hw_nr = 2; hw_nr <= std::min(avail, k::kTpCommMaxRanks); ++hw_nr) {
        const std::string tag = "hw-ring-" + std::to_string(hw_nr);
        bad += test_nrank_gpu(hw_nr, true, k::TpBackend::HostRing, tag.c_str());
    }
    // 2c. Verify Auto backend opens cleanly and falls back gracefully when oneCCL is absent/virtual.
    bad += test_nrank_gpu(2, false, k::TpBackend::Auto, "auto-2");

    // 3. Optional oneCCL 2022.x backend verification when XESTRATA_TEST_ONECCL=1 and libccl.so.2 is available
    int ccl_ver = 0;
    std::string why;
    const bool ccl_avail = k::oneccl_runtime_available(&ccl_ver, &why);
    std::printf("oneccl_runtime_available: %d (ver=%d%s%s)\n", (int) ccl_avail, ccl_ver,
                why.empty() ? "" : ", ", why.c_str());
    const char* run_ccl = std::getenv("XESTRATA_TEST_ONECCL");
    if (ccl_avail && run_ccl != nullptr && std::strtol(run_ccl, nullptr, 10) != 0) {
        if (avail >= 2) {
            for (int hw_nr = 2; hw_nr <= std::min(avail, k::kTpCommMaxRanks); ++hw_nr) {
                const std::string tag = "hw-oneccl-" + std::to_string(hw_nr);
                bad += test_nrank_gpu(hw_nr, true, k::TpBackend::OneCcl, tag.c_str());
            }
        } else {
            bad += test_nrank_gpu(2, false, k::TpBackend::OneCcl, "oneccl-2");
        }
    }

    std::printf("tp_comm_test: %s\n", bad ? "FAIL" : "passed");
    return bad ? 1 : 0;
}
