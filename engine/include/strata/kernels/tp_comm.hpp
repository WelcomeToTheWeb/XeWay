// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/tp_comm.hpp - Scalable N-rank (1..8 Intel Arc GPU) tensor-parallel & expert-parallel
// collective communicator abstraction.
//
// Generalizes the 2-GPU host-coherent spin-ring (tp_exchange.hpp) to 1..8 ranks on both Alchemist (Xe1) and
// Battlemage (Xe2), with two backends:
//   - HostRing (always available in free builds, zero external deps): GPU-side host-coherent exchange supporting
//     SYCL command_graph capture & replay, canonical rank-ordered (0..N-1) IEEE-deterministic sums so all N GPUs
//     hold bit-identical outputs, FP32 & BF16 allreduce/allreduce_bulk, allgather, reduce_scatter, and uneven
//     MoE EP alltoallv.
//   - OneCcl (optional, loaded dynamically via libccl.so.2 when STRATA_ONECCL=ON): oneCCL 2022.x v2 C API for
//     eager non-graph bulk collectives (AllReduce, AllGather, ReduceScatter, AllToAllV) across distinct Intel Arc
//     GPUs in single-process multi-threaded mode, and in-graph collectives in multi-process mode (oneCCL 2022.3's
//     allreduce_pcie.cpp forbids SYCL graph recording when multiThreaded=1, so single-process in-graph decode
//     always routes to HostRing).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels {

inline constexpr int kTpCommMaxRanks = 8;

enum class TpBackend : uint8_t { Auto = 0, HostRing = 1, OneCcl = 2 };

inline constexpr const char* tp_backend_name(TpBackend b) noexcept {
    switch (b) {
        case TpBackend::HostRing: return "host_ring";
        case TpBackend::OneCcl:   return "oneccl";
        default:                  return "auto";
    }
}

/// Parses XESTRATA_TP_BACKEND=auto|ring|host_ring|oneccl (default Auto).
TpBackend parse_tp_backend_env();

/// Pure host-side prefix-sum plan for uneven AllToAllV (MoE Expert Parallel token dispatch/combine).
struct AllToAllPlan {
    std::vector<size_t> send_off;
    std::vector<size_t> recv_off;
    size_t total_send = 0;
    size_t total_recv = 0;
};

inline AllToAllPlan compute_alltoall_plan(int nranks, const size_t* send_counts, const size_t* recv_counts) {
    AllToAllPlan p;
    if (nranks <= 0) return p;
    p.send_off.resize(static_cast<size_t>(nranks), 0);
    p.recv_off.resize(static_cast<size_t>(nranks), 0);
    for (int r = 0; r < nranks; ++r) {
        p.send_off[static_cast<size_t>(r)] = p.total_send;
        p.recv_off[static_cast<size_t>(r)] = p.total_recv;
        if (send_counts != nullptr) p.total_send += send_counts[r];
        if (recv_counts != nullptr) p.total_recv += recv_counts[r];
    }
    return p;
}

/// Validates that rank-by-rank send_counts[src][dst] == recv_counts[dst][src] for all 0 <= src, dst < nranks.
inline bool validate_alltoall_matrix(int nranks, const std::vector<std::vector<size_t>>& send_counts,
                                     const std::vector<std::vector<size_t>>& recv_counts) {
    if (nranks <= 0 || static_cast<int>(send_counts.size()) != nranks ||
        static_cast<int>(recv_counts.size()) != nranks)
        return false;
    for (int s = 0; s < nranks; ++s) {
        if (static_cast<int>(send_counts[static_cast<size_t>(s)].size()) != nranks ||
            static_cast<int>(recv_counts[static_cast<size_t>(s)].size()) != nranks)
            return false;
    }
    for (int s = 0; s < nranks; ++s) {
        for (int d = 0; d < nranks; ++d) {
            if (send_counts[static_cast<size_t>(s)][static_cast<size_t>(d)] !=
                recv_counts[static_cast<size_t>(d)][static_cast<size_t>(s)])
                return false;
        }
    }
    return true;
}

/// Checks whether oneCCL 2022.x (libccl.so.2) can be dynamically loaded at runtime.
bool oneccl_runtime_available(int* version_out = nullptr, std::string* why = nullptr);

struct TpCommConfig {
    std::vector<int> devices;              ///< 1..kTpCommMaxRanks engine device ordinals (rank -> ordinal)
    size_t cap_floats = 0;                 ///< Host-ring staging capacity per rank per parity (floats)
    TpBackend backend = TpBackend::Auto;   ///< Auto, HostRing, or OneCcl
    bool enable_bulk = true;               ///< Allocate per-rank bulk device scratch during open() if needed
    bool multi_process = false;            ///< True only when each rank lives in its own OS process
    bool allow_virtual_same_device = false;///< Allow duplicate device ordinals (for single-GPU N-rank testing)
};

struct TpCommInfo {
    int nranks = 0;
    TpBackend graph_backend = TpBackend::HostRing;
    TpBackend bulk_backend = TpBackend::HostRing;
    bool oneccl_loaded = false;
    int oneccl_version = 0;
    bool p2p_all_pairs = false;
    size_t cap_floats = 0;
};

/// Scalable N-rank communicator (1..8 Intel Arc GPUs).
/// Thread safety: each collective call operates on `rank`'s stream and rank-private counters; distinct ranks may
/// invoke collectives concurrently from separate host threads (matching TpWorker and oneCCL multiThreaded=1).
class TpComm {
public:
    TpComm();
    ~TpComm();
    TpComm(const TpComm&) = delete;
    TpComm& operator=(const TpComm&) = delete;
    TpComm(TpComm&&) noexcept;
    TpComm& operator=(TpComm&&) noexcept;

    bool open(const TpCommConfig& cfg, std::string& err);
    void close();
    /// Resets exchange counters, flags, and fail word (all ranks must be synchronized first).
    bool reset();
    /// Ensures per-rank device scratch for bulk HostRing collectives is allocated.
    bool prepare_bulk(std::string& err);
    bool is_open() const noexcept;
    bool failed() const noexcept;
    /// Sets the communicator fail word (test/fault-injection hook, e.g. XESTRATA_TP_RING_FAULT).
    void inject_fault() noexcept;
    int nranks() const noexcept;
    int device_of(int rank) const noexcept;
    const TpCommInfo& info() const noexcept;

    /// In-place AllReduce (sum) of v[0, n) on `rank`'s `stream` (current device = device_of(rank)).
    /// Capturable in SYCL command_graph. When `exact` is false and XESTRATA_TP_BF16=1, rounds partials to BF16
    /// before summing in canonical rank order (0..N-1) so every rank holds bit-identical IEEE results.
    void allreduce(float* v, size_t n, int rank, void* stream, bool exact = false) const;

    /// Non-graph bulk AllReduce (sum) of v[0, n) for wide prefill chunks. Never called inside graph capture.
    /// `bf16`: -1 uses tp_bulk_bf16(), 0 forces FP32, 1 forces BF16 partials.
    void allreduce_bulk(float* v, size_t n, int rank, void* stream, int bf16 = -1);

    /// AllGather: gathers send[0, count) from every rank r into recv[r * count, (r + 1) * count) on all ranks.
    /// Works both eagerly (OneCcl or HostRing) and inside SYCL graph capture (HostRing).
    void allgather(const float* send, float* recv, size_t count, int rank, void* stream);

    /// ReduceScatter (sum): sums send[0, nranks * recv_count) across all ranks in canonical order (0..N-1) and
    /// writes rank's chunk into recv[0, recv_count).
    void reduce_scatter(const float* send, float* recv, size_t recv_count, int rank, void* stream);

    /// Variable-count AllToAllV (MoE Expert Parallel token dispatch / combine):
    /// `send_counts[dst]` floats from rank -> dst; `recv_counts[src]` floats from src -> rank (host arrays of size nranks).
    /// Out-of-place only (send != recv). Eager (non-graph).
    void alltoallv(const float* send, const size_t* send_counts, float* recv, const size_t* recv_counts, int rank,
                   void* stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::kernels
