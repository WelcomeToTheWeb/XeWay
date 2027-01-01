// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/tp_comm.cpp - N-rank (1..8 Intel Arc GPU) collective communicator (HostRing + dynamic oneCCL v2).
#include "strata/kernels/tp_comm.hpp"
#include "strata/kernels/tp_exchange.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace strata::kernels {

namespace {

constexpr uint32_t kSpinMax = 1u << 24u;
constexpr int kWg = 256;
constexpr size_t kMaxLanes = static_cast<size_t>(64) * kWg;

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

inline uint32_t read_host_u32(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

inline uint16_t to_bf16(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float from_bf16(uint16_t h) { return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16); }

bool tp_bf16_env() {
    static const bool on = [] {
        const char* v = strata::env_get("TP_BF16");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

// ---------------------------------------------------------------------------
// Minimal oneCCL v2 C ABI (libccl.so.2, loaded dynamically at runtime; zero
// compile-time or link-time dependency on Intel toolkit headers/binaries).
// ---------------------------------------------------------------------------
#ifndef STRATA_ONECCL
#define STRATA_ONECCL 1
#endif

#if STRATA_ONECCL && !defined(_WIN32)
namespace ccl_abi {

using Comm = struct onecclComm*;

enum Result : int {
    kSuccess = 0,
};

enum DataType : int {
    kFloat16 = 6,
    kFloat32 = 7,
    kBfloat16 = 9,
};

enum RedOp : int {
    kSum = 0,
};

enum PluginType : unsigned int {
    kPluginAny = 0,
};

struct UniqueId {
    char data[4096];
};

struct Config {
    size_t size;
    unsigned int magic;
    unsigned int version;
    int blocking;
    int cgaClusterSize;
    int minCTAs;
    int maxCTAs;
    const char* netName;
    int splitShare;
    int multiThreaded;
    PluginType plugin;
};

struct Api {
    void* handle = nullptr;
    int version = 0;
    std::string error;

    int (*get_version)(int*) = nullptr;
    int (*get_unique_id)(UniqueId*) = nullptr;
    int (*set_device)(uint32_t) = nullptr;
    int (*comm_init_rank_config)(Comm*, size_t, UniqueId, int, const Config*) = nullptr;
    int (*comm_finalize)(Comm) = nullptr;
    int (*comm_destroy)(Comm) = nullptr;
    const char* (*get_error_string)(int) = nullptr;
    int (*allreduce)(void*, void*, size_t, int, int, Comm, void*) = nullptr;
    int (*allgather)(const void*, void*, size_t, int, Comm, void*) = nullptr;
    int (*reduce_scatter)(const void*, void*, size_t, int, int, Comm, void*) = nullptr;
    int (*alltoallv)(const void*, const size_t*, void*, const size_t*, int, Comm, void*) = nullptr;

    bool ok() const noexcept {
        return handle != nullptr && get_version && get_unique_id && set_device && comm_init_rank_config &&
               comm_finalize && comm_destroy && allreduce && allgather && reduce_scatter && alltoallv;
    }
};

void ensure_ccl_env(bool multi_rank_mt, bool same_device) {
    // If libfabric is installed under oneAPI and CCL_OFI_LIBRARY_PATH is unset, help oneCCL locate it cleanly.
    if (std::getenv("CCL_OFI_LIBRARY_PATH") == nullptr) {
        static constexpr const char* kFabricCandidates[] = {
            "/opt/intel/oneapi/libfabric/latest/lib/libfabric.so.1",
            "/usr/lib/x86_64-linux-gnu/libfabric.so.1",
            "/usr/lib64/libfabric.so.1",
        };
        for (const char* p : kFabricCandidates) {
            if (std::filesystem::exists(p)) {
                setenv("CCL_OFI_LIBRARY_PATH", p, 0);
                break;
            }
        }
    }
    if (multi_rank_mt && std::getenv("CCL_KVS_MODE") == nullptr) {
        // oneCCL 2022.3 requires CCL_KVS_MODE=pmi when bootstrapping multiple ranks inside a single process.
        setenv("CCL_KVS_MODE", "pmi", 0);
    }
    if (same_device && std::getenv("CCL_OP_SYNC") == nullptr) {
        // Single-GPU virtual-rank testing shares one CCS engine across ranks; synchronous collective submission avoids
        // async AllToAllV barrier races on the shared engine. Distinct multi-GPU hardware stays async (CCL_OP_SYNC=0).
        setenv("CCL_OP_SYNC", "1", 0);
    }
}

const Api& load_api() {
    static const Api api = [] {
        Api a;
        std::vector<std::string> candidates;
        if (const char* env_lib = strata::env_get("ONECCL_LIB"); env_lib != nullptr && *env_lib != '\0')
            candidates.emplace_back(env_lib);
        candidates.emplace_back("libccl.so.2");
        for (const std::string& path : candidates) {
            a.handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
            if (a.handle != nullptr) break;
            if (const char* e = dlerror()) a.error = e;
        }
        if (a.handle == nullptr) return a;
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(a.handle, name));
        };
        load(a.get_version, "onecclGetVersion");
        load(a.get_unique_id, "onecclGetUniqueId");
        load(a.set_device, "onecclSetDevice");
        load(a.comm_init_rank_config, "onecclCommInitRankConfig");
        load(a.comm_finalize, "onecclCommFinalize");
        load(a.comm_destroy, "onecclCommDestroy");
        load(a.get_error_string, "onecclGetErrorString");
        load(a.allreduce, "onecclAllReduce");
        load(a.allgather, "onecclAllGather");
        load(a.reduce_scatter, "onecclReduceScatter");
        load(a.alltoallv, "onecclAllToAllV");
        if (!a.ok()) {
            a.error = "libccl.so.2 is missing required oneCCL v2 C API symbols";
            dlclose(a.handle);
            a.handle = nullptr;
            return a;
        }
        // Verify the Level Zero GPU plugin (libccl_legacy.so) is actually loadable when shipped alongside libccl.so.2.
        // Without Intel's compiler runtime libs on LD_LIBRARY_PATH, libccl.so.2 silently falls back to ONECCL_LEGACY_CPU
        // which lacks onecclSetDevice and hangs GPU collective initialization.
        Dl_info dli{};
        if (dladdr(reinterpret_cast<const void*>(a.get_version), &dli) != 0 && dli.dli_fname != nullptr) {
            const std::filesystem::path plugin = std::filesystem::path(dli.dli_fname).parent_path() / "libccl_legacy.so";
            if (std::filesystem::exists(plugin)) {
                void* ph = dlopen(plugin.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (ph == nullptr) {
                    const char* e = dlerror();
                    a.error = std::string("oneCCL GPU plugin (libccl_legacy.so) cannot load: ") +
                              (e != nullptr ? e : "unknown dlopen error");
                    dlclose(a.handle);
                    a.handle = nullptr;
                    return a;
                }
                dlclose(ph);
            }
        }
        if (a.get_version(&a.version) != kSuccess) {
            a.error = "onecclGetVersion failed";
            dlclose(a.handle);
            a.handle = nullptr;
        }
        return a;
    }();
    return api;
}

// Returns the visible Level Zero device index (suitable for onecclSetDevice) for engine ordinal `dev_ord`,
// respecting active ONEAPI_DEVICE_SELECTOR / ZE_AFFINITY_MASK filters.
int visible_l0_index(int dev_ord) {
    const sycl::device& target = core::Runtime::at(dev_ord).device();
    if (target.get_backend() != sycl::backend::ext_oneapi_level_zero) return -1;
    int idx = 0;
    for (const auto& plat : sycl::platform::get_platforms()) {
        if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& d : plat.get_devices()) {
            if (d == target) return idx;
            ++idx;
        }
    }
    return -1;
}

}  // namespace ccl_abi
#endif

// Emits a single-thread spin wait on `q` until every peer rank p != rank reaches flag[16 * p] >= seq (or fail != 0).
// Using 1 thread instead of every work-group avoids 64x redundant PCIe spin traffic on 4-8 card setups and prevents
// work-group starvation when multiple virtual ranks share a single GPU during testing.
void enqueue_wait_peers(sycl::queue& q, int nranks, int rank, const uint32_t* flags, uint32_t* fail,
                        const uint32_t* counter_dev, uint32_t host_seq) {
    if (counter_dev != nullptr) {
        q.single_task([=] {
            const uint32_t k = *counter_dev + 1;
            for (int p = 0; p < nranks; ++p) {
                if (p == rank) continue;
                const uint32_t* pflag = flags + 16 * p;
                uint32_t spins = 0;
                while (read_host_u32(pflag) < k && read_host_u32(fail) == 0) {
                    if (++spins >= kSpinMax) {
                        *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                    }
                }
            }
        });
    } else {
        q.single_task([=] {
            for (int p = 0; p < nranks; ++p) {
                if (p == rank) continue;
                const uint32_t* pflag = flags + 16 * p;
                uint32_t spins = 0;
                while (read_host_u32(pflag) < host_seq && read_host_u32(fail) == 0) {
                    if (++spins >= kSpinMax) {
                        *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                    }
                }
            }
        });
    }
}

void enqueue_signal_flag(sycl::queue& q, uint32_t* myflag, const uint32_t* counter_dev, uint32_t host_seq) {
    if (counter_dev != nullptr) {
        q.single_task([=] {
            const uint32_t k = *counter_dev + 1;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(myflag) = k;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        });
    } else {
        q.single_task([=] {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            *reinterpret_cast<volatile uint32_t*>(myflag) = host_seq;
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        });
    }
}

}  // namespace

TpBackend parse_tp_backend_env() {
    const char* v = strata::env_get("TP_BACKEND");
    if (v == nullptr || *v == '\0') return TpBackend::Auto;
    std::string s(v);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "ring" || s == "host" || s == "host_ring") return TpBackend::HostRing;
    if (s == "oneccl" || s == "ccl") return TpBackend::OneCcl;
    return TpBackend::Auto;
}

bool oneccl_runtime_available(int* version_out, std::string* why) {
#if STRATA_ONECCL && !defined(_WIN32)
    const auto& api = ccl_abi::load_api();
    if (!api.ok()) {
        if (why != nullptr) *why = api.error.empty() ? "libccl.so.2 not found" : api.error;
        return false;
    }
    if (version_out != nullptr) *version_out = api.version;
    return true;
#else
    if (why != nullptr) *why = "built with STRATA_ONECCL=OFF";
    (void) version_out;
    return false;
#endif
}

struct TpComm::Impl {
    TpCommInfo info;
    std::vector<int> devices;
    bool open_ok = false;
    bool distinct_devices = true;
    bool multi_process = false;

    // HostRing state (always allocated on devices[0] when nranks >= 2)
    float* buf = nullptr;         // [nranks][2][cap] floats, host USM
    uint32_t* flag = nullptr;     // [16 * (2 * nranks + 1)] uint32_t, host USM: [graph_flags | bulk_flags | fail]
    uint32_t* bulk_flag = nullptr;// flag + 16 * nranks (independent sequence space from in-graph counter)
    uint32_t* fail = nullptr;     // flag + 16 * (2 * nranks)
    size_t* a2a_off = nullptr;    // [nranks][2][nranks] offsets for AllToAllV, host USM
    size_t cap = 0;

    // Per-rank device counters (for in-graph collectives) and host sequence counters (for eager bulk)
    std::array<uint32_t*, kTpCommMaxRanks> counter{};
    std::array<uint32_t, kTpCommMaxRanks> host_k{};
    std::array<float*, kTpCommMaxRanks> scratch{};   // [cap] floats per rank for bulk staging

    // Host-thread barrier used ONLY in virtual-rank testing (!distinct_devices, when multiple ranks share a single
    // physical Arc GPU whose single CCS compute engine cannot co-execute GPU spin-wait kernels simultaneously).
    // Never used on real distinct multi-GPU hardware (distinct_devices == true).
    mutable std::mutex vbar_mu;
    mutable std::condition_variable vbar_cv;
    mutable int vbar_arrived = 0;
    mutable uint64_t vbar_gen = 0;

    void virtual_barrier() const {
        const int nr = info.nranks;
        if (nr <= 1) return;
        std::unique_lock<std::mutex> lk(vbar_mu);
        const uint64_t g = vbar_gen;
        if (++vbar_arrived == nr) {
            vbar_arrived = 0;
            ++vbar_gen;
            vbar_cv.notify_all();
        } else {
            vbar_cv.wait(lk, [&] { return vbar_gen != g; });
        }
    }

#if STRATA_ONECCL && !defined(_WIN32)
    std::array<ccl_abi::Comm, kTpCommMaxRanks> ccl_comms{};
    bool ccl_active = false;
#endif

    bool init_oneccl(const TpCommConfig& cfg, std::string& err) {
#if STRATA_ONECCL && !defined(_WIN32)
        const auto& api = ccl_abi::load_api();
        if (!api.ok()) {
            err = "oneCCL unavailable: " + (api.error.empty() ? std::string("libccl.so.2 not found") : api.error);
            return false;
        }
        info.oneccl_loaded = true;
        info.oneccl_version = api.version;
        const int nr = static_cast<int>(devices.size());
        std::vector<int> l0_idx(static_cast<size_t>(nr), -1);
        for (int r = 0; r < nr; ++r) {
            l0_idx[static_cast<size_t>(r)] = ccl_abi::visible_l0_index(devices[static_cast<size_t>(r)]);
            if (l0_idx[static_cast<size_t>(r)] < 0) {
                err = "oneCCL requires Intel Level Zero devices";
                return false;
            }
        }
        ccl_abi::ensure_ccl_env(nr > 1 && !cfg.multi_process, !distinct_devices);
        ccl_abi::UniqueId uid{};
        const int urc = api.get_unique_id(&uid);
        if (urc != ccl_abi::kSuccess) {
            err = "onecclGetUniqueId failed (" + std::to_string(urc) + ")";
            return false;
        }
        std::vector<int> rcs(static_cast<size_t>(nr), -1);
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) {
            th.emplace_back([&, r] {
                api.set_device(static_cast<uint32_t>(l0_idx[static_cast<size_t>(r)]));
                ccl_abi::Config cc{};
                cc.size = sizeof(ccl_abi::Config);
                cc.magic = 0xcafebeefu;
                cc.version = static_cast<unsigned int>(api.version);
                cc.blocking = INT_MIN;
                cc.cgaClusterSize = INT_MIN;
                cc.minCTAs = INT_MIN;
                cc.maxCTAs = INT_MIN;
                cc.netName = nullptr;
                cc.splitShare = INT_MIN;
                cc.multiThreaded = cfg.multi_process ? 0 : 1;
                cc.plugin = ccl_abi::kPluginAny;
                rcs[static_cast<size_t>(r)] =
                    api.comm_init_rank_config(&ccl_comms[static_cast<size_t>(r)], static_cast<size_t>(nr), uid, r, &cc);
            });
        }
        for (auto& t : th) t.join();
        for (int r = 0; r < nr; ++r) {
            if (rcs[static_cast<size_t>(r)] != ccl_abi::kSuccess || ccl_comms[static_cast<size_t>(r)] == nullptr) {
                err = "onecclCommInitRankConfig failed for rank " + std::to_string(r) + " (rc=" +
                      std::to_string(rcs[static_cast<size_t>(r)]) + ")";
                destroy_oneccl();
                return false;
            }
        }
        ccl_active = true;
        return true;
#else
        (void) cfg;
        err = "built with STRATA_ONECCL=OFF";
        return false;
#endif
    }

    void destroy_oneccl() {
#if STRATA_ONECCL && !defined(_WIN32)
        if (!ccl_active) return;
        const auto& api = ccl_abi::load_api();
        const int nr = static_cast<int>(devices.size());
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nr));
        for (int r = 0; r < nr; ++r) {
            if (ccl_comms[static_cast<size_t>(r)] == nullptr) continue;
            th.emplace_back([&, r] {
                api.comm_finalize(ccl_comms[static_cast<size_t>(r)]);
                api.comm_destroy(ccl_comms[static_cast<size_t>(r)]);
                ccl_comms[static_cast<size_t>(r)] = nullptr;
            });
        }
        for (auto& t : th) t.join();
        ccl_active = false;
#endif
    }

    void close() {
        destroy_oneccl();
        const int nr = static_cast<int>(devices.size());
        if (nr > 0) {
            {
                const core::OnDevice on(devices[0]);
                if (buf != nullptr) gpu::free(buf);
                if (flag != nullptr) gpu::free(flag);
                if (a2a_off != nullptr) gpu::free(a2a_off);
            }
            for (int r = 0; r < nr; ++r) {
                const core::OnDevice on(devices[static_cast<size_t>(r)]);
                if (counter[static_cast<size_t>(r)] != nullptr) gpu::free(counter[static_cast<size_t>(r)]);
                if (scratch[static_cast<size_t>(r)] != nullptr) gpu::free(scratch[static_cast<size_t>(r)]);
                counter[static_cast<size_t>(r)] = nullptr;
                scratch[static_cast<size_t>(r)] = nullptr;
            }
        }
        buf = nullptr;
        flag = nullptr;
        bulk_flag = nullptr;
        fail = nullptr;
        a2a_off = nullptr;
        cap = 0;
        host_k.fill(0);
        devices.clear();
        info = TpCommInfo{};
        open_ok = false;
    }

    bool verify_host_visibility(int dev_ord, std::string& err) {
        try {
            const core::OnDevice on(dev_ord);
            volatile uint32_t* f = fail + 8;
            f[0] = 0x5a5a1234u;
            f[1] = 0;
            f[2] = 0;
            uint32_t* p = fail + 8;
            sycl::queue& q = core::Runtime::get().compute();
            auto ev = q.single_task([=] {
                const uint32_t v = read_host_u32(p);
                *reinterpret_cast<volatile uint32_t*>(p + 1) = v + 1;
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                uint32_t spins = 0;
                while (read_host_u32(p + 2) == 0 && ++spins < kSpinMax) {
                }
            });
            const auto t0 = std::chrono::steady_clock::now();
            while (f[1] != 0x5a5a1235u && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) {
            }
            const bool saw = (f[1] == 0x5a5a1235u);
            f[2] = 1;
            ev.wait();
            f[0] = 0;
            f[1] = 0;
            f[2] = 0;
            if (!saw) {
                err = "tp_comm: GPU " + std::to_string(dev_ord) + "'s kernels do not see host-ring memory";
                return false;
            }
            return true;
        } catch (const std::exception& e) {
            err = std::string("tp_comm: host-ring visibility probe failed: ") + e.what();
            return false;
        }
    }
};

TpComm::TpComm() : impl_(std::make_unique<Impl>()) {}
TpComm::~TpComm() { close(); }
TpComm::TpComm(TpComm&&) noexcept = default;
TpComm& TpComm::operator=(TpComm&&) noexcept = default;

bool TpComm::open(const TpCommConfig& cfg, std::string& err) {
    close();
    const int nr = static_cast<int>(cfg.devices.size());
    if (nr < 1 || nr > kTpCommMaxRanks) {
        err = "tp_comm: nranks must be in [1, " + std::to_string(kTpCommMaxRanks) + "], got " + std::to_string(nr);
        return false;
    }
    const int dev_count = core::Runtime::count();
    bool distinct = true;
    for (int r = 0; r < nr; ++r) {
        const int d = cfg.devices[static_cast<size_t>(r)];
        if (d < 0 || d >= dev_count) {
            err = "tp_comm: device ordinal " + std::to_string(d) + " out of range [0, " + std::to_string(dev_count) + ")";
            return false;
        }
        for (int p = 0; p < r; ++p) {
            if (cfg.devices[static_cast<size_t>(p)] == d) {
                distinct = false;
                if (!cfg.allow_virtual_same_device) {
                    err = "tp_comm: duplicate device ordinal " + std::to_string(d) +
                          " (pass allow_virtual_same_device=true only for virtual-rank testing)";
                    return false;
                }
            }
        }
    }

    impl_->devices = cfg.devices;
    impl_->distinct_devices = distinct;
    impl_->multi_process = cfg.multi_process;
    impl_->info.nranks = nr;
    impl_->cap = std::max<size_t>(4, (cfg.cap_floats + 3u) & ~static_cast<size_t>(3u));
    impl_->info.cap_floats = impl_->cap;

    if (nr == 1) {
        impl_->info.p2p_all_pairs = true;
        impl_->info.graph_backend = TpBackend::HostRing;
        impl_->info.bulk_backend = TpBackend::HostRing;
        impl_->open_ok = true;
        return true;
    }

    // Check pairwise P2P capability across all distinct rank pairs.
    bool p2p = distinct;
    for (int a = 0; a < nr && p2p; ++a) {
        for (int b = a + 1; b < nr && p2p; ++b) {
            if (!gpu::peer_access(impl_->devices[static_cast<size_t>(a)], impl_->devices[static_cast<size_t>(b)]))
                p2p = false;
        }
    }
    impl_->info.p2p_all_pairs = p2p;

    // Allocate N-rank HostRing buffers on rank 0's runtime (always used for single-process in-graph decode
    // collectives and as universal fallback for non-P2P / Alchemist / free builds without oneCCL).
    {
        const core::OnDevice on(impl_->devices[0]);
        const size_t buf_elems = static_cast<size_t>(nr) * 2u * impl_->cap;
        const size_t flag_elems = static_cast<size_t>(2 * nr + 1) * 16u;
        const size_t a2a_elems = static_cast<size_t>(nr) * 2u * static_cast<size_t>(nr);
        if (!gpu::alloc_host(&impl_->buf, buf_elems * sizeof(float)) ||
            !gpu::alloc_host(&impl_->flag, flag_elems * sizeof(uint32_t)) ||
            !gpu::alloc_host(&impl_->a2a_off, a2a_elems * sizeof(size_t))) {
            err = "tp_comm: host-ring USM allocation failed";
            close();
            return false;
        }
        impl_->bulk_flag = impl_->flag + 16 * nr;
        impl_->fail = impl_->flag + 16 * (2 * nr);
    }
    for (int r = 0; r < nr; ++r) {
        const core::OnDevice on(impl_->devices[static_cast<size_t>(r)]);
        if (!gpu::alloc_device(&impl_->counter[static_cast<size_t>(r)], 64)) {
            err = "tp_comm: device exchange counter allocation failed on rank " + std::to_string(r);
            close();
            return false;
        }
    }
    if (!reset()) {
        err = "tp_comm: failed to zero ring state";
        close();
        return false;
    }

    // Verify every distinct peer device can read/write rank 0's host USM coherently from a running kernel.
    std::vector<int> checked{impl_->devices[0]};
    for (int r = 1; r < nr; ++r) {
        const int d = impl_->devices[static_cast<size_t>(r)];
        if (std::find(checked.begin(), checked.end(), d) != checked.end()) continue;
        if (!impl_->verify_host_visibility(d, err)) {
            close();
            return false;
        }
        checked.push_back(d);
    }

    if (cfg.enable_bulk && !prepare_bulk(err)) {
        close();
        return false;
    }

    // Resolve optional oneCCL 2022.x backend.
    // Measured on 2-GPU and 3-GPU Intel Arc Pro B70 without PCIe P2P: HostRing beats oneCCL 2022.3 by 1.45x-1.84x on
    // FP32 bulk AllReduce (and 3.2x-3.9x on BF16). Therefore Auto selects oneCCL only when direct pairwise GPU P2P is
    // available (p2p_all_pairs) or in multi-process graph mode; non-P2P PCIe defaults to HostRing unless the user
    // explicitly sets XESTRATA_TP_BACKEND=oneccl.
    const TpBackend req = cfg.backend;
    impl_->info.graph_backend = TpBackend::HostRing;
    impl_->info.bulk_backend = TpBackend::HostRing;
    const bool want_ccl =
        (req == TpBackend::OneCcl) ||
        (req == TpBackend::Auto && distinct && nr >= 2 && ((cfg.enable_bulk && p2p) || cfg.multi_process));
    if (want_ccl) {
        std::string ccl_err;
        if (impl_->init_oneccl(cfg, ccl_err)) {
            impl_->info.bulk_backend = TpBackend::OneCcl;
            // oneCCL 2022.3 only allows SYCL command_graph recording in multi-process mode (allreduce_pcie.cpp:22).
            if (cfg.multi_process) impl_->info.graph_backend = TpBackend::OneCcl;
        } else if (req == TpBackend::OneCcl) {
            err = ccl_err;
            close();
            return false;
        }
    }

    impl_->open_ok = true;
    return true;
}

void TpComm::close() {
    if (impl_) impl_->close();
}

bool TpComm::reset() {
    if (!impl_ || impl_->devices.empty()) return true;
    const int nr = static_cast<int>(impl_->devices.size());
    if (impl_->flag != nullptr) std::memset(impl_->flag, 0, static_cast<size_t>(2 * nr + 1) * 16u * sizeof(uint32_t));
    if (impl_->a2a_off != nullptr)
        std::memset(impl_->a2a_off, 0, static_cast<size_t>(nr) * 2u * static_cast<size_t>(nr) * sizeof(size_t));
    for (int r = 0; r < nr; ++r) {
        impl_->host_k[static_cast<size_t>(r)] = 0;
        if (impl_->counter[static_cast<size_t>(r)] != nullptr) {
            const core::OnDevice on(impl_->devices[static_cast<size_t>(r)]);
            if (!gpu::memset(impl_->counter[static_cast<size_t>(r)], 0, 64)) return false;
        }
    }
    return true;
}

bool TpComm::prepare_bulk(std::string& err) {
    if (!impl_ || impl_->devices.size() <= 1) return true;
    const int nr = static_cast<int>(impl_->devices.size());
    for (int r = 0; r < nr; ++r) {
        if (impl_->scratch[static_cast<size_t>(r)] != nullptr) continue;
        const core::OnDevice on(impl_->devices[static_cast<size_t>(r)]);
        if (!gpu::alloc_device(&impl_->scratch[static_cast<size_t>(r)], impl_->cap * sizeof(float))) {
            err = "tp_comm: bulk device scratch allocation failed on rank " + std::to_string(r);
            return false;
        }
    }
    return true;
}

bool TpComm::is_open() const noexcept { return impl_ && impl_->open_ok; }
bool TpComm::failed() const noexcept {
    if (!impl_ || impl_->fail == nullptr) return false;
    return *reinterpret_cast<const volatile uint32_t*>(impl_->fail) != 0u;
}
void TpComm::inject_fault() noexcept {
    if (impl_ && impl_->fail != nullptr) *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
}
int TpComm::nranks() const noexcept { return impl_ ? impl_->info.nranks : 0; }
int TpComm::device_of(int rank) const noexcept {
    if (!impl_ || rank < 0 || rank >= static_cast<int>(impl_->devices.size())) return -1;
    return impl_->devices[static_cast<size_t>(rank)];
}
const TpCommInfo& TpComm::info() const noexcept {
    static const TpCommInfo empty{};
    return impl_ ? impl_->info : empty;
}

void TpComm::allreduce(float* v, size_t n, int rank, void* stream, bool exact) const {
    const int nr = impl_->info.nranks;
    if (nr <= 1 || n == 0) return;

#if STRATA_ONECCL && !defined(_WIN32)
    if (impl_->info.graph_backend == TpBackend::OneCcl && impl_->ccl_active && (exact || !tp_bf16_env())) {
        sycl::queue& q = Q(stream);
        const auto& api = ccl_abi::load_api();
        if (api.allreduce(v, v, n, ccl_abi::kFloat32, ccl_abi::kSum,
                          impl_->ccl_comms[static_cast<size_t>(rank)], &q) != ccl_abi::kSuccess &&
            impl_->fail != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        }
        return;
    }
#endif

    if (n > impl_->cap) {
        for (size_t off = 0; off < n; off += impl_->cap)
            allreduce(v + off, std::min(impl_->cap, n - off), rank, stream, exact);
        return;
    }
    sycl::queue& q = Q(stream);
    uint32_t* counter = impl_->counter[static_cast<size_t>(rank)];
    float* base = impl_->buf;
    const size_t cap = impl_->cap;
    float* mine = base + static_cast<size_t>(rank) * 2u * cap;
    uint32_t* flags = impl_->flag;
    uint32_t* myflag = flags + 16 * rank;
    uint32_t* fail = impl_->fail;
    const bool vec = (n % 4 == 0) && (reinterpret_cast<uintptr_t>(v) % 16 == 0);
    const size_t items = vec ? (n / 4) : n;
    const size_t lanes = std::max<size_t>(kWg, std::min(kMaxLanes, (items + kWg - 1) / kWg * kWg));
    const bool half = !exact && tp_bf16_env();
    const bool recording = (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording);
    const bool virt_sync = (!impl_->distinct_devices && !recording);

    // 1. Publish this rank's partial into host buffer [rank][k & 1].
    if (half) {
        q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
            const uint32_t k = *counter + 1;
            uint16_t* m = reinterpret_cast<uint16_t*>(mine + static_cast<size_t>(k & 1u) * cap);
            const size_t step = it.get_global_range(0);
            if (vec) {
                auto* m4 = reinterpret_cast<sycl::vec<uint16_t, 4>*>(m);
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const sycl::float4 x = v4[i];
                    const sycl::vec<uint16_t, 4> h(to_bf16(x.x()), to_bf16(x.y()), to_bf16(x.z()), to_bf16(x.w()));
                    m4[i] = h;
                    if (nr == 2) v4[i] = sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                }
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const uint16_t h = to_bf16(v[i]);
                    m[i] = h;
                    if (nr == 2) v[i] = from_bf16(h);
                }
            }
        });
    } else {
        q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
            const uint32_t k = *counter + 1;
            float* m = mine + static_cast<size_t>(k & 1u) * cap;
            const size_t step = it.get_global_range(0);
            if (vec) {
                auto* m4 = reinterpret_cast<sycl::float4*>(m);
                const auto* v4 = reinterpret_cast<const sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) m4[i] = v4[i];
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) m[i] = v[i];
            }
        });
    }

    // 2. Signal this rank's flag, then wait for all peer ranks to publish k.
    // On distinct physical GPUs, fuse the peer spin-wait directly into the reduction kernel when either nr == 2 or the
    // launch uses <= 4 work-groups (all small decode sizes up to n=4096 floats): eliminating the separate single_task
    // barrier kernel saves ~5-7 us/exchange in SYCL command_graph replays (~0.6 ms/token across 80-96 layers).
    const bool fuse_wait = !virt_sync && (nr == 2 || lanes <= static_cast<size_t>(4) * kWg);
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    } else {
        enqueue_signal_flag(q, myflag, counter, 0);
        if (!fuse_wait) enqueue_wait_peers(q, nr, rank, flags, fail, counter, 0);
    }

    // 3. Reduce in strict canonical rank order (0..nr-1) so all N GPUs hold bit-identical IEEE-754 sums.
    if (nr == 2) {
        const float* other = base + static_cast<size_t>(1 - rank) * 2u * cap;
        const uint32_t* otherflag = flags + 16 * (1 - rank);
        q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
            const uint32_t k = *counter + 1;
            if (fuse_wait) {
                if (it.get_local_id(0) == 0) {
                    uint32_t spins = 0;
                    while (read_host_u32(otherflag) < k && read_host_u32(fail) == 0) {
                        if (++spins >= kSpinMax) {
                            *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            const float* o = other + static_cast<size_t>(k & 1u) * cap;
            const size_t step = it.get_global_range(0);
            if (half) {
                const auto* o16 = reinterpret_cast<const uint16_t*>(o);
                if (vec) {
                    const auto* o4 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(o16);
                    auto* v4 = reinterpret_cast<sycl::float4*>(v);
                    for (size_t i = it.get_global_id(0); i < items; i += step) {
                        const sycl::vec<uint16_t, 4> h = o4[i];
                        v4[i] += sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                    }
                } else {
                    for (size_t i = it.get_global_id(0); i < items; i += step) v[i] += from_bf16(o16[i]);
                }
            } else if (vec) {
                const auto* o4 = reinterpret_cast<const sycl::float4*>(o);
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) v4[i] += o4[i];
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) v[i] += o[i];
            }
        });
    } else {
        q.parallel_for(sycl::nd_range<1>(lanes, kWg), [=](sycl::nd_item<1> it) {
            const uint32_t k = *counter + 1;
            if (fuse_wait) {
                if (it.get_local_id(0) == 0) {
                    for (int p = 0; p < nr; ++p) {
                        if (p == rank) continue;
                        const uint32_t* pflag = flags + 16 * p;
                        uint32_t spins = 0;
                        while (read_host_u32(pflag) < k && read_host_u32(fail) == 0) {
                            if (++spins >= kSpinMax) {
                                *reinterpret_cast<volatile uint32_t*>(fail) = 1;
                                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                            }
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            const size_t parity_off = static_cast<size_t>(k & 1u) * cap;
            const size_t step = it.get_global_range(0);
            if (half) {
                if (vec) {
                    auto* v4 = reinterpret_cast<sycl::float4*>(v);
                    for (size_t i = it.get_global_id(0); i < items; i += step) {
                        sycl::float4 acc(0.0f);
                        for (int p = 0; p < nr; ++p) {
                            const auto* p16 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(
                                base + static_cast<size_t>(p) * 2u * cap + parity_off);
                            const sycl::vec<uint16_t, 4> h = p16[i];
                            acc += sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                        }
                        v4[i] = acc;
                    }
                } else {
                    for (size_t i = it.get_global_id(0); i < items; i += step) {
                        float acc = 0.0f;
                        for (int p = 0; p < nr; ++p) {
                            const auto* p16 =
                                reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * 2u * cap + parity_off);
                            acc += from_bf16(p16[i]);
                        }
                        v[i] = acc;
                    }
                }
            } else if (vec) {
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    const auto* p0 = reinterpret_cast<const sycl::float4*>(base + parity_off);
                    sycl::float4 acc = p0[i];
                    for (int p = 1; p < nr; ++p) {
                        const auto* pp = reinterpret_cast<const sycl::float4*>(
                            base + static_cast<size_t>(p) * 2u * cap + parity_off);
                        acc += pp[i];
                    }
                    v4[i] = acc;
                }
            } else {
                for (size_t i = it.get_global_id(0); i < items; i += step) {
                    float acc = base[parity_off + i];
                    for (int p = 1; p < nr; ++p) acc += base[static_cast<size_t>(p) * 2u * cap + parity_off + i];
                    v[i] = acc;
                }
            }
        });
    }

    // 4. Advance exchange counter once all lanes finish reading peers' buffers.
    q.single_task([=] { *counter = *counter + 1; });
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    }
}

void TpComm::allreduce_bulk(float* v, size_t n, int rank, void* stream, int bf16) {
    const int nr = impl_->info.nranks;
    if (nr <= 1 || n == 0) return;
    if (bf16 < 0) bf16 = tp_bulk_bf16() ? 1 : 0;

#if STRATA_ONECCL && !defined(_WIN32)
    // Route eager FP32 bulk AllReduce to oneCCL 2022.x when active. (BF16 takes float* inputs and uses HostRing's
    // fused FP32->BF16 pack + canonical sum for bit-exact parity across all N ranks.)
    if (impl_->info.bulk_backend == TpBackend::OneCcl && impl_->ccl_active && bf16 == 0) {
        sycl::queue& q = Q(stream);
        const auto& api = ccl_abi::load_api();
        if (api.allreduce(v, v, n, ccl_abi::kFloat32, ccl_abi::kSum,
                          impl_->ccl_comms[static_cast<size_t>(rank)], &q) != ccl_abi::kSuccess &&
            impl_->fail != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        }
        return;
    }
#endif

    if (n > impl_->cap) {
        for (size_t off = 0; off < n; off += impl_->cap)
            allreduce_bulk(v + off, std::min(impl_->cap, n - off), rank, stream, bf16);
        return;
    }
    sycl::queue& q = Q(stream);
    float* in = impl_->scratch[static_cast<size_t>(rank)];
    if (in == nullptr) {
        *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        return;
    }
    const uint32_t k = ++impl_->host_k[static_cast<size_t>(rank)];
    const size_t cap = impl_->cap;
    const size_t parity_off = static_cast<size_t>(k & 1u) * cap;
    float* base = impl_->buf;
    float* mine = base + static_cast<size_t>(rank) * 2u * cap + parity_off;
    uint32_t* flags = impl_->bulk_flag;
    uint32_t* myflag = flags + 16 * rank;
    uint32_t* fail = impl_->fail;
    const bool vec = (n % 4 == 0) && (reinterpret_cast<uintptr_t>(v) % 16 == 0);
    const bool virt_sync = !impl_->distinct_devices;

    if (bf16 != 0) {
        auto* out16 = reinterpret_cast<uint16_t*>(in);
        uint16_t* in16 = out16 + cap;
        auto* m16 = reinterpret_cast<uint16_t*>(mine);
        const bool vec16 = vec && (cap % 4 == 0);
        if (vec16) {
            auto* v4 = reinterpret_cast<sycl::float4*>(v);
            auto* h4 = reinterpret_cast<sycl::vec<uint16_t, 4>*>(out16);
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
                const sycl::float4 x = v4[i];
                const sycl::vec<uint16_t, 4> h(to_bf16(x.x()), to_bf16(x.y()), to_bf16(x.z()), to_bf16(x.w()));
                h4[i] = h;
                if (nr == 2) v4[i] = sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
            });
        } else {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                const uint16_t h = to_bf16(v[i]);
                out16[i] = h;
                if (nr == 2) v[i] = from_bf16(h);
            });
        }
        q.memcpy(m16, out16, n * sizeof(uint16_t));
        if (virt_sync) {
            q.wait();
            impl_->virtual_barrier();
        } else {
            enqueue_signal_flag(q, myflag, nullptr, k);
            enqueue_wait_peers(q, nr, rank, flags, fail, nullptr, k);
        }

        if (nr == 2) {
            const auto* o16 = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(1 - rank) * 2u * cap + parity_off);
            q.memcpy(in16, o16, n * sizeof(uint16_t));
            if (vec16) {
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                const auto* h4 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(in16);
                q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
                    const sycl::vec<uint16_t, 4> h = h4[i];
                    v4[i] += sycl::float4(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                });
            } else {
                q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { v[i] += from_bf16(in16[i]); });
            }
        } else {
            // Canonical order 0..nr-1 so all N GPUs hold bit-identical BF16 sums (reuse local out16 for p == rank).
            for (int p = 0; p < nr; ++p) {
                const uint16_t* src16 = out16;
                if (p != rank) {
                    const auto* p16 =
                        reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(p) * 2u * cap + parity_off);
                    q.memcpy(in16, p16, n * sizeof(uint16_t));
                    src16 = in16;
                }
                const bool first = (p == 0);
                if (vec16) {
                    auto* v4 = reinterpret_cast<sycl::float4*>(v);
                    const auto* h4 = reinterpret_cast<const sycl::vec<uint16_t, 4>*>(src16);
                    q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) {
                        const sycl::vec<uint16_t, 4> h = h4[i];
                        const sycl::float4 fv(from_bf16(h.x()), from_bf16(h.y()), from_bf16(h.z()), from_bf16(h.w()));
                        v4[i] = first ? fv : (v4[i] + fv);
                    });
                } else {
                    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                        const float fv = from_bf16(src16[i]);
                        v[i] = first ? fv : (v[i] + fv);
                    });
                }
            }
        }
        if (virt_sync) {
            q.wait();
            impl_->virtual_barrier();
        }
        return;
    }

    // FP32 bulk exchange via DMA copy out -> flag -> wait peers -> DMA copies in & canonical sum.
    q.memcpy(mine, v, n * sizeof(float));
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    } else {
        enqueue_signal_flag(q, myflag, nullptr, k);
        enqueue_wait_peers(q, nr, rank, flags, fail, nullptr, k);
    }

    if (nr == 2) {
        const float* other = base + static_cast<size_t>(1 - rank) * 2u * cap + parity_off;
        q.memcpy(in, other, n * sizeof(float));
        if (vec) {
            auto* v4 = reinterpret_cast<sycl::float4*>(v);
            const auto* i4 = reinterpret_cast<const sycl::float4*>(in);
            q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { v4[i] += i4[i]; });
        } else {
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { v[i] += in[i]; });
        }
    } else {
        for (int p = 0; p < nr; ++p) {
            if (p == 0 && rank == 0) continue;   // v already holds rank 0's partial
            const float* src_p = base + static_cast<size_t>(p) * 2u * cap + parity_off;
            q.memcpy(in, src_p, n * sizeof(float));
            const bool first = (p == 0);
            if (vec) {
                auto* v4 = reinterpret_cast<sycl::float4*>(v);
                const auto* i4 = reinterpret_cast<const sycl::float4*>(in);
                q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { v4[i] = first ? i4[i] : (v4[i] + i4[i]); });
            } else {
                q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { v[i] = first ? in[i] : (v[i] + in[i]); });
            }
        }
    }
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    }
}

void TpComm::allgather(const float* send, float* recv, size_t count, int rank, void* stream) {
    const int nr = impl_->info.nranks;
    if (count == 0) return;
    sycl::queue& q = Q(stream);
    if (nr <= 1) {
        if (send != recv) q.memcpy(recv, send, count * sizeof(float));
        return;
    }
    const bool recording = (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording);
#if STRATA_ONECCL && !defined(_WIN32)
    if (impl_->ccl_active && ((!recording && impl_->info.bulk_backend == TpBackend::OneCcl) ||
                              (recording && impl_->info.graph_backend == TpBackend::OneCcl))) {
        const auto& api = ccl_abi::load_api();
        if (api.allgather(send, recv, count, ccl_abi::kFloat32,
                          impl_->ccl_comms[static_cast<size_t>(rank)], &q) != ccl_abi::kSuccess &&
            impl_->fail != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        }
        return;
    }
#endif
    const size_t cap = impl_->cap;
    const bool virt_sync = (!impl_->distinct_devices && !recording);
    if (count > cap) {
        for (size_t off = 0; off < count; off += cap) {
            const size_t chunk = std::min(cap, count - off);
            // Gather chunk into temporary or per-rank offset: place rank p's [off, off+chunk) at recv[p*count + off].
            uint32_t* counter = recording ? impl_->counter[static_cast<size_t>(rank)] : nullptr;
            const uint32_t hk = recording ? 0u : ++impl_->host_k[static_cast<size_t>(rank)];
            float* base = impl_->buf;
            float* mine = base + static_cast<size_t>(rank) * 2u * cap;
            uint32_t* flags = recording ? impl_->flag : impl_->bulk_flag;
            uint32_t* myflag = flags + 16 * rank;
            uint32_t* fail = impl_->fail;
            const float* src_chunk = send + off;
            if (recording) {
                q.parallel_for(sycl::range<1>(chunk), [=](sycl::id<1> i) {
                    const uint32_t k = *counter + 1;
                    mine[static_cast<size_t>(k & 1u) * cap + i[0]] = src_chunk[i[0]];
                });
            } else {
                q.memcpy(mine + static_cast<size_t>(hk & 1u) * cap, src_chunk, chunk * sizeof(float));
            }
            if (virt_sync) {
                q.wait();
                impl_->virtual_barrier();
            } else {
                enqueue_signal_flag(q, myflag, counter, hk);
                enqueue_wait_peers(q, nr, rank, flags, fail, counter, hk);
            }
            if (recording) {
                q.parallel_for(sycl::range<1>(chunk), [=](sycl::id<1> i) {
                    const uint32_t k = *counter + 1;
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    const size_t poff = static_cast<size_t>(k & 1u) * cap;
                    for (int p = 0; p < nr; ++p)
                        recv[static_cast<size_t>(p) * count + off + i[0]] =
                            base[static_cast<size_t>(p) * 2u * cap + poff + i[0]];
                });
                q.single_task([=] { *counter = *counter + 1; });
            } else {
                const size_t poff = static_cast<size_t>(hk & 1u) * cap;
                for (int p = 0; p < nr; ++p) {
                    float* dst_p = recv + static_cast<size_t>(p) * count + off;
                    if (p == rank) {
                        if (dst_p != src_chunk) q.memcpy(dst_p, src_chunk, chunk * sizeof(float));
                    } else {
                        q.memcpy(dst_p, base + static_cast<size_t>(p) * 2u * cap + poff, chunk * sizeof(float));
                    }
                }
                if (virt_sync) {
                    q.wait();
                    impl_->virtual_barrier();
                }
            }
        }
        return;
    }

    uint32_t* counter = recording ? impl_->counter[static_cast<size_t>(rank)] : nullptr;
    const uint32_t hk = recording ? 0u : ++impl_->host_k[static_cast<size_t>(rank)];
    float* base = impl_->buf;
    float* mine = base + static_cast<size_t>(rank) * 2u * cap;
    uint32_t* flags = recording ? impl_->flag : impl_->bulk_flag;
    uint32_t* myflag = flags + 16 * rank;
    uint32_t* fail = impl_->fail;
    if (recording) {
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            const uint32_t k = *counter + 1;
            mine[static_cast<size_t>(k & 1u) * cap + i[0]] = send[i[0]];
        });
    } else {
        q.memcpy(mine + static_cast<size_t>(hk & 1u) * cap, send, count * sizeof(float));
    }
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    } else {
        enqueue_signal_flag(q, myflag, counter, hk);
        enqueue_wait_peers(q, nr, rank, flags, fail, counter, hk);
    }
    if (recording) {
        q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            const uint32_t k = *counter + 1;
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            const size_t poff = static_cast<size_t>(k & 1u) * cap;
            for (int p = 0; p < nr; ++p)
                recv[static_cast<size_t>(p) * count + i[0]] =
                    base[static_cast<size_t>(p) * 2u * cap + poff + i[0]];
        });
        q.single_task([=] { *counter = *counter + 1; });
    } else {
        const size_t poff = static_cast<size_t>(hk & 1u) * cap;
        for (int p = 0; p < nr; ++p) {
            float* dst_p = recv + static_cast<size_t>(p) * count;
            if (p == rank) {
                if (dst_p != send) q.memcpy(dst_p, send, count * sizeof(float));
            } else {
                q.memcpy(dst_p, base + static_cast<size_t>(p) * 2u * cap + poff, count * sizeof(float));
            }
        }
        if (virt_sync) {
            q.wait();
            impl_->virtual_barrier();
        }
    }
}

void TpComm::reduce_scatter(const float* send, float* recv, size_t recv_count, int rank, void* stream) {
    const int nr = impl_->info.nranks;
    if (recv_count == 0) return;
    sycl::queue& q = Q(stream);
    if (nr <= 1) {
        if (send != recv) q.memcpy(recv, send, recv_count * sizeof(float));
        return;
    }
    const bool recording = (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording);
#if STRATA_ONECCL && !defined(_WIN32)
    if (impl_->ccl_active && ((!recording && impl_->info.bulk_backend == TpBackend::OneCcl) ||
                              (recording && impl_->info.graph_backend == TpBackend::OneCcl))) {
        const auto& api = ccl_abi::load_api();
        if (api.reduce_scatter(send, recv, recv_count, ccl_abi::kFloat32, ccl_abi::kSum,
                               impl_->ccl_comms[static_cast<size_t>(rank)], &q) != ccl_abi::kSuccess &&
            impl_->fail != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        }
        return;
    }
#endif
    // HostRing ReduceScatter: chunk across recv_count so each round uses nr * chunk <= cap floats per rank.
    const size_t cap = impl_->cap;
    const size_t max_chunk = std::max<size_t>(1, cap / static_cast<size_t>(nr));
    const bool virt_sync = (!impl_->distinct_devices && !recording);
    for (size_t off = 0; off < recv_count; off += max_chunk) {
        const size_t chunk = std::min(max_chunk, recv_count - off);
        uint32_t* counter = recording ? impl_->counter[static_cast<size_t>(rank)] : nullptr;
        const uint32_t hk = recording ? 0u : ++impl_->host_k[static_cast<size_t>(rank)];
        float* base = impl_->buf;
        float* mine = base + static_cast<size_t>(rank) * 2u * cap;
        uint32_t* flags = recording ? impl_->flag : impl_->bulk_flag;
        uint32_t* myflag = flags + 16 * rank;
        uint32_t* fail = impl_->fail;

        if (recording) {
            q.parallel_for(sycl::range<1>(static_cast<size_t>(nr) * chunk), [=](sycl::id<1> idx) {
                const uint32_t k = *counter + 1;
                const size_t id = idx[0];
                const size_t dst_r = id / chunk;
                const size_t j = id % chunk;
                mine[static_cast<size_t>(k & 1u) * cap + id] = send[dst_r * recv_count + off + j];
            });
        } else {
            const size_t poff = static_cast<size_t>(hk & 1u) * cap;
            // Only publish peer destination slices (dst_r != rank) over PCIe; local slice stays in VRAM.
            for (int dst_r = 0; dst_r < nr; ++dst_r) {
                if (dst_r == rank) continue;
                q.memcpy(mine + poff + static_cast<size_t>(dst_r) * chunk,
                         send + static_cast<size_t>(dst_r) * recv_count + off, chunk * sizeof(float));
            }
        }
        if (virt_sync) {
            q.wait();
            impl_->virtual_barrier();
        } else {
            enqueue_signal_flag(q, myflag, counter, hk);
            enqueue_wait_peers(q, nr, rank, flags, fail, counter, hk);
        }

        if (recording) {
            q.parallel_for(sycl::range<1>(chunk), [=](sycl::id<1> i) {
                const uint32_t k = *counter + 1;
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                const size_t poff = static_cast<size_t>(k & 1u) * cap + static_cast<size_t>(rank) * chunk;
                float acc = base[poff + i[0]];
                for (int p = 1; p < nr; ++p) acc += base[static_cast<size_t>(p) * 2u * cap + poff + i[0]];
                recv[off + i[0]] = acc;
            });
            q.single_task([=] { *counter = *counter + 1; });
        } else {
            // DMA each peer's slice into device scratch and accumulate in canonical rank order (0..nr-1) in VRAM;
            // read rank's own slice directly from `send` in VRAM (saves 1 PCIe write + 1 PCIe read per rank).
            float* in = impl_->scratch[static_cast<size_t>(rank)];
            const size_t poff = static_cast<size_t>(hk & 1u) * cap + static_cast<size_t>(rank) * chunk;
            const float* local_src = send + static_cast<size_t>(rank) * recv_count + off;
            float* dst_out = recv + off;
            if (in != nullptr) {
                const bool vec_dst = (chunk % 4 == 0) && (reinterpret_cast<uintptr_t>(dst_out) % 16 == 0);
                for (int p = 0; p < nr; ++p) {
                    const float* src_p = local_src;
                    if (p != rank) {
                        q.memcpy(in, base + static_cast<size_t>(p) * 2u * cap + poff, chunk * sizeof(float));
                        src_p = in;
                    }
                    const bool first = (p == 0);
                    const bool vec = vec_dst && (reinterpret_cast<uintptr_t>(src_p) % 16 == 0);
                    if (vec) {
                        auto* d4 = reinterpret_cast<sycl::float4*>(dst_out);
                        const auto* s4 = reinterpret_cast<const sycl::float4*>(src_p);
                        q.parallel_for(sycl::range<1>(chunk / 4), [=](sycl::id<1> i) {
                            d4[i] = first ? s4[i] : (d4[i] + s4[i]);
                        });
                    } else {
                        q.parallel_for(sycl::range<1>(chunk), [=](sycl::id<1> i) {
                            dst_out[i] = first ? src_p[i] : (dst_out[i] + src_p[i]);
                        });
                    }
                }
            } else {
                q.parallel_for(sycl::range<1>(chunk), [=](sycl::id<1> i) {
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                    float acc = (rank == 0) ? local_src[i[0]] : base[poff + i[0]];
                    for (int p = 1; p < nr; ++p) {
                        acc += (p == rank) ? local_src[i[0]] : base[static_cast<size_t>(p) * 2u * cap + poff + i[0]];
                    }
                    dst_out[i[0]] = acc;
                });
            }
            if (virt_sync) {
                q.wait();
                impl_->virtual_barrier();
            }
        }
    }
}

void TpComm::alltoallv(const float* send, const size_t* send_counts, float* recv, const size_t* recv_counts, int rank,
                       void* stream) {
    const int nr = impl_->info.nranks;
    sycl::queue& q = Q(stream);
    if (nr <= 1) {
        const size_t cnt = (send_counts != nullptr) ? send_counts[0] : 0u;
        if (cnt > 0 && send != recv) q.memcpy(recv, send, cnt * sizeof(float));
        return;
    }

#if STRATA_ONECCL && !defined(_WIN32)
    if (impl_->info.bulk_backend == TpBackend::OneCcl && impl_->ccl_active) {
        const auto& api = ccl_abi::load_api();
        if (api.alltoallv(send, send_counts, recv, recv_counts, ccl_abi::kFloat32,
                          impl_->ccl_comms[static_cast<size_t>(rank)], &q) != ccl_abi::kSuccess &&
            impl_->fail != nullptr) {
            *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        }
        return;
    }
#endif

    // HostRing uneven AllToAllV:
    //  1. Local self-slice (dst == rank) stays in VRAM via fast device-to-device memcpy (0 PCIe bytes!).
    //  2. Remote-only slices (dst != rank) are packed contiguously into host USM buf[rank][parity], with packed
    //     offsets published in a2a_off[rank][parity][dst].
    //  3. After peers publish, gather remote incoming slices (src != rank) using vectorized float4 when aligned.
    const AllToAllPlan plan = compute_alltoall_plan(nr, send_counts, recv_counts);
    const size_t cap = impl_->cap;
    const size_t self_send = send_counts[rank];
    const size_t remote_send = plan.total_send - self_send;
    if (remote_send > cap) {
        *reinterpret_cast<volatile uint32_t*>(impl_->fail) = 1u;
        return;
    }
    const uint32_t k = ++impl_->host_k[static_cast<size_t>(rank)];
    const size_t par = static_cast<size_t>(k & 1u);
    const size_t poff = par * cap;
    float* base = impl_->buf;
    float* mine = base + static_cast<size_t>(rank) * 2u * cap + poff;
    size_t* off_table = impl_->a2a_off;
    size_t* my_offs = off_table + (static_cast<size_t>(rank) * 2u + par) * static_cast<size_t>(nr);

    std::array<size_t, kTpCommMaxRanks> packed_send_off{};
    size_t cur_pack = 0;
    for (int dst = 0; dst < nr; ++dst) {
        packed_send_off[static_cast<size_t>(dst)] = cur_pack;
        if (dst != rank) cur_pack += send_counts[dst];
    }

    // Publish remote destination offsets on queue before flag release.
    q.single_task([=] {
        for (int dst = 0; dst < nr; ++dst) my_offs[dst] = packed_send_off[static_cast<size_t>(dst)];
    });
    // Copy remote segments (dst != rank) to host USM in at most two contiguous DMA transfers (before & after self).
    const size_t pre_elems = plan.send_off[static_cast<size_t>(rank)];
    const size_t post_src_off = pre_elems + self_send;
    const size_t post_elems = plan.total_send - post_src_off;
    if (pre_elems > 0) q.memcpy(mine, send, pre_elems * sizeof(float));
    if (post_elems > 0) q.memcpy(mine + pre_elems, send + post_src_off, post_elems * sizeof(float));
    // Local self-transfer stays purely in VRAM!
    if (self_send > 0) {
        q.memcpy(recv + plan.recv_off[static_cast<size_t>(rank)], send + pre_elems, self_send * sizeof(float));
    }

    const bool virt_sync = !impl_->distinct_devices;
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    } else {
        enqueue_signal_flag(q, impl_->bulk_flag + 16 * rank, nullptr, k);
        enqueue_wait_peers(q, nr, rank, impl_->bulk_flag, impl_->fail, nullptr, k);
    }

    // Gather incoming remote segments (src != rank) from each peer's host USM into `recv`.
    for (int src = 0; src < nr; ++src) {
        if (src == rank) continue;
        const size_t cnt = recv_counts[src];
        if (cnt == 0) continue;
        float* dst_ptr = recv + plan.recv_off[static_cast<size_t>(src)];
        const size_t src_base_idx = static_cast<size_t>(src) * 2u * cap + poff;
        const size_t off_slot = (static_cast<size_t>(src) * 2u + par) * static_cast<size_t>(nr) + static_cast<size_t>(rank);
        const bool vec = (cnt % 4 == 0) && (reinterpret_cast<uintptr_t>(dst_ptr) % 16 == 0);
        if (vec) {
            q.parallel_for(sycl::range<1>(cnt / 4), [=](sycl::id<1> idx) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                const size_t src_off = off_table[off_slot];
                const float* sp = base + src_base_idx + src_off;
                const size_t i = idx[0] * 4;
                reinterpret_cast<sycl::float4*>(dst_ptr)[idx[0]] = sycl::float4(sp[i], sp[i + 1], sp[i + 2], sp[i + 3]);
            });
        } else {
            q.parallel_for(sycl::range<1>(cnt), [=](sycl::id<1> idx) {
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
                const size_t src_off = off_table[off_slot];
                dst_ptr[idx[0]] = base[src_base_idx + src_off + idx[0]];
            });
        }
    }
    if (virt_sync) {
        q.wait();
        impl_->virtual_barrier();
    }
}

}  // namespace strata::kernels
