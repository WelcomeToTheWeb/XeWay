// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/i8_gemm.cpp - see i8_gemm.hpp.
//
// RTX 4070, 2026-11-06: the removed own int8 kernel took 0.595 ms for 4115 x 3072 x 3072;
// cuBLAS took 0.407 ms. Use the library or the fused library kernels below instead.
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/autoround4.hpp"
#include "strata/kernels/autoround_g64.hpp"
#include "strata/kernels/mxfp4.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "strata/core/per_device.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/platform/env.hpp"
#include "device_target.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <string>

#if STRATA_CUTLASS
#include "i8_gemm_cutlass.hpp"
#endif
#if STRATA_CUTLASS || STRATA_HIP_KITCHEN
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif
#if STRATA_ONEDNN_I8
#include "strata/kernels/onednn.hpp"
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#endif
#if STRATA_HIP_KITCHEN
#include "hip_kitchen.hpp"

#include <cstdio>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#endif

#include <chrono>

namespace strata::kernels {

namespace {

#if STRATA_CUTLASS
// CUTLASS's kernel (i8_gemm_cutlass.cu) through NVIDIA's driver, which the SYCL runtime's CUDA backend has loaded:
// the driver's C entry points by name (their ABI is fixed; cuda.h is not needed), the module loaded in the GPU's
// primary context, which is the SYCL runtime's.
using CUfunction = struct CUfunc_st*;
struct Driver {
    int (*retain)(CUcontext*, CUdevice) = nullptr;
    int (*push)(CUcontext) = nullptr;
    int (*pop)(CUcontext*) = nullptr;
    int (*attr)(int*, int, CUdevice) = nullptr;
    int (*load)(CUmodule*, const void*) = nullptr;
    int (*function)(CUfunction*, CUmodule, const char*) = nullptr;
    int (*fn_attr)(CUfunction, int, int) = nullptr;
    int (*to_host)(void*, CUdeviceptr, size_t) = nullptr;
    int (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**,
                  void**) = nullptr;
};

const Driver* driver() {
    static const Driver d = [] {
        Driver r;
#if defined(_WIN32)
        HMODULE h = LoadLibraryA("nvcuda.dll");
        const auto sym = [h](const char* n) { return h ? (void*) GetProcAddress(h, n) : nullptr; };
#else
        void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        const auto sym = [h](const char* n) { return h ? dlsym(h, n) : nullptr; };
#endif
        r.retain = (decltype(r.retain)) sym("cuDevicePrimaryCtxRetain");
        r.push = (decltype(r.push)) sym("cuCtxPushCurrent_v2");
        r.pop = (decltype(r.pop)) sym("cuCtxPopCurrent_v2");
        r.attr = (decltype(r.attr)) sym("cuDeviceGetAttribute");
        r.load = (decltype(r.load)) sym("cuModuleLoadData");
        r.function = (decltype(r.function)) sym("cuModuleGetFunction");
        r.fn_attr = (decltype(r.fn_attr)) sym("cuFuncSetAttribute");
        r.launch = (decltype(r.launch)) sym("cuLaunchKernel");
        r.to_host = (decltype(r.to_host)) sym("cuMemcpyDtoH_v2");
        return r;
    }();
    const bool ok = d.retain && d.push && d.pop && d.attr && d.load && d.function && d.fn_attr && d.launch && d.to_host;
    return ok ? &d : nullptr;
}

struct Cutlass {
    CUcontext ctx = nullptr;
    int sm_count = 0;
    unsigned avail_mask = 0;
    CUfunction fn[cutlass_i8::kKernels] = {};   // null: the GPU takes none of the code built, or not that kernel
    int smem[cutlass_i8::kKernels] = {};        // the dynamic local memory each function was allowed
    bool any() const { return avail_mask != 0u; }
};

// The kernels' code for `dev`: the cubin of the highest architecture of its major version it runs (an sm_80 cubin runs
// on an sm_86 or sm_89 GPU), else the PTX where the GPU is as new (its driver compiles it), loaded once a GPU.  A kernel
// is taken where the device compile's sizes of its local memory and parameters are the host compile's (the host's
// parameters are then its argument) and the GPU gives a work-group that local memory.
const Cutlass& cutlass_of(sycl::queue& q) {
    static core::PerDevice<Cutlass> of;
    return of.get(q.get_device(), [&q] {
        Cutlass c;
        const Driver* d = driver();
        if (d == nullptr || q.get_device().get_backend() != sycl::backend::ext_oneapi_cuda) return c;
        const CUdevice dev = sycl::get_native<sycl::backend::ext_oneapi_cuda>(q.get_device());
        int major = 0, minor = 0, optin = 0, sm_count = 0;
        // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR (75), _MINOR (76), MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (97),
        // MULTIPROCESSOR_COUNT (16)
        if (d->attr(&major, 75, dev) || d->attr(&minor, 76, dev) || d->attr(&optin, 97, dev)) return c;
        if (d->attr(&sm_count, 16, dev) == 0 && sm_count > 0) c.sm_count = sm_count;
        const int cc = major * 10 + minor;
        int pick = -1;
        for (int i = 0; i < cutlass_i8::count; ++i) {
            const int sm = cutlass_i8::sm[i];
            const bool runs = cutlass_i8::ptx[i] ? sm <= cc : sm / 10 == major && sm <= cc;
            // a cubin before the PTX; a newer architecture's before an older one's
            if (runs && (pick < 0 || (cutlass_i8::ptx[pick] && !cutlass_i8::ptx[i]) ||
                         (cutlass_i8::ptx[pick] == cutlass_i8::ptx[i] && sm > cutlass_i8::sm[pick])))
                pick = i;
        }
        if (pick < 0 || d->retain(&c.ctx, dev) || d->push(c.ctx)) return Cutlass{};
        constexpr size_t K = cutlass_i8::kKernels;
        unsigned host[2 * K], sizes[2 * K] = {};
        cutlass_i8::sizes(host);
        CUmodule m = nullptr;
        CUfunction fs = nullptr;
        auto* out = sycl::malloc_device<unsigned>(2 * K, q);
        void* sargs[] = {static_cast<void*>(&out)};
        if (out != nullptr && !d->load(&m, cutlass_i8::image[pick]) &&
            !d->function(&fs, m, "strata_i8_gemm_sizes") &&
            !d->launch(fs, 1, 1, 1, 1, 1, 1, 0, nullptr, sargs, nullptr) &&
            !d->to_host(sizes, reinterpret_cast<CUdeviceptr>(out), sizeof sizes)) {
            for (size_t k = 0; k < K; ++k) {
                const std::string name = "strata_i8_gemm_bf16_" + std::to_string(k);
                const unsigned smem = sizes[2 * k], bytes = sizes[2 * k + 1];
                CUfunction f = nullptr;
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES for the local memory
                if (smem == host[2 * k] && bytes == host[2 * k + 1] && (int) smem <= optin &&
                    !d->function(&f, m, name.c_str()) && !d->fn_attr(f, 8, (int) smem)) {
                    c.fn[k] = f;
                    c.smem[k] = (int) smem;
                    c.avail_mask |= (1u << k);
                }
            }
        }
        CUcontext was = nullptr;
        d->pop(&was);
        if (out != nullptr) sycl::free(out, q);
        return c;
    });
}

// Y through CUTLASS's kernel on q's CUDA stream; false (nothing launched) where it takes no such product.
bool cutlass_gemm(sycl::queue& q, cutlass_i8::Problem p) {
    const Cutlass& c = cutlass_of(q);
    if (!c.any()) return false;
    p.sm_count = c.sm_count;
    cutlass_i8::Launch l;
    if (!cutlass_i8::params(p, l, c.avail_mask) || c.fn[l.kernel] == nullptr) return false;
    const Driver* d = driver();
    if (d->push(c.ctx)) return false;
    void* args[] = {l.params};
    const CUstream s = sycl::get_native<sycl::backend::ext_oneapi_cuda>(q);
    const int rc = d->launch(c.fn[l.kernel], l.grid[0], l.grid[1], l.grid[2], l.threads, 1, 1,
                             (unsigned) c.smem[l.kernel], s, args, nullptr);
    CUcontext was = nullptr;
    d->pop(&was);
    return rc == 0;
}
#endif

#if STRATA_HIP_KITCHEN
// comfy-kitchen's int8 product on AMD GPUs with WMMA, in its module (src/kernels/hip/kitchen_module.cpp), opened at an
// AMD GPU's first product from the engine's folder or its lib/; null where it does not open (no HIP runtime here),
// said once.
using KitchenFn = int (*)(const int8_t*, const int8_t*, uint16_t*, const float*, const float*, const float*, int64_t,
                          int64_t, int64_t, int64_t, void*);
using KitchenTiledExFn = int (*)(const int8_t*, const int8_t*, uint16_t*, const float*, const float*, const float*,
                                 int64_t, int64_t, int64_t, int64_t, int, void*);

KitchenFn kitchen_tiled = nullptr;          // the entry taking X in its tiles (strata_kitchen_i8_gemm_tiled)
KitchenTiledExFn kitchen_tiled_ex = nullptr;   // tiled X + optional PackedInt8B (strata_kitchen_i8_gemm_tiled_ex)
using KitchenAttnFn = int (*)(const uint16_t*, const uint16_t*, const uint16_t*, int64_t, int64_t, int64_t, int64_t,
                              int64_t, uint16_t*, void*);
KitchenAttnFn kitchen_attn = nullptr;   // its int8 attention (strata_kitchen_attn)

KitchenFn kitchen_module() {
    static KitchenFn fn = nullptr;
    KitchenFn& tiled = kitchen_tiled;
    KitchenTiledExFn& tiled_ex = kitchen_tiled_ex;
    static std::once_flag once;
    std::call_once(once, [] {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
        const char* name = "libxestrata_hip_kitchen.so";
        std::string why = "not found";
        for (const fs::path& p : {dir / name, dir / "lib" / name}) {
            if (!fs::exists(p, ec)) continue;
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h == nullptr) {
                const char* e = dlerror();
                why = e != nullptr ? e : p.string();
                continue;
            }
            fn = reinterpret_cast<KitchenFn>(dlsym(h, "strata_kitchen_i8_gemm"));
            tiled = reinterpret_cast<KitchenFn>(dlsym(h, "strata_kitchen_i8_gemm_tiled"));
            tiled_ex = reinterpret_cast<KitchenTiledExFn>(dlsym(h, "strata_kitchen_i8_gemm_tiled_ex"));
            kitchen_attn = reinterpret_cast<KitchenAttnFn>(dlsym(h, "strata_kitchen_attn"));
            if (fn != nullptr && tiled != nullptr) return;
            fn = nullptr;
            why = p.string() + ": no strata_kitchen_i8_gemm";
        }
        platform::downgrade("i8_gemm.kitchen", "comfy-kitchen's int8 product module did not open (" + why +
                                               "): the library's product");
    });
    return fn;
}

// Whether q's GPU takes comfy-kitchen's product: a small one (ones by ones, 128 a sum) made and read back once a GPU,
// which fails where the module has no code for the GPU's architecture.
bool kitchen_ok(sycl::queue& q) {
    static core::PerDevice<int> of;
    return of.get(q.get_device(), [&q] {
        const KitchenFn fn = q.get_device().get_backend() == sycl::backend::ext_oneapi_hip ? kitchen_module() : nullptr;
        if (fn == nullptr) return 0;
        constexpr int64_t n = 64, k = 128;
        auto* x = sycl::malloc_device<int8_t>(n * k, q);
        auto* sc = sycl::malloc_device<float>(n, q);
        auto* y = sycl::malloc_device<uint16_t>(n * n, q);
        int ok = 0;
        if (x != nullptr && sc != nullptr && y != nullptr) {
            q.fill<int8_t>(x, 1, n * k);
            q.fill(sc, 1.f, n).wait();
            void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
            if (fn(x, x, y, sc, sc, nullptr, n, n, k, n, s) == 0) {
                uint16_t v = 0;
                q.wait();
                q.memcpy(&v, y + n * n - 1, sizeof v).wait();
                ok = f32_from_bf16(v) == (float) k;
            }
        }
        q.wait();
        for (void* p : {(void*) x, (void*) sc, (void*) y})
            if (p != nullptr) sycl::free(p, q);
        return ok;
    }) == 1;
}

// Tile X [T][K] into comfy-kitchen's [ceil(T/128)][K/128][128][128] layout (rows past T zeroed).
void kitchen_tile_x_into(sycl::queue& q, const int8_t* X, int8_t* dst, int64_t T, int64_t K) {
    const int64_t Tp = (T + 127) / 128 * 128;
    const int64_t kt = K / 128, chunks = Tp * K / 16;   // 16 bytes per work-item
    q.parallel_for(sycl::range<1>((size_t) chunks), [=](sycl::id<1> i) {
        const int64_t c = (int64_t) i[0], tile = c / 1024, in = c % 1024;   // 1024 chunks per 128x128 tile
        const int64_t rt = tile / kt, ct = tile % kt, r = rt * 128 + in / 8, col = ct * 128 + in % 8 * 16;
        sycl::uint4 v{0, 0, 0, 0};
        if (r < T) v = *reinterpret_cast<const sycl::uint4*>(X + r * K + col);
        *reinterpret_cast<sycl::uint4*>(dst + c * 16) = v;
    });
}

// Pack W [N][K] (N % 256 == 0, K % 64 == 0) into comfy-kitchen's PackedInt8B layout:
// [N / 256][K / 64][256][64] (exact N * K bytes).  Measured on RX 9060 XT (2026-12-09): up to -43% on long-K
// (4115x3072x16384: 4.784 -> 2.719 ms) and -55% on small T (64x3072x3072: 0.051 -> 0.023 ms), bit-exact vs row-major.
void kitchen_pack_w_into(sycl::queue& q, const int8_t* W, int8_t* dst, int64_t N, int64_t K) {
    const int64_t chunks = (N * K) / 16;
    const int64_t k64 = K / 64;
    q.parallel_for(sycl::range<1>((size_t) chunks), [=](sycl::id<1> i) {
        const int64_t c = (int64_t) i[0];
        const int64_t byte_pos = c * 16;
        const int64_t row = byte_pos / K;
        const int64_t kbyte = byte_pos - row * K;
        const int64_t off = ((row / 256) * k64 + (kbyte / 64)) * int64_t{16384} + (row % 256) * 64 + (kbyte % 64);
        *reinterpret_cast<sycl::uint4*>(dst + off) = *reinterpret_cast<const sycl::uint4*>(W + byte_pos);
    });
}

// Per-queue scratch buffer holding comfy-kitchen's tiled X (owned by Runtime::queue_item, freed before the queue).
struct KitchenTiledX {
    sycl::queue q;
    int8_t* p = nullptr;
    size_t bytes = 0;
    const int8_t* last_src = nullptr;
    int64_t last_T = 0, last_K = 0;
    explicit KitchenTiledX(sycl::queue& queue) : q(queue) {}
    ~KitchenTiledX() {
        if (p != nullptr) sycl::free(p, q);
    }
    KitchenTiledX(const KitchenTiledX&) = delete;
    KitchenTiledX& operator=(const KitchenTiledX&) = delete;
};

const int8_t* kitchen_tiles(sycl::queue& q, const int8_t* X, int64_t T, int64_t K, bool reuse = false) {
    KitchenTiledX& b = core::Runtime::of_queue(q).queue_item<KitchenTiledX>(q);
    const int64_t Tp = (T + 127) / 128 * 128;
    const size_t need = (size_t) (Tp * K);
    if (reuse && b.p != nullptr && b.bytes >= need && b.last_src == X && b.last_T == T && b.last_K == K) return b.p;
    if (b.bytes < need) {
        if (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) return nullptr;
        q.wait();   // wait for any earlier products reading the old buffer
        if (b.p != nullptr) {
            core::graph_epoch_bump();
            sycl::free(b.p, q);
        }
        b.p = sycl::malloc_device<int8_t>(need, q);
        b.bytes = b.p != nullptr ? need : 0;
        b.last_src = nullptr;
    }
    if (b.p == nullptr) return nullptr;
    kitchen_tile_x_into(q, X, b.p, T, K);
    b.last_src = X;
    b.last_T = T;
    b.last_K = K;
    return b.p;
}

// Per-queue scratch buffer holding on-the-fly PackedInt8B for long-K row-major W when `w_prepared == false`.
// Measured on RX 9060 XT (2026-12-09): for K >= 12288 and T >= 3072, packB + b_tiled=1 beats b_tiled=0 by
// 13%..29% (4115x3072x12288: 2.287 vs 2.625 ms; 4115x3072x16384: 3.065 vs 4.125 ms; 8230x3072x16384: 5.544 vs 7.832 ms).
struct KitchenPackedW {
    sycl::queue q;
    int8_t* p = nullptr;
    size_t bytes = 0;
    explicit KitchenPackedW(sycl::queue& queue) : q(queue) {}
    ~KitchenPackedW() {
        if (p != nullptr) sycl::free(p, q);
    }
    KitchenPackedW(const KitchenPackedW&) = delete;
    KitchenPackedW& operator=(const KitchenPackedW&) = delete;
};

const int8_t* kitchen_pack_w_scratch(sycl::queue& q, const int8_t* W, int64_t N, int64_t K) {
    constexpr size_t kMaxAutoPackBytes = 64u * 1024u * 1024u;
    const size_t need = (size_t) N * (size_t) K;
    if (need == 0 || need > kMaxAutoPackBytes) return nullptr;
    KitchenPackedW& b = core::Runtime::of_queue(q).queue_item<KitchenPackedW>(q);
    if (b.bytes < need) {
        if (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) return nullptr;
        q.wait();
        if (b.p != nullptr) {
            core::graph_epoch_bump();
            sycl::free(b.p, q);
        }
        b.p = sycl::malloc_device<int8_t>(need, q);
        b.bytes = b.p != nullptr ? need : 0;
    }
    if (b.p == nullptr) return nullptr;
    kitchen_pack_w_into(q, W, b.p, N, K);
    return b.p;
}
#endif

#if STRATA_ONEDNN_I8
// oneDNN's int8 matmul (the image engine's oneDNN), where its GPU engine takes the queue's device (Intel's GPUs): X's
// row scales (one a row over the whole of K: oneDNN takes them as groups of K), W's column scales and the bias in its
// epilogue, BF16 out.  On the B70 (2026-11-06), against oneMKL's int8 product (int32 sums out): 4115 x 16384 x 3072
// 1.46 ms (1.59), 4115 x 3072 x 16384 1.22 (1.24), 8230 x 3072 x 16384 2.48 (2.51), 4115 x 3072 x 3072 0.33 (0.29),
// 1024 rows 0.081 (0.082).  A primitive a shape, kept; none on a device whose engine oneDNN refuses.
struct Dnnl {
    std::optional<dnnl::engine> eng;
    bool failed = false;
    struct I8Entry {
        dnnl::matmul prim;
        dnnl::memory::desc a_md;
        dnnl::memory::desc w_md;
        dnnl::memory::desc b_md;
        dnnl::memory::desc y_md;
        dnnl::memory::desc sx_md;
        dnnl::memory::desc sw_md;
        bool has_bias = false;
    };
    struct I8S32Entry {
        dnnl::matmul prim;
        dnnl::memory::desc a_md;
        dnnl::memory::desc w_md;
        dnnl::memory::desc y_md;
    };
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t, bool>, std::optional<I8Entry>> prims;
    std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, std::optional<I8S32Entry>> prims_s32;   // int32 out
    struct DenseEntry {
        dnnl::matmul prim;
        dnnl::memory::desc a_md;
        dnnl::memory::desc w_md;
        dnnl::memory::desc y_md;
    };
    struct I8GroupEntry {
        dnnl::matmul prim;
        dnnl::memory::desc a_md;
        dnnl::memory::desc w_md;
        dnnl::memory::desc y_md;
        dnnl::memory::desc sa_md;
        dnnl::memory::desc sw_md;
    };
    using I8GroupKey = std::tuple<int, int64_t, int64_t, int64_t, int64_t, int64_t, bool>;
    std::map<I8GroupKey, std::optional<I8GroupEntry>> i8_group;
    struct Mxfp4Entry {
        dnnl::matmul prim;
        dnnl::memory::desc a_md;
        dnnl::memory::desc w_md;
        dnnl::memory::desc y_md;
        dnnl::memory::desc sw_md;
    };
    using Mxfp4Key = std::tuple<bool, int, int64_t, int64_t, int64_t, int64_t, bool>;
    std::map<Mxfp4Key, std::optional<Mxfp4Entry>> mxfp4;
    using S4GroupKey = std::tuple<bool, int, int64_t, int64_t, int64_t, int64_t, int64_t, bool>;
    std::map<S4GroupKey, std::optional<Mxfp4Entry>> s4_group;
    std::map<bool, bool> mxfp4_probe;
    std::map<std::pair<int64_t, bool>, bool> s4_group_probe;
    // the dense FP16 / BF16 products (onednn_dense, onednn_dense_ex): none where oneDNN refused the shape
    using DenseKey = std::tuple<bool, bool, bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, uint32_t>;
    std::map<DenseKey, std::optional<DenseEntry>> dense;
    // BF16-output matmul with fused eltwise post-op (onednn_dense_bf16_out)
    using DenseBf16Key = std::tuple<int64_t, int64_t, int64_t, int, uint32_t>;
    std::map<DenseBf16Key, std::optional<DenseEntry>> dense_bf16;
};

// oneDNN's stream on a queue: the queue's own belonging (Runtime::queue_item), gone when its stream is destroyed -
// keyed by the bare queue address it would outlive the queue and meet the next one there
struct DnnlStream {
    explicit DnnlStream(sycl::queue&) {}
    std::optional<dnnl::stream> s;
};

std::mutex g_dnnl_mu;
std::unordered_map<sycl::device, Dnnl> g_dnnl;

// Declared after g_dnnl so reverse destruction joins background warm-up threads before g_dnnl engines tear down.
struct DnnlWarm {
    std::mutex mu;
    std::vector<std::thread> threads;
    ~DnnlWarm() { join(); }
    void join() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lock(mu);
            to_join.swap(threads);
        }
        for (std::thread& t : to_join) {
            if (t.joinable()) t.join();
        }
    }
} g_dnnl_warm;

// Whether oneDNN's GPU engine takes q's device (made once a device).
bool onednn_ok(sycl::queue& q) {
    onednn_quiet();
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    if (!d.failed && !d.eng) {
        try {
            d.eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        } catch (const std::exception&) {
            d.failed = true;
        }
    }
    return !d.failed;
}

bool onednn_gemm(sycl::queue& q, const int8_t* X, const float* sx, const int8_t* W, const float* sw,
                 const float* bias, uint16_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    using namespace dnnl;
    if (!onednn_ok(q)) return false;
    const auto key = std::make_tuple(T, N, K, ldy, bias != nullptr);
    const sycl::device dev = q.get_device();
    auto exec_entry = [&](const Dnnl::I8Entry& e, const engine& eng) -> bool {
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, eng, usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, mem(e.a_md, X)},
            {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
            {DNNL_ARG_DST, mem(e.y_md, Y)},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, mem(e.sx_md, sx)},
            {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(e.sw_md, sw)},
        };
        if (e.has_bias) args.emplace(DNNL_ARG_BIAS, mem(e.b_md, bias));
        e.prim.execute(*ds.s, args);
        return true;
    };
    std::optional<engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.prims.find(key);
        if (it != d.prims.end()) {
            if (!it->second) return false;
            try {
                return exec_entry(*it->second, *d.eng);
            } catch (const std::exception&) {
                it->second.reset();
                return false;
            }
        }
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    namespace sx_exp = sycl::ext::oneapi::experimental;
    if (q.ext_oneapi_get_state() == sx_exp::queue_state::recording) return false;
    // Build primitive_desc + matmul outside g_dnnl_mu so background warm-up threads never block callers.
    const memory::desc a_md({T, K}, memory::data_type::s8, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::s8, memory::format_tag::ba);   // W [N][K] row-major
    const memory::desc b_md({1, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc y_md({T, N}, memory::data_type::bf16, memory::dims{ldy, 1});
    const memory::desc sx_md({T, 1}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc sw_md({N}, memory::data_type::f32, memory::format_tag::a);
    std::optional<Dnnl::I8Entry> built;
    try {
        primitive_attr attr;
        attr.set_deterministic(true);
        attr.set_scales(DNNL_ARG_SRC, 3, {1, K}, memory::data_type::f32);
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
        const auto pd = bias != nullptr ? matmul::primitive_desc(*eng_copy, a_md, w_md, b_md, y_md, attr)
                                        : matmul::primitive_desc(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
            built.emplace(Dnnl::I8Entry{matmul(pd), a_md, w_md, b_md, y_md, sx_md, sw_md, bias != nullptr});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[dev];
    if (d.prims.size() >= 512) d.prims.clear();
    auto [it, inserted] = d.prims.try_emplace(key, std::move(built));
    (void) inserted;
    if (!it->second) return false;
    try {
        return exec_entry(*it->second, *d.eng);
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
}

// The same with the int32 sums out, no scales nor bias (prefill::Gemm::i8's product where oneMath has none).
bool onednn_gemm_s32(sycl::queue& q, const int8_t* X, const int8_t* W, int32_t* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy) {
    using namespace dnnl;
    if (!onednn_ok(q)) return false;
    const auto key = std::make_tuple(T, N, K, ldy);
    const sycl::device dev = q.get_device();
    auto exec_entry = [&](const Dnnl::I8S32Entry& e, const engine& eng) -> bool {
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                               {DNNL_ARG_DST, mem(e.y_md, Y)}});
        return true;
    };
    std::optional<engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.prims_s32.find(key);
        if (it != d.prims_s32.end()) {
            if (!it->second) return false;
            try {
                return exec_entry(*it->second, *d.eng);
            } catch (const std::exception&) {
                it->second.reset();
                return false;
            }
        }
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    namespace sx_exp = sycl::ext::oneapi::experimental;
    if (q.ext_oneapi_get_state() == sx_exp::queue_state::recording) return false;
    const memory::desc a_md({T, K}, memory::data_type::s8, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::s8, memory::format_tag::ba);
    const memory::desc y_md({T, N}, memory::data_type::s32, memory::dims{ldy, 1});
    std::optional<Dnnl::I8S32Entry> built;
    try {
        primitive_attr attr;
        attr.set_deterministic(true);
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
            built.emplace(Dnnl::I8S32Entry{matmul(pd), a_md, w_md, y_md});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[dev];
    if (d.prims_s32.size() >= 512) d.prims_s32.clear();
    auto [it, inserted] = d.prims_s32.try_emplace(key, std::move(built));
    (void) inserted;
    if (!it->second) return false;
    try {
        return exec_entry(*it->second, *d.eng);
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
}

bool onednn_i8_group_gemm_impl(sycl::queue& q, const int8_t* X, const float* xs, const int8_t* W, const float* ws_kn,
                               void* Y, int out_kind, int64_t M, int64_t N, int64_t K, int64_t ldy, int64_t group_k,
                               bool accumulate) {
    using namespace dnnl;
    if (group_k <= 0 || (K % group_k) != 0) return false;
    namespace sx = sycl::ext::oneapi::experimental;
    if (q.ext_oneapi_get_state() == sx::queue_state::recording) return false;
    if (!onednn_ok(q)) return false;
    const Dnnl::I8GroupKey key = std::make_tuple(out_kind, M, N, K, ldy, group_k, accumulate);
    const sycl::device dev = q.get_device();
    std::optional<engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.i8_group.find(key);
        if (it != d.i8_group.end()) {
            if (!it->second) return false;
            try {
                DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
                if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
                const Dnnl::I8GroupEntry& e = *it->second;
                const auto usm = sycl_interop::memory_kind::usm;
                auto mem = [&](const memory::desc& md, const void* p) {
                    return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
                };
                e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                                       {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                                       {DNNL_ARG_DST, mem(e.y_md, Y)},
                                       {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, mem(e.sa_md, xs)},
                                       {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(e.sw_md, ws_kn)}});
                return true;
            } catch (const std::exception&) {
                it->second.reset();
                return false;
            }
        }
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    const auto y_dt = out_kind == 2   ? memory::data_type::f16
                      : out_kind == 1 ? memory::data_type::bf16
                                      : memory::data_type::f32;
    const int64_t n_grp = K / group_k;
    const memory::desc a_md({M, K}, memory::data_type::s8, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::s8, memory::format_tag::ba);
    const memory::desc y_md({M, N}, y_dt, memory::dims{ldy, 1});
    const memory::desc sa_md({M, n_grp}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc sw_md({n_grp, N}, memory::data_type::f32, memory::format_tag::ab);
    std::optional<Dnnl::I8GroupEntry> built;
    try {
        primitive_attr attr;
        // Disable non-deterministic global atomic split-K kernels in oneDNN GPU jit:gemm:any.
        attr.set_deterministic(true);
        attr.set_scales(DNNL_ARG_SRC, 3, {1, group_k}, memory::data_type::f32);
        attr.set_scales(DNNL_ARG_WEIGHTS, 3, {group_k, 1}, memory::data_type::f32);
        if (accumulate) {
            post_ops po;
            po.append_sum(1.0f);
            attr.set_post_ops(po);
        }
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
            built.emplace(Dnnl::I8GroupEntry{matmul(pd), a_md, w_md, y_md, sa_md, sw_md});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[dev];
    if (d.i8_group.size() >= 512) d.i8_group.clear();
    auto [it, inserted] = d.i8_group.try_emplace(key, std::move(built));
    (void) inserted;
    if (!it->second) return false;
    try {
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const Dnnl::I8GroupEntry& e = *it->second;
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                               {DNNL_ARG_DST, mem(e.y_md, Y)},
                               {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, mem(e.sa_md, xs)},
                               {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(e.sw_md, ws_kn)}});
        return true;
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
}

// The dense FP16 or BF16 product with FP32 sums out (prefill::Gemm's, where own_first / batch_ex_pick takes oneDNN's):
// single (batch == 1) or 3D batched, with optional transposes (x_t, w_nk) and `beta` scaling of Y (oneDNN's sum
// post-op).  A shape oneDNN takes only with its reference kernels (slow, and compiled a shape at a time) is refused,
// as a failure: none of its errors leave here.
bool onednn_dense_gemm_ex(sycl::queue& q, bool bf16, bool x_t, bool w_nk, const uint16_t* X, const uint16_t* W,
                          float* Y, int64_t T, int64_t N, int64_t K, int64_t batch, int64_t sx, int64_t sw, int64_t sy,
                          int64_t ldx, int64_t ldw, int64_t ldy, float beta) {
    using namespace dnnl;
    if (!onednn_ok(q)) return false;
    uint32_t beta_bits = 0;
    if (beta != 0.0f) std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    const Dnnl::DenseKey key =
        std::make_tuple(bf16, x_t, w_nk, T, N, K, batch, batch == 1 ? 0 : sx, batch == 1 ? 0 : sw,
                        batch == 1 ? 0 : sy, ldx, ldw, ldy, beta_bits);
    const sycl::device dev = q.get_device();
    std::optional<engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.dense.find(key);
        if (it != d.dense.end()) {
            if (!it->second) return false;
            try {
                DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
                if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
                const Dnnl::DenseEntry& e = *it->second;
                const auto usm = sycl_interop::memory_kind::usm;
                auto mem = [&](const memory::desc& md, const void* p) {
                    return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
                };
                e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                                       {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                                       {DNNL_ARG_DST, mem(e.y_md, Y)}});
                return true;
            } catch (const std::exception&) {
                it->second.reset();
                return false;
            }
        }
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    // Build primitive_desc + matmul outside g_dnnl_mu so background warm-up threads never block callers.
    const auto dt = bf16 ? memory::data_type::bf16 : memory::data_type::f16;
    const memory::desc a_md =
        batch == 1 ? memory::desc({T, K}, dt, x_t ? memory::dims{1, ldx} : memory::dims{ldx, 1})
                   : memory::desc({batch, T, K}, dt, x_t ? memory::dims{sx, 1, ldx} : memory::dims{sx, ldx, 1});
    const memory::desc w_md =
        batch == 1 ? memory::desc({K, N}, dt, w_nk ? memory::dims{1, ldw} : memory::dims{ldw, 1})
                   : memory::desc({batch, K, N}, dt, w_nk ? memory::dims{sw, 1, ldw} : memory::dims{sw, ldw, 1});
    const memory::desc y_md = batch == 1 ? memory::desc({T, N}, memory::data_type::f32, memory::dims{ldy, 1})
                                         : memory::desc({batch, T, N}, memory::data_type::f32, memory::dims{sy, ldy, 1});
    std::optional<Dnnl::DenseEntry> built;
    try {
        primitive_attr attr;
        // Disable non-deterministic global atomic split-K kernels (e.g. BF16 5120x64x2048 / 5120x128x2048 on Xe2).
        attr.set_deterministic(true);
        if (beta != 0.0f) {
            post_ops po;
            po.append_sum(beta);
            attr.set_post_ops(po);
        }
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
            built.emplace(Dnnl::DenseEntry{matmul(pd), a_md, w_md, y_md});
        }
    } catch (const std::exception&) {
        built.reset();   // refused: none for the shape
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[dev];
    if (d.dense.size() >= 512) d.dense.clear();   // a prompt's last chunks each a row count of their own
    auto [it, inserted] = d.dense.try_emplace(key, std::move(built));
    (void) inserted;
    if (!it->second) return false;
    try {
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const Dnnl::DenseEntry& e = *it->second;
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                               {DNNL_ARG_DST, mem(e.y_md, Y)}});
        return true;
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
}
#endif

#if STRATA_ONEDNN_I8
// XeWay (opt-in, STRATA_PREFILL_WOQ=1; correct since the scale fix of 2026-12-05 but no faster end to end):
// Q8_0 dense prompt products on oneDNN's weight-decompression matmul -
// FP16 X by int8 W with an FP16 scale a 32 values of K, FP32 sums.  oneDNN reads the int8 values as a plain [N][K]
// matrix, so each weight is repacked once (int8 [N][K], scales [N][K/32]) into a copy kept for the process.
struct WoqCopy { int8_t* w = nullptr; sycl::half* sc = nullptr; };
std::mutex g_woq_mu;
std::map<std::pair<const void*, int64_t>, WoqCopy> g_woq;   // (the blocks, N * K)
std::map<std::tuple<sycl::device*, int64_t, int64_t, int64_t, int64_t>, dnnl::matmul> g_woq_prims;
size_t g_woq_bytes = 0;

// rows: the engine's kNativeQ8Rows layout (a row's K int8 values, then its K/32 FP16 scales): oneDNN reads the int8
// values in place (row stride K + K / 16 bytes); only the scales are copied (oneDNN reads them packed), 1/16 of it
bool woq_q8(sycl::queue& q, const uint16_t* X, const void* blocks, bool rows, float* Y, int64_t T, int64_t N, int64_t K,
            int64_t ldy) {
    using namespace dnnl;
    if (K % 32 != 0 || !onednn_ok(q)) return false;
    WoqCopy cp;
    {
        std::lock_guard<std::mutex> lk(g_woq_mu);
        auto it = g_woq.find({blocks, N * K});
        if (it == g_woq.end()) {
            if (!rows) cp.w = sycl::malloc_device<int8_t>((size_t) (N * K), q);
            cp.sc = sycl::malloc_device<sycl::half>((size_t) (N * (K / 32)), q);
            if ((!rows && cp.w == nullptr) || cp.sc == nullptr) {
                if (cp.w) sycl::free(cp.w, q);
                if (cp.sc) sycl::free(cp.sc, q);
                return false;
            }
            const auto* src = static_cast<const uint8_t*>(blocks);
            int8_t* w = cp.w;
            sycl::half* sc = cp.sc;
            const int64_t nb = N * (K / 32), kb = K / 32, rb = K + K / 16;
            if (rows)
                q.parallel_for(sycl::range<1>((size_t) nb), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0], n = i / kb, b = i % kb;
                    const uint8_t* p = src + n * rb + K + 2 * b;
                    sc[b * N + n] = sycl::bit_cast<sycl::half>((uint16_t) (p[0] | (uint16_t) p[1] << 8));   // group-major (oneDNN)
                });
            else
                q.parallel_for(sycl::range<1>((size_t) nb * 32), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0], b = i / 32, j = i % 32;   // block b (row-major: n, then K/32)
                    const uint8_t* blk = src + b * 34;
                    w[b * 32 + j] = (int8_t) blk[2 + j];
                    if (j == 0) sc[(b % kb) * N + b / kb] = sycl::bit_cast<sycl::half>((uint16_t) (blk[0] | (uint16_t) blk[1] << 8));
                });
            g_woq_bytes += (rows ? 0 : (size_t) (N * K)) + (size_t) (N * (K / 32)) * 2;
            it = g_woq.emplace(std::make_pair(blocks, N * K), cp).first;
            if (static int said = 0; said++ % 64 == 0)
                std::fprintf(stderr, "xestrata prefill: WOQ copies %zu, %.0f MiB\n", g_woq.size(), g_woq_bytes / 1048576.0);
        }
        cp = it->second;
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[q.get_device()];
    // oneDNN takes no runtime row count here (its reference kernel, ~1000x slower), and a primitive a row count can
    // compile a kernel (up to ~1.5 s): the rows go up to a multiple of 64 (256 past 2048), through padded scratch for
    // a ragged piece, and the first product of a weight shape makes every multiple of 64 up to 2048 at once
    const int64_t Tp = T <= 2048 ? (T + 63) / 64 * 64 : (T + 255) / 256 * 256;
    const auto prim = [&](int64_t t, int64_t ld) -> dnnl::matmul& {
        const auto key = std::make_tuple(reinterpret_cast<sycl::device*>(&d), t, N, rows ? -K : K, ld);
        auto it = g_woq_prims.find(key);
        if (it == g_woq_prims.end()) {
            const memory::desc x_md({t, K}, memory::data_type::f16, memory::format_tag::ab);
            const memory::desc w_md = rows ? memory::desc({K, N}, memory::data_type::s8, memory::dims{1, K + K / 16})
                                           : memory::desc({K, N}, memory::data_type::s8, memory::format_tag::ba);
            const memory::desc y_md({t, N}, memory::data_type::f32, memory::dims{ld, 1});
            primitive_attr attr;
            attr.set_fpmath_mode(fpmath_mode::f16, true);
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), {32, 1}, memory::data_type::f16);
            // a scratchpad of our own per queue: the library's is shared by every primitive, and the prompt path and
            // the decode windows run products on different queues at once (it corrupted prompts under load)
            attr.set_scratchpad_mode(scratchpad_mode::user);
            it = g_woq_prims.emplace(key, matmul(matmul::primitive_desc(*d.eng, x_md, w_md, y_md, attr))).first;
        }
        return it->second;
    };
    try {
        if (g_woq_prims.find(std::make_tuple(reinterpret_cast<sycl::device*>(&d), (int64_t) 64, N, rows ? -K : K, N)) ==
            g_woq_prims.end()) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int64_t t = 64; t <= 2048; t += 64) prim(t, N);
            std::fprintf(stderr, "xestrata prefill: WOQ primitives for %lld x %lld made in %.0f ms\n", (long long) N,
                         (long long) K, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const bool pad = Tp != T;
        const uint16_t* Xr = X;
        float* Yr = Y;
        if (pad) {
            static std::map<sycl::queue*, std::pair<void*, size_t>> scratch;   // (under g_dnnl_mu)
            auto& sc = scratch[&q];
            const size_t need = (size_t) (Tp * K) * 2 + (size_t) (Tp * N) * 4;
            if (sc.second < need) {
                if (sc.first) { q.wait(); sycl::free(sc.first, q); }
                sc.first = sycl::malloc_device(need, q);
                sc.second = sc.first ? need : 0;
                if (!sc.first) return false;
            }
            auto* xs = static_cast<uint16_t*>(sc.first);
            q.memcpy(xs, X, (size_t) (T * K) * 2);
            q.memset(xs + T * K, 0, (size_t) ((Tp - T) * K) * 2);
            Xr = xs;
            Yr = reinterpret_cast<float*>(static_cast<char*>(sc.first) + (size_t) (Tp * K) * 2);
        }
        const int64_t ld = pad ? N : ldy;
        const memory::desc x_md({Tp, K}, memory::data_type::f16, memory::format_tag::ab);
        const memory::desc w_md = rows ? memory::desc({K, N}, memory::data_type::s8, memory::dims{1, K + K / 16})
                                       : memory::desc({K, N}, memory::data_type::s8, memory::format_tag::ba);
        const memory::desc y_md({Tp, N}, memory::data_type::f32, memory::dims{ld, 1});
        // oneDNN reads grouped weight scales as [K/32][N] row-major whatever the descriptor says (2026-12-05: the
        // N-major copy of before gave wrong products everywhere; a random-data test against a CPU reference)
        const memory::desc sc_md({K / 32, N}, memory::data_type::f16, memory::format_tag::ab);
        dnnl::matmul& mm = prim(Tp, ld);
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        dnnl_memory_desc_t sp_c = nullptr;
        dnnl_memory_desc_clone(&sp_c, dnnl_primitive_desc_query_md(mm.get_primitive_desc(), dnnl_query_scratchpad_md, 0));
        const memory::desc sp_md(sp_c);   // (owns the clone)
        std::unordered_map<int, memory> margs{{DNNL_ARG_SRC, mem(x_md, Xr)},
                                              {DNNL_ARG_WEIGHTS, mem(w_md, rows ? blocks : (const void*) cp.w)},
                                              {DNNL_ARG_DST, mem(y_md, Yr)},
                                              {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(sc_md, cp.sc)}};
        if (const size_t spn = sp_md.get_size(); spn > 0) {
            static std::map<sycl::queue*, std::pair<void*, size_t>> spad;   // (under g_dnnl_mu)
            auto& sp = spad[&q];
            if (sp.second < spn) {
                if (sp.first) { q.wait(); sycl::free(sp.first, q); }
                sp.first = sycl::malloc_device(spn, q);
                sp.second = sp.first ? spn : 0;
                if (!sp.first) return false;
            }
            margs.emplace(DNNL_ARG_SCRATCHPAD, mem(sp_md, sp.first));
        }
        mm.execute(*ds.s, margs);
        if (pad) {   // the real rows out of the padded product
            const float* ys = Yr;
            q.parallel_for(sycl::range<2>((size_t) T, (size_t) N), [=](sycl::id<2> i) {
                Y[(int64_t) i[0] * ldy + (int64_t) i[1]] = ys[(int64_t) i[0] * N + (int64_t) i[1]];
            });
        }
        return true;
    } catch (const std::exception& e) {
        if (static int said = 0; said++ < 3) std::fprintf(stderr, "xestrata prefill: WOQ refused: %s\n", e.what());
        return false;
    }
}
#endif

}  // namespace

bool woq_q8_gemm(const uint16_t* X, const void* blocks, bool rows, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, void* stream) {
#if STRATA_ONEDNN_I8
    static const bool on = [] { const char* v = std::getenv("STRATA_PREFILL_WOQ"); return v && v[0] == '1'; }();
    if (!on || T <= 0) return false;
    return woq_q8(core::Runtime::get().stream(stream), X, blocks, rows, Y, T, N, K, ldy <= 0 ? N : ldy);
#else
    (void) X; (void) blocks; (void) rows; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) stream;
    return false;
#endif
}

#if STRATA_HIP_KITCHEN
bool hip_kitchen::attn(sycl::queue& q, const uint16_t* q16, const uint16_t* k16, const uint16_t* v16, int64_t T,
                       int64_t heads, int64_t hd, int64_t r0, int64_t first, uint16_t* out16) {
    if (!kitchen_ok(q) || kitchen_attn == nullptr) return false;
    void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
    return kitchen_attn(q16, k16, v16, T, heads, hd, r0, first, out16, s) == 0;
}
#endif

I8GemmCaps i8_gemm_caps(void* stream) {
    I8GemmCaps c;
    [[maybe_unused]] sycl::queue& q = core::Runtime::get().stream(stream);
#if STRATA_CUTLASS
    if (cutlass_of(q).any()) {
        c.ok = true;
        c.min_rows = cutlass_i8::kMinRows;
        c.align_k = cutlass_i8::kAlignK;
        c.align_n = cutlass_i8::kAlignN;
        return c;
    }
#endif
#if STRATA_ONEDNN_I8
    if (onednn_ok(q)) {
        c.ok = true;
        c.min_rows = 1;
        c.align_k = 1;
        c.align_n = 1;
        return c;
    }
#endif
#if STRATA_HIP_KITCHEN
    if (kitchen_ok(q)) {
        c.ok = true;
        c.min_rows = 1;
        c.align_k = 16;
        c.align_n = 1;
        c.a_tile_m = 128;
        c.a_tile_k = 128;
        if (kitchen_tiled_ex != nullptr) {
            c.b_tile_n = 256;
            c.b_tile_k = 64;
        }
        return c;
    }
#endif
    return c;
}

bool i8_gemm_ok(void* stream) { return i8_gemm_caps(stream).ok; }

bool i8_gemm_takes(int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    if (T <= 0 || N <= 0) return true;
    if (ldy <= 0) ldy = N;
    const I8GemmCaps c = i8_gemm_caps(stream);
    if (!c.ok || K <= 0 || ldy < N) return false;
    return T >= c.min_rows && (K % c.align_k) == 0 && (N % c.align_n) == 0 && (ldy % c.align_n) == 0;
}

size_t i8_gemm_prepare_x_bytes(int64_t T, int64_t K, void* stream) {
    const I8GemmCaps c = i8_gemm_caps(stream);
    if (!c.ok || c.a_tile_m <= 0 || c.a_tile_k <= 0 || T <= 0 || K <= 0 || (K % c.a_tile_k) != 0) return 0;
    const int64_t Tp = (T + c.a_tile_m - 1) / c.a_tile_m * c.a_tile_m;
    return (size_t) (Tp * K);
}

const int8_t* i8_gemm_prepare_x(const int8_t* X, [[maybe_unused]] int8_t* dst, size_t dst_bytes, int64_t T, int64_t K,
                                void* stream) {
    const size_t need = i8_gemm_prepare_x_bytes(T, K, stream);
    if (need == 0) return X;
    if (dst == nullptr || dst_bytes < need) return nullptr;
#if STRATA_HIP_KITCHEN
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (kitchen_ok(q)) {
        kitchen_tile_x_into(q, X, dst, T, K);
        if (!stream) q.wait();
        return dst;
    }
#endif
    return X;
}

const int8_t* i8_gemm_prepare_x_scratch(const int8_t* X, int64_t T, int64_t K, [[maybe_unused]] bool reuse,
                                        bool& x_prepared, void* stream) {
    x_prepared = false;
    if (i8_gemm_prepare_x_bytes(T, K, stream) == 0) return X;
#if STRATA_HIP_KITCHEN
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (kitchen_ok(q)) {
        const int8_t* xt = kitchen_tiles(q, X, T, K, reuse);
        if (xt != nullptr) {
            if (!stream) q.wait();
            x_prepared = true;
            return xt;
        }
    }
#endif
    return X;
}

bool i8_gemm_can_pack_w(int64_t N, int64_t K, void* stream) {
    const I8GemmCaps c = i8_gemm_caps(stream);
    if (!c.ok || c.b_tile_n <= 0 || c.b_tile_k <= 0 || N <= 0 || K <= 0) return false;
    const int64_t req_k = c.a_tile_k > c.b_tile_k ? c.a_tile_k : c.b_tile_k;
    return (N % c.b_tile_n) == 0 && (K % req_k) == 0;
}

bool i8_gemm_pack_w([[maybe_unused]] const int8_t* W, [[maybe_unused]] int8_t* dst, int64_t N, int64_t K,
                    void* stream) {
    if (W == nullptr || dst == nullptr || W == dst || !i8_gemm_can_pack_w(N, K, stream)) return false;
#if STRATA_HIP_KITCHEN
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (kitchen_ok(q)) {
        kitchen_pack_w_into(q, W, dst, N, K);
        if (!stream) q.wait();
        return true;
    }
#endif
    return false;
}

bool i8_gemm_bf16_ex([[maybe_unused]] const int8_t* X, [[maybe_unused]] const float* sx,
                     [[maybe_unused]] const int8_t* W, [[maybe_unused]] const float* sw,
                     [[maybe_unused]] const float* bias, [[maybe_unused]] uint16_t* Y, int64_t T, int64_t N,
                     [[maybe_unused]] int64_t K, int64_t ldy, [[maybe_unused]] bool x_prepared,
                     [[maybe_unused]] bool w_prepared, void* stream) {
    if (T <= 0 || N <= 0) return true;
    [[maybe_unused]] sycl::queue& q = core::Runtime::get().stream(stream);
    if (ldy <= 0) ldy = N;
#if STRATA_CUTLASS
    if (!x_prepared && !w_prepared && cutlass_gemm(q, cutlass_i8::Problem{X, W, sx, sw, bias, Y, T, N, K, ldy, 0})) {
        if (!stream) q.wait();
        return true;
    }
#endif
#if STRATA_ONEDNN_I8
    if (!x_prepared && !w_prepared && onednn_gemm(q, X, sx, W, sw, bias, Y, T, N, K, ldy)) {
        if (!stream) q.wait();
        return true;
    }
#endif
#if STRATA_HIP_KITCHEN
    // its kernels read rows 16 bytes at a time; X in its tiles where K takes them, optional PackedInt8B where W is packed
    if (K % 16 == 0 && kitchen_ok(q)) {
        void* s = sycl::get_native<sycl::backend::ext_oneapi_hip>(q);
        if (w_prepared) {
            if (kitchen_tiled_ex == nullptr || K % 128 != 0 || N % 256 != 0) return false;
            const int8_t* xt = x_prepared ? X : kitchen_tiles(q, X, T, K, false);
            if (xt == nullptr) return false;
            if (kitchen_tiled_ex(xt, W, Y, sx, sw, bias, T, N, K, ldy, 1, s) == 0) {
                if (!stream) q.wait();
                return true;
            }
            return false;
        }
        if (x_prepared) {
            if (K % 128 != 0) return false;
            const int8_t* wp = nullptr;
            if (kitchen_tiled_ex != nullptr && T >= 3072 && K >= 12288 && (N % 256) == 0)
                wp = kitchen_pack_w_scratch(q, W, N, K);
            const int rc = wp != nullptr ? kitchen_tiled_ex(X, wp, Y, sx, sw, bias, T, N, K, ldy, 1, s)
                                         : (kitchen_tiled_ex != nullptr
                                                ? kitchen_tiled_ex(X, W, Y, sx, sw, bias, T, N, K, ldy, 0, s)
                                                : kitchen_tiled(X, W, Y, sx, sw, bias, T, N, K, ldy, s));
            if (rc == 0) {
                if (!stream) q.wait();
                return true;
            }
            return false;
        }
        const int8_t* xt = K % 128 == 0 ? kitchen_tiles(q, X, T, K, false) : nullptr;
        const int8_t* wp = (xt != nullptr && kitchen_tiled_ex != nullptr && T >= 3072 && K >= 12288 && (N % 256) == 0)
                               ? kitchen_pack_w_scratch(q, W, N, K)
                               : nullptr;
        const int rc = wp != nullptr ? kitchen_tiled_ex(xt, wp, Y, sx, sw, bias, T, N, K, ldy, 1, s)
                                     : (xt != nullptr
                                            ? (kitchen_tiled_ex != nullptr
                                                   ? kitchen_tiled_ex(xt, W, Y, sx, sw, bias, T, N, K, ldy, 0, s)
                                                   : kitchen_tiled(xt, W, Y, sx, sw, bias, T, N, K, ldy, s))
                                            : kitchen_module()(X, W, Y, sx, sw, bias, T, N, K, ldy, s));
        if (rc == 0) {
            if (!stream) q.wait();
            return true;
        }
    }
#endif
    return false;
}

bool i8_gemm_bf16(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, uint16_t* Y,
                  int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream) {
    return i8_gemm_bf16_ex(X, sx, W, sw, bias, Y, T, N, K, ldy, false, false, stream);
}

void onednn_i8_warm_async([[maybe_unused]] const std::vector<I8WarmShape>& shapes,
                          [[maybe_unused]] const std::vector<int64_t>& rows, [[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    if (shapes.empty() || rows.empty()) return;
    if (!onednn_dense_ok(stream)) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        eng_copy = g_dnnl[q.get_device()].eng;
    }
    if (!eng_copy) return;
    struct Job {
        int64_t T, N, K;
        bool bias;
    };
    std::vector<Job> jobs;
    jobs.reserve(shapes.size() * rows.size());
    for (const I8WarmShape& s : shapes) {
        if (s.N <= 0 || s.K <= 0) continue;
        for (int64_t T : rows) {
            if (T <= 0) continue;
            jobs.push_back({T, s.N, s.K, s.bias});
        }
    }
    if (jobs.empty()) return;
    dnnl::engine eng = *eng_copy;
    std::lock_guard<std::mutex> lk(g_dnnl_warm.mu);
    g_dnnl_warm.threads.emplace_back([eng = std::move(eng), jobs = std::move(jobs)]() mutable {
        using namespace dnnl;
        auto build_one = [&](const Job& j) {
            try {
                const memory::desc a_md({j.T, j.K}, memory::data_type::s8, memory::format_tag::ab);
                const memory::desc w_md({j.K, j.N}, memory::data_type::s8, memory::format_tag::ba);
                const memory::desc b_md({1, j.N}, memory::data_type::f32, memory::format_tag::ab);
                const memory::desc y_md({j.T, j.N}, memory::data_type::bf16, memory::dims{j.N, 1});
                primitive_attr attr;
                attr.set_deterministic(true);
                attr.set_scales(DNNL_ARG_SRC, 3, {1, j.K}, memory::data_type::f32);
                attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
                const auto pd = j.bias ? matmul::primitive_desc(eng, a_md, w_md, b_md, y_md, attr)
                                       : matmul::primitive_desc(eng, a_md, w_md, y_md, attr);
                if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
                    const matmul prim(pd);
                    (void) prim;
                }
            } catch (const std::exception& e) {
                (void) e;
            }
        };
        build_one(jobs[0]);
        if (jobs.size() <= 1) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(std::max<size_t>(1, std::min<unsigned>(hw > 0 ? hw : 1, 4u)),
                                                  jobs.size() - 1);
        std::atomic<size_t> next{1};
        std::vector<std::thread> helpers;
        helpers.reserve(n_threads > 0 ? n_threads - 1 : 0);
        auto worker = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                build_one(jobs[i]);
            }
        };
        for (size_t t = 1; t < n_threads; ++t) helpers.emplace_back(worker);
        worker();
        for (std::thread& h : helpers) {
            if (h.joinable()) h.join();
        }
    });
#endif
}

bool i8_gemm_s32_ok([[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    return onednn_ok(core::Runtime::get().stream(stream));
#else
    return false;
#endif
}

bool i8_gemm_s32([[maybe_unused]] const int8_t* X, [[maybe_unused]] const int8_t* W, [[maybe_unused]] int32_t* Y,
                 int64_t T, int64_t N, [[maybe_unused]] int64_t K, int64_t ldy, void* stream) {
    if (T <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (!onednn_gemm_s32(q, X, W, Y, T, N, K, ldy > 0 ? ldy : N)) return false;
    if (!stream) q.wait();
    return true;
#else
    (void) ldy;
    (void) stream;
    return false;
#endif
}

bool onednn_i8_group_gemm([[maybe_unused]] const int8_t* X, [[maybe_unused]] const float* xs,
                          [[maybe_unused]] const int8_t* W, [[maybe_unused]] const float* ws_kn,
                          [[maybe_unused]] void* Y, [[maybe_unused]] int out_kind, int64_t M, int64_t N,
                          [[maybe_unused]] int64_t K, int64_t ldy, [[maybe_unused]] int64_t group_k,
                          [[maybe_unused]] bool accumulate, void* stream) {
    if (M <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    const sycl::backend be = dev.get_backend();
    if (!dev.is_gpu() || (be != sycl::backend::ext_oneapi_level_zero && be != sycl::backend::opencl)) return false;
    if (!onednn_i8_group_gemm_impl(q, X, xs, W, ws_kn, Y, out_kind, M, N, K, ldy > 0 ? ldy : N, group_k, accumulate))
        return false;
    if (!stream) q.wait();
    return true;
#else
    (void) ldy;
    (void) stream;
    return false;
#endif
}

#if STRATA_ONEDNN_I8
// Per-queue scratch buffer for M-bucketed oneDNN WOQ (MXFP4 / AutoRound4 s4) matmul calls.
// Owned by Runtime::queue_item so it is freed safely when its queue is destroyed.
struct OnednnWoqScratch {
    sycl::queue q;
    void* buf = nullptr;
    size_t bytes = 0;
    explicit OnednnWoqScratch(sycl::queue& queue) : q(queue) {}
    ~OnednnWoqScratch() {
        if (buf != nullptr) sycl::free(buf, q);
    }
    OnednnWoqScratch(const OnednnWoqScratch&) = delete;
    OnednnWoqScratch& operator=(const OnednnWoqScratch&) = delete;
};

int64_t woq_bucket_m(int64_t M) {
    if (M <= 16) return 16;
    if (M <= 64) return (M + 15) / 16 * 16;
    if (M <= 256) return (M + 31) / 32 * 32;
    if (M <= 1024) return (M + 63) / 64 * 64;
    return (M + 255) / 256 * 256;
}

bool prepare_woq_pad(sycl::queue& q, const uint16_t* X, int64_t M, int64_t Mp, int64_t N, int64_t K, int out_kind,
                     const uint16_t*& Xr, void*& Yr) {
    namespace sx_exp = sycl::ext::oneapi::experimental;
    const size_t x_bytes = (((size_t) Mp * (size_t) K * 2u) + 63u) & ~(size_t) 63u;
    const size_t y_elem = (out_kind == 0) ? 4u : 2u;
    const size_t y_bytes = (size_t) Mp * (size_t) N * y_elem;
    const size_t need = x_bytes + y_bytes;
    OnednnWoqScratch& sc = core::Runtime::of_queue(q).queue_item<OnednnWoqScratch>(q);
    if (sc.bytes < need) {
        if (q.ext_oneapi_get_state() == sx_exp::queue_state::recording) return false;
        q.wait();
        if (sc.buf != nullptr) {
            core::graph_epoch_bump();
            sycl::free(sc.buf, q);
        }
        sc.buf = sycl::malloc_device(need, q);
        sc.bytes = sc.buf != nullptr ? need : 0;
        if (sc.buf == nullptr) return false;
    }
    auto* x_pad = static_cast<uint16_t*>(sc.buf);
    void* y_pad = static_cast<uint8_t*>(sc.buf) + x_bytes;
    q.memcpy(x_pad, X, (size_t) M * (size_t) K * 2u);
    if (Mp > M) q.memset(x_pad + (size_t) M * (size_t) K, 0, (size_t) (Mp - M) * (size_t) K * 2u);
    Xr = x_pad;
    Yr = y_pad;
    return true;
}

void scatter_woq_pad_out(sycl::queue& q, const void* y_pad, void* Y, int out_kind, int64_t M, int64_t N, int64_t ldy,
                         bool accumulate) {
    const size_t y_elem = (out_kind == 0) ? 4u : 2u;
    if (!accumulate && ldy == N) {
        q.memcpy(Y, y_pad, (size_t) M * (size_t) N * y_elem);
        return;
    }
    const size_t total = (size_t) M * (size_t) N;
    if (out_kind == 0) {
        const auto* src = static_cast<const float*>(y_pad);
        auto* dst = static_cast<float*>(Y);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const int64_t id = (int64_t) idx[0];
            const int64_t r = id / N, c = id % N;
            if (accumulate) dst[r * ldy + c] += src[id];
            else dst[r * ldy + c] = src[id];
        });
    } else if (out_kind == 1) {
        const auto* src = static_cast<const uint16_t*>(y_pad);
        auto* dst = static_cast<uint16_t*>(Y);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const int64_t id = (int64_t) idx[0];
            const int64_t r = id / N, c = id % N;
            if (accumulate) dst[r * ldy + c] = bf16_from_f32(f32_from_bf16(dst[r * ldy + c]) + f32_from_bf16(src[id]));
            else dst[r * ldy + c] = src[id];
        });
    } else {
        const auto* src = static_cast<const sycl::half*>(y_pad);
        auto* dst = static_cast<sycl::half*>(Y);
        q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
            const int64_t id = (int64_t) idx[0];
            const int64_t r = id / N, c = id % N;
            if (accumulate) dst[r * ldy + c] = sycl::half((float) dst[r * ldy + c] + (float) src[id]);
            else dst[r * ldy + c] = src[id];
        });
    }
}

bool onednn_mxfp4_gemm_impl(sycl::queue& q, bool a_bf16, const uint16_t* X, const uint8_t* W, const uint8_t* ws_kn,
                            void* Y, int out_kind, int64_t M, int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    using namespace dnnl;
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0) return false;
    if (!onednn_ok(q)) return false;
    namespace sx_exp = sycl::ext::oneapi::experimental;
    const int64_t Mp = woq_bucket_m(M);
    const bool pad = (Mp != M);
    const int64_t prim_ldy = pad ? N : ldy;
    const bool prim_acc = pad ? false : accumulate;
    const auto key = std::make_tuple(a_bf16, out_kind, Mp, N, K, prim_ldy, prim_acc);
    const sycl::device dev = q.get_device();

    auto run_entry = [&](const Dnnl::Mxfp4Entry& e, const engine& eng) -> bool {
        const uint16_t* Xr = X;
        void* Yr = Y;
        if (pad && !prepare_woq_pad(q, X, M, Mp, N, K, out_kind, Xr, Yr)) return false;
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, Xr)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                               {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(e.sw_md, ws_kn)},
                               {DNNL_ARG_DST, mem(e.y_md, Yr)}});
        if (pad) scatter_woq_pad_out(q, Yr, Y, out_kind, M, N, ldy, accumulate);
        return true;
    };

    std::optional<engine> eng_copy;
    std::optional<Dnnl::Mxfp4Entry> cached;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.mxfp4.find(key);
        if (it != d.mxfp4.end()) {
            if (!it->second) return false;
            cached = *it->second;
            eng_copy = d.eng;
        } else {
            eng_copy = d.eng;
        }
    }
    if (!eng_copy) return false;
    if (cached) {
        try {
            return run_entry(*cached, *eng_copy);
        } catch (const std::exception&) {
            std::lock_guard<std::mutex> lock(g_dnnl_mu);
            g_dnnl[dev].mxfp4[key].reset();
            return false;
        }
    }
    if (q.ext_oneapi_get_state() == sx_exp::queue_state::recording) return false;
    const auto a_dt = a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
    const auto y_dt = out_kind == 2   ? memory::data_type::f16
                      : out_kind == 1 ? memory::data_type::bf16
                                      : memory::data_type::f32;
    const int64_t n_grp = K / 32;
    const memory::desc a_md({Mp, K}, a_dt, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::f4_e2m1, memory::format_tag::ba);
    const memory::desc sw_md({n_grp, N}, memory::data_type::e8m0, memory::format_tag::ab);
    const memory::desc y_md({Mp, N}, y_dt, memory::dims{prim_ldy, 1});
    std::optional<Dnnl::Mxfp4Entry> built;
    try {
        primitive_attr attr;
        attr.set_deterministic(true);
        attr.set_fpmath_mode(fpmath_mode::any, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, 3, {32, 1}, memory::data_type::e8m0);
        if (prim_acc) {
            post_ops po;
            po.append_sum(1.0f);
            attr.set_post_ops(po);
        }
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
            std::strstr(pd.impl_info_str(), ":ref:") == nullptr) {
            built.emplace(Dnnl::Mxfp4Entry{matmul(pd), a_md, w_md, y_md, sw_md});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        if (d.mxfp4.size() >= 512) d.mxfp4.clear();
        auto [it, inserted] = d.mxfp4.try_emplace(key, std::move(built));
        (void) inserted;
        if (!it->second) return false;
        cached = *it->second;
    }
    try {
        return run_entry(*cached, *eng_copy);
    } catch (const std::exception&) {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        g_dnnl[dev].mxfp4[key].reset();
        return false;
    }
}

bool onednn_s4_group_gemm_impl(sycl::queue& q, bool a_bf16, const uint16_t* X, const uint8_t* W_s4,
                               const uint16_t* ws_kn_f16, void* Y, int out_kind, int64_t M, int64_t N, int64_t K,
                               int64_t ldy, int64_t group_k, bool accumulate) {
    using namespace dnnl;
    if (M <= 0 || N <= 0 || K <= 0 || group_k <= 0 || (K % group_k) != 0) return false;
    if (!onednn_ok(q)) return false;
    namespace sx_exp = sycl::ext::oneapi::experimental;
    const int64_t Mp = woq_bucket_m(M);
    const bool pad = (Mp != M);
    const int64_t prim_ldy = pad ? N : ldy;
    const bool prim_acc = pad ? false : accumulate;
    const auto key = std::make_tuple(a_bf16, out_kind, Mp, N, K, prim_ldy, group_k, prim_acc);
    const sycl::device dev = q.get_device();

    auto run_entry = [&](const Dnnl::Mxfp4Entry& e, const engine& eng) -> bool {
        const uint16_t* Xr = X;
        void* Yr = Y;
        if (pad && !prepare_woq_pad(q, X, M, Mp, N, K, out_kind, Xr, Yr)) return false;
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, Xr)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W_s4)},
                               {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, mem(e.sw_md, ws_kn_f16)},
                               {DNNL_ARG_DST, mem(e.y_md, Yr)}});
        if (pad) scatter_woq_pad_out(q, Yr, Y, out_kind, M, N, ldy, accumulate);
        return true;
    };

    std::optional<engine> eng_copy;
    std::optional<Dnnl::Mxfp4Entry> cached;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.s4_group.find(key);
        if (it != d.s4_group.end()) {
            if (!it->second) return false;
            cached = *it->second;
            eng_copy = d.eng;
        } else {
            eng_copy = d.eng;
        }
    }
    if (!eng_copy) return false;
    if (cached) {
        try {
            return run_entry(*cached, *eng_copy);
        } catch (const std::exception&) {
            std::lock_guard<std::mutex> lock(g_dnnl_mu);
            g_dnnl[dev].s4_group[key].reset();
            return false;
        }
    }
    if (q.ext_oneapi_get_state() == sx_exp::queue_state::recording) return false;
    const auto a_dt = a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
    const auto y_dt = out_kind == 2   ? memory::data_type::f16
                      : out_kind == 1 ? memory::data_type::bf16
                                      : memory::data_type::f32;
    const int64_t n_grp = K / group_k;
    const memory::desc a_md({Mp, K}, a_dt, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::s4, memory::format_tag::ba);
    const memory::desc sw_md({n_grp, N}, memory::data_type::f16, memory::format_tag::ab);
    const memory::desc y_md({Mp, N}, y_dt, memory::dims{prim_ldy, 1});
    std::optional<Dnnl::Mxfp4Entry> built;
    try {
        primitive_attr attr;
        attr.set_deterministic(true);
        attr.set_fpmath_mode(fpmath_mode::any, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, 3, {group_k, 1}, memory::data_type::f16);
        if (prim_acc) {
            post_ops po;
            po.append_sum(1.0f);
            attr.set_post_ops(po);
        }
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
            std::strstr(pd.impl_info_str(), ":ref:") == nullptr) {
            built.emplace(Dnnl::Mxfp4Entry{matmul(pd), a_md, w_md, y_md, sw_md});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        if (d.s4_group.size() >= 512) d.s4_group.clear();
        auto [it, inserted] = d.s4_group.try_emplace(key, std::move(built));
        (void) inserted;
        if (!it->second) return false;
        cached = *it->second;
    }
    try {
        return run_entry(*cached, *eng_copy);
    } catch (const std::exception&) {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        g_dnnl[dev].s4_group[key].reset();
        return false;
    }
}
#endif

int64_t onednn_woq_m_bucket(int64_t M) {
#if STRATA_ONEDNN_I8
    return woq_bucket_m(M);
#else
    return M;
#endif
}

bool onednn_mxfp4_ok([[maybe_unused]] void* stream, [[maybe_unused]] bool a_bf16) {
#if STRATA_ONEDNN_I8
    if (!onednn_dense_ok(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        if (auto it = d.mxfp4_probe.find(a_bf16); it != d.mxfp4_probe.end()) return it->second;
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    bool ok = false;
    try {
        using namespace dnnl;
        const auto a_dt = a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
        const memory::desc a_md({64, 256}, a_dt, memory::format_tag::ab);
        const memory::desc w_md({256, 256}, memory::data_type::f4_e2m1, memory::format_tag::ba);
        const memory::desc y_md({64, 256}, memory::data_type::f32, memory::format_tag::ab);
        primitive_attr attr;
        attr.set_deterministic(true);
        attr.set_fpmath_mode(fpmath_mode::any, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, 3, {32, 1}, memory::data_type::e8m0);
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        ok = std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
             std::strstr(pd.impl_info_str(), ":ref:") == nullptr;
    } catch (const std::exception&) {
        ok = false;
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    g_dnnl[dev].mxfp4_probe[a_bf16] = ok;
    return ok;
#else
    return false;
#endif
}

bool onednn_mxfp4_gemm([[maybe_unused]] bool a_bf16, [[maybe_unused]] const uint16_t* X,
                       [[maybe_unused]] const uint8_t* W, [[maybe_unused]] const uint8_t* ws_kn,
                       [[maybe_unused]] void* Y, [[maybe_unused]] int out_kind, int64_t M, int64_t N,
                       [[maybe_unused]] int64_t K, int64_t ldy, [[maybe_unused]] bool accumulate, void* stream) {
    if (M <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    const sycl::backend be = dev.get_backend();
    if (!dev.is_gpu() || (be != sycl::backend::ext_oneapi_level_zero && be != sycl::backend::opencl)) return false;
    if (!onednn_mxfp4_gemm_impl(q, a_bf16, X, W, ws_kn, Y, out_kind, M, N, K, ldy > 0 ? ldy : N, accumulate))
        return false;
    if (!stream) q.wait();
    return true;
#else
    (void) ldy;
    (void) stream;
    return false;
#endif
}

bool mxfp4_blocks_to_onednn(int type, const void* blocks, int64_t N, int64_t K, uint8_t* w_e2m1, uint8_t* ws_kn,
                            void* stream) {
    if (N <= 0 || K <= 0) return true;
    const bool x4 = (type == kNativeMxfp4X4);
    const bool x8 = (type == kNativeMxfp4);
    if (!x4 && !x8) return false;
    const int64_t blk_k = x4 ? 128 : 256;
    if ((K % blk_k) != 0) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const int64_t n_grp = K / 32;
    const int64_t nsub = x4 ? 4 : 8;
    const size_t total = (size_t) N * (size_t) n_grp;
    const auto* src = static_cast<const uint8_t*>(blocks);
    const size_t row_bytes = (size_t) (K / blk_k) * (x4 ? sizeof(mxfp4::BlockX4) : sizeof(mxfp4::BlockX8));
    auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int64_t id = (int64_t) idx[0];
        const int64_t n = id / n_grp;
        const int64_t g = id % n_grp;
        const int64_t b = g / nsub;
        const int64_t s = g % nsub;
        const uint8_t* row = src + (size_t) n * row_bytes;
        uint8_t sc;
        const uint8_t* qs;
        if (x4) {
            const auto* blk = reinterpret_cast<const mxfp4::BlockX4*>(row) + b;
            sc = blk->e[s];
            qs = blk->qs + s * 16;
        } else {
            const auto* blk = reinterpret_cast<const mxfp4::BlockX8*>(row) + b;
            sc = blk->e[s];
            qs = blk->qs + s * 16;
        }
        ws_kn[(size_t) g * (size_t) N + (size_t) n] = sc;
        // split_half (byte j: low=v[j], high=v[j+16]) -> even_low (byte j: low=v[2j], high=v[2j+1])
        uint8_t* dst = w_e2m1 + (size_t) n * (size_t) (K / 2) + (size_t) g * 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t a = qs[2 * j] & 0x0Fu;
            const uint8_t b1 = qs[2 * j + 1] & 0x0Fu;
            dst[j] = (uint8_t) (a | (b1 << 4));
            const uint8_t c = (uint8_t) (qs[2 * j] >> 4);
            const uint8_t d = (uint8_t) (qs[2 * j + 1] >> 4);
            dst[8 + j] = (uint8_t) (c | (d << 4));
        }
    });
    if (!stream) ev.wait();
    return true;
}

bool mxfp4_scales_to_onednn(const uint8_t* scales_nk, int64_t N, int64_t K, uint8_t* ws_kn, void* stream) {
    if (N <= 0 || K <= 0) return true;
    if ((K % 32) != 0) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const int64_t n_grp = K / 32;
    const size_t total = (size_t) N * (size_t) n_grp;
    auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int64_t id = (int64_t) idx[0];
        const int64_t n = id / n_grp;
        const int64_t g = id % n_grp;
        ws_kn[(size_t) g * (size_t) N + (size_t) n] = scales_nk[id];
    });
    if (!stream) ev.wait();
    return true;
}

void onednn_mxfp4_warm_async([[maybe_unused]] const std::vector<Mxfp4WarmShape>& shapes,
                             [[maybe_unused]] const std::vector<int64_t>& rows, [[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    if (shapes.empty() || rows.empty()) return;
    if (!onednn_dense_ok(stream)) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    struct Job {
        bool a_bf16;
        int out_kind;
        int64_t M, N, K;
        bool operator<(const Job& o) const {
            return std::tie(a_bf16, out_kind, M, N, K) < std::tie(o.a_bf16, o.out_kind, o.M, o.N, o.K);
        }
        bool operator==(const Job& o) const {
            return std::tie(a_bf16, out_kind, M, N, K) == std::tie(o.a_bf16, o.out_kind, o.M, o.N, o.K);
        }
    };
    std::vector<Job> jobs;
    jobs.reserve(shapes.size() * rows.size());
    for (const Mxfp4WarmShape& s : shapes) {
        if (s.N <= 0 || s.K <= 0 || (s.K % 32) != 0) continue;
        if (!onednn_mxfp4_ok(stream, s.a_bf16)) continue;
        for (int64_t r : rows) {
            if (r <= 0) continue;
            jobs.push_back({s.a_bf16, s.out_kind, woq_bucket_m(r), s.N, s.K});
        }
    }
    if (jobs.empty()) return;
    std::sort(jobs.begin(), jobs.end());
    jobs.erase(std::unique(jobs.begin(), jobs.end()), jobs.end());
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        eng_copy = g_dnnl[dev].eng;
    }
    if (!eng_copy) return;
    dnnl::engine eng = *eng_copy;
    std::lock_guard<std::mutex> lk(g_dnnl_warm.mu);
    g_dnnl_warm.threads.emplace_back([eng = std::move(eng), dev, jobs = std::move(jobs)]() mutable {
        using namespace dnnl;
        auto build_one = [&](const Job& j) {
            try {
                const auto key = std::make_tuple(j.a_bf16, j.out_kind, j.M, j.N, j.K, j.N, false);
                {
                    std::lock_guard<std::mutex> lock(g_dnnl_mu);
                    if (g_dnnl[dev].mxfp4.count(key) != 0) return;
                }
                const auto a_dt = j.a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
                const auto y_dt = j.out_kind == 2   ? memory::data_type::f16
                                  : j.out_kind == 1 ? memory::data_type::bf16
                                                    : memory::data_type::f32;
                const memory::desc a_md({j.M, j.K}, a_dt, memory::format_tag::ab);
                const memory::desc w_md({j.K, j.N}, memory::data_type::f4_e2m1, memory::format_tag::ba);
                const memory::desc sw_md({j.K / 32, j.N}, memory::data_type::e8m0, memory::format_tag::ab);
                const memory::desc y_md({j.M, j.N}, y_dt, memory::dims{j.N, 1});
                primitive_attr attr;
                attr.set_deterministic(true);
                attr.set_fpmath_mode(fpmath_mode::any, true);
                attr.set_scales(DNNL_ARG_WEIGHTS, 3, {32, 1}, memory::data_type::e8m0);
                const matmul::primitive_desc pd(eng, a_md, w_md, y_md, attr);
                if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
                    std::strstr(pd.impl_info_str(), ":ref:") == nullptr) {
                    Dnnl::Mxfp4Entry entry{matmul(pd), a_md, w_md, y_md, sw_md};
                    std::lock_guard<std::mutex> lock(g_dnnl_mu);
                    Dnnl& d = g_dnnl[dev];
                    if (d.mxfp4.size() < 512) d.mxfp4.try_emplace(key, std::move(entry));
                }
            } catch (const std::exception&) {
            }
        };
        build_one(jobs[0]);
        if (jobs.size() <= 1) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(std::max<size_t>(1, std::min<unsigned>(hw > 0 ? hw : 1, 4u)),
                                                  jobs.size() - 1);
        std::atomic<size_t> next{1};
        std::vector<std::thread> helpers;
        helpers.reserve(n_threads > 0 ? n_threads - 1 : 0);
        auto worker = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                build_one(jobs[i]);
            }
        };
        for (size_t t = 1; t < n_threads; ++t) helpers.emplace_back(worker);
        worker();
        for (std::thread& h : helpers) {
            if (h.joinable()) h.join();
        }
    });
#endif
}

bool onednn_s4_group_ok([[maybe_unused]] void* stream, [[maybe_unused]] int64_t group_k, [[maybe_unused]] bool a_bf16) {
#if STRATA_ONEDNN_I8
    if (group_k <= 0 || !onednn_dense_ok(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    const auto pkey = std::make_pair(group_k, a_bf16);
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        if (auto it = d.s4_group_probe.find(pkey); it != d.s4_group_probe.end()) return it->second;
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    bool ok = false;
    try {
        using namespace dnnl;
        const int64_t k_probe = std::max<int64_t>(256, group_k * 2);
        const auto a_dt = a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
        const memory::desc a_md({64, k_probe}, a_dt, memory::format_tag::ab);
        const memory::desc w_md({k_probe, 256}, memory::data_type::s4, memory::format_tag::ba);
        const memory::desc y_md({64, 256}, memory::data_type::f32, memory::format_tag::ab);
        primitive_attr attr;
        attr.set_deterministic(true);
        attr.set_fpmath_mode(fpmath_mode::any, true);
        attr.set_scales(DNNL_ARG_WEIGHTS, 3, {group_k, 1}, memory::data_type::f16);
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        ok = std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
             std::strstr(pd.impl_info_str(), ":ref:") == nullptr;
    } catch (const std::exception&) {
        ok = false;
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    g_dnnl[dev].s4_group_probe[pkey] = ok;
    return ok;
#else
    return false;
#endif
}

bool onednn_s4_group_gemm([[maybe_unused]] bool a_bf16, [[maybe_unused]] const uint16_t* X,
                          [[maybe_unused]] const uint8_t* W_s4, [[maybe_unused]] const uint16_t* ws_kn_f16,
                          [[maybe_unused]] void* Y, [[maybe_unused]] int out_kind, int64_t M, int64_t N,
                          [[maybe_unused]] int64_t K, int64_t ldy, [[maybe_unused]] int64_t group_k,
                          [[maybe_unused]] bool accumulate, void* stream) {
    if (M <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    const sycl::backend be = dev.get_backend();
    if (!dev.is_gpu() || (be != sycl::backend::ext_oneapi_level_zero && be != sycl::backend::opencl)) return false;
    if (!onednn_s4_group_gemm_impl(q, a_bf16, X, W_s4, ws_kn_f16, Y, out_kind, M, N, K, ldy > 0 ? ldy : N, group_k,
                                   accumulate))
        return false;
    if (!stream) q.wait();
    return true;
#else
    (void) ldy;
    (void) stream;
    return false;
#endif
}

bool autoround4_blocks_to_onednn(int type, const void* blocks, int64_t N, int64_t K, uint8_t* w_s4,
                                 uint16_t* ws_kn_f16, void* stream) {
    if (N <= 0 || K <= 0) return true;
    const bool g128 = (type == autoround4::kType);
    const bool g64 = (type == autoround_g64::kType);
    if (!g128 && !g64) return false;
    const int64_t grp = g128 ? autoround4::kGroup : autoround_g64::kGroup;
    const size_t blk_bytes = g128 ? (size_t) autoround4::kBlockBytes : (size_t) autoround_g64::kBlockBytes;
    const size_t code_bytes = (size_t) (grp / 2);
    if ((K % grp) != 0) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const int64_t n_grp = K / grp;
    const size_t total = (size_t) N * (size_t) n_grp;
    const auto* src = static_cast<const uint8_t*>(blocks);
    const size_t row_bytes = (size_t) n_grp * blk_bytes;
    const size_t out_row_bytes = (size_t) (K / 2);
    auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const int64_t id = (int64_t) idx[0];
        const int64_t n = id / n_grp;
        const int64_t g = id % n_grp;
        const uint8_t* blk = src + (size_t) n * row_bytes + (size_t) g * blk_bytes;
        // FP16 scale sits immediately after code_bytes (offset 64 for g128, offset 32 for g64).
        const uint16_t sc = (uint16_t) ((uint16_t) blk[code_bytes] | ((uint16_t) blk[code_bytes + 1] << 8));
        ws_kn_f16[(size_t) g * (size_t) N + (size_t) n] = sc;
        // Codes are already even_low u4 with symmetric zero-point 8: flipping bit 3 of each nibble (^ 0x88)
        // maps u4 c in [0..15] bit-exactly to two's-complement s4 (c - 8) in [-8..+7] with zero zero-point overhead.
        uint8_t* dst = w_s4 + (size_t) n * out_row_bytes + (size_t) g * code_bytes;
        const size_t n_words = code_bytes / 4u;
        for (size_t w = 0; w < n_words; ++w) {
            uint32_t v = 0;
            std::memcpy(&v, blk + w * 4u, 4u);
            v ^= 0x88888888u;
            std::memcpy(dst + w * 4u, &v, 4u);
        }
    });
    if (!stream) ev.wait();
    return true;
}

void onednn_s4_group_warm_async([[maybe_unused]] const std::vector<S4GroupWarmShape>& shapes,
                                [[maybe_unused]] const std::vector<int64_t>& rows, [[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    if (shapes.empty() || rows.empty()) return;
    if (!onednn_dense_ok(stream)) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    struct Job {
        bool a_bf16;
        int out_kind;
        int64_t M, N, K, group_k;
        bool operator<(const Job& o) const {
            return std::tie(a_bf16, out_kind, M, N, K, group_k) <
                   std::tie(o.a_bf16, o.out_kind, o.M, o.N, o.K, o.group_k);
        }
        bool operator==(const Job& o) const {
            return std::tie(a_bf16, out_kind, M, N, K, group_k) ==
                   std::tie(o.a_bf16, o.out_kind, o.M, o.N, o.K, o.group_k);
        }
    };
    std::vector<Job> jobs;
    jobs.reserve(shapes.size() * rows.size());
    for (const S4GroupWarmShape& s : shapes) {
        if (s.N <= 0 || s.K <= 0 || s.group_k <= 0 || (s.K % s.group_k) != 0) continue;
        if (!onednn_s4_group_ok(stream, s.group_k, s.a_bf16)) continue;
        for (int64_t r : rows) {
            if (r <= 0) continue;
            jobs.push_back({s.a_bf16, s.out_kind, woq_bucket_m(r), s.N, s.K, s.group_k});
        }
    }
    if (jobs.empty()) return;
    std::sort(jobs.begin(), jobs.end());
    jobs.erase(std::unique(jobs.begin(), jobs.end()), jobs.end());
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        eng_copy = g_dnnl[dev].eng;
    }
    if (!eng_copy) return;
    dnnl::engine eng = *eng_copy;
    std::lock_guard<std::mutex> lk(g_dnnl_warm.mu);
    g_dnnl_warm.threads.emplace_back([eng = std::move(eng), dev, jobs = std::move(jobs)]() mutable {
        using namespace dnnl;
        auto build_one = [&](const Job& j) {
            try {
                const auto key = std::make_tuple(j.a_bf16, j.out_kind, j.M, j.N, j.K, j.N, j.group_k, false);
                {
                    std::lock_guard<std::mutex> lock(g_dnnl_mu);
                    if (g_dnnl[dev].s4_group.count(key) != 0) return;
                }
                const auto a_dt = j.a_bf16 ? memory::data_type::bf16 : memory::data_type::f16;
                const auto y_dt = j.out_kind == 2   ? memory::data_type::f16
                                  : j.out_kind == 1 ? memory::data_type::bf16
                                                    : memory::data_type::f32;
                const memory::desc a_md({j.M, j.K}, a_dt, memory::format_tag::ab);
                const memory::desc w_md({j.K, j.N}, memory::data_type::s4, memory::format_tag::ba);
                const memory::desc sw_md({j.K / j.group_k, j.N}, memory::data_type::f16, memory::format_tag::ab);
                const memory::desc y_md({j.M, j.N}, y_dt, memory::dims{j.N, 1});
                primitive_attr attr;
                attr.set_deterministic(true);
                attr.set_fpmath_mode(fpmath_mode::any, true);
                attr.set_scales(DNNL_ARG_WEIGHTS, 3, {j.group_k, 1}, memory::data_type::f16);
                const matmul::primitive_desc pd(eng, a_md, w_md, y_md, attr);
                if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0 &&
                    std::strstr(pd.impl_info_str(), ":ref:") == nullptr) {
                    Dnnl::Mxfp4Entry entry{matmul(pd), a_md, w_md, y_md, sw_md};
                    std::lock_guard<std::mutex> lock(g_dnnl_mu);
                    Dnnl& d = g_dnnl[dev];
                    if (d.s4_group.size() < 512) d.s4_group.try_emplace(key, std::move(entry));
                }
            } catch (const std::exception&) {
            }
        };
        build_one(jobs[0]);
        if (jobs.size() <= 1) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(std::max<size_t>(1, std::min<unsigned>(hw > 0 ? hw : 1, 4u)),
                                                  jobs.size() - 1);
        std::atomic<size_t> next{1};
        std::vector<std::thread> helpers;
        helpers.reserve(n_threads > 0 ? n_threads - 1 : 0);
        auto worker = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                build_one(jobs[i]);
            }
        };
        for (size_t t = 1; t < n_threads; ++t) helpers.emplace_back(worker);
        worker();
        for (std::thread& h : helpers) {
            if (h.joinable()) h.join();
        }
    });
#endif
}

bool onednn_dense_ok([[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    // oneDNN's GPU engine runs on the Level Zero and OpenCL backends; onednn_ok checks whether it accepts the device
    const sycl::backend be = dev.get_backend();
    return dev.is_gpu() && (be == sycl::backend::ext_oneapi_level_zero || be == sycl::backend::opencl) && onednn_ok(q);
#else
    return false;
#endif
}

void onednn_dense_warm_async([[maybe_unused]] const std::vector<DenseWarmShape>& shapes,
                             [[maybe_unused]] const std::vector<int64_t>& rows, [[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    if (shapes.empty() || rows.empty()) return;
    if (strata::env_auto("BLAS") == 1 || strata::env_auto("NO_BLAS") == 1) return;
    if (!onednn_dense_ok(stream)) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        eng_copy = g_dnnl[q.get_device()].eng;
    }
    if (!eng_copy) return;
    struct Job {
        bool bf16;
        bool accumulate;
        int64_t T, N, K;
    };
    std::vector<Job> jobs;
    jobs.reserve(shapes.size() * rows.size() * 2);
    for (const DenseWarmShape& s : shapes) {
        if (s.N <= 0 || s.K <= 0) continue;
        for (int64_t T : rows) {
            if (T <= 0) continue;
            jobs.push_back({s.bf16, false, T, s.N, s.K});
            if (s.bf16) jobs.push_back({true, true, T, s.N, s.K});
        }
    }
    if (jobs.empty()) return;
    dnnl::engine eng = *eng_copy;
    std::lock_guard<std::mutex> lk(g_dnnl_warm.mu);
    g_dnnl_warm.threads.emplace_back([eng = std::move(eng), jobs = std::move(jobs)]() mutable {
        using namespace dnnl;
        auto build_one = [&](const Job& j) {
            try {
                const auto dt = j.bf16 ? memory::data_type::bf16 : memory::data_type::f16;
                const memory::desc a_md({j.T, j.K}, dt, memory::dims{j.K, 1});
                const memory::desc w_md({j.K, j.N}, dt, memory::dims{1, j.K});
                const memory::desc y_md({j.T, j.N}, memory::data_type::f32, memory::dims{j.N, 1});
                primitive_attr attr;
                attr.set_deterministic(true);
                if (j.accumulate) {
                    post_ops po;
                    po.append_sum(1.0f);
                    attr.set_post_ops(po);
                }
                const matmul::primitive_desc pd(eng, a_md, w_md, y_md, attr);
                if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
                    const matmul prim(pd);
                    (void) prim;
                }
                // Also warm the fused BF16-output + sigmoid matmul used by hyper-connection up projections.
                if (j.bf16 && !j.accumulate && j.N >= 4 * j.K && j.K <= 512) {
                    const memory::desc y_bf_md({j.T, j.N}, memory::data_type::bf16, memory::dims{j.N, 1});
                    primitive_attr attr_sig;
                    attr_sig.set_deterministic(true);
                    post_ops po_sig;
                    po_sig.append_eltwise(algorithm::eltwise_logistic, 0.0f, 0.0f);
                    attr_sig.set_post_ops(po_sig);
                    const matmul::primitive_desc pd_sig(eng, a_md, w_md, y_bf_md, attr_sig);
                    if (std::strncmp(pd_sig.impl_info_str(), "ref", 3) != 0) {
                        const matmul prim_sig(pd_sig);
                        (void) prim_sig;
                    }
                }
            } catch (const std::exception& e) {
                (void) e;   // unsupported shape during background warm-up; live call picks fallback
            }
        };
        // Build one seed kernel first so oneDNN / Level Zero module-loader init runs without thread contention.
        build_one(jobs[0]);
        if (jobs.size() <= 1) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(std::max<size_t>(1, std::min<unsigned>(hw > 0 ? hw : 1, 4u)),
                                                  jobs.size() - 1);
        std::atomic<size_t> next{1};
        std::vector<std::thread> helpers;
        helpers.reserve(n_threads > 0 ? n_threads - 1 : 0);
        auto worker = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                build_one(jobs[i]);
            }
        };
        for (size_t t = 1; t < n_threads; ++t) helpers.emplace_back(worker);
        worker();
        for (std::thread& h : helpers) {
            if (h.joinable()) h.join();
        }
    });
#endif
}

void onednn_i8_group_warm_async([[maybe_unused]] const std::vector<I8GroupWarmShape>& shapes,
                                [[maybe_unused]] const std::vector<int64_t>& rows, [[maybe_unused]] void* stream) {
#if STRATA_ONEDNN_I8
    if (shapes.empty() || rows.empty()) return;
    if (!onednn_dense_ok(stream)) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    std::optional<dnnl::engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        eng_copy = g_dnnl[q.get_device()].eng;
    }
    if (!eng_copy) return;
    struct Job {
        int out_kind;
        int64_t M, N, K, group_k;
        bool accumulate;
    };
    std::vector<Job> jobs;
    jobs.reserve(shapes.size() * rows.size());
    for (const I8GroupWarmShape& s : shapes) {
        if (s.N <= 0 || s.K <= 0 || s.group_k <= 0 || (s.K % s.group_k) != 0) continue;
        for (int64_t M : rows) {
            if (M <= 0) continue;
            jobs.push_back({s.out_kind, M, s.N, s.K, s.group_k, s.accumulate});
        }
    }
    if (jobs.empty()) return;
    dnnl::engine eng = *eng_copy;
    std::lock_guard<std::mutex> lk(g_dnnl_warm.mu);
    g_dnnl_warm.threads.emplace_back([eng = std::move(eng), jobs = std::move(jobs)]() mutable {
        using namespace dnnl;
        auto build_one = [&](const Job& j) {
            try {
                const auto y_dt = j.out_kind == 2   ? memory::data_type::f16
                                  : j.out_kind == 1 ? memory::data_type::bf16
                                                    : memory::data_type::f32;
                const memory::desc a_md({j.M, j.K}, memory::data_type::s8, memory::format_tag::ab);
                const memory::desc w_md({j.K, j.N}, memory::data_type::s8, memory::format_tag::ba);
                const memory::desc y_md({j.M, j.N}, y_dt, memory::dims{j.N, 1});
                primitive_attr attr;
                attr.set_deterministic(true);
                attr.set_scales(DNNL_ARG_SRC, 3, {1, j.group_k}, memory::data_type::f32);
                attr.set_scales(DNNL_ARG_WEIGHTS, 3, {j.group_k, 1}, memory::data_type::f32);
                if (j.accumulate) {
                    post_ops po;
                    po.append_sum(1.0f);
                    attr.set_post_ops(po);
                }
                const matmul::primitive_desc pd(eng, a_md, w_md, y_md, attr);
                if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
                    const matmul prim(pd);
                    (void) prim;
                }
            } catch (const std::exception& e) {
                (void) e;
            }
        };
        build_one(jobs[0]);
        if (jobs.size() <= 1) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(std::max<size_t>(1, std::min<unsigned>(hw > 0 ? hw : 1, 4u)),
                                                  jobs.size() - 1);
        std::atomic<size_t> next{1};
        std::vector<std::thread> helpers;
        helpers.reserve(n_threads > 0 ? n_threads - 1 : 0);
        auto worker = [&] {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                build_one(jobs[i]);
            }
        };
        for (size_t t = 1; t < n_threads; ++t) helpers.emplace_back(worker);
        worker();
        for (std::thread& h : helpers) {
            if (h.joinable()) h.join();
        }
    });
#endif
}

void onednn_dense_warm_wait() {
#if STRATA_ONEDNN_I8
    g_dnnl_warm.join();
#endif
}

void onednn_release() {
#if STRATA_ONEDNN_I8
    g_dnnl_warm.join();
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    g_dnnl.clear();
#endif
}

bool onednn_dense_ex([[maybe_unused]] bool bf16, [[maybe_unused]] bool x_t, [[maybe_unused]] bool w_nk,
                     [[maybe_unused]] const uint16_t* X, [[maybe_unused]] const uint16_t* W, [[maybe_unused]] float* Y,
                     int64_t T, int64_t N, [[maybe_unused]] int64_t K, int64_t batch, [[maybe_unused]] int64_t sx,
                     [[maybe_unused]] int64_t sw, [[maybe_unused]] int64_t sy, [[maybe_unused]] int64_t ldx,
                     [[maybe_unused]] int64_t ldw, [[maybe_unused]] int64_t ldy, [[maybe_unused]] float beta,
                     [[maybe_unused]] void* stream) {
    if (T <= 0 || N <= 0 || batch <= 0) return true;
#if STRATA_ONEDNN_I8
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (!onednn_dense_gemm_ex(q, bf16, x_t, w_nk, X, W, Y, T, N, K, batch, sx, sw, sy, ldx, ldw, ldy > 0 ? ldy : N,
                              beta))
        return false;
    if (!stream) q.wait();
    return true;
#else
    return false;
#endif
}

bool onednn_dense(bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, bool accumulate, void* stream) {
    return onednn_dense_ex(bf16, false, true, X, W, Y, T, N, K, 1, 0, 0, 0, K, K, ldy > 0 ? ldy : N,
                           accumulate ? 1.0f : 0.0f, stream);
}

bool onednn_dense_bf16_out([[maybe_unused]] const uint16_t* X, [[maybe_unused]] const uint16_t* W,
                           [[maybe_unused]] uint16_t* Y, int64_t T, int64_t N, [[maybe_unused]] int64_t K,
                           [[maybe_unused]] int eltwise, [[maybe_unused]] float scale, [[maybe_unused]] void* stream) {
    if (T <= 0 || N <= 0) return true;
#if STRATA_ONEDNN_I8
    using namespace dnnl;
    if (strata::env_auto("BLAS") == 1 || strata::env_auto("NO_BLAS") == 1) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (!onednn_ok(q)) return false;
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
    const Dnnl::DenseBf16Key key = std::make_tuple(T, N, K, eltwise, scale_bits);
    const sycl::device dev = q.get_device();
    std::optional<engine> eng_copy;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_mu);
        Dnnl& d = g_dnnl[dev];
        auto it = d.dense_bf16.find(key);
        if (it != d.dense_bf16.end()) {
            if (!it->second) return false;
            try {
                DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
                if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
                const Dnnl::DenseEntry& e = *it->second;
                const auto usm = sycl_interop::memory_kind::usm;
                auto mem = [&](const memory::desc& md, const void* p) {
                    return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
                };
                e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                                       {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                                       {DNNL_ARG_DST, mem(e.y_md, Y)}});
                if (!stream) q.wait();
                return true;
            } catch (const std::exception&) {
                it->second.reset();
                return false;
            }
        }
        eng_copy = d.eng;
    }
    if (!eng_copy) return false;
    const auto dt = memory::data_type::bf16;
    const memory::desc a_md({T, K}, dt, memory::dims{K, 1});
    const memory::desc w_md({K, N}, dt, memory::dims{1, K});
    const memory::desc y_md({T, N}, dt, memory::dims{N, 1});
    std::optional<Dnnl::DenseEntry> built;
    try {
        primitive_attr attr;
        attr.set_deterministic(true);
        post_ops po;
        if (scale != 1.0f) po.append_eltwise(algorithm::eltwise_linear, scale, 0.0f);
        if (eltwise == 1) po.append_eltwise(algorithm::eltwise_swish, 1.0f, 0.0f);
        else if (eltwise == 2) po.append_eltwise(algorithm::eltwise_logistic, 0.0f, 0.0f);
        if (po.len() > 0) attr.set_post_ops(po);
        const matmul::primitive_desc pd(*eng_copy, a_md, w_md, y_md, attr);
        if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) {
            built.emplace(Dnnl::DenseEntry{matmul(pd), a_md, w_md, y_md});
        }
    } catch (const std::exception&) {
        built.reset();
    }
    std::lock_guard<std::mutex> lock(g_dnnl_mu);
    Dnnl& d = g_dnnl[dev];
    if (d.dense_bf16.size() >= 256) d.dense_bf16.clear();
    auto [it, inserted] = d.dense_bf16.try_emplace(key, std::move(built));
    (void) inserted;
    if (!it->second) return false;
    try {
        DnnlStream& ds = core::Runtime::of_queue(q).queue_item<DnnlStream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const Dnnl::DenseEntry& e = *it->second;
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        e.prim.execute(*ds.s, {{DNNL_ARG_SRC, mem(e.a_md, X)},
                               {DNNL_ARG_WEIGHTS, mem(e.w_md, W)},
                               {DNNL_ARG_DST, mem(e.y_md, Y)}});
        if (!stream) q.wait();
        return true;
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
#else
    return false;
#endif
}

}  // namespace strata::kernels
