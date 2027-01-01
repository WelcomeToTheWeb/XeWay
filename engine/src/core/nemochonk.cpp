// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/nemochonk.cpp - NemoChonk on one GPU (nemochonk.hpp): the bring-up runner.  The layer order and every step
// follow src/reference/nc_host.cpp, which follows llama.cpp's src/models/nemochonk.cpp (80ca635e13fe).
#include "strata/core/nemochonk.hpp"

#include "strata/core/conversation_memory.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/progress.hpp"   // the serve watchdog's beats: nemochonk never beat, so a long prefill
                                      // (1-card NC_SPILL especially) tripped the 60 s heartbeat with no progress
#include "nemochonk_snapshot.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/vision_loan.hpp"
#include "strata/artifact/xeway_tensor_store.hpp"
#include "strata/kernels/autoround_g64.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/kernels/mxfp4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/xmx_gemm.hpp"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>

namespace strata::core {
namespace {

namespace k = strata::kernels;

struct Mat {
    const void* data = nullptr;
    const uint16_t* f16 = nullptr;   // an opt-in FP16 copy for a prompt's rows (xmx_gemm; NC_F16_DENSE=1)
    const float* f32 = nullptr;      // a narrow matrix's F32 copy for a prompt's rows (f32_gemm_rows)
    int type = -1;
    int64_t n_in = 0, n_out = 0;
    bool ar64_rot = false;   // AutoRoundG64Rot128: rotate the activation by H128 before the product
};

struct Layer {
    // a recurrent layer's q, k and v FP16 copies as one [q; k; v] matrix (their f16 point into it): a prompt's rows
    // in one product straight into qkv
    const uint16_t* qkv16 = nullptr;
    // and their kNativeQ8Rows rows as one [q; k; v] matrix (their data point into it): a window's rows in one product
    // straight into qkv
    const void* qkv8 = nullptr;
    // and their AutoRoundG64Rot128 rows as one [q; k; v] matrix (their data point into it): one fused QKV product
    // straight into qkv (shared H128 rotation + activation quantization across q/k/v/beta/alpha/gate)
    const void* qkv_ar = nullptr;
    bool rec = false, routes = false, ffn = false;
    int64_t moe = -1;   // the trunk layer's row in the routing histogram (Options::usage), or -1
    int idx = -1;   // the layer's recurrent state or K/V cache
    const float *attn_norm = nullptr, *a_read = nullptr, *a_mix = nullptr, *a_write = nullptr;
    const float *f_read = nullptr, *f_mix = nullptr, *f_write = nullptr, *ffn_norm = nullptr;
    Mat q, k, v, o;
    Mat gate, alpha, beta;   // the delta product's
    const float *conv = nullptr, *dt = nullptr, *a = nullptr, *ssm_norm = nullptr;
    Mat iqb, ik, iproj;      // the indexer's
    const float *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
    Mat up, down;            // the dense FFN, or the shared expert
    int64_t F = 0;
    const float *router = nullptr, *bias = nullptr, *m_read = nullptr, *pre_exp_norm = nullptr,
                *routed_norm = nullptr;
    Mat lat_down, lat_up;
    const void *up_exps = nullptr, *dn_exps = nullptr;
    int up_type = -1, dn_type = -1;
    size_t up_bytes = 0, dn_bytes = 0;   // an expert's stride in up_exps / dn_exps
    // the experts as native blobs (up, then down; to_native): a window's rows go through native_expert_grouped
    bool native = false;
    k::NativeExpertLayout nl;
    int64_t Fe = 0;
};

void to_float(uint32_t type, const uint8_t* src, float* dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * 4);
        return;
    }
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    if (tr == nullptr || tr->to_float == nullptr) throw std::runtime_error("no dequantizer for a tensor type");
    tr->to_float(src, dst, n);
}

// The NemoChonk runner reads its weights through one of two stores: a GGUF model (the qualified path) or a
// GGUF-free XeWay native pack (xeway_tensor_store.hpp).
struct TensorModel {
    const GgufModel* gguf = nullptr;
    const strata::artifact::NativeTensorStore* native = nullptr;
    static TensorModel from_gguf(const GgufModel& g) { TensorModel t; t.gguf = &g; return t; }
    static TensorModel from_native(const strata::artifact::NativeTensorStore& n) { TensorModel t; t.native = &n; return t; }
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        if (gguf != nullptr) return gguf->find(name, shard);
        return native->find(name, shard);
    }
    bool in_bounds(const TensorInfo& t, size_t shard) const {
        if (gguf != nullptr) return gguf->in_bounds(t, shard);
        return native->in_bounds(t, shard);
    }
    const uint8_t* data(size_t shard, const TensorInfo& t) const {
        if (gguf != nullptr) return gguf->shard(shard).tensor_data(t);
        return native->tensor_data(t);
    }
};

}  // namespace

// a range of layers [lb, le) on one GPU: the first takes the embedding, the last the head; the residual streams go
// from one to the next through the host (pass()), a chunk's rows at a time
struct NcStage {
    using Options = NemoChonk::Options;
    using Dump = NemoChonk::Dump;
    TensorModel m;
    ModelSpec s;
    Options opt;
    int dev = 0;
    int64_t lb = 0, le = 0;
    gpu::Stream cs = nullptr;
    std::vector<void*> owned;
    std::vector<void*> owned_host;   // NC_SPILL=1: routed expert blobs in pinned, device-readable host USM
    uint64_t bytes = 0;
    uint64_t host_weight_bytes = 0;
    enum class SpillMode { None, Auto, All };
    SpillMode spill_mode = SpillMode::None;
    int n_spilled = 0;
    uint8_t* staging = nullptr;   // pinned: a mapped file's pages are not a Level Zero copy's source (gpu.hpp)
    static constexpr int64_t kIdxRows = 512;   // the indexer's rows a pass (mqa)
    static constexpr size_t kStaging = 128ull << 20;   // a 2048-token chunk's streams: 72 MiB
    // a pipelined prompt's next chunk taken in ahead (take_ahead, on ps while cs computes the chunk before) into
    // st_ahead; ahead_chunk: which chunk it holds (-1 none).  NC_AHEAD=0: none
    void* ps = nullptr;
    float* st_ahead = nullptr;
    std::mutex ahead_mu;
    int64_t ahead_chunk = -1;
    Dump dump;

    std::vector<Layer> layers;
    int64_t n_layer = 0, N = 0, n_vocab = 0, pos = 0;
    // the shapes
    int64_t H = 0, D = 0, V = 0, R = 0, KC = 0, QW = 0, KW = 0, VW = 0, C = 0;
    int64_t NH = 0, HD = 0, IH = 0, ID = 0, top = 0, E = 0, K = 0, L = 0, Fmax = 0, FeMax = 0;
    float eps = 0, ln_eps = 0, clamp = 0;
    // the embedding (dequantized on the host a row at a time) and the head
    const uint8_t* embd = nullptr;
    uint32_t embd_type = 0;
    const uint8_t* embd_dev = nullptr;   // the first stage's Q8_0 table on its GPU (NC_EMBED_HOST=1: none)
    int32_t* d_tok = nullptr;            // a chunk's tokens there
    const std::vector<const float*>* emb_rows = nullptr;   // --vision: per-position FP32 overrides (host)
    size_t embd_row = 0;
    const float *head_read = nullptr, *out_norm = nullptr;
    Mat out;
    // the sequence's state (the selected slot's; the others' live in slot_save)
    std::vector<float*> gdp_state, gdp_hist;
    std::vector<float*> gdp_snap, hist_snap;   // a window's rows' states (max_t > 1), for rollback
    bool snapping = false;
    bool snap_valid = false;   // rollback scratch belongs to the latest successful snapping forward on this slot
    std::vector<uint16_t*> kc, vc, ikc;
    std::vector<int8_t*> kc_q8, vc_q8;
    std::vector<uint16_t*> ks_q8, vs_q8;
    // time-sliced slots (opt.slots > 1): the non-selected slots' sequence state, saved beside the active members and
    // restored by select_slot.  Slot 0's entry fills on the first switch away from slot 0; slots 1.. are allocated at load.
    int n_slots = 1;
    int cur_slot = 0;
    bool cow = false;   // NC_COW=1 at load: sequence allocations have shared owners; the default path is unchanged
    struct SlotBuffers {
        struct Allocation {
            void* ptr = nullptr;
            size_t bytes = 0;
        };
        int dev = 0;
        size_t bytes = 0;
        std::vector<int64_t> geometry;
        std::vector<float*> gdp_state, gdp_hist, gdp_snap, hist_snap;
        std::vector<uint16_t*> kc, vc, ikc;
        std::vector<int8_t*> kc_q8, vc_q8;
        std::vector<uint16_t*> ks_q8, vs_q8;
        float* d_bias = nullptr;
        uint32_t* d_allowed = nullptr;
        void* bias_allocation = nullptr;   // retained even while the active bias pointer is cleared
        void* allowed_allocation = nullptr;
        float* pend = nullptr;
        float* pend_snap = nullptr;
        std::vector<Allocation> allocations;
        SlotBuffers() = default;
        SlotBuffers(const SlotBuffers&) = delete;
        SlotBuffers& operator=(const SlotBuffers&) = delete;
        ~SlotBuffers() {
            set_current_device(dev);
            for (const Allocation& a : allocations) gpu::free(a.ptr);
        }
    };
    struct SlotSave {
        std::shared_ptr<SlotBuffers> buffers;   // owning; the pointer members below are non-owning aliases
        std::vector<float*> gdp_state, gdp_hist;
        std::vector<float*> gdp_snap, hist_snap;
        std::vector<uint16_t*> kc, vc, ikc;
        std::vector<int8_t*> kc_q8, vc_q8;
        std::vector<uint16_t*> ks_q8, vs_q8;
        float* d_bias = nullptr;
        uint32_t* d_allowed = nullptr;
        int allowed_rows = 0;
        int64_t pos = 0;
        std::vector<int32_t> history;
        k::SamplerParams sampler;
        float* pend = nullptr;
        float* pend_snap = nullptr;   // this slot's snapping window's normed rows, for MTP rollback
        bool pend_ok = false;
        int64_t mtp_done = 0;
        bool snapping = false;
        bool snap_valid = false;
    };
    static_assert(std::is_nothrow_move_constructible_v<SlotSave>);
    static_assert(std::is_nothrow_move_assignable_v<SlotSave>);
    static_assert(std::is_nothrow_copy_assignable_v<k::SamplerParams>);
    std::vector<SlotSave> slot_save;
    std::vector<std::weak_ptr<SlotBuffers>> buffer_registry;   // live owners, including checkpoint-only owners
    // a chunk's buffers
    float *x = nullptr, *st = nullptr, *tmp = nullptr, *cur = nullptr, *rt = nullptr, *upd = nullptr, *aux = nullptr;
    void* xq = nullptr;
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *qkv = nullptr, *mixed = nullptr, *beta = nullptr, *g = nullptr,
          *o = nullptr, *z = nullptr, *y = nullptr;
    float* ar_in = nullptr;   // rotated activation rows for AutoRoundG64Rot128 linears (T * N floats)
    float *q = nullptr, *kk = nullptr, *vv = nullptr, *att = nullptr, *ik = nullptr, *xn = nullptr, *iq = nullptr,
          *iw = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    float* mpart = nullptr;   // nc_mqa_split's scratch
    // native_expert_grouped's narrow-window capacity; a wide decode window sizes it from opt.max_t below
    static constexpr int64_t kNativeRows = 8;
    // rows through the row-exact decode products: always the old eight, extended only by an opt-in wider max_t
    int64_t decode_rows = kNativeRows;
    // the most rows native_expert_grouped takes: a decode window's, or with NC_NATIVE_PROMPT=1 a prompt chunk's too
    int64_t native_rows = kNativeRows;
    bool native_prompt = false;
    // Only a snapshotting verify window takes the opt-in wide path; a prompt tail keeps the old narrow dispatch.
    int64_t row_exact_rows() const { return snapping ? decode_rows : kNativeRows; }
    unsigned long long* gptr = nullptr;
    int32_t *gstart = nullptr, *ngrp = nullptr;
    uint8_t *xq81 = nullptr, *nscr = nullptr;
    int n_native = 0;
    int64_t cur_l = -1;
    int32_t* pbounds = nullptr;   // {0, T} at 2 T: proj()'s one-group bounds for T rows   // the layer moe() runs (NC_NATIVE_CHECK's report)
    float* h = nullptr;
    float *logits = nullptr, *wt = nullptr, *wgrp = nullptr, *lat = nullptr, *eh = nullptr, *ey = nullptr,
          *lsum = nullptr;
    int32_t *idx = nullptr, *bounds = nullptr, *rows = nullptr, *cursor = nullptr, *slot = nullptr, *entry = nullptr,
            *iota = nullptr;
    int32_t* usage_hist = nullptr;   // Options::usage: a row (E counts) a trunk routed layer, on this stage's GPU
    void* xqm = nullptr;
    // opt-in FP16 prompt products on the XMX engines (xmx_gemm), each matrix's FP16 copy beside its Q8_0 (the decode
    // windows'): two B70s at 32K, q/k/v 116 -> 40 ms a 2048-token chunk, +6.3 GiB.  NC_F16_DENSE=1 enables the copies;
    // the default MMQ path keeps every verify cap on the same numerics instead of sizing the set from free VRAM.
    uint16_t* xh = nullptr;   // a prompt's rows as FP16
    bool f16_dense = std::getenv("NC_F16_DENSE") != nullptr && std::getenv("NC_F16_DENSE")[0] == '1';
    float* head_logits = nullptr;
    // the last stage: the head's normed rows, the sampler's
    float* hn = nullptr;
    int32_t* d_pick = nullptr;
    uint32_t* d_nonfinite = nullptr;
    uint32_t* h_nonfinite = nullptr;
    float* d_bias = nullptr;
    uint32_t* d_allowed = nullptr;
    int allowed_rows = 0;
    int32_t* d_hist = nullptr;
    std::vector<int32_t> history;
    k::SamplerParams sampler;
    // the MTP head (the last stage): its layer, cells mtp_done valid; pend the trunk's row before the next token
    bool mtp = false;
    Layer mL;
    Mat ehp;
    const float *enorm = nullptr, *hnorm = nullptr, *shn = nullptr;
    float *pend = nullptr, *mg = nullptr, *mout = nullptr;
    bool pend_ok = false;
    int64_t mtp_done = 0;
    int64_t chk_n = 0, chk_hit = 0;
    uint64_t sel_reused = 0;   // draft rows that reused step 0's indexer selection (NC_MTP_SEL_REUSE)
    // NC_PROFILE=1: the stream synced after each part of a chunk, its time added up (ms), printed every 64 chunks.
    // MTP has its own timer and inner bins: its mqa()/moe() calls must not inflate the trunk's bins or shorten bin 6.
    bool prof = std::getenv("NC_PROFILE") != nullptr;
    bool prof_prompt = prof && std::getenv("NC_PROFILE")[0] == '2';
    int64_t prof_every = prof_prompt ? 8 : 64;
    double prof_ms[24] = {};
    double prof_mtp_ms[24] = {};
    int64_t prof_n = 0;
    std::chrono::steady_clock::time_point prof_t;
    std::chrono::steady_clock::time_point prof_mtp_t;
    bool prof_in_mtp = false;
    bool prof_on = false;   // this chunk is a decode window (T <= max_t): the profile counts those only
    void tick(int part) {
        if (!prof_on) return;
        auto& previous = prof_in_mtp ? prof_mtp_t : prof_t;
        double* bins = prof_in_mtp ? prof_mtp_ms : prof_ms;
        gpu::stream_sync(cs);
        const auto now = std::chrono::steady_clock::now();
        if (part >= 0) bins[part] += std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
    }
    struct MtpProfileScope {
        NcStage& stage;
        bool previous;
        explicit MtpProfileScope(NcStage& s) : stage(s), previous(s.prof_in_mtp) {
            stage.prof_in_mtp = true;
            if (!previous && stage.prof_on) {
                gpu::stream_sync(stage.cs);
                stage.prof_mtp_t = std::chrono::steady_clock::now();
            }
        }
        ~MtpProfileScope() { stage.prof_in_mtp = previous; }
    };
    struct ChunkProfileScope {
        NcStage& stage;
        explicit ChunkProfileScope(NcStage& s) : stage(s) {}
        ~ChunkProfileScope() {
            stage.prof_on = false;
            stage.prof_in_mtp = false;
        }
    };

    ~NcStage() {
        set_current_device(dev);
        if (cs != nullptr) gpu::stream_sync(cs);
        if (ps != nullptr) {
            gpu::stream_sync(ps);
            gpu::stream_destroy(ps);
        }
        for (void* p : owned) gpu::free(p);
        for (void* p : owned_host) gpu::free(p);
        if (h_nonfinite != nullptr) gpu::free(h_nonfinite);
        if (staging != nullptr) gpu::free(staging);
        if (cs != nullptr) gpu::stream_destroy(cs);
    }

    template <class T> T* dalloc(int64_t n, std::string& err) {
        const size_t b = (size_t) std::max<int64_t>(n, 1) * sizeof(T);
        void* p = gpu::alloc_device(b);
        if (p == nullptr) {
            err = "nemochonk: device allocation of " + std::to_string(b) + " bytes failed: " + gpu::last_error();
            return nullptr;
        }
        owned.push_back(p);
        bytes += b;
        return static_cast<T*>(p);
    }

    template <class T> T* walloc(int64_t n, std::string& err, bool to_host) {
        if (!to_host) return dalloc<T>(n, err);
        const size_t b = (size_t) std::max<int64_t>(n, 1) * sizeof(T);
        void* p = gpu::alloc_host(b);
        if (p == nullptr) {
            err = "nemochonk: host allocation of " + std::to_string(b) + " bytes for NC_SPILL failed: " +
                  gpu::last_error();
            return nullptr;
        }
        if (!gpu::kernels_read_host(p)) {
            gpu::free(p);
            err = "nemochonk: NC_SPILL host allocation is not readable by GPU " + std::to_string(dev);
            return nullptr;
        }
        owned_host.push_back(p);
        host_weight_bytes += b;
        return static_cast<T*>(p);
    }

    // Decide whether a routed layer's experts (steady_bytes on device, peak_bytes during load/to_native) should be
    // placed in host USM (true) or device VRAM (false).  Under NC_SPILL=1/auto, fill each GPU's remaining VRAM
    // (after dense weights, all slots' KV/recurrent caches, and scratch are allocated) down to safety headroom,
    // spilling only the routed layers that do not fit.  NC_SPILL=all/2 spills every routed layer; unset/0 never spills.
    bool choose_layer_spill(size_t steady_bytes, size_t peak_bytes, bool& warned_mem_info) {
        if (spill_mode == SpillMode::None) return false;
        if (spill_mode == SpillMode::All) return true;
        const uint64_t max_alloc = max_alloc_bytes();
        if (max_alloc > 0 && steady_bytes > (size_t) max_alloc) return true;
        size_t free_b = 0, total_b = 0;
        if (!gpu::mem_info(&free_b, &total_b)) {
            if (!warned_mem_info) {
                std::fprintf(stderr,
                             "nemochonk: GPU %d: free memory unknown (%s); spilling routed experts to host RAM\n",
                             dev, gpu::last_error());
                warned_mem_info = true;
            }
            return true;
        }
        size_t headroom = (size_t) vram_room(total_b, /*parts*/ 1, /*least*/ 768ull << 20, /*most*/ 1536ull << 20);
        if (const char* v = std::getenv("NC_SPILL_HEADROOM_MIB"); v != nullptr && v[0] != '\0') {
            char* end = nullptr;
            const long mib = std::strtol(v, &end, 10);
            if (end != v && *end == '\0' && mib >= 0) headroom = (size_t) mib << 20;
        }
        const size_t avail = free_b > headroom ? free_b - headroom : 0;
        return peak_bytes > avail;
    }

    void release(const void* p, size_t n) {
        const auto it = std::find(owned.begin(), owned.end(), p);
        if (it == owned.end()) return;   // host-resident spill weights are immutable and released by ~NcStage
        owned.erase(it);
        gpu::free(p);
        bytes -= std::min(bytes, n);
    }

    std::vector<int64_t> cow_geometry() const {
        return {N, H, D, V, R, KC, QW, KW, VW, C, NH, HD, IH, ID, top, E, K, L, n_vocab,
                opt.cells, opt.max_t, decode_rows, n_slots, mtp ? 1 : 0, opt.kv_int8 ? 1 : 0};
    }

    uint64_t total_bytes() const {
        if (!cow) return bytes;
        uint64_t total = bytes;
        std::vector<const SlotBuffers*> seen;
        for (const auto& weak : buffer_registry) {
            const auto owner = weak.lock();
            if (!owner || std::find(seen.begin(), seen.end(), owner.get()) != seen.end()) continue;
            seen.push_back(owner.get());
            total += owner->bytes;
        }
        return total;
    }

    void register_owner(const std::shared_ptr<SlotBuffers>& owner) {
        buffer_registry.erase(std::remove_if(buffer_registry.begin(), buffer_registry.end(),
                                             [](const auto& weak) { return weak.expired(); }),
                              buffer_registry.end());
        for (const auto& weak : buffer_registry)
            if (weak.lock() == owner) return;
        buffer_registry.push_back(owner);
    }

    bool adopt_allocation(const std::shared_ptr<SlotBuffers>& owner, void* p, size_t n, std::string& err) {
        const auto it = std::find(owned.begin(), owned.end(), p);
        if (it == owned.end()) {
            err = "nemochonk: COW allocation is missing from the stage's ownership record";
            return false;
        }
        owner->allocations.push_back({p, n});
        owned.erase(it);
        bytes -= std::min(bytes, n);
        owner->bytes += n;
        return true;
    }

    static void prepare_aliases(const SlotBuffers& b, SlotSave& dst) {
        dst.gdp_state = b.gdp_state;
        dst.gdp_hist = b.gdp_hist;
        dst.gdp_snap = b.gdp_snap;
        dst.hist_snap = b.hist_snap;
        dst.kc = b.kc;
        dst.vc = b.vc;
        dst.kc_q8 = b.kc_q8;
        dst.vc_q8 = b.vc_q8;
        dst.ks_q8 = b.ks_q8;
        dst.vs_q8 = b.vs_q8;
        dst.ikc = b.ikc;
        dst.d_bias = b.d_bias;
        dst.d_allowed = b.d_allowed;
        dst.pend = b.pend;
        dst.pend_snap = b.pend_snap;
    }

    static void copy_metadata(const SlotSave& src, SlotSave& dst) {
        dst.allowed_rows = src.allowed_rows;
        dst.pos = src.pos;
        dst.history = src.history;
        dst.sampler = src.sampler;
        dst.pend_ok = src.pend_ok;
        dst.mtp_done = src.mtp_done;
        dst.snapping = src.snapping;
        dst.snap_valid = src.snap_valid;
    }

    void copy_active_metadata(SlotSave& dst) const {
        dst.allowed_rows = allowed_rows;
        dst.pos = pos;
        dst.history = history;
        dst.sampler = sampler;
        dst.pend_ok = pend_ok;
        dst.mtp_done = mtp_done;
        dst.snapping = snapping;
        dst.snap_valid = snap_valid;
    }

    void commit_active(SlotSave& src) noexcept {
        gdp_state = std::move(src.gdp_state);
        gdp_hist = std::move(src.gdp_hist);
        gdp_snap = std::move(src.gdp_snap);
        hist_snap = std::move(src.hist_snap);
        kc = std::move(src.kc);
        vc = std::move(src.vc);
        kc_q8 = std::move(src.kc_q8);
        vc_q8 = std::move(src.vc_q8);
        ks_q8 = std::move(src.ks_q8);
        vs_q8 = std::move(src.vs_q8);
        ikc = std::move(src.ikc);
        d_bias = src.d_bias;
        d_allowed = src.d_allowed;
        allowed_rows = src.allowed_rows;
        pos = src.pos;
        history = std::move(src.history);
        sampler = src.sampler;
        pend = src.pend;
        pend_ok = src.pend_ok;
        mtp_done = src.mtp_done;
        snapping = src.snapping;
        snap_valid = src.snap_valid;
    }

    void sync_aliases(SlotSave& ss, bool active) {
        prepare_aliases(*ss.buffers, ss);
        if (!active) return;
        gdp_state = ss.gdp_state;
        gdp_hist = ss.gdp_hist;
        gdp_snap = ss.gdp_snap;
        hist_snap = ss.hist_snap;
        kc = ss.kc;
        vc = ss.vc;
        kc_q8 = ss.kc_q8;
        vc_q8 = ss.vc_q8;
        ks_q8 = ss.ks_q8;
        vs_q8 = ss.vs_q8;
        ikc = ss.ikc;
        d_bias = ss.d_bias;
        d_allowed = ss.d_allowed;
        pend = ss.pend;
    }

    bool adopt_cow_slot(SlotSave& ss, bool active, std::string& err) {
        auto owner = std::make_shared<SlotBuffers>();
        owner->dev = dev;
        owner->geometry = cow_geometry();
        if (active) {
            owner->gdp_state = gdp_state;
            owner->gdp_hist = gdp_hist;
            owner->gdp_snap = gdp_snap;
            owner->hist_snap = hist_snap;
            owner->kc = kc;
            owner->vc = vc;
            owner->kc_q8 = kc_q8;
            owner->vc_q8 = vc_q8;
            owner->ks_q8 = ks_q8;
            owner->vs_q8 = vs_q8;
            owner->ikc = ikc;
            owner->d_bias = d_bias;
            owner->d_allowed = d_allowed;
            owner->pend = pend;
        } else {
            owner->gdp_state = ss.gdp_state;
            owner->gdp_hist = ss.gdp_hist;
            owner->gdp_snap = ss.gdp_snap;
            owner->hist_snap = ss.hist_snap;
            owner->kc = ss.kc;
            owner->vc = ss.vc;
            owner->kc_q8 = ss.kc_q8;
            owner->vc_q8 = ss.vc_q8;
            owner->ks_q8 = ss.ks_q8;
            owner->vs_q8 = ss.vs_q8;
            owner->ikc = ss.ikc;
            owner->d_bias = ss.d_bias;
            owner->d_allowed = ss.d_allowed;
            owner->pend = ss.pend;
        }
        owner->pend_snap = ss.pend_snap;
        owner->bias_allocation = owner->d_bias;
        owner->allowed_allocation = owner->d_allowed;
        auto adopt_vec = [&](const auto& vec, size_t n) {
            for (auto* p : vec)
                if (!adopt_allocation(owner, p, n, err)) return false;
            return true;
        };
        const size_t sv = (size_t) (H * V * D) * sizeof(float);
        const size_t sh = (size_t) ((KC - 1) * C) * sizeof(float);
        const size_t kv = (size_t) (opt.cells * HD) * sizeof(uint16_t);
        const size_t kv8 = (size_t) (opt.cells * HD) * sizeof(int8_t);
        const size_t kvs = (size_t) (opt.cells * (HD / k::kNcKvQ8Group)) * sizeof(uint16_t);
        const size_t iw = (size_t) (opt.cells * ID) * sizeof(uint16_t);
        if (!adopt_vec(owner->gdp_state, sv) || !adopt_vec(owner->gdp_hist, sh) ||
            !adopt_vec(owner->gdp_snap, (size_t) opt.max_t * sv) ||
            !adopt_vec(owner->hist_snap, (size_t) opt.max_t * sh) ||
            !adopt_vec(owner->kc, kv) || !adopt_vec(owner->vc, kv) ||
            !adopt_vec(owner->kc_q8, kv8) || !adopt_vec(owner->vc_q8, kv8) ||
            !adopt_vec(owner->ks_q8, kvs) || !adopt_vec(owner->vs_q8, kvs) ||
            !adopt_vec(owner->ikc, iw))
            return false;
        if (owner->pend != nullptr && !adopt_allocation(owner, owner->pend, (size_t) N * sizeof(float), err))
            return false;
        if (owner->pend_snap != nullptr &&
            !adopt_allocation(owner, owner->pend_snap,
                              (size_t) std::max<int64_t>(opt.max_t, decode_rows) * N * sizeof(float), err))
            return false;
        if (owner->d_bias != nullptr &&
            !adopt_allocation(owner, owner->d_bias, (size_t) n_vocab * sizeof(float), err))
            return false;
        const size_t words = (size_t) ((n_vocab + 31) / 32);
        if (owner->d_allowed != nullptr &&
            !adopt_allocation(owner, owner->d_allowed, (size_t) opt.max_t * words * sizeof(uint32_t), err))
            return false;
        ss.buffers = std::move(owner);
        register_owner(ss.buffers);
        sync_aliases(ss, active);
        return true;
    }

    bool adopt_cow_slots(std::string& err) {
        if (!cow) return true;
        if (slot_save.size() != (size_t) n_slots) slot_save.resize((size_t) n_slots);
        for (int slot = 0; slot < n_slots; ++slot)
            if (!adopt_cow_slot(slot_save[(size_t) slot], slot == cur_slot, err)) return false;
        return true;
    }

    std::shared_ptr<SlotBuffers> prepare_cow_clone(int slot, std::string& err) {
        if (slot < 0 || slot >= n_slots || slot_save[(size_t) slot].buffers == nullptr) {
            err = "nemochonk: COW clone has no slot allocation set";
            return nullptr;
        }
        const std::shared_ptr<SlotBuffers> source = slot_save[(size_t) slot].buffers;
        set_current_device(dev);
        if (!gpu::stream_sync(cs) || (ps != nullptr && !gpu::stream_sync(ps))) {
            err = std::string("nemochonk: COW clone sync: ") + gpu::last_error();
            return nullptr;
        }
        auto owner = std::make_shared<SlotBuffers>();
        owner->dev = dev;
        owner->geometry = source->geometry;
        owner->allocations.reserve(source->allocations.size());
        std::string failure;
        for (const SlotBuffers::Allocation& a : source->allocations) {
            void* p = gpu::alloc_device(a.bytes);
            if (p == nullptr) {
                failure = "nemochonk: COW clone allocation of " + std::to_string(a.bytes) +
                          " bytes failed: " + gpu::last_error();
                break;
            }
            owner->allocations.push_back({p, a.bytes});
            owner->bytes += a.bytes;
            if (!gpu::copy_async(p, a.ptr, a.bytes, cs, "nemochonk COW clone")) {
                failure = std::string("nemochonk: COW clone copy: ") + gpu::last_error();
                break;
            }
        }
        if (failure.empty() && !gpu::stream_sync(cs))
            failure = std::string("nemochonk: COW clone completion: ") + gpu::last_error();
        if (!failure.empty()) {
            (void) gpu::stream_sync(cs);   // earlier async copies must finish before owner frees their destinations
            err = failure;
            return nullptr;
        }
        bool remap_ok = true;
        auto remap = [&](const void* p) -> void* {
            if (p == nullptr) return nullptr;
            for (size_t i = 0; i < source->allocations.size(); ++i)
                if (source->allocations[i].ptr == p) return owner->allocations[i].ptr;
            remap_ok = false;
            return nullptr;
        };
        auto remap_vec = [&](const auto& src, auto& dst) {
            using V = std::decay_t<decltype(dst)>;
            using P = typename V::value_type;
            for (auto* p : src) {
                if (p == nullptr) {
                    dst.push_back(nullptr);
                    continue;
                }
                void* q = remap(p);
                if (q == nullptr) return;
                dst.push_back(static_cast<P>(q));
            }
        };
        remap_vec(source->gdp_state, owner->gdp_state);
        remap_vec(source->gdp_hist, owner->gdp_hist);
        remap_vec(source->gdp_snap, owner->gdp_snap);
        remap_vec(source->hist_snap, owner->hist_snap);
        remap_vec(source->kc, owner->kc);
        remap_vec(source->vc, owner->vc);
        remap_vec(source->kc_q8, owner->kc_q8);
        remap_vec(source->vc_q8, owner->vc_q8);
        remap_vec(source->ks_q8, owner->ks_q8);
        remap_vec(source->vs_q8, owner->vs_q8);
        remap_vec(source->ikc, owner->ikc);
        owner->d_bias = static_cast<float*>(remap(source->d_bias));
        owner->d_allowed = static_cast<uint32_t*>(remap(source->d_allowed));
        owner->bias_allocation = remap(source->bias_allocation);
        owner->allowed_allocation = remap(source->allowed_allocation);
        owner->pend = static_cast<float*>(remap(source->pend));
        owner->pend_snap = static_cast<float*>(remap(source->pend_snap));
        if (!remap_ok) {
            err = "nemochonk: COW clone found a pointer outside its allocation record";
            return nullptr;
        }
        return owner;
    }

    bool validate_cow_owner(const std::shared_ptr<SlotBuffers>& owner, std::string& err) const {
        if (owner == nullptr || owner->dev != dev || owner->geometry != cow_geometry()) {
            err = "nemochonk: the COW checkpoint's slot or model shape differs";
            return false;
        }
        return true;
    }

    bool adopt_current_allocation(void* p, size_t n, std::string& err) {
        if (!cow) return true;
        SlotSave& ss = slot_save[(size_t) cur_slot];
        if (ss.buffers == nullptr) {
            err = "nemochonk: COW is enabled but the selected slot has no allocation owner";
            return false;
        }
        return adopt_allocation(ss.buffers, p, n, err);
    }

    // a routed layer's MXFP4 experts as kNativeMxfp4, straight into native_expert_grouped's blobs (to_native's
    // Regroup one MXFP4 routed-expert tensor (when only up or only down is MXFP4 in a mixed-quant file).
    bool mx4_one(const std::string& name, int64_t cols, int64_t rows, const void*& out_ptr, int& out_type,
                 size_t& out_bytes, std::string& err, bool to_host) {
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr || t->elements() != (uint64_t) (cols * rows * E) || cols % 256 != 0) {
            err = "nemochonk: " + name + ": MXFP4 experts of an unexpected shape";
            return false;
        }
        const size_t eb = k::nc_mmq_row_bytes(k::kNativeMxfp4, cols) * (size_t) rows;
        auto* blob = walloc<uint8_t>(E * (int64_t) eb, err, to_host);
        if (blob == nullptr) return false;
        using Block = k::mxfp4::BlockX8;
        const uint8_t* src = m.data(sh, *t);
        constexpr int64_t kBatch = 16;
        std::vector<uint8_t> host((size_t) kBatch * eb);
        for (int64_t e0 = 0; e0 < E; e0 += kBatch) {
            const int64_t n = std::min(kBatch, E - e0);
            std::vector<std::thread> th;
            for (int64_t i = 0; i < n; ++i)
                th.emplace_back([&, i] {
                    k::mxfp4::regroup_x8(src + (size_t) (e0 + i) * eb,
                                         reinterpret_cast<Block*>(host.data() + (size_t) i * eb),
                                         (int64_t) (eb / sizeof(Block)));
                });
            for (auto& x : th) x.join();
            if (!put(blob + (size_t) e0 * eb, host.data(), (size_t) n * eb, err)) return false;
        }
        out_ptr = blob;
        out_type = k::kNativeMxfp4;
        out_bytes = eb;
        return true;
    }

    // layout, with no second copy on the device): the same values, regrouped on the host
    bool mx4_experts(Layer& b, const std::string& up, const std::string& dn, std::string& err, bool to_host) {
        size_t su = 0, sd = 0;
        const TensorInfo *tu = find(up, su), *td = find(dn, sd);
        if (tu == nullptr || td == nullptr || tu->elements() != (uint64_t) (L * b.Fe * E) ||
            td->elements() != (uint64_t) (L * b.Fe * E) || L % 256 != 0 || b.Fe % 256 != 0) {
            err = "nemochonk: " + up + ": MXFP4 experts of an unexpected shape";
            return false;
        }
        const size_t ub = k::nc_mmq_row_bytes(k::kNativeMxfp4, L) * (size_t) b.Fe;
        const size_t db = k::nc_mmq_row_bytes(k::kNativeMxfp4, b.Fe) * (size_t) L, eb = ub + db;
        auto* blob = walloc<uint8_t>(E * (int64_t) eb, err, to_host);
        if (blob == nullptr) return false;
        using Block = k::mxfp4::BlockX8;
        const uint8_t *pu = m.data(su, *tu), *pd = m.data(sd, *td);
        constexpr int64_t kBatch = 16;
        std::vector<uint8_t> host((size_t) kBatch * eb);
        for (int64_t e0 = 0; e0 < E; e0 += kBatch) {
            const int64_t n = std::min(kBatch, E - e0);
            std::vector<std::thread> th;
            for (int64_t i = 0; i < n; ++i)
                th.emplace_back([&, i] {
                    uint8_t* h = host.data() + (size_t) i * eb;
                    k::mxfp4::regroup_x8(pu + (size_t) (e0 + i) * ub, reinterpret_cast<Block*>(h), (int64_t) (ub / sizeof(Block)));
                    k::mxfp4::regroup_x8(pd + (size_t) (e0 + i) * db, reinterpret_cast<Block*>(h + ub), (int64_t) (db / sizeof(Block)));
                });
            for (auto& x : th) x.join();
            if (!put(blob + (size_t) e0 * eb, host.data(), (size_t) n * eb, err)) return false;
        }
        b.up_type = b.dn_type = k::kNativeMxfp4;
        b.up_exps = blob;
        b.dn_exps = blob + ub;
        b.up_bytes = b.dn_bytes = eb;
        if (to_host) return true;   // the grouped MMQ reads the host blobs directly; no device-native copy
        static const bool off = [] { const char* v = std::getenv("NC_NATIVE_EXPERTS"); return v != nullptr && v[0] == '0'; }();
        if (off || !k::native_expert_supported(b.up_type, b.dn_type, L, b.Fe)) return true;
        b.nl = k::native_expert_layout(b.up_type, b.dn_type, L, b.Fe, -1, false);
        if (b.nl.up_off != 0 || b.nl.down_off != ub || b.nl.bytes != eb) { err = "nemochonk: the MXFP4 experts' layout"; return false; }
        b.nl.act = k::kActRelu2;
        b.nl.relu_clamp = clamp;
        b.native = true;
        ++n_native;
        return true;
    }

    // a routed layer's experts laid out as native_expert_grouped's blobs, the same bytes: expert e's up rows then its
    // down rows at blob + e * nl.bytes.  The prompt's grouped products read them in place (an expert's stride the
    // blob's).  A type or shape the native kernels do not take keeps the two tensors.  NC_NATIVE_EXPERTS=0: never;
    // NC_NATIVE_MTP=0: not the MTP head's.
    bool to_native(Layer& b, std::string& err, bool to_host) {
        if (to_host) return true;   // keep the separate host-resident up/down tensors for the grouped MMQ
        static const bool off = [] { const char* v = std::getenv("NC_NATIVE_EXPERTS"); return v != nullptr && v[0] == '0'; }();
        static const bool mtp_off = [] { const char* v = std::getenv("NC_NATIVE_MTP"); return v != nullptr && v[0] == '0'; }();
        if (off || (mtp_off && &b == &mL) || !k::native_expert_supported(b.up_type, b.dn_type, L, b.Fe)) return true;
        k::NativeExpertLayout nl = k::native_expert_layout(b.up_type, b.dn_type, L, b.Fe, -1, false);
        if (nl.up_off != 0 || nl.down_off != b.up_bytes || nl.bytes != b.up_bytes + b.dn_bytes) return true;
        nl.act = k::kActRelu2;
        nl.relu_clamp = clamp;
        uint8_t* blob = dalloc<uint8_t>(E * (int64_t) nl.bytes, err);
        if (blob == nullptr) return false;
        if (!gpu::copy2d_async(blob, nl.bytes, b.up_exps, b.up_bytes, b.up_bytes, (size_t) E, cs) ||
            !gpu::copy2d_async(blob + b.up_bytes, nl.bytes, b.dn_exps, b.dn_bytes, b.dn_bytes, (size_t) E, cs) ||
            !gpu::stream_sync(cs)) {
            err = std::string("nemochonk: the experts' blobs: ") + gpu::last_error();
            return false;
        }
        release(b.up_exps, b.up_bytes * (size_t) E);
        release(b.dn_exps, b.dn_bytes * (size_t) E);
        b.up_exps = blob;
        b.dn_exps = blob + b.up_bytes;
        b.up_bytes = b.dn_bytes = nl.bytes;
        b.nl = nl;
        b.native = true;
        ++n_native;
        return true;
    }

    const TensorInfo* find(const std::string& name, size_t& sh) const {
        const TensorInfo* t = m.find(name, &sh);
        return t != nullptr && m.in_bounds(*t, sh) ? t : nullptr;
    }
    bool has(const std::string& name) const {
        size_t sh = 0;
        return find(name, sh) != nullptr;
    }

    // host bytes to the device through the pinned staging buffer; an NC_SPILL destination is already host USM
    bool put(void* dst, const void* src, size_t n, std::string& err) {
        if (spill_mode != SpillMode::None && gpu::is_host_usm(dst)) {
            std::memcpy(dst, src, n);
            return true;
        }
        const auto* s8 = static_cast<const uint8_t*>(src);
        auto* d8 = static_cast<uint8_t*>(dst);
        for (size_t at = 0; at < n; at += kStaging) {
            const size_t len = std::min(kStaging, n - at);
            std::memcpy(staging, s8 + at, len);
            if (!gpu::copy_async(d8 + at, staging, len, cs, "nemochonk upload") || !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: upload failed: ") + gpu::last_error();
                return false;
            }
        }
        return true;
    }

    // a vector of n values (F32, F16, or BF16 in the file) as F32 on the device
    const float* vec(const std::string& name, int64_t n, std::string& err) {
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return nullptr; }
        if ((int64_t) t->elements() != n ||
            (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)) {
            err = "nemochonk: " + name + " is not " + std::to_string(n) + " F32, F16, or BF16 values";
            return nullptr;
        }
        std::vector<float> host((size_t) n);
        to_float(t->type, m.data(sh, *t), host.data(), n);
        float* d = dalloc<float>(n, err);
        if (d == nullptr || !put(d, host.data(), (size_t) n * 4, err)) return nullptr;
        return d;
    }

    // raw bytes of a tensor on the device, or in host USM for an NC_SPILL expert tensor
    const void* raw(const std::string& name, const TensorInfo*& t, std::string& err, bool host = false) {
        size_t sh = 0;
        t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return nullptr; }
        const uint64_t b = tensor_payload_bytes(*t);
        if (b == 0) { err = "nemochonk: " + name + " has a type or shape this reader cannot size"; return nullptr; }
        uint8_t* d = host ? walloc<uint8_t>((int64_t) b, err, true) : dalloc<uint8_t>((int64_t) b, err);
        if (d == nullptr || !put(d, m.data(sh, *t), b, err)) return nullptr;
        return d;
    }

    // a matrix {n_in, n_out} for the native MMVQ
    bool mat(const std::string& name, int64_t n_in, int64_t n_out, Mat& w, std::string& err) {
        const TensorInfo* t = nullptr;
        size_t sh = 0;
        const TensorInfo* ti = find(name, sh);
        if (ti == nullptr) { err = "nemochonk: no tensor " + name; return false; }
        if ((int64_t) ti->shape[0] != n_in || (int64_t) ti->elements() != n_in * n_out) {
            err = "nemochonk: " + name + " is not {" + std::to_string(n_in) + ", " + std::to_string(n_out) + "}";
            return false;
        }
        if (ti->type == k::autoround_g64::kType) return mat_autoround_g64(name, n_in, n_out, w, err);
        // a float matrix (Unsloth's F32 indexer.proj, the BF16 dense ones of a UD-Q8 file) as Q8_0
        if (ti->type == GGML_TYPE_F32 || ti->type == GGML_TYPE_F16 || ti->type == GGML_TYPE_BF16)
            return mat_q8(name, n_in, n_out, w, err);
        if (!k::native_mmvq_supported((int) ti->type)) {
            err = "nemochonk: " + name + " is " + ti->type_name() + ", which the native MMVQ does not take";
            return false;
        }
        w.data = raw(name, t, err);
        w.type = (int) ti->type;
        w.n_in = n_in;
        w.n_out = n_out;
        if (w.data == nullptr) return false;
        return prompt_copies(name, n_in, n_out, w, err) && q8_to_rows(w, err);
    }

    // a Q8_0 matrix in kNativeQ8Rows' layout (each row's int8 values, then its scales), the one the decode products
    // are tuned for, the same sums in the same order; its GGUF bytes in place.  NC_Q8_ROWS=0: GGUF order
    bool q8_to_rows(Mat& w, std::string& err) {
        static const bool on = [] { const char* v = std::getenv("NC_Q8_ROWS"); return v == nullptr || v[0] != '0'; }();
        if (!on || w.type != GGML_TYPE_Q8_0 || w.n_in % 64 != 0) return true;
        k::native_q8_0_to_rows(const_cast<void*>(w.data), (int) w.n_in, (int) w.n_out, cs);
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: Q8_0 rows: ") + gpu::last_error(); return false; }
        w.type = k::kNativeQ8Rows;
        return true;
    }

    // a matrix's copies for a prompt's rows (proj): FP16 for xmx_gemm, F32 for a narrow one
    bool prompt_copies(const std::string& name, int64_t n_in, int64_t n_out, Mat& w, std::string& err) {
        size_t sh = 0;
        if (f16_dense && n_out <= 65536 && n_out % 16 == 0 && n_in % 32 == 0) {
            f16_want.push_back({m, name, &w});   // fp16_copies, once all the stage needs is on its GPU
        }
        // a narrow matrix xmx_gemm does not take (outputs not a multiple of 16): the indexer's head weights (4), the
        // recurrent layers' beta (72) and alpha (24); the MMVQ took a 1024-token chunk 8 rows a pass
        if (n_out % 16 != 0 && n_out <= 256) {
            const TensorInfo* ti2 = find(name, sh);
            std::vector<float> f((size_t) (n_in * n_out));
            const size_t in_row = ggml_row_size((ggml_type) ti2->type, n_in);
            const uint8_t* src = m.data(sh, *ti2);
            for (int64_t r = 0; r < n_out; ++r) to_float(ti2->type, src + (size_t) r * in_row, f.data() + r * n_in, n_in);
            float* d = dalloc<float>(n_in * n_out, err);
            if (d == nullptr || !put(d, f.data(), f.size() * 4, err)) return false;
            w.f32 = d;
        }
        return true;
    }

    // the opt-in FP16 copies of a prompt's dense products, as many as the GPU's free memory takes past kF16Spare: they
    // only make a prompt faster (proj's int8 products otherwise), so the weights, the cache and the buffers come first.
    // Their free-memory-sized set can change prompt numerics; the default path keeps every verify cap identical.
    // The recurrent layers' q, k and v first, as one [q; k; v] matrix a layer
    static constexpr size_t kF16Spare = (size_t) 1536 << 20;
    struct F16Want { TensorModel m; std::string name; Mat* w; };
    std::vector<F16Want> f16_want;
    bool fp16_copies(std::string& err) {
        size_t free_b = 0, copied = 0, left = 0;
        if (f16_want.empty()) return true;
        if (!gpu::mem_info(&free_b, nullptr)) {
            std::fprintf(stderr, "nemochonk: GPU %d: free memory unknown, no FP16 copies (%s)\n", dev, gpu::last_error());
            return true;
        }
        size_t room = free_b > kF16Spare ? free_b - kF16Spare : 0;
        TensorModel keep = m;
        const auto want_of = [&](const Mat* w) {
            return std::find_if(f16_want.begin(), f16_want.end(), [w](const F16Want& x) { return x.w == w; });
        };
        const auto size_of = [](const Mat& w) { return (size_t) (w.n_in * w.n_out) * 2; };
        bool ok = true;
        for (Layer& b : layers) {
            if (!b.rec || want_of(&b.q) == f16_want.end() || want_of(&b.k) == f16_want.end() ||
                want_of(&b.v) == f16_want.end())
                continue;
            const size_t n = (size_t) (C * N) * 2;
            if (n > room) continue;
            auto* f = dalloc<uint16_t>(C * N, err);
            if (f == nullptr) return false;
            int64_t at = 0;
            for (Mat* w : {&b.q, &b.k, &b.v}) {
                const auto it = want_of(w);
                m = it->m;
                ok = ok && f16_rows(it->name, N, w->n_out, f + at * N, err);
                w->f16 = f + at * N;
                at += w->n_out;
            }
            m = keep;
            if (!ok) return false;
            b.qkv16 = f;
            room -= n;
            copied += n;
        }
        for (const F16Want& x : f16_want) {
            if (x.w->f16 != nullptr) continue;
            const size_t n = size_of(*x.w);
            if (n > room) { left += n; continue; }
            auto* f = dalloc<uint16_t>(x.w->n_in * x.w->n_out, err);
            if (f == nullptr) return false;
            m = x.m;
            ok = f16_rows(x.name, x.w->n_in, x.w->n_out, f, err);
            m = keep;
            if (!ok) return false;
            x.w->f16 = f;
            room -= n;
            copied += n;
        }
        std::fprintf(stderr, "nemochonk: GPU %d: FP16 copies for prompts %.2f GiB, %.2f GiB left out (%.2f GiB were free)\n",
                     dev, copied / 1073741824.0, left / 1073741824.0, free_b / 1073741824.0);
        f16_want.clear();
        return true;
    }

    // a tensor's rows as FP16 at d on the device
    bool f16_rows(const std::string& name, int64_t cols, int64_t nrows, uint16_t* d, std::string& err) {
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return false; }
        const uint8_t* src = m.data(sh, *t);
        const size_t in_row = ggml_row_size((ggml_type) t->type, cols), out_row = (size_t) cols * 2;
        const int nth = (int) std::clamp<unsigned>(std::thread::hardware_concurrency(), 1, 16);
        const int64_t batch = std::max<int64_t>(1, (int64_t) (kStaging / out_row));
        std::vector<uint16_t> hb((size_t) (std::min(batch, nrows) * cols));
        for (int64_t r0 = 0; r0 < nrows; r0 += batch) {
            const int64_t n = std::min(batch, nrows - r0);
            std::vector<std::thread> th;
            for (int i = 0; i < nth; ++i)
                th.emplace_back([&, i] {
                    std::vector<float> f((size_t) cols);
                    for (int64_t r = i; r < n; r += nth) {
                        to_float(t->type, src + (size_t) (r0 + r) * in_row, f.data(), cols);
                        ggml_fp32_to_fp16_row(f.data(), reinterpret_cast<ggml_fp16_t*>(hb.data() + (size_t) (r * cols)), cols);
                    }
                });
            for (auto& x : th) x.join();
            if (!put(d + r0 * cols, hb.data(), (size_t) n * out_row, err)) return false;
        }
        return true;
    }

    // a tensor's rows (any type ggml dequantizes: the MTP head's BF16 and MXFP4) as Q8_0 on the device or in host USM
    void* q8_rows(const std::string& name, int64_t cols, int64_t nrows, std::string& err, bool host = false) {
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return nullptr; }
        if ((int64_t) t->shape[0] != cols || (int64_t) t->elements() != cols * nrows || cols % 32 != 0) {
            err = "nemochonk: " + name + " is not " + std::to_string(nrows) + " rows of " + std::to_string(cols);
            return nullptr;
        }
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t->type);
        if (t->type != GGML_TYPE_F32 && (tr == nullptr || tr->to_float == nullptr)) {
            err = "nemochonk: no dequantizer for " + name + "'s type " + t->type_name();
            return nullptr;
        }
        const uint8_t* src = m.data(sh, *t);
        const size_t in_row = ggml_row_size((ggml_type) t->type, cols), out_row = ggml_row_size(GGML_TYPE_Q8_0, cols);
        auto* d = host ? walloc<uint8_t>(nrows * (int64_t) out_row, err, true)
                       : dalloc<uint8_t>(nrows * (int64_t) out_row, err);
        if (d == nullptr) return nullptr;
        if (t->type == GGML_TYPE_Q8_0) {
            return put(d, src, (size_t) nrows * out_row, err) ? d : nullptr;
        }
        const int nth = (int) std::clamp<unsigned>(std::thread::hardware_concurrency(), 1, 16);
        const int64_t batch = std::max<int64_t>(1, (int64_t) (kStaging / out_row));
        std::vector<uint8_t> qb((size_t) std::min(batch, nrows) * out_row);
        for (int64_t r0 = 0; r0 < nrows; r0 += batch) {
            const int64_t n = std::min(batch, nrows - r0);
            std::vector<std::thread> th;
            for (int i = 0; i < nth; ++i)
                th.emplace_back([&, i] {
                    std::vector<float> f((size_t) cols);
                    for (int64_t r = i; r < n; r += nth) {
                        to_float(t->type, src + (size_t) (r0 + r) * in_row, f.data(), cols);
                        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), qb.data() + (size_t) r * out_row, 0, 1, cols, nullptr);
                    }
                });
            for (auto& x : th) x.join();
            if (!put(d + (size_t) r0 * out_row, qb.data(), (size_t) n * out_row, err)) return nullptr;
        }
        return d;
    }
    bool mat_q8(const std::string& name, int64_t n_in, int64_t n_out, Mat& w, std::string& err) {
        w.data = q8_rows(name, n_in, n_out, err);
        w.type = GGML_TYPE_Q8_0;
        w.n_in = n_in;
        w.n_out = n_out;
        return w.data != nullptr && prompt_copies(name, n_in, n_out, w, err) && q8_to_rows(w, err);
    }

    // AutoRound W4A16 group-64 pre-rotated dense linears (native type AutoRoundG64Rot128).  The packed weights go
    // to the GPU unchanged (native_mmvq / iq_mmq read the int4 G64 blocks directly) and the activation is rotated
    // by the normalized block-Hadamard H128 in proj() / gdp().  A narrow alpha/beta matrix also gets its F32 prompt
    // copy (the 96 rows of the 32 GDP layers: a few MiB, dequantized once at load in the same rotated space W' = W R
    // as w.data, so both proj() and gdp()'s fused ar_pre path multiply rotated activations x R by W').
    bool mat_autoround_g64(const std::string& name, int64_t n_in, int64_t n_out, Mat& w, std::string& err) {
        if (n_in <= 0 || n_in % k::autoround_g64::kHadamardBlock != 0 || n_out <= 0) {
            err = "nemochonk: " + name + " AutoRoundG64Rot128 needs n_in % 128 == 0 and n_out > 0";
            return false;
        }
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return false; }
        const size_t in_row = k::autoround_g64::row_bytes(n_in);
        if (in_row == 0 || (size_t) t->elements() != (size_t) n_in * (size_t) n_out) {
            err = "nemochonk: " + name + " is not a " + std::to_string(n_in) + " x " + std::to_string(n_out) +
                  " AutoRoundG64Rot128 matrix";
            return false;
        }
        w.type = k::autoround_g64::kType;
        w.n_in = n_in;
        w.n_out = n_out;
        w.ar64_rot = true;
        w.data = raw(name, t, err);
        if (w.data == nullptr) return false;
        if (n_out % 16 != 0 && n_out <= 256) {
            const uint8_t* src = m.data(sh, *t);
            std::vector<float> host((size_t) n_in * (size_t) n_out);
            for (int64_t r = 0; r < n_out; ++r) {
                const uint8_t* srow = src + (size_t) r * in_row;
                float* row = host.data() + (size_t) r * (size_t) n_in;
                for (int64_t g = 0; g < n_in / 64; ++g) {
                    const uint8_t* blk = srow + (size_t) g * k::autoround_g64::kBlockBytes;
                    uint16_t shb = (uint16_t) (blk[32] | ((uint16_t) blk[33] << 8));
                    ggml_fp16_t hb;
                    std::memcpy(&hb, &shb, 2);
                    const float d = ggml_fp16_to_fp32(hb);
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t by = blk[j];
                        row[(size_t) g * 64 + (size_t) 2 * j] = ((float) (by & 0x0F) - 8.0f) * d;
                        row[(size_t) g * 64 + (size_t) 2 * j + 1] = ((float) (by >> 4) - 8.0f) * d;
                    }
                }
            }
            float* f = dalloc<float>(n_in * n_out, err);
            if (f == nullptr || !put(f, host.data(), host.size() * 4, err)) return false;
            w.f32 = f;
        }
        return true;
    }
    bool alloc_mqa_cache(std::vector<uint16_t*>& k16, std::vector<uint16_t*>& v16,
                         std::vector<int8_t*>& k8, std::vector<uint16_t*>& ks,
                         std::vector<int8_t*>& v8, std::vector<uint16_t*>& vs,
                         std::vector<uint16_t*>& ik16, std::string& err) {
        if (opt.kv_int8) {
            const int64_t ng = HD / k::kNcKvQ8Group;
            int8_t* kq = dalloc<int8_t>(opt.cells * HD, err);
            uint16_t* ksc = kq != nullptr ? dalloc<uint16_t>(opt.cells * ng, err) : nullptr;
            int8_t* vq = ksc != nullptr ? dalloc<int8_t>(opt.cells * HD, err) : nullptr;
            uint16_t* vsc = vq != nullptr ? dalloc<uint16_t>(opt.cells * ng, err) : nullptr;
            uint16_t* i_ = vsc != nullptr ? dalloc<uint16_t>(opt.cells * ID, err) : nullptr;
            if (kq == nullptr || ksc == nullptr || vq == nullptr || vsc == nullptr || i_ == nullptr) return false;
            k8.push_back(kq);
            ks.push_back(ksc);
            v8.push_back(vq);
            vs.push_back(vsc);
            ik16.push_back(i_);
        } else {
            uint16_t* k_ = dalloc<uint16_t>(opt.cells * HD, err);
            uint16_t* v_ = k_ != nullptr ? dalloc<uint16_t>(opt.cells * HD, err) : nullptr;
            uint16_t* i_ = v_ != nullptr ? dalloc<uint16_t>(opt.cells * ID, err) : nullptr;
            if (k_ == nullptr || v_ == nullptr || i_ == nullptr) return false;
            k16.push_back(k_);
            v16.push_back(v_);
            ik16.push_back(i_);
        }
        return true;
    }
    bool kv_cells(Layer& b, std::string& err) {
        b.idx = (int) ikc.size();
        return alloc_mqa_cache(kc, vc, kc_q8, ks_q8, vc_q8, vs_q8, ikc, err);
    }

    // the MTP head (llama.cpp's build_mtp): one MQA layer and one latent-MoE layer after [enorm(e) | hnorm(h)]
    // Split into dense+KV (Phase 1) and routed experts (Phase 2) so partial NC_SPILL knows exact free VRAM first.
    bool load_mtp_dense(const TensorModel& mm, std::string& err) {
        TensorModel keep = m;
        m = mm;
        const bool ok = load_mtp_dense_tensors(err);
        m = keep;
        mtp = ok;
        return ok;
    }
    bool load_mtp_dense_tensors(std::string& err) {
        const std::string p = "blk." + std::to_string(n_layer) + ".";
        Layer& b = mL;
        b.rec = false;
        b.routes = b.ffn = true;
        size_t sh = 0;
        const TensorInfo* tsu = find(p + "ffn_up_shexp.weight", sh);
        const TensorInfo* teu = find(p + "ffn_up_exps.weight", sh);
        const TensorInfo* tdu = find(p + "ffn_down_exps.weight", sh);
        if (tsu == nullptr || teu == nullptr || tdu == nullptr || teu->shape.size() < 3 ||
            tdu->shape.size() < 3 || (int64_t) teu->shape[0] != L || (int64_t) teu->shape[2] != E ||
            (int64_t) tdu->shape[0] != (int64_t) teu->shape[1] || (int64_t) tdu->shape[2] != E || (int64_t) tsu->shape[0] != N) {
            err = "nemochonk: the MTP head (" + p + "*) is not this model's shape";
            return false;
        }
        b.F = (int64_t) tsu->shape[1];
        b.Fe = (int64_t) teu->shape[1];
        if ((int64_t) tdu->shape[1] != L || b.Fe % 128 != 0 || !k::nc_mmq_type_ok(GGML_TYPE_Q8_0)) {
            err = "nemochonk: the MTP head's experts' width";
            return false;
        }
        if (!(b.attn_norm = vec(p + "attn_norm.weight", N, err)) || !mat_q8(p + "attn_q.weight", N, NH * HD, b.q, err) ||
            !mat_q8(p + "attn_k.weight", N, HD, b.k, err) || !mat_q8(p + "attn_v.weight", N, HD, b.v, err) ||
            !mat_q8(p + "attn_output.weight", NH * HD, N, b.o, err) ||
            !mat_q8(p + "indexer.attn_q_b.weight", N, IH * ID, b.iqb, err) ||
            !mat_q8(p + "indexer.attn_k.weight", N, ID, b.ik, err) || !mat_q8(p + "indexer.proj.weight", N, IH, b.iproj, err) ||
            !(b.iqn_w = vec(p + "indexer.q_norm.weight", N, err)) || !(b.iqn_b = vec(p + "indexer.q_norm.bias", N, err)) ||
            !(b.ikn_w = vec(p + "indexer.k_norm.weight", ID, err)) || !(b.ikn_b = vec(p + "indexer.k_norm.bias", ID, err)) ||
            !(b.ffn_norm = vec(p + "ffn_norm.weight", N, err)) || !(b.pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight", N, err)) ||
            !(b.router = vec(p + "ffn_gate_inp.weight", N * E, err)) || !(b.bias = vec(p + "exp_probs_b.bias", E, err)) ||
            !(b.routed_norm = vec(p + "ffn_routed_norm.weight", L, err)) ||
            !mat_q8(p + "ffn_latent_down.weight", N, L, b.lat_down, err) || !mat_q8(p + "ffn_latent_up.weight", L, N, b.lat_up, err) ||
            !mat_q8(p + "ffn_up_shexp.weight", N, b.F, b.up, err) || !mat_q8(p + "ffn_down_shexp.weight", b.F, N, b.down, err) ||
            !mat_q8(p + "nextn.eh_proj.weight", 2 * N, N, ehp, err) || !(enorm = vec(p + "nextn.enorm.weight", N, err)) ||
            !(hnorm = vec(p + "nextn.hnorm.weight", N, err)) || !(shn = vec(p + "nextn.shared_head_norm.weight", N, err)))
            return false;
        if (!kv_cells(b, err) || !(pend = dalloc<float>(N, err)) || !(mg = dalloc<float>((opt.chunk + 1) * N, err)) ||
            !(mout = dalloc<float>(opt.chunk * N, err)))
            return false;
        Fmax = std::max({Fmax, b.F, b.Fe});
        FeMax = std::max(FeMax, b.Fe);
        return true;
    }
    void estimate_mtp_experts(const TensorModel& mm, size_t& steady, size_t& peak) {
        TensorModel keep = m;
        m = mm;
        const std::string p = "blk." + std::to_string(n_layer) + ".";
        size_t sh = 0;
        const TensorInfo* teu = find(p + "ffn_up_exps.weight", sh);
        const TensorInfo* tdu = find(p + "ffn_down_exps.weight", sh);
        static const bool mx4 = [] { const char* v = std::getenv("NC_MTP_MXFP4"); return v == nullptr || v[0] != '0'; }();
        static const bool off = [] { const char* v = std::getenv("NC_NATIVE_EXPERTS"); return v != nullptr && v[0] == '0'; }();
        static const bool mtp_off = [] { const char* v = std::getenv("NC_NATIVE_MTP"); return v != nullptr && v[0] == '0'; }();
        steady = peak = 0;
        if (teu != nullptr && tdu != nullptr) {
            if (mx4 && teu->type == GGML_TYPE_MXFP4) {
                const size_t ub = k::nc_mmq_row_bytes(k::kNativeMxfp4, L) * (size_t) mL.Fe;
                const size_t db = k::nc_mmq_row_bytes(k::kNativeMxfp4, mL.Fe) * (size_t) L;
                steady = peak = (size_t) E * (ub + db);
            } else if (teu->type == tdu->type && teu->type != GGML_TYPE_MXFP4 && k::nc_mmq_type_ok((int) teu->type)) {
                const size_t ub = k::nc_mmq_row_bytes((int) teu->type, L) * (size_t) mL.Fe;
                const size_t db = k::nc_mmq_row_bytes((int) tdu->type, mL.Fe) * (size_t) L;
                steady = (size_t) E * (ub + db);
                const bool will_native = !off && !mtp_off &&
                                         k::native_expert_supported((int) teu->type, (int) tdu->type, L, mL.Fe);
                peak = will_native ? steady * 2 : steady;
            } else {
                const size_t ub = k::nc_mmq_row_bytes(GGML_TYPE_Q8_0, L) * (size_t) mL.Fe;
                const size_t db = k::nc_mmq_row_bytes(GGML_TYPE_Q8_0, mL.Fe) * (size_t) L;
                steady = (size_t) E * (ub + db);
                const bool will_native = !off && !mtp_off &&
                                         k::native_expert_supported(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, L, mL.Fe);
                peak = will_native ? steady * 2 : steady;
            }
        }
        m = keep;
    }
    bool load_mtp_experts(const TensorModel& mm, bool to_host, std::string& err) {
        TensorModel keep = m;
        m = mm;
        const std::string p = "blk." + std::to_string(n_layer) + ".";
        Layer& b = mL;
        size_t sh = 0;
        const TensorInfo* teu = find(p + "ffn_up_exps.weight", sh);
        const TensorInfo* tdu = find(p + "ffn_down_exps.weight", sh);
        static const bool mx4 = [] { const char* v = std::getenv("NC_MTP_MXFP4"); return v == nullptr || v[0] != '0'; }();
        bool ok = true;
        if (mx4 && teu->type == GGML_TYPE_MXFP4) {   // as the file has them (NC_MTP_MXFP4=0: to Q8_0, twice the bytes)
            ok = mx4_experts(b, p + "ffn_up_exps.weight", p + "ffn_down_exps.weight", err, to_host);
        } else if (teu->type == tdu->type && teu->type != GGML_TYPE_MXFP4 &&
                   k::nc_mmq_type_ok((int) teu->type)) {
            // A native pack's own expert format (AutoRound4/3/2, Q8_0, ...): keep the bytes as stored, as load_layer
            // does for the trunk, instead of converting the MTP head's experts to Q8_0.
            if (!(b.up_exps = raw(p + "ffn_up_exps.weight", teu, err, to_host)) ||
                !(b.dn_exps = raw(p + "ffn_down_exps.weight", tdu, err, to_host)))
                ok = false;
            else {
                b.up_type = (int) teu->type;
                b.dn_type = (int) tdu->type;
                b.up_bytes = k::nc_mmq_row_bytes(b.up_type, L) * (size_t) b.Fe;
                b.dn_bytes = k::nc_mmq_row_bytes(b.dn_type, b.Fe) * (size_t) L;
                ok = to_native(b, err, to_host);
            }
        } else {
            std::fprintf(stderr, "nemochonk: the MTP head's experts to Q8_0 on GPU %d ...\n", dev);
            if (!(b.up_exps = q8_rows(p + "ffn_up_exps.weight", L, b.Fe * E, err, to_host)) ||
                !(b.dn_exps = q8_rows(p + "ffn_down_exps.weight", b.Fe, L * E, err, to_host)))
                ok = false;
            else {
                b.up_type = b.dn_type = GGML_TYPE_Q8_0;
                b.up_bytes = k::nc_mmq_row_bytes(GGML_TYPE_Q8_0, L) * (size_t) b.Fe;
                b.dn_bytes = k::nc_mmq_row_bytes(GGML_TYPE_Q8_0, b.Fe) * (size_t) L;
                ok = to_native(b, err, to_host);
            }
        }
        m = keep;
        return ok;
    }

    bool load_layer(int64_t l, Layer& b, std::string& err) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.rec = s.recurrent[(size_t) l];
        b.routes = s.layer_routes(l);
        b.moe = s.moe_index(l);
        b.ffn = has(p + "ffn_norm.weight");
        if (!(b.attn_norm = vec(p + "attn_norm.weight", N, err)) || !(b.a_read = vec(p + "hc_attn_read.weight", 3, err)) ||
            !(b.a_mix = vec(p + "hc_attn_mix.weight", 9, err)) || !(b.a_write = vec(p + "hc_attn_write.weight", 3, err)))
            return false;
        if (b.rec) {
            if (!mat(p + "attn_q.weight", N, QW, b.q, err) || !mat(p + "attn_k.weight", N, KW, b.k, err) ||
                !mat(p + "attn_v.weight", N, VW, b.v, err) || !mat(p + "attn_output.weight", H * V, N, b.o, err) ||
                !mat(p + "attn_gate.weight", N, H * V, b.gate, err) || !mat(p + "ssm_alpha.weight", N, H, b.alpha, err) ||
                !mat(p + "ssm_beta.weight", N, H * R, b.beta, err) ||
                !(b.conv = vec(p + "ssm_conv1d.weight", KC * C, err)) || !(b.dt = vec(p + "ssm_dt.bias", H, err)) ||
                !(b.a = vec(p + "ssm_a.weight", H, err)) || !(b.ssm_norm = vec(p + "ssm_norm.weight", H * V, err)))
                return false;
            if (b.q.type == k::kNativeQ8Rows && b.k.type == k::kNativeQ8Rows && b.v.type == k::kNativeQ8Rows) {
                // the layout keeps each row's bytes together (its int8 values, then its scales): rows concatenate
                const size_t row = k::native_mmvq_weight_bytes(GGML_TYPE_Q8_0, (int) N, 1);
                auto* f = dalloc<uint8_t>((int64_t) (row * (size_t) C), err);
                if (f == nullptr) return false;
                size_t at = 0;
                for (Mat* w : {&b.q, &b.k, &b.v}) {
                    const size_t n = row * (size_t) w->n_out;
                    if (!gpu::copy_async(f + at, w->data, n, cs, "nemochonk qkv8")) {
                        err = std::string("nemochonk: qkv8: ") + gpu::last_error();
                        return false;
                    }
                    at += n;
                }
                if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: qkv8: ") + gpu::last_error(); return false; }
                at = 0;
                for (Mat* w : {&b.q, &b.k, &b.v}) {
                    const size_t n = row * (size_t) w->n_out;
                    release(w->data, n);
                    w->data = f + at;
                    at += n;
                }
                b.qkv8 = f;
            } else if (b.q.type == k::autoround_g64::kType && b.k.type == k::autoround_g64::kType &&
                       b.v.type == k::autoround_g64::kType && b.q.ar64_rot && b.k.ar64_rot && b.v.ar64_rot) {
                // AutoRoundG64Rot128 rows are contiguous ([out, n_in/64, 34 B]): concatenate [q; k; v] into one matrix
                const size_t row = k::autoround_g64::row_bytes(N);
                auto* f = dalloc<uint8_t>((int64_t) (row * (size_t) C), err);
                if (f == nullptr) return false;
                size_t at = 0;
                for (Mat* w : {&b.q, &b.k, &b.v}) {
                    const size_t n = row * (size_t) w->n_out;
                    if (!gpu::copy_async(f + at, w->data, n, cs, "nemochonk qkv_ar")) {
                        err = std::string("nemochonk: qkv_ar: ") + gpu::last_error();
                        return false;
                    }
                    at += n;
                }
                if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: qkv_ar: ") + gpu::last_error(); return false; }
                at = 0;
                for (Mat* w : {&b.q, &b.k, &b.v}) {
                    const size_t n = row * (size_t) w->n_out;
                    release(w->data, n);
                    w->data = f + at;
                    at += n;
                }
                b.qkv_ar = f;
            }
            b.idx = (int) gdp_state.size();
            float* stt = dalloc<float>(H * V * D, err);
            float* hist = dalloc<float>((KC - 1) * C, err);
            if (stt == nullptr || hist == nullptr) return false;
            gdp_state.push_back(stt);
            gdp_hist.push_back(hist);
            if (opt.max_t > 1) {
                float* s1 = dalloc<float>(opt.max_t * H * V * D, err);
                float* s2 = dalloc<float>(opt.max_t * (KC - 1) * C, err);
                if (s1 == nullptr || s2 == nullptr) return false;
                gdp_snap.push_back(s1);
                hist_snap.push_back(s2);
            }
        } else {
            if (!mat(p + "attn_q.weight", N, NH * HD, b.q, err) || !mat(p + "attn_k.weight", N, HD, b.k, err) ||
                !mat(p + "attn_v.weight", N, HD, b.v, err) || !mat(p + "attn_output.weight", NH * HD, N, b.o, err) ||
                !mat(p + "indexer.attn_q_b.weight", N, IH * ID, b.iqb, err) ||
                !mat(p + "indexer.attn_k.weight", N, ID, b.ik, err) || !mat(p + "indexer.proj.weight", N, IH, b.iproj, err) ||
                !(b.iqn_w = vec(p + "indexer.q_norm.weight", N, err)) || !(b.iqn_b = vec(p + "indexer.q_norm.bias", N, err)) ||
                !(b.ikn_w = vec(p + "indexer.k_norm.weight", ID, err)) || !(b.ikn_b = vec(p + "indexer.k_norm.bias", ID, err)))
                return false;
            if (!kv_cells(b, err)) return false;
        }
        if (b.ffn) {
            if (!(b.f_read = vec(p + "hc_ffn_read.weight", 3, err)) || !(b.f_mix = vec(p + "hc_ffn_mix.weight", 9, err)) ||
                !(b.f_write = vec(p + "hc_ffn_write.weight", 3, err)) || !(b.ffn_norm = vec(p + "ffn_norm.weight", N, err)))
                return false;
            if (b.routes) {
                b.Fe = s.ff_exp[(size_t) l];
                b.F = b.Fe;
                const TensorInfo *tu = nullptr, *td = nullptr;
                if (!(b.router = vec(p + "ffn_gate_inp.weight", N * E, err)) || !(b.bias = vec(p + "exp_probs_b.bias", E, err)) ||
                    !(b.m_read = vec(p + "hc_moe_read.weight", 3, err)) ||
                    !(b.pre_exp_norm = vec(p + "ffn_pre_exp_norm.weight", N, err)) ||
                    !(b.routed_norm = vec(p + "ffn_routed_norm.weight", L, err)) ||
                    !mat(p + "ffn_latent_down.weight", N, L, b.lat_down, err) ||
                    !mat(p + "ffn_latent_up.weight", L, N, b.lat_up, err) ||
                    !mat(p + "ffn_up_shexp.weight", N, b.F, b.up, err) || !mat(p + "ffn_down_shexp.weight", b.F, N, b.down, err))
                    return false;
                size_t sx = 0;
                tu = find(p + "ffn_up_exps.weight", sx);
                td = find(p + "ffn_down_exps.weight", sx);
                if (tu == nullptr) { err = "nemochonk: no tensor " + p + "ffn_up_exps.weight"; return false; }
                if (td == nullptr) { err = "nemochonk: no tensor " + p + "ffn_down_exps.weight"; return false; }
                // Record expert tensor types now so Phase 1 scratch sizing (e.g. has_q2k) sees them; the expert
                // blobs themselves are allocated in Phase 2 once all dense/KV/scratch buffers are placed.
                b.up_type = (int) tu->type;
                b.dn_type = (int) td->type;
            } else {
                b.F = s.ff_dense[(size_t) l];
                if (!mat(p + "ffn_up.weight", N, b.F, b.up, err) || !mat(p + "ffn_down.weight", b.F, N, b.down, err))
                    return false;
            }
        }
        return true;
    }

    void estimate_layer_experts(int64_t l, const Layer& b, size_t& steady, size_t& peak) const {
        const std::string p = "blk." + std::to_string(l) + ".";
        size_t sx = 0;
        const TensorInfo* tu = find(p + "ffn_up_exps.weight", sx);
        const TensorInfo* td = find(p + "ffn_down_exps.weight", sx);
        steady = peak = 0;
        if (tu == nullptr || td == nullptr) return;
        if (tu->type == GGML_TYPE_MXFP4 && td->type == GGML_TYPE_MXFP4) {
            const size_t ub = k::nc_mmq_row_bytes(k::kNativeMxfp4, L) * (size_t) b.Fe;
            const size_t db = k::nc_mmq_row_bytes(k::kNativeMxfp4, b.Fe) * (size_t) L;
            steady = peak = (size_t) E * (ub + db);
            return;
        }
        const int up_ty = tu->type == GGML_TYPE_MXFP4 ? k::kNativeMxfp4 : (int) tu->type;
        const int dn_ty = td->type == GGML_TYPE_MXFP4 ? k::kNativeMxfp4 : (int) td->type;
        const size_t up_tot = tu->type == GGML_TYPE_MXFP4
                                  ? (size_t) E * k::nc_mmq_row_bytes(k::kNativeMxfp4, L) * (size_t) b.Fe
                                  : (size_t) tensor_payload_bytes(*tu);
        const size_t dn_tot = td->type == GGML_TYPE_MXFP4
                                  ? (size_t) E * k::nc_mmq_row_bytes(k::kNativeMxfp4, b.Fe) * (size_t) L
                                  : (size_t) tensor_payload_bytes(*td);
        steady = up_tot + dn_tot;
        static const bool off = [] { const char* v = std::getenv("NC_NATIVE_EXPERTS"); return v != nullptr && v[0] == '0'; }();
        const bool will_native = !off && k::native_expert_supported(up_ty, dn_ty, L, b.Fe);
        peak = will_native ? steady * 2 : steady;
    }

    bool load_layer_experts(int64_t l, Layer& b, bool to_host, std::string& err) {
        const std::string p = "blk." + std::to_string(l) + ".";
        size_t sx = 0;
        const TensorInfo* tu = find(p + "ffn_up_exps.weight", sx);
        const TensorInfo* td = find(p + "ffn_down_exps.weight", sx);
        if (tu != nullptr && td != nullptr && tu->type == GGML_TYPE_MXFP4 && td->type == GGML_TYPE_MXFP4) {
            return mx4_experts(b, p + "ffn_up_exps.weight", p + "ffn_down_exps.weight", err, to_host);
        }
        if (tu != nullptr && tu->type == GGML_TYPE_MXFP4) {
            if (!mx4_one(p + "ffn_up_exps.weight", L, b.Fe, b.up_exps, b.up_type, b.up_bytes, err, to_host)) return false;
        } else {
            if (!(b.up_exps = raw(p + "ffn_up_exps.weight", tu, err, to_host))) return false;
            if (tu->shape.size() < 3 || (int64_t) tu->shape[0] != L || (int64_t) tu->shape[1] != b.Fe ||
                (int64_t) tu->shape[2] != E) {
                err = "nemochonk: block " + std::to_string(l) + "'s up experts have unexpected shapes";
                return false;
            }
            b.up_type = (int) tu->type;
            if (!k::nc_mmq_type_ok(b.up_type) || b.Fe % 128 != 0 || L % 128 != 0) {
                err = "nemochonk: block " + std::to_string(l) + "'s up experts (" + tu->type_name() +
                      ") are not a type or shape the grouped products take";
                return false;
            }
            b.up_bytes = k::nc_mmq_row_bytes(b.up_type, L) * (size_t) b.Fe;
        }
        if (td != nullptr && td->type == GGML_TYPE_MXFP4) {
            if (!mx4_one(p + "ffn_down_exps.weight", b.Fe, L, b.dn_exps, b.dn_type, b.dn_bytes, err, to_host))
                return false;
        } else {
            if (!(b.dn_exps = raw(p + "ffn_down_exps.weight", td, err, to_host))) return false;
            if (td->shape.size() < 3 || (int64_t) td->shape[0] != b.Fe || (int64_t) td->shape[1] != L ||
                (int64_t) td->shape[2] != E) {
                err = "nemochonk: block " + std::to_string(l) + "'s down experts have unexpected shapes";
                return false;
            }
            b.dn_type = (int) td->type;
            if (!k::nc_mmq_type_ok(b.dn_type) || b.Fe % 128 != 0 || L % 128 != 0) {
                err = "nemochonk: block " + std::to_string(l) + "'s down experts (" + td->type_name() +
                      ") are not a type or shape the grouped products take";
                return false;
            }
            b.dn_bytes = k::nc_mmq_row_bytes(b.dn_type, b.Fe) * (size_t) L;
        }
        return to_native(b, err, to_host);
    }

    bool load(const TensorModel& model, const ModelSpec& spec, const Options& o_, int64_t lb_, int64_t le_, int dev_,
              const TensorModel* mtp_model, std::string& err) {
        m = model;
        s = spec;
        opt = o_;
        spill_mode = SpillMode::None;
        if (const char* v = std::getenv("NC_SPILL"); v != nullptr && v[0] != '\0' && v[0] != '0') {
            if (std::strcmp(v, "all") == 0 || std::strcmp(v, "ALL") == 0 || std::strcmp(v, "2") == 0)
                spill_mode = SpillMode::All;
            else
                spill_mode = SpillMode::Auto;
        }
        decode_rows = std::max(kNativeRows, std::min(opt.max_t, (int64_t) k::kWindowMaxT));
        native_rows = decode_rows;
        lb = lb_;
        le = le_;
        dev = dev_;
        cow = std::getenv("NC_COW") != nullptr && std::getenv("NC_COW")[0] == '1';
        set_current_device(dev);
        n_layer = s.n_layer;
        N = s.n_embd;
        H = s.ssm_n_group; D = s.ssm_d_state; V = s.ssm_d_inner / H; R = s.ssm_householder; KC = s.ssm_d_conv;
        QW = H * D; KW = QW * R; VW = H * V * R; C = QW + KW + VW;
        NH = s.n_head; HD = s.key_length; IH = s.idx_n_head; ID = s.idx_key_length; top = s.idx_top_k;
        E = s.n_expert; K = s.n_expert_used; L = s.n_expert_latent;
        eps = (float) s.rms_eps; ln_eps = (float) s.norm_eps; clamp = (float) s.relu_clamp;
        for (int64_t l = lb; l < le; ++l) {
            Fmax = std::max({Fmax, s.ff_dense[(size_t) l], s.ff_exp[(size_t) l]});
            FeMax = std::max(FeMax, s.ff_exp[(size_t) l]);
        }
        if (opt.chunk <= 0 || opt.cells <= 0) { err = "nemochonk: chunk and cells must be positive"; return false; }
        if (opt.kv_int8 && (HD <= 0 || HD % k::kNcKvQ8Group != 0)) {
            err = "nemochonk: --kv int8 requires head width a multiple of 64";
            return false;
        }
        cs = gpu::stream_create();
        staging = static_cast<uint8_t*>(gpu::alloc_host(kStaging));
        if (cs == nullptr || staging == nullptr) { err = std::string("nemochonk: stream or staging: ") + gpu::last_error(); return false; }
        size_t sh = 0;
        const TensorInfo* te = find("token_embd.weight", sh);
        if (te == nullptr || (int64_t) te->shape[0] != N) { err = "nemochonk: no token_embd.weight of n_embd rows"; return false; }
        embd = m.data(sh, *te);
        embd_type = te->type;
        embd_row = ggml_row_size((ggml_type) te->type, N);
        n_vocab = (int64_t) te->shape[1];
        // the first stage's embedding rows on its GPU: the host's took 14 ms a 1024-token chunk with their copy
        // (and the last stage's with the MTP head, which embeds its own rows: mtp_rows)
        if ((lb == 0 || (le == s.n_layer && !opt.mtp.empty())) && embd_type == GGML_TYPE_Q8_0 && N % 32 == 0 &&
            std::getenv("NC_EMBED_HOST") == nullptr) {
            const TensorInfo* tq = nullptr;
            embd_dev = static_cast<const uint8_t*>(raw("token_embd.weight", tq, err));
            if (embd_dev == nullptr || !(d_tok = dalloc<int32_t>(opt.chunk, err))) return false;
        }
        // Phase 1: dense weights, output head, MTP dense weights, all slots' KV/recurrent caches, and chunk scratch
        // go on the GPU first so partial NC_SPILL knows the exact remaining free VRAM before placing routed experts.
        layers.resize((size_t) (le - lb));
        for (int64_t l = lb; l < le; ++l) {
            if (!load_layer(l, layers[(size_t) (l - lb)], err)) return false;
        }
        if (le == s.n_layer) {
            if (!(head_read = vec("hc_head_read.weight", 3, err)) || !(out_norm = vec("output_norm.weight", N, err)) ||
                !mat("output.weight", N, n_vocab, out, err))
                return false;
            if (mtp_model != nullptr && !load_mtp_dense(*mtp_model, err)) return false;
        }
        if (opt.max_t < 1 || opt.max_t > opt.chunk) { err = "nemochonk: max_t must be 1..chunk"; return false; }
        // a chunk's buffers
        const int64_t T = opt.chunk, maxin = std::max({2 * N, Fmax, NH * HD, H * V});
        if (!(x = dalloc<float>(T * N, err)) || !(ar_in = dalloc<float>(T * std::max(N, H * V), err)) ||
            !(st = dalloc<float>(T * N * 3, err)) || !(tmp = dalloc<float>(T * N, err)) ||
            !(cur = dalloc<float>(T * N, err)) || !(rt = dalloc<float>(T * N, err)) || !(upd = dalloc<float>(T * N, err)) ||
            !(aux = dalloc<float>(T * N, err)) || !(xq = dalloc<uint8_t>(T * maxin / 32 * 36, err)) ||
            !(gq = dalloc<float>(T * QW, err)) || !(gk = dalloc<float>(T * KW, err)) || !(gv = dalloc<float>(T * VW, err)) ||
            !(qkv = dalloc<float>(T * C, err)) || !(mixed = dalloc<float>(T * C, err)) || !(beta = dalloc<float>(T * H * R, err)) ||
            !(g = dalloc<float>(T * H, err)) || !(o = dalloc<float>(T * H * V, err)) || !(z = dalloc<float>(T * H * V, err)) ||
            !(y = dalloc<float>(T * H * V, err)) || !(q = dalloc<float>(T * NH * HD, err)) || !(kk = dalloc<float>(T * HD, err)) ||
            !(vv = dalloc<float>(T * HD, err)) || !(att = dalloc<float>(T * NH * HD, err)) || !(ik = dalloc<float>(T * ID, err)) ||
            !(xn = dalloc<float>(T * N, err)) || !(iq = dalloc<float>(T * IH * ID, err)) || !(iw = dalloc<float>(T * IH, err)) ||
            !(scores = dalloc<float>(std::min<int64_t>(T, kIdxRows) * opt.cells, err)) || !(sel = dalloc<int32_t>(T * top, err)) ||
            !(mpart = dalloc<float>((int64_t) std::max(k::nc_mqa_part_floats(T, (int) NH, (int) HD, std::min(opt.cells, top),
                                                                       decode_rows),
                                                       k::nc_mqa_part_floats(decode_rows, (int) NH, (int) HD,
                                                                       std::min(opt.cells, top), decode_rows)), err)) ||
            !(h = dalloc<float>(T * std::max<int64_t>(Fmax, 1), err)))
            return false;
        if (f16_dense && !(xh = dalloc<uint16_t>(T * maxin, err))) return false;
        if (FeMax > 0) {
            bool has_q2k = false;
            for (const Layer& bl : layers)
                if (bl.up_type == GGML_TYPE_Q2_K || bl.dn_type == GGML_TYPE_Q2_K ||
                    bl.q.type == GGML_TYPE_Q2_K || bl.k.type == GGML_TYPE_Q2_K || bl.v.type == GGML_TYPE_Q2_K ||
                    bl.o.type == GGML_TYPE_Q2_K || bl.up.type == GGML_TYPE_Q2_K || bl.down.type == GGML_TYPE_Q2_K)
                    has_q2k = true;
            const int64_t act_mul = has_q2k ? 2 : 1;
            const size_t act = std::max({k::nc_mmq_act_bytes(T * K, L * act_mul),
                                         k::nc_mmq_act_bytes(T * K, FeMax * act_mul),
                                         k::nc_mmq_act_bytes(T, maxin * act_mul)});
            if (!(logits = dalloc<float>(T * E, err)) || !(wt = dalloc<float>(T * K, err)) || !(wgrp = dalloc<float>(T * K, err)) ||
                !(lat = dalloc<float>(T * L, err)) || !(eh = dalloc<float>(T * K * FeMax, err)) ||
                !(ey = dalloc<float>(T * K * L, err)) || !(lsum = dalloc<float>(T * L, err)) ||
                !(idx = dalloc<int32_t>(T * K, err)) || !(bounds = dalloc<int32_t>(E + 1, err)) ||
                !(rows = dalloc<int32_t>(T * K, err)) || !(cursor = dalloc<int32_t>(E, err)) ||
                !(slot = dalloc<int32_t>(T * K, err)) || !(entry = dalloc<int32_t>(T * K, err)) ||
                !(iota = dalloc<int32_t>(T * K, err)) || !(xqm = dalloc<uint8_t>((int64_t) act, err)))
                return false;
            // Options::usage: the web console's heat, one row an expert count a routed trunk layer (moe() adds into
            // it on the device; the MTP layer keeps its row at zero)
            if (opt.usage && s.n_moe_layers() > 0) {
                if (!(usage_hist = dalloc<int32_t>(s.n_moe_layers() * E, err))) return false;
                if (!gpu::memset(usage_hist, 0, (size_t) (s.n_moe_layers() * E) * sizeof(int32_t))) {
                    err = std::string("nemochonk: the routing histogram: ") + gpu::last_error();
                    return false;
                }
            }
            k::nc_iota(iota, T * K, cs);
            std::vector<int32_t> pb((size_t) (2 * (T + 1)));
            for (int64_t r = 0; r <= T; ++r) {
                pb[(size_t) (2 * r)] = 0;
                pb[(size_t) (2 * r + 1)] = (int32_t) r;
            }
            if (!(pbounds = dalloc<int32_t>(2 * (T + 1), err)) || !put(pbounds, pb.data(), pb.size() * 4, err)) return false;
            if (spill_mode != SpillMode::All) {   // native expert scratch (~1.3 MiB) used by any VRAM-resident layer
                if (const char* v = std::getenv("NC_NATIVE_PROMPT"); v != nullptr && v[0] == '1') {
                    native_prompt = true;
                    native_rows = T;
                }
                const int64_t ne = native_rows * K;
                if (!(gptr = dalloc<unsigned long long>(ne, err)) || !(gstart = dalloc<int32_t>(ne + 1, err)) ||
                    !(ngrp = dalloc<int32_t>(1, err)) || !(xq81 = dalloc<uint8_t>(native_rows * L / 32 * 36, err)) ||
                    !(nscr = dalloc<uint8_t>((int64_t) k::native_expert_scratch_bytes(ne, FeMax), err)))
                    return false;
            }
        }
        if (le == s.n_layer) {
            if (!(head_logits = dalloc<float>(opt.max_t * n_vocab, err)) || !(hn = dalloc<float>(T * N, err)) ||
                !(d_pick = dalloc<int32_t>(opt.max_t, err)) || !(d_hist = dalloc<int32_t>(k::kPenaltyWindowCap, err)) ||
                !(d_nonfinite = dalloc<uint32_t>(1, err)))
                return false;
            h_nonfinite = static_cast<uint32_t*>(gpu::alloc_host(sizeof(uint32_t)));
            if (h_nonfinite == nullptr ||
                !gpu::memset_async(d_nonfinite, 0, sizeof(uint32_t), cs) || !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: non-finite logit guard: ") + gpu::last_error();
                return false;
            }
            *h_nonfinite = 0;
        }
        if (lb > 0 && (std::getenv("NC_AHEAD") == nullptr || std::getenv("NC_AHEAD")[0] != '0')) {
            ps = gpu::stream_create();
            if (ps == nullptr || !(st_ahead = dalloc<float>(T * N * 3, err))) return false;
        }
        if ((size_t) (T * N * 3) * 4 > kStaging) { err = "nemochonk: a chunk's streams outgrow the staging buffer"; return false; }
        if (opt.slots > 1) {
            n_slots = opt.slots;
            slot_save.resize((size_t) n_slots);
            for (int i = 1; i < n_slots; ++i)
                if (!alloc_slot_state(slot_save[(size_t) i], err)) return false;
            if (mtp && !(slot_save[0].pend_snap =
                             dalloc<float>(std::max<int64_t>(opt.max_t, decode_rows) * N, err)))
                return false;
        }
        // Phase 2: place routed experts in VRAM until headroom is reached, spilling only the overflow to host USM.
        // Prioritize MTP experts on the last stage (run multiple times per decode window), then trunk routed layers.
        bool warned_mem_info = false;
        int n_vram_routed = 0;
        if (mtp && mtp_model != nullptr) {
            size_t steady = 0, peak = 0;
            estimate_mtp_experts(*mtp_model, steady, peak);
            const bool mtp_spill = choose_layer_spill(steady, peak, warned_mem_info);
            if (!load_mtp_experts(*mtp_model, mtp_spill, err)) return false;
            if (mtp_spill) ++n_spilled;
            else ++n_vram_routed;
        }
        for (int64_t l = lb; l < le; ++l) {
            Layer& b = layers[(size_t) (l - lb)];
            bool lspill = false;
            if (b.routes) {
                size_t steady = 0, peak = 0;
                estimate_layer_experts(l, b, steady, peak);
                lspill = choose_layer_spill(steady, peak, warned_mem_info);
                if (!load_layer_experts(l, b, lspill, err)) return false;
                if (lspill) ++n_spilled;
                else ++n_vram_routed;
                // a routed layer names its experts and their row of the routing histogram: the web console reads these
                // lines to put each expert on the card that holds its layer (serve/console_view.py)
                std::fprintf(stderr, "nemochonk: layer %lld loaded on GPU %d (%.2f GiB there so far), %lld experts (moe %lld)%s\n",
                             (long long) l, dev, bytes / 1073741824.0, (long long) s.n_expert, (long long) s.moe_index(l),
                             lspill ? " [RAM]" : "");
            } else {
                std::fprintf(stderr, "nemochonk: layer %lld loaded on GPU %d (%.2f GiB there so far)\n", (long long) l, dev,
                             bytes / 1073741824.0);
            }
        }
        if (n_native > 0)
            std::fprintf(stderr, "nemochonk: GPU %d: %d routed layers' experts as native blobs (a window's experts "
                         "through native_expert_grouped)\n", dev, n_native);
        if (n_spilled > 0)
            std::fprintf(stderr, "nemochonk: GPU %d: %d routed layer(s) in VRAM, %d routed layer(s) in host RAM "
                         "(%.2f GiB VRAM, %.2f GiB RAM)\n",
                         dev, n_vram_routed, n_spilled, bytes / 1073741824.0, host_weight_bytes / 1073741824.0);
        if (!reset(err) || !fp16_copies(err)) return false;
        // Warm and cache iq_mmq's Xe2 sub-group vs work-group form choice once per unique prompt shape (cached on disk
        // after the first start; NC_MMQ_TUNE=0 disables, =2 tunes MoE experts only).  MoE times with n=16 (~27 MB).
        static const int mmq_tune = [] {
            const char* v = std::getenv("NC_MMQ_TUNE");
            if (v == nullptr || v[0] == '\0') return 1;
            if (v[0] == '0') return 0;
            return v[0] == '2' ? 2 : 1;
        }();
        if (mmq_tune != 0 && std::getenv("NC_PROMPT_MMVQ") == nullptr) {
            std::set<std::tuple<int, int64_t, int64_t, int>> seen;
            auto tune = [&](int ty, int64_t r, int64_t c, int n) {
                if (r > 0 && c > 0 && r % 128 == 0 && c % 32 == 0 && k::nc_mmq_type_ok(ty) &&
                    seen.emplace(ty, r, c, n).second)
                    k::nc_mmq_choose_forms(ty, r, c, n, cs);
            };
            auto tune_mat = [&](const Mat& mat) {
                if (mmq_tune == 1 && mat.data != nullptr && mat.f32 == nullptr && (mat.f16 == nullptr || xh == nullptr))
                    tune(mat.type, mat.n_out, mat.n_in, 1);
            };
            for (const Layer& b : layers) {
                tune_mat(b.q);
                tune_mat(b.k);
                tune_mat(b.v);
                tune_mat(b.o);
                if (b.rec) {
                    if (b.qkv_ar != nullptr && mmq_tune == 1) tune(k::autoround_g64::kType, C, N, 1);
                    tune_mat(b.gate);
                } else {
                    tune_mat(b.iqb);
                }
                if (b.ffn) {
                    tune_mat(b.up);
                    tune_mat(b.down);
                    if (b.routes) {
                        tune_mat(b.lat_down);
                        tune_mat(b.lat_up);
                        tune(b.up_type, b.Fe, L, 16);
                        tune(b.dn_type, L, b.Fe, 16);
                    }
                }
            }
            if (le == s.n_layer) tune_mat(out);
        }
        return adopt_cow_slots(err);
    }

    bool reset(std::string& err) {
        set_current_device(dev);
        for (float* p : gdp_state) gpu::memset_async(p, 0, (size_t) (H * V * D) * 4, cs);
        for (float* p : gdp_hist) gpu::memset_async(p, 0, (size_t) ((KC - 1) * C) * 4, cs);
        pos = 0;
        snapping = false;
        snap_valid = false;
        pend_ok = false;
        mtp_done = 0;
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: reset: ") + gpu::last_error(); return false; }
        return true;
    }

    // an additional slot's independent sequence state: recurrent state/history zeroed, pos=0; the K/V/indexer
    // caches' contents before pos need not be zeroed.  All through dalloc, so owned/bytes stay correct.
    bool alloc_slot_state(SlotSave& ss, std::string& err) {
        set_current_device(dev);
        for (const Layer& b : layers) {
            if (b.rec) {
                float* stt = dalloc<float>(H * V * D, err);
                float* hist = dalloc<float>((KC - 1) * C, err);
                if (stt == nullptr || hist == nullptr) return false;
                ss.gdp_state.push_back(stt);
                ss.gdp_hist.push_back(hist);
                if (opt.max_t > 1) {
                    float* s1 = dalloc<float>(opt.max_t * H * V * D, err);
                    float* s2 = dalloc<float>(opt.max_t * (KC - 1) * C, err);
                    if (s1 == nullptr || s2 == nullptr) return false;
                    ss.gdp_snap.push_back(s1);
                    ss.hist_snap.push_back(s2);
                }
            } else {
                if (!alloc_mqa_cache(ss.kc, ss.vc, ss.kc_q8, ss.ks_q8, ss.vc_q8, ss.vs_q8, ss.ikc, err))
                    return false;
            }
        }
        if (mtp) {
            // load_mtp_tensors appended the head's cells after the trunk's; mirror that exact layout for this slot.
            if (mL.idx != (int) ss.ikc.size()) {
                err = "nemochonk: the MTP head's slot cache layout does not match the trunk";
                return false;
            }
            if (!alloc_mqa_cache(ss.kc, ss.vc, ss.kc_q8, ss.ks_q8, ss.vc_q8, ss.vs_q8, ss.ikc, err))
                return false;
            if (!(ss.pend = dalloc<float>(N, err)) ||
                !(ss.pend_snap = dalloc<float>(std::max<int64_t>(opt.max_t, decode_rows) * N, err)))
                return false;
        }
        for (float* p : ss.gdp_state) gpu::memset_async(p, 0, (size_t) (H * V * D) * 4, cs);
        for (float* p : ss.gdp_hist) gpu::memset_async(p, 0, (size_t) ((KC - 1) * C) * 4, cs);
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: slot init: ") + gpu::last_error(); return false; }
        ss.pos = 0;
        ss.pend_ok = false;
        ss.mtp_done = 0;
        ss.snapping = false;
        ss.snap_valid = false;
        return true;
    }

    // switch the active sequence state to slot n: save the current members into slot_save[cur_slot], load
    // slot_save[n] into them.  Between whole forwards only; the stream sync makes the switch safe.
    bool select_slot(int n, std::string& err) {
        if (n < 0 || n >= n_slots) {
            err = "nemochonk: slot " + std::to_string(n) + " out of range (0.." + std::to_string(n_slots - 1) + ")";
            return false;
        }
        if (n == cur_slot) return true;
        set_current_device(dev);
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: select_slot: ") + gpu::last_error(); return false; }
        if (ps != nullptr && !gpu::stream_sync(ps)) {
            err = std::string("nemochonk: select_slot: ") + gpu::last_error();
            return false;
        }
        SlotSave& cur = slot_save[(size_t) cur_slot];
        cur.gdp_state = gdp_state;
        cur.gdp_hist = gdp_hist;
        cur.gdp_snap = gdp_snap;
        cur.hist_snap = hist_snap;
        cur.kc = kc;
        cur.vc = vc;
        cur.kc_q8 = kc_q8;
        cur.vc_q8 = vc_q8;
        cur.ks_q8 = ks_q8;
        cur.vs_q8 = vs_q8;
        cur.ikc = ikc;
        cur.d_bias = d_bias;
        cur.d_allowed = d_allowed;
        cur.allowed_rows = allowed_rows;
        cur.pos = pos;
        cur.history = history;
        cur.sampler = sampler;
        cur.pend = pend;
        cur.pend_ok = pend_ok;
        cur.mtp_done = mtp_done;
        cur.snapping = snapping;
        cur.snap_valid = snap_valid;
        const SlotSave& tgt = slot_save[(size_t) n];
        gdp_state = tgt.gdp_state;
        gdp_hist = tgt.gdp_hist;
        gdp_snap = tgt.gdp_snap;
        hist_snap = tgt.hist_snap;
        kc = tgt.kc;
        vc = tgt.vc;
        kc_q8 = tgt.kc_q8;
        vc_q8 = tgt.vc_q8;
        ks_q8 = tgt.ks_q8;
        vs_q8 = tgt.vs_q8;
        ikc = tgt.ikc;
        d_bias = tgt.d_bias;
        d_allowed = tgt.d_allowed;
        allowed_rows = tgt.allowed_rows;
        pos = tgt.pos;
        history = tgt.history;
        sampler = tgt.sampler;
        pend = tgt.pend;
        pend_ok = tgt.pend_ok;
        mtp_done = tgt.mtp_done;
        snapping = tgt.snapping;
        snap_valid = tgt.snap_valid;
        cur_slot = n;
        return true;
    }

    void out_dump(const char* name, int64_t l, const float* d, int64_t width, int64_t nrows) {
        if (dump) {
            gpu::stream_sync(cs);
            dump(name, l, d, width, nrows);
        }
    }

    void proj(const Mat& w, const float* in, float* out_, int64_t T) {
        // AutoRoundG64Rot128 weights are stored pre-rotated (W' = W R); rotate the activation by R = H128 first,
        // then the direct int4 G64 MMVQ/MMQ/F32 products below compute W x.
        const float* xin = in;
        if (w.ar64_rot) {
            k::hadamard_rows(in, ar_in, T, w.n_in, k::autoround_g64::kHadamardBlock, nullptr, cs);
            xin = ar_in;
        }
        // a prompt's rows (wider than this run's decode window): the grouped MMQ (XMX) as one expert of T rows, each
        // weight row read once; a window's: the MMVQ, whose 9..16-row forms keep every column bit-identical to one row.
        // NC_PROMPT_MMVQ=1: the MMVQ always
        static const bool mmvq_only = std::getenv("NC_PROMPT_MMVQ") != nullptr;
        if (T > row_exact_rows() && w.f32 != nullptr) {
            k::f32_gemm_rows(xin, w.n_in, w.f32, out_, w.n_out, w.n_in, w.n_out, T, cs);
            return;
        }
        if (T > row_exact_rows() && w.f16 != nullptr && xh != nullptr) {
            k::nc_to_f16(xin, xh, T * w.n_in, cs);
            k::xmx_gemm(k::XmxType::f16, xh, w.f16, out_, T, w.n_out, w.n_in, w.n_out, cs);
            return;
        }
        if (T > row_exact_rows() && !mmvq_only && pbounds != nullptr && w.n_out % 128 == 0 && w.n_in % 32 == 0 &&
            k::nc_mmq_type_ok(w.type)) {
            k::nc_mmq_quantize(w.type, xin, nullptr, xqm, w.n_in, T, cs);
            k::nc_mmq_grouped(w.type, w.data, 0, w.n_out, w.n_in, 1, xqm, T, pbounds + 2 * T, T, iota, out_, cs);
            return;
        }
        k::quantize_q8_1(xin, xq, w.n_in, T, k::Q81Rule::Decode, cs);
        k::native_mmvq(w.type, w.data, xq, out_, (int) w.n_in, (int) w.n_out, (int) T, cs);
    }

    // a hyper-connection read and its RMSNorm: rows of st into dst
    void read(const float* w, const float* norm, float* dst, int64_t T) {
        k::nc_hc_read(st, w, tmp, T * N, cs);
        k::native_qsa_rms_norm_weighted(tmp, norm, dst, (int) N, (int) T, eps, cs);
    }

    void gdp(const Layer& b, int64_t l, int64_t T) {
        static const bool ar64_fused = [] {
            const char* v = std::getenv("NC_AR64_FUSED");
            return v == nullptr || v[0] != '0';
        }();
        static const bool mmvq_only = std::getenv("NC_PROMPT_MMVQ") != nullptr;
        const bool ar_dec = ar64_fused && T <= row_exact_rows() && b.qkv_ar != nullptr &&
                            b.beta.ar64_rot && b.alpha.ar64_rot && b.gate.ar64_rot &&
                            b.beta.type == k::autoround_g64::kType && b.alpha.type == k::autoround_g64::kType &&
                            b.gate.type == k::autoround_g64::kType;
        const bool ar_pre = ar64_fused && T > row_exact_rows() && !mmvq_only && pbounds != nullptr &&
                            b.qkv_ar != nullptr && b.qkv16 == nullptr &&
                            C % 128 == 0 && N % 32 == 0 && k::nc_mmq_type_ok(k::autoround_g64::kType) &&
                            b.beta.f32 != nullptr && b.alpha.f32 != nullptr &&
                            b.gate.ar64_rot && b.gate.type == k::autoround_g64::kType &&
                            b.gate.f32 == nullptr && b.gate.f16 == nullptr && b.gate.n_out % 128 == 0;
        if (T > row_exact_rows() && b.qkv16 != nullptr && xh != nullptr) {
            k::nc_to_f16(cur, xh, T * N, cs);
            k::xmx_gemm(k::XmxType::f16, xh, b.qkv16, qkv, T, C, N, C, cs);
        } else if (T <= row_exact_rows() && b.qkv8 != nullptr) {
            k::quantize_q8_1(cur, xq, (int) N, (int) T, k::Q81Rule::Decode, cs);
            k::native_mmvq(k::kNativeQ8Rows, b.qkv8, xq, qkv, (int) N, (int) C, (int) T, cs);
        } else if (ar_dec) {
            k::hadamard_rows(cur, ar_in, T, N, k::autoround_g64::kHadamardBlock, nullptr, cs);
            k::quantize_q8_1(ar_in, xq, (int) N, (int) T, k::Q81Rule::Decode, cs);
            k::native_mmvq(k::autoround_g64::kType, b.qkv_ar, xq, qkv, (int) N, (int) C, (int) T, cs);
        } else if (ar_pre) {
            k::hadamard_rows(cur, ar_in, T, N, k::autoround_g64::kHadamardBlock, nullptr, cs);
            k::nc_mmq_quantize(k::autoround_g64::kType, ar_in, nullptr, xqm, N, T, cs);
            k::nc_mmq_grouped(k::autoround_g64::kType, b.qkv_ar, 0, C, N, 1, xqm, T, pbounds + 2 * T, T, iota, qkv, cs);
        } else {
            proj(b.q, cur, gq, T);
            proj(b.k, cur, gk, T);
            proj(b.v, cur, gv, T);
            gpu::copy2d_async(qkv, (size_t) C * 4, gq, (size_t) QW * 4, (size_t) QW * 4, (size_t) T, cs);
            gpu::copy2d_async(qkv + QW, (size_t) C * 4, gk, (size_t) KW * 4, (size_t) KW * 4, (size_t) T, cs);
            gpu::copy2d_async(qkv + QW + KW, (size_t) C * 4, gv, (size_t) VW * 4, (size_t) VW * 4, (size_t) T, cs);
        }
        tick(14);
        k::nc_gdp_conv(qkv, gdp_hist[(size_t) b.idx], b.conv, mixed, T, C, (int) KC, cs,
                       snapping ? hist_snap[(size_t) b.idx] : nullptr);
        k::nc_l2_rows(mixed, T, C, H + H * R, (int) D, 1e-6f, cs);
        if (ar_dec) {
            k::native_mmvq(b.beta.type, b.beta.data, xq, beta, (int) N, (int) b.beta.n_out, (int) T, cs);
            k::native_mmvq(b.alpha.type, b.alpha.data, xq, g, (int) N, (int) b.alpha.n_out, (int) T, cs);
        } else if (ar_pre) {
            k::f32_gemm_rows(ar_in, N, b.beta.f32, beta, b.beta.n_out, N, b.beta.n_out, T, cs);
            k::f32_gemm_rows(ar_in, N, b.alpha.f32, g, b.alpha.n_out, N, b.alpha.n_out, T, cs);
        } else {
            proj(b.beta, cur, beta, T);
            proj(b.alpha, cur, g, T);
        }
        k::nc_gdp_gates(beta, g, b.dt, b.a, (float) s.ssm_decay_min, T, H, R, cs);
        tick(15);
        k::nc_gdp_scan(gdp_state[(size_t) b.idx], mixed, beta, g, o, T, C, (int) H, (int) D, (int) V, (int) R,
                       1.0f / std::sqrt((float) D), cs, snapping ? gdp_snap[(size_t) b.idx] : nullptr);
        tick(16);
        out_dump("gdp_out", l, o, V, T * H);
        if (ar_dec) {
            k::native_mmvq(b.gate.type, b.gate.data, xq, z, (int) N, (int) b.gate.n_out, (int) T, cs);
        } else if (ar_pre) {
            k::nc_mmq_grouped(b.gate.type, b.gate.data, 0, b.gate.n_out, N, 1, xqm, T, pbounds + 2 * T, T, iota, z, cs);
        } else {
            proj(b.gate, cur, z, T);
        }
        k::nc_gdp_out(o, z, b.ssm_norm, y, T, (int) H, (int) V, eps, cs);
        proj(b.o, y, upd, T);
        tick(17);
    }

    void mqa(const Layer& b, int64_t l, int64_t T, int64_t p0, bool reuse_sel = false) {
        const size_t a = (size_t) b.idx;
        proj(b.q, cur, q, T);
        proj(b.k, cur, kk, T);
        proj(b.v, cur, vv, T);
        if (opt.kv_int8) {
            k::nc_store_q8(kk, vv, kc_q8[a], ks_q8[a], vc_q8[a], vs_q8[a], T, HD, p0, cs);
        } else {
            k::nc_store_f16(kk, kc[a], T, HD, p0, cs);
            k::nc_store_f16(vv, vc[a], T, HD, p0, cs);
        }
        tick(18);
        // the indexer's keys go in their cache for every token, so a later chunk can select among them
        proj(b.ik, cur, ik, T);
        k::nc_layer_norm(ik, b.ikn_w, b.ikn_b, ik, T, (int) ID, ln_eps, cs);
        k::nc_store_f16(ik, ikc[a], T, ID, p0, cs);
        tick(19);
        const bool select = p0 + T > top;
        const bool reuse = reuse_sel && select && sel != nullptr;
        if (select && !reuse) {
            k::nc_layer_norm(cur, b.iqn_w, b.iqn_b, xn, T, (int) N, ln_eps, cs);
            proj(b.iqb, xn, iq, T);
            proj(b.iproj, cur, iw, T);
            k::nc_scale(iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
            tick(20);
            // kIdxRows rows at a time: the scores' buffer a block's (a 2048-token chunk's whole would be 1 GiB at 131K)
            for (int64_t r0 = 0; r0 < T; r0 += kIdxRows) {
                const int64_t tb = std::min(kIdxRows, T - r0);
                k::nc_index_scores(iq + r0 * IH * ID, iw + r0 * IH, ikc[a], scores, tb, p0 + r0, opt.cells, (int) IH,
                                   (int) ID, cs);
                tick(21);
                k::nc_topk_rows(scores, sel + r0 * top, tb, p0 + r0, opt.cells, (int) top, cs);
                tick(22);
            }
        }
        if (reuse) ++sel_reused;
        static const bool old = std::getenv("NC_MQA_OLD") != nullptr;
        if (opt.kv_int8) {
            if (old)
                k::nc_mqa_q8(q, kc_q8[a], ks_q8[a], vc_q8[a], vs_q8[a], select ? sel : nullptr, (int) top, att, T,
                             p0, (int) NH, (int) HD, 1.0f / std::sqrt((float) HD), cs);
            else
                k::nc_mqa_split_q8(q, kc_q8[a], ks_q8[a], vc_q8[a], vs_q8[a], select ? sel : nullptr, (int) top, att,
                                   T, p0, (int) NH, (int) HD, 1.0f / std::sqrt((float) HD), mpart, cs,
                                   row_exact_rows());
        } else {
            if (old)
                k::nc_mqa(q, kc[a], vc[a], select ? sel : nullptr, (int) top, att, T, p0, (int) NH, (int) HD,
                          1.0f / std::sqrt((float) HD), cs);
            else
                k::nc_mqa_split(q, kc[a], vc[a], select ? sel : nullptr, (int) top, att, T, p0, (int) NH, (int) HD,
                                1.0f / std::sqrt((float) HD), mpart, cs, row_exact_rows());
        }
        out_dump("kqv_out", l, att, NH * HD, T);
        proj(b.o, att, upd, T);
        tick(23);
    }

    void dense(const Layer& b, int64_t T) {
        proj(b.up, cur, h, T);
        k::nc_relu2(h, T * b.F, clamp, cs);
        proj(b.down, h, upd, T);
    }

    void moe(const Layer& b, int64_t T) {
        // the router in F32: the row-exact MMVF through the decode width (it splits 9..16 into 8 + the rest), the
        // row product for a prompt's
        if (T <= row_exact_rows()) k::f32_gemv_fp32_mmvf_multi(rt, N, b.router, logits, E, N, E, (int) T, cs);
        else k::f32_gemm_rows(rt, N, b.router, logits, E, N, E, T, cs);
        k::moe_route_sigmoid(logits, b.bias, T, E, K, s.expert_weights_norm, (float) s.expert_weights_scale, idx, wt, cs);
        // Options::usage: the layer's row of the routing histogram, the kernel's atomic counts (null: not counted)
        int32_t* acc = b.moe >= 0 && usage_hist != nullptr ? usage_hist + b.moe * E : nullptr;
        k::moe_route_lists(idx, wt, T, K, E, bounds, rows, wgrp, cursor, cs, slot, entry, acc);
        tick(8);
        proj(b.lat_down, rt, lat, T);
        tick(9);
        if (b.native && T <= native_rows && (T <= row_exact_rows() || native_prompt)) {
            // a window: each picked expert's rows once, for its few tokens (no tiles of a prompt's rows)
            // the Canon rule's blocks: what native_expert_grouped's rows read (the Decode rule's put its gate/up 21% off)
            k::quantize_q8_1(lat, xq81, L, T, k::Q81Rule::Canon, cs);
            k::nc_moe_groups(bounds, E, b.up_exps, b.nl.bytes, gptr, gstart, ngrp, cs);
            k::native_expert_grouped(b.nl, gptr, gstart, ngrp, entry, rows, std::min(T * K, E), T * K, xq81, nscr, ey, cs);
            tick(10);
            static const bool check = std::getenv("NC_NATIVE_CHECK") != nullptr;
            if (check) native_check(b, T);
        } else {
            // NC_MMQ_SCATTER=1: quantize each token once, then scatter its blocks to the K grouped expert rows.
            // The gather form remains the default until the byte-identity and whole-window A/B have run on the cards.
            static const bool scatter = [] {
                const char* v = std::getenv("NC_MMQ_SCATTER");
                return v != nullptr && v[0] == '1';
            }();
            if (scatter)
                k::nc_mmq_quantize_scatter(b.up_type, lat, slot, xqm, L, T, (int) K, cs);
            else
                k::nc_mmq_quantize(b.up_type, lat, rows, xqm, L, T * K, cs);
            k::nc_mmq_grouped(b.up_type, b.up_exps, b.up_bytes, b.Fe, L, (int) E, xqm, T * K, bounds, T, iota, eh, cs);
            tick(10);
            k::nc_mmq_quantize_relu2(b.dn_type, eh, xqm, b.Fe, T * K, clamp, cs);   // eh keeps the up rows
            k::nc_mmq_grouped(b.dn_type, b.dn_exps, b.dn_bytes, L, b.Fe, (int) E, xqm, T * K, bounds, T, entry, ey, cs);
        }
        tick(11);
        k::native_moe_combine_multi(ey, wt, nullptr, lsum, L, K, (int) T, cs);
        k::native_qsa_rms_norm_weighted(lsum, b.routed_norm, lat, (int) L, (int) T, eps, cs);
        proj(b.lat_up, lat, upd, T);
        tick(12);
        // the shared expert on the FFN's read
        proj(b.up, cur, h, T);
        k::nc_relu2(h, T * b.F, clamp, cs);
        proj(b.down, h, aux, T);
        k::add_inplace(upd, aux, T * N, cs);
        tick(13);
    }

    // NC_NATIVE_CHECK=1: the window's experts again through the grouped MMQ, the native up rows (before ReLU^2) and
    // outputs set beside them; the MMQ's outputs are kept
    void native_check(const Layer& b, int64_t T) {
        const int64_t n = T * K;
        const size_t f = (size_t) n * (size_t) b.nl.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
        std::vector<float> nu((size_t) (n * b.Fe)), ny((size_t) (n * L)), mu(nu.size()), my(ny.size());
        std::vector<int32_t> ent((size_t) n), rw((size_t) n);
        gpu::copy_async(nu.data(), nscr + fa, nu.size() * 4, cs, "check");
        gpu::copy_async(ny.data(), ey, ny.size() * 4, cs, "check");
        k::nc_mmq_quantize(b.up_type, lat, rows, xqm, L, n, cs);
        k::nc_mmq_grouped(b.up_type, b.up_exps, b.up_bytes, b.Fe, L, (int) E, xqm, n, bounds, T, iota, eh, cs);
        gpu::copy_async(mu.data(), eh, mu.size() * 4, cs, "check");
        k::nc_relu2(eh, n * b.Fe, clamp, cs);
        k::nc_mmq_quantize(b.dn_type, eh, nullptr, xqm, b.Fe, n, cs);
        k::nc_mmq_grouped(b.dn_type, b.dn_exps, b.dn_bytes, L, b.Fe, (int) E, xqm, n, bounds, T, entry, ey, cs);
        gpu::copy_async(my.data(), ey, my.size() * 4, cs, "check");
        gpu::copy_async(ent.data(), entry, (size_t) n * 4, cs, "check");
        gpu::copy_async(rw.data(), rows, (size_t) n * 4, cs, "check");
        gpu::stream_sync(cs);
        auto rel = [](const std::vector<float>& a, const std::vector<float>& r, int64_t w, int64_t& worst) {
            double num = 0, den = 0, wmax = -1;
            for (size_t i = 0; i < a.size(); i += (size_t) w) {
                double rn = 0, rd = 0;
                for (int64_t j = 0; j < w; ++j) {
                    rn += (double) (a[i + j] - r[i + j]) * (a[i + j] - r[i + j]);
                    rd += (double) r[i + j] * r[i + j];
                }
                num += rn;
                den += rd;
                const double e = rd > 0 ? std::sqrt(rn / rd) : 0;
                if (e > wmax) { wmax = e; worst = (int64_t) (i / (size_t) w); }
            }
            return std::pair<double, double>{den > 0 ? std::sqrt(num / den) : 0, wmax};
        };
        int64_t wu = 0, wy = 0;
        const auto eu = rel(nu, mu, b.Fe, wu), ey_ = rel(ny, my, L, wy);
        std::fprintf(stderr, "NC_NATIVE_CHECK layer %lld T %lld: up rel %.5f (worst row %lld: %.5f, token %d) out rel %.5f "
                     "(worst row %lld: %.5f)\n", (long long) cur_l, (long long) T, eu.first, (long long) wu, eu.second,
                     rw[(size_t) wu], ey_.first, (long long) wy, ey_.second);
    }

    // n tokens' embeddings (from emb_rows overrides at [pos0, pos0 + n) where present, else token_embd) into dst
    bool embed_rows(const int32_t* tokens, int64_t pos0, int64_t n, float* dst, std::string& err) {
        auto* hx = reinterpret_cast<float*>(staging);
        bool has_override = false;
        const size_t ov_n = emb_rows != nullptr ? emb_rows->size() : 0;
        for (int64_t t = 0; t < n; ++t) {
            if (tokens[t] < 0 || tokens[t] >= n_vocab) { err = "nemochonk: a token is out of the vocabulary"; return false; }
            if (emb_rows != nullptr && pos0 >= 0 && (size_t) (pos0 + t) < ov_n &&
                (*emb_rows)[(size_t) (pos0 + t)] != nullptr)
                has_override = true;
        }
        if (!has_override && embd_dev != nullptr && n <= opt.chunk) {
            std::memcpy(staging, tokens, (size_t) n * 4);
            if (!gpu::copy_async(d_tok, staging, (size_t) n * 4, cs, "nemochonk tokens") || !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: tokens copy: ") + gpu::last_error();
                return false;
            }
            k::nc_embed_q8_0(embd_dev, embd_row, d_tok, dst, n, (int) N, cs);
            return true;
        }
        // a prompt chunk's rows on several threads (one thread: 32 ms for 256 rows)
        const int nth = n >= 32 ? (int) std::clamp<unsigned>(std::thread::hardware_concurrency(), 1, 8) : 1;
        auto rows_of = [&](int64_t a, int64_t e) {
            for (int64_t t = a; t < e; ++t) {
                const float* ov = (emb_rows != nullptr && pos0 >= 0 && (size_t) (pos0 + t) < ov_n)
                                      ? (*emb_rows)[(size_t) (pos0 + t)]
                                      : nullptr;
                if (ov != nullptr) std::memcpy(hx + t * N, ov, (size_t) N * 4);
                else to_float(embd_type, embd + (size_t) tokens[t] * embd_row, hx + t * N, N);
            }
        };
        if (nth <= 1) {
            rows_of(0, n);
        } else {
            std::vector<std::thread> th;
            const int64_t per = (n + nth - 1) / nth;
            for (int i = 0; i < nth; ++i)
                if (i * per < n) th.emplace_back(rows_of, i * per, std::min(n, (i + 1) * per));
            for (auto& x : th) x.join();
        }
        if (!gpu::copy_async(dst, hx, (size_t) (n * N) * 4, cs, "nemochonk embed") || !gpu::stream_sync(cs)) {
            err = std::string("nemochonk: embedding copy: ") + gpu::last_error();
            return false;
        }
        return true;
    }

    // rows logits[0, n) sampled into d_pick, then picks (host)
    bool sample(int64_t n, int64_t first_pos, int32_t* picks, std::string& err) {
        const int32_t* hist = nullptr;
        int hlen = 0;
        if (!history.empty() && sampler.penalty_last_n > 0) {
            hlen = (int) std::min<size_t>(history.size(), (size_t) k::kPenaltyWindowCap);
            if (!gpu::copy_async(d_hist, history.data() + (history.size() - (size_t) hlen), (size_t) hlen * 4, cs,
                                 "nemochonk history")) {
                err = std::string("nemochonk: history copy: ") + gpu::last_error();
                return false;
            }
            hist = d_hist;
        }
        const size_t words = (size_t) ((n_vocab + 31) / 32);
        for (int64_t r = 0; r < n; ++r) {
            k::SamplerParams sp = sampler;
            sp.logit_bias = d_bias;
            sp.allowed = d_allowed == nullptr ? nullptr : d_allowed + (r < allowed_rows ? (size_t) r * words : 0);
            sp.counter = (uint64_t) (first_pos + r);
            k::sample_tokens(head_logits + r * n_vocab, 1, (int) n_vocab, hist, hlen, sp, d_pick + r, cs);
        }
        if (!gpu::copy_async(picks, d_pick, (size_t) n * 4, cs, "nemochonk picks") || !gpu::stream_sync(cs)) {
            err = std::string("nemochonk: sampling: ") + gpu::last_error();
            return false;
        }
        return true;
    }

    // the MTP head over R rows: h rows mg (device), the next tokens toks (host, at prompt positions tok_pos0.. when
    // >= 0), cells [c0, c0 + R); the head's normed rows in mout; with pick, the last row's greedy token
    bool mtp_rows(const int32_t* toks, int64_t R, int64_t c0, int32_t* pick, std::string& err,
                  bool reuse_sel = false, int64_t tok_pos0 = -1) {
        MtpProfileScope profile_scope(*this);
        if (c0 + R > opt.cells) { err = "nemochonk: the MTP head's cells are full"; return false; }
        if (!embed_rows(toks, tok_pos0, R, x, err)) return false;
        k::native_qsa_rms_norm_weighted(x, enorm, aux, (int) N, (int) R, eps, cs);
        k::native_qsa_rms_norm_weighted(mg, hnorm, tmp, (int) N, (int) R, eps, cs);
        gpu::copy2d_async(st, (size_t) (2 * N) * 4, aux, (size_t) N * 4, (size_t) N * 4, (size_t) R, cs);
        gpu::copy2d_async(st + N, (size_t) (2 * N) * 4, tmp, (size_t) N * 4, (size_t) N * 4, (size_t) R, cs);
        proj(ehp, st, x, R);
        k::native_qsa_rms_norm_weighted(x, mL.attn_norm, cur, (int) N, (int) R, eps, cs);
        mqa(mL, n_layer, R, c0, reuse_sel);
        k::add_inplace(upd, x, R * N, cs);
        gpu::copy_async(xn, upd, (size_t) (R * N) * 4, cs, "nemochonk mtp residual");
        k::native_qsa_rms_norm_weighted(xn, mL.ffn_norm, cur, (int) N, (int) R, eps, cs);
        k::native_qsa_rms_norm_weighted(x, mL.pre_exp_norm, rt, (int) N, (int) R, eps, cs);
        moe(mL, R);
        k::add_inplace(upd, xn, R * N, cs);
        k::native_qsa_rms_norm_weighted(upd, shn, mout, (int) N, (int) R, eps, cs);
        if (pick != nullptr) {
            proj(out, mout + (R - 1) * N, head_logits, 1);
            k::SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            k::sample_tokens(head_logits, 1, (int) n_vocab, nullptr, 0, sp, d_pick, cs);
            if (!gpu::copy_async(pick, d_pick, 4, cs, "nemochonk draft") || !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: draft: ") + gpu::last_error();
                return false;
            }
        }
        return true;
    }

    // after a chunk at p0 (its normed rows in hn): the MTP head reads the cells whose next token the chunk holds
    bool mtp_feed(const int32_t* tokens, int64_t T, int64_t p0, std::string& err) {
        int64_t c = std::max(mtp_done, pend_ok ? p0 - 1 : p0);
        const int64_t end = p0 + T - 1;
        if (c < end) {
            const int64_t R = end - c;
            int64_t at = 0;
            if (c == p0 - 1) {
                gpu::copy_async(mg, pend, (size_t) N * 4, cs, "nemochonk mtp pend");
                at = 1;
            }
            if (R > at)
                gpu::copy_async(mg + at * N, hn + (c + at - p0) * N, (size_t) ((R - at) * N) * 4, cs, "nemochonk mtp rows");
            if (!mtp_rows(tokens + (c + 1 - p0), R, c, nullptr, err, false, c + 1)) return false;
            static const bool check = std::getenv("NC_MTP_CHECK") != nullptr;
            if (check) {   // (debug) the head's guess for each cell's token after next, against the chunk's own
                k::SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                std::vector<int32_t> got((size_t) opt.max_t);
                for (int64_t r0 = 0; r0 < R; r0 += opt.max_t) {
                    const int64_t n = std::min<int64_t>(opt.max_t, R - r0);
                    proj(out, mout + r0 * N, head_logits, n);
                    for (int64_t r = 0; r < n; ++r)
                        k::sample_tokens(head_logits + r * n_vocab, 1, (int) n_vocab, nullptr, 0, sp, d_pick + r, cs);
                    gpu::copy_async(got.data(), d_pick, (size_t) n * 4, cs, "check");
                    gpu::stream_sync(cs);
                    for (int64_t r = 0; r < n; ++r) {
                        const int64_t want = c + r0 + r + 2 - p0;
                        if (want < T) { ++chk_n; chk_hit += got[(size_t) r] == tokens[want]; }
                    }
                }
                std::fprintf(stderr, "NC_MTP_CHECK: %lld of %lld (%.1f%%)\n", (long long) chk_hit, (long long) chk_n,
                             100.0 * chk_hit / std::max<int64_t>(chk_n, 1));
            }
        }
        mtp_done = std::max(mtp_done, end);
        gpu::copy_async(pend, hn + (T - 1) * N, (size_t) N * 4, cs, "nemochonk mtp pend");
        pend_ok = true;
        return true;
    }

    // T rows: the tokens' (the first stage) or the streams in_st (host, [T][N][3]) the stage before left; out_st
    // (host): the streams after this stage's layers, for the next.  The last stage: nrows (0, 1 or T) rows' logits,
    // sampled into picks (host; null: none) and copied to out_logits (host; null: none)
    // chunk `cid` of a pipelined prompt's (T rows of pinned streams at src) onto this stage's GPU ahead of its turn,
    // on ps; nothing when a chunk taken ahead is still waiting for its turn
    void take_ahead(const float* src, int64_t T, int64_t cid) {
        std::lock_guard<std::mutex> lk(ahead_mu);
        if (ps == nullptr || ahead_chunk >= 0) return;
        set_current_device(dev);
        if (gpu::copy_async(st_ahead, src, (size_t) (T * N * 3) * 4, ps, "nemochonk streams ahead")) ahead_chunk = cid;
    }

    // cid >= 0: chunk cid of a pipelined prompt, in_st and out_st pinned (the device copies them directly; the chunk
    // may have been taken ahead)
    bool chunk(const int32_t* tokens, const float* in_st, float* out_st, int64_t T, int64_t nrows, int32_t* picks,
               float* out_logits, std::string& err, int64_t cid = -1) {
        set_current_device(dev);
        if (pos + T > opt.cells) { err = "nemochonk: the sequence is longer than the cache"; return false; }
        if (snapping && T > decode_rows) { err = "nemochonk: a window is wider than max_t"; return false; }
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: ") + gpu::last_error(); return false; }
        const size_t sb = (size_t) (T * N * 3) * 4;
        const int64_t p0 = pos;
        // NC_PROFILE=1: decode windows (T <= max_t); NC_PROFILE=2: a prompt's chunks (wider)
        prof_on = prof && ((T <= std::max<int64_t>(opt.max_t, 1)) != prof_prompt);
        ChunkProfileScope prof_scope(*this);
        tick(-1);
        if (lb == 0) {
            if (!embed_rows(tokens, p0, T, x, err)) return false;
            k::nc_hc_init(x, st, T * N, cs);
        } else {
            bool ahead = false;
            if (cid >= 0) {
                std::lock_guard<std::mutex> lk(ahead_mu);
                if (ahead_chunk == cid) {
                    ahead_chunk = -1;
                    if (!gpu::stream_sync(ps)) { err = std::string("nemochonk: streams ahead: ") + gpu::last_error(); return false; }
                    ahead = true;
                }
            }
            if (!(ahead ? gpu::copy_async(st, st_ahead, sb, cs, "nemochonk streams ahead in")
                        : cid >= 0 ? gpu::copy_async(st, in_st, sb, cs, "nemochonk streams in")
                                   : (std::memcpy(staging, in_st, sb), gpu::copy_async(st, staging, sb, cs, "nemochonk streams in")))) {
                err = std::string("nemochonk: streams copy: ") + gpu::last_error();
                return false;
            }
        }
        tick(0);
        for (int64_t l = lb; l < le; ++l) {
            const Layer& b = layers[(size_t) (l - lb)];
            cur_l = l;
            read(b.a_read, b.attn_norm, cur, T);
            if (b.routes) read(b.m_read, b.pre_exp_norm, rt, T);
            out_dump("attn_norm", l, cur, N, T);
            tick(1);
            if (b.rec) gdp(b, l, T);
            else mqa(b, l, T, pos);
            tick(b.rec ? 2 : 3);
            k::nc_hc_write(st, b.a_mix, b.a_write, upd, T * N, cs);
            if (b.ffn) {
                read(b.f_read, b.ffn_norm, cur, T);
                tick(1);
                if (b.routes) moe(b, T);
                else dense(b, T);
                tick(4);
                k::nc_hc_write(st, b.f_mix, b.f_write, upd, T * N, cs);
            }
            out_dump("l_out", l, st, 3, T * N);
        }
        tick(1);
        pos += T;
        if (out_st != nullptr) {
            if (!gpu::copy_async(cid >= 0 ? (void*) out_st : (void*) staging, st, sb, cs, "nemochonk streams out") ||
                !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: streams copy: ") + gpu::last_error();
                return false;
            }
            if (cid < 0) std::memcpy(out_st, staging, sb);
        }
        if (head_logits != nullptr && (nrows > 0 || mtp)) {
            // the head's rows: every row's with the MTP head (its input), else the ones asked for
            const int64_t from = mtp ? 0 : T - nrows;
            k::nc_hc_read(st + from * N * 3, head_read, tmp, (T - from) * N, cs);
            k::native_qsa_rms_norm_weighted(tmp, out_norm, hn + from * N, (int) N, (int) (T - from), eps, cs);
            out_dump("result_norm", -1, hn + (T - 1) * N, N, 1);
            if (snapping && mtp && n_slots > 1) {
                // hn is shared scratch.  Keep this slot's rows so another slot can run before rollback().
                float* snap = slot_save[(size_t) cur_slot].pend_snap;
                if (snap == nullptr ||
                    !gpu::copy_async(snap, hn, (size_t) (T * N) * 4, cs, "nemochonk mtp pend snapshot")) {
                    err = std::string("nemochonk: MTP pend snapshot: ") + gpu::last_error();
                    return false;
                }
            }
            if (nrows > 0) {
                proj(out, hn + (T - nrows) * N, head_logits, nrows);
                if (d_nonfinite != nullptr && h_nonfinite != nullptr) {
                    k::logits_nonfinite_rows(head_logits, (int) nrows, (int) n_vocab, d_nonfinite, cs, true);
                    if (!gpu::copy_async(h_nonfinite, d_nonfinite, sizeof(uint32_t), cs, "nemochonk nonfinite")) {
                        err = std::string("nemochonk: nonfinite copy: ") + gpu::last_error();
                        return false;
                    }
                }
                if (picks != nullptr && !sample(nrows, p0 + T - nrows, picks, err)) return false;
                if (out_logits != nullptr &&
                    !gpu::copy_async(out_logits, head_logits, (size_t) (nrows * n_vocab) * 4, cs, "nemochonk logits")) {
                    err = std::string("nemochonk: logits copy: ") + gpu::last_error();
                    return false;
                }
            }
            tick(5);
            if (mtp && !mtp_feed(tokens, T, p0, err)) return false;
            tick(6);
        }
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: forward: ") + gpu::last_error(); return false; }
        tick(7);
        if (prof_on && ++prof_n % prof_every == 0) {
            std::fprintf(stderr, "NC_PROFILE GPU %d, %lld decode windows (ms each): in %.2f hc+norm %.2f gdp %.2f mqa %.2f ffn %.2f "
                         "head %.2f mtp %.2f out %.2f\n", dev, (long long) prof_n, prof_ms[0] / (double) prof_every, prof_ms[1] / (double) prof_every,
                         prof_ms[2] / (double) prof_every, prof_ms[3] / (double) prof_every, prof_ms[4] / (double) prof_every, prof_ms[5] / (double) prof_every, prof_ms[6] / (double) prof_every,
                         prof_ms[7] / (double) prof_every);
            std::fprintf(stderr, "NC_PROFILE GPU %d moe: route %.2f lat_down %.2f up %.2f down %.2f combine+lat_up %.2f "
                         "shared %.2f\n", dev, prof_ms[8] / (double) prof_every, prof_ms[9] / (double) prof_every, prof_ms[10] / (double) prof_every, prof_ms[11] / (double) prof_every,
                         prof_ms[12] / (double) prof_every, prof_ms[13] / (double) prof_every);
            std::fprintf(stderr, "NC_PROFILE GPU %d gdp: qkv %.2f conv+gates %.2f scan %.2f out %.2f\n", dev,
                         prof_ms[14] / (double) prof_every, prof_ms[15] / (double) prof_every,
                         prof_ms[16] / (double) prof_every, prof_ms[17] / (double) prof_every);
            std::fprintf(stderr, "NC_PROFILE GPU %d mqa: qkv+stores %.2f idx keys %.2f idx q+w %.2f scores %.2f topk %.2f attn+o %.2f\n",
                         dev, prof_ms[18] / (double) prof_every, prof_ms[19] / (double) prof_every,
                         prof_ms[20] / (double) prof_every, prof_ms[21] / (double) prof_every,
                         prof_ms[22] / (double) prof_every, prof_ms[23] / (double) prof_every);
            bool mtp_detail = false;
            for (double v : prof_mtp_ms) mtp_detail = mtp_detail || v != 0.0;
            if (mtp_detail) {
                std::fprintf(stderr, "NC_PROFILE GPU %d mtp-inner moe: route %.2f lat_down %.2f up %.2f down %.2f "
                                     "combine+lat_up %.2f shared %.2f\n",
                             dev, prof_mtp_ms[8] / (double) prof_every, prof_mtp_ms[9] / (double) prof_every,
                             prof_mtp_ms[10] / (double) prof_every, prof_mtp_ms[11] / (double) prof_every,
                             prof_mtp_ms[12] / (double) prof_every, prof_mtp_ms[13] / (double) prof_every);
                std::fprintf(stderr, "NC_PROFILE GPU %d mtp-inner mqa: qkv+stores %.2f idx keys %.2f idx q+w %.2f "
                                     "scores %.2f topk %.2f attn+o %.2f\n",
                             dev, prof_mtp_ms[18] / (double) prof_every, prof_mtp_ms[19] / (double) prof_every,
                             prof_mtp_ms[20] / (double) prof_every, prof_mtp_ms[21] / (double) prof_every,
                             prof_mtp_ms[22] / (double) prof_every, prof_mtp_ms[23] / (double) prof_every);
            }
            std::fill(prof_ms, prof_ms + 24, 0.0);
            std::fill(prof_mtp_ms, prof_mtp_ms + 24, 0.0);
        }
        return true;
    }

    // after a snapping window of T rows at p0: keep its first `keep`
    bool rollback(int64_t p0, int64_t keep, std::string& err) {
        set_current_device(dev);
        if (!snap_valid) { err = "nemochonk: rollback has no valid snapping window"; return false; }
        if (keep < 1 || p0 + keep > pos) { err = "nemochonk: rollback out of the window"; return false; }
        if (p0 + keep < pos) {
            const size_t sv = (size_t) (H * V * D), sh = (size_t) ((KC - 1) * C);
            for (size_t i = 0; i < gdp_state.size(); ++i) {
                gpu::copy_async(gdp_state[i], gdp_snap[i] + (size_t) (keep - 1) * sv, sv * 4, cs, "nemochonk rollback");
                gpu::copy_async(gdp_hist[i], hist_snap[i] + (size_t) (keep - 1) * sh, sh * 4, cs, "nemochonk rollback");
            }
            if (mtp) {
                const float* row = hn + (keep - 1) * N;
                if (n_slots > 1) {
                    const float* snap = slot_save[(size_t) cur_slot].pend_snap;
                    if (snap == nullptr) {
                        err = "nemochonk: MTP rollback has no per-slot pend snapshot";
                        return false;
                    }
                    row = snap + (keep - 1) * N;
                }
                gpu::copy_async(pend, row, (size_t) N * 4, cs, "nemochonk mtp pend");
                mtp_done = std::min(mtp_done, p0 + keep - 1);
            }
            pos = p0 + keep;
        }
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: rollback: ") + gpu::last_error(); return false; }
        snap_valid = false;
        return true;
    }

    // the MTP head reads tok (at pos) after the trunk's last row and chains n drafts
    bool draft(int32_t tok, int n, std::vector<int32_t>& outd, std::string& err) {
        set_current_device(dev);
        outd.clear();
        if (!mtp || !pend_ok || mtp_done != pos - 1 || n < 1) return true;   // (no row before tok: no drafts)
        gpu::copy_async(mg, pend, (size_t) N * 4, cs, "nemochonk mtp pend");
        const char* reuse_env = std::getenv("NC_MTP_SEL_REUSE");
        // pos > top proves step 0's row has a real selection, not the -1 attend-all sentinel.  Later rows reuse it
        // only inside this draft chain; trunk and verify calls never pass the flag.  NC_MTP_SEL_REUSE=0 disables it.
        const bool reuse = (reuse_env == nullptr || reuse_env[0] != '0') && n > 1 && pos > top;
        int32_t d = tok;
        for (int i = 0; i < n && pos - 1 + i < opt.cells; ++i) {
            if (i > 0) gpu::copy_async(mg, mout, (size_t) N * 4, cs, "nemochonk mtp chain");
            if (!mtp_rows(&d, 1, pos - 1 + i, &d, err, reuse && i > 0)) return false;
            if (i == 0) mtp_done = pos;
            outd.push_back(d);
        }
        return true;
    }

    // the sequence's state as parts (device to host)
    template <class F> bool each_part(int64_t tokens, F&& f) {
        const size_t sv = (size_t) (H * V * D) * 4, sh = (size_t) ((KC - 1) * C) * 4;
        for (size_t i = 0; i < gdp_state.size(); ++i)
            if (!f(gdp_state[i], sv, 4) || !f(gdp_hist[i], sh, 4)) return false;
        for (size_t a = 0; a < ikc.size(); ++a) {
            if (opt.kv_int8) {
                const size_t codes = (size_t) (tokens * HD);
                const size_t scales = (size_t) (tokens * (HD / k::kNcKvQ8Group)) * 2;
                if (!f(kc_q8[a], codes, 1) || !f(ks_q8[a], scales, 2) ||
                    !f(vc_q8[a], codes, 1) || !f(vs_q8[a], scales, 2))
                    return false;
            } else {
                if (!f(kc[a], (size_t) (tokens * HD) * 2, 2) || !f(vc[a], (size_t) (tokens * HD) * 2, 2))
                    return false;
            }
            if (!f(ikc[a], (size_t) (tokens * ID) * 2, 2)) return false;
        }
        if (mtp && !f(pend, (size_t) N * 4, 4)) return false;
        return true;
    }
    // recurrent-only state parts (GDP states + conv histories + MTP pending row; ~30 MiB fixed regardless of context)
    template <class F> bool each_recurrent_part(F&& f) {
        const size_t sv = (size_t) (H * V * D) * 4, sh = (size_t) ((KC - 1) * C) * 4;
        for (size_t i = 0; i < gdp_state.size(); ++i)
            if (!f(gdp_state[i], sv, 4) || !f(gdp_hist[i], sh, 4)) return false;
        if (mtp && !f(pend, (size_t) N * 4, 4)) return false;
        return true;
    }
    NemoChonk::StateBytes state_bytes_by_category(int64_t tokens) const {
        NemoChonk::StateBytes b;
        b.recurrent = gdp_state.size() * (size_t) (H * V * D) * 4;
        b.conv_history = gdp_hist.size() * (size_t) ((KC - 1) * C) * 4;
        const size_t kv_per_tok = opt.kv_int8
            ? (size_t) HD * 2 + (size_t) (HD / k::kNcKvQ8Group) * 2 * 2
            : (size_t) HD * 2 * 2;
        const size_t trunk = mtp && !ikc.empty() ? ikc.size() - 1 : ikc.size();
        for (size_t a = 0; a < trunk; ++a) {
            b.kv += (size_t) tokens * kv_per_tok;
            b.indexer += (size_t) tokens * (size_t) ID * 2;
        }
        if (mtp) {
            if (trunk < ikc.size()) {
                b.mtp_kv = (size_t) tokens * kv_per_tok;
                b.mtp_indexer = (size_t) tokens * (size_t) ID * 2;
            }
            b.mtp_pending = (size_t) N * 4;
        }
        b.total = b.sum();
        return b;
    }
};

struct NemoChonk::CheckpointHandle::Impl {
    struct Stage {
        std::shared_ptr<NcStage::SlotBuffers> buffers;
        int64_t pos = 0;
        std::vector<int32_t> history;
        k::SamplerParams sampler;
        int allowed_rows = 0;
        bool pend_ok = false;
        int64_t mtp_done = 0;
    };
    uint64_t model_id = 0, epoch = 0;
    int slot = 0, slots = 0, max_t = 0;
    int64_t tokens = 0, cells = 0, vocab = 0;
    bool mtp = false, valid = true;
    size_t device_bytes = 0;
    std::vector<Stage> stages;
};

struct NemoChonk::Impl {
    Options opt;
    std::unique_ptr<GgufModel> mtp_model;
    std::vector<std::unique_ptr<NcStage>> stages;
    int64_t usage_rows = 0;   // Options::usage: the routing histogram's rows (the trunk's routed layers)
    std::vector<float> xfer;   // the streams between two stages, a chunk's rows
    // a prompt of several chunks over several stages: each stage on its own thread, two buffers between two stages
    // (stage i writes chunk c into pipe[i][c % 2] once stage i + 1 has taken chunk c - 2 from it)
    std::vector<float*> pipe;   // pinned (the stages' copies take them directly)
    uint64_t id = 0, cow_epoch = 1;
    NemoChonk::CowStats cow_stats;
    std::vector<std::weak_ptr<NemoChonk::CheckpointHandle::Impl>> cow_handles;
    struct PreparedCow {
        std::shared_ptr<NcStage::SlotBuffers> owner;
        NcStage::SlotSave save;
        NcStage::SlotSave active;
    };
    struct VisionBackup {
        uint8_t* dev = nullptr;
        std::vector<uint8_t> host;
    };
    void* vision_temp_buf = nullptr;
    std::vector<VisionBackup> vision_backups;
    Impl() {
        static std::atomic<uint64_t> next_id{1};
        id = next_id.fetch_add(1, std::memory_order_relaxed);
    }
    ~Impl() {
        invalidate_cow();
        if (vision_temp_buf != nullptr && !stages.empty()) {
            set_current_device(stages.front()->dev);
            gpu::free(vision_temp_buf);
            vision_temp_buf = nullptr;
        }
        for (float* p : pipe) gpu::free(p);
    }
    void invalidate_cow() {
        ++cow_epoch;
        ++cow_stats.invalidations;
        for (auto& weak : cow_handles) {
            const auto handle = weak.lock();
            if (!handle) continue;
            handle->valid = false;
            handle->stages.clear();
            handle->device_bytes = 0;
        }
        cow_handles.clear();
    }
    bool cow_before_mutation(int slot, std::string& err) {
        if (stages.empty() || std::none_of(stages.begin(), stages.end(), [](const auto& st) { return st->cow; }))
            return true;
        if (slot < 0) {
            slot = stages.front()->cur_slot;
            for (const auto& st : stages)
                if (st->cur_slot != slot) {
                    err = "nemochonk: the stages have different selected slots";
                    return false;
                }
        }
        std::vector<PreparedCow> prepared(stages.size());
        std::vector<std::shared_ptr<NcStage::SlotBuffers>> replaced;   // release only after every stage has committed
        replaced.reserve(stages.size());
        for (size_t i = 0; i < stages.size(); ++i) {
            NcStage& st = *stages[i];
            if (!st.cow) continue;
            if (slot >= st.n_slots || st.slot_save.size() != (size_t) st.n_slots ||
                st.slot_save[(size_t) slot].buffers == nullptr) {
                err = "nemochonk: COW is enabled but a stage has no slot allocation owner";
                return false;
            }
            if (st.slot_save[(size_t) slot].buffers.use_count() <= 1) continue;
            prepared[i].owner = st.prepare_cow_clone(slot, err);
            if (prepared[i].owner == nullptr) return false;
        }
        // Copy every host alias and metadata record before changing any live pointer.  The commit below is moves only.
        for (size_t i = 0; i < stages.size(); ++i) {
            PreparedCow& p = prepared[i];
            if (p.owner == nullptr) continue;
            NcStage& st = *stages[i];
            NcStage::SlotSave& ss = st.slot_save[(size_t) slot];
            p.save.buffers = p.owner;
            NcStage::copy_metadata(ss, p.save);
            NcStage::prepare_aliases(*p.owner, p.save);
            if (slot == st.cur_slot) {
                st.copy_active_metadata(p.active);
                NcStage::prepare_aliases(*p.owner, p.active);
            }
            st.register_owner(p.owner);
        }
        for (size_t i = 0; i < stages.size(); ++i) {
            PreparedCow& p = prepared[i];
            if (p.owner == nullptr) continue;
            NcStage& st = *stages[i];
            NcStage::SlotSave& ss = st.slot_save[(size_t) slot];
            replaced.push_back(std::move(ss.buffers));
            ss = std::move(p.save);
            if (slot == st.cur_slot) st.commit_active(p.active);
            ++cow_stats.clone_sets;
            cow_stats.clone_bytes += p.owner->bytes;
        }
        return true;
    }
    bool pipelined = std::getenv("NC_PIPELINE") == nullptr || std::getenv("NC_PIPELINE")[0] != '0';
    NcStage& last() { return *stages.back(); }
    // a forward's chunk: opt.chunk (the most, the buffers') halved down to 256 while the tokens make fewer than 3
    // chunks (NC_MINCH): the experts' weights are decoded once a chunk, so their rows a decode count for more than the
    // stages' pipeline filling and draining (two B70s, 3,191 tokens: 3 chunks of 1024 + the rest 1401 tok/s, 6 of 512
    // + the rest 1293; 8,000 tokens: 4 of 2048 1814, 8 of 1024 1743; a first and a last chunk of 256 around them
    // was slower either way)
    int64_t chunk_for(int64_t T) const {
        static const int64_t min_chunks = std::getenv("NC_MINCH") != nullptr ? std::atoll(std::getenv("NC_MINCH")) : 3;
        int64_t c = opt.chunk;
        while (c > 256 && T < min_chunks * c) c /= 2;
        return c;
    }
    bool forward_pipelined(const int32_t* tokens, int64_t T, int32_t* picks, float* logits, std::string& err);
};

bool NemoChonk::Impl::forward_pipelined(const int32_t* tokens, int64_t T, int32_t* picks, float* logits,
                                        std::string& err) {
    const size_t ns = stages.size();
    const int64_t ch = chunk_for(T);
    const int64_t nc = (T + ch - 1) / ch;
    const bool want = picks != nullptr || logits != nullptr;
    const size_t width = xfer.size();
    if (pipe.size() != 2 * (ns - 1)) {
        for (float* p : pipe) gpu::free(p);
        pipe.assign(2 * (ns - 1), nullptr);
        for (float*& p : pipe)
            if (!(p = static_cast<float*>(gpu::alloc_host(width * 4)))) {
                err = std::string("nemochonk: the stages' pinned buffers: ") + gpu::last_error();
                return false;
            }
    }
    for (auto& st : stages) {   // a chunk a failed forward took ahead is not this forward's
        std::lock_guard<std::mutex> lk(st->ahead_mu);
        if (st->ahead_chunk >= 0) {
            set_current_device(st->dev);
            gpu::stream_sync(st->ps);
            st->ahead_chunk = -1;
        }
    }
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int64_t> done(ns, 0);   // the chunks stage i has finished
    bool failed = false;
    std::string first_err;
    auto run = [&](size_t i) {
        std::string e;
        for (int64_t c = 0; c < nc; ++c) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] {
                    return failed || ((i == 0 || done[i - 1] > c) && (i + 1 == ns || done[i + 1] >= c - 1));
                });
                if (failed) return;
            }
            const int64_t at = c * ch, n = std::min(ch, T - at);
            const bool end = c + 1 == nc;
            const float* in = i > 0 ? pipe[2 * (i - 1) + (size_t) (c % 2)] : nullptr;
            float* out = i + 1 < ns ? pipe[2 * i + (size_t) (c % 2)] : nullptr;
            bool ok = false;
            try {
                ok = stages[i]->chunk(tokens + at, in, out, n, i + 1 == ns && end && want ? 1 : 0, picks, logits, e, c);
                // the next stage takes this chunk in now if it is still busy with the one before
                if (ok && out != nullptr) stages[i + 1]->take_ahead(out, n, c);
            } catch (const std::exception& x) {
                e = std::string("nemochonk: forward: ") + x.what();
            }
            std::lock_guard<std::mutex> lk(mu);
            if (!ok) {
                if (!failed) first_err = e;
                failed = true;
            } else {
                done[i] = c + 1;
                progress_beat();   // the serve watchdog: a pipelined chunk is still moving
            }
            cv.notify_all();
            if (!ok) return;
        }
    };
    std::vector<std::thread> th;
    try {
        for (size_t i = 1; i < ns; ++i) th.emplace_back(run, i);
    } catch (const std::exception& e) {
        {
            std::lock_guard<std::mutex> lk(mu);
            failed = true;
            first_err = std::string("nemochonk: a stage's thread: ") + e.what();
        }
        cv.notify_all();
        for (auto& t : th) t.join();
        err = first_err;
        return false;
    }
    run(0);
    for (auto& t : th) t.join();
    if (failed) err = first_err;
    return !failed;
}

NemoChonk::NemoChonk() : p_(new Impl) {}
NemoChonk::~NemoChonk() = default;

bool NemoChonk::load(const GgufModel& m, const ModelSpec& s, const Options& opt, std::string& err) {
    try {
        p_->opt = opt;
        if (opt.slots < 1) { err = "nemochonk: slots must be at least 1"; return false; }
        p_->usage_rows = opt.usage ? s.n_moe_layers() : 0;
        const int64_t n = opt.layers > 0 ? std::min(opt.layers, s.n_layer) : s.n_layer;
        std::vector<int64_t> cut{0};
        for (int64_t c : opt.split)
            if (c > cut.back() && c < n) cut.push_back(c);
        cut.push_back(n);
        if (cut.size() - 1 != std::max<size_t>(opt.devices.size(), 1) && !opt.split.empty()) {
            err = "nemochonk: " + std::to_string(cut.size() - 1) + " layer ranges for " + std::to_string(opt.devices.size()) +
                  " GPUs (the split points must rise and lie inside the model)";
            return false;
        }
        const TensorModel main = TensorModel::from_gguf(m);
        TensorModel mtp_view;
        bool have_mtp = false;
        if (!opt.mtp.empty() && n == s.n_layer) {
            p_->mtp_model = std::make_unique<GgufModel>(GgufModel::open(opt.mtp));
            mtp_view = TensorModel::from_gguf(*p_->mtp_model);
            have_mtp = true;
        }
        for (size_t i = 0; i + 1 < cut.size(); ++i) {
            auto st = std::make_unique<NcStage>();
            const int dev = opt.devices.empty() ? 0 : opt.devices[i];
            if (!st->load(main, s, opt, cut[i], cut[i + 1], dev,
                          i + 2 == cut.size() && have_mtp ? &mtp_view : nullptr, err))
                return false;
            p_->stages.push_back(std::move(st));
        }
        p_->xfer.resize((size_t) (opt.chunk * s.n_embd * 3));
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: load: ") + e.what();
        return false;
    }
}

bool NemoChonk::load(const strata::artifact::NativeTensorStore& m, const ModelSpec& s, const Options& opt,
                     std::string& err) {
    try {
        p_->opt = opt;
        if (opt.slots < 1) { err = "nemochonk: slots must be at least 1"; return false; }
        p_->usage_rows = opt.usage ? s.n_moe_layers() : 0;
        const int64_t n = opt.layers > 0 ? std::min(opt.layers, s.n_layer) : s.n_layer;
        std::vector<int64_t> cut{0};
        for (int64_t c : opt.split)
            if (c > cut.back() && c < n) cut.push_back(c);
        cut.push_back(n);
        if (cut.size() - 1 != std::max<size_t>(opt.devices.size(), 1) && !opt.split.empty()) {
            err = "nemochonk: " + std::to_string(cut.size() - 1) + " layer ranges for " + std::to_string(opt.devices.size()) +
                  " GPUs (the split points must rise and lie inside the model)";
            return false;
        }
        const TensorModel main = TensorModel::from_native(m);
        TensorModel mtp_view;
        bool have_mtp = false;
        if (n == s.n_layer) {
            if (!opt.mtp.empty()) {
                p_->mtp_model = std::make_unique<GgufModel>(GgufModel::open(opt.mtp));
                mtp_view = TensorModel::from_gguf(*p_->mtp_model);
                have_mtp = true;
            } else if (m.find("blk." + std::to_string(s.n_layer) + ".nextn.eh_proj.weight") != nullptr) {
                mtp_view = main;   // the MTP layer (block 40) lives in the same native tensor store
                have_mtp = true;
            }
        }
        for (size_t i = 0; i + 1 < cut.size(); ++i) {
            auto st = std::make_unique<NcStage>();
            const int dev = opt.devices.empty() ? 0 : opt.devices[i];
            if (!st->load(main, s, opt, cut[i], cut[i + 1], dev,
                          i + 2 == cut.size() && have_mtp ? &mtp_view : nullptr, err))
                return false;
            p_->stages.push_back(std::move(st));
        }
        p_->xfer.resize((size_t) (opt.chunk * s.n_embd * 3));
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: load: ") + e.what();
        return false;
    }
}

bool NemoChonk::forward(const int32_t* tokens, int64_t T, float* logits, std::string& err) {
    return forward(tokens, T, false, nullptr, logits, false, err);
}

bool NemoChonk::forward(const int32_t* tokens, int64_t T, bool all_rows, int32_t* picks, float* logits, bool snap,
                        std::string& err) {
    try {
        const size_t ns = p_->stages.size();
        if (T < 1) return true;
        if ((all_rows || snap) && T > std::min(p_->opt.chunk, p_->opt.max_t)) {
            err = "nemochonk: a window of " + std::to_string(T) + " rows is wider than max_t";
            return false;
        }
        if (!p_->cow_before_mutation(-1, err)) return false;
        const bool want = picks != nullptr || logits != nullptr;
        for (auto& st : p_->stages) {
            st->snapping = snap;
            st->snap_valid = false;
        }
        const int64_t ch = p_->chunk_for(T);
        if (ns > 1 && !snap && !all_rows && T > ch && p_->pipelined)
            return p_->forward_pipelined(tokens, T, picks, logits, err);
        for (int64_t at = 0; at < T; at += ch) {
            const int64_t n = std::min(ch, T - at);
            const bool end = at + n == T;
            for (size_t i = 0; i < ns; ++i)
                if (!p_->stages[i]->chunk(tokens + at, i > 0 ? p_->xfer.data() : nullptr,
                                          i + 1 < ns ? p_->xfer.data() : nullptr, n,
                                          i + 1 == ns && end && want ? (all_rows ? n : 1) : 0, picks, logits, err))
                    return false;
            progress_at("nemochonk chunk", -1, at + n);   // the serve watchdog: a chunk is still moving
            progress_beat();
        }
        if (snap)
            for (auto& st : p_->stages) st->snap_valid = true;
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: forward: ") + e.what();
        return false;
    }
}

bool NemoChonk::rollback(int64_t pos0, int64_t keep, std::string& err) {
    for (const auto& st : p_->stages) {
        if (!st->snap_valid) { err = "nemochonk: rollback has no valid snapping window"; return false; }
        if (keep < 1 || pos0 + keep > st->pos) { err = "nemochonk: rollback out of the window"; return false; }
    }
    if (!p_->cow_before_mutation(-1, err)) return false;
    for (auto& st : p_->stages)
        if (!st->rollback(pos0, keep, err)) return false;
    return true;
}

void NemoChonk::set_sampler(const strata::kernels::SamplerParams& sp) { p_->last().sampler = sp; }

bool NemoChonk::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    NcStage& L = p_->last();
    if (!bias.empty() && (int64_t) bias.size() != L.n_vocab) {
        err = "nemochonk: logit bias length mismatch";
        return false;
    }
    if (!p_->cow_before_mutation(-1, err)) return false;
    set_current_device(L.dev);
    NcStage::SlotSave* ss = L.cow ? &L.slot_save[(size_t) L.cur_slot] : nullptr;
    if (bias.empty()) {
        L.d_bias = nullptr;
        if (ss != nullptr) {
            ss->buffers->d_bias = nullptr;   // bias_allocation and its allocation record stay retained
            ss->d_bias = nullptr;
        }
        return true;
    }
    if (L.d_bias == nullptr) {
        if (ss != nullptr && ss->buffers->bias_allocation != nullptr) {
            L.d_bias = static_cast<float*>(ss->buffers->bias_allocation);
        } else {
            if (!(L.d_bias = L.dalloc<float>(L.n_vocab, err))) return false;
            if (!L.adopt_current_allocation(L.d_bias, (size_t) L.n_vocab * sizeof(float), err)) return false;
            if (ss != nullptr) ss->buffers->bias_allocation = L.d_bias;
        }
    }
    if (ss != nullptr) {
        ss->buffers->d_bias = L.d_bias;
        ss->buffers->bias_allocation = L.d_bias;
        ss->d_bias = L.d_bias;
    }
    return L.put(L.d_bias, bias.data(), bias.size() * sizeof(float), err);
}

bool NemoChonk::set_allowed(const uint32_t* rows, int T, std::string& err) {
    NcStage& L = p_->last();
    if (!p_->cow_before_mutation(-1, err)) return false;
    set_current_device(L.dev);
    NcStage::SlotSave* ss = L.cow ? &L.slot_save[(size_t) L.cur_slot] : nullptr;
    if (rows == nullptr || T <= 0) {
        L.d_allowed = nullptr;
        L.allowed_rows = 0;
        if (ss != nullptr) {
            ss->buffers->d_allowed = nullptr;   // allowed_allocation and its allocation record stay retained
            ss->d_allowed = nullptr;
            ss->allowed_rows = 0;
        }
        return true;
    }
    const size_t words = (size_t) ((L.n_vocab + 31) / 32);
    const int cap = std::min<int>(T, (int) L.opt.max_t);
    static_assert(sizeof(uint32_t) == 4);
    const size_t bytes = (size_t) L.opt.max_t * words * sizeof(uint32_t);
    if (L.d_allowed == nullptr) {
        if (ss != nullptr && ss->buffers->allowed_allocation != nullptr) {
            L.d_allowed = static_cast<uint32_t*>(ss->buffers->allowed_allocation);
        } else {
            if (!(L.d_allowed = L.dalloc<uint32_t>(L.opt.max_t * (int64_t) words, err))) return false;
            if (!L.adopt_current_allocation(L.d_allowed, bytes, err)) return false;
            if (ss != nullptr) ss->buffers->allowed_allocation = L.d_allowed;
        }
    }
    if (ss != nullptr) {
        ss->buffers->d_allowed = L.d_allowed;
        ss->buffers->allowed_allocation = L.d_allowed;
        ss->d_allowed = L.d_allowed;
    }
    if (!L.put(L.d_allowed, rows, (size_t) cap * words * sizeof(uint32_t), err)) return false;
    L.allowed_rows = cap;
    if (ss != nullptr) ss->allowed_rows = cap;
    return true;
}

void NemoChonk::set_history(const int32_t* tokens, int n) {
    NcStage& L = p_->last();
    if (tokens == nullptr || n <= 0) L.history.clear();
    else L.history.assign(tokens, tokens + n);
}

bool NemoChonk::has_mtp() const { return !p_->stages.empty() && p_->stages.back()->mtp; }

bool NemoChonk::draft(int32_t tok, int n, std::vector<int32_t>& out, std::string& err) {
    try {
        if (!p_->cow_before_mutation(-1, err)) return false;
        return p_->last().draft(tok, n, out, err);
    } catch (const std::exception& e) {
        err = std::string("nemochonk: draft: ") + e.what();
        return false;
    }
}

uint64_t NemoChonk::mtp_sel_reused() const { return p_->stages.empty() ? 0 : p_->last().sel_reused; }

bool NemoChonk::usage_counts(std::vector<double>& heat, std::string& err) const {
    if (p_ == nullptr || p_->usage_rows <= 0 || p_->stages.empty()) {
        err = "nemochonk: the routing histogram was not asked for (Options::usage)";
        return false;
    }
    const int64_t rows = p_->usage_rows, E = p_->stages.front()->E;
    if (E <= 0) { err = "nemochonk: no expert layer to count"; return false; }
    heat.assign((size_t) (rows * E), 0.0);
    std::vector<int32_t> host((size_t) (rows * E));
    for (const auto& st : p_->stages) {
        if (st->usage_hist == nullptr) continue;
        set_current_device(st->dev);   // the histogram lives on the stage's own device
        if (!gpu::copy(host.data(), st->usage_hist, host.size() * sizeof(int32_t))) {
            err = std::string("nemochonk: the routing counts: ") + gpu::last_error();
            return false;
        }
        for (size_t i = 0; i < host.size(); ++i) heat[i] += (double) std::max(host[i], 0);
    }
    return true;
}

bool NemoChonk::save(int64_t tokens, std::vector<std::vector<uint8_t>>& parts, std::vector<uint8_t>& typesize,
                     std::string& err) {
    if (p_->stages.empty()) { err = "nemochonk: not loaded"; return false; }
    if (tokens != pos()) { err = "nemochonk: a snapshot is of the sequence's whole length only"; return false; }
    parts.clear();
    typesize.clear();
    parts.emplace_back();   // the v2 header is filled after the device-part count is known
    typesize.push_back(0);
    for (auto& st : p_->stages) {
        set_current_device(st->dev);
        if (!gpu::stream_sync(st->cs)) { err = std::string("nemochonk: save: ") + gpu::last_error(); return false; }
        const bool ok = st->each_part(tokens, [&](void* d, size_t b, int ts) {
            parts.emplace_back(b);
            typesize.push_back((uint8_t) ts);
            return b == 0 || gpu::copy(parts.back().data(), d, b);
        });
        if (!ok) { err = std::string("nemochonk: save: ") + gpu::last_error(); return false; }
    }
    NcStage& L = p_->last();
    nc_snapshot::Meta meta;
    meta.tokens = tokens;
    meta.mtp_done = L.mtp_done;
    meta.pend_ok = L.pend_ok ? 1 : 0;
    meta.slot = L.cur_slot;
    meta.slots = L.n_slots;
    meta.stages = (int32_t) p_->stages.size();
    meta.vocab = (uint64_t) L.n_vocab;
    meta.max_t = (int32_t) L.opt.max_t;
    meta.mtp = L.mtp;
    meta.kv_int8 = L.opt.kv_int8;
    meta.history_bytes = L.history.size() * sizeof(int32_t);
    meta.bias_bytes = L.d_bias != nullptr ? (size_t) L.n_vocab * sizeof(float) : 0;
    const size_t words = (size_t) ((L.n_vocab + 31) / 32);
    meta.allowed_rows = L.d_allowed != nullptr ? (uint32_t) L.allowed_rows : 0;
    meta.allowed_words = meta.allowed_rows != 0 ? (uint32_t) words : 0;

    parts.push_back(nc_snapshot::sampler_part(L.sampler));
    typesize.push_back(0);
    nc_snapshot::Writer history;
    for (int32_t token : L.history) history.i32(token);
    parts.push_back(history.take());
    typesize.push_back(0);
    parts.emplace_back((size_t) meta.bias_bytes);
    typesize.push_back(4);
    if (meta.bias_bytes != 0 && !gpu::copy(parts.back().data(), L.d_bias, (size_t) meta.bias_bytes)) {
        err = std::string("nemochonk: save bias: ") + gpu::last_error();
        return false;
    }
    const size_t allowed_bytes = (size_t) meta.allowed_rows * (size_t) meta.allowed_words * sizeof(uint32_t);
    parts.emplace_back(allowed_bytes);
    typesize.push_back(0);
    if (allowed_bytes != 0 && !gpu::copy(parts.back().data(), L.d_allowed, allowed_bytes)) {
        err = std::string("nemochonk: save allowed: ") + gpu::last_error();
        return false;
    }
    meta.device_parts = (int32_t) (parts.size() - 1);
    parts[0] = nc_snapshot::meta_part(meta);
    return true;
}

bool NemoChonk::restore(int64_t tokens, const std::vector<std::vector<uint8_t>>& parts, std::string& err,
                        size_t trailing_parts, bool allow_any_slot) {
    if (parts.empty() || p_->stages.empty() || trailing_parts > 1) {
        err = "nemochonk: not a NemoChonk snapshot";
        return false;
    }
    NcStage& L = p_->last();
    nc_snapshot::Meta meta;
    int64_t legacy[3] = {};
    const bool v2 = parts[0].size() != nc_snapshot::kLegacyMetaBytes;
    if (v2) {
        if (!nc_snapshot::read_meta_part(parts[0], meta)) {
            err = "nemochonk: bad v2 snapshot header";
            return false;
        }
        if (meta.recurrent_only) {
            err = "nemochonk: recurrent-only checkpoint cannot replace full KV state";
            return false;
        }
        if (meta.kv_int8 != L.opt.kv_int8) {
            err = "nemochonk: the snapshot's KV format differs";
            return false;
        }
    } else if (!nc_snapshot::read_legacy_meta_part(parts[0], legacy) || trailing_parts != 0) {
        err = "nemochonk: bad legacy snapshot header";
        return false;
    } else if (L.opt.kv_int8) {
        err = "nemochonk: the snapshot's KV format differs";
        return false;
    }
    const int64_t state_tokens = v2 ? meta.tokens : legacy[0];
    const int64_t mtp_done = v2 ? meta.mtp_done : legacy[1];
    const bool pend_ok = v2 ? meta.pend_ok != 0 : legacy[2] != 0;
    if ((tokens >= 0 && state_tokens != tokens) || state_tokens < 0 || state_tokens > L.opt.cells) {
        err = "nemochonk: the snapshot's length differs";
        return false;
    }
    if (v2 && (meta.pend_ok < 0 || meta.pend_ok > 1 || meta.mtp_done < 0 || meta.mtp_done > state_tokens ||
               (meta.pend_ok == 0 && meta.mtp_done != 0))) {
        err = "nemochonk: the snapshot's MTP position is invalid";
        return false;
    }
    const bool slot_mismatch = allow_any_slot ? (meta.slot < 0 || meta.slot >= meta.slots)
                                              : (meta.slot != L.cur_slot || meta.slots != L.n_slots);
    if (v2 && (slot_mismatch || meta.stages != (int32_t) p_->stages.size() ||
               meta.vocab != (uint64_t) L.n_vocab || meta.max_t != (int32_t) L.opt.max_t || meta.mtp != L.mtp)) {
        err = "nemochonk: the snapshot's slot or model shape differs";
        return false;
    }

    size_t legacy_parts = 0;
    for (auto& st : p_->stages) {
        const bool ok = st->each_part(state_tokens, [&](void*, size_t b, int) {
            const size_t index = 1 + legacy_parts;
            if (index >= parts.size() || parts[index].size() != b) return false;
            ++legacy_parts;
            return true;
        });
        if (!ok) {
            err = "nemochonk: the snapshot does not fit this model's state";
            return false;
        }
    }
    const size_t device_parts = legacy_parts + (v2 ? 4 : 0);
    if ((v2 && meta.device_parts != (int32_t) device_parts) || parts.size() != 1 + device_parts + trailing_parts) {
        err = "nemochonk: the snapshot's part count differs";
        return false;
    }

    strata::kernels::SamplerParams sampler;
    std::vector<int32_t> history;
    std::vector<float> bias;
    std::vector<uint32_t> allowed;
    if (v2) {
        const size_t tail = 1 + legacy_parts;
        if (!nc_snapshot::read_sampler_part(parts[tail], sampler) ||
            meta.history_bytes != parts[tail + 1].size() || meta.history_bytes % sizeof(int32_t) != 0 ||
            meta.bias_bytes != parts[tail + 2].size() ||
            (meta.bias_bytes != 0 && meta.bias_bytes != (uint64_t) L.n_vocab * sizeof(float))) {
            err = "nemochonk: bad sampler, history, or bias part";
            return false;
        }
        nc_snapshot::Reader history_reader(parts[tail + 1]);
        while (history_reader.remaining() != 0) {
            int32_t token = 0;
            if (!history_reader.i32(token)) {
                err = "nemochonk: truncated history part";
                return false;
            }
            history.push_back(token);
        }
        bias.resize((size_t) meta.bias_bytes / sizeof(float));
        nc_snapshot::Reader bias_reader(parts[tail + 2]);
        for (float& value : bias)
            if (!bias_reader.f32(value)) {
                err = "nemochonk: truncated bias part";
                return false;
            }
        const size_t words = (size_t) ((L.n_vocab + 31) / 32);
        const size_t allowed_bytes = (size_t) meta.allowed_rows * (size_t) meta.allowed_words * sizeof(uint32_t);
        if (meta.allowed_rows > (uint32_t) L.opt.max_t ||
            (meta.allowed_rows == 0 && (meta.allowed_words != 0 || allowed_bytes != 0)) ||
            (meta.allowed_rows != 0 && meta.allowed_words != words) || allowed_bytes != parts[tail + 3].size()) {
            err = "nemochonk: bad allowed-mask geometry";
            return false;
        }
        allowed.resize(allowed_bytes / sizeof(uint32_t));
        nc_snapshot::Reader allowed_reader(parts[tail + 3]);
        for (uint32_t& value : allowed)
            if (!allowed_reader.u32(value)) {
                err = "nemochonk: truncated allowed-mask part";
                return false;
            }
    }

    if (!p_->cow_before_mutation(-1, err)) return false;
    size_t at = 1;
    for (auto& st : p_->stages) {
        set_current_device(st->dev);
        const bool ok = st->each_part(state_tokens, [&](void* d, size_t b, int) {
            const bool r = b == 0 || gpu::copy(d, parts[at].data(), b);
            ++at;
            return r;
        });
        if (!ok) {
            err = "nemochonk: the snapshot does not fit this model's state";
            return false;
        }
        st->pos = state_tokens;
        st->snap_valid = false;
    }
    L.mtp_done = mtp_done;
    L.pend_ok = pend_ok;
    if (v2) {
        L.sampler = sampler;
        L.history = std::move(history);
        if (!set_logit_bias(bias, err) ||
            !set_allowed(allowed.empty() ? nullptr : allowed.data(), (int) meta.allowed_rows, err))
            return false;
    }
    return true;
}

bool NemoChonk::save_recurrent(int64_t tokens, std::vector<std::vector<uint8_t>>& parts,
                               std::vector<uint8_t>& typesize, std::string& err) {
    if (p_->stages.empty()) { err = "nemochonk: not loaded"; return false; }
    if (tokens != pos()) { err = "nemochonk: a recurrent checkpoint is of the sequence's current position only"; return false; }
    parts.clear();
    typesize.clear();
    parts.emplace_back();
    typesize.push_back(0);
    for (auto& st : p_->stages) {
        set_current_device(st->dev);
        if (!gpu::stream_sync(st->cs)) { err = std::string("nemochonk: save_recurrent: ") + gpu::last_error(); return false; }
        const bool ok = st->each_recurrent_part([&](void* d, size_t b, int ts) {
            parts.emplace_back(b);
            typesize.push_back((uint8_t) ts);
            return b == 0 || gpu::copy(parts.back().data(), d, b);
        });
        if (!ok) { err = std::string("nemochonk: save_recurrent: ") + gpu::last_error(); return false; }
    }
    NcStage& L = p_->last();
    nc_snapshot::Meta meta;
    meta.tokens = tokens;
    meta.mtp_done = L.pend_ok ? std::min<int64_t>(L.mtp_done, std::max<int64_t>(0, tokens - 1)) : 0;
    meta.pend_ok = L.pend_ok ? 1 : 0;
    meta.slot = L.cur_slot;
    meta.slots = L.n_slots;
    meta.stages = (int32_t) p_->stages.size();
    meta.vocab = (uint64_t) L.n_vocab;
    meta.max_t = (int32_t) L.opt.max_t;
    meta.mtp = L.mtp;
    meta.recurrent_only = true;
    meta.kv_int8 = L.opt.kv_int8;
    meta.history_bytes = 0;
    meta.bias_bytes = 0;
    meta.allowed_rows = 0;
    meta.allowed_words = 0;
    meta.device_parts = (int32_t) (parts.size() - 1);
    parts[0] = nc_snapshot::meta_part(meta);
    return true;
}

bool NemoChonk::restore_recurrent(int64_t tokens, const std::vector<std::vector<uint8_t>>& parts, std::string& err,
                                  size_t trailing_parts) {
    if (parts.empty() || p_->stages.empty() || trailing_parts > 1) {
        err = "nemochonk: not a NemoChonk recurrent checkpoint";
        return false;
    }
    NcStage& L = p_->last();
    nc_snapshot::Meta meta;
    if (parts[0].size() == nc_snapshot::kLegacyMetaBytes || !nc_snapshot::read_meta_part(parts[0], meta)) {
        return restore(tokens, parts, err, trailing_parts, true);
    }
    if (!meta.recurrent_only) {
        return restore(tokens, parts, err, trailing_parts, true);
    }
    if ((tokens >= 0 && meta.tokens != tokens) || meta.tokens < 0 || meta.tokens > L.opt.cells) {
        err = "nemochonk: the recurrent checkpoint's length differs";
        return false;
    }
    if (meta.tokens > pos()) {
        err = "nemochonk: recurrent checkpoint length (" + std::to_string((long long) meta.tokens) +
              ") exceeds live KV position (" + std::to_string((long long) pos()) + ")";
        return false;
    }
    if (meta.pend_ok < 0 || meta.pend_ok > 1 || meta.mtp_done < 0 || meta.mtp_done > meta.tokens ||
        (meta.pend_ok == 0 && meta.mtp_done != 0)) {
        err = "nemochonk: the recurrent checkpoint's MTP position is invalid";
        return false;
    }
    if (meta.stages != (int32_t) p_->stages.size() || meta.vocab != (uint64_t) L.n_vocab ||
        meta.max_t != (int32_t) L.opt.max_t || meta.mtp != L.mtp) {
        err = "nemochonk: the recurrent checkpoint's model shape differs";
        return false;
    }
    size_t rec_parts = 0;
    for (auto& st : p_->stages) {
        const bool ok = st->each_recurrent_part([&](void*, size_t b, int) {
            const size_t index = 1 + rec_parts;
            if (index >= parts.size() || parts[index].size() != b) return false;
            ++rec_parts;
            return true;
        });
        if (!ok) {
            err = "nemochonk: the recurrent checkpoint does not fit this model's state";
            return false;
        }
    }
    if (meta.device_parts != (int32_t) rec_parts || parts.size() != 1 + rec_parts + trailing_parts) {
        err = "nemochonk: the recurrent checkpoint's part count differs";
        return false;
    }
    if (!p_->cow_before_mutation(-1, err)) return false;
    size_t at = 1;
    for (auto& st : p_->stages) {
        set_current_device(st->dev);
        const bool ok = st->each_recurrent_part([&](void* d, size_t b, int) {
            const bool r = b == 0 || gpu::copy(d, parts[at].data(), b);
            ++at;
            return r;
        });
        if (!ok) {
            err = "nemochonk: restoring recurrent checkpoint failed";
            return false;
        }
        st->pos = meta.tokens;
        st->snap_valid = false;
    }
    L.pend_ok = meta.pend_ok != 0;
    L.mtp_done = L.pend_ok ? std::min<int64_t>(meta.mtp_done, std::max<int64_t>(0, meta.tokens - 1)) : 0;
    return true;
}

void NemoChonk::prepare_prompt_resume() {
    if (p_->stages.empty()) return;
    NcStage& L = p_->last();
    if (L.mtp && L.pend_ok && L.pos > 0) {
        L.mtp_done = std::min<int64_t>(L.mtp_done, L.pos - 1);
    }
}

bool NemoChonk::vision_borrow(const std::vector<uint64_t>& block_sizes,
                              std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, void*& out_stream,
                              std::string& err) {
    out_spans.clear();
    out_stream = nullptr;
    if (p_->stages.empty()) {
        err = "no_room: NemoChonk is not loaded";
        return false;
    }
    if (p_->vision_temp_buf != nullptr || !p_->vision_backups.empty()) {
        err = "nemochonk: vision loan already active";
        return false;
    }
    uint64_t total_need = 0;
    for (const uint64_t b : block_sizes) total_need += (b + 255u) & ~uint64_t(255u);
    if (total_need == 0) {
        err = "nemochonk: vision borrow empty block list";
        return false;
    }
    NcStage& st0 = *p_->stages.front();
    set_current_device(st0.dev);
    if (!gpu::stream_sync(st0.cs) || (st0.ps != nullptr && !gpu::stream_sync(st0.ps))) {
        err = std::string("nemochonk: vision borrow sync failed: ") + gpu::last_error();
        return false;
    }
    // Fast path: use free VRAM on stage 0 when available (e.g., NC_SPILL or large-VRAM card).
    size_t free_b = 0, total_b = 0;
    if (gpu::mem_info(&free_b, &total_b)) {
        const uint64_t reserve = 256ull << 20;
        if (total_need <= max_alloc_bytes() && (uint64_t) free_b > reserve &&
            total_need <= (uint64_t) free_b - reserve) {
            void* tmp = nullptr;
            if (gpu::alloc_device(&tmp, (size_t) total_need)) {
                p_->vision_temp_buf = tmp;
                out_spans.emplace_back(static_cast<uint8_t*>(tmp), total_need);
                out_stream = st0.cs;
                return true;
            }
        }
    }
    // Device-resident lending path: temporarily back up the minimum set of stage-0 device-resident routed expert
    // allocations to host RAM, lend their GPU spans for the vision pass, and restore them on vision_return().
    // Works on both all-VRAM and partial-spill layouts (host-resident spilled layers are skipped below).
    std::vector<std::pair<uint8_t*, uint64_t>> candidates;
    for (const Layer& b : st0.layers) {
        if (!b.routes || b.up_exps == nullptr) continue;
        if (gpu::is_host_usm(b.up_exps)) continue;
        const auto* up_ptr = static_cast<const uint8_t*>(b.up_exps);
        const uint64_t up_total = (uint64_t) st0.E * (uint64_t) (b.native ? b.nl.bytes : b.up_bytes);
        if (up_total > 0) candidates.emplace_back(const_cast<uint8_t*>(up_ptr), up_total);
        if (!b.native && b.dn_exps != nullptr && !gpu::is_host_usm(b.dn_exps)) {
            const auto* dn_ptr = static_cast<const uint8_t*>(b.dn_exps);
            const bool inside_up = dn_ptr >= up_ptr && dn_ptr < up_ptr + up_total;
            const uint64_t dn_total = (uint64_t) st0.E * (uint64_t) b.dn_bytes;
            if (!inside_up && dn_total > 0) candidates.emplace_back(const_cast<uint8_t*>(dn_ptr), dn_total);
        }
    }
    std::vector<std::pair<uint8_t*, uint64_t>> chosen;
    std::vector<ArenaBlockPlacement> placed;
    bool fits = false;
    uint64_t chosen_bytes = 0;
    for (const auto& cand : candidates) {
        chosen.push_back(cand);
        chosen_bytes += cand.second;
        if (pack_arena_blocks(chosen, block_sizes, placed, 256)) {
            fits = true;
            break;
        }
    }
    if (!fits) {
        err = "no_room: NemoChonk stage 0 cannot lend enough VRAM for dynamic vision (" +
              std::to_string((unsigned long long) ((total_need + (1ull << 20) - 1) >> 20)) + " MiB needed)";
        return false;
    }
    const auto avail = available_host_bytes();
    const uint64_t host_reserve = 512ull << 20;
    if (!avail || *avail <= chosen_bytes + host_reserve) {
        err = "no_room: host RAM too low to back up borrowed NemoChonk experts for dynamic vision (" +
              std::to_string((unsigned long long) ((chosen_bytes + (1ull << 20) - 1) >> 20)) + " MiB needed)";
        return false;
    }
    p_->vision_backups.reserve(chosen.size());
    for (const auto& sp : chosen) {
        Impl::VisionBackup bk;
        bk.dev = sp.first;
        try {
            bk.host.resize((size_t) sp.second);
        } catch (const std::bad_alloc&) {
            p_->vision_backups.clear();
            err = "no_room: failed to allocate host backup for NemoChonk dynamic vision loan";
            return false;
        }
        for (uint64_t at = 0; at < sp.second; at += NcStage::kStaging) {
            const size_t len = (size_t) std::min<uint64_t>(NcStage::kStaging, sp.second - at);
            if (!gpu::copy_async(st0.staging, sp.first + at, len, st0.cs, "nemochonk vision backup") ||
                !gpu::stream_sync(st0.cs)) {
                p_->vision_backups.clear();
                err = std::string("nemochonk: vision backup failed: ") + gpu::last_error();
                return false;
            }
            std::memcpy(bk.host.data() + at, st0.staging, len);
        }
        p_->vision_backups.push_back(std::move(bk));
        progress_beat();
    }
    out_spans = std::move(chosen);
    out_stream = st0.cs;
    return true;
}

bool NemoChonk::vision_return(std::string& err) {
    if (p_->stages.empty()) return true;
    NcStage& st0 = *p_->stages.front();
    set_current_device(st0.dev);
    if (p_->vision_temp_buf != nullptr) {
        (void) gpu::stream_sync(st0.cs);
        gpu::free(p_->vision_temp_buf);
        p_->vision_temp_buf = nullptr;
    }
    if (p_->vision_backups.empty()) return true;
    if (!gpu::stream_sync(st0.cs)) {
        err = std::string("nemochonk: vision return sync failed: ") + gpu::last_error();
        return false;
    }
    bool ok = true;
    for (const auto& bk : p_->vision_backups) {
        if (!st0.put(bk.dev, bk.host.data(), bk.host.size(), err)) {
            ok = false;
            break;
        }
        progress_beat();
    }
    p_->vision_backups.clear();
    if (ok && !gpu::stream_sync(st0.cs)) {
        err = std::string("nemochonk: vision return final sync failed: ") + gpu::last_error();
        ok = false;
    }
    return ok;
}

bool NemoChonk::capture_checkpoint(CheckpointHandle& out, std::string& err) {
    try {
        if (p_->stages.empty()) {
            err = "nemochonk: not loaded";
            return false;
        }
        if (!p_->stages.front()->cow) {
            err = "nemochonk: COW checkpoints require NC_COW=1 before load";
            return false;
        }
        const NcStage& L = p_->last();
        if (L.sampler.edt) {
            err = "nemochonk: COW checkpoints do not include EDT state";
            return false;
        }
        for (const auto& st : p_->stages) {
            if (!st->cow || st->cur_slot != L.cur_slot || st->pos != L.pos ||
                st->slot_save.size() != (size_t) st->n_slots ||
                st->slot_save[(size_t) st->cur_slot].buffers == nullptr) {
                err = "nemochonk: COW capture needs one consistent, COW-enabled selected slot";
                return false;
            }
            set_current_device(st->dev);
            if (!gpu::stream_sync(st->cs) || (st->ps != nullptr && !gpu::stream_sync(st->ps))) {
                err = std::string("nemochonk: COW capture sync: ") + gpu::last_error();
                return false;
            }
        }
        auto handle = std::make_shared<CheckpointHandle::Impl>();
        handle->model_id = p_->id;
        handle->epoch = p_->cow_epoch;
        handle->slot = L.cur_slot;
        handle->slots = L.n_slots;
        handle->max_t = (int) L.opt.max_t;
        handle->tokens = L.pos;
        handle->cells = L.opt.cells;
        handle->vocab = L.n_vocab;
        handle->mtp = L.mtp;
        for (const auto& st : p_->stages) {
            CheckpointHandle::Impl::Stage state;
            state.buffers = st->slot_save[(size_t) st->cur_slot].buffers;
            if (!st->validate_cow_owner(state.buffers, err)) return false;
            state.pos = st->pos;
            state.history = st->history;
            state.sampler = st->sampler;
            state.sampler.logit_bias = nullptr;
            state.sampler.allowed = nullptr;
            state.allowed_rows = st->allowed_rows;
            state.pend_ok = st->pend_ok;
            state.mtp_done = st->mtp_done;
            handle->device_bytes += state.buffers->bytes;
            handle->stages.push_back(std::move(state));
        }
        p_->cow_handles.erase(std::remove_if(p_->cow_handles.begin(), p_->cow_handles.end(),
                                             [](const auto& weak) { return weak.expired(); }),
                              p_->cow_handles.end());
        p_->cow_handles.push_back(handle);
        out.p_ = std::move(handle);
        ++p_->cow_stats.captures;
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: COW capture: ") + e.what();
        return false;
    }
}

bool NemoChonk::restore_checkpoint(const CheckpointHandle& handle, std::string& err) {
    try {
        if (p_->stages.empty() || !p_->stages.front()->cow) {
            err = "nemochonk: COW checkpoints require NC_COW=1 before load";
            return false;
        }
        const auto saved = handle.p_;
        if (saved == nullptr || !saved->valid || saved->model_id != p_->id || saved->epoch != p_->cow_epoch) {
            err = "nemochonk: the COW checkpoint is invalid for this model generation";
            return false;
        }
        if (p_->stages.empty() || saved->stages.size() != p_->stages.size()) {
            err = "nemochonk: the COW checkpoint's stage count differs";
            return false;
        }
        const NcStage& L = p_->last();
        if (saved->slot != L.cur_slot || saved->slots != L.n_slots || saved->cells != L.opt.cells ||
            saved->vocab != L.n_vocab || saved->max_t != (int) L.opt.max_t || saved->mtp != L.mtp ||
            saved->tokens < 0 || saved->tokens > L.opt.cells) {
            err = "nemochonk: the COW checkpoint's slot or model shape differs";
            return false;
        }
        std::vector<Impl::PreparedCow> prepared(p_->stages.size());
        std::vector<std::shared_ptr<NcStage::SlotBuffers>> replaced;   // no owner destruction during the stage commit
        replaced.reserve(p_->stages.size());
        for (size_t i = 0; i < p_->stages.size(); ++i) {
            NcStage& st = *p_->stages[i];
            const auto& state = saved->stages[i];
            if (st.cur_slot != saved->slot) {
                err = "nemochonk: the COW checkpoint's selected slot differs";
                return false;
            }
            if (state.pos != saved->tokens) {
                err = "nemochonk: the COW checkpoint's position metadata differs";
                return false;
            }
            if (!st.validate_cow_owner(state.buffers, err)) return false;
            set_current_device(st.dev);
            if (!gpu::stream_sync(st.cs) || (st.ps != nullptr && !gpu::stream_sync(st.ps))) {
                err = std::string("nemochonk: COW restore sync: ") + gpu::last_error();
                return false;
            }
            Impl::PreparedCow& p = prepared[i];
            p.owner = state.buffers;
            p.save.buffers = p.owner;
            p.save.pos = state.pos;
            p.save.history = state.history;
            p.save.sampler = state.sampler;
            p.save.sampler.logit_bias = nullptr;
            p.save.sampler.allowed = nullptr;
            p.save.allowed_rows = state.allowed_rows;
            p.save.pend_ok = state.pend_ok;
            p.save.mtp_done = state.mtp_done;
            p.save.snap_valid = false;
            NcStage::prepare_aliases(*p.owner, p.save);
            NcStage::copy_metadata(p.save, p.active);
            NcStage::prepare_aliases(*p.owner, p.active);
            st.register_owner(p.owner);
        }
        // All host copies and registrations are done; this commit cannot throw or free an owner mid-swap.
        for (size_t i = 0; i < p_->stages.size(); ++i) {
            NcStage& st = *p_->stages[i];
            Impl::PreparedCow& p = prepared[i];
            NcStage::SlotSave& ss = st.slot_save[(size_t) st.cur_slot];
            replaced.push_back(std::move(ss.buffers));
            ss = std::move(p.save);
            st.commit_active(p.active);
            st.snapping = false;
        }
        ++p_->cow_stats.restores;
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: COW restore: ") + e.what();
        return false;
    }
}

bool NemoChonk::CheckpointHandle::valid() const { return p_ != nullptr && p_->valid; }
void NemoChonk::invalidate_checkpoints() { p_->invalidate_cow(); }
NemoChonk::CowStats NemoChonk::cow_stats() const { return p_->cow_stats; }
int NemoChonk::checkpoint_slot(const CheckpointHandle& handle) const {
    return handle.p_ != nullptr && handle.p_->valid ? handle.p_->slot : -1;
}
int64_t NemoChonk::checkpoint_tokens(const CheckpointHandle& handle) const {
    return handle.p_ != nullptr && handle.p_->valid ? handle.p_->tokens : -1;
}
size_t NemoChonk::checkpoint_device_bytes(const CheckpointHandle& handle) const {
    return handle.p_ != nullptr && handle.p_->valid ? handle.p_->device_bytes : 0;
}
std::vector<std::pair<int, size_t>> NemoChonk::checkpoint_device_bytes_by_device(
    const CheckpointHandle& handle) const {
    std::vector<std::pair<int, size_t>> out;
    if (handle.p_ == nullptr || !handle.p_->valid) return out;
    for (const auto& state : handle.p_->stages) {
        const int dev = state.buffers->dev;
        const auto it = std::find_if(out.begin(), out.end(), [dev](const auto& entry) { return entry.first == dev; });
        if (it == out.end())
            out.emplace_back(dev, state.buffers->bytes);
        else
            it->second += state.buffers->bytes;
    }
    return out;
}
bool NemoChonk::checkpoint_sampler(const CheckpointHandle& handle, strata::kernels::SamplerParams& out) const {
    if (handle.p_ == nullptr || !handle.p_->valid || handle.p_->stages.empty()) return false;
    out = handle.p_->stages.back().sampler;
    out.logit_bias = nullptr;
    out.allowed = nullptr;
    return true;
}

NemoChonk::StateBytes NemoChonk::state_bytes_by_category(int64_t tokens) const {
    StateBytes total;
    if (p_->stages.empty()) return total;
    total.meta = nc_snapshot::kMetaBytes;
    for (const auto& st : p_->stages) {
        const StateBytes b = st->state_bytes_by_category(tokens);
        total.recurrent += b.recurrent;
        total.conv_history += b.conv_history;
        total.kv += b.kv;
        total.indexer += b.indexer;
        total.mtp_kv += b.mtp_kv;
        total.mtp_indexer += b.mtp_indexer;
        total.mtp_pending += b.mtp_pending;
    }
    const NcStage& L = p_->last();
    total.sampler = nc_snapshot::kSamplerBytes;
    total.history = L.history.size() * sizeof(int32_t);
    total.bias = L.d_bias != nullptr ? (size_t) L.n_vocab * sizeof(float) : 0;
    total.allowed = L.d_allowed != nullptr ? (size_t) L.allowed_rows * (size_t) ((L.n_vocab + 31) / 32) * sizeof(uint32_t) : 0;
    total.total = total.sum();
    return total;
}

size_t NemoChonk::state_bytes(int64_t tokens) const { return state_bytes_by_category(tokens).total; }

bool NemoChonk::embed(int32_t tok, float* dst) const {
    if (p_->stages.empty()) return false;
    const NcStage& F = *p_->stages.front();
    if (tok < 0 || tok >= F.n_vocab) return false;
    to_float(F.embd_type, F.embd + (size_t) tok * F.embd_row, dst, F.N);
    return true;
}

void NemoChonk::set_embeddings(const std::vector<const float*>* rows) {
    for (auto& st : p_->stages) st->emb_rows = rows;
}

bool NemoChonk::reset(std::string& err) {
    if (!p_->cow_before_mutation(-1, err)) return false;
    for (auto& st : p_->stages)
        if (!st->reset(err)) return false;
    return true;
}

bool NemoChonk::nonfinite_logits() const {
    if (p_->stages.empty()) return false;
    const NcStage& L = p_->last();
    return L.h_nonfinite != nullptr && *L.h_nonfinite != 0;
}

bool NemoChonk::clear_nonfinite(std::string& err) {
    if (p_->stages.empty()) return true;
    NcStage& L = p_->last();
    if (L.h_nonfinite != nullptr) *L.h_nonfinite = 0;
    if (L.d_nonfinite != nullptr) {
        set_current_device(L.dev);
        if (!gpu::memset_async(L.d_nonfinite, 0, sizeof(uint32_t), L.cs) || !gpu::stream_sync(L.cs)) {
            err = std::string("nemochonk: clear nonfinite: ") + gpu::last_error();
            return false;
        }
    }
    return true;
}
int NemoChonk::slot_count() const { return p_->stages.empty() ? 0 : p_->opt.slots; }
int NemoChonk::slot() const { return p_->stages.empty() ? 0 : p_->stages[0]->cur_slot; }
bool NemoChonk::select_slot(int slot, std::string& err) {
    if (p_->stages.empty()) { err = "nemochonk: not loaded"; return false; }
    for (auto& st : p_->stages)
        if (!st->select_slot(slot, err)) return false;
    return true;
}
int64_t NemoChonk::pos() const { return p_->stages.empty() ? 0 : p_->stages[0]->pos; }
int64_t NemoChonk::vocab() const { return p_->stages.empty() ? 0 : p_->stages[0]->n_vocab; }
uint64_t NemoChonk::device_bytes() const {
    uint64_t b = 0;
    for (const auto& st : p_->stages) b += st->total_bytes();
    return b;
}
uint64_t NemoChonk::host_bytes() const {
    uint64_t b = 0;
    for (const auto& st : p_->stages) b += st->host_weight_bytes;
    return b;
}
void NemoChonk::set_dump(Dump d) {
    for (auto& st : p_->stages) st->dump = d;
}

}  // namespace strata::core
