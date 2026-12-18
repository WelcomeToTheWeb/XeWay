// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/nemochonk.cpp - NemoChonk on one GPU (nemochonk.hpp): the bring-up runner.  The layer order and every step
// follow src/reference/nc_host.cpp, which follows llama.cpp's src/models/nemochonk.cpp (80ca635e13fe).
#include "strata/core/nemochonk.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/nemochonk.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace strata::core {
namespace {

namespace k = strata::kernels;

struct Mat {
    const void* data = nullptr;
    int type = -1;
    int64_t n_in = 0, n_out = 0;
};

struct Layer {
    bool rec = false, routes = false, ffn = false;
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
    size_t up_bytes = 0, dn_bytes = 0;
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

}  // namespace

// a range of layers [lb, le) on one GPU: the first takes the embedding, the last the head; the residual streams go
// from one to the next through the host (pass()), a chunk's rows at a time
struct NcStage {
    using Options = NemoChonk::Options;
    using Dump = NemoChonk::Dump;
    const GgufModel* m = nullptr;
    ModelSpec s;
    Options opt;
    int dev = 0;
    int64_t lb = 0, le = 0;
    gpu::Stream cs = nullptr;
    std::vector<void*> owned;
    uint64_t bytes = 0;
    uint8_t* staging = nullptr;   // pinned: a mapped file's pages are not a Level Zero copy's source (gpu.hpp)
    static constexpr size_t kStaging = 64ull << 20;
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
    size_t embd_row = 0;
    const float *head_read = nullptr, *out_norm = nullptr;
    Mat out;
    // the sequence's state
    std::vector<float*> gdp_state, gdp_hist;
    std::vector<uint16_t*> kc, vc, ikc;
    // a chunk's buffers
    float *x = nullptr, *st = nullptr, *tmp = nullptr, *cur = nullptr, *rt = nullptr, *upd = nullptr, *aux = nullptr;
    void* xq = nullptr;
    float *gq = nullptr, *gk = nullptr, *gv = nullptr, *qkv = nullptr, *mixed = nullptr, *beta = nullptr, *g = nullptr,
          *o = nullptr, *z = nullptr, *y = nullptr;
    float *q = nullptr, *kk = nullptr, *vv = nullptr, *att = nullptr, *ik = nullptr, *xn = nullptr, *iq = nullptr,
          *iw = nullptr, *scores = nullptr;
    int32_t* sel = nullptr;
    float* h = nullptr;
    float *logits = nullptr, *wt = nullptr, *wgrp = nullptr, *lat = nullptr, *eh = nullptr, *ey = nullptr,
          *lsum = nullptr;
    int32_t *idx = nullptr, *bounds = nullptr, *rows = nullptr, *cursor = nullptr, *slot = nullptr, *entry = nullptr,
            *iota = nullptr;
    void* xqm = nullptr;
    float* head_logits = nullptr;

    ~NcStage() {
        set_current_device(dev);
        if (cs != nullptr) gpu::stream_sync(cs);
        for (void* p : owned) gpu::free(p);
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

    const TensorInfo* find(const std::string& name, size_t& sh) const {
        const TensorInfo* t = m->find(name, &sh);
        return t != nullptr && m->in_bounds(*t, sh) ? t : nullptr;
    }
    bool has(const std::string& name) const {
        size_t sh = 0;
        return find(name, sh) != nullptr;
    }

    // host bytes to the device through the pinned staging buffer
    bool put(void* dst, const void* src, size_t n, std::string& err) {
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

    // a vector of n values (F32 or F16 in the file) as F32 on the device
    const float* vec(const std::string& name, int64_t n, std::string& err) {
        size_t sh = 0;
        const TensorInfo* t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return nullptr; }
        if ((int64_t) t->elements() != n || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
            err = "nemochonk: " + name + " is not " + std::to_string(n) + " F32 or F16 values";
            return nullptr;
        }
        std::vector<float> host((size_t) n);
        to_float(t->type, m->shard(sh).tensor_data(*t), host.data(), n);
        float* d = dalloc<float>(n, err);
        if (d == nullptr || !put(d, host.data(), (size_t) n * 4, err)) return nullptr;
        return d;
    }

    // raw bytes of a tensor on the device
    const void* raw(const std::string& name, const TensorInfo*& t, std::string& err) {
        size_t sh = 0;
        t = find(name, sh);
        if (t == nullptr) { err = "nemochonk: no tensor " + name; return nullptr; }
        const uint64_t b = tensor_payload_bytes(*t);
        if (b == 0) { err = "nemochonk: " + name + " has a type or shape this reader cannot size"; return nullptr; }
        uint8_t* d = dalloc<uint8_t>((int64_t) b, err);
        if (d == nullptr || !put(d, m->shard(sh).tensor_data(*t), b, err)) return nullptr;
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
        if (!k::native_mmvq_supported((int) ti->type)) {
            err = "nemochonk: " + name + " is " + ti->type_name() + ", which the native MMVQ does not take";
            return false;
        }
        w.data = raw(name, t, err);
        w.type = (int) ti->type;
        w.n_in = n_in;
        w.n_out = n_out;
        return w.data != nullptr;
    }

    bool load_layer(int64_t l, Layer& b, std::string& err) {
        const std::string p = "blk." + std::to_string(l) + ".";
        b.rec = s.recurrent[(size_t) l];
        b.routes = s.layer_routes(l);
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
            b.idx = (int) gdp_state.size();
            float* stt = dalloc<float>(H * V * D, err);
            float* hist = dalloc<float>((KC - 1) * C, err);
            if (stt == nullptr || hist == nullptr) return false;
            gdp_state.push_back(stt);
            gdp_hist.push_back(hist);
        } else {
            if (!mat(p + "attn_q.weight", N, NH * HD, b.q, err) || !mat(p + "attn_k.weight", N, HD, b.k, err) ||
                !mat(p + "attn_v.weight", N, HD, b.v, err) || !mat(p + "attn_output.weight", NH * HD, N, b.o, err) ||
                !mat(p + "indexer.attn_q_b.weight", N, IH * ID, b.iqb, err) ||
                !mat(p + "indexer.attn_k.weight", N, ID, b.ik, err) || !mat(p + "indexer.proj.weight", N, IH, b.iproj, err) ||
                !(b.iqn_w = vec(p + "indexer.q_norm.weight", N, err)) || !(b.iqn_b = vec(p + "indexer.q_norm.bias", N, err)) ||
                !(b.ikn_w = vec(p + "indexer.k_norm.weight", ID, err)) || !(b.ikn_b = vec(p + "indexer.k_norm.bias", ID, err)))
                return false;
            b.idx = (int) kc.size();
            uint16_t* k_ = dalloc<uint16_t>(opt.cells * HD, err);
            uint16_t* v_ = dalloc<uint16_t>(opt.cells * HD, err);
            uint16_t* i_ = dalloc<uint16_t>(opt.cells * ID, err);
            if (k_ == nullptr || v_ == nullptr || i_ == nullptr) return false;
            kc.push_back(k_);
            vc.push_back(v_);
            ikc.push_back(i_);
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
                    !mat(p + "ffn_up_shexp.weight", N, b.F, b.up, err) || !mat(p + "ffn_down_shexp.weight", b.F, N, b.down, err) ||
                    !(b.up_exps = raw(p + "ffn_up_exps.weight", tu, err)) || !(b.dn_exps = raw(p + "ffn_down_exps.weight", td, err)))
                    return false;
                if (tu->shape.size() < 3 || (int64_t) tu->shape[0] != L || (int64_t) tu->shape[1] != b.Fe ||
                    (int64_t) tu->shape[2] != E || td->shape.size() < 3 || (int64_t) td->shape[0] != b.Fe ||
                    (int64_t) td->shape[1] != L || (int64_t) td->shape[2] != E) {
                    err = "nemochonk: block " + std::to_string(l) + "'s experts have unexpected shapes";
                    return false;
                }
                b.up_type = (int) tu->type;
                b.dn_type = (int) td->type;
                if (!k::nc_mmq_type_ok(b.up_type) || !k::nc_mmq_type_ok(b.dn_type) || b.Fe % 128 != 0 || L % 128 != 0) {
                    err = "nemochonk: block " + std::to_string(l) + "'s experts (" + tu->type_name() + ", " +
                          td->type_name() + ") are not a type or shape the grouped products take";
                    return false;
                }
                b.up_bytes = k::nc_mmq_row_bytes(b.up_type, L) * (size_t) b.Fe;
                b.dn_bytes = k::nc_mmq_row_bytes(b.dn_type, b.Fe) * (size_t) L;
            } else {
                b.F = s.ff_dense[(size_t) l];
                if (!mat(p + "ffn_up.weight", N, b.F, b.up, err) || !mat(p + "ffn_down.weight", b.F, N, b.down, err))
                    return false;
            }
        }
        return true;
    }

    bool load(const GgufModel& model, const ModelSpec& spec, const Options& o_, int64_t lb_, int64_t le_, int dev_,
              std::string& err) {
        m = &model;
        s = spec;
        opt = o_;
        lb = lb_;
        le = le_;
        dev = dev_;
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
        cs = gpu::stream_create();
        staging = static_cast<uint8_t*>(gpu::alloc_host(kStaging));
        if (cs == nullptr || staging == nullptr) { err = std::string("nemochonk: stream or staging: ") + gpu::last_error(); return false; }
        size_t sh = 0;
        const TensorInfo* te = find("token_embd.weight", sh);
        if (te == nullptr || (int64_t) te->shape[0] != N) { err = "nemochonk: no token_embd.weight of n_embd rows"; return false; }
        embd = m->shard(sh).tensor_data(*te);
        embd_type = te->type;
        embd_row = ggml_row_size((ggml_type) te->type, N);
        n_vocab = (int64_t) te->shape[1];
        layers.resize((size_t) (le - lb));
        for (int64_t l = lb; l < le; ++l) {
            if (!load_layer(l, layers[(size_t) (l - lb)], err)) return false;
            std::fprintf(stderr, "nemochonk: layer %lld loaded on GPU %d (%.2f GiB there so far)\n", (long long) l, dev,
                         bytes / 1073741824.0);
        }
        if (le == s.n_layer) {
            if (!(head_read = vec("hc_head_read.weight", 3, err)) || !(out_norm = vec("output_norm.weight", N, err)) ||
                !mat("output.weight", N, n_vocab, out, err))
                return false;
        }
        // a chunk's buffers
        const int64_t T = opt.chunk, maxin = std::max({N, Fmax, NH * HD, H * V});
        if (!(x = dalloc<float>(T * N, err)) || !(st = dalloc<float>(T * N * 3, err)) || !(tmp = dalloc<float>(T * N, err)) ||
            !(cur = dalloc<float>(T * N, err)) || !(rt = dalloc<float>(T * N, err)) || !(upd = dalloc<float>(T * N, err)) ||
            !(aux = dalloc<float>(T * N, err)) || !(xq = dalloc<uint8_t>(T * maxin / 32 * 36, err)) ||
            !(gq = dalloc<float>(T * QW, err)) || !(gk = dalloc<float>(T * KW, err)) || !(gv = dalloc<float>(T * VW, err)) ||
            !(qkv = dalloc<float>(T * C, err)) || !(mixed = dalloc<float>(T * C, err)) || !(beta = dalloc<float>(T * H * R, err)) ||
            !(g = dalloc<float>(T * H, err)) || !(o = dalloc<float>(T * H * V, err)) || !(z = dalloc<float>(T * H * V, err)) ||
            !(y = dalloc<float>(T * H * V, err)) || !(q = dalloc<float>(T * NH * HD, err)) || !(kk = dalloc<float>(T * HD, err)) ||
            !(vv = dalloc<float>(T * HD, err)) || !(att = dalloc<float>(T * NH * HD, err)) || !(ik = dalloc<float>(T * ID, err)) ||
            !(xn = dalloc<float>(T * N, err)) || !(iq = dalloc<float>(T * IH * ID, err)) || !(iw = dalloc<float>(T * IH, err)) ||
            !(scores = dalloc<float>(T * opt.cells, err)) || !(sel = dalloc<int32_t>(T * top, err)) ||
            !(h = dalloc<float>(T * std::max<int64_t>(Fmax, 1), err)))
            return false;
        if (FeMax > 0) {
            const size_t act = std::max(k::nc_mmq_act_bytes(T * K, L), k::nc_mmq_act_bytes(T * K, FeMax));
            if (!(logits = dalloc<float>(T * E, err)) || !(wt = dalloc<float>(T * K, err)) || !(wgrp = dalloc<float>(T * K, err)) ||
                !(lat = dalloc<float>(T * L, err)) || !(eh = dalloc<float>(T * K * FeMax, err)) ||
                !(ey = dalloc<float>(T * K * L, err)) || !(lsum = dalloc<float>(T * L, err)) ||
                !(idx = dalloc<int32_t>(T * K, err)) || !(bounds = dalloc<int32_t>(E + 1, err)) ||
                !(rows = dalloc<int32_t>(T * K, err)) || !(cursor = dalloc<int32_t>(E, err)) ||
                !(slot = dalloc<int32_t>(T * K, err)) || !(entry = dalloc<int32_t>(T * K, err)) ||
                !(iota = dalloc<int32_t>(T * K, err)) || !(xqm = dalloc<uint8_t>((int64_t) act, err)))
                return false;
            k::nc_iota(iota, T * K, cs);
        }
        if (le == s.n_layer && !(head_logits = dalloc<float>(n_vocab, err))) return false;
        if ((size_t) (T * N * 3) * 4 > kStaging) { err = "nemochonk: a chunk's streams outgrow the staging buffer"; return false; }
        return reset(err);
    }

    bool reset(std::string& err) {
        set_current_device(dev);
        for (float* p : gdp_state) gpu::memset_async(p, 0, (size_t) (H * V * D) * 4, cs);
        for (float* p : gdp_hist) gpu::memset_async(p, 0, (size_t) ((KC - 1) * C) * 4, cs);
        pos = 0;
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: reset: ") + gpu::last_error(); return false; }
        return true;
    }

    void out_dump(const char* name, int64_t l, const float* d, int64_t width, int64_t nrows) {
        if (dump) {
            gpu::stream_sync(cs);
            dump(name, l, d, width, nrows);
        }
    }

    void proj(const Mat& w, const float* in, float* out_, int64_t T) {
        k::quantize_q8_1(in, xq, w.n_in, T, k::Q81Rule::Decode, cs);
        k::native_mmvq(w.type, w.data, xq, out_, (int) w.n_in, (int) w.n_out, (int) T, cs);
    }

    // a hyper-connection read and its RMSNorm: rows of st into dst
    void read(const float* w, const float* norm, float* dst, int64_t T) {
        k::nc_hc_read(st, w, tmp, T * N, cs);
        k::native_qsa_rms_norm_weighted(tmp, norm, dst, (int) N, (int) T, eps, cs);
    }

    void gdp(const Layer& b, int64_t l, int64_t T) {
        proj(b.q, cur, gq, T);
        proj(b.k, cur, gk, T);
        proj(b.v, cur, gv, T);
        gpu::copy2d_async(qkv, (size_t) C * 4, gq, (size_t) QW * 4, (size_t) QW * 4, (size_t) T, cs);
        gpu::copy2d_async(qkv + QW, (size_t) C * 4, gk, (size_t) KW * 4, (size_t) KW * 4, (size_t) T, cs);
        gpu::copy2d_async(qkv + QW + KW, (size_t) C * 4, gv, (size_t) VW * 4, (size_t) VW * 4, (size_t) T, cs);
        k::nc_gdp_conv(qkv, gdp_hist[(size_t) b.idx], b.conv, mixed, T, C, (int) KC, cs);
        k::nc_l2_rows(mixed, T, C, H + H * R, (int) D, 1e-6f, cs);
        proj(b.beta, cur, beta, T);
        proj(b.alpha, cur, g, T);
        k::nc_gdp_gates(beta, g, b.dt, b.a, (float) s.ssm_decay_min, T, H, R, cs);
        k::nc_gdp_scan(gdp_state[(size_t) b.idx], mixed, beta, g, o, T, C, (int) H, (int) D, (int) V, (int) R,
                       1.0f / std::sqrt((float) D), cs);
        out_dump("gdp_out", l, o, V, T * H);
        proj(b.gate, cur, z, T);
        k::nc_gdp_out(o, z, b.ssm_norm, y, T, (int) H, (int) V, eps, cs);
        proj(b.o, y, upd, T);
    }

    void mqa(const Layer& b, int64_t l, int64_t T) {
        const size_t a = (size_t) b.idx;
        proj(b.q, cur, q, T);
        proj(b.k, cur, kk, T);
        proj(b.v, cur, vv, T);
        k::nc_store_f16(kk, kc[a], T, HD, pos, cs);
        k::nc_store_f16(vv, vc[a], T, HD, pos, cs);
        // the indexer's keys go in their cache for every token, so a later chunk can select among them
        proj(b.ik, cur, ik, T);
        k::nc_layer_norm(ik, b.ikn_w, b.ikn_b, ik, T, (int) ID, ln_eps, cs);
        k::nc_store_f16(ik, ikc[a], T, ID, pos, cs);
        const bool select = pos + T > top;
        if (select) {
            k::nc_layer_norm(cur, b.iqn_w, b.iqn_b, xn, T, (int) N, ln_eps, cs);
            proj(b.iqb, xn, iq, T);
            proj(b.iproj, cur, iw, T);
            k::nc_scale(iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
            k::nc_index_scores(iq, iw, ikc[a], scores, T, pos, opt.cells, (int) IH, (int) ID, cs);
            k::nc_topk_rows(scores, sel, T, pos, opt.cells, (int) top, cs);
        }
        k::nc_mqa(q, kc[a], vc[a], select ? sel : nullptr, (int) top, att, T, pos, (int) NH, (int) HD,
                  1.0f / std::sqrt((float) HD), cs);
        out_dump("kqv_out", l, att, NH * HD, T);
        proj(b.o, att, upd, T);
    }

    void dense(const Layer& b, int64_t T) {
        proj(b.up, cur, h, T);
        k::nc_relu2(h, T * b.F, clamp, cs);
        proj(b.down, h, upd, T);
    }

    void moe(const Layer& b, int64_t T) {
        // the router in F32: the MMVF up to 8 tokens, the row product for a prompt's
        if (T <= 8) k::f32_gemv_fp32_mmvf_multi(rt, N, b.router, logits, E, N, E, (int) T, cs);
        else k::f32_gemm_rows(rt, N, b.router, logits, E, N, E, T, cs);
        k::moe_route_sigmoid(logits, b.bias, T, E, K, s.expert_weights_norm, (float) s.expert_weights_scale, idx, wt, cs);
        k::moe_route_lists(idx, wt, T, K, E, bounds, rows, wgrp, cursor, cs, slot, entry);
        proj(b.lat_down, rt, lat, T);
        k::nc_mmq_quantize(b.up_type, lat, rows, xqm, L, T * K, cs);
        k::nc_mmq_grouped(b.up_type, b.up_exps, b.up_bytes, b.Fe, L, (int) E, xqm, T * K, bounds, T, iota, eh, cs);
        k::nc_relu2(eh, T * K * b.Fe, clamp, cs);
        k::nc_mmq_quantize(b.dn_type, eh, nullptr, xqm, b.Fe, T * K, cs);
        k::nc_mmq_grouped(b.dn_type, b.dn_exps, b.dn_bytes, L, b.Fe, (int) E, xqm, T * K, bounds, T, entry, ey, cs);
        k::native_moe_combine_multi(ey, wt, nullptr, lsum, L, K, (int) T, cs);
        k::native_qsa_rms_norm_weighted(lsum, b.routed_norm, lat, (int) L, (int) T, eps, cs);
        proj(b.lat_up, lat, upd, T);
        // the shared expert on the FFN's read
        proj(b.up, cur, h, T);
        k::nc_relu2(h, T * b.F, clamp, cs);
        proj(b.down, h, aux, T);
        k::add_inplace(upd, aux, T * N, cs);
    }

    // T rows: the tokens' (the first stage) or the streams in_st (host, [T][N][3]) the stage before left; out_st
    // (host): the streams after this stage's layers, for the next
    bool chunk(const int32_t* tokens, const float* in_st, float* out_st, int64_t T, float* out_logits,
               std::string& err) {
        set_current_device(dev);
        if (pos + T > opt.cells) { err = "nemochonk: the sequence is longer than the cache"; return false; }
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: ") + gpu::last_error(); return false; }
        const size_t sb = (size_t) (T * N * 3) * 4;
        if (lb == 0) {
            auto* hx = reinterpret_cast<float*>(staging);
            for (int64_t t = 0; t < T; ++t) {
                if (tokens[t] < 0 || tokens[t] >= n_vocab) { err = "nemochonk: a token is out of the vocabulary"; return false; }
                to_float(embd_type, embd + (size_t) tokens[t] * embd_row, hx + t * N, N);
            }
            if (!gpu::copy_async(x, hx, (size_t) (T * N) * 4, cs, "nemochonk embed")) {
                err = std::string("nemochonk: embedding copy: ") + gpu::last_error();
                return false;
            }
            k::nc_hc_init(x, st, T * N, cs);
        } else {
            std::memcpy(staging, in_st, sb);
            if (!gpu::copy_async(st, staging, sb, cs, "nemochonk streams in")) {
                err = std::string("nemochonk: streams copy: ") + gpu::last_error();
                return false;
            }
        }
        for (int64_t l = lb; l < le; ++l) {
            const Layer& b = layers[(size_t) (l - lb)];
            read(b.a_read, b.attn_norm, cur, T);
            if (b.routes) read(b.m_read, b.pre_exp_norm, rt, T);
            out_dump("attn_norm", l, cur, N, T);
            if (b.rec) gdp(b, l, T);
            else mqa(b, l, T);
            k::nc_hc_write(st, b.a_mix, b.a_write, upd, T * N, cs);
            if (b.ffn) {
                read(b.f_read, b.ffn_norm, cur, T);
                if (b.routes) moe(b, T);
                else dense(b, T);
                k::nc_hc_write(st, b.f_mix, b.f_write, upd, T * N, cs);
            }
            out_dump("l_out", l, st, 3, T * N);
        }
        pos += T;
        if (out_st != nullptr) {
            if (!gpu::copy_async(staging, st, sb, cs, "nemochonk streams out") || !gpu::stream_sync(cs)) {
                err = std::string("nemochonk: streams copy: ") + gpu::last_error();
                return false;
            }
            std::memcpy(out_st, staging, sb);
        }
        if (out_logits != nullptr && head_logits != nullptr) {
            k::nc_hc_read(st + (T - 1) * N * 3, head_read, tmp, N, cs);
            k::native_qsa_rms_norm_weighted(tmp, out_norm, cur, (int) N, 1, eps, cs);
            out_dump("result_norm", -1, cur, N, 1);
            proj(out, cur, head_logits, 1);
            if (!gpu::copy_async(out_logits, head_logits, (size_t) n_vocab * 4, cs, "nemochonk logits")) {
                err = std::string("nemochonk: logits copy: ") + gpu::last_error();
                return false;
            }
        }
        if (!gpu::stream_sync(cs)) { err = std::string("nemochonk: forward: ") + gpu::last_error(); return false; }
        return true;
    }
};

struct NemoChonk::Impl {
    Options opt;
    std::vector<std::unique_ptr<NcStage>> stages;
    std::vector<float> xfer;   // the streams between two stages, a chunk's rows
};

NemoChonk::NemoChonk() : p_(new Impl) {}
NemoChonk::~NemoChonk() = default;

bool NemoChonk::load(const GgufModel& m, const ModelSpec& s, const Options& opt, std::string& err) {
    try {
        p_->opt = opt;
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
        for (size_t i = 0; i + 1 < cut.size(); ++i) {
            auto st = std::make_unique<NcStage>();
            const int dev = opt.devices.empty() ? 0 : opt.devices[i];
            if (!st->load(m, s, opt, cut[i], cut[i + 1], dev, err)) return false;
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
    try {
        const size_t ns = p_->stages.size();
        for (int64_t at = 0; at < T; at += p_->opt.chunk) {
            const int64_t n = std::min(p_->opt.chunk, T - at);
            for (size_t i = 0; i < ns; ++i)
                if (!p_->stages[i]->chunk(tokens + at, i > 0 ? p_->xfer.data() : nullptr,
                                          i + 1 < ns ? p_->xfer.data() : nullptr, n,
                                          at + n == T && i + 1 == ns ? logits : nullptr, err))
                    return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: forward: ") + e.what();
        return false;
    }
}

bool NemoChonk::reset(std::string& err) {
    for (auto& st : p_->stages)
        if (!st->reset(err)) return false;
    return true;
}
int64_t NemoChonk::pos() const { return p_->stages.empty() ? 0 : p_->stages[0]->pos; }
int64_t NemoChonk::vocab() const { return p_->stages.empty() ? 0 : p_->stages[0]->n_vocab; }
uint64_t NemoChonk::device_bytes() const {
    uint64_t b = 0;
    for (const auto& st : p_->stages) b += st->bytes;
    return b;
}
void NemoChonk::set_dump(Dump d) {
    for (auto& st : p_->stages) st->dump = d;
}

}  // namespace strata::core
