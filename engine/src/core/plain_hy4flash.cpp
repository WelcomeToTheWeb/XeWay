// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_hy4flash.cpp - Hy4-flash (hy_v4_flash) in PlainModel (plain_model.hpp).
//
// The block follows llama.cpp's hy_v4_flash graph (src/models/hy-v4-flash.cpp and src/llama-kv-cache-kpool.cpp, PR
// #32517 at b7c3f5d; MIT License, Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE) step for
// step:
//
//   streams:  four copies of the embedding; an Engram layer first adds its gated n-gram rows to them (each table row
//             RMS-normed and weighted on the host, engram_kv with its bias, the per-stream gate plus hc_scale).
//             Before the attention and before the FFN, iHC's mixes give pre (the read) and post (the write); the
//             write keeps each stream's own residual (no comb).  The head reads the streams through its own pre.
//   MLA:      qr = rms_norm(q_a(h)); q = q_b(qr) per head (nope | rotated tail), the nope part through wk_b into the
//             latent (absorbed); kv = kv_a(h): the latent RMS-normed, the tail rotated, kept per cell.  A
//             sliding-window layer attends the last `sliding_window` cells (a ring), a sparse layer the cells the
//             k-pool indexer selects (key RMSNorm(indexer.attn_k(h)), its value and gate projections, softmax pools of
//             kpool with ape, RMS-normed and rotated at the pool's first position; the top pools by
//             sum_h relu(q_h . pool) w_h, and the token's own group up to it).  Softmax with the sink, wv_b per head,
//             the sigmoid gate of gate(h), attn_output, then the post-attention norm.
//   FFN:      layer 0 a dense SwiGLU; then the sigmoid router (bias for the choice, weights normalized, x scale) on
//             the full row, the routed experts on routed_down(h) (n_expert_latent wide) through the engine's tiers,
//             summed and taken back by routed_up, plus the shared expert; then the post-FFN norm.  Only the routed
//             experts' SwiGLU is clamped.
//
// The prompt runs in chunks of batched products (src/prefill/plain_prompt_hy4flash.cpp), or through the decode windows.
#include "strata/core/plain_model.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/xeway_tensor_store.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/ds41.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/hy4flash.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kHC = 4, kHMix = 2 * kHC;
constexpr int kBF16 = 30, kF32 = 0;
constexpr int kQ6K = 14, kQ80 = 8;
/// llama.cpp's HY_V4_FLASH_ENGRAM_EPS: the reference Engram norms leave eps unset (the fp32 machine epsilon)
constexpr float kEngramEps = 1.1920929e-07f;
/// The SwiGLU of the dense FFN and the shared expert is not clamped (glm5_swiglu_clamp at an infinite limit)
constexpr float kNoClamp = INFINITY;

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

/// A projection's GGUF type before the engine's row order (the byte count of its rows)
int file_type(int t) { return t == k::kNativeQ6KRows ? kQ6K : t == k::kNativeQ8Rows ? kQ80 : t; }

/// y [T][n_out] = w x for an F32 matrix, 8 rows a launch (f32_gemv_fp32_mmvf_multi's limit)
void f32_rows(const float* x, int64_t n_in, const float* w, float* y, int64_t n_out, int T, void* cs) {
    for (int t0 = 0; t0 < T; t0 += 8)
        k::f32_gemv_fp32_mmvf_multi(x + (size_t) t0 * (size_t) n_in, n_in, w, y + (size_t) t0 * (size_t) n_out, n_out,
                                    n_in, n_out, std::min(8, T - t0), cs);
}

/// llama.cpp's engram_hash for one token (hy-v4-flash.cpp): each shift on its own, a shift before position 0 or a
/// token outside the map hashes as the pad; `dead` when the token itself cannot be hashed
void engram_hash(const ModelSpec& s, int64_t e, const int32_t* tok, int64_t p, int32_t* rows, bool& dead) {
    const int64_t ng = s.engram_ngram, nh = s.engram_heads_per_ngram, NH = s.engram_n_heads;
    const std::vector<int32_t>& map = s.engram_token_map;
    const uint64_t* mult = s.engram_multipliers.data() + e * ng;
    const uint64_t* primes = s.engram_vocab.data() + e * NH;
    const uint64_t* offs = s.engram_offsets.data() + e * NH;
    const int64_t pad = map[(size_t) s.engram_pad_id];
    auto cid = [&](int32_t t) -> int64_t { return t < 0 || (size_t) t >= map.size() ? -1 : (int64_t) map[(size_t) t]; };
    uint64_t toks[16];
    int64_t c = cid(tok[p]);
    dead = c < 0;
    toks[0] = (uint64_t) (dead ? pad : c);
    for (int64_t sh = 1; sh < ng; ++sh) {
        c = p - sh < 0 ? -1 : cid(tok[p - sh]);
        toks[sh] = (uint64_t) (c < 0 ? pad : c);
    }
    uint64_t rolling = toks[0] * mult[0];
    for (int64_t o = 1; o < ng; ++o) {
        rolling ^= toks[o] * mult[o];
        for (int64_t h = 0; h < nh; ++h) {
            const int64_t col = (o - 1) * nh + h;
            rows[col] = (int32_t) (rolling % primes[col] + offs[col]);
        }
    }
}

constexpr int kF8E4M3 = 43;

}  // namespace

bool PlainModel::load_hblock(const WeightSource& m, int64_t l, HBlock& b, std::string& err, bool mtp) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const int64_t H = b.heads, QL = s.q_lora_rank, R = s.kv_lora_rank, P = s.rope_dims, QK = s.key_length_mla,
                  VD = s.value_length_mla, ID = s.idx_key_length, IH = s.idx_n_head, LAT = exp_embd();
    const std::string p = "blk." + std::to_string(l) + ".";
    auto bad = [&](const char* what) {
        err = "plain model: block " + std::to_string(l) + "'s " + what + " have other shapes";
        return false;
    };
    if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err) ||
        !upload_f32(m, p + "ffn_norm.weight", N, b.ffn_norm, err) ||
        !upload_f32(m, p + "post_attention_norm.weight", N, b.attn_post, err) ||
        !upload_f32(m, p + "post_ffw_norm.weight", N, b.ffn_post, err))
        return false;
    if (mtp) {   // the MTP block: no streams; the projection of [enorm(e) | hnorm(h)] and the shared head's norm
        if (!upload(m, p + "nextn.eh_proj.weight", mtp_eh_, err) ||
            !upload_f32(m, p + "nextn.enorm.weight", N, mtp_enorm_, err) ||
            !upload_f32(m, p + "nextn.hnorm.weight", N, mtp_hnorm_, err) ||
            !upload_f32(m, p + "nextn.shared_head_norm.weight", N, mtp_head_norm_, err))
            return false;
        if ((uint64_t) mtp_eh_.n_in != 2 * N || (uint64_t) mtp_eh_.n_out != N || mtp_eh_.type == kBF16 ||
            mtp_eh_.type == kF32)
            return bad("MTP projection (Q8_0 or another native type: hy4flash_mtp_q8.py)");
    } else if (!upload_f32(m, p + "hc_attn_fn.weight", kHC * N * kHMix, b.hc_attn_fn, err) ||
        !upload_f32(m, p + "hc_attn_base.weight", kHMix, b.hc_attn_base, err) ||
        !upload_f32(m, p + "hc_attn_scale.weight", 2, b.hc_attn_scale, err) ||
        !upload_f32(m, p + "hc_ffn_fn.weight", kHC * N * kHMix, b.hc_ffn_fn, err) ||
        !upload_f32(m, p + "hc_ffn_base.weight", kHMix, b.hc_ffn_base, err) ||
        !upload_f32(m, p + "hc_ffn_scale.weight", 2, b.hc_ffn_scale, err))
        return false;
    if (!upload(m, p + "attn_q_a.weight", b.q_a, err) || !upload(m, p + "attn_q_b.weight", b.q_b, err) ||
        !upload(m, p + "attn_kv_a_mqa.weight", b.kv_a, err) || !upload(m, p + "attn_k_b.weight", b.k_b, err) ||
        !upload(m, p + "attn_v_b.weight", b.v_b, err) || !upload(m, p + "attn_output.weight", b.o, err) ||
        !upload(m, p + "attn_gate.weight", b.gate, err) ||
        !upload_f32(m, p + "attn_q_a_norm.weight", (uint64_t) QL, b.q_a_norm, err) ||
        !upload_f32(m, p + "attn_kv_a_norm.weight", (uint64_t) R, b.kv_a_norm, err) ||
        !upload_f32(m, p + "attn_sinks.weight", (uint64_t) H, b.sinks, err))
        return false;
    if ((uint64_t) b.q_a.n_in != N || b.q_a.n_out != QL || b.q_b.n_in != QL || b.q_b.n_out != H * QK ||
        (uint64_t) b.kv_a.n_in != N || b.kv_a.n_out != R + P || b.k_b.n_in != QK - P || b.k_b.n_out != R * H ||
        b.v_b.n_in != R || b.v_b.n_out != VD * H || b.o.n_in != H * VD || (uint64_t) b.o.n_out != N ||
        (uint64_t) b.gate.n_in != N || b.gate.n_out != H * VD)
        return bad("attention projections");
    if (b.idx) {
        // F32 on the device whatever the file holds (F32, BF16 or Q8_0, widened exactly): one path for every file
        if (!upload_f32(m, p + "indexer.attn_k.weight", N * (uint64_t) ID, b.idx_k, err) ||
            !upload_f32(m, p + "indexer.attn_q_b.weight", (uint64_t) (QL * IH * ID), b.idx_q_b, err) ||
            !upload_f32(m, p + "indexer_compressor_value.weight", (uint64_t) (ID * ID), b.idx_value, err) ||
            !upload_f32(m, p + "indexer_compressor_gate.weight", (uint64_t) (ID * ID), b.idx_gate, err) ||
            !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err) ||
            !upload_f32(m, p + "indexer.proj.weight", N * (uint64_t) IH, b.idx_proj, err) ||
            !upload_f32(m, p + "indexer_compressor_ape.weight", (uint64_t) (ID * s.idx_kpool), b.idx_ape, err) ||
            !upload_f32(m, p + "indexer_compressor_norm.weight", (uint64_t) ID, b.idx_comp_norm, err))
            return false;
    }
    if (b.eng >= 0) {
        const uint64_t RW = (uint64_t) (s.engram_n_heads * s.engram_head_dim);
        if (!upload(m, p + "engram_kv.weight", b.eng_kv, err) ||
            !upload_f32(m, p + "engram_kv_b.weight", N * (kHC + 1), b.eng_kv_b, err) ||
            !upload_f32(m, p + "engram_gate.weight", N * kHC, b.eng_gate, err) ||
            !upload_f32(m, p + "engram_pre_gamma.weight", N, b.eng_gamma, err) ||
            !upload_f32(m, p + "engram_hc_scale.weight", N * kHC, b.eng_hc_scale, err))
            return false;
        if ((uint64_t) b.eng_kv.n_in != RW || (uint64_t) b.eng_kv.n_out != N * (kHC + 1)) return bad("Engram projection");
        // the table rows' norm weights stay on the host, where the rows are read and normed
        size_t at = 0;
        const TensorInfo* t = m.find(p + "engram_lookup_norm.weight", &at);
        if (t == nullptr || t->type != kF32 || t->elements() != RW || !m.in_bounds(*t, at)) {
            err = "plain model: " + p + "engram_lookup_norm.weight is missing, not F32 or not " + std::to_string(RW) +
                  " values";
            return false;
        }
        b.eng_lookup.resize(RW);
        std::memcpy(b.eng_lookup.data(), m.data(*t, at), RW * 4);
    }
    if (l < s.n_dense_lead) {
        if (!upload(m, p + "ffn_gate.weight", b.ffn_gate, err) || !upload(m, p + "ffn_up.weight", b.ffn_up, err) ||
            !upload(m, p + "ffn_down.weight", b.ffn_down, err))
            return false;
        if ((uint64_t) b.ffn_gate.n_in != N || b.ffn_gate.n_out != s.n_ff || (uint64_t) b.ffn_up.n_in != N ||
            b.ffn_up.n_out != s.n_ff || b.ffn_down.n_in != s.n_ff || (uint64_t) b.ffn_down.n_out != N)
            return bad("dense FFN");
    } else {
        const int64_t FS = s.n_ff_shexp;
        if (!upload(m, p + "ffn_gate_shexp.weight", b.ffn_gate, err) ||
            !upload(m, p + "ffn_up_shexp.weight", b.ffn_up, err) ||
            !upload(m, p + "ffn_down_shexp.weight", b.ffn_down, err) ||
            !upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err) ||
            !upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err))
            return false;
        if ((uint64_t) b.ffn_gate.n_in != N || b.ffn_gate.n_out != FS || (uint64_t) b.ffn_up.n_in != N ||
            b.ffn_up.n_out != FS || b.ffn_down.n_in != FS || (uint64_t) b.ffn_down.n_out != N)
            return bad("shared expert");
        if (s.n_expert_latent > 0) {
            if (!upload(m, p + "ffn_routed_down.weight", b.routed_down, err) ||
                !upload(m, p + "ffn_routed_up.weight", b.routed_up, err))
                return false;
            if ((uint64_t) b.routed_down.n_in != N || b.routed_down.n_out != LAT || b.routed_up.n_in != LAT ||
                (uint64_t) b.routed_up.n_out != N)
                return bad("latent projections");
        }
    }
    // the native matrix-vector kernels' formats only (the files keep the trunk's projections in Q8_0)
    for (const W* w : {&b.q_a, &b.q_b, &b.kv_a, &b.k_b, &b.v_b, &b.o, &b.gate, &b.eng_kv, &b.ffn_gate, &b.ffn_up,
                       &b.ffn_down, &b.routed_down, &b.routed_up})
        if (w->data != nullptr && (w->type == kBF16 || w->type == kF32 || w->n_in % 32 != 0)) {
            err = "plain model: block " + std::to_string(l) + " has a BF16 or F32 projection the Hy4-flash block does "
                  "not take yet";
            return false;
        }
    return true;
}

bool PlainModel::load_dfly(std::string& err) {
    if (hdf_.active) return true;
    const std::string dir = opt_.gguf + "/dfly";
    if (!std::filesystem::is_regular_file(dir + "/config.txt") ||
        !std::filesystem::is_regular_file(dir + "/tensors.txt") ||
        !std::filesystem::is_regular_file(dir + "/tensors.bin"))
        return true;   // no DFly sidecar in this pack
    if (!last()) return true;
    std::map<std::string, std::string> cfg;
    {
        std::ifstream in(dir + "/config.txt");
        if (!in) { err = "plain model: cannot open " + dir + "/config.txt"; return false; }
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t sp = line.find_first_of(" \t");
            if (sp == std::string::npos) { cfg[line] = ""; continue; }
            cfg[line.substr(0, sp)] = line.substr(line.find_first_not_of(" \t", sp));
        }
    }
    auto get_i = [&](const char* k, long long dflt = 0) -> long long {
        const auto it = cfg.find(k);
        if (it == cfg.end() || it->second.empty()) return dflt;
        return std::strtoll(it->second.c_str(), nullptr, 10);
    };
    auto get_f = [&](const char* k, float dflt = 0.0f) -> float {
        const auto it = cfg.find(k);
        if (it == cfg.end() || it->second.empty()) return dflt;
        return std::strtof(it->second.c_str(), nullptr);
    };
    auto get_list = [&](const char* k, std::vector<int>& out) -> bool {
        const auto it = cfg.find(k);
        if (it == cfg.end()) return false;
        out.clear();
        std::istringstream ss(it->second);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (item.empty()) continue;
            char* end = nullptr;
            const long v = std::strtol(item.c_str(), &end, 10);
            if (end == item.c_str() || *end != '\0') return false;
            out.push_back((int) v);
        }
        return !out.empty();
    };
    HDfly& d = hdf_;
    d.layers = (int) get_i("layers");
    d.block_size = (int) get_i("block_size");
    d.max_drafts = (int) get_i("max_drafts");
    d.mask_id = (int) get_i("mask_token_id");
    d.topk = (int) get_i("target_index_topk", 2048);
    d.lc_rank = (int) get_i("logit_correction_rank");
    d.hc_ffn = (int) get_i("logit_correction_intermediate_size");
    d.rms_eps = get_f("rms_norm_eps", 1e-5f);
    d.rope_base = get_f("rope_base", 1e7f);
    const bool has_own_head = get_i("has_own_lm_head", 0) != 0;
    if (!get_list("target_kv_layers", d.kv_layers) || !get_list("target_index_layers", d.idx_layers)) {
        err = "plain model: dfly/config.txt lacks target layer lists";
        return false;
    }
    if (d.layers < 1 || d.layers > 8 || (int) d.kv_layers.size() != d.layers ||
        (int) d.idx_layers.size() != d.layers || d.max_drafts < 1 || d.max_drafts > 7 ||
        d.lc_rank != 128 || d.hc_ffn <= 0 || d.block_size != d.max_drafts + 1) {
        err = "plain model: unsupported dfly/config.txt geometry";
        return false;
    }
    const int64_t E = spec_.n_embd, QL = spec_.q_lora_rank, RL = spec_.kv_lora_rank, P = spec_.rope_dims,
                  QK = spec_.key_length_mla, VD = spec_.value_length_mla, KW = RL + P, L = spec_.n_layer;
    d.E = (int) E;
    d.q_lora = (int) QL;
    d.qk = (int) QK;
    d.nope = (int) (QK - P);
    d.rope = (int) P;
    d.vd = (int) VD;
    d.vocab = (int) n_vocab_;
    if (d.nope != 192 || d.rope != 64 || RL != 512 || VD != 256 || QK != 256 || E != 3072 || QL != 1024 ||
        d.vocab != 120832) {
        err = "plain model: DFly2.1 drafter needs Hy4.1 geometry (E 3072, QL 1024, kv 512+64, v 256, vocab 120832)";
        return false;
    }
    for (int i = 0; i < d.layers; ++i) {
        const int l = d.kv_layers[(size_t) i], ix = d.idx_layers[(size_t) i];
        if (l < 0 || l >= L || ix < 0 || ix >= L || l < lb_ || l >= le_ || ix < lb_ || ix >= le_ ||
            spec_.swa[(size_t) l] || !hblocks_[(size_t) l].idx) {
            err = "plain model: DFly target layer " + std::to_string(l) + "/" + std::to_string(ix) +
                  " must be a sparse layer on the last stage (use --layer-split keeping layers 25..41 on it)";
            return false;
        }
    }
    if (d.mask_id < 0 || d.mask_id >= d.vocab) { err = "plain model: dfly mask token is out of range"; return false; }
    try {
        d.store = std::make_unique<strata::artifact::NativeTensorStore>(dir);
    } catch (const std::exception& e) {
        err = std::string("plain model: dfly store: ") + e.what();
        return false;
    }
    WeightSource dw(*d.store);
    auto upw = [&](const std::string& suffix, W& w, int n_in, int n_out) -> bool {
        if (!upload(dw, "dfly." + suffix + ".weight", w, err)) return false;
        if ((n_in > 0 && w.n_in != n_in) || (n_out > 0 && w.n_out != n_out)) {
            err = "plain model: dfly." + suffix + ".weight shape " + std::to_string(w.n_in) + "x" +
                  std::to_string(w.n_out) + ", expected " + std::to_string(n_in) + "x" + std::to_string(n_out);
            return false;
        }
        return true;
    };
    auto upf = [&](const std::string& name, uint64_t n, const float*& out) -> bool {
        return upload_f32(dw, "dfly." + name, n, out, err);
    };
    auto hostf = [&](const std::string& name, uint64_t n, std::vector<float>& out) -> bool {
        size_t at = 0;
        const TensorInfo* t = dw.find("dfly." + name, &at);
        if (t == nullptr || t->type != kF32 || t->elements() != n || !dw.in_bounds(*t, at)) {
            err = "plain model: dfly." + name + " is missing or not " + std::to_string(n) + " F32 values";
            return false;
        }
        out.resize((size_t) n);
        std::memcpy(out.data(), dw.data(*t, at), (size_t) n * 4);
        return true;
    };
    // Load one layer first to get the head count.
    d.lw.assign((size_t) d.layers, {});
    for (int i = 0; i < d.layers; ++i) {
        HDflyLayer& lw = d.lw[(size_t) i];
        const std::string p = std::to_string(i) + ".";
        if (!upw(p + "self_attn.q_a_proj", lw.q_a, (int) E, (int) QL) ||
            !upw(p + "self_attn.q_b_proj", lw.q_b, (int) QL, 0)) return false;
        if (d.heads == 0) {
            if (lw.q_b.n_out % (int) QK != 0) { err = "plain model: DFly q_b_proj width"; return false; }
            d.heads = lw.q_b.n_out / (int) QK;
            if (d.heads != 32) { err = "plain model: DFly2.1 drafter needs 32 heads"; return false; }
            for (int j = 0; j < d.layers; ++j)
                if (hblocks_[(size_t) d.kv_layers[(size_t) j]].heads != d.heads) {
                    err = "plain model: DFly head count does not match its target layer";
                    return false;
                }
        }
        if (lw.q_b.n_out != d.heads * (int) QK) { err = "plain model: DFly q_b_proj shape"; return false; }
        if (!upw(p + "self_attn.kv_a_proj_with_mqa", lw.kv_a, (int) E, (int) KW) ||
            !upw(p + "self_attn.k_b", lw.k_b, d.nope, d.heads * (int) RL) ||
            !upw(p + "self_attn.v_b", lw.v_b, (int) RL, d.heads * (int) VD) ||
            !upw(p + "self_attn.o_proj", lw.o, d.heads * (int) VD, (int) E) ||
            !upw(p + "self_attn.linear_gate", lw.gate, (int) E, d.heads * (int) VD) ||
            !upw(p + "mlp.gate_proj", lw.mlp_gate, (int) E, 0) ||
            !upw(p + "mlp.up_proj", lw.mlp_up, (int) E, 0) ||
            !upw(p + "mlp.down_proj", lw.mlp_down, 0, (int) E)) return false;
        if (lw.mlp_gate.n_out != lw.mlp_up.n_out || lw.mlp_down.n_in != lw.mlp_gate.n_out) {
            err = "plain model: DFly MLP widths disagree"; return false;
        }
        if (i == 0) d.ffn = lw.mlp_gate.n_out;
        if (lw.mlp_gate.n_out != d.ffn) { err = "plain model: DFly MLP widths differ"; return false; }
        if (!upf(p + "input_layernorm.weight", (uint64_t) E, lw.in_ln) ||
            !upf(p + "post_attention_layernorm.weight", (uint64_t) E, lw.post_attn_ln) ||
            !upf(p + "self_attn.q_a_layernorm.weight", (uint64_t) QL, lw.q_a_ln) ||
            !upf(p + "self_attn.kv_a_layernorm.weight", (uint64_t) RL, lw.kv_a_ln) ||
            !upf(p + "self_attn.post_proj_norm.weight", (uint64_t) E, lw.post_proj_ln) ||
            !upf(p + "self_attn.learnable_sink_param", (uint64_t) d.heads, lw.sink)) return false;
    }
    if (!upw("mtp_fusion.eh_proj", d.eh_proj, (int) (2 * E), (int) E) ||
        !upf("mtp_fusion.enorm.weight", (uint64_t) E, d.enorm) ||
        !upf("mtp_fusion.hnorm.weight", (uint64_t) E, d.hnorm) ||
        !upf("mtp_fusion.gate", (uint64_t) E, d.fuse_gate) ||
        !upf("mtp_fusion.gate1", (uint64_t) E, d.gate1) ||
        !upf("mtp_fusion.gate2", (uint64_t) E, d.gate2) ||
        !upw("logit_correction.gate_proj", d.hc_gate, (int) (2 * E), d.hc_ffn) ||
        !upw("logit_correction.up_proj", d.hc_up, (int) (2 * E), d.hc_ffn) ||
        !upw("logit_correction.down_proj", d.hc_down, d.hc_ffn, d.lc_rank) ||
        !upw("logit_correction.out_proj", d.lc_out, d.lc_rank, d.vocab) ||
        !upf("logit_correction.hidden_norm.weight", (uint64_t) E, d.hc_hidden_norm) ||
        !upf("logit_correction.embed_norm.weight", (uint64_t) E, d.hc_embed_norm) ||
        !upf("final_norm.weight", (uint64_t) E, d.final_norm)) return false;
    if (!hostf("logit_correction.slot_scale", (uint64_t) d.max_drafts, d.slot_scale) ||
        !hostf("confidence_head.proj.weight", (uint64_t) (E + d.lc_rank), d.conf_w) ||
        !hostf("confidence_head.proj.bias", 1, d.conf_b)) return false;
    if (has_own_head) {
        if (!upw("lm_head", d.head, (int) E, d.vocab)) return false;
    } else if (head_.data == nullptr) {
        err = "plain model: DFly has no own head and the target head is not loaded";
        return false;
    }
    // Host copies of the mask embedding and block-dim buffers.
    d.host_emb.assign((size_t) E, 0.0f);
    if (!embed(d.mask_id, -1, d.host_emb.data())) { err = "plain model: DFly mask embedding lookup failed"; return false; }
    d.sel_cap = (int) h_sel_cap_;
    d.cap = d.sel_cap + d.max_drafts + 1;
    const int max_rows = std::max(d.max_drafts + 1, opt_.max_t);
    if (opt_.max_t < d.max_drafts + 1) opt_.max_t = d.max_drafts + 1;
    d.tap_cap = max_rows;
    auto alloc_f = [&](float*& p, size_t n, const char* what) -> bool {
        void* mem = nullptr;
        if (n == 0 || !strata::gpu::alloc_device(&mem, n * 4)) {
            err = std::string("plain model: no VRAM for DFly ") + what;
            return false;
        }
        allocs_.push_back(mem);
        p = (float*) mem;
        return true;
    };
    auto alloc_i = [&](int32_t*& p, size_t n, const char* what) -> bool {
        void* mem = nullptr;
        if (n == 0 || !strata::gpu::alloc_device(&mem, n * 4)) {
            err = std::string("plain model: no VRAM for DFly ") + what;
            return false;
        }
        allocs_.push_back(mem);
        p = (int32_t*) mem;
        return true;
    };
    const size_t R = (size_t) d.max_drafts, Ee = (size_t) E, Qe = (size_t) QL, He = (size_t) d.heads;
    const size_t KWe = (size_t) KW, FFe = (size_t) d.ffn, HC = (size_t) d.hc_ffn, V = (size_t) d.vocab;
    const size_t CtxRows = (size_t) d.sel_cap + R + 1;
    d.mla_scratch_floats = k::hy4flash_mla_attn_scratch((int64_t) R, d.heads, (int) RL, 1 + d.cap);
    if (!alloc_f(d.X, R * Ee, "X") || !alloc_f(d.X1, R * Ee, "X1") || !alloc_f(d.xn, R * Ee, "xn") ||
        !alloc_f(d.o, R * Ee, "o") || !alloc_f(d.o2, R * Ee, "o2") || !alloc_f(d.mlp, R * Ee, "mlp") ||
        !alloc_f(d.z, R * Ee, "z") || !alloc_f(d.qa, R * Qe, "qa") || !alloc_f(d.qan, R * Qe, "qan") ||
        !alloc_f(d.q, R * He * (size_t) QK, "q") || !alloc_f(d.kvraw, R * KWe, "kvraw") ||
        !alloc_f(d.qabs, He * R * (size_t) RL, "qabs") || !alloc_f(d.qf, R * He * KWe, "qf") ||
        !alloc_f(d.att, R * He * KWe, "att") || !alloc_f(d.vout, R * He * (size_t) VD, "vout") ||
        !alloc_f(d.gateb, R * He * (size_t) VD, "gateb") || !alloc_f(d.g, R * FFe, "mlp_gate") ||
        !alloc_f(d.u, R * FFe, "mlp_up") || !alloc_f(d.h, R * FFe, "mlp_h") ||
        !alloc_f(d.ctx, CtxRows * KWe, "ctx") || !alloc_f(d.cat, 2 * Ee, "cat") ||
        !alloc_f(d.fused, Ee, "fused") || !alloc_f(d.emb0, Ee, "emb0") ||
        !alloc_f(d.hg, HC, "lc_gate") || !alloc_f(d.hu, HC, "lc_up") || !alloc_f(d.hh, HC, "lc_h") ||
        !alloc_f(d.corr, (size_t) d.lc_rank, "lc_corr") ||
        !alloc_f(d.base_logits, R * V, "base_logits") || !alloc_f(d.delta, V, "delta") ||
        !alloc_f(d.mask, Ee, "mask") || !alloc_f(d.kvtmp, R * KWe, "kvtmp") ||
        !alloc_f(d.mla_scratch, (size_t) d.mla_scratch_floats, "mla_scratch") ||
        !alloc_f(d.tap_hidden, (size_t) max_rows * Ee, "tap_hidden") ||
        !alloc_i(d.posdev, R, "pos") || !alloc_i(d.neg1, R, "neg1") ||
        !alloc_i(d.ids, R * (size_t) d.cap, "ids") || !alloc_i(d.cnt, R, "cnt") ||
        !alloc_i(d.tap_ids, (size_t) d.layers * (size_t) max_rows * (size_t) d.sel_cap, "tap_ids") ||
        !alloc_i(d.tap_cnt, (size_t) d.layers * (size_t) max_rows, "tap_cnt")) return false;
    // constant buffers
    std::vector<int32_t> host_ids((size_t) R * (size_t) d.cap);
    for (size_t r = 0; r < R; ++r)
        for (int j = 0; j < d.cap; ++j) host_ids[r * (size_t) d.cap + (size_t) j] = j;
    std::vector<int32_t> neg((size_t) R, -1);
    if (!strata::gpu::copy(d.ids, host_ids.data(), host_ids.size() * 4) ||
        !strata::gpu::copy(d.neg1, neg.data(), neg.size() * 4) ||
        !strata::gpu::copy(d.mask, d.host_emb.data(), Ee * 4)) {
        err = "plain model: DFly constant upload failed";
        return false;
    }
    d.host_z.assign(R * Ee, 0.0f);
    d.host_corr.assign((size_t) d.lc_rank, 0.0f);
    d.host_logits.assign(V, 0.0f);
    d.host_counts.assign((size_t) d.layers * (size_t) max_rows, 0);
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: DFly uploads failed"; return false; }
    d.active = true;
    std::fprintf(stderr, "strata plain: Hy4-flash's DFly2.1 drafter loaded: %d layers, %d drafts a block, target layers",
                 d.layers, d.max_drafts);
    for (int l : d.kv_layers) std::fprintf(stderr, " %d", l);
    std::fprintf(stderr, ", BF16 projections, Q8_0 k_b/v_b/head\n");
    return true;
}

bool PlainModel::hy4df_draft(int32_t anchor, int64_t pos, int src_row, std::string& err) {
    if (!hdf_.active) return true;
    const ModelSpec& s = spec_;
    HDfly& d = hdf_;
    const int E = d.E, QL = d.q_lora, RL = (int) s.kv_lora_rank, P = d.rope, QK = d.qk, VD = d.vd, KW = RL + P;
    const int H = d.heads, nope = d.nope, ffn = d.ffn, hc_ffn = d.hc_ffn, rank = d.lc_rank, V = d.vocab;
    const float eps = d.rms_eps;
    const int64_t room = opt_.max_cells - pos - 1;
    const int want = (int) std::min<int64_t>({(int64_t) n_mtp_, (int64_t) d.max_drafts, std::max<int64_t>(0, room)});
    if (want <= 0 || src_row < 0 || src_row >= d.tap_T) return true;
    const int R = want;
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: DFly sync failed"; return false; }
    std::vector<int32_t> hc((size_t) d.layers * (size_t) opt_.max_t, 0);
    if (!strata::gpu::copy(hc.data(), d.tap_cnt, hc.size() * 4)) {
        err = "plain model: DFly tap counts copy failed"; return false;
    }
    std::vector<int32_t> pos_h((size_t) R);
    for (int r = 0; r < R; ++r) pos_h[(size_t) r] = (int32_t) (pos + r);
    if (!strata::gpu::copy(d.posdev, pos_h.data(), pos_h.size() * 4)) {
        err = "plain model: DFly positions upload failed"; return false;
    }
    if (!embed(anchor, -1, d.host_emb.data())) { err = "plain model: DFly anchor embedding failed"; return false; }
    if (!strata::gpu::copy(d.emb0, d.host_emb.data(), (size_t) E * 4)) {
        err = "plain model: DFly anchor embedding upload failed"; return false;
    }
    auto rms = [&](const float* in, const float* w, float* out, int64_t width, int rows) {
        k::native_qsa_rms_norm_weighted(in, w, out, (int) width, rows, eps, cs_);
    };
    rms(d.emb0, d.enorm, d.cat, E, 1);
    const float* hid = d.tap_hidden + (size_t) src_row * (size_t) E;
    rms(hid, d.hnorm, d.cat + E, E, 1);
    gproj(d.eh_proj, d.cat, d.fused, 1, true, cs_);
    k::hy4flash_gate_add(d.emb0, d.fused, d.fuse_gate, E, d.X, cs_);
    if (R > 1) k::hy4flash_gate_add(d.mask, d.fused, d.gate1, E, d.X + E, cs_);
    if (R > 2) k::hy4flash_gate_add(d.mask, d.fused, d.gate2, E, d.X + 2 * E, cs_);
    for (int r = 3; r < R; ++r) k::hy4flash_copy_f32(d.mask, d.X + (size_t) r * (size_t) E, E, cs_);
    float* X = d.X;
    float* X1 = d.X1;
    const int64_t src_pos = pos - 1;
    for (int i = 0; i < d.layers; ++i) {
        const HDflyLayer& L = d.lw[(size_t) i];
        rms(X, L.in_ln, d.xn, E, R);
        gproj(L.q_a, d.xn, d.qa, R, true, cs_);
        gproj(L.kv_a, d.xn, d.kvraw, R, true, cs_);
        rms(d.qa, L.q_a_ln, d.qan, QL, R);
        gproj(L.q_b, d.qan, d.q, R, true, cs_);
        k::hy4flash_q_tail(d.q, d.posdev, d.rope_base, d.qf, H, nope, P, RL, R, cs_);
        k::hy4flash_heads_gemv_q8_0(L.k_b.data, L.k_b.type == k::kNativeQ8Rows, nope, RL, H, d.q,
                                    (int64_t) H * QK, QK, d.qabs, RL, (int64_t) R * RL, R, cs_);
        k::hy4flash_q_join(d.qabs, d.qf, H, RL, P, R, cs_);
        k::hy4flash_kv_finish(d.kvraw, L.kv_a_ln, eps, d.kvtmp, RL, P, R, cs_);
        k::Ds41Rope rq;
        rq.n_rot = P;
        rq.offset = RL;
        rq.n_ctx_orig = (int) s.context_length;
        rq.freq_base = d.rope_base;
        k::ds41_rope(d.kvtmp, d.posdev, rq, false, 1, KW, R, cs_);
        const int nctx_d = hc[(size_t) i * (size_t) opt_.max_t + (size_t) src_row];
        if (nctx_d < 0 || nctx_d > d.sel_cap) { err = "plain model: DFly bad target selection count"; return false; }
        // The engine's target selection excludes the row's own cell (the target attention adds it
        // as a one-row window); the drafter's reference selection includes it, so add it here after
        // the selected cells, then the block's own rows.
        const int nctx = nctx_d + 1;
        if (opt_.kv_int8) {
            const int64_t dl = d.kv_layers[(size_t) i];
            const int8_t* qc = h_kv_q8_codes_[(size_t) dl];
            const uint16_t* qs = h_kv_q8_scales_[(size_t) dl];
            const uint16_t* qr = h_kv_q8_rope_[(size_t) dl];
            if (qc == nullptr) { err = "plain model: DFly target INT8 KV cache missing"; return false; }
            const int64_t NG = RL / k::HY4KV_Q8_GROUP;
            if (nctx_d > 0) {
                const int32_t* ids = d.tap_ids + ((size_t) i * (size_t) opt_.max_t + (size_t) src_row) * (size_t) d.sel_cap;
                k::hy4flash_gather_rows_q8(qc, qs, qr, ids, nctx_d, RL, P, d.ctx, cs_);
            }
            if (src_pos < 0 || src_pos >= opt_.max_cells) { err = "plain model: DFly source position out of range"; return false; }
            // Dequantize the single source row into d.ctx at nctx_d
            k::hy4flash_kv_dequant_q8(qc + (size_t) src_pos * (size_t) RL,
                                      qs + (size_t) src_pos * (size_t) NG,
                                      qr + (size_t) src_pos * (size_t) P,
                                      RL, P, 1, d.ctx + (size_t) nctx_d * (size_t) KW, cs_);
            k::hy4flash_copy_f32(d.kvtmp, d.ctx + (size_t) nctx * (size_t) KW, (int64_t) R * (int64_t) KW, cs_);
        } else {
            const float* kv_cells = h_kv_[(size_t) d.kv_layers[(size_t) i]];
            if (kv_cells == nullptr) { err = "plain model: DFly target KV cache missing"; return false; }
            if (nctx_d > 0) {
                const int32_t* ids = d.tap_ids + ((size_t) i * (size_t) opt_.max_t + (size_t) src_row) * (size_t) d.sel_cap;
                k::hy4flash_gather_rows(kv_cells, ids, nctx_d, KW, KW, d.ctx, cs_);
            }
            if (src_pos < 0 || src_pos >= opt_.max_cells) { err = "plain model: DFly source position out of range"; return false; }
            k::hy4flash_copy_f32(kv_cells + (size_t) src_pos * (size_t) KW, d.ctx + (size_t) nctx_d * (size_t) KW, KW, cs_);
            k::hy4flash_copy_f32(d.kvtmp, d.ctx + (size_t) nctx * (size_t) KW, (int64_t) R * (int64_t) KW, cs_);
        }
        std::vector<int32_t> cnt_h((size_t) R);
        for (int r = 0; r < R; ++r) cnt_h[(size_t) r] = nctx + r + 1;
        if (!strata::gpu::copy(d.cnt, cnt_h.data(), cnt_h.size() * 4)) {
            err = "plain model: DFly attention counts upload failed"; return false;
        }
        const float scale = 1.0f / std::sqrt(256.0f);
        k::hy4flash_mla_attn(d.qf, d.ctx, 1, d.neg1, 1, d.ctx, KW, d.ids, d.cnt, d.cap, L.sink, scale, H, KW, RL, R,
                             d.att, d.mla_scratch, cs_);
        k::hy4flash_heads_gemv_q8_0(L.v_b.data, L.v_b.type == k::kNativeQ8Rows, RL, VD, H, d.att,
                                    (int64_t) H * KW, KW, d.vout, (int64_t) H * VD, VD, R, cs_);
        gproj(L.gate, d.xn, d.gateb, R, true, cs_);
        k::hy4flash_sigmoid_mul(d.vout, d.gateb, (int64_t) R * (int64_t) H * VD, cs_);
        gproj(L.o, d.vout, d.o, R, true, cs_);
        rms(d.o, L.post_proj_ln, d.o2, E, R);
        k::hy4flash_copy_f32(X, X1, (int64_t) R * (int64_t) E, cs_);
        k::add_inplace(X1, d.o2, (int64_t) R * (int64_t) E, cs_);
        rms(X1, L.post_attn_ln, d.xn, E, R);
        gproj(L.mlp_gate, d.xn, d.g, R, true, cs_);
        gproj(L.mlp_up, d.xn, d.u, R, true, cs_);
        k::glm5_swiglu_clamp(d.g, d.u, d.h, (int64_t) R * (int64_t) ffn, INFINITY, cs_);
        gproj(L.mlp_down, d.h, d.mlp, R, true, cs_);
        k::add_inplace(X1, d.mlp, (int64_t) R * (int64_t) E, cs_);
        std::swap(X, X1);
    }
    rms(X, d.final_norm, d.z, E, R);
    const W& hw = d.head.data != nullptr ? d.head : head_;
    gproj(hw, d.z, d.base_logits, R, false, cs_);   // the private head is Q8_0: gproj quantizes z into g_xq_
    if (!strata::gpu::stream_sync(cs_) ||
        !strata::gpu::copy(d.host_z.data(), d.z, (size_t) R * (size_t) E * 4)) {
        err = "plain model: DFly final hidden copy failed"; return false;
    }
    drafts_.clear();
    dprob_.clear();
    drafts_.reserve((size_t) R);
    dprob_.reserve((size_t) R);
    const float min_p_floor = req_spec_min_p_ >= 0.0
        ? (float) req_spec_min_p_
        : (opt_.spec_window == "min-p" ? (float) opt_.spec_min_p : -1.0f);
    for (int j = 0; j < R; ++j) {
        if (j > 0) {
            if (!embed(drafts_[(size_t) j - 1], -1, d.host_emb.data()) ||
                !strata::gpu::copy(d.emb0, d.host_emb.data(), (size_t) E * 4)) {
                err = "plain model: DFly draft embedding failed"; return false;
            }
        }
        const float* zrow = d.z + (size_t) j * (size_t) E;
        rms(zrow, d.hc_hidden_norm, d.cat, E, 1);
        rms(d.emb0, d.hc_embed_norm, d.cat + E, E, 1);
        gproj(d.hc_gate, d.cat, d.hg, 1, true, cs_);
        gproj(d.hc_up, d.cat, d.hu, 1, true, cs_);
        k::glm5_swiglu_clamp(d.hg, d.hu, d.hh, hc_ffn, INFINITY, cs_);
        gproj(d.hc_down, d.hh, d.corr, 1, true, cs_);
        k::scale_inplace(d.corr, rank, d.slot_scale[(size_t) j], cs_);
        gproj(d.lc_out, d.corr, d.delta, 1, true, cs_);
        float* row = d.base_logits + (size_t) j * (size_t) V;
        k::add_inplace(row, d.delta, V, cs_);
        if (!strata::gpu::stream_sync(cs_) ||
            !strata::gpu::copy(d.host_corr.data(), d.corr, (size_t) rank * 4) ||
            !strata::gpu::copy(d.host_logits.data(), row, (size_t) V * 4)) {
            err = "plain model: DFly head copy failed"; return false;
        }
        int32_t pick = 0;
        float best = d.host_logits[0];
        for (int t = 1; t < V; ++t)
            if (d.host_logits[(size_t) t] > best) { best = d.host_logits[(size_t) t]; pick = t; }
        drafts_.push_back(pick);
        double dot = d.conf_b[0];
        for (int e = 0; e < E; ++e)
            dot += (double) d.conf_w[(size_t) e] * (double) d.host_z[(size_t) j * (size_t) E + (size_t) e];
        for (int e = 0; e < rank; ++e)
            dot += (double) d.conf_w[(size_t) (E + e)] * (double) d.host_corr[(size_t) e];
        const float conf = (float) (1.0 / (1.0 + std::exp(-dot)));
        dprob_.push_back(conf);
        // Early-exit remaining sequential logit-correction copies once confidence drops below the min-p floor.
        if (min_p_floor > 0.0f && conf < min_p_floor) break;
    }
    return true;
}

bool PlainModel::load_hy4flash(std::string& err) {
    const ModelSpec& s = spec_;
    hy_ = true;
    if (opt_.batch_slots > 0) { err = "plain model: --batch is not supported for Hy4-flash"; return false; }
    const int64_t N = s.n_embd, QL = s.q_lora_rank, R = s.kv_lora_rank, P = s.rope_dims, QK = s.key_length_mla,
                  VD = s.value_length_mla, ID = s.idx_key_length, IH = s.idx_n_head, E = s.n_expert,
                  K = s.n_expert_used, L = s.n_layer, WIN = s.sliding_window, HM = s.n_head, LAT = exp_embd(),
                  KP = std::max<int64_t>(1, s.idx_kpool);
    // the shapes the kernels and this block are written for
    if (s.hc != kHC || HM <= 0 || N % 256 != 0 || QL % 32 != 0 || R % 32 != 0 || (QK - P) % 32 != 0 || VD % 32 != 0 ||
        LAT % 256 != 0 || K < 1 || K > 32 || E < K || WIN <= 0 || (int64_t) s.heads.size() < L) {
        err = "plain model: a Hy4-flash shape this engine's kernels are not built for";
        return false;
    }
    for (int64_t l = 0; l < L; ++l)
        if (!s.swa[(size_t) l] && !s.idx_layer[(size_t) l]) {
            err = "plain model: Hy4-flash's sparse layer " + std::to_string(l) + " has no indexer (full attention over "
                  "every cell is not built)";
            return false;
        }
    // Refuse unsupported ordinary projection types before any GPU allocation.  The trunk and the embedded NextN
    // block are separate decisions: a Q3_K/Q4_K_M trunk can be loaded with drafts off even when its blk.42 NextN
    // projections are BF16, but requesting that embedded block must fail explicitly rather than silently downgrade.
    WeightSource ws = native_store_ != nullptr ? WeightSource(*native_store_) : WeightSource(*model_);
    const GgufModel* gm = model_.get();
    if (gm != nullptr) {
        for (size_t shard = 0; shard < gm->size(); ++shard) {
            std::string type_err;
            if (!check_hy4flash_projection_types(gm->shard(shard), 0, L, type_err)) {
                err = "plain model: " + type_err;
                return false;
            }
        }
    }
    const std::string eh = "blk." + std::to_string(L) + ".nextn.eh_proj.weight";
    const bool embedded_mtp = opt_.spec >= 2 && opt_.mtp_gguf.empty() && gm != nullptr && gm->find(eh) != nullptr;
    if (embedded_mtp) {
        for (size_t shard = 0; shard < gm->size(); ++shard) {
            std::string type_err;
            if (!check_hy4flash_projection_types(gm->shard(shard), L, L + 1, type_err)) {
                err = "plain model: " + type_err +
                      " (embedded NextN); load only the text trunk with --draft off (--spec 0), or use a separately "
                      "qualified --mtp-gguf";
                return false;
            }
        }
    }
    // the prompt in chunks (plain_prompt_hy4flash.cpp) of at most kHyChunk tokens (a sliding-window layer's ring grows
    // with the chunk); XEMAYA_HY4FLASH_PROMPT=windows: through the decode windows; XEMAYA_HY4FLASH_CHUNK=N: the most
    {
        constexpr int64_t kHyChunk = 512;
        const char* v = std::getenv("XEMAYA_HY4FLASH_PROMPT");
        const char* c = std::getenv("XEMAYA_HY4FLASH_CHUNK");
        const int64_t cap = c != nullptr && std::atoll(c) >= 16 ? std::atoll(c) : kHyChunk;
        opt_.prompt_chunk = v != nullptr && std::strcmp(v, "windows") == 0 ? 0 : std::min<int64_t>(opt_.prompt_chunk, cap);
        opt_.prompt_chunk_given = true;   // no longer chunk is chosen (auto_prompt_chunk)
    }
    model_mtp_ = false;
    has_mtp_ = false;
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    {   // the routed experts' SwiGLU limit: one for every MoE layer (a process setting, before any graph)
        float lim = 0.0f;
        bool one = true, any = false;
        for (int64_t l = 0; l < L; ++l) {
            if (!s.layer_routes(l)) continue;
            const float v = (size_t) l < s.swiglu_clamp_exp.size() ? (float) s.swiglu_clamp_exp[(size_t) l] : 0.0f;
            if (!any) lim = v;
            else one = one && v == lim;
            any = true;
        }
        if (!one) { err = "plain model: the experts' SwiGLU limits differ between layers"; return false; }
        k::expert_swiglu_set_limit(lim);
    }

    {   // the embedding stays in the mapping: a token's row is dequantized on the host
        size_t at = 0;
        const TensorInfo* t = ws.find("token_embd.weight", &at);
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) N || !ws.in_bounds(*t, at)) {
            err = "plain model: token_embd.weight is missing or of another width";
            return false;
        }
        emb_type_ = (int) t->type;
        n_vocab_ = (int64_t) t->shape[1];
        emb_row_ = k::cpu::native_row_bytes(emb_type_, N);
        if (emb_row_ == 0) { err = "plain model: token_embd.weight's type has no host dequantizer"; return false; }
        emb_ = ws.data(*t, at);
        // XeMaya: a copy in RAM (371 MB at Q8_0), one for every stage that reads it: in the mapping its pages went
        // out of the page cache beside the experts' and Engram's reads, and a prompt's rows came back one NVMe read a
        // token (stage 0's 3.9K-token prompt: 730 ms).  XEMAYA_HY4FLASH_EMB_RAM=0: the mapping, as before
        static const bool emb_ram = [] {
            const char* v = std::getenv("XEMAYA_HY4FLASH_EMB_RAM");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        if (emb_ram) {
            static std::mutex mu;
            static std::map<const uint8_t*, std::vector<uint8_t>> copies;   // (the process's: the stages share one)
            const size_t bytes = (size_t) n_vocab_ * emb_row_;
            std::lock_guard<std::mutex> lock(mu);
            std::vector<uint8_t>& c = copies[emb_];
            if (c.empty()) {
                c.resize(bytes);
                std::memcpy(c.data(), emb_, bytes);
            }
            emb_ = c.data();
        }
    }
    if (last()) {   // the head: the last stage's
        if (!upload(ws, "output.weight", head_, err) || !upload_f32(ws, "output_norm.weight", (uint64_t) N, out_norm_, err) ||
            !upload_f32(ws, "output_hc_fn.weight", (uint64_t) (kHC * N * kHC), h_head_fn_, err) ||
            !upload_f32(ws, "output_hc_base.weight", kHC, h_head_base_, err) ||
            !upload_f32(ws, "output_hc_scale.weight", 1, h_head_scale_, err))
            return false;
        if (head_.n_in != N || head_.n_out != n_vocab_) {   // BF16 too (head_logits' bf16 path)
            err = "plain model: output.weight's shape or type";
            return false;
        }
    }
    hblocks_.assign((size_t) L, {});
    h_eng_local_.clear();
    for (int64_t l = 0; l < L; ++l) {
        HBlock& b = hblocks_[(size_t) l];
        b.swa = s.swa[(size_t) l];
        b.idx = s.idx_layer[(size_t) l];
        b.heads = s.heads[(size_t) l];
        b.eng = s.engram_index(l);
        if (l < lb_ || l >= le_) continue;
        if (!load_hblock(ws, l, b, err)) return false;
        if (b.eng >= 0) h_eng_local_.push_back(l);
    }
    if (!h_eng_local_.empty()) {   // the Engram tables: one tensor, read by row from the mapping (main shards, native pack or --ple-gguf)
        size_t at = 0;
        const TensorInfo* t = nullptr;
        const uint8_t* tab = nullptr;
        if (!opt_.ple_gguf.empty()) {
            try {
                engram_model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.ple_gguf));
            } catch (const std::exception& e) {
                err = std::string("plain model: --ple-gguf: ") + e.what();
                return false;
            }
            t = engram_model_->find("per_layer_token_embd.weight", &at);
            if (t != nullptr && engram_model_->in_bounds(*t, at)) tab = engram_model_->shard(at).tensor_data(*t);
        } else {
            t = ws.find("per_layer_token_embd.weight", &at);
            if (t != nullptr && ws.in_bounds(*t, at)) tab = ws.data(*t, at);
        }
        bool shape_ok = t != nullptr && t->shape.size() >= 2 && t->shape[0] == (uint64_t) s.engram_head_dim;
        if (shape_ok) {
            for (size_t d = 2; d < t->shape.size(); ++d)
                if (t->shape[d] != 1) shape_ok = false;
        }
        if (!shape_ok || tab == nullptr) {
            err = "plain model: per_layer_token_embd.weight is missing or of another width";
            return false;
        }
        d_eng_type_ = (int) t->type;
        d_eng_row_ = d_eng_type_ == kF8E4M3 ? (size_t) s.engram_head_dim
                                            : k::cpu::native_row_bytes(d_eng_type_, s.engram_head_dim);
        if (d_eng_row_ == 0) { err = "plain model: the Engram table's type has no host dequantizer"; return false; }
        d_eng_tab_ = tab;
        d_eng_rows_n_ = t->shape[1];
#if !defined(_WIN32)
        {   // XeMaya: the table (60 GB on Maya-M, more than the RAM) is read a 96-byte row at a time at random: a
            // fault reads its page only, not the 128 KiB around it (XEMAYA_HY4FLASH_ENGRAM_RANDOM=0: the default)
            const char* v = std::getenv("XEMAYA_HY4FLASH_ENGRAM_RANDOM");
            if (v == nullptr || std::strtol(v, nullptr, 10) != 0) {
                const uintptr_t page = (uintptr_t) ::sysconf(_SC_PAGESIZE);
                const uintptr_t a0 = (uintptr_t) d_eng_tab_ & ~(page - 1);
                const uintptr_t a1 = ((uintptr_t) d_eng_tab_ + (uintptr_t) (d_eng_rows_n_ * d_eng_row_) + page - 1) & ~(page - 1);
                (void) ::madvise((void*) a0, (size_t) (a1 - a0), MADV_RANDOM);
            }
        }
#endif
    }

    // the MTP draft block (--spec 2 and up): from --mtp-gguf (a file in the model's folder) or the model's own block
    // n_layer; the last stage runs it, every stage counts its experts as the tiers' last MoE layer
    const GgufModel* mm = nullptr;
    if (opt_.spec >= 2) {
        if (!opt_.mtp_gguf.empty()) {
            auto dir = [](const std::string& path) {
                const size_t cut = path.find_last_of("/\\");
                return cut == std::string::npos ? std::string(".") : path.substr(0, cut);
            };
            if (dir(opt_.mtp_gguf) != dir(opt_.gguf)) {
                err = "plain model: --mtp-gguf must be in the model's folder (the experts are read beside its shards)";
                return false;
            }
            try {
                mtp_model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.mtp_gguf));
            } catch (const std::exception& e) {
                err = std::string("plain model: --mtp-gguf: ") + e.what();
                return false;
            }
            if (mtp_model_->find(eh) == nullptr) { err = "plain model: --mtp-gguf holds no " + eh; return false; }
            mm = mtp_model_.get();
        } else if (gm != nullptr && gm->find(eh) != nullptr) {
            mm = gm;
        }
    }
    model_mtp_ = mm != nullptr;
    has_mtp_ = model_mtp_ && last();
    if (has_mtp_) {
        hblocks_.resize((size_t) L + 1);
        HBlock& b = hblocks_[(size_t) L];
        b.swa = false;
        b.idx = s.idx_top_k > 0;
        b.eng = -1;
        const TensorInfo* qb = mm->find("blk." + std::to_string(L) + ".attn_q_b.weight");
        b.heads = qb != nullptr && qb->shape.size() == 2 ? (int64_t) qb->shape[1] / QK : 0;
        if (b.heads <= 0 || b.heads > HM) { err = "plain model: the MTP block's heads"; return false; }
        if (!load_hblock(WeightSource(*mm), L, b, err, true)) return false;
        n_snap_ = opt_.spec - 1;
        n_mtp_ = n_snap_;   // (XeWay: upstream's drafts() reads n_mtp_, XeMaya's read n_snap_)
    }

    // the per-sequence state: a sliding-window layer's ring, a sparse layer's cells, indexer rows and pools
    const int64_t cells = opt_.max_cells, MT = opt_.max_t, KW = R + P;
    h_ring_ = WIN + std::max<int64_t>(MT, opt_.prompt_chunk);   // a chunk's rows all stored before its first attends
    h_pools_ = cells / KP + 1;
    h_pool_cap_ = s.idx_top_k > 0 ? s.idx_top_k / KP - 1 : 1;   // select tail: one group less, the tail besides
    h_sel_cap_ = h_pool_cap_ * KP + KP;
    if (last() && opt_.spec >= 2 && native_store_ != nullptr) {
        if (!load_dfly(err)) return false;
        if (hdf_.active) {
            n_mtp_ = std::min(opt_.spec - 1, hdf_.max_drafts);
            if (n_mtp_ < 1) hdf_.active = false;
            else opt_.spec = n_mtp_ + 1;
        }
    }
    if (!model_mtp_ && !hdf_.active && last()) opt_.spec = 0;
    h_kv_.assign((size_t) L + 1, nullptr);   // index L: the MTP block's
    h_icache_.assign((size_t) L + 1, nullptr);
    h_pooled_.assign((size_t) L + 1, nullptr);
    h_kv_q8_codes_.assign((size_t) L + 1, nullptr);
    h_kv_q8_scales_.assign((size_t) L + 1, nullptr);
    h_kv_q8_rope_.assign((size_t) L + 1, nullptr);
    auto dalloc = [&](float*& p, uint64_t floats, const char* what) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) floats * 4) || !strata::gpu::memset(d, 0, (size_t) floats * 4)) {
            err = std::string("plain model: no VRAM for ") + what;
            return false;
        }
        allocs_.push_back(d);
        p = (float*) d;
        return true;
    };
    // INT8 KV cache allocation (design: docs/HY41FLASH_KV_INT8_DESIGN.md Option B)
    auto dalloc_q8 = [&](int8_t*& codes, uint16_t*& scales, uint16_t*& rope_t, uint64_t rows, const char* what) {
        const int64_t R = s.kv_lora_rank, P = s.rope_dims;
        const int64_t NG = R / k::HY4KV_Q8_GROUP;
        void* dc = nullptr; void* ds = nullptr; void* dr = nullptr;
        if (!strata::gpu::alloc_device(&dc, (size_t) (rows * R)) ||
            !strata::gpu::alloc_device(&ds, (size_t) (rows * NG * 2)) ||
            !strata::gpu::alloc_device(&dr, (size_t) (rows * P * 2)) ||
            !strata::gpu::memset(dc, 0, (size_t) (rows * R)) ||
            !strata::gpu::memset(ds, 0, (size_t) (rows * NG * 2)) ||
            !strata::gpu::memset(dr, 0, (size_t) (rows * P * 2))) {
            err = std::string("plain model: no VRAM for ") + what;
            return false;
        }
        allocs_.push_back(dc); allocs_.push_back(ds); allocs_.push_back(dr);
        codes = (int8_t*) dc; scales = (uint16_t*) ds; rope_t = (uint16_t*) dr;
        return true;
    };
    for (int64_t l = lb_; l < le_ + (has_mtp_ ? 1 : 0); ++l) {
        const HBlock& b = hblocks_[(size_t) (l < le_ ? l : L)];
        if (l >= le_) l = L;   // the MTP block's state
        const uint64_t rows = (uint64_t) (b.swa ? h_ring_ : cells);
        if (opt_.kv_int8) {
            if (R % k::HY4KV_Q8_GROUP != 0) {
                err = "plain model: --kv int8 needs kv_lora_rank a multiple of 64";
                return false;
            }
            if (!dalloc_q8(h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l], h_kv_q8_rope_[(size_t) l],
                           rows, "the INT8 MLA cells")) return false;
        } else {
            if (!dalloc(h_kv_[(size_t) l], rows * KW, "the MLA cells")) return false;
        }
        if (b.idx && (!dalloc(h_icache_[(size_t) l], (uint64_t) (cells * 2 * ID), "the indexer's rows") ||
                      !dalloc(h_pooled_[(size_t) l], (uint64_t) (h_pools_ * ID), "the indexer's pools")))
            return false;
    }

    if (opt_.vision) {
        std::vector<int32_t> pos3((size_t) opt_.max_cells * 3);
        for (int64_t c = 0; c < opt_.max_cells; ++c)
            for (int i = 0; i < 3; ++i) pos3[(size_t) (c * 3 + i)] = (int32_t) c;
        if (!strata::gpu::alloc_device(&mrope_, pos3.size() * 4) ||
            !strata::gpu::copy(mrope_, pos3.data(), pos3.size() * 4)) {
            err = "plain model: the rotary positions' table";
            return false;
        }
        allocs_.push_back(mrope_);
        const auto& sec = s.rope_sections;
        k::mrope_table_set(mrope_, (int) s.rope_dims, sec.size() >= 3 ? (int) sec[1] : 10,
                           sec.size() >= 3 ? (int) sec[2] : 10);
    }

    // the window's buffers
    const uint64_t T = (uint64_t) MT, UN = (uint64_t) N, UK = (uint64_t) K, UH = (uint64_t) HM;
    const uint64_t RW = (uint64_t) std::max<int64_t>(1, s.engram_n_heads * s.engram_head_dim);
    const uint64_t NE = std::max<uint64_t>(1, h_eng_local_.size());
    const int64_t FW = std::max(s.n_ff, s.n_ff_shexp);
    hand_w_ = kHC * N;   // a stage hands on the four streams
    if (!mapped(T * UN * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * (uint64_t) kHyMeta * 4, (void**) &h_dmeta_, (void**) &m_dmeta_) ||
        !mapped((uint64_t) cells * 4 + 64, (void**) &h_dtok_, (void**) &m_dtok_) ||
        !mapped(NE * T * RW * 4, (void**) &h_deng_, (void**) &m_deng_) ||
        !mapped(NE * (T + 4) * 4, (void**) &h_hkeep_, (void**) &m_hkeep_) ||   // a layer's keeps: max_t rounded up to 4
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    const size_t xq = std::max({k::native_q8_1_bytes((int) N, (int) T), k::native_q8_1_bytes((int) QL, (int) T),
                                k::native_q8_1_bytes((int) FW, (int) T), k::native_q8_1_bytes((int) LAT, (int) T),
                                k::native_q8_1_bytes((int) (HM * VD), (int) T),
                                k::native_q8_1_bytes((int) std::max<uint64_t>(RW, 32), (int) T),
                                k::native_q8_1_bytes((int) std::max<int64_t>(ID, 32), (int) T),
                                k::native_q8_1_rows_bytes((int) (QK - P), (int64_t) (HM * MT)),
                                k::native_q8_1_rows_bytes((int) R, (int64_t) (HM * MT))});
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    const uint64_t UID = (uint64_t) std::max<int64_t>(ID, 1), UIH = (uint64_t) std::max<int64_t>(IH, 1);
    if (!dev(&d_meta_, T * (uint64_t) kHyMeta * 4) || !dev(&x_, T * UN * 4) || !dev(&hn_, T * UN * 4) ||
        !dev(&mix_, T * UN * 4) || !dev(&g_xq_, xq) || !dev(&g_hs_, T * kHC * UN * 4) ||
        !dev(&g_mixes_, T * (uint64_t) (k::kHcSplits * (kHMix + 1)) * 4) || !dev(&g_post_, T * kHC * 4) || !dev(&g_comb_, T * kHC * kHC * 4) ||
        !dev(&g_y_, T * UN * 4) || !dev(&d_pre_[0], T * kHC * 4) || !dev(&h_keep_, (T + 4) * 4) ||
        // the attention
        !dev(&d_qa_, T * (uint64_t) QL * 4) || !dev(&d_qr_, T * (uint64_t) QL * 4) ||
        !dev(&d_q_, T * UH * (uint64_t) QK * 4) || !dev(&d_kvr_, T * (uint64_t) KW * 4) ||
        !dev(&d_kv_, T * (uint64_t) KW * 4) || !dev(&h_qf_, T * UH * (uint64_t) KW * 4) ||
        !dev(&h_qn_, T * UH * (uint64_t) (QK - P) * 4) || !dev(&g_absT_, T * UH * (uint64_t) R * 4) ||
        !dev(&h_att_, T * UH * (uint64_t) KW * 4) || !dev(&g_latT_, T * UH * (uint64_t) R * 4) ||
        !dev(&g_voT_, T * UH * (uint64_t) VD * 4) || !dev(&g_vo_, T * UH * (uint64_t) VD * 4) ||
        !dev(&h_gate_, T * UH * (uint64_t) VD * 4) || !dev(&h_mo_, T * UN * 4) ||
        // the indexer
        !dev(&d_ikr_, T * UID * 4) || !dev(&d_ik_, T * UID * 4) || !dev(&g_ik_, T * UID * 4) ||
        !dev(&g_ig_, T * UID * 4) || !dev(&d_iq_, T * UIH * UID * 4) || !dev(&d_iw_, T * UIH * 4) ||
        !dev(&d_scores_, T * (uint64_t) h_pools_ * 4) || !dev(&h_pids_, T * (uint64_t) h_pool_cap_ * 4) ||
        !dev(&h_pcnt_, T * 4) || !dev(&d_ids_, T * (uint64_t) h_sel_cap_ * 4) || !dev(&d_cnt_, T * 4) ||
        // Engram
        !dev(&d_engr_, T * RW * 4) || !dev(&d_engkv_, T * UN * (kHC + 1) * 4) ||
        // the FFN
        !dev(&g_ffg_, T * (uint64_t) FW * 4) || !dev(&g_ffu_, T * (uint64_t) FW * 4) ||
        !dev(&rlog_, T * (uint64_t) E * 4) || !dev(&ids_, T * UK * 4) || !dev(&w_, T * UK * 4) ||
        !dev(&shared_, T * UN * 4) || !dev(&moe_out_, T * UN * 4) || !dev(&h_lat_out_, T * (uint64_t) LAT * 4) ||
        !dev(&h_mla_scratch_, (uint64_t) k::hy4flash_mla_attn_scratch((int64_t) T, (int) HM, (int) R,
                                                                       std::max<int64_t>(WIN, 1 + h_sel_cap_)) * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4) ||
        (has_mtp_ && (!dev(&mtp_h_, T * UN * 4) || !dev(&qfull_, T * 2 * UN * 4) || !dev(&mtp_hprev_, UN * 4)))) {
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    xq_ = g_xq_;   // the head's q8_1 rows (head_logits)
    {
        const char* ref = std::getenv("XEMAYA_HY4FLASH_REF");
        h_ref_ = ref != nullptr && (std::strcmp(ref, "1") == 0 || std::strcmp(ref, "attn") == 0);
        h_ref_gemv_ = ref != nullptr && (std::strcmp(ref, "1") == 0 || std::strcmp(ref, "gemv") == 0);
        h_ref_old_router_ = ref != nullptr && (std::strcmp(ref, "1") == 0 || std::strstr(ref, "router") != nullptr);
        h_ref_old_idx_ = ref != nullptr && (std::strcmp(ref, "1") == 0 || std::strstr(ref, "idx") != nullptr);
        if ((h_ref_old_router_ || h_ref_old_idx_) && root_ == this)
            std::fprintf(stderr, "strata plain: XEMAYA_HY4FLASH_REF=%s: the old router %d, the old indexer scores %d\n",
                         ref, (int) h_ref_old_router_, (int) h_ref_old_idx_);
        const char* nf = std::getenv("XEMAYA_HY4FLASH_NOFUSE");
        h_nofuse_ = nf != nullptr && std::strcmp(nf, "1") == 0;
        const char* chk = std::getenv("XEMAYA_HY4FLASH_CHECK");
        if (chk != nullptr && std::strcmp(chk, "1") == 0 &&
            !strata::gpu::alloc_device((void**) &h_check_, (size_t) (T * UH * (uint64_t) KW) * 4))
            h_check_ = nullptr;
        if ((h_ref_ || h_ref_gemv_) && root_ == this)
            std::fprintf(stderr, "strata plain: XEMAYA_HY4FLASH_REF=%s: the reference kernels for %s\n", ref,
                         h_ref_ && h_ref_gemv_ ? "the attention and wk_b / wv_b" : h_ref_ ? "the attention" : "wk_b / wv_b");
    }
    {   // iHC writes each stream's own residual back: glm5_hc_post with an identity comb
        std::vector<float> ident(T * kHC * kHC, 0.0f);
        for (uint64_t t = 0; t < T; ++t)
            for (int sd = 0; sd < kHC; ++sd) ident[(size_t) (t * kHC * kHC + sd * kHC + sd)] = 1.0f;
        if (!strata::gpu::copy(g_comb_, ident.data(), ident.size() * 4)) { err = "plain model: the comb's upload failed"; return false; }
    }
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    if (!open_experts(err)) return false;
    init_exec_slots();
    if (root_ == this) {
        int64_t n_swa = 0, n_idx = 0;
        for (int64_t l = 0; l < L; ++l) {
            n_swa += s.swa[(size_t) l];
            n_idx += s.idx_layer[(size_t) l];
        }
        std::fprintf(stderr, "strata plain: Hy4-flash, %lld blocks (%lld sliding-window, %lld sparse), %lld experts at "
                             "%lld wide, %zu Engram layers, window %lld, %lld cells; the prompt in %s of %lld\n",
                     (long long) L, (long long) n_swa, (long long) n_idx, (long long) E, (long long) LAT,
                     s.engram_layers.size(), (long long) WIN, (long long) cells,
                     opt_.prompt_chunk > 0 ? "chunks" : "windows",
                     (long long) (opt_.prompt_chunk > 0 ? opt_.prompt_chunk : opt_.max_t));
        if (model_mtp_)
            std::fprintf(stderr, "strata plain: Hy4-flash's MTP block drafts %d token(s) a window (%s)\n", opt_.spec - 1,
                         opt_.mtp_gguf.empty() ? "the model's own block" : opt_.mtp_gguf.c_str());
    }
    return true;
}

std::vector<PlainModel::StatePart> PlainModel::hy4flash_recurrent_parts() const {
    std::vector<StatePart> parts;
    if (!hy_) return parts;
    const int64_t KW = spec_.kv_lora_rank + spec_.rope_dims;
    const int64_t R = spec_.kv_lora_rank, P = spec_.rope_dims;
    const int64_t NG = R / k::HY4KV_Q8_GROUP;
    for (int64_t l = lb_; l < le_; ++l)
        if (hblocks_[(size_t) l].swa) {
            if (opt_.kv_int8) {
                parts.push_back({h_kv_q8_codes_[(size_t) l], (size_t) (h_ring_ * R)});
                parts.push_back({h_kv_q8_scales_[(size_t) l], (size_t) (h_ring_ * NG * 2)});
                parts.push_back({h_kv_q8_rope_[(size_t) l], (size_t) (h_ring_ * P * 2)});
            } else {
                parts.push_back({h_kv_[(size_t) l], (size_t) (h_ring_ * KW) * 4});
            }
        }
    return parts;
}

std::vector<PlainModel::StatePart> PlainModel::hy4flash_parts(int64_t tokens) const {
    std::vector<StatePart> parts = hy4flash_recurrent_parts();
    const ModelSpec& s = spec_;
    const int64_t KW = s.kv_lora_rank + s.rope_dims, ID = s.idx_key_length;
    const int64_t R = s.kv_lora_rank, P = s.rope_dims;
    const int64_t NG = R / k::HY4KV_Q8_GROUP;
    const int64_t pools = std::min<int64_t>(h_pools_, tokens / std::max<int64_t>(1, s.idx_kpool) + 1);
    for (int64_t l = lb_; l < le_; ++l) {
        const HBlock& b = hblocks_[(size_t) l];
        if (b.swa) continue;
        if (opt_.kv_int8) {
            parts.push_back({h_kv_q8_codes_[(size_t) l], (size_t) (tokens * R)});
            parts.push_back({h_kv_q8_scales_[(size_t) l], (size_t) (tokens * NG * 2)});
            parts.push_back({h_kv_q8_rope_[(size_t) l], (size_t) (tokens * P * 2)});
        } else {
            parts.push_back({h_kv_[(size_t) l], (size_t) (tokens * KW) * 4});
        }
        if (b.idx) {
            parts.push_back({h_icache_[(size_t) l], (size_t) (tokens * 2 * ID) * 4});
            parts.push_back({h_pooled_[(size_t) l], (size_t) (pools * ID) * 4});
        }
    }
    if (has_mtp_) {   // the MTP block's cells, indexer rows and pools
        const int64_t L = s.n_layer;
        if (opt_.kv_int8) {
            parts.push_back({h_kv_q8_codes_[(size_t) L], (size_t) (tokens * R)});
            parts.push_back({h_kv_q8_scales_[(size_t) L], (size_t) (tokens * NG * 2)});
            parts.push_back({h_kv_q8_rope_[(size_t) L], (size_t) (tokens * P * 2)});
        } else {
            parts.push_back({h_kv_[(size_t) L], (size_t) (tokens * KW) * 4});
        }
        if (h_icache_[(size_t) L] != nullptr) {
            parts.push_back({h_icache_[(size_t) L], (size_t) (tokens * 2 * ID) * 4});
            parts.push_back({h_pooled_[(size_t) L], (size_t) (pools * ID) * 4});
        }
    }
    parts.push_back({m_dtok_, (size_t) tokens * 4});
    return parts;
}

bool PlainModel::reset_hy4flash(std::string& err) {
    bool ok = true;
    const ModelSpec& s = spec_;
    const int64_t KW = s.kv_lora_rank + s.rope_dims, ID = s.idx_key_length, cells = opt_.max_cells;
    const int64_t R = s.kv_lora_rank, P = s.rope_dims;
    const int64_t NG = R / k::HY4KV_Q8_GROUP;
    for (int64_t l = lb_; l < le_; ++l) {
        const HBlock& b = hblocks_[(size_t) l];
        const int64_t rows = b.swa ? h_ring_ : cells;
        if (opt_.kv_int8) {
            ok = ok && strata::gpu::memset(h_kv_q8_codes_[(size_t) l], 0, (size_t) (rows * R)) &&
                 strata::gpu::memset(h_kv_q8_scales_[(size_t) l], 0, (size_t) (rows * NG * 2)) &&
                 strata::gpu::memset(h_kv_q8_rope_[(size_t) l], 0, (size_t) (rows * P * 2));
        } else {
            ok = ok && strata::gpu::memset(h_kv_[(size_t) l], 0, (size_t) (rows * KW) * 4);
        }
        if (b.idx)
            ok = ok && strata::gpu::memset(h_icache_[(size_t) l], 0, (size_t) (cells * 2 * ID) * 4) &&
                 strata::gpu::memset(h_pooled_[(size_t) l], 0, (size_t) (h_pools_ * ID) * 4);
    }
    if (has_mtp_) {
        const int64_t L = s.n_layer;
        if (opt_.kv_int8) {
            ok = ok && strata::gpu::memset(h_kv_q8_codes_[(size_t) L], 0, (size_t) (cells * R)) &&
                 strata::gpu::memset(h_kv_q8_scales_[(size_t) L], 0, (size_t) (cells * NG * 2)) &&
                 strata::gpu::memset(h_kv_q8_rope_[(size_t) L], 0, (size_t) (cells * P * 2));
        } else {
            ok = ok && strata::gpu::memset(h_kv_[(size_t) L], 0, (size_t) (cells * KW) * 4);
        }
        if (h_icache_[(size_t) L] != nullptr)
            ok = ok && strata::gpu::memset(h_icache_[(size_t) L], 0, (size_t) (cells * 2 * ID) * 4) &&
                 strata::gpu::memset(h_pooled_[(size_t) L], 0, (size_t) (h_pools_ * ID) * 4);
    }
    mtp_hprev_pos_ = -1;
    hdf_.tap_pos0 = -1;
    hdf_.tap_T = 0;
    std::memset(h_dtok_, 0, (size_t) opt_.max_cells * 4);
    cur_ = -1;
    drafts_.clear();
    if (!ok) err = "plain model: resetting the state failed";
    return ok;
}

bool PlainModel::hy4flash_engram_rows(const HBlock& b, int64_t p, float* dst, bool& keep) const {
    const ModelSpec& s = spec_;
    const int64_t NH = s.engram_n_heads, HD = s.engram_head_dim;
    int32_t rows[64];
    if (NH > 64 || s.engram_ngram > 16 || s.engram_ngram < 2) return false;
    bool dead = false;
    engram_hash(s, b.eng, h_dtok_, p, rows, dead);
    keep = !dead;
    for (int64_t c = 0; c < NH; ++c) {
        float* r = dst + c * HD;
        if (rows[c] < 0 || (uint64_t) rows[c] >= d_eng_rows_n_) return false;
        const uint8_t* src = d_eng_tab_ + (size_t) rows[c] * d_eng_row_;
        if (d_eng_type_ == kF8E4M3) {
            for (int64_t i = 0; i < HD; ++i) r[i] = strata::f8_e4m3_to_fp32(src[i]);
        } else if (!k::cpu::native_row_to_float(d_eng_type_, src, r, HD)) {
            return false;
        }
        // RMS-normed (the fp32 epsilon) and weighted by its head's lookup norm; a dead token's rows are 0
        double ss = 0;
        for (int64_t i = 0; i < HD; ++i) ss += (double) r[i] * r[i];
        const float inv = dead ? 0.0f : 1.0f / std::sqrt((float) (ss / (double) HD) + kEngramEps);
        const float* w = b.eng_lookup.data() + c * HD;
        for (int64_t i = 0; i < HD; ++i) r[i] = r[i] * inv * w[i];
    }
    return true;
}

void PlainModel::hy4flash_engram_prefetch(const HBlock& b, int64_t p) const {
#if !defined(_WIN32)
    const ModelSpec& s = spec_;
    const int64_t NH = s.engram_n_heads;
    int32_t rows[64];
    if (NH > 64 || s.engram_ngram > 16 || s.engram_ngram < 2) return;
    bool dead = false;
    engram_hash(s, b.eng, h_dtok_, p, rows, dead);
    if (dead) return;
    static const uintptr_t page = (uintptr_t) ::sysconf(_SC_PAGESIZE);
    for (int64_t c = 0; c < NH; ++c) {
        if (rows[c] < 0 || (uint64_t) rows[c] >= d_eng_rows_n_) continue;
        const uintptr_t a = (uintptr_t) (d_eng_tab_ + (size_t) rows[c] * d_eng_row_);
        const uintptr_t a0 = a & ~(page - 1), a1 = (a + d_eng_row_ + page - 1) & ~(page - 1);
        (void) ::madvise((void*) a0, (size_t) (a1 - a0), MADV_WILLNEED);
    }
#else
    (void) b;
    (void) p;
#endif
}

void PlainModel::hy4flash_engram_ahead(const int32_t* tokens, int T, int64_t pos) {
    if (h_eng_local_.empty() || d_eng_tab_ == nullptr) return;
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_ || p >= opt_.max_cells) return;
        const bool is_img = emb_rows_ != nullptr && p >= 0 && p < (int64_t) emb_rows_->size() && (*emb_rows_)[(size_t) p] != nullptr;
        h_dtok_[p] = is_img ? -1 : tokens[t];   // (stage_hy4flash writes the same)
    }
    for (int64_t l : h_eng_local_)
        for (int t = 0; t < T; ++t) hy4flash_engram_prefetch(hblocks_[(size_t) l], pos + t);
}

bool PlainModel::stage_hy4flash(const int32_t* tokens, int T, int64_t pos, std::string& err, bool emb) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, MT = opt_.max_t, KP = std::max<int64_t>(1, s.idx_kpool);
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "plain model: a token is out of the vocabulary"; return false; }
        if (p >= opt_.max_cells) { err = "plain model: the context is full"; return false; }
        if (emb && !embed(tokens[t], p, h_emb_ + (size_t) t * (size_t) N)) {
            err = "plain model: the embedding row could not be dequantized";
            return false;
        }
        const bool is_img = emb_rows_ != nullptr && p >= 0 && p < (int64_t) emb_rows_->size() && (*emb_rows_)[(size_t) p] != nullptr;
        h_dtok_[p] = is_img ? -1 : tokens[t];
        h_dmeta_[t] = (int32_t) p;
        h_dmeta_[MT + t] = (int32_t) (p / KP);   // the pools that end before the token's own group
    }
    const int64_t RW = s.engram_n_heads * s.engram_head_dim;
    for (size_t j = 0; j < h_eng_local_.size(); ++j)
        for (int t = 0; t < T; ++t) {
            bool keep = true;
            if (!hy4flash_engram_rows(hblocks_[(size_t) h_eng_local_[j]], pos + t,
                                      h_deng_ + ((size_t) j * (size_t) MT + (size_t) t) * (size_t) RW, keep)) {
                err = "plain model: an Engram table row could not be read";
                return false;
            }
            h_hkeep_[(size_t) j * (size_t) ((MT + 3) / 4 * 4) + (size_t) t] = keep ? 1.0f : 0.0f;
        }
    return true;
}

void PlainModel::record_hattn(const HBlock& b, int64_t l, int T, strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = b.heads, QL = s.q_lora_rank, R = s.kv_lora_rank, P = s.rope_dims,
                  QK = s.key_length_mla, NOPE = QK - P, VD = s.value_length_mla, ID = s.idx_key_length,
                  IH = s.idx_n_head, MT = opt_.max_t, KW = R + P;
    const float eps = (float) s.rms_eps;
    const int32_t* pos = d_meta_;
    k::Ds41Rope rq;   // NORM RoPE on the head's last P dims, the layer's base, no scaling
    rq.n_rot = (int) P;
    rq.freq_base = (float) (b.swa ? s.rope_base_swa : s.rope_base);
    rq.n_ctx_orig = (int) s.context_length;
    // from the block row hn_ (its q8_1 in g_xq_): q_a, kv_a, the gate, the indexer's key and head weights
    gproj(b.q_a, hn_, d_qa_, T, true, cs);
    gproj(b.kv_a, hn_, d_kvr_, T, true, cs);
    gproj(b.gate, hn_, h_gate_, T, true, cs);
    if (b.idx) {
        f32_rows(hn_, N, b.idx_k, d_ikr_, ID, T, cs);
        f32_rows(hn_, N, b.idx_proj, d_iw_, IH, T, cs);
        k::scale_inplace(d_iw_, (int64_t) T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
    }
    // the K row: the latent normed, the tail rotated; into the layer's cells (a ring for a sliding-window layer)
    const int64_t ring = b.swa ? h_ring_ : opt_.max_cells;
    const bool fused = !h_ref_ && !h_ref_gemv_ && !h_nofuse_;   // the fused kernels (XEMAYA_HY4FLASH_REF: the first ones)
    if (opt_.kv_int8) {
        // INT8 KV store: the fused kernel does RMSNorm + RoPE + group-64 int8 quantization in one pass.
        // The unfused debug path (XEMAYA_HY4FLASH_NOFUSE) uses the same kernel; there is no separate
        // finish/rope/ring_store int8 chain.
        k::hy4flash_kv_store_q8(d_kvr_, b.kv_a_norm, eps, pos, rq.freq_base,
                                h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                h_kv_q8_rope_[(size_t) l], ring, R, P, T, cs);
    } else if (fused) {
        k::hy4flash_kv_store(d_kvr_, b.kv_a_norm, eps, pos, rq.freq_base, h_kv_[(size_t) l], ring, R, P, T, cs);
    } else {
        k::hy4flash_kv_finish(d_kvr_, b.kv_a_norm, eps, d_kv_, R, P, T, cs);
        rq.offset = (int) R;
        k::ds41_rope(d_kv_, pos, rq, false, 1, KW, T, cs);
        k::ds41_ring_store(d_kv_, pos, ring, KW, T, h_kv_[(size_t) l], cs);
    }
    dprof(1, cs);
    // the query: q_b of the normed q_a, its tail rotated, its nope part through each head's wk_b
    k::native_qsa_rms_norm_weighted_q8_1(d_qa_, b.q_a_norm, d_qr_, g_xq_, (int) QL, T, eps, cs);
    gproj(b.q_b, d_qr_, d_q_, T, true, cs);
    if (b.idx) f32_rows(d_qr_, QL, b.idx_q_b, d_iq_, IH * ID, T, cs);
    const size_t kb = k::native_mmvq_weight_bytes(file_type(b.k_b.type), (int) NOPE, (int) R);
    const size_t vb = k::native_mmvq_weight_bytes(file_type(b.v_b.type), (int) R, (int) VD);
    // the heads' own matrices in one kernel each where they are Q8_0 (the files'), else a product a head
    const bool kq8 = !h_ref_gemv_ && (b.k_b.type == kQ80 || b.k_b.type == k::kNativeQ8Rows);
    const bool vq8 = !h_ref_gemv_ && (b.v_b.type == kQ80 || b.v_b.type == k::kNativeQ8Rows);
    if (fused && kq8) {   // the rotated tail straight into qf; q's nope part stays for wk_b
        k::hy4flash_q_tail(d_q_, pos, rq.freq_base, h_qf_, H, NOPE, P, R, T, cs);
    } else {
        rq.offset = (int) NOPE;
        k::ds41_rope(d_q_, pos, rq, false, H, QK, T, cs);
        k::hy4flash_q_split(d_q_, h_qn_, h_qf_, H, NOPE, P, R, T, cs);
    }
    dprof(1, cs);
    if (kq8) {   // the nope part of each head's q read in place, its absorbed row written into qf's first R
        k::hy4flash_heads_gemv_q8_0(b.k_b.data, b.k_b.type == k::kNativeQ8Rows, NOPE, R, H, d_q_, H * QK, QK, h_qf_,
                                    H * KW, KW, T, cs);
        if (h_check_ != nullptr && dprof_on_) {   // the per-head products on the same rows, compared
            k::hy4flash_q_split(d_q_, h_qn_, g_voT_, H, NOPE, P, R, T, cs);   // qn (g_voT_ as a throwaway qf)
            k::quantize_q8_1(h_qn_, g_xq_, NOPE, H * T, k::Q81Rule::Decode, cs);
            for (int64_t h = 0; h < H; ++h)
                k::native_mmvq(b.k_b.type, (const uint8_t*) b.k_b.data + h * kb,
                               g_xq_ + k::native_q8_1_rows_bytes((int) NOPE, h * T), g_absT_ + h * T * R, (int) NOPE,
                               (int) R, T, cs);
            std::vector<float> a((size_t) (T * H * KW)), c((size_t) (H * T * R));
            strata::gpu::stream_sync(cs);
            strata::gpu::copy(a.data(), h_qf_, a.size() * 4);
            strata::gpu::copy(c.data(), g_absT_, c.size() * 4);
            double md = 0, mx = 0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < H; ++h)
                    for (int64_t r = 0; r < R; ++r) {
                        const double x = a[(size_t) ((t * H + h) * KW + r)], y = c[(size_t) ((h * T + t) * R + r)];
                        md = std::max(md, std::fabs(x - y));
                        mx = std::max(mx, std::fabs(y));
                    }
            static int said = 0;
            if (said++ % 97 == 0)
                std::fprintf(stderr, "strata plain: wk_b check, block %lld, T %d: max |new - ref| %.3g of max |ref| %.3g\n",
                             (long long) l, T, md, mx);
        }
    } else {
        k::quantize_q8_1(h_qn_, g_xq_, NOPE, H * T, k::Q81Rule::Decode, cs);
        for (int64_t h = 0; h < H; ++h)
            k::native_mmvq(b.k_b.type, (const uint8_t*) b.k_b.data + h * kb,
                           g_xq_ + k::native_q8_1_rows_bytes((int) NOPE, h * T), g_absT_ + h * T * R, (int) NOPE,
                           (int) R, T, cs);
        k::hy4flash_q_join(g_absT_, h_qf_, H, R, P, T, cs);
    }
    dprof(3, cs);
    const float scale = 1.0f / std::sqrt((float) QK);
    if (b.idx) {
        // the indexer: the window's rows (value | gate of the normed key), the pools it closes, the pools' scores,
        // the top pools, their cells and the token's own group
        const int64_t KP = s.idx_kpool;
        const int32_t* nvis = d_meta_ + MT;
        k::native_qsa_rms_norm_weighted(d_ikr_, b.idx_k_norm, d_ik_, (int) ID, T, eps, cs);
        f32_rows(d_ik_, ID, b.idx_value, g_ik_, ID, T, cs);
        f32_rows(d_ik_, ID, b.idx_gate, g_ig_, ID, T, cs);
        k::hy4flash_rows_store2(g_ik_, g_ig_, pos, h_icache_[(size_t) l], ID, ID, opt_.max_cells, T, cs);
        k::hy4flash_idx_pool(h_icache_[(size_t) l], b.idx_ape, b.idx_comp_norm, eps, pos, (int) KP, (int) P,
                             rq.freq_base, h_pooled_[(size_t) l], ID, T, cs);
        k::Ds41Rope ri = rq;
        ri.offset = (int) (ID - P);
        k::ds41_rope(d_iq_, pos, ri, false, IH, ID, T, cs);
        if (h_ref_old_idx_)
            k::ds41_idx_scores(d_iq_, d_iw_, h_pooled_[(size_t) l], ID, 0, nvis, (int) IH, (int) ID, T, h_pools_,
                               d_scores_, cs);
        else
            k::hy4flash_idx_scores(d_iq_, d_iw_, h_pooled_[(size_t) l], ID, nvis, (int) IH, (int) ID, T, h_pools_,
                                   d_scores_, cs);
        k::ds41_topk(d_scores_, nvis, (int) h_pool_cap_, T, h_pools_, h_pids_, h_pcnt_, cs);
        k::hy4flash_expand_sel(h_pids_, h_pcnt_, pos, (int) KP, h_pool_cap_, d_ids_, d_cnt_, h_sel_cap_, T, cs);
        if (hdf_.active && T <= hdf_.tap_cap) {
            for (int di = 0; di < hdf_.layers; ++di) {
                if (hdf_.idx_layers[(size_t) di] != l) continue;
                const size_t cap = (size_t) hdf_.sel_cap;
                const size_t stride = (size_t) opt_.max_t;
                k::hy4flash_copy_i32(d_ids_, hdf_.tap_ids + ((size_t) di * stride) * cap, (int64_t) T * (int64_t) cap, cs);
                k::hy4flash_copy_i32(d_cnt_, hdf_.tap_cnt + (size_t) di * stride, T, cs);
            }
        }
        dprof(2, cs);
        // the token's own cell (a window of one) and the selected cells, with the sink
        if (opt_.kv_int8) {
            if (h_ref_)
                k::ds41_sink_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                     h_kv_q8_rope_[(size_t) l], ring, pos, 1, d_ids_, d_cnt_, h_sel_cap_,
                                     b.sinks, scale, (int) H, (int) R, (int) P, T, h_att_, cs);
            else
                k::hy4flash_mla_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                        h_kv_q8_rope_[(size_t) l], ring, pos, 1, d_ids_, d_cnt_,
                                        h_sel_cap_, b.sinks, scale, (int) H, (int) R, (int) P, (int) R, T,
                                        h_att_, h_mla_scratch_, cs);
        } else if (h_ref_)
            k::ds41_sink_attn(h_qf_, h_kv_[(size_t) l], ring, pos, 1, h_kv_[(size_t) l], KW, d_ids_, d_cnt_, h_sel_cap_,
                              b.sinks, scale, (int) H, (int) KW, T, h_att_, cs);
        else
            k::hy4flash_mla_attn(h_qf_, h_kv_[(size_t) l], ring, pos, 1, h_kv_[(size_t) l], KW, d_ids_, d_cnt_,
                                 h_sel_cap_, b.sinks, scale, (int) H, (int) KW, (int) R, T, h_att_, h_mla_scratch_, cs);
    } else {
        if (opt_.kv_int8) {
            if (h_ref_)
                k::ds41_sink_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                     h_kv_q8_rope_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr,
                                     nullptr, 0, b.sinks, scale, (int) H, (int) R, (int) P, T, h_att_, cs);
            else
                k::hy4flash_mla_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                        h_kv_q8_rope_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr,
                                        nullptr, 0, b.sinks, scale, (int) H, (int) R, (int) P, (int) R, T,
                                        h_att_, h_mla_scratch_, cs);
        } else if (h_ref_)
            k::ds41_sink_attn(h_qf_, h_kv_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr, 0, nullptr,
                              nullptr, 0, b.sinks, scale, (int) H, (int) KW, T, h_att_, cs);
        else
            k::hy4flash_mla_attn(h_qf_, h_kv_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr, 0, nullptr,
                                 nullptr, 0, b.sinks, scale, (int) H, (int) KW, (int) R, T, h_att_, h_mla_scratch_, cs);
    }
    if (h_check_ != nullptr && dprof_on_ && !h_ref_) {   // the two attentions on the same rows, compared
        if (opt_.kv_int8) {
            if (b.idx)
                k::ds41_sink_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                     h_kv_q8_rope_[(size_t) l], ring, pos, 1, d_ids_, d_cnt_, h_sel_cap_,
                                     b.sinks, scale, (int) H, (int) R, (int) P, T, h_check_, cs);
            else
                k::ds41_sink_attn_q8(h_qf_, h_kv_q8_codes_[(size_t) l], h_kv_q8_scales_[(size_t) l],
                                     h_kv_q8_rope_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr,
                                     nullptr, 0, b.sinks, scale, (int) H, (int) R, (int) P, T, h_check_, cs);
        } else if (b.idx)
            k::ds41_sink_attn(h_qf_, h_kv_[(size_t) l], ring, pos, 1, h_kv_[(size_t) l], KW, d_ids_, d_cnt_, h_sel_cap_,
                              b.sinks, scale, (int) H, (int) KW, T, h_check_, cs);
        else
            k::ds41_sink_attn(h_qf_, h_kv_[(size_t) l], ring, pos, (int) s.sliding_window, nullptr, 0, nullptr,
                              nullptr, 0, b.sinks, scale, (int) H, (int) KW, T, h_check_, cs);
        std::vector<float> a((size_t) (T * H * KW)), c(a.size());
        strata::gpu::stream_sync(cs);
        strata::gpu::copy(a.data(), h_att_, a.size() * 4);
        strata::gpu::copy(c.data(), h_check_, c.size() * 4);
        double md = 0, mx = 0;
        for (int64_t i = 0; i < T * H; ++i)
            for (int64_t d = 0; d < R; ++d) {
                md = std::max(md, (double) std::fabs(a[(size_t) (i * KW + d)] - c[(size_t) (i * KW + d)]));
                mx = std::max(mx, (double) std::fabs(c[(size_t) (i * KW + d)]));
            }
        static int said = 0;
        if (said++ % 97 == 0)
            std::fprintf(stderr, "strata plain: attention check, block %lld (%s), T %d: max |new - ref| %.3g of max |ref| "
                                 "%.3g\n", (long long) l, b.swa ? "window" : "sparse", T, md, mx);
    }
    dprof(4, cs);
    // each head's latent sums through its wv_b, the sigmoid gate, attn_output, the post-attention norm
    if (vq8) {   // each head's latent sums read where the attention left them, its value row written in place
        k::hy4flash_heads_gemv_q8_0(b.v_b.data, b.v_b.type == k::kNativeQ8Rows, R, VD, H, h_att_, H * KW, KW, g_vo_,
                                    H * VD, VD, T, cs);
        if (h_check_ != nullptr && dprof_on_) {
            k::hy4flash_heads_out(h_att_, g_latT_, H, R, P, T, cs);
            k::quantize_q8_1(g_latT_, g_xq_, R, H * T, k::Q81Rule::Decode, cs);
            for (int64_t h = 0; h < H; ++h)
                k::native_mmvq(b.v_b.type, (const uint8_t*) b.v_b.data + h * vb,
                               g_xq_ + k::native_q8_1_rows_bytes((int) R, h * T), g_voT_ + h * T * VD, (int) R, (int) VD,
                               T, cs);
            std::vector<float> a((size_t) (T * H * VD)), c(a.size());
            strata::gpu::stream_sync(cs);
            strata::gpu::copy(a.data(), g_vo_, a.size() * 4);
            strata::gpu::copy(c.data(), g_voT_, c.size() * 4);
            double md = 0, mx = 0;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < H; ++h)
                    for (int64_t r = 0; r < VD; ++r) {
                        const double x = a[(size_t) ((t * H + h) * VD + r)], y = c[(size_t) ((h * T + t) * VD + r)];
                        md = std::max(md, std::fabs(x - y));
                        mx = std::max(mx, std::fabs(y));
                    }
            static int said = 0;
            if (said++ % 97 == 0)
                std::fprintf(stderr, "strata plain: wv_b check, block %lld, T %d: max |new - ref| %.3g of max |ref| %.3g\n",
                             (long long) l, T, md, mx);
        }
    } else {
        k::hy4flash_heads_out(h_att_, g_latT_, H, R, P, T, cs);
        k::quantize_q8_1(g_latT_, g_xq_, R, H * T, k::Q81Rule::Decode, cs);
        for (int64_t h = 0; h < H; ++h)
            k::native_mmvq(b.v_b.type, (const uint8_t*) b.v_b.data + h * vb,
                           g_xq_ + k::native_q8_1_rows_bytes((int) R, h * T), g_voT_ + h * T * VD, (int) R, (int) VD,
                           T, cs);
        k::glm5_transpose_abd(g_voT_, g_vo_, H, T, VD, cs);
    }
    k::hy4flash_sigmoid_mul(g_vo_, h_gate_, (int64_t) T * H * VD, cs);
    gproj(b.o, g_vo_, h_mo_, T, false, cs);
    k::native_qsa_rms_norm_weighted(h_mo_, b.attn_post, mix_, (int) N, T, eps, cs);
    dprof(5, cs);
}

bool PlainModel::record_hffn(const HBlock& b, int64_t l, int64_t ml, int T, uint32_t& ring,
                             std::vector<strata::gpu::Graph*>& segs, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, E = s.n_expert, K = s.n_expert_used, LAT = exp_embd();
    const float eps = (float) s.rms_eps;
    // gate / up from hn_'s q8_1 (the dense FFN's or the shared expert's), unclamped
    auto gate_up = [&] {
        const int FW = b.ffn_gate.n_out;
        if (b.ffn_gate.type != b.ffn_up.type ||
            !k::native_mmvq_pair(b.ffn_gate.type, b.ffn_gate.data, b.ffn_up.data, g_xq_, g_ffg_, g_ffu_, (int) N, FW, T,
                                 cs)) {
            k::native_mmvq(b.ffn_gate.type, b.ffn_gate.data, g_xq_, g_ffg_, (int) N, FW, T, cs);
            k::native_mmvq(b.ffn_up.type, b.ffn_up.data, g_xq_, g_ffu_, (int) N, FW, T, cs);
        }
        return FW;
    };
    if (l < s.n_dense_lead) {
        const int FW = gate_up();
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) T * FW, kNoClamp, cs);
        gproj(b.ffn_down, g_ffg_, h_mo_, T, false, cs);
    } else {
        // the router on the full row; the shared expert's gate / up and the latent rows from its q8_1, the latent
        // into hn_ (the tiers' input), then the routed experts and the shared expert's down while the host serves
        f32_rows(hn_, N, b.router, rlog_, E, T, cs);
        const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
        if (h_ref_old_router_)
            k::glm5_router_sigmoid(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm, scale, ids_, w_, cs);
        else
            k::hy4flash_router_topk(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm, scale, ids_, w_,
                                    cs);
        const int FW = gate_up();
        if (b.routed_down.data != nullptr) gproj(b.routed_down, hn_, hn_, T, true, cs);
        moe_publish_x(ring, T, cs);
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) T * FW, kNoClamp, cs);
        gproj(b.ffn_down, g_ffg_, shared_, T, false, cs);
        dprof(6, cs);
        if (!moe_experts_x(ml, ring, T, segs, cs, err)) return false;
        if (b.routed_up.data != nullptr) {
            k::hy4flash_moe_combine(win_.parts(), w_, nullptr, h_lat_out_, LAT, (int) K, T, cs);
            gproj(b.routed_up, h_lat_out_, h_mo_, T, false, cs);
            k::add_inplace(h_mo_, shared_, (int64_t) T * N, cs);
        } else {
            k::hy4flash_moe_combine(win_.parts(), w_, shared_, h_mo_, N, (int) K, T, cs);
        }
    }
    k::native_qsa_rms_norm_weighted(h_mo_, b.ffn_post, moe_out_, (int) N, T, eps, cs);
    dprof(7, cs);
    return true;
}

bool PlainModel::record_window_hy4flash(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, MT = opt_.max_t;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps, mag = (float) s.hc_magnitude;
    if (dprof_on_) {
        strata::gpu::stream_sync(cs);
        dprof_t_ = std::chrono::steady_clock::now();
    }
    k::copy_i32_from_mapped(d_meta_, m_dmeta_, (int64_t) kHyMeta * MT, cs);
    if (first()) {   // the four streams from the embeddings
        k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
        k::glm5_hc_init(x_, g_hs_, N, T, cs);
    } else {         // as the stage before left them
        k::copy_from_mapped(g_hs_, m_in_, (int64_t) T * kHC * N, cs);
    }
    float* pre = d_pre_[0];
    // a sub-layer's read: the mixes of the streams as they are, pre for the read and post for the write after it
    // hy4flash_hc_read is one work-group a token: slower than the wide product it replaces (A/B 2026-11-20: 17.5 vs
    // 20.7 tok/s at T 1), so the streams' read keeps its three kernels
    const bool fused = false;
    auto read = [&](const float* fn, const float* scale, const float* base, const float* norm) {
        if (fused) {
            k::hy4flash_hc_read(g_hs_, fn, kHMix, scale, base, eps, hc_eps, mag, pre, g_post_, g_y_, N, T, cs);
        } else {
            if (h_nofuse_) {
                f32_rows(g_hs_, kHC * N, fn, g_mixes_, kHMix, T, cs);
                k::hy4flash_hc_mix(g_hs_, g_mixes_, kHMix, scale, base, eps, hc_eps, mag, pre, g_post_, N, T, cs);
            } else {   // the mixes split over the row (g_mixes_ holds the parts)
                k::hy4flash_hc_mix_split(g_hs_, fn, kHMix, scale, base, eps, hc_eps, mag, pre, g_post_, g_mixes_, N, T,
                                         cs);
            }
            k::ds41_hc_collapse(g_hs_, pre, g_y_, N, T, cs);
        }
        k::native_qsa_rms_norm_weighted_q8_1(g_y_, norm, hn_, g_xq_, (int) N, T, eps, cs);
    };
    uint32_t ring = 0;
    size_t eng_at = 0;
    for (int64_t l = lb_; l < le_; ++l) {
        const HBlock& b = hblocks_[(size_t) l];
        if (b.eng >= 0) {   // Engram: the staged, normed table rows through engram_kv, gated into the streams
            const int64_t RW = s.engram_n_heads * s.engram_head_dim;
            k::copy_from_mapped(d_engr_, m_deng_ + eng_at * (size_t) MT * (size_t) RW, (int64_t) T * RW, cs);
            const int64_t M4 = (MT + 3) / 4 * 4;   // copy_from_mapped's multiple of 4
            k::copy_from_mapped(h_keep_, m_hkeep_ + eng_at * (size_t) M4, M4, cs);
            gproj(b.eng_kv, d_engr_, d_engkv_, T, false, cs);
            k::hy4flash_engram_gate(g_hs_, d_engkv_, b.eng_kv_b, b.eng_gate, b.eng_gamma, b.eng_hc_scale, h_keep_,
                                    kEngramEps, N, T, cs);
            ++eng_at;
        }
        read(b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, b.attn_norm);
        dprof(0, cs);
        record_hattn(b, l, T, cs);
        k::glm5_hc_post(mix_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        read(b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, b.ffn_norm);
        dprof(0, cs);
        if (!record_hffn(b, l, s.moe_index(l), T, ring, segs_[(size_t) T], cs, err)) return false;
        k::glm5_hc_post(moe_out_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
    }
    auto report = [&] {   // XEMAYA_DECODE_PROFILE: the parts' ms a window, summed over 64 windows
        if (!dprof_on_) return;
        dprof(0, cs);
        if (++dprof_n_ % 64 != 0) return;
        double sum = 0;
        for (double v : dprof_ms_) sum += v;
        std::fprintf(stderr, "strata plain: Hy4-flash decode profile, blocks %lld..%lld, ms a window of %d (64 windows): "
                             "streams and norms %.2f, attention in %.2f, indexer %.2f, wk_b per head %.2f, attention %.2f, "
                             "wv_b per head and out %.2f, router and shared %.2f, routed experts %.2f; all %.2f\n",
                     (long long) lb_, (long long) le_ - 1, T, dprof_ms_[0] / 64, dprof_ms_[1] / 64, dprof_ms_[2] / 64,
                     dprof_ms_[3] / 64, dprof_ms_[4] / 64, dprof_ms_[5] / 64, dprof_ms_[6] / 64, dprof_ms_[7] / 64,
                     sum / 64);
        for (double& v : dprof_ms_) v = 0;
    };
    if (!last()) {
        k::copy_from_mapped(m_hand_, g_hs_, (int64_t) T * kHC * N, cs);
        report();
        return true;
    }
    // the head: its own pre over the streams, the output norm, the output projection
    if (fused) {
        k::hy4flash_hc_read(g_hs_, h_head_fn_, kHC, h_head_scale_, h_head_base_, eps, hc_eps, mag, pre, nullptr, x_, N, T,
                            cs);
    } else {
        if (h_nofuse_) {
            f32_rows(g_hs_, kHC * N, h_head_fn_, g_mixes_, kHC, T, cs);
            k::hy4flash_hc_mix(g_hs_, g_mixes_, kHC, h_head_scale_, h_head_base_, eps, hc_eps, mag, pre, nullptr, N, T,
                               cs);
        } else {
            k::hy4flash_hc_mix_split(g_hs_, h_head_fn_, kHC, h_head_scale_, h_head_base_, eps, hc_eps, mag, pre, nullptr,
                                     g_mixes_, N, T, cs);
        }
        k::ds41_hc_collapse(g_hs_, pre, x_, N, T, cs);
    }
    k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, eps, cs);
    if (hdf_.active && T <= hdf_.tap_cap) k::hy4flash_copy_f32(hn_, hdf_.tap_hidden, (int64_t) T * (int64_t) N, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    report();
    return true;
}

// llama.cpp's graph_mtp for hy_v4_flash: eh_proj([enorm(e) | hnorm(h)]), an ordinary sparse layer with a plain
// residual (no streams), the latent MoE with its post norm, the shared head's norm; its last row is the next step's h
// and its logits pick the draft
bool PlainModel::record_mtp_hy4flash(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, MT = opt_.max_t, L = s.n_layer;
    const float eps = (float) s.rms_eps;
    const HBlock& b = hblocks_[(size_t) L];
    k::copy_i32_from_mapped(d_meta_, m_dmeta_, (int64_t) kHyMeta * MT, cs);
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::native_qsa_rms_norm_weighted(x_, mtp_enorm_, hn_, (int) N, T, eps, cs);
    k::native_qsa_rms_norm_weighted(mtp_h_, mtp_hnorm_, mix_, (int) N, T, eps, cs);
    k::concat_rows(qfull_, hn_, mix_, N, T, cs);
    gproj(mtp_eh_, qfull_, x_, T, false, cs);
    k::native_qsa_rms_norm_weighted_q8_1(x_, b.attn_norm, hn_, g_xq_, (int) N, T, eps, cs);
    record_hattn(b, L, T, cs);
    k::add_inplace(x_, mix_, (int64_t) T * N, cs);
    k::native_qsa_rms_norm_weighted_q8_1(x_, b.ffn_norm, hn_, g_xq_, (int) N, T, eps, cs);
    uint32_t ring = 0;
    if (!record_hffn(b, L, n_moe_ - 1, T, ring, msegs_[(size_t) T], cs, err)) return false;
    k::add_inplace(x_, moe_out_, (int64_t) T * N, cs);
    k::native_qsa_rms_norm_weighted(x_ + (size_t) (T - 1) * N, mtp_head_norm_, hn_, (int) N, 1, eps, cs);
    k::copy_from_mapped(mtp_h_, hn_, N, cs);
    draft_logits(d_meta_ + (T - 1), cs);
    return true;
}

bool PlainModel::mtp_prompt(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    PlainModel& t = tail();
    if (t.dspark_enabled()) {
        if (T < 1) return true;
        const OnDevice on(t.dev_);
        return t.ds41_dspark_seed(t.dspark_.tap_h, pos, T, t.cs_, err);
    }
    if (!t.hy_ || !t.has_mtp_ || t.n_snap_ < 1 || T < 1) return true;
    const OnDevice on(t.dev_);
    const int64_t N = t.spec_.n_embd;
    // the MTP row at position q reads token q and the trunk's row at q - 1: the window's rows 0 .. T - 2 and, for
    // its first position, the last row of the window before it (kept in mtp_hprev_ when it was the one before)
    const bool prev = pos > 0 && t.mtp_hprev_pos_ == pos - 1;
    const int skip = prev ? 0 : 1;   // without the row before, the window's first position is left out
    const int n = T - skip;
    bool ok = true;
    if (n > 0) {
        if (prev) ok = strata::gpu::copy_async(t.mtp_h_, t.mtp_hprev_, (size_t) N * 4, t.cs_);
        if (ok && T > 1)
            ok = strata::gpu::copy_async(t.mtp_h_ + (size_t) (prev ? 1 : 0) * (size_t) N, t.hn_,
                                         (size_t) (T - 1) * (size_t) N * 4, t.cs_);
    }
    ok = ok && strata::gpu::copy_async(t.mtp_hprev_, t.hn_ + (size_t) (T - 1) * (size_t) N, (size_t) N * 4, t.cs_);
    if (!ok) { err = std::string("plain model: the MTP layer's prompt rows: ") + strata::gpu::last_error(); return false; }
    t.mtp_hprev_pos_ = pos + T - 1;
    if (n <= 0 || pos + skip + n > t.opt_.max_cells) return true;   // hn_ still holds the trunk's rows
    int32_t d = -1;
    // its drafts are not used: the rows fill the MTP block's cells (positions pos + skip ..)
    const size_t keep = t.dprob_.size();
    if (!t.mtp_run(n, tokens + skip, pos + skip, &d, err)) return false;
    t.dprob_.resize(keep);
    // spec_start reads the trunk's last row from mtp_h_ (the MTP run left its own there, and its scratch in hn_)
    if (!strata::gpu::copy_async(t.mtp_h_, t.mtp_hprev_, (size_t) N * 4, t.cs_) || !strata::gpu::stream_sync(t.cs_)) {
        err = std::string("plain model: the MTP layer's prompt rows: ") + strata::gpu::last_error();
        return false;
    }
    t.mtp_h_set_ = true;
    return true;
}

}  // namespace strata::core
