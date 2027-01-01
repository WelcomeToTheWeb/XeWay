// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_ds41.cpp - DeepSeek-V4.1-Flash (deepseek41) in PlainModel (plain_model.hpp).
//
// The block follows llama.cpp's deepseek41 graph (src/models/deepseek41.cpp, deepseek4.cpp, src/llama-graph.cpp and
// src/llama-kv-cache-dsv4.cpp at master 8642541b2; MIT License, Copyright (c) 2023-2026 The ggml authors, see
// third_party/main/ggml/LICENSE) step for step, as src/reference/ds41_host.cpp does on the host:
//
//   streams:  four copies of the embedding; an Engram layer first adds its gated n-gram rows to them.  Before the
//             attention and before the FFN the mixes hc_fn . flat give post and comb for the write after it (glm5.hpp)
//             and pre; the row a sub-layer reads is the streams collapsed with the pre of the sub-layer before
//             (layer 0's attention reads stream 0), so pre lags one sub-layer behind
//   MQA:      qr = rms_norm(q_a(h)); q = q_b(qr) per head, kv = rms_norm(kv(h)), both rotated (YaRN on the last 64
//             dims; a compressed layer's base and scaling); kv into the layer's ring.  A KV-source layer compresses
//             each block of `ratio` positions (softmax gate per dim, RMSNorm) into a row with its index key; a top-k
//             source layer scores the visible rows with the lightning indexer (through the candidate blocks) and keeps
//             the best 512.  Attention with sinks over the window's raw rows and the selected compressed rows (K = V),
//             rotated back, then the grouped low-rank output (8 groups through o_a, then o_b)
//   FFN:      the sqrt-softplus router (k experts, weights normalized and scaled), the routed experts through the
//             engine's tiers, the shared expert; every SwiGLU clamped
//
// The per-sequence state lives in device buffers (the rings, the open blocks, the compressed caches), and the host
// stages each window's positions, visible-row counts and Engram table rows, so one recorded graph a window size serves
// every position.  The prompt runs in chunks (src/prefill/plain_prompt_ds41.cpp); the model has no MTP layer.
#include "strata/core/plain_model.hpp"
#include "plain_ds41_rope.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/xeway_tensor_store.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/ds41.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/swiglu_clamp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/platform/mapped_file.hpp"

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kHC = 4, kMix = (2 + kHC) * kHC;
constexpr int kBF16 = 30;
constexpr int kQ6K = 14, kQ80 = 8;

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

}  // namespace

bool PlainModel::load_dblock(const WeightSource& m, int64_t l, DBlock& b, std::string& err) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const int64_t H = s.n_head, D = s.key_length, QL = s.q_lora_rank, G = s.o_group_count, OL = s.o_lora_rank;
    const int64_t ID = s.idx_key_length, IH = s.idx_n_head, FS = s.n_ff_shexp;
    const std::string p = "blk." + std::to_string(l) + ".";
    auto bad = [&](const char* what) {
        err = "plain model: block " + std::to_string(l) + "'s " + what + " have other shapes";
        return false;
    };
    if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err) ||
        !upload_f32(m, p + "ffn_norm.weight", N, b.ffn_norm, err) ||
        !upload_f32(m, p + "hc_attn_fn.weight", kHC * N * kMix, b.hc_attn_fn, err) ||
        !upload_f32(m, p + "hc_attn_base.weight", kMix, b.hc_attn_base, err) ||
        !upload_f32(m, p + "hc_attn_scale.weight", 3, b.hc_attn_scale, err) ||
        !upload_f32(m, p + "hc_ffn_fn.weight", kHC * N * kMix, b.hc_ffn_fn, err) ||
        !upload_f32(m, p + "hc_ffn_base.weight", kMix, b.hc_ffn_base, err) ||
        !upload_f32(m, p + "hc_ffn_scale.weight", 3, b.hc_ffn_scale, err))
        return false;
    if (!upload(m, p + "attn_q_a.weight", b.q_a, err) || !upload(m, p + "attn_q_b.weight", b.q_b, err) ||
        !upload(m, p + "attn_kv.weight", b.kv, err) || !upload(m, p + "attn_output_a.weight", b.o_a, err) ||
        !upload(m, p + "attn_output_b.weight", b.o_b, err) ||
        !upload_f32(m, p + "attn_q_a_norm.weight", (uint64_t) QL, b.q_a_norm, err) ||
        !upload_f32(m, p + "attn_kv_a_norm.weight", (uint64_t) D, b.kv_norm, err) ||
        !upload_f32(m, p + "attn_sinks.weight", (uint64_t) H, b.sinks, err))
        return false;
    if ((uint64_t) b.q_a.n_in != N || b.q_a.n_out != QL || b.q_b.n_in != QL || b.q_b.n_out != H * D ||
        (uint64_t) b.kv.n_in != N || b.kv.n_out != D || b.o_a.n_in != H * D / G || b.o_a.n_out != OL * G ||
        b.o_b.n_in != G * OL || (uint64_t) b.o_b.n_out != N)
        return bad("attention projections");
    if (b.kv_src == l) {
        if (!upload_f32(m, p + "attn_compressor_kv.weight", N * (uint64_t) D, b.comp_kv, err) ||
            !upload_f32(m, p + "attn_compressor_norm.weight", (uint64_t) D, b.comp_norm, err) ||
            (b.ratio > 1 && !upload_f32(m, p + "attn_compressor_gate.weight", N * (uint64_t) D, b.comp_gate, err)) ||
            !upload_f32(m, p + "indexer.attn_k.weight", (uint64_t) (D * ID), b.idx_k, err) ||
            !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err))
            return false;
    }
    if (b.topk_src == l) {
        if (!upload_f32(m, p + "indexer.attn_q_b.weight", (uint64_t) (QL * IH * ID), b.idx_q_b, err) ||
            !upload_f32(m, p + "indexer.proj.weight", N * (uint64_t) IH, b.idx_proj, err))
            return false;
    }
    if (b.eng >= 0) {
        if (!upload(m, p + "engram_kv.weight", b.eng_kv, err) ||
            !upload_f32(m, p + "engram_gate.weight", N * kHC, b.eng_gate, err))
            return false;
        if (b.eng_kv.n_in != s.engram_n_heads * s.engram_head_dim || (uint64_t) b.eng_kv.n_out != N * (kHC + 1))
            return bad("Engram projection");
    }
    if (!upload(m, p + "ffn_gate_shexp.weight", b.ffn_gate, err) || !upload(m, p + "ffn_up_shexp.weight", b.ffn_up, err) ||
        !upload(m, p + "ffn_down_shexp.weight", b.ffn_down, err) ||
        !upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err) ||
        !upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err))
        return false;
    if (m.find(p + "exp_probs_b_vl.bias") != nullptr &&
        !upload_f32(m, p + "exp_probs_b_vl.bias", E, b.router_b_vl, err))
        return false;
    if ((uint64_t) b.ffn_gate.n_in != N || b.ffn_gate.n_out != FS || (uint64_t) b.ffn_up.n_in != N ||
        b.ffn_up.n_out != FS || b.ffn_down.n_in != FS || (uint64_t) b.ffn_down.n_out != N)
        return bad("shared expert");
    b.clamp = (size_t) l < s.swiglu_clamp_shexp.size() ? (float) s.swiglu_clamp_shexp[(size_t) l] : 0.0f;
    // the native matrix-vector kernels' formats only (the files keep these in Q8_0 and Q5_K)
    for (const W* w : {&b.q_a, &b.q_b, &b.kv, &b.o_a, &b.o_b, &b.eng_kv, &b.ffn_gate, &b.ffn_up, &b.ffn_down})
        if (w->data != nullptr && (w->type == kBF16 || w->n_in % 32 != 0)) {
            err = "plain model: block " + std::to_string(l) + " has a BF16 projection the DeepSeek-V4.1 block does not "
                  "take yet";
            return false;
        }
    return true;
}

bool PlainModel::load_ds41(std::string& err) {
    const ModelSpec& s = spec_;
    ds_ = true;
    if (opt_.kv_int8) { err = "plain model: --kv int8 is not available for DeepSeek-V4.1-Flash"; return false; }
    const int64_t N = s.n_embd, H = s.n_head, D = s.key_length, QL = s.q_lora_rank, G = s.o_group_count,
                  OL = s.o_lora_rank, ID = s.idx_key_length, IH = s.idx_n_head, FS = s.n_ff_shexp, E = s.n_expert,
                  K = s.n_expert_used, L = s.n_layer, WIN = s.sliding_window;
    // the shapes the kernels and this block are written for
    if (s.hc != kHC || H <= 0 || D <= 0 || D % 32 != 0 || N % 256 != 0 || QL % 32 != 0 || (H * D / G) % 32 != 0 ||
        (G * OL) % 32 != 0 || FS <= 0 || FS % 32 != 0 || K < 1 || K > 15 || E < K || ID <= 0 || IH <= 0 || WIN <= 0 ||
        s.n_dense_lead != 0 || (int64_t) s.compress_ratios.size() < L) {
        err = "plain model: a DeepSeek-V4.1-Flash shape this engine's kernels are not built for";
        return false;
    }
    // the prompt in chunks (plain_prompt_ds41.cpp) of at most kDsChunk tokens: the rings, the scores and the
    // attention's rows grow with the chunk.  XEMAYA_DS41_PROMPT=windows: through the decode windows.
    {
        constexpr int64_t kDsChunk = 1024;
        const char* v = std::getenv("XEMAYA_DS41_PROMPT");
        const char* c = std::getenv("XEMAYA_DS41_CHUNK");
        const int64_t cap = c != nullptr && std::atoll(c) >= 16 ? std::atoll(c) : kDsChunk;
        opt_.prompt_chunk = v != nullptr && std::strcmp(v, "windows") == 0 ? 0 : std::min<int64_t>(opt_.prompt_chunk, cap);
        opt_.prompt_chunk_given = true;   // no longer chunk is chosen (auto_prompt_chunk)
    }
    model_mtp_ = false;
    has_mtp_ = false;
    d_ratios_.clear();
    for (int64_t l = 0; l < L; ++l) {
        const int64_t r = s.compress_ratios[(size_t) l];
        if (r > 8) { err = "plain model: a compress ratio above 8"; return false; }
        if (r > 0 && std::find(d_ratios_.begin(), d_ratios_.end(), r) == d_ratios_.end()) d_ratios_.push_back(r);
    }
    if ((int) d_ratios_.size() > kDsRatios) { err = "plain model: more than 4 distinct compress ratios"; return false; }
    // a layer split cuts anywhere: what the blocks after a cut read of the blocks before it (a KV source's compressed
    // rows, a selection, the candidate blocks) crosses with the streams (DsCarry)
    d_in_ = DsCarry();
    d_out_ = DsCarry();
    if ((!first() && !ds41_carry(lb_, d_in_, err)) || (!last() && !ds41_carry(le_, d_out_, err))) return false;
    {
        const int64_t w[kDsHSections] = {kHC * N, kHC, D, ID, std::max<int64_t>(1, s.idx_top_k), 1,
                                         std::max<int64_t>(1, s.cand_topk_blocks), 1};
        d_hoff_[0] = 0;
        for (int k = 0; k < kDsHSections; ++k) d_hoff_[k + 1] = d_hoff_[k] + w[k];
    }
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    {   // the routed experts' SwiGLU limit: one for every MoE layer (a process setting, before any graph)
        float lim = 0.0f;
        bool one = true;
        for (int64_t l = 0; l < L; ++l) {
            const float v = (size_t) l < s.swiglu_clamp_exp.size() ? (float) s.swiglu_clamp_exp[(size_t) l] : 0.0f;
            if (l == 0) lim = v;
            else one = one && v == lim;
        }
        if (!one) { err = "plain model: the experts' SwiGLU limits differ between layers"; return false; }
        k::expert_swiglu_set_limit(lim);
    }

    WeightSource ws = native_store_ != nullptr ? WeightSource(*native_store_) : WeightSource(*model_);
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
    }
    if (last()) {   // the head: the last stage's
        if (!upload(ws, "output.weight", head_, err) || !upload_f32(ws, "output_norm.weight", (uint64_t) N, out_norm_, err))
            return false;
        if (head_.n_in != N || head_.n_out != n_vocab_ || head_.type == kBF16) {
            err = "plain model: output.weight's shape or type";
            return false;
        }
    }
    dblocks_.assign((size_t) L, {});
    d_eng_local_.clear();
    for (int64_t l = 0; l < L; ++l) {
        DBlock& b = dblocks_[(size_t) l];
        b.ratio = s.compress_ratios[(size_t) l];
        b.kv_src = b.ratio ? s.kv_src[(size_t) l] : -1;
        b.topk_src = b.ratio ? s.topk_src[(size_t) l] : -1;
        b.eng = s.engram_index(l);
        if (l < lb_ || l >= le_) continue;
        if (!load_dblock(ws, l, b, err)) return false;
        if (b.eng >= 0) d_eng_local_.push_back(l);
    }
    // Optional VL routing biases stored alongside the native vision sidecar (vision.txt / vision.bin), so attaching
    // vision to a prebuilt 501 GB pack provides exact DeepSeek-V4.1 image-span routing without rewriting tensors.bin.
    {
        const std::string vidx = opt_.gguf + "/vision.txt";
        const std::string vbin = opt_.gguf + "/vision.bin";
        bool need_vl = false;
        for (int64_t l = lb_; l < le_; ++l)
            if (dblocks_[(size_t) l].router_b_vl == nullptr) need_vl = true;
        if (need_vl && std::filesystem::is_regular_file(vidx) && std::filesystem::is_regular_file(vbin)) {
            try {
                platform::MappedFile vmap(vbin);
                std::ifstream vf(vidx, std::ios::binary);
                std::string line;
                while (std::getline(vf, line)) {
                    if (line.empty() || line[0] == '#') continue;
                    std::istringstream is(line);
                    std::string name, dtype, shape_s;
                    uint64_t off = 0, bytes = 0;
                    if (!(is >> name >> dtype >> shape_s >> off >> bytes)) continue;
                    if (name.rfind("layers.", 0) != 0) continue;
                    const std::string suf = ".ffn.gate.bias_vl";
                    if (name.size() <= 7 + suf.size() ||
                        name.compare(name.size() - suf.size(), suf.size(), suf) != 0)
                        continue;
                    const int64_t l = std::stoll(name.substr(7, name.size() - 7 - suf.size()));
                    if (l < lb_ || l >= le_ || dblocks_[(size_t) l].router_b_vl != nullptr) continue;
                    if (off > vmap.size() || bytes > vmap.size() - off) continue;
                    std::vector<float> bv((size_t) E);
                    if (dtype == "F32" && bytes >= (uint64_t) E * 4) {
                        std::memcpy(bv.data(), vmap.data() + off, (size_t) E * 4);
                    } else if (dtype == "BF16" && bytes >= (uint64_t) E * 2) {
                        const auto* raw = reinterpret_cast<const uint16_t*>(vmap.data() + off);
                        for (int64_t e = 0; e < E; ++e) bv[(size_t) e] = k::f32_from_bf16(raw[e]);
                    } else {
                        continue;
                    }
                    float* dev_b = nullptr;
                    if (!strata::gpu::alloc_device(&dev_b, (size_t) E * 4) ||
                        !strata::gpu::copy_async(dev_b, bv.data(), (size_t) E * 4, cs_)) {
                        err = "plain model: uploading VL routing bias failed";
                        return false;
                    }
                    allocs_.push_back(dev_b);
                    dblocks_[(size_t) l].router_b_vl = dev_b;
                }
            } catch (const std::exception&) {
                // optional sidecar bias: leave router_b_vl null on read error (falls back to text router_b)
            }
        }
    }
    if (!d_eng_local_.empty()) {   // the Engram tables: one tensor, read by row from the mapping
        size_t at = 0;
        const TensorInfo* t = nullptr;
        const uint8_t* tab = nullptr;
        bool from_gguf = false;
        if (!opt_.engram_gguf.empty()) {   // the table in a GGUF of its own (--engram-gguf, ISTA-DASLab's part)
            try {
                // ISTA-DASLab publish the table as a sixth file whose split keys (split.count 6, split.no 5, 1,043
                // tensors) describe a set the five published backbone shards (split.count 5, 1,042 tensors) do not
                // form: it is read as a part of its own, and in_bounds still holds its bytes to this file
                engram_model_ = std::make_unique<GgufModel>(GgufModel::part(opt_.engram_gguf));
            } catch (const std::exception& e) {
                err = std::string("plain model: --engram-gguf: ") + e.what();
                return false;
            }
            t = engram_model_->find("per_layer_token_embd.weight", &at);
            if (t != nullptr && engram_model_->in_bounds(*t, at)) tab = engram_model_->shard(at).tensor_data(*t);
            from_gguf = true;
        } else {
            t = ws.find("per_layer_token_embd.weight", &at);
            if (t != nullptr && ws.in_bounds(*t, at)) tab = ws.data(*t, at);
        }
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) s.engram_head_dim || tab == nullptr) {
            err = from_gguf
                      ? "plain model: --engram-gguf holds no per_layer_token_embd.weight of the model's width"
                      : "plain model: per_layer_token_embd.weight is missing or of another width";
            return false;
        }
        d_eng_type_ = (int) t->type;
        d_eng_row_ = k::cpu::native_row_bytes(d_eng_type_, s.engram_head_dim);
        if (d_eng_row_ == 0) { err = "plain model: the Engram table's type has no host dequantizer"; return false; }
        d_eng_tab_ = tab;
        d_eng_rows_n_ = t->shape[1];
    }

    // the per-sequence state
    const int64_t cells = opt_.max_cells, MT = opt_.max_t;
    d_ring_ = WIN + std::max<int64_t>(MT, opt_.prompt_chunk);
    d_raw_.assign((size_t) L, nullptr);
    d_cstate_.assign((size_t) L, nullptr);
    d_cstate_hist_.assign((size_t) L, nullptr);
    d_comp_.assign((size_t) L, nullptr);
    d_rows_.assign((size_t) L, 0);
    d_score_stride_ = 1;
    // a KV source's compressed cache: this stage's own blocks', and its copy of the one carried over the cut before it
    auto comp_cache = [&](int64_t l) {
        d_rows_[(size_t) l] = cells / dblocks_[(size_t) l].ratio + 1;
        d_score_stride_ = std::max(d_score_stride_, d_rows_[(size_t) l]);
        float* c = nullptr;
        if (!strata::gpu::alloc_device(&c, (size_t) (d_rows_[(size_t) l] * (D + ID)) * 4)) {
            err = "plain model: no VRAM for the compressed KV caches (" + std::to_string(d_rows_[(size_t) l]) + " rows)";
            return false;
        }
        allocs_.push_back(c);
        d_comp_[(size_t) l] = c;
        return true;
    };
    if (d_in_.kv >= 0 && !comp_cache(d_in_.kv)) return false;
    for (int64_t l = lb_; l < le_; ++l) {
        const DBlock& b = dblocks_[(size_t) l];
        float* p = nullptr;
        if (!strata::gpu::alloc_device(&p, (size_t) (d_ring_ * D) * 4)) { err = "plain model: no VRAM for the KV rings"; return false; }
        allocs_.push_back(p);
        d_raw_[(size_t) l] = p;
        if (b.kv_src != l) continue;
        float* st = nullptr;
        if (!comp_cache(l)) return false;
        const size_t st_floats = (size_t) (std::max<int64_t>(1, b.ratio - 1) * 2 * D);
        if (!strata::gpu::alloc_device(&st, st_floats * 4)) {
            err = "plain model: no VRAM for the compressor's open blocks";
            return false;
        }
        allocs_.push_back(st);
        d_cstate_[(size_t) l] = st;
        if (b.ratio > 1) {
            float* hist = nullptr;
            if (!strata::gpu::alloc_device(&hist, (size_t) MT * st_floats * 4)) {
                err = "plain model: no VRAM for the compressor's rollback history";
                return false;
            }
            allocs_.push_back(hist);
            d_cstate_hist_[(size_t) l] = hist;
        }
    }
    const int64_t bs = std::max<int64_t>(1, s.cand_block_size);
    d_blk_stride_ = (d_score_stride_ + bs - 1) / bs;
    const int64_t cand_k = std::max<int64_t>(1, s.cand_topk_blocks), top_k = std::max<int64_t>(1, s.idx_top_k);

    // the window's buffers
    const uint64_t T = (uint64_t) MT, UN = (uint64_t) N, UK = (uint64_t) K;
    const uint64_t T4 = (T + 3) & ~uint64_t(3);   // copy_from_mapped requires n % 4 == 0
    const uint64_t GI = (uint64_t) (H * D / G), RW = (uint64_t) (s.engram_n_heads * s.engram_head_dim);
    hand_w_ = d_hoff_[kDsHSections];   // a stage hands on the four streams, the lagging pre and its cut's carry
    if (!mapped(T * UN * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * (uint64_t) kDsMeta * 4, (void**) &h_dmeta_, (void**) &m_dmeta_) ||
        !mapped((uint64_t) cells * 4 + 64, (void**) &h_dtok_, (void**) &m_dtok_) ||
        !mapped(T * kHC * 4, (void**) &h_done_, (void**) &m_done_) ||
        !mapped(T4 * 4, (void**) &h_dkeep_, (void**) &m_dkeep_) ||
        !mapped(T * 4, (void**) &h_dvl_, (void**) &m_dvl_) ||
        (!d_eng_local_.empty() &&
         !mapped((uint64_t) d_eng_local_.size() * T * RW * 4, (void**) &h_deng_, (void**) &m_deng_)) ||
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    for (uint64_t t = 0; t < T4; ++t) h_dkeep_[t] = 1.0f;
    for (uint64_t t = 0; t < T; ++t) {
        h_done_[t * kHC] = 1.0f;
        h_dvl_[t] = 0;
    }
    const size_t xq = std::max({k::native_q8_1_bytes((int) N, (int) T), k::native_q8_1_bytes((int) QL, (int) T),
                                k::native_q8_1_bytes((int) FS, (int) T), k::native_q8_1_bytes((int) (G * OL), (int) T),
                                k::native_q8_1_bytes((int) std::max<uint64_t>(RW, 32), (int) T),
                                k::native_q8_1_rows_bytes((int) GI, (int64_t) (G * T))});
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    const uint64_t HD = (uint64_t) (H * D);
    if (!dev(&d_meta_, T * (uint64_t) kDsMeta * 4) || !dev(&d_dkeep_, T4 * 4) || !dev(&d_dvl_, T * 4) ||
        !dev(&x_, T * UN * 4) || !dev(&hn_, T * UN * 4) ||
        !dev(&mix_, T * UN * 4) || !dev(&g_xq_, xq) || !dev(&g_hs_, T * kHC * UN * 4) || !dev(&g_mixes_, T * kMix * 4) ||
        !dev(&g_post_, T * kHC * 4) || !dev(&g_comb_, T * kHC * kHC * 4) || !dev(&g_y_, T * UN * 4) ||
        !dev(&d_pre_[0], T * kHC * 4) || !dev(&d_pre_[1], T * kHC * 4) || !dev(&d_pre_[2], T * kHC * 4) ||
        // the attention
        !dev(&d_qa_, T * (uint64_t) QL * 4) || !dev(&d_qr_, T * (uint64_t) QL * 4) || !dev(&d_q_, T * HD * 4) ||
        !dev(&d_kvr_, T * (uint64_t) D * 4) || !dev(&d_kv_, T * (uint64_t) D * 4) || !dev(&d_cv_, T * (uint64_t) D * 4) ||
        !dev(&d_cg_, T * (uint64_t) D * 4) || !dev(&d_lat_, T * (uint64_t) D * 4) ||
        !dev(&d_ikr_, T * (uint64_t) ID * 4) || !dev(&d_ik_, T * (uint64_t) ID * 4) ||
        !dev(&d_iq_, T * (uint64_t) (IH * ID) * 4) || !dev(&d_iw_, T * (uint64_t) IH * 4) ||
        !dev(&d_scores_, T * (uint64_t) d_score_stride_ * 4) || !dev(&d_bmax_, T * (uint64_t) d_blk_stride_ * 4) ||
        !dev(&d_ids_, T * (uint64_t) top_k * 4) || !dev(&d_cnt_, T * 4) || !dev(&d_cand_, T * (uint64_t) cand_k * 4) ||
        !dev(&d_ncand_, T * 4) || !dev(&d_att_, T * HD * 4) || !dev(&d_attT_, T * HD * 4) ||
        !dev(&d_oaT_, T * (uint64_t) (G * OL) * 4) || !dev(&d_oa_, T * (uint64_t) (G * OL) * 4) ||
        !dev(&d_engr_, T * std::max<uint64_t>(RW, 1) * 4) || !dev(&d_engkv_, T * UN * (kHC + 1) * 4) ||
        // the FFN
        !dev(&g_ffg_, T * (uint64_t) FS * 4) || !dev(&g_ffu_, T * (uint64_t) FS * 4) || !dev(&rlog_, T * (uint64_t) E * 4) ||
        !dev(&ids_, T * UK * 4) || !dev(&w_, T * UK * 4) || !dev(&shared_, T * UN * 4) || !dev(&moe_out_, T * UN * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4)) {
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    xq_ = g_xq_;   // the head's q8_1 rows (head_logits)
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    if (last() && opt_.spec > 1 && opt_.draft != "off") {
        if (!load_dspark(err)) return false;
        if (dspark_.active) {
            n_mtp_ = std::min({opt_.spec - 1, dspark_.max_drafts, (int) opt_.max_t - 1});
            if (n_mtp_ < 1) dspark_.active = false;
        }
    }
    if (last() && !dspark_.active) opt_.spec = 0;
    if (!open_experts(err)) return false;
    // every window slot the generic loaders size (stage_forward checks all eleven): sizing four here
    // left sexec_, ssegs_, rexec_, mrexec_, exec_tw_, rexec_tw_ and sexec_qsa_mode_ empty, so the first
    // one-row window failed with "window graph slots are not initialized for T=1"
    init_exec_slots();
    if (root_ == this) {
        int64_t n_kv = 0, n_idx = 0;
        for (int64_t l = 0; l < L; ++l) {
            n_kv += s.compress_ratios[(size_t) l] && s.kv_src[(size_t) l] == l;
            n_idx += s.compress_ratios[(size_t) l] && s.topk_src[(size_t) l] == l;
        }
        std::fprintf(stderr, "strata plain: DeepSeek-V4.1-Flash, %lld blocks (%lld KV-source, %lld top-k source), %lld "
                             "experts, %zu Engram layers, window %lld, %lld cells; the prompt in %s of %lld\n",
                     (long long) L, (long long) n_kv, (long long) n_idx, (long long) E, s.engram_layers.size(),
                     (long long) WIN, (long long) cells, opt_.prompt_chunk > 0 ? "chunks" : "windows",
                     (long long) (opt_.prompt_chunk > 0 ? opt_.prompt_chunk : opt_.max_t));
    }
    return true;
}

bool PlainModel::ds41_carry(int64_t c, DsCarry& carry, std::string& err) const {
    const ModelSpec& s = spec_;
    carry = DsCarry();
    for (int64_t l = c; l < s.n_layer; ++l) {
        const int64_t r = s.compress_ratios[(size_t) l];
        if (r <= 0) continue;
        const int64_t kv = s.kv_src[(size_t) l];
        if (kv < c) {
            if (carry.kv >= 0 && carry.kv != kv) {
                err = "plain model: DeepSeek-V4.1-Flash cannot be split before block " + std::to_string(c) +
                      " (the blocks after it read two compressed caches made before it)";
                return false;
            }
            carry.kv = kv;
        }
        carry.ids = carry.ids || s.topk_src[(size_t) l] < c;
        carry.cand = carry.cand || (s.topk_src[(size_t) l] == l && s.cand_src >= 0 && s.cand_src < c &&
                                    s.compress_ratios[(size_t) s.cand_src] == r);
    }
    return true;
}

std::vector<PlainModel::StatePart> PlainModel::ds41_recurrent_parts() const {
    if (hy_) return hy4flash_recurrent_parts();   // XeMaya: Hy4-flash's rings, through the same callers
    std::vector<StatePart> parts;
    if (!ds_) return parts;
    const int64_t D = spec_.key_length;
    for (int64_t l = lb_; l < le_; ++l) {
        parts.push_back({d_raw_[(size_t) l], (size_t) (d_ring_ * D) * 4});
        if (d_cstate_[(size_t) l] != nullptr)
            parts.push_back({d_cstate_[(size_t) l],
                             (size_t) (std::max<int64_t>(1, dblocks_[(size_t) l].ratio - 1) * 2 * D) * 4});
    }
    if (dspark_.active) {
        for (int m = 0; m < dspark_.layers; ++m)
            if (dspark_.lw[(size_t) m].win_kv != nullptr)
                parts.push_back({dspark_.lw[(size_t) m].win_kv, (size_t) (dspark_.win * D) * 4});
    }
    return parts;
}

bool PlainModel::reset_ds41(std::string& err) {
    bool ok = true;
    const int64_t D = spec_.key_length, ID = spec_.idx_key_length;
    for (const StatePart& p : ds41_recurrent_parts()) ok = ok && strata::gpu::memset(p.dev, 0, p.bytes);
    for (int64_t l = 0; l < le_; ++l)   // the stage's own caches and its copy of a carried one
        if (d_comp_[(size_t) l] != nullptr)
            ok = ok && strata::gpu::memset(d_comp_[(size_t) l], 0, (size_t) (d_rows_[(size_t) l] * (D + ID)) * 4);
    std::memset(h_dtok_, 0, (size_t) opt_.max_cells * 4);
    cur_ = -1;
    drafts_.clear();
    if (!ok) err = "plain model: resetting the state failed";
    return ok;
}

void PlainModel::ds41_meta(int64_t pos, int64_t T, int64_t stride, int32_t* meta) const {
    const ModelSpec& s = spec_;
    const int64_t bs = std::max<int64_t>(1, s.cand_block_size);
    const int64_t cand_ratio = s.cand_src >= 0 ? s.compress_ratios[(size_t) s.cand_src] : 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        meta[t] = (int32_t) p;
        for (size_t ri = 0; ri < d_ratios_.size(); ++ri) {
            const int64_t r = d_ratios_[ri];
            meta[(1 + 2 * (int64_t) ri) * stride + t] = (int32_t) ((p + 1) / r);
            meta[(2 + 2 * (int64_t) ri) * stride + t] = (int32_t) std::max<int64_t>(0, p - r + 1);
        }
        meta[(1 + 2 * kDsRatios) * stride + t] = cand_ratio > 0 ? (int32_t) (((p + 1) / cand_ratio + bs - 1) / bs) : 0;
    }
}

bool PlainModel::ds41_engram_rows(int64_t e, int64_t p, float* dst) const {
    const ModelSpec& s = spec_;
    const int64_t NH = s.engram_n_heads, HD = s.engram_head_dim, ng = s.engram_ngram;
    int32_t rows[64], prev[16] = {};
    if (NH > 64 || ng > 16 || ng < 2) return false;
    for (int64_t i = 0; i < ng - 1; ++i) {   // oldest first; a position before 0 is not read
        const int64_t q = p - (ng - 1) + i;
        prev[i] = q >= 0 ? h_dtok_[q] : 0;
    }
    k::ds41_engram_hash(h_dtok_[p], prev, p, s.engram_token_map, (int32_t) s.engram_pad_id, (int) ng,
                        (int) s.engram_heads_per_ngram, s.engram_multipliers.data() + e * ng,
                        s.engram_vocab.data() + e * NH, s.engram_offsets.data() + e * NH, rows);
    for (int64_t c = 0; c < NH; ++c)
        if (rows[c] < 0 || (uint64_t) rows[c] >= d_eng_rows_n_ ||
            !k::cpu::native_row_to_float(d_eng_type_, d_eng_tab_ + (size_t) rows[c] * d_eng_row_, dst + c * HD, HD))
            return false;
    return true;
}

bool PlainModel::stage_ds41(const int32_t* tokens, int T, int64_t pos, std::string& err, bool emb) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, MT = opt_.max_t;
    for (int t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "plain model: a token is out of the vocabulary"; return false; }
        const bool is_img = emb_rows_ != nullptr && p >= 0 && p < (int64_t) emb_rows_->size() &&
                            (*emb_rows_)[(size_t) p] != nullptr;
        if (emb && !embed(tokens[t], p, h_emb_ + (size_t) t * (size_t) N)) {
            err = "plain model: the embedding row could not be dequantized";
            return false;
        }
        h_dtok_[p] = is_img ? -1 : tokens[t];
        h_dkeep_[t] = is_img ? 0.0f : 1.0f;
        h_dvl_[t] = is_img ? 1 : 0;
    }
    ds41_meta(pos, T, MT, h_dmeta_);
    // Engram: each token's n-gram hashes (the tokens before it from the sequence so far), their table rows dequantized
    const int64_t RW = s.engram_n_heads * s.engram_head_dim;
    for (size_t j = 0; j < d_eng_local_.size(); ++j)
        for (int t = 0; t < T; ++t)
            if (!ds41_engram_rows(dblocks_[(size_t) d_eng_local_[j]].eng, pos + t,
                                  h_deng_ + ((size_t) j * (size_t) MT + (size_t) t) * (size_t) RW)) {
                err = "plain model: an Engram table row could not be read";
                return false;
            }
    return true;
}

void PlainModel::record_dattn(const DBlock& b, int64_t l, int T, strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, D = s.key_length, QL = s.q_lora_rank, G = s.o_group_count,
                  OL = s.o_lora_rank, ID = s.idx_key_length, IH = s.idx_n_head, MT = opt_.max_t, GI = H * D / G;
    const float eps = (float) s.rms_eps;
    const k::Ds41Rope r = ds41_layer_rope(s, l, D), ri = ds41_layer_rope(s, l, ID);
    const int32_t* pos = d_meta_;
    const int32_t *nvis = nullptr, *bpos = nullptr;
    if (b.ratio > 0) {
        const int64_t i = std::find(d_ratios_.begin(), d_ratios_.end(), b.ratio) - d_ratios_.begin();
        nvis = d_meta_ + (1 + 2 * i) * MT;
        bpos = d_meta_ + (2 + 2 * i) * MT;
    }
    const bool kv_here = b.ratio > 0 && b.kv_src == l, idx_here = b.ratio > 0 && b.topk_src == l;
    // from the block row hn_ (its q8_1 in g_xq_): q_a, kv, the compressor's and the indexer's F32 products
    gproj(b.q_a, hn_, d_qa_, T, true, cs);
    gproj(b.kv, hn_, d_kvr_, T, true, cs);
    if (kv_here) {
        f32_rows(hn_, N, b.comp_kv, d_cv_, D, T, cs);
        if (b.ratio > 1) f32_rows(hn_, N, b.comp_gate, d_cg_, D, T, cs);
    }
    if (idx_here) {
        f32_rows(hn_, N, b.idx_proj, d_iw_, IH, T, cs);
        k::scale_inplace(d_iw_, (int64_t) T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
    }
    k::native_qsa_rms_norm_weighted(d_kvr_, b.kv_norm, d_kv_, (int) D, T, eps, cs);
    k::native_qsa_rms_norm_weighted_q8_1(d_qa_, b.q_a_norm, d_qr_, g_xq_, (int) QL, T, eps, cs);
    gproj(b.q_b, d_qr_, d_q_, T, true, cs);
    if (idx_here) f32_rows(d_qr_, QL, b.idx_q_b, d_iq_, IH * ID, T, cs);
    dprof(1, cs);
    k::ds41_rope(d_q_, pos, r, false, H, D, T, cs);
    k::ds41_rope(d_kv_, pos, r, false, 1, D, T, cs);
    k::ds41_ring_store(d_kv_, pos, d_ring_, D, T, d_raw_[(size_t) l], cs);
    if (kv_here) {   // the blocks this window closes: their compressed rows and index keys, at the blocks' first positions
        k::ds41_compress_stream(d_cv_, b.ratio > 1 ? d_cg_ : nullptr, d_cstate_[(size_t) l], pos, b.comp_norm, eps,
                                (int) b.ratio, D, T, d_lat_, cs,
                                (b.ratio > 1 && T > 1) ? d_cstate_hist_[(size_t) l] : nullptr);
        f32_rows(d_lat_, D, b.idx_k, d_ikr_, ID, T, cs);
        k::native_qsa_rms_norm_weighted(d_ikr_, b.idx_k_norm, d_ik_, (int) ID, T, eps, cs);
        k::ds41_rope(d_lat_, bpos, r, false, 1, D, T, cs);
        k::ds41_rope(d_ik_, bpos, ri, false, 1, ID, T, cs);
        k::ds41_comp_store(d_lat_, d_ik_, pos, (int) b.ratio, D, ID, T, d_comp_[(size_t) l], d_rows_[(size_t) l], cs);
    }
    const float* comp = b.ratio > 0 ? d_comp_[(size_t) b.kv_src] : nullptr;
    if (idx_here) {   // the lightning indexer over the visible rows, through the candidate blocks
        const int64_t bs = std::max<int64_t>(1, s.cand_block_size), cand_k = std::max<int64_t>(1, s.cand_topk_blocks);
        k::ds41_rope(d_iq_, pos, ri, false, IH, ID, T, cs);
        k::ds41_idx_scores(d_iq_, d_iw_, comp, D + ID, D, nvis, (int) IH, (int) ID, T, d_score_stride_, d_scores_, cs);
        if (s.cand_src == l) {
            k::ds41_block_max(d_scores_, nvis, (int) bs, T, d_score_stride_, d_blk_stride_, d_bmax_, cs);
            k::ds41_topk(d_bmax_, d_meta_ + (1 + 2 * kDsRatios) * MT, (int) cand_k, T, d_blk_stride_, d_cand_, d_ncand_,
                         cs);
        } else if (s.cand_src >= 0 && s.cand_src < l && s.compress_ratios[(size_t) s.cand_src] == b.ratio) {
            k::ds41_keep_blocks(d_scores_, nvis, d_cand_, d_ncand_, cand_k, (int) bs, T, d_score_stride_, cs);
        }
        k::ds41_topk(d_scores_, nvis, (int) s.idx_top_k, T, d_score_stride_, d_ids_, d_cnt_, cs);
    }
    dprof(2, cs);
    if (k::ds41_attn_mode() < 2 ||
        !k::ds41_sink_attn_xmx(d_q_, d_raw_[(size_t) l], d_ring_, pos, (int) s.sliding_window, comp, D + ID,
                               b.ratio > 0 ? d_ids_ : nullptr, b.ratio > 0 ? d_cnt_ : nullptr, s.idx_top_k, b.sinks,
                               1.0f / std::sqrt((float) D), (int) H, (int) D, T, d_att_, cs))
        k::ds41_sink_attn(d_q_, d_raw_[(size_t) l], d_ring_, pos, (int) s.sliding_window, comp, D + ID,
                          b.ratio > 0 ? d_ids_ : nullptr, b.ratio > 0 ? d_cnt_ : nullptr, s.idx_top_k, b.sinks,
                          1.0f / std::sqrt((float) D), (int) H, (int) D, T, d_att_, cs);
    k::ds41_rope(d_att_, pos, r, true, H, D, T, cs);
    dprof(3, cs);
    // the grouped low-rank output: each group's rows of every token through its o_a, then o_b
    const size_t ab = k::native_mmvq_weight_bytes(file_type(b.o_a.type), (int) GI, (int) OL);
    k::glm5_transpose_abd(d_att_, d_attT_, T, G, GI, cs);
    k::quantize_q8_1(d_attT_, g_xq_, GI, G * T, k::Q81Rule::Decode, cs);
    for (int64_t g = 0; g < G; ++g)
        k::native_mmvq(b.o_a.type, (const uint8_t*) b.o_a.data + (size_t) g * ab,
                       g_xq_ + k::native_q8_1_rows_bytes((int) GI, g * T), d_oaT_ + (size_t) (g * T * OL), (int) GI,
                       (int) OL, T, cs);
    k::glm5_transpose_abd(d_oaT_, d_oa_, G, T, OL, cs);
    gproj(b.o_b, d_oa_, mix_, T, false, cs);
    dprof(4, cs);
}

void PlainModel::dprof(int k, strata::gpu::Stream cs) {
    if (!dprof_on_) return;
    strata::gpu::stream_sync(cs);
    const auto now = std::chrono::steady_clock::now();
    dprof_ms_[k] += std::chrono::duration<double, std::milli>(now - dprof_t_).count();
    dprof_t_ = now;
}

bool PlainModel::record_dmoe(const DBlock& b, int64_t ml, int T, uint32_t& ring, std::vector<strata::gpu::Graph*>& segs,
                             strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, E = s.n_expert, K = s.n_expert_used;
    f32_rows(hn_, N, b.router, rlog_, E, T, cs);
    const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
    k::ds41_router(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm && K > 1, scale, ids_, w_, cs,
                   b.router_b_vl, d_dvl_);
    moe_publish_x(ring, T, cs);
    {   // the shared expert while the host serves: gate / up from hn_'s q8_1, the clamp, down
        const int FW = b.ffn_gate.n_out;
        if (b.ffn_gate.type != b.ffn_up.type ||
            !k::native_mmvq_pair(b.ffn_gate.type, b.ffn_gate.data, b.ffn_up.data, g_xq_, g_ffg_, g_ffu_, (int) N, FW, T,
                                 cs)) {
            k::native_mmvq(b.ffn_gate.type, b.ffn_gate.data, g_xq_, g_ffg_, (int) N, FW, T, cs);
            k::native_mmvq(b.ffn_up.type, b.ffn_up.data, g_xq_, g_ffu_, (int) N, FW, T, cs);
        }
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) T * FW, b.clamp, cs);
        gproj(b.ffn_down, g_ffg_, shared_, T, false, cs);
    }
    dprof(5, cs);
    if (!moe_experts_x(ml, ring, T, segs, cs, err)) return false;
    dprof(6, cs);
    k::native_moe_combine_multi(win_.parts(), w_, shared_, moe_out_, N, K, T, cs);
    return true;
}

bool PlainModel::record_window_ds41(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, MT = opt_.max_t;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps;
    const int iters = (int) s.hc_sinkhorn_iters;
    if (dprof_on_) {
        strata::gpu::stream_sync(cs);
        dprof_t_ = std::chrono::steady_clock::now();
    }
    k::copy_i32_from_mapped(d_meta_, m_dmeta_, (int64_t) kDsMeta * MT, cs);
    k::copy_from_mapped(d_dkeep_, m_dkeep_, (int64_t) ((T + 3) & ~3), cs);
    k::copy_i32_from_mapped(d_dvl_, m_dvl_, (int64_t) T, cs);
    // pre of the sub-layer before (pp), of this layer's attention (pa) and FFN (pf)
    float *pp = d_pre_[0], *pa = d_pre_[1], *pf = d_pre_[2];
    // the hand-off's sections of this window's T rows (d_hoff_)
    auto hin = [&](int k) { return m_in_ + (size_t) d_hoff_[k] * (size_t) T; };
    auto hout = [&](int k) { return m_hand_ + (size_t) d_hoff_[k] * (size_t) T; };
    if (first()) {   // the four streams from the embeddings; layer 0's attention reads stream 0
        k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
        k::glm5_hc_init(x_, g_hs_, N, T, cs);
        k::copy_from_mapped(pp, m_done_, (int64_t) T * kHC, cs);
    } else {         // as the stage before left them
        k::copy_from_mapped(g_hs_, m_in_, (int64_t) T * kHC * N, cs);
        k::copy_from_mapped(pp, hin(kDsHPre), (int64_t) T * kHC, cs);
        if (d_in_.kv >= 0) {   // the rows the window closes in the carried KV source: into this stage's copy of its cache
            const int64_t D = s.key_length, ID = s.idx_key_length, kv = d_in_.kv;
            k::copy_from_mapped(d_lat_, hin(kDsHLat), (int64_t) T * D, cs);
            k::copy_from_mapped(d_ik_, hin(kDsHIk), (int64_t) T * ID, cs);
            k::ds41_comp_store(d_lat_, d_ik_, d_meta_, (int) dblocks_[(size_t) kv].ratio, D, ID, T, d_comp_[(size_t) kv],
                               d_rows_[(size_t) kv], cs);
            if (d_out_.kv == kv) {   // and on to the next stage
                k::copy_from_mapped(hout(kDsHLat), d_lat_, (int64_t) T * D, cs);
                k::copy_from_mapped(hout(kDsHIk), d_ik_, (int64_t) T * ID, cs);
            }
        }
        if (d_in_.ids) {
            k::copy_i32_from_mapped(d_ids_, (const int32_t*) hin(kDsHIds), (int64_t) T * ds41_hw(kDsHIds), cs);
            k::copy_i32_from_mapped(d_cnt_, (const int32_t*) hin(kDsHCnt), T, cs);
        }
        if (d_in_.cand) {
            k::copy_i32_from_mapped(d_cand_, (const int32_t*) hin(kDsHCand), (int64_t) T * ds41_hw(kDsHCand), cs);
            k::copy_i32_from_mapped(d_ncand_, (const int32_t*) hin(kDsHNcand), T, cs);
        }
    }
    // the mixes of the streams as they are: post and comb for the write, pre for the read one sub-layer on
    auto hc_mixes = [&](const float* fn, const float* scale, const float* base, float* pre) {
        f32_rows(g_hs_, kHC * N, fn, g_mixes_, kMix, T, cs);
        k::glm5_hc_pre(g_hs_, g_mixes_, scale, base, eps, hc_eps, iters, g_y_, g_post_, g_comb_, N, T, cs);
        k::ds41_hc_pre_weights(g_hs_, g_mixes_, scale, base, eps, hc_eps, pre, N, T, cs);
    };
    uint32_t ring = 0;
    size_t eng_at = 0;
    for (int64_t l = lb_; l < le_; ++l) {
        const DBlock& b = dblocks_[(size_t) l];
        if (b.eng >= 0) {   // Engram: the staged table rows through engram_kv, gated into the streams
            const int64_t RW = s.engram_n_heads * s.engram_head_dim;
            k::copy_from_mapped(d_engr_, m_deng_ + eng_at * (size_t) MT * (size_t) RW, (int64_t) T * RW, cs);
            gproj(b.eng_kv, d_engr_, d_engkv_, T, false, cs);
            k::ds41_engram_gate(g_hs_, d_engkv_, b.eng_gate, d_dkeep_, eps, N, T, cs);
            ++eng_at;
        }
        if (dspark_.active && T <= dspark_.tap_cap) {
            for (int ti = 0; ti < dspark_.n_targets; ++ti)
                if (dspark_.target_layers[(size_t) ti] == l)
                    k::ds41_hc_mean(g_hs_, dspark_.tap_h, N, T, (int64_t) dspark_.n_targets * N, (int64_t) ti * N, cs);
        }
        // ---- the attention
        hc_mixes(b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, pa);
        k::ds41_hc_collapse(g_hs_, pp, g_y_, N, T, cs);
        k::native_qsa_rms_norm_weighted_q8_1(g_y_, b.attn_norm, hn_, g_xq_, (int) N, T, eps, cs);
        dprof(0, cs);
        record_dattn(b, l, T, cs);
        if (d_out_.kv == l) {   // this block's closed rows cross the cut after the stage (d_lat_, d_ik_ as stored)
            k::copy_from_mapped(hout(kDsHLat), d_lat_, (int64_t) T * s.key_length, cs);
            k::copy_from_mapped(hout(kDsHIk), d_ik_, (int64_t) T * s.idx_key_length, cs);
        }
        k::glm5_hc_post(mix_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        // ---- the FFN
        hc_mixes(b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, pf);
        k::ds41_hc_collapse(g_hs_, pa, g_y_, N, T, cs);
        k::native_qsa_rms_norm_weighted_q8_1(g_y_, b.ffn_norm, hn_, g_xq_, (int) N, T, eps, cs);
        dprof(0, cs);
        if (!record_dmoe(b, s.moe_index(l), T, ring, segs_[(size_t) T], cs, err)) return false;
        k::glm5_hc_post(moe_out_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        dprof(7, cs);
        std::swap(pp, pf);
    }
    auto report = [&] {
        if (!dprof_on_) return;
        dprof(7, cs);
        if (++dprof_n_ % 64 != 0) return;
        std::fprintf(stderr, "strata plain: decode profile, blocks %lld..%lld, ms a window of %d (64 windows): mHC and "
                             "norms %.2f, attention projections %.2f, state and indexer %.2f, attention %.2f, its "
                             "output %.2f, router and shared expert %.2f, routed experts %.2f, combine and head %.2f\n",
                     (long long) lb_, (long long) le_ - 1, T, dprof_ms_[0] / 64, dprof_ms_[1] / 64, dprof_ms_[2] / 64,
                     dprof_ms_[3] / 64, dprof_ms_[4] / 64, dprof_ms_[5] / 64, dprof_ms_[6] / 64, dprof_ms_[7] / 64);
        for (double& v : dprof_ms_) v = 0;
    };
    if (!last()) {
        k::copy_from_mapped(m_hand_, g_hs_, (int64_t) T * kHC * N, cs);
        k::copy_from_mapped(hout(kDsHPre), pp, (int64_t) T * kHC, cs);
        if (d_out_.ids) {   // the last selection before the cut: made here or carried in
            k::copy_i32_from_mapped((int32_t*) hout(kDsHIds), d_ids_, (int64_t) T * ds41_hw(kDsHIds), cs);
            k::copy_i32_from_mapped((int32_t*) hout(kDsHCnt), d_cnt_, T, cs);
        }
        if (d_out_.cand) {
            k::copy_i32_from_mapped((int32_t*) hout(kDsHCand), d_cand_, (int64_t) T * ds41_hw(kDsHCand), cs);
            k::copy_i32_from_mapped((int32_t*) hout(kDsHNcand), d_ncand_, T, cs);
        }
        report();
        return true;
    }
    k::ds41_hc_collapse(g_hs_, pp, x_, N, T, cs);
    k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, eps, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    report();
    return true;
}

bool PlainModel::load_dspark(std::string& err) {
    if (dspark_.active) return true;
    const std::string dir = opt_.gguf + "/dspark";
    if (!std::filesystem::is_regular_file(dir + "/config.txt") ||
        !std::filesystem::is_regular_file(dir + "/tensors.txt") ||
        !std::filesystem::is_regular_file(dir + "/tensors.bin") ||
        !std::filesystem::is_regular_file(dir + "/experts.bin"))
        return true;   // no DSpark sidecar in this pack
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
    auto get_i = [&](const char* key, long long dflt = 0) -> long long {
        const auto it = cfg.find(key);
        if (it == cfg.end() || it->second.empty()) return dflt;
        return std::strtoll(it->second.c_str(), nullptr, 10);
    };
    auto get_f = [&](const char* key, float dflt = 0.0f) -> float {
        const auto it = cfg.find(key);
        if (it == cfg.end() || it->second.empty()) return dflt;
        return std::strtof(it->second.c_str(), nullptr);
    };
    auto get_list = [&](const char* key, std::vector<int>& out) -> bool {
        const auto it = cfg.find(key);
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
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, D = s.key_length, QL = s.q_lora_rank, G = s.o_group_count,
                  OL = s.o_lora_rank, GI = H * D / G;
    DsSpark& d = dspark_;
    d.layers = (int) get_i("layers", 3);
    d.block_size = (int) get_i("block_size", 5);
    d.max_drafts = (int) get_i("max_drafts", d.block_size);
    d.noise_id = (int) get_i("noise_token_id", 128799);
    d.markov_rank = (int) get_i("markov_rank", 256);
    d.n_expert = (int) get_i("n_routed_experts", 128);
    d.n_used = (int) get_i("n_activated_experts", 3);
    d.win = (int) get_i("window_size", (long long) s.sliding_window);
    d.ff = (int64_t) get_i("moe_inter_dim", (long long) s.n_ff_shexp);
    d.hc_iters = (int) get_i("hc_sinkhorn_iters", (long long) s.hc_sinkhorn_iters);
    d.hc_eps = get_f("hc_eps", (float) s.hc_eps);
    d.rms_eps = get_f("rms_norm_eps", (float) s.rms_eps);
    d.rope_theta = get_f("rope_theta", (float) s.rope_base);
    d.route_scale = get_f("route_scale", (float) s.expert_weights_scale);
    d.swiglu_limit = get_f("swiglu_limit", 10.0f);
    d.norm_topk = get_i("norm_topk_prob", 1) != 0;
    if (!get_list("target_layer_ids", d.target_layers)) {
        err = "plain model: dspark/config.txt lacks target_layer_ids";
        return false;
    }
    d.n_targets = (int) d.target_layers.size();
    if (d.layers < 1 || d.layers > 8 || d.block_size < 1 || d.block_size > 8 || d.n_expert < d.n_used ||
        d.n_used < 1 || d.n_used > 15 || d.markov_rank <= 0 || d.markov_rank % 32 != 0 || d.win <= 0 ||
        d.noise_id < 0 || d.noise_id >= n_vocab_ || d.ff <= 0 || d.ff % 256 != 0) {
        err = "plain model: unsupported dspark/config.txt geometry";
        return false;
    }
    for (int tl : d.target_layers) {
        if (tl < lb_ || tl >= le_) {
            std::fprintf(stderr, "strata plain: DSpark target layer %d is outside last stage [%lld..%lld); "
                                 "disabling DSpark (use --layer-split keeping layers %d..%d on the last card)\n",
                         tl, (long long) lb_, (long long) le_ - 1, d.target_layers.front(), d.target_layers.back());
            return true;   // graceful fallback to non-speculative decode
        }
    }
    if (head_.data == nullptr) {
        err = "plain model: DSpark requires the trunk output head on the last stage";
        return false;
    }
    if (!k::cpu::native_fmt(k::kNativeMxfp4, k::kNativeMxfp4, N, d.ff, d.exp_fmt, err)) return false;
    d.exp_blob_bytes = d.exp_fmt.bytes;
    try {
        d.store = std::make_unique<strata::artifact::NativeTensorStore>(dir);
        d.exp_map = std::make_unique<strata::platform::MappedFile>(dir + "/experts.bin");
    } catch (const std::exception& e) {
        err = std::string("plain model: dspark store: ") + e.what();
        return false;
    }
    const uint64_t want_exp = (uint64_t) d.layers * (uint64_t) d.n_expert * (uint64_t) d.exp_blob_bytes;
    if (d.exp_map->size() < want_exp) {
        err = "plain model: dspark/experts.bin is truncated (" + std::to_string(d.exp_map->size()) + " < " +
              std::to_string(want_exp) + ")";
        return false;
    }
#if !defined(_WIN32)
    // Advise sequential/willneed hint only when ample free RAM exists; harmless otherwise.
    (void) ::madvise(const_cast<uint8_t*>(d.exp_map->data()), d.exp_map->size(), MADV_RANDOM);
#endif
    WeightSource dw(*d.store);
    auto upw = [&](const std::string& name, W& w, int64_t n_in, int64_t n_out) -> bool {
        if (!upload(dw, name, w, err)) return false;
        if ((n_in > 0 && w.n_in != n_in) || (n_out > 0 && w.n_out != n_out) || w.type == kBF16) {
            err = "plain model: " + name + " shape/type mismatch";
            return false;
        }
        return true;
    };
    if (!upw("dspark.0.main_proj.weight", d.main_proj, (int64_t) d.n_targets * N, N) ||
        !upload_f32(dw, "dspark.0.main_norm.weight", (uint64_t) N, d.main_norm, err))
        return false;
    d.lw.assign((size_t) d.layers, {});
    for (int m = 0; m < d.layers; ++m) {
        DsSparkLayer& L = d.lw[(size_t) m];
        const std::string p = "dspark." + std::to_string(m) + ".";
        if (!upload_f32(dw, p + "attn_norm.weight", (uint64_t) N, L.attn_norm, err) ||
            !upload_f32(dw, p + "ffn_norm.weight", (uint64_t) N, L.ffn_norm, err) ||
            !upload_f32(dw, p + "hc_attn_fn.weight", (uint64_t) (kHC * N * kMix), L.hc_attn_fn, err) ||
            !upload_f32(dw, p + "hc_attn_base.weight", kMix, L.hc_attn_base, err) ||
            !upload_f32(dw, p + "hc_attn_scale.weight", 3, L.hc_attn_scale, err) ||
            !upload_f32(dw, p + "hc_ffn_fn.weight", (uint64_t) (kHC * N * kMix), L.hc_ffn_fn, err) ||
            !upload_f32(dw, p + "hc_ffn_base.weight", kMix, L.hc_ffn_base, err) ||
            !upload_f32(dw, p + "hc_ffn_scale.weight", 3, L.hc_ffn_scale, err) ||
            !upw(p + "attn_q_a.weight", L.q_a, N, QL) ||
            !upw(p + "attn_q_b.weight", L.q_b, QL, H * D) ||
            !upw(p + "attn_kv.weight", L.kv, N, D) ||
            !upw(p + "attn_output_a.weight", L.o_a, GI, OL * G) ||
            !upw(p + "attn_output_b.weight", L.o_b, G * OL, N) ||
            !upload_f32(dw, p + "attn_q_a_norm.weight", (uint64_t) QL, L.q_a_norm, err) ||
            !upload_f32(dw, p + "attn_kv_a_norm.weight", (uint64_t) D, L.kv_norm, err) ||
            !upload_f32(dw, p + "attn_sinks.weight", (uint64_t) H, L.sinks, err) ||
            !upw(p + "ffn_gate_shexp.weight", L.ffn_gate, N, d.ff) ||
            !upw(p + "ffn_up_shexp.weight", L.ffn_up, N, d.ff) ||
            !upw(p + "ffn_down_shexp.weight", L.ffn_down, d.ff, N) ||
            !upload_f32(dw, p + "ffn_gate_inp.weight", (uint64_t) (N * d.n_expert), L.router, err) ||
            !upload_f32(dw, p + "exp_probs_b.bias", (uint64_t) d.n_expert, L.router_b, err))
            return false;
        if (!strata::gpu::alloc_device(&L.win_kv, (size_t) (d.win * D) * 4) ||
            !strata::gpu::memset(L.win_kv, 0, (size_t) (d.win * D) * 4)) {
            err = "plain model: no VRAM for DSpark window KV cache";
            return false;
        }
        allocs_.push_back(L.win_kv);
    }
    const std::string lp = "dspark." + std::to_string(d.layers - 1) + ".";
    if (!upload_f32(dw, lp + "norm.weight", (uint64_t) N, d.final_norm, err) ||
        !upw(lp + "markov_head.weight", d.markov_head, d.markov_rank, n_vocab_))
        return false;
    {   // markov_embed stays in host mmap (0 VRAM, 256-float row lookup per draft token)
        size_t at = 0;
        const TensorInfo* mt = dw.find(lp + "markov_embed.weight", &at);
        if (mt == nullptr || mt->shape.size() != 2 || mt->shape[0] != (uint64_t) d.markov_rank ||
            mt->shape[1] != (uint64_t) n_vocab_ || !dw.in_bounds(*mt, at)) {
            err = "plain model: " + lp + "markov_embed.weight is missing or of another shape";
            return false;
        }
        d.markov_emb_type = (int) mt->type;
        d.markov_emb_row = k::cpu::native_row_bytes(d.markov_emb_type, d.markov_rank);
        if (d.markov_emb_row == 0) { err = "plain model: dspark markov_embed type unsupported"; return false; }
        d.markov_emb = dw.data(*mt, at);
    }
    {   // confidence_head weights on host (N + markov_rank F32 floats)
        size_t at = 0;
        const TensorInfo* ct = dw.find(lp + "confidence_head.weight", &at);
        const uint64_t want = (uint64_t) (N + d.markov_rank);
        if (ct == nullptr || ct->type != 0 || ct->elements() != want || !dw.in_bounds(*ct, at)) {
            err = "plain model: " + lp + "confidence_head.weight is missing or wrong size";
            return false;
        }
        d.conf_w.resize((size_t) want);
        std::memcpy(d.conf_w.data(), dw.data(*ct, at), (size_t) want * 4);
    }
    d.noise_emb.assign((size_t) N, 0.0f);
    if (!embed(d.noise_id, -1, d.noise_emb.data())) {
        err = "plain model: DSpark noise token embedding lookup failed";
        return false;
    }

    const int B = d.block_size;
    d.tap_cap = opt_.max_t;
    auto dev = [&](auto** p, size_t bytes) -> bool {
        void* mem = nullptr;
        if (!strata::gpu::alloc_device(&mem, std::max<size_t>(bytes, 256))) return false;
        allocs_.push_back(mem);
        *p = (std::remove_reference_t<decltype(*p)>) mem;
        return true;
    };
    const size_t xq_b = std::max({
        k::native_q8_1_bytes((int) (d.n_targets * N), 8),
        k::native_q8_1_bytes((int) N, std::max(8, B)),
        k::native_q8_1_bytes((int) QL, B),
        k::native_q8_1_bytes((int) d.ff, B),
        k::native_q8_1_bytes((int) (G * OL), B),
        k::native_q8_1_bytes(d.markov_rank, 1),
        k::native_q8_1_rows_bytes((int) GI, (int64_t) (G * B)),
    });
    const int64_t cap = d.win + B;
    if (!dev(&d.tap_h, (size_t) d.tap_cap * (size_t) d.n_targets * (size_t) N * 4) ||
        !dev(&d.seed_tap, (size_t) d.win * (size_t) d.n_targets * (size_t) N * 4) ||
        !dev(&d.seed_x, (size_t) 8 * (size_t) N * 4) ||
        !dev(&d.seed_kv, (size_t) 8 * (size_t) D * 4) ||
        !dev(&d.seed_pos, (size_t) d.win * 4) ||
        !dev(&d.emb, (size_t) B * (size_t) N * 4) ||
        !dev(&d.hs, (size_t) B * kHC * (size_t) N * 4) ||
        !dev(&d.mixes, (size_t) B * kMix * 4) ||
        !dev(&d.post, (size_t) B * kHC * 4) ||
        !dev(&d.comb, (size_t) B * kHC * kHC * 4) ||
        !dev(&d.pre[0], (size_t) B * kHC * 4) ||
        !dev(&d.pre[1], (size_t) B * kHC * 4) ||
        !dev(&d.pre[2], (size_t) B * kHC * 4) ||
        !dev(&d.y, (size_t) B * (size_t) N * 4) ||
        !dev(&d.hn, (size_t) B * (size_t) N * 4) ||
        !dev(&d.qa, (size_t) B * (size_t) QL * 4) ||
        !dev(&d.qr, (size_t) B * (size_t) QL * 4) ||
        !dev(&d.q, (size_t) B * (size_t) (H * D) * 4) ||
        !dev(&d.kvr, (size_t) B * (size_t) D * 4) ||
        !dev(&d.kv, (size_t) B * (size_t) D * 4) ||
        !dev(&d.kv_cat, (size_t) cap * (size_t) D * 4) ||
        !dev(&d.att, (size_t) B * (size_t) (H * D) * 4) ||
        !dev(&d.attT, (size_t) B * (size_t) (H * D) * 4) ||
        !dev(&d.oaT, (size_t) B * (size_t) (G * OL) * 4) ||
        !dev(&d.oa, (size_t) B * (size_t) (G * OL) * 4) ||
        !dev(&d.mix, (size_t) B * (size_t) N * 4) ||
        !dev(&d.ffg, (size_t) B * (size_t) d.ff * 4) ||
        !dev(&d.ffu, (size_t) B * (size_t) d.ff * 4) ||
        !dev(&d.shared, (size_t) B * (size_t) N * 4) ||
        !dev(&d.rlog, (size_t) B * (size_t) d.n_expert * 4) ||
        !dev(&d.eids, (size_t) B * (size_t) d.n_used * 4) ||
        !dev(&d.w, (size_t) B * (size_t) d.n_used * 4) ||
        !dev(&d.moe, (size_t) B * (size_t) N * 4) ||
        !dev(&d.x_out, (size_t) B * (size_t) N * 4) ||
        !dev(&d.base_logits, (size_t) B * (size_t) n_vocab_ * 4) ||
        !dev(&d.m_emb_d, (size_t) d.markov_rank * 4) ||
        !dev(&d.m_delta, (size_t) n_vocab_ * 4) ||
        !dev(&d.pos, (size_t) B * 4) ||
        !dev(&d.neg1, (size_t) B * 4) ||
        !dev(&d.attn_ids, (size_t) B * (size_t) cap * 4) ||
        !dev(&d.attn_cnt, (size_t) B * 4) ||
        !dev(&d.xq, xq_b)) {
        err = "plain model: no VRAM for DSpark scratch buffers";
        return false;
    }
    std::vector<int32_t> neg((size_t) B, -1);
    if (!strata::gpu::copy(d.neg1, neg.data(), neg.size() * 4) || !strata::gpu::stream_sync(cs_)) {
        err = "plain model: DSpark init failed";
        return false;
    }
    d.host_emb.assign((size_t) B * (size_t) N, 0.0f);
    d.host_hn.assign((size_t) B * (size_t) N, 0.0f);
    d.host_eids.assign((size_t) B * (size_t) d.n_used, 0);
    d.host_w.assign((size_t) B * (size_t) d.n_used, 0.0f);
    d.host_moe.assign((size_t) B * (size_t) N, 0.0f);
    d.host_slots.assign((size_t) B * (size_t) d.n_used * (size_t) N, 0.0f);
    d.host_x.assign((size_t) B * (size_t) N, 0.0f);
    d.host_m_emb.assign((size_t) d.markov_rank, 0.0f);
    d.host_logits.assign((size_t) n_vocab_, 0.0f);
    d.active = true;
    std::fprintf(stderr, "strata plain: DeepSeek-V4.1 DSpark drafter loaded: %d layers, block %d, %d MXFP4 experts "
                         "(top-%d, CPU pool), Markov rank %d, target layers",
                 d.layers, d.block_size, d.n_expert, d.n_used, d.markov_rank);
    for (int tl : d.target_layers) std::fprintf(stderr, " %d", tl);
    std::fprintf(stderr, "\n");
    return true;
}

bool PlainModel::ds41_dspark_seed(const float* tap_dev, int64_t pos0, int64_t n_tok, strata::gpu::Stream cs,
                                  std::string& err) {
    if (!dspark_.active || n_tok <= 0) return true;
    DsSpark& d = dspark_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, D = s.key_length;
    const int64_t take = std::min<int64_t>(n_tok, d.win);
    const int64_t skip = n_tok - take;
    const float* src_tap = tap_dev + skip * (int64_t) d.n_targets * N;
    const int64_t p_start = pos0 + skip;

    std::vector<int32_t> pos_h((size_t) take);
    for (int64_t i = 0; i < take; ++i) pos_h[(size_t) i] = (int32_t) (p_start + i);
    if (!strata::gpu::stream_sync(cs) || !strata::gpu::copy(d.seed_pos, pos_h.data(), (size_t) take * 4)) {
        err = std::string("plain model: DSpark seed positions: ") + strata::gpu::last_error();
        return false;
    }
    k::Ds41Rope r_mtp;
    r_mtp.n_rot = (int) (s.rope_dims > 0 ? s.rope_dims : 64);
    r_mtp.offset = (int) (D - r_mtp.n_rot);
    r_mtp.freq_base = d.rope_theta;
    r_mtp.freq_scale = 1.0f;
    r_mtp.ext_factor = 0.0f;
    r_mtp.attn_factor = 1.0f;
    r_mtp.n_ctx_orig = 0;

    auto dproj = [&](const W& w, const float* x, float* y, int rows, bool reuse_xq) {
        if (!reuse_xq) k::quantize_q8_1(x, d.xq, w.n_in, rows, k::Q81Rule::Decode, cs);
        k::native_mmvq(w.type, w.data, d.xq, y, w.n_in, w.n_out, rows, cs);
    };
    for (int64_t t0 = 0; t0 < take; t0 += 8) {
        const int chunk = (int) std::min<int64_t>(8, take - t0);
        dproj(d.main_proj, src_tap + t0 * (int64_t) d.n_targets * N, d.seed_x, chunk, false);
        k::native_qsa_rms_norm_weighted(d.seed_x, d.main_norm, d.seed_x, (int) N, chunk, d.rms_eps, cs);
        for (int m = 0; m < d.layers; ++m) {
            const DsSparkLayer& L = d.lw[(size_t) m];
            dproj(L.kv, d.seed_x, d.seed_kv, chunk, m > 0);
            k::native_qsa_rms_norm_weighted(d.seed_kv, L.kv_norm, d.seed_kv, (int) D, chunk, d.rms_eps, cs);
            k::ds41_rope(d.seed_kv, d.seed_pos + t0, r_mtp, false, 1, D, chunk, cs);
            k::ds41_ring_store(d.seed_kv, d.seed_pos + t0, d.win, D, chunk, L.win_kv, cs);
        }
    }
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain model: DSpark seed sync: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::ds41_dspark_draft(int32_t anchor, int64_t pos, std::string& err) {
    if (!dspark_.active) return true;
    DsSpark& d = dspark_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, D = s.key_length, QL = s.q_lora_rank, G = s.o_group_count,
                  OL = s.o_lora_rank, GI = H * D / G, V = n_vocab_;
    const int B = d.block_size, K_d = d.n_used;
    const int64_t room = opt_.max_cells - pos - 1;
    const int want = (int) std::min<int64_t>({(int64_t) n_mtp_, (int64_t) d.max_drafts, (int64_t) B,
                                              std::max<int64_t>(0, room)});
    if (want <= 0) return true;

    // 1. Stage [anchor, NOISE, NOISE, ...] embeddings & positions [pos .. pos + B - 1]
    if (!embed(anchor, -1, d.host_emb.data())) {
        err = "plain model: DSpark anchor embedding failed";
        return false;
    }
    for (int i = 1; i < B; ++i)
        std::memcpy(d.host_emb.data() + (size_t) i * (size_t) N, d.noise_emb.data(), (size_t) N * 4);
    std::vector<int32_t> pos_h((size_t) B);
    for (int i = 0; i < B; ++i) pos_h[(size_t) i] = (int32_t) (pos + i);
    const int n_win = (int) std::min<int64_t>((int64_t) d.win, pos);
    const int cap = d.win + B;
    const int n_keys = n_win + B;
    std::vector<int32_t> ids_h((size_t) (B * cap), 0);
    std::vector<int32_t> cnt_h((size_t) B, n_keys);
    for (int i = 0; i < B; ++i) {
        int32_t* row = ids_h.data() + (size_t) i * (size_t) cap;
        for (int j = 0; j < n_win; ++j) row[j] = j;
        for (int j = 0; j < B; ++j) row[n_win + j] = d.win + j;
    }
    std::vector<float> one_h((size_t) (B * kHC), 0.0f);
    for (int i = 0; i < B; ++i) one_h[(size_t) (i * kHC)] = 1.0f;

    if (!strata::gpu::copy(d.emb, d.host_emb.data(), (size_t) (B * N) * 4) ||
        !strata::gpu::copy(d.pos, pos_h.data(), (size_t) B * 4) ||
        !strata::gpu::copy(d.attn_ids, ids_h.data(), ids_h.size() * 4) ||
        !strata::gpu::copy(d.attn_cnt, cnt_h.data(), cnt_h.size() * 4) ||
        !strata::gpu::copy(d.pre[0], one_h.data(), one_h.size() * 4)) {
        err = std::string("plain model: DSpark stage failed: ") + strata::gpu::last_error();
        return false;
    }

    k::Ds41Rope r_mtp;
    r_mtp.n_rot = (int) (s.rope_dims > 0 ? s.rope_dims : 64);
    r_mtp.offset = (int) (D - r_mtp.n_rot);
    r_mtp.freq_base = d.rope_theta;
    r_mtp.freq_scale = 1.0f;
    r_mtp.ext_factor = 0.0f;
    r_mtp.attn_factor = 1.0f;
    r_mtp.n_ctx_orig = 0;

    auto dproj = [&](const W& w, const float* x, float* y, int rows, bool reuse_xq) {
        if (!reuse_xq) k::quantize_q8_1(x, d.xq, w.n_in, rows, k::Q81Rule::Decode, cs_);
        k::native_mmvq(w.type, w.data, d.xq, y, w.n_in, w.n_out, rows, cs_);
    };
    auto hc_mixes = [&](const float* fn, const float* scale, const float* base, float* pre_out) {
        f32_rows(d.hs, kHC * N, fn, d.mixes, kMix, B, cs_);
        k::glm5_hc_pre(d.hs, d.mixes, scale, base, d.rms_eps, d.hc_eps, d.hc_iters, d.y, d.post, d.comb, N, B, cs_);
        k::ds41_hc_pre_weights(d.hs, d.mixes, scale, base, d.rms_eps, d.hc_eps, pre_out, N, B, cs_);
    };

    float *pp = d.pre[0], *pa = d.pre[1], *pf = d.pre[2];
    k::glm5_hc_init(d.emb, d.hs, N, B, cs_);

    // 2. Run the 3 DSparkBlock layers
    for (int m = 0; m < d.layers; ++m) {
        const DsSparkLayer& L = d.lw[(size_t) m];
        // ---- Attention
        hc_mixes(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, pa);
        k::ds41_hc_collapse(d.hs, pp, d.y, N, B, cs_);
        k::native_qsa_rms_norm_weighted_q8_1(d.y, L.attn_norm, d.hn, d.xq, (int) N, B, d.rms_eps, cs_);
        dproj(L.q_a, d.hn, d.qa, B, true);
        dproj(L.kv, d.hn, d.kvr, B, true);
        k::native_qsa_rms_norm_weighted(d.kvr, L.kv_norm, d.kv, (int) D, B, d.rms_eps, cs_);
        k::native_qsa_rms_norm_weighted_q8_1(d.qa, L.q_a_norm, d.qr, d.xq, (int) QL, B, d.rms_eps, cs_);
        dproj(L.q_b, d.qr, d.q, B, true);
        k::ds41_rope(d.q, d.pos, r_mtp, false, H, D, B, cs_);
        k::ds41_rope(d.kv, d.pos, r_mtp, false, 1, D, B, cs_);
        if (!strata::gpu::copy_async(d.kv_cat, L.win_kv, (size_t) (d.win * D) * 4, cs_) ||
            !strata::gpu::copy_async(d.kv_cat + (size_t) (d.win * D), d.kv, (size_t) (B * D) * 4, cs_)) {
            err = std::string("plain model: DSpark KV concat failed: ") + strata::gpu::last_error();
            return false;
        }
        k::ds41_sink_attn(d.q, d.kv_cat, 1, d.neg1, 1, d.kv_cat, D, d.attn_ids, d.attn_cnt, cap, L.sinks,
                          1.0f / std::sqrt((float) D), (int) H, (int) D, B, d.att, cs_);
        k::ds41_rope(d.att, d.pos, r_mtp, true, H, D, B, cs_);
        const size_t ab = k::native_mmvq_weight_bytes(file_type(L.o_a.type), (int) GI, (int) OL);
        k::glm5_transpose_abd(d.att, d.attT, B, G, GI, cs_);
        k::quantize_q8_1(d.attT, d.xq, GI, G * B, k::Q81Rule::Decode, cs_);
        for (int64_t g = 0; g < G; ++g)
            k::native_mmvq(L.o_a.type, (const uint8_t*) L.o_a.data + (size_t) g * ab,
                           d.xq + k::native_q8_1_rows_bytes((int) GI, g * B), d.oaT + (size_t) (g * B * OL),
                           (int) GI, (int) OL, B, cs_);
        k::glm5_transpose_abd(d.oaT, d.oa, G, B, OL, cs_);
        dproj(L.o_b, d.oa, d.mix, B, false);
        k::glm5_hc_post(d.mix, d.hs, d.post, d.comb, d.hs, N, B, cs_);

        // ---- MoE FFN (shared expert + router on GPU; 128 lossless MXFP4 experts on CPU pool)
        hc_mixes(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, pf);
        k::ds41_hc_collapse(d.hs, pa, d.y, N, B, cs_);
        k::native_qsa_rms_norm_weighted_q8_1(d.y, L.ffn_norm, d.hn, d.xq, (int) N, B, d.rms_eps, cs_);
        f32_rows(d.hn, N, L.router, d.rlog, d.n_expert, B, cs_);
        k::ds41_router(d.rlog, L.router_b, B, d.n_expert, K_d, d.norm_topk, d.route_scale, d.eids, d.w, cs_);
        {
            const int FW = L.ffn_gate.n_out;
            if (L.ffn_gate.type != L.ffn_up.type ||
                !k::native_mmvq_pair(L.ffn_gate.type, L.ffn_gate.data, L.ffn_up.data, d.xq, d.ffg, d.ffu,
                                     (int) N, FW, B, cs_)) {
                k::native_mmvq(L.ffn_gate.type, L.ffn_gate.data, d.xq, d.ffg, (int) N, FW, B, cs_);
                k::native_mmvq(L.ffn_up.type, L.ffn_up.data, d.xq, d.ffu, (int) N, FW, B, cs_);
            }
            k::glm5_swiglu_clamp(d.ffg, d.ffu, d.ffg, (int64_t) B * FW, d.swiglu_limit, cs_);
            dproj(L.ffn_down, d.ffg, d.shared, B, false);
        }
        if (!strata::gpu::stream_sync(cs_) ||
            !strata::gpu::copy(d.host_hn.data(), d.hn, (size_t) (B * N) * 4) ||
            !strata::gpu::copy(d.host_eids.data(), d.eids, (size_t) (B * K_d) * 4) ||
            !strata::gpu::copy(d.host_w.data(), d.w, (size_t) (B * K_d) * 4)) {
            err = std::string("plain model: DSpark MoE host readback failed: ") + strata::gpu::last_error();
            return false;
        }
        // Group active routed experts across the B=5 tokens and evaluate on the CPU expert pool
        k::cpu::NativeAct acts[8];
        for (int t = 0; t < B; ++t)
            k::cpu::native_quant_act(d.exp_fmt, d.host_hn.data() + (size_t) t * (size_t) N, acts[t].bytes);
        k::cpu::ExpertJobMulti jobs[k::cpu::ExpertPool::kMaxSplitMulti];
        int e_to_job[256];
        std::fill_n(e_to_job, std::min(d.n_expert, 256), -1);
        int n_jobs = 0;
        const uint8_t* layer_exp = d.exp_map->data() + (size_t) m * (size_t) d.n_expert * d.exp_blob_bytes;
        for (int t = 0; t < B; ++t) {
            for (int sk = 0; sk < K_d; ++sk) {
                const int e = d.host_eids[(size_t) (t * K_d + sk)];
                if (e < 0 || e >= d.n_expert) { err = "plain model: DSpark routed expert id out of range"; return false; }
                int ji = e < 256 ? e_to_job[e] : -1;
                if (ji < 0) {
                    ji = n_jobs++;
                    if (e < 256) e_to_job[e] = ji;
                    jobs[ji] = {};
                    jobs[ji].blob = layer_exp + (size_t) e * d.exp_blob_bytes;
                    jobs[ji].nt = 0;
                }
                const int idx = jobs[ji].nt++;
                jobs[ji].nact[idx] = acts[t].bytes;
                jobs[ji].out[idx] = d.host_slots.data() + (size_t) (t * K_d + sk) * (size_t) N;
            }
        }
        if (pool_ != nullptr) {
            pool_->run_split_multi_native(d.exp_fmt, jobs, n_jobs);
        } else {
            std::vector<float> ff_buf((size_t) (8 * d.ff));
            alignas(64) uint8_t hq_buf[8][k::cpu::kNativeHBytes];
            for (int ji = 0; ji < n_jobs; ++ji) {
                float* ffp[8] = {};
                const void* hqp[8] = {};
                for (int r = 0; r < jobs[ji].nt; ++r) {
                    ffp[r] = ff_buf.data() + (size_t) r * (size_t) d.ff;
                    hqp[r] = hq_buf[r];
                }
                k::cpu::native_gu_rows(d.exp_fmt, jobs[ji].blob, jobs[ji].nact, jobs[ji].nt, ffp, 0, (int) d.ff);
                for (int r = 0; r < jobs[ji].nt; ++r) k::cpu::native_quant_h(d.exp_fmt, ffp[r], hq_buf[r]);
                k::cpu::native_down_rows(d.exp_fmt, jobs[ji].blob, hqp, jobs[ji].nt, jobs[ji].out, 0, (int) N);
            }
        }
        for (int t = 0; t < B; ++t) {
            float* dst = d.host_moe.data() + (size_t) t * (size_t) N;
            const float w0 = d.host_w[(size_t) (t * K_d)];
            const float* s0 = d.host_slots.data() + (size_t) (t * K_d) * (size_t) N;
            for (int64_t c = 0; c < N; ++c) dst[c] = w0 * s0[c];
            for (int sk = 1; sk < K_d; ++sk) {
                const float ws = d.host_w[(size_t) (t * K_d + sk)];
                const float* ss = d.host_slots.data() + (size_t) (t * K_d + sk) * (size_t) N;
                for (int64_t c = 0; c < N; ++c) dst[c] += ws * ss[c];
            }
        }
        if (!strata::gpu::copy(d.moe, d.host_moe.data(), (size_t) (B * N) * 4)) {
            err = std::string("plain model: DSpark MoE upload failed: ") + strata::gpu::last_error();
            return false;
        }
        k::add_inplace(d.moe, d.shared, (int64_t) B * N, cs_);
        k::glm5_hc_post(d.moe, d.hs, d.post, d.comb, d.hs, N, B, cs_);
        std::swap(pp, pf);
    }

    // 3. Head: hc_collapse -> norm -> trunk LM head -> autoregressive Markov bias + confidence head
    k::ds41_hc_collapse(d.hs, pp, d.x_out, N, B, cs_);
    k::native_qsa_rms_norm_weighted(d.x_out, d.final_norm, d.hn, (int) N, B, d.rms_eps, cs_);
    dproj(head_, d.hn, d.base_logits, B, false);
    if (!strata::gpu::stream_sync(cs_) || !strata::gpu::copy(d.host_x.data(), d.x_out, (size_t) (B * N) * 4)) {
        err = std::string("plain model: DSpark head sync failed: ") + strata::gpu::last_error();
        return false;
    }
    drafts_.clear();
    dprob_.clear();
    drafts_.reserve((size_t) want);
    dprob_.reserve((size_t) want);
    const float min_p_floor = req_spec_min_p_ >= 0.0
        ? (float) req_spec_min_p_
        : (opt_.spec_window == "min-p" ? (float) opt_.spec_min_p : -1.0f);
    int32_t prev = anchor;
    for (int i = 0; i < want; ++i) {
        if (prev < 0 || prev >= n_vocab_ ||
            !k::cpu::native_row_to_float(d.markov_emb_type, d.markov_emb + (size_t) prev * d.markov_emb_row,
                                         d.host_m_emb.data(), d.markov_rank)) {
            err = "plain model: DSpark markov_embed lookup failed";
            return false;
        }
        if (!strata::gpu::copy(d.m_emb_d, d.host_m_emb.data(), (size_t) d.markov_rank * 4)) {
            err = std::string("plain model: DSpark markov_embed upload failed: ") + strata::gpu::last_error();
            return false;
        }
        dproj(d.markov_head, d.m_emb_d, d.m_delta, 1, false);
        float* row = d.base_logits + (size_t) i * (size_t) V;
        k::add_inplace(row, d.m_delta, V, cs_);
        if (!strata::gpu::stream_sync(cs_) || !strata::gpu::copy(d.host_logits.data(), row, (size_t) V * 4)) {
            err = std::string("plain model: DSpark logits readback failed: ") + strata::gpu::last_error();
            return false;
        }
        int32_t pick = 0;
        float best = d.host_logits[0];
        for (int64_t t = 1; t < V; ++t)
            if (d.host_logits[(size_t) t] > best) { best = d.host_logits[(size_t) t]; pick = (int32_t) t; }
        drafts_.push_back(pick);
        double dot = 0.0;
        const float* xi = d.host_x.data() + (size_t) i * (size_t) N;
        for (int64_t c = 0; c < N; ++c) dot += (double) d.conf_w[(size_t) c] * (double) xi[c];
        for (int c = 0; c < d.markov_rank; ++c)
            dot += (double) d.conf_w[(size_t) (N + c)] * (double) d.host_m_emb[(size_t) c];
        const float conf = (float) (1.0 / (1.0 + std::exp(-dot)));
        dprob_.push_back(conf);
        prev = pick;
        if (min_p_floor > 0.0f && conf < min_p_floor) break;
    }
    return true;
}

}  // namespace strata::core
