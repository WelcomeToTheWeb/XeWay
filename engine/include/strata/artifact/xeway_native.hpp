// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/artifact/xeway_native.hpp - bridge from a native pack's text metadata to the engine's
// ModelSpec and PLE hash constants.
//
// tools/autoround_qwen4_native.py writes xeway_model.json plus model.meta (a strict key/type/value text
// file).  The C++ engine deliberately does not parse JSON for weights or offsets; this header maps the
// metadata keys into the same ModelSpec / PleConsts the GGUF path builds, so a native pack needs no GGUF
// metadata shard at all.  It carries no weight data and no GGUF parser dependency.
#pragma once

#include "strata/artifact/model_spec.hpp"
#include "strata/artifact/xeway_meta.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace strata::artifact {

/// True when `pack_dir` holds the native pack manifest (xeway_model.json).  model.meta is required too;
/// the caller reads it and reports a clear error if it is missing.
inline bool is_xeway_native_pack_dir(const std::string& pack_dir) {
    if (pack_dir.empty()) return false;
    std::ifstream f(pack_dir + "/xeway_model.json", std::ios::binary);
    return static_cast<bool>(f);
}

/// A read-only metadata view over `model.meta` with the same `get`/`find`/`number_array` surface that
/// read_model_spec() uses on a GgufFile.  The plain architectures (hy_v4_flash, deepseek41) reuse the exact
/// GGUF metadata readers and their validation instead of keeping a second copy of the shape rules.
class XewayMetaView {
public:
    explicit XewayMetaView(const XewayMeta& m) {
        auto mt = [](const std::string& k) -> MetaType {
            if (k == "string") return MetaType::STRING;
            if (k == "u8") return MetaType::U8;
            if (k == "i8") return MetaType::I8;
            if (k == "u16") return MetaType::U16;
            if (k == "i16") return MetaType::I16;
            if (k == "u32") return MetaType::U32;
            if (k == "i32") return MetaType::I32;
            if (k == "f32") return MetaType::F32;
            if (k == "bool") return MetaType::BOOL;
            if (k == "u64") return MetaType::U64;
            if (k == "i64") return MetaType::I64;
            if (k == "f64") return MetaType::F64;
            return MetaType::U32;
        };
        auto scalar = [&](const std::string& k, const std::string& raw) -> MetaValue {
            MetaValue v;
            v.type = mt(k);
            if (k == "string") {
                v.s = raw;
                return v;
            }
            char* end = nullptr;
            errno = 0;
            if (k == "f32" || k == "f64") {
                const double d = std::strtod(raw.c_str(), &end);
                v.f = k == "f32" ? (double) (float) d : d;
                v.u = 0;
            } else if (k == "bool") {
                v.u = raw == "1" || raw == "true" ? 1 : 0;
            } else if (k[0] == 'i') {
                v.u = (uint64_t) (int64_t) std::strtoll(raw.c_str(), &end, 10);
            } else {
                v.u = (uint64_t) std::strtoull(raw.c_str(), &end, 10);
            }
            return v;
        };
        for (const auto& [key, kind] : m.kind) {
            const std::string& raw = m.raw.at(key);
            if (kind.rfind("array_", 0) == 0) {
                MetaValue v;
                v.type = MetaType::ARRAY;
                const std::string ek = kind.substr(6);
                v.elem = mt(ek);
                const auto it = m.items.find(key);
                if (it != m.items.end()) {
                    v.count = it->second.size();
                    v.items.reserve(it->second.size());
                    for (const std::string& item : it->second) v.items.push_back(scalar(ek, item));
                }
                meta_[key] = std::move(v);
            } else {
                meta_[key] = scalar(kind, raw);
            }
        }
    }
    const MetaValue* get(const std::string& key) const {
        const auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const TensorInfo* find(const std::string&) const { return nullptr; }
    std::vector<double> number_array(const std::string& key) const {
        std::vector<double> out;
        const MetaValue* v = get(key);
        if (v == nullptr || v->type != MetaType::ARRAY) return out;
        for (const MetaValue& e : v->items) out.push_back(e.num());
        return out;
    }

private:
    std::map<std::string, MetaValue> meta_;
};

/// NemoChonk's native model.meta carries the same keys as the GGUF `nemochonk.*` metadata that
/// read_nemochonk() consumes.  This mirrors its geometry validation without constructing a GgufFile.
inline bool read_nemochonk_spec_meta(const XewayMeta& m, ModelSpec& s, std::string& err) {
    s = ModelSpec{};
    const std::string A = "nemochonk";
    s.arch = ModelArch::NemoChonk;
    s.arch_name = A;
    auto req_int = [&](const char* key, int64_t& out) -> bool {
        if (!m.integer(A + "." + key, out)) {
            err = "xeway model.meta: missing or invalid " + A + "." + key;
            return false;
        }
        return true;
    };
    auto opt_int = [&](const char* key, int64_t dflt = 0) -> int64_t {
        int64_t v = dflt;
        return m.integer(A + "." + key, v) ? v : dflt;
    };
    auto req_num = [&](const char* key, double& out) -> bool {
        if (!m.number(A + "." + key, out)) {
            err = "xeway model.meta: missing or invalid " + A + "." + key;
            return false;
        }
        return true;
    };
    auto opt_num = [&](const char* key, double dflt = 0.0) -> double {
        double v = dflt;
        return m.number(A + "." + key, v) ? v : dflt;
    };
    const char* required[] = {"block_count", "embedding_length", "attention.head_count",
                              "attention.head_count_kv", "attention.indexer.head_count",
                              "attention.indexer.key_length", "attention.indexer.top_k", "ssm.conv_kernel",
                              "ssm.inner_size", "ssm.state_size", "ssm.time_step_rank", "ssm.group_count",
                              "hyper_connection.count", "moe_latent_size", "expert_count",
                              "expert_used_count", "expert_shared_count", "expert_feed_forward_length",
                              "expert_weights_scale", "expert_weights_norm", "expert_gating_func",
                              "router_bias_space", "attention.layer_norm_epsilon",
                              "attention.layer_norm_rms_epsilon", "attention.key_length",
                              "attention.value_length"};
    for (const char* k : required)
        if (!m.has(A + "." + k)) {
            err = "xeway model.meta: missing " + A + "." + k;
            return false;
        }
    int64_t n_all = 0;
    if (!req_int("block_count", n_all)) return false;
    s.n_nextn = opt_int("nextn_predict_layers", 0);
    if (n_all <= 0 || s.n_nextn < 0 || s.n_nextn >= n_all) {
        err = A + ".block_count " + std::to_string(n_all) + " with " + std::to_string(s.n_nextn) + " MTP layers";
        return false;
    }
    s.n_layer = n_all - s.n_nextn;
    s.context_length = opt_int("context_length", 0);
    s.n_embd = opt_int("embedding_length", 0);
    s.n_head = opt_int("attention.head_count", 0);
    s.key_length = opt_int("attention.key_length", 0);
    s.value_length = opt_int("attention.value_length", 0);
    if (!req_num("attention.layer_norm_rms_epsilon", s.rms_eps) ||
        !req_num("attention.layer_norm_epsilon", s.norm_eps)) return false;
    s.rope_dims = s.key_length;
    s.rope_base = opt_num("rope.freq_base", 10000.0);
    {
        std::vector<int64_t> kv;
        int64_t single = 0;
        if (m.integer(A + ".attention.head_count_kv", single)) {
            kv.assign((size_t) n_all, single);
        } else if (!m.int_array(A + ".attention.head_count_kv", kv) || (int64_t) kv.size() != n_all) {
            err = "xeway model.meta: invalid " + A + ".attention.head_count_kv";
            return false;
        }
        s.n_head_kv = std::move(kv);
    }
    const std::string bias = m.str(A + ".router_bias_space");
    if (bias != "score" && bias != "logit") {
        err = A + ".router_bias_space must be score or logit";
        return false;
    }
    s.router_bias_on_logits = bias == "logit";
    s.idx_n_head = opt_int("attention.indexer.head_count", 0);
    s.idx_key_length = opt_int("attention.indexer.key_length", 0);
    s.idx_top_k = opt_int("attention.indexer.top_k", 0);
    s.hc = opt_int("hyper_connection.count", 0);
    s.hc_static = true;
    s.n_expert_latent = opt_int("moe_latent_size", 0);
    s.n_expert = opt_int("expert_count", 0);
    s.n_expert_used = opt_int("expert_used_count", 0);
    s.n_expert_shared = opt_int("expert_shared_count", 0);
    s.expert_weights_scale = opt_num("expert_weights_scale", 0.0);
    s.expert_weights_norm = opt_int("expert_weights_norm", 0) != 0;
    s.gating = (ExpertGating) opt_int("expert_gating_func", 0);
    s.ssm_decay_min = opt_num("ssm.decay_min", 0.0);
    s.ssm_d_conv = opt_int("ssm.conv_kernel", 0);
    s.ssm_d_inner = opt_int("ssm.inner_size", 0);
    s.ssm_d_state = opt_int("ssm.state_size", 0);
    s.ssm_dt_rank = opt_int("ssm.time_step_rank", 0);
    s.ssm_n_group = opt_int("ssm.group_count", 0);
    s.ssm_householder = 3;
    s.relu_clamp = 16.0;
    s.no_rope = true;
    s.moe_has_gate = false;
    s.moe_act = 2;
    if (s.ssm_d_state != 128 || s.ssm_dt_rank != s.ssm_n_group || s.ssm_n_group <= 0 || s.ssm_n_group > 256 ||
        s.ssm_d_inner != 64 * s.ssm_n_group || s.ssm_d_conv != 4 || s.hc != 3 ||
        s.gating != ExpertGating::Sigmoid || s.n_expert_shared != 1 || s.idx_top_k <= 0 ||
        s.idx_n_head <= 0 || s.idx_key_length <= 0) {
        err = A + ": unsupported NemoChonk configuration (state 128, time_step_rank = group_count, inner 64 a group, "
              "conv 4, 3 streams, sigmoid gating, one shared expert, an indexer)";
        return false;
    }
    if (s.n_layer <= 0 || s.n_head <= 0 || s.key_length <= 0 || s.key_length != s.value_length) {
        err = A + ": invalid layer count or attention dimensions";
        return false;
    }
    std::vector<int64_t> ff, fe;
    if (!m.int_array(A + ".expert_feed_forward_length", fe) || (int64_t) fe.size() != n_all) {
        err = "xeway model.meta: " + A + ".expert_feed_forward_length must have one value per block";
        return false;
    }
    if (m.has(A + ".feed_forward_length")) {
        if (!m.int_array(A + ".feed_forward_length", ff) || (int64_t) ff.size() != n_all) {
            err = "xeway model.meta: " + A + ".feed_forward_length must have one value per block";
            return false;
        }
    } else {
        ff.assign((size_t) n_all, 0);
    }
    s.ff_dense.assign((size_t) s.n_layer, 0);
    s.ff_exp.assign((size_t) s.n_layer, 0);
    s.moe_map.assign((size_t) s.n_layer, -1);
    s.recurrent.assign((size_t) n_all, false);
    s.n_moe_count = 0;
    s.n_ff_exp = 0;
    s.n_ff = 0;
    for (int64_t i = 0; i < n_all; ++i) {
        const bool rec = s.n_head_kv[(size_t) i] == 0;
        const int64_t f = ff[(size_t) i], fx = fe[(size_t) i];
        if (i >= s.n_layer) {
            if (rec || fx <= 0 || f != 0) {
                err = A + ": expected an MTP attention and MoE layer";
                return false;
            }
            s.recurrent[(size_t) i] = rec;
            continue;
        }
        if (!rec && s.n_head_kv[(size_t) i] != 1) {
            err = A + ": attention layer " + std::to_string(i) + " has " +
                  std::to_string(s.n_head_kv[(size_t) i]) + " K/V heads (NemoChonk's MQA has one)";
            return false;
        }
        if (f > 0 && fx > 0) {
            err = A + ": layer " + std::to_string(i) + " has both a dense FFN and experts";
            return false;
        }
        s.recurrent[(size_t) i] = rec;
        s.ff_dense[(size_t) i] = f;
        s.ff_exp[(size_t) i] = fx;
        s.n_ff = std::max(s.n_ff, f);
        if (fx > 0) {
            s.moe_map[(size_t) i] = s.n_moe_count++;
            s.n_ff_exp = std::max(s.n_ff_exp, fx);
        }
    }
    s.n_ff_shexp = s.n_ff_exp;
    if (s.n_moe_count > 0 && (s.n_expert <= 0 || s.n_expert_used <= 0 || s.n_expert_used > s.n_expert ||
                              s.n_expert_latent <= 0 || s.n_expert_latent > s.n_embd)) {
        err = A + ": invalid expert count, used count or moe_latent_size";
        return false;
    }
    s.expert_gate_bias = s.n_moe_count > 0;
    return true;
}

/// Populates `ModelSpec` for a native pack (qwen4exp or nemochonk) from model.meta.  The key names and their
/// validation mirror read_model_spec()'s paths; a missing required field or malformed value is an error naming
/// the key, never a default guessed from the compiled shape.
inline bool read_model_spec_meta(const XewayMeta& m, ModelSpec& s, std::string& err) {
    s = ModelSpec{};
    const std::string A = m.str("general.architecture");
    if (A.empty()) {
        err = "xeway model.meta: missing general.architecture";
        return false;
    }
    if (A == "nemochonk") return read_nemochonk_spec_meta(m, s, err);
    if (A == "hy_v4_flash" || A == "deepseek41" || A == "muse-glimmer") {
        XewayMetaView view(m);
        if (!read_model_spec(view, s, err)) {
            err = "xeway model.meta: " + err;
            return false;
        }
        return true;
    }
    if (A != "qwen4exp") {
        err = "xeway model.meta: architecture '" + A + "' is not supported by the native loader";
        return false;
    }
    s.arch = ModelArch::Qwen4Exp;
    s.arch_name = A;

    auto req_int = [&](const char* key, int64_t& out) -> bool {
        if (!m.integer(A + "." + key, out)) {
            err = "xeway model.meta: missing or invalid " + A + "." + key;
            return false;
        }
        return true;
    };
    auto opt_int = [&](const char* key, int64_t dflt = 0) -> int64_t {
        int64_t v = dflt;
        return m.integer(A + "." + key, v) ? v : dflt;
    };
    auto req_num = [&](const char* key, double& out) -> bool {
        if (!m.number(A + "." + key, out)) {
            err = "xeway model.meta: missing or invalid " + A + "." + key;
            return false;
        }
        return true;
    };
    auto opt_num = [&](const char* key, double dflt = 0.0) -> double {
        double v = dflt;
        return m.number(A + "." + key, v) ? v : dflt;
    };

    int64_t n_all = 0;
    if (!req_int("block_count", n_all)) return false;
    s.n_nextn = opt_int("nextn_predict_layers", 0);
    if (n_all <= 0 || s.n_nextn < 0 || s.n_nextn >= n_all) {
        err = A + ".block_count " + std::to_string(n_all) + " with " + std::to_string(s.n_nextn) + " MTP layers";
        return false;
    }
    s.n_layer = n_all - s.n_nextn;
    if (!req_int("embedding_length", s.n_embd)) return false;
    s.context_length = opt_int("context_length", 0);
    if (!req_num("attention.layer_norm_rms_epsilon", s.rms_eps)) return false;
    s.norm_eps = opt_num("attention.layer_norm_epsilon", 0.0);

    if (!req_int("attention.head_count", s.n_head)) return false;
    if (!m.has(A + ".attention.head_count_kv")) {
        err = "xeway model.meta: missing " + A + ".attention.head_count_kv";
        return false;
    }
    {
        int64_t kv = 0;
        if (m.integer(A + ".attention.head_count_kv", kv)) {
            s.n_head_kv.assign((size_t) n_all, kv);
        } else {
            std::vector<int64_t> arr;
            if (!m.int_array(A + ".attention.head_count_kv", arr) || (int64_t) arr.size() != n_all) {
                err = "xeway model.meta: invalid " + A + ".attention.head_count_kv";
                return false;
            }
            s.n_head_kv = arr;
        }
    }
    const int64_t head_w = s.n_head > 0 ? s.n_embd / s.n_head : 0;
    s.key_length = m.has(A + ".attention.key_length") ? opt_int("attention.key_length", head_w) : head_w;
    s.value_length = m.has(A + ".attention.value_length") ? opt_int("attention.value_length", head_w) : head_w;
    s.rope_dims = m.has(A + ".rope.dimension_count") ? opt_int("rope.dimension_count", s.key_length) : s.key_length;
    {
        std::vector<int64_t> sec;
        if (m.has(A + ".rope.dimension_sections")) {
            if (!m.int_array(A + ".rope.dimension_sections", sec)) {
                err = "xeway model.meta: invalid " + A + ".rope.dimension_sections";
                return false;
            }
            s.rope_sections.assign(sec.begin(), sec.end());
        }
    }
    s.rope_base = opt_num("rope.freq_base", 0.0);
    s.rope_scaling_type = m.str(A + ".rope.scaling.type");
    s.rope_scaling_factor = opt_num("rope.scaling.factor", 0.0);
    s.rope_scaling_orig_ctx = opt_num("rope.scaling.original_context_length", 0.0);
    s.yarn_beta_fast = opt_num("rope.scaling.yarn_beta_fast", 0.0);
    s.yarn_beta_slow = opt_num("rope.scaling.yarn_beta_slow", 0.0);
    s.yarn_log_mul = opt_num("rope.scaling.yarn_log_multiplier", 0.0);
    s.swa.assign((size_t) n_all, false);

    s.full_attention_interval = opt_int("full_attention_interval", 0);
    s.ssm_d_conv = opt_int("ssm.conv_kernel", 0);
    s.ssm_d_inner = opt_int("ssm.inner_size", 0);
    s.ssm_d_state = opt_int("ssm.state_size", 0);
    s.ssm_dt_rank = opt_int("ssm.time_step_rank", 0);
    s.ssm_n_group = opt_int("ssm.group_count", 0);
    s.kda_head_dim = opt_int("kda.head_dim", 0);
    s.kda_gate_lower_bound = opt_num("kda.gate_lower_bound", 0.0);

    s.recurrent.assign((size_t) n_all, false);
    if (m.has(A + ".attention.recurrent_layers")) {
        std::vector<int64_t> r;
        if (!m.int_array(A + ".attention.recurrent_layers", r) || (int64_t) r.size() != n_all) {
            err = A + ".attention.recurrent_layers must have one value per layer";
            return false;
        }
        for (int64_t i = 0; i < n_all; ++i) s.recurrent[(size_t) i] = i < s.n_layer && r[(size_t) i] != 0;
    } else {
        const int64_t iv = s.full_attention_interval > 0 ? s.full_attention_interval : 4;
        for (int64_t i = 0; i < s.n_layer; ++i) s.recurrent[(size_t) i] = (i + 1) % iv != 0;
    }
    if (s.ssm_d_inner <= 0 || s.ssm_d_state <= 0 || s.ssm_dt_rank <= 0 || s.ssm_n_group <= 0 || s.ssm_d_conv <= 0) {
        err = A + ": the gated delta-net needs ssm.conv_kernel, inner_size, state_size, time_step_rank and group_count";
        return false;
    }

    if (!req_int("expert_count", s.n_expert)) return false;
    if (!req_int("expert_used_count", s.n_expert_used)) return false;
    s.n_ff_exp = opt_int("expert_feed_forward_length", 0);
    s.n_ff_shexp = opt_int("expert_shared_feed_forward_length", 0);
    s.n_expert_shared = opt_int("expert_shared_count", s.n_ff_shexp > 0 ? 1 : 0);
    s.n_dense_lead = opt_int("leading_dense_block_count", 0);
    s.n_ff = opt_int("feed_forward_length", 0);
    s.gating = (ExpertGating) opt_int("expert_gating_func", 0);
    if (s.gating == ExpertGating::None) s.gating = ExpertGating::Softmax;
    if (s.gating != ExpertGating::Softmax && s.gating != ExpertGating::Sigmoid) {
        err = A + ".expert_gating_func is not supported";
        return false;
    }
    s.expert_weights_norm = opt_int("expert_weights_norm", 0) != 0;
    s.expert_weights_scale = opt_num("expert_weights_scale", 0.0);
    if (s.n_expert <= 0 || s.n_expert_used <= 0 || s.n_expert_used > s.n_expert || s.n_ff_exp <= 0) {
        err = A + ": expert_count " + std::to_string(s.n_expert) + ", expert_used_count " +
              std::to_string(s.n_expert_used) + ", expert_feed_forward_length " + std::to_string(s.n_ff_exp);
        return false;
    }

    s.hc = opt_int("hyper_connection.count", 0);
    s.hc_low_rank = opt_int("hyper_connection.low_rank", 0);
    s.hc_sinkhorn_iters = opt_int("hyper_connection.sinkhorn_iterations", 0);
    s.hc_eps = opt_num("hyper_connection.epsilon", 0.0);
    s.norm_gate_rank = opt_int("norm_gate_rank", 0);
    s.q_lora_rank = opt_int("attention.q_lora_rank", 0);
    s.kv_lora_rank = opt_int("attention.kv_lora_rank", 0);
    s.key_length_mla = opt_int("attention.key_length_mla", 0);
    s.value_length_mla = opt_int("attention.value_length_mla", 0);
    s.idx_n_head = opt_int("attention.indexer.head_count", 0);
    s.idx_key_length = opt_int("attention.indexer.key_length", 0);
    s.idx_top_k = opt_int("attention.indexer.top_k", 0);
    s.idx_kpool = opt_int("attention.indexer.kpool", 0);
    s.idx_kpool_select_tail = opt_int("attention.indexer.kpool_select_tail", 1) != 0;

    // The PLE module is fixed to these shapes in the compiled kernels; a metadata mismatch is refused
    // instead of silently reading a differently-shaped table row.
    if (m.has(A + ".ple.ngram_size") && opt_int("ple.ngram_size", kernels::NGRAM_SIZE) != kernels::NGRAM_SIZE) {
        err = A + ".ple.ngram_size does not match the engine's n-gram module";
        return false;
    }
    if (m.has(A + ".ple.heads_per_ngram") &&
        opt_int("ple.heads_per_ngram", kernels::HEADS_PER_NGRAM) != kernels::HEADS_PER_NGRAM) {
        err = A + ".ple.heads_per_ngram does not match the engine's n-gram module";
        return false;
    }
    const int64_t expected_ple_hd = s.n_embd / kernels::PLE_N_HEADS;
    if (m.has(A + ".embedding_length_per_layer_input") &&
        opt_int("embedding_length_per_layer_input", expected_ple_hd) != expected_ple_hd) {
        err = A + ".embedding_length_per_layer_input does not match embedding_length / 16";
        return false;
    }
    if (m.has(A + ".ple.layers")) {
        std::vector<int64_t> layers;
        if (!m.int_array(A + ".ple.layers", layers) || layers.size() != 1 || layers[0] != 1) {
            err = A + ".ple.layers must name layer 1 (the engine wires the PLE block at blk.1)";
            return false;
        }
    } else {
        err = "xeway model.meta: missing " + A + ".ple.layers";
        return false;
    }
    return true;
}

/// Reads the PLE hash constants from model.meta into `out`.  Returns false (leaving `out` at the built-in
/// artifact constants) when the file carries none, or on malformed/partial metadata with `err` set.
inline bool ple_consts_from_meta(const XewayMeta& m, strata::kernels::PleConsts& out, std::string& err) {
    out = strata::kernels::ple_artifact_consts();
    err.clear();
    const std::string A = m.str("general.architecture", "qwen4exp");
    const std::string km = A + ".ple.layer_multipliers";
    const std::string kv = A + ".ple.head_vocab_sizes";
    const std::string ko = A + ".ple.head_offsets";
    if (!m.has(km) && !m.has(kv) && !m.has(ko)) return false;
    if (!m.has(km) || !m.has(kv) || !m.has(ko)) {
        err = "xeway model.meta: partial " + A + ".ple.* constants (layer_multipliers, head_vocab_sizes and "
              "head_offsets must all be present)";
        return false;
    }
    std::vector<int64_t> mult, vocab, offs;
    if (!m.int_array(km, mult) || !m.int_array(kv, vocab) || !m.int_array(ko, offs) ||
        mult.size() != (size_t) strata::kernels::NGRAM_SIZE ||
        vocab.size() != (size_t) strata::kernels::PLE_N_HEADS ||
        offs.size() != (size_t) strata::kernels::PLE_N_HEADS) {
        err = "xeway model.meta: " + A + ".ple.* constants have unexpected lengths";
        return false;
    }
    for (int i = 0; i < strata::kernels::NGRAM_SIZE; ++i) {
        if (mult[(size_t) i] < 0) {
            err = "xeway model.meta: negative " + km + " entry";
            return false;
        }
        out.mult[(size_t) i] = (uint64_t) mult[(size_t) i];
    }
    uint64_t run = 0;
    for (int i = 0; i < strata::kernels::PLE_N_HEADS; ++i) {
        if (vocab[(size_t) i] < 2 || offs[(size_t) i] < 0 || (uint64_t) offs[(size_t) i] != run ||
            (uint64_t) offs[(size_t) i] + (uint64_t) vocab[(size_t) i] < run) {
            err = "xeway model.meta: inconsistent " + A + ".ple.head_vocab_sizes / head_offsets";
            return false;
        }
        out.vocab[(size_t) i] = (uint64_t) vocab[(size_t) i];
        out.offset[(size_t) i] = (uint64_t) offs[(size_t) i];
        run += out.vocab[(size_t) i];
        if (run > (uint64_t) std::numeric_limits<uint32_t>::max()) {
            err = "xeway model.meta: PLE head ranges exceed the 32-bit row index space";
            return false;
        }
    }
    int64_t v = 0;
    if (m.integer(A + ".ple.eos_token_id", v)) out.eos_token_id = (int32_t) v;
    if (m.integer(A + ".ple.image_token_id", v)) out.image_token_id = (int32_t) v;
    return true;
}

}  // namespace strata::artifact
