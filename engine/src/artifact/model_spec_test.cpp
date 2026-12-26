// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/artifact/model_spec_test.cpp - read_model_spec on synthetic GGUFs (no model, no GPU).
//
//   1. qwen35moe (Ornith-1.5's shape): the trunk excludes the MTP layer, every 4th layer is full attention, the
//      shared expert counts as one when only its width is written, the gating defaults to softmax;
//   2. glm5next (Project Maya's spelling of glm5-next, GLM-5.3-Flash's shape): a layer without K/V heads is
//      recurrent, the three dense layers do not route and the MoE index starts after them, the per-layer clamp;
//   3. qwen3moe (llm-jp-4.1's shape): nothing recurrent, no shared expert;
//   4. refusals, each naming what is wrong: an unknown architecture, a missing required key, an mHC of 3 streams;
//   5. deepseek41 (DeepSeek-V4.1-Flash's shape, XeMaya): the compressed layers' KV and top-k sources, the candidate
//      blocks, the Engram modules, sqrt-softplus gating, and the refusals llama.cpp's loader makes.
//
// `model_spec_test FILE...` reads real GGUFs (each one's first shard) and prints the shape instead.
//
// The fixtures carry only the metadata the reader looks at, and one F32[8] tensor so the file has a data section.
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/model_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// One metadata entry, already encoded after its key: the value type, then the value.
struct Kv {
    std::string key;
    std::vector<uint8_t> val;
};
Kv u32(const std::string& k, uint32_t v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 4);   // U32
    put<uint32_t>(e.val, v);
    return e;
}
Kv f32(const std::string& k, float v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 6);   // F32
    put<float>(e.val, v);
    return e;
}
Kv boolean(const std::string& k, bool v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 7);   // BOOL
    put<uint8_t>(e.val, v ? 1 : 0);
    return e;
}
Kv str(const std::string& k, const std::string& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 8);   // STRING
    put_str(e.val, v);
    return e;
}
Kv u32s(const std::string& k, const std::vector<uint32_t>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 4);   // of U32
    put<uint64_t>(e.val, v.size());
    for (uint32_t x : v) put<uint32_t>(e.val, x);
    return e;
}
Kv f32s(const std::string& k, const std::vector<float>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 6);   // of F32
    put<uint64_t>(e.val, v.size());
    for (float x : v) put<float>(e.val, x);
    return e;
}
Kv bools(const std::string& k, const std::vector<bool>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);   // ARRAY
    put<uint32_t>(e.val, 7);   // of BOOL
    put<uint64_t>(e.val, v.size());
    for (bool x : v) put<uint8_t>(e.val, x ? 1 : 0);
    return e;
}

// A GGUF v3 file with the metadata `kvs` and one F32[8] tensor, 32-byte aligned.
std::filesystem::path write_gguf(const std::vector<Kv>& kvs) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);             // n_tensors
    put<uint64_t>(b, kvs.size());    // n_kv
    for (const Kv& e : kvs) {
        put_str(b, e.key);
        b.insert(b.end(), e.val.begin(), e.val.end());
    }
    put_str(b, "t");
    put<uint32_t>(b, 1);             // n_dims
    put<uint64_t>(b, 8);
    put<uint32_t>(b, 0);             // F32
    put<uint64_t>(b, 0);             // offset from data_start
    b.resize((b.size() + 31) / 32 * 32 + 32, 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_model_spec_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

// One known-type tensor and no metadata for the static Hy4 projection-type checks.  The payload is synthetic zeros;
// only the directory geometry and type policy are under test, never numerical model output.
std::filesystem::path write_type_gguf(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    put_str(b, name);
    put<uint32_t>(b, (uint32_t) shape.size());
    for (uint64_t d : shape) put<uint64_t>(b, d);
    put<uint32_t>(b, type);
    put<uint64_t>(b, 0);
    strata::TensorInfo t;
    t.name = name;
    t.shape = shape;
    t.type = type;
    const uint64_t bytes = strata::tensor_payload_bytes(t);
    const size_t data_at = (b.size() + 31) / 32 * 32;
    b.resize(data_at + (size_t) bytes, 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_hy4flash_type_gate_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

bool projection_gate(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type,
                     int64_t first, int64_t last, std::string& err) {
    const auto path = write_type_gguf(name, shape, type);
    bool ok;
    {
        strata::GgufFile g(path.string());
        ok = strata::check_hy4flash_projection_types(g, first, last, err);
    }
    std::filesystem::remove(path);
    return ok;
}

bool read(const std::vector<Kv>& kvs, strata::ModelSpec& s, std::string& err) {
    const auto path = write_gguf(kvs);
    bool ok;
    {
        strata::GgufFile g(path.string());
        ok = strata::read_model_spec(g, s, err);
    }
    std::filesystem::remove(path);
    return ok;
}

std::vector<Kv> qwen35moe() {
    const std::string a = "qwen35moe.";
    return {str("general.architecture", "qwen35moe"), u32(a + "block_count", 41), u32(a + "nextn_predict_layers", 1),
            u32(a + "embedding_length", 2048), u32(a + "context_length", 262144),
            u32(a + "attention.head_count", 16), u32(a + "attention.head_count_kv", 2),
            u32(a + "attention.key_length", 256), u32(a + "attention.value_length", 256),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-6f), u32(a + "rope.dimension_count", 64),
            u32s(a + "rope.dimension_sections", {11, 11, 10, 0}), f32(a + "rope.freq_base", 1e7f),
            u32(a + "ssm.conv_kernel", 4), u32(a + "ssm.inner_size", 4096), u32(a + "ssm.state_size", 128),
            u32(a + "ssm.time_step_rank", 32), u32(a + "ssm.group_count", 16),
            u32(a + "full_attention_interval", 4), u32(a + "expert_count", 256), u32(a + "expert_used_count", 8),
            u32(a + "expert_feed_forward_length", 512), u32(a + "expert_shared_feed_forward_length", 512)};
}

std::vector<Kv> glm5next(uint32_t hc) {
    const std::string a = "glm5next.";
    std::vector<uint32_t> kv(46, 0);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = (i % 4 == 3 || i == 45) ? 1 : 0;
    return {str("general.architecture", "glm5next"), u32(a + "block_count", 46), u32(a + "nextn_predict_layers", 1),
            u32(a + "embedding_length", 4096), u32(a + "attention.head_count", 64), u32s(a + "attention.head_count_kv", kv),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), u32(a + "expert_count", 288),
            u32(a + "expert_used_count", 8), u32(a + "expert_feed_forward_length", 2048),
            u32(a + "expert_shared_feed_forward_length", 2048), u32(a + "expert_shared_count", 1),
            u32(a + "leading_dense_block_count", 3), u32(a + "feed_forward_length", 12288),
            u32(a + "expert_gating_func", 2), boolean(a + "expert_weights_norm", true),
            f32(a + "expert_weights_scale", 2.5f), f32s(a + "swiglu_clamp_exp", std::vector<float>(46, 10.0f)),
            u32(a + "hyper_connection.count", hc), u32(a + "hyper_connection.sinkhorn_iterations", 20),
            u32(a + "kda.head_dim", 128), f32(a + "kda.gate_lower_bound", -5.0f),
            u32(a + "attention.q_lora_rank", 1536), u32(a + "attention.kv_lora_rank", 512),
            u32(a + "attention.indexer.head_count", 32), u32(a + "attention.indexer.key_length", 128),
            u32(a + "attention.indexer.top_k", 2048), u32(a + "attention.indexer.kpool", 4),
            boolean(a + "attention.indexer.kpool_select_tail", true)};
}

Kv u64s(const std::string& k, const std::vector<uint64_t>& v) {
    Kv e{k, {}};
    put<uint32_t>(e.val, 9);    // ARRAY
    put<uint32_t>(e.val, 10);   // of U64
    put<uint64_t>(e.val, v.size());
    for (uint64_t x : v) put<uint64_t>(e.val, x);
    return e;
}

// DeepSeek-V4.1-Flash-1017's metadata as its GGUF (ISTA-DASLab's GSQ-RCO) writes it, the Engram tables shortened.
std::vector<Kv> deepseek41(uint32_t gating, uint32_t kv_src_first) {
    const std::string a = "deepseek41.";
    std::vector<uint32_t> ratios(43, 0);
    for (int l = 2; l < 20; ++l) ratios[(size_t) l] = 2;
    for (int l = 20; l < 40; ++l) ratios[(size_t) l] = 1;
    std::vector<uint64_t> mult(8, 1000003), offs, vocab;
    for (int c = 0; c < 48; ++c) { offs.push_back((uint64_t) c * 100); vocab.push_back(97); }
    std::vector<uint32_t> map(1000);
    for (uint32_t i = 0; i < map.size(); ++i) map[i] = i / 2;
    return {str("general.architecture", "deepseek41"), u32(a + "block_count", 40), u32(a + "embedding_length", 5120),
            u32(a + "context_length", 1048576), u32(a + "attention.head_count", 64), u32(a + "attention.head_count_kv", 1),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-20f), u32(a + "attention.key_length", 512),
            u32(a + "attention.value_length", 512), u32(a + "rope.dimension_count", 64), f32(a + "rope.freq_base", 1e4f),
            str(a + "rope.scaling.type", "yarn"), f32(a + "rope.scaling.factor", 16.0f),
            u32(a + "expert_count", 384), u32(a + "expert_used_count", 6), u32(a + "expert_gating_func", gating),
            u32(a + "expert_feed_forward_length", 2304), u32(a + "expert_shared_count", 1),
            f32(a + "expert_weights_scale", 1.5f), boolean(a + "expert_weights_norm", true),
            f32s(a + "swiglu_clamp_exp", std::vector<float>(40, 10.0f)), u32(a + "attention.q_lora_rank", 1280),
            u32(a + "attention.sliding_window", 128), u32(a + "attention.output_group_count", 8),
            u32(a + "attention.output_lora_rank", 1024), f32(a + "attention.compress_rope_freq_base", 160000.0f),
            u32s(a + "attention.compress_ratios", ratios), u32(a + "attention.indexer.head_count", 32),
            u32(a + "attention.indexer.key_length", 128), u32(a + "attention.indexer.top_k", 512),
            u32s(a + "attention.kv_source_layers", {kv_src_first, 8, 14, 20}),
            u32s(a + "attention.indexer.source_layers", {2, 8, 14, 20, 24, 28, 32, 36}),
            u32(a + "attention.indexer.candidate_source_layer", 20),
            u32(a + "attention.indexer.candidate_top_k_blocks", 2048), u32(a + "attention.indexer.candidate_block_size", 8),
            u32(a + "hyper_connection.count", 4), u32(a + "hyper_connection.sinkhorn_iterations", 20),
            f32(a + "hyper_connection.epsilon", 1e-6f), u32(a + "hash_layer_count", 0),
            u32s(a + "ple.layers", {1, 14}), u32(a + "ple.ngram_size", 4), u32(a + "ple.heads_per_ngram", 8),
            u32(a + "embedding_length_per_layer_input", 256), u64s(a + "ple.layer_multipliers", mult),
            u64s(a + "ple.head_offsets", offs), u64s(a + "ple.head_vocab_sizes", vocab),
            u32(a + "engram.pad_token_id", 2), u32s(a + "engram.token_map", map)};
}

std::vector<Kv> qwen3moe() {
    const std::string a = "qwen3moe.";
    return {str("general.architecture", "qwen3moe"), u32(a + "block_count", 32), u32(a + "embedding_length", 2560),
            u32(a + "attention.head_count", 40), u32(a + "attention.head_count_kv", 4),
            u32(a + "attention.key_length", 128), f32(a + "attention.layer_norm_rms_epsilon", 1e-6f),
            f32(a + "rope.freq_base", 5e5f), u32(a + "expert_count", 128), u32(a + "expert_used_count", 8),
            u32(a + "expert_feed_forward_length", 960)};
}

std::vector<Kv> muse_glimmer() {
    const std::string a = "muse-glimmer.";
    std::vector<bool> pattern(52);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = i % 4 < 3;
    return {str("general.architecture", "muse-glimmer"), u32(a + "block_count", 52),
            u32(a + "context_length", 1048576), u32(a + "embedding_length", 6656),
            u32(a + "feed_forward_length", 19968), u32(a + "attention.head_count", 32),
            u32(a + "attention.head_count_kv", 2), u32(a + "attention.key_length", 128),
            u32(a + "attention.value_length", 128), f32(a + "attention.layer_norm_rms_epsilon", 1e-5f),
            f32(a + "rope.freq_base", 500000.0f), f32(a + "final_logit_softcapping", 20.0f),
            f32(a + "logit_scale", 0.1961161345243454f), u32(a + "attention.sliding_window", 2048),
            bools(a + "attention.sliding_window_pattern", pattern)};
}

// Hy4.1-Flash's GGUF shape, with the large token map retained to exercise the reader's full-array path.  The
// sparse layers are 0, 1, 5, 9, ... (32 heads), the sliding layers have 64 heads, and blk.42 is the one NextN
// block.  Engram uses the GGUF's blk.1/11/21/31 tensor IDs, not the base config's 2, 12, 22, 32 IDs.
std::vector<Kv> hy4flash41(uint32_t blocks = 43, uint32_t nextn = 1) {
    const std::string a = "hy_v4_flash.";
    const uint32_t trunk = blocks - nextn;
    std::vector<uint32_t> heads(blocks), pattern(blocks), indexer(blocks);
    for (uint32_t l = 0; l < blocks; ++l) {
        const bool sparse = l < trunk && (l == 0 || l == 1 || (l >= 5 && (l - 5) % 4 == 0));
        heads[l] = l < trunk && !sparse ? 64 : 32;
        pattern[l] = l < trunk && !sparse ? 1 : 0;
        indexer[l] = sparse || l >= trunk ? 1 : 0;
    }
    std::vector<uint64_t> mult(12, 1000003), offs(64), vocab(64);
    for (size_t c = 0; c < offs.size(); ++c) {
        offs[c] = c * 100;
        vocab[c] = 97;
    }
    std::vector<uint32_t> map(120003);
    for (size_t i = 0; i < map.size(); ++i) map[i] = (uint32_t) i;
    return {str("general.architecture", "hy_v4_flash"), u32(a + "block_count", blocks),
            u32(a + "nextn_predict_layers", nextn), u32(a + "context_length", 1048576),
            u32(a + "embedding_length", 3072), u32(a + "vocab_size", 120832),
            u32s(a + "attention.head_count", heads), u32(a + "attention.head_count_kv", 1),
            u32(a + "attention.key_length", 576), u32(a + "attention.value_length", 512),
            u32(a + "attention.key_length_mla", 256), u32(a + "attention.value_length_mla", 256),
            u32(a + "attention.q_lora_rank", 1024), u32(a + "attention.kv_lora_rank", 512),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), u32(a + "rope.dimension_count", 64),
            f32(a + "rope.freq_base", 1e7f), f32(a + "rope.freq_base_swa", 1e4f),
            u32(a + "attention.sliding_window", 512), u32s(a + "attention.sliding_window_pattern", pattern),
            u32(a + "attention.indexer.head_count", 16), u32(a + "attention.indexer.key_length", 128),
            u32(a + "attention.indexer.top_k", 2048), u32(a + "attention.indexer.kpool", 4),
            boolean(a + "attention.indexer.kpool_select_tail", true), u32s(a + "attention.indexer.types", indexer),
            u32(a + "expert_count", 512), u32(a + "expert_used_count", 16),
            u32(a + "expert_feed_forward_length", 1536), u32(a + "expert_shared_count", 1),
            u32(a + "expert_gating_func", 2), boolean(a + "expert_weights_norm", true),
            f32(a + "expert_weights_scale", 3.998f), u32(a + "expert_latent_length", 1536),
            u32(a + "feed_forward_length", 13824), u32(a + "leading_dense_block_count", 1),
            f32s(a + "swiglu_clamp_exp", std::vector<float>(blocks, 10.0f)),
            u32(a + "hyper_connection.count", 4), f32(a + "hyper_connection.epsilon", 1e-6f),
            f32(a + "hyper_connection.magnitude", 2.0f), u32s(a + "ple.layers", {1, 11, 21, 31}),
            u32(a + "ple.ngram_size", 3), u32(a + "ple.heads_per_ngram", 8),
            u32(a + "embedding_length_per_layer_input", 96), u64s(a + "ple.layer_multipliers", mult),
            u64s(a + "ple.head_offsets", offs), u64s(a + "ple.head_vocab_sizes", vocab),
            u32(a + "engram.pad_token_id", 120002), u32s(a + "engram.token_map", map),
            str("tokenizer.chat_template", "Hy4.1-Flash :6124c78e")};
}
}  // namespace

// NemoChonk-Nano-95B-A7B-Preview's keys (AtomicChat's GGUF header, 2026-12-17)
std::vector<Kv> nemochonk(uint32_t hc = 3, uint32_t kv_heads = 1) {
    const std::string a = "nemochonk.";
    std::vector<uint32_t> ff(40, 0), fx(40, 0), kv(40, 0);
    for (uint32_t l : {0u, 1u, 38u, 39u}) ff[l] = 12288;
    for (uint32_t l : {3u, 7u, 12u, 17u, 22u, 27u, 32u, 36u}) kv[l] = kv_heads;
    for (uint32_t l = 3; l < 38; ++l)
        if (l != 6 && l != 11 && l != 16 && l != 21 && l != 26 && l != 31 && l != 35) fx[l] = 4096;
    return {str("general.architecture", "nemochonk"), u32(a + "block_count", 40), u32(a + "context_length", 1048576),
            u32(a + "embedding_length", 3072), u32s(a + "feed_forward_length", ff), u32(a + "attention.head_count", 16),
            u32s(a + "attention.head_count_kv", kv), f32(a + "rope.freq_base", 10000.0f),
            f32(a + "attention.layer_norm_rms_epsilon", 1e-5f), u32(a + "attention.key_length", 256),
            u32(a + "attention.value_length", 256), u32(a + "expert_count", 512), u32(a + "expert_used_count", 10),
            u32(a + "expert_shared_count", 1), u32s(a + "expert_feed_forward_length", fx),
            f32(a + "expert_weights_scale", 3.16f), boolean(a + "expert_weights_norm", true),
            u32(a + "expert_gating_func", 2), u32(a + "moe_latent_size", 768), u32(a + "attention.indexer.head_count", 4),
            u32(a + "attention.indexer.key_length", 128), u32(a + "attention.indexer.top_k", 2048),
            f32(a + "attention.layer_norm_epsilon", 1e-6f), u32(a + "ssm.conv_kernel", 4), u32(a + "ssm.group_count", 24),
            u32(a + "ssm.state_size", 128), u32(a + "ssm.time_step_rank", 24), u32(a + "ssm.inner_size", 1536),
            str(a + "router_bias_space", "score"), u32(a + "hyper_connection.count", hc)};
}

static int run() {
    std::string err;

    std::printf("qwen35moe (Ornith-1.5)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(qwen35moe(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::Qwen35Moe && s.n_layer == 40 && s.n_nextn == 1, "40 trunk layers and 1 MTP");
        check(s.recurrent[0] && s.recurrent[2] && !s.recurrent[3] && !s.recurrent[39] && !s.recurrent[40],
              "every 4th layer full attention, the MTP layer not recurrent");
        check(s.n_head_kv[3] == 2 && s.rope_sections.size() == 4 && s.rope_sections[2] == 10, "K/V heads, MRoPE sections");
        check(s.n_expert_shared == 1 && s.gating == strata::ExpertGating::Softmax, "one shared expert, softmax gating");
        check(s.n_moe_layers() == 40 && s.moe_index(5) == 5 && s.moe_index(40) == -1, "every trunk layer routes");
    }

    std::printf("glm5next (GLM-5.3-Flash, Project Maya's spelling)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(glm5next(4), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::Glm5Next && s.n_layer == 45 && s.n_nextn == 1, "45 trunk layers and 1 MTP");
        check(s.recurrent[0] && !s.recurrent[3] && s.recurrent[44] && !s.recurrent[45], "no K/V heads = KDA");
        check(!s.layer_routes(2) && s.moe_index(2) == -1 && s.moe_index(3) == 0 && s.moe_index(44) == 41,
              "the 3 dense layers do not route; the MoE index starts after them");
        check(s.n_moe_layers() == 42 && s.n_ff == 12288, "42 MoE layers, a 12288-wide dense FFN");
        check(s.gating == strata::ExpertGating::Sigmoid && s.expert_weights_norm && s.expert_weights_scale == 2.5,
              "sigmoid gating, normalised, x2.5");
        check(s.swiglu_clamp_exp.size() == 46 && s.swiglu_clamp_exp[10] == 10.0 && s.swiglu_clamp_shexp.empty(),
              "the per-layer clamp read, the absent one empty");
        check(s.hc == 4 && s.idx_kpool == 4 && s.idx_top_k == 2048 && s.idx_kpool_select_tail && s.kda_gate_lower_bound == -5.0,
              "mHC, indexer and KDA keys");
    }

    std::printf("qwen3moe (llm-jp-4.1)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(qwen3moe(), s, err);
        check(ok, ("reads: " + err).c_str());
        bool any = false;
        for (bool r : s.recurrent) any = any || r;
        check(s.n_layer == 32 && !any && s.n_expert_shared == 0 && s.n_head_kv[0] == 4, "full attention only, no shared expert");
    }

    std::printf("muse-glimmer (Muse Glimmer 1.5)\n");
    {
        strata::ModelSpec s;
        err.clear();
        const bool ok = read(muse_glimmer(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::MuseGlimmer && s.n_layer == 52 && s.n_nextn == 0 && s.dense(),
              "52 dense trunk layers, no MTP");
        check(s.layer_swa(0) && s.layer_swa(2) && !s.layer_swa(3) && s.layer_swa(48) && !s.layer_swa(51),
              "three SWA layers then a full-attention NoPE layer");
        check(s.swa_window == 2048 && s.rope_base_swa == s.rope_base && s.rope_swa_only,
              "the window and SWA RoPE base");
        check(std::fabs(s.logit_scale - 0.1961161345243454) < 1e-7 && s.final_logit_softcap == 20.0 &&
                  s.post_norm_eps == 1e-8,
              "logit scale, final softcap and the distinct post-norm epsilon");
        bool recurrent = false;
        for (bool r : s.recurrent) recurrent = recurrent || r;
        check(!recurrent && s.n_ff == 19968 && s.n_head_kv[0] == 2, "no recurrent layers, dense FFN and KV heads");

        auto erase_key = [](std::vector<Kv>& kvs, const std::string& key) {
            for (auto it = kvs.begin(); it != kvs.end(); ++it)
                if (it->key == key) { kvs.erase(it); return; }
        };
        auto kvs = muse_glimmer();
        erase_key(kvs, "muse-glimmer.logit_scale");
        check(!read(kvs, s, err) && err.find("logit_scale") != std::string::npos, "a missing logit scale, named");
        kvs = muse_glimmer();
        erase_key(kvs, "muse-glimmer.attention.sliding_window");
        check(!read(kvs, s, err) && err.find("sliding_window") != std::string::npos, "a missing window, named");
        kvs = muse_glimmer();
        for (Kv& kv : kvs)
            if (kv.key == "muse-glimmer.attention.sliding_window_pattern")
                kv = bools(kv.key, std::vector<bool>(51, true));
        check(!read(kvs, s, err) && err.find("another length") != std::string::npos, "a short pattern refused");
        kvs = muse_glimmer();
        erase_key(kvs, "muse-glimmer.attention.sliding_window_pattern");
        check(read(kvs, s, err) && s.layer_swa(2) && !s.layer_swa(3), "the period-4 fallback pattern");
    }

    std::printf("hy_v4_flash (Hy4.1-Flash)\n");
    {
        strata::ModelSpec s;
        err.clear();
        const bool ok = read(hy4flash41(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(ok && s.arch == strata::ModelArch::Hy4Flash && s.n_layer == 42 && s.n_nextn == 1 &&
                  s.context_length == 1048576 && s.n_embd == 3072,
              "43 blocks become 42 trunk layers plus one NextN layer");
        check(ok && s.heads.size() == 43 && s.heads[0] == 32 && s.heads[1] == 32 && s.heads[2] == 64 &&
                  s.heads[42] == 32 && s.n_head == 64,
              "the per-layer 32/64-head geometry includes blk.42 separately");
        check(ok && !s.swa[0] && !s.swa[1] && s.swa[2] && s.idx_layer[0] && s.idx_layer[1] &&
                  !s.idx_layer[2] && s.n_moe_layers() == 41 && !s.layer_routes(0) && s.layer_routes(1),
              "the sparse/sliding pattern and leading dense layer are preserved");
        check(ok && s.engram_layers.size() == 4 && s.engram_index(1) == 0 && s.engram_index(11) == 1 &&
                  s.engram_index(21) == 2 && s.engram_index(31) == 3 && s.engram_index(2) == -1 &&
                  s.engram_ngram == 3 && s.engram_n_heads == 16 && s.engram_head_dim == 96,
              "Engram uses the GGUF blk.1/11/21/31 IDs and 16 heads of width 96");
        check(ok && s.engram_token_map.size() == 120003 && s.engram_token_map[120002] == 120002 &&
                  s.n_expert == 512 && s.n_expert_used == 16 && s.n_ff_shexp == 1536 && s.hc == 4 &&
                  s.gating == strata::ExpertGating::Sigmoid,
              "the full token map, experts, shared width, four streams and sigmoid routing");

        err.clear();
        const bool base_ok = read(hy4flash41(42, 0), s, err);
        check(base_ok, ("base 42/0 reads: " + err).c_str());
        check(base_ok && s.n_layer == 42 && s.n_nextn == 0 && s.heads.size() == 42,
              "the base 42/0 shape is not confused with the GGUF 43/1 shape");

        auto bad = hy4flash41();
        for (Kv& kv : bad)
            if (kv.key == "hy_v4_flash.ple.layers") kv = u32s(kv.key, {42, 11, 21, 31});
        err.clear();
        check(!read(bad, s, err) && err.find("Engram layer 42") != std::string::npos,
              "blk.42 cannot be reused as a trunk Engram layer");
    }

    std::printf("Hy4.1-Flash quant tensor types\n");
    {
        std::string type_err;
        check(projection_gate("blk.0.attn_q_a.weight", {256}, 11, 0, 42, type_err),
              "Q3_K ordinary trunk projection passes the static type gate");
        check(projection_gate("blk.0.attn_q_a.weight", {256}, 12, 0, 42, type_err),
              "Q4_K ordinary trunk projection passes the static type gate");
        check(projection_gate("blk.0.attn_q_a.weight", {256}, 14, 0, 42, type_err),
              "Q6_K ordinary trunk projection passes the static type gate");
        check(projection_gate("blk.0.attn_q_a.weight", {32}, 8, 0, 42, type_err),
              "Q8_0 ordinary trunk projection passes the static type gate");
        check(!projection_gate("blk.0.attn_q_a.weight", {32}, 30, 0, 42, type_err) &&
                  type_err.find("BF16") != std::string::npos && type_err.find("blk.0.attn_q_a.weight") != std::string::npos,
              "BF16 trunk projection is refused with its tensor name");
        check(!projection_gate("blk.0.attn_q_a.weight", {32}, 0, 0, 42, type_err) &&
                  type_err.find("F32") != std::string::npos,
              "F32 trunk projection is refused explicitly");
        check(projection_gate("blk.42.attn_q_a.weight", {32}, 30, 0, 42, type_err),
              "blk.42 BF16 is outside the trunk-only range");
        check(!projection_gate("blk.42.attn_q_a.weight", {32}, 30, 42, 43, type_err) &&
                  type_err.find("blk.42") != std::string::npos && type_err.find("BF16") != std::string::npos,
              "blk.42 BF16 is refused when embedded NextN is requested");
        check(!projection_gate("blk.0.attn_q_a.weight", {64}, 40, 0, 42, type_err) &&
                  type_err.find("NVFP4") != std::string::npos && type_err.find("ordinary MMVQ") != std::string::npos,
              "NVFP4 ordinary projection is refused as outside the MMVQ list");
        check(projection_gate("blk.0.ffn_gate_exps.weight", {64, 1, 1}, 40, 0, 42, type_err),
              "NVFP4 expert tensor is left to the separate native-expert path (runtime unverified)");

        auto geometry = [](uint32_t type, int want_elements, int want_bytes) {
            int elements = 0, bytes = 0;
            return strata::block_geometry(type, elements, bytes) && elements == want_elements && bytes == want_bytes;
        };
        check(geometry(11, 256, 110) && geometry(12, 256, 144) && geometry(14, 256, 210),
              "Q3_K/Q4_K/Q6_K block geometry is available to the host reader");
        check(geometry(40, 64, 36) && geometry(43, 1, 1) &&
                  std::string(strata::ggml_type_name(40)) == "NVFP4" &&
                  std::string(strata::ggml_type_name(43)) == "F8_E4M3",
              "NVFP4 and F8_E4M3 names and block geometry are explicit");
        check(projection_gate("per_layer_token_embd.weight", {96, 1}, 43, 0, 42, type_err),
              "a type-43 Engram table opens as a synthetic GGUF tensor");

        const uint8_t encoded[] = {0x00, 0x01, 0x38, 0xB8, 0x7E, 0x7F, 0xFF};
        const float expected[] = {0.0f, 1.0f / 512.0f, 1.0f, -1.0f, 448.0f, NAN, NAN};
        bool f8_ok = true;
        for (size_t i = 0; i < sizeof(encoded); ++i) {
            const float got = strata::f8_e4m3_to_fp32(encoded[i]);
            f8_ok = f8_ok && (std::isnan(expected[i]) ? std::isnan(got) : got == expected[i]);
        }
        check(f8_ok && std::signbit(strata::f8_e4m3_to_fp32(0x80)),
              "F8_E4M3 CPU decode covers subnormal, normal, sign, maximum and NaN values");
    }

    std::printf("refusals\n");
    {
        strata::ModelSpec s;
        auto kvs = qwen3moe();
        kvs[0] = str("general.architecture", "llama");
        check(!read(kvs, s, err) && err.find("'llama'") != std::string::npos, "an unknown architecture, named");
        kvs = qwen3moe();
        kvs.erase(kvs.begin() + 8);   // expert_count
        check(!read(kvs, s, err) && err.find("qwen3moe.expert_count") != std::string::npos, "a missing key, named");
        check(!read(glm5next(3), s, err) && err.find("hyper_connection.count") != std::string::npos, "an mHC of 3 streams");
    }

    std::printf("deepseek41 (DeepSeek-V4.1-Flash)\n");
    {
        strata::ModelSpec s;
        const bool ok = read(deepseek41(4, 2), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::DeepSeek41 && s.n_layer == 40 && s.n_nextn == 0, "40 trunk layers, no MTP");
        check(s.gating == strata::ExpertGating::SqrtSoftplus && s.n_ff_shexp == 2304 && s.n_moe_layers() == 40,
              "sqrt-softplus, the shared expert n_ff_exp wide, every layer routes");
        check(s.compress_ratios.size() == 40 && s.kv_src[0] == -1 && s.kv_src[7] == 2 && s.kv_src[9] == 8 &&
                  s.kv_src[25] == 20 && s.topk_src[25] == 24 && s.topk_src[39] == 36,
              "each compressed layer reads the latest KV and top-k source");
        check(s.cand_src == 20 && s.cand_topk_blocks == 2048 && s.cand_block_size == 8, "the candidate blocks");
        check(s.engram_layers.size() == 2 && s.engram_index(14) == 1 && s.engram_index(2) == -1 &&
                  s.engram_n_heads == 24 && s.engram_head_dim == 256 && s.engram_token_map.size() == 1000 &&
                  s.engram_token_map[999] == 499,
              "two Engram modules of 24 heads, the token map");
        check(s.sliding_window == 128 && s.o_group_count == 8 && s.o_lora_rank == 1024 && s.compress_rope_base == 160000.0,
              "the window, the grouped output, the compressed RoPE base");
        check(!read(deepseek41(2, 2), s, err) && err.find("sqrtsoftplus") != std::string::npos, "sigmoid gating refused");
        check(!read(deepseek41(4, 0), s, err) && err.find("compress ratio 0") != std::string::npos,
              "a KV source on an uncompressed layer refused");
    }

    std::printf("nemochonk (Mistral 5 Nano)\n");
    {
        strata::ModelSpec s;
        err.clear();
        const bool ok = read(nemochonk(), s, err);
        check(ok, ("reads: " + err).c_str());
        check(s.arch == strata::ModelArch::NemoChonk && s.n_layer == 40 && s.n_nextn == 0, "40 trunk layers, no MTP");
        check(s.recurrent[0] && s.recurrent[2] && !s.recurrent[3] && !s.recurrent[36] && s.recurrent[39],
              "no K/V head = a gated delta product layer");
        check(s.ff_dense[0] == 12288 && s.ff_dense[39] == 12288 && s.ff_dense[3] == 0 && s.n_ff == 12288,
              "the dense FFN on layers 0, 1, 38, 39");
        check(s.n_moe_layers() == 28 && s.moe_index(3) == 0 && s.moe_index(6) == -1 && s.moe_index(37) == 27 &&
                  !s.layer_routes(2) && s.n_ff_exp == 4096 && s.n_ff_shexp == 4096 && s.n_expert_latent == 768,
              "28 latent MoE layers, the FFN-less ones skipped");
        check(s.hc == 3 && s.hc_static && s.ssm_householder == 3 && s.relu_clamp == 16.0 && !s.router_bias_on_logits &&
                  s.no_rope && !s.moe_has_gate && s.moe_act == 2 && s.idx_top_k == 2048 && s.expert_gate_bias,
              "static 3-stream HC, 3 delta steps, clamped ReLU^2, NoPE, the indexer");
        check(!read(nemochonk(4), s, err) && err.find("NemoChonk configuration") != std::string::npos, "4 streams refused");
        check(!read(nemochonk(3, 2), s, err) && err.find("K/V heads") != std::string::npos, "two K/V heads refused");
    }

    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}

// Real files: print the shape read_model_spec finds, or why it refuses.
static int dump(int argc, char** argv) {
    int bad = 0;
    for (int i = 1; i < argc; ++i) {
        strata::GgufFile g(argv[i]);
        strata::ModelSpec s;
        std::string err;
        if (!strata::read_model_spec(g, s, err)) {
            std::printf("%s: REFUSED: %s\n", argv[i], err.c_str());
            ++bad;
            continue;
        }
        int64_t rec = 0, comp = 0;
        for (bool r : s.recurrent) rec += r;
        for (int64_t r : s.compress_ratios) comp += r != 0;
        std::printf("%s: %s, %lld trunk + %lld MTP layers, n_embd %lld, %lld heads, experts %lld (%lld used, %lld MoE "
                    "layers), recurrent %lld, gating %u, mHC %lld, indexer top-k %lld, compressed %lld, Engram %zu\n",
                    argv[i], s.arch_name.c_str(), (long long) s.n_layer, (long long) s.n_nextn, (long long) s.n_embd,
                    (long long) s.n_head, (long long) s.n_expert, (long long) s.n_expert_used,
                    (long long) s.n_moe_layers(), (long long) rec, (unsigned) s.gating, (long long) s.hc,
                    (long long) s.idx_top_k, (long long) comp, s.engram_layers.size());
        if (s.arch == strata::ModelArch::Hy4Flash) {
            std::string trunk_err, nextn_err;
            const bool trunk_ok = strata::check_hy4flash_projection_types(g, 0, s.n_layer, trunk_err);
            const bool nextn_ok = s.n_nextn == 0 ||
                                  strata::check_hy4flash_projection_types(g, s.n_layer, s.n_layer + s.n_nextn, nextn_err);
            std::printf("  ordinary projection types: trunk %s; embedded NextN %s\n",
                        trunk_ok ? "ok" : trunk_err.c_str(),
                        s.n_nextn == 0 ? "n/a" : nextn_ok ? "ok" : nextn_err.c_str());
        }
    }
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    try {
        if (argc > 1) return dump(argc, argv);
        return run();
    } catch (const std::exception& e) {
        std::printf("model_spec_test: %s\n", e.what());
        return 1;
    }
}
