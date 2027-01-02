// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vision.cpp - see include/strata/core/vision.hpp.
//
// Qwen3-VL's ViT as stable-diffusion.cpp runs it for Qwen-Image-2.1's edits (the same ViT the chat models' mmproj
// files carry, without DeepStack there): 16 x 16 patches (the two temporal
// kernels of the conv3d summed: an image is its own second frame) in the order of the 2 x 2 merge (merged row, merged
// column, row in the block, column in it), the learned 48 x 48 position embeddings resized bilinearly (corners
// aligned), 2D rotary embeddings (half the pairs by row, half by column), blocks of LayerNorm, attention over every
// patch and a GELU (tanh) MLP; after the DeepStack layers a merger of 4 patches (LayerNorm over the 4, GELU (erf) MLP),
// and at the end the final LayerNorm per patch and the same merger.
//
// On the CPU (open_cpu) the same steps run in FP32 rows, every product's weight packed as int8 when the file is read
// and the products W8A8 (the weights int8, a scale per kCpuI8Block inputs of an output; the activations quantized a row
// at a time: i8_linear); with XESTRATA_VISION_CPU_I8=0 the weights are packed in BF16 instead and the products are
// bf16_linear (kernels/cpu/cpu_ops.hpp), the attention's two products the same way (kernels/cpu/vision_cpu.hpp), the
// closer form.

#include "strata/core/vision.hpp"
#include "strata/core/vision_glimmer.hpp"
#include "strata/core/vision_loan.hpp"
#include "strata/image/qi_gguf.hpp"
#include "strata/image/safetensors.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/mapped_file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace strata::core {

namespace gpu = strata::gpu;
namespace image = strata::image;   // the rows and the attention it shares with the image engine

namespace {

constexpr int kTypeF16 = 1, kTypeF32 = 0, kTypeBF16 = 30, kTypeQ8_0 = 8;

// The inputs one int8 scale covers in the opt-in int8 products, the weights' and the activations' alike.
constexpr int kCpuI8Block = 32;

// A weight's element i as FP32.  The chat models' mmproj files hold BF16 and an F32 patch embedding; Qwen-Image's hold
// F16 (2026-11-12, the files XeStrata downloads); a user's own may be Q8_0 (llama-quantize's, which the documents
// describe: blocks of 32 int8 values after an FP16 scale).  The GPU's products take FP16 weights and the CPU's BF16,
// so every type is converted once, here.
float weight_at(const void* data, int type, size_t i) {
    switch (type) {
        case kTypeF16: return kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(data)[i]);
        case kTypeF32: return reinterpret_cast<const float*>(data)[i];
        case kTypeBF16: return kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(data)[i]);
        case kTypeQ8_0: {
            const auto* block = reinterpret_cast<const uint8_t*>(data) + (i / 32) * 34;
            uint16_t d;
            std::memcpy(&d, block, 2);
            return kernels::f32_from_f16(d) * (float) reinterpret_cast<const int8_t*>(block + 2)[i % 32];
        }
        default: throw std::runtime_error("vision: a weight of type " + std::to_string(type));
    }
}

bool weight_type_ok(int type) {
    return type == kTypeF16 || type == kTypeF32 || type == kTypeBF16 || type == kTypeQ8_0;
}

void put(void* d, const void* h, size_t bytes) {
    if (!gpu::copy(d, h, bytes))
        throw std::runtime_error(std::string("vision: copy: ") + gpu::last_error());
}

bool is_safetensors_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint64_t n = 0;
    bool ok = std::fread(&n, 1, 8, f) == 8 && n > 0 && n <= (64ull << 20);
    if (ok) {
        int c = 0;
        if (std::fseek(f, 8, SEEK_SET) != 0) ok = false;
        else {
            while ((c = std::fgetc(f)) != EOF && (c == ' ' || c == '\n' || c == '\r' || c == '\t')) {}
            ok = c == '{';
        }
    }
    std::fclose(f);
    return ok;
}

// A native pack's vision store: `vision.bin` (tensors aligned, named by source name) and its sibling
// `vision.txt` index (`# xeway native vision source index v1`, optional `# meta key value` rows).  Returns
// whether `path` names such a store and fills the index and payload paths.
bool xeway_vision_paths(const std::string& path, std::string& index_path, std::string& bin_path) {
    auto ends_with = [](const std::string& s, const char* suffix) {
        const size_t n = std::strlen(suffix);
        return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
    };
    if (ends_with(path, ".txt")) {
        index_path = path;
        bin_path = path.substr(0, path.size() - 4) + ".bin";
    } else if (ends_with(path, ".bin")) {
        bin_path = path;
        index_path = path.substr(0, path.size() - 4) + ".txt";
    } else {
        return false;
    }
    std::ifstream f(index_path, std::ios::binary);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (line[0] != '#') return false;
        if (line.find("xeway native vision source index v1") != std::string::npos) return true;
        // Only comment lines can precede the banner; a short header must still find it.
        if (line.size() > 1 && line.rfind("# xeway native vision", 0) == 0) return true;
    }
    return false;
}

// Source-name -> canonical Pixtral graph name (the names the GGUF mmproj loader and the encoder read).
std::string pixtral_vision_canonical_name(const std::string& name, bool& known) {
    known = true;
    if (name == "vision_encoder.ln_pre.weight") return "v.pre_ln.weight";
    if (name == "vision_encoder.patch_conv.weight") return "v.patch_embd.weight";
    if (name == "pre_mm_projector_norm.weight") return "mm.input_norm.weight";
    if (name == "patch_merger.merging_layer.weight") return "mm.patch_merger.weight";
    if (name == "vision_language_adapter.w_in.weight") return "mm.1.weight";
    if (name == "vision_language_adapter.w_out.weight") return "mm.2.weight";
    if (name == "v.token_embd.img_break") return name;
    static const std::string pfx = "vision_encoder.transformer.layers.";
    if (name.rfind(pfx, 0) == 0) {
        size_t pos = pfx.size();
        size_t dot = name.find('.', pos);
        if (dot != std::string::npos && dot > pos) {
            const std::string idx = name.substr(pos, dot - pos);
            const std::string rest = name.substr(dot + 1);
            bool digits = !idx.empty();
            for (char c : idx) if (!std::isdigit((unsigned char) c)) digits = false;
            if (digits) {
                static const std::map<std::string, const char*> tails = {
                    {"attention.wq.weight", "attn_q.weight"},
                    {"attention.wk.weight", "attn_k.weight"},
                    {"attention.wv.weight", "attn_v.weight"},
                    {"attention.wo.weight", "attn_out.weight"},
                    {"attention_norm.weight", "ln1.weight"},
                    {"ffn_norm.weight", "ln2.weight"},
                    {"feed_forward.w1.weight", "ffn_gate.weight"},
                    {"feed_forward.w2.weight", "ffn_down.weight"},
                    {"feed_forward.w3.weight", "ffn_up.weight"},
                };
                const auto it = tails.find(rest);
                if (it != tails.end()) return "v.blk." + idx + "." + it->second;
            }
        }
    }
    known = false;
    return name;
}

// Source-name -> canonical Hy4.1-Flash (hy_v4_flash) graph name.  The checkpoint's vit.* names map to the same
// canonical names the GGUF mmproj loader (clip.projector_type = "hy_v4_flash") reads.
std::string hy4_vision_canonical_name(const std::string& name, bool& known) {
    known = true;
    if (name == "vit.embeddings.patch_embedding.weight") return "v.patch_embd.weight";
    if (name == "vit.embeddings.patch_embedding.bias") return "v.patch_embd.bias";
    if (name == "vit.embeddings.position_embedding.weight") return "v.position_embd.weight";
    if (name == "vit.perceive.norm.weight") return "mm.pre_norm.weight";
    if (name == "vit.perceive.proj.0.weight") return "mm.0.weight";
    if (name == "vit.perceive.proj.0.bias") return "mm.0.bias";
    if (name == "vit.perceive.proj.2.weight") return "mm.2.weight";
    if (name == "vit.perceive.proj.2.bias") return "mm.2.bias";
    if (name == "vit.perceive.image_newline") return "v.image_newline";
    static const std::string pfx = "vit.layers.";
    if (name.rfind(pfx, 0) == 0) {
        size_t pos = pfx.size();
        size_t dot = name.find('.', pos);
        if (dot != std::string::npos && dot > pos) {
            const std::string idx = name.substr(pos, dot - pos);
            const std::string rest = name.substr(dot + 1);
            bool digits = !idx.empty();
            for (char c : idx) if (!std::isdigit((unsigned char) c)) digits = false;
            if (digits) {
                static const std::map<std::string, const char*> tails = {
                    {"input_layernorm.weight", "ln1.weight"},
                    {"input_layernorm.bias", "ln1.bias"},
                    {"post_attention_layernorm.weight", "ln2.weight"},
                    {"post_attention_layernorm.bias", "ln2.bias"},
                    {"self_attn.q_proj.weight", "attn_q.weight"},
                    {"self_attn.q_proj.bias", "attn_q.bias"},
                    {"self_attn.k_proj.weight", "attn_k.weight"},
                    {"self_attn.k_proj.bias", "attn_k.bias"},
                    {"self_attn.v_proj.weight", "attn_v.weight"},
                    {"self_attn.v_proj.bias", "attn_v.bias"},
                    {"self_attn.o_proj.weight", "attn_out.weight"},
                    {"self_attn.o_proj.bias", "attn_out.bias"},
                    {"mlp.dense_h_to_4h.weight", "ffn_up.weight"},
                    {"mlp.dense_h_to_4h.bias", "ffn_up.bias"},
                    {"mlp.dense_4h_to_h.weight", "ffn_down.weight"},
                    {"mlp.dense_4h_to_h.bias", "ffn_down.bias"},
                };
                const auto it = tails.find(rest);
                if (it != tails.end()) return "v.blk." + idx + "." + it->second;
            }
        }
    }
    known = false;
    return name;
}

// Source-name -> canonical DeepSeek-V4.1-Flash (deepseek4v) vision graph name.
// Ignores optional VL routing biases (layers.*.ffn.gate.bias_vl), which PlainModel::load_ds41 reads directly.
std::string ds41_vision_canonical_name(const std::string& name, bool& known) {
    known = true;
    if (name == "vision.patch_embed.proj.weight") return "v.patch_embd.weight";
    if (name == "vision.patch_embed.proj.bias") return "v.patch_embd.bias";
    if (name == "vision.norm.weight") return "v.post_ln.weight";
    if (name == "aligner.w1.weight") return "mm.1.weight";
    if (name == "aligner.w1.bias") return "mm.1.bias";
    if (name == "aligner.w2.weight") return "mm.2.weight";
    if (name == "aligner.w2.bias") return "mm.2.bias";
    if (name == "image_start") return "v.token_embd.img_start";
    if (name == "image_end") return "v.token_embd.img_end";
    if (name == "image_newline") return "v.image_newline";
    static const std::string pfx = "vision.blocks.";
    if (name.rfind(pfx, 0) == 0) {
        size_t pos = pfx.size();
        size_t dot = name.find('.', pos);
        if (dot != std::string::npos && dot > pos) {
            const std::string idx = name.substr(pos, dot - pos);
            const std::string rest = name.substr(dot + 1);
            bool digits = !idx.empty();
            for (char c : idx) if (!std::isdigit((unsigned char) c)) digits = false;
            if (digits) {
                static const std::map<std::string, const char*> tails = {
                    {"norm1.weight", "ln1.weight"},
                    {"norm2.weight", "ln2.weight"},
                    {"attn.wqkv.weight", "attn_qkv.weight"},
                    {"attn.wqkv.bias", "attn_qkv.bias"},
                    {"attn.wo.weight", "attn_out.weight"},
                    {"attn.wo.bias", "attn_out.bias"},
                    {"mlp.w1.weight", "ffn_gate_up.weight"},
                    {"mlp.w2.weight", "ffn_down.weight"},
                };
                const auto it = tails.find(rest);
                if (it != tails.end()) return "v.blk." + idx + "." + it->second;
            }
        }
    }
    known = false;
    return name;
}

bool is_strata_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t magic[6]{};
    const size_t n = std::fread(magic, 1, 6, f);
    std::fclose(f);
    static constexpr uint8_t kMagic[6] = {'S', 'T', 'R', 'A', 'T', 'A'};
    return n == 6 && std::memcmp(magic, kMagic, 6) == 0;
}

bool is_yskn_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint8_t magic[4]{};
    const size_t n = std::fread(magic, 1, 4, f);
    std::fclose(f);
    static constexpr uint8_t kMagic[4] = {'Y', 'S', 'K', 'N'};
    return n == 4 && std::memcmp(magic, kMagic, 4) == 0;
}

uint64_t type_bytes(int type) { return type == kTypeF32 ? 4 : 2; }

uint64_t elements(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::runtime_error("vision: a negative tensor dimension");
        n *= (uint64_t) d;
    }
    return n;
}

// Minimal reader for .strata vision shard manifest JSON ("vision_config" numbers + "tensors" entries).
struct StrataVitTensor {
    int type = kTypeBF16;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && std::isspace((unsigned char) s[p])) ++p; }
    bool eat(char c) { ws(); if (p < s.size() && s[p] == c) { ++p; return true; } return false; }
    std::string str() {
        ws();
        if (p >= s.size() || s[p] != '"') throw std::runtime_error("vision: expected JSON string");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) ++p;
            out.push_back(s[p++]);
        }
        if (p >= s.size()) throw std::runtime_error("vision: unterminated JSON string");
        ++p;
        return out;
    }
    double num() {
        ws();
        char* end = nullptr;
        const double v = std::strtod(s.c_str() + p, &end);
        if (end == s.c_str() + p) throw std::runtime_error("vision: expected JSON number");
        p = (size_t) (end - s.c_str());
        return v;
    }
    void skip() {
        ws();
        if (p >= s.size()) return;
        const char c = s[p];
        if (c == '"') { (void) str(); return; }
        if (c == '{') {
            ++p;
            if (eat('}')) return;
            do { (void) str(); eat(':'); skip(); } while (eat(','));
            eat('}');
            return;
        }
        if (c == '[') {
            ++p;
            if (eat(']')) return;
            do { skip(); } while (eat(','));
            eat(']');
            return;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace((unsigned char) s[p])) ++p;
    }
};

}  // namespace

Vision::Vision() = default;

Vision::~Vision() {
    if (staged_) detach();
    drop_scratch();
    for (void* p : allocs_) gpu::free(p);
}

const uint16_t* Vision::upload_f16_dev(const uint16_t* src, int64_t count) {
    const size_t bytes = (size_t) count * sizeof(uint16_t);
    if (staged_) {
        constexpr size_t kChunkMax = 32ull << 20;
        auto round256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        if (staged_chunks_.empty() ||
            (!staged_chunks_.back().empty() && round256(staged_chunks_.back().size()) + bytes > kChunkMax)) {
            staged_chunks_.emplace_back();
        }
        auto& chunk = staged_chunks_.back();
        const size_t off = round256(chunk.size());
        chunk.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(chunk.data() + off, src, bytes);
        staged_refs_.push_back({staged_chunks_.size() - 1, (uint64_t) off});
        return reinterpret_cast<const uint16_t*>((uintptr_t) staged_refs_.size());
    }
    uint16_t* d = image::alloc<uint16_t>(allocs_, count, "vision");
    put(d, src, bytes);
    return d;
}

const float* Vision::upload_f32_dev(const float* src, int64_t count) {
    const size_t bytes = (size_t) count * sizeof(float);
    if (staged_) {
        constexpr size_t kChunkMax = 32ull << 20;
        auto round256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        if (staged_chunks_.empty() ||
            (!staged_chunks_.back().empty() && round256(staged_chunks_.back().size()) + bytes > kChunkMax)) {
            staged_chunks_.emplace_back();
        }
        auto& chunk = staged_chunks_.back();
        const size_t off = round256(chunk.size());
        chunk.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(chunk.data() + off, src, bytes);
        staged_refs_.push_back({staged_chunks_.size() - 1, (uint64_t) off});
        return reinterpret_cast<const float*>((uintptr_t) staged_refs_.size());
    }
    float* d = image::alloc<float>(allocs_, count, "vision");
    put(d, src, bytes);
    return d;
}

Vision::W Vision::linear(const std::string& name, bool as_bf16) {
    const TensorInfo* t = image::find_checked(*g_, name + ".weight");
    if (t == nullptr || t->shape.size() != 2) throw std::runtime_error("vision: no " + name);
    W w;
    w.k = (int64_t) t->shape[0];
    w.n = (int64_t) t->shape[1];
    w.bf16 = as_bf16;
    const TensorInfo* b = image::find_checked(*g_, name + ".bias");
    if (b != nullptr && ((int) b->type != kTypeF32 || (int64_t) b->elements() != w.n))   // #29: read as w.n floats
        throw std::runtime_error("vision: " + name + ".bias does not match its weight");
    const int type = (int) t->type;
    if (pool_) {
        if (!weight_type_ok(type))
            throw std::runtime_error("vision: " + name + ": type " + std::to_string(t->type));
        const void* data = g_->tensor_data(*t);
        const int64_t k = w.k;
        auto row = [&](int o, float* dst) {
            for (int64_t i = 0; i < k; ++i) dst[i] = weight_at(data, type, (size_t) (o * k + i));
            return true;
        };
        const bool ok = i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) w.k, (int) w.n, kCpuI8Block,
                                                         kernels::cpu::i8_gemm_weight_levels(isa_), row, w.q8)
                            : kernels::cpu::bf16_pack_rows(*pool_, (int) w.k, (int) w.n, row, w.b16);
        if (!ok) throw std::runtime_error("vision: " + name + ": cannot pack it");
        w.b = b != nullptr ? reinterpret_cast<const float*>(g_->tensor_data(*b)) : nullptr;
        weight_bytes_ += w.b16.bytes() + w.q8.bytes() + (b ? (uint64_t) w.n * 4 : 0);
        return w;
    }
    weight_bytes_ += (uint64_t) (w.n * w.k) * 2 + (b ? (uint64_t) w.n * 4 : 0);
    if (dry_) return w;
    if (!weight_type_ok(type))
        throw std::runtime_error("vision: " + name + ": type " + std::to_string(t->type));
    std::vector<uint16_t> h((size_t) (w.n * w.k));
    if (as_bf16) {
        if (type == kTypeBF16) {
            std::memcpy(h.data(), g_->tensor_data(*t), h.size() * 2);
        } else {
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::bf16_from_f32(weight_at(g_->tensor_data(*t), type, i));
        }
    } else if (type == kTypeF16) {
        std::memcpy(h.data(), g_->tensor_data(*t), h.size() * 2);
    } else {
        for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(weight_at(g_->tensor_data(*t), type, i));
    }
    w.w = upload_f16_dev(h.data(), (int64_t) h.size());
    if (b != nullptr) {
        w.b = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*b)), w.n);
    }
    return w;
}

const float* Vision::upload_f32(const float* src, int64_t count) {
    weight_bytes_ += (uint64_t) count * 4;
    if (pool_) {
        owned_f32_.emplace_back(src, src + count);
        return owned_f32_.back().data();
    }
    if (dry_) return nullptr;
    return upload_f32_dev(src, count);
}

Vision::W Vision::linear_from_f32(int64_t n, int64_t k, const float* w_f32, const float* b_f32, bool as_bf16) {
    W w;
    w.n = n;
    w.k = k;
    w.bf16 = as_bf16;
    if (pool_) {
        auto row = [&](int o, float* dst) {
            std::memcpy(dst, w_f32 + (size_t) o * (size_t) k, (size_t) k * sizeof(float));
            return true;
        };
        const bool ok = i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) k, (int) n, kCpuI8Block,
                                                         kernels::cpu::i8_gemm_weight_levels(isa_), row, w.q8)
                            : kernels::cpu::bf16_pack_rows(*pool_, (int) k, (int) n, row, w.b16);
        if (!ok) throw std::runtime_error("vision: cannot pack linear weight");
        weight_bytes_ += w.b16.bytes() + w.q8.bytes();
        if (b_f32 != nullptr) w.b = upload_f32(b_f32, n);
        return w;
    }
    weight_bytes_ += (uint64_t) (n * k) * 2;
    if (!dry_) {
        std::vector<uint16_t> h((size_t) (n * k));
        if (as_bf16) {
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::bf16_from_f32(w_f32[i]);
        } else {
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(w_f32[i]);
        }
        w.w = upload_f16_dev(h.data(), (int64_t) h.size());
    }
    if (b_f32 != nullptr) w.b = upload_f32(b_f32, n);
    return w;
}

Vision::W Vision::linear_concat3(const std::string& a, const std::string& b, const std::string& c, bool as_bf16) {
    const std::string names[3] = {a, b, c};
    int64_t k = 0, total_n = 0;
    bool has_bias = false;
    const TensorInfo* ts[3]{};
    const TensorInfo* bs[3]{};
    for (int i = 0; i < 3; ++i) {
        ts[i] = image::find_checked(*g_, names[i] + ".weight");
        if (ts[i] == nullptr || ts[i]->shape.size() != 2 || !weight_type_ok((int) ts[i]->type))
            throw std::runtime_error("vision: no " + names[i]);
        if (i == 0) k = (int64_t) ts[i]->shape[0];
        else if ((int64_t) ts[i]->shape[0] != k) throw std::runtime_error("vision: QKV width mismatch");
        total_n += (int64_t) ts[i]->shape[1];
        bs[i] = image::find_checked(*g_, names[i] + ".bias");
        if (bs[i] != nullptr) {
            if ((int) bs[i]->type != kTypeF32 || (int64_t) bs[i]->elements() != (int64_t) ts[i]->shape[1])
                throw std::runtime_error("vision: " + names[i] + ".bias mismatch");
            has_bias = true;
        }
    }
    std::vector<float> wf((size_t) (total_n * k));
    std::vector<float> bf(has_bias ? (size_t) total_n : 0, 0.f);
    int64_t row_off = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ni = (int64_t) ts[i]->shape[1];
        const void* data = g_->tensor_data(*ts[i]);
        const int type = (int) ts[i]->type;
        for (int64_t e = 0; e < ni * k; ++e) wf[(size_t) (row_off * k + e)] = weight_at(data, type, (size_t) e);
        if (bs[i] != nullptr) std::memcpy(bf.data() + row_off, g_->tensor_data(*bs[i]), (size_t) ni * 4);
        row_off += ni;
    }
    return linear_from_f32(total_n, k, wf.data(), has_bias ? bf.data() : nullptr, as_bf16);
}

Vision::Norm Vision::norm(const std::string& name) {
    Norm n;
    for (const char* part : {".weight", ".bias"}) {
        const TensorInfo* t = image::find_checked(*g_, name + part);
        if (t == nullptr || (int) t->type != kTypeF32) throw std::runtime_error("vision: no " + name);
        const auto c = (int64_t) t->elements();
        weight_bytes_ += (uint64_t) c * 4;
        if (pool_) {
            (part[1] == 'w' ? n.w : n.b) = reinterpret_cast<const float*>(g_->tensor_data(*t));
            continue;
        }
        if (dry_) continue;
        (part[1] == 'w' ? n.w : n.b) = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*t)), c);
    }
    return n;
}

Vision::Norm Vision::rms_norm(const std::string& name, int64_t width) {
    const TensorInfo* t = image::find_checked(*g_, name + ".weight");
    if (t == nullptr || !weight_type_ok((int) t->type) || (int64_t) t->elements() != width)
        throw std::runtime_error("vision: no valid " + name + ".weight");
    std::vector<float> w((size_t) width);
    const void* data = g_->tensor_data(*t);
    for (int64_t i = 0; i < width; ++i) w[(size_t) i] = weight_at(data, (int) t->type, (size_t) i);
    Norm n;
    n.w = upload_f32(w.data(), width);
    return n;
}

void Vision::collect_staged_bindings() {
    staged_bindings_.clear();
    auto bind16 = [&](const uint16_t*& p) {
        if (p == nullptr) return;
        const size_t idx = (size_t) (reinterpret_cast<uintptr_t>(p) - 1u);
        staged_bindings_.push_back({&p, nullptr, staged_refs_[idx].chunk, staged_refs_[idx].off});
        p = nullptr;
    };
    auto bind32 = [&](const float*& p) {
        if (p == nullptr) return;
        const size_t idx = (size_t) (reinterpret_cast<uintptr_t>(p) - 1u);
        staged_bindings_.push_back({nullptr, &p, staged_refs_[idx].chunk, staged_refs_[idx].off});
        p = nullptr;
    };
    auto bind_norm = [&](Norm& n) { bind32(n.w); bind32(n.b); };
    auto bind_w = [&](W& w) { bind16(w.w); bind32(w.b); };
    auto bind_merger = [&](Merger& m) { bind_norm(m.norm); bind_w(m.fc1); bind_w(m.fc2); };
    bind16(patch_w_);
    bind32(patch_b_);
    bind_w(glimmer_patch0_);
    bind_w(glimmer_patch1_);
    bind_norm(pre_ln_);
    for (Layer& l : layers_) {
        bind_norm(l.ln1);
        bind_norm(l.ln2);
        bind_w(l.qkv);
        bind_w(l.o);
        bind_w(l.up);
        bind_w(l.down);
        bind_w(l.gate);
        bind32(l.ls1);
        bind32(l.ls2);
    }
    bind_merger(final_);
    bind_w(glimmer_fc3_);
    bind_w(patch_merger_);
    for (Merger& m : deepstack_) bind_merger(m);
}

bool Vision::open_staged(const std::string& path, std::string& err) {
    s_ = nullptr;
    dry_ = false;
    staged_ = true;
    attached_ = false;
    staged_chunks_.clear();
    staged_refs_.clear();
    staged_bindings_.clear();
    if (!read(path, err)) {
        staged_ = false;
        staged_chunks_.clear();
        staged_refs_.clear();
        return false;
    }
    collect_staged_bindings();
    g_.reset();
    return true;
}

bool Vision::open(const std::string& path, void* stream, std::string& err, bool dry) {
    s_ = stream;
    dry_ = dry;
    if (!read(path, err)) return false;
    if (dry_) return true;
    return gemm_.init(s_, 16, err);
}

bool Vision::open_cpu(const std::string& path, int threads, std::string& err) {
    if (!kernels::cpu::cpu_avx2_ok()) {
        err = "the CPU vision encoder needs AVX2";
        return false;
    }
    pool_ = std::make_unique<kernels::cpu::ExpertPool>(std::max(1, threads), true, true, 0, 0, true);
    const std::vector<int> cores = kernels::cpu::physical_cores(false);
    if (pool_->workers() > 0 && !cores.empty()) host_cpu_ = cores[0];
    const char* e = strata::env_get("VISION_CPU_I8");
    i8_ = e == nullptr || std::strcmp(e, "0") != 0;   // the default: the int8 products; =0 the BF16 ones
    isa_ = kernels::cpu::i8_gemm_isa();
    return read(path, err);
}

// Inkling-2-Mini's ViT shape (its vision_config), before a file's own values replace it.
int64_t Vision::inkling_defaults() {
    C_ = 1024;
    heads_ = 16;
    ffn_ = 4096;
    patch_ = 20;
    merge_ = 2;
    out_dim_ = 2304;
    grid_ = 32;
    eps_ = 1e-5f;
    return 23;
}

// Reads an Inkling-2-Mini .strata vision shard (Section 0 JSON manifest + Section 1 BF16/F16/F32 weights) into the
// same Vision structs used for GGUF mmproj files.
bool Vision::read_strata(const std::string& path, std::string& err) {
    try {
        artifact::StrataFileReader rd;
        if (!rd.open(path, err)) return false;
        if (!rd.is_vision_shard()) {
            err = "vision: " + path + " is not a vision shard";
            return false;
        }
        int64_t layers = inkling_defaults();
        std::unordered_map<std::string, StrataVitTensor> tensors;
        JsonCursor jc{rd.manifest_json()};
        if (!jc.eat('{')) throw std::runtime_error("vision: invalid shard manifest JSON");
        if (!jc.eat('}')) {
            do {
                const std::string key = jc.str();
                jc.eat(':');
                if (key == "vision_config" && jc.eat('{')) {
                    if (!jc.eat('}')) {
                        do {
                            const std::string ck = jc.str();
                            jc.eat(':');
                            if (ck == "hidden_size") C_ = (int64_t) jc.num();
                            else if (ck == "num_hidden_layers") layers = (int64_t) jc.num();
                            else if (ck == "num_attention_heads") heads_ = (int64_t) jc.num();
                            else if (ck == "native_patch_size" || ck == "patch_size") patch_ = (int64_t) jc.num();
                            else if (ck == "adapter_merge_size" || ck == "spatial_merge_size") merge_ = (int64_t) jc.num();
                            else if (ck == "posemb_grid_size") grid_ = (int64_t) jc.num();
                            else if (ck == "text_hidden_size") out_dim_ = (int64_t) jc.num();
                            else if (ck == "layer_norm_eps") eps_ = (float) jc.num();
                            else if (ck == "mlp_ratio") ffn_ = (int64_t) std::llround((double) C_ * jc.num());
                            else jc.skip();
                        } while (jc.eat(','));
                        jc.eat('}');
                    }
                } else if (key == "tensors" && jc.eat('[')) {
                    if (!jc.eat(']')) {
                        do {
                            if (!jc.eat('{')) throw std::runtime_error("vision: bad tensor entry");
                            std::string tname;
                            StrataVitTensor vt;
                            if (!jc.eat('}')) {
                                do {
                                    const std::string tk = jc.str();
                                    jc.eat(':');
                                    if (tk == "name") tname = jc.str();
                                    else if (tk == "dtype") {
                                        const std::string dt = jc.str();
                                        if (dt == "bf16" || dt == "BF16") vt.type = kTypeBF16;
                                        else if (dt == "f16" || dt == "F16" || dt == "fp16") vt.type = kTypeF16;
                                        else if (dt == "f32" || dt == "F32" || dt == "fp32") vt.type = kTypeF32;
                                        else throw std::runtime_error("vision: unsupported shard dtype " + dt);
                                    } else if (tk == "shape" && jc.eat('[')) {
                                        if (!jc.eat(']')) {
                                            do { vt.shape.push_back((int64_t) jc.num()); } while (jc.eat(','));
                                            jc.eat(']');
                                        }
                                    } else if (tk == "offset") vt.off = (uint64_t) jc.num();
                                    else if (tk == "bytes") vt.bytes = (uint64_t) jc.num();
                                    else jc.skip();
                                } while (jc.eat(','));
                                jc.eat('}');
                            }
                            if (!tname.empty()) tensors[tname] = std::move(vt);
                        } while (jc.eat(','));
                        jc.eat(']');
                    }
                } else {
                    jc.skip();
                }
            } while (jc.eat(','));
            jc.eat('}');
        }
        std::vector<uint8_t> s1;
        if (!rd.read_section(1, s1, err)) return false;
        std::unordered_map<std::string, VitTensor> view;
        for (auto& [name, vt] : tensors) {
            if (vt.off + vt.bytes > s1.size()) throw std::runtime_error("vision: shard tensor out of range: " + name);
            if (vt.bytes < elements(vt.shape) * type_bytes(vt.type))
                throw std::runtime_error("vision: shard tensor shorter than its shape: " + name);
            view[name] = {vt.type, std::move(vt.shape), s1.data() + vt.off};
        }
        build_inkling_vit(view, layers, path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Reads the native pack's `vision.safetensors`: the Qwen3-VL vision tower as a standard safetensors file with the
// vision config in `__metadata__` (xeway.vision.*).  The tensor bytes are mapped in place while the ViT is built.
bool Vision::read_safetensors(const std::string& path, std::string& err) {
    try {
        image::SafeTensors st(path);
        platform::MappedFile map(path);
        const uint64_t base = st.data_base();
        if (base > map.size()) throw std::runtime_error("vision: " + path + ": header length past the file");
        glimmer_weights_.reset();
        glimmer_ = false;
        glimmer_video_pool_ = 0;
        glimmer_video_max_tokens_ = 0;
        glimmer_rope_theta_ = 10000.f;
        glimmer_patch0_ = {};
        glimmer_patch1_ = {};
        glimmer_fc3_ = {};
        pixtral_ = false;
        patch_merger_ = {};
        img_break_.clear();
        layers_.clear();
        deepstack_.clear();
        owned_f32_.clear();
        const std::string proj = st.meta("xeway.vision.projector_type");
        if (proj != "qwen3vl_merger")
            throw std::runtime_error("vision: " + path + ": unsupported native vision projector '" + proj + "'");
        auto meta_i = [&](const char* key, int64_t def) -> int64_t {
            const std::string v = st.meta(key);
            if (v.empty()) return def;
            size_t pos = 0;
            long long x = 0;
            try { x = std::stoll(v, &pos); } catch (const std::exception&) { pos = 0; }
            if (pos != v.size()) throw std::runtime_error(std::string("vision: bad metadata ") + key + "=" + v);
            return (int64_t) x;
        };
        auto meta_f = [&](const char* key, float def) -> float {
            const std::string v = st.meta(key);
            if (v.empty()) return def;
            char* end = nullptr;
            const float x = std::strtof(v.c_str(), &end);
            if (end == v.c_str() || *end != '\0')
                throw std::runtime_error(std::string("vision: bad metadata ") + key + "=" + v);
            return x;
        };
        C_ = meta_i("xeway.vision.embedding_length", 0);
        heads_ = meta_i("xeway.vision.attention.head_count", 0);
        ffn_ = meta_i("xeway.vision.feed_forward_length", 0);
        const int64_t layers = meta_i("xeway.vision.block_count", 0);
        out_dim_ = meta_i("xeway.vision.projection_dim", 0);
        patch_ = meta_i("xeway.vision.patch_size", 16);
        merge_ = meta_i("xeway.vision.spatial_merge_size", 2);
        eps_ = meta_f("xeway.vision.attention.layer_norm_epsilon", 1e-6f);
        const int64_t in_ch = meta_i("xeway.vision.in_channels", 3);
        const int64_t temporal = meta_i("xeway.vision.temporal_patch_size", 2);
        const int64_t num_pos = meta_i("xeway.vision.num_position_embeddings", 0);
        if (C_ <= 0 || heads_ <= 0 || ffn_ <= 0 || layers <= 0 || out_dim_ <= 0 || patch_ <= 0 || merge_ <= 1 ||
            num_pos <= 0 || in_ch != 3 || temporal != 2 || C_ % heads_ != 0)
            throw std::runtime_error("vision: bad native vision metadata in " + path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
        has_cls_ = false;
        neox_rope_ = true;
        gelu_erf_mlp_ = false;
        align_corners_ = true;
        image_mean_ = {0.5f, 0.5f, 0.5f};
        image_std_ = {0.5f, 0.5f, 0.5f};
        grid_ = (int64_t) std::lround(std::sqrt((double) num_pos));
        std::unordered_map<std::string, VitTensor> view;
        for (const auto& [name, t] : st.tensors()) {
            int type = -1;
            if (t.dtype == "BF16") type = kTypeBF16;
            else if (t.dtype == "F32") type = kTypeF32;
            else if (t.dtype == "F16") type = kTypeF16;
            else throw std::runtime_error("vision: " + path + ": unsupported dtype " + t.dtype + " for " + name);
            if (t.end < t.begin || base > map.size() || t.end > map.size() - base)
                throw std::runtime_error("vision: " + path + ": " + name + " is outside the file");
            if (t.end - t.begin < elements(t.shape) * type_bytes(type))
                throw std::runtime_error("vision: " + path + ": " + name + " is shorter than its shape");
            view[name] = {type, t.shape, map.data() + base + t.begin};
        }
        build_qwen3vl_vit(view, layers, path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Builds Pixtral/Mistral 5's RMSNorm ViT and learned patch merger from the native vision store's canonical tensors.
// Unlike the Qwen3-VL native builder above, the source checkpoint's weights are already in standard [out][in]
// safetensors order (the same orientation the GGUF mmproj loader's W uses) and its norms carry a weight only.
void Vision::build_pixtral_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                               int64_t layers) {
    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        if (!weight_type_ok(vt.type)) throw std::runtime_error("vision: bad dtype for " + name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto s_rms = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        if ((int64_t) w.size() != C_) throw std::runtime_error("vision: " + pfx + " RMSNorm size mismatch");
        return {upload_f32(w.data(), C_), nullptr};
    };
    auto s_lin = [&](const std::string& pfx, int64_t want_n, int64_t want_k, bool as_bf16 = true) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        if ((want_n > 0 && n != want_n) || (want_k > 0 && k != want_k))
            throw std::runtime_error("vision: " + pfx + " shape " + std::to_string(n) + "x" +
                                     std::to_string(k) + " does not match its metadata");
        const std::vector<float> w = get_f32(pfx + ".weight");
        const float* b = nullptr;
        std::vector<float> bv;
        if (tensors.find(pfx + ".bias") != tensors.end()) {
            bv = get_f32(pfx + ".bias");
            if ((int64_t) bv.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
            b = bv.data();
        }
        return linear_from_f32(n, k, w.data(), b, as_bf16);
    };

    const uint64_t pk = (uint64_t) (3 * patch_ * patch_);
    const VitTensor& p0 = find("v.patch_embd.weight");
    if (elements(p0.shape) != (uint64_t) C_ * pk)
        throw std::runtime_error("vision: the patch embedding does not match its metadata");
    if (!weight_type_ok(p0.type)) throw std::runtime_error("vision: bad patch embedding dtype");
    std::vector<float> pw((size_t) (C_ * pk));
    for (size_t i = 0; i < pw.size(); ++i) pw[i] = weight_at(p0.data, p0.type, i);
    if (pool_) {
        patch16_ = linear_from_f32(C_, (int64_t) pk, pw.data(), nullptr);
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::bf16_from_f32(pw[i]);
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
        }
    }
    pre_ln_ = s_rms("v.pre_ln");
    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Layer l;
        l.ln1 = s_rms(p + "ln1");
        l.ln2 = s_rms(p + "ln2");
        const std::vector<float> q = get_f32(p + "attn_q.weight");
        const std::vector<float> k = get_f32(p + "attn_k.weight");
        const std::vector<float> v = get_f32(p + "attn_v.weight");
        if ((int64_t) q.size() != C_ * C_ || (int64_t) k.size() != C_ * C_ || (int64_t) v.size() != C_ * C_)
            throw std::runtime_error("vision: Pixtral QKV projection shape mismatch");
        std::vector<float> qkv((size_t) (3 * C_ * C_));
        std::copy(q.begin(), q.end(), qkv.begin());
        std::copy(k.begin(), k.end(), qkv.begin() + (size_t) (C_ * C_));
        std::copy(v.begin(), v.end(), qkv.begin() + (size_t) (2 * C_ * C_));
        l.qkv = linear_from_f32(3 * C_, C_, qkv.data(), nullptr, /*as_bf16=*/true);
        l.o = s_lin(p + "attn_out", C_, C_, /*as_bf16=*/false);
        l.gate = s_lin(p + "ffn_gate", ffn_, C_, /*as_bf16=*/true);
        l.up = s_lin(p + "ffn_up", ffn_, C_, /*as_bf16=*/true);
        l.down = s_lin(p + "ffn_down", C_, ffn_, /*as_bf16=*/true);
        layers_.push_back(std::move(l));
    }
    const int64_t merged = C_ * merge_ * merge_;
    patch_merger_ = s_lin("mm.patch_merger", C_, merged);
    final_.norm = s_rms("mm.input_norm");
    final_.fc1 = s_lin("mm.1", out_dim_, C_);
    final_.fc2 = s_lin("mm.2", out_dim_, out_dim_);
    if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");
    const std::vector<float> ib = get_f32("v.token_embd.img_break");
    if ((int64_t) ib.size() != out_dim_) throw std::runtime_error("vision: img_break size mismatch");
    img_break_ = ib;
    weight_bytes_ += (uint64_t) out_dim_ * 4;
}

// Hy4.1-Flash's (hy_v4_flash) ViT + projector from the native vision store's canonical tensors.  Same graph the
// GGUF mmproj loader builds for clip.projector_type = "hy_v4_flash": LayerNorm (weight+bias) ViT blocks with
// separate Q/K/V projections, learned 2D position embeddings, and the rmsnorm_mlp_adapter projector
// (RMSNorm mm.pre_norm -> 2x2 stride-2 conv mm.0 -> GELU(erf) -> 1x1 conv mm.2 -> v.image_newline per row).
void Vision::build_hy4_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                           int64_t layers) {
    if (C_ <= 0 || heads_ <= 0 || patch_ <= 0) throw std::runtime_error("vision: bad shape in " + path);
    hd_ = C_ / heads_;
    if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
    hy4_ = true;
    pixtral_ = false;
    has_cls_ = false;
    neox_rope_ = true;
    gelu_erf_mlp_ = false;
    align_corners_ = false;

    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        if (!weight_type_ok(vt.type)) throw std::runtime_error("vision: bad dtype for " + name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    // LayerNorm with weight + bias (the Hy4 ViT blocks use LayerNorm, not RMSNorm)
    auto s_norm = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
            throw std::runtime_error("vision: " + pfx + " norm size mismatch");
        return {upload_f32(w.data(), (int64_t) w.size()), upload_f32(b.data(), (int64_t) b.size())};
    };
    // RMSNorm with weight only (the projector's pre-norm)
    auto s_rms = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        if ((int64_t) w.size() != C_) throw std::runtime_error("vision: " + pfx + " RMSNorm size mismatch");
        return {upload_f32(w.data(), C_), nullptr};
    };
    auto s_lin = [&](const std::string& pfx, int64_t want_n, int64_t want_k) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        if ((want_n > 0 && n != want_n) || (want_k > 0 && k != want_k))
            throw std::runtime_error("vision: " + pfx + " shape " + std::to_string(n) + "x" +
                                     std::to_string(k) + " does not match its metadata");
        const std::vector<float> w = get_f32(pfx + ".weight");
        const float* b = nullptr;
        std::vector<float> bv;
        if (tensors.find(pfx + ".bias") != tensors.end()) {
            bv = get_f32(pfx + ".bias");
            if ((int64_t) bv.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
            b = bv.data();
        }
        return linear_from_f32(n, k, w.data(), b);
    };

    // Patch embedding: HF Conv2d [C][3][patch][patch] flattens to the engine's [C][3*patch*patch] CHW order directly.
    const int64_t pk = 3 * patch_ * patch_;
    const std::vector<float> pw = get_f32("v.patch_embd.weight");
    if ((int64_t) pw.size() != C_ * pk)
        throw std::runtime_error("vision: the patch embedding does not match its metadata");
    const std::vector<float> pb = get_f32("v.patch_embd.bias");
    if ((int64_t) pb.size() != C_) throw std::runtime_error("vision: patch embedding bias size mismatch");
    if (pool_) {
        patch16_ = linear_from_f32(C_, pk, pw.data(), pb.data());
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (uint64_t) C_ * 4;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(pw[i]);
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
            patch_b_ = upload_f32_dev(pb.data(), C_);
        }
    }

    // Learned 2D position embeddings: HF [grid*grid][C] flattens to the engine's flat [grid*grid*C] directly.
    const std::vector<float> pos = get_f32("v.position_embd.weight");
    grid_ = (int64_t) std::lround(std::sqrt((double) (pos.size() / (size_t) C_)));
    if (grid_ * grid_ * C_ != (int64_t) pos.size())
        throw std::runtime_error("vision: position embeddings are not a square grid");
    pos_ = pos;

    // 27 ViT layers: LayerNorm(weight+bias), separate Q/K/V (weight+bias) concatenated, O, FFN up/down.
    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Layer l;
        l.ln1 = s_norm(p + "ln1");
        l.ln2 = s_norm(p + "ln2");
        std::vector<float> qkvw((size_t) (3 * C_ * C_));
        std::vector<float> qkvb((size_t) (3 * C_));
        int64_t part = 0;
        for (const char* proj : {"attn_q", "attn_k", "attn_v"}) {
            const std::vector<float> w = get_f32(p + proj + ".weight");
            const std::vector<float> b = get_f32(p + proj + ".bias");
            if ((int64_t) w.size() != C_ * C_ || (int64_t) b.size() != C_)
                throw std::runtime_error("vision: " + p + proj + " size mismatch");
            std::memcpy(qkvw.data() + (size_t) part * C_ * C_, w.data(), w.size() * 4);
            std::memcpy(qkvb.data() + (size_t) part * C_, b.data(), b.size() * 4);
            ++part;
        }
        l.qkv = linear_from_f32(3 * C_, C_, qkvw.data(), qkvb.data());
        l.o = s_lin(p + "attn_out", C_, C_);
        l.up = s_lin(p + "ffn_up", ffn_, C_);
        l.down = s_lin(p + "ffn_down", C_, ffn_);
        layers_.push_back(std::move(l));
    }

    // Hy4 projector: RMSNorm mm.pre_norm -> 2x2 stride-2 conv mm.0 -> GELU(erf) -> 1x1 conv mm.2.
    // mm.0.weight: HF Conv2d [mid][C][2][2] (memory [oc][ic][ky][kx]) permuted to the engine's merge-order
    // [oc][ky][kx][ic], exactly as the GGUF mmproj loader does for its [kw][kh][ic][oc] ggml layout.
    const VitTensor& w0t = find("mm.0.weight");
    if (w0t.shape.size() != 4)
        throw std::runtime_error("vision: hy_v4_flash mm.0.weight is not a 4D conv tensor");
    const int64_t mid = (int64_t) w0t.shape[0];
    if ((int64_t) w0t.shape[1] != C_ || (int64_t) w0t.shape[2] != merge_ || (int64_t) w0t.shape[3] != merge_)
        throw std::runtime_error("vision: hy_v4_flash mm.0.weight shape does not match metadata");
    const std::vector<float> w0_raw = get_f32("mm.0.weight");
    const std::vector<float> b0 = get_f32("mm.0.bias");
    if ((int64_t) b0.size() != mid) throw std::runtime_error("vision: mm.0.bias size mismatch");
    const int64_t in0 = C_ * merge_ * merge_;
    std::vector<float> w0_perm((size_t) (mid * in0));
    for (int64_t oc = 0; oc < mid; ++oc)
        for (int64_t ic = 0; ic < C_; ++ic)
            for (int64_t ky = 0; ky < merge_; ++ky)
                for (int64_t kx = 0; kx < merge_; ++kx) {
                    const size_t src_i = (size_t) (((oc * C_ + ic) * merge_ + ky) * merge_ + kx);
                    const size_t dst_i = (size_t) (oc * in0 + (ky * merge_ + kx) * C_ + ic);
                    w0_perm[dst_i] = w0_raw[src_i];
                }
    // mm.2.weight: HF Conv2d [out_dim][mid][1][1] flattens to [out_dim][mid] directly.
    const VitTensor& w2t = find("mm.2.weight");
    if (w2t.shape.size() != 4 || (int64_t) w2t.shape[0] != out_dim_ || (int64_t) w2t.shape[1] != mid ||
        (int64_t) w2t.shape[2] != 1 || (int64_t) w2t.shape[3] != 1)
        throw std::runtime_error("vision: hy_v4_flash mm.2.weight shape does not match metadata");
    const std::vector<float> w2_flat = get_f32("mm.2.weight");
    const std::vector<float> b2 = get_f32("mm.2.bias");
    if ((int64_t) b2.size() != out_dim_) throw std::runtime_error("vision: mm.2.bias size mismatch");

    final_ = {s_rms("mm.pre_norm"),
              linear_from_f32(mid, in0, w0_perm.data(), b0.data()),
              linear_from_f32(out_dim_, mid, w2_flat.data(), b2.data())};
    if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");

    const std::vector<float> nl = get_f32("v.image_newline");
    if ((int64_t) nl.size() != out_dim_) throw std::runtime_error("vision: image_newline size mismatch");
    img_break_ = nl;
    weight_bytes_ += (uint64_t) out_dim_ * 4;
}

// DeepSeek-V4.1-Flash (deepseek4v) ViT + 3x3 aligner from canonical native-vision tensors:
// 32 RMSNorm + NeoX 2D-RoPE + SwiGLU blocks, final RMSNorm, 3x3 zero-padded unfold + GELU(erf) 2-layer aligner,
// and learned reading-order sentinels (image_start, image_newline, image_end).
void Vision::build_ds41_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                            int64_t layers) {
    if (C_ <= 0 || heads_ <= 0 || patch_ <= 0 || merge_ <= 1) throw std::runtime_error("vision: bad shape in " + path);
    hd_ = C_ / heads_;
    if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
    ds41_ = true;
    pixtral_ = false;
    hy4_ = false;
    has_cls_ = false;
    neox_rope_ = true;
    gelu_erf_mlp_ = true;
    align_corners_ = false;

    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        if (!weight_type_ok(vt.type)) throw std::runtime_error("vision: bad dtype for " + name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto s_rms = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        if ((int64_t) w.size() != C_) throw std::runtime_error("vision: " + pfx + " RMSNorm size mismatch");
        return {upload_f32(w.data(), C_), nullptr};
    };
    auto s_lin = [&](const std::string& pfx, int64_t want_n, int64_t want_k, bool as_bf16 = true) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        if ((want_n > 0 && n != want_n) || (want_k > 0 && k != want_k))
            throw std::runtime_error("vision: " + pfx + " shape " + std::to_string(n) + "x" +
                                     std::to_string(k) + " does not match its metadata");
        const std::vector<float> w = get_f32(pfx + ".weight");
        const float* b = nullptr;
        std::vector<float> bv;
        if (tensors.find(pfx + ".bias") != tensors.end()) {
            bv = get_f32(pfx + ".bias");
            if ((int64_t) bv.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
            b = bv.data();
        }
        return linear_from_f32(n, k, w.data(), b, as_bf16);
    };

    const int64_t pk = 3 * patch_ * patch_;
    const std::vector<float> pw = get_f32("v.patch_embd.weight");
    const std::vector<float> pb = get_f32("v.patch_embd.bias");
    if ((int64_t) pw.size() != C_ * pk || (int64_t) pb.size() != C_)
        throw std::runtime_error("vision: ds41 patch_embed shape mismatch");
    if (pool_) {
        patch16_ = linear_from_f32(C_, pk, pw.data(), pb.data());
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::bf16_from_f32(pw[i]);
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
            patch_b_ = upload_f32(pb.data(), C_);
        } else {
            weight_bytes_ += (uint64_t) C_ * 4;
        }
    }
    pre_ln_ = {};
    layers_.clear();
    layers_.reserve((size_t) layers);
    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Layer l;
        l.ln1 = s_rms(p + "ln1");
        l.ln2 = s_rms(p + "ln2");
        l.qkv = s_lin(p + "attn_qkv", 3 * C_, C_, /*as_bf16=*/true);
        l.o = s_lin(p + "attn_out", C_, C_, /*as_bf16=*/false);
        if (tensors.find(p + "ffn_gate_up.weight") != tensors.end()) {
            const std::vector<float> w1 = get_f32(p + "ffn_gate_up.weight");
            if ((int64_t) w1.size() != 2 * ffn_ * C_)
                throw std::runtime_error("vision: " + p + "ffn_gate_up size mismatch");
            l.gate = linear_from_f32(ffn_, C_, w1.data(), nullptr, /*as_bf16=*/true);
            l.up = linear_from_f32(ffn_, C_, w1.data() + (size_t) (ffn_ * C_), nullptr, /*as_bf16=*/true);
        } else {
            l.gate = s_lin(p + "ffn_gate", ffn_, C_, /*as_bf16=*/true);
            l.up = s_lin(p + "ffn_up", ffn_, C_, /*as_bf16=*/true);
        }
        l.down = s_lin(p + "ffn_down", C_, ffn_, /*as_bf16=*/true);
        layers_.push_back(std::move(l));
    }
    const int64_t merged = C_ * merge_ * merge_;
    final_.norm = s_rms("v.post_ln");
    final_.fc1 = s_lin("mm.1", out_dim_, merged, /*as_bf16=*/true);
    final_.fc2 = s_lin("mm.2", out_dim_, out_dim_, /*as_bf16=*/true);
    if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the aligner's output size");
    img_start_ = get_f32("v.token_embd.img_start");
    img_end_ = get_f32("v.token_embd.img_end");
    img_break_ = get_f32("v.image_newline");
    if ((int64_t) img_start_.size() != out_dim_ || (int64_t) img_end_.size() != out_dim_ ||
        (int64_t) img_break_.size() != out_dim_)
        throw std::runtime_error("vision: ds41 sentinel embedding size mismatch");
    weight_bytes_ += (uint64_t) (3 * out_dim_) * 4;
}

// Muse Glimmer 1.5 (muse-glimmer-1.5) ViT + 3-layer projector from the native vision store's canonical v.*/mm.* tensors.
// Supports both CPU reference (pool_ -> glimmer_weights_) and GPU / staged-loan paths with exact parity to GGUF mmproj.
void Vision::build_glimmer_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                               int64_t layers, int64_t pos_grid, int64_t proj_hidden, int64_t video_pool,
                               int64_t video_max_tokens, uint64_t bin_size) {
    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: " + path + ": missing native tensor " + name);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        if (!weight_type_ok(vt.type)) throw std::runtime_error("vision: unsupported dtype for " + name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto f32_view = [&](const std::string& name, const std::vector<int64_t>& gguf_shape) -> glimmer::F32TensorView {
        const VitTensor& vt = find(name);
        if (vt.type != kTypeF32) throw std::runtime_error("vision: glimmer native " + name + " must be F32");
        uint64_t want = 1;
        for (int64_t d : gguf_shape) want *= (uint64_t) d;
        if (elements(vt.shape) != want)
            throw std::runtime_error("vision: glimmer native " + name + " element count mismatch");
        return {reinterpret_cast<const float*>(vt.data), gguf_shape};
    };
    auto bf16_lin = [&](const std::string& name, int64_t in_dim, int64_t out_dim) -> glimmer::Bf16Linear {
        const VitTensor& vt = find(name);
        if (vt.type != kTypeBF16 || vt.shape.size() != 2 || vt.shape[0] != out_dim || vt.shape[1] != in_dim)
            throw std::runtime_error("vision: glimmer native " + name + " must be BF16 [" + std::to_string(out_dim) +
                                     "," + std::to_string(in_dim) + "]");
        return {reinterpret_cast<const uint16_t*>(vt.data), in_dim, out_dim};
    };

    grid_ = pos_grid;
    glimmer_video_pool_ = video_pool;
    glimmer_video_max_tokens_ = video_max_tokens;
    glimmer_rope_theta_ = rope_theta_;
    has_cls_ = false;
    neox_rope_ = false;
    gelu_erf_mlp_ = true;
    align_corners_ = false;
    glimmer_ = true;
    i8_ = false;

    if (pool_) {
        glimmer::VisionSpec spec;
        spec.layers = layers;
        spec.width = C_;
        spec.ffn_width = ffn_;
        spec.heads = heads_;
        spec.patch = patch_;
        spec.merge = merge_;
        spec.pos_grid = pos_grid;
        spec.projector_hidden = proj_hidden;
        spec.text_width = out_dim_;
        spec.video_pool_factor = video_pool;
        spec.video_max_frame_tokens = video_max_tokens;
        spec.norm_eps = eps_;
        spec.rope_theta = rope_theta_;
        auto gw = std::make_unique<glimmer::VisionWeights>();
        gw->spec = spec;
        gw->patch.first = f32_view("v.patch_embd.weight", {patch_, patch_, 3, C_});
        gw->patch.second = f32_view("v.patch_embd.weight.1", {patch_, patch_, 3, C_});
        gw->patch.patch_w = patch_;
        gw->patch.patch_h = patch_;
        gw->patch.channels = 3;
        gw->patch.inner = 3 * patch_ * patch_;
        gw->patch.output = C_;
        gw->position = f32_view("v.position_embd.weight", {C_, pos_grid * pos_grid});
        gw->pre_ln = {f32_view("v.pre_ln.weight", {C_}), f32_view("v.pre_ln.bias", {C_})};
        gw->post_ln = {f32_view("v.post_ln.weight", {C_}), f32_view("v.post_ln.bias", {C_})};
        gw->layers.reserve((size_t) layers);
        auto layer_lin = [&](const std::string& pfx, int64_t in_d, int64_t out_d) -> glimmer::F32Linear {
            const auto b = f32_view(pfx + ".bias", {out_d});
            return {bf16_lin(pfx + ".weight", in_d, out_d), b.data, out_d};
        };
        for (int64_t i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i);
            glimmer::VisionLayerView lv;
            lv.ln1 = {f32_view(p + ".ln1.weight", {C_}), f32_view(p + ".ln1.bias", {C_})};
            lv.ln2 = {f32_view(p + ".ln2.weight", {C_}), f32_view(p + ".ln2.bias", {C_})};
            lv.q = layer_lin(p + ".attn_q", C_, C_);
            lv.k = layer_lin(p + ".attn_k", C_, C_);
            lv.v = layer_lin(p + ".attn_v", C_, C_);
            lv.out = layer_lin(p + ".attn_out", C_, C_);
            lv.ffn_up = layer_lin(p + ".ffn_up", C_, ffn_);
            lv.ffn_down = layer_lin(p + ".ffn_down", ffn_, C_);
            gw->layers.push_back(lv);
        }
        gw->projector = {bf16_lin("mm.0.weight", C_ * merge_ * merge_, proj_hidden),
                         bf16_lin("mm.1.weight", proj_hidden, proj_hidden),
                         bf16_lin("mm.2.weight", proj_hidden, out_dim_)};
        glimmer_weights_ = std::move(gw);
        weight_bytes_ = bin_size;
        return;
    }

    auto s_ln = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
            throw std::runtime_error("vision: glimmer native " + pfx + " norm size mismatch");
        return {upload_f32(w.data(), C_), upload_f32(b.data(), C_)};
    };
    auto s_lin = [&](const std::string& pfx, int64_t want_n, int64_t want_k) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2 || vt.shape[0] != want_n || vt.shape[1] != want_k)
            throw std::runtime_error("vision: glimmer native " + pfx + " shape mismatch");
        const std::vector<float> w = get_f32(pfx + ".weight");
        std::vector<float> bv;
        const float* bp = nullptr;
        if (tensors.find(pfx + ".bias") != tensors.end()) {
            bv = get_f32(pfx + ".bias");
            if ((int64_t) bv.size() != want_n)
                throw std::runtime_error("vision: glimmer native " + pfx + ".bias size mismatch");
            bp = bv.data();
        }
        return linear_from_f32(want_n, want_k, w.data(), bp);
    };
    auto s_lin_cat3 = [&](const std::string& a, const std::string& b, const std::string& c) -> W {
        const std::vector<float> wa = get_f32(a + ".weight"), wb = get_f32(b + ".weight"), wc = get_f32(c + ".weight");
        const std::vector<float> ba = get_f32(a + ".bias"), bb = get_f32(b + ".bias"), bc = get_f32(c + ".bias");
        if ((int64_t) wa.size() != C_ * C_ || (int64_t) wb.size() != C_ * C_ || (int64_t) wc.size() != C_ * C_ ||
            (int64_t) ba.size() != C_ || (int64_t) bb.size() != C_ || (int64_t) bc.size() != C_)
            throw std::runtime_error("vision: glimmer native qkv shape mismatch");
        std::vector<float> ww;
        ww.reserve((size_t) (3 * C_ * C_));
        ww.insert(ww.end(), wa.begin(), wa.end());
        ww.insert(ww.end(), wb.begin(), wb.end());
        ww.insert(ww.end(), wc.begin(), wc.end());
        std::vector<float> bb_all;
        bb_all.reserve((size_t) (3 * C_));
        bb_all.insert(bb_all.end(), ba.begin(), ba.end());
        bb_all.insert(bb_all.end(), bb.begin(), bb.end());
        bb_all.insert(bb_all.end(), bc.begin(), bc.end());
        return linear_from_f32(3 * C_, C_, ww.data(), bb_all.data());
    };

    const int64_t pk = 3 * patch_ * patch_;
    const std::vector<float> p0 = get_f32("v.patch_embd.weight");
    const std::vector<float> p1 = get_f32("v.patch_embd.weight.1");
    if ((int64_t) p0.size() != C_ * pk || (int64_t) p1.size() != C_ * pk)
        throw std::runtime_error("vision: glimmer native patch weight shape mismatch");
    glimmer_patch0_ = linear_from_f32(C_, pk, p0.data(), nullptr);
    glimmer_patch1_ = linear_from_f32(C_, pk, p1.data(), nullptr);
    pos_ = get_f32("v.position_embd.weight");
    if ((int64_t) pos_.size() != pos_grid * pos_grid * C_)
        throw std::runtime_error("vision: glimmer native position table shape mismatch");
    pre_ln_ = s_ln("v.pre_ln");
    layers_.clear();
    layers_.reserve((size_t) layers);
    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Layer l;
        l.ln1 = s_ln(p + "ln1");
        l.ln2 = s_ln(p + "ln2");
        l.qkv = s_lin_cat3(p + "attn_q", p + "attn_k", p + "attn_v");
        l.o = s_lin(p + "attn_out", C_, C_);
        l.up = s_lin(p + "ffn_up", ffn_, C_);
        l.down = s_lin(p + "ffn_down", C_, ffn_);
        layers_.push_back(std::move(l));
    }
    final_ = {s_ln("v.post_ln"), s_lin("mm.0", proj_hidden, C_ * merge_ * merge_),
              s_lin("mm.1", proj_hidden, proj_hidden)};
    glimmer_fc3_ = s_lin("mm.2", out_dim_, proj_hidden);
}

// Reads a native pack's `vision.bin` + `vision.txt` (source names mapped to the Pixtral graph's canonical names).
bool Vision::read_xeway_vision(const std::string& path, std::string& err) {
    try {
        std::string index_path, bin_path;
        if (!xeway_vision_paths(path, index_path, bin_path))
            throw std::runtime_error("vision: " + path + " is not a xeway native vision store");
        std::ifstream f(index_path, std::ios::binary);
        if (!f) throw std::runtime_error("vision: cannot read " + index_path);
        std::map<std::string, std::string> meta;
        struct Row {
            std::string name;
            std::string dtype;
            std::vector<int64_t> shape;
            uint64_t off = 0, bytes = 0;
        };
        std::vector<Row> rows;
        bool banner = false;
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '#') {
                if (line.find("xeway native vision source index v1") != std::string::npos) banner = true;
                std::istringstream cs(line.substr(1));
                std::string word;
                cs >> word;
                if (word == "meta") {
                    std::string key, value;
                    if (cs >> key >> value) meta[key] = value;
                }
                continue;
            }
            if (!banner) throw std::runtime_error("vision: " + index_path + " has no xeway vision index banner");
            std::istringstream is(line);
            Row r;
            std::string shape_s;
            if (!(is >> r.name >> r.dtype >> shape_s >> r.off >> r.bytes))
                throw std::runtime_error("vision: bad row in " + index_path + ": " + line);
            size_t start = 0;
            while (start <= shape_s.size()) {
                const size_t comma = shape_s.find(',', start);
                const std::string part = shape_s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (part.empty()) throw std::runtime_error("vision: bad shape in " + index_path + ": " + line);
                r.shape.push_back(std::stoll(part));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            rows.push_back(std::move(r));
        }
        if (!banner) throw std::runtime_error("vision: " + index_path + " has no xeway vision index banner");
        auto need_meta = [&](const char* key) -> const std::string& {
            const auto it = meta.find(key);
            if (it == meta.end()) throw std::runtime_error(std::string("vision: missing metadata ") + key);
            return it->second;
        };
        auto meta_i = [&](const char* key) -> int64_t {
            const std::string& s = need_meta(key);
            size_t pos = 0;
            long long v = 0;
            try { v = std::stoll(s, &pos); } catch (const std::exception&) { pos = 0; }
            if (pos != s.size()) throw std::runtime_error(std::string("vision: bad metadata ") + key + "=" + s);
            return (int64_t) v;
        };
        auto meta_f = [&](const char* key, float def) -> float {
            const auto it = meta.find(key);
            if (it == meta.end()) return def;
            char* end = nullptr;
            const float v = std::strtof(it->second.c_str(), &end);
            if (end == it->second.c_str() || *end != '\0')
                throw std::runtime_error(std::string("vision: bad metadata ") + key + "=" + it->second);
            return v;
        };
        auto meta_arr3 = [&](const char* key) -> std::array<float, 3> {
            const std::string& s = need_meta(key);
            std::array<float, 3> out{};
            size_t start = 0;
            for (int i = 0; i < 3; ++i) {
                const size_t comma = s.find(',', start);
                const std::string part = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                char* end = nullptr;
                out[(size_t) i] = std::strtof(part.c_str(), &end);
                if (part.empty() || end == part.c_str() || *end != '\0')
                    throw std::runtime_error(std::string("vision: bad metadata ") + key + "=" + s);
                if (i < 2 && comma == std::string::npos) throw std::runtime_error(std::string("vision: bad metadata ") + key);
                start = comma + 1;
            }
            return out;
        };
        const std::string projector = need_meta("projector_type");
        const bool is_pixtral = projector == "pixtral";
        const bool is_hy4 = projector == "hy_v4_flash";
        const bool is_ds41 = projector == "deepseek4v";
        const bool is_glimmer = projector == "muse-glimmer-1.5";
        if (!is_pixtral && !is_hy4 && !is_ds41 && !is_glimmer)
            throw std::runtime_error("vision: " + path + ": unsupported native vision projector '" +
                                     projector + "'");
        const int64_t layers = meta_i("block_count");
        C_ = meta_i("embedding_length");
        heads_ = meta_i("attention.head_count");
        ffn_ = meta_i("feed_forward_length");
        out_dim_ = meta_i("projection_dim");
        patch_ = meta_i("patch_size");
        merge_ = meta_i("spatial_merge_size");
        image_longest_edge_ = (is_ds41 || is_glimmer)
                                  ? (meta.count("image_longest_edge") ? meta_i("image_longest_edge") : 0)
                                  : meta_i("image_longest_edge");
        eps_ = meta_f("attention.layer_norm_epsilon", is_ds41 ? 1e-6f : 1e-5f);
        rope_theta_ = meta_f("rope.freq_base", 10000.f);
        min_pixels_ = meta.count("min_pixels") ? meta_i("min_pixels") : 295936;
        max_image_tokens_ = meta.count("max_image_tokens") ? meta_i("max_image_tokens") : 1024;
        if (is_pixtral) {
            image_mean_ = meta_arr3("image_mean");
            image_std_ = meta_arr3("image_std");
        } else if (is_ds41) {
            image_mean_ = {0.5f, 0.5f, 0.5f};
            image_std_ = {0.5f, 0.5f, 0.5f};
        }
        if (C_ <= 0 || heads_ <= 0 || ffn_ <= 0 || layers <= 0 || out_dim_ <= 0 || patch_ <= 0 || merge_ <= 1 ||
            (!is_ds41 && !is_glimmer && image_longest_edge_ <= 0) || C_ % heads_ != 0)
            throw std::runtime_error("vision: bad native vision metadata in " + index_path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
        native_vision_map_.reset();
        glimmer_weights_.reset();
        glimmer_ = false;
        glimmer_video_pool_ = 0;
        glimmer_video_max_tokens_ = 0;
        glimmer_rope_theta_ = 10000.f;
        glimmer_patch0_ = {};
        glimmer_patch1_ = {};
        glimmer_fc3_ = {};
        pixtral_ = is_pixtral;
        hy4_ = is_hy4;
        ds41_ = is_ds41;
        has_cls_ = false;
        neox_rope_ = is_hy4 || is_ds41;
        gelu_erf_mlp_ = is_ds41 || is_glimmer;
        align_corners_ = is_pixtral;
        patch_merger_ = {};
        img_break_.clear();
        img_start_.clear();
        img_end_.clear();
        layers_.clear();
        deepstack_.clear();
        owned_f32_.clear();
        auto map_ptr = std::make_unique<platform::MappedFile>(bin_path);
        const platform::MappedFile& map = *map_ptr;
        std::unordered_map<std::string, VitTensor> view;
        for (const Row& r : rows) {
            int type = -1;
            if (r.dtype == "BF16") type = kTypeBF16;
            else if (r.dtype == "F32") type = kTypeF32;
            else if (r.dtype == "F16") type = kTypeF16;
            else throw std::runtime_error("vision: " + index_path + ": unsupported dtype " + r.dtype + " for " + r.name);
            if (r.off > map.size() || r.bytes > map.size() - r.off)
                throw std::runtime_error("vision: " + r.name + " is outside " + bin_path);
            if (r.bytes < elements(r.shape) * type_bytes(type))
                throw std::runtime_error("vision: " + r.name + " is shorter than its shape");
            bool known = false;
            const std::string canonical = is_glimmer ? ((known = true), r.name)
                                        : is_hy4     ? hy4_vision_canonical_name(r.name, known)
                                        : is_ds41    ? ds41_vision_canonical_name(r.name, known)
                                                     : pixtral_vision_canonical_name(r.name, known);
            if (!known) continue;
            if (view.find(canonical) != view.end())
                throw std::runtime_error("vision: duplicate canonical tensor " + canonical);
            view[canonical] = {type, r.shape, map.data() + r.off};
        }
        if (is_glimmer) {
            const int64_t pos_grid = meta.count("pos_grid") ? meta_i("pos_grid") : glimmer::kPositionGridSide;
            const int64_t proj_hidden = meta.count("projector_hidden") ? meta_i("projector_hidden") : glimmer::kProjectorHidden;
            const int64_t video_pool = meta.count("video_pool_factor") ? meta_i("video_pool_factor") : glimmer::kVideoPoolFactor;
            const int64_t video_max = meta.count("video_max_frame_tokens") ? meta_i("video_max_frame_tokens") : glimmer::kVideoMaxFrameTokens;
            if (pool_) native_vision_map_ = std::move(map_ptr);
            build_glimmer_vit(view, path, layers, pos_grid, proj_hidden, video_pool, video_max, map.size());
        } else if (is_hy4) {
            build_hy4_vit(view, path, layers);
        } else if (is_ds41) {
            build_ds41_vit(view, path, layers);
        } else {
            build_pixtral_vit(view, path, layers);
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Reads YASAKANI's Inkling-2-Mini vision container (.yskn version 2 whose header says inkling2_vision): the published
// BF16 model.visual.* tensors as they are, the same names and layout as the .strata shard's (the patch embedding
// [C][patch * patch * 3] in (row, column, channel) order), read in place from the mapped file.
bool Vision::read_yskn(const std::string& path, std::string& err) {
    try {
        const yskn::Container c(path);
        if (!c.is_v2() || c.kind() != yskn::ModelKind::Inkling2Vision) {
            err = "vision: " + path + " is a .yskn container of kind " + yskn::model_kind_name(c.kind()) +
                  ", not an Inkling-2 vision tower";
            return false;
        }
        int64_t layers = inkling_defaults();
        const yskn::V2ModelDesc& m = c.v2_model();
        if (m.has_vision_config) {
            const yskn::V2VisionConfig& vc = m.vision_config;
            if (vc.hidden_size > 0) C_ = vc.hidden_size;
            if (vc.num_hidden_layers > 0) layers = vc.num_hidden_layers;
            if (vc.num_attention_heads > 0) heads_ = vc.num_attention_heads;
            if (vc.native_patch_size > 0) patch_ = vc.native_patch_size;
            if (vc.adapter_merge_size > 0) merge_ = vc.adapter_merge_size;
            if (vc.posemb_grid_size > 0) grid_ = vc.posemb_grid_size;
            if (vc.layer_norm_eps > 0.f) eps_ = vc.layer_norm_eps;
            if (vc.mlp_ratio > 0.f) ffn_ = (int64_t) std::llround((double) C_ * (double) vc.mlp_ratio);
            if (vc.text_hidden_size > 0) out_dim_ = vc.text_hidden_size;
        }
        if (m.header_text_hidden_size > 0) out_dim_ = m.header_text_hidden_size;
        std::unordered_map<std::string, VitTensor> view;
        for (const yskn::V2TensorDesc& t : c.v2_tensors()) {
            int type = -1;
            if (t.encoding == yskn::V2Encoding::Bf16) type = kTypeBF16;
            else if (t.encoding == yskn::V2Encoding::F32) type = kTypeF32;
            else
                throw std::runtime_error("vision: " + t.name + " is " + yskn::v2_encoding_name(t.encoding) +
                                         " (the vision tower takes bf16 or f32)");
            const yskn::V2PartDesc* p = t.find_part("data");
            if (p == nullptr || p->nbytes < elements(t.shape) * type_bytes(type))
                throw std::runtime_error("vision: " + t.name + " has no data part of its shape");
            view[t.name] = {type, t.shape, c.part_data(*p)};
        }
        build_inkling_vit(view, layers, path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// Inkling-2-Mini's ViT from its 422 model.visual.* tensors (a .strata shard's or a .yskn container's): class token,
// interleaved 2D RoPE, GELU (erf) MLP, LayerScale, position embeddings resized without aligned corners, and the 2 x 2
// merge's projector (proj_in, proj_out) without a norm.
void Vision::build_inkling_vit(const std::unordered_map<std::string, VitTensor>& tensors, int64_t layers,
                               const std::string& path) {
    if (C_ <= 0 || heads_ <= 0 || patch_ <= 0) throw std::runtime_error("vision: bad shape in " + path);
    hd_ = C_ / heads_;
    if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
    has_cls_ = true;
    neox_rope_ = false;
    gelu_erf_mlp_ = true;
    align_corners_ = false;

    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto s_norm = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
            throw std::runtime_error("vision: " + pfx + " norm size mismatch");
        return {upload_f32(w.data(), (int64_t) w.size()), upload_f32(b.data(), (int64_t) b.size())};
    };
    auto s_lin = [&](const std::string& pfx, bool has_b) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        const std::vector<float> w = get_f32(pfx + ".weight");
        std::vector<float> b;
        if (has_b) {
            b = get_f32(pfx + ".bias");
            if ((int64_t) b.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
        }
        return linear_from_f32(n, k, w.data(), has_b ? b.data() : nullptr);
    };

    // The patch embedding is HWC [C, patch, patch, 3]; transpose to CHW [C, 3, patch, patch] for layout()
    const int64_t pk = 3 * patch_ * patch_;
    const std::vector<float> pw_hwc = get_f32("model.visual.backbone.embeddings.patch_embedding.weight");
    if ((int64_t) pw_hwc.size() != C_ * pk) throw std::runtime_error("vision: patch_embedding size mismatch");
    std::vector<float> pw_chw((size_t) (C_ * pk));
    for (int64_t oc = 0; oc < C_; ++oc)
        for (int64_t ky = 0; ky < patch_; ++ky)
            for (int64_t kx = 0; kx < patch_; ++kx)
                for (int64_t c = 0; c < 3; ++c)
                    pw_chw[(size_t) (oc * pk + (c * patch_ + ky) * patch_ + kx)] =
                        pw_hwc[(size_t) (oc * pk + (ky * patch_ + kx) * 3 + c)];
    if (pool_) {
        patch16_ = linear_from_f32(C_, pk, pw_chw.data(), nullptr);
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(pw_chw[i]);
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
        }
    }
    const std::vector<float> ce = get_f32("model.visual.backbone.embeddings.class_embedding");
    const std::vector<float> cp = get_f32("model.visual.backbone.embeddings.cls_position_embedding");
    if ((int64_t) ce.size() != C_ || (int64_t) cp.size() != C_)
        throw std::runtime_error("vision: class_embedding / cls_position_embedding size mismatch");
    cls_emb_.resize((size_t) C_);
    for (int64_t i = 0; i < C_; ++i) cls_emb_[(size_t) i] = ce[(size_t) i] + cp[(size_t) i];
    pos_ = get_f32("model.visual.backbone.embeddings.position_embedding");
    if ((int64_t) pos_.size() < grid_ * grid_ * C_) throw std::runtime_error("vision: position_embedding short");
    pre_ln_ = s_norm("model.visual.backbone.ln_pre");

    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "model.visual.backbone.layers." + std::to_string(i);
        Layer l;
        l.ln1 = s_norm(p + ".ln_1");
        l.ln2 = s_norm(p + ".ln_2");
        std::vector<float> qkvw((size_t) (3 * C_ * C_));
        std::vector<float> qkvb((size_t) (3 * C_));
        int64_t part = 0;
        for (const char* proj : {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"}) {
            const std::vector<float> w = get_f32(p + proj + ".weight");
            const std::vector<float> b = get_f32(p + proj + ".bias");
            if ((int64_t) w.size() != C_ * C_ || (int64_t) b.size() != C_)
                throw std::runtime_error("vision: " + p + proj + " size mismatch");
            std::memcpy(qkvw.data() + part * C_ * C_, w.data(), w.size() * 4);
            std::memcpy(qkvb.data() + part * C_, b.data(), b.size() * 4);
            ++part;
        }
        l.qkv = linear_from_f32(3 * C_, C_, qkvw.data(), qkvb.data());
        l.o = s_lin(p + ".self_attn.out_proj", true);
        l.up = s_lin(p + ".mlp.c_fc", true);
        l.down = s_lin(p + ".mlp.c_proj", true);
        const std::vector<float> g1 = get_f32(p + ".ls_1.gamma");
        const std::vector<float> g2 = get_f32(p + ".ls_2.gamma");
        if ((int64_t) g1.size() != C_ || (int64_t) g2.size() != C_)
            throw std::runtime_error("vision: " + p + " LayerScale size mismatch");
        l.ls1 = upload_f32(g1.data(), C_);
        l.ls2 = upload_f32(g2.data(), C_);
        layers_.push_back(l);
    }
    final_ = {Norm{}, s_lin("model.visual.proj_in", false), s_lin("model.visual.proj_out", false)};
    if (final_.fc1.k != C_ * merge_ * merge_) throw std::runtime_error("vision: the merger's input size");
    if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");
}

// Qwen3-VL's ViT from the native vision safetensors' `v.*`/`mm.*` tensors (same names and shapes as the GGUF clip
// mmproj's, in standard [out][in] safetensors order).
void Vision::build_qwen3vl_vit(const std::unordered_map<std::string, VitTensor>& tensors, int64_t layers, const std::string& path) {
    auto find = [&](const std::string& name) -> const VitTensor& {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("vision: missing tensor " + name + " in " + path);
        return it->second;
    };
    auto get_f32 = [&](const std::string& name) -> std::vector<float> {
        const VitTensor& vt = find(name);
        if (!weight_type_ok(vt.type)) throw std::runtime_error("vision: bad dtype for " + name);
        std::vector<float> out((size_t) elements(vt.shape));
        for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(vt.data, vt.type, i);
        return out;
    };
    auto s_norm = [&](const std::string& pfx) -> Norm {
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
            throw std::runtime_error("vision: " + pfx + " norm size mismatch");
        return {upload_f32(w.data(), C_), upload_f32(b.data(), C_)};
    };
    auto s_lin = [&](const std::string& pfx, int64_t want_n, int64_t want_k) -> W {
        const VitTensor& vt = find(pfx + ".weight");
        if (vt.shape.size() != 2) throw std::runtime_error("vision: bad linear " + pfx);
        const int64_t n = vt.shape[0], k = vt.shape[1];
        if ((want_n > 0 && n != want_n) || (want_k > 0 && k != want_k))
            throw std::runtime_error("vision: " + pfx + " shape " + std::to_string(n) + "x" +
                                     std::to_string(k) + " does not match the vision config");
        const std::vector<float> w = get_f32(pfx + ".weight");
        const std::vector<float> b = get_f32(pfx + ".bias");
        if ((int64_t) b.size() != n) throw std::runtime_error("vision: " + pfx + ".bias size mismatch");
        return linear_from_f32(n, k, w.data(), b.data());
    };

    const int64_t pk = 3 * patch_ * patch_;
    const VitTensor& p0 = find("v.patch_embd.weight");
    const VitTensor& p1 = find("v.patch_embd.weight.1");
    if ((int64_t) elements(p0.shape) != C_ * pk || (int64_t) elements(p1.shape) != C_ * pk)
        throw std::runtime_error("vision: the patch embedding does not match the header");
    if (!weight_type_ok(p0.type) || !weight_type_ok(p1.type))
        throw std::runtime_error("vision: bad patch embedding dtype");
    auto patch_sum = [&](size_t i) -> float {
        return weight_at(p0.data, p0.type, i) + weight_at(p1.data, p1.type, i);
    };
    if (pool_) {
        std::vector<float> pw((size_t) (C_ * pk));
        for (size_t i = 0; i < pw.size(); ++i) pw[i] = patch_sum(i);
        const std::vector<float> pb = get_f32("v.patch_embd.bias");
        if ((int64_t) pb.size() != C_) throw std::runtime_error("vision: patch bias size mismatch");
        patch16_ = linear_from_f32(C_, pk, pw.data(), pb.data());
    } else {
        weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (uint64_t) C_ * 4;
        if (!dry_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(patch_sum(i));
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
            const std::vector<float> pb = get_f32("v.patch_embd.bias");
            if ((int64_t) pb.size() != C_) throw std::runtime_error("vision: patch bias size mismatch");
            patch_b_ = upload_f32_dev(pb.data(), C_);
        }
    }
    const VitTensor& pe = find("v.position_embd.weight");
    if ((int64_t) elements(pe.shape) < grid_ * grid_ * C_)
        throw std::runtime_error("vision: the position embeddings are shorter than the header says");
    pos_.resize((size_t) (grid_ * grid_ * C_));
    for (size_t i = 0; i < pos_.size(); ++i) pos_[i] = weight_at(pe.data, pe.type, i);

    for (int64_t i = 0; i < layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Layer l;
        l.ln1 = s_norm(p + "ln1");
        l.ln2 = s_norm(p + "ln2");
        l.qkv = s_lin(p + "attn_qkv", 3 * C_, C_);
        l.o = s_lin(p + "attn_out", C_, C_);
        l.up = s_lin(p + "ffn_up", ffn_, C_);
        l.down = s_lin(p + "ffn_down", C_, ffn_);
        const std::string ds = "v.deepstack." + std::to_string(i) + ".";
        if (tensors.find(ds + "fc1.weight") != tensors.end()) {
            l.deepstack = (int) deepstack_.size();
            deepstack_.push_back({s_norm(ds + "norm"), s_lin(ds + "fc1", -1, -1), s_lin(ds + "fc2", -1, -1)});
        }
        layers_.push_back(l);
    }
    const int64_t hidden_out = C_ * merge_ * merge_;
    final_ = {s_norm("v.post_ln"), s_lin("mm.0", hidden_out, hidden_out), s_lin("mm.2", out_dim_, hidden_out)};
}

// Reads the embedded ViT weights (`v.*`) and `vision_config.*` metadata from a .rad v2 container.
bool Vision::read_rad(const std::string& path, std::string& err) {
    try {
        rad::RadReader r;
        if (!r.open(path, err)) return false;
        if (r.find("v.patch.weight") == nullptr) {
            err = "vision: " + path + " has no embedded vision tower (v.patch.weight)";
            return false;
        }
        // Inkling-2-Mini's CLIP-style tower (class token, LayerScale, fused qkv, proj_in/proj_out): place its v.*
        // tensors under the model.visual.* names build_inkling_vit reads, splitting the fused qkv into q/k/v.
        if (r.find("v.cls.weight") != nullptr) {
            int64_t layers = inkling_defaults();
            auto gi = [&](const char* k, int64_t def) -> int64_t {
                int64_t v = 0;
                return (r.get_i(k, v) && v > 0) ? v : def;
            };
            C_ = gi("vision_config.hidden_size", C_);
            heads_ = gi("vision_config.num_attention_heads", heads_);
            patch_ = gi("vision_config.native_patch_size", patch_);
            merge_ = gi("vision_config.adapter_merge_size", merge_);
            grid_ = gi("vision_config.posemb_grid_size", grid_);
            out_dim_ = gi("vision_config.text_hidden_size", out_dim_);
            layers = gi("vision_config.num_hidden_layers", layers);
            ffn_ = C_ * gi("vision_config.mlp_ratio", 4);
            double eps_d = eps_;
            if (r.get_f("vision_config.layer_norm_eps", eps_d) && eps_d > 0.0) eps_ = (float) eps_d;
            if (C_ % heads_ != 0 || C_ / heads_ % 4 != 0 || C_ / heads_ > 128)
                throw std::runtime_error("vision: unsupported .rad attention shape");
            const int64_t hd = C_ / heads_;
            std::unordered_map<std::string, VitTensor> view;
            std::vector<std::vector<uint8_t>> keep;   // Q/K rows reordered for the shared encoder
            auto codes = [&](const std::string& name, int& type, std::vector<int64_t>& shape) -> const void* {
                const auto* e = r.find(name);
                if (e == nullptr) throw std::runtime_error("vision: missing .rad tensor " + name);
                const rad::RadEncPlane* ep = nullptr;
                const rad::RadFilePlane* plane = nullptr;
                const uint8_t* p = r.find_plane(*e, "codes", &plane, &ep);
                if (p == nullptr || ep == nullptr) throw std::runtime_error("vision: no codes for " + name);
                if (ep->dtype == rad::kRadBf16) type = kTypeBF16;
                else if (ep->dtype == rad::kRadF32) type = kTypeF32;
                else throw std::runtime_error("vision: unsupported .rad vision dtype for " + name);
                shape.assign(e->shape, e->shape + e->rank);
                if (elements(shape) > plane->bytes / type_bytes(type))
                    throw std::runtime_error("vision: truncated .rad tensor " + name);
                return p;
            };
            auto add = [&](const std::string& vis, const std::string& rad_name) {
                VitTensor vt;
                vt.data = codes(rad_name, vt.type, vt.shape);
                view[vis] = std::move(vt);
            };
            auto split_qkv = [&](const std::string& name, const std::string& pfx, bool weight) {
                int type = 0;
                std::vector<int64_t> shape;
                const uint8_t* data = static_cast<const uint8_t*>(codes(name, type, shape));
                const std::vector<int64_t> expected = weight ? std::vector<int64_t>{3 * C_, C_}
                                                               : std::vector<int64_t>{3 * C_};
                if (shape != expected) throw std::runtime_error("vision: bad fused QKV shape for " + name);
                const size_t row_bytes = (size_t) (weight ? C_ : 1) * type_bytes(type);
                const size_t part_bytes = (size_t) C_ * row_bytes;
                const char* pn[3] = {"q_proj", "k_proj", "v_proj"};
                for (int j = 0; j < 3; ++j) {
                    const uint8_t* part = data + (size_t) j * part_bytes;
                    if (j < 2) {
                        // .rad folds split-half RoPE into Q/K. Restore adjacent pairs for build_inkling_vit.
                        auto& buf = keep.emplace_back(part_bytes);
                        for (int64_t row = 0; row < C_; ++row) {
                            const int64_t lane = row % hd;
                            const int64_t src = row - lane + lane / 2 + (lane % 2) * (hd / 2);
                            std::memcpy(buf.data() + (size_t) row * row_bytes, part + (size_t) src * row_bytes,
                                        row_bytes);
                        }
                        part = buf.data();
                    }
                    view[pfx + pn[j] + (weight ? ".weight" : ".bias")] =
                        {type, weight ? std::vector<int64_t>{C_, C_} : std::vector<int64_t>{C_}, part};
                }
            };
            const std::string eb = "model.visual.backbone.embeddings.";
            add(eb + "patch_embedding.weight", "v.patch.weight");
            add(eb + "class_embedding", "v.cls.weight");
            add(eb + "cls_position_embedding", "v.cls_pos.weight");
            add(eb + "position_embedding", "v.pos.weight");
            add("model.visual.backbone.ln_pre.weight", "v.ln_pre.weight");
            add("model.visual.backbone.ln_pre.bias", "v.ln_pre.bias");
            for (int64_t i = 0; i < layers; ++i) {
                const std::string vp = "v.blk." + std::to_string(i) + ".";
                const std::string lp = "model.visual.backbone.layers." + std::to_string(i);
                add(lp + ".ln_1.weight", vp + "ln_1.weight");
                add(lp + ".ln_1.bias", vp + "ln_1.bias");
                add(lp + ".ln_2.weight", vp + "ln_2.weight");
                add(lp + ".ln_2.bias", vp + "ln_2.bias");
                split_qkv(vp + "qkv.weight", lp + ".self_attn.", true);
                split_qkv(vp + "qkv.bias", lp + ".self_attn.", false);
                add(lp + ".self_attn.out_proj.weight", vp + "out_proj.weight");
                add(lp + ".self_attn.out_proj.bias", vp + "out_proj.bias");
                add(lp + ".mlp.c_fc.weight", vp + "c_fc.weight");
                add(lp + ".mlp.c_fc.bias", vp + "c_fc.bias");
                add(lp + ".mlp.c_proj.weight", vp + "c_proj.weight");
                add(lp + ".mlp.c_proj.bias", vp + "c_proj.bias");
                add(lp + ".ls_1.gamma", vp + "ls_1.gamma");
                add(lp + ".ls_2.gamma", vp + "ls_2.gamma");
            }
            add("model.visual.proj_in.weight", "v.proj_in.weight");
            add("model.visual.proj_out.weight", "v.proj_out.weight");
            build_inkling_vit(view, layers, path);
            return true;
        }
        has_cls_ = false;
        neox_rope_ = true;
        align_corners_ = true;
        gelu_erf_mlp_ = false;
        if (const char* act = r.get_s("vision_config.hidden_act");
            act != nullptr && std::strcmp(act, "gelu") == 0) {
            gelu_erf_mlp_ = true;
        }
        auto get_i = [&](const char* k, int64_t def) -> int64_t {
            int64_t v = 0;
            return (r.get_i(k, v) && v > 0) ? v : def;
        };
        C_ = get_i("vision_config.hidden_size", 1152);
        heads_ = get_i("vision_config.num_heads", 16);
        ffn_ = get_i("vision_config.intermediate_size", 4304);
        patch_ = get_i("vision_config.patch_size", 16);
        merge_ = get_i("vision_config.spatial_merge_size", 2);
        out_dim_ = get_i("vision_config.out_hidden_size", 4096);
        const int64_t layers = get_i("vision_config.depth", 27);
        const int64_t temporal = get_i("vision_config.temporal_patch_size", 2);
        double eps_d = 1e-6;
        if (r.get_f("vision_config.layer_norm_eps", eps_d) && eps_d > 0.0) eps_ = (float) eps_d;
        else eps_ = 1e-6f;
        if (C_ <= 0 || heads_ <= 0 || patch_ <= 0 || merge_ <= 0 || layers <= 0)
            throw std::runtime_error("vision: bad vision_config in " + path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));

        auto read_f32 = [&](const std::string& name, std::vector<int64_t>* shape_out = nullptr) -> std::vector<float> {
            const auto* e = r.find(name);
            if (e == nullptr) throw std::runtime_error("vision: missing .rad tensor " + name);
            uint64_t total = 1;
            if (shape_out) shape_out->clear();
            for (uint32_t d = 0; d < e->rank; ++d) {
                total *= (uint64_t) e->shape[d];
                if (shape_out) shape_out->push_back(e->shape[d]);
            }
            const rad::RadFilePlane* pc = nullptr;
            const rad::RadEncPlane* ec = nullptr;
            const uint8_t* ptr = r.find_plane(*e, "codes", &pc, &ec);
            if (!ptr) throw std::runtime_error("vision: missing codes plane for " + name);
            int gtype = -1;
            if (ec->dtype == rad::kRadF32) gtype = kTypeF32;
            else if (ec->dtype == rad::kRadBf16) gtype = kTypeBF16;
            else if (ec->dtype == rad::kRadF16) gtype = kTypeF16;
            else throw std::runtime_error("vision: unsupported .rad dtype for " + name);
            std::vector<float> out((size_t) total);
            for (size_t i = 0; i < out.size(); ++i) out[i] = weight_at(ptr, gtype, i);
            return out;
        };

        auto rad_norm = [&](const std::string& name) -> Norm {
            const std::vector<float> w = read_f32(name + ".weight");
            const std::vector<float> b = read_f32(name + ".bias");
            if ((int64_t) w.size() != C_ || (int64_t) b.size() != C_)
                throw std::runtime_error("vision: bad norm size for " + name);
            return {upload_f32(w.data(), C_), upload_f32(b.data(), C_)};
        };

        auto rad_lin = [&](const std::string& name) -> W {
            std::vector<int64_t> sh;
            const std::vector<float> w = read_f32(name + ".weight", &sh);
            if (sh.size() != 2) throw std::runtime_error("vision: expected 2D weight " + name);
            const int64_t n = sh[0], k = sh[1];
            std::vector<float> b;
            const float* bp = nullptr;
            if (r.find(name + ".bias") != nullptr) {
                b = read_f32(name + ".bias");
                if ((int64_t) b.size() != n) throw std::runtime_error("vision: bad bias size for " + name);
                bp = b.data();
            }
            return linear_from_f32(n, k, w.data(), bp);
        };

        // Patch embedding: v.patch.weight [C, 3, temporal, patch, patch] (sum temporal frames) + v.patch.bias [C].
        std::vector<int64_t> psh;
        const std::vector<float> pw_raw = read_f32("v.patch.weight", &psh);
        const std::vector<float> pb = read_f32("v.patch.bias");
        const int64_t pk = 3 * patch_ * patch_;
        if ((int64_t) pb.size() != C_) throw std::runtime_error("vision: v.patch.bias size mismatch");
        std::vector<float> pw((size_t) (C_ * pk), 0.0f);
        if (psh.size() == 5 && psh[0] == C_ && psh[1] == 3 && psh[2] == temporal && psh[3] == patch_ && psh[4] == patch_) {
            const int64_t pp = patch_ * patch_;
            for (int64_t o = 0; o < C_; ++o)
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t t = 0; t < temporal; ++t) {
                        const float* src = pw_raw.data() + ((o * 3 + c) * temporal + t) * pp;
                        float* dst = pw.data() + (o * 3 + c) * pp;
                        for (int64_t i = 0; i < pp; ++i) dst[i] += src[i];
                    }
        } else if ((int64_t) pw_raw.size() == C_ * pk) {
            pw = pw_raw;
        } else {
            throw std::runtime_error("vision: unexpected v.patch.weight shape in " + path);
        }
        if (pool_) {
            patch16_ = linear_from_f32(C_, pk, pw.data(), pb.data());
        } else {
            weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (uint64_t) C_ * 4;
            if (!dry_) {
                std::vector<uint16_t> h((size_t) (C_ * pk));
                for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(pw[i]);
                patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
                patch_b_ = upload_f32(pb.data(), C_);
                weight_bytes_ -= (uint64_t) C_ * 4;   // upload_f32 already accounted for bias
            }
        }

        // Learned position embeddings: v.pos.weight [grid*grid, C].
        std::vector<int64_t> pos_sh;
        pos_ = read_f32("v.pos.weight", &pos_sh);
        if (pos_sh.size() != 2 || pos_sh[1] != C_)
            throw std::runtime_error("vision: unexpected v.pos.weight shape in " + path);
        grid_ = (int64_t) std::lround(std::sqrt((double) pos_sh[0]));
        if (grid_ * grid_ != pos_sh[0]) throw std::runtime_error("vision: non-square v.pos.weight in " + path);

        layers_.clear();
        layers_.reserve((size_t) layers);
        for (int64_t i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer l;
            l.ln1 = rad_norm(p + "norm1");
            l.ln2 = rad_norm(p + "norm2");
            l.qkv = rad_lin(p + "qkv");
            l.o = rad_lin(p + "proj");
            l.up = rad_lin(p + "fc1");
            l.down = rad_lin(p + "fc2");
            layers_.push_back(std::move(l));
        }
        final_ = {rad_norm("v.merger.norm"), rad_lin("v.merger.fc1"), rad_lin("v.merger.fc2")};
        if (final_.fc1.k != C_ * merge_ * merge_) throw std::runtime_error("vision: merger fc1 input mismatch");
        if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: merger fc2 output mismatch");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The file's shape and weights, each placed where the encoder runs (open: the GPU, open_cpu: the host, int8)
bool Vision::read(const std::string& path, std::string& err) {
    if (is_strata_file(path)) return read_strata(path, err);
    if (is_yskn_file(path)) return read_yskn(path, err);
    if (rad::RadReader::probe(path)) return read_rad(path, err);
    if (is_safetensors_file(path)) return read_safetensors(path, err);
    {
        std::string xv_index, xv_bin;
        if (xeway_vision_paths(path, xv_index, xv_bin)) return read_xeway_vision(path, err);
    }
    try {
        glimmer_weights_.reset();
        glimmer_ = false;
        glimmer_video_pool_ = 0;
        glimmer_video_max_tokens_ = 0;
        glimmer_rope_theta_ = 10000.f;
        glimmer_patch0_ = {};
        glimmer_patch1_ = {};
        glimmer_fc3_ = {};
        pixtral_ = false;
        hy4_ = false;
        ds41_ = false;
        img_break_.clear();
        img_start_.clear();
        img_end_.clear();
        patch_merger_ = {};
        g_ = std::make_unique<GgufFile>(path);
        const MetaValue* pt = g_->get("clip.vision.projector_type");
        if (pt != nullptr && pt->type == MetaType::STRING && pt->s == "muse-glimmer-1.5") {
            const glimmer::VisionSpec spec = glimmer::read_vision_spec(*g_);
            if (spec.head_dim() > 128 || spec.head_dim() % 4 != 0)
                throw std::runtime_error("vision: Glimmer head size " + std::to_string(spec.head_dim()));
            C_ = spec.width;
            heads_ = spec.heads;
            hd_ = spec.head_dim();
            ffn_ = spec.ffn_width;
            patch_ = spec.patch;
            merge_ = spec.merge;
            out_dim_ = spec.text_width;
            grid_ = spec.pos_grid;
            eps_ = spec.norm_eps;
            glimmer_video_pool_ = spec.video_pool_factor;
            glimmer_video_max_tokens_ = spec.video_max_frame_tokens;
            glimmer_rope_theta_ = spec.rope_theta;
            has_cls_ = false;
            neox_rope_ = false;
            gelu_erf_mlp_ = true;
            align_corners_ = false;
            glimmer_ = true;
            i8_ = false;
            if (pool_) {
                glimmer_weights_ = std::make_unique<glimmer::VisionWeights>(glimmer::read_vision_weights(*g_, spec));
                weight_bytes_ = g_->file_size() - g_->data_start();
                return true;
            }
            const glimmer::TemporalPatchWeights tpatch = glimmer::read_temporal_patch_weights(*g_);
            if (tpatch.output != C_ || tpatch.inner != 3 * patch_ * patch_)
                throw std::runtime_error("vision: Glimmer patch weight shape mismatch");
            glimmer_patch0_ = linear_from_f32(C_, tpatch.inner, tpatch.first.data, nullptr);
            glimmer_patch1_ = linear_from_f32(C_, tpatch.inner, tpatch.second.data, nullptr);
            const glimmer::F32TensorView pos_view = glimmer::read_f32_tensor(*g_, "v.position_embd.weight");
            if (pos_view.shape != std::vector<int64_t>{C_, grid_ * grid_})
                throw std::runtime_error("vision: Glimmer position table shape mismatch");
            pos_.assign(pos_view.data, pos_view.data + (size_t) (grid_ * grid_ * C_));
            pre_ln_ = norm("v.pre_ln");
            layers_.clear();
            layers_.reserve((size_t) spec.layers);
            for (int64_t i = 0; i < spec.layers; ++i) {
                const std::string p = "v.blk." + std::to_string(i) + ".";
                Layer l;
                l.ln1 = norm(p + "ln1");
                l.ln2 = norm(p + "ln2");
                l.qkv = linear_concat3(p + "attn_q", p + "attn_k", p + "attn_v");
                l.o = linear(p + "attn_out");
                l.up = linear(p + "ffn_up");
                l.down = linear(p + "ffn_down");
                layers_.push_back(std::move(l));
            }
            final_ = {norm("v.post_ln"), linear("mm.0"), linear("mm.1")};
            glimmer_fc3_ = linear("mm.2");
            if (final_.fc1.k != C_ * merge_ * merge_ || final_.fc1.n != final_.fc2.k ||
                final_.fc2.n != glimmer_fc3_.k || glimmer_fc3_.n != out_dim_)
                throw std::runtime_error("vision: Glimmer projector tensor shapes do not chain");
            return true;
        }
        const MetaValue* pt_root = g_->get("clip.projector_type");
        pixtral_ = (pt_root != nullptr && pt_root->type == MetaType::STRING && pt_root->s == "pixtral") ||
                   (pt != nullptr && pt->type == MetaType::STRING && pt->s == "pixtral");
        hy4_ = (pt_root != nullptr && pt_root->type == MetaType::STRING && pt_root->s == "hy_v4_flash") ||
               (pt != nullptr && pt->type == MetaType::STRING && pt->s == "hy_v4_flash");
        const bool inkling2 = pt != nullptr && pt->type == MetaType::STRING && pt->s == "inkling2v";
        has_cls_ = inkling2;
        neox_rope_ = !inkling2 && !pixtral_;
        gelu_erf_mlp_ = inkling2;
        align_corners_ = !inkling2 && !hy4_;
        auto num = [&](const std::string& key, double def) {
            const MetaValue* v = g_->get(key);
            return v ? v->num() : def;
        };
        if (pixtral_) {
            rope_theta_ = (float) num("clip.rope.freq_base", 10000.0);
            image_longest_edge_ = (int64_t) num("clip.vision.preproc_image_size",
                                                num("clip.vision.image_size", 0.0));
            auto read_arr3 = [&](const char* key, std::array<float, 3>& dst) {
                const MetaValue* v = g_->get(key);
                if (v == nullptr) return;
                if (v->type != MetaType::ARRAY || v->items.size() < 3)
                    throw std::runtime_error(std::string("vision: bad ") + key);
                for (size_t i = 0; i < 3; ++i) dst[i] = (float) v->items[i].num();
            };
            read_arr3("clip.vision.image_mean", image_mean_);
            read_arr3("clip.vision.image_std", image_std_);
            if (image_longest_edge_ <= 0) throw std::runtime_error("vision: Pixtral has no preprocessing image size");
        }
        C_ = (int64_t) num("clip.vision.embedding_length", 1152);
        heads_ = (int64_t) num("clip.vision.attention.head_count", 16);
        ffn_ = (int64_t) num("clip.vision.feed_forward_length", 4304);
        patch_ = (int64_t) num("clip.vision.patch_size", 16);
        merge_ = (int64_t) num("clip.vision.spatial_merge_size", 2);
        out_dim_ = (int64_t) num("clip.vision.projection_dim", 4096);
        eps_ = (float) num("clip.vision.attention.layer_norm_epsilon", 1e-6);
        if (C_ <= 0 || heads_ <= 0 || patch_ <= 0) throw std::runtime_error("vision: bad shape in " + path);
        hd_ = C_ / heads_;
        if (hd_ > 128 || hd_ % 4 != 0) throw std::runtime_error("vision: head size " + std::to_string(hd_));
        const auto layers = (int64_t) num("clip.vision.block_count", 27);
        // the patch embedding: the two temporal kernels summed (the image is its own second frame)
        const TensorInfo* p0 = image::find_checked(*g_, "v.patch_embd.weight");
        const TensorInfo* p1 = image::find_checked(*g_, "v.patch_embd.weight.1");
        const TensorInfo* pb = image::find_checked(*g_, "v.patch_embd.bias");
        const int ptype = p0 != nullptr ? (int) p0->type : -1;
        if (p0 == nullptr || (!inkling2 && !pixtral_ && pb == nullptr) ||
            (ptype != kTypeF16 && ptype != kTypeF32 && ptype != kTypeBF16))
            throw std::runtime_error("vision: no patch embedding (F16, F32 or BF16)");
        const int64_t pk = 3 * patch_ * patch_;
        // #29: the reads below take their lengths from the header, so the tensors must be that long
        if ((int64_t) p0->elements() != C_ * pk || (p1 != nullptr && (p1->type != p0->type || p1->elements() != p0->elements()))
            || (pb != nullptr && ((int) pb->type != kTypeF32 || (int64_t) pb->elements() != C_)))
            throw std::runtime_error("vision: the patch embedding does not match the header");
        auto patch_at = [&, ptype, a = g_->tensor_data(*p0), b = p1 != nullptr ? g_->tensor_data(*p1) : nullptr](size_t i) {
            return weight_at(a, ptype, i) + (b != nullptr ? weight_at(b, ptype, i) : 0.f);
        };
        if (pool_) {
            auto row = [&](int o, float* dst) {
                for (int64_t i = 0; i < pk; ++i) dst[i] = patch_at((size_t) (o * pk + i));
                return true;
            };
            if (!(i8_ ? kernels::cpu::i8_pack_rows(*pool_, (int) pk, (int) C_, kCpuI8Block,
                                                   kernels::cpu::i8_gemm_weight_levels(isa_), row, patch16_.q8)
                      : kernels::cpu::bf16_pack_rows(*pool_, (int) pk, (int) C_, row, patch16_.b16)))
                throw std::runtime_error("vision: cannot pack the patch embedding");
            patch16_.n = C_;
            patch16_.k = pk;
            patch16_.b = pb != nullptr ? reinterpret_cast<const float*>(g_->tensor_data(*pb)) : nullptr;
            weight_bytes_ += patch16_.b16.bytes() + patch16_.q8.bytes() + (pb != nullptr ? (uint64_t) C_ * 4 : 0);
        } else {
            weight_bytes_ += (uint64_t) (C_ * pk) * 2 + (pb != nullptr ? (uint64_t) C_ * 4 : 0);
        }
        if (!dry_ && !pool_) {
            std::vector<uint16_t> h((size_t) (C_ * pk));
            if (pixtral_) {
                for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::bf16_from_f32(patch_at(i));
            } else {
                for (size_t i = 0; i < h.size(); ++i) h[i] = kernels::f16_from_f32(patch_at(i));
            }
            patch_w_ = upload_f16_dev(h.data(), (int64_t) h.size());
            if (pb != nullptr) {
                patch_b_ = upload_f32_dev(reinterpret_cast<const float*>(g_->tensor_data(*pb)), C_);
            }
        }
        if (has_cls_) {
            const TensorInfo* ce = image::find_checked(*g_, "v.class_embd");
            const TensorInfo* cp = image::find_checked(*g_, "v.class_position_embd.weight");
            if (ce == nullptr || cp == nullptr || (int) ce->type != kTypeF32 || (int) cp->type != kTypeF32 ||
                (int64_t) ce->elements() != C_ || (int64_t) cp->elements() != C_)
                throw std::runtime_error("vision: missing or invalid class_embd / class_position_embd");
            const auto* a = reinterpret_cast<const float*>(g_->tensor_data(*ce));
            const auto* b = reinterpret_cast<const float*>(g_->tensor_data(*cp));
            cls_emb_.resize((size_t) C_);
            for (int64_t i = 0; i < C_; ++i) cls_emb_[(size_t) i] = a[i] + b[i];
            pre_ln_ = norm("v.pre_ln");
        }
        if (pixtral_) pre_ln_ = rms_norm("v.pre_ln", C_);
        if (!pixtral_) {
            const TensorInfo* pe = image::find_checked(*g_, "v.position_embd.weight");
            if (pe == nullptr || (int) pe->type != kTypeF32 || pe->shape.size() < 2)
                throw std::runtime_error("vision: no position embeddings");
            grid_ = (int64_t) std::lround(std::sqrt((double) pe->shape[1]));
            if (grid_ * grid_ * C_ > (int64_t) pe->elements())
                throw std::runtime_error("vision: the position embeddings are shorter than the header says");
            pos_.resize((size_t) (grid_ * grid_ * C_));
            std::memcpy(pos_.data(), g_->tensor_data(*pe), pos_.size() * 4);
        }
        for (int64_t i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer l;
            l.ln1 = pixtral_ ? rms_norm(p + "ln1", C_) : norm(p + "ln1");
            l.ln2 = pixtral_ ? rms_norm(p + "ln2", C_) : norm(p + "ln2");
            if (image::find_checked(*g_, p + "attn_qkv.weight") != nullptr)
                l.qkv = linear(p + "attn_qkv", pixtral_);
            else
                l.qkv = linear_concat3(p + "attn_q", p + "attn_k", p + "attn_v", pixtral_);
            l.o = linear(p + "attn_out");
            l.up = linear(p + "ffn_up", pixtral_);
            l.down = linear(p + "ffn_down", pixtral_);
            if (pixtral_) {
                l.gate = linear(p + "ffn_gate", true);
                if (l.qkv.k != C_ || l.qkv.n != 3 * C_ || l.o.k != C_ || l.o.n != C_ || l.gate.k != C_ ||
                    l.gate.n != ffn_ || l.up.k != C_ || l.up.n != ffn_ || l.down.k != ffn_ || l.down.n != C_)
                    throw std::runtime_error("vision: a Pixtral block's shapes do not match its metadata");
            }
            if (const TensorInfo* g1 = image::find_checked(*g_, p + "ls1.weight"); g1 != nullptr) {
                if ((int) g1->type != kTypeF32 || (int64_t) g1->elements() != C_)
                    throw std::runtime_error("vision: bad " + p + "ls1.weight");
                l.ls1 = upload_f32(reinterpret_cast<const float*>(g_->tensor_data(*g1)), C_);
            }
            if (const TensorInfo* g2 = image::find_checked(*g_, p + "ls2.weight"); g2 != nullptr) {
                if ((int) g2->type != kTypeF32 || (int64_t) g2->elements() != C_)
                    throw std::runtime_error("vision: bad " + p + "ls2.weight");
                l.ls2 = upload_f32(reinterpret_cast<const float*>(g_->tensor_data(*g2)), C_);
            }
            const std::string ds = "v.deepstack." + std::to_string(i) + ".";
            if (image::find_checked(*g_, ds + "fc1.weight") != nullptr) {
                l.deepstack = (int) deepstack_.size();
                deepstack_.push_back({norm(ds + "norm"), linear(ds + "fc1"), linear(ds + "fc2")});
            }
            layers_.push_back(l);
        }
        if (pixtral_) {
            final_ = {rms_norm("mm.input_norm", C_), linear("mm.1", true), linear("mm.2", true)};
            patch_merger_ = linear("mm.patch_merger", true);
            if (patch_merger_.k != C_ * merge_ * merge_ || patch_merger_.n != C_ || final_.fc1.k != C_ ||
                final_.fc1.n != out_dim_ || final_.fc2.k != out_dim_)
                throw std::runtime_error("vision: the Pixtral projector's shapes do not match its metadata");
            const TensorInfo* ib = image::find_checked(*g_, "v.token_embd.img_break");
            if (ib == nullptr || !weight_type_ok((int) ib->type) || (int64_t) ib->elements() != out_dim_)
                throw std::runtime_error("vision: no valid v.token_embd.img_break");
            img_break_.resize((size_t) out_dim_);
            const void* data = g_->tensor_data(*ib);
            for (int64_t i = 0; i < out_dim_; ++i)
                img_break_[(size_t) i] = weight_at(data, (int) ib->type, (size_t) i);
            weight_bytes_ += (uint64_t) out_dim_ * 4;
        } else if (hy4_) {
            // Hy4.1-Flash projector (mtmd_graph_hy_v4): RMSNorm mm.pre_norm -> 2x2 stride-2 conv mm.0 (permuted from
            // ggml [kw, kh, ic, oc] into 2x2 merge-order [oc, kh, kw, ic]) -> GELU(erf) -> 1x1 conv mm.2 -> append
            // v.image_newline at the end of every merged row.
            const TensorInfo* w0 = image::find_checked(*g_, "mm.0.weight");
            const TensorInfo* b0 = image::find_checked(*g_, "mm.0.bias");
            const TensorInfo* w2 = image::find_checked(*g_, "mm.2.weight");
            const TensorInfo* b2 = image::find_checked(*g_, "mm.2.bias");
            const TensorInfo* nl = image::find_checked(*g_, "v.image_newline");
            if (w0 == nullptr || b0 == nullptr || w2 == nullptr || b2 == nullptr || nl == nullptr ||
                !weight_type_ok((int) w0->type) || !weight_type_ok((int) w2->type) || !weight_type_ok((int) nl->type) ||
                (int) b0->type != kTypeF32 || (int) b2->type != kTypeF32 ||
                w0->shape.size() != 4 || (int64_t) w0->shape[0] != merge_ || (int64_t) w0->shape[1] != merge_ ||
                (int64_t) w0->shape[2] != C_ || w2->shape.size() != 4 ||
                w2->shape[0] != 1 || w2->shape[1] != 1 || (int64_t) w2->shape[2] != (int64_t) w0->shape[3] ||
                (int64_t) w2->shape[3] != out_dim_ || (int64_t) nl->elements() != out_dim_)
                throw std::runtime_error("vision: hy_v4_flash projector tensors do not match metadata");
            const int64_t mid = (int64_t) w0->shape[3];
            const int64_t in0 = C_ * merge_ * merge_;
            std::vector<float> w0_perm((size_t) (mid * in0));
            const void* w0_raw = g_->tensor_data(*w0);
            for (int64_t oc = 0; oc < mid; ++oc)
                for (int64_t ic = 0; ic < C_; ++ic)
                    for (int64_t ky = 0; ky < merge_; ++ky)
                        for (int64_t kx = 0; kx < merge_; ++kx) {
                            const size_t src_i = (size_t) (((oc * C_ + ic) * merge_ + ky) * merge_ + kx);
                            const size_t dst_i = (size_t) (oc * in0 + (ky * merge_ + kx) * C_ + ic);
                            w0_perm[dst_i] = weight_at(w0_raw, (int) w0->type, src_i);
                        }
            std::vector<float> w2_flat((size_t) (out_dim_ * mid));
            const void* w2_raw = g_->tensor_data(*w2);
            for (size_t i = 0; i < w2_flat.size(); ++i) w2_flat[i] = weight_at(w2_raw, (int) w2->type, i);
            final_ = {rms_norm("mm.pre_norm", C_),
                      linear_from_f32(mid, in0, w0_perm.data(), reinterpret_cast<const float*>(g_->tensor_data(*b0))),
                      linear_from_f32(out_dim_, mid, w2_flat.data(), reinterpret_cast<const float*>(g_->tensor_data(*b2)))};
            img_break_.resize((size_t) out_dim_);
            const void* nl_raw = g_->tensor_data(*nl);
            for (int64_t i = 0; i < out_dim_; ++i) img_break_[(size_t) i] = weight_at(nl_raw, (int) nl->type, (size_t) i);
            weight_bytes_ += (uint64_t) out_dim_ * 4;
        } else if (inkling2) {
            final_ = {Norm{}, linear("mm.1"), linear("mm.2")};
        } else {
            final_ = {norm("v.post_ln"), linear("mm.0"), linear("mm.2")};
        }
        if (final_.fc2.n != out_dim_) throw std::runtime_error("vision: the merger's output size");
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint64_t Vision::scratch_bytes(int64_t patches) const {
    const int64_t T = has_cls_ ? patches + 1 : patches, TP = image::qi_attn_rows(T), wide = std::max(3 * C_, ffn_);
    const int64_t rows = ds41_
        ? std::max<int64_t>(1, (T + merge_ - 1) / std::max<int64_t>(1, merge_))
        : std::max<int64_t>(1, T / std::max<int64_t>(1, merge_ * merge_));
    const int64_t y_elems = std::max(T * wide, rows * std::max({out_dim_, glimmer_fc3_.n, patch_merger_.n}));
    const int64_t big_elems = std::max({T * heads_ * 128, (pixtral_ || ds41_) ? T * ffn_ : 0,
                                        rows * std::max(final_.fc1.n, final_.fc2.n)});
    const int64_t h16_elems = std::max(T * std::max({C_, ffn_, 3 * patch_ * patch_}),
                                       rows * std::max({final_.fc1.k, final_.fc1.n, final_.fc2.n, patch_merger_.k}));
    return (uint64_t) T * ((uint64_t) C_ * 4 + (uint64_t) heads_ * 128 * 2 + (uint64_t) C_ * 2 + 8) +
           (uint64_t) h16_elems * 2 + (uint64_t) y_elems * 4 + (uint64_t) big_elems * 4 +
           (uint64_t) TP * (uint64_t) heads_ * 128 * 2 * 3;
}

std::vector<uint64_t> Vision::staged_block_sizes(int64_t patches) const {
    std::vector<uint64_t> out;
    out.reserve(staged_chunks_.size() + 10);
    for (const auto& c : staged_chunks_) out.push_back((uint64_t) c.size());
    const int64_t S = has_cls_ ? patches + 1 : patches;
    const int64_t TP = image::qi_attn_rows(S);
    const int64_t rows = ds41_
        ? std::max<int64_t>(1, (S + merge_ - 1) / std::max<int64_t>(1, merge_))
        : std::max<int64_t>(1, S / std::max<int64_t>(1, merge_ * merge_));
    const int64_t y_elems = std::max(S * std::max(3 * C_, ffn_),
                                     rows * std::max({out_dim_, glimmer_fc3_.n, patch_merger_.n}));
    const int64_t big_elems = std::max({S * heads_ * 128, (pixtral_ || ds41_) ? S * ffn_ : 0,
                                        rows * std::max(final_.fc1.n, final_.fc2.n)});
    const int64_t h16_elems = std::max(S * std::max({C_, ffn_, 3 * patch_ * patch_}),
                                       rows * std::max({final_.fc1.k, final_.fc1.n, final_.fc2.n, patch_merger_.k}));
    out.push_back((uint64_t) (S * C_) * sizeof(float));                                        // x_
    out.push_back((uint64_t) y_elems * sizeof(float));                                         // y_
    out.push_back((uint64_t) big_elems * sizeof(float));                                       // big_
    out.push_back((uint64_t) h16_elems * sizeof(uint16_t));                                    // h16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // q16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // k16_
    out.push_back((uint64_t) (TP * heads_ * 128) * sizeof(uint16_t));                          // v16_
    out.push_back((uint64_t) (S * heads_ * 128) * sizeof(uint16_t));                           // a16_
    out.push_back((uint64_t) (S * C_) * sizeof(uint16_t));                                     // o16_
    out.push_back((uint64_t) (2 * S) * sizeof(int32_t));                                       // yx_
    return out;
}

uint64_t Vision::arena_bytes(int64_t patches) const {
    uint64_t total = 0;
    for (const uint64_t b : staged_block_sizes(patches)) total += (b + 255u) & ~uint64_t(255u);
    return total;
}

bool Vision::attach(void* stream, const std::vector<std::pair<uint8_t*, uint64_t>>& spans, int64_t patches,
                    std::string& err) {
    if (!staged_) {
        err = "vision: encoder was not opened with open_staged";
        return false;
    }
    if (patches <= 0) {
        err = "vision: invalid patch count";
        return false;
    }
    if (attached_) detach();
    const std::vector<uint64_t> sizes = staged_block_sizes(patches);
    std::vector<ArenaBlockPlacement> placed;
    if (!pack_arena_blocks(spans, sizes, placed, 256)) {
        err = "vision: borrowed GPU spans cannot fit weights and scratch";
        return false;
    }
    const size_t n_chunks = staged_chunks_.size();
    std::vector<uint8_t*> chunk_dev(n_chunks, nullptr);
    for (size_t i = 0; i < n_chunks; ++i) {
        chunk_dev[i] = spans[placed[i].span_index].first + placed[i].offset;
        if (!staged_chunks_[i].empty() &&
            !gpu::copy_async(chunk_dev[i], staged_chunks_[i].data(), staged_chunks_[i].size(), stream)) {
            (void) gpu::stream_sync(stream);
            err = std::string("vision: weight upload failed: ") + gpu::last_error();
            return false;
        }
    }
    auto ptr_at = [&](size_t idx) -> uint8_t* {
        return spans[placed[idx].span_index].first + placed[idx].offset;
    };
    const int64_t S = has_cls_ ? patches + 1 : patches;
    const int64_t TP = image::qi_attn_rows(S);
    const size_t qkv_bytes = (size_t) (TP * heads_ * 128) * sizeof(uint16_t);
    x_ = reinterpret_cast<float*>(ptr_at(n_chunks + 0));
    y_ = reinterpret_cast<float*>(ptr_at(n_chunks + 1));
    big_ = reinterpret_cast<float*>(ptr_at(n_chunks + 2));
    h16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 3));
    q16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 4));
    k16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 5));
    v16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 6));
    a16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 7));
    o16_ = reinterpret_cast<uint16_t*>(ptr_at(n_chunks + 8));
    yx_ = reinterpret_cast<int32_t*>(ptr_at(n_chunks + 9));
    if (!gpu::memset_async(q16_, 0, qkv_bytes, stream) ||
        !gpu::memset_async(k16_, 0, qkv_bytes, stream) ||
        !gpu::memset_async(v16_, 0, qkv_bytes, stream) ||
        !gpu::stream_sync(stream)) {
        err = std::string("vision: scratch init failed: ") + gpu::last_error();
        x_ = y_ = big_ = nullptr;
        h16_ = q16_ = k16_ = v16_ = a16_ = o16_ = nullptr;
        yx_ = nullptr;
        return false;
    }
    for (const StagedBinding& b : staged_bindings_) {
        uint8_t* addr = chunk_dev[b.chunk] + b.off;
        if (b.p16 != nullptr) *b.p16 = reinterpret_cast<const uint16_t*>(addr);
        else if (b.pf32 != nullptr) *b.pf32 = reinterpret_cast<const float*>(addr);
    }
    s_ = stream;
    gemm_.init_external(s_, nullptr, 0);
    cap_ = S;
    attached_ = true;
    return true;
}

void Vision::detach() {
    if (!attached_) return;
    if (s_ != nullptr) (void) gpu::stream_sync(s_);
    for (const StagedBinding& b : staged_bindings_) {
        if (b.p16 != nullptr) *b.p16 = nullptr;
        else if (b.pf32 != nullptr) *b.pf32 = nullptr;
    }
    x_ = y_ = big_ = nullptr;
    h16_ = q16_ = k16_ = v16_ = a16_ = o16_ = nullptr;
    yx_ = nullptr;
    cap_ = 0;
    s_ = nullptr;
    attached_ = false;
    gemm_.rebind(nullptr, 0);
}

void Vision::drop_scratch() {
    for (void* p : work_) gpu::free(p);
    work_.clear();
    cap_ = 0;
}

void Vision::grow(int64_t patches) {
    if (patches <= cap_) return;
    drop_scratch();
    const int64_t T = patches, TP = image::qi_attn_rows(T);
    const int64_t rows = ds41_
        ? std::max<int64_t>(1, (T + merge_ - 1) / std::max<int64_t>(1, merge_))
        : std::max<int64_t>(1, T / std::max<int64_t>(1, merge_ * merge_));
    const int64_t y_elems = std::max(T * std::max(3 * C_, ffn_),
                                     rows * std::max({out_dim_, glimmer_fc3_.n, patch_merger_.n}));
    const int64_t big_elems = std::max({T * heads_ * 128, (pixtral_ || ds41_) ? T * ffn_ : 0,
                                        rows * std::max(final_.fc1.n, final_.fc2.n)});
    const int64_t h16_elems = std::max(T * std::max({C_, ffn_, 3 * patch_ * patch_}),
                                       rows * std::max({final_.fc1.k, final_.fc1.n, final_.fc2.n, patch_merger_.k}));
    x_ = image::alloc<float>(work_, T * C_, "vision");
    y_ = image::alloc<float>(work_, y_elems, "vision");
    big_ = image::alloc<float>(work_, big_elems, "vision");
    h16_ = image::alloc<uint16_t>(work_, h16_elems, "vision");
    q16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);   // the rows past T stay zero
    k16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);
    v16_ = image::alloc<uint16_t>(work_, TP * heads_ * 128, "vision", true);
    a16_ = image::alloc<uint16_t>(work_, T * heads_ * 128, "vision");
    o16_ = image::alloc<uint16_t>(work_, T * C_, "vision");
    yx_ = image::alloc<int32_t>(work_, 2 * T, "vision");
    cap_ = patches;
}

void Vision::product(const uint16_t* x16, const W& w, float* y, int64_t T) {
    if (w.bf16) gemm_.bf16(x16, w.w, y, T, w.n, w.k);
    else gemm_.f16(x16, w.w, y, T, w.n, w.k);
    if (w.b != nullptr) image::qi_bias_add(y, w.b, T, w.n, s_);
}

// rows tokens of in_dim (x, FP32, the merged tokens' patches side by side) -> out [rows][out_dim] (host); norm_merged:
// the LayerNorm over the merged token (DeepStack), else over each patch (the final merger)
void Vision::merger(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged,
                      std::vector<float>& out) {
    const int64_t mm = merge_ * merge_;
    if (m.norm.w == nullptr) image::qi_f32_to_f16(x, rows * in_dim * mm, h16_, s_);
    else if (hy4_ && m.norm.b == nullptr) image::qi_rms_norm16(x, m.norm.w, rows * mm, in_dim, eps_, h16_, s_);
    else if (norm_merged) image::qi_layer_norm16(x, m.norm.w, m.norm.b, rows, in_dim * mm, eps_, h16_, s_);
    else image::qi_layer_norm16(x, m.norm.w, m.norm.b, rows * mm, in_dim, eps_, h16_, s_);
    product(h16_, m.fc1, big_, rows);
    image::qi_gelu_erf16(big_, rows * m.fc1.n, h16_, s_);
    product(h16_, m.fc2, y_, rows);
    out.resize((size_t) (rows * m.fc2.n));
    gpu::stream_sync(s_);
    if (!gpu::copy(out.data(), y_, out.size() * 4))
        throw std::runtime_error(std::string("vision: copy: ") + gpu::last_error());
}

// The patches [T][3 * patch * patch], their rows and columns [S][2] and their position embeddings [T][C], in the
// merge's order: what the GPU and the CPU start from
void Vision::layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                    std::vector<int32_t>& yx, std::vector<float>& pos) const {
    const int64_t unit = patch_ * merge_;
    if (width % unit != 0 || height % unit != 0 || width <= 0 || height <= 0)
        throw std::invalid_argument("vision: the sides must be multiples of " + std::to_string(unit));
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    const int64_t S = has_cls_ ? T + 1 : T;
    patches.resize((size_t) (T * pk));
    yx.resize((size_t) (2 * S));
    pos.resize((size_t) (T * C_));
    if (has_cls_) {
        yx[0] = 0;
        yx[1] = 0;
    }
    auto coord = [&](int64_t i, int64_t n, int64_t& lo, int64_t& hi, float& f) {
        if (hy4_) {
            // llama.cpp mtmd-subcontext.cpp hunyuanvl_pos_embd: sf = (target + 0.1) / n_grid, align_corners=False
            const float sf = ((float) n + 0.1f) / (float) grid_;
            const float g = ((float) i + 0.5f) / sf - 0.5f;
            const int64_t y0 = (int64_t) std::floor(g);
            lo = std::clamp<int64_t>(y0, 0, grid_ - 1);
            hi = std::clamp<int64_t>(y0 + 1, 0, grid_ - 1);
            f = std::clamp(g - (float) lo, 0.f, 1.f);
            return;
        }
        double g = 0.0;
        if (align_corners_) {
            g = n > 1 ? (double) i * (double) (grid_ - 1) / (double) (n - 1) : 0.0;
        } else {
            g = std::clamp(((double) i + 0.5) * (double) grid_ / (double) n - 0.5, 0.0, (double) (grid_ - 1));
        }
        lo = (int64_t) std::floor(g);
        hi = std::min(lo + 1, grid_ - 1);
        f = (float) (g - (double) lo);
    };
    int64_t t = 0;
    for (int64_t y2 = 0; y2 < ph / merge_; ++y2)
        for (int64_t x2 = 0; x2 < pw / merge_; ++x2)
            for (int64_t dy = 0; dy < merge_; ++dy)
                for (int64_t dx = 0; dx < merge_; ++dx, ++t) {
                    const int64_t py = y2 * merge_ + dy, px = x2 * merge_ + dx;
                    float* row = patches.data() + t * pk;
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t ky = 0; ky < patch_; ++ky)
                            for (int64_t kx = 0; kx < patch_; ++kx)
                                row[(c * patch_ + ky) * patch_ + kx] =
                                    rgb[(c * height + py * patch_ + ky) * width + px * patch_ + kx];
                    if (hy4_) {
                        // Hy4.1-Flash ViT uses learned 2D position embeddings only (no 2D RoPE -> yx = 0 -> cos=1, sin=0)
                        yx[(size_t) (2 * t)] = 0;
                        yx[(size_t) (2 * t + 1)] = 0;
                    } else if (has_cls_) {
                        // Axial 2D RoPE with CLS at 0: 1-indexed (w, h)
                        yx[(size_t) (2 * (t + 1))] = (int32_t) (px + 1);
                        yx[(size_t) (2 * (t + 1) + 1)] = (int32_t) (py + 1);
                    } else {
                        yx[(size_t) (2 * t)] = (int32_t) py;
                        yx[(size_t) (2 * t + 1)] = (int32_t) px;
                    }
                    int64_t y0, y1, x0, x1;
                    float fy, fx;
                    coord(py, ph, y0, y1, fy);
                    coord(px, pw, x0, x1, fx);
                    const float* a = pos_.data() + (y0 * grid_ + x0) * C_;
                    const float* b = pos_.data() + (y0 * grid_ + x1) * C_;
                    const float* c0 = pos_.data() + (y1 * grid_ + x0) * C_;
                    const float* d = pos_.data() + (y1 * grid_ + x1) * C_;
                    float* o = pos.data() + t * C_;
                    for (int64_t k = 0; k < C_; ++k)
                        o[k] = (1 - fy) * ((1 - fx) * a[k] + fx * b[k]) + fy * ((1 - fx) * c0[k] + fx * d[k]);
                }
}

int64_t Vision::video_pool_factor() const {
    return glimmer_ ? glimmer_video_pool_ : 0;
}

int64_t Vision::video_max_frame_tokens() const {
    return glimmer_ ? glimmer_video_max_tokens_ : 0;
}

VisionOut Vision::encode_pair(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height,
                              bool video) {
    if (!glimmer_) throw std::runtime_error("vision: temporal-pair encoding requires muse-glimmer-1.5");
    if (pool_) return encode_glimmer_pair(first_rgb, second_rgb, width, height, video);
    return encode_glimmer_gpu(first_rgb, second_rgb, width, height, video);
}

VisionOut Vision::encode_glimmer_gpu(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height,
                                     bool video) {
    if (first_rgb == nullptr || second_rgb == nullptr) throw std::runtime_error("vision: null Glimmer RGB input");
    const int64_t pool_factor = video ? glimmer_video_pool_ : 1;
    const int64_t divisor = patch_ * merge_ * pool_factor;
    if (width <= 0 || height <= 0 || width % divisor != 0 || height % divisor != 0)
        throw std::runtime_error("vision: Glimmer input sides must be divisible by patch * merge * pool");
    const int64_t grid_w = width / patch_, grid_h = height / patch_, T = grid_w * grid_h, pk = 3 * patch_ * patch_;
    if (staged_) {
        if (!attached_ || T > cap_)
            throw std::runtime_error("vision: dynamic encoder is not attached for " + std::to_string(T) + " patches");
    } else {
        grow(T);
    }
    const int64_t TP = image::qi_attn_rows(T);
    if (TP > T) {
        const size_t pad_off = (size_t) (T * heads_ * 128);
        const size_t pad_bytes = (size_t) ((TP - T) * heads_ * 128) * sizeof(uint16_t);
        if (!gpu::memset_async(q16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(k16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(v16_ + pad_off, 0, pad_bytes, s_))
            throw std::runtime_error(std::string("vision: qkv tail zero: ") + gpu::last_error());
    }

    auto make_image = [&](const float* rgb) {
        glimmer::PreprocessedImage out;
        out.grid.pixel_w = width;
        out.grid.pixel_h = height;
        out.grid.patch_w = grid_w;
        out.grid.patch_h = grid_h;
        out.grid.output_w = width / divisor;
        out.grid.output_h = height / divisor;
        out.grid.max_output_tokens = out.grid.output_w * out.grid.output_h;
        out.rgb.assign(rgb, rgb + (size_t) (3 * width * height));
        return out;
    };
    const glimmer::HostInputs inputs = glimmer::make_host_inputs(grid_w, grid_h, glimmer::kWindowPatches, merge_, false);
    const std::vector<float> x0_raster = glimmer::patchify_rgb(make_image(first_rgb), patch_);
    const std::vector<float> x0_perm = glimmer::gather_rows(x0_raster.data(), T, pk, inputs.sp_perm);
    std::vector<uint16_t> h0(x0_perm.size());
    for (size_t i = 0; i < x0_perm.size(); ++i) h0[i] = kernels::f16_from_f32(x0_perm[i]);

    const glimmer::F32TensorView pos_view{pos_.data(), {C_, grid_ * grid_}};
    const std::vector<float> pos_raster = glimmer::resample_position_embeddings(pos_view, grid_, grid_w, grid_h);
    const std::vector<float> pos_perm = glimmer::gather_rows(pos_raster.data(), T, C_, inputs.sp_perm);

    put(yx_, inputs.rope_yx.data(), inputs.rope_yx.size() * sizeof(int32_t));
    put(h16_, h0.data(), h0.size() * sizeof(uint16_t));
    gemm_.f16(h16_, glimmer_patch0_.w, x_, T, C_, pk);
    if (first_rgb == second_rgb) {
        gemm_.f16(h16_, glimmer_patch1_.w, y_, T, C_, pk);
    } else {
        const std::vector<float> x1_raster = glimmer::patchify_rgb(make_image(second_rgb), patch_);
        const std::vector<float> x1_perm = glimmer::gather_rows(x1_raster.data(), T, pk, inputs.sp_perm);
        std::vector<uint16_t> h1(x1_perm.size());
        for (size_t i = 0; i < x1_perm.size(); ++i) h1[i] = kernels::f16_from_f32(x1_perm[i]);
        gpu::stream_sync(s_);
        put(h16_, h1.data(), h1.size() * sizeof(uint16_t));
        gemm_.f16(h16_, glimmer_patch1_.w, y_, T, C_, pk);
    }
    image::qi_axpy(x_, y_, 1.f, T * C_, s_);
    gpu::stream_sync(s_);
    put(y_, pos_perm.data(), pos_perm.size() * sizeof(float));
    image::qi_axpy(x_, y_, 1.f, T * C_, s_);
    image::qi_layer_norm_f32(x_, pre_ln_.w, pre_ln_.b, T, C_, eps_, x_, s_);

    const float q_scale = std::sqrt(128.f / (float) hd_);
    const char* i8_env = strata::env_get("IMAGE_ATTN_I8");
    const bool allow_i8 = i8_env != nullptr && std::strcmp(i8_env, "1") == 0;
    const glimmer::Dispatch wdispatch = glimmer::window_dispatch(inputs, false);
    const int64_t row_stride = heads_ * 128;

    auto run_window_fallback = [&](int64_t off_rows, int64_t len) {
        const size_t off = (size_t) (off_rows * row_stride);
        if (len % 128 == 0) {
            image::qi_attention(q16_ + off, k16_ + off, v16_ + off, len, heads_, 128, 0, a16_ + off, s_, nullptr, 0,
                                allow_i8);
            return;
        }
        const int64_t wp = image::qi_attn_rows(len);
        std::vector<void*> tmp;
        struct FreeTmp {
            std::vector<void*>& ptrs;
            ~FreeTmp() { for (void* p : ptrs) gpu::free(p); }
        } cleanup{tmp};
        uint16_t* wq = image::alloc<uint16_t>(tmp, wp * row_stride, "vision-win", true);
        uint16_t* wk = image::alloc<uint16_t>(tmp, wp * row_stride, "vision-win", true);
        uint16_t* wv = image::alloc<uint16_t>(tmp, wp * row_stride, "vision-win", true);
        uint16_t* wa = image::alloc<uint16_t>(tmp, len * row_stride, "vision-win");
        const size_t copy_bytes = (size_t) (len * row_stride) * sizeof(uint16_t);
        if (!gpu::copy_async(wq, q16_ + off, copy_bytes, s_) || !gpu::copy_async(wk, k16_ + off, copy_bytes, s_) ||
            !gpu::copy_async(wv, v16_ + off, copy_bytes, s_))
            throw std::runtime_error(std::string("vision: window copy in: ") + gpu::last_error());
        image::qi_attention(wq, wk, wv, len, heads_, 128, 0, wa, s_, nullptr, 0, allow_i8);
        if (!gpu::copy_async(a16_ + off, wa, copy_bytes, s_) || !gpu::stream_sync(s_))
            throw std::runtime_error(std::string("vision: window copy out: ") + gpu::last_error());
    };

    const int64_t n_layers = (int64_t) layers_.size();
    for (int64_t layer_index = 0; layer_index < n_layers; ++layer_index) {
        const Layer& l = layers_[(size_t) layer_index];
        image::qi_layer_norm16(x_, l.ln1.w, l.ln1.b, T, C_, eps_, h16_, s_);
        product(h16_, l.qkv, y_, T);
        image::qi_vit_qkv_rope16(y_, yx_, T, heads_, hd_, glimmer_rope_theta_, q_scale, q16_, k16_, v16_, s_, false);
        if (glimmer::is_global_layer(layer_index, n_layers) || wdispatch == glimmer::Dispatch::global) {
            image::qi_attention(q16_, k16_, v16_, T, heads_, 128, 0, a16_, s_, nullptr, 0, allow_i8);
        } else {
            bool done = false;
            if (wdispatch == glimmer::Dispatch::batched) {
                const int64_t wlen = inputs.windows.front().length;
                const int64_t nwin = (int64_t) inputs.windows.size();
                done = image::qi_sdpa(q16_, k16_, v16_, 0, wlen, wlen, heads_, 128, a16_, s_, false, nwin);
            }
            if (!done) {
                for (const glimmer::Window& win : inputs.windows) {
                    const size_t off = (size_t) (win.offset * row_stride);
                    if (!image::qi_sdpa(q16_ + off, k16_ + off, v16_ + off, 0, win.length, win.length, heads_, 128,
                                        a16_ + off, s_, false, 1))
                        run_window_fallback(win.offset, win.length);
                }
            }
        }
        image::qi_unpad_heads16(a16_, T, heads_, hd_, o16_, s_);
        product(o16_, l.o, y_, T);
        image::qi_axpy(x_, y_, 1.f, T * C_, s_);
        image::qi_layer_norm16(x_, l.ln2.w, l.ln2.b, T, C_, eps_, h16_, s_);
        product(h16_, l.up, y_, T);
        image::qi_gelu_erf16(y_, T * ffn_, h16_, s_);
        product(h16_, l.down, y_, T);
        image::qi_axpy(x_, y_, 1.f, T * C_, s_);
    }

    image::qi_layer_norm_f32(x_, final_.norm.w, final_.norm.b, T, C_, eps_, x_, s_);
    std::vector<float> host_x((size_t) (T * C_));
    gpu::stream_sync(s_);
    if (!gpu::copy(host_x.data(), x_, host_x.size() * sizeof(float)))
        throw std::runtime_error(std::string("vision: copy post_ln: ") + gpu::last_error());
    std::vector<float> raster = glimmer::gather_rows(host_x.data(), T, C_, inputs.inv_perm);
    int64_t pooled_w = grid_w, pooled_h = grid_h;
    if (pool_factor > 1) {
        raster = glimmer::average_pool_rows(raster.data(), grid_w, grid_h, C_, pool_factor);
        pooled_w /= pool_factor;
        pooled_h /= pool_factor;
    }
    const glimmer::HostInputs shuffle = glimmer::make_host_inputs(pooled_w, pooled_h, glimmer::kWindowPatches, merge_, false);
    const std::vector<float> shuffled = glimmer::pixel_shuffle(raster.data(), C_, shuffle);
    const int64_t out_w = pooled_w / merge_, out_h = pooled_h / merge_, rows = out_w * out_h;
    std::vector<uint16_t> proj_in(shuffled.size());
    for (size_t i = 0; i < shuffled.size(); ++i) proj_in[i] = kernels::f16_from_f32(shuffled[i]);
    put(h16_, proj_in.data(), proj_in.size() * sizeof(uint16_t));
    product(h16_, final_.fc1, big_, rows);
    image::qi_gelu_erf16(big_, rows * final_.fc1.n, h16_, s_);
    product(h16_, final_.fc2, big_, rows);
    image::qi_gelu_erf16(big_, rows * final_.fc2.n, h16_, s_);
    product(h16_, glimmer_fc3_, y_, rows);

    VisionOut out;
    out.rows = rows;
    out.dim = out_dim_;
    out.grid_w = out_w;
    out.grid_h = out_h;
    out.main.resize((size_t) (rows * out_dim_));
    gpu::stream_sync(s_);
    if (!gpu::copy(out.main.data(), y_, out.main.size() * sizeof(float)))
        throw std::runtime_error(std::string("vision: copy glimmer out: ") + gpu::last_error());
    return out;
}

VisionOut Vision::encode_glimmer_pair(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height,
                                      bool video) {
    if (glimmer_weights_ == nullptr) throw std::runtime_error("vision: Glimmer weights are not loaded");
    if (first_rgb == nullptr || second_rgb == nullptr) throw std::runtime_error("vision: null Glimmer RGB input");
    const glimmer::VisionSpec& spec = glimmer_weights_->spec;
    const int64_t divisor = patch_ * merge_ * (video ? spec.video_pool_factor : 1);
    if (width <= 0 || height <= 0 || width % divisor != 0 || height % divisor != 0)
        throw std::runtime_error("vision: Glimmer input sides must be divisible by patch * merge * pool");
    const kernels::cpu::ScopedThreadPin pin(host_cpu_);
    auto image = [&](const float* rgb) {
        glimmer::PreprocessedImage out;
        out.grid.pixel_w = width;
        out.grid.pixel_h = height;
        out.grid.patch_w = width / patch_;
        out.grid.patch_h = height / patch_;
        out.grid.output_w = width / divisor;
        out.grid.output_h = height / divisor;
        out.grid.max_output_tokens = out.grid.output_w * out.grid.output_h;
        out.rgb.assign(rgb, rgb + (size_t) (3 * width * height));
        return out;
    };
    const glimmer::PreprocessedImage first = image(first_rgb);
    const glimmer::PreprocessedImage second = image(second_rgb);
    const glimmer::VisionEncoding encoded =
        glimmer::encode_pair_host(first, second, *glimmer_weights_, video ? spec.video_pool_factor : 1);
    VisionOut out;
    out.rows = encoded.output_tokens;
    out.dim = spec.text_width;
    out.grid_h = encoded.output_h;
    out.grid_w = encoded.output_w;
    out.main = glimmer::project_raw(encoded.rows.data(), encoded.output_tokens, glimmer_weights_->projector,
                                    spec.projector());
    if (out.main.size() != (size_t) (out.rows * out.dim)) throw std::runtime_error("vision: Glimmer output shape mismatch");
    return out;
}

void Vision::pixtral_layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                            std::vector<int32_t>& yx) const {
    const int64_t unit = patch_ * merge_;
    if (width <= 0 || height <= 0 || width % unit != 0 || height % unit != 0)
        throw std::invalid_argument("vision: Pixtral image sides must be positive multiples of " + std::to_string(unit));
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    patches.resize((size_t) (T * pk));
    yx.resize((size_t) (2 * T));
    int64_t t = 0;
    for (int64_t py = 0; py < ph; ++py)
        for (int64_t px = 0; px < pw; ++px, ++t) {
            float* row = patches.data() + (size_t) t * pk;
            for (int64_t c = 0; c < 3; ++c)
                for (int64_t ky = 0; ky < patch_; ++ky)
                    for (int64_t kx = 0; kx < patch_; ++kx)
                        row[(c * patch_ + ky) * patch_ + kx] =
                            rgb[(c * height + py * patch_ + ky) * width + px * patch_ + kx];
            yx[(size_t) (2 * t)] = (int32_t) py;
            yx[(size_t) (2 * t + 1)] = (int32_t) px;
        }
}

void Vision::ds41_layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                         std::vector<int32_t>& yx) const {
    if (width <= 0 || height <= 0 || width % patch_ != 0 || height % patch_ != 0)
        throw std::invalid_argument("vision: DeepSeek-V4.1 image sides must be positive multiples of " +
                                    std::to_string(patch_));
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    patches.resize((size_t) (T * pk));
    yx.resize((size_t) (2 * T));
    int64_t t = 0;
    for (int64_t py = 0; py < ph; ++py)
        for (int64_t px = 0; px < pw; ++px, ++t) {
            float* row = patches.data() + (size_t) t * pk;
            for (int64_t c = 0; c < 3; ++c)
                for (int64_t ky = 0; ky < patch_; ++ky)
                    for (int64_t kx = 0; kx < patch_; ++kx)
                        row[(c * patch_ + ky) * patch_ + kx] =
                            rgb[(c * height + py * patch_ + ky) * width + px * patch_ + kx];
            yx[(size_t) (2 * t)] = (int32_t) py;
            yx[(size_t) (2 * t + 1)] = (int32_t) px;
        }
}

VisionOut Vision::encode_ds41_gpu(const float* rgb, int64_t width, int64_t height) {
    std::vector<float> pf;
    std::vector<int32_t> yx;
    ds41_layout(rgb, width, height, pf, yx);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, S = T, pk = 3 * patch_ * patch_;
    if (staged_) {
        if (!attached_ || S > cap_)
            throw std::runtime_error("vision: dynamic encoder is not attached for " + std::to_string(S) + " patches");
    } else {
        grow(S);
    }
    const int64_t TP = image::qi_attn_rows(S);
    if (TP > S) {
        const size_t pad_off = (size_t) (S * heads_ * 128);
        const size_t pad_bytes = (size_t) ((TP - S) * heads_ * 128) * sizeof(uint16_t);
        if (!gpu::memset_async(q16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(k16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(v16_ + pad_off, 0, pad_bytes, s_))
            throw std::runtime_error(std::string("vision: qkv tail zero: ") + gpu::last_error());
    }
    std::vector<uint16_t> patches(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) patches[i] = kernels::bf16_from_f32(pf[i]);
    put(h16_, patches.data(), patches.size() * 2);
    put(yx_, yx.data(), yx.size() * 4);
    gemm_.bf16(h16_, patch_w_, x_, T, C_, pk);
    if (patch_b_ != nullptr) image::qi_bias_add(x_, patch_b_, T, C_, s_);

    const float q_scale = std::sqrt(128.f / (float) hd_);
    const char* i8_env = strata::env_get("IMAGE_ATTN_I8");
    const bool allow_i8 = !staged_ || (i8_env != nullptr && std::strcmp(i8_env, "1") == 0);
    for (const Layer& l : layers_) {
        image::qi_rms_norm16(x_, l.ln1.w, S, C_, eps_, h16_, s_, /*bf16=*/true);
        product(h16_, l.qkv, y_, S);
        image::qi_vit_qkv_rope16(y_, yx_, S, heads_, hd_, rope_theta_, q_scale, q16_, k16_, v16_, s_, /*neox=*/true,
                                 1.0f);
        image::qi_attention(q16_, k16_, v16_, S, heads_, 128, 0, a16_, s_, nullptr, 0, allow_i8);
        image::qi_unpad_heads16(a16_, S, heads_, hd_, o16_, s_);
        product(o16_, l.o, y_, S);
        image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        image::qi_rms_norm16(x_, l.ln2.w, S, C_, eps_, h16_, s_, /*bf16=*/true);
        product(h16_, l.gate, big_, S);
        product(h16_, l.up, y_, S);
        image::qi_swiglu16(big_, y_, S * ffn_, h16_, s_, /*bf16=*/true);
        product(h16_, l.down, y_, S);
        image::qi_axpy(x_, y_, 1.f, S * C_, s_);
    }

    image::qi_rms_norm_f32(x_, final_.norm.w, S, C_, eps_, x_, s_);
    std::vector<float> host_x((size_t) (S * C_));
    if (!gpu::stream_sync(s_) || !gpu::copy(host_x.data(), x_, host_x.size() * 4))
        throw std::runtime_error(std::string("vision: copy ds41 vit out: ") + gpu::last_error());

    // Aligner: right/bottom zero-pad to multiple of merge_, then unfold [gh*gw, C * merge * merge] in [c, dy, dx].
    const int64_t gh = (ph + merge_ - 1) / merge_, gw = (pw + merge_ - 1) / merge_;
    const int64_t rows = gh * gw, mm = merge_ * merge_, in_dim = C_ * mm;
    std::vector<uint16_t> unf((size_t) (rows * in_dim), 0);
    for (int64_t y = 0; y < gh; ++y)
        for (int64_t x = 0; x < gw; ++x) {
            uint16_t* dst = unf.data() + (size_t) ((y * gw + x) * in_dim);
            for (int64_t c = 0; c < C_; ++c)
                for (int64_t dy = 0; dy < merge_; ++dy) {
                    const int64_t py = y * merge_ + dy;
                    if (py >= ph) continue;
                    for (int64_t dx = 0; dx < merge_; ++dx) {
                        const int64_t px = x * merge_ + dx;
                        if (px >= pw) continue;
                        dst[(size_t) ((c * merge_ + dy) * merge_ + dx)] =
                            kernels::bf16_from_f32(host_x[(size_t) ((py * pw + px) * C_ + c)]);
                    }
                }
        }
    put(h16_, unf.data(), unf.size() * 2);
    product(h16_, final_.fc1, big_, rows);
    image::qi_gelu_erf16(big_, rows * final_.fc1.n, h16_, s_, /*bf16=*/true);
    product(h16_, final_.fc2, y_, rows);
    std::vector<float> merged((size_t) (rows * out_dim_));
    if (!gpu::stream_sync(s_) || !gpu::copy(merged.data(), y_, merged.size() * 4))
        throw std::runtime_error(std::string("vision: copy ds41 aligner: ") + gpu::last_error());

    VisionOut out;
    out.dim = out_dim_;
    out.image_grid_h = gh;
    out.image_grid_w = gw;
    out.rows = gh * (gw + 1) + 2;
    out.grid_h = 1;
    out.grid_w = out.rows;
    out.main.resize((size_t) (out.rows * out_dim_));
    int64_t o = 0;
    std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_start_.data(), (size_t) out_dim_ * 4);
    for (int64_t y = 0; y < gh; ++y) {
        std::memcpy(out.main.data() + (size_t) o * out_dim_,
                    merged.data() + (size_t) (y * gw) * out_dim_, (size_t) (gw * out_dim_) * 4);
        o += gw;
        std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_break_.data(), (size_t) out_dim_ * 4);
    }
    std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_end_.data(), (size_t) out_dim_ * 4);
    return out;
}

VisionOut Vision::encode_pixtral_gpu(const float* rgb, int64_t width, int64_t height) {
    std::vector<float> pf;
    std::vector<int32_t> yx;
    pixtral_layout(rgb, width, height, pf, yx);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, S = T, pk = 3 * patch_ * patch_;
    if (staged_) {
        if (!attached_ || S > cap_)
            throw std::runtime_error("vision: dynamic encoder is not attached for " + std::to_string(S) + " patches");
    } else {
        grow(S);
    }
    const int64_t TP = image::qi_attn_rows(S);
    if (TP > S) {
        const size_t pad_off = (size_t) (S * heads_ * 128);
        const size_t pad_bytes = (size_t) ((TP - S) * heads_ * 128) * sizeof(uint16_t);
        if (!gpu::memset_async(q16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(k16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(v16_ + pad_off, 0, pad_bytes, s_))
            throw std::runtime_error(std::string("vision: qkv tail zero: ") + gpu::last_error());
    }
    std::vector<uint16_t> patches(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) patches[i] = kernels::bf16_from_f32(pf[i]);
    put(h16_, patches.data(), patches.size() * 2);
    put(yx_, yx.data(), yx.size() * 4);
    gemm_.bf16(h16_, patch_w_, x_, T, C_, pk);
    image::qi_rms_norm_f32(x_, pre_ln_.w, S, C_, eps_, x_, s_);

    const float q_scale = std::sqrt(128.f / (float) hd_);
    const float width_freq_scale = std::pow(rope_theta_, -2.0f / (float) hd_);
    const char* i8_env = strata::env_get("IMAGE_ATTN_I8");
    const bool allow_i8 = !staged_ || (i8_env != nullptr && std::strcmp(i8_env, "1") == 0);
    for (const Layer& l : layers_) {
        image::qi_rms_norm16(x_, l.ln1.w, S, C_, eps_, h16_, s_, /*bf16=*/true);
        product(h16_, l.qkv, y_, S);
        image::qi_vit_qkv_rope16(y_, yx_, S, heads_, hd_, rope_theta_, q_scale, q16_, k16_, v16_, s_, false,
                                 width_freq_scale);
        image::qi_attention(q16_, k16_, v16_, S, heads_, 128, 0, a16_, s_, nullptr, 0, allow_i8);
        image::qi_unpad_heads16(a16_, S, heads_, hd_, o16_, s_);
        product(o16_, l.o, y_, S);
        image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        image::qi_rms_norm16(x_, l.ln2.w, S, C_, eps_, h16_, s_, /*bf16=*/true);
        product(h16_, l.gate, big_, S);
        product(h16_, l.up, y_, S);
        image::qi_swiglu16(big_, y_, S * ffn_, h16_, s_, /*bf16=*/true);
        product(h16_, l.down, y_, S);
        image::qi_axpy(x_, y_, 1.f, S * C_, s_);
    }

    const int64_t gh = ph / merge_, gw = pw / merge_, rows = gh * gw;
    image::qi_rms_norm_f32(x_, final_.norm.w, S, C_, eps_, x_, s_);
    image::qi_pixtral_merge16(x_, gh, gw, merge_, C_, h16_, s_, /*bf16=*/true);
    product(h16_, patch_merger_, y_, rows);
    image::qi_f32_to_f16(y_, rows * C_, h16_, s_, /*bf16=*/true);
    product(h16_, final_.fc1, big_, rows);
    image::qi_gelu16(big_, rows * final_.fc1.n, h16_, s_, /*bf16=*/true);
    product(h16_, final_.fc2, y_, rows);
    std::vector<float> merged((size_t) (rows * out_dim_));
    if (!gpu::stream_sync(s_) || !gpu::copy(merged.data(), y_, merged.size() * 4))
        throw std::runtime_error(std::string("vision: copy: ") + gpu::last_error());

    VisionOut out;
    out.dim = out_dim_;
    out.image_grid_h = gh;
    out.image_grid_w = gw;
    out.rows = rows + gh - 1;
    out.grid_h = 1;
    out.grid_w = out.rows;
    out.main.resize((size_t) (out.rows * out_dim_));
    int64_t o = 0;
    for (int64_t y = 0; y < gh; ++y) {
        for (int64_t x = 0; x < gw; ++x, ++o)
            std::memcpy(out.main.data() + (size_t) o * out_dim_, merged.data() + (size_t) (y * gw + x) * out_dim_,
                        (size_t) out_dim_ * 4);
        if (y + 1 < gh) {
            std::memcpy(out.main.data() + (size_t) o * out_dim_, img_break_.data(), (size_t) out_dim_ * 4);
            ++o;
        }
    }
    return out;
}

VisionOut Vision::encode(const float* rgb, int64_t width, int64_t height) {
    if (glimmer_) return encode_pair(rgb, rgb, width, height, false);
    if (pool_) return encode_cpu(rgb, width, height);
    if (pixtral_) return encode_pixtral_gpu(rgb, width, height);
    if (ds41_) return encode_ds41_gpu(rgb, width, height);
    std::vector<float> pf;
    std::vector<int32_t> yx;
    std::vector<float> pos;
    layout(rgb, width, height, pf, yx, pos);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, pk = 3 * patch_ * patch_;
    const int64_t S = has_cls_ ? T + 1 : T;
    if (staged_) {
        if (!attached_ || S > cap_)
            throw std::runtime_error("vision: dynamic encoder is not attached for " + std::to_string(S) + " patches");
    } else {
        grow(S);
    }
    const int64_t TP = image::qi_attn_rows(S);
    if (TP > S) {
        const size_t pad_off = (size_t) (S * heads_ * 128);
        const size_t pad_bytes = (size_t) ((TP - S) * heads_ * 128) * sizeof(uint16_t);
        if (!gpu::memset_async(q16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(k16_ + pad_off, 0, pad_bytes, s_) ||
            !gpu::memset_async(v16_ + pad_off, 0, pad_bytes, s_))
            throw std::runtime_error(std::string("vision: qkv tail zero: ") + gpu::last_error());
    }
    std::vector<uint16_t> patches(pf.size());
    for (size_t i = 0; i < pf.size(); ++i) patches[i] = kernels::f16_from_f32(pf[i]);
    put(h16_, patches.data(), patches.size() * 2);
    put(yx_, yx.data(), yx.size() * 4);
    put(y_, pos.data(), pos.size() * 4);
    float* x_patches = has_cls_ ? x_ + C_ : x_;
    gemm_.f16(h16_, patch_w_, x_patches, T, C_, pk);
    if (patch_b_ != nullptr) image::qi_bias_add(x_patches, patch_b_, T, C_, s_);
    image::qi_axpy(x_patches, y_, 1.f, T * C_, s_);
    if (has_cls_) put(x_, cls_emb_.data(), (size_t) C_ * 4);
    if (pre_ln_.w != nullptr) image::qi_layer_norm_f32(x_, pre_ln_.w, pre_ln_.b, S, C_, eps_, x_, s_);
    VisionOut out;
    out.dim = out_dim_;
    out.rows = T / (merge_ * merge_);
    out.grid_h = ph / merge_;
    out.grid_w = pw / merge_;
    out.deepstack.resize(deepstack_.size());
    const float q_scale = std::sqrt(128.f / (float) hd_);   // the attention divides by sqrt(128), the head is hd_
    const char* i8_env = strata::env_get("IMAGE_ATTN_I8");
    const bool allow_i8 = !staged_ || (i8_env != nullptr && std::strcmp(i8_env, "1") == 0);
    for (const Layer& l : layers_) {
        image::qi_layer_norm16(x_, l.ln1.w, l.ln1.b, S, C_, eps_, h16_, s_);
        product(h16_, l.qkv, y_, S);
        image::qi_vit_qkv_rope16(y_, yx_, S, heads_, hd_, 10000.f, q_scale, q16_, k16_, v16_, s_, neox_rope_);
        image::qi_attention(q16_, k16_, v16_, S, heads_, 128, 0, a16_, s_, nullptr, 0, allow_i8);
        image::qi_unpad_heads16(a16_, S, heads_, hd_, o16_, s_);
        product(o16_, l.o, y_, S);
        if (l.ls1 != nullptr) image::qi_axpy_scale(x_, y_, l.ls1, S, C_, s_);
        else image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        image::qi_layer_norm16(x_, l.ln2.w, l.ln2.b, S, C_, eps_, h16_, s_);
        product(h16_, l.up, y_, S);
        if (gelu_erf_mlp_) image::qi_gelu_erf16(y_, S * ffn_, h16_, s_);
        else image::qi_gelu16(y_, S * ffn_, h16_, s_);
        product(h16_, l.down, y_, S);
        if (l.ls2 != nullptr) image::qi_axpy_scale(x_, y_, l.ls2, S, C_, s_);
        else image::qi_axpy(x_, y_, 1.f, S * C_, s_);
        if (l.deepstack >= 0)
            merger(deepstack_[(size_t) l.deepstack], x_patches, out.rows, C_, true, out.deepstack[(size_t) l.deepstack]);
    }
    merger(final_, x_patches, out.rows, C_, false, out.main);
    if (hy4_) {
        const int64_t gh = out.grid_h, gw = out.grid_w;
        std::vector<float> with_nl((size_t) (gh * (gw + 1) * out_dim_));
        for (int64_t y = 0; y < gh; ++y) {
            std::memcpy(with_nl.data() + (size_t) (y * (gw + 1)) * out_dim_,
                        out.main.data() + (size_t) (y * gw) * out_dim_, (size_t) (gw * out_dim_) * 4);
            std::memcpy(with_nl.data() + (size_t) (y * (gw + 1) + gw) * out_dim_,
                        img_break_.data(), (size_t) out_dim_ * 4);
        }
        out.image_grid_h = gh;
        out.image_grid_w = gw;
        out.grid_h = gh;
        out.grid_w = gw + 1;
        out.rows = gh * (gw + 1);
        out.main = std::move(with_nl);
    }
    return out;
}

// y [T][w.n] = x [T][w.k] . w^T + b on the CPU, the product on the pool (the int8 one: the rows quantized first)
void Vision::product_cpu(const float* x, const W& w, float* y, int64_t T) {
    if (!i8_) {
        kernels::cpu::bf16_linear(*pool_, w.b16, x, (size_t) w.k, (int) T, y, (size_t) w.n, w.b);
        return;
    }
    kernels::cpu::i8_quantize_rows(*pool_, isa_, x, (size_t) w.k, (int) T, (int) w.k, kCpuI8Block, rows8_);
    kernels::cpu::i8_linear(*pool_, isa_, w.q8, rows8_, y, (size_t) w.n, w.b);
}

void Vision::merger_cpu(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged,
                        std::vector<float>& out) {
    namespace kc = kernels::cpu;
    const int64_t mm = merge_ * merge_;
    const float* in = x;
    if (m.norm.w != nullptr) {
        if (hy4_ && m.norm.b == nullptr) kc::vision_rms_norm(*pool_, x, rows * mm, in_dim, m.norm.w, eps_, ch_.data());
        else if (norm_merged) kc::vision_layer_norm(*pool_, x, rows, in_dim * mm, m.norm.w, m.norm.b, eps_, ch_.data());
        else kc::vision_layer_norm(*pool_, x, rows * mm, in_dim, m.norm.w, m.norm.b, eps_, ch_.data());
        in = ch_.data();
    }
    cbig_.resize((size_t) (rows * std::max(m.fc1.n, ffn_)));
    product_cpu(in, m.fc1, cbig_.data(), rows);
    kc::vision_gelu_erf(*pool_, cbig_.data(), rows * m.fc1.n);
    out.resize((size_t) (rows * m.fc2.n));
    product_cpu(cbig_.data(), m.fc2, out.data(), rows);
}

VisionOut Vision::encode_pixtral_cpu(const float* rgb, int64_t width, int64_t height) {
    namespace kc = kernels::cpu;
    const kc::ScopedThreadPin pin(host_cpu_);
    std::vector<float> patches;
    std::vector<int32_t> yx;
    pixtral_layout(rgb, width, height, patches, yx);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, S = T;
    cx_.resize((size_t) (S * C_));
    ch_.resize((size_t) (S * std::max(C_, ffn_)));
    cy_.resize((size_t) (S * std::max(3 * C_, ffn_)));
    cbig_.resize((size_t) (S * std::max(C_, ffn_)));
    product_cpu(patches.data(), patch16_, cx_.data(), T);
    kc::vision_rms_norm(*pool_, cx_.data(), S, C_, pre_ln_.w, eps_, ch_.data());
    std::memcpy(cx_.data(), ch_.data(), (size_t) (S * C_) * 4);
    std::vector<float> cos, sin;
    const float width_freq_scale = std::pow(rope_theta_, -2.0f / (float) hd_);
    kc::vision_rope_table(yx.data(), S, hd_, rope_theta_, cos, sin, width_freq_scale);
    for (const Layer& l : layers_) {
        kc::vision_rms_norm(*pool_, cx_.data(), S, C_, l.ln1.w, eps_, ch_.data());
        product_cpu(ch_.data(), l.qkv, cy_.data(), S);
        attn_.run(*pool_, cy_.data(), S, heads_, hd_, cos, sin, ch_.data(), i8_ ? &isa_ : nullptr, false);
        product_cpu(ch_.data(), l.o, cy_.data(), S);
        kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        kc::vision_rms_norm(*pool_, cx_.data(), S, C_, l.ln2.w, eps_, ch_.data());
        product_cpu(ch_.data(), l.gate, cbig_.data(), S);
        product_cpu(ch_.data(), l.up, cy_.data(), S);
        kc::vision_swiglu(*pool_, cbig_.data(), cy_.data(), S * ffn_);
        product_cpu(cbig_.data(), l.down, cy_.data(), S);
        kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
    }

    const int64_t gh = ph / merge_, gw = pw / merge_, rows = gh * gw, mm = merge_ * merge_;
    kc::vision_rms_norm(*pool_, cx_.data(), S, C_, final_.norm.w, eps_, ch_.data());
    cbig_.resize((size_t) (rows * C_ * mm));
    for (int64_t y = 0; y < gh; ++y)
        for (int64_t x = 0; x < gw; ++x) {
            float* dst_row = cbig_.data() + (size_t) ((y * gw + x) * C_ * mm);
            for (int64_t c = 0; c < C_; ++c)
                for (int64_t dy = 0; dy < merge_; ++dy)
                    for (int64_t dx = 0; dx < merge_; ++dx) {
                        const int64_t src = (y * merge_ + dy) * pw + x * merge_ + dx;
                        dst_row[(size_t) ((c * merge_ + dy) * merge_ + dx)] = ch_[(size_t) (src * C_ + c)];
                    }
        }
    product_cpu(cbig_.data(), patch_merger_, cy_.data(), rows);
    cbig_.resize((size_t) (rows * final_.fc1.n));
    product_cpu(cy_.data(), final_.fc1, cbig_.data(), rows);
    kc::vision_gelu_tanh(*pool_, cbig_.data(), rows * final_.fc1.n);
    std::vector<float> merged((size_t) (rows * out_dim_));
    product_cpu(cbig_.data(), final_.fc2, merged.data(), rows);

    VisionOut out;
    out.dim = out_dim_;
    out.image_grid_h = gh;
    out.image_grid_w = gw;
    out.rows = rows + gh - 1;
    out.grid_h = 1;
    out.grid_w = out.rows;
    out.main.resize((size_t) (out.rows * out_dim_));
    int64_t o = 0;
    for (int64_t y = 0; y < gh; ++y) {
        for (int64_t x = 0; x < gw; ++x, ++o)
            std::memcpy(out.main.data() + (size_t) o * out_dim_, merged.data() + (size_t) (y * gw + x) * out_dim_,
                        (size_t) out_dim_ * 4);
        if (y + 1 < gh) {
            std::memcpy(out.main.data() + (size_t) o * out_dim_, img_break_.data(), (size_t) out_dim_ * 4);
            ++o;
        }
    }
    return out;
}

VisionOut Vision::encode_ds41_cpu(const float* rgb, int64_t width, int64_t height) {
    namespace kc = kernels::cpu;
    const kc::ScopedThreadPin pin(host_cpu_);
    std::vector<float> patches;
    std::vector<int32_t> yx;
    ds41_layout(rgb, width, height, patches, yx);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw, S = T;
    cx_.resize((size_t) (S * C_));
    ch_.resize((size_t) (S * std::max(C_, ffn_)));
    cy_.resize((size_t) (S * std::max(3 * C_, ffn_)));
    cbig_.resize((size_t) (S * std::max(C_, ffn_)));
    product_cpu(patches.data(), patch16_, cx_.data(), T);
    std::vector<float> cos, sin;
    kc::vision_rope_table(yx.data(), S, hd_, rope_theta_, cos, sin, 1.0f);
    for (const Layer& l : layers_) {
        kc::vision_rms_norm(*pool_, cx_.data(), S, C_, l.ln1.w, eps_, ch_.data());
        product_cpu(ch_.data(), l.qkv, cy_.data(), S);
        attn_.run(*pool_, cy_.data(), S, heads_, hd_, cos, sin, ch_.data(), i8_ ? &isa_ : nullptr, /*neox=*/true);
        product_cpu(ch_.data(), l.o, cy_.data(), S);
        kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        kc::vision_rms_norm(*pool_, cx_.data(), S, C_, l.ln2.w, eps_, ch_.data());
        product_cpu(ch_.data(), l.gate, cbig_.data(), S);
        product_cpu(ch_.data(), l.up, cy_.data(), S);
        kc::vision_swiglu(*pool_, cbig_.data(), cy_.data(), S * ffn_);
        product_cpu(cbig_.data(), l.down, cy_.data(), S);
        kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
    }

    const int64_t gh = (ph + merge_ - 1) / merge_, gw = (pw + merge_ - 1) / merge_;
    const int64_t rows = gh * gw, mm = merge_ * merge_, in_dim = C_ * mm;
    kc::vision_rms_norm(*pool_, cx_.data(), S, C_, final_.norm.w, eps_, ch_.data());
    cbig_.assign((size_t) (rows * in_dim), 0.0f);
    for (int64_t y = 0; y < gh; ++y)
        for (int64_t x = 0; x < gw; ++x) {
            float* dst_row = cbig_.data() + (size_t) ((y * gw + x) * in_dim);
            for (int64_t c = 0; c < C_; ++c)
                for (int64_t dy = 0; dy < merge_; ++dy) {
                    const int64_t py = y * merge_ + dy;
                    if (py >= ph) continue;
                    for (int64_t dx = 0; dx < merge_; ++dx) {
                        const int64_t px = x * merge_ + dx;
                        if (px >= pw) continue;
                        dst_row[(size_t) ((c * merge_ + dy) * merge_ + dx)] = ch_[(size_t) ((py * pw + px) * C_ + c)];
                    }
                }
        }
    cy_.resize((size_t) (rows * final_.fc1.n));
    product_cpu(cbig_.data(), final_.fc1, cy_.data(), rows);
    kc::vision_gelu_erf(*pool_, cy_.data(), rows * final_.fc1.n);
    std::vector<float> merged((size_t) (rows * out_dim_));
    product_cpu(cy_.data(), final_.fc2, merged.data(), rows);

    VisionOut out;
    out.dim = out_dim_;
    out.image_grid_h = gh;
    out.image_grid_w = gw;
    out.rows = gh * (gw + 1) + 2;
    out.grid_h = 1;
    out.grid_w = out.rows;
    out.main.resize((size_t) (out.rows * out_dim_));
    int64_t o = 0;
    std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_start_.data(), (size_t) out_dim_ * 4);
    for (int64_t y = 0; y < gh; ++y) {
        std::memcpy(out.main.data() + (size_t) o * out_dim_,
                    merged.data() + (size_t) (y * gw) * out_dim_, (size_t) (gw * out_dim_) * 4);
        o += gw;
        std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_break_.data(), (size_t) out_dim_ * 4);
    }
    std::memcpy(out.main.data() + (size_t) (o++) * out_dim_, img_end_.data(), (size_t) out_dim_ * 4);
    return out;
}

VisionOut Vision::encode_cpu(const float* rgb, int64_t width, int64_t height) {
    if (pixtral_) return encode_pixtral_cpu(rgb, width, height);
    if (ds41_) return encode_ds41_cpu(rgb, width, height);
    namespace kc = kernels::cpu;
    const kc::ScopedThreadPin pin(host_cpu_);
    std::vector<float> patches, pos;
    std::vector<int32_t> yx;
    layout(rgb, width, height, patches, yx, pos);
    const int64_t ph = height / patch_, pw = width / patch_, T = ph * pw;
    const int64_t S = has_cls_ ? T + 1 : T;
    cx_.resize((size_t) (S * C_));
    ch_.resize((size_t) (S * std::max(C_, ffn_)));
    cy_.resize((size_t) (S * std::max(3 * C_, ffn_)));
    cbig_.resize((size_t) (S * ffn_));
    float* x_patches = has_cls_ ? cx_.data() + C_ : cx_.data();
    product_cpu(patches.data(), patch16_, x_patches, T);
    kc::vision_add(*pool_, x_patches, pos.data(), T * C_);
    if (has_cls_) std::memcpy(cx_.data(), cls_emb_.data(), (size_t) C_ * 4);
    if (pre_ln_.w != nullptr) {
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, pre_ln_.w, pre_ln_.b, eps_, ch_.data());
        std::memcpy(cx_.data(), ch_.data(), (size_t) (S * C_) * 4);
    }
    std::vector<float> cos, sin;
    kc::vision_rope_table(yx.data(), S, hd_, 10000.f, cos, sin);
    VisionOut out;
    out.dim = out_dim_;
    out.rows = T / (merge_ * merge_);
    out.grid_h = ph / merge_;
    out.grid_w = pw / merge_;
    out.deepstack.resize(deepstack_.size());
    for (const Layer& l : layers_) {
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, l.ln1.w, l.ln1.b, eps_, ch_.data());
        product_cpu(ch_.data(), l.qkv, cy_.data(), S);
        attn_.run(*pool_, cy_.data(), S, heads_, hd_, cos, sin, ch_.data(), i8_ ? &isa_ : nullptr, neox_rope_);
        product_cpu(ch_.data(), l.o, cy_.data(), S);
        if (l.ls1 != nullptr) kc::vision_add_scale(*pool_, cx_.data(), cy_.data(), l.ls1, S, C_);
        else kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        kc::vision_layer_norm(*pool_, cx_.data(), S, C_, l.ln2.w, l.ln2.b, eps_, ch_.data());
        product_cpu(ch_.data(), l.up, cbig_.data(), S);
        if (gelu_erf_mlp_) kc::vision_gelu_erf(*pool_, cbig_.data(), S * ffn_);
        else kc::vision_gelu_tanh(*pool_, cbig_.data(), S * ffn_);
        product_cpu(cbig_.data(), l.down, cy_.data(), S);
        if (l.ls2 != nullptr) kc::vision_add_scale(*pool_, cx_.data(), cy_.data(), l.ls2, S, C_);
        else kc::vision_add(*pool_, cx_.data(), cy_.data(), S * C_);
        if (l.deepstack >= 0)
            merger_cpu(deepstack_[(size_t) l.deepstack], x_patches, out.rows, C_, true,
                       out.deepstack[(size_t) l.deepstack]);
    }
    merger_cpu(final_, x_patches, out.rows, C_, false, out.main);
    if (hy4_) {
        const int64_t gh = out.grid_h, gw = out.grid_w;
        std::vector<float> with_nl((size_t) (gh * (gw + 1) * out_dim_));
        for (int64_t y = 0; y < gh; ++y) {
            std::memcpy(with_nl.data() + (size_t) (y * (gw + 1)) * out_dim_,
                        out.main.data() + (size_t) (y * gw) * out_dim_, (size_t) (gw * out_dim_) * 4);
            std::memcpy(with_nl.data() + (size_t) (y * (gw + 1) + gw) * out_dim_,
                        img_break_.data(), (size_t) out_dim_ * 4);
        }
        out.image_grid_h = gh;
        out.image_grid_w = gw;
        out.grid_h = gh;
        out.grid_w = gw + 1;
        out.rows = gh * (gw + 1);
        out.main = std::move(with_nl);
    }
    return out;
}

}  // namespace strata::core
