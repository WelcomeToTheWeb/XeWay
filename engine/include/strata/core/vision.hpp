// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vision.hpp - the vision encoder the chat's picture reader and the image engine share: Qwen3-VL's
// ViT and its merger on the GPU (open) or CPU (open_cpu), plus Pixtral/Mistral3's RMSNorm ViT and learned patch merger
// on the CPU. A picture's normalized planar RGB becomes the text model's image embeddings; Pixtral also inserts its
// learned row-break rows and flattens the transport grid. The CPU's products take int8
// weights and activations by default (W8A8, kernels/cpu/i8_gemm.hpp: about twice as fast and further from the
// reference), or with XESTRATA_VISION_CPU_I8=0 BF16 weights (kernels/cpu/bf16_gemm.hpp) and FP32 activations, the
// closer form (kernels/cpu/vision_cpu.hpp).
#pragma once

#include "strata/kernels/cpu/vision_cpu.hpp"
#include "strata/prefill/gemm.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata {
class GgufFile;
}

namespace strata::platform {
class MappedFile;
}

namespace strata::core::glimmer {
struct VisionWeights;
}

namespace strata::core {

/// The encoder's output: rows tokens of dim (main), and one such block per DeepStack layer (host FP32).
struct VisionOut {
    int64_t rows = 0, dim = 0, grid_h = 0, grid_w = 0;   // transport grid; Pixtral flattens this to rows x 1
    int64_t image_grid_h = 0, image_grid_w = 0;          // merged image grid before Pixtral's row-break embeddings
    std::vector<float> main;
    std::vector<std::vector<float>> deepstack;
};

class Vision {
public:
    Vision();
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    /// Reads the mmproj GGUF (or Inkling-2-Mini's vision tower: a .strata shard, or a .yskn container whose header
    /// says inkling2_vision) and puts its weights on the current GPU (`dry`: the sizes only).
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);
    /// Dynamic Vision Loan: reads the same files into host-staged FP16/F32 weight chunks with ZERO GPU allocations
    /// (idle VRAM = 0).  Use `staged_block_sizes()`, `attach()`, `encode()`, and `detach()` around each image batch.
    bool open_staged(const std::string& path, std::string& err);
    /// Reads the same files for the CPU: the products' weights packed as int8 (XESTRATA_VISION_CPU_I8=0: in BF16),
    /// `threads` threads (the caller included) to run on.  The CPU must have AVX2 (kernels/cpu/expert_layout.hpp's
    /// cpu_avx2_ok).
    bool open_cpu(const std::string& path, int threads, std::string& err);
    /// Whether the CPU's products are int8 (the default; XESTRATA_VISION_CPU_I8=0: the BF16 ones), after open_cpu.
    bool cpu_i8() const { return i8_; }
    bool staged() const { return staged_; }
    bool attached() const { return attached_; }

    /// Block sizes (staged weight chunks followed by activation scratch buffers for `patches` image patches) needed
    /// to attach this staged encoder into one or more borrowed GPU spans.
    std::vector<uint64_t> staged_block_sizes(int64_t patches) const;
    /// Total 256-byte-aligned device bytes for all staged weight chunks and scratch buffers for `patches` patches.
    uint64_t arena_bytes(int64_t patches) const;
    /// Places staged weights and scratch for up to `patches` image patches into borrowed device `spans`, uploads
    /// weights asynchronously onto `stream`, and synchronizes.  Performs zero GPU memory allocations.
    bool attach(void* stream, const std::vector<std::pair<uint8_t*, uint64_t>>& spans, int64_t patches,
                std::string& err);
    /// Synchronizes `stream` and forgets all borrowed device pointers (idle VRAM = 0).
    void detach();

    /// rgb [3][height][width] (host, -1 .. 1) -> the embeddings; the tokens in rows of the merged grid.
    VisionOut encode(const float* rgb, int64_t width, int64_t height);

    uint64_t weight_bytes() const { return weight_bytes_; }
    /// The GPU memory an encode of an image of `tokens` patches works in.
    uint64_t scratch_bytes(int64_t patches) const;
    /// Frees the working buffers.
    void drop_scratch();
    /// The patch's side and the patches a merged token holds (the mmproj's: a picture's sides are multiples of their
    /// product, as the reader resizes them).
    int64_t patch() const { return patch_; }
    int64_t merge() const { return merge_; }
    /// The embeddings' width (the text model's).
    int64_t dim() const { return out_dim_; }
    /// Whether this is the Muse Glimmer 1.5 encoder rather than the Qwen/Inkling graph.
    bool glimmer() const { return glimmer_; }
    /// Glimmer 1.5 video geometry; zero for other encoders.
    int64_t video_pool_factor() const;
    int64_t video_max_frame_tokens() const;

    /// Encode one temporal pair.  This is only valid for Glimmer; video=true applies its pre-shuffle average pool.
    /// Both inputs are normalized planar RGB with identical dimensions.  The output is raw fc3, normalized once by
    /// the engine, just like encode()'s Glimmer result.
    VisionOut encode_pair(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height, bool video);
    /// Pixtral/Mistral3 encoding works on CPU (open_cpu), GPU (open), and Dynamic Vision Loan (open_staged).
    bool pixtral() const { return pixtral_; }
    /// Hy4.1-Flash (hy_v4_flash) vision encoder (CPU, GPU, Dynamic Vision Loan).
    bool hy4() const { return hy4_; }
    /// DeepSeek-V4.1-Flash (deepseek4v) vision encoder (CPU, GPU, Dynamic Vision Loan).
    bool ds41() const { return ds41_; }
    int64_t min_pixels() const { return min_pixels_; }
    int64_t max_image_tokens() const { return max_image_tokens_; }
    int64_t image_longest_edge() const { return image_longest_edge_; }
    const std::array<float, 3>& image_mean() const { return image_mean_; }
    const std::array<float, 3>& image_std() const { return image_std_; }

private:
    struct W {
        const uint16_t* w = nullptr;   // FP16 (or BF16 when bf16=true) [n][k] (the GPU's)
        const float* b = nullptr;      // the GPU's, or the file's on the CPU
        int64_t n = 0, k = 0;
        bool bf16 = false;             // true: w holds BF16 weights (Pixtral native BF16 GPU path)
        kernels::cpu::Bf16Matrix b16;  // the CPU's with XESTRATA_VISION_CPU_I8=0, or
        kernels::cpu::I8Matrix q8;     // the CPU's, the default
    };
    struct Norm {
        const float *w = nullptr, *b = nullptr;   // the GPU's, or the file's on the CPU
    };
    struct Layer {
        Norm ln1, ln2;
        W qkv, o, up, down, gate;   // gate is Pixtral's separate gated-SiLU input; existing encoders leave it empty
        const float *ls1 = nullptr, *ls2 = nullptr;   // optional LayerScale gammas [C]
        int deepstack = -1;   // the DeepStack merger it feeds, -1 none
    };
    struct Merger {
        Norm norm;
        W fc1, fc2;
    };
    // A tensor of Inkling-2-Mini's ViT where its reader holds it: the GGUF type (F16, BF16 or F32), the shape and the
    // bytes, valid while build_inkling_vit runs
    struct VitTensor {
        int type = 0;
        std::vector<int64_t> shape;
        const void* data = nullptr;
    };
    bool read(const std::string& path, std::string& err);
    bool read_strata(const std::string& path, std::string& err);
    bool read_yskn(const std::string& path, std::string& err);
    bool read_rad(const std::string& path, std::string& err);
    bool read_safetensors(const std::string& path, std::string& err);
    bool read_xeway_vision(const std::string& path, std::string& err);
    void build_pixtral_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                           int64_t layers);
    void build_hy4_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                       int64_t layers);
    void build_ds41_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                        int64_t layers);
    void build_glimmer_vit(const std::unordered_map<std::string, VitTensor>& tensors, const std::string& path,
                           int64_t layers, int64_t pos_grid, int64_t proj_hidden, int64_t video_pool,
                           int64_t video_max_tokens, uint64_t bin_size);
    int64_t inkling_defaults();
    void build_inkling_vit(const std::unordered_map<std::string, VitTensor>& tensors, int64_t layers,
                           const std::string& path);
    void build_qwen3vl_vit(const std::unordered_map<std::string, VitTensor>& tensors, int64_t layers,
                           const std::string& path);
    W linear(const std::string& name, bool as_bf16 = false);
    W linear_concat3(const std::string& a, const std::string& b, const std::string& c, bool as_bf16 = false);
    W linear_from_f32(int64_t n, int64_t k, const float* w_f32, const float* b_f32, bool as_bf16 = false);
    Norm rms_norm(const std::string& name, int64_t width);
    const uint16_t* upload_f16_dev(const uint16_t* src, int64_t count);
    const float* upload_f32_dev(const float* src, int64_t count);
    const float* upload_f32(const float* src, int64_t count);
    void collect_staged_bindings();
    Norm norm(const std::string& name);
    void layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches, std::vector<int32_t>& yx,
                std::vector<float>& pos) const;
    void pixtral_layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                        std::vector<int32_t>& yx) const;
    void ds41_layout(const float* rgb, int64_t width, int64_t height, std::vector<float>& patches,
                     std::vector<int32_t>& yx) const;
    VisionOut encode_cpu(const float* rgb, int64_t width, int64_t height);
    VisionOut encode_glimmer_pair(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height,
                                  bool video);
    VisionOut encode_glimmer_gpu(const float* first_rgb, const float* second_rgb, int64_t width, int64_t height,
                                 bool video);
    VisionOut encode_pixtral_cpu(const float* rgb, int64_t width, int64_t height);
    VisionOut encode_pixtral_gpu(const float* rgb, int64_t width, int64_t height);
    VisionOut encode_ds41_cpu(const float* rgb, int64_t width, int64_t height);
    VisionOut encode_ds41_gpu(const float* rgb, int64_t width, int64_t height);
    void product(const uint16_t* x16, const W& w, float* y, int64_t T);
    void product_cpu(const float* x, const W& w, float* y, int64_t T);
    void grow(int64_t patches);
    void merger(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged, std::vector<float>& out);
    void merger_cpu(const Merger& m, const float* x, int64_t rows, int64_t in_dim, bool norm_merged,
                    std::vector<float>& out);

    void* s_ = nullptr;
    bool dry_ = false;
    bool staged_ = false;
    bool attached_ = false;
    struct StagedRef {
        size_t chunk = 0;
        uint64_t off = 0;
    };
    struct StagedBinding {
        const uint16_t** p16 = nullptr;
        const float** pf32 = nullptr;
        size_t chunk = 0;
        uint64_t off = 0;
    };
    std::vector<std::vector<uint8_t>> staged_chunks_;
    std::vector<StagedRef> staged_refs_;
    std::vector<StagedBinding> staged_bindings_;
    // the CPU's: the pool, the patch embedding and the working rows
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    int host_cpu_ = -1;
    bool i8_ = false;   // the int8 products (the default; XESTRATA_VISION_CPU_I8=0: BF16)
    kernels::cpu::I8GemmIsa isa_ = kernels::cpu::I8GemmIsa::scalar;
    kernels::cpu::I8Rows rows8_;
    W patch16_;
    kernels::cpu::VisionAttention attn_;
    std::vector<float> cx_, ch_, cy_, cbig_;
    std::unique_ptr<GgufFile> g_;
    std::unique_ptr<platform::MappedFile> native_vision_map_;
    std::unique_ptr<glimmer::VisionWeights> glimmer_weights_;
    bool glimmer_ = false;
    int64_t glimmer_video_pool_ = 0;
    int64_t glimmer_video_max_tokens_ = 0;
    float glimmer_rope_theta_ = 10000.f;
    W glimmer_patch0_, glimmer_patch1_, glimmer_fc3_;
    prefill::Gemm gemm_;
    std::vector<void*> allocs_;
    uint64_t weight_bytes_ = 0;
    int64_t C_ = 0, heads_ = 0, hd_ = 0, ffn_ = 0, patch_ = 16, merge_ = 2, out_dim_ = 0, grid_ = 0;
    int64_t image_longest_edge_ = 0;
    float eps_ = 1e-6f, rope_theta_ = 10000.f;
    std::array<float, 3> image_mean_{0.5f, 0.5f, 0.5f}, image_std_{0.5f, 0.5f, 0.5f};
    bool pixtral_ = false;
    bool hy4_ = false;
    bool ds41_ = false;
    int64_t min_pixels_ = 295936;
    int64_t max_image_tokens_ = 1024;
    bool has_cls_ = false;
    bool neox_rope_ = true;
    bool gelu_erf_mlp_ = false;
    bool align_corners_ = true;
    Norm pre_ln_;
    std::vector<float> cls_emb_;          // class_embd + class_position_embd [C] when has_cls_
    std::vector<std::vector<float>> owned_f32_;   // host-owned FP32 weights/biases (CPU / concatenated / .strata)
    const uint16_t* patch_w_ = nullptr;   // FP16 [C][3 * patch * patch], the two temporal kernels summed
    const float* patch_b_ = nullptr;
    std::vector<float> pos_;              // the learned position embeddings [grid * grid][C] (host)
    std::vector<Layer> layers_;
    Merger final_;
    W patch_merger_;                   // Pixtral's learned 2 x 2 merger, between final_.norm and final_.fc1
    std::vector<float> img_break_;     // Pixtral's [IMG_BREAK] / Hy4's & DS4.1's image_newline row
    std::vector<float> img_start_;     // DeepSeek-V4.1's image_start sentinel row
    std::vector<float> img_end_;       // DeepSeek-V4.1's image_end sentinel row
    std::vector<Merger> deepstack_;
    // working buffers
    int64_t cap_ = 0;
    std::vector<void*> work_;
    float *x_ = nullptr, *y_ = nullptr, *big_ = nullptr;
    uint16_t *h16_ = nullptr, *q16_ = nullptr, *k16_ = nullptr, *v16_ = nullptr, *a16_ = nullptr, *o16_ = nullptr;
    int32_t* yx_ = nullptr;
};

}  // namespace strata::core
