// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vision_glimmer.hpp - host-side Muse Glimmer vision geometry and reference operations.
//
// This is a host-side reference slice, not the complete 50-layer encoder.  The permutations, masks, RoPE tables,
// pixel order, layout conversions and projector below are suitable for focused parity tests and for feeding the
// shared image kernels.  Full graph assembly, GPU execution and runtime GGUF loading remain separate integration steps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata {
class GgufFile;
}

namespace strata::core::glimmer {

inline constexpr int64_t kLayerCount = 50;
inline constexpr int64_t kSparseFactor = 4;
inline constexpr int64_t kSpatialMerge = 2;
inline constexpr int64_t kTemporalPatch = 2;
inline constexpr int64_t kWindowPatches = 32;
inline constexpr int64_t kProjectorInput = 6144;
inline constexpr int64_t kProjectorHidden = 4096;
inline constexpr int64_t kProjectorOutput = 6656;
inline constexpr int64_t kVitWidth = kProjectorInput / (kSpatialMerge * kSpatialMerge);
inline constexpr int64_t kDefaultMaxOutputTokens = 4096;
inline constexpr int64_t kPatchSize = 14;
inline constexpr int64_t kVisionHeads = 16;
inline constexpr int64_t kVisionFfnWidth = 8960;
inline constexpr int64_t kPositionGridSide = 32;
inline constexpr int64_t kVideoCompressionRatio = 4;
inline constexpr int64_t kVideoPoolFactor = 2;
inline constexpr int64_t kVideoMaxFrameTokens = 256;
inline constexpr int64_t kVideoMaxFrames = 600;
inline constexpr double kVideoFps = 2.0;
inline constexpr float kVisionNormEps = 1e-5f;
inline constexpr float kProjectorNormEps = 1e-5f;
inline constexpr float kRopeTheta = 10000.0f;

struct Size {
    int64_t w = 0;
    int64_t h = 0;
};

/// The resized image and its two different token grids.  patch_w/patch_h count ViT patches; output_w/output_h count
/// the merged tokens produced by the 2 x 2 pixel shuffle.  The grid solver's budget applies to the latter.
struct Grid {
    int64_t pixel_w = 0;
    int64_t pixel_h = 0;
    int64_t patch_w = 0;
    int64_t patch_h = 0;
    int64_t output_w = 0;
    int64_t output_h = 0;
    int64_t max_output_tokens = 0;

    int64_t patch_tokens() const { return patch_w * patch_h; }
    int64_t output_tokens() const { return output_w * output_h; }
    bool within_budget() const { return output_tokens() <= max_output_tokens; }
};

/// Port of the pinned transformers MuseGlimmerImageProcessor.smart_resize.  patch_hw is patch_size * merge_size and
/// max_tokens is a merged-token budget, not a ViT-patch budget.  The returned size is in pixels and is always a
/// multiple of patch_hw.  Equal-aspect-error candidates deterministically prefer the larger token grid.  The reference
/// builds candidates through a Python set, so its tie order is interpreter-dependent and can differ (for example,
/// smart_resize(33, 22, 32, 2) returns 32 x 32 here while this solver returns 32 x 64).  Its round-half-even fallback
/// is retained for extreme aspect ratios; callers that enforce the budget must check make_grid().within_budget().
Size solve_grid(int64_t image_w, int64_t image_h, int64_t patch_hw, int64_t max_tokens);

/// Solve the pixel size and derive both token grids.  Throws std::invalid_argument for invalid geometry.
Grid make_grid(int64_t image_w, int64_t image_h, int64_t patch, int64_t merge, int64_t max_output_tokens);

struct Window {
    int64_t offset = 0;  // first token in sparse-permuted order
    int64_t length = 0;
};

/// Host inputs consumed by the Glimmer graph.  pos_w/pos_h/rope_yx/sp_mask/window_of are in sparse-permuted order.
/// inv_perm is indexed by original raster token and stores its permuted position.  ds_perm is an output-major gather
/// of original raster indices, with the merge neighbors innermost.
struct HostInputs {
    int64_t grid_w = 0;
    int64_t grid_h = 0;
    int64_t window = 0;
    int64_t merge = 0;
    std::vector<int32_t> pos_w;
    std::vector<int32_t> pos_h;
    std::vector<int32_t> sp_perm;
    std::vector<int32_t> inv_perm;
    std::vector<int32_t> ds_perm;
    /// Interleaved (width, height) pairs for the existing qi_vit_qkv_rope16(..., neox=false) kernel.
    std::vector<int32_t> rope_yx;
    /// Query-major [n_tok][n_tok], with 0 inside a window and -infinity elsewhere.  Empty when with_mask is false.
    std::vector<float> sp_mask;
    std::vector<Window> windows;
    /// Window index for each sparse-permuted token.
    std::vector<int32_t> window_of;

    int64_t tokens() const { return grid_w * grid_h; }
    int64_t output_tokens() const { return merge > 0 ? (grid_w / merge) * (grid_h / merge) : 0; }
};

/// Build the exact host inputs from the upstream clip.cpp Glimmer branch.  grid_w/grid_h are ViT patch counts and
/// must both be divisible by merge.  with_mask=false keeps the window plan but avoids the quadratic mask allocation.
HostInputs make_host_inputs(int64_t grid_w, int64_t grid_h, int64_t window = kWindowPatches,
                            int64_t merge = kSpatialMerge, bool with_mask = true);

/// Zero-based layer rule: every fourth layer and the last layer use global attention; all others use sp_mask.
bool is_global_layer(int64_t layer, int64_t n_layers = kLayerCount, int64_t sparse_factor = kSparseFactor);

enum class Dispatch { global, batched, per_window };

/// Select the shared-kernel calling convention.  Equal-sized windows can use qi_sdpa's batch form; ragged edge
/// windows need one call per window (or the host reference), and global layers need no window mask.
Dispatch window_dispatch(const HostInputs& inputs, bool global);

struct LayerPlan {
    int64_t layer = 0;
    bool global = false;
    Dispatch dispatch = Dispatch::per_window;
};

/// The complete 50-layer schedule, including the global/sparse rule and the calling convention for each layer.
std::vector<LayerPlan> make_layer_plan(const HostInputs& inputs, int64_t n_layers = kLayerCount,
                                       int64_t sparse_factor = kSparseFactor);

struct RopeTable {
    std::vector<float> cos;
    std::vector<float> sin;
    int64_t stride = 0;  // head_dim / 2
};

/// Width-first/height-second, 1-indexed 2D RoPE in sparse-permuted order.  The first head_dim/4 pairs use pos_w and
/// the second head_dim/4 pairs use pos_h, with angle pos * theta^(-4*f/head_dim), matching the shared interleaved
/// rope kernel and clip.cpp's build_rope_2d(..., interleave_freq=false).
RopeTable make_rope_table(const HostInputs& inputs, int64_t head_dim, float theta = kRopeTheta);

/// Apply the table to fused qkv [T][3][H][D], producing q, k and v [T][H][D].  Rotation is interleaved (2*j, 2*j+1);
/// q_scale multiplies q only.  Use q_scale=1 before host_attention, which applies its own 1/sqrt(head_dim) score scale.
/// This is the host counterpart of the shared row kernel, not a second GPU path.
void apply_rope_qkv(const float* qkv, int64_t tokens, int64_t heads, int64_t head_dim, const RopeTable& rope,
                    float q_scale, float* q, float* k, float* v);

/// Host reference attention over q/k/v [T][H][D].  It applies 1/sqrt(head_dim) to the scores.  For sparse layers the
/// supplied sp_mask is honored when present; without a mask, windows provides the same block-diagonal restriction.
/// global=true attends to every supplied token, so callers with multiple images or temporal pairs must segment first.
void host_attention(const float* q, const float* k, const float* v, int64_t tokens, int64_t heads, int64_t head_dim,
                    const HostInputs& inputs, bool global, float* out);

/// Gather rows [rows][channels] by a permutation, checking every index.  Used for sp_perm and inv_perm parity tests.
std::vector<float> gather_rows(const float* x, int64_t rows, int64_t channels, const std::vector<int32_t>& permutation);

/// Channel-outer 2 x 2 pixel shuffle from raster [T][C] to [T/(merge*merge)][C*merge*merge]:
/// out[o, c*merge*merge+s] = x[ds_perm[o*merge*merge+s], c].
std::vector<float> pixel_shuffle(const float* x, int64_t channels, const HostInputs& inputs);

struct LinearShape {
    int64_t in = 0;
    int64_t out = 0;
};

struct ProjectorShape {
    LinearShape fc1{kProjectorInput, kProjectorHidden};
    LinearShape fc2{kProjectorHidden, kProjectorHidden};
    LinearShape fc3{kProjectorHidden, kProjectorOutput};
};

inline constexpr ProjectorShape kProjectorShape{};

/// Construct the three-linear shape for a ViT width and text width.  Glimmer's published shape is
/// projector_shape(1536, 2, 6656) == kProjectorShape.
ProjectorShape projector_shape(int64_t vit_width, int64_t merge = kSpatialMerge,
                               int64_t text_width = kProjectorOutput);
bool valid_projector_shape(const ProjectorShape& shape, std::string* err = nullptr);
bool is_glimmer_projector_shape(const ProjectorShape& shape);

/// A non-owning BF16 tensor view.  shape is in GGUF order (dim 0 varies fastest), and data remains owned by the file.
struct Bf16TensorView {
    const uint16_t* data = nullptr;
    std::vector<int64_t> shape;
};

/// Read a bounds-checked BF16 tensor from an mmproj GGUF.  Missing tensors, other dtypes, and malformed shapes throw.
Bf16TensorView read_bf16_tensor(const strata::GgufFile& file, const std::string& name);

/// A row-major BF16 matrix [out][in].  The projector matrices are bias-free; its final RMSNorm is computational and
/// therefore has no GGUF tensor.
struct Bf16Linear {
    const uint16_t* weight = nullptr;
    int64_t in = 0;
    int64_t out = 0;
};

/// Read a rank-2 GGUF tensor as [in, out] (GGUF dim 0 is the input width).
Bf16Linear read_bf16_linear(const strata::GgufFile& file, const std::string& name);

struct ProjectorWeights {
    Bf16Linear fc1;
    Bf16Linear fc2;
    Bf16Linear fc3;
};

/// Host FP32 reference for fc1 -> erf-GELU -> fc2 -> erf-GELU -> fc3, without a final norm.  This raw fc3 form is the
/// runtime sidecar/SVE1 contract: the engine applies its single weight-less RMSNorm after splicing the rows into the
/// prompt.  Shape and pointer mismatches throw instead of producing a plausible wrong result.
std::vector<float> project_raw(const float* x, int64_t rows, const ProjectorWeights& weights,
                               const ProjectorShape& shape = kProjectorShape);

/// Host FP32 reference for fc1 -> erf-GELU -> fc2 -> erf-GELU -> fc3 -> weight-less RMSNorm.  Weights are read as
/// BF16 and there are no biases or final activation.  The norm uses kProjectorNormEps, matching HF's
/// perception_emb_norm after vision_projection; the older vendored mtmd graph stops at fc3 and is not the reference
/// for this step.  This normalized form is a parity oracle, not the runtime SVE1 output; runtime rows come from
/// project_raw and are normalized once by the engine.
std::vector<float> project(const float* x, int64_t rows, const ProjectorWeights& weights,
                           const ProjectorShape& shape = kProjectorShape);

/// A non-owning F32 tensor view, with shape in GGUF order (dim 0 varies fastest).
struct F32TensorView {
    const float* data = nullptr;
    std::vector<int64_t> shape;
};

/// Read a bounds-checked F32 tensor from an mmproj GGUF.  The pinned Glimmer artifact stores its norms, biases and
/// two temporal patch matrices as F32, not BF16.
F32TensorView read_f32_tensor(const strata::GgufFile& file, const std::string& name);

/// The pinned artifact's two independent temporal patch matrices, read from v.patch_embd.weight and
/// v.patch_embd.weight.1.  Each GGUF shape is [patch_w, patch_h, channels, output]; its payload is row-major
/// [output][channel][y][x], so a patch input row flattens channel/y/x in that same order.
struct TemporalPatchWeights {
    F32TensorView first;
    F32TensorView second;
    int64_t patch_w = 0;
    int64_t patch_h = 0;
    int64_t channels = 0;
    int64_t inner = 0;
    int64_t output = 0;
};

TemporalPatchWeights read_temporal_patch_weights(const strata::GgufFile& file);

/// Apply W0*x0 + W1*x1 over [patches][inner] inputs, producing [patches][output] in FP32.  An image passes the same
/// rows as x0 and x1 (hence (W0+W1)*x); a paired-frame video passes different rows.  The slabs are never summed or
/// rounded ahead of time, which would discard the video distinction.
std::vector<float> apply_temporal_patch(const float* x0, const float* x1, int64_t patches,
                                        const TemporalPatchWeights& weights);

/// Converter-equivalence helper for _unpermute_for_rope, not a GGUF load step.  Apply it only when the producing
/// converter is proven to have left Q/K in rotate-half layout: the in-repo converters already permute, and the shared
/// kernel's neox=true pairing can consume that HF layout directly.  head_dim is rows / heads and must be even.
int64_t unpermute_rope_source_row(int64_t output_row, int64_t heads, int64_t head_dim);
std::vector<uint16_t> unpermute_rope_bf16(const uint16_t* input, int64_t rows, int64_t cols, int64_t heads);

struct PreprocessedImage {
    Grid grid;
    /// Planar RGB [3][pixel_h][pixel_w], normalized to [-1, 1].
    std::vector<float> rgb;
};

/// Direct-stretch (no padding) LANCZOS preprocessing through the shared PIL-compatible uint8 resampler.  Input is
/// planar RGB [3][H][W] in 0..255.  This is the PIL/mtmd rounding path, not HF torchvision's floating-point antialias
/// path; numerical parity with the pinned runtime remains unverified.  An over-budget rounded fallback is rejected
/// rather than silently exceeding the token cap.
PreprocessedImage preprocess_rgb255(const std::vector<float>& rgb, int64_t width, int64_t height, int64_t patch,
                                    int64_t merge, int64_t max_output_tokens);

/// Runtime geometry read from the pinned mmproj metadata and tensor directory.  The video defaults are the pinned
/// Muse Glimmer 1.5 processor_config.json values; they are not present as GGUF metadata keys.
struct VisionSpec {
    int64_t layers = kLayerCount;
    int64_t width = kVitWidth;
    int64_t ffn_width = kVisionFfnWidth;
    int64_t heads = kVisionHeads;
    int64_t patch = kPatchSize;
    int64_t merge = kSpatialMerge;
    int64_t pos_grid = kPositionGridSide;
    int64_t projector_hidden = kProjectorHidden;
    int64_t text_width = kProjectorOutput;
    int64_t video_pool_factor = kVideoPoolFactor;
    int64_t video_max_frame_tokens = kVideoMaxFrameTokens;
    int64_t video_max_frames = kVideoMaxFrames;
    double video_fps = kVideoFps;
    float norm_eps = kVisionNormEps;
    float rope_theta = kRopeTheta;

    int64_t head_dim() const { return heads > 0 ? width / heads : 0; }
    ProjectorShape projector() const {
        return {{width * merge * merge, projector_hidden},
                {projector_hidden, projector_hidden},
                {projector_hidden, text_width}};
    }
};

/// Read and validate the muse-glimmer-1.5 metadata and directory shapes.  This does not read tensor payloads, so it
/// also works on a header-only download.  Other projector types are rejected rather than silently using 1.5 rules.
VisionSpec read_vision_spec(const strata::GgufFile& file);

struct F32Linear {
    Bf16Linear weight;
    const float* bias = nullptr;
    int64_t bias_size = 0;
};

struct LayerNormView {
    F32TensorView weight;
    F32TensorView bias;
};

struct VisionLayerView {
    LayerNormView ln1;
    LayerNormView ln2;
    F32Linear q;
    F32Linear k;
    F32Linear v;
    F32Linear out;
    F32Linear ffn_up;
    F32Linear ffn_down;
};

/// Non-owning views into an mmproj GGUF.  The file must remain open and alive while these views are used.
struct VisionWeights {
    VisionSpec spec;
    TemporalPatchWeights patch;
    F32TensorView position;
    LayerNormView pre_ln;
    LayerNormView post_ln;
    std::vector<VisionLayerView> layers;
    ProjectorWeights projector;
};

/// Load every tensor used by the complete encoder and projector, checking names, dtypes, ranks and shapes.
VisionWeights read_vision_weights(const strata::GgufFile& file, const VisionSpec& spec);
VisionWeights read_vision_weights(const strata::GgufFile& file);

/// Patchify one planar RGB image in raster patch order, with channel/y/x innermost.  The result is [patches][inner]
/// for one temporal slab; apply_temporal_patch combines two such inputs as W0*x0 + W1*x1.
std::vector<float> patchify_rgb(const PreprocessedImage& image, int64_t patch);

/// Resample the learned [source_side * source_side][width] table to a raster [grid_h][grid_w] grid using the 1.5 ij
/// convention: half-pixel centers, align_corners=false, bilinear taps, and zero weight for out-of-range taps.
std::vector<float> resample_position_embeddings(const F32TensorView& table, int64_t source_side, int64_t grid_w,
                                                int64_t grid_h);

/// Average contiguous factor x factor blocks of a raster [grid_h][grid_w][channels] tensor.
std::vector<float> average_pool_rows(const float* x, int64_t grid_w, int64_t grid_h, int64_t channels,
                                     int64_t factor);

/// Pixel-shuffled encoder output before the three-linear projector.  output_w/output_h include both the optional
/// video pool and the spatial merge, and rows is [output_tokens][width * merge * merge].
struct VisionEncoding {
    std::vector<float> rows;
    int64_t output_tokens = 0;
    int64_t output_w = 0;
    int64_t output_h = 0;
    int64_t width = 0;
};

/// Complete host FP32 reference encoder for one temporal pair.  pool_factor=1 is the image path; the pinned 1.5
/// video path uses spec.video_pool_factor (2), followed by the ordinary merge=2 pixel shuffle.  Attention is
/// segmented to this pair only, including global layers.  The returned rows are not projector output and not normed.
VisionEncoding encode_pair_host(const PreprocessedImage& first, const PreprocessedImage& second,
                                const VisionWeights& weights, int64_t pool_factor = 1);

/// An image duplicates the same rows into both temporal slots and always uses pool_factor=1.
VisionEncoding encode_image_host(const PreprocessedImage& image, const VisionWeights& weights);

}  // namespace strata::core::glimmer
