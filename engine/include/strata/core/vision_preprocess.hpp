// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vision_preprocess.hpp - shared image sizing, Pillow-bicubic canvas preprocessing, and SVE1
// embedding file writer shared by xestrata-vision and the engines' in-process Dynamic Vision Loan path.
#pragma once

#include "strata/core/vision.hpp"
#include "strata/image/img_crop.hpp"
#include "strata/image/pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core::vision_prep {

struct Size {
    int64_t w = 0;
    int64_t h = 0;
};

/// Dynamic aspect-preserving grid size aligned to `align = patch * merge`, clamped to `[min_tokens, max_tokens]`.
inline Size reader_size(int64_t width, int64_t height, int64_t align, int64_t min_tokens, int64_t max_tokens) {
    const int64_t patch_area = align * align;
    const int64_t min_pixels = std::max<int64_t>(0, min_tokens) * patch_area;
    const int64_t max_pixels = std::max<int64_t>(0, max_tokens) * patch_area;
    auto round_by = [align](double x) { return (int64_t) std::llround(x / (double) align) * align; };
    auto ceil_by = [align](double x) { return (int64_t) std::ceil(x / (double) align) * align; };
    auto floor_by = [align](double x) { return (int64_t) std::floor(x / (double) align) * align; };
    int64_t w = std::max<int64_t>(align, round_by((double) width));
    int64_t h = std::max<int64_t>(align, round_by((double) height));
    if (max_pixels > 0 && h * w > max_pixels) {
        const double beta = std::sqrt((double) height * (double) width / (double) max_pixels);
        h = std::max<int64_t>(align, floor_by((double) height / beta));
        w = std::max<int64_t>(align, floor_by((double) width / beta));
    } else if (min_pixels > 0 && h * w < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        h = ceil_by((double) height * beta);
        w = ceil_by((double) width * beta);
    }
    return {w, h};
}

/// Scales RGBA8 to fit `size` with Pillow bicubic, centers on a black canvas, and returns planar RGB float in [-1, 1].
inline std::vector<float> picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height,
                                         const Size& size) {
    const float scale = std::min((float) size.w / (float) width, (float) size.h / (float) height);
    const int64_t new_w = std::min<int64_t>((int64_t) std::ceil((float) width * scale), size.w);
    const int64_t new_h = std::min<int64_t>((int64_t) std::ceil((float) height * scale), size.h);
    const strata::image::QiRef src{rgba, width, height};
    const strata::image::QiRef at =
        strata::image::pillow_resize(src, new_w, new_h, strata::image::Filter::bicubic);
    std::vector<uint8_t> canvas((size_t) (size.w * size.h * 4), 0);
    for (size_t i = 3; i < canvas.size(); i += 4) canvas[i] = 255;
    const int64_t ox = (size.w - new_w) / 2;
    const int64_t oy = (size.h - new_h) / 2;
    for (int64_t y = 0; y < new_h; ++y)
        std::memcpy(canvas.data() + (size_t) ((y + oy) * size.w + ox) * 4,
                    at.rgba.data() + (size_t) (y * new_w) * 4, (size_t) new_w * 4);
    const size_t plane = (size_t) (size.w * size.h);
    std::vector<float> out(plane * 3);
    for (size_t i = 0; i < plane; ++i) {
        out[i] = (float) canvas[i * 4] * (2.f / 255.f) - 1.f;
        out[plane + i] = (float) canvas[i * 4 + 1] * (2.f / 255.f) - 1.f;
        out[2 * plane + i] = (float) canvas[i * 4 + 2] * (2.f / 255.f) - 1.f;
    }
    return out;
}

/// The largest merged-cell budget of a Pixtral image at its metadata longest edge (row breaks are not counted).
inline int64_t pixtral_max_tokens(int64_t patch, int64_t merge, int64_t longest_edge) {
    const int64_t align = patch * merge;
    const int64_t side = (longest_edge + align - 1) / align;
    return side * side;
}

/// Pixtral/Mistral3 sizing: round-half-even longest-edge reduction, ceiling alignment to patch * merge, then the
/// optional cell budgets. The default budget is the sidecar's own longest-edge grid, not an unlimited reader_size.
inline Size pixtral_size(int64_t width, int64_t height, int64_t patch, int64_t merge, int64_t longest_edge,
                         int64_t min_tokens, int64_t max_tokens) {
    const int64_t align = patch * merge;
    if (width <= 0 || height <= 0 || align <= 0 || longest_edge <= 0) return {0, 0};
    if (max_tokens <= 0) max_tokens = pixtral_max_tokens(patch, merge, longest_edge);
    const double ratio = std::max((double) height / (double) longest_edge, (double) width / (double) longest_edge);
    int64_t w = width, h = height;
    if (ratio > 1.0) {
        w = std::max<int64_t>(1, (int64_t) std::nearbyint((double) width / ratio));
        h = std::max<int64_t>(1, (int64_t) std::nearbyint((double) height / ratio));
    }
    int64_t w_bar = ((w - 1) / align + 1) * align;
    int64_t h_bar = ((h - 1) / align + 1) * align;
    const int64_t min_pixels = std::max<int64_t>(0, min_tokens) * align * align;
    const int64_t max_pixels = std::max<int64_t>(0, max_tokens) * align * align;
    auto ceil_by = [align](float x) { return (int64_t) std::ceil(x / (float) align) * align; };
    auto floor_by = [align](float x) { return (int64_t) std::floor(x / (float) align) * align; };
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const float beta = std::sqrt((float) h * (float) w / (float) max_pixels);
        h_bar = std::max(align, floor_by((float) h / beta));
        w_bar = std::max(align, floor_by((float) w / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
        const float beta = std::sqrt((float) min_pixels / ((float) h * (float) w));
        h_bar = ceil_by((float) h * beta);
        w_bar = ceil_by((float) w * beta);
    }
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        int64_t& long_edge = w_bar > h_bar ? w_bar : h_bar;
        const int64_t short_edge = w_bar > h_bar ? h_bar : w_bar;
        long_edge = std::max(align, max_pixels / short_edge / align * align);
    }
    return {w_bar, h_bar};
}

/// RGBA8 over white -> direct float32 OpenCV INTER_CUBIC (a = -0.75, four taps, no clipping) -> planar RGB normalized
/// with the mmproj's mean and standard deviation. This is deliberately not the Qwen Pillow/black-canvas path above.
inline std::vector<float> pixtral_picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height,
                                                 const Size& size, const std::array<float, 3>& mean,
                                                 const std::array<float, 3>& std) {
    if (width <= 0 || height <= 0 || size.w <= 0 || size.h <= 0 ||
        rgba.size() != (size_t) (width * height * 4))
        throw std::invalid_argument("vision: invalid Pixtral input image");
    std::vector<uint8_t> rgb((size_t) (width * height * 3));
    for (size_t i = 0; i < (size_t) (width * height); ++i) {
        const uint32_t a = rgba[i * 4 + 3];
        for (size_t c = 0; c < 3; ++c) {
            const uint32_t v = rgba[i * 4 + c];
            rgb[i * 3 + c] = (uint8_t) ((v * a + 255u * (255u - a) + 127u) / 255u);
        }
    }
    struct Filter {
        int idx[4];
        float w[4];
    };
    auto filters = [](int in, int out) {
        std::vector<Filter> result(out);
        const double scale = double(in) / out;
        constexpr float a = -0.75f;
        for (int i = 0; i < out; ++i) {
            const float pos = (i + 0.5) * scale - 0.5;
            const int base = (int) std::floor(pos);
            const float x = pos - base;
            const float y = 1.0f - x;
            auto& f = result[i];
            for (int j = 0; j < 4; ++j) f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
            f.w[0] = a * x * y * y;
            f.w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
            f.w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
            f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };
    const bool same = size.w == width && size.h == height;
    const auto cols = same ? std::vector<Filter>() : filters((int) width, (int) size.w);
    const auto rows = same ? std::vector<Filter>() : filters((int) height, (int) size.h);
    const size_t plane = (size_t) (size.w * size.h);
    std::vector<float> out(plane * 3);
    for (int64_t y = 0; y < size.h; ++y)
        for (int64_t x = 0; x < size.w; ++x) {
            float value[3] = {};
            if (same) {
                const size_t i = (size_t) (y * width + x);
                for (size_t c = 0; c < 3; ++c) value[c] = rgb[i * 3 + c];
            } else {
                const Filter& row = rows[(size_t) y];
                const Filter& col = cols[(size_t) x];
                for (int j = 0; j < 4; ++j)
                    for (int i = 0; i < 4; ++i) {
                        const size_t p = ((size_t) row.idx[j] * width + col.idx[i]) * 3;
                        const float w = col.w[i] * row.w[j];
                        for (size_t c = 0; c < 3; ++c) value[c] += rgb[p + c] * w;
                    }
            }
            const size_t dst = (size_t) (y * size.w + x);
            for (size_t c = 0; c < 3; ++c)
                out[c * plane + dst] = (value[c] / 255.0f - mean[c]) / std[c];
        }
    return out;
}

/// DeepSeek-V4.1 LLM token count for a merged grid (reading order: START + (row + NEWLINE) * h + END).
inline int64_t ds41_num_image_tokens(int64_t n_llm_h, int64_t n_llm_w) {
    return n_llm_h * (n_llm_w + 1) + 2;
}

/// DeepSeek-V4.1 resize plan (port of inference/image_processor.py plan_image_grid / safe_resize / solve_resize_ratio).
/// Returns pixel dimensions (multiples of `patch`, not necessarily `patch * merge`) whose token block fits `max_tokens`.
inline Size ds41_size(int64_t width, int64_t height, int64_t patch, int64_t merge, int64_t min_pixels,
                      int64_t max_tokens) {
    if (width <= 0 || height <= 0 || patch <= 0 || merge <= 0) return {0, 0};
    int64_t w = width, h = height;
    if (min_pixels > 0 && w * h > 0 && w * h < min_pixels) {
        const double ratio = std::sqrt((double) min_pixels / ((double) w * (double) h));
        w = std::max<int64_t>(1, (int64_t) ((double) w * ratio));
        h = std::max<int64_t>(1, (int64_t) ((double) h * ratio));
    }
    int64_t best_w = ((w + patch - 1) / patch) * patch;
    int64_t best_h = ((h + patch - 1) / patch) * patch;
    auto llm_grid = [&](int64_t bh, int64_t bw) -> std::pair<int64_t, int64_t> {
        const int64_t ph = bh / patch, pw = bw / patch;
        return {(ph + merge - 1) / merge, (pw + merge - 1) / merge};
    };
    const auto [lh0, lw0] = llm_grid(best_h, best_w);
    if (max_tokens > 0 && ds41_num_image_tokens(lh0, lw0) > max_tokens) {
        const int64_t cap = std::max<int64_t>(4, max_tokens);
        const double r = (double) h / (double) w;
        const double max_w_f = std::sqrt((double) (cap - 2) / r + 0.25) - 0.5;
        const double max_h_f = max_w_f * r;
        const int64_t cell = patch * merge;
        if (max_w_f < 1.0) {
            best_h = std::max<int64_t>(1, (cap - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = std::max<int64_t>(1, cap - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * (double) cell / (double) w,
                                         std::floor(max_h_f) * (double) cell / (double) h);
            best_h = std::max<int64_t>(patch, (int64_t) std::floor((double) h * beta / (double) patch) * patch);
            best_w = std::max<int64_t>(patch, (int64_t) std::floor((double) w * beta / (double) patch) * patch);
        }
    }
    return {best_w, best_h};
}

/// DeepSeek-V4.1 preprocessing: ImageOps.pad(RGB, (size.w, size.h), color=(127, 127, 127)) with Pillow bicubic, then
/// planar RGB normalized as (x / 255 - 0.5) / 0.5 = x * (2 / 255) - 1.
inline std::vector<float> ds41_picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height,
                                              const Size& size) {
    if (width <= 0 || height <= 0 || size.w <= 0 || size.h <= 0 || rgba.size() != (size_t) (width * height * 4))
        throw std::invalid_argument("vision: invalid DeepSeek-V4.1 input image");
    const double scale = std::min((double) size.w / (double) width, (double) size.h / (double) height);
    const int64_t new_w = std::clamp<int64_t>((int64_t) std::llround((double) width * scale), 1, size.w);
    const int64_t new_h = std::clamp<int64_t>((int64_t) std::llround((double) height * scale), 1, size.h);
    const strata::image::QiRef src{rgba, width, height};
    const strata::image::QiRef at =
        strata::image::pillow_resize(src, new_w, new_h, strata::image::Filter::bicubic);
    std::vector<uint8_t> canvas((size_t) (size.w * size.h * 4), 127);
    for (size_t i = 3; i < canvas.size(); i += 4) canvas[i] = 255;
    const int64_t ox = (size.w - new_w) / 2;
    const int64_t oy = (size.h - new_h) / 2;
    for (int64_t y = 0; y < new_h; ++y)
        std::memcpy(canvas.data() + (size_t) ((y + oy) * size.w + ox) * 4,
                    at.rgba.data() + (size_t) (y * new_w) * 4, (size_t) new_w * 4);
    const size_t plane = (size_t) (size.w * size.h);
    std::vector<float> out(plane * 3);
    for (size_t i = 0; i < plane; ++i) {
        out[i] = (float) canvas[i * 4] * (2.f / 255.f) - 1.f;
        out[plane + i] = (float) canvas[i * 4 + 1] * (2.f / 255.f) - 1.f;
        out[2 * plane + i] = (float) canvas[i * 4 + 2] * (2.f / 255.f) - 1.f;
    }
    return out;
}

/// Counts non-finite (NaN or Inf) elements in `out.main` and any `out.deepstack` blocks.
inline size_t count_nonfinite_embeddings(const VisionOut& out) {
    size_t bad = 0;
    for (float v : out.main)
        if (!std::isfinite(v)) ++bad;
    for (const auto& ds : out.deepstack)
        for (float v : ds)
            if (!std::isfinite(v)) ++bad;
    return bad;
}

/// Writes one SVE1 record (`{0x31455653, n, nx, ny, dim}` + `n * dim` float32) to `out_path`.
inline bool write_sve1_file(const std::string& out_path, const VisionOut& out, std::string& err) {
    if (const size_t bad = count_nonfinite_embeddings(out); bad != 0) {
        err = "vision encoder produced " + std::to_string(bad) + " non-finite embedding value(s)";
        return false;
    }
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
    if (f == nullptr) {
        err = "cannot write " + out_path;
        return false;
    }
    const int32_t hdr[5] = {0x31455653, (int32_t) out.rows, (int32_t) out.grid_w, (int32_t) out.grid_h,
                            (int32_t) out.dim};
    const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                    std::fwrite(out.main.data(), sizeof(float) * (size_t) out.dim, (size_t) out.rows, f) ==
                        (size_t) out.rows;
    std::fclose(f);
    if (!ok) {
        err = "short write to " + out_path;
        return false;
    }
    return true;
}

}  // namespace strata::core::vision_prep
