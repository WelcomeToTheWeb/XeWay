// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vision_glimmer.cpp - see include/strata/core/vision_glimmer.hpp.

#include "strata/core/vision_glimmer.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/image/image_preprocess.hpp"
#include "strata/image/qi_gguf.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace strata::core::glimmer {

namespace {

using strata::kernels::f32_from_bf16;

void positive(int64_t value, const char* what) {
    if (value <= 0) throw std::invalid_argument(std::string("glimmer: ") + what + " must be positive");
}

size_t product(int64_t a, int64_t b, const char* what) {
    if (a < 0 || b < 0) throw std::invalid_argument(std::string("glimmer: negative ") + what);
    const uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
    if (ua != 0 && ub > std::numeric_limits<uint64_t>::max() / ua)
        throw std::overflow_error(std::string("glimmer: ") + what + " overflows");
    const uint64_t value = ua * ub;
    if (value > std::numeric_limits<size_t>::max()) throw std::overflow_error(std::string("glimmer: ") + what + " is too large");
    return static_cast<size_t>(value);
}

int64_t integer_product(int64_t a, int64_t b, const char* what) {
    const size_t value = product(a, b, what);
    if (value > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        throw std::overflow_error(std::string("glimmer: ") + what + " overflows int64");
    return static_cast<int64_t>(value);
}

size_t product3(int64_t a, int64_t b, int64_t c, const char* what) {
    return product(integer_product(a, b, what), c, what);
}

float negative_infinity() { return -std::numeric_limits<float>::infinity(); }

int64_t round_half_even_positive(double value) {
    const double lower = std::floor(value);
    if (!std::isfinite(value) || value < 0.0 ||
        lower >= static_cast<double>(std::numeric_limits<int64_t>::max()))
        throw std::overflow_error("glimmer: rounded grid dimension exceeds int64");
    const double fraction = value - lower;
    const int64_t base = static_cast<int64_t>(lower);
    if (fraction > 0.5 || (fraction == 0.5 && base % 2 != 0)) return base + 1;
    return base;
}

void check_token_array(const std::vector<int32_t>& values, int64_t tokens, const char* what) {
    if (static_cast<int64_t>(values.size()) != tokens)
        throw std::invalid_argument(std::string("glimmer: ") + what + " has the wrong length");
}

}  // namespace

Size solve_grid(int64_t image_w, int64_t image_h, int64_t patch_hw, int64_t max_tokens) {
    positive(image_w, "image width");
    positive(image_h, "image height");
    positive(patch_hw, "patch_hw");
    positive(max_tokens, "max_tokens");

    double i_nph = static_cast<double>(image_h) / static_cast<double>(patch_hw);
    double i_npw = static_cast<double>(image_w) / static_cast<double>(patch_hw);
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int64_t hs[2] = {static_cast<int64_t>(std::floor(i_nph)), static_cast<int64_t>(std::ceil(i_nph))};
    const int64_t ws[2] = {static_cast<int64_t>(std::floor(i_npw)), static_cast<int64_t>(std::ceil(i_npw))};
    const double target_ar = static_cast<double>(image_h) / static_cast<double>(image_w);
    int64_t best_nph = -1, best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int64_t nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph > max_tokens / npw) continue;
            const double d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int64_t n_tokens = nph * npw;
            const int64_t best_n_tokens = best_nph < 0 ? 0 : best_nph * best_npw;
            // Deterministic larger-grid tie break; HF's set iteration order is interpreter-dependent.
            if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {
        // This is the reference's fallback for an extreme aspect ratio.  make_grid exposes when it exceeds the cap.
        best_nph = std::max<int64_t>(1, round_half_even_positive(i_nph));
        best_npw = std::max<int64_t>(1, round_half_even_positive(i_npw));
    }
    return {integer_product(best_npw, patch_hw, "grid width"),
            integer_product(best_nph, patch_hw, "grid height")};
}

Grid make_grid(int64_t image_w, int64_t image_h, int64_t patch, int64_t merge, int64_t max_output_tokens) {
    positive(patch, "patch");
    positive(merge, "merge");
    positive(max_output_tokens, "max_output_tokens");
    const int64_t patch_hw = integer_product(patch, merge, "patch_hw");
    const Size size = solve_grid(image_w, image_h, patch_hw, max_output_tokens);
    Grid out;
    out.pixel_w = size.w;
    out.pixel_h = size.h;
    out.patch_w = size.w / patch;
    out.patch_h = size.h / patch;
    out.output_w = size.w / patch_hw;
    out.output_h = size.h / patch_hw;
    out.max_output_tokens = max_output_tokens;
    return out;
}

HostInputs make_host_inputs(int64_t grid_w, int64_t grid_h, int64_t window, int64_t merge, bool with_mask) {
    positive(grid_w, "grid_w");
    positive(grid_h, "grid_h");
    positive(window, "window");
    positive(merge, "merge");
    if (grid_w % merge != 0 || grid_h % merge != 0)
        throw std::invalid_argument("glimmer: grid sides must be divisible by merge");
    const int64_t tokens = integer_product(grid_w, grid_h, "token count");
    if (tokens > std::numeric_limits<int32_t>::max()) throw std::overflow_error("glimmer: token index exceeds int32");

    HostInputs out;
    out.grid_w = grid_w;
    out.grid_h = grid_h;
    out.window = window;
    out.merge = merge;
    out.sp_perm.reserve(static_cast<size_t>(tokens));
    out.window_of.reserve(static_cast<size_t>(tokens));
    const int64_t nwin_h = (grid_h + window - 1) / window;
    const int64_t nwin_w = (grid_w + window - 1) / window;
    for (int64_t wy = 0; wy < nwin_h; ++wy) {
        for (int64_t wx = 0; wx < nwin_w; ++wx) {
            Window current{static_cast<int64_t>(out.sp_perm.size()), 0};
            const int32_t window_index = static_cast<int32_t>(out.windows.size());
            for (int64_t hh = 0; hh < window; ++hh) {
                for (int64_t ww = 0; ww < window; ++ww) {
                    const int64_t gy = wy * window + hh;
                    const int64_t gx = wx * window + ww;
                    if (gy >= grid_h || gx >= grid_w) continue;
                    out.sp_perm.push_back(static_cast<int32_t>(gy * grid_w + gx));
                    out.window_of.push_back(window_index);
                    ++current.length;
                }
            }
            if (current.length > 0) out.windows.push_back(current);
        }
    }

    out.pos_w.resize(static_cast<size_t>(tokens));
    out.pos_h.resize(static_cast<size_t>(tokens));
    out.inv_perm.resize(static_cast<size_t>(tokens));
    out.rope_yx.resize(static_cast<size_t>(2 * tokens));
    for (int64_t i = 0; i < tokens; ++i) {
        const int64_t original = out.sp_perm[static_cast<size_t>(i)];
        out.pos_w[static_cast<size_t>(i)] = static_cast<int32_t>(original % grid_w + 1);
        out.pos_h[static_cast<size_t>(i)] = static_cast<int32_t>(original / grid_w + 1);
        out.inv_perm[static_cast<size_t>(original)] = static_cast<int32_t>(i);
        out.rope_yx[static_cast<size_t>(2 * i)] = out.pos_w[static_cast<size_t>(i)];
        out.rope_yx[static_cast<size_t>(2 * i + 1)] = out.pos_h[static_cast<size_t>(i)];
    }

    out.ds_perm.reserve(static_cast<size_t>(tokens));
    for (int64_t oy = 0; oy < grid_h / merge; ++oy)
        for (int64_t ox = 0; ox < grid_w / merge; ++ox)
            for (int64_t ry = 0; ry < merge; ++ry)
                for (int64_t rx = 0; rx < merge; ++rx)
                    out.ds_perm.push_back(static_cast<int32_t>((oy * merge + ry) * grid_w + ox * merge + rx));

    if (with_mask) {
        out.sp_mask.assign(product(tokens, tokens, "sparse mask"), negative_infinity());
        for (const Window& w : out.windows)
            for (int64_t a = 0; a < w.length; ++a)
                for (int64_t b = 0; b < w.length; ++b)
                    out.sp_mask[static_cast<size_t>((w.offset + a) * tokens + w.offset + b)] = 0.0f;
    }
    return out;
}

bool is_global_layer(int64_t layer, int64_t n_layers, int64_t sparse_factor) {
    positive(n_layers, "n_layers");
    positive(sparse_factor, "sparse_factor");
    if (layer < 0 || layer >= n_layers) throw std::invalid_argument("glimmer: layer is out of range");
    return layer == n_layers - 1 || (layer + 1) % sparse_factor == 0;
}

Dispatch window_dispatch(const HostInputs& inputs, bool global) {
    if (global) return Dispatch::global;
    if (inputs.windows.empty()) throw std::invalid_argument("glimmer: sparse attention needs windows");
    const int64_t length = inputs.windows.front().length;
    for (const Window& w : inputs.windows)
        if (w.length != length) return Dispatch::per_window;
    return Dispatch::batched;
}

std::vector<LayerPlan> make_layer_plan(const HostInputs& inputs, int64_t n_layers, int64_t sparse_factor) {
    positive(n_layers, "n_layers");
    positive(sparse_factor, "sparse_factor");
    std::vector<LayerPlan> out;
    out.reserve(static_cast<size_t>(n_layers));
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const bool global = is_global_layer(layer, n_layers, sparse_factor);
        out.push_back({layer, global, window_dispatch(inputs, global)});
    }
    return out;
}

RopeTable make_rope_table(const HostInputs& inputs, int64_t head_dim, float theta) {
    positive(head_dim, "head_dim");
    if (head_dim % 4 != 0) throw std::invalid_argument("glimmer: head_dim must be divisible by 4");
    if (!(theta > 0.0f) || !std::isfinite(theta)) throw std::invalid_argument("glimmer: theta must be finite and positive");
    const int64_t tokens = inputs.tokens();
    check_token_array(inputs.pos_w, tokens, "pos_w");
    check_token_array(inputs.pos_h, tokens, "pos_h");
    const int64_t half = head_dim / 2, quarter = head_dim / 4;
    RopeTable out;
    out.stride = half;
    out.cos.resize(product(tokens, half, "RoPE cosine table"));
    out.sin.resize(product(tokens, half, "RoPE sine table"));
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t j = 0; j < half; ++j) {
            const bool width = j < quarter;
            const int64_t f = width ? j : j - quarter;
            const float pos = static_cast<float>(width ? inputs.pos_w[static_cast<size_t>(t)]
                                                       : inputs.pos_h[static_cast<size_t>(t)]);
            const float angle = pos * std::pow(theta, -static_cast<float>(2 * f) / (0.5f * static_cast<float>(head_dim)));
            out.cos[static_cast<size_t>(t * half + j)] = std::cos(angle);
            out.sin[static_cast<size_t>(t * half + j)] = std::sin(angle);
        }
    }
    return out;
}

void apply_rope_qkv(const float* qkv, int64_t tokens, int64_t heads, int64_t head_dim, const RopeTable& rope,
                    float q_scale, float* q, float* k, float* v) {
    if (tokens < 0) throw std::invalid_argument("glimmer: negative token count");
    positive(heads, "heads");
    positive(head_dim, "head_dim");
    if (head_dim % 4 != 0) throw std::invalid_argument("glimmer: head_dim must be divisible by 4");
    if (tokens == 0) return;
    if (qkv == nullptr || q == nullptr || k == nullptr || v == nullptr)
        throw std::invalid_argument("glimmer: null QKV buffer");
    const int64_t channels = integer_product(heads, head_dim, "attention width");
    if (rope.stride != head_dim / 2 || rope.cos.size() < product(tokens, rope.stride, "RoPE cosine table") ||
        rope.sin.size() < product(tokens, rope.stride, "RoPE sine table"))
        throw std::invalid_argument("glimmer: RoPE table does not match QKV");
    const int64_t half = head_dim / 2;
    for (int64_t t = 0; t < tokens; ++t) {
        for (int64_t h = 0; h < heads; ++h) {
            const float* qi = qkv + t * 3 * channels + h * head_dim;
            const float* ki = qi + channels;
            const float* vi = ki + channels;
            float* qo = q + (t * heads + h) * head_dim;
            float* ko = k + (t * heads + h) * head_dim;
            float* vo = v + (t * heads + h) * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) vo[d] = vi[d];
            for (int64_t j = 0; j < half; ++j) {
                const int64_t i0 = 2 * j, i1 = i0 + 1;
                const float c = rope.cos[static_cast<size_t>(t * rope.stride + j)];
                const float s = rope.sin[static_cast<size_t>(t * rope.stride + j)];
                const float qa = qi[i0], qb = qi[i1], ka = ki[i0], kb = ki[i1];
                qo[i0] = (qa * c - qb * s) * q_scale;
                qo[i0 + 1] = (qa * s + qb * c) * q_scale;
                ko[i0] = ka * c - kb * s;
                ko[i0 + 1] = ka * s + kb * c;
            }
        }
    }
}

void host_attention(const float* q, const float* k, const float* v, int64_t tokens, int64_t heads, int64_t head_dim,
                    const HostInputs& inputs, bool global, float* out) {
    if (tokens < 0 || inputs.tokens() != tokens) throw std::invalid_argument("glimmer: attention token mismatch");
    positive(heads, "heads");
    positive(head_dim, "head_dim");
    if (tokens == 0) return;
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr)
        throw std::invalid_argument("glimmer: null attention buffer");
    const size_t mask_elements = product(tokens, tokens, "sparse mask");
    if (!inputs.sp_mask.empty() && inputs.sp_mask.size() != mask_elements)
        throw std::invalid_argument("glimmer: sparse mask has the wrong size");
    if (!global && inputs.sp_mask.empty()) {
        check_token_array(inputs.window_of, tokens, "window_of");
        if (inputs.windows.empty()) throw std::invalid_argument("glimmer: sparse attention needs windows");
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<int64_t> keys;
    std::vector<float> scores;
    keys.reserve(static_cast<size_t>(tokens));
    scores.reserve(static_cast<size_t>(tokens));
    for (int64_t t = 0; t < tokens; ++t) {
        int64_t window_offset = 0, window_length = 0;
        if (!global && inputs.sp_mask.empty()) {
            const int32_t wi = inputs.window_of[static_cast<size_t>(t)];
            if (wi < 0 || static_cast<size_t>(wi) >= inputs.windows.size())
                throw std::invalid_argument("glimmer: invalid window index");
            window_offset = inputs.windows[static_cast<size_t>(wi)].offset;
            window_length = inputs.windows[static_cast<size_t>(wi)].length;
        }
        for (int64_t h = 0; h < heads; ++h) {
            keys.clear();
            scores.clear();
            for (int64_t s = 0; s < tokens; ++s) {
                float mask = 0.0f;
                if (!global) {
                    if (!inputs.sp_mask.empty()) {
                        mask = inputs.sp_mask[static_cast<size_t>(t * tokens + s)];
                        if (mask == negative_infinity()) continue;
                    } else if (s < window_offset || s >= window_offset + window_length) {
                        continue;
                    }
                }
                float score = 0.0f;
                for (int64_t d = 0; d < head_dim; ++d)
                    score += q[(t * heads + h) * head_dim + d] * k[(s * heads + h) * head_dim + d];
                keys.push_back(s);
                scores.push_back(score * inv_sqrt + mask);
            }
            if (keys.empty()) throw std::runtime_error("glimmer: attention row has no keys");
            const float maximum = *std::max_element(scores.begin(), scores.end());
            float sum = 0.0f;
            for (float& score : scores) {
                score = std::exp(score - maximum);
                sum += score;
            }
            if (!(sum > 0.0f) || !std::isfinite(sum)) throw std::runtime_error("glimmer: invalid attention softmax");
            for (int64_t d = 0; d < head_dim; ++d) {
                float value = 0.0f;
                for (size_t i = 0; i < keys.size(); ++i)
                    value += scores[i] * v[(keys[i] * heads + h) * head_dim + d];
                out[(t * heads + h) * head_dim + d] = value / sum;
            }
        }
    }
}

std::vector<float> gather_rows(const float* x, int64_t rows, int64_t channels, const std::vector<int32_t>& permutation) {
    if (rows < 0) throw std::invalid_argument("glimmer: negative row count");
    positive(channels, "channels");
    const size_t row_width = static_cast<size_t>(channels);
    if (static_cast<int64_t>(permutation.size()) != rows)
        throw std::invalid_argument("glimmer: permutation has the wrong length");
    if (rows > 0 && x == nullptr) throw std::invalid_argument("glimmer: null row buffer");
    std::vector<float> out(product(rows, channels, "gathered rows"));
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t source = permutation[static_cast<size_t>(r)];
        if (source < 0 || source >= rows) throw std::out_of_range("glimmer: permutation index is out of range");
        std::copy_n(x + static_cast<size_t>(source) * row_width, row_width,
                    out.data() + static_cast<size_t>(r) * row_width);
    }
    return out;
}

std::vector<float> pixel_shuffle(const float* x, int64_t channels, const HostInputs& inputs) {
    positive(channels, "channels");
    const size_t channel_count = static_cast<size_t>(channels);
    positive(inputs.merge, "merge");
    const int64_t tokens = inputs.tokens();
    check_token_array(inputs.ds_perm, tokens, "ds_perm");
    const int64_t neighbors = integer_product(inputs.merge, inputs.merge, "pixel-shuffle neighbors");
    if (tokens % neighbors != 0) throw std::invalid_argument("glimmer: pixel shuffle has an incomplete neighborhood");
    if (tokens > 0 && x == nullptr) throw std::invalid_argument("glimmer: null pixel-shuffle input");
    const int64_t output_rows = tokens / neighbors;
    const int64_t output_channels = integer_product(channels, neighbors, "pixel-shuffle width");
    std::vector<float> out(product(output_rows, output_channels, "pixel-shuffle output"));
    for (int64_t o = 0; o < output_rows; ++o) {
        for (int64_t s = 0; s < neighbors; ++s) {
            const int32_t source = inputs.ds_perm[static_cast<size_t>(o * neighbors + s)];
            if (source < 0 || source >= tokens) throw std::out_of_range("glimmer: ds_perm index is out of range");
            for (int64_t c = 0; c < channels; ++c)
                out[static_cast<size_t>(o * output_channels + c * neighbors + s)] =
                    x[static_cast<size_t>(source) * channel_count + static_cast<size_t>(c)];
        }
    }
    return out;
}

ProjectorShape projector_shape(int64_t vit_width, int64_t merge, int64_t text_width) {
    positive(vit_width, "vit_width");
    positive(merge, "merge");
    positive(text_width, "text_width");
    const int64_t input = integer_product(vit_width, integer_product(merge, merge, "merge squared"), "projector input");
    return {{input, kProjectorHidden}, {kProjectorHidden, kProjectorHidden}, {kProjectorHidden, text_width}};
}

bool valid_projector_shape(const ProjectorShape& shape, std::string* err) {
    auto fail = [&](const char* message) {
        if (err != nullptr) *err = message;
        return false;
    };
    if (shape.fc1.in <= 0 || shape.fc1.out <= 0 || shape.fc2.in <= 0 || shape.fc2.out <= 0 || shape.fc3.in <= 0 ||
        shape.fc3.out <= 0)
        return fail("glimmer: projector dimensions must be positive");
    if (shape.fc1.out != shape.fc2.in || shape.fc2.out != shape.fc3.in)
        return fail("glimmer: projector linear shapes do not chain");
    if (err != nullptr) err->clear();
    return true;
}

bool is_glimmer_projector_shape(const ProjectorShape& shape) {
    return shape.fc1.in == kProjectorInput && shape.fc1.out == kProjectorHidden && shape.fc2.in == kProjectorHidden &&
           shape.fc2.out == kProjectorHidden && shape.fc3.in == kProjectorHidden && shape.fc3.out == kProjectorOutput;
}

Bf16TensorView read_bf16_tensor(const strata::GgufFile& file, const std::string& name) {
    const strata::TensorInfo* tensor = strata::image::find_checked(file, name);
    if (tensor == nullptr) throw std::invalid_argument("glimmer: missing mmproj tensor " + name);
    if (tensor->type != 30) throw std::invalid_argument("glimmer: mmproj tensor " + name + " is not BF16");
    Bf16TensorView out;
    out.data = reinterpret_cast<const uint16_t*>(file.tensor_data(*tensor));
    out.shape.reserve(tensor->shape.size());
    for (const uint64_t dimension : tensor->shape) {
        if (dimension > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw std::overflow_error("glimmer: mmproj tensor dimension exceeds int64");
        out.shape.push_back(static_cast<int64_t>(dimension));
    }
    return out;
}

Bf16Linear read_bf16_linear(const strata::GgufFile& file, const std::string& name) {
    const Bf16TensorView view = read_bf16_tensor(file, name);
    if (view.shape.size() != 2) throw std::invalid_argument("glimmer: mmproj linear " + name + " is not rank 2");
    return {view.data, view.shape[0], view.shape[1]};
}

std::vector<float> project_raw(const float* x, int64_t rows, const ProjectorWeights& weights,
                               const ProjectorShape& shape) {
    std::string error;
    if (!valid_projector_shape(shape, &error)) throw std::invalid_argument(error);
    if (rows < 0) throw std::invalid_argument("glimmer: negative projector row count");
    const Bf16Linear* linear_weights[3] = {&weights.fc1, &weights.fc2, &weights.fc3};
    const LinearShape* linear_shapes[3] = {&shape.fc1, &shape.fc2, &shape.fc3};
    for (int i = 0; i < 3; ++i) {
        if (linear_weights[i]->weight == nullptr || linear_weights[i]->in != linear_shapes[i]->in ||
            linear_weights[i]->out != linear_shapes[i]->out)
            throw std::invalid_argument("glimmer: projector weight shape or pointer mismatch");
    }
    if (rows > 0 && x == nullptr) throw std::invalid_argument("glimmer: null projector input");
    std::vector<float> current;
    if (rows > 0) current.assign(x, x + product(rows, shape.fc1.in, "projector input"));
    auto linear = [&](const Bf16Linear& w, const LinearShape& s, const std::vector<float>& input) {
        std::vector<float> output(product(rows, s.out, "projector output"));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t o = 0; o < s.out; ++o) {
                float sum = 0.0f;
                for (int64_t i = 0; i < s.in; ++i)
                    sum += input[static_cast<size_t>(r * s.in + i)] *
                           f32_from_bf16(w.weight[static_cast<size_t>(o * s.in + i)]);
                output[static_cast<size_t>(r * s.out + o)] = sum;
            }
        }
        return output;
    };
    auto gelu = [](std::vector<float>& values) {
        for (float& value : values) value = 0.5f * value * (1.0f + std::erf(value * 0.70710678118654752f));
    };
    current = linear(weights.fc1, shape.fc1, current);
    gelu(current);
    current = linear(weights.fc2, shape.fc2, current);
    gelu(current);
    current = linear(weights.fc3, shape.fc3, current);
    return current;
}

std::vector<float> project(const float* x, int64_t rows, const ProjectorWeights& weights, const ProjectorShape& shape) {
    std::vector<float> current = project_raw(x, rows, weights, shape);
    for (int64_t r = 0; r < rows; ++r) {
        float mean_squared = 0.0f;
        for (int64_t o = 0; o < shape.fc3.out; ++o) {
            const float value = current[static_cast<size_t>(r * shape.fc3.out + o)];
            mean_squared += value * value;
        }
        mean_squared = mean_squared / static_cast<float>(shape.fc3.out) + kProjectorNormEps;
        const float scale = std::pow(mean_squared, -0.5f);
        for (int64_t o = 0; o < shape.fc3.out; ++o)
            current[static_cast<size_t>(r * shape.fc3.out + o)] *= scale;
    }
    return current;
}

F32TensorView read_f32_tensor(const strata::GgufFile& file, const std::string& name) {
    const strata::TensorInfo* tensor = strata::image::find_checked(file, name);
    if (tensor == nullptr) throw std::invalid_argument("glimmer: missing mmproj tensor " + name);
    if (tensor->type != 0) throw std::invalid_argument("glimmer: mmproj tensor " + name + " is not F32");
    F32TensorView out;
    out.data = reinterpret_cast<const float*>(file.tensor_data(*tensor));
    out.shape.reserve(tensor->shape.size());
    for (const uint64_t dimension : tensor->shape) {
        if (dimension > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw std::overflow_error("glimmer: mmproj tensor dimension exceeds int64");
        out.shape.push_back(static_cast<int64_t>(dimension));
    }
    return out;
}

TemporalPatchWeights read_temporal_patch_weights(const strata::GgufFile& file) {
    TemporalPatchWeights out;
    out.first = read_f32_tensor(file, "v.patch_embd.weight");
    out.second = read_f32_tensor(file, "v.patch_embd.weight.1");
    if (out.first.shape.size() != 4 || out.first.shape != out.second.shape)
        throw std::invalid_argument("glimmer: the two temporal patch matrices must have the same rank-4 shape");
    out.patch_w = out.first.shape[0];
    out.patch_h = out.first.shape[1];
    out.channels = out.first.shape[2];
    out.output = out.first.shape[3];
    positive(out.patch_w, "temporal patch width");
    positive(out.patch_h, "temporal patch height");
    positive(out.channels, "temporal patch channels");
    positive(out.output, "temporal patch output");
    out.inner = integer_product(out.patch_w, integer_product(out.patch_h, out.channels, "temporal patch input"),
                                "temporal patch input");
    return out;
}

std::vector<float> apply_temporal_patch(const float* x0, const float* x1, int64_t patches,
                                        const TemporalPatchWeights& weights) {
    if (patches < 0) throw std::invalid_argument("glimmer: negative temporal patch row count");
    positive(weights.inner, "temporal patch input");
    positive(weights.output, "temporal patch output");
    if (weights.first.data == nullptr || weights.second.data == nullptr)
        throw std::invalid_argument("glimmer: null temporal patch weight");
    if (weights.first.shape != weights.second.shape || weights.first.shape.size() != 4)
        throw std::invalid_argument("glimmer: temporal patch weight shape mismatch");
    const int64_t shape_inner = integer_product(weights.first.shape[0],
                                                integer_product(weights.first.shape[1], weights.first.shape[2],
                                                                "temporal patch input"),
                                                "temporal patch input");
    if (shape_inner != weights.inner || weights.first.shape[3] != weights.output)
        throw std::invalid_argument("glimmer: temporal patch weight shape mismatch");
    (void) integer_product(weights.output, weights.inner, "temporal patch weight");
    (void) integer_product(patches, weights.inner, "temporal patch input");
    if (patches > 0 && (x0 == nullptr || x1 == nullptr))
        throw std::invalid_argument("glimmer: null temporal patch input");
    std::vector<float> out(product(patches, weights.output, "temporal patch output"));
    for (int64_t r = 0; r < patches; ++r) {
        for (int64_t o = 0; o < weights.output; ++o) {
            float sum = 0.0f;
            for (int64_t i = 0; i < weights.inner; ++i) {
                const size_t w = static_cast<size_t>(o * weights.inner + i);
                const size_t x = static_cast<size_t>(r * weights.inner + i);
                sum += weights.first.data[w] * x0[x] + weights.second.data[w] * x1[x];
            }
            out[static_cast<size_t>(r * weights.output + o)] = sum;
        }
    }
    return out;
}

int64_t unpermute_rope_source_row(int64_t output_row, int64_t heads, int64_t head_dim) {
    positive(heads, "heads");
    positive(head_dim, "head_dim");
    if (head_dim % 2 != 0) throw std::invalid_argument("glimmer: RoPE head_dim must be even");
    const int64_t rows = integer_product(heads, head_dim, "RoPE rows");
    if (output_row < 0 || output_row >= rows) throw std::out_of_range("glimmer: RoPE row is out of range");
    const int64_t head = output_row / head_dim;
    const int64_t lane = output_row % head_dim;
    const int64_t j = lane / 2;
    const int64_t half = lane % 2;
    return head * head_dim + half * (head_dim / 2) + j;
}

std::vector<uint16_t> unpermute_rope_bf16(const uint16_t* input, int64_t rows, int64_t cols, int64_t heads) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("glimmer: negative RoPE tensor shape");
    positive(heads, "heads");
    if (rows % heads != 0) throw std::invalid_argument("glimmer: RoPE rows are not divisible by heads");
    const int64_t head_dim = rows / heads;
    positive(head_dim, "head_dim");
    if (head_dim % 2 != 0) throw std::invalid_argument("glimmer: RoPE head_dim must be even");
    const size_t elements = product(rows, cols, "RoPE tensor");
    if (elements > 0 && input == nullptr) throw std::invalid_argument("glimmer: null RoPE tensor");
    std::vector<uint16_t> out(elements);
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t source = unpermute_rope_source_row(r, heads, head_dim);
        for (int64_t c = 0; c < cols; ++c)
            out[static_cast<size_t>(r * cols + c)] = input[static_cast<size_t>(source * cols + c)];
    }
    return out;
}

PreprocessedImage preprocess_rgb255(const std::vector<float>& rgb, int64_t width, int64_t height, int64_t patch,
                                    int64_t merge, int64_t max_output_tokens) {
    positive(width, "image width");
    positive(height, "image height");
    const size_t expected = product3(3, width, height, "image shape");
    if (rgb.size() != expected) throw std::invalid_argument("glimmer: RGB input has the wrong size");
    Grid grid = make_grid(width, height, patch, merge, max_output_tokens);
    if (!grid.within_budget()) throw std::overflow_error("glimmer: rounded grid exceeds the output-token budget");
    std::vector<float> resized = strata::image::pil_resize_chw(rgb, 3, width, height, grid.pixel_w, grid.pixel_h,
                                                                strata::image::ResampleFilter::lanczos, true);
    if (resized.size() != product3(3, grid.pixel_w, grid.pixel_h, "resized image shape"))
        throw std::runtime_error("glimmer: resampler returned the wrong shape");
    for (float& value : resized) value = value / 127.5f - 1.0f;
    return {grid, std::move(resized)};
}

namespace {

const strata::MetaValue& required_metadata(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue* value = file.get(key);
    if (value == nullptr) throw std::invalid_argument("glimmer: missing mmproj metadata " + key);
    return *value;
}

int64_t metadata_integer(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue& value = required_metadata(file, key);
    if (!value.is_num()) throw std::invalid_argument("glimmer: mmproj metadata " + key + " is not numeric");
    const double number = value.num();
    if (!(number > 0.0) || number > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
        std::floor(number) != number)
        throw std::invalid_argument("glimmer: mmproj metadata " + key + " is not a positive integer");
    return static_cast<int64_t>(number);
}

float metadata_float(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue& value = required_metadata(file, key);
    if (!value.is_num()) throw std::invalid_argument("glimmer: mmproj metadata " + key + " is not numeric");
    const double number = value.num();
    if (!(number > 0.0) || !std::isfinite(number) || number > std::numeric_limits<float>::max())
        throw std::invalid_argument("glimmer: mmproj metadata " + key + " is not a positive finite float");
    return static_cast<float>(number);
}

std::string metadata_string(const strata::GgufFile& file, const std::string& key) {
    const strata::MetaValue& value = required_metadata(file, key);
    if (value.type != strata::MetaType::STRING)
        throw std::invalid_argument("glimmer: mmproj metadata " + key + " is not a string");
    return value.s;
}

const strata::TensorInfo& directory_tensor(const strata::GgufFile& file, const std::string& name, size_t rank) {
    const strata::TensorInfo* tensor = file.find(name);
    if (tensor == nullptr) throw std::invalid_argument("glimmer: missing mmproj tensor " + name);
    if (tensor->shape.size() != rank)
        throw std::invalid_argument("glimmer: mmproj tensor " + name + " has the wrong rank");
    for (const uint64_t dimension : tensor->shape)
        if (dimension == 0 || dimension > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw std::invalid_argument("glimmer: mmproj tensor " + name + " has an invalid dimension");
    return *tensor;
}

int64_t directory_dimension(const strata::TensorInfo& tensor, size_t index) {
    return static_cast<int64_t>(tensor.shape.at(index));
}

void validate_spec(const VisionSpec& spec) {
    const int64_t dimensions[] = {spec.layers, spec.width, spec.ffn_width, spec.heads, spec.patch, spec.merge,
                                  spec.pos_grid, spec.projector_hidden, spec.text_width, spec.video_pool_factor,
                                  spec.video_max_frame_tokens, spec.video_max_frames};
    for (const int64_t value : dimensions) positive(value, "vision dimension");
    for (const int64_t value : dimensions)
        if (value > (int64_t{1} << 20)) throw std::invalid_argument("glimmer: vision dimension is implausibly large");
    if (spec.width % spec.heads != 0) throw std::invalid_argument("glimmer: vision width is not divisible by heads");
    if (spec.head_dim() % 4 != 0) throw std::invalid_argument("glimmer: vision head_dim must be divisible by 4");
    if (!(spec.norm_eps > 0.0f) || !std::isfinite(spec.norm_eps))
        throw std::invalid_argument("glimmer: vision norm epsilon must be finite and positive");
    if (!(spec.rope_theta > 0.0f) || !std::isfinite(spec.rope_theta))
        throw std::invalid_argument("glimmer: vision RoPE theta must be finite and positive");
    if (!(spec.video_fps > 0.0) || !std::isfinite(spec.video_fps))
        throw std::invalid_argument("glimmer: video fps must be finite and positive");
    std::string error;
    if (!valid_projector_shape(spec.projector(), &error)) throw std::invalid_argument(error);
}

F32TensorView read_vector(const strata::GgufFile& file, const std::string& name, int64_t width) {
    F32TensorView out = read_f32_tensor(file, name);
    if (out.shape != std::vector<int64_t>{width})
        throw std::invalid_argument("glimmer: mmproj vector " + name + " has the wrong shape");
    return out;
}

LayerNormView read_layer_norm(const strata::GgufFile& file, const std::string& prefix, int64_t width) {
    return {read_vector(file, prefix + ".weight", width), read_vector(file, prefix + ".bias", width)};
}

F32Linear read_linear(const strata::GgufFile& file, const std::string& prefix, int64_t in, int64_t out) {
    F32Linear result;
    result.weight = read_bf16_linear(file, prefix + ".weight");
    if (result.weight.in != in || result.weight.out != out)
        throw std::invalid_argument("glimmer: mmproj linear " + prefix + " has the wrong shape");
    const F32TensorView bias = read_vector(file, prefix + ".bias", out);
    result.bias = bias.data;
    result.bias_size = out;
    return result;
}

Bf16Linear read_projector_linear(const strata::GgufFile& file, const std::string& name, const LinearShape& shape) {
    Bf16Linear out = read_bf16_linear(file, name);
    if (out.in != shape.in || out.out != shape.out)
        throw std::invalid_argument("glimmer: mmproj projector " + name + " has the wrong shape");
    return out;
}

}  // namespace

VisionSpec read_vision_spec(const strata::GgufFile& file) {
    if (metadata_string(file, "clip.vision.projector_type") != "muse-glimmer-1.5")
        throw std::invalid_argument("glimmer: read_vision_spec requires clip.vision.projector_type=muse-glimmer-1.5");
    VisionSpec out;
    out.layers = metadata_integer(file, "clip.vision.block_count");
    out.width = metadata_integer(file, "clip.vision.embedding_length");
    out.ffn_width = metadata_integer(file, "clip.vision.feed_forward_length");
    out.heads = metadata_integer(file, "clip.vision.attention.head_count");
    out.patch = metadata_integer(file, "clip.vision.patch_size");
    out.merge = metadata_integer(file, "clip.vision.spatial_merge_size");
    out.text_width = metadata_integer(file, "clip.vision.projection_dim");
    out.norm_eps = metadata_float(file, "clip.vision.attention.layer_norm_epsilon");

    const strata::TensorInfo& position = directory_tensor(file, "v.position_embd.weight", 2);
    if (directory_dimension(position, 0) != out.width)
        throw std::invalid_argument("glimmer: position embedding width does not match clip.vision.embedding_length");
    const int64_t position_rows = directory_dimension(position, 1);
    int64_t side = static_cast<int64_t>(std::sqrt(static_cast<double>(position_rows)));
    while ((side + 1) <= position_rows / (side + 1)) ++side;
    while (side > position_rows / side) --side;
    if (side <= 0 || side * side != position_rows)
        throw std::invalid_argument("glimmer: position embedding table is not square");
    out.pos_grid = side;

    const strata::TensorInfo& first = directory_tensor(file, "v.patch_embd.weight", 4);
    const strata::TensorInfo& second = directory_tensor(file, "v.patch_embd.weight.1", 4);
    if (first.shape != second.shape) throw std::invalid_argument("glimmer: temporal patch slab shapes differ");
    if (directory_dimension(first, 0) != out.patch || directory_dimension(first, 1) != out.patch ||
        directory_dimension(first, 2) != 3 || directory_dimension(first, 3) != out.width)
        throw std::invalid_argument("glimmer: temporal patch slab shape does not match the vision metadata");

    const strata::TensorInfo& fc1 = directory_tensor(file, "mm.0.weight", 2);
    const strata::TensorInfo& fc2 = directory_tensor(file, "mm.1.weight", 2);
    const strata::TensorInfo& fc3 = directory_tensor(file, "mm.2.weight", 2);
    out.projector_hidden = directory_dimension(fc2, 0);
    if (directory_dimension(fc2, 1) != out.projector_hidden ||
        directory_dimension(fc1, 0) != out.width * out.merge * out.merge ||
        directory_dimension(fc1, 1) != out.projector_hidden || directory_dimension(fc3, 0) != out.projector_hidden ||
        directory_dimension(fc3, 1) != out.text_width)
        throw std::invalid_argument("glimmer: projector tensor shapes do not chain");
    validate_spec(out);
    return out;
}

VisionWeights read_vision_weights(const strata::GgufFile& file, const VisionSpec& spec) {
    validate_spec(spec);
    VisionWeights out;
    out.spec = spec;
    out.patch = read_temporal_patch_weights(file);
    if (out.patch.patch_w != spec.patch || out.patch.patch_h != spec.patch || out.patch.channels != 3 ||
        out.patch.output != spec.width)
        throw std::invalid_argument("glimmer: temporal patch slabs do not match the requested vision spec");
    out.position = read_f32_tensor(file, "v.position_embd.weight");
    if (out.position.shape != std::vector<int64_t>{spec.width, spec.pos_grid * spec.pos_grid})
        throw std::invalid_argument("glimmer: position embedding table does not match the requested vision spec");
    out.pre_ln = read_layer_norm(file, "v.pre_ln", spec.width);
    out.post_ln = read_layer_norm(file, "v.post_ln", spec.width);
    out.layers.reserve(static_cast<size_t>(spec.layers));
    for (int64_t layer = 0; layer < spec.layers; ++layer) {
        const std::string prefix = "v.blk." + std::to_string(layer);
        VisionLayerView current;
        current.ln1 = read_layer_norm(file, prefix + ".ln1", spec.width);
        current.ln2 = read_layer_norm(file, prefix + ".ln2", spec.width);
        current.q = read_linear(file, prefix + ".attn_q", spec.width, spec.width);
        current.k = read_linear(file, prefix + ".attn_k", spec.width, spec.width);
        current.v = read_linear(file, prefix + ".attn_v", spec.width, spec.width);
        current.out = read_linear(file, prefix + ".attn_out", spec.width, spec.width);
        current.ffn_up = read_linear(file, prefix + ".ffn_up", spec.width, spec.ffn_width);
        current.ffn_down = read_linear(file, prefix + ".ffn_down", spec.ffn_width, spec.width);
        out.layers.push_back(current);
    }
    const ProjectorShape projector = spec.projector();
    out.projector = {read_projector_linear(file, "mm.0.weight", projector.fc1),
                     read_projector_linear(file, "mm.1.weight", projector.fc2),
                     read_projector_linear(file, "mm.2.weight", projector.fc3)};
    return out;
}

VisionWeights read_vision_weights(const strata::GgufFile& file) {
    return read_vision_weights(file, read_vision_spec(file));
}

namespace {

void check_image(const PreprocessedImage& image, int64_t patch) {
    positive(patch, "patch");
    positive(image.grid.patch_w, "image patch grid width");
    positive(image.grid.patch_h, "image patch grid height");
    if (image.grid.pixel_w != integer_product(image.grid.patch_w, patch, "image pixel width") ||
        image.grid.pixel_h != integer_product(image.grid.patch_h, patch, "image pixel height"))
        throw std::invalid_argument("glimmer: preprocessed image pixel and patch grids disagree");
    if (image.rgb.size() != product3(3, image.grid.pixel_w, image.grid.pixel_h, "preprocessed image shape"))
        throw std::invalid_argument("glimmer: preprocessed RGB buffer has the wrong size");
}

void check_vector(const F32TensorView& view, int64_t width, const char* what) {
    if (view.data == nullptr || view.shape != std::vector<int64_t>{width})
        throw std::invalid_argument(std::string("glimmer: invalid ") + what);
}

void check_norm(const LayerNormView& norm, int64_t width, const char* what) {
    check_vector(norm.weight, width, what);
    check_vector(norm.bias, width, what);
}

void check_linear(const F32Linear& linear, int64_t in, int64_t out, const char* what) {
    if (linear.weight.weight == nullptr || linear.weight.in != in || linear.weight.out != out ||
        linear.bias == nullptr || linear.bias_size != out)
        throw std::invalid_argument(std::string("glimmer: invalid ") + what);
}

void validate_encoder_weights(const VisionWeights& weights) {
    validate_spec(weights.spec);
    const VisionSpec& spec = weights.spec;
    if (static_cast<int64_t>(weights.layers.size()) != spec.layers)
        throw std::invalid_argument("glimmer: vision layer count does not match the spec");
    if (weights.patch.first.data == nullptr || weights.patch.second.data == nullptr ||
        weights.patch.patch_w != spec.patch || weights.patch.patch_h != spec.patch || weights.patch.channels != 3 ||
        weights.patch.inner != 3 * spec.patch * spec.patch || weights.patch.output != spec.width)
        throw std::invalid_argument("glimmer: invalid temporal patch weights");
    if (weights.position.data == nullptr ||
        weights.position.shape != std::vector<int64_t>{spec.width, spec.pos_grid * spec.pos_grid})
        throw std::invalid_argument("glimmer: invalid position embedding table");
    check_norm(weights.pre_ln, spec.width, "pre-LayerNorm");
    check_norm(weights.post_ln, spec.width, "post-LayerNorm");
    for (const VisionLayerView& layer : weights.layers) {
        check_norm(layer.ln1, spec.width, "layer ln1");
        check_norm(layer.ln2, spec.width, "layer ln2");
        check_linear(layer.q, spec.width, spec.width, "query projection");
        check_linear(layer.k, spec.width, spec.width, "key projection");
        check_linear(layer.v, spec.width, spec.width, "value projection");
        check_linear(layer.out, spec.width, spec.width, "attention output projection");
        check_linear(layer.ffn_up, spec.width, spec.ffn_width, "FFN up projection");
        check_linear(layer.ffn_down, spec.ffn_width, spec.width, "FFN down projection");
    }
}

std::vector<float> layer_norm_rows(const std::vector<float>& x, const LayerNormView& norm, int64_t width,
                                   float eps) {
    check_norm(norm, width, "LayerNorm");
    if (x.size() % static_cast<size_t>(width) != 0) throw std::invalid_argument("glimmer: LayerNorm row mismatch");
    const int64_t rows = static_cast<int64_t>(x.size() / static_cast<size_t>(width));
    std::vector<float> out(x.size());
    for (int64_t r = 0; r < rows; ++r) {
        const size_t offset = static_cast<size_t>(r * width);
        float mean = 0.0f;
        for (int64_t c = 0; c < width; ++c) mean += x[offset + static_cast<size_t>(c)];
        mean /= static_cast<float>(width);
        float variance = 0.0f;
        for (int64_t c = 0; c < width; ++c) {
            const float centered = x[offset + static_cast<size_t>(c)] - mean;
            variance += centered * centered;
        }
        variance /= static_cast<float>(width);
        const float scale = 1.0f / std::sqrt(variance + eps);
        for (int64_t c = 0; c < width; ++c) {
            const size_t index = offset + static_cast<size_t>(c);
            out[index] = (x[index] - mean) * scale * norm.weight.data[c] + norm.bias.data[c];
        }
    }
    return out;
}

std::vector<float> linear_rows(const std::vector<float>& x, const F32Linear& linear) {
    const int64_t in = linear.weight.in;
    const int64_t out_width = linear.weight.out;
    check_linear(linear, in, out_width, "linear");
    if (x.size() % static_cast<size_t>(in) != 0) throw std::invalid_argument("glimmer: linear input row mismatch");
    const int64_t rows = static_cast<int64_t>(x.size() / static_cast<size_t>(in));
    std::vector<float> out(product(rows, out_width, "linear output"));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t o = 0; o < out_width; ++o) {
            float sum = linear.bias[o];
            for (int64_t i = 0; i < in; ++i)
                sum += x[static_cast<size_t>(r * in + i)] *
                       f32_from_bf16(linear.weight.weight[static_cast<size_t>(o * in + i)]);
            out[static_cast<size_t>(r * out_width + o)] = sum;
        }
    }
    return out;
}

void add_inplace(std::vector<float>& x, const std::vector<float>& other) {
    if (x.size() != other.size()) throw std::invalid_argument("glimmer: residual row mismatch");
    for (size_t i = 0; i < x.size(); ++i) x[i] += other[i];
}

void gelu_inplace(std::vector<float>& x) {
    for (float& value : x) value = 0.5f * value * (1.0f + std::erf(value * 0.70710678118654752f));
}

}  // namespace

std::vector<float> patchify_rgb(const PreprocessedImage& image, int64_t patch) {
    check_image(image, patch);
    const int64_t patches = integer_product(image.grid.patch_w, image.grid.patch_h, "patch count");
    const int64_t inner = integer_product(3, integer_product(patch, patch, "patch area"), "patch input");
    std::vector<float> out(product(patches, inner, "patchified image"));
    for (int64_t py = 0; py < image.grid.patch_h; ++py) {
        for (int64_t px = 0; px < image.grid.patch_w; ++px) {
            const int64_t row = py * image.grid.patch_w + px;
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t y = 0; y < patch; ++y) {
                    for (int64_t x = 0; x < patch; ++x) {
                        const int64_t column = (c * patch + y) * patch + x;
                        const size_t source = static_cast<size_t>((c * image.grid.pixel_h + py * patch + y) *
                                                                  image.grid.pixel_w + px * patch + x);
                        out[static_cast<size_t>(row * inner + column)] = image.rgb[source];
                    }
                }
            }
        }
    }
    return out;
}

std::vector<float> resample_position_embeddings(const F32TensorView& table, int64_t source_side, int64_t grid_w,
                                                int64_t grid_h) {
    positive(source_side, "position table side");
    positive(grid_w, "position grid width");
    positive(grid_h, "position grid height");
    const int64_t source_rows = integer_product(source_side, source_side, "position table rows");
    if (table.data == nullptr || table.shape.size() != 2 || table.shape[0] <= 0 || table.shape[1] != source_rows)
        throw std::invalid_argument("glimmer: invalid position embedding table shape");
    const int64_t width = table.shape[0];
    const int64_t rows = integer_product(grid_w, grid_h, "position output rows");
    std::vector<float> out(product(rows, width, "position output"));
    const float scale_y = static_cast<float>(static_cast<double>(source_side) / static_cast<double>(grid_h));
    const float scale_x = static_cast<float>(static_cast<double>(source_side) / static_cast<double>(grid_w));
    for (int64_t y = 0; y < grid_h; ++y) {
        const float source_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int64_t y0 = static_cast<int64_t>(std::floor(source_y));
        const int64_t y1 = y0 + 1;
        const float fy = source_y - static_cast<float>(y0);
        for (int64_t x = 0; x < grid_w; ++x) {
            const float source_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
            const int64_t x0 = static_cast<int64_t>(std::floor(source_x));
            const int64_t x1 = x0 + 1;
            const float fx = source_x - static_cast<float>(x0);
            const int64_t xs[2] = {x0, x1};
            const int64_t ys[2] = {y0, y1};
            const float wx[2] = {1.0f - fx, fx};
            const float wy[2] = {1.0f - fy, fy};
            const int64_t row = y * grid_w + x;
            for (int64_t c = 0; c < width; ++c) {
                float value = 0.0f;
                for (int64_t a = 0; a < 2; ++a) {
                    for (int64_t b = 0; b < 2; ++b) {
                        if (ys[a] < 0 || ys[a] >= source_side || xs[b] < 0 || xs[b] >= source_side) continue;
                        const int64_t source_row = ys[a] * source_side + xs[b];
                        value += table.data[source_row * width + c] * (wy[a] * wx[b]);
                    }
                }
                out[static_cast<size_t>(row * width + c)] = value;
            }
        }
    }
    return out;
}

std::vector<float> average_pool_rows(const float* x, int64_t grid_w, int64_t grid_h, int64_t channels,
                                     int64_t factor) {
    positive(grid_w, "pool grid width");
    positive(grid_h, "pool grid height");
    positive(channels, "pool channels");
    positive(factor, "pool factor");
    if (grid_w % factor != 0 || grid_h % factor != 0)
        throw std::invalid_argument("glimmer: pool grid sides must be divisible by the factor");
    if (x == nullptr) throw std::invalid_argument("glimmer: null pool input");
    const int64_t out_w = grid_w / factor;
    const int64_t out_h = grid_h / factor;
    std::vector<float> out(product3(out_w, out_h, channels, "pool output"));
    const float scale = 1.0f / static_cast<float>(factor * factor);
    for (int64_t oy = 0; oy < out_h; ++oy) {
        for (int64_t ox = 0; ox < out_w; ++ox) {
            for (int64_t c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int64_t y = 0; y < factor; ++y)
                    for (int64_t xx = 0; xx < factor; ++xx)
                        sum += x[((oy * factor + y) * grid_w + ox * factor + xx) * channels + c];
                out[(oy * out_w + ox) * channels + c] = sum * scale;
            }
        }
    }
    return out;
}

VisionEncoding encode_pair_host(const PreprocessedImage& first, const PreprocessedImage& second,
                                const VisionWeights& weights, int64_t pool_factor) {
    validate_encoder_weights(weights);
    const VisionSpec& spec = weights.spec;
    positive(pool_factor, "video pool factor");
    check_image(first, spec.patch);
    check_image(second, spec.patch);
    if (first.grid.patch_w != second.grid.patch_w || first.grid.patch_h != second.grid.patch_h ||
        first.grid.pixel_w != second.grid.pixel_w || first.grid.pixel_h != second.grid.pixel_h)
        throw std::invalid_argument("glimmer: temporal pair grids differ");
    const int64_t grid_w = first.grid.patch_w;
    const int64_t grid_h = first.grid.patch_h;
    const int64_t divisor = integer_product(spec.merge, pool_factor, "merge times pool");
    if (grid_w % divisor != 0 || grid_h % divisor != 0)
        throw std::invalid_argument("glimmer: vision grid must be divisible by merge times pool factor");

    const std::vector<float> x0 = patchify_rgb(first, spec.patch);
    const std::vector<float> x1 = patchify_rgb(second, spec.patch);
    std::vector<float> x = apply_temporal_patch(x0.data(), x1.data(), grid_w * grid_h, weights.patch);
    add_inplace(x, resample_position_embeddings(weights.position, spec.pos_grid, grid_w, grid_h));
    x = layer_norm_rows(x, weights.pre_ln, spec.width, spec.norm_eps);

    const HostInputs inputs = make_host_inputs(grid_w, grid_h, spec.pos_grid, spec.merge, false);
    x = gather_rows(x.data(), inputs.tokens(), spec.width, inputs.sp_perm);
    const RopeTable rope = make_rope_table(inputs, spec.head_dim(), spec.rope_theta);
    const int64_t tokens = inputs.tokens();
    const int64_t channels = spec.width;
    const int64_t heads = spec.heads;
    const int64_t head_dim = spec.head_dim();
    for (int64_t layer_index = 0; layer_index < spec.layers; ++layer_index) {
        const VisionLayerView& layer = weights.layers[static_cast<size_t>(layer_index)];
        const std::vector<float> normed = layer_norm_rows(x, layer.ln1, channels, spec.norm_eps);
        const std::vector<float> q = linear_rows(normed, layer.q);
        const std::vector<float> k = linear_rows(normed, layer.k);
        const std::vector<float> v = linear_rows(normed, layer.v);
        std::vector<float> fused(product3(tokens, 3, channels, "fused QKV"));
        for (int64_t t = 0; t < tokens; ++t)
            for (int64_t c = 0; c < channels; ++c) {
                fused[static_cast<size_t>(t * 3 * channels + c)] = q[static_cast<size_t>(t * channels + c)];
                fused[static_cast<size_t>(t * 3 * channels + channels + c)] = k[static_cast<size_t>(t * channels + c)];
                fused[static_cast<size_t>(t * 3 * channels + 2 * channels + c)] =
                    v[static_cast<size_t>(t * channels + c)];
            }
        std::vector<float> qr(product(tokens, channels, "rotated Q"));
        std::vector<float> kr(product(tokens, channels, "rotated K"));
        std::vector<float> vr(product(tokens, channels, "rotated V"));
        apply_rope_qkv(fused.data(), tokens, heads, head_dim, rope, 1.0f, qr.data(), kr.data(), vr.data());
        std::vector<float> attended(product(tokens, channels, "attention output"));
        host_attention(qr.data(), kr.data(), vr.data(), tokens, heads, head_dim, inputs,
                       is_global_layer(layer_index, spec.layers), attended.data());
        add_inplace(x, linear_rows(attended, layer.out));
        const std::vector<float> normed_ffn = layer_norm_rows(x, layer.ln2, channels, spec.norm_eps);
        std::vector<float> up = linear_rows(normed_ffn, layer.ffn_up);
        gelu_inplace(up);
        add_inplace(x, linear_rows(up, layer.ffn_down));
    }
    x = gather_rows(x.data(), tokens, channels, inputs.inv_perm);
    x = layer_norm_rows(x, weights.post_ln, channels, spec.norm_eps);

    int64_t pooled_w = grid_w;
    int64_t pooled_h = grid_h;
    if (pool_factor > 1) {
        x = average_pool_rows(x.data(), grid_w, grid_h, channels, pool_factor);
        pooled_w /= pool_factor;
        pooled_h /= pool_factor;
    }
    const HostInputs shuffle = make_host_inputs(pooled_w, pooled_h, spec.pos_grid, spec.merge, false);
    VisionEncoding out;
    out.rows = pixel_shuffle(x.data(), channels, shuffle);
    out.output_w = pooled_w / spec.merge;
    out.output_h = pooled_h / spec.merge;
    out.output_tokens = integer_product(out.output_w, out.output_h, "vision output tokens");
    out.width = integer_product(channels, integer_product(spec.merge, spec.merge, "merge squared"), "vision width");
    if (out.rows.size() != product(out.output_tokens, out.width, "vision output shape"))
        throw std::runtime_error("glimmer: encoder returned an inconsistent output shape");
    return out;
}

VisionEncoding encode_image_host(const PreprocessedImage& image, const VisionWeights& weights) {
    return encode_pair_host(image, image, weights, 1);
}

}  // namespace strata::core::glimmer
