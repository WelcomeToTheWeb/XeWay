// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vision_glimmer_test.cpp - host-only parity tests for the Muse Glimmer vision-core helpers.

#include "strata/core/vision_glimmer.hpp"
#ifdef STRATA_GLIMMER_RUNTIME_TEST
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vision.hpp"
#include "strata/prefill/gemm.hpp"
#endif
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace g = strata::core::glimmer;
using strata::kernels::bf16_from_f32;
using strata::kernels::f32_from_bf16;

int g_checks = 0;

bool expect(bool condition, const char* message) {
    ++g_checks;
    if (!condition) std::fprintf(stderr, "vision_glimmer_test FAIL: %s\n", message);
    return condition;
}

bool near(float a, float b, float tolerance = 1e-5f) { return std::fabs(a - b) <= tolerance; }

template <class Fn> bool throws(Fn&& fn, const char* message) {
    try {
        fn();
    } catch (const std::exception&) {
        return expect(true, message);
    }
    return expect(false, message);
}

float gelu(float value) { return 0.5f * value * (1.0f + std::erf(value * 0.70710678118654752f)); }

template <class T> void append_bytes(std::vector<uint8_t>& bytes, const T& value) {
    const auto* first = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), first, first + sizeof(value));
}

std::filesystem::path make_mmproj_file() {
    struct Tensor {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type;
        std::vector<uint8_t> data;
    };
    std::vector<uint8_t> projector;
    for (const float value : {1.0f, 2.0f, 3.0f, 4.0f}) append_bytes(projector, bf16_from_f32(value));
    std::vector<uint8_t> first, second;
    for (const float value : {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}) append_bytes(first, value);
    for (const float value : {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f}) append_bytes(second, value);
    const std::vector<Tensor> tensors = {{"mm.0.weight", {2, 2}, 30, projector},
                                         {"v.patch_embd.weight", {1, 1, 3, 2}, 0, first},
                                         {"v.patch_embd.weight.1", {1, 1, 3, 2}, 0, second}};
    std::vector<uint8_t> bytes;
    append_bytes(bytes, uint32_t{0x46554747});  // GGUF
    append_bytes(bytes, uint32_t{3});
    append_bytes(bytes, uint64_t{tensors.size()});
    append_bytes(bytes, uint64_t{0});           // no metadata
    uint64_t offset = 0;
    for (const Tensor& tensor : tensors) {
        append_bytes(bytes, uint64_t{tensor.name.size()});
        bytes.insert(bytes.end(), tensor.name.begin(), tensor.name.end());
        append_bytes(bytes, static_cast<uint32_t>(tensor.shape.size()));
        for (const uint64_t dimension : tensor.shape) append_bytes(bytes, dimension);
        append_bytes(bytes, tensor.type);
        append_bytes(bytes, offset);
        offset += tensor.data.size();
        offset = (offset + 31u) / 32u * 32u;
    }
    bytes.resize((bytes.size() + 31u) / 32u * 32u, 0);
    for (const Tensor& tensor : tensors) {
        bytes.insert(bytes.end(), tensor.data.begin(), tensor.data.end());
        bytes.resize((bytes.size() + 31u) / 32u * 32u, 0);
    }
    std::random_device random;
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("vision_glimmer_mmproj_test_" + std::to_string(nonce) + "_" + std::to_string(random()) + ".gguf");
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create synthetic mmproj");
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write synthetic mmproj");
    return path;
}

struct RemoveFile {
    std::filesystem::path path;
    ~RemoveFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

bool test_grid() {
    struct Case {
        int64_t w, h, patch, budget, out_w, out_h;
    };
    const Case cases[] = {
        {1024, 768, 32, 1024, 1024, 768},
        {4000, 1000, 32, 64, 512, 128},
        {1000, 4000, 32, 64, 128, 512},
        {100, 100, 32, 10, 96, 96},
        {100, 100, 32, 16, 128, 128},
        {337, 191, 32, 32, 224, 128},
        {191, 337, 32, 32, 128, 224},
        // No candidate fits: Python's round(2.5) is 2 (half to even), not 3.
        {16, 100, 32, 1, 32, 64},
    };
    for (const Case& c : cases) {
        const g::Size size = g::solve_grid(c.w, c.h, c.patch, c.budget);
        const bool matches = size.w == c.out_w && size.h == c.out_h;
        if (!matches)
            std::fprintf(stderr, "grid case (%lld, %lld, %lld, %lld): got (%lld, %lld), expected (%lld, %lld)\n",
                         static_cast<long long>(c.w), static_cast<long long>(c.h), static_cast<long long>(c.patch),
                         static_cast<long long>(c.budget), static_cast<long long>(size.w),
                         static_cast<long long>(size.h), static_cast<long long>(c.out_w),
                         static_cast<long long>(c.out_h));
        if (!expect(matches, "grid solver matches the reference case")) return false;
    }
    const g::Size tie = g::solve_grid(22, 33, 32, 2);
    if (!expect(tie.w == 32 && tie.h == 64,
                "the larger-grid tie break is deterministic; the reference's set order may choose 32 x 32"))
        return false;
    const g::Grid grid = g::make_grid(4000, 1000, 16, 2, 64);
    if (!expect(grid.pixel_w == 512 && grid.pixel_h == 128 && grid.patch_w == 32 && grid.patch_h == 8 &&
                    grid.output_w == 16 && grid.output_h == 4 && grid.patch_tokens() == 256 && grid.output_tokens() == 64 &&
                    grid.within_budget(),
                "patch and merged grids stay distinct")) return false;
    const g::Grid extreme = g::make_grid(1, 10000, 16, 2, 1);
    if (!expect(!extreme.within_budget() && extreme.output_tokens() == 100, "rounded fallback exposes budget overflow")) return false;
    if (!throws([] { (void)g::solve_grid(0, 10, 32, 4); }, "invalid grid input is rejected")) return false;
    return true;
}

bool test_host_inputs() {
    const g::HostInputs in = g::make_host_inputs(6, 4, 3, 2);
    const std::vector<int32_t> expected_perm = {0, 1, 2, 6, 7, 8, 12, 13, 14, 3, 4, 5,
                                                9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 22, 23};
    if (!expect(in.sp_perm == expected_perm, "window permutation groups ragged windows in raster order")) return false;
    if (!expect(in.windows.size() == 4 && in.windows[0].offset == 0 && in.windows[0].length == 9 &&
                    in.windows[1].offset == 9 && in.windows[1].length == 9 && in.windows[2].offset == 18 &&
                    in.windows[2].length == 3 && in.windows[3].offset == 21 && in.windows[3].length == 3,
                "window offsets and lengths include partial edges")) return false;
    for (int64_t i = 0; i < in.tokens(); ++i) {
        const int32_t original = in.sp_perm[static_cast<size_t>(i)];
        if (!expect(in.inv_perm[static_cast<size_t>(original)] == i, "inverse permutation maps raster to sparse order")) return false;
        if (!expect(in.pos_w[static_cast<size_t>(i)] == original % 6 + 1 &&
                        in.pos_h[static_cast<size_t>(i)] == original / 6 + 1,
                    "RoPE positions are 1-indexed in permuted order")) return false;
        if (!expect(in.rope_yx[static_cast<size_t>(2 * i)] == in.pos_w[static_cast<size_t>(i)] &&
                        in.rope_yx[static_cast<size_t>(2 * i + 1)] == in.pos_h[static_cast<size_t>(i)],
                    "shared-kernel RoPE pairs are width then height")) return false;
    }
    const std::vector<int32_t> expected_ds = {0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11,
                                              12, 13, 18, 19, 14, 15, 20, 21, 16, 17, 22, 23};
    if (!expect(in.ds_perm == expected_ds, "downsample gather is output-major with 2 x 2 neighbors innermost")) return false;
    const auto at = [&](int64_t q, int64_t k) -> float { return in.sp_mask[static_cast<size_t>(q * in.tokens() + k)]; };
    if (!expect(at(0, 0) == 0.0f && at(0, 8) == 0.0f && std::isinf(at(0, 9)) && at(0, 9) < 0.0f &&
                    at(9, 17) == 0.0f && std::isinf(at(9, 18)) && at(18, 20) == 0.0f && std::isinf(at(18, 21)),
                "sparse mask is block diagonal in permuted order")) return false;

    std::vector<float> rows(static_cast<size_t>(in.tokens() * 2));
    std::iota(rows.begin(), rows.end(), 0.0f);
    const std::vector<float> permuted = g::gather_rows(rows.data(), in.tokens(), 2, in.sp_perm);
    const std::vector<float> restored = g::gather_rows(permuted.data(), in.tokens(), 2, in.inv_perm);
    if (!expect(restored == rows, "sp_perm followed by inv_perm restores every row")) return false;
    const g::HostInputs no_mask = g::make_host_inputs(6, 4, 3, 2, false);
    if (!expect(no_mask.sp_mask.empty() && no_mask.sp_perm == in.sp_perm && no_mask.ds_perm == in.ds_perm &&
                    no_mask.windows.size() == in.windows.size(),
                "mask-free plan retains window semantics")) return false;
    const g::HostInputs defaults = g::make_host_inputs(2, 2);
    if (!expect(defaults.window == g::kWindowPatches && defaults.windows.size() == 1,
                "the pinned 32-patch window is the default")) return false;
    if (!throws([] { (void)g::make_host_inputs(5, 4, 3, 2); }, "incomplete pixel-shuffle grid is rejected")) return false;
    return true;
}

bool test_layers_and_dispatch() {
    if (!expect(!g::is_global_layer(0) && !g::is_global_layer(1) && g::is_global_layer(3) && !g::is_global_layer(4) &&
                    g::is_global_layer(47) && !g::is_global_layer(48) && g::is_global_layer(49),
                "every fourth and last of 50 layers is global")) return false;
    int global_count = 0;
    for (int64_t layer = 0; layer < g::kLayerCount; ++layer)
        if (g::is_global_layer(layer)) ++global_count;
    if (!expect(global_count == 13, "50-layer global count includes the separate last layer")) return false;
    const g::HostInputs ragged = g::make_host_inputs(6, 4, 3, 2, false);
    const g::HostInputs equal = g::make_host_inputs(4, 4, 2, 2, false);
    if (!expect(g::window_dispatch(ragged, false) == g::Dispatch::per_window &&
                    g::window_dispatch(equal, false) == g::Dispatch::batched &&
                    g::window_dispatch(ragged, true) == g::Dispatch::global,
                "dispatch selects ragged fallback, equal batch, or global attention")) return false;
    const std::vector<g::LayerPlan> plan = g::make_layer_plan(ragged);
    if (!expect(plan.size() == 50 && plan[0].layer == 0 && !plan[0].global &&
                    plan[0].dispatch == g::Dispatch::per_window && plan[3].global &&
                    plan[3].dispatch == g::Dispatch::global && plan[49].global,
                "the complete 50-layer plan preserves each layer's rule and dispatch")) return false;
    return true;
}

bool test_rope() {
    const g::HostInputs in = g::make_host_inputs(2, 2, 2, 2);
    const std::vector<int32_t> expected_yx = {1, 1, 2, 1, 1, 2, 2, 2};
    if (!expect(in.rope_yx == expected_yx, "RoPE positions use width-first height-second order")) return false;
    const g::RopeTable table = g::make_rope_table(in, 8);
    if (!expect(table.stride == 4 && table.cos.size() == 16 && table.sin.size() == 16, "RoPE table shape")) return false;
    for (int64_t j = 0; j < 4; ++j) {
        const bool width = j < 2;
        const int64_t f = width ? j : j - 2;
        const float pos = static_cast<float>(width ? in.pos_w[1] : in.pos_h[1]);
        const float angle = pos * std::pow(g::kRopeTheta, -static_cast<float>(2 * f) / (0.5f * 8.0f));
        if (!expect(near(table.cos[static_cast<size_t>(4 + j)], std::cos(angle)) &&
                        near(table.sin[static_cast<size_t>(4 + j)], std::sin(angle)),
                    "RoPE frequency and axial position match the reference")) return false;
    }

    const g::RopeTable table4 = g::make_rope_table(in, 4);
    std::vector<float> qkv(4 * 3 * 4);
    std::iota(qkv.begin(), qkv.end(), 1.0f);
    std::vector<float> q(16), k(16), v(16);
    g::apply_rope_qkv(qkv.data(), 4, 1, 4, table4, 0.5f, q.data(), k.data(), v.data());
    for (int64_t t = 0; t < 4; ++t)
        for (int64_t d = 0; d < 4; ++d)
            if (!expect(v[static_cast<size_t>(t * 4 + d)] == qkv[static_cast<size_t>(t * 12 + 8 + d)],
                        "RoPE leaves V unchanged")) return false;
    const float c0 = table4.cos[2], s0 = table4.sin[2];
    const float c1 = table4.cos[3], s1 = table4.sin[3];
    if (!expect(near(q[4], (13.0f * c0 - 14.0f * s0) * 0.5f) && near(q[5], (13.0f * s0 + 14.0f * c0) * 0.5f) &&
                    near(q[6], (15.0f * c1 - 16.0f * s1) * 0.5f) && near(q[7], (15.0f * s1 + 16.0f * c1) * 0.5f) &&
                    near(k[4], 17.0f * c0 - 18.0f * s0) && near(k[5], 17.0f * s0 + 18.0f * c0) &&
                    near(k[6], 19.0f * c1 - 20.0f * s1) && near(k[7], 19.0f * s1 + 20.0f * c1),
                "Q and K use interleaved pairs and q_scale only on Q")) return false;
    if (!throws([&] { (void)g::make_rope_table(in, 6); }, "invalid RoPE head dimension is rejected")) return false;
    return true;
}

bool test_attention() {
    const g::HostInputs in = g::make_host_inputs(4, 2, 3, 2);
    constexpr int64_t T = 8;
    std::vector<float> q(T, 0.0f), k(T, 0.0f), v(T), out_mask(T), out_windows(T), out_global(T);
    std::iota(v.begin(), v.end(), 1.0f);
    g::host_attention(q.data(), k.data(), v.data(), T, 1, 1, in, false, out_mask.data());
    const g::HostInputs no_mask = g::make_host_inputs(4, 2, 3, 2, false);
    g::host_attention(q.data(), k.data(), v.data(), T, 1, 1, no_mask, false, out_windows.data());
    g::host_attention(q.data(), k.data(), v.data(), T, 1, 1, in, true, out_global.data());
    if (!expect(out_mask == out_windows, "mask and window-plan attention are equivalent")) return false;
    if (!expect(near(out_mask[0], 3.5f) && near(out_mask[6], 7.5f) && near(out_global[0], 4.5f) &&
                    near(out_global[7], 4.5f),
                "sparse attention excludes other windows and global attention includes all keys")) return false;
    return true;
}

bool test_pixel_shuffle() {
    const g::HostInputs in = g::make_host_inputs(4, 2, 2, 2);
    std::vector<float> x(8 * 2);
    for (int64_t t = 0; t < 8; ++t)
        for (int64_t c = 0; c < 2; ++c) x[static_cast<size_t>(t * 2 + c)] = static_cast<float>(100 * t + c);
    const std::vector<float> out = g::pixel_shuffle(x.data(), 2, in);
    const std::vector<float> expected = {0, 100, 400, 500, 1, 101, 401, 501,
                                         200, 300, 600, 700, 201, 301, 601, 701};
    if (!expect(out == expected, "pixel shuffle is channel-outer with spatial neighbors innermost")) return false;
    return true;
}

bool test_projector_and_bf16() {
    if (!expect(g::is_glimmer_projector_shape(g::kProjectorShape) &&
                    g::is_glimmer_projector_shape(g::projector_shape(g::kVitWidth)) && g::kVitWidth == 1536 &&
                    g::kProjectorInput == 6144 && g::kProjectorHidden == 4096 && g::kProjectorOutput == 6656,
                "published projector shape is 6144 -> 4096 -> 4096 -> 6656")) return false;
    g::ProjectorShape broken = g::kProjectorShape;
    broken.fc2.in = 17;
    std::string error;
    if (!expect(!g::valid_projector_shape(broken, &error) && !error.empty(), "broken projector chain is rejected")) return false;

    const g::ProjectorShape shape{{2, 2}, {2, 2}, {2, 2}};
    const std::vector<uint16_t> identity = {bf16_from_f32(1.0f), bf16_from_f32(0.0f), bf16_from_f32(0.0f),
                                            bf16_from_f32(1.0f)};
    const g::ProjectorWeights weights{{identity.data(), 2, 2}, {identity.data(), 2, 2}, {identity.data(), 2, 2}};
    const float input[2] = {1.0f, 2.0f};
    const std::vector<float> raw = g::project_raw(input, 1, weights, shape);
    const std::vector<float> output = g::project(input, 1, weights, shape);
    const float first = gelu(gelu(1.0f)), second = gelu(gelu(2.0f));
    const float scale = 1.0f / std::sqrt((first * first + second * second) / 2.0f + g::kProjectorNormEps);
    if (!expect(raw.size() == 2 && near(raw[0], first) && near(raw[1], second),
                "runtime projector emits raw fc3 rows without a final norm")) return false;
    if (!expect(output.size() == 2 && near(output[0], raw[0] * scale) && near(output[1], raw[1] * scale),
                "one engine-style norm of raw fc3 equals the normalized reference projector")) return false;
    g::ProjectorWeights bad = weights;
    bad.fc1.in = 3;
    if (!throws([&] { (void)g::project_raw(input, 1, bad, shape); }, "raw projector weight mismatch is rejected") ||
        !throws([&] { (void)g::project(input, 1, bad, shape); }, "projector weight mismatch is rejected")) return false;

    const std::vector<uint16_t> rope_input = {10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<uint16_t> rope_output = g::unpermute_rope_bf16(rope_input.data(), 8, 1, 2);
    const std::vector<uint16_t> expected_rope = {10, 12, 11, 13, 14, 16, 15, 17};
    if (!expect(rope_output == expected_rope && g::unpermute_rope_source_row(1, 1, 4) == 2,
                "Q/K rotate-half to interleaved conversion matches conversion/muse_glimmer.py")) return false;
    return true;
}

bool test_mmproj_reader() {
    const std::filesystem::path path = make_mmproj_file();
    const RemoveFile cleanup{path};
    try {
        const strata::GgufFile file(path.string());
        const g::Bf16TensorView view = g::read_bf16_tensor(file, "mm.0.weight");
        const g::Bf16Linear linear = g::read_bf16_linear(file, "mm.0.weight");
        if (!expect(view.data != nullptr && view.shape == std::vector<int64_t>{2, 2} && linear.weight == view.data &&
                        linear.in == 2 && linear.out == 2,
                    "BF16 mmproj reader preserves GGUF shape order and payload")) return false;
        for (int i = 0; i < 4; ++i)
            if (!expect(near(f32_from_bf16(view.data[i]), static_cast<float>(i + 1)), "BF16 mmproj payload value"))
                return false;
        const g::TemporalPatchWeights temporal = g::read_temporal_patch_weights(file);
        if (!expect(temporal.patch_w == 1 && temporal.patch_h == 1 && temporal.channels == 3 && temporal.inner == 3 &&
                        temporal.output == 2 && temporal.first.data != nullptr && temporal.second.data != nullptr &&
                        temporal.first.data != temporal.second.data,
                    "the two F32 temporal slabs stay separate through the GGUF reader")) return false;
        const float x0[6] = {1, 2, 3, 4, 5, 6}, x1[6] = {10, 20, 30, 40, 50, 60};
        const std::vector<float> distinct = g::apply_temporal_patch(x0, x1, 2, temporal);
        if (!expect(distinct == std::vector<float>{1414, 3232, 3232, 7777},
                    "paired frames apply W0*x0 + W1*x1 without summing the slabs")) return false;
        const std::vector<float> image = g::apply_temporal_patch(x0, x0, 1, temporal);
        if (!expect(image == std::vector<float>{154, 352},
                    "a duplicated image frame applies (W0+W1)*x in FP32")) return false;
        if (!throws([&] { (void)g::read_bf16_tensor(file, "v.patch_embd.weight"); },
                    "the F32 temporal slabs are not misread as BF16") ||
            !throws([&] { (void)g::read_f32_tensor(file, "mm.0.weight"); },
                    "the BF16 projector is not misread as F32"))
            return false;
        if (!throws([&] { (void)g::read_bf16_tensor(file, "missing.weight"); }, "missing mmproj tensor is rejected"))
            return false;
    } catch (const std::exception& e) {
        return expect(false, e.what());
    }
    return true;
}

bool test_preprocess() {
    const std::vector<float> rgb(3 * 2 * 2, 255.0f);
    const g::PreprocessedImage image = g::preprocess_rgb255(rgb, 2, 2, 2, 2, 4);
    if (!expect(image.grid.pixel_w == 4 && image.grid.pixel_h == 4 && image.grid.patch_w == 2 && image.grid.patch_h == 2 &&
                    image.grid.output_w == 1 && image.grid.output_h == 1 && image.rgb.size() == 3 * 4 * 4,
                "LANCZOS direct stretch produces the solved grid")) return false;
    if (!expect(std::all_of(image.rgb.begin(), image.rgb.end(), [](float v) { return near(v, 1.0f); }),
                "preprocessing normalizes RGB to [-1, 1]")) return false;
    const std::vector<float> extreme(3 * 1 * 10000, 0.0f);
    if (!throws([&] { (void)g::preprocess_rgb255(extreme, 1, 10000, 16, 2, 1); },
                "preprocessing refuses an over-budget fallback")) return false;
    return true;
}

struct SyntheticTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
    std::vector<uint8_t> data;
};

struct SyntheticMetadata {
    std::vector<std::pair<std::string, uint64_t>> integers;
    std::vector<std::pair<std::string, float>> floats;
    std::vector<std::pair<std::string, std::string>> strings;
};

void append_string(std::vector<uint8_t>& bytes, const std::string& value) {
    append_bytes(bytes, uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
}

uint64_t synthetic_elements(const std::vector<uint64_t>& shape) {
    uint64_t count = 1;
    for (const uint64_t dimension : shape) count *= dimension;
    return count;
}

float synthetic_value(int64_t index, int64_t salt, int kind) {
    const float base = static_cast<float>((index * 37 + salt * 11) % 17 - 8) / 32.0f;
    if (kind == 0) return base * 0.25f;
    if (kind == 1) return 1.0f + base;
    if (kind == 2) return base * 0.5f;
    return base;
}

SyntheticTensor synthetic_tensor(const std::string& name, const std::vector<uint64_t>& shape, uint32_t type,
                                 int64_t salt, int kind) {
    SyntheticTensor out{name, shape, type, {}};
    const uint64_t count = synthetic_elements(shape);
    for (uint64_t i = 0; i < count; ++i) {
        const float value = synthetic_value(static_cast<int64_t>(i), salt, kind);
        if (type == 30)
            append_bytes(out.data, bf16_from_f32(value));
        else
            append_bytes(out.data, value);
    }
    return out;
}

std::filesystem::path write_synthetic_gguf(const std::string& tag, const SyntheticMetadata& metadata,
                                           const std::vector<SyntheticTensor>& tensors) {
    std::vector<uint8_t> bytes;
    append_bytes(bytes, uint32_t{0x46554747});
    append_bytes(bytes, uint32_t{3});
    append_bytes(bytes, uint64_t{tensors.size()});
    append_bytes(bytes, uint64_t{metadata.integers.size() + metadata.floats.size() + metadata.strings.size()});
    for (const auto& [key, value] : metadata.integers) {
        append_string(bytes, key);
        append_bytes(bytes, uint32_t{4});
        append_bytes(bytes, static_cast<uint32_t>(value));
    }
    for (const auto& [key, value] : metadata.floats) {
        append_string(bytes, key);
        append_bytes(bytes, uint32_t{6});
        append_bytes(bytes, value);
    }
    for (const auto& [key, value] : metadata.strings) {
        append_string(bytes, key);
        append_bytes(bytes, uint32_t{8});
        append_string(bytes, value);
    }
    uint64_t offset = 0;
    for (const SyntheticTensor& tensor : tensors) {
        append_string(bytes, tensor.name);
        append_bytes(bytes, static_cast<uint32_t>(tensor.shape.size()));
        for (const uint64_t dimension : tensor.shape) append_bytes(bytes, dimension);
        append_bytes(bytes, tensor.type);
        append_bytes(bytes, offset);
        offset += tensor.data.size();
        offset = (offset + 31u) / 32u * 32u;
    }
    bytes.resize((bytes.size() + 31u) / 32u * 32u, 0);
    for (const SyntheticTensor& tensor : tensors) {
        bytes.insert(bytes.end(), tensor.data.begin(), tensor.data.end());
        bytes.resize((bytes.size() + 31u) / 32u * 32u, 0);
    }
    std::random_device random;
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        (tag + "_" + std::to_string(nonce) + "_" + std::to_string(random()) + ".gguf");
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create synthetic encoder mmproj");
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write synthetic encoder mmproj");
    return path;
}

g::VisionSpec tiny_vision_spec() {
    g::VisionSpec spec;
    spec.layers = 50;
    spec.width = 8;
    spec.ffn_width = 16;
    spec.heads = 2;
    spec.patch = 1;
    spec.merge = 2;
    spec.pos_grid = 2;
    spec.projector_hidden = 12;
    spec.text_width = 20;
    return spec;
}

std::filesystem::path make_encoder_mmproj_file(const g::VisionSpec& spec) {
    SyntheticMetadata metadata;
    metadata.integers = {{"clip.vision.block_count", static_cast<uint64_t>(spec.layers)},
                         {"clip.vision.embedding_length", static_cast<uint64_t>(spec.width)},
                         {"clip.vision.feed_forward_length", static_cast<uint64_t>(spec.ffn_width)},
                         {"clip.vision.attention.head_count", static_cast<uint64_t>(spec.heads)},
                         {"clip.vision.patch_size", static_cast<uint64_t>(spec.patch)},
                         {"clip.vision.spatial_merge_size", static_cast<uint64_t>(spec.merge)},
                         {"clip.vision.projection_dim", static_cast<uint64_t>(spec.text_width)}};
    metadata.floats = {{"clip.vision.attention.layer_norm_epsilon", spec.norm_eps}};
    metadata.strings = {{"clip.vision.projector_type", "muse-glimmer-1.5"}, {"general.architecture", "clip"}};
    std::vector<SyntheticTensor> tensors;
    const g::ProjectorShape projector = spec.projector();
    tensors.push_back(synthetic_tensor("mm.0.weight", {static_cast<uint64_t>(projector.fc1.in),
                                                       static_cast<uint64_t>(projector.fc1.out)}, 30, 8, 0));
    tensors.push_back(synthetic_tensor("mm.1.weight", {static_cast<uint64_t>(projector.fc2.in),
                                                       static_cast<uint64_t>(projector.fc2.out)}, 30, 9, 0));
    tensors.push_back(synthetic_tensor("mm.2.weight", {static_cast<uint64_t>(projector.fc3.in),
                                                       static_cast<uint64_t>(projector.fc3.out)}, 30, 10, 0));
    for (int64_t layer = 0; layer < spec.layers; ++layer) {
        const std::string prefix = "v.blk." + std::to_string(layer);
        const int64_t salt = 100 + layer * 20;
        const uint64_t width = static_cast<uint64_t>(spec.width);
        const uint64_t ffn = static_cast<uint64_t>(spec.ffn_width);
        tensors.push_back(synthetic_tensor(prefix + ".ln1.weight", {width}, 0, salt, 1));
        tensors.push_back(synthetic_tensor(prefix + ".ln1.bias", {width}, 0, salt + 1, 2));
        tensors.push_back(synthetic_tensor(prefix + ".ln2.weight", {width}, 0, salt + 2, 1));
        tensors.push_back(synthetic_tensor(prefix + ".ln2.bias", {width}, 0, salt + 3, 2));
        for (const auto& [suffix, salt_offset] : {std::pair<const char*, int64_t>{"attn_q", 4},
                                                  {"attn_k", 6}, {"attn_v", 8}, {"attn_out", 10}}) {
            tensors.push_back(synthetic_tensor(prefix + "." + suffix + ".weight", {width, width}, 30,
                                               salt + salt_offset, 0));
            tensors.push_back(synthetic_tensor(prefix + "." + suffix + ".bias", {width}, 0,
                                               salt + salt_offset + 1, 2));
        }
        tensors.push_back(synthetic_tensor(prefix + ".ffn_up.weight", {width, ffn}, 30, salt + 12, 0));
        tensors.push_back(synthetic_tensor(prefix + ".ffn_up.bias", {ffn}, 0, salt + 13, 2));
        tensors.push_back(synthetic_tensor(prefix + ".ffn_down.weight", {ffn, width}, 30, salt + 14, 0));
        tensors.push_back(synthetic_tensor(prefix + ".ffn_down.bias", {width}, 0, salt + 15, 2));
    }
    const uint64_t width = static_cast<uint64_t>(spec.width);
    tensors.push_back(synthetic_tensor("v.post_ln.weight", {width}, 0, 3, 1));
    tensors.push_back(synthetic_tensor("v.post_ln.bias", {width}, 0, 4, 2));
    tensors.push_back(synthetic_tensor("v.pre_ln.weight", {width}, 0, 1, 1));
    tensors.push_back(synthetic_tensor("v.pre_ln.bias", {width}, 0, 2, 2));
    const std::vector<uint64_t> patch_shape{static_cast<uint64_t>(spec.patch), static_cast<uint64_t>(spec.patch), 3,
                                            width};
    tensors.push_back(synthetic_tensor("v.patch_embd.weight", patch_shape, 0, 5, 3));
    tensors.push_back(synthetic_tensor("v.patch_embd.weight.1", patch_shape, 0, 6, 3));
    tensors.push_back(synthetic_tensor("v.position_embd.weight",
                                       {width, static_cast<uint64_t>(spec.pos_grid * spec.pos_grid)}, 0, 7, 3));
    return write_synthetic_gguf("vision_glimmer_encoder_test", metadata, tensors);
}

g::PreprocessedImage tiny_image(int64_t width, int64_t height, int64_t salt) {
    g::PreprocessedImage image;
    image.grid.pixel_w = width;
    image.grid.pixel_h = height;
    image.grid.patch_w = width;
    image.grid.patch_h = height;
    image.grid.output_w = width / 2;
    image.grid.output_h = height / 2;
    image.grid.max_output_tokens = image.grid.output_w * image.grid.output_h;
    image.rgb.resize(static_cast<size_t>(3 * width * height));
    for (size_t i = 0; i < image.rgb.size(); ++i) image.rgb[i] = synthetic_value(static_cast<int64_t>(i), salt, 3);
    return image;
}

void write_float_file(const std::filesystem::path& path, const std::vector<float>& values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write float fixture " + path.string());
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("cannot finish float fixture " + path.string());
}

bool test_encoder_helpers() {
    const std::vector<float> table_values = {10.0f, 20.0f, 30.0f, 40.0f};
    const g::F32TensorView table{table_values.data(), {1, 4}};
    const std::vector<float> position = g::resample_position_embeddings(table, 2, 4, 2);
    const std::vector<float> expected_position = {7.5f, 12.5f, 17.5f, 15.0f, 22.5f, 32.5f, 37.5f, 30.0f};
    if (!expect(position.size() == expected_position.size() &&
                    std::equal(position.begin(), position.end(), expected_position.begin(),
                               [](float a, float b) { return near(a, b, 1e-6f); }),
                "1.5 ij position resampling matches non-square half-pixel zero-padded reference values")) return false;

    g::PreprocessedImage image = tiny_image(2, 2, 0);
    std::iota(image.rgb.begin(), image.rgb.end(), 0.0f);
    const std::vector<float> patches = g::patchify_rgb(image, 1);
    if (!expect(patches == std::vector<float>{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11},
                "patchify uses raster patches with channel/y/x innermost")) return false;

    std::vector<float> rows(16);
    std::iota(rows.begin(), rows.end(), 0.0f);
    const std::vector<float> pooled = g::average_pool_rows(rows.data(), 4, 4, 1, 2);
    if (!expect(pooled == std::vector<float>{2.5f, 4.5f, 10.5f, 12.5f},
                "video average pool reduces contiguous 2 x 2 raster blocks")) return false;
    if (!throws([&] { (void)g::average_pool_rows(rows.data(), 4, 4, 1, 3); },
                "average pool rejects a grid not divisible by its factor")) return false;
    return true;
}

bool test_complete_encoder() {
    const g::VisionSpec expected = tiny_vision_spec();
    const std::filesystem::path path = make_encoder_mmproj_file(expected);
    const RemoveFile cleanup{path};
    try {
        const strata::GgufFile file(path.string());
        const g::VisionSpec spec = g::read_vision_spec(file);
        if (!expect(spec.layers == 50 && spec.width == 8 && spec.ffn_width == 16 && spec.heads == 2 &&
                        spec.head_dim() == 4 && spec.patch == 1 && spec.merge == 2 && spec.pos_grid == 2 &&
                        spec.projector_hidden == 12 && spec.text_width == 20 && spec.video_pool_factor == 2 &&
                        spec.video_max_frame_tokens == 256 && spec.video_max_frames == 600 && spec.video_fps == 2.0,
                    "metadata and directory shapes produce the complete tiny 1.5 vision spec")) return false;
        const g::VisionWeights weights = g::read_vision_weights(file, spec);
        if (!expect(weights.layers.size() == 50 && weights.patch.first.data != weights.patch.second.data &&
                        weights.position.data != nullptr && weights.projector.fc3.weight != nullptr,
                    "the loader reads all 50 layers and keeps both temporal slabs distinct")) return false;

        const g::PreprocessedImage first = tiny_image(4, 4, 31);
        const g::PreprocessedImage second = tiny_image(4, 4, 47);
        const g::VisionEncoding image = g::encode_image_host(first, weights);
        if (!expect(image.output_tokens == 4 && image.output_w == 2 && image.output_h == 2 && image.width == 32 &&
                        image.rows.size() == 128 &&
                        std::all_of(image.rows.begin(), image.rows.end(), [](float v) { return std::isfinite(v); }),
                    "the complete 50-layer image encoder returns one finite merged grid")) return false;
        const g::VisionEncoding duplicate = g::encode_pair_host(first, first, weights, 1);
        if (!expect(duplicate.rows == image.rows, "duplicating both temporal slots equals the image path exactly"))
            return false;
        const g::VisionEncoding pair = g::encode_pair_host(first, second, weights, 1);
        if (!expect(pair.rows.size() == image.rows.size() && pair.rows != image.rows,
                    "distinct temporal frames change the paired encoder output")) return false;
        const g::VisionEncoding video = g::encode_pair_host(first, second, weights, spec.video_pool_factor);
        if (!expect(video.output_tokens == 1 && video.output_w == 1 && video.output_h == 1 && video.width == 32 &&
                        video.rows.size() == 32 && video.rows != pair.rows &&
                        std::all_of(video.rows.begin(), video.rows.end(), [](float v) { return std::isfinite(v); }),
                    "1.5 video pooling precedes pixel shuffle and reduces the merged grid")) return false;

        const g::ProjectorShape projector = spec.projector();
        const std::vector<float> raw = g::project_raw(image.rows.data(), image.output_tokens, weights.projector,
                                                      projector);
        const std::vector<float> normalized = g::project(image.rows.data(), image.output_tokens, weights.projector,
                                                         projector);
        if (!expect(raw.size() == 80 && normalized.size() == 80 && raw != normalized &&
                        std::all_of(raw.begin(), raw.end(), [](float v) { return std::isfinite(v); }) &&
                        std::all_of(normalized.begin(), normalized.end(), [](float v) { return std::isfinite(v); }),
                    "the complete encoder feeds distinct raw-fc3 and normalized reference projector paths"))
            return false;
        if (!throws([&] { (void)g::encode_pair_host(first, second, weights, 3); },
                    "the encoder rejects a grid not divisible by merge times pool")) return false;
        g::PreprocessedImage mismatched = second;
        mismatched.grid.patch_w = 2;
        mismatched.grid.pixel_w = 2;
        mismatched.rgb.resize(3 * 2 * 4);
        if (!throws([&] { (void)g::encode_pair_host(first, mismatched, weights, 1); },
                    "the encoder rejects mismatched temporal-pair grids")) return false;
    } catch (const std::exception& e) {
        return expect(false, e.what());
    }
    return true;
}

bool test_real_artifact(const std::string& path, const std::string& dump_prefix) {
    try {
        const strata::GgufFile file(path);
        const g::VisionSpec spec = g::read_vision_spec(file);
        if (!expect(spec.layers == 50 && spec.width == 1536 && spec.ffn_width == 8960 && spec.heads == 16 &&
                        spec.head_dim() == 96 && spec.patch == 14 && spec.merge == 2 && spec.pos_grid == 32 &&
                        spec.projector_hidden == 4096 && spec.text_width == 6656 && spec.video_pool_factor == 2 &&
                        spec.video_max_frame_tokens == 256 && spec.video_max_frames == 600 && spec.video_fps == 2.0 &&
                        near(spec.norm_eps, 1e-5f, 1e-12f),
                    "the pinned real mmproj matches every 1.5 runtime constant")) return false;
        const g::VisionWeights weights = g::read_vision_weights(file, spec);
        if (!expect(weights.layers.size() == 50 && weights.patch.patch_w == 14 && weights.patch.output == 1536 &&
                        weights.position.shape == std::vector<int64_t>{1536, 1024},
                    "the pinned real mmproj loads the complete runtime weight directory")) return false;

        g::PreprocessedImage image;
        image.grid.pixel_w = 28;
        image.grid.pixel_h = 28;
        image.grid.patch_w = 2;
        image.grid.patch_h = 2;
        image.grid.output_w = 1;
        image.grid.output_h = 1;
        image.grid.max_output_tokens = 1;
        image.rgb.resize(3 * 28 * 28);
        for (size_t i = 0; i < image.rgb.size(); ++i) image.rgb[i] = synthetic_value(static_cast<int64_t>(i), 91, 3);
        const g::VisionEncoding encoded = g::encode_image_host(image, weights);
        if (!expect(encoded.output_tokens == 1 && encoded.width == 6144 && encoded.rows.size() == 6144 &&
                        std::all_of(encoded.rows.begin(), encoded.rows.end(), [](float v) { return std::isfinite(v); }),
                    "the real 50-layer mmproj completes a finite host image encode")) return false;
        const std::vector<float> raw = g::project_raw(encoded.rows.data(), encoded.output_tokens, weights.projector,
                                                      spec.projector());
        const std::vector<float> normalized = g::project(encoded.rows.data(), encoded.output_tokens,
                                                         weights.projector, spec.projector());
        if (!expect(raw.size() == 6656 && normalized.size() == 6656 && raw != normalized &&
                        std::all_of(raw.begin(), raw.end(), [](float v) { return std::isfinite(v); }) &&
                        std::all_of(normalized.begin(), normalized.end(), [](float v) { return std::isfinite(v); }),
                    "the real mmproj produces finite raw-fc3 and normalized reference outputs")) return false;
        if (!dump_prefix.empty()) {
            write_float_file(dump_prefix + ".input.f32", image.rgb);
            write_float_file(dump_prefix + ".encoder.f32", encoded.rows);
            write_float_file(dump_prefix + ".raw.f32", raw);
            write_float_file(dump_prefix + ".normalized.f32", normalized);
        }
    } catch (const std::exception& e) {
        return expect(false, e.what());
    }
    return true;
}

#ifdef STRATA_GLIMMER_RUNTIME_TEST
bool test_vision_interface() {
    const std::filesystem::path path = make_encoder_mmproj_file(tiny_vision_spec());
    const RemoveFile cleanup{path};
    try {
        strata::core::Vision vision;
        std::string error;
        if (!expect(vision.open_cpu(path.string(), 1, error), error.c_str())) return false;
        if (!expect(vision.glimmer() && vision.dim() == 20 && vision.patch() == 1 && vision.merge() == 2 &&
                        vision.video_pool_factor() == 2 && vision.video_max_frame_tokens() == 256 && !vision.cpu_i8(),
                    "Vision::open_cpu exposes the Glimmer geometry and BF16 host path")) return false;

        const strata::GgufFile file(path.string());
        const g::VisionWeights weights = g::read_vision_weights(file);
        const g::PreprocessedImage first = tiny_image(4, 4, 31);
        const g::PreprocessedImage second = tiny_image(4, 4, 47);
        const auto projected = [&](const g::VisionEncoding& encoded) {
            return g::project_raw(encoded.rows.data(), encoded.output_tokens, weights.projector,
                                  weights.spec.projector());
        };
        const g::VisionEncoding expected_image = g::encode_image_host(first, weights);
        const strata::core::VisionOut image = vision.encode(first.rgb.data(), 4, 4);
        if (!expect(image.rows == 4 && image.dim == 20 && image.grid_w == 2 && image.grid_h == 2 &&
                        image.main == projected(expected_image),
                    "Vision::encode matches the complete host image path and emits raw fc3")) return false;

        const g::VisionEncoding expected_pair = g::encode_pair_host(first, second, weights, 1);
        const strata::core::VisionOut pair = vision.encode_pair(first.rgb.data(), second.rgb.data(), 4, 4, false);
        if (!expect(pair.rows == 4 && pair.main == projected(expected_pair),
                    "Vision::encode_pair preserves distinct temporal frames")) return false;
        const g::VisionEncoding expected_video = g::encode_pair_host(first, second, weights, 2);
        const strata::core::VisionOut video = vision.encode_pair(first.rgb.data(), second.rgb.data(), 4, 4, true);
        if (!expect(video.rows == 1 && video.grid_w == 1 && video.grid_h == 1 && video.main == projected(expected_video),
                    "Vision::encode_pair applies 1.5 video pooling before pixel shuffle")) return false;

        strata::core::Vision staged;
        std::string staged_error;
        if (!expect(staged.open_staged(path.string(), staged_error), staged_error.c_str())) return false;
        const std::vector<uint64_t> blocks = staged.staged_block_sizes(16);
        if (!expect(staged.staged() && staged.glimmer() && staged.dim() == 20 && staged.video_pool_factor() == 2 &&
                        !blocks.empty() && staged.arena_bytes(16) > 0,
                    "Vision::open_staged stages the Glimmer GPU graph and reports arena block sizes")) return false;
    } catch (const std::exception& e) {
        return expect(false, e.what());
    }
    return true;
}

bool test_vision_gpu_parity(const std::string& real_mmproj) {
    void* stream = strata::core::Runtime::get().create_stream();
    strata::prefill::Gemm::prepare();
    strata::prefill::Gemm::settle();
    struct GemmGuard {
        ~GemmGuard() { strata::prefill::Gemm::finish(); }
    } gemm_guard;

    auto cosine = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += (double) a[i] * (double) b[i];
            na += (double) a[i] * (double) a[i];
            nb += (double) b[i] * (double) b[i];
        }
        return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> float {
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
        return m;
    };

    auto alloc_spans = [&](const std::vector<uint64_t>& sizes, std::vector<void*>& owned,
                           std::vector<std::pair<uint8_t*, uint64_t>>& spans) -> bool {
        // Pack into <= 512 MiB device allocations so Intel L0 single-allocation limits are never hit.
        constexpr uint64_t kSpanCap = 512ull << 20;
        uint64_t cur = 0;
        auto flush = [&]() -> bool {
            if (cur == 0) return true;
            void* p = strata::gpu::alloc_device((size_t) cur);
            if (!p) return false;
            owned.push_back(p);
            spans.push_back({static_cast<uint8_t*>(p), cur});
            cur = 0;
            return true;
        };
        for (uint64_t s : sizes) {
            const uint64_t aligned = (s + 255u) & ~uint64_t(255u);
            if (cur > 0 && cur + aligned > kSpanCap) {
                if (!flush()) return false;
            }
            cur += aligned;
            if (cur >= kSpanCap) {
                if (!flush()) return false;
            }
        }
        return flush();
    };

    // 1. Synthetic mmproj: GPU direct + staged-loan vs CPU FP32 host reference (image + pair + video).
    {
        const std::filesystem::path path = make_encoder_mmproj_file(tiny_vision_spec());
        const RemoveFile cleanup{path};
        strata::core::Vision cpu_v, gpu_v, staged_v;
        std::string err;
        if (!expect(cpu_v.open_cpu(path.string(), 1, err), err.c_str())) return false;
        if (!expect(gpu_v.open(path.string(), stream, err), err.c_str())) return false;
        if (!expect(staged_v.open_staged(path.string(), err), err.c_str())) return false;
        const g::PreprocessedImage first = tiny_image(4, 4, 31);
        const g::PreprocessedImage second = tiny_image(4, 4, 47);

        const strata::core::VisionOut cpu_img = cpu_v.encode(first.rgb.data(), 4, 4);
        const strata::core::VisionOut gpu_img = gpu_v.encode(first.rgb.data(), 4, 4);
        const strata::core::VisionOut cpu_vid = cpu_v.encode_pair(first.rgb.data(), second.rgb.data(), 4, 4, true);
        const strata::core::VisionOut gpu_vid = gpu_v.encode_pair(first.rgb.data(), second.rgb.data(), 4, 4, true);

        const float img_md = max_diff(cpu_img.main, gpu_img.main);
        const float vid_md = max_diff(cpu_vid.main, gpu_vid.main);
        const double img_cos = cosine(cpu_img.main, gpu_img.main);
        const double vid_cos = cosine(cpu_vid.main, gpu_vid.main);
        std::printf("vision_glimmer_gpu synth: img max_diff=%.6f cos=%.6f; vid max_diff=%.6f cos=%.6f\n",
                    img_md, img_cos, vid_md, vid_cos);
        if (!expect(gpu_img.rows == cpu_img.rows && gpu_img.dim == cpu_img.dim && img_md < 2e-3f && img_cos > 0.99,
                    "GPU Glimmer image encode matches host FP32 reference")) return false;
        if (!expect(gpu_vid.rows == cpu_vid.rows && gpu_vid.dim == cpu_vid.dim && vid_md < 2e-3f && vid_cos > 0.97,
                    "GPU Glimmer video encode_pair matches host FP32 reference")) return false;

        // Staged loan attach -> encode -> encode_pair -> detach
        std::vector<void*> owned;
        std::vector<std::pair<uint8_t*, uint64_t>> spans;
        struct FreeSpans {
            std::vector<void*>& ptrs;
            ~FreeSpans() { for (void* p : ptrs) strata::gpu::free(p); }
        } free_spans{owned};
        if (!expect(alloc_spans(staged_v.staged_block_sizes(16), owned, spans), "allocate staged spans")) return false;
        if (!expect(staged_v.attach(stream, spans, 16, err), err.c_str())) return false;
        const strata::core::VisionOut st_img = staged_v.encode(first.rgb.data(), 4, 4);
        const strata::core::VisionOut st_vid = staged_v.encode_pair(first.rgb.data(), second.rgb.data(), 4, 4, true);
        staged_v.detach();
        const float st_img_md = max_diff(gpu_img.main, st_img.main);
        const float st_vid_md = max_diff(gpu_vid.main, st_vid.main);
        std::printf("vision_glimmer_staged synth vs gpu: img max_diff=%.6f; vid max_diff=%.6f\n", st_img_md, st_vid_md);
        if (!expect(st_img_md < 1e-4f && st_vid_md < 1e-4f,
                    "Staged-loan Glimmer encode matches direct GPU encode")) return false;
    }

    // 2. Real mmproj (if supplied): GPU + staged-loan vs CPU FP32 host on small image (56x56) and video (56x56).
    if (!real_mmproj.empty()) {
        strata::core::Vision cpu_v, staged_v;
        auto gpu_v = std::make_unique<strata::core::Vision>();
        std::string err;
        if (!expect(cpu_v.open_cpu(real_mmproj, 1, err), err.c_str())) return false;
        if (!expect(gpu_v->open(real_mmproj, stream, err), err.c_str())) return false;
        const int64_t side = 56;
        const g::PreprocessedImage first = tiny_image(side, side, 101);
        const g::PreprocessedImage second = tiny_image(side, side, 203);
        const strata::core::VisionOut cpu_img = cpu_v.encode(first.rgb.data(), side, side);
        const strata::core::VisionOut gpu_img = gpu_v->encode(first.rgb.data(), side, side);
        const strata::core::VisionOut cpu_vid = cpu_v.encode_pair(first.rgb.data(), second.rgb.data(), side, side, true);
        const strata::core::VisionOut gpu_vid = gpu_v->encode_pair(first.rgb.data(), second.rgb.data(), side, side, true);
        const float img_md = max_diff(cpu_img.main, gpu_img.main);
        const float vid_md = max_diff(cpu_vid.main, gpu_vid.main);
        const double img_cos = cosine(cpu_img.main, gpu_img.main);
        const double vid_cos = cosine(cpu_vid.main, gpu_vid.main);
        std::printf("vision_glimmer_gpu real(%lldx%lld): img rows=%lld max_diff=%.5f cos=%.6f; vid rows=%lld max_diff=%.5f cos=%.6f\n",
                    (long long) side, (long long) side, (long long) gpu_img.rows, img_md, img_cos,
                    (long long) gpu_vid.rows, vid_md, vid_cos);
        if (!expect(gpu_img.rows == 4 && gpu_img.dim == 6656 && img_cos > 0.995,
                    "Real mmproj GPU image encode matches host FP32 reference")) return false;
        if (!expect(gpu_vid.rows == 1 && gpu_vid.dim == 6656 && vid_cos > 0.995,
                    "Real mmproj GPU video encode_pair matches host FP32 reference")) return false;

        // Also exercise multi-window (non-global sparse layers, >32x32 patches = 476x476 -> 34x34 patches, ragged windows)
        const int64_t big_side = 476;
        const g::PreprocessedImage big_img = tiny_image(big_side, big_side, 77);
        const strata::core::VisionOut gpu_big = gpu_v->encode(big_img.rgb.data(), big_side, big_side);
        bool all_finite = !gpu_big.main.empty();
        for (float v : gpu_big.main) if (!std::isfinite(v)) { all_finite = false; break; }
        std::printf("vision_glimmer_gpu real ragged(%lldx%lld): rows=%lld grid=%lldx%lld finite=%d\n",
                    (long long) big_side, (long long) big_side, (long long) gpu_big.rows,
                    (long long) gpu_big.grid_w, (long long) gpu_big.grid_h, all_finite ? 1 : 0);
        if (!expect(gpu_big.rows == 17 * 17 && gpu_big.dim == 6656 && all_finite,
                    "Real mmproj GPU handles ragged sparse-window grids (>32x32 patches)")) return false;

        // Free gpu_v before staged test to avoid holding two 4 GB copies at once.
        gpu_v.reset();
        if (!expect(staged_v.open_staged(real_mmproj, err), err.c_str())) return false;
        std::vector<void*> owned;
        std::vector<std::pair<uint8_t*, uint64_t>> spans;
        struct FreeSpans {
            std::vector<void*>& ptrs;
            ~FreeSpans() { for (void* p : ptrs) strata::gpu::free(p); }
        } free_spans{owned};
        if (!expect(alloc_spans(staged_v.staged_block_sizes(16), owned, spans), "allocate real staged spans")) return false;
        if (!expect(staged_v.attach(stream, spans, 16, err), err.c_str())) return false;
        const strata::core::VisionOut st_img = staged_v.encode(first.rgb.data(), side, side);
        const strata::core::VisionOut st_vid = staged_v.encode_pair(first.rgb.data(), second.rgb.data(), side, side, true);
        staged_v.detach();
        const float st_img_md = max_diff(gpu_img.main, st_img.main);
        const float st_vid_md = max_diff(gpu_vid.main, st_vid.main);
        std::printf("vision_glimmer_staged real vs gpu: img max_diff=%.6f; vid max_diff=%.6f\n", st_img_md, st_vid_md);
        if (!expect(st_img_md < 1e-3f && st_vid_md < 1e-3f,
                    "Real mmproj staged-loan matches direct GPU encode")) return false;
    }
    return true;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
        if (!test_grid()) return 1;
        if (!test_host_inputs()) return 1;
        if (!test_layers_and_dispatch()) return 1;
        if (!test_rope()) return 1;
        if (!test_attention()) return 1;
        if (!test_pixel_shuffle()) return 1;
        if (!test_projector_and_bf16()) return 1;
        if (!test_mmproj_reader()) return 1;
        if (!test_preprocess()) return 1;
        if (!test_encoder_helpers()) return 1;
        if (!test_complete_encoder()) return 1;
#ifdef STRATA_GLIMMER_RUNTIME_TEST
        bool run_gpu = false;
        std::vector<std::string> pos_args;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--gpu") == 0) run_gpu = true;
            else pos_args.emplace_back(argv[i]);
        }
        if (!test_vision_interface()) return 1;
        if (run_gpu && !test_vision_gpu_parity(pos_args.empty() ? "" : pos_args[0])) return 1;
        if (!run_gpu && !pos_args.empty() &&
            !test_real_artifact(pos_args[0], pos_args.size() > 1 ? pos_args[1] : ""))
            return 1;
#else
        if (argc > 1 && !test_real_artifact(argv[1], argc > 2 ? argv[2] : "")) return 1;
#endif
        std::printf("vision_glimmer_test OK (%d checks)\n", g_checks);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vision_glimmer_test FAIL: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "vision_glimmer_test FAIL: unknown exception\n");
        return 1;
    }
}
