// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Regression test for NemoChonk AutoRoundG64Rot128 prefill (T > 8) vs decode (T = 1) and vs an exact
// de-rotated F32 reference pack.  Covers narrow F32 prompt copies (ssm_alpha, ssm_beta) in both fused
// (NC_AR64_FUSED=1) and unfused (NC_AR64_FUSED=0) GDP paths so a Hadamard rotation mismatch on w.f32
// cannot go undetected.
// Returns 77 (CTest SKIP_RETURN_CODE) when no SYCL GPU is available.
#include "strata/artifact/xeway_native.hpp"
#include "strata/artifact/xeway_tensor_store.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/nemochonk.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/autoround_g64.hpp"
#include "strata/kernels/f16_bits.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace gpu = strata::gpu;
namespace k = strata::kernels;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

float prng(uint64_t& st) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = (uint32_t) (st >> 32);
    return ((float) (u & 0xffffff) / (float) 0x800000 - 1.0f);
}

void host_hadamard128(float* v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
    constexpr float s = 0.08838834764831845f;   // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

void compare_vecs(const std::vector<float>& a, const std::vector<float>& b, float max_abs_tol, double min_cos,
                  const char* what) {
    if (a.size() != b.size() || a.empty()) {
        std::fprintf(stderr, "%s: size mismatch %zu vs %zu\n", what, a.size(), b.size());
        check(false, what);
        return;
    }
    float max_abs = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::fprintf(stderr, "%s: non-finite at %zu\n", what, i);
            check(false, what);
            return;
        }
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
    if (max_abs > max_abs_tol || cos < min_cos) {
        std::fprintf(stderr, "%s: max_abs=%.6f (tol %.6f) cos=%.7f (min %.7f)\n",
                     what, max_abs, max_abs_tol, cos, min_cos);
        check(false, what);
        return;
    }
    std::printf("  ok: %-58s (cos=%.7f, max_abs=%.6f)\n", what, cos, max_abs);
    check(true, what);
}

void write_synthetic_pack(const std::filesystem::path& dir, bool use_ar64_gdp) {
    std::filesystem::create_directories(dir);
    std::ofstream manifest(dir / "xeway_model.json");
    manifest << "{\"format\":\"xeway-native-nemochonk-v1\"}\n";
    manifest.close();

    // 2 trunk blocks (0: GDP + dense FFN, 1: MQA + MoE), matching read_nemochonk_spec_meta (R = 3).
    // N=128, NH=16, HD=256, IH=4, ID=128, TOP=8.
    // GDP: H=2, D=128, V=64, R=3, KC=4 -> QW=256, KW=768, VW=384, C=1408 (divisible by 128).
    // Narrow matrices: ssm_alpha [128, 2] and ssm_beta [128, 6] (n_out % 16 != 0 && n_out <= 256 -> w.f32 built).
    // Wide AR64 matrices: q [128, 256], k [128, 768], v [128, 384], gate [128, 128], o [128, 128] (all % 128 == 0).
    constexpr int64_t N = 128, NH = 16, HD = 256, IH = 4, ID = 128, TOP = 8;
    constexpr int64_t H = 2, D = 128, V = 64, R = 3, KC = 4;
    constexpr int64_t QW = H * D, KW = QW * R, VW = H * V * R, C = QW + KW + VW;
    constexpr int64_t E = 4, K = 2, L = 128, FE = 128, FD = 128, VOCAB = 64;

    {
        std::ofstream meta(dir / "model.meta");
        meta << "general.architecture string nemochonk\n"
             << "nemochonk.block_count u32 2\n"
             << "nemochonk.nextn_predict_layers u32 0\n"
             << "nemochonk.context_length u32 256\n"
             << "nemochonk.embedding_length u32 " << N << "\n"
             << "nemochonk.attention.head_count u32 " << NH << "\n"
             << "nemochonk.attention.head_count_kv array_u32 0,1\n"
             << "nemochonk.attention.key_length u32 " << HD << "\n"
             << "nemochonk.attention.value_length u32 " << HD << "\n"
             << "nemochonk.attention.layer_norm_rms_epsilon f32 1e-5\n"
             << "nemochonk.attention.layer_norm_epsilon f32 1e-5\n"
             << "nemochonk.attention.indexer.head_count u32 " << IH << "\n"
             << "nemochonk.attention.indexer.key_length u32 " << ID << "\n"
             << "nemochonk.attention.indexer.top_k u32 " << TOP << "\n"
             << "nemochonk.ssm.conv_kernel u32 " << KC << "\n"
             << "nemochonk.ssm.state_size u32 " << D << "\n"
             << "nemochonk.ssm.group_count u32 " << H << "\n"
             << "nemochonk.ssm.time_step_rank u32 " << H << "\n"
             << "nemochonk.ssm.inner_size u32 " << (H * V) << "\n"
             << "nemochonk.hyper_connection.count u32 3\n"
             << "nemochonk.feed_forward_length array_u32 " << FD << ",0\n"
             << "nemochonk.expert_feed_forward_length array_u32 0," << FE << "\n"
             << "nemochonk.expert_count u32 " << E << "\n"
             << "nemochonk.expert_used_count u32 " << K << "\n"
             << "nemochonk.expert_shared_count u32 1\n"
             << "nemochonk.moe_latent_size u32 " << L << "\n"
             << "nemochonk.expert_weights_norm bool 1\n"
             << "nemochonk.expert_weights_scale f32 1.0\n"
             << "nemochonk.expert_gating_func u32 2\n"
             << "nemochonk.router_bias_space string score\n";
    }

    std::ofstream bin(dir / "tensors.bin", std::ios::binary);
    std::ofstream txt(dir / "tensors.txt");
    txt << "# xeway native tensor index v1\n";
    uint64_t offset = 0, seed = 0x13572468ULL;

    auto align64 = [&]() {
        const uint64_t pad = (64 - (offset % 64)) % 64;
        if (pad) {
            const char zeros[64] = {};
            bin.write(zeros, (std::streamsize) pad);
            offset += pad;
        }
    };
    auto add_f32_raw = [&](const std::string& name, const std::vector<int64_t>& shape,
                           const std::vector<float>& vals) {
        align64();
        std::string sh;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) sh += ',';
            sh += std::to_string(shape[i]);
        }
        const uint64_t bytes = vals.size() * sizeof(float);
        bin.write(reinterpret_cast<const char*>(vals.data()), (std::streamsize) bytes);
        txt << name << " F32 " << sh << " " << offset << " " << bytes << "\n";
        offset += bytes;
    };
    auto add_f32 = [&](const std::string& name, const std::vector<int64_t>& shape, float scale = 0.05f,
                       float diag_add = 0.0f) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<float> vals((size_t) n);
        for (int64_t i = 0; i < n; ++i) vals[(size_t) i] = prng(seed) * scale + diag_add;
        add_f32_raw(name, shape, vals);
    };
    auto add_q8 = [&](const std::string& name, const std::vector<int64_t>& shape, float scale = 0.05f) {
        align64();
        const int64_t cols = shape[0];
        int64_t rows = 1;
        std::string sh;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) sh += ',';
            sh += std::to_string(shape[i]);
            if (i > 0) rows *= shape[i];
        }
        const size_t row_b = ggml_row_size(GGML_TYPE_Q8_0, cols);
        std::vector<float> f((size_t) cols);
        std::vector<uint8_t> q(row_b);
        const uint64_t bytes = (uint64_t) rows * row_b;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) f[(size_t) c] = prng(seed) * scale;
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), q.data(), 0, 1, cols, nullptr);
            bin.write(reinterpret_cast<const char*>(q.data()), (std::streamsize) row_b);
        }
        txt << name << " Q8_0 " << sh << " " << offset << " " << bytes << "\n";
        offset += bytes;
    };
    // Generates an AutoRoundG64Rot128 matrix W' = W R deterministically from `seed`.
    // When use_ar64_gdp is true, writes the raw AutoRoundG64Rot128 payload; when false, dequantizes W' and
    // de-rotates W = W' R into an exact F32 matrix so both packs represent the exact same linear operator W.
    auto add_gdp_linear = [&](const std::string& name, int64_t n_in, int64_t n_out, float scale) {
        const size_t groups = (size_t) (n_in / k::autoround_g64::kGroup);
        const size_t row_b = k::autoround_g64::row_bytes(n_in);
        std::vector<uint8_t> packed((size_t) n_out * row_b);
        std::vector<float> derot((size_t) n_out * (size_t) n_in);
        for (int64_t r = 0; r < n_out; ++r) {
            uint8_t* prow = packed.data() + (size_t) r * row_b;
            float* frow = derot.data() + (size_t) r * (size_t) n_in;
            for (size_t g = 0; g < groups; ++g) {
                uint8_t* blk = prow + g * k::autoround_g64::kBlockBytes;
                const float raw_scale = scale * (0.5f + 0.5f * std::fabs(prng(seed)));
                const uint16_t sbits = k::f16_from_f32(raw_scale);
                const float d = k::f32_from_f16(sbits);
                blk[32] = (uint8_t) (sbits & 0xFFu);
                blk[33] = (uint8_t) (sbits >> 8);
                for (int j = 0; j < 32; ++j) {
                    const uint8_t c0 = (uint8_t) (std::clamp((int) std::lrint(prng(seed) * 7.0f) + 8, 0, 15));
                    const uint8_t c1 = (uint8_t) (std::clamp((int) std::lrint(prng(seed) * 7.0f) + 8, 0, 15));
                    blk[j] = (uint8_t) (c0 | (c1 << 4));
                    frow[g * 64 + (size_t) (2 * j)] = ((float) c0 - 8.0f) * d;
                    frow[g * 64 + (size_t) (2 * j + 1)] = ((float) c1 - 8.0f) * d;
                }
            }
            for (int64_t b = 0; b < n_in; b += 128) host_hadamard128(frow + b);
        }
        if (use_ar64_gdp) {
            align64();
            const uint64_t bytes = packed.size();
            bin.write(reinterpret_cast<const char*>(packed.data()), (std::streamsize) bytes);
            txt << name << " AutoRoundG64Rot128 " << n_in << "," << n_out << " " << offset << " " << bytes << "\n";
            offset += bytes;
        } else {
            add_f32_raw(name, {n_in, n_out}, derot);
        }
    };

    add_q8("token_embd.weight", {N, VOCAB}, 0.5f);
    add_f32("hc_head_read.weight", {3}, 0.0f, 0.33f);
    add_f32("output_norm.weight", {N}, 0.02f, 1.0f);
    add_q8("output.weight", {N, VOCAB}, 0.15f);

    // Block 0: GDP (with all 7 projections as AutoRoundG64Rot128 vs de-rotated F32) + dense FFN.
    add_f32("blk.0.attn_norm.weight", {N}, 0.05f, 1.0f);
    add_f32("blk.0.hc_attn_read.weight", {3}, 0.0f, 0.33f);
    add_f32("blk.0.hc_attn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32("blk.0.hc_attn_write.weight", {3}, 0.0f, 0.3f);
    add_gdp_linear("blk.0.attn_q.weight", N, QW, 0.06f);
    add_gdp_linear("blk.0.attn_k.weight", N, KW, 0.06f);
    add_gdp_linear("blk.0.attn_v.weight", N, VW, 0.06f);
    add_gdp_linear("blk.0.attn_output.weight", H * V, N, 0.06f);
    add_gdp_linear("blk.0.attn_gate.weight", N, H * V, 0.08f);
    // Give ssm_alpha and ssm_beta strong non-trivial weights so gate corruption has large observable impact.
    add_gdp_linear("blk.0.ssm_alpha.weight", N, H, 0.18f);
    add_gdp_linear("blk.0.ssm_beta.weight", N, H * R, 0.20f);
    add_f32("blk.0.ssm_conv1d.weight", {KC * C}, 0.15f);
    add_f32("blk.0.ssm_dt.bias", {H}, 0.1f, 0.2f);
    add_f32("blk.0.ssm_a.weight", {H}, 0.0f, -0.6f);
    add_f32("blk.0.ssm_norm.weight", {H * V}, 0.05f, 1.0f);
    add_f32("blk.0.hc_ffn_read.weight", {3}, 0.0f, 0.33f);
    add_f32("blk.0.hc_ffn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32("blk.0.hc_ffn_write.weight", {3}, 0.0f, 0.15f);
    add_f32("blk.0.ffn_norm.weight", {N}, 0.05f, 1.0f);
    add_f32("blk.0.ffn_up.weight", {N, FD}, 0.06f);
    add_f32("blk.0.ffn_down.weight", {FD, N}, 0.06f);

    // Block 1: MQA + MoE
    const std::string p = "blk.1.";
    add_f32(p + "attn_norm.weight", {N}, 0.05f, 1.0f);
    add_f32(p + "hc_attn_read.weight", {3}, 0.0f, 0.33f);
    add_f32(p + "hc_attn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32(p + "hc_attn_write.weight", {3}, 0.0f, 0.15f);
    add_f32(p + "hc_ffn_read.weight", {3}, 0.0f, 0.33f);
    add_f32(p + "hc_ffn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32(p + "hc_ffn_write.weight", {3}, 0.0f, 0.15f);
    add_f32(p + "hc_moe_read.weight", {3}, 0.0f, 0.33f);
    add_f32(p + "attn_q.weight", {N, NH * HD}, 0.05f);
    add_f32(p + "attn_k.weight", {N, HD}, 0.05f);
    add_f32(p + "attn_v.weight", {N, HD}, 0.05f);
    add_f32(p + "attn_output.weight", {NH * HD, N}, 0.05f);
    add_f32(p + "indexer.attn_q_b.weight", {N, IH * ID}, 0.05f);
    add_f32(p + "indexer.attn_k.weight", {N, ID}, 0.05f);
    add_f32(p + "indexer.proj.weight", {N, IH}, 0.05f);
    add_f32(p + "indexer.q_norm.weight", {N}, 0.02f, 1.0f);
    add_f32(p + "indexer.q_norm.bias", {N}, 0.01f);
    add_f32(p + "indexer.k_norm.weight", {ID}, 0.02f, 1.0f);
    add_f32(p + "indexer.k_norm.bias", {ID}, 0.01f);
    add_f32(p + "ffn_norm.weight", {N}, 0.02f, 1.0f);
    add_f32(p + "ffn_pre_exp_norm.weight", {N}, 0.02f, 1.0f);
    add_f32(p + "ffn_gate_inp.weight", {N, E}, 0.05f);
    add_f32(p + "exp_probs_b.bias", {E}, 0.01f);
    add_f32(p + "ffn_routed_norm.weight", {L}, 0.02f, 1.0f);
    add_f32(p + "ffn_latent_down.weight", {N, L}, 0.05f);
    add_f32(p + "ffn_latent_up.weight", {L, N}, 0.05f);
    add_f32(p + "ffn_up_shexp.weight", {N, FE}, 0.05f);
    add_f32(p + "ffn_down_shexp.weight", {FE, N}, 0.05f);
    add_q8(p + "ffn_up_exps.weight", {L, FE, E}, 0.05f);
    add_q8(p + "ffn_down_exps.weight", {FE, L, E}, 0.05f);
}

bool load_pack(const std::filesystem::path& dir, strata::core::NemoChonk& nc, strata::ModelSpec& spec,
               std::string& err) {
    strata::artifact::NativeTensorStore store(dir.string());
    strata::artifact::XewayMeta xm;
    if (!strata::artifact::read_xeway_meta((dir / "model.meta").string(), xm, err) ||
        !strata::artifact::read_model_spec_meta(xm, spec, err))
        return false;
    strata::core::NemoChonk::Options opt;
    opt.cells = 64;
    opt.chunk = 32;
    opt.max_t = 4;
    opt.slots = 1;
    return nc.load(store, spec, opt, err);
}

void capture_gdp_out(strata::core::NemoChonk& nc, std::vector<float>& dst) {
    dst.clear();
    nc.set_dump([&](const char* name, int64_t layer, const float* dev_ptr, int64_t width, int64_t nrows) {
        if (layer == 0 && std::strcmp(name, "gdp_out") == 0) {
            const size_t n = (size_t) (width * nrows);
            const size_t off = dst.size();
            dst.resize(off + n);
            gpu::copy(dst.data() + off, dev_ptr, n * sizeof(float));
        }
    });
}

void run_parity() {
    const auto base = std::filesystem::temp_directory_path() /
                      ("xeway-nc-ar64-prefill-" + std::to_string((long long) ::getpid()));
    const auto ar_dir = base / "ar64";
    const auto ref_dir = base / "f32ref";
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{base};

    write_synthetic_pack(ar_dir, /*use_ar64_gdp=*/true);
    write_synthetic_pack(ref_dir, /*use_ar64_gdp=*/false);

    strata::core::NemoChonk nc_ar, nc_ref;
    strata::ModelSpec spec_ar, spec_ref;
    std::string err;
    check(load_pack(ar_dir, nc_ar, spec_ar, err), ("load AR64 pack (" + err + ")").c_str());
    check(load_pack(ref_dir, nc_ref, spec_ref, err), ("load de-rotated F32 ref pack (" + err + ")").c_str());
    if (failures) return;

    // 16 tokens > row_exact_rows() (= 8), exercising the prompt prefill path (ar_pre / w.f32 f32_gemm_rows).
    const std::vector<int32_t> tokens{1, 7, 13, 21, 5, 33, 42, 18, 9, 27, 60, 14, 3, 55, 29, 48};
    const size_t vocab = (size_t) nc_ar.vocab();

    std::vector<float> lg_ar_pre(vocab), lg_ref_pre(vocab), lg_ar_dec(vocab), lg_ref_dec(vocab);
    std::vector<float> gdp_ar_pre, gdp_ref_pre, gdp_ar_dec, gdp_ref_dec;

    // 1) Chunk prefill (T = 16): AR64 vs exact de-rotated F32 reference.
    capture_gdp_out(nc_ar, gdp_ar_pre);
    check(nc_ar.forward(tokens.data(), (int64_t) tokens.size(), lg_ar_pre.data(), err),
          ("AR64 T=16 prefill (" + err + ")").c_str());
    capture_gdp_out(nc_ref, gdp_ref_pre);
    check(nc_ref.forward(tokens.data(), (int64_t) tokens.size(), lg_ref_pre.data(), err),
          ("F32 ref T=16 prefill (" + err + ")").c_str());

    // 2) Step-by-step decode (16 x T = 1): AR64 vs exact de-rotated F32 reference.
    check(nc_ar.reset(err), "reset AR64");
    check(nc_ref.reset(err), "reset F32 ref");
    capture_gdp_out(nc_ar, gdp_ar_dec);
    for (int32_t tok : tokens)
        check(nc_ar.forward(&tok, 1, lg_ar_dec.data(), err), "AR64 T=1 step");
    capture_gdp_out(nc_ref, gdp_ref_dec);
    for (int32_t tok : tokens)
        check(nc_ref.forward(&tok, 1, lg_ref_dec.data(), err), "F32 ref T=1 step");

    // Verify full-sequence gdp_out (all 16 tokens x H*V) and final logits across all three comparisons.
    // Layer-0 gdp_out directly checks the GDP block (including narrow w.f32 ssm_alpha/ssm_beta);
    // AR64 vs F32 ref final logits allow slight Q8_1-activation rounding amplified by Block 1 + LM head.
    compare_vecs(gdp_ar_pre, gdp_ar_dec, 0.005f, 0.9995, "AR64 T=16 prefill vs 16xT=1 decode (layer 0 gdp_out)");
    compare_vecs(gdp_ar_pre, gdp_ref_pre, 0.005f, 0.9995, "AR64 T=16 prefill vs F32 ref T=16 (layer 0 gdp_out)");
    compare_vecs(lg_ar_pre, lg_ar_dec, 0.05f, 0.9995, "AR64 T=16 prefill vs 16xT=1 decode (final logits)");
    compare_vecs(lg_ar_pre, lg_ref_pre, 0.15f, 0.999, "AR64 T=16 prefill vs F32 ref T=16 (final logits)");
    compare_vecs(lg_ar_dec, lg_ref_dec, 0.15f, 0.999, "AR64 16xT=1 decode vs F32 ref 16xT=1 (final logits)");
}

}  // namespace

int main() {
    try {
        if (strata::core::Runtime::count() <= 0) {
            std::printf("nc_ar64_prefill_test: SKIP (no SYCL GPU)\n");
            return 77;
        }
        (void) strata::core::Runtime::get();
        const char* fused = std::getenv("NC_AR64_FUSED");
        std::printf("nc_ar64_prefill_test (NC_AR64_FUSED=%s):\n", fused ? fused : "1");
        run_parity();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_ar64_prefill_test exception: %s\n", e.what());
        return 1;
    }
    std::printf("nc_ar64_prefill_test: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
    return failures ? 1 : 0;
}
