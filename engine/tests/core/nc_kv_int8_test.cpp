// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// GPU parity, snapshot, multi-slot, COW, and CLI refusal tests for NemoChonk's --kv int8 path.
// Returns 77 (CTest SKIP_RETURN_CODE) when no SYCL GPU is available.
#include "strata/artifact/xeway_tensor_store.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/nemochonk.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/nemochonk.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace gpu = strata::core::gpu;
namespace k = strata::kernels;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(std::max<size_t>(n, 1)) {
        ptr = static_cast<T*>(gpu::alloc_device(count * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr != nullptr) gpu::free(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    bool upload(const std::vector<T>& host) {
        return host.empty() || gpu::copy(ptr, host.data(), host.size() * sizeof(T));
    }
    bool download(std::vector<T>& host, size_t n) const {
        host.resize(n);
        return n == 0 || gpu::copy(host.data(), ptr, n * sizeof(T));
    }
};

float prng(uint64_t& st) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t u = (uint32_t) (st >> 32);
    return ((float) (u & 0xffffff) / (float) 0x800000 - 1.0f);
}

void compare_vecs(const std::vector<float>& a, const std::vector<float>& b, float max_abs_tol, double min_cos,
                  const char* what) {
    if (a.size() != b.size() || a.empty()) {
        check(false, what);
        return;
    }
    float max_abs = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::fprintf(stderr, "non-finite at %zu in %s\n", i, what);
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
    check(true, what);
}

void test_store_and_mqa_kernels() {
    constexpr int NH = 16, HD = 256, NG = HD / k::kNcKvQ8Group;
    constexpr int64_t CELLS = 200;
    constexpr int TOP = 32;
    uint64_t seed = 0x51a7e123ULL;

    std::vector<float> hk((size_t) (CELLS * HD)), hv((size_t) (CELLS * HD));
    for (int64_t c = 0; c < CELLS; ++c) {
        for (int d = 0; d < HD; ++d) {
            // Mix normal-scale values, a zero group at cell 5 group 1, and an outlier group at cell 17 group 2.
            const int g = d / 64;
            if (c == 5 && g == 1) {
                hk[(size_t) (c * HD + d)] = 0.0f;
                hv[(size_t) (c * HD + d)] = 0.0f;
            } else {
                const float mult = (c == 17 && g == 2) ? 6.0f : 0.75f;
                hk[(size_t) (c * HD + d)] = prng(seed) * mult;
                hv[(size_t) (c * HD + d)] = prng(seed) * mult;
            }
        }
    }

    DevBuf<float> dk(hk.size()), dv(hv.size());
    DevBuf<int8_t> dkc((size_t) (CELLS * HD)), dvc((size_t) (CELLS * HD));
    DevBuf<uint16_t> dks((size_t) (CELLS * NG)), dvs((size_t) (CELLS * NG));
    DevBuf<uint16_t> dkc16((size_t) (CELLS * HD)), dvc16((size_t) (CELLS * HD));
    check(dk.upload(hk) && dv.upload(hv), "upload K/V host fixtures");

    // Store in two slices (0..73, then 73..200) to verify pos0 offset writes without clobbering earlier cells.
    k::nc_store_q8(dk.ptr, dv.ptr, dkc.ptr, dks.ptr, dvc.ptr, dvs.ptr, 73, HD, 0, nullptr);
    k::nc_store_q8(dk.ptr + 73 * HD, dv.ptr + 73 * HD, dkc.ptr, dks.ptr, dvc.ptr, dvs.ptr, CELLS - 73, HD, 73, nullptr);
    k::nc_store_f16(dk.ptr, dkc16.ptr, CELLS, HD, 0, nullptr);
    k::nc_store_f16(dv.ptr, dvc16.ptr, CELLS, HD, 0, nullptr);

    std::vector<int8_t> got_kc, got_vc;
    std::vector<uint16_t> got_ks, got_vs;
    check(dkc.download(got_kc, (size_t) (CELLS * HD)) && dvc.download(got_vc, (size_t) (CELLS * HD)) &&
              dks.download(got_ks, (size_t) (CELLS * NG)) && dvs.download(got_vs, (size_t) (CELLS * NG)),
          "download quantized K/V pools");

    bool exact_q8 = true;
    for (int64_t c = 0; c < CELLS && exact_q8; ++c) {
        for (int g = 0; g < NG && exact_q8; ++g) {
            auto check_plane = [&](const std::vector<float>& src, const std::vector<int8_t>& codes,
                                   const std::vector<uint16_t>& scales) {
                float amax = 0.0f;
                for (int j = 0; j < 64; ++j)
                    amax = std::max(amax, std::fabs(src[(size_t) (c * HD + g * 64 + j)]));
                const uint16_t sbits = k::f16_from_f32(amax / 127.0f);
                if (scales[(size_t) (c * NG + g)] != sbits) return false;
                const float sf = k::f32_from_f16(sbits);
                for (int j = 0; j < 64; ++j) {
                    const float v = src[(size_t) (c * HD + g * 64 + j)];
                    int qi = sf > 0.0f ? (int) std::nearbyint(v / sf) : 0;
                    qi = std::clamp(qi, -127, 127);
                    if (std::abs((int) codes[(size_t) (c * HD + g * 64 + j)] - qi) > 1) return false;
                }
                return true;
            };
            if (!check_plane(hk, got_kc, got_ks) || !check_plane(hv, got_vc, got_vs)) exact_q8 = false;
        }
    }
    check(exact_q8, "nc_store_q8 matches group-64 FP16-scale quantizer across pos0 slices");

    // Decode window (T = 3 at pos0 = 140) and prompt chunk (T = 25 at pos0 = 140 -> XMX / block prompt path).
    const float attn_scale = 1.0f / std::sqrt((float) HD);
    for (int64_t T : {int64_t(3), int64_t(25)}) {
        const int64_t pos0 = 140;
        std::vector<float> hq((size_t) (T * NH * HD));
        for (float& v : hq) v = prng(seed) * 0.5f;
        std::vector<int32_t> hsel((size_t) (T * TOP));
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < TOP; ++j)
                hsel[(size_t) (t * TOP + j)] = (int32_t) ((j * 4 + (int) t) % (int) (pos0 + t + 1));
            std::sort(hsel.begin() + t * TOP, hsel.begin() + (t + 1) * TOP);
        }

        DevBuf<float> dq(hq.size()), do_ref(hq.size()), do_split(hq.size()), do_f16(hq.size());
        DevBuf<int32_t> dsel(hsel.size());
        const size_t part_n = k::nc_mqa_part_floats(T, NH, HD, CELLS, 8);
        DevBuf<float> dpart(part_n);
        check(dq.upload(hq) && dsel.upload(hsel), "upload Q and sel");

        for (bool use_sel : {false, true}) {
            const int32_t* sel_ptr = use_sel ? dsel.ptr : nullptr;
            k::nc_mqa_q8(dq.ptr, dkc.ptr, dks.ptr, dvc.ptr, dvs.ptr, sel_ptr, TOP, do_ref.ptr,
                         T, pos0, NH, HD, attn_scale, nullptr);
            k::nc_mqa_split_q8(dq.ptr, dkc.ptr, dks.ptr, dvc.ptr, dvs.ptr, sel_ptr, TOP, do_split.ptr,
                               T, pos0, NH, HD, attn_scale, dpart.ptr, nullptr, 8);
            k::nc_mqa_split(dq.ptr, dkc16.ptr, dvc16.ptr, sel_ptr, TOP, do_f16.ptr,
                            T, pos0, NH, HD, attn_scale, dpart.ptr, nullptr, 8);

            std::vector<float> ref_out, split_out, f16_out;
            check(do_ref.download(ref_out, hq.size()) && do_split.download(split_out, hq.size()) &&
                      do_f16.download(f16_out, hq.size()),
                  "download MQA outputs");

            const float q8_tol = T <= 8 ? 5e-5f : 3e-3f;
            const std::string tag_q8 = std::string("nc_mqa_split_q8 vs nc_mqa_q8 (T=") + std::to_string(T) +
                                       (use_sel ? ", sparse)" : ", dense)");
            compare_vecs(split_out, ref_out, q8_tol, 0.99999, tag_q8.c_str());

            const std::string tag_f16 = std::string("nc_mqa_split_q8 vs FP16 nc_mqa_split (T=") + std::to_string(T) +
                                        (use_sel ? ", sparse)" : ", dense)");
            compare_vecs(split_out, f16_out, 0.03f, 0.9995, tag_f16.c_str());

            if (T > 8) {
                DevBuf<float> do_xmx(hq.size());
                if (k::nc_mqa_xmx_q8(dq.ptr, dkc.ptr, dks.ptr, dvc.ptr, dvs.ptr, sel_ptr, TOP, do_xmx.ptr,
                                     T, pos0, NH, HD, attn_scale, nullptr)) {
                    std::vector<float> xmx_out;
                    check(do_xmx.download(xmx_out, hq.size()), "download XMX Q8 output");
                    const std::string tag_xmx = std::string("nc_mqa_xmx_q8 vs nc_mqa_q8 (") +
                                                (use_sel ? "sparse)" : "dense)");
                    compare_vecs(xmx_out, ref_out, 3e-3f, 0.99999, tag_xmx.c_str());
                }
            }
        }
    }
}

void write_synthetic_nemochonk_pack(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    std::ofstream manifest(dir / "xeway_model.json");
    manifest << "{\"format\":\"xeway-native-nemochonk-v1\"}\n";
    manifest.close();

    // 2 trunk blocks (0: GDP + dense FFN, 1: MQA + MoE) + block 2: MTP (MQA + MoE).
    // N=128, NH=16, HD=256, IH=4, ID=128, top=8; GDP: H=2, D=128, V=64, R=1, KC=4 -> QW=256, KW=256, VW=128, C=640.
    // MoE: E=4, K=2, L=64, Fe=128; vocab=64.
    constexpr int64_t N = 128, NH = 16, HD = 256, IH = 4, ID = 128, TOP = 8;
    constexpr int64_t H = 2, D = 128, V = 64, R = 1, KC = 4;
    constexpr int64_t QW = H * D, KW = QW * R, VW = H * V * R, C = QW + KW + VW;
    constexpr int64_t E = 4, K = 2, L = 64, FE = 128, FD = 128, VOCAB = 64;

    {
        std::ofstream meta(dir / "model.meta");
        meta << "general.architecture\tstring\tnemochonk\n"
             << "nemochonk.block_count\tu32\t3\n"
             << "nemochonk.nextn_predict_layers\tu32\t1\n"
             << "nemochonk.context_length\tu32\t256\n"
             << "nemochonk.embedding_length\tu32\t" << N << "\n"
             << "nemochonk.vocab_size\tu32\t" << VOCAB << "\n"
             << "nemochonk.attention.head_count\tu32\t" << NH << "\n"
             << "nemochonk.attention.head_count_kv\tarray_u32\t0,1,1\n"
             << "nemochonk.attention.key_length\tu32\t" << HD << "\n"
             << "nemochonk.attention.value_length\tu32\t" << HD << "\n"
             << "nemochonk.attention.layer_norm_rms_epsilon\tf32\t1e-5\n"
             << "nemochonk.attention.layer_norm_epsilon\tf32\t1e-5\n"
             << "nemochonk.attention.indexer.head_count\tu32\t" << IH << "\n"
             << "nemochonk.attention.indexer.key_length\tu32\t" << ID << "\n"
             << "nemochonk.attention.indexer.top_k\tu32\t" << TOP << "\n"
             << "nemochonk.ssm.conv_kernel\tu32\t" << KC << "\n"
             << "nemochonk.ssm.state_size\tu32\t" << D << "\n"
             << "nemochonk.ssm.group_count\tu32\t" << H << "\n"
             << "nemochonk.ssm.inner_size\tu32\t" << (H * V) << "\n"
             << "nemochonk.ssm.householder_count\tu32\t" << R << "\n"
             << "nemochonk.feed_forward_length\tarray_u32\t" << FD << ",0,0\n"
             << "nemochonk.expert_feed_forward_length\tarray_u32\t0," << FE << "," << FE << "\n"
             << "nemochonk.expert_count\tu32\t" << E << "\n"
             << "nemochonk.expert_used_count\tu32\t" << K << "\n"
             << "nemochonk.moe_latent_size\tu32\t" << L << "\n"
             << "nemochonk.expert_weights_norm\tbool\ttrue\n"
             << "nemochonk.expert_weights_scale\tf32\t1.0\n";
    }

    std::ofstream bin(dir / "tensors.bin", std::ios::binary);
    std::ofstream txt(dir / "tensors.txt");
    txt << "# xeway native tensor index v1\n";
    uint64_t offset = 0, seed = 0x99887766ULL;

    auto align64 = [&]() {
        const uint64_t pad = (64 - (offset % 64)) % 64;
        if (pad) {
            const char zeros[64] = {};
            bin.write(zeros, (std::streamsize) pad);
            offset += pad;
        }
    };
    auto add_f32 = [&](const std::string& name, const std::vector<int64_t>& shape, float scale = 0.05f,
                       float diag_add = 0.0f) {
        align64();
        int64_t n = 1;
        std::string sh;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i) sh += ',';
            sh += std::to_string(shape[i]);
            n *= shape[i];
        }
        std::vector<float> vals((size_t) n);
        for (int64_t i = 0; i < n; ++i) vals[(size_t) i] = prng(seed) * scale + diag_add;
        const uint64_t bytes = (uint64_t) n * sizeof(float);
        bin.write(reinterpret_cast<const char*>(vals.data()), (std::streamsize) bytes);
        txt << name << " F32 " << sh << " " << offset << " " << bytes << "\n";
        offset += bytes;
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

    add_q8("token_embd.weight", {N, VOCAB}, 0.2f);
    add_f32("hc_head_read.weight", {3}, 0.0f, 0.33f);
    add_f32("output_norm.weight", {N}, 0.02f, 1.0f);
    add_q8("output.weight", {N, VOCAB}, 0.1f);

    // Block 0: GDP + dense FFN
    add_f32("blk.0.attn_norm.weight", {N}, 0.02f, 1.0f);
    add_f32("blk.0.hc_attn_read.weight", {3}, 0.0f, 0.33f);
    add_f32("blk.0.hc_attn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32("blk.0.hc_attn_write.weight", {3}, 0.0f, 0.1f);
    add_f32("blk.0.attn_q.weight", {N, QW});
    add_f32("blk.0.attn_k.weight", {N, KW});
    add_f32("blk.0.attn_v.weight", {N, VW});
    add_f32("blk.0.attn_output.weight", {H * V, N});
    add_f32("blk.0.attn_gate.weight", {N, H * V});
    add_f32("blk.0.ssm_alpha.weight", {N, H});
    add_f32("blk.0.ssm_beta.weight", {N, H * R});
    add_f32("blk.0.ssm_conv1d.weight", {KC * C}, 0.05f);
    add_f32("blk.0.ssm_dt.bias", {H}, 0.01f, 0.1f);
    add_f32("blk.0.ssm_a.weight", {H}, 0.0f, -0.5f);
    add_f32("blk.0.ssm_norm.weight", {H * V}, 0.02f, 1.0f);
    add_f32("blk.0.hc_ffn_read.weight", {3}, 0.0f, 0.33f);
    add_f32("blk.0.hc_ffn_mix.weight", {9}, 0.0f, 0.11f);
    add_f32("blk.0.hc_ffn_write.weight", {3}, 0.0f, 0.1f);
    add_f32("blk.0.ffn_norm.weight", {N}, 0.02f, 1.0f);
    add_f32("blk.0.ffn_up.weight", {N, FD});
    add_f32("blk.0.ffn_down.weight", {FD, N});

    // Block 1 (trunk MQA + MoE) and Block 2 (MTP MQA + MoE)
    for (int blk : {1, 2}) {
        const std::string p = "blk." + std::to_string(blk) + ".";
        add_f32(p + "attn_norm.weight", {N}, 0.02f, 1.0f);
        if (blk == 1) {
            add_f32(p + "hc_attn_read.weight", {3}, 0.0f, 0.33f);
            add_f32(p + "hc_attn_mix.weight", {9}, 0.0f, 0.11f);
            add_f32(p + "hc_attn_write.weight", {3}, 0.0f, 0.1f);
            add_f32(p + "hc_ffn_read.weight", {3}, 0.0f, 0.33f);
            add_f32(p + "hc_ffn_mix.weight", {9}, 0.0f, 0.11f);
            add_f32(p + "hc_ffn_write.weight", {3}, 0.0f, 0.1f);
            add_f32(p + "hc_moe_read.weight", {3}, 0.0f, 0.33f);
        } else {
            add_f32(p + "nextn.eh_proj.weight", {2 * N, N});
            add_f32(p + "nextn.enorm.weight", {N}, 0.02f, 1.0f);
            add_f32(p + "nextn.hnorm.weight", {N}, 0.02f, 1.0f);
            add_f32(p + "nextn.shared_head_norm.weight", {N}, 0.02f, 1.0f);
        }
        add_f32(p + "attn_q.weight", {N, NH * HD});
        add_f32(p + "attn_k.weight", {N, HD});
        add_f32(p + "attn_v.weight", {N, HD});
        add_f32(p + "attn_output.weight", {NH * HD, N});
        add_f32(p + "indexer.attn_q_b.weight", {N, IH * ID});
        add_f32(p + "indexer.attn_k.weight", {N, ID});
        add_f32(p + "indexer.proj.weight", {N, IH});
        add_f32(p + "indexer.q_norm.weight", {N}, 0.02f, 1.0f);
        add_f32(p + "indexer.q_norm.bias", {N}, 0.01f);
        add_f32(p + "indexer.k_norm.weight", {ID}, 0.02f, 1.0f);
        add_f32(p + "indexer.k_norm.bias", {ID}, 0.01f);
        add_f32(p + "ffn_norm.weight", {N}, 0.02f, 1.0f);
        add_f32(p + "ffn_pre_exp_norm.weight", {N}, 0.02f, 1.0f);
        add_f32(p + "ffn_gate_inp.weight", {N, E});
        add_f32(p + "exp_probs_b.bias", {E}, 0.01f);
        add_f32(p + "ffn_routed_norm.weight", {L}, 0.02f, 1.0f);
        add_f32(p + "ffn_latent_down.weight", {N, L});
        add_f32(p + "ffn_latent_up.weight", {L, N});
        add_f32(p + "ffn_up_shexp.weight", {N, FE});
        add_f32(p + "ffn_down_shexp.weight", {FE, N});
        add_q8(p + "ffn_up_exps.weight", {L, FE, E});
        add_q8(p + "ffn_down_exps.weight", {FE, L, E});
    }
}

void test_nemochonk_runner_and_plain_model() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("xeway-nc-kv-int8-" + std::to_string((long long) ::getpid()));
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } cleanup{dir};
    write_synthetic_nemochonk_pack(dir);

    // 1) PlainModel CLI refusals and --kv int8 acceptance.
    {
        strata::core::PlainOptions bad;
        bad.gguf = dir.string();
        bad.max_cells = 64;
        bad.kv_q4 = 1;
        strata::core::PlainModel pm_bad;
        std::string err;
        check(!pm_bad.load(bad, err) && err.find("--kv takes fp16 or int8 for NemoChonk") != std::string::npos,
              "PlainModel rejects --kv q4_0 for NemoChonk");
    }
    {
        strata::core::PlainOptions ok_opt;
        ok_opt.gguf = dir.string();
        ok_opt.max_cells = 64;
        ok_opt.kv_int8 = true;
        ok_opt.spec = 3;
        strata::core::PlainModel pm_ok;
        std::string err;
        check(pm_ok.load(ok_opt, err), ("PlainModel loads NemoChonk with --kv int8 (" + err + ")").c_str());
    }

    // 2) Direct NemoChonk FP16 vs INT8 state_bytes, multi-slot isolation, snapshot save/restore, cross-KV refusal, COW.
    strata::artifact::NativeTensorStore store(dir.string());
    strata::artifact::XewayMeta xm;
    strata::ModelSpec spec;
    std::string err;
    check(strata::artifact::read_xeway_meta((dir / "model.meta").string(), xm, err) &&
              strata::artifact::read_model_spec_meta(xm, spec, err),
          "read synthetic NemoChonk spec");

    setenv("NC_COW", "1", 1);
    strata::core::NemoChonk nc_f16, nc_q8;
    strata::core::NemoChonk::Options of16, oq8;
    of16.cells = oq8.cells = 64;
    of16.chunk = oq8.chunk = 32;
    of16.max_t = oq8.max_t = 4;
    of16.slots = oq8.slots = 2;
    of16.kv_int8 = false;
    oq8.kv_int8 = true;

    check(nc_f16.load(store, spec, of16, err), ("NemoChonk FP16 load (" + err + ")").c_str());
    check(nc_q8.load(store, spec, oq8, err), ("NemoChonk INT8 load (" + err + ")").c_str());
    check(nc_q8.device_bytes() < nc_f16.device_bytes(), "INT8 KV allocates fewer device bytes than FP16 KV");

    const std::vector<int32_t> prefix{2, 5, 9, 14, 19, 23, 27, 31, 35, 41, 44, 51};
    const std::vector<int32_t> suffix{7, 11, 13};
    std::vector<float> lg_f16((size_t) spec.n_vocab), lg_q8((size_t) spec.n_vocab);
    check(nc_f16.forward(prefix.data(), (int64_t) prefix.size(), lg_f16.data(), err), "FP16 prefix forward");
    check(nc_q8.forward(prefix.data(), (int64_t) prefix.size(), lg_q8.data(), err), "INT8 prefix forward");
    compare_vecs(lg_q8, lg_f16, 0.05f, 0.9995, "INT8 vs FP16 NemoChonk logits parity");

    const auto sb16 = nc_f16.state_bytes(nc_f16.pos());
    const auto sb8 = nc_q8.state_bytes(nc_q8.pos());
    // 1 trunk MQA layer + 1 MTP MQA layer, HD=256: FP16 KV = 1024 B/tok/layer, INT8 KV = 528 B/tok/layer.
    check(sb16.kv == prefix.size() * 1024 && sb8.kv == prefix.size() * 528 &&
              sb16.mtp_kv == prefix.size() * 1024 && sb8.mtp_kv == prefix.size() * 528 &&
              sb16.indexer == sb8.indexer && sb16.mtp_indexer == sb8.mtp_indexer,
          "state_bytes reports exact INT8 KV + MTP KV bytes");

    // Draft + verify rollback on INT8 slot 0, COW capture/restore, and snapshot round-trip.
    std::vector<int32_t> drafts;
    check(nc_q8.has_mtp() && nc_q8.draft(suffix[0], 2, drafts, err) && drafts.size() == 2,
          "INT8 MTP draft chain");
    strata::core::NemoChonk::CheckpointHandle cow_h;
    check(nc_q8.capture_checkpoint(cow_h, err), "INT8 COW capture");

    std::vector<std::vector<uint8_t>> snap_q8, snap_f16;
    std::vector<uint8_t> ts_q8, ts_f16;
    check(nc_q8.save(nc_q8.pos(), snap_q8, ts_q8, err), "INT8 snapshot save");
    check(nc_f16.save(nc_f16.pos(), snap_f16, ts_f16, err), "FP16 snapshot save");

    // Cross-format snapshot restores must fail cleanly in both directions.
    std::string rerr;
    check(!nc_q8.restore(nc_f16.pos(), snap_f16, rerr, 0, true) &&
              rerr.find("KV format differs") != std::string::npos,
          "INT8 model rejects FP16 snapshot");
    rerr.clear();
    check(!nc_f16.restore(nc_q8.pos(), snap_q8, rerr, 0, true) &&
              rerr.find("KV format differs") != std::string::npos,
          "FP16 model rejects INT8 snapshot");

    // Continue suffix on slot 0, then restore snapshot into slot 1 and verify bit-identical replay.
    std::vector<float> expected_tail((size_t) spec.n_vocab), replayed_tail((size_t) spec.n_vocab),
        cow_tail((size_t) spec.n_vocab);
    check(nc_q8.forward(suffix.data(), (int64_t) suffix.size(), expected_tail.data(), err), "INT8 suffix forward");
    check(nc_q8.select_slot(1, err) &&
              nc_q8.restore((int64_t) prefix.size(), snap_q8, err, 0, /*allow_any_slot=*/true) &&
              nc_q8.forward(suffix.data(), (int64_t) suffix.size(), replayed_tail.data(), err),
          "INT8 cross-slot snapshot restore and replay");
    check(expected_tail == replayed_tail, "INT8 cross-slot snapshot replay is bit-identical");

    check(nc_q8.select_slot(0, err) && nc_q8.restore_checkpoint(cow_h, err) &&
              nc_q8.forward(suffix.data(), (int64_t) suffix.size(), cow_tail.data(), err),
          "INT8 COW checkpoint restore and replay");
    check(expected_tail == cow_tail, "INT8 COW checkpoint replay is bit-identical");
    unsetenv("NC_COW");
}

}  // namespace

int main() {
    try {
        if (strata::core::Runtime::count() <= 0) {
            std::printf("nc_kv_int8_test: SKIP (no SYCL GPU)\n");
            return 77;
        }
        (void) strata::core::Runtime::get();
        test_store_and_mqa_kernels();
        test_nemochonk_runner_and_plain_model();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_kv_int8_test exception: %s\n", e.what());
        return 1;
    }
    std::printf("nc_kv_int8_test: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
    return failures ? 1 : 0;
}
