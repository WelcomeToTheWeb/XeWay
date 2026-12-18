// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/reference/nc_host.cpp - NemoChonk (Mistral 5 Nano, `nemochonk`) on the host, in F32: the whole model's forward
// pass over one sequence, as a deterministic reference for the engine's port.  No GPU, no SYCL.
//
//   nc_host MODEL.gguf IDS OUT.f32 [--from P] [--threads N] [--dump] [--layers L] [--ggml-acts] [--dense]
//
// IDS: comma-separated token ids (positions 0 .. T-1).  OUT.f32: the logits [T - P][n_vocab] of positions P .. T-1
// (default P = T - 1), raw little-endian floats (tools/xemaya/compare_ref.py --forced compares them with llama.cpp's).
// --dump prints the named intermediates in the engine's dump form, under llama.cpp's cb() names (attn_norm, kqv_out,
// l_out, result_norm: tools/xemaya/compare_evalcb.py against llama-eval-callback).  --layers L stops after L layers.
// --ggml-acts: each product's activations rounded as ggml's CPU backend rounds them for the weight's type (int8 blocks
// for quantized weights, FP16 for the F16 stream mixes): llama.cpp's CPU answers rather than the model's exact floats.
// --dense: no indexer (every token attends every earlier key), the control for a prompt past top-k.
//
// The arithmetic follows llama.cpp at 80ca635e13fe (PR #35028): src/models/nemochonk.cpp (the graph), src/models/
// models.h (build_gdn_l2_norm), src/llama-graph.cpp (build_moe_ffn, build_ffn's RELU_SQR with build_relu_clamp) and
// ggml-cpu's ssm_conv, gated_delta_net and lightning_indexer; MIT License, Copyright (c) 2023-2026 The ggml authors,
// see third_party/main/ggml/LICENSE.  K, V and the indexer's keys are rounded to FP16, as llama.cpp's caches hold them.
//
// The model: three residual streams of fixed read / mix / write weights; 32 gated delta *product* layers (three
// delta-rule steps a token: decay on the first, read on the last) and 8 NoPE MQA layers with a lightning indexer that
// keeps the top-k keys once a token sees more than top-k; per layer a dense ReLU^2 FFN, a latent MoE (the experts work
// at moe_latent_size, the routing reads the streams before the layer's attention) with one shared expert, or nothing.
// What it does not do: several sequences, the MTP head.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using strata::GgufModel;
using strata::ModelSpec;
using strata::TensorInfo;

int g_threads = 8;
bool g_dump = false;
bool g_ggml_acts = false;
bool g_dense = false;   // --dense: every token attends every earlier key (the indexer off; a control)
int64_t g_layers = -1;

template <class F> void parallel_for(int64_t n, F f) {
    const int nt = (int) std::max<int64_t>(1, std::min<int64_t>(g_threads, n));
    std::atomic<int64_t> next{0};
    std::vector<std::thread> th;
    auto work = [&] {
        for (;;) {
            const int64_t i = next.fetch_add(1);
            if (i >= n) return;
            f(i);
        }
    };
    for (int i = 1; i < nt; ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

// 16 partial sums: vectorizes without reordering a float sum behind the compiler's back
float dot(const float* a, const float* b, int64_t n) {
    float acc[16] = {0};
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int j = 0; j < 16; ++j) acc[j] += a[i + j] * b[i + j];
    float s = 0;
    for (int j = 0; j < 16; ++j) s += acc[j];
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

float f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

/// --ggml-acts: x as ggml's CPU backend hands it to a product with a weight of `type` (the weight's vec_dot_type):
/// int8 a block of 32 for Q8_0 (the scale in FP16), of 256 for the K- and I-quants (Q8_K), FP16 for F16 weights.
void ggml_acts(uint32_t type, const float* x, float* y, int64_t n) {
    const bool q80 = type == GGML_TYPE_Q8_0;
    const bool q8k = type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
                     type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                     type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
                     type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ4_XS;
    if (!g_ggml_acts || !(q80 || q8k || type == GGML_TYPE_F16)) {
        if (y != x) std::memcpy(y, x, (size_t) n * 4);
        return;
    }
    if (type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n; ++i) y[i] = f16r(x[i]);
        return;
    }
    const int64_t B = q80 ? 32 : 256;
    for (int64_t b = 0; b < n; b += B) {
        const int64_t e = std::min(n, b + B);
        if (q80) {
            float amax = 0;
            for (int64_t i = b; i < e; ++i) amax = std::max(amax, std::fabs(x[i]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const float dh = f16r(d);
            for (int64_t i = b; i < e; ++i) y[i] = std::nearbyint(x[i] * id) * dh;
        } else {
            float mx = 0, amax = 0;
            for (int64_t i = b; i < e; ++i)
                if (std::fabs(x[i]) > amax) amax = std::fabs(x[i]), mx = x[i];
            if (amax == 0.0f) {
                for (int64_t i = b; i < e; ++i) y[i] = 0;
                continue;
            }
            const float iscale = -127.0f / mx;
            for (int64_t i = b; i < e; ++i) y[i] = std::min(127.0f, std::nearbyint(iscale * x[i])) / iscale;
        }
    }
}

const TensorInfo& tensor(const GgufModel& m, const std::string& name, size_t& shard) {
    const TensorInfo* t = m.find(name, &shard);
    if (t == nullptr) throw std::runtime_error("no tensor " + name);
    if (!m.in_bounds(*t, shard)) throw std::runtime_error(name + " is out of the file's bounds");
    return *t;
}

bool has(const GgufModel& m, const std::string& name) {
    size_t sh = 0;
    return m.find(name, &sh) != nullptr;
}

void to_float(uint32_t type, const uint8_t* src, float* dst, int64_t n) {
    if (type == GGML_TYPE_F32) { std::memcpy(dst, src, (size_t) n * 4); return; }
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    if (tr == nullptr || tr->to_float == nullptr) throw std::runtime_error("no dequantizer for a tensor type");
    tr->to_float(src, dst, n);
}

/// `rows` rows of `n_in` values from row `first` of a tensor whose dim 0 is n_in
void rows_of(const GgufModel& m, const std::string& name, int64_t first, int64_t rows, int64_t n_in, float* dst) {
    size_t sh = 0;
    const TensorInfo& t = tensor(m, name, sh);
    if ((int64_t) t.shape[0] != n_in || (first + rows) * n_in > (int64_t) t.elements())
        throw std::runtime_error(name + ": rows out of range");
    const size_t rb = ggml_row_size((ggml_type) t.type, n_in);
    const uint8_t* base = m.shard(sh).tensor_data(t) + (size_t) first * rb;
    parallel_for(rows, [&](int64_t r) { to_float(t.type, base + (size_t) r * rb, dst + r * n_in, n_in); });
}

std::vector<float> vec(const GgufModel& m, const std::string& name, int64_t n) {
    size_t sh = 0;
    const TensorInfo& t = tensor(m, name, sh);
    if ((int64_t) t.elements() != n) throw std::runtime_error(name + " has another length");
    std::vector<float> v((size_t) n);
    to_float(t.type, m.shard(sh).tensor_data(t), v.data(), n);
    return v;
}

/// y [T][n_out] = W x for x [T][n_in], W the tensor `name` ({n_in, n_out}), dequantized `chunk` rows at a time (the
/// head's 262,144 rows never sit in RAM as floats at once)
std::vector<float> mul(const GgufModel& m, const std::string& name, int64_t n_in, int64_t n_out, const float* x,
                       int64_t T, int64_t chunk = 1 << 16) {
    size_t sh = 0;
    const TensorInfo& t = tensor(m, name, sh);
    if ((int64_t) t.elements() != n_in * n_out || (int64_t) t.shape[0] != n_in)
        throw std::runtime_error(name + " has another shape");
    std::vector<float> xq((size_t) (T * n_in));
    for (int64_t r = 0; r < T; ++r) ggml_acts(t.type, x + r * n_in, xq.data() + r * n_in, n_in);
    std::vector<float> y((size_t) (T * n_out));
    std::vector<float> w((size_t) (std::min(chunk, n_out) * n_in));
    for (int64_t r0 = 0; r0 < n_out; r0 += chunk) {
        const int64_t rows = std::min(chunk, n_out - r0);
        rows_of(m, name, r0, rows, n_in, w.data());
        parallel_for(rows, [&](int64_t r) {
            for (int64_t tok = 0; tok < T; ++tok)
                y[(size_t) (tok * n_out + r0 + r)] = dot(w.data() + r * n_in, xq.data() + tok * n_in, n_in);
        });
    }
    return y;
}

/// RMSNorm of rows of n, with weight w (null: none)
void rms_norm(float* x, int64_t rows, int64_t n, const float* w, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        float* v = x + r * n;
        double ss = 0;
        for (int64_t i = 0; i < n; ++i) ss += (double) v[i] * v[i];
        const float inv = 1.0f / std::sqrt((float) (ss / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) v[i] = v[i] * inv * (w ? w[i] : 1.0f);
    }
}

/// LayerNorm (LLM_NORM) of rows of n with weight and bias
void layer_norm(float* x, int64_t rows, int64_t n, const float* w, const float* b, float eps) {
    for (int64_t r = 0; r < rows; ++r) {
        float* v = x + r * n;
        double mean = 0;
        for (int64_t i = 0; i < n; ++i) mean += v[i];
        mean /= (double) n;
        double var = 0;
        for (int64_t i = 0; i < n; ++i) var += ((double) v[i] - mean) * ((double) v[i] - mean);
        const float inv = 1.0f / std::sqrt((float) (var / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) v[i] = (float) (v[i] - mean) * inv * w[i] + b[i];
    }
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }   // ggml_softplus

/// build_relu_clamp then the square: relu(c tanh(x / c))^2 (c = 0: relu(x)^2)
float relu2(float x, float c) {
    if (c > 0) x = c * std::tanh(x / c);
    x = std::max(x, 0.0f);
    return x * x;
}

void dump(const char* name, int64_t l, const std::vector<float>& v, int64_t rows) {
    if (!g_dump) return;
    const int64_t width = (int64_t) v.size() / rows;
    double sum = 0;
    for (float f : v) sum += f;
    std::printf("dump %s-%lld = {%lld, %lld} sum = %.6f vals", name, (long long) l, (long long) width, (long long) rows, sum);
    for (int64_t r = 0; r < rows; ++r) {
        if (rows > 6 && r >= 3 && r < rows - 3) continue;
        for (int64_t c = 0; c < width; ++c)
            if (width <= 6 || c < 3 || c >= width - 3) std::printf(" %.4f", v[(size_t) (r * width + c)]);
    }
    std::printf("\n");
}

struct Model {
    const GgufModel& m;
    ModelSpec s;
    std::vector<int32_t> ids;
    int64_t T = 0, N = 0, n_vocab = 0;
    static constexpr int64_t S = 3;   // the residual streams (read_nemochonk checks hc == 3)
    std::vector<float> st;            // [T * N][S]: stream index fastest, as llama.cpp's {n_stream, n_embd * n_tokens}

    /// read: sum_j w[j] stream_j, then RMSNorm with `norm` (rows `from` .. T-1)
    std::vector<float> read(const std::string& w_name, const std::string& norm, int64_t from = 0) {
        const std::vector<float> w = vec(m, w_name, S);
        const int64_t R = T - from;
        std::vector<float> out((size_t) (R * N));
        for (int64_t i = 0; i < R * N; ++i) {
            const float* x = st.data() + (from * N + i) * S;
            out[(size_t) i] = w[0] * x[0] + w[1] * x[1] + w[2] * x[2];
        }
        rms_norm(out.data(), R, N, vec(m, norm, N).data(), (float) s.rms_eps);
        return out;
    }

    /// write: streams = mix @ streams + w (x) update.  mix {S, S}: new_j = sum_i mix[j][i] stream_i; it is F16, so
    /// ggml's CPU product takes the streams as FP16 (--ggml-acts)
    void write(const std::string& mix_name, const std::string& w_name, const std::vector<float>& upd) {
        size_t sh = 0;
        const uint32_t mix_type = tensor(m, mix_name, sh).type;
        const std::vector<float> mix = vec(m, mix_name, S * S), w = vec(m, w_name, S);
        parallel_for(T, [&](int64_t t) {
            for (int64_t n = 0; n < N; ++n) {
                const int64_t i = t * N + n;
                float x[S];
                ggml_acts(mix_type, st.data() + i * S, x, S);
                float y[S];
                for (int64_t j = 0; j < S; ++j) y[j] = mix[(size_t) (j * S)] * x[0] + mix[(size_t) (j * S + 1)] * x[1] +
                                                       mix[(size_t) (j * S + 2)] * x[2] + w[(size_t) j] * upd[(size_t) i];
                std::memcpy(st.data() + i * S, y, sizeof y);
            }
        });
    }

    /// build_gdp: one gated delta product layer over the T normed rows `x`
    std::vector<float> gdp(int64_t l, const std::vector<float>& x) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int64_t H = s.ssm_n_group, D = s.ssm_d_state, V = s.ssm_d_inner / H, R = s.ssm_householder;
        const int64_t KC = s.ssm_d_conv, QW = H * D, KW = H * D * R, VW = H * V * R, C = QW + KW + VW;
        const std::vector<float> q = mul(m, p + "attn_q.weight", N, QW, x.data(), T);
        const std::vector<float> k = mul(m, p + "attn_k.weight", N, KW, x.data(), T);
        const std::vector<float> v = mul(m, p + "attn_v.weight", N, VW, x.data(), T);
        std::vector<float> qkv((size_t) (T * C));
        for (int64_t t = 0; t < T; ++t) {
            std::memcpy(qkv.data() + t * C, q.data() + t * QW, (size_t) QW * 4);
            std::memcpy(qkv.data() + t * C + QW, k.data() + t * KW, (size_t) KW * 4);
            std::memcpy(qkv.data() + t * C + QW + KW, v.data() + t * VW, (size_t) VW * 4);
        }
        if (g_dump) {   // llama.cpp's qkv_mixed_transposed: {T, C}
            std::vector<float> tr((size_t) (T * C));
            for (int64_t t = 0; t < T; ++t)
                for (int64_t c = 0; c < C; ++c) tr[(size_t) (c * T + t)] = qkv[(size_t) (t * C + c)];
            dump("qkv_mixed_transposed", l, tr, C);
        }
        // ssm_conv over [KC - 1 zeros (a fresh sequence's state) | the tokens], the last tap on the token itself; SiLU
        const std::vector<float> cw = vec(m, p + "ssm_conv1d.weight", KC * C);   // {KC, C}: cw[c * KC + i]
        std::vector<float> mixed((size_t) (T * C));
        parallel_for(C, [&](int64_t c) {
            for (int64_t t = 0; t < T; ++t) {
                float sum = 0.0f;
                for (int64_t i = 0; i < KC; ++i) {
                    const int64_t src = t - (KC - 1) + i;
                    if (src >= 0) sum += qkv[(size_t) (src * C + c)] * cw[(size_t) (c * KC + i)];
                }
                mixed[(size_t) (t * C + c)] = silu(sum);
            }
        });
        std::vector<float> beta = mul(m, p + "ssm_beta.weight", N, H * R, x.data(), T);   // [T][R][H]
        for (auto& b : beta) b = sigmoid(b);
        std::vector<float> g = mul(m, p + "ssm_alpha.weight", N, H, x.data(), T);         // [T][H]
        const std::vector<float> dt_b = vec(m, p + "ssm_dt.bias", H), a = vec(m, p + "ssm_a.weight", H);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < H; ++h) {
                float& gv = g[(size_t) (t * H + h)];
                gv = softplus(gv + dt_b[(size_t) h]) * a[(size_t) h];
                if (s.ssm_decay_min < 0.0) gv = std::clamp(gv, (float) s.ssm_decay_min, 0.0f);
            }
        // build_gdn_l2_norm: x / sqrt(sum x^2 + eps), eps 1e-6
        auto l2 = [](float* v, int64_t n) {
            double ss = 0;
            for (int64_t i = 0; i < n; ++i) ss += (double) v[i] * v[i];
            const float inv = 1.0f / std::sqrt((float) ss + 1e-6f);
            for (int64_t i = 0; i < n; ++i) v[i] *= inv;
        };
        // the delta rule, a head at a time: S[j][i] (j a value column, i a key row; ggml's state is D x D with the
        // values padded to D, whose extra columns never reach the first V).  R steps a token: the decay on the first
        // (g padded with zeros), the query on the last (q padded with zeros in front), scale 1 / sqrt(D)
        std::vector<float> o((size_t) (T * H * V));
        const float scale = 1.0f / std::sqrt((float) D);
        parallel_for(H, [&](int64_t h) {
            std::vector<float> St((size_t) (V * D), 0.0f), qn((size_t) D), kn((size_t) D);
            for (int64_t t = 0; t < T; ++t) {
                const float* mt = mixed.data() + t * C;
                std::memcpy(qn.data(), mt + h * D, (size_t) D * 4);
                l2(qn.data(), D);
                for (int64_t r = 0; r < R; ++r) {
                    std::memcpy(kn.data(), mt + QW + r * D * H + h * D, (size_t) D * 4);
                    l2(kn.data(), D);
                    const float* vv = mt + QW + KW + r * V * H + h * V;
                    const float bt = beta[(size_t) (t * H * R + r * H + h)];
                    if (r == 0) {
                        const float decay = std::exp(g[(size_t) (t * H + h)]);
                        for (auto& f : St) f *= decay;
                    }
                    for (int64_t j = 0; j < V; ++j) {
                        float* row = St.data() + j * D;
                        const float delta = (vv[j] - dot(row, kn.data(), D)) * bt;
                        for (int64_t i = 0; i < D; ++i) row[i] += kn[(size_t) i] * delta;
                    }
                }
                for (int64_t j = 0; j < V; ++j)
                    o[(size_t) ((t * H + h) * V + j)] = dot(St.data() + j * D, qn.data(), D) * scale;
            }
        });
        dump("gdp_out", l, o, T * H);   // the recurrence's output, a row a token and head (llama.cpp's attn_output is 4-D)
        // out * SiLU(gate), RMSNorm a head, ssm_norm, then the output projection
        const std::vector<float> gate = mul(m, p + "attn_gate.weight", N, H * V, x.data(), T);
        for (size_t i = 0; i < o.size(); ++i) o[i] *= silu(gate[i]);
        rms_norm(o.data(), T * H, V, nullptr, (float) s.rms_eps);
        const std::vector<float> sn = vec(m, p + "ssm_norm.weight", H * V);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < H * V; ++i) o[(size_t) (t * H * V + i)] *= sn[(size_t) i];
        return mul(m, p + "attn_output.weight", H * V, N, o.data(), T);
    }

    /// build_mqa: NoPE multi-query attention; the lightning indexer keeps a token's top-k keys once it sees more
    std::vector<float> mqa(int64_t l, const std::vector<float>& x) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int64_t NH = s.n_head, HD = s.key_length, top = s.idx_top_k;
        const std::vector<float> q = mul(m, p + "attn_q.weight", N, NH * HD, x.data(), T);
        std::vector<float> k = mul(m, p + "attn_k.weight", N, HD, x.data(), T);
        std::vector<float> v = mul(m, p + "attn_v.weight", N, HD, x.data(), T);
        for (auto& f : k) f = f16r(f);   // the caches are FP16
        for (auto& f : v) f = f16r(f);
        std::vector<std::vector<int32_t>> sel((size_t) T);   // empty: every earlier cell
        if (T > top && !g_dense) {
            const int64_t IH = s.idx_n_head, ID = s.idx_key_length;
            const float eps = (float) s.norm_eps;
            std::vector<float> ik = mul(m, p + "indexer.attn_k.weight", N, ID, x.data(), T);
            layer_norm(ik.data(), T, ID, vec(m, p + "indexer.k_norm.weight", ID).data(),
                       vec(m, p + "indexer.k_norm.bias", ID).data(), eps);
            for (auto& f : ik) f = f16r(f);
            std::vector<float> xn = x;
            layer_norm(xn.data(), T, N, vec(m, p + "indexer.q_norm.weight", N).data(),
                       vec(m, p + "indexer.q_norm.bias", N).data(), eps);
            const std::vector<float> iq = mul(m, p + "indexer.attn_q_b.weight", N, IH * ID, xn.data(), T);
            std::vector<float> iw = mul(m, p + "indexer.proj.weight", N, IH, x.data(), T);
            for (auto& f : iw) f *= 1.0f / std::sqrt((float) (ID * IH));
            if (g_dump) {   // llama.cpp's indexer_score excerpt: the first and last 3 tokens at keys 0-2
                std::printf("indexer_score-%lld", (long long) l);
                for (int64_t t : {(int64_t) 0, (int64_t) 1, (int64_t) 2, T - 3, T - 2, T - 1})
                    for (int64_t c = 0; c < 3; ++c) {
                        float score = 0;
                        for (int64_t h = 0; h < IH; ++h)
                            score += std::max(dot(iq.data() + (t * IH + h) * ID, ik.data() + c * ID, ID), 0.0f) *
                                     iw[(size_t) (t * IH + h)];
                        if (c <= t) std::printf(" %.4f", score);
                        else std::printf(" -inf");
                    }
                std::printf("\n");
            }
            parallel_for(T, [&](int64_t t) {
                if (t + 1 <= top) return;
                std::vector<float> sc((size_t) (t + 1));
                for (int64_t c = 0; c <= t; ++c) {
                    float score = 0;
                    for (int64_t h = 0; h < IH; ++h)
                        score += std::max(dot(iq.data() + (t * IH + h) * ID, ik.data() + c * ID, ID), 0.0f) *
                                 iw[(size_t) (t * IH + h)];
                    sc[(size_t) c] = score;
                }
                std::vector<int32_t> order((size_t) (t + 1));
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + top, order.end(),
                                  [&](int32_t a, int32_t b) { return sc[(size_t) a] > sc[(size_t) b]; });
                order.resize((size_t) top);
                std::sort(order.begin(), order.end());
                sel[(size_t) t] = order;
            });
        }
        std::vector<float> o((size_t) (T * NH * HD));
        const float scale = 1.0f / std::sqrt((float) HD);
        parallel_for(T * NH, [&](int64_t r) {
            const int64_t t = r / NH;
            std::vector<int64_t> cells;
            if (sel[(size_t) t].empty())
                for (int64_t c = 0; c <= t; ++c) cells.push_back(c);
            else
                for (int32_t c : sel[(size_t) t]) cells.push_back(c);
            std::vector<double> w(cells.size());
            double mx = -HUGE_VAL, sum = 0;
            for (size_t j = 0; j < cells.size(); ++j) {
                w[j] = (double) dot(q.data() + r * HD, k.data() + cells[j] * HD, HD) * scale;
                mx = std::max(mx, w[j]);
            }
            for (auto& e : w) sum += (e = std::exp(e - mx));
            float* out = o.data() + r * HD;
            for (int64_t d = 0; d < HD; ++d) {
                double acc = 0;
                for (size_t j = 0; j < cells.size(); ++j) acc += w[j] * v[(size_t) (cells[j] * HD + d)];
                out[d] = (float) (acc / sum);
            }
        });
        dump("kqv_out", l, o, T);
        return mul(m, p + "attn_output.weight", NH * HD, N, o.data(), T);
    }

    /// build_ffn with up / down and ReLU^2 (clamped)
    std::vector<float> relu2_ffn(const std::string& up, const std::string& down, int64_t n_in, int64_t F,
                                 const std::vector<float>& x, int64_t l) {
        dump("ffn_inp_norm", l, x, T);
        std::vector<float> h = mul(m, up, n_in, F, x.data(), T);
        dump("ffn_up", l, h, T);
        for (auto& f : h) f = relu2(f, (float) s.relu_clamp);
        dump("ffn_sqr(relu)", l, h, T);
        return mul(m, down, F, n_in, h.data(), T);
    }

    /// build_moe: the routing and the experts on `routed` (the streams before the attention, ffn_pre_exp_norm), the
    /// shared expert on `x` (the FFN read)
    std::vector<float> moe(int64_t l, const std::vector<float>& x, const std::vector<float>& routed) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int64_t E = s.n_expert, K = s.n_expert_used, F = s.ff_exp[(size_t) l], L = s.n_expert_latent;
        const std::vector<float> logits = mul(m, p + "ffn_gate_inp.weight", N, E, routed.data(), T);
        const std::vector<float> latent = mul(m, p + "ffn_latent_down.weight", N, L, routed.data(), T);
        const std::vector<float> bias = vec(m, p + "exp_probs_b.bias", E);
        std::vector<std::vector<std::pair<int64_t, float>>> takers((size_t) E);   // expert -> (token, weight)
        std::vector<float> wdump((size_t) (T * K)), idump((size_t) (T * K));
        for (int64_t t = 0; t < T; ++t) {
            std::vector<float> pr((size_t) E), sp((size_t) E);
            for (int64_t e = 0; e < E; ++e) {
                const float lg = logits[(size_t) (t * E + e)];
                pr[(size_t) e] = sigmoid(lg);
                sp[(size_t) e] = (s.router_bias_on_logits ? lg : pr[(size_t) e]) + bias[(size_t) e];
            }
            std::vector<int32_t> order((size_t) E);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sp[(size_t) a] > sp[(size_t) b]; });
            float sum = 0;
            for (int64_t i = 0; i < K; ++i) sum += pr[(size_t) order[(size_t) i]];
            sum = std::max(sum, 6.103515625e-5f);
            for (int64_t i = 0; i < K; ++i) {
                float w = pr[(size_t) order[(size_t) i]];
                if (s.expert_weights_norm) w /= sum;
                if (s.expert_weights_scale != 0.0 && s.expert_weights_scale != 1.0) w *= (float) s.expert_weights_scale;
                takers[(size_t) order[(size_t) i]].push_back({t, w});
                wdump[(size_t) (t * K + i)] = w;
                idump[(size_t) (t * K + i)] = (float) order[(size_t) i];
            }
        }
        dump("ffn_moe_weights_scaled", l, wdump, T);
        dump("ffn_moe_topk", l, idump, T);
        std::vector<float> out((size_t) (T * L), 0.0f);
        std::vector<float> wu((size_t) (F * L)), wd((size_t) (L * F));
        size_t sh = 0;
        const uint32_t tu = tensor(m, p + "ffn_up_exps.weight", sh).type, td = tensor(m, p + "ffn_down_exps.weight", sh).type;
        for (int64_t e = 0; e < E; ++e) {
            const auto& tk = takers[(size_t) e];
            if (tk.empty()) continue;
            rows_of(m, p + "ffn_up_exps.weight", e * F, F, L, wu.data());
            rows_of(m, p + "ffn_down_exps.weight", e * L, L, F, wd.data());
            // the expert's tokens together (a token takes an expert once, so their output rows never collide)
            const int64_t nt = (int64_t) tk.size();
            std::vector<float> xu((size_t) (nt * L)), h((size_t) (nt * F));
            for (int64_t i = 0; i < nt; ++i) ggml_acts(tu, latent.data() + tk[(size_t) i].first * L, xu.data() + i * L, L);
            parallel_for(nt * F, [&](int64_t r) {
                const int64_t i = r / F, f = r % F;
                h[(size_t) r] = relu2(dot(wu.data() + f * L, xu.data() + i * L, L), (float) s.relu_clamp);
            });
            for (int64_t i = 0; i < nt; ++i) ggml_acts(td, h.data() + i * F, h.data() + i * F, F);
            parallel_for(nt * L, [&](int64_t r) {
                const int64_t i = r / L, n = r % L;
                out[(size_t) (tk[(size_t) i].first * L + n)] += dot(wd.data() + n * F, h.data() + i * F, F) * tk[(size_t) i].second;
            });
        }
        rms_norm(out.data(), T, L, vec(m, p + "ffn_routed_norm.weight", L).data(), (float) s.rms_eps);
        std::vector<float> y = mul(m, p + "ffn_latent_up.weight", L, N, out.data(), T);
        const std::vector<float> sh_out = relu2_ffn(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", N, F, x, l);
        for (size_t i = 0; i < y.size(); ++i) y[i] += sh_out[i];
        return y;
    }

    std::vector<float> forward(int64_t from) {
        std::vector<float> x((size_t) (T * N));
        for (int64_t t = 0; t < T; ++t) {
            if (ids[(size_t) t] < 0 || ids[(size_t) t] >= n_vocab) throw std::runtime_error("a token is out of the vocabulary");
            rows_of(m, "token_embd.weight", ids[(size_t) t], 1, N, x.data() + t * N);
        }
        st.assign((size_t) (T * N * S), 0.0f);
        for (int64_t i = 0; i < T * N; ++i)
            for (int64_t j = 0; j < S; ++j) st[(size_t) (i * S + j)] = x[(size_t) i];
        for (int64_t l = 0; l < s.n_layer; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            std::vector<float> cur = read(p + "hc_attn_read.weight", p + "attn_norm.weight");
            const bool routes = s.layer_routes(l);
            const std::vector<float> routed =
                routes ? read(p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight") : std::vector<float>{};
            dump("attn_norm", l, cur, T);
            const std::vector<float> a = s.recurrent[(size_t) l] ? gdp(l, cur) : mqa(l, cur);
            write(p + "hc_attn_mix.weight", p + "hc_attn_write.weight", a);
            if (has(m, p + "ffn_norm.weight")) {
                cur = read(p + "hc_ffn_read.weight", p + "ffn_norm.weight");
                const std::vector<float> f =
                    routes ? moe(l, cur, routed)
                           : relu2_ffn(p + "ffn_up.weight", p + "ffn_down.weight", N, s.ff_dense[(size_t) l], cur, l);
                write(p + "hc_ffn_mix.weight", p + "hc_ffn_write.weight", f);
            }
            dump("l_out", l, st, T * N);
            std::fprintf(stderr, "nc_host: layer %lld done (%s%s)\n", (long long) l,
                         s.recurrent[(size_t) l] ? "delta product" : "MQA",
                         routes ? ", MoE" : s.ff_dense[(size_t) l] > 0 ? ", dense FFN" : "");
            if (l + 1 == g_layers) std::exit(0);
        }
        const std::vector<float> cur = read("hc_head_read.weight", "output_norm.weight", from);
        dump("result_norm", -1, cur, T - from);
        return mul(m, "output.weight", N, n_vocab, cur.data(), T - from, 8192);
    }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "usage: nc_host MODEL.gguf IDS OUT.f32 [--from P] [--threads N] [--dump] [--layers L] "
                                 "[--ggml-acts] [--dense]\n");
            return 2;
        }
        int64_t from = -1;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--from" && i + 1 < argc) from = std::atoll(argv[++i]);
            else if (a == "--threads" && i + 1 < argc) g_threads = std::atoi(argv[++i]);
            else if (a == "--dump") g_dump = true;
            else if (a == "--layers" && i + 1 < argc) g_layers = std::atoll(argv[++i]);
            else if (a == "--ggml-acts") g_ggml_acts = true;
            else if (a == "--dense") g_dense = true;
            else throw std::runtime_error("unknown argument " + a);
        }
        const GgufModel gm = GgufModel::open(argv[1]);
        Model md{gm, {}, {}, 0, 0, 0, {}};
        std::string err;
        if (!strata::read_model_spec(gm.meta(), md.s, err)) throw std::runtime_error(err);
        if (md.s.arch != strata::ModelArch::NemoChonk) throw std::runtime_error("not a nemochonk model");
        {
            std::ifstream f(argv[2]);
            std::stringstream ss;
            ss << f.rdbuf();
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (tok.find_first_of("0123456789") != std::string::npos) md.ids.push_back((int32_t) std::atol(tok.c_str()));
        }
        md.T = (int64_t) md.ids.size();
        md.N = md.s.n_embd;
        size_t sh = 0;
        md.n_vocab = (int64_t) tensor(gm, "token_embd.weight", sh).shape[1];
        if (md.T == 0) throw std::runtime_error("no token ids");
        if (from < 0) from = md.T - 1;
        if (from >= md.T) throw std::runtime_error("--from is past the sequence");
        const ModelSpec& s = md.s;
        std::fprintf(stderr, "nc_host: %lld tokens, %lld layers, width %lld, %lld heads of %lld, %lld experts (%lld "
                             "used, latent %lld), delta product %lld heads x %lld steps, indexer top %lld, %d threads\n",
                     (long long) md.T, (long long) s.n_layer, (long long) md.N, (long long) s.n_head,
                     (long long) s.key_length, (long long) s.n_expert, (long long) s.n_expert_used,
                     (long long) s.n_expert_latent, (long long) s.ssm_n_group, (long long) s.ssm_householder,
                     (long long) s.idx_top_k, g_threads);
        const std::vector<float> logits = md.forward(from);
        std::ofstream o(argv[3], std::ios::binary);
        o.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
        const int64_t R = md.T - from;
        for (int64_t r = 0; r < R; ++r) {
            const float* v = logits.data() + r * md.n_vocab;
            const int64_t best = std::max_element(v, v + md.n_vocab) - v;
            std::fprintf(stderr, "pos %lld: argmax %lld (%.4f)\n", (long long) (from + r), (long long) best, v[best]);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_host: %s\n", e.what());
        return 1;
    }
}
