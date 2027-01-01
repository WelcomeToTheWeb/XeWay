// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/nemochonk.hpp - the kernels NemoChonk (llama.cpp's `nemochonk`, Mistral 5 Nano) needs beyond
// the shared stack: the three static residual streams, the gated delta product, the clamped ReLU^2, NoPE MQA and its
// lightning indexer.  Every pointer is device memory of the stream's GPU; `stream` null waits before returning.
// The host reference these follow is src/reference/nc_host.cpp (checked against llama.cpp 80ca635e13fe).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// st[i][j] = x[i] for the 3 streams (layout [tn][3], llama.cpp's {n_stream, n_embd * n_tokens}).
void nc_hc_init(const float* x, float* st, int64_t tn, void* stream);
/// out[i] = w[0] st[i][0] + w[1] st[i][1] + w[2] st[i][2] (a hyper-connection read; the RMSNorm follows).
void nc_hc_read(const float* st, const float* w, float* out, int64_t tn, void* stream);
/// st[i][j] = sum_k mix[j * 3 + k] st[i][k] + w[j] upd[i] (a write: mix {3, 3} row j for stream j).
void nc_hc_write(float* st, const float* mix, const float* w, const float* upd, int64_t tn, void* stream);

/// The short convolution of the delta product: out[t][c] = silu(sum_i cw[c * kc + i] in[t - (kc - 1) + i][c]) over
/// [hist | x] (hist the kc - 1 rows before x, [kc - 1][C]), then hist = the last kc - 1 rows.  kc <= 8.
/// `snap` (or null): hist as each row t left it at snap[t * (kc - 1) * C ..] (a verify window's, to go back to).
void nc_gdp_conv(const float* x, float* hist, const float* cw, float* out, int64_t T, int64_t C, int kc, void* stream,
                 float* snap = nullptr);
/// Rows of n (a multiple of 32, at most 1024) divided by sqrt(sum x^2 + eps): `rows` rows a token starting at the
/// token's first value, `stride` floats from token to token (the q and k heads at the front of the conv's rows).
void nc_l2_rows(float* x, int64_t T, int64_t stride, int64_t rows, int n, float eps, void* stream);
/// beta = sigmoid(beta) ([T][R * H]); g = softplus(g + dt_bias[h]) * a[h] ([T][H]), clamped to [decay_min, 0] when
/// decay_min < 0.
void nc_gdp_gates(float* beta, float* g, const float* dt_bias, const float* a, float decay_min, int64_t T, int64_t H,
                  int64_t R, void* stream);
/// The gated delta product over T tokens: per head h and value column j the state row S[h][j][0..D) (D = 128); per
/// token R steps: S *= exp(g) before the first, S[j] += k (v[j] - S[j].k) beta (k, v, beta step r's), then
/// o[t][h][j] = S[j].q * scale.  mixed [T][C]: q [H][D] at 0, k [R][H][D] at H D, v [R][H][V] at H D (1 + R).
/// state [H][V][D], kept across calls.  `snap` (or null): the state as each token t left it at snap[t * H V D ..].
void nc_gdp_scan(float* state, const float* mixed, const float* beta, const float* g, float* o, int64_t T, int64_t C,
                 int H, int D, int V, int R, float scale, void* stream, float* snap = nullptr);
/// y[t][h] = RMSNorm_V(o[t][h] * silu(z[t][h])) * norm[h * V ..] (the delta product's output gate and norm).
void nc_gdp_out(const float* o, const float* z, const float* norm, float* y, int64_t T, int H, int V, float eps,
                void* stream);
/// x = relu(c tanh(x / c))^2 in place (c = 0: relu(x)^2).
void nc_relu2(float* x, int64_t n, float c, void* stream);
/// LayerNorm of rows of n (at most 4096) with weight and bias, eps inside the root.
void nc_layer_norm(const float* x, const float* w, const float* b, float* y, int64_t rows, int n, float eps,
                   void* stream);
void nc_scale(float* x, int64_t n, float s, void* stream);
/// cache[(pos0 + t) * width + i] = fp16(src[t * width + i]) for T rows.
void nc_store_f16(const float* src, uint16_t* cache, int64_t T, int64_t width, int64_t pos0, void* stream);
inline constexpr int kNcKvQ8Group = 64;
/// Quantize T rows of K and V (width a multiple of 64) as int8 codes with an FP16 scale per 64 values into
/// kc/ks and vc/vs at cell offset pos0.
void nc_store_q8(const float* k_src, const float* v_src, int8_t* kc, uint16_t* ks, int8_t* vc, uint16_t* vs,
                 int64_t T, int64_t width, int64_t pos0, void* stream);
/// The indexer's scores of query rows t (position pos0 + t) against cells 0 .. pos0 + t: sum_h max(iq[t][h] . ik[c],
/// 0) iw[t][h], into scores[t * ld + c] (cells past the query unwritten).  iq [T][IH][ID], iw [T][IH], ik [cells][ID]
/// in FP16.
void nc_index_scores(const float* iq, const float* iw, const uint16_t* ik, float* scores, int64_t T, int64_t pos0,
                     int64_t ld, int IH, int ID, void* stream);
/// The top `top` cells of each query row by score, in ascending cell order (ties at the threshold to the lower
/// cells), into sel[t * top ..]; a row that sees no more than `top` cells gets sel[t * top] = -1 (attend them all).
void nc_topk_rows(const float* scores, int32_t* sel, int64_t T, int64_t pos0, int64_t ld, int top, void* stream);
/// NoPE multi-query attention: o[t][h] = softmax(q[t][h] . k[c] scale) v over the cells 0 .. pos0 + t, or over
/// sel[t * top ..] when sel is given and sel[t * top] >= 0.  q, o [T][NH][HD]; kc, vc [cells][HD] in FP16; HD a
/// multiple of 32, at most 1024.
void nc_mqa(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o, int64_t T,
            int64_t pos0, int NH, int HD, float scale, void* stream);
void nc_mqa_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
               const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
               void* stream);
/// x[i] = i.
/// The routed experts of a window as native_expert_grouped's groups: expert e (bounds[e] < bounds[e + 1], bounds of
/// moe_route_lists, E + 1 values) as group g in expert order, its blob at base + e * bytes into gptr[g], its first entry
/// into gstart[g]; gstart[n] = bounds[E] and *ng = n.  gptr and gstart hold up to bounds[E] (+ 1) values.  One
/// work-group.
void nc_moe_groups(const int32_t* bounds, int64_t E, const void* base, size_t bytes, unsigned long long* gptr,
                   int32_t* gstart, int32_t* ng, void* stream);
/// nc_mqa's split form (flash decoding): a sub-group of 16 a (row, head, slice of the keys) with its own online softmax,
/// then the slices merged.  HD a multiple of 16, at most 256.  `part` the scratch of nc_mqa_part_floats(T, NH, HD, n)
/// floats, n the most keys a row sees.  Rows through `fixed_rows` keep the decode slices whatever the window's width;
/// wider prompt rows use the prompt form.  The default preserves the original eight-row dispatch.
size_t nc_mqa_part_floats(int64_t T, int NH, int HD, int64_t n, int64_t fixed_rows = 8);
void nc_mqa_split(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o,
                  int64_t T, int64_t pos0, int NH, int HD, float scale, float* part, void* stream,
                  int64_t fixed_rows = 8);
void nc_mqa_split_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
                     const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
                     float* part, void* stream, int64_t fixed_rows = 8);
void nc_iota(int32_t* x, int64_t n, void* stream);
/// y = x as FP16 (n values)
void nc_to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
/// nc_relu2 (soft clamp c) then nc_mmq_quantize, in one pass: x itself is left as it is
void nc_mmq_quantize_relu2(int ggml_type, const float* x, void* xq, int64_t cols, int64_t rows, float c, void* stream);
/// nc_mqa_split's prompt rows on the matrix engines (nemochonk_attn_xmx.cpp): 16 heads of 256, q and p as FP16 hi + lo;
/// false (nothing launched) where it does not apply
bool nc_mqa_xmx(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o,
                int64_t T, int64_t pos0, int NH, int HD, float scale, void* stream);
bool nc_mqa_xmx_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
                   const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
                   void* stream);
/// dst[t] = row tok[t] of a Q8_0 table (rows of n values, row_bytes apart), as floats; tok on the device
void nc_embed_q8_0(const uint8_t* table, size_t row_bytes, const int32_t* tok, float* dst, int64_t T, int n,
                   void* stream);

/// The routed experts' products through iq_mmq (iq_mmq.hpp) on a stream: the activations' bytes for `rows` rows of
/// `cols`; row i of xq from row ids[i] of x (null: row i), `cols` floats a row, with the sums where ggml_type's
/// products read them; then n experts' products, expert e's [w_rows, w_cols] weights at w + e * expert_bytes, its rows
/// bounds[e] .. bounds[e + 1] of xq (at most max_rows), into dst rows ids[row] (w_rows floats each).
std::size_t nc_mmq_act_bytes(int64_t rows, int64_t cols);
std::size_t nc_mmq_row_bytes(int ggml_type, int64_t cols);
bool nc_mmq_type_ok(int ggml_type);
void nc_mmq_quantize(int ggml_type, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t rows,
                     void* stream);
/// The same rows as nc_mmq_quantize with ids=rows, but each token is quantized once and scattered to its K slots.
void nc_mmq_quantize_scatter(int ggml_type, const float* x, const int32_t* slot, void* xq, int64_t cols,
                             int64_t tokens, int k_used, void* stream);
void nc_mmq_grouped(int ggml_type, const void* w, std::size_t expert_bytes, int64_t w_rows, int64_t w_cols, int n,
                    const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids,
                    float* dst, void* stream);
/// Warm and cache iq_mmq's Intel XMX sub-group vs work-group form choice for a NemoChonk shape.
void nc_mmq_choose_forms(int ggml_type, int64_t w_rows, int64_t w_cols, int n, void* stream);

}  // namespace strata::kernels
