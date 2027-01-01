// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/nemochonk.cpp - hardware-independent SYCL kernels for NemoChonk (`nemochonk.hpp`): plain FP32
// arithmetic in the host reference's order (src/reference/nc_host.cpp), a work-group a row where a row is reduced.
#include "strata/kernels/nemochonk.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/q8_act.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_nemochonk
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cstdlib>
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace strata::kernels {
namespace {

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void done(void* stream, const sycl::event& e, const char* what) {
    if (stream == nullptr) core::Runtime::get().wait(e, what);
}

void need(bool ok, const char* what) {
    if (!ok) throw core::DeviceError(what);
}

inline float dev_silu(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float dev_sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float dev_softplus(float x) { return x > 20.0f ? x : sycl::log1p(sycl::exp(x)); }
inline float h2f(uint16_t b) { return (float) sycl::bit_cast<sycl::half>(b); }

}  // namespace

void nc_hc_init(const float* x, float* st, int64_t tn, void* stream) {
    if (tn <= 0) return;
    need(x && st, "nc_hc_init: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) tn), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const float v = x[i];
        st[i * 3] = v;
        st[i * 3 + 1] = v;
        st[i * 3 + 2] = v;
    });
    done(stream, e, "nc_hc_init");
}

void nc_hc_read(const float* st, const float* w, float* out, int64_t tn, void* stream) {
    if (tn <= 0) return;
    need(st && w && out, "nc_hc_read: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) tn), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        out[i] = w[0] * st[i * 3] + w[1] * st[i * 3 + 1] + w[2] * st[i * 3 + 2];
    });
    done(stream, e, "nc_hc_read");
}

void nc_hc_write(float* st, const float* mix, const float* w, const float* upd, int64_t tn, void* stream) {
    if (tn <= 0) return;
    need(st && mix && w && upd, "nc_hc_write: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) tn), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const float x0 = st[i * 3], x1 = st[i * 3 + 1], x2 = st[i * 3 + 2], u = upd[i];
        for (int j = 0; j < 3; ++j) st[i * 3 + j] = mix[j * 3] * x0 + mix[j * 3 + 1] * x1 + mix[j * 3 + 2] * x2 + w[j] * u;
    });
    done(stream, e, "nc_hc_write");
}

void nc_gdp_conv(const float* x, float* hist, const float* cw, float* out, int64_t T, int64_t C, int kc, void* stream,
                 float* snap) {
    if (T <= 0 || C <= 0) return;
    need(x && hist && cw && out, "nc_gdp_conv: null pointer");
    need(kc >= 1 && kc <= 8, "nc_gdp_conv: kernel width 1..8");
    static const bool serial = std::getenv("NC_CONV_SERIAL") != nullptr;   // a work-item a channel over the tokens
    if (!serial) {
        // an output reads inputs only (positions t - kc + 1 .. t; those before the chunk from hist), so every (t, c)
        // at once; then hist takes the chunk's last kc - 1 inputs, a work-item a channel (its old values read first)
        sycl::queue& q = queue_for(stream);
        const sycl::event e1 = q.parallel_for(sycl::range<2>((size_t) T, (size_t) C), [=](sycl::id<2> id) {
            const int64_t t = (int64_t) id[0], c = (int64_t) id[1];
            auto in_at = [&](int64_t p) { return p >= 0 ? x[p * C + c] : hist[(kc - 1 + p) * C + c]; };
            float sum = 0.0f;
            for (int i = 0; i < kc; ++i) sum += in_at(t - (kc - 1) + i) * cw[c * kc + i];
            out[t * C + c] = dev_silu(sum);
            if (snap != nullptr)
                for (int i = 0; i < kc - 1; ++i) snap[(t * (kc - 1) + i) * C + c] = in_at(t - (kc - 2) + i);
        });
        const sycl::event e2 = q.submit([&](sycl::handler& h) {
            h.depends_on(e1);
            h.parallel_for(sycl::range<1>((size_t) C), [=](sycl::id<1> id) {
                const int64_t c = (int64_t) id[0];
                float nw[8];
                for (int i = 0; i < kc - 1; ++i) {
                    const int64_t p = T - (kc - 1) + i;
                    nw[i] = p >= 0 ? x[p * C + c] : hist[(kc - 1 + p) * C + c];
                }
                for (int i = 0; i < kc - 1; ++i) hist[(int64_t) i * C + c] = nw[i];
            });
        });
        done(stream, e2, "nc_gdp_conv");
        return;
    }
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) C), [=](sycl::id<1> id) {
        const int64_t c = (int64_t) id[0];
        float win[8];
        for (int i = 0; i < kc - 1; ++i) win[i] = hist[(int64_t) i * C + c];
        for (int64_t t = 0; t < T; ++t) {
            const float in = x[t * C + c];
            float sum = 0.0f;
            for (int i = 0; i < kc - 1; ++i) sum += win[i] * cw[c * kc + i];
            sum += in * cw[c * kc + kc - 1];
            for (int i = 0; i + 1 < kc - 1; ++i) win[i] = win[i + 1];
            if (kc > 1) win[kc - 2] = in;
            out[t * C + c] = dev_silu(sum);
            if (snap != nullptr)
                for (int i = 0; i < kc - 1; ++i) snap[(t * (kc - 1) + i) * C + c] = win[i];
        }
        for (int i = 0; i < kc - 1; ++i) hist[(int64_t) i * C + c] = win[i];
    });
    done(stream, e, "nc_gdp_conv");
}

void nc_l2_rows(float* x, int64_t T, int64_t stride, int64_t rows, int n, float eps, void* stream) {
    if (T <= 0 || rows <= 0) return;
    need(x != nullptr, "nc_l2_rows: null pointer");
    need(n % 32 == 0 && n <= 1024, "nc_l2_rows: rows of a multiple of 32, at most 1024");
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) (T * rows * n)), sycl::range<1>((size_t) n)), [=](sycl::nd_item<1> it) {
            const int64_t g = (int64_t) it.get_group(0), t = g / rows, r = g % rows;
            float* v = x + t * stride + r * n;
            const int i = (int) it.get_local_id(0);
            const float a = v[i];
            const float ss = sycl::reduce_over_group(it.get_group(), a * a, sycl::plus<float>());
            v[i] = a * (1.0f / sycl::sqrt(ss + eps));
        });
    done(stream, e, "nc_l2_rows");
}

void nc_gdp_gates(float* beta, float* g, const float* dt_bias, const float* a, float decay_min, int64_t T, int64_t H,
                  int64_t R, void* stream) {
    if (T <= 0 || H <= 0) return;
    need(beta && g && dt_bias && a, "nc_gdp_gates: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) (T * H)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0] / H, h = (int64_t) id[0] % H;
        for (int64_t r = 0; r < R; ++r) {
            float& b = beta[t * R * H + r * H + h];
            b = dev_sigmoid(b);
        }
        float& gv = g[t * H + h];
        gv = dev_softplus(gv + dt_bias[h]) * a[h];
        if (decay_min < 0.0f) gv = sycl::clamp(gv, decay_min, 0.0f);
    });
    done(stream, e, "nc_gdp_gates");
}

namespace {
// the scan a sub-group of 16 a state row (h, j): each lane P of the row's D = 16 P values in registers (value e * 16 +
// lane, so the loads of a key are a sub-group's consecutive floats), the row's dot products a sub-group's reduction
// (no barrier, no local memory).  H V sub-groups in all: one wave on a B70 (the work-group-a-row form's H V D
// work-items took ~6 waves, each the whole sequence, with 4 work-group reductions a token)
template <int P>
void gdp_scan_sg(sycl::queue& q, float* state, const float* mixed, const float* beta, const float* g, float* o,
                 int64_t T, int64_t C, int H, int V, int R, float scale, float* snap, sycl::event& ev) {
    constexpr int D = 16 * P;
    const int64_t QW = (int64_t) H * D, KW = QW * R, HVD = (int64_t) H * V * D;
    ev = q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) H * V * 16), sycl::range<1>(64)),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t row = (int64_t) it.get_global_id(0) / 16, h = row / V, j = row % V;
        const int lane = (int) sg.get_local_id()[0];
        float* srow = state + row * D;
        float st[P];
#pragma unroll
        for (int e = 0; e < P; ++e) st[e] = srow[e * 16 + lane];
        for (int64_t t = 0; t < T; ++t) {
            const float* mt = mixed + t * C;
            const float decay = sycl::exp(g[t * H + h]);
#pragma unroll
            for (int e = 0; e < P; ++e) st[e] *= decay;
            for (int r = 0; r < R; ++r) {
                const float* kr = mt + QW + (int64_t) r * QW + h * D + lane;
                float kk[P], part = 0.0f;
#pragma unroll
                for (int e = 0; e < P; ++e) {
                    kk[e] = kr[e * 16];
                    part = sycl::fma(st[e], kk[e], part);
                }
                const float sk = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                const float v = mt[QW + KW + (int64_t) r * H * V + h * V + j];
                const float delta = (v - sk) * beta[t * H * R + (int64_t) r * H + h];
#pragma unroll
                for (int e = 0; e < P; ++e) st[e] = sycl::fma(kk[e], delta, st[e]);
            }
            const float* qr = mt + h * D + lane;
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < P; ++e) part = sycl::fma(st[e], qr[e * 16], part);
            const float sq = sycl::reduce_over_group(sg, part, sycl::plus<float>());
            if (lane == 0) o[(t * H + h) * V + j] = sq * scale;
            if (snap != nullptr)
#pragma unroll
                for (int e = 0; e < P; ++e) snap[t * HVD + row * D + e * 16 + lane] = st[e];
        }
#pragma unroll
        for (int e = 0; e < P; ++e) srow[e * 16 + lane] = st[e];
    });
}

// Prompt-only pair form: two value columns share each q/k/beta/decay load.  Every row keeps the original FMA order
// and sub-group reduction tree; decode and verify windows stay on gdp_scan_sg above.
template <int P>
void gdp_scan_sg_pair(sycl::queue& q, float* state, const float* mixed, const float* beta, const float* g, float* o,
                      int64_t T, int64_t C, int H, int V, int R, float scale, float* snap, sycl::event& ev) {
    constexpr int D = 16 * P;
    const int64_t QW = (int64_t) H * D, KW = QW * R, HVD = (int64_t) H * V * D;
    ev = q.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) H * (V / 2) * 16), sycl::range<1>(64)),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t pair = (int64_t) it.get_global_id(0) / 16, h = pair / (V / 2), j = (pair % (V / 2)) * 2;
        const int lane = (int) sg.get_local_id()[0];
        float st[2][P];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int e = 0; e < P; ++e) st[jj][e] = state[(h * V + j + jj) * D + e * 16 + lane];
        for (int64_t t = 0; t < T; ++t) {
            const float* mt = mixed + t * C;
            const float decay = sycl::exp(g[t * H + h]);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                for (int e = 0; e < P; ++e) st[jj][e] *= decay;
            for (int r = 0; r < R; ++r) {
                const float* kr = mt + QW + (int64_t) r * QW + h * D + lane;
                float kk[P], part[2] = {};
#pragma unroll
                for (int e = 0; e < P; ++e) {
                    kk[e] = kr[e * 16];
#pragma unroll
                    for (int jj = 0; jj < 2; ++jj) part[jj] = sycl::fma(st[jj][e], kk[e], part[jj]);
                }
                const float b = beta[t * H * R + (int64_t) r * H + h];
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const float sk = sycl::reduce_over_group(sg, part[jj], sycl::plus<float>());
                    const float v = mt[QW + KW + (int64_t) r * H * V + h * V + j + jj];
                    const float delta = (v - sk) * b;
#pragma unroll
                    for (int e = 0; e < P; ++e) st[jj][e] = sycl::fma(kk[e], delta, st[jj][e]);
                }
            }
            const float* qr = mt + h * D + lane;
            float part[2] = {};
#pragma unroll
            for (int e = 0; e < P; ++e) {
                const float qv = qr[e * 16];
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) part[jj] = sycl::fma(st[jj][e], qv, part[jj]);
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const float sq = sycl::reduce_over_group(sg, part[jj], sycl::plus<float>());
                const int64_t row = h * V + j + jj;
                if (lane == 0) o[(t * H + h) * V + j + jj] = sq * scale;
                if (snap != nullptr)
#pragma unroll
                    for (int e = 0; e < P; ++e) snap[t * HVD + row * D + e * 16 + lane] = st[jj][e];
            }
        }
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int e = 0; e < P; ++e) state[(h * V + j + jj) * D + e * 16 + lane] = st[jj][e];
    });
}
}  // namespace

void nc_gdp_scan(float* state, const float* mixed, const float* beta, const float* g, float* o, int64_t T, int64_t C,
                 int H, int D, int V, int R, float scale, void* stream, float* snap) {
    if (T <= 0) return;
    need(state && mixed && beta && g && o, "nc_gdp_scan: null pointer");
    const int64_t HVD = (int64_t) H * V * D;
    need(D % 32 == 0 && D <= 1024 && H > 0 && V > 0 && R > 0, "nc_gdp_scan: unsupported shape");
    const int64_t QW = (int64_t) H * D, KW = QW * R;
    static const bool old = std::getenv("NC_SCAN_OLD") != nullptr;   // the first form (a work-group a state row)
    static const bool share = [] {
        const char* v = std::getenv("NC_SCAN_SHARE");
        return v == nullptr || v[0] != '0';
    }();
    if (!old && share && T > 16 && D == 128 && V % 2 == 0 && (H * (V / 2)) % 4 == 0) {
        sycl::event ev;
        gdp_scan_sg_pair<8>(queue_for(stream), state, mixed, beta, g, o, T, C, H, V, R, scale, snap, ev);
        done(stream, ev, "nc_gdp_scan_pair");
        return;
    }
    if (!old && D == 128 && (H * V) % 4 == 0) {
        sycl::event ev;
        gdp_scan_sg<8>(queue_for(stream), state, mixed, beta, g, o, T, C, H, V, R, scale, snap, ev);
        done(stream, ev, "nc_gdp_scan");
        return;
    }
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) H * V * D), sycl::range<1>((size_t) D)), [=](sycl::nd_item<1> it) {
            const int64_t grp = (int64_t) it.get_group(0), h = grp / V, j = grp % V;
            const int i = (int) it.get_local_id(0);
            float* srow = state + (h * V + j) * D;
            float s = srow[i];
            for (int64_t t = 0; t < T; ++t) {
                const float* mt = mixed + t * C;
                for (int r = 0; r < R; ++r) {
                    if (r == 0) s *= sycl::exp(g[t * H + h]);
                    const float kk = mt[QW + (int64_t) r * QW + h * D + i];
                    const float sk = sycl::reduce_over_group(it.get_group(), s * kk, sycl::plus<float>());
                    const float v = mt[QW + KW + (int64_t) r * H * V + h * V + j];
                    const float delta = (v - sk) * beta[t * H * R + (int64_t) r * H + h];
                    s += kk * delta;
                }
                const float sq = sycl::reduce_over_group(it.get_group(), s * mt[h * D + i], sycl::plus<float>());
                if (i == 0) o[(t * H + h) * V + j] = sq * scale;
                if (snap != nullptr) snap[t * HVD + (h * V + j) * D + i] = s;
            }
            srow[i] = s;
        });
    done(stream, e, "nc_gdp_scan");
}

void nc_gdp_out(const float* o, const float* z, const float* norm, float* y, int64_t T, int H, int V, float eps,
                void* stream) {
    if (T <= 0) return;
    need(o && z && norm && y, "nc_gdp_out: null pointer");
    need(V % 32 == 0 && V <= 1024, "nc_gdp_out: V a multiple of 32, at most 1024");
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) T * H * V), sycl::range<1>((size_t) V)), [=](sycl::nd_item<1> it) {
            const int64_t row = (int64_t) it.get_group(0), h = row % H;
            const int j = (int) it.get_local_id(0);
            const int64_t at = row * V + j;
            const float v = o[at] * dev_silu(z[at]);
            const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            y[at] = v * (1.0f / sycl::sqrt(ss / (float) V + eps)) * norm[h * V + j];
        });
    done(stream, e, "nc_gdp_out");
}

void nc_relu2(float* x, int64_t n, float c, void* stream) {
    if (n <= 0) return;
    need(x != nullptr, "nc_relu2: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        float v = x[id[0]];
        if (c > 0.0f) v = c * sycl::tanh(v / c);
        v = sycl::fmax(v, 0.0f);
        x[id[0]] = v * v;
    });
    done(stream, e, "nc_relu2");
}

void nc_layer_norm(const float* x, const float* w, const float* b, float* y, int64_t rows, int n, float eps,
                   void* stream) {
    if (rows <= 0) return;
    need(x && w && b && y, "nc_layer_norm: null pointer");
    need(n > 0 && n <= 4096, "nc_layer_norm: rows of at most 4096");
    constexpr int G = 256;
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) rows * G), sycl::range<1>(G)), [=](sycl::nd_item<1> it) {
            const int64_t r = (int64_t) it.get_group(0);
            const float* v = x + r * n;
            const int l = (int) it.get_local_id(0);
            float s = 0.0f;
            for (int i = l; i < n; i += G) s += v[i];
            const float mean = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / (float) n;
            float q = 0.0f;
            for (int i = l; i < n; i += G) q += (v[i] - mean) * (v[i] - mean);
            const float var = sycl::reduce_over_group(it.get_group(), q, sycl::plus<float>()) / (float) n;
            const float inv = 1.0f / sycl::sqrt(var + eps);
            for (int i = l; i < n; i += G) y[r * n + i] = (v[i] - mean) * inv * w[i] + b[i];
        });
    done(stream, e, "nc_layer_norm");
}

void nc_scale(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    need(x != nullptr, "nc_scale: null pointer");
    const sycl::event e =
        queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) { x[id[0]] *= s; });
    done(stream, e, "nc_scale");
}

void nc_store_f16(const float* src, uint16_t* cache, int64_t T, int64_t width, int64_t pos0, void* stream) {
    if (T <= 0) return;
    need(src && cache, "nc_store_f16: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) (T * width)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        cache[pos0 * width + i] = sycl::bit_cast<uint16_t>((sycl::half) src[i]);
    });
    done(stream, e, "nc_store_f16");
}

void nc_store_q8(const float* k_src, const float* v_src, int8_t* kc, uint16_t* ks, int8_t* vc, uint16_t* vs,
                 int64_t T, int64_t width, int64_t pos0, void* stream) {
    if (T <= 0) return;
    need(k_src && v_src && kc && ks && vc && vs, "nc_store_q8: null pointer");
    need(width > 0 && width % kNcKvQ8Group == 0, "nc_store_q8: width must be a multiple of 64");
    const int groups = (int) (width / kNcKvQ8Group);
    const int64_t total_grps = T * 2 * groups;
    constexpr int kGrpsPerWg = 8;
    const size_t n_wg = (size_t) ((total_grps + kGrpsPerWg - 1) / kGrpsPerWg);
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_wg * 128), sycl::range<1>(128)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t wg = (int64_t) it.get_group(0) * kGrpsPerWg + (int64_t) sg.get_group_linear_id();
            if (wg >= total_grps) return;
            const int g = (int) (wg % groups);
            const int64_t tp = wg / groups;
            const bool is_v = (tp & 1) != 0;
            const int64_t t = tp >> 1;
            const int64_t row = pos0 + t;
            const int d = g * kNcKvQ8Group + lane * 4;
            const float* src = (is_v ? v_src : k_src) + t * width + d;
            const float x0 = src[0], x1 = src[1], x2 = src[2], x3 = src[3];
            const float am = sycl::fmax(sycl::fmax(sycl::fabs(x0), sycl::fabs(x1)),
                                        sycl::fmax(sycl::fabs(x2), sycl::fabs(x3)));
            const float amax = sycl::reduce_over_group(sg, am, sycl::maximum<float>());
            const sycl::half sh(amax / 127.0f);
            const uint16_t sbits = sycl::bit_cast<uint16_t>(sh);
            const float sf = (float) sh;
            auto q1 = [sf](float v) -> uint32_t {
                if (sf <= 0.0f) return 0u;
                int qi = (int) sycl::rint(v / sf);
                qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
                return (uint32_t) (uint8_t) (int8_t) qi;
            };
            const uint32_t pk = q1(x0) | (q1(x1) << 8) | (q1(x2) << 16) | (q1(x3) << 24);
            *reinterpret_cast<uint32_t*>((is_v ? vc : kc) + row * width + d) = pk;
            if (lane == 0) (is_v ? vs : ks)[row * groups + g] = sbits;
        });
    done(stream, e, "nc_store_q8");
}

namespace {
// the indexer's scores in tiles: a work-group 64 tokens x 128 cells (16 x 16 items, each 4 tokens x 8 cells, the
// cells 16 apart so a sub-group's reads of the keys' tile are consecutive), the queries' and keys' 32-wide slices of
// a head in local memory; groups wholly after the causal edge return at once
constexpr int kIsTT = 64, kIsTC = 128, kIsDK = 32, kIsRT = 4, kIsRC = 8;

template <bool kKeyTile>
void index_scores_tiled(sycl::queue& q, const float* iq, const float* iw, const uint16_t* ik, float* scores, int64_t T,
                        int64_t pos0, int64_t ld, int IH, int ID, sycl::event& ev) {
    using Key = std::conditional_t<kKeyTile, uint16_t, float>;
    const int64_t cells = pos0 + T;
    const size_t gt = (size_t) ((T + kIsTT - 1) / kIsTT), gc = (size_t) ((cells + kIsTC - 1) / kIsTC);
    ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kIsDK * kIsTT), h);
        sycl::local_accessor<Key, 1> ks(sycl::range<1>(kKeyTile ? ID * kIsTC : kIsDK * kIsTC), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gt * 16, gc * 16), sycl::range<2>(16, 16)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t t0 = (int64_t) it.get_group(0) * kIsTT, c0 = (int64_t) it.get_group(1) * kIsTC;
            if (c0 > pos0 + std::min<int64_t>(t0 + kIsTT, T) - 1) return;   // the whole tile after the causal edge
            const int ly = (int) it.get_local_id(0), lx = (int) it.get_local_id(1), lid = ly * 16 + lx;
            if constexpr (kKeyTile) {
                // Cell-major keeps the global loads consecutive; the full head is shared by all IH query heads.
                for (int idx = lid; idx < ID * kIsTC; idx += 256) {
                    const int cc = idx / ID, dd = idx % ID;
                    const int64_t c = c0 + cc;
                    ks[idx] = c < cells ? ik[c * ID + dd] : 0;
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            float sc[kIsRT][kIsRC] = {};
            for (int hh = 0; hh < IH; ++hh) {
                float acc[kIsRT][kIsRC] = {};
                for (int d0 = 0; d0 < ID; d0 += kIsDK) {
                    it.barrier(sycl::access::fence_space::local_space);
                    #pragma unroll
                    for (int r = 0; r < kIsTT * kIsDK / 256; ++r) {
                        const int idx = lid + 256 * r, tt = idx / kIsDK, dd = idx % kIsDK;
                        const int64_t t = t0 + tt;
                        qs[dd * kIsTT + tt] = t < T && d0 + dd < ID ? iq[(t * IH + hh) * ID + d0 + dd] : 0.0f;
                    }
                    if constexpr (!kKeyTile) {
                        #pragma unroll
                        for (int r = 0; r < kIsTC * kIsDK / 256; ++r) {
                            const int idx = lid + 256 * r, cc = idx / kIsDK, dd = idx % kIsDK;
                            const int64_t c = c0 + cc;
                            ks[dd * kIsTC + cc] = c < cells && d0 + dd < ID ? h2f(ik[c * ID + d0 + dd]) : 0.0f;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 4
                    for (int dd = 0; dd < kIsDK; ++dd) {
                        float qv[kIsRT], kv[kIsRC];
                        #pragma unroll
                        for (int i = 0; i < kIsRT; ++i) qv[i] = qs[dd * kIsTT + ly * kIsRT + i];
                        #pragma unroll
                        for (int j = 0; j < kIsRC; ++j) {
                            if constexpr (kKeyTile)
                                kv[j] = d0 + dd < ID ? h2f(ks[(lx + 16 * j) * ID + d0 + dd]) : 0.0f;
                            else
                                kv[j] = ks[dd * kIsTC + lx + 16 * j];
                        }
                        #pragma unroll
                        for (int i = 0; i < kIsRT; ++i)
                            #pragma unroll
                            for (int j = 0; j < kIsRC; ++j) acc[i][j] = sycl::fma(qv[i], kv[j], acc[i][j]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < kIsRT; ++i) {
                    const int64_t t = t0 + ly * kIsRT + i;
                    const float w = t < T ? iw[t * IH + hh] : 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kIsRC; ++j) sc[i][j] += sycl::fmax(acc[i][j], 0.0f) * w;
                }
            }
            #pragma unroll
            for (int i = 0; i < kIsRT; ++i) {
                const int64_t t = t0 + ly * kIsRT + i;
                if (t >= T) continue;
                #pragma unroll
                for (int j = 0; j < kIsRC; ++j) {
                    const int64_t c = c0 + lx + 16 * j;
                    if (c <= pos0 + t) scores[t * ld + c] = sc[i][j];
                }
            }
        });
    });
}

// Small-T decode/verify indexer scores (T <= 8, IH == 4, ID % 32 == 0): reads each FP16 key cell ONCE from global
// memory across all 4 heads and all T tokens (4x less DRAM traffic than index_scores_tiled<false>), with zero
// padded-token waste and exact 0..ID-1 FMA order (bit-identical to index_scores_tiled).
template <int kT>
void index_scores_small_t(sycl::queue& q, const float* iq, const float* iw, const uint16_t* ik, float* scores,
                          int64_t T, int64_t pos0, int64_t ld, int ID, sycl::event& ev) {
    constexpr int kIH = 4;
    constexpr int kWG = 128;
    constexpr int kSlice = 32;
    constexpr int kStride = kWG + 2;   // 130 uint16 = 260 B (odd 4-byte bank stride: zero SLM bank conflicts)
    const int64_t cells = pos0 + T;
    const size_t gc = (size_t) ((cells + kWG - 1) / kWG);
    ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> ks(sycl::range<1>(kSlice * kStride), h);
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kT * kIH * kSlice), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(gc * kWG), sycl::range<1>(kWG)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t c0 = (int64_t) it.get_group(0) * kWG;
            const int lid = (int) it.get_local_id(0);
            const int64_t c = c0 + lid;
            float acc[kT][kIH] = {};
            for (int d0 = 0; d0 < ID; d0 += kSlice) {
                const int cell_in_round = lid >> 2;   // 0..31
                const int chunk = lid & 3;            // 0..3 (8 fp16 = 16 B each -> 64 B/cell)
                const int dd0 = chunk * 8;
                #pragma unroll
                for (int r = 0; r < kWG / 32; ++r) {
                    const int cc = r * 32 + cell_in_round;
                    const int64_t gc_cell = c0 + cc;
                    if (gc_cell < cells) {
                        const auto v = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(ik + gc_cell * ID + d0 + dd0);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) ks[(dd0 + e) * kStride + cc] = v[e];
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) ks[(dd0 + e) * kStride + cc] = 0;
                    }
                }
                for (int idx = lid; idx < kT * kIH * kSlice; idx += kWG) {
                    const int dd = idx & (kSlice - 1);
                    const int th = idx >> 5;
                    const int t = th / kIH;
                    const int hh = th % kIH;
                    qs[idx] = t < T ? iq[(t * kIH + hh) * ID + d0 + dd] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
                #pragma unroll 4
                for (int dd = 0; dd < kSlice; ++dd) {
                    const float kv = h2f(ks[dd * kStride + lid]);
                    #pragma unroll
                    for (int t = 0; t < kT; ++t) {
                        #pragma unroll
                        for (int hh = 0; hh < kIH; ++hh)
                            acc[t][hh] = sycl::fma(qs[(t * kIH + hh) * kSlice + dd], kv, acc[t][hh]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            #pragma unroll
            for (int t = 0; t < kT; ++t) {
                if (t < T && c <= pos0 + t) {
                    float sc = 0.0f;
                    #pragma unroll
                    for (int hh = 0; hh < kIH; ++hh)
                        sc += sycl::fmax(acc[t][hh], 0.0f) * iw[t * kIH + hh];
                    scores[t * ld + c] = sc;
                }
            }
        });
    });
}
}  // namespace

void nc_index_scores(const float* iq, const float* iw, const uint16_t* ik, float* scores, int64_t T, int64_t pos0,
                     int64_t ld, int IH, int ID, void* stream) {
    if (T <= 0) return;
    need(iq && iw && ik && scores, "nc_index_scores: null pointer");
    const int64_t cells = pos0 + T;
    static const bool old = std::getenv("NC_IDX_OLD") != nullptr;   // the first form (a work-item a score)
    if (!old) {
        sycl::event ev;
        sycl::queue& q = queue_for(stream);
        static const bool small_on = [] {
            const char* v = std::getenv("NC_IDX_SMALL");
            return v == nullptr || v[0] != '0';
        }();
        if (small_on && IH == 4 && ID % 32 == 0 && T <= 8 &&
            (reinterpret_cast<uintptr_t>(ik) & 15u) == 0u) {
            if (T == 1) index_scores_small_t<1>(q, iq, iw, ik, scores, T, pos0, ld, ID, ev);
            else if (T == 2) index_scores_small_t<2>(q, iq, iw, ik, scores, T, pos0, ld, ID, ev);
            else if (T == 3) index_scores_small_t<3>(q, iq, iw, ik, scores, T, pos0, ld, ID, ev);
            else if (T == 4) index_scores_small_t<4>(q, iq, iw, ik, scores, T, pos0, ld, ID, ev);
            else index_scores_small_t<8>(q, iq, iw, ik, scores, T, pos0, ld, ID, ev);
            done(stream, ev, "nc_index_scores_small");
            return;
        }
        static const bool key_tile = [] {
            const char* v = std::getenv("NC_IDX_SLM");
            return v != nullptr && v[0] == '1';
        }();
        const size_t slm_bytes = (size_t) kIsDK * kIsTT * sizeof(float) + (size_t) ID * kIsTC * sizeof(uint16_t);
        if (key_tile && q.get_device().get_info<sycl::info::device::local_mem_size>() >= slm_bytes)
            index_scores_tiled<true>(q, iq, iw, ik, scores, T, pos0, ld, IH, ID, ev);
        else
            index_scores_tiled<false>(q, iq, iw, ik, scores, T, pos0, ld, IH, ID, ev);
        done(stream, ev, "nc_index_scores");
        return;
    }
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<2>((size_t) T, (size_t) cells), [=](sycl::id<2> id) {
        const int64_t t = (int64_t) id[0], c = (int64_t) id[1];
        if (c > pos0 + t) return;
        const uint16_t* kr = ik + c * ID;
        float score = 0.0f;
        for (int h = 0; h < IH; ++h) {
            const float* qr = iq + (t * IH + h) * ID;
            float d = 0.0f;
            for (int i = 0; i < ID; ++i) d = sycl::fma(qr[i], h2f(kr[i]), d);
            score += sycl::fmax(d, 0.0f) * iw[t * IH + h];
        }
        scores[t * ld + c] = score;
    });
    done(stream, e, "nc_index_scores");
}

void nc_topk_rows(const float* scores, int32_t* sel, int64_t T, int64_t pos0, int64_t ld, int top, void* stream) {
    if (T <= 0) return;
    need(scores && sel && top > 0, "nc_topk_rows: null pointer or no top-k");
    constexpr int G = 256;
    static const bool bits_env = std::getenv("NC_TOPK_BITS") != nullptr;   // the threshold a bit a pass (32 passes)
    static const bool old_env = std::getenv("NC_TOPK_OLD") != nullptr;     // the 256-cells-a-step selection (A/B)
    const bool bitwise = bits_env;
    const bool old_sel = old_env;
    const sycl::event e = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<int32_t, 1> hist(sycl::range<1>(257), hd);
        hd.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * G), sycl::range<1>(G)), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int l = (int) it.get_local_id(0);
            const int64_t n = pos0 + t + 1;
            int32_t* out = sel + t * top;
            if (n <= top) {
                if (l == 0) out[0] = -1;
                return;
            }
            const float* row = scores + t * ld;
            // the scores as unsigned keys in the floats' order
            auto key = [&](int64_t c) {
                const uint32_t u = sycl::bit_cast<uint32_t>(row[c]);
                return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
            };
            // the top-th largest key: 8 bits a pass from the top, a histogram of the keys that share the bits found so
            // far (the same key as a bit a pass, in 4 passes instead of 32)
            uint32_t thr = 0;
            if (bitwise) {
                for (int b = 31; b >= 0; --b) {
                    const uint32_t cand = thr | (1u << b);
                    int32_t cnt = 0;
                    for (int64_t c = l; c < n; c += G) cnt += key(c) >= cand ? 1 : 0;
                    cnt = sycl::reduce_over_group(it.get_group(), cnt, sycl::plus<int32_t>());
                    if (cnt >= top) thr = cand;
                }
            } else {
                uint32_t mask = 0;
                int32_t want = top;   // the keys still to find among those that share thr's bits under mask
                for (int shift = 24; shift >= 0; shift -= 8) {
                    hist[l] = 0;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int64_t c = l; c < n; c += G) {
                        const uint32_t k = key(c);
                        if ((k & mask) == thr) {
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>
                                h(hist[(int) ((k >> shift) & 255u)]);
                            h.fetch_add(1);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    // the highest bin b whose keys from the top reach want: work-item l the bin 255 - l, the running
                    // count a group scan (the bin 0 when none does, as the serial search had it)
                    const int32_t hb = hist[255 - l];
                    const int32_t upto = sycl::inclusive_scan_over_group(it.get_group(), hb, sycl::plus<int32_t>());
                    const int first = sycl::reduce_over_group(it.get_group(), upto >= want ? l : 255, sycl::minimum<int>());
                    const int32_t above = sycl::group_broadcast(it.get_group(), upto - hb, first);
                    const int b = 255 - first;
                    want -= above;
                    thr |= (uint32_t) b << shift;
                    mask |= 255u << shift;
                    it.barrier(sycl::access::fence_space::local_space);
                }
                if (old_sel) {
                    // the keys above thr: top - want of them; at thr: want to take, the lowest cells first.  256 cells a
                    // step (each a work-item's), in cell order.  Kept for A/B (NC_TOPK_OLD=1): its per-step group
                    // collectives cost ~n/256 rounds a row, which is what the contiguous-chunk selection below avoids.
                    int32_t base = 0, eq_seen = 0;
                    for (int64_t j0 = 0; j0 < n && base < top; j0 += G) {
                        const int64_t c = j0 + l;
                        const uint32_t k = c < n ? key(c) : 0u;
                        const int32_t is_eq = c < n && k == thr ? 1 : 0;
                        const int32_t eq_pre = sycl::exclusive_scan_over_group(it.get_group(), is_eq, sycl::plus<int32_t>());
                        const int32_t take = (c < n && k > thr) || (is_eq != 0 && eq_seen + eq_pre < want) ? 1 : 0;
                        const int32_t at = sycl::exclusive_scan_over_group(it.get_group(), take, sycl::plus<int32_t>());
                        if (take != 0) out[base + at] = (int32_t) c;
                        base += sycl::reduce_over_group(it.get_group(), take, sycl::plus<int32_t>());
                        eq_seen += sycl::reduce_over_group(it.get_group(), is_eq, sycl::plus<int32_t>());
                    }
                    return;
                }
            }
            // each work-item a contiguous range of cells: those above the threshold, and those at it while the
            // budget lasts (the lowest cells first), written in cell order
            const int64_t chunk = (n + G - 1) / G, c0 = (int64_t) l * chunk, c1 = sycl::min(n, c0 + chunk);
            int32_t gt = 0, eq = 0;
            for (int64_t c = c0; c < c1; ++c) {
                const uint32_t k = key(c);
                gt += k > thr ? 1 : 0;
                eq += k == thr ? 1 : 0;
            }
            const int32_t gt_all = sycl::reduce_over_group(it.get_group(), gt, sycl::plus<int32_t>());
            const int32_t eq_before = sycl::exclusive_scan_over_group(it.get_group(), eq, sycl::plus<int32_t>());
            const int32_t eq_take = sycl::clamp(top - gt_all - eq_before, 0, eq);
            int32_t pos = sycl::exclusive_scan_over_group(it.get_group(), gt + eq_take, sycl::plus<int32_t>());
            int32_t taken = 0;
            for (int64_t c = c0; c < c1; ++c) {
                const uint32_t k = key(c);
                if (k > thr || (k == thr && taken < eq_take)) {
                    if (k == thr) ++taken;
                    out[pos++] = (int32_t) c;
                }
            }
        });
    });
    done(stream, e, "nc_topk_rows");
}

void nc_mqa(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o, int64_t T,
            int64_t pos0, int NH, int HD, float scale, void* stream) {
    if (T <= 0) return;
    need(q && kc && vc && o, "nc_mqa: null pointer");
    need(HD % 32 == 0 && HD <= 1024, "nc_mqa: head width a multiple of 32, at most 1024");
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) T * NH * HD), sycl::range<1>((size_t) HD)), [=](sycl::nd_item<1> it) {
            const int64_t row = (int64_t) it.get_group(0), t = row / NH;
            const int i = (int) it.get_local_id(0);
            const float qi = q[row * HD + i];
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            float m = -INFINITY, lsum = 0.0f, acc = 0.0f;
            for (int64_t j = 0; j < n; ++j) {
                const int64_t c = picked ? (int64_t) sel[t * top + j] : j;
                const float s =
                    sycl::reduce_over_group(it.get_group(), qi * h2f(kc[c * HD + i]), sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s);
                const float corr = sycl::exp(m - mn), p = sycl::exp(s - mn);
                lsum = lsum * corr + p;
                acc = acc * corr + p * h2f(vc[c * HD + i]);
                m = mn;
            }
            o[row * HD + i] = acc / lsum;
        });
    done(stream, e, "nc_mqa");
}

void nc_mqa_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
               const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
               void* stream) {
    if (T <= 0) return;
    need(q && kc && ks && vc && vs && o, "nc_mqa_q8: null pointer");
    need(HD > 0 && HD % kNcKvQ8Group == 0 && HD <= 1024, "nc_mqa_q8: head width a multiple of 64, at most 1024");
    const int ng = HD / kNcKvQ8Group;
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) T * NH * HD), sycl::range<1>((size_t) HD)), [=](sycl::nd_item<1> it) {
            const int64_t row = (int64_t) it.get_group(0), t = row / NH;
            const int i = (int) it.get_local_id(0), g = i >> 6;
            const float qi = q[row * HD + i];
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            float m = -INFINITY, lsum = 0.0f, acc = 0.0f;
            for (int64_t j = 0; j < n; ++j) {
                const int64_t c = picked ? (int64_t) sel[t * top + j] : j;
                const float kv = (float) kc[c * HD + i] * h2f(ks[c * ng + g]);
                const float s = sycl::reduce_over_group(it.get_group(), qi * kv, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, s);
                const float corr = sycl::exp(m - mn), p = sycl::exp(s - mn);
                lsum = lsum * corr + p;
                acc = acc * corr + p * ((float) vc[c * HD + i] * h2f(vs[c * ng + g]));
                m = mn;
            }
            o[row * HD + i] = acc / lsum;
        });
    done(stream, e, "nc_mqa_q8");
}

void nc_moe_groups(const int32_t* bounds, int64_t E, const void* base, size_t bytes, unsigned long long* gptr,
                   int32_t* gstart, int32_t* ng, void* stream) {
    need(bounds && base && gptr && gstart && ng, "nc_moe_groups: null pointer");
    constexpr int W = 256;
    const auto b0 = reinterpret_cast<unsigned long long>(base);
    const sycl::event e = queue_for(stream).parallel_for(
        sycl::nd_range<1>(sycl::range<1>(W), sycl::range<1>(W)), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const int lid = (int) it.get_local_id(0);
            int carry = 0;
            for (int64_t e0 = 0; e0 < E; e0 += W) {
                const int64_t ex = e0 + lid;
                const int used = ex < E && bounds[ex + 1] > bounds[ex] ? 1 : 0;
                const int at = carry + sycl::exclusive_scan_over_group(g, used, sycl::plus<int>());
                if (used) {
                    gptr[at] = b0 + (unsigned long long) ex * bytes;
                    gstart[at] = bounds[ex];
                }
                carry += sycl::reduce_over_group(g, used, sycl::plus<int>());
            }
            if (lid == 0) {
                gstart[carry] = bounds[E];
                *ng = carry;
            }
        });
    done(stream, e, "nc_moe_groups");
}

namespace {
// the slices of nc_mqa_split.  A decode window (T <= fixed_rows) takes slices of mqa_span() keys whatever T is, so a
// row's sum is the same bits in a window of any width (the verify windows' widths follow the drafts accepted: the
// output may not depend on the drafter).  A prompt's chunk: enough (row, head, slice) sub-groups to fill the GPU,
// slices of at least 64 keys.
int64_t mqa_span() {   // a decode slice's keys: 64 (256: 133 against 139 tok/s after 32K tokens); NC_MQA_SPAN to tune
    static const int64_t v = [] {
        const char* e = std::getenv("NC_MQA_SPAN");
        return e != nullptr && std::atoi(e) >= 16 ? (int64_t) std::atoi(e) : (int64_t) 64;
    }();
    return v;
}
std::pair<int64_t, int64_t> mqa_slices(int64_t T, int NH, int64_t n, int64_t fixed_rows) {   // {slices, keys a slice}
    const int64_t kMqaSpan = mqa_span();
    if (T <= fixed_rows) return {std::max<int64_t>(1, (n + kMqaSpan - 1) / kMqaSpan), kMqaSpan};
    const int64_t rows = T * NH;
    const int64_t by_keys = std::max<int64_t>(1, (n + 63) / 64);
    const int64_t by_rows = std::max<int64_t>(1, 2048 / std::max<int64_t>(rows, 1));
    const int64_t S = std::min(by_keys, by_rows);
    return {S, (n + S - 1) / S};
}
}  // namespace

size_t nc_mqa_part_floats(int64_t T, int NH, int HD, int64_t n, int64_t fixed_rows) {
    return (size_t) (T * NH * mqa_slices(T, NH, n, fixed_rows).first) * (size_t) (HD + 2);
}

namespace {
// a prompt's rows (T > fixed_rows) for 16 heads of 256: a work-group (16 sub-groups, a head each) a token, its
// keys 32 at a time gathered into local memory (the keys transposed, so a sub-group's lanes read 16 keys' same
// element), each key read once a token (the split form read it once a head); a head's softmax online in its
// sub-group: no barrier but the block's
constexpr int kMbH = 16, kMbD = 256, kMbK = 32;

void mqa_block(sycl::queue& qu, const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top,
               float* o, int64_t T, int64_t pos0, float scale, sycl::event& ev) {
    ev = qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kMbH * kMbD), h);
        sycl::local_accessor<sycl::half, 1> kt(sycl::range<1>(kMbD * kMbK), h);   // [d][k]
        sycl::local_accessor<sycl::half, 1> vs(sycl::range<1>(kMbK * kMbD), h);   // [k][d]
        sycl::local_accessor<float, 1> ps(sycl::range<1>(kMbH * kMbK), h);
        sycl::local_accessor<int32_t, 1> cs(sycl::range<1>(kMbK), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * 256), sycl::range<1>(256)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0), hd = lid / 16, lane = lid % 16;
            for (int i = lid; i < kMbH * kMbD; i += 256) qs[i] = q[t * kMbH * kMbD + i] * scale;
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            float acc[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (int64_t j0 = 0; j0 < n; j0 += kMbK) {
                const int nk = (int) sycl::min<int64_t>(kMbK, n - j0);
                it.barrier(sycl::access::fence_space::local_space);
                if (lid < kMbK) cs[lid] = lid < nk ? (picked ? sel[t * top + j0 + lid] : (int32_t) (j0 + lid)) : -1;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 4
                for (int r = 0; r < kMbK; ++r) {   // key r's row: the 256 work-items its 256 elements
                    const int32_t c = cs[r];
                    const uint16_t kb = c >= 0 ? kc[(int64_t) c * kMbD + lid] : (uint16_t) 0;
                    const uint16_t vb = c >= 0 ? vc[(int64_t) c * kMbD + lid] : (uint16_t) 0;
                    kt[lid * kMbK + r] = sycl::bit_cast<sycl::half>(kb);
                    vs[r * kMbD + lid] = sycl::bit_cast<sycl::half>(vb);
                }
                it.barrier(sycl::access::fence_space::local_space);
                // head hd's scores of keys lane and lane + 16
                float s0 = 0.0f, s1 = 0.0f;
                const float* qh = &qs[hd * kMbD];
#pragma unroll 8
                for (int d = 0; d < kMbD; ++d) {
                    const float qd = qh[d];
                    s0 = sycl::fma(qd, (float) kt[d * kMbK + lane], s0);
                    s1 = sycl::fma(qd, (float) kt[d * kMbK + lane + 16], s1);
                }
                if (lane >= nk) s0 = -INFINITY;
                if (lane + 16 >= nk) s1 = -INFINITY;
                const float bm = sycl::reduce_over_group(sg, sycl::fmax(s0, s1), sycl::maximum<float>());
                const float mn = sycl::fmax(m, bm), corr = sycl::exp(m - mn);
                const float p0 = sycl::exp(s0 - mn), p1 = sycl::exp(s1 - mn);
                l = l * corr + sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                m = mn;
                ps[hd * kMbK + lane] = p0;
                ps[hd * kMbK + lane + 16] = p1;
                sycl::group_barrier(sg);
#pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] *= corr;
                for (int k = 0; k < nk; ++k) {
                    const float p = ps[hd * kMbK + k];
#pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] = sycl::fma(p, (float) vs[k * kMbD + e * 16 + lane], acc[e]);
                }
            }
            const float inv = 1.0f / l;
#pragma unroll
            for (int e = 0; e < 16; ++e) o[(t * kMbH + hd) * kMbD + e * 16 + lane] = acc[e] * inv;
        });
    });
}

void mqa_block_q8(sycl::queue& qu, const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc,
                  const uint16_t* vs_q8, const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, float scale,
                  sycl::event& ev) {
    constexpr int kNg = kMbD / kNcKvQ8Group;
    ev = qu.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(kMbH * kMbD), h);
        sycl::local_accessor<sycl::half, 1> kt(sycl::range<1>(kMbD * kMbK), h);   // [d][k]
        sycl::local_accessor<sycl::half, 1> vs(sycl::range<1>(kMbK * kMbD), h);   // [k][d]
        sycl::local_accessor<float, 1> ps(sycl::range<1>(kMbH * kMbK), h);
        sycl::local_accessor<int32_t, 1> cs(sycl::range<1>(kMbK), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) T * 256), sycl::range<1>(256)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0), hd = lid / 16, lane = lid % 16, g = lid >> 6;
            for (int i = lid; i < kMbH * kMbD; i += 256) qs[i] = q[t * kMbH * kMbD + i] * scale;
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            float acc[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) acc[e] = 0.0f;
            float m = -INFINITY, l = 0.0f;
            for (int64_t j0 = 0; j0 < n; j0 += kMbK) {
                const int nk = (int) sycl::min<int64_t>(kMbK, n - j0);
                it.barrier(sycl::access::fence_space::local_space);
                if (lid < kMbK) cs[lid] = lid < nk ? (picked ? sel[t * top + j0 + lid] : (int32_t) (j0 + lid)) : -1;
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 4
                for (int r = 0; r < kMbK; ++r) {
                    const int32_t c = cs[r];
                    const sycl::half kh = c >= 0
                        ? sycl::half((float) kc[(int64_t) c * kMbD + lid] * h2f(ks[(int64_t) c * kNg + g]))
                        : sycl::half(0.0f);
                    const sycl::half vh = c >= 0
                        ? sycl::half((float) vc[(int64_t) c * kMbD + lid] * h2f(vs_q8[(int64_t) c * kNg + g]))
                        : sycl::half(0.0f);
                    kt[lid * kMbK + r] = kh;
                    vs[r * kMbD + lid] = vh;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float s0 = 0.0f, s1 = 0.0f;
                const float* qh = &qs[hd * kMbD];
#pragma unroll 8
                for (int d = 0; d < kMbD; ++d) {
                    const float qd = qh[d];
                    s0 = sycl::fma(qd, (float) kt[d * kMbK + lane], s0);
                    s1 = sycl::fma(qd, (float) kt[d * kMbK + lane + 16], s1);
                }
                if (lane >= nk) s0 = -INFINITY;
                if (lane + 16 >= nk) s1 = -INFINITY;
                const float bm = sycl::reduce_over_group(sg, sycl::fmax(s0, s1), sycl::maximum<float>());
                const float mn = sycl::fmax(m, bm), corr = sycl::exp(m - mn);
                const float p0 = sycl::exp(s0 - mn), p1 = sycl::exp(s1 - mn);
                l = l * corr + sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                m = mn;
                ps[hd * kMbK + lane] = p0;
                ps[hd * kMbK + lane + 16] = p1;
                sycl::group_barrier(sg);
#pragma unroll
                for (int e = 0; e < 16; ++e) acc[e] *= corr;
                for (int k = 0; k < nk; ++k) {
                    const float p = ps[hd * kMbK + k];
#pragma unroll
                    for (int e = 0; e < 16; ++e) acc[e] = sycl::fma(p, (float) vs[k * kMbD + e * 16 + lane], acc[e]);
                }
            }
            const float inv = 1.0f / l;
#pragma unroll
            for (int e = 0; e < 16; ++e) o[(t * kMbH + hd) * kMbD + e * 16 + lane] = acc[e] * inv;
        });
    });
}
}  // namespace

void nc_mqa_split(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o,
                  int64_t T, int64_t pos0, int NH, int HD, float scale, float* part, void* stream,
                  int64_t fixed_rows) {
    if (T <= 0) return;
    need(q && kc && vc && o && part, "nc_mqa_split: null pointer");
    static const bool split_only = std::getenv("NC_MQA_SPLIT") != nullptr;   // a prompt's rows the split form too
    if (!split_only && T > fixed_rows && NH == kMbH && HD == kMbD) {
        // the matrix engines' form first (NC_MQA_XMX=0: the block form)
        static const bool xmx = [] { const char* v = std::getenv("NC_MQA_XMX"); return v == nullptr || v[0] != '0'; }();
        if (xmx && nc_mqa_xmx(q, kc, vc, sel, top, o, T, pos0, NH, HD, scale, stream)) return;
        sycl::event ev;
        mqa_block(queue_for(stream), q, kc, vc, sel, top, o, T, pos0, scale, ev);
        done(stream, ev, "nc_mqa_split");
        return;
    }
    need(HD % 16 == 0 && HD <= 256, "nc_mqa_split: head width a multiple of 16, at most 256");
    // the most keys a row sees: the selection's (a row of top or fewer keys is not picked: its causal count, no more
    // than top), or the last row's causal count
    const int64_t nmax = sel != nullptr ? (int64_t) top : pos0 + T;
    const std::pair<int64_t, int64_t> sl = mqa_slices(T, NH, nmax, fixed_rows);
    const int64_t S = sl.first, span = sl.second;
    const int E = HD / 16, W = HD + 2;
    sycl::queue& qu = queue_for(stream);
    const sycl::event e1 = qu.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) (T * NH * S) * 16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int64_t g = (int64_t) it.get_group(0), s = g % S, row = g / S, t = row / NH;
            const int lane = (int) sg.get_local_linear_id();
            float qv[16], acc[16];
            for (int e = 0; e < 16; ++e) {
                qv[e] = e < E ? q[row * HD + lane * E + e] : 0.0f;
                acc[e] = 0.0f;
            }
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            const int64_t j0 = s * span, j1 = sycl::min(n, j0 + span);
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t c = picked ? (int64_t) sel[t * top + j] : j;
                const uint16_t* kr = kc + c * HD + lane * E;
                float d = 0.0f;
                for (int e = 0; e < 16; ++e)
                    if (e < E) d += qv[e] * h2f(kr[e]);
                const float sc = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, sc), corr = sycl::exp(m - mn), p = sycl::exp(sc - mn);
                l = l * corr + p;
                const uint16_t* vr = vc + c * HD + lane * E;
                for (int e = 0; e < 16; ++e)
                    if (e < E) acc[e] = acc[e] * corr + p * h2f(vr[e]);
                m = mn;
            }
            float* pr = part + g * W;
            for (int e = 0; e < 16; ++e)
                if (e < E) pr[lane * E + e] = acc[e];
            if (lane == 0) {
                pr[HD] = m;
                pr[HD + 1] = l;
            }
        });
    const sycl::event e2 = qu.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.parallel_for(sycl::range<1>((size_t) (T * NH * HD)), [=](sycl::id<1> id) {
            const int64_t row = (int64_t) id[0] / HD;
            const int i = (int) ((int64_t) id[0] % HD);
            const float* pr = part + row * S * W;
            float M = -INFINITY;
            for (int64_t s = 0; s < S; ++s) M = sycl::fmax(M, pr[s * W + HD]);
            float L = 0.0f, a = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                const float ms = pr[s * W + HD];
                if (ms == -INFINITY) continue;
                const float w = sycl::exp(ms - M);
                L += pr[s * W + HD + 1] * w;
                a += pr[s * W + i] * w;
            }
            o[row * HD + i] = a / L;
        });
    });
    done(stream, e2, "nc_mqa_split");
}

void nc_mqa_split_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
                     const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
                     float* part, void* stream, int64_t fixed_rows) {
    if (T <= 0) return;
    need(q && kc && ks && vc && vs && o && part, "nc_mqa_split_q8: null pointer");
    static const bool split_only = std::getenv("NC_MQA_SPLIT") != nullptr;
    if (!split_only && T > fixed_rows && NH == kMbH && HD == kMbD) {
        static const bool xmx = [] { const char* v = std::getenv("NC_MQA_XMX"); return v == nullptr || v[0] != '0'; }();
        if (xmx && nc_mqa_xmx_q8(q, kc, ks, vc, vs, sel, top, o, T, pos0, NH, HD, scale, stream)) return;
        sycl::event ev;
        mqa_block_q8(queue_for(stream), q, kc, ks, vc, vs, sel, top, o, T, pos0, scale, ev);
        done(stream, ev, "nc_mqa_split_q8");
        return;
    }
    need(HD > 0 && HD % kNcKvQ8Group == 0 && HD <= 256, "nc_mqa_split_q8: head width a multiple of 64, at most 256");
    const int64_t nmax = sel != nullptr ? (int64_t) top : pos0 + T;
    const std::pair<int64_t, int64_t> sl = mqa_slices(T, NH, nmax, fixed_rows);
    const int64_t S = sl.first, span = sl.second;
    const int E = HD / 16, W = HD + 2, ng = HD / kNcKvQ8Group;
    const bool single_group = (kNcKvQ8Group % E) == 0;
    sycl::queue& qu = queue_for(stream);
    const sycl::event e1 = qu.parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) (T * NH * S) * 16), sycl::range<1>(16)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int64_t g = (int64_t) it.get_group(0), s = g % S, row = g / S, t = row / NH;
            const int lane = (int) sg.get_local_linear_id();
            const int g0 = (lane * E) >> 6;
            float qv[16], acc[16];
            for (int e = 0; e < 16; ++e) {
                qv[e] = e < E ? q[row * HD + lane * E + e] : 0.0f;
                acc[e] = 0.0f;
            }
            const bool picked = sel != nullptr && sel[t * top] >= 0;
            const int64_t n = picked ? top : pos0 + t + 1;
            const int64_t j0 = s * span, j1 = sycl::min(n, j0 + span);
            float m = -INFINITY, l = 0.0f;
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t c = picked ? (int64_t) sel[t * top + j] : j;
                const int8_t* kr = kc + c * HD + lane * E;
                float d = 0.0f;
                if (single_group) {
                    const float sk = h2f(ks[c * ng + g0]);
                    for (int e = 0; e < 16; ++e)
                        if (e < E) d += qv[e] * ((float) kr[e] * sk);
                } else {
                    for (int e = 0; e < 16; ++e)
                        if (e < E) d += qv[e] * ((float) kr[e] * h2f(ks[c * ng + ((lane * E + e) >> 6)]));
                }
                const float sc = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                const float mn = sycl::fmax(m, sc), corr = sycl::exp(m - mn), p = sycl::exp(sc - mn);
                l = l * corr + p;
                const int8_t* vr = vc + c * HD + lane * E;
                if (single_group) {
                    const float sv = h2f(vs[c * ng + g0]);
                    for (int e = 0; e < 16; ++e)
                        if (e < E) acc[e] = acc[e] * corr + p * ((float) vr[e] * sv);
                } else {
                    for (int e = 0; e < 16; ++e)
                        if (e < E) acc[e] = acc[e] * corr + p * ((float) vr[e] * h2f(vs[c * ng + ((lane * E + e) >> 6)]));
                }
                m = mn;
            }
            float* pr = part + g * W;
            for (int e = 0; e < 16; ++e)
                if (e < E) pr[lane * E + e] = acc[e];
            if (lane == 0) {
                pr[HD] = m;
                pr[HD + 1] = l;
            }
        });
    const sycl::event e2 = qu.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.parallel_for(sycl::range<1>((size_t) (T * NH * HD)), [=](sycl::id<1> id) {
            const int64_t row = (int64_t) id[0] / HD;
            const int i = (int) ((int64_t) id[0] % HD);
            const float* pr = part + row * S * W;
            float M = -INFINITY;
            for (int64_t s = 0; s < S; ++s) M = sycl::fmax(M, pr[s * W + HD]);
            float L = 0.0f, a = 0.0f;
            for (int64_t s = 0; s < S; ++s) {
                const float ms = pr[s * W + HD];
                if (ms == -INFINITY) continue;
                const float w = sycl::exp(ms - M);
                L += pr[s * W + HD + 1] * w;
                a += pr[s * W + i] * w;
            }
            o[row * HD + i] = a / L;
        });
    });
    done(stream, e2, "nc_mqa_split_q8");
}

void nc_embed_q8_0(const uint8_t* table, size_t row_bytes, const int32_t* tok, float* dst, int64_t T, int n,
                   void* stream) {
    if (T <= 0) return;
    need(table && tok && dst && n % 32 == 0, "nc_embed_q8_0: null pointer or a row not of 32s");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<2>((size_t) T, (size_t) n), [=](sycl::id<2> id) {
        const int64_t t = (int64_t) id[0];
        const int i = (int) id[1];
        const uint8_t* blk = table + (size_t) tok[t] * row_bytes + (size_t) (i / 32) * 34;   // a block: f16 d, 32 int8
        const float d = (float) sycl::bit_cast<sycl::half>((uint16_t) (blk[0] | (blk[1] << 8)));
        dst[t * n + i] = d * (float) static_cast<int8_t>(blk[2 + i % 32]);
    });
    done(stream, e, "nc_embed_q8_0");
}

void nc_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    need(x && y, "nc_to_f16: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        y[id[0]] = sycl::bit_cast<uint16_t>(sycl::half(x[id[0]]));
    });
    done(stream, e, "nc_to_f16");
}

void nc_iota(int32_t* x, int64_t n, void* stream) {
    if (n <= 0) return;
    need(x != nullptr, "nc_iota: null pointer");
    const sycl::event e = queue_for(stream).parallel_for(sycl::range<1>((size_t) n),
                                                         [=](sycl::id<1> id) { x[id[0]] = (int32_t) id[0]; });
    done(stream, e, "nc_iota");
}

size_t nc_mmq_act_bytes(int64_t rows, int64_t cols) { return iq_mmq_act_bytes(rows, cols); }
size_t nc_mmq_row_bytes(int ggml_type, int64_t cols) { return iq_mmq_row_bytes(ggml_type, cols); }
bool nc_mmq_type_ok(int ggml_type) { return iq_mmq_type_ok(ggml_type); }

void nc_mmq_quantize(int ggml_type, const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t rows,
                     void* stream) {
    if (rows <= 0) return;
    const sycl::event e = iq_mmq_quantize(queue_for(stream), x, ids, xq, cols, cols, rows,
                                          iq_mmq_type_sums(ggml_type), iq_mmq_type_dup(ggml_type));
    done(stream, e, "nc_mmq_quantize");
}

void nc_mmq_quantize_scatter(int ggml_type, const float* x, const int32_t* slot, void* xq, int64_t cols,
                             int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || k_used <= 0) return;
    const sycl::event e = iq_mmq_quantize_scatter(queue_for(stream), x, slot, xq, cols, cols, tokens, k_used,
                                                  iq_mmq_type_sums(ggml_type), iq_mmq_type_dup(ggml_type));
    done(stream, e, "nc_mmq_quantize_scatter");
}

namespace {
// rows of relu(c tanh(x / c))^2 (nc_relu2's values) as the quantizer reads them
struct Relu2Rows {
    static constexpr bool kRows = true;
    const float* x;
    int64_t ld;
    float clamp;
    float operator()(int64_t r, int64_t c, int j) const {
        float v = x[r * ld + c * q8act::kBlock + j];
        if (clamp > 0.0f) v = clamp * sycl::tanh(v / clamp);
        v = sycl::fmax(v, 0.0f);
        return v * v;
    }
};
}  // namespace

void nc_mmq_quantize_relu2(int ggml_type, const float* x, void* xq, int64_t cols, int64_t rows, float c, void* stream) {
    if (rows <= 0) return;
    need(x && xq && cols % 32 == 0, "nc_mmq_quantize_relu2: null pointer or cols not of 32s");
    const int rep = iq_mmq_type_dup(ggml_type) ? 2 : 1;
    const int64_t oc = cols * rep;
    auto* x8 = static_cast<int8_t*>(xq);
    auto* xs = reinterpret_cast<float*>(x8 + rows * oc);
    float* xu = xs + rows * (oc / 32);
    const int64_t nb = cols / 32;
    const Relu2Rows src{x, cols, c};
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (iq_mmq_type_sums(ggml_type)) {
        q8act::Rows<true> out{x8, xs, xu, oc, oc / 32, rep};
        e = q8act::quantize<8, q8act::Mul>(q, rows * nb, nb, src, out);
    } else {
        q8act::Rows<false> out{x8, xs, xu, oc, oc / 32, rep};
        e = q8act::quantize<8, q8act::Mul>(q, rows * nb, nb, src, out);
    }
    done(stream, e, "nc_mmq_quantize_relu2");
}

void nc_mmq_grouped(int ggml_type, const void* w, size_t expert_bytes, int64_t w_rows, int64_t w_cols, int n,
                    const void* xq, int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids,
                    float* dst, void* stream) {
    if (total_rows <= 0) return;
    const sycl::event e = iq_mmq_grouped(queue_for(stream), ggml_type, w, expert_bytes, w_rows, w_cols, n, xq,
                                         total_rows, bounds, max_rows, ids, dst, w_rows);
    done(stream, e, "nc_mmq_grouped");
}

void nc_mmq_choose_forms(int ggml_type, int64_t w_rows, int64_t w_cols, int n, void* stream) {
    iq_mmq_choose_forms(queue_for(stream), ggml_type, w_rows, w_cols, n);
}

}  // namespace strata::kernels
