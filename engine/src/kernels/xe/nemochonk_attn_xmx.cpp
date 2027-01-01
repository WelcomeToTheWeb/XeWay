// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/nemochonk_attn_xmx.cpp - NemoChonk's prompt MQA (nc_mqa_split's semantics for a prompt's rows) on
// Xe's matrix engines.  See include/strata/kernels/nemochonk.hpp.
//
// ds41_attn_xmx.cpp's scheme with NemoChonk's keys: 16 query heads of 256 sharing one K row and one V row (FP16 in
// the cache), a token's keys its selection's (sel) or, without one, every key up to its own:
//   * a work-group of 8 sub-groups takes one token's 16 heads and walks its keys CH at a time with an online softmax;
//     sub-groups 2g and 2g + 1 own dims [64g, 64g + 64) for q.k and p.v, heads 0-7 and 8-15;
//   * a chunk's K and V rows are gathered once into local memory (16-byte copies: they are FP16 already) and serve as
//     col-major B (K) and row-major B (V);
//   * q and p are FP16 hi + lo (about 22 bits), q scaled by a power of two into FP16's range first, as there.
#include "strata/kernels/nemochonk.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/core/runtime.hpp"
#include "device_target.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_nemochonk_attn_xmx
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using sycl::half;

constexpr int L = 256;            // a head's dims (and a K or V row's)
constexpr int R = 16;             // heads: two 8-row tiles
constexpr int NG = L / 64;        // 64-dim groups
constexpr int SGS = 16;           // sub-group size
constexpr int NSG = 2 * NG;       // sub-groups: a group's dims x a tile of 8 rows
constexpr int WG = NSG * SGS;     // work-items
constexpr int CH = 16;            // keys a chunk: a lane each in the softmax
constexpr int QS = L + 8;         // row strides in halves (16-byte aligned rows)
constexpr int KR = L + 8;
[[maybe_unused]] constexpr int TM = 8, TN = 16, TK = 16;
[[maybe_unused]] constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
[[maybe_unused]] constexpr float TAU = 8.0f;                   // a row's reference moves past 2^TAU only
[[maybe_unused]] constexpr float PSCALE = 16384.0f / 256.0f;   // p' = p 2^(14 - TAU) <= 2^14 within FP16
[[maybe_unused]] constexpr float LOG2E = 1.4426950408889634f;

template<typename A>
inline auto at(const A& a, size_t off) {
    return a.template get_multi_ptr<sycl::access::decorated::no>() + off;
}

template<bool Q8>
struct NcXmx {
    const float* q;
    const uint16_t* kc;
    const uint16_t* vc;
    const int8_t* kc_q8;
    const uint16_t* ks_q8;
    const int8_t* vc_q8;
    const uint16_t* vs_q8;
    const int32_t* sel;
    int top;
    int64_t pos0;
    float scale_log2;
    float* out;
    sycl::local_accessor<half, 1> qhl;      // qh [R][QS], ql [R][QS]
    sycl::local_accessor<half, 1> kb;       // the chunk's K rows [CH][KR]
    sycl::local_accessor<half, 1> vb;       // its V rows [CH][KR]
    sycl::local_accessor<int32_t, 1> rows;  // their cells (-1: none)
    sycl::local_accessor<float, 3> part;    // [NG][R][CH]: q.k per 64-dim group
    sycl::local_accessor<half, 3> pp;       // [2][R][CH]: p' hi, lo
    sycl::local_accessor<float, 1> mrow, lsum, alpha;

    static void split(float x, half& hi, half& lo) {
        hi = half(x);
        lo = half(x - f32_from_f16(sycl::bit_cast<uint16_t>(hi)));
    }

    void operator()(sycl::nd_item<1> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t t_ = (int64_t) it.get_group(0);
        const int t = (int) it.get_local_id(0), s = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int g = s / 2, mt = s % 2;   // this sub-group's dim group and row tile
        const float* qp = q + t_ * R * L;
        float* op = out + t_ * R * L;
        const bool picked = sel != nullptr && sel[t_ * top] >= 0;
        const int64_t width = picked ? top : pos0 + t_ + 1;
        const int32_t* tsel = sel != nullptr ? sel + t_ * top : nullptr;
        const size_t QH = 0, QL = (size_t) R * QS;

        // q: 16 heads, times 2^(14 - e) for its largest |value| < 2^e, as FP16 hi + lo
        float qm = 0.0f;
        for (int i = t; i < R * L; i += WG) qm = sycl::fmax(qm, sycl::fabs(qp[i]));
        qm = sycl::reduce_over_group(grp, qm, sycl::maximum<float>());
        const int qe = qm > 0.0f ? (int) ((sycl::bit_cast<uint32_t>(qm) >> 23) & 0xFF) - 126 : 0;   // qm < 2^qe
        const float qup = sycl::ldexp(1.0f, 14 - qe), qdown = sycl::ldexp(scale_log2, qe - 14);
        for (int i = t; i < R * L; i += WG) {
            const int r = i / L, d = i % L;
            half hi, lo;
            split(qp[i] * qup, hi, lo);
            qhl[QH + (size_t) r * QS + d] = hi;
            qhl[QL + (size_t) r * QS + d] = lo;
        }
        if (t < R) {
            mrow[t] = NEG_INF;
            lsum[t] = 0.0f;
        }
        sycl::group_barrier(grp);
        mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> qa[4], qb[4];
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = (size_t) mt * TM * QS + (size_t) g * 64 + (size_t) kk * TK;
            mx::joint_matrix_load(sg, qa[kk], at(qhl, QH + off), QS);
            mx::joint_matrix_load(sg, qb[kk], at(qhl, QL + off), QS);
        }
        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> acc[4];
        for (int nt = 0; nt < 4; ++nt) mx::joint_matrix_fill(sg, acc[nt], 0.0f);

        for (int64_t c0 = 0; c0 < width; c0 += CH) {   // uniform over the work-group
            const int nh = (int) sycl::min<int64_t>(CH, width - c0);
            if (t < CH) {
                int32_t r = -1;
                if (t < nh) r = picked ? tsel[c0 + t] : (int32_t) (c0 + t);
                rows[t] = r;
            }
            sycl::group_barrier(grp);   // rows ready; the last chunk is done with kb, vb, part, pp
            for (int i = t; i < CH * (L / 8); i += WG) {   // 8 values a work-item a step, K then V
                const int c = i / (L / 8), pc = i % (L / 8) * 8;
                const int32_t r = rows[c];
                if constexpr (!Q8) {
                    sycl::vec<uint16_t, 8> kv(0), vv(0);
                    if (r >= 0) {
                        kv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(kc + (int64_t) r * L + pc);
                        vv = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(vc + (int64_t) r * L + pc);
                    }
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(&kb[(size_t) c * KR + pc]) = kv;
                    *reinterpret_cast<sycl::vec<uint16_t, 8>*>(&vb[(size_t) c * KR + pc]) = vv;
                } else {
                    sycl::vec<half, 8> kh(half(0.0f)), vh(half(0.0f));
                    if (r >= 0) {
                        const int g8 = pc >> 6;
                        const sycl::vec<int8_t, 8> qk =
                            *reinterpret_cast<const sycl::vec<int8_t, 8>*>(kc_q8 + (int64_t) r * L + pc);
                        const sycl::vec<int8_t, 8> qv =
                            *reinterpret_cast<const sycl::vec<int8_t, 8>*>(vc_q8 + (int64_t) r * L + pc);
                        const float sk = f32_from_f16(ks_q8[(int64_t) r * NG + g8]);
                        const float sv = f32_from_f16(vs_q8[(int64_t) r * NG + g8]);
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            kh[u] = half((float) qk[u] * sk);
                            vh[u] = half((float) qv[u] * sv);
                        }
                    }
                    *reinterpret_cast<sycl::vec<half, 8>*>(&kb[(size_t) c * KR + pc]) = kh;
                    *reinterpret_cast<sycl::vec<half, 8>*>(&vb[(size_t) c * KR + pc]) = vh;
                }
            }
            sycl::group_barrier(grp);
            {   // q.k of this sub-group's 8 rows and 64 dims over the CH keys: hi and lo
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c;
                mx::joint_matrix_fill(sg, c, 0.0f);
                for (int kk = 0; kk < 4; ++kk) {
                    mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                    mx::joint_matrix_load(sg, b, at(kb, (size_t) g * 64 + (size_t) kk * TK), KR);
                    mx::joint_matrix_mad(sg, c, qa[kk], b, c);
                    mx::joint_matrix_mad(sg, c, qb[kk], b, c);
                }
                mx::joint_matrix_store(sg, c, at(part, (size_t) (g * R + mt * TM) * CH), CH, mx::layout::row_major);
            }
            sycl::group_barrier(grp);
            for (int r = s; r < R; r += NSG) {   // online softmax: a row a sub-group at a time, lane = key
                const int cc = lane;
                float sc = part[0][r][cc];
                for (int gg = 1; gg < NG; ++gg) sc += part[gg][r][cc];
                const float x = cc < nh && rows[cc] >= 0 ? sc * qdown : NEG_INF;
                const float mxv = sycl::reduce_over_group(sg, x, sycl::maximum<float>());
                const float m_old = mrow[r];
                const float m_new = m_old == NEG_INF || mxv > m_old + TAU ? mxv : m_old;
                const float e = x == NEG_INF ? 0.0f : sycl::exp2(x - m_new);
                const float sum = sycl::reduce_over_group(sg, e, sycl::plus<float>());
                half hi, lo;
                split(e * PSCALE, hi, lo);
                pp[0][r][cc] = hi;
                pp[1][r][cc] = lo;
                sycl::group_barrier(sg);
                if (lane == 0) {
                    const float a = m_old == m_new ? 1.0f : m_old == NEG_INF ? 0.0f : sycl::exp2(m_old - m_new);
                    alpha[r] = a;
                    lsum[r] = sycl::fma(lsum[r], a, sum);
                    mrow[r] = m_new;
                }
            }
            sycl::group_barrier(grp);
            {   // p.v: this sub-group's 8 rows x its 64 dims (an 8 x 16 accumulator's lane holds a column, element i in
                // row i: Xe's DPAS layout, as ds41_attn_xmx.cpp relies on)
                float f[TM];
                bool same = true;
                for (int i = 0; i < TM; ++i) {
                    f[i] = alpha[mt * TM + i];
                    same = same && f[i] == 1.0f;
                }
                if (!same)
                    for (int nt = 0; nt < 4; ++nt) {
                        int i = 0;
                        mx::joint_matrix_apply(sg, acc[nt], [&](float& x) { x *= f[i++]; });
                    }
                mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> ph, pl;
                mx::joint_matrix_load(sg, ph, at(pp, (size_t) (mt * TM) * CH), CH);
                mx::joint_matrix_load(sg, pl, at(pp, (size_t) (R + mt * TM) * CH), CH);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::row_major> b;
                    mx::joint_matrix_load(sg, b, at(vb, (size_t) g * 64 + (size_t) nt * TN), KR);
                    mx::joint_matrix_mad(sg, acc[nt], ph, b, acc[nt]);
                    mx::joint_matrix_mad(sg, acc[nt], pl, b, acc[nt]);
                }
            }
        }
        sycl::group_barrier(grp);
        for (int nt = 0; nt < 4; ++nt)
            ix::joint_matrix_apply(sg, acc[nt], [&](float& x, size_t row, size_t col) {
                const int r = mt * TM + (int) row;
                const float l = lsum[r];
                op[(int64_t) r * L + g * 64 + nt * TN + (int) col] = l > 0.0f ? x * (1.0f / PSCALE) / l : 0.0f;
            });
#endif
    }
    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<SGS>};
    }
};

constexpr size_t local_bytes() {
    return (size_t) (2 * R * QS + 2 * CH * KR) * 2 + (size_t) CH * 4 + (size_t) NG * R * CH * 4 +
           (size_t) 2 * R * CH * 2 + 3 * R * 4;
}

}  // namespace

bool nc_mqa_xmx(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int top, float* o,
                int64_t T, int64_t pos0, int NH, int HD, float scale, void* stream) {
    if (T <= 0) return true;
    if (NH != R || HD != L || T > 0x7fffffff || (sel != nullptr && top <= 0)) return false;
    if (!xmx_available(XmxType::f16)) return false;
    auto& queue = core::Runtime::get().stream(stream);
    if (queue.get_device().get_info<sycl::info::device::local_mem_size>() < local_bytes()) return false;
    const float scale_log2 = scale * LOG2E;
    const auto e = queue.submit([&](sycl::handler& h) {
        NcXmx<false> k{q, kc, vc, nullptr, nullptr, nullptr, nullptr, sel, top, pos0, scale_log2, o,
                       sycl::local_accessor<half, 1>(sycl::range<1>(2 * R * QS), h),
                       sycl::local_accessor<half, 1>(sycl::range<1>(CH * KR), h),
                       sycl::local_accessor<half, 1>(sycl::range<1>(CH * KR), h),
                       sycl::local_accessor<int32_t, 1>(sycl::range<1>(CH), h),
                       sycl::local_accessor<float, 3>(sycl::range<3>(NG, R, CH), h),
                       sycl::local_accessor<half, 3>(sycl::range<3>(2, R, CH), h),
                       sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                       sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                       sycl::local_accessor<float, 1>(sycl::range<1>(R), h)};
        h.parallel_for(sycl::nd_range<1>((size_t) T * WG, (size_t) WG), k);
    });
    if (!stream) core::Runtime::get().wait(e, "nc_mqa_xmx");
    return true;
}

bool nc_mqa_xmx_q8(const float* q, const int8_t* kc, const uint16_t* ks, const int8_t* vc, const uint16_t* vs,
                   const int32_t* sel, int top, float* o, int64_t T, int64_t pos0, int NH, int HD, float scale,
                   void* stream) {
    if (T <= 0) return true;
    if (NH != R || HD != L || T > 0x7fffffff || (sel != nullptr && top <= 0)) return false;
    if (!xmx_available(XmxType::f16)) return false;
    auto& queue = core::Runtime::get().stream(stream);
    if (queue.get_device().get_info<sycl::info::device::local_mem_size>() < local_bytes()) return false;
    const float scale_log2 = scale * LOG2E;
    const auto e = queue.submit([&](sycl::handler& h) {
        NcXmx<true> k{q, nullptr, nullptr, kc, ks, vc, vs, sel, top, pos0, scale_log2, o,
                      sycl::local_accessor<half, 1>(sycl::range<1>(2 * R * QS), h),
                      sycl::local_accessor<half, 1>(sycl::range<1>(CH * KR), h),
                      sycl::local_accessor<half, 1>(sycl::range<1>(CH * KR), h),
                      sycl::local_accessor<int32_t, 1>(sycl::range<1>(CH), h),
                      sycl::local_accessor<float, 3>(sycl::range<3>(NG, R, CH), h),
                      sycl::local_accessor<half, 3>(sycl::range<3>(2, R, CH), h),
                      sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                      sycl::local_accessor<float, 1>(sycl::range<1>(R), h),
                      sycl::local_accessor<float, 1>(sycl::range<1>(R), h)};
        h.parallel_for(sycl::nd_range<1>((size_t) T * WG, (size_t) WG), k);
    });
    if (!stream) core::Runtime::get().wait(e, "nc_mqa_xmx_q8");
    return true;
}

}  // namespace strata::kernels
