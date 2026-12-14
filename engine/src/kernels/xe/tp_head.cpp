// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The tensor-parallel layout's split head (tp_head.hpp).
#include "strata/kernels/tp_head.hpp"
#include "strata/core/runtime.hpp"
#include <sycl/sycl.hpp>
#include <limits>

namespace strata::kernels {
namespace {

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
constexpr int kThreads = 256;

// (v, i) beats (bv, bi): the larger value, the lower id of a tie (an order-free rule: any reduction order, one answer)
inline bool beats(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

}  // namespace

void tp_head_pick_local(const float* logits, int T, int vn, int v0, int n_vocab, int gpu, float* pick, void* stream) {
    if (T <= 0) return;
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(kThreads), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(kThreads), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * kThreads, kThreads), [=](sycl::nd_item<1> it) {
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * (size_t) vn;
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_vocab;   // none: loses to every candidate
            for (int v = tid; v < vn; v += kThreads) {
                const float s = l[v];
                if (s > bv) { bv = s; bi = v0 + v; }   // NaN and -inf never taken; the first of a tie kept
            }
            sv[tid] = bv;
            si[tid] = bi;
            for (int w = kThreads / 2; w > 0; w >>= 1) {
                sycl::group_barrier(it.get_group());
                if (tid < w && beats(sv[tid + w], si[tid + w], sv[tid], si[tid])) {
                    sv[tid] = sv[tid + w];
                    si[tid] = si[tid + w];
                }
            }
            if (tid == 0) {
                float* mine = pick + (size_t) gpu * 2 * T;
                float* other = pick + (size_t) (1 - gpu) * 2 * T;
                mine[t] = sv[0];
                mine[T + t] = (float) si[0];   // exact: ids < 2^24
                other[t] = 0.0f;
                other[T + t] = 0.0f;
            }
        });
    });
}

void tp_head_pick_merge(const float* pick, int T, int n_vocab, int* out, void* stream) {
    if (T <= 0) return;
    Q(stream).parallel_for(sycl::range<1>((size_t) T), [=](sycl::id<1> id) {
        const int t = (int) id[0];
        const float v0 = pick[t], v1 = pick[2 * T + t];
        const int i0 = (int) pick[T + t], i1 = (int) pick[3 * T + t];
        const int i = beats(v1, i1, v0, i0) ? i1 : i0;
        out[t] = i < n_vocab ? i : 0;   // sample_tokens' greedy answer where no logit was taken
    });
}

namespace {
// an online softmax's (max, index, sum of exp(l - max)) pair joined with another; the lower index keeps a tie
inline void join(float& m, int& i, float& s, float om, int oi, float os) {
    if (om == -std::numeric_limits<float>::infinity()) return;
    if (m == -std::numeric_limits<float>::infinity()) { m = om; i = oi; s = os; return; }
    if (om > m) { s = s * sycl::exp(m - om) + os; m = om; i = oi; }
    else { s += os * sycl::exp(om - m); if (om == m && oi < i) i = oi; }
}
}  // namespace

void tp_draft_pick_local(const float* logits, int vn, const int32_t* ids, int gpu, float* x, void* stream) {
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(kThreads), h);
        sycl::local_accessor<float, 1> ss(sycl::range<1>(kThreads), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(kThreads), h);
        h.parallel_for(sycl::nd_range<1>(kThreads, kThreads), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            constexpr float ninf = -std::numeric_limits<float>::infinity();
            float m = ninf, s = 0.0f;
            int bi = vn;
            for (int v = tid; v < vn; v += kThreads) {
                const float l = logits[v];
                if (!(l > ninf)) continue;   // NaN and -inf: never taken, no mass
                if (l > m) { s = (m == ninf ? 0.0f : s * sycl::exp(m - l)) + 1.0f; m = l; bi = v; }
                else s += sycl::exp(l - m);
            }
            sm[tid] = m; ss[tid] = s; si[tid] = bi;
            for (int w = kThreads / 2; w > 0; w >>= 1) {
                sycl::group_barrier(it.get_group());
                if (tid < w) {
                    float a = sm[tid], b = ss[tid];
                    int c = si[tid];
                    join(a, c, b, sm[tid + w], si[tid + w], ss[tid + w]);
                    sm[tid] = a; ss[tid] = b; si[tid] = c;
                }
            }
            if (tid == 0) {
                float* mine = x + gpu * 3;
                float* other = x + (1 - gpu) * 3;
                const bool any = si[0] < vn;
                mine[0] = sm[0];
                mine[1] = any ? (float) ids[si[0]] : -1.0f;   // exact: ids < 2^24
                mine[2] = any ? ss[0] : 0.0f;
                other[0] = 0.0f; other[1] = 0.0f; other[2] = 0.0f;
            }
        });
    });
}

void tp_draft_pick_merge(const float* x, int32_t* out_id, float* out_prob, void* stream) {
    Q(stream).single_task([=] {
        constexpr float ninf = -std::numeric_limits<float>::infinity();
        const float m0 = x[0], m1 = x[3], s0 = x[2], s1 = x[5];
        const int i0 = (int) x[1], i1 = (int) x[4];
        const bool one = i1 >= 0 && (i0 < 0 || m1 > m0);   // GPU 0 keeps a tie: its share's draft indices are lower
        const float m = one ? m1 : m0;
        float tot = 0.0f;
        if (i0 >= 0 && m0 > ninf) tot += s0 * sycl::exp(m0 - m);
        if (i1 >= 0 && m1 > ninf) tot += s1 * sycl::exp(m1 - m);
        const int id = one ? i1 : i0;
        *out_id = id >= 0 ? id : 0;   // sample_tokens' greedy answer where no logit was taken
        *out_prob = tot > 0.0f ? 1.0f / tot : 0.0f;
    });
}

}  // namespace strata::kernels
