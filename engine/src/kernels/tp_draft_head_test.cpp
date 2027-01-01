// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// The split DRAFT head (tp_head.hpp's tp_draft_pick_*, sampler.hpp's coupled_draft_lists_local / _pick_merged)
// against the whole head's own path, on the first GPU: both GPUs' halves are run here one after the other, their
// exchange buffers added as tp_allreduce adds them, then merged.
//   greedy: the pick of sample_tokens + map_ids and the probability of row_top_prob (to 1e-5 relative: the sums run in
//           another order);
//   coupled: coupled_draft_sample's token and probability, to the bit, under several chains (temperature, top_k,
//            top_p, min_p, penalties over a history, Gumbel), draw counters and an odd split of the draft subset.
#include "strata/kernels/tp_head.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace core = strata::core;

namespace {
template <typename T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    g::alloc_device(&d, std::max<size_t>(1, h.size()) * sizeof(T));
    if (!h.empty()) g::copy(d, h.data(), h.size() * sizeof(T));
    return d;
}
template <typename T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    g::copy(h.data(), d, n * sizeof(T));
    return h;
}
}  // namespace

int main() {
    if (core::Runtime::count() < 1) {
        std::printf("tp_draft_head_test: no GPU, skipped\n");
        return 77;
    }
    const int V = 248320;                 // the token vocabulary
    std::mt19937 rng(11);
    // the draft subset: 106,299 ids in a shuffled order (as draft_vocab.bin's), split as MtpDrafter splits it
    std::vector<int32_t> all(V);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    const int NV = 106299, H0 = (NV + 1) / 2, H1 = NV - H0;
    std::vector<int32_t> sub(all.begin(), all.begin() + NV);
    std::vector<int32_t> inv(V, -1), inv0(V, -1), inv1(V, -1);
    for (int i = 0; i < NV; ++i) { inv[sub[i]] = i; (i < H0 ? inv0[sub[i]] : inv1[sub[i]]) = i < H0 ? i : i - H0; }
    std::vector<int32_t> sub0(sub.begin(), sub.begin() + H0), sub1(sub.begin() + H0, sub.end());
    int32_t *d_sub = dev(sub), *d_inv = dev(inv), *d_sub0 = dev(sub0), *d_sub1 = dev(sub1), *d_inv0 = dev(inv0),
            *d_inv1 = dev(inv1);
    const int nb0 = k::coupled_draft_blocks(H0), nb1 = k::coupled_draft_blocks(H1);
    const size_t xf = k::coupled_draft_split_floats(nb0 + nb1);
    if (xf == 0) { std::printf("tp_draft_head_test: the lists do not fit stage 2\n"); return 1; }
    g::Stream s = g::stream_create();
    int bad = 0;

    // ---- greedy: rows with a tie across the cut, a tie inside a half, NaN, all -inf in one half, random rows
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    std::normal_distribution<float> nd(0.f, 3.f);
    for (int r = 0; r < 6; ++r) {
        std::vector<float> l(NV);
        for (auto& x : l) x = nd(rng);
        if (r == 1) { l[H0 - 1] = 40.f; l[H0] = 40.f; }
        if (r == 2) { l[H0 + 7] = 41.f; l[H0 + 300] = 41.f; }
        if (r == 3) { l[3] = nan; l[H0 + 3] = 42.f; l[H0 + 4] = nan; }
        if (r == 4) for (int v = 0; v < H0; ++v) l[v] = -inf;
        float* d_l = dev(l);
        std::vector<float> l0(l.begin(), l.begin() + H0), l1(l.begin() + H0, l.end());
        float *d_l0 = dev(l0), *d_l1 = dev(l1);
        int32_t* d_ref = nullptr;
        float* d_rp = nullptr;
        g::alloc_device(&d_ref, 4);
        g::alloc_device(&d_rp, 4);
        k::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        k::sample_tokens(d_l, 1, NV, nullptr, 0, sp, d_ref, s);
        k::row_top_prob(d_l, 1, NV, d_ref, d_rp, s);
        k::map_ids(d_ref, d_sub, 1, s);
        float *d_x0 = nullptr, *d_x1 = nullptr, *d_xs = nullptr, *d_op = nullptr;
        int32_t* d_oi = nullptr;
        for (float** p : {&d_x0, &d_x1, &d_xs}) g::alloc_device(p, 8 * 4);
        g::alloc_device(&d_op, 4);
        g::alloc_device(&d_oi, 4);
        k::tp_draft_pick_local(d_l0, H0, d_sub0, 0, d_x0, s);
        k::tp_draft_pick_local(d_l1, H1, d_sub1, 1, d_x1, s);
        g::stream_sync(s);
        const auto x0 = host(d_x0, 6), x1 = host(d_x1, 6);
        std::vector<float> xs(6);
        for (int i = 0; i < 6; ++i) xs[i] = x0[i] + x1[i];
        g::copy(d_xs, xs.data(), 24);
        k::tp_draft_pick_merge(d_xs, d_oi, d_op, s);
        g::stream_sync(s);
        const int ref = host(d_ref, 1)[0], got = host(d_oi, 1)[0];
        const float rp = host(d_rp, 1)[0], gp = host(d_op, 1)[0];
        // a row with NaN: the same pick; the whole head's probability is NaN there (its sum takes the NaN), the split's
        // leaves the NaN out
        const bool ok = ref == got && (r == 3 || std::fabs(rp - gp) <= 1e-5f * std::max(1e-30f, std::fabs(rp)));
        bad += !ok;
        std::printf("greedy row %d: whole %d p %.7g, split %d p %.7g %s\n", r, ref, rp, got, gp, ok ? "ok" : "DIFFERS");
        for (void* p : {(void*) d_l, (void*) d_l0, (void*) d_l1, (void*) d_ref, (void*) d_rp, (void*) d_x0,
                        (void*) d_x1, (void*) d_xs, (void*) d_op, (void*) d_oi}) g::free(p);
    }

    // ---- coupled: the whole head's draw against the split's
    const int cap = core::kCoupledHistCap, j = 1;
    struct Case { float temp, top_p, min_p, present, freq, repeat; int top_k, last_n; bool gumbel; };
    const Case cases[] = {{1.0f, 0.95f, 0.f, 0.f, 0.f, 1.f, 20, 0, false},  {0.7f, 0.8f, 0.f, 1.5f, 0.f, 1.f, 20, 64, false},
                          {1.0f, 1.0f, 0.f, 0.f, 0.f, 1.f, 0, 0, false},    {1.0f, 0.95f, 0.05f, 0.f, 0.3f, 1.1f, 40, 256, false},
                          {1.0f, 0.95f, 0.f, 0.f, 0.f, 1.f, 20, 0, true},   {1.3f, 0.99f, 0.f, 0.5f, 0.f, 1.f, 64, 32, false}};
    int ci = 0;
    for (const Case& c : cases) {
        for (int draw = 0; draw < 8; ++draw, ++ci) {
            std::vector<float> l(NV);
            std::normal_distribution<float> peaky(0.f, 2.f + (float) (draw % 3));
            for (auto& x : l) x = peaky(rng);
            for (int t = 0; t < 30; ++t) l[std::uniform_int_distribution<int>(0, NV - 1)(rng)] += 8.f;  // a few likely
            if (draw == 1) { l[H0 - 1] = 30.f; l[H0] = 30.f; }   // a tie across the cut
            k::SamplerParams sp;
            sp.temperature = c.temp; sp.top_p = c.top_p; sp.min_p = c.min_p; sp.top_k = c.top_k;
            sp.penalty_last_n = c.last_n; sp.penalty_present = c.present; sp.penalty_freq = c.freq;
            sp.penalty_repeat = c.repeat; sp.seed = 1234 + (uint64_t) ci; sp.gumbel = c.gumbel;
            k::SamplerParams* d_sp = dev(std::vector<k::SamplerParams>{sp});
            // the history ring: the last ids (some in the subset, some not), -1 before them
            std::vector<int32_t> ring(cap + 16, -1);
            for (int i = cap - 200; i < cap + j; ++i)
                ring[i] = i % 3 == 0 ? sub[std::uniform_int_distribution<int>(0, NV - 1)(rng)]
                                     : std::uniform_int_distribution<int>(0, V - 1)(rng);
            int32_t *d_ra = dev(ring), *d_rb = dev(ring);
            const int32_t step = 5000 + draw * 17;
            int32_t* d_step = dev(std::vector<int32_t>{step, step + 1, 0, 0});
            // whole
            float* d_l = dev(l);
            void* scr = nullptr;
            g::alloc_device(&scr, k::coupled_draft_scratch_bytes(NV));
            int32_t* d_ref = nullptr;
            float* d_rp = nullptr;
            g::alloc_device(&d_ref, 4);
            g::alloc_device(&d_rp, 4);
            k::coupled_draft_sample(d_l, NV, d_sub, d_inv, V, d_sp, d_ra, cap, j, d_step, scr, d_ref, d_rp, s);
            // split: each half's lists, the exchange's sum, the merged pick (on GPU 0's buffer; GPU 1 alike)
            std::vector<float> l0(l.begin(), l.begin() + H0), l1(l.begin() + H0, l.end());
            float *d_l0 = dev(l0), *d_l1 = dev(l1), *d_x0 = nullptr, *d_x1 = nullptr;
            void *s0 = nullptr, *s1 = nullptr;
            g::alloc_device(&s0, k::coupled_draft_scratch_bytes(H0));
            g::alloc_device(&s1, k::coupled_draft_scratch_bytes(H1));
            g::alloc_device(&d_x0, xf * 4);
            g::alloc_device(&d_x1, xf * 4);
            k::coupled_draft_lists_local(d_l0, H0, d_sub0, d_inv0, V, d_sp, d_rb, cap, j, s0, 0, nb0, nb1, d_x0, s);
            k::coupled_draft_lists_local(d_l1, H1, d_sub1, d_inv1, V, d_sp, d_rb, cap, j, s1, 1, nb0, nb1, d_x1, s);
            g::stream_sync(s);
            const size_t nx = xf / 3 * 2;
            auto a0 = host(d_x0, nx), a1 = host(d_x1, nx);
            for (size_t i = 0; i < nx; ++i) a0[i] += a1[i];
            g::copy(d_x0, a0.data(), nx * 4);
            int32_t* d_oi = nullptr;
            float* d_op = nullptr;
            g::alloc_device(&d_oi, 4);
            g::alloc_device(&d_op, 4);
            k::coupled_draft_pick_merged(d_x0, nb0 + nb1, V, d_sp, d_rb, cap, j, d_step, d_oi, d_op, s);
            g::stream_sync(s);
            const int ref = host(d_ref, 1)[0], got = host(d_oi, 1)[0];
            const float rp = host(d_rp, 1)[0], gp = host(d_op, 1)[0];
            const int rring = host(d_ra + cap + j, 1)[0], gring = host(d_rb + cap + j, 1)[0];
            const bool ok = ref == got && std::memcmp(&rp, &gp, 4) == 0 && rring == ref && gring == got;
            bad += !ok;
            if (!ok || draw == 0)
                std::printf("coupled case %d draw %d: whole %d p %.9g, split %d p %.9g %s\n", ci / 8, draw, ref, rp, got,
                            gp, ok ? "ok" : "DIFFERS");
            for (void* p : {(void*) d_sp, (void*) d_ra, (void*) d_rb, (void*) d_step, (void*) d_l, scr, (void*) d_ref,
                            (void*) d_rp, (void*) d_l0, (void*) d_l1, (void*) d_x0, (void*) d_x1, s0, s1, (void*) d_oi,
                            (void*) d_op}) g::free(p);
        }
    }
    // ---- N-rank greedy split draft head (N = 3, 4, 8): verify exact token id and softmax prob vs whole head
    for (int nr : {3, 4, 8}) {
        std::vector<float> l(NV);
        for (auto& x : l) x = nd(rng);
        // Tie across rank 0 / rank 1 boundary
        const int bnd = (NV + nr - 1) / nr;
        l[bnd - 1] = 45.f;
        l[bnd] = 45.f;
        float* d_l = dev(l);
        int32_t* d_ref = nullptr;
        float* d_rp = nullptr;
        g::alloc_device(&d_ref, 4);
        g::alloc_device(&d_rp, 4);
        k::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        k::sample_tokens(d_l, 1, NV, nullptr, 0, sp, d_ref, s);
        k::row_top_prob(d_l, 1, NV, d_ref, d_rp, s);
        k::map_ids(d_ref, d_sub, 1, s);
        std::vector<float> xsum(static_cast<size_t>(3 * nr), 0.0f);
        for (int r = 0; r < nr; ++r) {
            const int i0 = std::min(NV, r * bnd);
            const int cnt = std::min(NV, (r + 1) * bnd) - i0;
            std::vector<float> lr(l.begin() + i0, l.begin() + i0 + cnt);
            std::vector<int32_t> subr(sub.begin() + i0, sub.begin() + i0 + cnt);
            float *d_lr = dev(lr), *d_xr = nullptr;
            int32_t* d_subr = dev(subr);
            g::alloc_device(&d_xr, static_cast<size_t>(3 * nr) * 4);
            k::tp_draft_pick_local_n(d_lr, cnt, d_subr, r, nr, d_xr, s);
            g::stream_sync(s);
            auto hx = host(d_xr, static_cast<size_t>(3 * nr));
            for (size_t i = 0; i < xsum.size(); ++i) xsum[i] += hx[i];
            g::free(d_lr); g::free(d_subr); g::free(d_xr);
        }
        float *d_xs = dev(xsum), *d_op = nullptr;
        int32_t* d_oi = nullptr;
        g::alloc_device(&d_op, 4);
        g::alloc_device(&d_oi, 4);
        k::tp_draft_pick_merge_n(d_xs, nr, d_oi, d_op, s);
        g::stream_sync(s);
        const int ref_id = host(d_ref, 1)[0], got_id = host(d_oi, 1)[0];
        const float rp = host(d_rp, 1)[0], gp = host(d_op, 1)[0];
        const bool ok = ref_id == got_id && std::fabs(rp - gp) <= 1e-5f * std::max(1e-30f, std::fabs(rp));
        bad += !ok;
        std::printf("N=%d greedy draft head: whole %d p %.7g, split %d p %.7g %s\n", nr, ref_id, rp, got_id, gp,
                    ok ? "ok" : "DIFFERS");
        g::free(d_l); g::free(d_ref); g::free(d_rp); g::free(d_xs); g::free(d_op); g::free(d_oi);
    }
    std::printf("tp_draft_head_test: %s (%d greedy rows, %d coupled draws)\n", bad ? "FAIL" : "ok", 6, ci);
    return bad ? 1 : 0;
}
