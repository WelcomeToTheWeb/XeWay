// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// Expert parallel, phase 0: a model's routed experts in decode windows, timed a layer at a time four ways through
// native_expert_grouped (the decode path's grouped expert products):
//   full  every routed expert at the full FFN width on one card (what the layer split's cards do, one after the other)
//   tp    every routed expert at half the width (one tensor-parallel card's share; both cards at once)
//   ep0   expert parallel: card 0's own experts of each token, full width
//   ep1   card 1's
// A layer under expert parallel lasts as long as its busier card, so ep = sum over layers of max(ep0, ep1).
//   ep_bench SPEC STUDY [REPS]
// SPEC and STUDY come from tools/ep_study.py (spec: the file's expert formats a layer; windows: the routings and the
// placement).  The weights are random bytes (each below 0x40, so fp16 scales stay finite) in a pool of blobs dealt
// round robin, so every expert a window reads comes cold from VRAM, as in decode.  Each layer's kernel is timed
// between two events in the in-order stream; a replayed graph of the full mode checks what the events add.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/core/gpu.hpp"
#include "parity_device.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace g = strata::gpu;
namespace P = strata::parity;

namespace {
struct Spec { int layers = 0, embd = 0, ff = 0, topk = 0, n_expert = 0; std::vector<int> gate, up, down; };

bool read_spec(const char* path, Spec& s) {
    std::ifstream f(path);
    if (!(f >> s.layers >> s.embd >> s.ff >> s.topk >> s.n_expert)) return false;
    s.gate.resize((size_t) s.layers); s.up.resize((size_t) s.layers); s.down.resize((size_t) s.layers);
    for (int l = 0; l < s.layers; ++l)
        if (!(f >> s.gate[(size_t) l] >> s.up[(size_t) l] >> s.down[(size_t) l])) return false;
    return true;
}

// a layer's routing in native_expert_grouped's form, on the device
struct Route { unsigned long long* ptr; int32_t *start, *ng, *dst, *tok; };

Route alloc_route(int cap) {
    Route r;
    r.ptr = static_cast<unsigned long long*>(P::alloc_bytes((size_t) cap * 8 + 64));
    r.start = static_cast<int32_t*>(P::alloc_bytes((size_t) (cap + 1) * 4 + 64));
    r.ng = static_cast<int32_t*>(P::alloc_bytes(64));
    r.dst = static_cast<int32_t*>(P::alloc_bytes((size_t) cap * 4 + 64));
    r.tok = static_cast<int32_t*>(P::alloc_bytes((size_t) cap * 4 + 64));
    return r;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: ep_bench SPEC STUDY [REPS]\n"); return 2; }
    Spec s;
    if (!read_spec(argv[1], s)) { std::fprintf(stderr, "%s: not a spec\n", argv[1]); return 2; }
    std::ifstream sf(argv[2], std::ios::binary);
    int32_t hdr[6];
    if (!sf.read(reinterpret_cast<char*>(hdr), sizeof hdr) || hdr[0] != 0x31535045 || hdr[1] != s.layers ||
        hdr[2] != s.topk || hdr[5] != s.n_expert) {
        std::fprintf(stderr, "%s: not a study of this spec\n", argv[2]);
        return 2;
    }
    const int L = s.layers, K = s.topk, T = hdr[3], NW = hdr[4], NE = s.n_expert;
    std::vector<int32_t> ids((size_t) NW * L * T * K);
    std::vector<uint8_t> own((size_t) L * NE);
    sf.read(reinterpret_cast<char*>(ids.data()), (std::streamsize) (ids.size() * 4));
    sf.read(reinterpret_cast<char*>(own.data()), (std::streamsize) own.size());
    if (!sf) { std::fprintf(stderr, "%s: truncated\n", argv[2]); return 2; }
    const int reps = argc > 3 ? std::max(1, std::atoi(argv[3])) : 1;

    // the layouts: full width and half
    const int FF[2] = {s.ff, s.ff / 2};
    std::vector<k::NativeExpertLayout> lay[2];
    bool half_ok = s.ff % 2 == 0;
    size_t maxb = 0;
    for (int w = 0; w < 2; ++w)
        for (int l = 0; l < L; ++l) {
            const int gu = s.gate[(size_t) l], up = s.up[(size_t) l], d = s.down[(size_t) l];
            if (!k::native_expert_supported(gu, d, s.embd, FF[w], up)) {
                if (w == 0) { std::printf("layer %d: no kernels for %d/%d/%d at width %d\n", l, gu, up, d, FF[w]); return 1; }
                half_ok = false;
                break;
            }
            lay[w].push_back(k::native_expert_layout(gu, d, s.embd, FF[w], up));
            maxb = std::max(maxb, lay[w].back().bytes);
        }
    if (!half_ok) std::printf("half width %d: no kernels for every layer, tp not timed\n", s.ff / 2);

    // the pool: ~1 GiB of blobs (far beyond the L2), dealt round robin
    const size_t pool_n = std::max<size_t>(64, std::min<size_t>(1024, (size_t(1) << 30) / maxb));
    std::mt19937 rng(11);
    std::vector<uint8_t*> pool;
    {
        std::vector<uint8_t> h(maxb);
        for (size_t i = 0; i < pool_n; ++i) {
            for (auto& x : h) x = (uint8_t) (rng() & 0x3f);
            auto* p = static_cast<uint8_t*>(P::alloc_bytes(maxb + 256));
            P::copy_bytes_in(p, h.data(), h.size());
            pool.push_back(p);
        }
    }
    size_t next_blob = 0;

    void* st = P::stream();
    const int cap = T * K;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * s.embd);
    for (auto& v : x) v = nd(rng);
    float* dx = static_cast<float*>(P::alloc_bytes(x.size() * 4));
    P::copy_bytes_in(dx, x.data(), x.size() * 4);
    void* xq = P::alloc_bytes(k::native_q8_1_bytes(s.embd, T));
    k::quantize_q8_1(dx, xq, s.embd, T, k::Q81Rule::Canon, st);
    void* scratch = P::alloc_bytes(k::native_expert_scratch_bytes(cap, s.ff));
    float* out = static_cast<float*>(P::alloc_bytes((size_t) cap * s.embd * 4));

    // modes: 0 full, 1 tp, 2 ep0, 3 ep1
    const char* names[4] = {"full", "tp", "ep0", "ep1"};
    std::vector<Route> bufs((size_t) 4 * L);   // a mode's layer, allocated once (the parity device never frees)
    for (auto& b : bufs) b = alloc_route(cap);
    auto build = [&](int w, int mode, int l) {
        const int32_t* wi = &ids[(((size_t) w * L + l) * T) * K];
        std::vector<int> distinct;
        std::vector<std::vector<int>> toks;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < K; ++j) {
                const int e = wi[t * K + j];
                if (e < 0 || e >= NE) continue;
                if (mode >= 2 && own[(size_t) l * NE + e] != mode - 2) continue;
                auto it = std::find(distinct.begin(), distinct.end(), e);
                if (it == distinct.end()) { distinct.push_back(e); toks.emplace_back(); it = distinct.end() - 1; }
                toks[(size_t) (it - distinct.begin())].push_back(t);
            }
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start{0}, dst, tok;
        for (size_t gi = 0; gi < distinct.size(); ++gi) {
            ptr.push_back((unsigned long long) (uintptr_t) pool[next_blob++ % pool_n]);
            for (int t : toks[gi]) { tok.push_back(t); dst.push_back((int32_t) dst.size()); }
            start.push_back((int32_t) tok.size());
        }
        const int32_t ng = (int32_t) ptr.size();
        ptr.resize((size_t) cap, 0);
        start.resize((size_t) cap + 1, start.back());
        dst.resize((size_t) cap, 0);
        tok.resize((size_t) cap, 0);
        Route r = bufs[(size_t) mode * L + l];
        P::copy_bytes_in(r.ptr, ptr.data(), ptr.size() * 8);
        P::copy_bytes_in(r.start, start.data(), start.size() * 4);
        P::copy_bytes_in(r.ng, &ng, 4);
        P::copy_bytes_in(r.dst, dst.data(), dst.size() * 4);
        P::copy_bytes_in(r.tok, tok.data(), tok.size() * 4);
        return r;
    };
    auto launch = [&](int mode, int l, const Route& r) {
        const auto& ly = lay[mode == 1 ? 1 : 0][(size_t) l];
        k::native_expert_grouped(ly, r.ptr, r.start, r.ng, r.dst, r.tok, cap, cap, xq, scratch, out, st);
    };

    std::vector<g::Event*> ev((size_t) L + 1);
    for (auto& e : ev) g::event_create(&e, true);
    double sum[4] = {0, 0, 0, 0}, ep_max = 0, ep_even = 0;
    double graph_full = 0, events_full_cal = 0;
    int graph_n = 0, counted = 0;
    for (int pass = 0; pass <= reps; ++pass)     // pass 0: warm-up (and the kernels' tuning), not counted
        for (int w = 0; w < NW; ++w) {
            std::vector<double> t[4];
            for (int mode = 0; mode < 4; ++mode) {
                if (mode == 1 && !half_ok) continue;
                std::vector<Route> rt;
                for (int l = 0; l < L; ++l) rt.push_back(build(w, mode, l));
                g::stream_sync(st);
                g::event_record(ev[0], st);
                for (int l = 0; l < L; ++l) { launch(mode, l, rt[(size_t) l]); g::event_record(ev[(size_t) l + 1], st); }
                g::event_sync(ev[(size_t) L]);
                t[mode].resize((size_t) L);
                for (int l = 0; l < L; ++l) {
                    float ms = 0;
                    g::event_elapsed_ms(&ms, ev[(size_t) l], ev[(size_t) l + 1]);
                    t[mode][(size_t) l] = 1000.0 * ms;
                }
                if (pass > 0 && mode == 0 && graph_n < 8) {   // the events' cost: the same layers as one graph
                    g::Graph* gr = nullptr;
                    g::begin_capture(st);
                    for (int l = 0; l < L; ++l) launch(mode, l, rt[(size_t) l]);
                    g::end_capture(st, &gr);
                    g::graph_launch(gr, st);
                    g::stream_sync(st);
                    g::Event *a = ev[0], *b = ev[1];
                    g::event_record(a, st);
                    g::graph_launch(gr, st);
                    g::event_record(b, st);
                    g::event_sync(b);
                    float ms = 0;
                    g::event_elapsed_ms(&ms, a, b);
                    g::graph_destroy(gr);
                    graph_full += 1000.0 * ms;
                    double e = 0;
                    for (double v : t[0]) e += v;
                    events_full_cal += e;
                    ++graph_n;
                }
            }
            if (pass == 0) continue;
            ++counted;
            for (int mode = 0; mode < 4; ++mode)
                for (double v : t[mode]) sum[mode] += v;
            for (int l = 0; l < L; ++l) {
                ep_max += std::max(t[2][(size_t) l], t[3][(size_t) l]);
                ep_even += 0.5 * (t[2][(size_t) l] + t[3][(size_t) l]);
            }
        }
    const double n = counted;
    std::printf("%d layers, top-%d of %d, n_ff %d; %d row%s, %d windows x %d\n", L, K, NE, s.ff, T, T > 1 ? "s" : "",
                NW, reps);
    std::printf("  full (one card, every expert)   %8.0f us a window\n", sum[0] / n);
    if (half_ok) std::printf("  tp   (a card, half width)       %8.0f us  (%.3f of full)\n", sum[1] / n, sum[1] / sum[0]);
    std::printf("  ep   (busier card a layer)      %8.0f us  (%.3f of full)\n", ep_max / n, ep_max / sum[0]);
    std::printf("  ep   if evenly split            %8.0f us  (%.3f of full)\n", ep_even / n, ep_even / sum[0]);
    std::printf("  (%s %.0f, %s %.0f us; events vs graph on full: %.0f vs %.0f us)\n", names[2], sum[2] / n, names[3],
                sum[3] / n, events_full_cal / std::max(1, graph_n), graph_full / std::max(1, graph_n));
    return 0;
}
