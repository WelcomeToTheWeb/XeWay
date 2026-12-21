// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// nc_rollback_test MODEL.gguf MTP.gguf: every acceptance count at widths 2..16 against a token-at-a-time reference.
// One prefix snapshot is restored per case; real MTP drafts form the window and a forced follow token selects the
// acceptance count.  Kept-row picks, the next three drafts, and three probe tokens must match the reference exactly.
// NC_ROLLBACK_SAMPLED=1 repeats the cases with sampled picks; any probe-logit difference also fails the test.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/nemochonk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::core::NemoChonk;

struct Probe {
    std::vector<int32_t> picks;
    std::vector<int32_t> drafts;
    std::vector<std::vector<float>> logits;
};

struct Counts {
    int cases = 0;
    int errors = 0;
    int pick_bad = 0;
    int draft_bad = 0;
    int probe_bad = 0;
    int state_bad = 0;
    int logit_bad = 0;
    double max_logit = 0.0;
};

bool prepare(NemoChonk& nc, int64_t pos0, const std::vector<std::vector<uint8_t>>& prefix, int32_t first, int T,
             std::vector<int32_t>& win, std::string& err) {
    if (!nc.restore(pos0, prefix, err)) return false;
    std::vector<int32_t> drafts;
    if (!nc.draft(first, T - 1, drafts, err)) return false;
    if ((int) drafts.size() != T - 1) {
        err = "nc_rollback_test: the MTP head returned a short draft chain";
        return false;
    }
    win.clear();
    win.push_back(first);
    win.insert(win.end(), drafts.begin(), drafts.end());
    return true;
}

std::vector<int32_t> forced_follow(const std::vector<int32_t>& win, int accepted, int32_t first, int vocab) {
    const int T = (int) win.size();
    std::vector<int32_t> follow((size_t) T);
    for (int i = 0; i < T; ++i) {
        if (i < accepted) follow[(size_t) i] = win[(size_t) i + 1];
        else if (i == accepted && i + 1 < T) follow[(size_t) i] = (win[(size_t) i + 1] + 1) % vocab;
        else if (i == accepted) follow[(size_t) i] = (first + 104729) % vocab;
        else follow[(size_t) i] = (win[(size_t) i] + 17) % vocab;
    }
    return follow;
}

bool probe(NemoChonk& nc, const std::vector<int32_t>& tokens, int vocab, Probe& out, std::string& err) {
    for (int32_t tok : tokens) {
        int32_t pick = -1;
        std::vector<float> logits((size_t) vocab);
        if (!nc.forward(&tok, 1, true, &pick, logits.data(), false, err)) return false;
        out.picks.push_back(pick);
        out.logits.push_back(std::move(logits));
    }
    return true;
}

bool reference(NemoChonk& nc, const std::vector<int32_t>& win, const std::vector<int32_t>& follow, int accepted,
               int64_t pos0, int vocab, Probe& out, std::vector<int32_t>& kept_picks, std::string& err) {
    for (int i = 0; i <= accepted; ++i) {
        int32_t pick = -1;
        if (!nc.forward(&win[(size_t) i], 1, true, &pick, nullptr, false, err)) return false;
        kept_picks.push_back(pick);
    }
    if (nc.pos() != pos0 + accepted + 1) {
        err = "nc_rollback_test: the reference position is wrong";
        return false;
    }
    if (!nc.draft(follow[(size_t) accepted], 3, out.drafts, err)) return false;
    const int32_t pending = follow[(size_t) accepted];
    return probe(nc, {pending, (pending + 17) % vocab, (pending + 34) % vocab}, vocab, out, err);
}

bool tested(NemoChonk& nc, const std::vector<int32_t>& win, const std::vector<int32_t>& follow, int accepted,
            int64_t pos0, int vocab, Probe& out, std::vector<int32_t>& picks, std::string& err) {
    picks.resize(win.size());
    if (!nc.forward(win.data(), (int64_t) win.size(), true, picks.data(), nullptr, true, err)) return false;
    if (!nc.rollback(pos0, accepted + 1, err)) return false;
    if (nc.pos() != pos0 + accepted + 1) {
        err = "nc_rollback_test: rollback left the wrong position";
        return false;
    }
    if (!nc.draft(follow[(size_t) accepted], 3, out.drafts, err)) return false;
    const int32_t pending = follow[(size_t) accepted];
    return probe(nc, {pending, (pending + 17) % vocab, (pending + 34) % vocab}, vocab, out, err);
}

void compare(int T, int accepted, const Probe& ref, const Probe& got, const std::vector<int32_t>& kept,
             const std::vector<int32_t>& picks, Counts& counts) {
    for (size_t i = 0; i < kept.size(); ++i) {
        if (i >= picks.size() || kept[i] != picks[i]) {
            if (counts.pick_bad++ < 12)
                std::printf("  T=%d accepted=%d kept pick %zu: ref %d got %d\n", T, accepted, i, kept[i],
                            i < picks.size() ? picks[i] : -1);
        }
    }
    if (ref.drafts != got.drafts) {
        if (counts.draft_bad++ < 12)
            std::printf("  T=%d accepted=%d: the next MTP drafts differ\n", T, accepted);
    }
    if (ref.picks != got.picks) {
        if (counts.probe_bad++ < 12)
            std::printf("  T=%d accepted=%d: the probe tokens differ\n", T, accepted);
    }
    for (size_t j = 0; j < std::min(ref.logits.size(), got.logits.size()); ++j) {
        for (size_t i = 0; i < ref.logits[j].size(); ++i) {
            const float a = ref.logits[j][i], b = got.logits[j][i];
            if (!std::isfinite(a) || !std::isfinite(b)) {
                if (counts.state_bad++ < 12) std::printf("  T=%d accepted=%d: non-finite probe logits\n", T, accepted);
                continue;
            }
            if (a != b) {
                if (counts.logit_bad++ < 12)
                    std::printf("  T=%d accepted=%d probe %zu logit %zu: ref %.9g got %.9g\n",
                                T, accepted, j, i, a, b);
            }
            counts.max_logit = std::max(counts.max_logit, (double) std::fabs(a - b));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: nc_rollback_test MODEL.gguf MTP.gguf\n");
        return 2;
    }
    try {
        const strata::GgufModel gm = strata::GgufModel::open(argv[1]);
        strata::ModelSpec spec;
        std::string err;
        if (!strata::read_model_spec(gm.meta(), spec, err)) throw std::runtime_error(err);
        NemoChonk::Options opt;
        opt.cells = 256;
        opt.chunk = 256;
        opt.max_t = 16;
        opt.mtp = argv[2];
        opt.split = {21};
        opt.devices = {0, 1};
        NemoChonk nc;
        if (!nc.load(gm, spec, opt, err)) throw std::runtime_error(err);
        strata::kernels::SamplerParams sampler;
        sampler.greedy = true;
        sampler.temperature = 0.0f;
        sampler.top_k = 0;
        sampler.top_p = 1.0f;
        if (std::getenv("NC_ROLLBACK_SAMPLED") != nullptr) {   // the same cases with the serve arms' sampled picks
            sampler.greedy = false;
            sampler.temperature = 0.7f;
            sampler.top_k = 20;
            sampler.top_p = 0.95f;
            sampler.seed = 12345;
        }
        nc.set_sampler(sampler);
        const int vocab = (int) nc.vocab();
        if (vocab < 105000) throw std::runtime_error("nc_rollback_test: unexpected vocabulary size");

        std::vector<int32_t> prefix_tokens;
        int32_t first = -1;
        for (int i = 0; i < 8; ++i) {
            const int32_t tok = 1 + (i * 7919) % 10000;
            prefix_tokens.push_back(tok);
            if (!nc.forward(&tok, 1, true, &first, nullptr, false, err)) throw std::runtime_error(err);
        }
        const int64_t pos0 = (int64_t) prefix_tokens.size();
        std::vector<std::vector<uint8_t>> prefix;
        std::vector<uint8_t> typesize;
        if (!nc.save(pos0, prefix, typesize, err)) throw std::runtime_error(err);

        // A restore invalidates the old verify-window scratch.  Only a fresh snapping forward may arm rollback again.
        if (!nc.restore(pos0, prefix, err)) throw std::runtime_error(err);
        if (nc.rollback(pos0, 1, err))
            throw std::runtime_error("nc_rollback_test: rollback after restore unexpectedly succeeded");
        const std::vector<int32_t> armed_window{first, (first + 1) % vocab};
        std::vector<int32_t> armed_picks(armed_window.size());
        if (!nc.forward(armed_window.data(), (int64_t) armed_window.size(), true, armed_picks.data(), nullptr, true, err))
            throw std::runtime_error(err);
        if (!nc.rollback(pos0, 1, err))
            throw std::runtime_error("nc_rollback_test: a fresh snapping forward did not arm rollback: " + err);
        if (!nc.restore(pos0, prefix, err)) throw std::runtime_error(err);

        std::printf("nc_rollback_test: prefix %lld, vocab %d, %.2f GiB\n", (long long) pos0, vocab,
                    nc.device_bytes() / 1073741824.0);

        Counts total;
        for (int T = 2; T <= 16; ++T) {
            Counts counts;
            for (int accepted = 0; accepted < T; ++accepted) {
                ++counts.cases;
                std::vector<int32_t> win;
                if (!prepare(nc, pos0, prefix, first, T, win, err)) {
                    std::printf("  T=%d accepted=%d prepare: %s\n", T, accepted, err.c_str());
                    ++counts.errors;
                    continue;
                }
                const std::vector<int32_t> follow = forced_follow(win, accepted, first, vocab);
                Probe ref, got;
                std::vector<int32_t> kept, picks;
                if (!reference(nc, win, follow, accepted, pos0, vocab, ref, kept, err)) {
                    std::printf("  T=%d accepted=%d reference: %s\n", T, accepted, err.c_str());
                    ++counts.errors;
                    continue;
                }
                std::vector<int32_t> win_again;
                if (!prepare(nc, pos0, prefix, first, T, win_again, err) || win_again != win) {
                    std::printf("  T=%d accepted=%d: the restored draft window differs: %s\n", T, accepted,
                                err.c_str());
                    ++counts.state_bad;
                    continue;
                }
                if (!tested(nc, win, follow, accepted, pos0, vocab, got, picks, err)) {
                    std::printf("  T=%d accepted=%d tested: %s\n", T, accepted, err.c_str());
                    ++counts.errors;
                    continue;
                }
                compare(T, accepted, ref, got, kept, picks, counts);
            }
            total.cases += counts.cases;
            total.errors += counts.errors;
            total.pick_bad += counts.pick_bad;
            total.draft_bad += counts.draft_bad;
            total.probe_bad += counts.probe_bad;
            total.state_bad += counts.state_bad;
            total.logit_bad += counts.logit_bad;
            total.max_logit = std::max(total.max_logit, counts.max_logit);
            std::printf("T=%2d cases=%2d errors=%d pick_bad=%d draft_bad=%d probe_bad=%d state_bad=%d logit_bad=%d max_logit=%.9g\n",
                        T, counts.cases, counts.errors, counts.pick_bad, counts.draft_bad, counts.probe_bad,
                        counts.state_bad, counts.logit_bad, counts.max_logit);
        }
        const int bad = total.errors + total.pick_bad + total.draft_bad + total.probe_bad + total.state_bad +
                        total.logit_bad;
        std::printf("nc_rollback_test: cases=%d errors=%d pick_bad=%d draft_bad=%d probe_bad=%d state_bad=%d logit_bad=%d "
                    "max_logit=%.9g: %s\n",
                    total.cases, total.errors, total.pick_bad, total.draft_bad, total.probe_bad, total.state_bad,
                    total.logit_bad, total.max_logit, bad ? "FAILED" : "all ok");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_rollback_test: %s\n", e.what());
        return 1;
    }
}
