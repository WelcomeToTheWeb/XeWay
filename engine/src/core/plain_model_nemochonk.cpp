// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_model_nemochonk.cpp - XeWay: NemoChonk (Mistral 5 Nano) in PlainModel, so `strata --serve` and
// generate run it: the model is core::NemoChonk (core/nemochonk.cpp), this file the serve loop's contract around it
// (the sampler, the masks, the snapshots, and the MTP head's drafts checked in windows, as ERNIE's spec_step does).
#include "strata/core/nemochonk.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/program/phase_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace strata::core {

struct PlainModel::NcState {
    NemoChonk nc;
    int64_t chunk = 2048;   // the runner's most tokens a prompt chunk
    int32_t pending_tok = -1;
    int64_t pending_pos = 0;
    std::vector<int32_t> drafts;
    int n_draft = 0;
    int64_t windows = 0, drafted = 0, accepted = 0;
    double ms_check = 0, ms_draft = 0;
};

void PlainModel::nc_free(NcState* s) { delete s; }

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// the MTP head beside the model: --mtp-gguf, else a GGUF in the model's folder whose name says MTP
std::string find_mtp(const std::string& gguf, const std::string& given) {
    if (!given.empty()) return given == "none" ? std::string() : given;
    std::error_code ec;
    const std::filesystem::path dir = std::filesystem::path(gguf).parent_path();
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::string n = e.path().filename().string();
        std::string low = n;
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        if (low.size() > 5 && low.ends_with(".gguf") && low.find("mtp") != std::string::npos &&
            e.path() != std::filesystem::path(gguf))
            return e.path().string();
    }
    return {};
}
}  // namespace

bool PlainModel::load_nemochonk(std::string& err) {
    try {
        nc_.reset(new NcState);
        NemoChonk::Options o;
        if (opt_.max_cells == 0) {
            const int64_t ctx = spec_.context_length > 0 ? spec_.context_length : 65536;
            opt_.max_cells = std::min<int64_t>(ctx, 65536);
        }
        o.cells = opt_.max_cells;
        // NC_CHUNK: a prompt chunk's most tokens (64 to 2048; the runner halves it for shorter prompts, chunk_for)
        o.chunk = 2048;
        if (const char* c = std::getenv("NC_CHUNK")) o.chunk = std::clamp<int64_t>(std::atoll(c), 64, 2048) / 64 * 64;
        nc_->chunk = o.chunk;
        o.max_t = std::max(1, std::min(opt_.max_t, 8));
        opt_.max_t = (int) o.max_t;
        const int ndev = Runtime::count();
        if (ndev > 1) {
            std::vector<int64_t> cut = opt_.split_at;
            if (cut.empty()) {   // an even split by layers' weight: the routed layers are most of it
                cut.reserve((size_t) ndev - 1);
                for (int i = 1; i < ndev; ++i) cut.push_back(spec_.n_layer * i / ndev);
            }
            cut.resize(std::min<size_t>(cut.size(), (size_t) ndev - 1));
            o.split = cut;
            for (size_t i = 0; i <= cut.size(); ++i) o.devices.push_back((int) i);
        }
        if (opt_.spec > 1 && opt_.draft != "off") o.mtp = find_mtp(opt_.gguf, opt_.mtp_gguf);
        if (!o.mtp.empty()) std::fprintf(stderr, "xestrata (nemochonk): the MTP head from %s\n", o.mtp.c_str());
        if (!nc_->nc.load(*model_, spec_, o, err)) {
            nc_.reset();
            return false;
        }
        nc_->n_draft = nc_->nc.has_mtp() ? std::max(0, std::min(opt_.spec - 1, (int) o.max_t - 1)) : 0;
        n_vocab_ = nc_->nc.vocab();
        has_mtp_ = nc_->nc.has_mtp();
        n_mtp_ = nc_->n_draft;
        // a warm-up window, then a clean state: the decode kernels' first-use costs (the MMVQ's layout timing, the
        // window's kernels' first launches) at load, not in a first reply's first windows (12-18: 9 ms more a window
        // for the first 64).  NC_WARMUP=0: none.
        if (const char* w = std::getenv("NC_WARMUP"); w == nullptr || w[0] != '0') {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<int32_t> toks((size_t) o.max_t, 1), picks((size_t) o.max_t);
            std::vector<int32_t> drafts;
            std::string werr;
            bool ok = nc_->nc.forward(toks.data(), o.max_t, true, picks.data(), nullptr, o.max_t > 1, werr) &&
                      (o.max_t <= 1 || nc_->nc.rollback(0, 1, werr)) &&
                      (!nc_->nc.has_mtp() || nc_->n_draft <= 0 || nc_->nc.draft(1, nc_->n_draft, drafts, werr)) &&
                      nc_->nc.forward(toks.data(), 1, true, picks.data(), nullptr, false, werr);
            if (!nc_->nc.reset(err)) {
                nc_.reset();
                return false;
            }
            if (ok)
                std::fprintf(stderr, "xestrata (nemochonk): warm-up window %.2f s\n",
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            else
                std::fprintf(stderr, "xestrata (nemochonk): warm-up skipped (%s)\n", werr.c_str());
        }
        std::fprintf(stderr,
                     "xestrata (nemochonk): %.2f GiB on %d GPU(s), %lld cells, window %d rows, %d draft(s) a window\n",
                     nc_->nc.device_bytes() / 1073741824.0, std::max(ndev, 1), (long long) o.cells, (int) o.max_t,
                     nc_->n_draft);
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: ") + e.what();
        nc_.reset();
        return false;
    }
}

bool PlainModel::nc_reset(std::string& err) {
    NcState& S = *nc_;
    S.pending_tok = -1;
    S.pending_pos = 0;
    S.drafts.clear();
    return S.nc.reset(err);
}

// The state is a sequence: a call at a position before its end starts it again from 0 (a recurrent model cannot
// go back); the serve loop restores snapshots instead where it can.
static bool nc_seek(NemoChonk& nc, int64_t pos, std::string& err) {
    if (pos == nc.pos()) return true;
    if (pos == 0) return nc.reset(err);
    err = "nemochonk: position " + std::to_string(pos) + " is not the sequence's end (" + std::to_string(nc.pos()) + ")";
    return false;
}

bool PlainModel::nc_forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits, std::string& err) {
    NemoChonk& nc = nc_->nc;
    if (!nc_seek(nc, pos, err)) return false;
    if (T <= opt_.max_t) return nc.forward(tokens, T, true, out, logits, false, err);
    // wider than a window: all but the last max_t rows as a prompt
    const int lead = T - opt_.max_t;
    if (!nc.forward(tokens, lead, false, nullptr, nullptr, false, err)) return false;
    return nc.forward(tokens + lead, opt_.max_t, true, out ? out + lead : nullptr,
                      logits ? logits + (size_t) lead * (size_t) n_vocab_ : nullptr, false, err);
}

bool PlainModel::nc_prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                           std::string& err) {
    NemoChonk& nc = nc_->nc;
    if (!nc_seek(nc, pos, err)) return false;
    // the progress line's pieces (the runner chunks inside): 16 chunks, so the stages' pipeline seldom drains
    const int64_t step = 16 * nc_->chunk;
    for (int64_t at = 0; at < n; at += step) {
        const int64_t m = std::min(step, n - at);
        const bool last = at + m == n;
        if (!nc.forward(tokens + at, m, false, last ? out : nullptr, last ? logits : nullptr, false, err)) return false;
        if (prompt_progress_) prompt_progress_(at + m, n);
    }
    return true;
}

bool PlainModel::nc_spec_start(int32_t first, int64_t pos, std::string& err, bool no_mtp) {
    NcState& S = *nc_;
    S.pending_tok = first;
    S.pending_pos = pos;
    S.drafts.clear();
    if (no_mtp || S.n_draft < 1 || S.nc.pos() != pos) return true;
    const auto t0 = Clock::now();
    if (!S.nc.draft(first, S.n_draft, S.drafts, err)) return false;
    S.ms_draft += ms_since(t0);
    return true;
}

bool PlainModel::nc_spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit,
                              float* logits, std::string& err, const int32_t* follow, const int32_t* ext, int n_ext,
                              bool ext_only) {
    NcState& S = *nc_;
    n_emit = 0;
    if (S.pending_tok < 0 || limit <= 0) return true;
    std::vector<int32_t> win{S.pending_tok};
    const int room = std::max(0, opt_.max_t - 1);
    if (ext != nullptr && n_ext > 0) {
        for (int i = 0; i < std::min(n_ext, room); ++i) win.push_back(ext[i]);
    } else if (!ext_only) {
        for (int i = 0; i < std::min((int) S.drafts.size(), room); ++i) win.push_back(S.drafts[(size_t) i]);
    }
    int T = (int) win.size();
    const auto pcut = strata::program::cut_window_at_phase(phase_sampling_, cur_phase_, win.data(), T);
    if (pcut.T < T) {
        win.resize((size_t) pcut.T);
        T = pcut.T;
    }
    const int64_t pos0 = S.pending_pos;
    if (!nc_seek(S.nc, pos0, err)) return false;
    T = (int) std::min<int64_t>(T, opt_.max_cells - pos0);
    if (T < 1) return true;
    std::vector<int32_t> picked((size_t) T, 0);
    const auto t0 = Clock::now();
    if (!S.nc.forward(win.data(), T, true, picked.data(), logits, T > 1, err)) return false;
    S.ms_check += ms_since(t0);
    int accepted = 0;
    for (int i = 0; i < T; ++i) {
        const int32_t tok = follow ? follow[i] : picked[(size_t) i];
        emitted[n_emit++] = tok;
        const bool is_stop = std::find(stop.begin(), stop.end(), tok) != stop.end();
        if (is_stop || n_emit >= limit) break;
        if (i + 1 < T && tok == win[(size_t) i + 1]) ++accepted;
        else break;
    }
    if (T > 1) {
        ++S.windows;
        S.drafted += T - 1;
        S.accepted += accepted;
        if (!S.nc.rollback(pos0, accepted + 1, err)) return false;
    }
    advance_phase(emitted, n_emit);
    S.pending_pos = pos0 + accepted + 1;
    S.pending_tok = emitted[n_emit - 1];
    S.drafts.clear();
    if (!ext_only && S.n_draft > 0) {
        const auto td = Clock::now();
        if (!S.nc.draft(S.pending_tok, S.n_draft, S.drafts, err)) return false;
        S.ms_draft += ms_since(td);
    }
    return true;
}

bool PlainModel::nc_save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    snap = Snapshot{};
    snap.tokens = tokens;
    return nc_->nc.save(tokens, snap.parts, snap.typesize, err);
}

bool PlainModel::nc_restore_state(const Snapshot& snap, std::string& err) {
    nc_->pending_tok = -1;
    nc_->drafts.clear();
    return nc_->nc.restore(snap.tokens, snap.parts, err);
}

size_t PlainModel::nc_state_bytes(int64_t tokens) const { return nc_->nc.state_bytes(tokens); }
bool PlainModel::nc_embed_token(int32_t tok, float* dst) const { return nc_->nc.embed(tok, dst); }
void PlainModel::nc_set_sampler(const strata::kernels::SamplerParams& sp) { nc_->nc.set_sampler(sp); }
bool PlainModel::nc_set_logit_bias(const std::vector<float>& bias, std::string& err) {
    return nc_->nc.set_logit_bias(bias, err);
}
bool PlainModel::nc_set_allowed_rows(const uint32_t* rows, int T, std::string& err) {
    return nc_->nc.set_allowed(rows, T, err);
}
bool PlainModel::nc_set_history(const int32_t* tokens, int n, std::string& err) {
    (void) err;
    nc_->nc.set_history(tokens, n);
    return true;
}
int PlainModel::nc_drafts() const { return nc_ ? nc_->n_draft : 0; }
const std::vector<int32_t>& PlainModel::nc_pending_drafts() const { return nc_->drafts; }
int64_t PlainModel::nc_pending_pos() const { return nc_->pending_pos; }
int64_t PlainModel::nc_spec_windows() const { return nc_->windows; }
int64_t PlainModel::nc_spec_drafted() const { return nc_->drafted; }
int64_t PlainModel::nc_spec_accepted() const { return nc_->accepted; }
double PlainModel::nc_spec_ms_check() const { return nc_->ms_check; }
double PlainModel::nc_spec_ms_draft() const { return nc_->ms_draft; }

}  // namespace strata::core
