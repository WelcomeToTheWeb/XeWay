// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_model_nemochonk.cpp - XeWay: NemoChonk (Mistral 5 Nano) in PlainModel, so `strata --serve` and
// generate run it: the model is core::NemoChonk (core/nemochonk.cpp), this file the serve loop's contract around it
// (the sampler, the masks, the snapshots, and the MTP head's drafts checked in windows, as ERNIE's spec_step does).
#include "strata/core/nemochonk.hpp"
#include "strata/artifact/xeway_tensor_store.hpp"
#include "nemochonk_snapshot.hpp"
#include "strata/core/nemochonk_draft.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/program/phase_sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>

namespace strata::core {

struct PlainModel::NcState {
    struct SlotState {
        int32_t pending_tok = -1;
        int64_t pending_pos = 0;
        std::vector<int32_t> drafts;
        NemoChonkDraftGate draft_gate;
        strata::kernels::SamplerParams sampler;
    };

    NemoChonk nc;
    int64_t chunk = 2048;   // the runner's most tokens a prompt chunk
    int32_t pending_tok = -1;
    int64_t pending_pos = 0;
    std::vector<int32_t> drafts;
    int n_draft = 0;
    int64_t windows = 0, drafted = 0, accepted = 0, evaluated = 0;
    std::vector<int64_t> evaluated_by_position, accepted_by_position;   // aggregate over slots, zero-based draft rows
    int64_t copy_windows = 0, copy_draft_skips = 0;   // aggregate over slots; the active gate's counters move with it
    double ms_check = 0, ms_draft = 0;
    NemoChonkDraftGate draft_gate;
    std::vector<SlotState> slot_save;
    int cur_slot = 0;
    int wide_exact = strata::kernels::kVerifyNarrowT;   // calibrated verify-row cap; narrow until calibration passes
    bool lazy_mtp = true;   // NC_MTP_LAZY=0 disables skipping the chain after a fully accepted copy window
    int lazy_streak = 1;    // NC_MTP_LAZY_STREAK=1..8: consecutive full copy windows before skipping MTP (default 1)

    nc_snapshot::HostState host_snapshot(const strata::kernels::SamplerParams& sp) const {
        nc_snapshot::HostState h;
        h.slot = cur_slot;
        h.pending_tok = pending_tok;
        h.pending_pos = pending_pos;
        h.drafts = drafts;
        h.n_draft = n_draft;
        h.wide_exact = wide_exact;
        h.lazy_mtp = lazy_mtp;
        h.copy_streak = draft_gate.copy_streak;
        h.copy_windows = draft_gate.copy_windows;
        h.copy_draft_skips = draft_gate.copy_draft_skips;
        h.sampler = sp;
        return h;
    }

    void commit_host_snapshot(const nc_snapshot::HostState& h, const strata::kernels::SamplerParams& sp) {
        pending_tok = h.pending_tok;
        pending_pos = h.pending_pos;
        drafts = h.drafts;
        draft_gate.copy_streak = h.copy_streak;
        draft_gate.copy_windows = h.copy_windows;
        draft_gate.copy_draft_skips = h.copy_draft_skips;
        if (!slot_save.empty()) {
            SlotState& saved = slot_save[(size_t) cur_slot];
            saved.pending_tok = pending_tok;
            saved.pending_pos = pending_pos;
            saved.drafts = drafts;
            saved.draft_gate = draft_gate;
            saved.sampler = sp;
        }
    }
};

void PlainModel::nc_free(NcState* s) {
    if (s != nullptr && std::getenv("NC_SERVE_STATS") != nullptr) {
        const auto csv = [](const std::vector<int64_t>& values) {
            std::string out;
            for (size_t i = 0; i < values.size(); ++i) {
                if (i != 0) out += ',';
                out += std::to_string(values[i]);
            }
            return out;
        };
        const std::string evaluated_positions = csv(s->evaluated_by_position);
        const std::string accepted_positions = csv(s->accepted_by_position);
        std::fprintf(stderr,
                     "NCSTATS_SUMMARY windows=%lld drafted=%lld accepted=%lld evaluated=%lld "
                     "evaluated_by_position=%s accepted_by_position=%s copy_windows=%lld copy_draft_skips=%lld "
                     "ms_check=%.3f ms_draft=%.3f\n",
                     (long long) s->windows, (long long) s->drafted, (long long) s->accepted, (long long) s->evaluated,
                     evaluated_positions.c_str(), accepted_positions.c_str(),
                     (long long) s->copy_windows, (long long) s->copy_draft_skips,
                     s->ms_check, s->ms_draft);
    }
    delete s;
}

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
        if (opt_.kv_q4 != 0 || opt_.kv_tcq != 0 || opt_.kv_i4r != 0) {
            err = "plain model: --kv takes fp16 or int8 for NemoChonk";
            return false;
        }
        int slots = std::max(1, opt_.batch_slots);
        const char* slots_src = opt_.batch_slots > 1 ? "--batch" : nullptr;
        if (const char* s = std::getenv("NC_SLOTS")) {
            char* end = nullptr;
            const long value = std::strtol(s, &end, 10);
            if (end == s || *end != '\0' || value < 1 || value > strata::kernels::kWindowMaxT) {
                err = "nemochonk: NC_SLOTS must be 1.." + std::to_string(strata::kernels::kWindowMaxT);
                return false;
            }
            slots = (int) value;
            slots_src = "NC_SLOTS";
        }
        if (slots > strata::kernels::kWindowMaxT) {
            err = "nemochonk: --batch must be at most " + std::to_string(strata::kernels::kWindowMaxT);
            return false;
        }
        if (slots > 1 && (phase_sampling_.active() || base_sampler_.edt)) {
            err = "nemochonk: phase sampling cannot be configured before a multi-slot load";
            return false;
        }
        nc_.reset(new NcState);
        NemoChonk::Options o;
        o.slots = slots;
        o.usage = opt_.count_routing;   // --expert-usage: the web console's live heat grid counts the routing
        o.kv_int8 = opt_.kv_int8;
        if (opt_.max_cells == 0) {
            const int64_t ctx = spec_.context_length > 0 ? spec_.context_length : 65536;
            opt_.max_cells = std::min<int64_t>(ctx, 65536);
        }
        o.cells = opt_.max_cells;
        // NC_CHUNK: a prompt chunk's most tokens (64 to 2048; the runner halves it for shorter prompts, chunk_for)
        o.chunk = 2048;
        if (const char* c = std::getenv("NC_CHUNK")) o.chunk = std::clamp<int64_t>(std::atoll(c), 64, 2048) / 64 * 64;
        nc_->chunk = o.chunk;
        // NC_MAX_T is a benchmark override, not a production default.  Widths past the narrow eight-row path still
        // need on-device parity and rollback validation; the decode and native-expert buffers follow the capped width.
        const char* max_t_env = std::getenv("NC_MAX_T");
        const int requested_max_t = max_t_env != nullptr ? std::atoi(max_t_env) : opt_.max_t;
        const int max_t_cap = max_t_env != nullptr ? strata::kernels::kWindowMaxT : strata::kernels::kVerifyNarrowT;
        o.max_t = std::max(1, std::min(requested_max_t, max_t_cap));
        opt_.max_t = (int) o.max_t;
        nc_->wide_exact = std::min(opt_.max_t, strata::kernels::kVerifyNarrowT);
        if (max_t_env != nullptr && opt_.max_t > strata::kernels::kVerifyNarrowT)
            policy_ = strata::spec::DraftPolicy(opt_.max_t);
        if (const char* lazy = std::getenv("NC_MTP_LAZY")) nc_->lazy_mtp = lazy[0] != '0';
        if (const char* st = std::getenv("NC_MTP_LAZY_STREAK"))
            nc_->lazy_streak = std::clamp<int>(std::atoi(st), 1, 8);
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
        if (nc_store_ == nullptr) {
            if (opt_.spec > 1 && opt_.draft != "off") o.mtp = find_mtp(opt_.gguf, opt_.mtp_gguf);
            if (!o.mtp.empty()) std::fprintf(stderr, "xestrata (nemochonk): the MTP head from %s\n", o.mtp.c_str());
            if (!nc_->nc.load(*model_, spec_, o, err)) {
                nc_.reset();
                return false;
            }
        } else {
            if (opt_.spec > 1 && opt_.draft != "off" && opt_.mtp_gguf.empty())
                std::fprintf(stderr, "xestrata (nemochonk): MTP head from the native pack\n");
            if (!nc_->nc.load(*nc_store_, spec_, o, err)) {
                nc_.reset();
                return false;
            }
        }
        nc_->slot_save.resize((size_t) slots);
        nc_->cur_slot = 0;
        for (auto& saved : nc_->slot_save) saved.sampler = sampler_;
        nc_->n_draft = nc_->nc.has_mtp() ? std::max(0, std::min(opt_.spec - 1, (int) o.max_t - 1)) : 0;
        n_vocab_ = nc_->nc.vocab();
        has_mtp_ = nc_->nc.has_mtp();
        n_mtp_ = nc_drafts();
        if (slots > 1) {
            // The core's freshly allocated slots have default sampler records.  Start every opt-in slot from the
            // PlainModel record so the host getter and the device agree even before the first set_sampler call.
            for (int slot = 0; slot < slots; ++slot) {
                if (!nc_select_slot(slot, err)) {
                    nc_.reset();
                    return false;
                }
                nc_set_sampler(sampler_);
            }
            if (!nc_select_slot(0, err)) {
                nc_.reset();
                return false;
            }
        }
        // a warm-up window, then a clean state: the decode kernels' first-use costs (the MMVQ's layout timing, the
        // window's kernels' first launches) at load, not in a first reply's first windows (12-18: 9 ms more a window
        // for the first 64).  NC_WARMUP=0: none.
        if (const char* w = std::getenv("NC_WARMUP"); w == nullptr || w[0] != '0') {
            const auto t0 = std::chrono::steady_clock::now();
            const int warm_t = nc_verify_rows();
            std::vector<int32_t> toks((size_t) warm_t, 1), picks((size_t) warm_t);
            std::vector<int32_t> drafts;
            std::string werr;
            bool ok = nc_->nc.forward(toks.data(), warm_t, true, picks.data(), nullptr, warm_t > 1, werr) &&
                      (warm_t <= 1 || nc_->nc.rollback(0, 1, werr)) &&
                      (!nc_->nc.has_mtp() || nc_drafts() <= 0 || nc_->nc.draft(1, nc_drafts(), drafts, werr)) &&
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
            for (int slot = 1; slot < slots; ++slot) {
                if (!nc_select_slot(slot, err)) {
                    nc_.reset();
                    return false;
                }
                const auto ts = std::chrono::steady_clock::now();
                drafts.clear();
                werr.clear();
                const bool slot_ok =
                    nc_->nc.forward(toks.data(), warm_t, true, picks.data(), nullptr, warm_t > 1, werr) &&
                    (warm_t <= 1 || nc_->nc.rollback(0, 1, werr)) &&
                    (!nc_->nc.has_mtp() || nc_drafts() <= 0 || nc_->nc.draft(1, nc_drafts(), drafts, werr)) &&
                    nc_->nc.forward(toks.data(), 1, true, picks.data(), nullptr, false, werr);
                if (!nc_reset(err)) {
                    nc_.reset();
                    return false;
                }
                if (slot_ok)
                    std::fprintf(stderr, "xestrata (nemochonk): warm-up slot %d window %.2f s\n", slot,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
                else
                    std::fprintf(stderr, "xestrata (nemochonk): warm-up slot %d skipped (%s)\n", slot, werr.c_str());
            }
            if (slots > 1 && !nc_select_slot(0, err)) {
                nc_.reset();
                return false;
            }
        }
        std::fprintf(stderr,
                     "xestrata (nemochonk): %.2f GiB on %d GPU(s), %lld cells, window %d rows, %d draft(s) a window%s\n",
                     nc_->nc.device_bytes() / 1073741824.0, std::max(ndev, 1), (long long) o.cells, (int) o.max_t,
                     nc_drafts(), o.kv_int8 ? ", int8 KV" : "");
        if (nc_->nc.host_bytes() != 0)
            std::fprintf(stderr, "xestrata (nemochonk): %.2f GiB of routed expert weights in host RAM (NC_SPILL)\n",
                         nc_->nc.host_bytes() / 1073741824.0);
        if (slots > 1)
            std::fprintf(stderr, "xestrata (nemochonk): %d time-sliced slots (%s)\n", slots,
                         slots_src ? slots_src : "--batch");
        return true;
    } catch (const std::exception& e) {
        err = std::string("nemochonk: ") + e.what();
        nc_.reset();
        return false;
    }
}

// --expert-usage's live sidecar (plain_serve's tick): NemoChonk counts its routing on the stages' devices
// (NemoChonk::Options::usage), so the rows are read back and laid out as generate.cpp's FREQ histogram does.  The
// MTP layer's row stays zero: the console's heat is the trunk's routed experts.
bool PlainModel::nc_usage(const std::string& path, std::string& err) const {
    // the rows are NemoChonk's own, its trunk's routed layers: load_nemochonk leaves n_moe_ at 0 (it counts the tier's)
    const int64_t E = spec_.n_expert;
    std::vector<double> heat;
    if (nc_ == nullptr || !nc_->nc.usage_counts(heat, err)) return false;
    if (E <= 0 || heat.empty() || (int64_t) heat.size() % E != 0) {
        err = "nemochonk: the routing histogram does not divide by the expert count";
        return false;
    }
    return write_expert_usage(path, (int64_t) (heat.size() / (size_t) E), E, heat, err);
}

bool PlainModel::nc_reset(std::string& err) {
    NcState& S = *nc_;
    S.pending_tok = -1;
    S.pending_pos = 0;
    S.drafts.clear();
    S.draft_gate.reset_streak();
    return S.nc.reset(err);
}

int PlainModel::nc_slot_count() const {
    return nc_ ? nc_->nc.slot_count() : 0;
}

int PlainModel::nc_slot() const {
    return nc_ ? nc_->cur_slot : 0;
}

bool PlainModel::nc_select_slot(int slot, std::string& err) {
    if (nc_ == nullptr) {
        err = "plain model: NemoChonk is not loaded";
        return false;
    }
    NcState& S = *nc_;
    if (slot < 0 || slot >= (int) S.slot_save.size()) {
        err = "plain model: NemoChonk slot " + std::to_string(slot) + " out of range";
        return false;
    }
    if (slot == S.cur_slot) return true;
    if (S.slot_save.size() > 1 && (phase_sampling_.active() || base_sampler_.edt)) {
        err = "plain model: phase sampling cannot cross NemoChonk slot switches";
        return false;
    }
    // The device switch is first: a failed switch leaves the host's active request untouched.  A cross-stage sync
    // failure is fatal to the caller, since the core may already have switched an earlier stage.
    if (!S.nc.select_slot(slot, err)) return false;
    NcState::SlotState old;
    old.pending_tok = S.pending_tok;
    old.pending_pos = S.pending_pos;
    old.drafts = std::move(S.drafts);
    old.draft_gate = S.draft_gate;
    old.sampler = sampler_;
    NcState::SlotState& target = S.slot_save[(size_t) slot];
    S.pending_tok = target.pending_tok;
    S.pending_pos = target.pending_pos;
    S.drafts = std::move(target.drafts);
    S.draft_gate = target.draft_gate;
    sampler_ = target.sampler;
    S.slot_save[(size_t) S.cur_slot] = std::move(old);
    S.cur_slot = slot;
    return true;
}

// The state is a sequence: a call at a position before its end starts it again from 0 (a recurrent model cannot
// go back); the serve loop restores snapshots instead where it can.
static bool nc_seek(NemoChonk& nc, int64_t pos, std::string& err) {
    if (pos == nc.pos()) return true;
    if (pos == 0) return nc.reset(err);
    err = "nemochonk: position " + std::to_string(pos) + " is not the sequence's end (" + std::to_string(nc.pos()) + ")";
    return false;
}

bool PlainModel::nc_forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits, std::string& err,
                            bool snap) {
    NemoChonk& nc = nc_->nc;
    if (!nc_seek(nc, pos, err)) return false;
    if (T <= opt_.max_t) return nc.forward(tokens, T, true, out, logits, snap && T > 1, err);
    // wider than a window: all but the last max_t rows as a prompt
    const int lead = T - opt_.max_t;
    if (!nc.forward(tokens, lead, false, nullptr, nullptr, false, err)) return false;
    return nc.forward(tokens + lead, opt_.max_t, true, out ? out + lead : nullptr,
                      logits ? logits + (size_t) lead * (size_t) n_vocab_ : nullptr, snap && opt_.max_t > 1, err);
}

bool PlainModel::nc_prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                           std::string& err) {
    NcState& S = *nc_;
    NemoChonk& nc = S.nc;
    if (!nc_seek(nc, pos, err)) return false;
    S.pending_tok = -1;
    S.pending_pos = 0;
    S.drafts.clear();
    S.draft_gate.reset_streak();
    if (pos > 0) nc.prepare_prompt_resume();
    // The multi-slot server stops an admission between whole chunks.  The default one-slot path keeps its old walk.
    const bool stoppable = prompt_stop_ != nullptr && nc.slot_count() > 1;
    if (stoppable) prompt_stopped_ = -1;
    // Short continuations from a held prefix or prompt-end checkpoint (e.g. reasoning_budget_tokens wrap-up) use
    // decode-exact slices (<= row_exact_rows()) so solo and concurrent runs stay bit-identical regardless of how many
    // tokens a BSTOP overshot before rewinding to the checkpoint.
    static constexpr int64_t kDecodeExactTailMax = 64;
    if (pos > 0 && n > 0 && n <= kDecodeExactTailMax) {
        const int64_t w = std::max<int64_t>(1, std::min<int64_t>(opt_.max_t, strata::kernels::kVerifyNarrowT));
        for (int64_t at = 0; at < n; at += w) {
            if (stoppable && prompt_stop_->load()) {
                prompt_stopped_ = at;
                return true;
            }
            const int64_t m = std::min(w, n - at);
            const bool last = at + m == n;
            if (!nc.forward(tokens + at, m, false, last ? out : nullptr, last ? logits : nullptr, false, err))
                return false;
            if (prompt_progress_) prompt_progress_(at + m, n);
        }
        return true;
    }
    // the progress line's pieces (the runner chunks inside): 16 chunks, so the stages' pipeline seldom drains
    const int64_t step = stoppable ? nc_->chunk : 16 * nc_->chunk;
    for (int64_t at = 0; at < n; at += step) {
        if (stoppable && prompt_stop_->load()) {
            prompt_stopped_ = at;
            return true;
        }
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
    S.draft_gate.reset_streak();
    const int n_draft = nc_drafts();
    if (no_mtp || n_draft < 1 || S.nc.pos() != pos) return true;
    const auto t0 = Clock::now();
    if (!S.nc.draft(first, n_draft, S.drafts, err)) return false;
    S.ms_draft += ms_since(t0);
    return true;
}

namespace {

struct NcSpecHostRef {
    int32_t& pending_tok;
    int64_t& pending_pos;
    std::vector<int32_t>& drafts;
    NemoChonkDraftGate& draft_gate;
};

struct NcSpecConfig {
    int max_t;
    int wide_exact;
    int n_draft;
    int64_t max_cells;
    bool lazy_mtp;
    int lazy_streak;
};

struct NcSpecPlan {
    std::vector<int32_t> win;
    int64_t pos0 = 0;
    int room = 0;
    bool copy_proposal = false;
    bool copy_filled = false;
};

struct NcSpecAcceptance {
    int accepted = 0;
    int evaluated = 0;
};

template <class Cut>
NcSpecPlan nc_spec_plan(const NcSpecHostRef& host, const NcSpecConfig& config, const int32_t* ext, int n_ext,
                        bool ext_only, Cut&& cut) {
    NcSpecPlan plan;
    plan.win.push_back(host.pending_tok);
    plan.room = std::max(0, std::min(config.max_t, config.wide_exact) - 1);
    if (ext != nullptr && n_ext > 0) {
        for (int i = 0; i < std::min(n_ext, plan.room); ++i) plan.win.push_back(ext[i]);
    } else if (!ext_only) {
        for (int i = 0; i < std::min((int) host.drafts.size(), plan.room); ++i)
            plan.win.push_back(host.drafts[(size_t) i]);
    }
    cut(plan.win);
    plan.pos0 = host.pending_pos;
    plan.copy_proposal = ext != nullptr && n_ext > 0;
    return plan;
}

void nc_spec_clamp_plan(NcSpecPlan& plan, const NcSpecConfig& config) {
    const int64_t rows = std::min<int64_t>((int64_t) plan.win.size(), config.max_cells - plan.pos0);
    if (rows < 1) {
        plan.win.clear();
        return;
    }
    plan.win.resize((size_t) rows);
    plan.copy_filled = plan.copy_proposal && rows > 1;
}

NcSpecAcceptance nc_spec_accept(const NcSpecPlan& plan, const std::vector<int32_t>& picked, const int32_t* follow,
                                const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit) {
    NcSpecAcceptance result;
    n_emit = 0;
    const int T = (int) plan.win.size();
    for (int i = 0; i < T; ++i) {
        const int32_t tok = follow ? follow[i] : picked[(size_t) i];
        emitted[n_emit++] = tok;
        const bool is_stop = std::find(stop.begin(), stop.end(), tok) != stop.end();
        if (is_stop || n_emit >= limit) break;
        if (i + 1 >= T) break;
        ++result.evaluated;   // unlike offered, this counts only a comparison that actually ran
        if (tok == plan.win[(size_t) i + 1]) ++result.accepted;
        else break;
    }
    return result;
}

template <class Phase>
int nc_spec_finish(const NcSpecHostRef& host, const NcSpecConfig& config, const NcSpecPlan& plan, int accepted,
                   const int32_t* emitted, int n_emit, bool ext_only, int64_t& copy_windows,
                   int64_t& copy_draft_skips, Phase&& advance) {
    const int T = (int) plan.win.size();
    const int64_t gate_windows_before = host.draft_gate.copy_windows;
    const bool copy_confirmed = host.draft_gate.observe(plan.copy_filled, T, accepted);
    copy_windows += host.draft_gate.copy_windows - gate_windows_before;
    advance();
    host.pending_pos = plan.pos0 + accepted + 1;
    host.pending_tok = emitted[n_emit - 1];
    host.drafts.clear();
    const int n_draft = std::min(config.n_draft, plan.room);
    const int64_t gate_skips_before = host.draft_gate.copy_draft_skips;
    const bool skip_draft = n_draft > 0 && !ext_only &&
                            host.draft_gate.should_skip(config.lazy_mtp, copy_confirmed, config.lazy_streak);
    copy_draft_skips += host.draft_gate.copy_draft_skips - gate_skips_before;
    return !ext_only && !skip_draft ? n_draft : 0;
}

}  // namespace

bool PlainModel::nc_spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit,
                              float* logits, std::string& err, const int32_t* follow, const int32_t* ext, int n_ext,
                              bool ext_only) {
    NcState& S = *nc_;
    n_emit = 0;
    if (S.pending_tok < 0 || limit <= 0) return true;
    const NcSpecHostRef host{S.pending_tok, S.pending_pos, S.drafts, S.draft_gate};
    const NcSpecConfig config{opt_.max_t, S.wide_exact, S.n_draft, opt_.max_cells, S.lazy_mtp, S.lazy_streak};
    NcSpecPlan plan = nc_spec_plan(host, config, ext, n_ext, ext_only, [&](std::vector<int32_t>& win) {
        const int T = (int) win.size();
        const auto pcut = strata::program::cut_window_at_phase(phase_sampling_, cur_phase_, win.data(), T);
        if (pcut.T < T) win.resize((size_t) pcut.T);
    });
    if (!nc_seek(S.nc, plan.pos0, err)) return false;
    nc_spec_clamp_plan(plan, config);
    const int T = (int) plan.win.size();
    if (T < 1) return true;
    std::vector<int32_t> picked((size_t) T, 0);
    const auto t0 = Clock::now();
    if (!S.nc.forward(plan.win.data(), T, true, picked.data(), logits, T > 1, err)) return false;
    S.ms_check += ms_since(t0);
    if (S.nc.nonfinite_logits()) return true;
    const NcSpecAcceptance acceptance = nc_spec_accept(plan, picked, follow, stop, limit, emitted, n_emit);
    if (T > 1) {
        ++S.windows;
        S.drafted += T - 1;
        S.accepted += acceptance.accepted;
        S.evaluated += acceptance.evaluated;
        const size_t positions = (size_t) (T - 1);
        if (S.accepted_by_position.size() < positions) S.accepted_by_position.resize(positions, 0);
        if (S.evaluated_by_position.size() < positions) S.evaluated_by_position.resize(positions, 0);
        for (int i = 0; i < acceptance.evaluated; ++i) ++S.evaluated_by_position[(size_t) i];
        for (int i = 0; i < acceptance.accepted; ++i) ++S.accepted_by_position[(size_t) i];
        if (!S.nc.rollback(plan.pos0, acceptance.accepted + 1, err)) return false;
    }
    const int n_draft = nc_spec_finish(host, config, plan, acceptance.accepted, emitted, n_emit, ext_only,
                                       S.copy_windows, S.copy_draft_skips, [&] { advance_phase(emitted, n_emit); });
    if (n_draft > 0) {
        const auto td = Clock::now();
        if (!S.nc.draft(S.pending_tok, n_draft, S.drafts, err)) return false;
        S.ms_draft += ms_since(td);
    }
    return true;
}

bool PlainModel::nc_spec_step_wide(const int32_t* ext, int n_ext, const std::vector<int32_t>& stop, int64_t limit,
                                   int32_t* emitted, int& n_emit, std::string& err, bool ext_only) {
    NcState& S = *nc_;
    n_emit = 0;
    const int room = std::max(0, std::min(opt_.max_t, S.wide_exact) - 1);
    if (limit <= 0) return true;
    if (ext == nullptr || n_ext <= 0 || room < 1 || n_ext <= room)
        return nc_spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr, ext, n_ext, ext_only);

    // A wide copy proposal is a sequence of ordinary bounded verify windows.  Intermediate windows suppress only the
    // PlainModel draft chain; mtp_feed still runs in every forward, so the head never develops a feed gap.
    int offset = 0;
    while (offset < n_ext && n_emit < limit && S.pending_pos < opt_.max_cells) {
        const int64_t rem_limit = limit - n_emit;
        const int64_t rem_ctx = opt_.max_cells - S.pending_pos - 1;
        const int take = (int) std::min<int64_t>({(int64_t) (n_ext - offset), (int64_t) room,
                                                  rem_limit - 1, rem_ctx});
        if (take <= 0) {
            if (n_emit == 0)
                return nc_spec_step(stop, limit, emitted, n_emit, nullptr, err, nullptr, nullptr, 0, ext_only);
            break;
        }
        const bool is_last_sub = offset + take + 1 >= n_ext || n_emit + take + 1 >= limit;
        const auto prev_phase = cur_phase_;
        int sub_emit = 0;
        if (!nc_spec_step(stop, rem_limit, emitted + n_emit, sub_emit, nullptr, err, nullptr, ext + offset, take,
                          ext_only || !is_last_sub))
            return false;
        n_emit += sub_emit;
        if (sub_emit <= 0) break;
        const bool full_sub = sub_emit == take + 1;
        const bool hit_stop = std::find(stop.begin(), stop.end(), emitted[n_emit - 1]) != stop.end();
        const bool bonus_matches_next = full_sub && offset + take < n_ext && cur_phase_ == prev_phase &&
                                        emitted[n_emit - 1] == ext[offset + take];
        offset += take + 1;   // the bonus token is the next window's pending token
        if (!bonus_matches_next || hit_stop || offset >= n_ext) {
            // An early exit after an intermediate ext_only window still owes one chain for the next ordinary round.
            if (!ext_only && !is_last_sub && !hit_stop && n_emit < limit && S.pending_pos < opt_.max_cells &&
                nc_drafts() > 0 && !nc_spec_start(S.pending_tok, S.pending_pos, err, false))
                return false;
            break;
        }
    }
    return true;
}

bool PlainModel::nc_save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    if (nc_ == nullptr) {
        err = "plain model: NemoChonk is not loaded";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk checkpoints do not include phase sampling or EDT state";
        return false;
    }
    snap = Snapshot{};
    snap.tokens = tokens;
    NcState& S = *nc_;
    const auto valid_token = [this](int32_t token) { return token >= 0 && (int64_t) token < n_vocab_; };
    if (S.pending_tok < -1 || S.pending_pos < 0 || (S.pending_tok >= 0 && S.pending_pos != tokens) ||
        (S.pending_tok >= 0 && !valid_token(S.pending_tok)) || (S.pending_tok < 0 && !S.drafts.empty())) {
        err = "plain model: cannot save NemoChonk host state in the middle of a verify window";
        return false;
    }
    for (int32_t token : S.drafts) {
        if (!valid_token(token)) {
            err = "plain model: cannot save an invalid NemoChonk draft token";
            return false;
        }
    }
    if (S.drafts.size() > nc_snapshot::kMaxHostDrafts) {
        err = "plain model: too many NemoChonk drafts to save";
        return false;
    }
    if (!S.nc.save(tokens, snap.parts, snap.typesize, err)) return false;
    if (snap.parts.size() < 5 || snap.parts[snap.parts.size() - 4] != nc_snapshot::sampler_part(sampler_)) {
        err = "plain model: NemoChonk host and device sampler state differ";
        return false;
    }
    std::vector<uint8_t> host = nc_snapshot::host_part(S.host_snapshot(sampler_));
    if (host.empty()) {
        err = "plain model: too many NemoChonk drafts to save";
        return false;
    }
    snap.parts.push_back(std::move(host));
    snap.typesize.push_back(0);
    return true;
}

bool PlainModel::nc_restore_state(const Snapshot& snap, std::string& err, bool allow_any_slot) {
    if (nc_ == nullptr || snap.parts.empty()) {
        err = "plain model: empty NemoChonk snapshot";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk checkpoints do not include phase sampling or EDT state";
        return false;
    }
    NcState& S = *nc_;
    if (snap.parts[0].size() == nc_snapshot::kLegacyMetaBytes) {
        if (!S.nc.restore(snap.tokens, snap.parts, err, 0, allow_any_slot)) return false;
        S.pending_tok = -1;
        S.drafts.clear();
        S.draft_gate.reset_streak();
        return true;
    }

    nc_snapshot::HostState host;
    if (!nc_snapshot::read_host_part(snap.parts.back(), host)) {
        err = "plain model: invalid NemoChonk host snapshot part";
        return false;
    }
    if (!allow_any_slot && host.slot != S.cur_slot) {
        err = "plain model: NemoChonk snapshot slot does not match the selected slot";
        return false;
    }
    if (host.n_draft != S.n_draft || host.wide_exact != S.wide_exact || host.lazy_mtp != S.lazy_mtp) {
        err = "plain model: NemoChonk snapshot draft configuration does not match";
        return false;
    }
    const auto valid_token = [this](int32_t token) { return token >= 0 && (int64_t) token < n_vocab_; };
    if (host.pending_tok < -1 || host.pending_pos < 0 || (host.pending_tok >= 0 && host.pending_pos != snap.tokens) ||
        (host.pending_tok >= 0 && !valid_token(host.pending_tok)) || (host.pending_tok < 0 && !host.drafts.empty())) {
        err = "plain model: invalid pending token in NemoChonk host snapshot";
        return false;
    }
    for (int32_t token : host.drafts) {
        if (!valid_token(token)) {
            err = "plain model: invalid draft token in NemoChonk host snapshot";
            return false;
        }
    }
    if (snap.parts.size() < 6 || snap.parts[snap.parts.size() - 5] != nc_snapshot::sampler_part(host.sampler)) {
        err = "plain model: NemoChonk host and device sampler state differ in the snapshot";
        return false;
    }
    if (!S.nc.restore(snap.tokens, snap.parts, err, 1, allow_any_slot)) return false;
    sampler_ = host.sampler;
    S.nc.set_sampler(sampler_);
    host.slot = S.cur_slot;
    S.commit_host_snapshot(host, sampler_);
    return true;
}

bool PlainModel::nc_restore_state_any_slot(const Snapshot& snap, std::string& err) {
    if (nc_ == nullptr) {
        err = "plain model: NemoChonk is not loaded";
        return false;
    }
    return nc_restore_state(snap, err, true);
}

bool PlainModel::nc_save_recurrent(int64_t tokens, Snapshot& snap, std::string& err) {
    if (nc_ == nullptr) {
        err = "plain model: NemoChonk is not loaded";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk checkpoints do not include phase sampling or EDT state";
        return false;
    }
    snap = Snapshot{};
    snap.tokens = tokens;
    return nc_->nc.save_recurrent(tokens, snap.parts, snap.typesize, err);
}

bool PlainModel::nc_restore_recurrent(const Snapshot& snap, std::string& err) {
    if (nc_ == nullptr || snap.parts.empty()) {
        err = "plain model: empty NemoChonk recurrent checkpoint";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk checkpoints do not include phase sampling or EDT state";
        return false;
    }
    NcState& S = *nc_;
    nc_snapshot::Meta meta;
    if (snap.parts[0].size() != nc_snapshot::kLegacyMetaBytes &&
        nc_snapshot::read_meta_part(snap.parts[0], meta) && meta.recurrent_only) {
        if (!S.nc.restore_recurrent(snap.tokens, snap.parts, err, 0)) return false;
        S.pending_tok = -1;
        S.pending_pos = 0;
        S.drafts.clear();
        S.draft_gate.reset_streak();
        if (!S.slot_save.empty()) {
            NcState::SlotState& saved = S.slot_save[(size_t) S.cur_slot];
            saved.pending_tok = -1;
            saved.pending_pos = 0;
            saved.drafts.clear();
            saved.draft_gate = S.draft_gate;
        }
        return true;
    }
    return nc_restore_state(snap, err, true);
}

bool PlainModel::nc_vision_borrow(const std::vector<uint64_t>& block_sizes,
                                  std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, void*& out_stream,
                                  std::string& err) {
    if (nc_ == nullptr) {
        err = "no_room: NemoChonk is not loaded";
        return false;
    }
    return nc_->nc.vision_borrow(block_sizes, out_spans, out_stream, err);
}

bool PlainModel::nc_vision_return(std::string& err) {
    if (nc_ == nullptr) return true;
    return nc_->nc.vision_return(err);
}

bool PlainModel::nc_nonfinite() const noexcept {
    return nc_ != nullptr && nc_->nc.nonfinite_logits();
}

bool PlainModel::nc_repair_nonfinite(std::string& err) {
    if (nc_ == nullptr) return true;
    NcState& S = *nc_;
    S.nc.invalidate_checkpoints();
    if (!S.nc.clear_nonfinite(err)) return false;
    const int slots = std::max(1, S.nc.slot_count());
    for (int slot = 0; slot < slots; ++slot) {
        if (slots > 1 && !nc_select_slot(slot, err)) return false;
        if (!nc_reset(err)) return false;
    }
    if (slots > 1 && !nc_select_slot(0, err)) return false;
    return true;
}

bool PlainModel::nc_save_cow(int64_t tokens, NcCowSnapshot& snap, std::string& err) {
    if (nc_ == nullptr) {
        err = "plain model: NemoChonk is not loaded";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk COW checkpoints do not include phase sampling or EDT state";
        return false;
    }
    NcState& S = *nc_;
    const auto valid_token = [this](int32_t token) { return token >= 0 && (int64_t) token < n_vocab_; };
    if (S.pending_tok < -1 || S.pending_pos < 0 || (S.pending_tok >= 0 && S.pending_pos != tokens) ||
        (S.pending_tok >= 0 && !valid_token(S.pending_tok)) || (S.pending_tok < 0 && !S.drafts.empty())) {
        err = "plain model: cannot save NemoChonk host state in the middle of a verify window";
        return false;
    }
    for (int32_t token : S.drafts)
        if (!valid_token(token)) {
            err = "plain model: cannot save an invalid NemoChonk draft token";
            return false;
        }
    if (S.drafts.size() > nc_snapshot::kMaxHostDrafts) {
        err = "plain model: too many NemoChonk drafts to save";
        return false;
    }
    if (tokens != S.nc.pos()) {
        err = "plain model: a COW checkpoint is of the sequence's whole length only";
        return false;
    }
    NcCowSnapshot out;
    out.tokens = tokens;
    out.slot = S.cur_slot;
    if (!S.nc.capture_checkpoint(out.handle, err)) return false;
    strata::kernels::SamplerParams core_sampler;
    if (!S.nc.checkpoint_sampler(out.handle, core_sampler) ||
        nc_snapshot::sampler_part(core_sampler) != nc_snapshot::sampler_part(sampler_)) {
        err = "plain model: NemoChonk host and device sampler state differ";
        return false;
    }
    out.host_part = nc_snapshot::host_part(S.host_snapshot(sampler_));
    if (out.host_part.empty()) {
        err = "plain model: too many NemoChonk drafts to save";
        return false;
    }
    out.host_bytes = out.host_part.size();
    out.device_bytes = S.nc.checkpoint_device_bytes_by_device(out.handle);
    snap = std::move(out);
    return true;
}

bool PlainModel::nc_restore_cow(const NcCowSnapshot& snap, std::string& err) {
    if (nc_ == nullptr || !snap.handle.valid() || snap.host_part.empty() || snap.host_bytes != snap.host_part.size()) {
        err = "plain model: empty or inconsistent NemoChonk COW snapshot";
        return false;
    }
    if (phase_sampling_.active() || base_sampler_.edt) {
        err = "plain model: NemoChonk COW checkpoints do not include phase sampling or EDT state";
        return false;
    }
    NcState& S = *nc_;
    if (snap.tokens != S.nc.checkpoint_tokens(snap.handle)) {
        err = "plain model: NemoChonk COW token metadata differs";
        return false;
    }
    nc_snapshot::HostState host;
    if (!nc_snapshot::read_host_part(snap.host_part, host)) {
        err = "plain model: invalid NemoChonk host snapshot part";
        return false;
    }
    if (host.slot != S.cur_slot || snap.slot != S.cur_slot) {
        err = "plain model: NemoChonk snapshot slot does not match the selected slot";
        return false;
    }
    if (host.n_draft != S.n_draft || host.wide_exact != S.wide_exact || host.lazy_mtp != S.lazy_mtp) {
        err = "plain model: NemoChonk snapshot draft configuration does not match";
        return false;
    }
    const auto valid_token = [this](int32_t token) { return token >= 0 && (int64_t) token < n_vocab_; };
    if (host.pending_tok < -1 || host.pending_pos < 0 || (host.pending_tok >= 0 && host.pending_pos != snap.tokens) ||
        (host.pending_tok >= 0 && !valid_token(host.pending_tok)) || (host.pending_tok < 0 && !host.drafts.empty())) {
        err = "plain model: invalid pending token in NemoChonk host snapshot";
        return false;
    }
    for (int32_t token : host.drafts)
        if (!valid_token(token)) {
            err = "plain model: invalid draft token in NemoChonk host snapshot";
            return false;
        }
    strata::kernels::SamplerParams core_sampler;
    if (!S.nc.checkpoint_sampler(snap.handle, core_sampler) ||
        nc_snapshot::sampler_part(core_sampler) != nc_snapshot::sampler_part(host.sampler)) {
        err = "plain model: NemoChonk host and device sampler state differ in the snapshot";
        return false;
    }
    if (!S.nc.restore_checkpoint(snap.handle, err)) return false;
    sampler_ = host.sampler;
    S.nc.set_sampler(sampler_);
    S.commit_host_snapshot(host, sampler_);
    return true;
}

void PlainModel::nc_invalidate_cow() {
    if (nc_ != nullptr) nc_->nc.invalidate_checkpoints();
}
NemoChonk::CowStats PlainModel::nc_cow_stats() const {
    return nc_ != nullptr ? nc_->nc.cow_stats() : NemoChonk::CowStats{};
}

PlainModel::NcStateBytes PlainModel::nc_state_bytes_by_category(int64_t tokens) const {
    if (nc_ == nullptr) return {};
    NcStateBytes bytes = nc_->nc.state_bytes_by_category(tokens);
    const nc_snapshot::HostState host = nc_->host_snapshot(sampler_);
    bytes.host = nc_snapshot::kHostFixedBytes + host.drafts.size() * sizeof(int32_t);
    bytes.total = bytes.sum();
    return bytes;
}

size_t PlainModel::nc_state_bytes(int64_t tokens) const { return nc_state_bytes_by_category(tokens).total; }
bool PlainModel::nc_embed_token(int32_t tok, float* dst) const { return nc_->nc.embed(tok, dst); }
void PlainModel::nc_set_embeddings(const std::vector<const float*>* rows) {
    if (nc_ != nullptr) nc_->nc.set_embeddings(rows);
}
void PlainModel::nc_set_sampler(const strata::kernels::SamplerParams& sp) {
    nc_->nc.set_sampler(sp);
    if (!nc_->slot_save.empty()) nc_->slot_save[(size_t) nc_->cur_slot].sampler = sp;
}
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
int PlainModel::nc_drafts() const {
    return nc_ ? std::max(0, std::min(nc_->n_draft, nc_->wide_exact - 1)) : 0;
}
int PlainModel::nc_verify_rows() const { return nc_ ? nc_->wide_exact : 0; }
void PlainModel::nc_set_wide_exact(int width) {
    if (nc_ == nullptr) return;
    nc_->wide_exact = std::clamp(width, 1, opt_.max_t);
    n_mtp_ = nc_drafts();
}
const std::vector<int32_t>& PlainModel::nc_pending_drafts() const { return nc_->drafts; }
int64_t PlainModel::nc_pending_pos() const { return nc_->pending_pos; }
int64_t PlainModel::nc_spec_windows() const { return nc_->windows; }
int64_t PlainModel::nc_spec_drafted() const { return nc_->drafted; }
int64_t PlainModel::nc_spec_accepted() const { return nc_->accepted; }
int64_t PlainModel::nc_spec_evaluated() const { return nc_->evaluated; }
double PlainModel::nc_spec_ms_check() const { return nc_->ms_check; }
double PlainModel::nc_spec_ms_draft() const { return nc_->ms_draft; }

}  // namespace strata::core
