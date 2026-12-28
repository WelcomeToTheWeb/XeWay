// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// strata/core/fill_gate.hpp, host only: the fill window's four rules - one expert once, a bounded number of bytes in
// flight, a round paced in chunks, and a source whose residency is unconfirmed staged instead of handed over - and the
// queue invariants a copy-engine launch ring would show for them (no copy from an unconfirmed page, no expert twice,
// never more than the budget in flight).  The ring here is a model: the engine's own (watchdog.hpp) needs gpu.cpp.
#include "strata/core/fill_gate.hpp"

#include <cstdio>
#include <cstdint>
#include <vector>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

/// One expert blob of the run that faulted: three 1536x1536 Q4_K matrices.
constexpr int64_t kBlob = 3981312;

/// The copy-engine queue, as the launch ring would record it: what was submitted, whether the source was confirmed
/// resident, and whether the fill was staged through the pinned buffer first.
struct Submission {
    FillKey key;
    int64_t bytes = 0;
    bool confirmed = false;   ///< the source was handed over as it is
    bool staged = false;      ///< ... after being read into the pinned staging buffer
};

/// Drives fills the way a round does: ask, (stage), submit, then drain in submission order.  Every invariant the
/// launch ring would have to show is checked here, on the same decisions the engine takes.
struct Queue {
    FillGate gate;
    std::vector<Submission> ring;   ///< every copy the engine was handed
    int64_t drained = 0;            ///< chunks: the drains a full window forced
    int64_t deferred = 0;

    void drain(size_t n) {
        for (size_t i = 0; i < n && !ring.empty(); ++i) {
            const Submission s = ring.front();
            ring.erase(ring.begin());
            CHECK(gate.settle(s.key));
        }
        ++drained;
    }
    void drain_all() { drain(ring.size()); CHECK(gate.idle()); }

    /// Returns false when the fill was deferred (the window was full), true when it was submitted.
    bool fill(FillKey key, int64_t bytes, bool confirmed, bool stage_possible = true) {
        if (!gate.idle() && gate.ask(key, bytes, confirmed) == FillVerdict::OverBudget) {
            drain(ring.size());   // the round waits for its copies, then takes the next chunk
        }
        const FillVerdict v = gate.ask(key, bytes, confirmed);
        if (v == FillVerdict::Duplicate) {
            ++deferred;
            return false;
        }
        if (v == FillVerdict::OverBudget) {
            ++deferred;
            return false;
        }
        bool staged = false;
        if (v == FillVerdict::Stage) {
            if (!stage_possible) {   // no pinned staging buffer free: a later round fills it, not the mapping
                ++deferred;
                return false;
            }
            staged = true;
            gate.note_staged();
        }
        CHECK(gate.submitted(key, bytes));
        ring.push_back(Submission{key, bytes, v == FillVerdict::Submit, staged});
        return true;
    }

    /// What the ring may never show: a copy the engine was handed from unconfirmed memory that was not staged, an
    /// expert in flight twice, or more bytes in flight than the window allows.
    void check_invariants() const {
        for (const Submission& s : ring) {
            CHECK(s.confirmed || s.staged);
            int n = 0;
            for (const Submission& o : ring) n += (o.key == s.key) ? 1 : 0;
            CHECK(n == 1);
        }
        CHECK(gate.bytes() <= gate.budget());
    }
};

void verdicts() {
    FillGate gate(3 * kBlob);
    const FillKey key{7, 11};
    CHECK(gate.ask(key, kBlob, true) == FillVerdict::Submit);
    CHECK(gate.ask(key, kBlob, false) == FillVerdict::Stage);
    CHECK(gate.idle());   // asking changes nothing: no bytes, no entries
    CHECK(gate.bytes() == 0);
    CHECK(gate.staged() == 0);
    CHECK(!gate.in_flight(key));
    CHECK(gate.submitted(key, kBlob));
    CHECK(gate.ask(key, kBlob, true) == FillVerdict::Duplicate);
    CHECK(!gate.submitted(key, kBlob));   // a second copy of the same expert is refused, not queued
    CHECK(gate.settle(key));
    CHECK(!gate.settle(key));             // settling twice is not a second fill
    CHECK(gate.idle());
    CHECK(gate.ask(key, kBlob, true) == FillVerdict::Submit);
    CHECK(fill_verdict_name(FillVerdict::OverBudget) != nullptr);
}

void budget() {
    FillGate gate(3 * kBlob);
    for (int i = 0; i < 3; ++i) {
        const FillKey key{1, i};
        CHECK(gate.ask(key, kBlob, true) == FillVerdict::Submit);
        CHECK(gate.submitted(key, kBlob));
    }
    CHECK(gate.bytes() == 3 * kBlob);
    CHECK(gate.ask(FillKey{1, 3}, kBlob, true) == FillVerdict::OverBudget);
    CHECK(!gate.submitted(FillKey{1, 3}, kBlob));   // the window can never be over its budget
    CHECK(gate.bytes() == 3 * kBlob);
    CHECK(gate.settle(FillKey{1, 1}));
    CHECK(gate.ask(FillKey{1, 3}, kBlob, true) == FillVerdict::Submit);
    gate.settle_all();
    CHECK(gate.idle() && gate.bytes() == 0);
    CHECK(gate.peak_bytes() == 3 * kBlob);

    // one blob larger than the budget is still taken alone, else nothing could be filled on such a model
    FillGate small(kBlob / 2);
    CHECK(small.ask(FillKey{2, 0}, kBlob, true) == FillVerdict::Submit);
    CHECK(small.submitted(FillKey{2, 0}, kBlob));
    CHECK(small.ask(FillKey{2, 1}, kBlob, true) == FillVerdict::OverBudget);
    CHECK(small.bytes() <= kBlob);
    small.settle_all();

    // a budget set later (a round's own cap) is honoured, and 0 falls back to the default
    small.set_budget(2 * kBlob);
    CHECK(small.budget() == 2 * kBlob);
    small.set_budget(0);
    CHECK(small.budget() == FillGate::kDefaultBudgetBytes);
}

void dedup_across_paths() {
    // one gate, two fillers: a round's copy of (3, 9) is in flight when the window's own path asks for the same expert
    FillGate gate;
    const FillKey key{3, 9};
    CHECK(gate.submitted(key, kBlob));
    CHECK(gate.ask(key, kBlob, true) == FillVerdict::Duplicate);
    CHECK(gate.ask(key, kBlob, false) == FillVerdict::Duplicate);   // a duplicate outranks the staging verdict
    CHECK(gate.count() == 1);
    CHECK(gate.settle(key));
    CHECK(gate.ask(FillKey{3, 10}, kBlob, false) == FillVerdict::Stage);
}

void unconfirmed_is_staged() {
    // a file mapping: never a bare Submit, however much room there is
    FillGate gate;
    for (int i = 0; i < 8; ++i) CHECK(gate.ask(FillKey{0, i}, kBlob, false) == FillVerdict::Stage);
    Queue q;
    CHECK(q.fill(FillKey{0, 0}, kBlob, false));
    CHECK(q.ring.size() == 1 && q.ring[0].staged && !q.ring[0].confirmed);
    CHECK(q.gate.staged() == 1);
    q.check_invariants();
    // and with no pinned staging buffer free it waits for a later round: the mapping is never handed over instead
    CHECK(!q.fill(FillKey{0, 1}, kBlob, false, false));
    CHECK(q.deferred == 1);
    CHECK(q.gate.ask(FillKey{0, 1}, kBlob, false) == FillVerdict::Stage);   // still not a Submit
    // a confirmed source needs no staging
    CHECK(q.fill(FillKey{0, 2}, kBlob, true));
    CHECK(q.ring.back().confirmed && !q.ring.back().staged);
    q.check_invariants();
}

void round_is_paced_in_chunks() {
    // the round that faulted: 96 experts of one blob each, a 128 MiB window, all 96 eventually filled, none twice
    Queue q;
    int submitted = 0;
    for (int i = 0; i < 96; ++i) {
        if (q.fill(FillKey{(int32_t) (i / 32), i % 32}, kBlob, true)) ++submitted;
        q.check_invariants();
    }
    CHECK(submitted == 96);
    CHECK(q.drained >= 2);   // 96 x 3.98 MB > 128 MiB: the round was drained and continued, not queued at once
    CHECK(q.gate.peak_bytes() <= FillGate::kDefaultBudgetBytes);
    CHECK(q.gate.peak_bytes() > FillGate::kDefaultBudgetBytes - kBlob);   // ... and the window was used, not idled
    q.drain_all();
    CHECK(q.gate.staged() == 0);
}

void round_defers_while_fills_are_in_flight() {
    // a round does not start until every fill it issued has landed (PlainModel::adapt's rule, through the gate)
    FillGate gate;
    CHECK(gate.idle());
    CHECK(gate.submitted(FillKey{5, 1}, kBlob));
    CHECK(!gate.idle());                    // no new round yet
    CHECK(gate.settle(FillKey{5, 1}));
    CHECK(gate.idle());                     // the next round may go
    CHECK(gate.submitted(FillKey{5, 2}, kBlob));
    gate.settle_all();                      // the round's event came back: every fill of it landed
    CHECK(gate.idle() && gate.count() == 0);
}
}  // namespace

int main() {
    verdicts();
    budget();
    dedup_across_paths();
    unconfirmed_is_staged();
    round_is_paced_in_chunks();
    round_defers_while_fills_are_in_flight();
    if (failed != 0) {
        std::fprintf(stderr, "fill_gate_test: %d check(s) failed\n", failed);
        return 1;
    }
    std::printf("fill_gate_test: the fill window holds (dedup, budget, chunked rounds, staged mappings)\n");
    return 0;
}
