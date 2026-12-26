// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/fill_gate.hpp - the window an expert fill has on the copy engine: one expert once, a bounded
// number of bytes in flight, and never a source whose residency is unconfirmed.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// `(layer, expert)` of one fill, the unit both dedup and settlement count in.
struct FillKey {
    int32_t layer = -1;
    int32_t expert = -1;
    bool operator==(const FillKey& o) const { return layer == o.layer && expert == o.expert; }
};

/// What a fill path may do with one fill.
enum class FillVerdict {
    Submit,      ///< hand the blob over now: its bytes are confirmed resident
    Stage,       ///< submit, but read the blob into the pinned staging buffer first: its pages are not confirmed
    Duplicate,   ///< the same (layer, expert) is already in flight: wait for that fill, do not copy it twice
    OverBudget,  ///< the window already holds its budget: defer this fill to a later round
};

inline const char* fill_verdict_name(FillVerdict v) noexcept {
    switch (v) {
        case FillVerdict::Submit: return "submit";
        case FillVerdict::Stage: return "stage";
        case FillVerdict::Duplicate: return "duplicate";
        case FillVerdict::OverBudget: return "over-budget";
    }
    return "?";
}

/// **THE FILL WINDOW, AND WHY IT IS A RULE AND NOT A TIMEOUT.**  An adaptive round handed the copy engine up to 96
/// copies in one go (--adapt-swaps), from a file mapping the page cache was evicting, on a box 1.5 GiB short of RAM:
/// the B70's copy engine faulted and the run ended in UR_RESULT_ERROR_DEVICE_LOST (gpu_fatal 4, 2026-12-25).  The
/// two caps the round already had (--adapt-swaps, --adapt-mib-per-token) bound how many experts a round picks, not
/// what the copy engine is given at once, and nothing coordinated the tier's copies with the window's own fills.
/// Three rules do:
///
///   1. residency: a blob whose pages are not confirmed resident is read into the pinned staging buffer and copied
///      from there - never handed over as it is (gpu.hpp's copies_read_mapped_files: this driver's copies of a file
///      mapping are what wedged the copy engine, where the same bytes from page-locked memory passed);
///   2. dedup: a (layer, expert) already in flight is not submitted again - the second attempt is deferred, not
///      queued behind the first, so one expert never holds two slots and never reads twice;
///   3. budget: at most `budget_bytes` of fills are in flight at once, counted over every path that shares the gate.
///      A round larger than that is submitted in chunks, each drained before the next: paced, not dropped.
///
/// Nothing here knows about streams or the device: the caller submits, tells the gate, and settles the whole round
/// when its event comes back.  A host-only test drives the same decisions (tests/core/fill_gate_test.cpp).
class FillGate {
public:
    /// 128 MiB: a second or two of a B70's H2D copies, and about a third of the 96-expert round that faulted.  Sized
    /// in bytes rather than in experts so it means the same on a 4 MB-expert model as on a 40 MB one, and on one card
    /// as on six: the gate holds each stage's own window.
    static constexpr int64_t kDefaultBudgetBytes = int64_t{128} << 20;

    explicit FillGate(int64_t budget_bytes = kDefaultBudgetBytes)
        : budget_(budget_bytes > 0 ? budget_bytes : kDefaultBudgetBytes) {}

    int64_t budget() const { return budget_; }
    /// A later round's own cap (--adapt-swaps x the largest blob) as the window, never 0.
    void set_budget(int64_t bytes) { budget_ = bytes > 0 ? bytes : kDefaultBudgetBytes; }

    /// The verdict for one fill without changing anything.  A duplicate outranks the budget (settling the first fill
    /// is the answer to both), and an empty window always takes one fill however large it is - otherwise a model
    /// whose expert blob is bigger than the budget could never be filled at all.
    FillVerdict ask(FillKey key, int64_t bytes, bool confirmed_resident) const {
        if (in_flight(key)) return FillVerdict::Duplicate;
        if (!in_flight_.empty() && bytes_ + (bytes > 0 ? bytes : 0) > budget_) return FillVerdict::OverBudget;
        return confirmed_resident ? FillVerdict::Submit : FillVerdict::Stage;
    }

    /// Records a fill the caller has submitted.  False (and nothing recorded) for one `ask` would not have let
    /// through, so the window can never be over its budget.
    bool submitted(FillKey key, int64_t bytes) {
        if (in_flight(key)) return false;
        const int64_t n = bytes > 0 ? bytes : 0;
        if (!in_flight_.empty() && bytes_ + n > budget_) return false;
        in_flight_.push_back(Entry{key, n});
        bytes_ += n;
        if (bytes_ > peak_) peak_ = bytes_;
        return true;
    }

    /// The fill's copy landed: its bytes leave the window.  False when it was not in flight.
    bool settle(FillKey key) {
        for (size_t i = 0; i < in_flight_.size(); ++i) {
            if (!(in_flight_[i].key == key)) continue;
            bytes_ -= in_flight_[i].bytes;
            in_flight_.erase(in_flight_.begin() + (std::ptrdiff_t) i);
            return true;
        }
        return false;
    }

    /// Every fill of a round landed at once (its recorded event came back).
    void settle_all() {
        in_flight_.clear();
        bytes_ = 0;
    }

    bool in_flight(FillKey key) const {
        for (const Entry& e : in_flight_)
            if (e.key == key) return true;
        return false;
    }
    bool idle() const { return in_flight_.empty(); }
    size_t count() const { return in_flight_.size(); }
    int64_t bytes() const { return bytes_; }
    int64_t peak_bytes() const { return peak_; }
    /// Fills that went through the pinned staging buffer (the caller counts what it staged).
    int64_t staged() const { return staged_; }
    void note_staged(int64_t n = 1) { staged_ += n; }

private:
    struct Entry {
        FillKey key;
        int64_t bytes = 0;
    };
    int64_t budget_;
    int64_t bytes_ = 0;
    int64_t peak_ = 0;
    int64_t staged_ = 0;
    std::vector<Entry> in_flight_;
};

}  // namespace strata::core
