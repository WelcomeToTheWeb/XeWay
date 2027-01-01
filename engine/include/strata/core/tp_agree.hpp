// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_agree.hpp - the tensor-parallel layout: both GPUs take the same branch at a chunk's end.
//
// Each GPU's prompt thread chooses how its drafter's half of the prompt K/V is made after every chunk: E-9
// (Prefill::draft_kv: no exchanges) or the drafter's own pass (MtpDrafter::prefill: two ring exchanges per row
// group).  Each chooses from its own state, so the two could differ, and then one GPU queues exchanges the other
// never queues: its stream spins on a peer flag, its host waits on that stream, and the watchdog ends the engine
// (the "finishing the chunk from token 4096" stall, .out/findings-2026.12.09.md item 1).  Here each GPU says what it
// would do; both get the AND, so either both batch or both run the drafter's own pass.
//
// Keyed by the chunk's first cell: within one request the keys differ, and an entry is removed once both have read it
// (or the waiter timed out alone), so the next request starts clean.  Header only, no GPU: tp_agree_test.cpp.
#pragma once

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>

namespace strata::core {

class TpAgree {
public:
    static constexpr int kMaxRanks = 8;
    enum class Result { kAgreed, kTimedOut };

    /// Sets the participating TP rank count (default 2, up to kMaxRanks).
    void set_nranks(int nranks) {
        std::lock_guard<std::mutex> l(m_);
        nranks_ = nranks < 2 ? 2 : (nranks > kMaxRanks ? kMaxRanks : nranks);
    }
    int nranks() const noexcept { return nranks_; }

    /// GPU `gpu` (`0 .. nranks - 1`) says `mine` for the chunk at `key`; waits for all peer GPUs' words (at most
    /// `timeout`).  kAgreed: `both` = AND of all ranks' words, `theirs` = AND of all peer ranks' words.
    /// kTimedOut: at least one peer GPU never came (its prompt path failed or stopped); the caller fails the chunk.
    Result meet(int gpu, int64_t key, bool mine, bool& both, bool& theirs, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> l(m_);
        if (gpu < 0 || gpu >= nranks_) return Result::kTimedOut;
        const int nr = nranks_;
        Entry& e = at_[key];
        e.word[static_cast<size_t>(gpu)] = mine ? 1 : 0;
        cv_.notify_all();
        auto ready = [&] {
            const auto it = at_.find(key);
            if (it == at_.end()) return true;   // a peer timed out and cleared this key
            for (int r = 0; r < nr; ++r)
                if (it->second.word[static_cast<size_t>(r)] < 0) return false;
            return true;
        };
        const bool came = cv_.wait_for(l, timeout, ready);
        const auto it = at_.find(key);
        if (!came || it == at_.end()) {
            if (it != at_.end()) at_.erase(it);
            cv_.notify_all();
            return Result::kTimedOut;
        }
        Entry& f = it->second;
        bool peers_ok = true;
        for (int r = 0; r < nr; ++r) {
            if (r != gpu && f.word[static_cast<size_t>(r)] == 0) peers_ok = false;
        }
        theirs = peers_ok;
        both = mine && peers_ok;
        if (++f.read == nr) at_.erase(it);
        return Result::kAgreed;
    }

    /// Entries still held (tests: 0 after every matched group).
    size_t held() {
        std::lock_guard<std::mutex> l(m_);
        return at_.size();
    }

private:
    struct Entry {
        std::array<int8_t, kMaxRanks> word{{-1, -1, -1, -1, -1, -1, -1, -1}};
        int read = 0;
    };
    int nranks_ = 2;
    std::mutex m_;
    std::condition_variable cv_;
    std::map<int64_t, Entry> at_;
};

}  // namespace strata::core
