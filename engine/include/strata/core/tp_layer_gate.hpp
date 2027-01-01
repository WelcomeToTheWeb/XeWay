// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_layer_gate.hpp - the tensor-parallel layout's meeting point between a prompt read's layers
// and the decoding slots' windows (XeWay, item 3 of the 2026-12-08 list).
//
// A tensor-parallel exchange is a kernel that spins on its GPU until the other GPU's half arrives (tp_exchange.hpp), and
// a GPU does not run two queues' spinning kernels side by side: a prompt read on a thread of its own, beside the
// windows, puts the two rings' exchanges on each GPU in different orders and the pair waits for each other for good
// (measured 2026-12-08, STRATA_PROMPT_BESIDE=1 on the tensor layout).  So the windows run between the prompt's layers
// instead, with no prompt work queued on either GPU while they do.
//
// Both GPUs' prompt threads call at_layer before each layer of each chunk, in the same order.  GPU 0's thread decides
// (`due`) whether the windows run before this layer and publishes the decision; GPU 1's thread waits for that decision
// at the same layer, so neither may queue the layer before both know.  At a due layer each side waits for its own GPU's
// queued prompt work (`drain`: up to the previous layer's exchange, which needs only work both sides queued already),
// GPU 1's side parks, and GPU 0's side runs `windows` (which launch on both GPUs from that thread) and lets GPU 1 go on.
// An error on either side aborts the gate, so the other side never waits for good.
#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

namespace strata::core {

class TpLayerGate {
public:
    static constexpr int kMaxRanks = 8;

    /// GPU 0's thread: whether the windows run before this layer (the prompt's queued work is not waited for yet).
    std::function<bool(int64_t p0, int64_t layer)> due;
    /// GPU 0's thread, all GPUs drained of prompt work: the slots' windows.  false: an error in `err`.
    std::function<bool(std::string& err)> windows;

    /// Sets the participating TP rank count (default 2, up to kMaxRanks). Call before arm().
    void set_nranks(int nranks) {
        std::lock_guard<std::mutex> l(m_);
        nranks_ = nranks < 2 ? 2 : (nranks > kMaxRanks ? kMaxRanks : nranks);
    }
    int nranks() const noexcept { return nranks_; }

    /// Arms the gate for one read: the decisions start again.
    void arm() {
        std::lock_guard<std::mutex> l(m_);
        seq_ = decided_ = released_ = 0;
        peer_seq_.fill(0);
        parked_.fill(0);
        aborted_ = false;
    }
    /// Any rank's error: every other rank stops waiting (and fails).
    void abort() {
        { std::lock_guard<std::mutex> l(m_); aborted_ = true; }
        cv_.notify_all();
    }
    int64_t windows_run() const { return n_windows_; }

    /// Before layer `layer` of the chunk at `p0`, on GPU `gpu`'s prompt thread (`0 .. nranks - 1`).
    /// `drain` waits for that thread's GPU. Every flag is the decision's number, never a value set back.
    bool at_layer(int gpu, int64_t p0, int64_t layer, const std::function<bool()>& drain, std::string& err) {
        if (gpu == 0) {
            const bool d = due && due(p0, layer);
            int64_t mine = 0;
            {
                std::lock_guard<std::mutex> l(m_);
                if (aborted_) return fail(err);
                mine = ++seq_;
                if (d) decided_ = mine;
            }
            cv_.notify_all();
            if (!d) return true;
            if (!drain()) { abort(); err = "the tensor-parallel layer gate: waiting for GPU 0's prompt work"; return false; }
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return aborted_ || all_peers_parked(mine); });
            if (aborted_) return fail(err);
            l.unlock();
            const bool ok = windows ? windows(err) : true;
            if (ok) ++n_windows_;
            l.lock();
            released_ = mine;
            if (!ok) aborted_ = true;
            l.unlock();
            cv_.notify_all();
            return ok;
        }
        if (gpu < 0 || gpu >= nranks_) {
            abort();
            err = "the tensor-parallel layer gate: invalid rank " + std::to_string(gpu);
            return false;
        }
        std::unique_lock<std::mutex> l(m_);
        const int64_t mine = ++peer_seq_[static_cast<size_t>(gpu)];
        cv_.wait(l, [&] { return aborted_ || seq_ >= mine; });
        if (aborted_) return fail(err);
        // a due layer holds GPU 0 there until all peer GPUs park, so decided_ == mine exactly when this layer is due
        if (decided_ != mine) return true;
        l.unlock();
        if (!drain()) {
            abort();
            err = "the tensor-parallel layer gate: waiting for GPU " + std::to_string(gpu) + "'s prompt work";
            return false;
        }
        l.lock();
        parked_[static_cast<size_t>(gpu)] = mine;
        l.unlock();
        cv_.notify_all();
        l.lock();
        cv_.wait(l, [&] { return aborted_ || released_ >= mine; });
        if (aborted_) return fail(err);
        return true;
    }

private:
    bool all_peers_parked(int64_t seq) const {
        for (int r = 1; r < nranks_; ++r)
            if (parked_[static_cast<size_t>(r)] != seq) return false;
        return true;
    }
    bool fail(std::string& err) {
        if (err.empty()) err = "the tensor-parallel layer gate was aborted (another GPU's prompt thread failed)";
        return false;
    }
    std::mutex m_;
    std::condition_variable cv_;
    int nranks_ = 2;
    int64_t seq_ = 0;        // GPU 0's layers decided so far
    int64_t decided_ = 0;    // the last of them that runs the windows
    std::array<int64_t, kMaxRanks> peer_seq_{};   // peer ranks' layers reached so far
    std::array<int64_t, kMaxRanks> parked_{};     // the decision each peer rank is parked at (drained)
    int64_t released_ = 0;   // the last decision whose windows ran
    bool aborted_ = false;
    int64_t n_windows_ = 0;
};

}  // namespace strata::core
