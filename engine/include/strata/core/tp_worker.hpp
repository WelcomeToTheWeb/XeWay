// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/tp_worker.hpp - the tensor-parallel layout's second host thread.
//
// GPU 0's objects (the drafter) call their GPU 1 twin's same method on this thread while they run their own: each side
// may launch and then wait for its GPU, and the two GPUs' kernels wait for each other's exchanges (tp_exchange.hpp),
// so neither call may wait before the other's work is queued.  One call at a time; `join` returns its result.
#pragma once

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

class TpWorker {
public:
    TpWorker() : th_([this] { loop(); }) {}
    ~TpWorker() {
        {
            std::lock_guard<std::mutex> l(m_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    TpWorker(const TpWorker&) = delete;
    TpWorker& operator=(const TpWorker&) = delete;

    /// Starts `f` on the worker (the previous call must have been joined).
    void start(std::function<bool(std::string&)> f) {
        {
            std::lock_guard<std::mutex> l(m_);
            task_ = std::move(f);
            done_ = false;
        }
        cv_.notify_all();
    }
    /// Waits for the started call: `own` (the caller's own result) and the worker's, the first error in `err`.
    bool join(bool own, std::string& err) {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [this] { return done_; });
        if (!ok_ && own) err = "tensor parallel, GPU 1: " + err_;
        return own && ok_;
    }

private:
    void loop() {
        std::unique_lock<std::mutex> l(m_);
        for (;;) {
            cv_.wait(l, [this] { return quit_ || task_ != nullptr; });
            if (quit_) return;
            auto f = std::move(task_);
            task_ = nullptr;
            l.unlock();
            std::string e;
            const bool ok = f(e);
            l.lock();
            ok_ = ok;
            err_ = e;
            done_ = true;
            cv_.notify_all();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::function<bool(std::string&)> task_;
    bool done_ = true, ok_ = true, quit_ = false;
    std::string err_;
    std::thread th_;
};

/// N-rank peer host-thread pool (`1..7` peer ranks for TP2..TP8): starts all peers concurrently and joins all of them,
/// preserving the first failing peer's diagnostic in `err`.
class TpWorkerPool {
public:
    explicit TpWorkerPool(int n_peers) {
        workers_.reserve(static_cast<size_t>(n_peers > 0 ? n_peers : 0));
        for (int i = 0; i < n_peers; ++i) workers_.push_back(std::make_unique<TpWorker>());
    }
    TpWorkerPool(const TpWorkerPool&) = delete;
    TpWorkerPool& operator=(const TpWorkerPool&) = delete;

    int size() const noexcept { return static_cast<int>(workers_.size()); }
    TpWorker& at(int idx) { return *workers_[static_cast<size_t>(idx)]; }

    /// Starts `fn(peer_idx, err)` on every peer worker (`peer_idx` in `0 .. size()-1`, corresponding to TP rank `peer_idx+1`).
    void start_all(const std::function<bool(int peer_idx, std::string& err)>& fn) {
        for (size_t i = 0; i < workers_.size(); ++i) {
            const int idx = static_cast<int>(i);
            workers_[i]->start([fn, idx](std::string& e) { return fn(idx, e); });
        }
    }
    /// Joins every peer worker; returns true iff `own` and every peer succeeded.
    bool join_all(bool own, std::string& err) {
        bool all_ok = own;
        for (size_t i = 0; i < workers_.size(); ++i) {
            std::string pe;
            const bool pok = workers_[i]->join(true, pe);
            if (!pok && all_ok) {
                err = "tensor parallel, GPU " + std::to_string(i + 1) + ": " + pe;
                all_ok = false;
            }
        }
        return all_ok;
    }

private:
    std::vector<std::unique_ptr<TpWorker>> workers_;
};

}  // namespace strata::core
