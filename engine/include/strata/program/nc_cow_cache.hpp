// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// NemoChonk runtime-COW retention: one checkpoint per conversation, same-slot strict-prefix reuse, and explicit
// per-device/host budgets.  This is deliberately not conv_cache.hpp's root-pinned prompt-checkpoint chain policy.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <utility>
#include <vector>

namespace strata::program::nc_cow_cache {

template <class Snapshot>
class Cache {
public:
    struct Entry {
        uint64_t conversation = 0;
        int slot = 0;
        std::vector<int32_t> ids;
        int64_t tokens = 0;
        std::vector<std::pair<int, size_t>> device_bytes;
        size_t host_bytes = 0;
        Snapshot snap;
    };
    struct Budgets {
        size_t max_entries = 0;
        std::vector<std::pair<int, size_t>> device_bytes;
        size_t host_bytes = 0;
    };

    Cache() = default;
    explicit Cache(Budgets budgets) : budgets_(std::move(budgets)) {}

    bool put(Entry&& entry, std::vector<Entry>* evicted = nullptr) {
        if (!valid(entry) || !within_budget(entry)) return false;
        for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            if (it->conversation != entry.conversation) continue;
            if (evicted != nullptr) evicted->push_back(std::move(*it));
            parked_.erase(it);
            break;
        }
        while (!parked_.empty() && !fits(entry)) {
            if (evicted != nullptr) evicted->push_back(std::move(parked_.back()));
            parked_.pop_back();
        }
        if (!fits(entry)) return false;
        parked_.push_front(std::move(entry));
        return true;
    }

    Entry* find(int slot, const std::vector<int32_t>& prompt) {
        auto best = parked_.end();
        for (auto it = parked_.begin(); it != parked_.end(); ++it) {
            if (!strict_prefix(*it, slot, prompt)) continue;
            if (best == parked_.end() || it->tokens > best->tokens) best = it;
        }
        if (best == parked_.end()) return nullptr;
        parked_.splice(parked_.begin(), parked_, best);
        return &parked_.front();
    }

    void clear(std::vector<Entry>* evicted = nullptr) {
        if (evicted != nullptr) {
            for (auto& entry : parked_) evicted->push_back(std::move(entry));
        }
        parked_.clear();
    }

    size_t size() const { return parked_.size(); }
    size_t host_bytes() const {
        size_t total = 0;
        for (const auto& entry : parked_) total += entry.host_bytes;
        return total;
    }
    size_t device_bytes(int dev) const {
        size_t total = 0;
        for (const auto& entry : parked_) total += entry_device_bytes(entry, dev);
        return total;
    }
    const std::list<Entry>& parked() const { return parked_; }

    static bool strict_prefix(const Entry& entry, int slot, const std::vector<int32_t>& prompt) {
        return entry.slot == slot && entry.tokens > 0 && entry.tokens == (int64_t) entry.ids.size() &&
               entry.tokens < (int64_t) prompt.size() &&
               std::equal(entry.ids.begin(), entry.ids.end(), prompt.begin());
    }

private:
    bool valid(const Entry& entry) const {
        return entry.conversation != 0 && entry.tokens > 0 && entry.tokens == (int64_t) entry.ids.size() &&
               !entry.device_bytes.empty();
    }
    bool known_device(int dev) const {
        return std::any_of(budgets_.device_bytes.begin(), budgets_.device_bytes.end(),
                           [dev](const auto& part) { return part.first == dev; });
    }
    static size_t entry_device_bytes(const Entry& entry, int dev) {
        size_t total = 0;
        for (const auto& part : entry.device_bytes)
            if (part.first == dev) total += part.second;
        return total;
    }
    bool within_budget(const Entry& entry) const {
        if (budgets_.max_entries == 0 || entry.host_bytes > budgets_.host_bytes) return false;
        for (const auto& part : entry.device_bytes)
            if (!known_device(part.first)) return false;
        for (const auto& budget : budgets_.device_bytes)
            if (entry_device_bytes(entry, budget.first) > budget.second) return false;
        return true;
    }
    bool fits(const Entry& incoming) const {
        if (parked_.size() + 1 > budgets_.max_entries || host_bytes() + incoming.host_bytes > budgets_.host_bytes)
            return false;
        for (const auto& part : incoming.device_bytes)
            if (!known_device(part.first)) return false;
        for (const auto& budget : budgets_.device_bytes)
            if (device_bytes(budget.first) + entry_device_bytes(incoming, budget.first) > budget.second) return false;
        return true;
    }

    Budgets budgets_;
    std::list<Entry> parked_;   // most recent first; the back is the next eviction victim
};

}  // namespace strata::program::nc_cow_cache
