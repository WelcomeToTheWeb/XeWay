// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/program/nc_cow_cache.hpp"

#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

namespace {
using strata::program::nc_cow_cache::Cache;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

using IntCache = Cache<int>;
IntCache::Entry entry(uint64_t conversation, int slot, std::vector<int32_t> ids, size_t d0 = 10, size_t d1 = 10,
                      size_t host = 10) {
    IntCache::Entry out;
    out.conversation = conversation;
    out.slot = slot;
    out.ids = std::move(ids);
    out.tokens = (int64_t) out.ids.size();
    out.device_bytes = {{0, d0}, {1, d1}};
    out.host_bytes = host;
    out.snap = (int) conversation;
    return out;
}
IntCache::Budgets budgets(size_t count, size_t d0, size_t d1, size_t host) {
    return {count, {{0, d0}, {1, d1}}, host};
}
}  // namespace

int main() {
    std::printf("nc_cow_cache_test\n");
    {
        IntCache cache(budgets(4, 1000, 1000, 1000));
        check(cache.put(entry(1, 0, {1, 2, 3})), "insert a same-slot checkpoint");
        check(cache.find(1, {1, 2, 3, 4}) == nullptr, "cross-slot prefix is rejected");
        check(cache.find(0, {1, 2, 3}) == nullptr, "a whole-prompt checkpoint is not a strict prefix");
        check(cache.find(0, {1, 2}) == nullptr, "a shorter prompt is rejected");
        check(cache.find(0, {1, 2, 4, 5}) == nullptr, "a divergent prompt is rejected");
        auto* found = cache.find(0, {1, 2, 3, 4});
        check(found != nullptr && found->tokens == 3, "a strict same-slot prefix is accepted");
        auto bad = entry(2, 0, {1, 2});
        bad.tokens = 1;
        check(!cache.put(std::move(bad)) && cache.size() == 1, "token-count mismatch publishes nothing");
        auto no_id = entry(0, 0, {1});
        check(!cache.put(std::move(no_id)) && cache.size() == 1, "a missing conversation id publishes nothing");
    }
    {
        IntCache cache(budgets(2, 1000, 1000, 1000));
        std::vector<IntCache::Entry> evicted;
        check(cache.put(entry(1, 0, {1}), &evicted) && cache.put(entry(2, 0, {1, 2}), &evicted),
              "insert two prefix depths");
        auto* longest = cache.find(0, {1, 2, 3});
        check(longest != nullptr && longest->conversation == 2, "the longest exact prefix wins");
        check(cache.put(entry(3, 0, {3}), &evicted) && evicted.size() == 1 && evicted[0].conversation == 1,
              "a mount advances LRU so the other entry is evicted");
        check(cache.put(entry(2, 0, {1, 2, 3}), &evicted) && evicted.size() == 2 &&
                  evicted[1].conversation == 2 && cache.size() == 2,
              "one newer checkpoint replaces its conversation without an unrelated eviction");
    }
    {
        IntCache cache(budgets(3, 25, 100, 1000));
        std::vector<IntCache::Entry> evicted;
        check(cache.put(entry(1, 0, {1}, 20, 90), &evicted), "device-budget first entry");
        check(cache.put(entry(2, 0, {2}, 20, 5), &evicted) && evicted.size() == 1 && evicted[0].conversation == 1,
              "one device over budget evicts oldest even when the other device fits");
        check(cache.device_bytes(0) == 20 && cache.device_bytes(1) == 5, "per-device usage is accounted independently");
        const size_t evictions = evicted.size();
        check(!cache.put(entry(3, 0, {3}, 26, 0), &evicted) && evicted.size() == evictions && cache.size() == 1,
              "an oversized entry does not evict an unrelated checkpoint");
        auto unknown = entry(4, 0, {4});
        unknown.device_bytes = {{2, 1}};
        check(!cache.put(std::move(unknown), &evicted) && evicted.size() == evictions && cache.size() == 1,
              "an unbudgeted device is refused without eviction");
    }
    {
        IntCache cache(budgets(2, 100, 100, 25));
        std::vector<IntCache::Entry> evicted;
        check(cache.put(entry(1, 0, {1}, 10, 10, 15), &evicted), "host-budget first entry");
        check(cache.put(entry(2, 0, {2}, 10, 10, 15), &evicted) && evicted.size() == 1 &&
                  evicted[0].conversation == 1 && cache.host_bytes() == 15,
              "host bytes have an independent LRU budget");
        check(!cache.put(entry(3, 0, {3}, 10, 10, 26), &evicted) && evicted.size() == 1 && cache.size() == 1,
              "an oversized host record does not evict");
        std::vector<IntCache::Entry> cleared;
        cache.clear(&cleared);
        check(cleared.size() == 1 && cache.size() == 0 && cache.host_bytes() == 0 && cache.device_bytes(0) == 0,
              "invalidation clears entries and all accounting");
    }
    {
        int frees = 0;
        Cache<std::shared_ptr<int>> cache({1, {{0, 100}, {1, 100}}, 100});
        auto live = std::shared_ptr<int>(new int(7), [&frees](int* p) {
            ++frees;
            delete p;
        });
        Cache<std::shared_ptr<int>>::Entry first;
        first.conversation = 1;
        first.ids = {1};
        first.tokens = 1;
        first.device_bytes = {{0, 10}, {1, 10}};
        first.host_bytes = 1;
        first.snap = live;
        check(cache.put(std::move(first)), "shared-owner first entry");
        Cache<std::shared_ptr<int>>::Entry second;
        second.conversation = 2;
        second.ids = {2};
        second.tokens = 1;
        second.device_bytes = {{0, 10}, {1, 10}};
        second.host_bytes = 1;
        check(cache.put(std::move(second)) && frees == 0 && live.use_count() == 1,
              "eviction defers destruction while a live owner shares the snapshot");
        live.reset();
        check(frees == 1, "the final owner releases the snapshot exactly once");
    }
    std::printf(failures ? "FAIL\n" : "PASS\n");
    return failures ? 1 : 0;
}
