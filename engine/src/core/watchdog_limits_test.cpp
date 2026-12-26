// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
// src/core/watchdog_limits_test.cpp - the serve watchdog's limits parse (#6861: negative "elapsed" seconds from atoi of
// an out-of-range value), and the launch ring's host-testable level-1 aggregate (XESTRATA_LAUNCH_SUMMARY): the disabled
// dump's exact format, the enabled summary, non-byte accounting, the exchange-ordered gap's label, a racing writer with
// a dumping reader, a torn slot, the disabled cost, and (Linux) the SIGUSR2 delivery matrix and the exit block in
// forked children.
#include "strata/core/watchdog_limits.hpp"

#include "strata/core/watchdog.hpp"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <ctime>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

namespace {

using namespace strata::core;

const char* const kDumpGolden =
    "  recent GPU launches (last 3 of 3 total, oldest first):\n"
    "    #1 [-? ms] dev=0 name-a layer=-1 rows=4\n"
    "    #2 [-? ms] dev=1 name-b layer=2 rows=8 grid=(4,2,1) local=(32,1,1)\n"
    "    #3 [-? ms] dev=0 name-c layer=-1 rows=0\n";

std::string slurp(std::FILE* f) {
    std::fflush(f);
    std::fseek(f, 0, SEEK_SET);
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    return s;
}

std::string capture_summary(bool full) {
    std::FILE* f = std::tmpfile();
    if (f == nullptr) return {};
    launch_ring_summary(f, full);
    const std::string s = slurp(f);
    std::fclose(f);
    return s;
}

std::string capture_dump(size_t max_entries) {
    std::FILE* f = std::tmpfile();
    if (f == nullptr) return {};
    dump_launch_ring(f, max_entries);
    const std::string s = slurp(f);
    std::fclose(f);
    return s;
}

size_t count_of(const std::string& s, const char* needle) {
    size_t n = 0, pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += std::strlen(needle);
    }
    return n;
}

bool read_text_file(const char* path, std::string& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return false;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

/// The ring readers' protocol, checked in the source the binary was compiled against (the path ctest passes).  A
/// concurrent writer cannot be interleaved deterministically from a test, so this is the deterministic control for the
/// post-read sequence check: the summary's win64 loop must load seq, read ts, load seq again and require equality
/// before using ts or advancing prev_ts, and dump_launch_ring/last_gpu_launch must keep their post-read checks.
void test_summary_protocol(const char* header_path) {
    if (header_path == nullptr) {
        std::printf("watchdog_limits_test: no header path: the ring-protocol source check is skipped\n");
        return;
    }
    std::string src;
    if (!read_text_file(header_path, src)) {
        std::printf("watchdog_limits_test: cannot read %s for the ring-protocol check\n", header_path);
        ++fails;
        return;
    }
    const size_t start = src.find("int64_t prev_ts = 0, win_gap = 0;");
    const size_t end = start == std::string::npos ? std::string::npos : src.find("const int64_t silent =", start);
    CHECK(start != std::string::npos && end != std::string::npos && end > start);
    if (start != std::string::npos && end != std::string::npos && end > start) {
        const std::string loop = src.substr(start, end - start);
        const size_t seq1 = loop.find("slot.seq.load(std::memory_order_acquire)");
        const size_t ts = loop.find("slot.ts_ms");
        const size_t seq2 = seq1 == std::string::npos
                                ? std::string::npos
                                : loop.find("slot.seq.load(std::memory_order_acquire)", seq1 + 1);
        const size_t check = loop.find("if (slot.seq.load(std::memory_order_acquire) != v1) continue;");
        const size_t use = loop.find("prev_ts = ts;");
        CHECK(loop.find("const uint64_t v1 = slot.seq.load(std::memory_order_acquire);") != std::string::npos);
        CHECK(loop.find("if (v1 != s * 2) continue;") != std::string::npos);
        CHECK(ts != std::string::npos);
        CHECK(seq2 != std::string::npos);   // the post-read check's second load
        CHECK(check != std::string::npos);
        CHECK(use != std::string::npos);
        CHECK(seq1 < ts && ts < seq2 && check < use);
        CHECK(loop.find("const int64_t ts = slot.ts_ms;") != std::string::npos);
    }
    CHECK(count_of(src, "if (slot.seq.load(std::memory_order_acquire) != v1) continue;") == 2);   // dump + summary
    CHECK(count_of(src, "const uint64_t s2 = slot.seq.load(std::memory_order_acquire);") == 1);
    CHECK(src.find("if (s1 == s2) return e;") != std::string::npos);
}

/// The age is the dump's only time-varying token ("[-12 ms]"); fold it to "[-? ms]" so the rest can be compared byte
/// for byte with a frozen sample.
std::string normalize_ages(std::string s) {
    const std::string tail = " ms]";
    size_t pos = 0;
    while ((pos = s.find(tail, pos)) != std::string::npos) {
        size_t a = pos;
        while (a > 0 && s[a - 1] >= '0' && s[a - 1] <= '9') --a;
        if (a < pos && a > 0 && s[a - 1] == '-') {
            s.replace(a, pos - a, "?");
            pos = a + 1;
        } else {
            pos += tail.size();
        }
    }
    return s;
}

void reset_ring() {
    detail::g_launch_level.store(0, std::memory_order_relaxed);
    detail::g_launch_seq.store(0, std::memory_order_relaxed);
    for (auto& slot : detail::g_launch_ring) {
        slot.seq.store(0, std::memory_order_relaxed);
        slot.ts_ms = 0;
        slot.name = nullptr;
        slot.g0 = slot.g1 = slot.g2 = slot.l0 = slot.l1 = slot.l2 = 0;
        slot.layer = -1;
        slot.rows = -1;
        slot.device = 0;
    }
    detail::LaunchRingAggregate& a = detail::g_launch_agg;
    a.last_ts.store(0, std::memory_order_relaxed);
    a.min_ts.store(INT64_MAX, std::memory_order_relaxed);
    a.max_ts.store(0, std::memory_order_relaxed);
    a.max_gap_ms.store(0, std::memory_order_relaxed);
    for (auto& b : a.size_bucket) b.store(0, std::memory_order_relaxed);
    for (auto& d : a.per_device) d.store(0, std::memory_order_relaxed);
    a.other_devices.store(0, std::memory_order_relaxed);
    for (auto& st : a.names) {
        st.name.store(nullptr, std::memory_order_relaxed);
        st.count.store(0, std::memory_order_relaxed);
        st.nonbyte.store(0, std::memory_order_relaxed);
        st.bytes.store(0, std::memory_order_relaxed);
        st.min_b.store(UINT32_MAX, std::memory_order_relaxed);
        st.max_b.store(0, std::memory_order_relaxed);
        st.devices.store(0, std::memory_order_relaxed);
    }
    a.other_count.store(0, std::memory_order_relaxed);
    a.other_nonbyte.store(0, std::memory_order_relaxed);
    a.other_bytes.store(0, std::memory_order_relaxed);
    a.other_min_b.store(UINT32_MAX, std::memory_order_relaxed);
    a.other_max_b.store(0, std::memory_order_relaxed);
    a.other_name_devices.store(0, std::memory_order_relaxed);
    a.nonbyte_count.store(0, std::memory_order_relaxed);
    a.bytes_total.store(0, std::memory_order_relaxed);
    a.notified.store(0, std::memory_order_relaxed);
    detail::g_print_last_ms.store(0, std::memory_order_relaxed);
    detail::g_print_last_records.store(0, std::memory_order_relaxed);
    detail::g_next_summary_ms.store(0, std::memory_order_relaxed);
}

void record_three() {
    record_gpu_launch("name-a", -1, 4, 0, 0, 0, 0, 0, 0, 0);
    record_gpu_launch("name-b", 2, 8, 4, 2, 1, 32, 1, 1, 1);
    record_gpu_launch("name-c", -1, 0, 0, 0, 0, 0, 0, 0, 0);
}

void test_level_text() {
    using detail::launch_ring_parse_level;
    CHECK(launch_ring_parse_level(nullptr) == 0);
    CHECK(launch_ring_parse_level("") == 0);
    CHECK(launch_ring_parse_level("0") == 0);
    CHECK(launch_ring_parse_level("1") == 1);
    CHECK(launch_ring_parse_level("2") == 1);   // levels 2 and 3 are not implemented and select level 1
    CHECK(launch_ring_parse_level("3") == 1);
    CHECK(launch_ring_parse_level("-1") == 0);
    CHECK(launch_ring_parse_level("abc") == 0);
    CHECK(launch_ring_parse_level("1x") == 0);
#if defined(_WIN32)
    _putenv_s("XESTRATA_LAUNCH_SUMMARY", "");
#else
    unsetenv("XESTRATA_LAUNCH_SUMMARY");
    unsetenv("STRATA_LAUNCH_SUMMARY");
#endif
    detail::g_launch_level.store(-1, std::memory_order_relaxed);
    CHECK(detail::launch_ring_level() == 0);
#if defined(_WIN32)
    _putenv_s("XESTRATA_LAUNCH_SUMMARY", "1");
#else
    setenv("XESTRATA_LAUNCH_SUMMARY", "1", 1);
#endif
    detail::g_launch_level.store(-1, std::memory_order_relaxed);
    CHECK(detail::launch_ring_level() == 1);
#if defined(_WIN32)
    _putenv_s("XESTRATA_LAUNCH_SUMMARY", "");
#else
    unsetenv("XESTRATA_LAUNCH_SUMMARY");
#endif
    detail::g_launch_level.store(0, std::memory_order_relaxed);
}

void test_disabled_format() {
    reset_ring();
    record_three();
    CHECK(capture_summary(true).empty());   // level 0 prints no summary at all
    CHECK(normalize_ages(capture_dump(64)) == kDumpGolden);
    for (const auto& st : detail::g_launch_agg.names) CHECK(st.name.load() == nullptr);
    for (const auto& b : detail::g_launch_agg.size_bucket) CHECK(b.load() == 0);
    for (const auto& d : detail::g_launch_agg.per_device) CHECK(d.load() == 0);
    CHECK(detail::g_launch_agg.other_count.load() == 0);
    CHECK(detail::g_launch_agg.max_ts.load() == 0);
    CHECK(detail::g_launch_agg.bytes_total.load() == 0);
}

void test_enabled_summary() {
    reset_ring();
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    record_gpu_launch("slot fill", -1, 1 << 20, 0, 0, 0, 0, 0, 0, 0, 1u << 20);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    record_gpu_launch("slot restore", -1, 4 << 20, 0, 0, 0, 0, 0, 0, 1, 4u << 20);
    record_gpu_launch("slot fill", -1, 1 << 20, 0, 0, 0, 0, 0, 0, 0, 1u << 20);
    const std::string s = capture_summary(true);
    CHECK(s.starts_with("xestrata launch-ring: records=3 nonbyte=0 bytes=6291456"));
    CHECK(s.find("seq=1..3") != std::string::npos);
    CHECK(s.find("dev={0:2,1:1}") != std::string::npos);
    CHECK(s.find("overwritten=0") != std::string::npos);
    CHECK(s.find("(exch)/") != std::string::npos);
    CHECK(s.find("(win64)") != std::string::npos);
    CHECK(s.find("signals=0") != std::string::npos);
    CHECK(s.find("by name: \"slot fill\" n=2 nonbyte=0 bytes=2097152 avg=1.00MiB min=1.00MiB max=1.00MiB dev=0x1") !=
          std::string::npos);
    CHECK(s.find("by name: \"slot restore\" n=1 nonbyte=0 bytes=4194304 avg=4.00MiB min=4.00MiB max=4.00MiB dev=0x2") !=
          std::string::npos);
    CHECK(s.find("by size (bytes): 2^20=2 2^22=1") != std::string::npos);
    const size_t p_records = s.find("records=");
    const size_t p_seq = s.find(" seq=");
    const size_t p_dev = s.find(" dev={");
    const size_t p_over = s.find(" overwritten=");
    CHECK(p_records != std::string::npos && p_seq != std::string::npos && p_dev != std::string::npos &&
          p_over != std::string::npos);
    CHECK(p_records < p_seq && p_seq < p_dev && p_dev < p_over);
    long long exch_gap = -1, win_gap = -1;
    const size_t p_gap = s.find("gap_max=");
    if (p_gap != std::string::npos)
        std::sscanf(s.c_str() + p_gap, "gap_max=%lldms(exch)/%lldms(win64)", &exch_gap, &win_gap);
    CHECK(win_gap >= 45);        // the 50 ms sleep between the first two records, in the slot-ordered window
    CHECK(exch_gap == win_gap);  // one thread: the exchange order is the timestamp order here
    const std::string compact = capture_summary(false);
    CHECK(compact.find("by name:") == std::string::npos);
    CHECK(compact.find("by size (bytes):") == std::string::npos);
    CHECK(compact.find("records=3") != std::string::npos);
}

void test_nonbyte_accounting() {
    reset_ring();
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    record_gpu_launch("slot fill", -1, 1 << 20, 0, 0, 0, 0, 0, 0, 0, 1u << 20);
    record_gpu_launch("slot restore", -1, 4 << 20, 0, 0, 0, 0, 0, 0, 1, 4u << 20);
    record_gpu_launch("graph launch", -1, 64, 64, 1, 1, 32, 1, 1, 0);   // rows only: no byte size
    const std::string s = capture_summary(true);
    CHECK(s.starts_with("xestrata launch-ring: records=3 nonbyte=1 bytes=5242880"));
    CHECK(s.find("by name: \"graph launch\" n=1 nonbyte=1 bytes=0 avg=- min=- max=- dev=0x1") !=
          std::string::npos);
    CHECK(s.find("by size (bytes): 2^20=1 2^22=1") != std::string::npos);
    CHECK(s.find("2^6=") == std::string::npos);   // the 64-row graph launch is not a 64-byte record
    CHECK(detail::g_launch_agg.bytes_total.load() == 5242880);
    CHECK(detail::g_launch_agg.nonbyte_count.load() == 1);
    CHECK(detail::g_launch_agg.per_device[0].load() == 2);   // every submission stays visible in the device split
}

void test_gap_ordering() {
    reset_ring();
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    record_gpu_launch("order", -1, 4096, 0, 0, 0, 0, 0, 0, 0, 4096);   // a head: the summary needs a non-empty ring
    const int64_t t = progress_now_ms();
    detail::LaunchRingAggregate& a = detail::g_launch_agg;
    a.last_ts.store(t, std::memory_order_relaxed);
    a.min_ts.store(t, std::memory_order_relaxed);
    a.max_ts.store(t, std::memory_order_relaxed);
    a.max_gap_ms.store(0, std::memory_order_relaxed);
    detail::launch_ring_count("order", 1u << 20, 0, t - 1000);   // an exchange that sees the later timestamp first
    std::string s = capture_summary(true);
    CHECK(s.find("gap_max=0ms(exch)") != std::string::npos);   // it cannot claim a 1000 ms gap it did not order
    const size_t p_silent = s.find("silent=");
    long long silent = -1;
    if (p_silent != std::string::npos) std::sscanf(s.c_str() + p_silent, "silent=%lldms", &silent);
    CHECK(silent >= 0 && silent < 500);   // exact: now - the newest timestamp (not now - the last exchange)
    const int64_t t2 = progress_now_ms() + 2000;
    a.last_ts.store(t2, std::memory_order_relaxed);
    a.min_ts.store(t2, std::memory_order_relaxed);
    a.max_ts.store(t2, std::memory_order_relaxed);
    a.max_gap_ms.store(0, std::memory_order_relaxed);
    detail::launch_ring_count("order", 1u << 20, 0, t2 + 40);   // ordered: the exchange sees the true predecessor
    s = capture_summary(true);
    CHECK(s.find("gap_max=40ms(exch)") != std::string::npos);
}

void test_race() {
    reset_ring();
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    constexpr int kThreads = 8, kPer = 25000;
    std::atomic<bool> stop{false};
    std::mutex seen_mu;
    std::condition_variable seen_cv;
    bool seen = false;
    std::string reader_bad;
    std::string summary_bad;
    bool summary_seen = false;
    std::thread summary_reader([&] {
        int summaries = 0;
        uint64_t last_records = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const std::string text = capture_summary(false);
            if (text.empty()) continue;   // the ring was still empty: legal, not a parse error
            unsigned long long records = 0;
            if (std::sscanf(text.c_str(), "xestrata launch-ring: records=%llu", &records) != 1) {
                summary_bad = "an unparsable summary header";
                break;
            }
            const size_t p = text.find("gap_max=");
            long long exch = -1, win = -1, silent = -1;
            unsigned long long signals = 0;
            if (p == std::string::npos ||
                std::sscanf(text.c_str() + p, "gap_max=%lldms(exch)/%lldms(win64) silent=%lldms signals=%llu",
                            &exch, &win, &silent, &signals) != 4) {
                summary_bad = "an unparsable gap line";
                break;
            }
            if (win < 0 || win > 60000) {
                summary_bad = "win64 outside the 60 s guard";
                break;
            }
            if (silent < 0 || silent > 60000) {
                summary_bad = "silent outside the 60 s guard";
                break;
            }
            if (records < last_records) {
                summary_bad = "records went backwards";
                break;
            }
            last_records = records;
            ++summaries;
            std::lock_guard<std::mutex> lock(seen_mu);
            if (!summary_seen) {
                summary_seen = true;
                seen_cv.notify_one();
            }
        }
        if (summaries == 0 && summary_bad.empty()) summary_bad = "the summary reader never printed a block";
    });
    std::thread reader([&] {
        int dumps = 0, entries = 0;
        while (!stop.load(std::memory_order_relaxed)) {   // the main thread stops it after >= 1 entry was seen
            const std::string text = capture_dump(64);
            if (text.empty()) {   // the ring was still empty: a legal dump, not a parse error
                ++dumps;
                continue;
            }
            size_t cap = 0;
            unsigned long long total = 0;
            if (std::sscanf(text.c_str(), "  recent GPU launches (last %zu of %llu total", &cap, &total) != 2) {
                reader_bad = "an unparsable dump header";
                break;
            }
            const unsigned long long first = total > cap ? total - cap + 1 : 1;
            uint64_t prev = 0;
            size_t pos = 0;
            while ((pos = text.find("    #", pos)) != std::string::npos) {
                unsigned long long seq = 0;
                if (std::sscanf(text.c_str() + pos, "    #%llu", &seq) != 1) {
                    reader_bad = "an unparsable entry";
                    break;
                }
                if (seq < first || seq > total) reader_bad = "an entry outside the header's window";
                if (seq == 0 || (prev != 0 && seq <= prev)) reader_bad = "a dump repeated or reordered a seq";
                prev = seq;
                ++entries;
                pos += 5;
            }
            if (entries != 0) {
                std::lock_guard<std::mutex> lock(seen_mu);
                if (!seen) {
                    seen = true;
                    seen_cv.notify_one();
                }
            }
            ++dumps;
        }
        if (dumps == 0 || entries == 0) {
            if (reader_bad.empty()) reader_bad = "the reader never saw an entry";
            reader_bad += " (dumps=" + std::to_string(dumps) + " entries=" + std::to_string(entries) + ")";
        }
    });
    std::vector<std::thread> writers;
    for (int t = 0; t < kThreads; ++t)
        writers.emplace_back([t] {
            const char* name = (t % 2 == 0) ? "race a" : "race b";
            for (int i = 0; i < kPer; ++i) record_gpu_launch(name, -1, 4096, 0, 0, 0, 0, 0, 0, t % 2, 4096);
        });
    for (auto& w : writers) w.join();
    {
        std::unique_lock<std::mutex> lock(seen_mu);
        seen_cv.wait_for(lock, std::chrono::seconds(20), [&] { return seen; });               // a cap, not coordination
        seen_cv.wait_for(lock, std::chrono::seconds(20), [&] { return summary_seen; });      // ditto
    }
    stop.store(true, std::memory_order_relaxed);
    reader.join();
    summary_reader.join();
    if (!reader_bad.empty()) std::printf("watchdog_limits_test: race reader: %s\n", reader_bad.c_str());
    if (!summary_bad.empty())
        std::printf("watchdog_limits_test: race summary reader: %s\n", summary_bad.c_str());
    CHECK(reader_bad.empty());
    CHECK(summary_bad.empty());
    CHECK(detail::g_launch_seq.load() == static_cast<uint64_t>(kThreads) * kPer);
    uint64_t by_name = 0, by_device = 0, by_size = 0;
    for (const auto& st : detail::g_launch_agg.names) by_name += st.count.load();
    by_name += detail::g_launch_agg.other_count.load();
    for (const auto& d : detail::g_launch_agg.per_device) by_device += d.load();
    by_device += detail::g_launch_agg.other_devices.load();
    for (const auto& b : detail::g_launch_agg.size_bucket) by_size += b.load();
    CHECK(by_name == static_cast<uint64_t>(kThreads) * kPer);
    CHECK(by_device == static_cast<uint64_t>(kThreads) * kPer);
    CHECK(by_size == static_cast<uint64_t>(kThreads) * kPer);
    CHECK(detail::g_launch_agg.nonbyte_count.load() == 0);
    CHECK(detail::g_launch_agg.bytes_total.load() == static_cast<uint64_t>(kThreads) * kPer * 4096);
}

void test_torn_slot() {
    reset_ring();
    record_three();
    detail::LaunchRingSlot& torn = detail::g_launch_ring[1];   // seq 2
    torn.seq.store(2 * 2 - 1, std::memory_order_release);      // odd: an in-progress write
    torn.name = nullptr;
    torn.rows = -999;
    const std::string skipped = normalize_ages(capture_dump(64));
    CHECK(skipped.find("last 3 of 3 total") != std::string::npos);
    CHECK(skipped.find("#2 ") == std::string::npos);
    CHECK(skipped.find("#1 ") != std::string::npos);
    CHECK(skipped.find("#3 ") != std::string::npos);
    torn.name = "name-b";
    torn.layer = 2;
    torn.rows = 8;
    torn.seq.store(2 * 2, std::memory_order_release);          // committed again: the slot prints
    CHECK(normalize_ages(capture_dump(64)) == kDumpGolden);
    // The summary's win64 scan must skip a torn slot too: with #2 odd and its timestamp wild, the only adjacent
    // retained pair is #1 -> #3.
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    detail::g_launch_ring[0].ts_ms = 1000;
    detail::g_launch_ring[1].ts_ms = 5000000;
    detail::g_launch_ring[2].ts_ms = 1020;
    torn.seq.store(2 * 2 - 1, std::memory_order_release);
    const std::string torn_summary = capture_summary(true);
    long long win = -1;
    const size_t p_win = torn_summary.find("gap_max=");
    if (p_win != std::string::npos) {
        long long exch = -1, silent = -1;
        unsigned long long signals = 0;
        std::sscanf(torn_summary.c_str() + p_win,
                    "gap_max=%lldms(exch)/%lldms(win64) silent=%lldms signals=%llu", &exch, &win, &silent,
                    &signals);
    }
    CHECK(win == 20);
    torn.seq.store(2 * 2, std::memory_order_release);
}

void test_disabled_cost() {
    constexpr int kRecords = 200000;
    reset_ring();
    const auto t_off = std::chrono::steady_clock::now();
    for (int i = 0; i < kRecords; ++i) record_gpu_launch("cost", -1, 4096, 0, 0, 0, 0, 0, 0, 0, 4096);
    const double off_ns =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t_off).count() / kRecords;
    CHECK(detail::g_launch_seq.load() == static_cast<uint64_t>(kRecords));
    for (const auto& st : detail::g_launch_agg.names) CHECK(st.name.load() == nullptr);
    for (const auto& b : detail::g_launch_agg.size_bucket) CHECK(b.load() == 0);
    for (const auto& d : detail::g_launch_agg.per_device) CHECK(d.load() == 0);
    CHECK(detail::g_launch_agg.nonbyte_count.load() == 0);
    CHECK(detail::g_launch_agg.bytes_total.load() == 0);
    reset_ring();
    detail::g_launch_level.store(1, std::memory_order_relaxed);
    const auto t_on = std::chrono::steady_clock::now();
    for (int i = 0; i < kRecords; ++i) record_gpu_launch("cost", -1, 4096, 0, 0, 0, 0, 0, 0, 0, 4096);
    const double on_ns =
        std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t_on).count() / kRecords;
    CHECK(detail::g_launch_seq.load() == static_cast<uint64_t>(kRecords));
    uint64_t by_name = 0;
    for (const auto& st : detail::g_launch_agg.names) by_name += st.count.load();
    CHECK(by_name == static_cast<uint64_t>(kRecords));
    // Reported, not bounded: a host timing varies with load; the assertions above are the deterministic cost facts.
    std::printf("watchdog_limits_test: launch ring %.1f ns/record off, %.1f ns/record level 1\n", off_ns, on_ns);
}

#if defined(__linux__)

/// Read from `fd` until EOF, a 20 s cap, or (when `stop_marker` is given) the marker has been seen.  The cap is a test
/// timeout, not synchronization: the child and parent coordinate only through the pipes.
std::string read_fd_until(int fd, const char* stop_marker, bool& timed_out) {
    std::string out;
    timed_out = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (;;) {
        if (stop_marker != nullptr && out.find(stop_marker) != std::string::npos) return out;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                              deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) {
            timed_out = true;
            return out;
        }
        struct pollfd pfd = {fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(left));
        if (pr < 0) {
            if (errno == EINTR) continue;
            timed_out = true;
            return out;
        }
        if (pr == 0) {
            timed_out = true;
            return out;
        }
        char buf[4096];
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        out.append(buf, static_cast<size_t>(n));
    }
    return out;
}

/// Wait in the child until `pred` holds.  A busy yield loop, not a sleep: the condition is an event the child itself
/// causes (a tick ran, a counter advanced), and the 10 s cap only turns a wedged child into a non-zero exit instead of a
/// hung suite.
template <typename Pred>
void child_wait_until(Pred pred) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > deadline) std::_Exit(22);
        std::this_thread::yield();
    }
}

/// The forked child's side.  A fresh process (exec), so the level is -1 and nothing is armed on entry; `mode` chooses
/// which thread receives exactly one SIGUSR2 (or the two separated/coalesced deliveries) and how the tick is driven.
[[noreturn]] void signal_child(const char* mode, int ctl_fd) {
    // exec preserves the signal mask: start from an empty one so no earlier test's mask leaks in.
    sigset_t empty;
    sigemptyset(&empty);
    ::pthread_sigmask(SIG_SETMASK, &empty, nullptr);
    ::setenv("XESTRATA_LAUNCH_SUMMARY", "1", 1);
    ::setenv("XESTRATA_LAUNCH_SUMMARY_S", "604800", 1);   // no periodic block during the matrix
    const std::string m(mode);
    std::thread pre;
    if (m == "preexisting") pre = std::thread([] { for (;;) ::pause(); });   // made BEFORE enablement
    detail::g_launch_level.store(-1, std::memory_order_relaxed);
    if (detail::launch_ring_level() != 1) std::_Exit(20);
    record_gpu_launch("signal test", -1, 1 << 20, 0, 0, 0, 0, 0, 0, 0, 1u << 20);
    if (m == "exit") {
        std::fflush(stderr);
        std::exit(0);   // a normal exit: the atexit block must print exactly once
    }
    const bool block_self = (m == "kill_all" || m == "coalesce");
    if (block_self) {
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR2);
        ::pthread_sigmask(SIG_BLOCK, &set, nullptr);   // a deliberately blocked thread, as a wedged worker
    }
    const pthread_t self = ::pthread_self();
    std::atomic<bool> stop{false};
    std::atomic<int> ticks{0};
    // "coincide" drives one tick from this thread; every other mode runs a watchdog-like tick thread.
    std::thread tick;
    if (m != "coincide") {
        tick = std::thread([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                launch_ring_tick();
                const int n = ticks.fetch_add(1, std::memory_order_relaxed) + 1;
                if (n != 1) continue;
                if (m == "enabling") ::pthread_kill(self, SIGUSR2);                     // the enabling thread
                else if (m == "watchdog") ::pthread_kill(::pthread_self(), SIGUSR2);    // itself, now blocked
            }
        });
        child_wait_until([&] { return ticks.load(std::memory_order_relaxed) >= 1; });
    }
    if (m == "coincide") {
        // A due periodic deadline and a drained signal in the same tick must print the full block only.
        detail::g_next_summary_ms.store(progress_now_ms() - 1, std::memory_order_relaxed);
        ::pthread_kill(self, SIGUSR2);
        struct pollfd pfd = {detail::g_signal_pipe_read, POLLIN, 0};
        int pr = -1;
        do {
            pr = ::poll(&pfd, 1, 10000);   // a failure cap: the handler's byte is the real signal
        } while (pr < 0 && errno == EINTR);
        if (pr <= 0) std::_Exit(24);
        launch_ring_tick();   // drains the byte and reaches the due deadline in the same tick
        std::fflush(stderr);
        std::_Exit(0);        // no exit block: this mode proves the tick prints once
    }
    if (m == "preexisting") {
        ::pthread_kill(pre.native_handle(), SIGUSR2);   // a thread created before enablement, unblocked
    } else if (m == "worker") {
        std::thread worker([] { for (;;) ::pause(); });   // made AFTER enablement: inherits the unblocked mask
        ::pthread_kill(worker.native_handle(), SIGUSR2);
        worker.detach();
    } else if (m == "kill_mixed" || m == "kill_all") {
        ::kill(::getpid(), SIGUSR2);   // mixed masks: an unblocked thread; all blocked: the signalfd
    } else if (m == "two") {
        ::pthread_kill(self, SIGUSR2);
        child_wait_until([&] { return detail::g_launch_agg.notified.load(std::memory_order_relaxed) >= 1; });
        ::pthread_kill(self, SIGUSR2);
        child_wait_until([&] { return detail::g_launch_agg.notified.load(std::memory_order_relaxed) >= 2; });
    } else if (m == "coalesce") {
        ::pthread_kill(self, SIGUSR2);
        ::pthread_kill(self, SIGUSR2);   // both pending on the blocked thread: standard signals coalesce
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR2);
        ::pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
        child_wait_until([&] { return detail::g_launch_agg.notified.load(std::memory_order_relaxed) >= 1; });
    } else if (m != "enabling" && m != "watchdog") {
        std::_Exit(25);   // an unknown mode
    }
    char c = 0;
    while (::read(ctl_fd, &c, 1) < 0 && errno == EINTR) {
    }
    if (c != 1) std::_Exit(21);
    stop.store(true, std::memory_order_relaxed);
    tick.join();
    std::fflush(stderr);
    std::_Exit(0);   // no exit block: these modes prove the signal block only
}

/// Run one child and return its stderr; for the interactive modes the parent releases the child only after a full block
/// was seen on the pipe, so no sleep decides anything.  "exit" and "coincide" end on their own.
bool run_signal_child(const char* mode, std::string& out, int& status) {
    int outp[2] = {-1, -1}, ctl[2] = {-1, -1};
    if (::pipe2(outp, O_CLOEXEC) != 0) return false;
    if (::pipe2(ctl, O_CLOEXEC) != 0) {
        ::close(outp[0]);
        ::close(outp[1]);
        return false;
    }
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(outp[1], 2);
        ::dup2(ctl[0], 3);
        ::close(outp[0]);
        ::close(outp[1]);
        ::close(ctl[0]);
        ::close(ctl[1]);
        ::execl("/proc/self/exe", "watchdog_limits_test", "--signal-child", mode, "3", static_cast<char*>(nullptr));
        std::_Exit(127);
    }
    ::close(outp[1]);
    ::close(ctl[0]);
    if (pid < 0) {
        ::close(outp[0]);
        ::close(ctl[1]);
        return false;
    }
    const bool interactive = std::strcmp(mode, "exit") != 0 && std::strcmp(mode, "coincide") != 0;
    bool timed_out = false;
    out = read_fd_until(outp[0], interactive ? "by size (bytes):" : nullptr, timed_out);
    if (interactive && !timed_out) {
        // A child that exits before the release (a mutation's failure mode) leaves no reader: block SIGPIPE around the
        // write and consume it, so the harness reports the child's status instead of dying on the pipe.
        const char go = 1;
        sigset_t block, old;
        sigemptyset(&block);
        sigaddset(&block, SIGPIPE);
        ::pthread_sigmask(SIG_BLOCK, &block, &old);
        const ssize_t ignored = ::write(ctl[1], &go, 1);
        if (ignored < 0 && errno == EPIPE) {
            struct timespec zero = {};
            while (::sigtimedwait(&block, nullptr, &zero) < 0 && errno == EINTR) {
            }
        }
        ::pthread_sigmask(SIG_SETMASK, &old, nullptr);
        out += read_fd_until(outp[0], nullptr, timed_out);
    }
    ::close(outp[0]);
    ::close(ctl[1]);
    if (timed_out) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
        return false;
    }
    ::waitpid(pid, &status, 0);
    return true;
}

/// One row of the delivery matrix: exactly `want_blocks` full blocks (each with its per-name lines), exact records and
/// bytes, `want_signals` when given, and a child that exited on its own with status 0.
void run_matrix_case(const char* mode, size_t want_blocks, size_t want_signals) {
    std::string out;
    int status = -1;
    const bool ran = run_signal_child(mode, out, status);
    if (!ran) std::printf("watchdog_limits_test: %s did not finish\n", mode);
    CHECK(ran);
    const size_t blocks = count_of(out, "xestrata launch-ring:");
    if (blocks != want_blocks)
        std::printf("watchdog_limits_test: %s printed %zu blocks, want %zu\n", mode, blocks, want_blocks);
    CHECK(blocks == want_blocks);
    CHECK(count_of(out, "by size (bytes):") == want_blocks);   // every block is the full one
    CHECK(out.find("records=1 nonbyte=0 bytes=1048576") != std::string::npos);
    if (want_signals != 0)
        CHECK(out.find("signals=" + std::to_string(want_signals)) != std::string::npos);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

void test_signal_matrix() {
    run_matrix_case("preexisting", 1, 1);   // a thread made before enablement
    run_matrix_case("worker", 1, 1);        // a later worker, unblocked after the F1 fix
    run_matrix_case("enabling", 1, 1);      // the thread that enabled, signalled from outside
    run_matrix_case("watchdog", 1, 1);      // the tick thread, through its own signalfd
    run_matrix_case("kill_mixed", 1, 1);    // process-directed, one thread blocked and one not
    run_matrix_case("kill_all", 1, 1);      // process-directed, every thread blocked (shared pending)
    run_matrix_case("two", 2, 2);           // two separated deliveries: two blocks, two counts
    run_matrix_case("coalesce", 1, 1);      // two pending deliveries coalesce (documented standard-signal rule)
    run_matrix_case("coincide", 1, 1);      // a due deadline and a drained signal in one tick: full block only
    run_matrix_case("exit", 1, 0);          // normal exit: the atexit block, exactly once
}

#endif  // __linux__

}  // namespace

int main(int argc, char** argv) {
#if defined(__linux__)
    if (argc == 4 && std::strcmp(argv[1], "--signal-child") == 0)
        signal_child(argv[2], std::atoi(argv[3]));
#endif
    const char* header_path = nullptr;
    if (argc >= 2 && std::strcmp(argv[1], "--signal-child") != 0) header_path = argv[1];
    using strata::core::watchdog_seconds;
    bool bad = true;
    CHECK(watchdog_seconds(nullptr, 60, &bad) == 60 && !bad);
    CHECK(watchdog_seconds("", 60, &bad) == 60 && !bad);
    CHECK(watchdog_seconds("0", 60, &bad) == 0 && !bad);              // 0 = off, as documented
    CHECK(watchdog_seconds("180", 60, &bad) == 180 && !bad);
    CHECK(watchdog_seconds("604800", 60, &bad) == 604800 && !bad);    // a week: the largest accepted
    // the values atoi turned into garbage or negatives
    CHECK(watchdog_seconds("3099937436", 60, &bad) == 60 && bad);     // past int: atoi gave -1195029860 on the reporter's engine
    CHECK(watchdog_seconds("2387171783", 60, &bad) == 60 && bad);     // -1907795513
    CHECK(watchdog_seconds("99999999999999999999", 60, &bad) == 60 && bad);
    CHECK(watchdog_seconds("-5", 60, &bad) == 60 && bad);
    CHECK(watchdog_seconds("604801", 60, &bad) == 60 && bad);
    CHECK(watchdog_seconds("12s", 60, &bad) == 60 && bad);
    CHECK(watchdog_seconds("abc", 600, &bad) == 600 && bad);
    CHECK(watchdog_seconds(" 5", 60, &bad) == 5 && !bad);             // strtol skips leading blanks, as atoi did
    test_summary_protocol(header_path);
    test_level_text();
    test_disabled_format();
    test_enabled_summary();
    test_nonbyte_accounting();
    test_gap_ordering();
    test_race();
    test_torn_slot();
    test_disabled_cost();
#if defined(__linux__)
    test_signal_matrix();
#endif
    strata::core::detail::g_launch_level.store(0, std::memory_order_relaxed);   // the exit summary stays silent
    if (fails == 0) std::printf("watchdog_limits_test: ok\n");
    return fails == 0 ? 0 : 1;
}
