// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/watchdog.hpp - --serve's stall watchdog and what it prints (issue #29, #31), which only
// Qwen3.8-Flash-Next's engine had: the plain engine's serve starts the same one now, and its requests
// beat and tick the same Progress (progress.hpp).  The lines the server reads (PP) and the watchdog's wording are
// the same in every engine.
//
// The GPU launch ring's storage and its readers are inline below (no SYCL, so a host test can drive them without a
// device or a link: src/core/watchdog_limits_test.cpp); its writers are record_gpu_launch and Runtime::CopyWatch.
// XESTRATA_LAUNCH_SUMMARY=1 turns on the level-1 aggregate and the "xestrata launch-ring:" summary lines, off by
// default (when off, a record pays one acquire load and a branch).  SIGUSR2 prints on demand: the engine creates no
// thread that blocks it except the one that runs the first tick, so the installed handler writes one byte to a
// self-pipe that watchdog drains and a thread-directed delivery to any engine-created thread (an old one included)
// prints exactly once and the process survives.  A thread that deliberately blocks SIGUSR2 itself defers a
// thread-directed delivery until it unblocks (POSIX standard-signal behaviour; verified).  The first tick's thread
// blocks the signal for itself and reads its own signalfd, which also catches a process-directed delivery once every
// thread has blocked it.  Only level 1 is implemented; the design's slot-level 2
// (source/queue fields, per-copy event retirement) and 3 are not.
#pragma once

#include "strata/core/progress.hpp"
#include "strata/core/watchdog_limits.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#if defined(__linux__)
#include <csignal>
#include <fcntl.h>
#include <pthread.h>
#include <sys/signalfd.h>
#include <unistd.h>
#endif

namespace strata::core {

/// the process's memory as the OS counts it (the stall report, the low-RAM diagnostics); faults: hard (Linux) /
/// all (Windows)
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;
};
MemSample mem_sample();

/// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in (upstream 9631c96)
std::string stage_text();

/// What the watchdog prints before it stops a stalled engine: the stage and how long it has lasted, the VRAM free
/// when the request began, the diagnostics the engine registered (the expert pool, the verify window, the pipelined
/// loop), the threads waiting on the disk, the memory - twice, 2 s apart, so a moving count is seen.
void stall_report(std::FILE* f, uint64_t layers_during);

/// the VRAM free when the current request began (-1 before the first): a card too full is one cause of a window
/// that never finishes (the driver moves GPU memory to system RAM).  Upstream #2065.
void watchdog_note_request_vram(int64_t free_mib);

/// AMD on Linux: reads the driver's paused-GPU counter (strata/core/gpu_pause_time.hpp) now and keeps it for the
/// stall report; "not available" (-1) before the first request, where the counter cannot be read, and in every other
/// build.  Once per request, never per step.
void watchdog_note_request_gpu_pause();

/// A request whose heartbeat (tokens, prompt chunks, verify windows) stops for XESTRATA_WATCHDOG_S seconds (default
/// 60; 0 = off) is stuck on a flag nobody will raise - end the engine with where it was, so the server starts it
/// again instead of the GPU spinning forever.  While the OS is still reading the file tier, or the layers still
/// finish, the step is slow, not stuck: up to XESTRATA_WATCHDOG_IO_S (default 10 x the limit) of such time.
/// The thread is named xs-watchdog and pinned to the auxiliary CPUs.
void start_serve_watchdog();

/// Exit codes for GPU failsafe separation (consumed by serve/ and supervisors):
///   3: GPU hang / recoverable reset (Linux discrete GPUs run automatic Probe-and-Clear on next start)
///   4: GPU device-lost / unrecoverable fault or integrated-GPU hang (automatic restart halted; reboot or --clear-hang)
constexpr int kExitGpuRecoverable = 3;
constexpr int kExitGpuFatal = 4;

/// One entry in the lock-free 64-entry GPU launch ring buffer.
struct LaunchRingEntry {
    uint64_t seq = 0;
    int64_t ts_ms = 0;         ///< steady_clock ms (progress_now_ms)
    const char* name = nullptr;
    uint32_t g0 = 0, g1 = 0, g2 = 0;
    uint32_t l0 = 0, l1 = 0, l2 = 0;
    int32_t layer = -1;
    int32_t rows = -1;
    int32_t device = 0;
};

/// Record a GPU kernel/copy/graph launch into the fixed 64-entry ring buffer (`name` must have static storage).
/// `rows` is the slot's size field (clamped by the caller where it can exceed INT32_MAX).  `bytes` is the exact byte
/// size when the writer knows it (a copy: Runtime::CopyWatch); 0 means "no byte size" (a graph launch, a memset, a
/// 2-D copy), and such a record is counted in the separate non-byte count only, never in byte totals, byte averages,
/// byte min/max or byte size buckets.
inline void record_gpu_launch(const char* name, int32_t layer = -1, int32_t rows = -1,
                       uint32_t g0 = 0, uint32_t g1 = 0, uint32_t g2 = 0,
                       uint32_t l0 = 0, uint32_t l1 = 0, uint32_t l2 = 0,
                       int32_t device = -1, uint64_t bytes = 0) noexcept;

/// Return the most recently recorded launch entry (seq == 0 if none recorded yet).
inline LaunchRingEntry last_gpu_launch() noexcept;

/// Print the last `max_entries` (up to 64) recorded GPU launches to `f` (oldest-to-newest).
inline void dump_launch_ring(std::FILE* f, size_t max_entries = 16) noexcept;

/// With XESTRATA_LAUNCH_SUMMARY=1: one block with the aggregate (records, non-byte records and exact bytes; record
/// rate; seq range; per-device counts; gap_max=(exch)/(win64); silent=; per-name and per-size byte counts) and, when
/// `full`, the per-name and per-size lines.  Nothing is printed at level 0.  Callable from any thread; never touches a
/// Runtime or a GPU.
inline void launch_ring_summary(std::FILE* f, bool full) noexcept;

/// Runtime::watch() calls this each second: drains the SIGUSR2 signalfd and the handler's self-pipe (a full summary
/// when either saw a signal) and prints the compact periodic block every XESTRATA_LAUNCH_SUMMARY_S seconds (default
/// 10; 0 -> 1 s; an unparsable value -> 10).  A tick that served a signal prints only the full block, never the
/// periodic one beside it.  One signal produces one block; signals coalesced into one tick produce one block
/// (SIGUSR2 is a standard signal and may already coalesce while pending).
inline void launch_ring_tick() noexcept;

namespace detail {

constexpr size_t kLaunchRingSize = 64;
constexpr size_t kLaunchRingNameSlots = 16;
constexpr size_t kLaunchRingDeviceSlots = 8;
constexpr size_t kLaunchRingSizeBuckets = 32;

struct LaunchRingSlot {
    std::atomic<uint64_t> seq{0};
    int64_t ts_ms = 0;
    const char* name = nullptr;
    uint32_t g0 = 0, g1 = 0, g2 = 0;
    uint32_t l0 = 0, l1 = 0, l2 = 0;
    int32_t layer = -1;
    int32_t rows = -1;
    int32_t device = 0;
};

inline std::array<LaunchRingSlot, kLaunchRingSize> g_launch_ring{};
inline std::atomic<uint64_t> g_launch_seq{0};

/// One static name's counters, claimed by the pointer identity of the name (a string literal).  `count` counts every
/// submission; `nonbyte` counts the ones with no byte size (`bytes == 0`: a graph launch, a memset, a 2-D copy), so
/// `bytes`, `min_b` and `max_b` never mix units and an average divides by `count - nonbyte`.
struct LaunchRingStat {
    std::atomic<const char*> name{nullptr};
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> nonbyte{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<uint32_t> min_b{UINT32_MAX};   ///< the smallest byte-carrying record, saturated at UINT32_MAX
    std::atomic<uint32_t> max_b{0};
    std::atomic<uint32_t> devices{0};          ///< one bit per device ordinal (0..31)
};

/// The level-1 aggregate: relaxed counters over static storage, updated per record, read by launch_ring_summary.
/// `last_ts` is the exchange-ordered gap input (see the summary's `exch` label); `min_ts`/`max_ts` bound the observed
/// timestamps, so `silent` (now - max_ts) and the life span are exact even when records arrive out of order.
struct LaunchRingAggregate {
    std::atomic<int64_t> last_ts{0};
    std::atomic<int64_t> min_ts{INT64_MAX};
    std::atomic<int64_t> max_ts{0};
    std::atomic<int64_t> max_gap_ms{0};
    std::atomic<uint64_t> size_bucket[kLaunchRingSizeBuckets] = {};
    std::atomic<uint64_t> per_device[kLaunchRingDeviceSlots] = {};
    std::atomic<uint64_t> other_devices{0};    ///< a device ordinal outside 0..7
    LaunchRingStat names[kLaunchRingNameSlots];
    std::atomic<uint64_t> other_count{0};      ///< records past the 16 name slots
    std::atomic<uint64_t> other_nonbyte{0};
    std::atomic<uint64_t> other_bytes{0};
    std::atomic<uint32_t> other_min_b{UINT32_MAX};
    std::atomic<uint32_t> other_max_b{0};
    std::atomic<uint32_t> other_name_devices{0};
    std::atomic<uint64_t> nonbyte_count{0};    ///< records with bytes == 0, all names
    std::atomic<uint64_t> bytes_total{0};      ///< exact bytes of the records that carry a byte size
    std::atomic<uint64_t> notified{0};         ///< SIGUSR2 wakeups served
};

inline LaunchRingAggregate g_launch_agg{};
inline std::atomic<int> g_launch_level{-1};    ///< -1: unread; -2: arming; 0/1: published level
inline std::atomic<int64_t> g_print_last_ms{0};
inline std::atomic<uint64_t> g_print_last_records{0};
inline std::atomic<int64_t> g_next_summary_ms{0};

inline std::mutex& launch_ring_print_mutex() {
    static std::mutex m;
    return m;
}

/// XESTRATA_LAUNCH_SUMMARY (STRATA_LAUNCH_SUMMARY): unset, empty, 0, negative or non-numeric -> 0.  A positive value
/// selects level 1; the design's levels 2 and 3 are not implemented and also select 1.
inline int launch_ring_parse_level(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || x <= 0) return 0;
    return 1;
}

#if defined(__linux__)
inline volatile sig_atomic_t g_signal_pipe_read = -1;
inline volatile sig_atomic_t g_signal_pipe_write = -1;

/// Async-signal-safe only: one byte per SIGUSR2 delivered to a thread that does not block it (a full pipe drops the
/// byte).  It never prints, allocates, locks or calls the summary; launch_ring_tick drains the pipe in the watchdog
/// thread and prints there.  SIGUSR2 is a standard signal: rapid repeats coalesce while one is pending, and several
/// bytes drained in one tick produce one block (see launch_ring_tick).
inline void launch_ring_signal_handler(int) {
    const int fd = g_signal_pipe_write;
    if (fd < 0) return;
    const char one = 1;
    const ssize_t ignored = ::write(fd, &one, 1);
    (void) ignored;
}
#endif

/// The exit block: one summary for a run that ends on its own (gpu_fatal prints its own before _Exit).
inline void launch_ring_at_exit() {
    if (g_launch_level.load(std::memory_order_relaxed) >= 1) launch_ring_summary(stderr, true);
}

/// The one-time level read.  The first caller moves the level from -1 (unread) to -2 (arming) with a CAS, so a
/// second thread waits for the pipe and handler to exist before it can record, and publishes 0/1 only when they do.
/// Enabling:
///  - creates the non-blocking self-pipe and installs a SIGUSR2 handler that only writes one byte to it.  It changes
///    no thread's signal mask: this caller and every other thread keep SIGUSR2 unblocked, so the handler carries a
///    thread-directed delivery to any of them, and a process-directed delivery whenever one thread is unblocked;
///  - registers the exit block.
/// The thread that runs the first launch_ring_tick blocks SIGUSR2 for itself and reads it from its signalfd, which
/// covers a process-directed delivery once every thread has blocked the signal.  Resource failures are explicit, not
/// silent: a failed pipe2 leaves the handler installed with write fd -1, so an unblocked delivery is counted nowhere
/// and the process survives; a failed sigaction leaves SIG_DFL, so an unblocked delivery terminates the process; a
/// failed signalfd leaves a process-directed delivery with every thread blocked pending with no reader; a failed
/// atexit drops the exit block.  The pipe and the descriptor are independent paths.  At level 0 none of this runs: no
/// mask, no disposition, no pipe, no atexit handler.
inline int launch_ring_enable() noexcept {
    int expected = -1;
    if (!g_launch_level.compare_exchange_strong(expected, -2, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
        int level = expected;
        while (level == -2) level = g_launch_level.load(std::memory_order_acquire);
        return level;
    }
    const int level = launch_ring_parse_level(strata::env_get("LAUNCH_SUMMARY"));
    if (level >= 1) {
#if defined(__linux__)
        int fds[2] = {-1, -1};
        if (::pipe2(fds, O_NONBLOCK | O_CLOEXEC) == 0) {
            g_signal_pipe_read = fds[0];
            g_signal_pipe_write = fds[1];
        }
        struct sigaction sa = {};
        sa.sa_handler = &launch_ring_signal_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        sigaction(SIGUSR2, &sa, nullptr);
#endif
        std::atexit(&launch_ring_at_exit);
    }
    g_launch_level.store(level, std::memory_order_release);
    return level;
}

inline int launch_ring_level() noexcept {
    const int level = g_launch_level.load(std::memory_order_acquire);
    if (level >= 0) return level;
    return launch_ring_enable();
}
inline size_t launch_ring_size_bucket(uint64_t n) noexcept {
    size_t b = 0;
    while (n > 1 && b + 1 < kLaunchRingSizeBuckets) {
        n >>= 1;
        ++b;
    }
    return b;
}

inline LaunchRingStat* launch_ring_stat_for(const char* name) noexcept {
    for (int attempt = 0; attempt < 4; ++attempt) {
        for (auto& st : g_launch_agg.names) {
            const char* cur = st.name.load(std::memory_order_relaxed);
            if (cur == name) return &st;
            if (cur == nullptr) {
                const char* expected = nullptr;
                if (st.name.compare_exchange_strong(expected, name, std::memory_order_relaxed)) return &st;
                if (expected == name) return &st;
                break;   // this slot was claimed by another name: rescan
            }
        }
    }
    return nullptr;
}

inline void launch_ring_add_min(std::atomic<uint32_t>& slot, uint32_t v) noexcept {
    uint32_t cur = slot.load(std::memory_order_relaxed);
    while (v < cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

inline void launch_ring_add_max(std::atomic<uint32_t>& slot, uint32_t v) noexcept {
    uint32_t cur = slot.load(std::memory_order_relaxed);
    while (v > cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

inline void launch_ring_add_max64(std::atomic<int64_t>& slot, int64_t v) noexcept {
    int64_t cur = slot.load(std::memory_order_relaxed);
    while (v > cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

inline void launch_ring_add_min64(std::atomic<int64_t>& slot, int64_t v) noexcept {
    int64_t cur = slot.load(std::memory_order_relaxed);
    while (v < cur && !slot.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

/// One record's contribution to the level-1 aggregate.  `bytes == 0` means "no byte size known" (a graph launch, a
/// memset, a 2-D copy): the record is counted as a submission and in the separate non-byte count, and it never enters
/// the byte totals, the byte average/min/max or the byte size buckets.  Relaxed atomics: per-counter monotonic, not a
/// transaction, so a summary can mix records from a few microseconds apart (a diagnostic, never an invariant).
inline void launch_ring_count(const char* name, uint64_t bytes, int32_t device, int64_t ts) noexcept {
    LaunchRingAggregate& a = g_launch_agg;
    const bool has_bytes = bytes != 0;
    const uint32_t nb = has_bytes ? static_cast<uint32_t>(std::min<uint64_t>(bytes, UINT32_MAX)) : 0;
    if (LaunchRingStat* st = launch_ring_stat_for(name); st != nullptr) {
        st->count.fetch_add(1, std::memory_order_relaxed);
        if (has_bytes) {
            st->bytes.fetch_add(bytes, std::memory_order_relaxed);
            launch_ring_add_min(st->min_b, nb);
            launch_ring_add_max(st->max_b, nb);
        } else {
            st->nonbyte.fetch_add(1, std::memory_order_relaxed);
        }
        if (device >= 0 && device < 32) st->devices.fetch_or(1u << device, std::memory_order_relaxed);
    } else {
        a.other_count.fetch_add(1, std::memory_order_relaxed);
        if (has_bytes) {
            a.other_bytes.fetch_add(bytes, std::memory_order_relaxed);
            launch_ring_add_min(a.other_min_b, nb);
            launch_ring_add_max(a.other_max_b, nb);
        } else {
            a.other_nonbyte.fetch_add(1, std::memory_order_relaxed);
        }
        if (device >= 0 && device < 32) a.other_name_devices.fetch_or(1u << device, std::memory_order_relaxed);
    }
    if (has_bytes)
        a.bytes_total.fetch_add(bytes, std::memory_order_relaxed);
    else
        a.nonbyte_count.fetch_add(1, std::memory_order_relaxed);
    if (device >= 0 && static_cast<size_t>(device) < kLaunchRingDeviceSlots)
        a.per_device[static_cast<size_t>(device)].fetch_add(1, std::memory_order_relaxed);
    else
        a.other_devices.fetch_add(1, std::memory_order_relaxed);
    if (has_bytes) a.size_bucket[launch_ring_size_bucket(bytes)].fetch_add(1, std::memory_order_relaxed);
    const int64_t prev = a.last_ts.exchange(ts, std::memory_order_relaxed);
    if (prev > 0 && ts > prev) launch_ring_add_max64(a.max_gap_ms, ts - prev);
    launch_ring_add_min64(a.min_ts, ts);
    launch_ring_add_max64(a.max_ts, ts);
}

}  // namespace detail

inline void record_gpu_launch(const char* name, int32_t layer, int32_t rows,
                              uint32_t g0, uint32_t g1, uint32_t g2,
                              uint32_t l0, uint32_t l1, uint32_t l2,
                              int32_t device, uint64_t bytes) noexcept {
    const int level = detail::launch_ring_level();
    const char* nm = name != nullptr ? name : "<unnamed>";
    const int64_t ts = progress_now_ms();
    const uint64_t seq = detail::g_launch_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    detail::LaunchRingSlot& slot = detail::g_launch_ring[static_cast<size_t>((seq - 1) % detail::kLaunchRingSize)];
    // Odd sequence number marks an in-progress write; even (2 * seq) marks a committed snapshot.
    slot.seq.store(seq * 2 - 1, std::memory_order_release);
    slot.ts_ms = ts;
    slot.name = nm;
    slot.g0 = g0;
    slot.g1 = g1;
    slot.g2 = g2;
    slot.l0 = l0;
    slot.l1 = l1;
    slot.l2 = l2;
    slot.layer = layer;
    slot.rows = rows;
    slot.device = device;
    slot.seq.store(seq * 2, std::memory_order_release);
    if (level >= 1) detail::launch_ring_count(nm, bytes, device, ts);
}

inline LaunchRingEntry last_gpu_launch() noexcept {
    const uint64_t head = detail::g_launch_seq.load(std::memory_order_acquire);
    if (head == 0) return {};
    const detail::LaunchRingSlot& slot =
        detail::g_launch_ring[static_cast<size_t>((head - 1) % detail::kLaunchRingSize)];
    for (int tries = 0; tries < 4; ++tries) {
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if (s1 == 0 || (s1 & 1u) != 0) continue;
        LaunchRingEntry e;
        e.seq = s1 / 2;
        e.ts_ms = slot.ts_ms;
        e.name = slot.name;
        e.g0 = slot.g0;
        e.g1 = slot.g1;
        e.g2 = slot.g2;
        e.l0 = slot.l0;
        e.l1 = slot.l1;
        e.l2 = slot.l2;
        e.layer = slot.layer;
        e.rows = slot.rows;
        e.device = slot.device;
        const uint64_t s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 == s2) return e;
    }
    return {};
}

inline void dump_launch_ring(std::FILE* f, size_t max_entries) noexcept {
    if (f == nullptr) f = stderr;
    const uint64_t head = detail::g_launch_seq.load(std::memory_order_acquire);
    if (head == 0) return;
    const size_t cap = std::min<size_t>(std::min<size_t>(max_entries, detail::kLaunchRingSize),
                                        static_cast<size_t>(head));
    if (cap == 0) return;
    const uint64_t first = head - static_cast<uint64_t>(cap) + 1;
    const int64_t now_ms = progress_now_ms();
    std::fprintf(f, "  recent GPU launches (last %zu of %llu total, oldest first):\n",
                 cap, static_cast<unsigned long long>(head));
    for (uint64_t s = first; s <= head; ++s) {
        const detail::LaunchRingSlot& slot =
            detail::g_launch_ring[static_cast<size_t>((s - 1) % detail::kLaunchRingSize)];
        const uint64_t v1 = slot.seq.load(std::memory_order_acquire);
        if (v1 != s * 2) continue;
        const char* nm = slot.name != nullptr ? slot.name : "<unnamed>";
        const int64_t age = now_ms >= slot.ts_ms ? (now_ms - slot.ts_ms) : 0;
        const int32_t layer = slot.layer;
        const int32_t rows = slot.rows;
        const int32_t dev = slot.device;
        const uint32_t g0 = slot.g0, g1 = slot.g1, g2 = slot.g2;
        const uint32_t l0 = slot.l0, l1 = slot.l1, l2 = slot.l2;
        if (slot.seq.load(std::memory_order_acquire) != v1) continue;
        std::fprintf(f, "    #%llu [-%lld ms] dev=%d %s layer=%d rows=%d",
                     static_cast<unsigned long long>(s), static_cast<long long>(age),
                     dev, nm, layer, rows);
        if (g0 != 0 || l0 != 0)
            std::fprintf(f, " grid=(%u,%u,%u) local=(%u,%u,%u)", g0, g1, g2, l0, l1, l2);
        std::fprintf(f, "\n");
    }
}

inline void launch_ring_summary(std::FILE* f, bool full) noexcept {
    if (detail::launch_ring_level() < 1) return;
    if (f == nullptr) f = stderr;
    std::lock_guard<std::mutex> lock(detail::launch_ring_print_mutex());
    detail::LaunchRingAggregate& a = detail::g_launch_agg;
    const uint64_t head = detail::g_launch_seq.load(std::memory_order_acquire);
    if (head == 0) return;
    const int64_t now = progress_now_ms();
    const uint64_t prev_records = detail::g_print_last_records.exchange(head, std::memory_order_relaxed);
    const int64_t prev_ms = detail::g_print_last_ms.exchange(now, std::memory_order_relaxed);
    const int64_t min_ts = a.min_ts.load(std::memory_order_relaxed);
    const int64_t max_ts = a.max_ts.load(std::memory_order_relaxed);
    const double life_s =
        min_ts != INT64_MAX && max_ts > min_ts ? static_cast<double>(max_ts - min_ts) / 1000.0 : 0.0;
    const double life_rate = life_s > 0.0 ? static_cast<double>(head) / life_s : 0.0;
    const uint64_t delta = prev_ms > 0 ? head - prev_records : head;
    const double delta_s =
        prev_ms > 0 && now > prev_ms ? static_cast<double>(now - prev_ms) / 1000.0 : life_s;
    const double rate = delta_s > 0.0 ? static_cast<double>(delta) / delta_s : 0.0;
    std::fprintf(f,
                 "xestrata launch-ring: records=%llu nonbyte=%llu bytes=%llu (+%.0f/s records, life avg "
                 "%.0f/s) seq=%llu..%llu",
                 static_cast<unsigned long long>(head),
                 static_cast<unsigned long long>(a.nonbyte_count.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(a.bytes_total.load(std::memory_order_relaxed)), rate, life_rate,
                 static_cast<unsigned long long>(head > detail::kLaunchRingSize
                                                     ? head - detail::kLaunchRingSize + 1
                                                     : 1),
                 static_cast<unsigned long long>(head));
    std::fprintf(f, " dev={");
    bool any = false;
    for (size_t d = 0; d < detail::kLaunchRingDeviceSlots; ++d) {
        const uint64_t n = a.per_device[d].load(std::memory_order_relaxed);
        if (n == 0) continue;
        std::fprintf(f, "%s%zu:%llu", any ? "," : "", d, static_cast<unsigned long long>(n));
        any = true;
    }
    if (const uint64_t n = a.other_devices.load(std::memory_order_relaxed); n != 0) {
        std::fprintf(f, "%sother:%llu", any ? "," : "", static_cast<unsigned long long>(n));
        any = true;
    }
    std::fprintf(f, "} overwritten=%llu\n",
                 static_cast<unsigned long long>(head > detail::kLaunchRingSize
                                                     ? head - detail::kLaunchRingSize
                                                     : 0));
    // `exch` is the largest delta between a record's timestamp and the timestamp its exchange() observed.  It is
    // neither an upper nor a lower bound on the true inter-arrival gap: a preempted exchange inflates one, and an
    // exchange that sees a later timestamp first hides one (the design's "absolute upper bound" claim is withdrawn).
    // `win64` is the maximum over the retained slots whose sequence number is unchanged across the timestamp read
    // (the ring's odd/even protocol, with the same post-read check dump_launch_ring uses).  A slot rewritten
    // concurrently is skipped and never used, so `win64` is exact over the slots it actually read, in ring order;
    // `silent` is exact, now - the newest timestamp ever recorded, which out-of-order delivery cannot miss.
    int64_t prev_ts = 0, win_gap = 0;
    const uint64_t first_seq =
        head > detail::kLaunchRingSize ? head - detail::kLaunchRingSize + 1 : 1;
    for (uint64_t s = first_seq; s <= head; ++s) {
        const detail::LaunchRingSlot& slot =
            detail::g_launch_ring[static_cast<size_t>((s - 1) % detail::kLaunchRingSize)];
        const uint64_t v1 = slot.seq.load(std::memory_order_acquire);
        if (v1 != s * 2) continue;              // not this record's committed snapshot
        const int64_t ts = slot.ts_ms;
        if (slot.seq.load(std::memory_order_acquire) != v1) continue;   // rewritten during the read: discard it
        if (prev_ts > 0 && ts > prev_ts) win_gap = std::max(win_gap, ts - prev_ts);
        prev_ts = ts;
    }
    const int64_t silent = max_ts > 0 && now > max_ts ? now - max_ts : 0;
    std::fprintf(f, "  gap_max=%lldms(exch)/%lldms(win64) silent=%lldms signals=%llu\n",
                 static_cast<long long>(a.max_gap_ms.load(std::memory_order_relaxed)),
                 static_cast<long long>(win_gap), static_cast<long long>(silent),
                 static_cast<unsigned long long>(a.notified.load(std::memory_order_relaxed)));
    if (!full) {
        std::fflush(f);
        return;
    }
    auto print_stat = [f](const char* nm, uint64_t n, uint64_t nonbyte, uint64_t bytes, uint32_t min_b,
                          uint32_t max_b, uint32_t devices) {
        const double mib = 1024.0 * 1024.0;
        const uint64_t byte_n = n >= nonbyte ? n - nonbyte : 0;
        char avg[32], lo[32], hi[32];
        if (byte_n > 0) {
            std::snprintf(avg, sizeof avg, "%.2fMiB",
                          static_cast<double>(bytes) / static_cast<double>(byte_n) / mib);
            std::snprintf(lo, sizeof lo, "%.2fMiB", static_cast<double>(min_b) / mib);
            std::snprintf(hi, sizeof hi, "%.2fMiB", static_cast<double>(max_b) / mib);
        } else {
            std::snprintf(avg, sizeof avg, "-");
            std::snprintf(lo, sizeof lo, "-");
            std::snprintf(hi, sizeof hi, "-");
        }
        std::fprintf(f,
                     "  by name: \"%s\" n=%llu nonbyte=%llu bytes=%llu avg=%s min=%s max=%s dev=0x%x\n",
                     nm, static_cast<unsigned long long>(n), static_cast<unsigned long long>(nonbyte),
                     static_cast<unsigned long long>(bytes), avg, lo, hi, devices);
    };
    for (const auto& st : a.names) {
        const char* nm = st.name.load(std::memory_order_relaxed);
        const uint64_t n = st.count.load(std::memory_order_relaxed);
        if (nm == nullptr || n == 0) continue;
        print_stat(nm, n, st.nonbyte.load(std::memory_order_relaxed), st.bytes.load(std::memory_order_relaxed),
                   st.min_b.load(std::memory_order_relaxed), st.max_b.load(std::memory_order_relaxed),
                   st.devices.load(std::memory_order_relaxed));
    }
    if (const uint64_t n = a.other_count.load(std::memory_order_relaxed); n != 0)
        print_stat("other", n, a.other_nonbyte.load(std::memory_order_relaxed),
                   a.other_bytes.load(std::memory_order_relaxed), a.other_min_b.load(std::memory_order_relaxed),
                   a.other_max_b.load(std::memory_order_relaxed),
                   a.other_name_devices.load(std::memory_order_relaxed));
    std::fprintf(f, "  by size (bytes):");
    bool any_bucket = false;
    for (size_t b = 0; b < detail::kLaunchRingSizeBuckets; ++b) {
        const uint64_t n = a.size_bucket[b].load(std::memory_order_relaxed);
        if (n != 0) {
            std::fprintf(f, " 2^%zu=%llu", b, static_cast<unsigned long long>(n));
            any_bucket = true;
        }
    }
    if (!any_bucket) std::fprintf(f, " none");
    std::fprintf(f, "\n");
    std::fflush(f);
}
inline void launch_ring_tick() noexcept {
    if (detail::launch_ring_level() < 1) return;   // the default: one acquire load and a branch
    static std::mutex tick_mu;
    std::lock_guard<std::mutex> lock(tick_mu);
    int wakeups = 0;
#if defined(__linux__)
    // The first tick's thread blocks SIGUSR2 here for itself and reads it from its signalfd; the block is that
    // thread's only, so every other thread stays unblocked and the installed handler writes one byte to the self-pipe
    // instead (it prints nothing, allocates nothing and takes no lock).  A delivery reaches one channel, not both: the
    // kernel gives it to an unblocked thread, or leaves it in the process-wide pending set for this descriptor once
    // every thread has blocked it.  Several wakeups drained in one tick print one block: SIGUSR2 is a standard
    // signal, so repeats may already have coalesced while pending.
    static int sigfd = -2;   // -2: not made yet
    if (sigfd == -2) {
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR2);
        pthread_sigmask(SIG_BLOCK, &set, nullptr);
        sigfd = signalfd(-1, &set, SFD_NONBLOCK | SFD_CLOEXEC);
    }
    if (sigfd >= 0) {
        for (;;) {
            signalfd_siginfo si = {};
            const ssize_t n = ::read(sigfd, &si, sizeof si);
            if (n != static_cast<ssize_t>(sizeof si)) break;
            ++wakeups;
        }
    }
    if (detail::g_signal_pipe_read >= 0) {
        char buf[64];
        for (;;) {
            const ssize_t n = ::read(detail::g_signal_pipe_read, buf, sizeof buf);
            if (n <= 0) break;
            wakeups += static_cast<int>(n);
        }
    }
#endif
    const bool served_signal = wakeups > 0;
    if (served_signal) {
        detail::g_launch_agg.notified.fetch_add(static_cast<uint64_t>(wakeups), std::memory_order_relaxed);
        launch_ring_summary(stderr, true);
    }
    // One compact block every XESTRATA_LAUNCH_SUMMARY_S seconds (default 10; 0 is read as 1, an unparsable value as
    // 10), from whichever runtime's watchdog reaches the deadline first.  A tick that served a signal prints its full
    // block and skips the compact one (the deadline still advances), so one delivery never prints two blocks.
    static const int period_s = [] {
        const int v = watchdog_seconds(strata::env_get("LAUNCH_SUMMARY_S"), 10, nullptr);
        return v > 0 ? v : 1;
    }();
    const int64_t now = progress_now_ms();
    int64_t due = detail::g_next_summary_ms.load(std::memory_order_relaxed);
    if (due == 0) {
        detail::g_next_summary_ms.store(now + static_cast<int64_t>(period_s) * 1000, std::memory_order_relaxed);
    } else if (now >= due && detail::g_next_summary_ms.compare_exchange_strong(
                                 due, now + static_cast<int64_t>(period_s) * 1000, std::memory_order_relaxed)) {
        if (!served_signal) launch_ring_summary(stderr, false);
    }
}

/// Cache basic device identity when a Runtime opens so `gpu_fatal` never calls back into a wedged GPU driver.
void watchdog_register_device(int ordinal, const std::string& name, const std::string& pci, bool integrated);

/// Boot-scoped, per-PCI GPU hang marker contents.
struct GpuHangMarker {
    std::string time_utc;
    std::string program;
    std::string kernel;
    std::string kind;
    std::string gpu;
    std::string pci;
    bool integrated = false;
    std::string boot;
    std::string grid;
    std::string local;
    int32_t layer = -1;
    int32_t rows = -1;
    int64_t elapsed_s = 0;
    int exit_code = kExitGpuRecoverable;
};

/// Path to the per-PCI hang marker file under ~/.config/xestrata (or %LOCALAPPDATA%\xestrata on Windows).
std::string hang_marker_path(const std::string& pci);
/// Current boot identifier (Linux: /proc/sys/kernel/random/boot_id; Windows: approximate boot epoch in seconds).
std::string current_boot_id();
/// True when `recorded_boot` matches `current_boot` (exact UUID on Linux; within +/- 120 s on Windows).
bool boot_ids_match(const std::string& recorded_boot, const std::string& current_boot);
/// Atomically write the hang marker (temp file + rename). Returns false on I/O failure.
bool write_hang_marker(const GpuHangMarker& m);
/// Read and parse a per-PCI hang marker. Returns false when absent or unreadable (never locks out on corruption).
bool read_hang_marker(const std::string& pci, GpuHangMarker& out, bool* corrupt = nullptr);
/// Remove the hang marker for `pci` (returns true if a file was removed).
bool clear_hang_marker(const std::string& pci);
/// Remove all hang marker files in the marker directory (used by --clear-hang). Returns number of files removed.
int clear_all_hang_markers();

/// True when `XESTRATA_IGNORE_HANG=1` is set.
bool ignore_hang_marker_env();

/// Dump the 64-entry launch ring, write a boot-scoped per-PCI hang marker, flush stderr, and terminate immediately via
/// `_Exit(exit_code)` without unwinding destructors (which would re-hang a wedged GPU driver).
[[noreturn]] void gpu_fatal(int exit_code, const char* kind, const char* detail,
                            int device_ordinal = -1, int64_t elapsed_s = 0);

/// Optional fault-injection switch for safe failsafe verification without risking a real GPU hang:
/// `XESTRATA_GPU_FAULT_TEST=hang` triggers `gpu_fatal(3, ...)`; `=lost` triggers `gpu_fatal(4, ...)`.
void maybe_inject_gpu_fault_test(int device_ordinal = 0);

/// The watchdog watches a request from the scope's start to its end, whichever way it ends.
struct ProgressBusyScope {
    ProgressBusyScope() {
        progress().allow_until_ms.store(0);
        progress().busy.store(true);
        progress_at("request");
    }
    ~ProgressBusyScope() {
        progress().busy.store(false);
        progress().allow_until_ms.store(0);
        progress_at("idle");
    }
};

}  // namespace strata::core
