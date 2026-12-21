// SPDX-License-Identifier: LGPL-3.0-or-later
// nc_mtp_slot_test MODEL.gguf MTP.gguf: per-slot MTP state isolation (GPU window).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/nemochonk.hpp"
#include "strata/core/on_device.hpp"
#include "../core/nemochonk_snapshot.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::core::NemoChonk;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++failures;
    }
}

struct Probe {
    std::vector<int32_t> picks;
    std::vector<int32_t> drafts;
    std::vector<std::vector<float>> logits;
};

void compare(const Probe& expected, const Probe& got, const char* what) {
    check(expected.picks == got.picks, what);
    check(expected.drafts == got.drafts, what);
    check(expected.logits.size() == got.logits.size(), what);
    for (size_t i = 0; i < expected.logits.size() && i < got.logits.size(); ++i)
        check(expected.logits[i] == got.logits[i], what);
}

bool forward_one(NemoChonk& nc, int32_t token, int vocab, Probe* out, std::string& err) {
    int32_t pick = -1;
    std::vector<float> logits;
    if (out != nullptr) logits.resize((size_t) vocab);
    if (!nc.forward(&token, 1, out != nullptr, out == nullptr ? nullptr : &pick,
                    out == nullptr ? nullptr : logits.data(), false, err))
        return false;
    if (out != nullptr) {
        out->picks.push_back(pick);
        out->logits.push_back(std::move(logits));
    }
    return true;
}

bool run_tokens(NemoChonk& nc, int slot, const std::vector<int32_t>& tokens, int vocab, Probe* out,
                std::string& err) {
    if (!nc.select_slot(slot, err)) return false;
    for (int32_t token : tokens)
        if (!forward_one(nc, token, vocab, out, err)) return false;
    return true;
}

bool run_prefix(NemoChonk& nc, int slot, const std::vector<int32_t>& prefix, std::string& err) {
    if (!nc.select_slot(slot, err)) return false;
    return prefix.empty() || nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err);
}

bool reset_slot(NemoChonk& nc, int slot, std::string& err) {
    return nc.select_slot(slot, err) && nc.reset(err);
}

bool draft_on(NemoChonk& nc, int slot, int32_t token, int n, std::vector<int32_t>& out, std::string& err) {
    return nc.select_slot(slot, err) && nc.draft(token, n, out, err);
}

void require(bool ok, const std::string& what, const std::string& err) {
    if (!ok) throw std::runtime_error(what + ": " + err);
}

void print_checkpoint_memory(NemoChonk& nc, int64_t cells, std::string& err) {
    const int vocab = (int) nc.vocab();
    const size_t words = (size_t) ((vocab + 31) / 32);
    std::vector<int32_t> history(strata::kernels::kPenaltyWindowCap, 7);
    std::vector<float> bias((size_t) vocab, 0.0f);
    bias[42] = 50.0f;
    std::vector<uint32_t> allowed(4 * words, 0);
    for (int slot = 0; slot < nc.slot_count(); ++slot) {
        require(nc.select_slot(slot, err) && nc.reset(err), "select memory slot", err);
        strata::kernels::SamplerParams sp;
        sp.greedy = false;
        sp.temperature = 0.7f;
        sp.top_k = 20;
        sp.top_p = 0.95f;
        sp.seed = (uint64_t) (123 + slot);
        sp.penalty_last_n = strata::kernels::kPenaltyWindowCap;
        sp.penalty_repeat = 1.1f;
        nc.set_sampler(sp);
        nc.set_history(history.data(), (int) history.size());
        require(nc.set_logit_bias(bias, err), "set memory bias", err);
        require(nc.set_allowed(allowed.data(), 4, err), "set memory allowed rows", err);
        const NemoChonk::StateBytes b = nc.state_bytes_by_category(cells);
        require(b.total == b.sum(), "memory categories sum to the device total", "");
        const size_t host_spec3 = strata::core::nc_snapshot::kHostFixedBytes + 2 * sizeof(int32_t);
        const size_t host_max = strata::core::nc_snapshot::kHostFixedBytes +
                                strata::core::nc_snapshot::kMaxHostDrafts * sizeof(int32_t);
        std::printf("NC_CHECKPOINT_MEMORY slot=%d cells=%lld meta=%zu recurrent=%zu conv_history=%zu kv=%zu indexer=%zu\n",
                    slot, (long long) cells, b.meta, b.recurrent, b.conv_history, b.kv, b.indexer);
        std::printf("NC_CHECKPOINT_MEMORY slot=%d cells=%lld mtp_kv=%zu mtp_indexer=%zu mtp_pending=%zu sampler=%zu "
                    "history=%zu bias=%zu allowed=%zu device_total=%zu host_spec3=%zu total_spec3=%zu host_codec_max=%zu\n",
                    slot, (long long) cells, b.mtp_kv, b.mtp_indexer, b.mtp_pending, b.sampler, b.history, b.bias,
                    b.allowed, b.total, host_spec3, b.total + host_spec3, host_max);
    }
    std::printf("NC_CHECKPOINT_MEMORY device_bytes=%llu\n", (unsigned long long) nc.device_bytes());
    for (int dev = 0; dev < 2; ++dev) {
        strata::core::OnDevice on(dev);
        size_t free_bytes = 0, total_bytes = 0;
        require(strata::gpu::mem_info(&free_bytes, &total_bytes), "gpu mem_info", "");
        std::printf("NC_CHECKPOINT_MEMORY dev=%d used_mib=%zu free_mib=%zu total_mib=%zu\n", dev,
                    (total_bytes - free_bytes) >> 20, free_bytes >> 20, total_bytes >> 20);
    }
}

void run_cow_tests(NemoChonk& nc, int vocab, std::string& err) {
    const std::vector<int32_t> prefix{7, 77, 777}, suffix{88, 888};
    require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset COW slots", err);
    require(run_prefix(nc, 0, prefix, err) && nc.select_slot(0, err), "COW prefix", err);
    const int64_t p0 = nc.pos();
    const uint64_t base_bytes = nc.device_bytes();
    const auto before = nc.cow_stats();
    NemoChonk::CheckpointHandle handle;
    require(nc.capture_checkpoint(handle, err), "COW capture", err);
    const auto captured = nc.cow_stats();
    check(captured.captures == before.captures + 1, "COW capture count");
    check(captured.clone_sets == before.clone_sets && captured.clone_bytes == before.clone_bytes,
          "COW capture performs no clone copy");
    check(nc.device_bytes() == base_bytes, "COW capture allocates no device set");
    check(handle.valid() && nc.checkpoint_slot(handle) == 0 && nc.checkpoint_tokens(handle) == p0,
          "COW handle metadata");
    const size_t retained = nc.checkpoint_device_bytes(handle);
    check(retained > 0, "COW handle reports full retained bytes");
    const auto per_device = nc.checkpoint_device_bytes_by_device(handle);
    size_t per_device_sum = 0;
    for (const auto& entry : per_device) per_device_sum += entry.second;
    check(per_device.size() == 2 && per_device_sum == retained, "COW per-device bytes sum to the total");

    Probe reference;
    require(run_tokens(nc, 0, suffix, vocab, &reference, err), "COW reference suffix", err);
    const auto cloned = nc.cow_stats();
    check(cloned.clone_sets == captured.clone_sets + 2, "first mutation clones both stages once");
    check(cloned.clone_bytes > captured.clone_bytes, "first mutation reports cloned bytes");
    check(nc.device_bytes() == base_bytes + (cloned.clone_bytes - captured.clone_bytes),
          "live accounting adds exactly the clone bytes");
    const auto after_first = nc.cow_stats();
    require(run_tokens(nc, 0, {999}, vocab, nullptr, err), "COW later mutation", err);
    check(nc.cow_stats().clone_sets == after_first.clone_sets, "later mutation does not clone a unique set");

    const auto before_restore = nc.cow_stats();
    require(nc.select_slot(0, err) && nc.restore_checkpoint(handle, err), "COW restore", err);
    const auto restored = nc.cow_stats();
    check(restored.restores == before_restore.restores + 1 && restored.clone_sets == before_restore.clone_sets,
          "COW restore shares without a device copy");
    check(nc.pos() == p0, "COW restore position");
    Probe replay;
    require(run_tokens(nc, 0, suffix, vocab, &replay, err), "COW replay suffix", err);
    compare(reference, replay, "COW restore replays picks, drafts, and logits bit-for-bit");
    check(nc.cow_stats().clone_sets == restored.clone_sets + 2, "replay clones the restored shared set once");

    require(run_prefix(nc, 1, {2, 150}, err) && nc.select_slot(1, err), "COW wrong-slot setup", err);
    const int64_t wrong_pos = nc.pos();
    const auto before_wrong = nc.cow_stats();
    check(!nc.restore_checkpoint(handle, err), "cross-slot COW restore is refused");
    check(nc.pos() == wrong_pos && nc.cow_stats().restores == before_wrong.restores &&
              nc.cow_stats().clone_sets == before_wrong.clone_sets,
          "wrong-slot refusal leaves the live slot and counters unchanged");
    const uint64_t before_release = nc.device_bytes();
    handle = NemoChonk::CheckpointHandle{};
    check(!handle.valid() && nc.device_bytes() == before_release - retained,
          "final handle release frees exactly the retained bytes");

    require(reset_slot(nc, 0, err) && run_prefix(nc, 0, prefix, err), "COW invalidation prefix", err);
    NemoChonk::CheckpointHandle invalid;
    require(nc.capture_checkpoint(invalid, err), "COW invalidation capture", err);
    const size_t invalid_bytes = nc.checkpoint_device_bytes(invalid);
    require(run_tokens(nc, 0, {11}, vocab, nullptr, err), "COW invalidation clone", err);
    const uint64_t before_invalidate = nc.device_bytes();
    nc.invalidate_checkpoints();
    check(!invalid.valid() && nc.device_bytes() == before_invalidate - invalid_bytes,
          "invalidation releases checkpoint-only owners");
    check(!nc.restore_checkpoint(invalid, err), "invalidated COW handle is refused");

    require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset COW optional-state slots", err);
    require(nc.select_slot(0, err), "select COW optional-state slot", err);
    std::vector<float> bias((size_t) vocab, 0.0f);
    bias[42] = 50.0f;
    const size_t words = (size_t) ((vocab + 31) / 32);
    std::vector<uint32_t> allowed(4 * words, 0xffffffffu);
    require(nc.set_logit_bias(bias, err) && nc.set_allowed(allowed.data(), 4, err), "set COW optional state", err);
    const uint64_t with_optional = nc.device_bytes();
    require(nc.set_logit_bias({}, err) && nc.set_allowed(nullptr, 0, err), "clear COW optional state", err);
    check(nc.device_bytes() == with_optional, "clearing optional pointers retains their allocations");
    require(nc.set_logit_bias(bias, err) && nc.set_allowed(allowed.data(), 4, err), "reuse COW optional state", err);
    check(nc.device_bytes() == with_optional, "optional-state reuse allocates nothing");
    strata::kernels::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.seed = 123;
    sp.penalty_last_n = 0;
    nc.set_sampler(sp);
    const std::vector<int32_t> history{1, 2, 3};
    nc.set_history(history.data(), (int) history.size());
    require(run_prefix(nc, 0, prefix, err), "COW optional prefix", err);
    NemoChonk::CheckpointHandle optional;
    require(nc.capture_checkpoint(optional, err), "COW optional capture", err);
    const int32_t token = 88;
    int32_t expected_pick = -1, got_pick = -1;
    require(nc.forward(&token, 1, true, &expected_pick, nullptr, false, err), "COW optional reference", err);
    require(nc.set_logit_bias({}, err) && nc.set_allowed(nullptr, 0, err), "poison COW optional state", err);
    nc.set_history(nullptr, 0);
    strata::kernels::SamplerParams other = sp;
    other.seed = 999;
    nc.set_sampler(other);
    require(nc.restore_checkpoint(optional, err), "COW optional restore", err);
    strata::kernels::SamplerParams restored_sp;
    require(nc.checkpoint_sampler(optional, restored_sp), "COW optional sampler getter", err);
    check(restored_sp.seed == sp.seed && restored_sp.temperature == sp.temperature, "COW sampler metadata restored");
    require(nc.forward(&token, 1, true, &got_pick, nullptr, false, err), "COW optional replay", err);
    check(got_pick == expected_pick, "COW bias, mask, history, and sampler replay exactly");
    optional = NemoChonk::CheckpointHandle{};

    require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err) && run_prefix(nc, 0, prefix, err),
            "COW rollback prefix", err);
    require(nc.select_slot(0, err), "select COW rollback slot", err);
    const int64_t rb0 = nc.pos();
    NemoChonk::CheckpointHandle rb_handle;
    require(nc.capture_checkpoint(rb_handle, err), "COW rollback capture", err);
    const std::vector<int32_t> window{11, 12, 13};
    Probe rb_ref, rb_got;
    std::vector<int32_t> picks(window.size());
    std::vector<float> logits(window.size() * (size_t) vocab);
    require(nc.forward(window.data(), (int64_t) window.size(), true, picks.data(), logits.data(), true, err),
            "COW rollback reference window", err);
    rb_ref.picks = picks;
    rb_ref.logits.push_back(logits);
    require(nc.rollback(rb0, 1, err) && draft_on(nc, 0, window[1], 3, rb_ref.drafts, err) &&
                run_tokens(nc, 0, {window[1], window[1] + 17, window[1] + 34}, vocab, &rb_ref, err),
            "COW rollback reference continuation", err);
    require(nc.restore_checkpoint(rb_handle, err), "COW rollback restore", err);
    check(!nc.rollback(rb0, 1, err) && nc.pos() == rb0, "COW restore disarms the old rollback window");
    std::fill(picks.begin(), picks.end(), 0);
    std::fill(logits.begin(), logits.end(), 0.0f);
    require(nc.forward(window.data(), (int64_t) window.size(), true, picks.data(), logits.data(), true, err),
            "COW rollback replay window", err);
    rb_got.picks = picks;
    rb_got.logits.push_back(logits);
    require(nc.rollback(rb0, 1, err) && draft_on(nc, 0, window[1], 3, rb_got.drafts, err) &&
                run_tokens(nc, 0, {window[1], window[1] + 17, window[1] + 34}, vocab, &rb_got, err),
            "COW rollback replay continuation", err);
    compare(rb_ref, rb_got, "COW capture, rollback, restore, and replay are bit-identical");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: nc_mtp_slot_test MODEL.gguf MTP.gguf\n");
        return 2;
    }
    try {
        const strata::GgufModel gm = strata::GgufModel::open(argv[1]);
        strata::ModelSpec spec;
        std::string err;
        if (!strata::read_model_spec(gm.meta(), spec, err)) throw std::runtime_error(err);
        NemoChonk::Options opt;
        const char* memory_cells = std::getenv("NC_MEMORY_CELLS");
        opt.cells = memory_cells != nullptr ? std::atoll(memory_cells) : 4096;
        opt.chunk = memory_cells != nullptr ? std::min<int64_t>(2048, opt.cells) : 256;
        opt.max_t = 4;
        opt.mtp = argv[2];
        opt.split = {21};
        opt.devices = {0, 1};
        opt.slots = 2;
        if (std::getenv("NC_COW_TEST") != nullptr) setenv("NC_COW", "1", 1);
        NemoChonk nc;
        require(nc.load(gm, spec, opt, err), "load", err);
        require(nc.has_mtp(), "the MTP head loaded", "");

        strata::kernels::SamplerParams greedy;
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        greedy.top_k = 0;
        greedy.top_p = 1.0f;
        for (int slot = 0; slot < nc.slot_count(); ++slot) {
            require(nc.select_slot(slot, err), "select sampler slot", err);
            nc.set_sampler(greedy);
        }
        const int vocab = (int) nc.vocab();
        std::printf("nc_mtp_slot_test: vocab %d, slots %d, %.2f GiB\n", vocab, nc.slot_count(),
                    nc.device_bytes() / 1073741824.0);
        if (std::getenv("NC_CHECKPOINT_MEMORY_ONLY") != nullptr) {
            print_checkpoint_memory(nc, opt.cells, err);
            return 0;
        }
        if (std::getenv("NC_COW_TEST") != nullptr) {
            run_cow_tests(nc, vocab, err);
            std::printf("nc_mtp_slot_test COW: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
            return failures ? 1 : 0;
        }

        const std::vector<int32_t> a{1, 100, 200, 300};
        const std::vector<int32_t> b{2, 150, 250, 350, 450};

        // Interleaved ordinary forwards exercise the trunk and the MTP head's feed on every row.
        Probe ref_a, ref_b, got_a, got_b;
        require(reset_slot(nc, 0, err) && run_tokens(nc, 0, a, vocab, &ref_a, err), "reference A", err);
        require(reset_slot(nc, 0, err) && run_tokens(nc, 0, b, vocab, &ref_b, err), "reference B", err);
        require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset forward slots", err);
        for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
            if (i < a.size())
                require(run_tokens(nc, 0, {a[i]}, vocab, &got_a, err), "interleaved A", err);
            if (i < b.size())
                require(run_tokens(nc, 1, {b[i]}, vocab, &got_b, err), "interleaved B", err);
        }
        compare(ref_a, got_a, "interleaved MTP forward A matches reference");
        compare(ref_b, got_b, "interleaved MTP forward B matches reference");

        // Cross the indexer's top-k threshold so the MTP head's per-slot ikc is read as well as written.
        std::vector<int32_t> long_a(2100), long_b(2200);
        for (size_t i = 0; i < long_a.size(); ++i) long_a[i] = 1 + (int32_t) ((i * 37) % 10000);
        for (size_t i = 0; i < long_b.size(); ++i) long_b[i] = 2 + (int32_t) ((i * 91) % 10000);
        const std::vector<int32_t> probe_a{901, 902, 903}, probe_b{904, 905, 906};
        Probe long_ref_a, long_ref_b, long_got_a, long_got_b;
        require(reset_slot(nc, 0, err) && run_prefix(nc, 0, long_a, err) &&
                    run_tokens(nc, 0, probe_a, vocab, &long_ref_a, err),
                "long indexer reference A", err);
        require(reset_slot(nc, 0, err) && run_prefix(nc, 0, long_b, err) &&
                    run_tokens(nc, 0, probe_b, vocab, &long_ref_b, err),
                "long indexer reference B", err);
        require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset indexer slots", err);
        require(run_prefix(nc, 0, long_a, err), "long indexer prefix A", err);
        require(run_prefix(nc, 1, long_b, err), "long indexer prefix B", err);
        for (size_t i = 0; i < probe_a.size(); ++i) {
            require(run_tokens(nc, 0, {probe_a[i]}, vocab, &long_got_a, err), "long indexer got A", err);
            require(run_tokens(nc, 1, {probe_b[i]}, vocab, &long_got_b, err), "long indexer got B", err);
        }
        compare(long_ref_a, long_got_a, "long MTP indexer cache isolation A");
        compare(long_ref_b, long_got_b, "long MTP indexer cache isolation B");

        // Default-on draft-only indexer selection reuse (NC_MTP_SEL_REUSE=0 disables it).  At pos == top, step 0
        // attend-alls; stale higher-position selections deliberately remain in scratch across restore, so deleting
        // the host guard cannot pass unnoticed.
        check(nc.mtp_sel_reused() == 0, "trunk and verify forwards never reuse indexer selections");
        std::vector<std::vector<uint8_t>> reuse_parts;
        std::vector<uint8_t> reuse_types;
        std::vector<int32_t> straddle((size_t) spec.idx_top_k);
        for (size_t i = 0; i < straddle.size(); ++i) straddle[i] = 1 + (int32_t) ((i * 37) % 10000);
        require(reset_slot(nc, 0, err) && run_prefix(nc, 0, straddle, err), "straddle reuse prefix", err);
        const int64_t straddle_pos = nc.pos();
        require(straddle_pos == spec.idx_top_k, "straddle prefix is exactly at top-k", "");
        require(nc.save(straddle_pos, reuse_parts, reuse_types, err), "save straddle reuse prefix", err);
        const std::vector<int32_t> verify_window{901, 902, 903, 904};
        std::vector<int32_t> stale_picks(verify_window.size());
        auto restore_with_stale_sel = [&] {
            require(nc.restore(straddle_pos, reuse_parts, err), "restore straddle before stale verify", err);
            require(nc.forward(verify_window.data(), (int64_t) verify_window.size(), true, stale_picks.data(),
                               nullptr, false, err),
                    "push selections above the straddle position", err);
            require(nc.restore(straddle_pos, reuse_parts, err), "rewind with stale selections", err);
        };
        std::vector<int32_t> straddle_off, straddle_on;
        setenv("NC_MTP_SEL_REUSE", "0", 1);
        restore_with_stale_sel();
        require(nc.draft(901, 3, straddle_off, err), "straddle reference draft", err);
        const uint64_t straddle_before = nc.mtp_sel_reused();
        restore_with_stale_sel();
        unsetenv("NC_MTP_SEL_REUSE");
        require(nc.draft(901, 3, straddle_on, err), "straddle fallback draft", err);
        check(straddle_on == straddle_off, "attend-all boundary falls back bit-for-bit with stale scratch");
        check(nc.mtp_sel_reused() == straddle_before, "attend-all boundary never reuses stale selections");

        std::vector<int32_t> reuse_off, reuse_on, reuse_again;
        require(reset_slot(nc, 0, err) && run_prefix(nc, 0, long_a, err), "long reuse prefix", err);
        const int64_t reuse_pos = nc.pos();
        require(reuse_pos > spec.idx_top_k, "long reuse prefix crosses the indexer top-k threshold", "");
        require(nc.save(reuse_pos, reuse_parts, reuse_types, err), "save long reuse prefix", err);
        const uint64_t reuse_before = nc.mtp_sel_reused();
        std::vector<int32_t> off_picks(verify_window.size()), on_picks(verify_window.size());
        std::vector<float> off_logits(verify_window.size() * (size_t) vocab);
        std::vector<float> on_logits(verify_window.size() * (size_t) vocab);
        setenv("NC_MTP_SEL_REUSE", "0", 1);
        require(nc.draft(901, 3, reuse_off, err), "long reuse reference draft", err);
        check(nc.mtp_sel_reused() == reuse_before, "NC_MTP_SEL_REUSE=0 disables selection reuse");
        require(nc.forward(verify_window.data(), (int64_t) verify_window.size(), true, off_picks.data(),
                           off_logits.data(), false, err),
                "long reuse reference verify", err);
        require(nc.restore(reuse_pos, reuse_parts, err), "restore long reuse prefix", err);
        unsetenv("NC_MTP_SEL_REUSE");
        require(nc.draft(901, 3, reuse_on, err), "long reuse draft", err);
        check(nc.mtp_sel_reused() == reuse_before + 2, "two later draft rows reuse step zero's selection by default");
        check(reuse_on.size() == 3 &&
                  std::all_of(reuse_on.begin(), reuse_on.end(), [vocab](int32_t t) { return t >= 0 && t < vocab; }),
              "reused drafts are complete and inside the vocabulary");
        require(nc.forward(verify_window.data(), (int64_t) verify_window.size(), true, on_picks.data(),
                           on_logits.data(), false, err),
                "long reuse verify", err);
        check(off_picks == on_picks, "selection reuse leaves verify picks bit-identical");
        check(off_logits == on_logits, "selection reuse leaves verify logits bit-identical");
        require(nc.restore(reuse_pos, reuse_parts, err), "restore long reuse replay prefix", err);
        setenv("NC_MTP_SEL_REUSE", "0", 1);
        require(nc.draft(901, 3, reuse_again, err), "long reuse restored reference draft", err);
        check(reuse_again == reuse_off, "selection reuse restore replays the reference draft");
        std::printf("nc_mtp_slot_test: selection reuse drafts %s, reused rows %llu\n",
                    reuse_off == reuse_on ? "unchanged" : "changed",
                    (unsigned long long) (nc.mtp_sel_reused() - reuse_before));
        unsetenv("NC_MTP_SEL_REUSE");

        // Draft A, disturb B, then continue A.  Both draft chains and the following trunk row must match.
        const int32_t first_a = 901, next_a = 902, first_b = 903, next_b = 904;
        Probe draft_ref, draft_got;
        std::vector<int32_t> ref_second, got_second;
        require(reset_slot(nc, 0, err) && run_tokens(nc, 0, a, vocab, &draft_ref, err), "draft reference prefix", err);
        require(draft_on(nc, 0, first_a, 3, draft_ref.drafts, err), "draft reference first", err);
        require(run_tokens(nc, 0, {first_a}, vocab, &draft_ref, err), "draft reference trunk row", err);
        require(draft_on(nc, 0, next_a, 3, ref_second, err), "draft reference second", err);

        require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset draft slots", err);
        require(run_tokens(nc, 0, a, vocab, &draft_got, err), "draft got prefix A", err);
        require(run_tokens(nc, 1, b, vocab, nullptr, err), "draft got prefix B", err);
        require(draft_on(nc, 0, first_a, 3, draft_got.drafts, err), "draft got first A", err);
        std::vector<int32_t> disturbing_drafts;
        require(draft_on(nc, 1, first_b, 3, disturbing_drafts, err), "draft disturbing B", err);
        require(run_tokens(nc, 1, {next_b}, vocab, nullptr, err), "forward disturbing B", err);
        require(run_tokens(nc, 0, {first_a}, vocab, &draft_got, err), "draft got trunk row A", err);
        require(draft_on(nc, 0, next_a, 3, got_second, err), "draft got second A", err);
        compare(draft_ref, draft_got, "MTP draft isolation picks/logits/first chain");
        check(ref_second == got_second, "MTP draft isolation second chain");

        // A snapping window on A, a full forward on B, then A's rollback and draft/probe replay.
        const std::vector<int32_t> prefix{7, 77, 777};
        const std::vector<int32_t> window{11, 12, 13};
        const std::vector<int32_t> disturb{21, 22, 23, 24};
        auto rollback_case = [&](bool with_disturb, Probe& out) {
            require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset rollback slots", err);
            require(run_tokens(nc, 0, prefix, vocab, nullptr, err), "rollback prefix A", err);
            if (with_disturb) require(run_tokens(nc, 1, b, vocab, nullptr, err), "rollback prefix B", err);
            require(nc.select_slot(0, err), "select rollback A", err);
            const int64_t p0 = nc.pos();
            std::vector<int32_t> picks(window.size());
            require(nc.forward(window.data(), (int64_t) window.size(), true, picks.data(), nullptr, true, err),
                    "snapping MTP window", err);
            if (with_disturb) require(run_tokens(nc, 1, disturb, vocab, nullptr, err), "rollback disturbing B", err);
            require(nc.select_slot(0, err) && nc.rollback(p0, 1, err), "rollback A after B", err);
            require(draft_on(nc, 0, window[1], 3, out.drafts, err), "rollback draft", err);
            require(run_tokens(nc, 0, {window[1], window[1] + 17, window[1] + 34}, vocab, &out, err),
                    "rollback probe", err);
        };
        Probe rollback_ref, rollback_got;
        rollback_case(false, rollback_ref);
        rollback_case(true, rollback_got);
        compare(rollback_ref, rollback_got, "MTP rollback is isolated from the other slot");

        // B's outstanding snapping window survives a restore of A; restore invalidates only the selected slot.
        auto restore_rollback_case = [&](bool restore_a, Probe& out) {
            require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset restore/rollback slots", err);
            require(run_tokens(nc, 0, prefix, vocab, nullptr, err), "restore/rollback prefix A", err);
            const int64_t a_pos = nc.pos();
            std::vector<std::vector<uint8_t>> a_parts;
            std::vector<uint8_t> a_types;
            require(nc.save(a_pos, a_parts, a_types, err), "save A before B's window", err);
            require(run_tokens(nc, 1, b, vocab, nullptr, err), "restore/rollback prefix B", err);
            const int64_t b_pos = nc.pos();
            std::vector<int32_t> picks(window.size());
            require(nc.forward(window.data(), (int64_t) window.size(), true, picks.data(), nullptr, true, err),
                    "B's outstanding snapping window", err);
            require(nc.select_slot(0, err), "select A beside B's window", err);
            if (restore_a) require(nc.restore(a_pos, a_parts, err), "restore A beside B's window", err);
            require(nc.select_slot(1, err) && nc.rollback(b_pos, 1, err),
                    "B's rollback after A's restore", err);
            require(draft_on(nc, 1, window[1], 3, out.drafts, err), "B's post-restore draft", err);
            require(run_tokens(nc, 1, {window[1], window[1] + 17, window[1] + 34}, vocab, &out, err),
                    "B's post-restore probes", err);
        };
        Probe restore_rollback_ref, restore_rollback_got;
        restore_rollback_case(false, restore_rollback_ref);
        restore_rollback_case(true, restore_rollback_got);
        compare(restore_rollback_ref, restore_rollback_got, "A's restore preserves B's snapping window");

        // Save A, run its suffix, disturb B, restore A, and replay the suffix bit-for-bit.
        Probe save_ref, save_got;
        require(reset_slot(nc, 0, err) && reset_slot(nc, 1, err), "reset save slots", err);
        require(run_tokens(nc, 0, prefix, vocab, nullptr, err), "save prefix", err);
        const int64_t save_pos = nc.pos();
        std::vector<std::vector<uint8_t>> parts;
        std::vector<uint8_t> typesize;
        require(nc.save(save_pos, parts, typesize, err), "save MTP slot", err);
        require(run_tokens(nc, 0, {88, 888}, vocab, &save_ref, err), "save reference suffix", err);
        require(run_tokens(nc, 1, b, vocab, nullptr, err), "save disturbing B", err);
        require(nc.select_slot(0, err) && nc.restore(save_pos, parts, err), "restore MTP slot", err);
        require(run_tokens(nc, 0, {88, 888}, vocab, &save_got, err), "save replay suffix", err);
        compare(save_ref, save_got, "MTP save/restore replay");

        // The saved MTP pending row and mtp_done position replay the draft chain itself, not only later trunk rows.
        Probe chain_ref, chain_got;
        require(nc.select_slot(0, err) && nc.restore(save_pos, parts, err), "restore before reference draft", err);
        require(draft_on(nc, 0, 88, 3, chain_ref.drafts, err), "reference restored draft", err);
        require(run_tokens(nc, 0, {88, 889}, vocab, &chain_ref, err), "reference post-draft trunk rows", err);
        std::vector<int32_t> poison_chain;
        require(draft_on(nc, 0, 999, 3, poison_chain, err), "poison active MTP draft", err);
        require(run_tokens(nc, 0, {999}, vocab, nullptr, err), "poison active MTP trunk", err);
        require(run_tokens(nc, 1, b, vocab, nullptr, err), "disturb other MTP slot", err);
        require(nc.select_slot(0, err) && nc.restore(save_pos, parts, err), "restore before replayed draft", err);
        require(draft_on(nc, 0, 88, 3, chain_got.drafts, err), "replayed restored draft", err);
        require(run_tokens(nc, 0, {88, 889}, vocab, &chain_got, err), "replayed post-draft trunk rows", err);
        compare(chain_ref, chain_got, "MTP save/restore pending draft replay");

        std::printf("nc_mtp_slot_test: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_mtp_slot_test: %s\n", e.what());
        return 1;
    }
}
