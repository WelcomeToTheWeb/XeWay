// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// nc_slot_test MODEL.gguf: the two-slot NemoChonk prototype (opt.slots=2, greedy, no MTP).
// (a) slot_count/slot and invalid-slot rejection; (b) two sequences interleaved across the slots bit-match
// uninterrupted reference runs at every position; (c) per-slot save/restore replay is bit-identical;
// (d) a snap/rollback on one slot leaves the other slot's subsequent output bit-identical;
// (e) per-slot sampler/allowed state does not leak.  MTP isolation has a separate real-head test.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/core/nemochonk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::core::NemoChonk;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what);
        ++g_fail;
    }
}

void check_err(bool ok, const char* what, const std::string& err) {
    if (!ok && !err.empty()) std::printf("  ERROR: %s\n", err.c_str());
    check(ok, what);
}

// run tokens one at a time on the selected slot, greedy pick + logits at each step
bool run_seq(NemoChonk& nc, const std::vector<int32_t>& tokens, int vocab, std::vector<int32_t>& picks,
             std::vector<std::vector<float>>& logits, std::string& err) {
    picks.clear();
    logits.clear();
    for (int32_t tok : tokens) {
        int32_t pick = -1;
        std::vector<float> lg((size_t) vocab);
        if (!nc.forward(&tok, 1, true, &pick, lg.data(), false, err)) return false;
        picks.push_back(pick);
        logits.push_back(std::move(lg));
    }
    return true;
}

bool run_prefixed_seq(NemoChonk& nc, const std::vector<int32_t>& prefix, const std::vector<int32_t>& suffix, int vocab,
                      std::vector<int32_t>& picks, std::vector<std::vector<float>>& logits, std::string& err) {
    if (!nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err)) return false;
    return run_seq(nc, suffix, vocab, picks, logits, err);
}

void same_logits(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b,
                 const char* what) {
    bool ok = a.size() == b.size();
    for (size_t i = 0; ok && i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) { ok = false; break; }
        for (size_t j = 0; j < a[i].size(); ++j)
            if (a[i][j] != b[i][j]) { ok = false; break; }
    }
    check(ok, what);
}

size_t parts_bytes(const std::vector<std::vector<uint8_t>>& parts) {
    size_t bytes = 0;
    for (const auto& part : parts) bytes += part.size();
    return bytes;
}

strata::kernels::SamplerParams sampled(uint64_t seed) {
    strata::kernels::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.seed = seed;
    sp.penalty_last_n = 64;
    sp.penalty_repeat = 1.1f;
    return sp;
}

void run_cow_tests(NemoChonk& nc, int vocab, std::string& err) {
    auto require = [&](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string(what) + ": " + err);
    };
    const std::vector<int32_t> prefix{7, 77, 777}, suffix{88, 888};
    require(nc.select_slot(0, err) && nc.reset(err) && nc.select_slot(1, err) && nc.reset(err) &&
                nc.select_slot(0, err),
            "COW reset slots");
    require(nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err), "COW prefix");
    const uint64_t base_bytes = nc.device_bytes();
    const auto before = nc.cow_stats();
    NemoChonk::CheckpointHandle handle;
    require(nc.capture_checkpoint(handle, err), "COW capture");
    const auto captured = nc.cow_stats();
    check(captured.captures == before.captures + 1 && captured.clone_sets == before.clone_sets &&
              captured.clone_bytes == before.clone_bytes && nc.device_bytes() == base_bytes,
          "COW capture shares without a copy or allocation");
    const size_t retained = nc.checkpoint_device_bytes(handle);
    const auto per_device = nc.checkpoint_device_bytes_by_device(handle);
    size_t per_device_sum = 0;
    for (const auto& entry : per_device) per_device_sum += entry.second;
    check(retained > 0 && per_device.size() == 2 && per_device_sum == retained, "COW per-device full bytes");

    std::vector<int32_t> expected_picks, got_picks;
    std::vector<std::vector<float>> expected_logits, got_logits;
    require(run_seq(nc, suffix, vocab, expected_picks, expected_logits, err), "COW expected suffix");
    const auto cloned = nc.cow_stats();
    check(cloned.clone_sets == captured.clone_sets + 2 && cloned.clone_bytes > captured.clone_bytes,
          "COW first mutation clones both stages");
    check(nc.device_bytes() == base_bytes + (cloned.clone_bytes - captured.clone_bytes),
          "COW clone accounting is exact");
    const auto before_restore = nc.cow_stats();
    require(nc.select_slot(0, err) && nc.restore_checkpoint(handle, err), "COW restore");
    const auto restored = nc.cow_stats();
    check(restored.restores == before_restore.restores + 1 && restored.clone_sets == before_restore.clone_sets,
          "COW restore shares without a clone");
    require(run_seq(nc, suffix, vocab, got_picks, got_logits, err), "COW replay suffix");
    check(got_picks == expected_picks, "COW no-MTP replay picks bit-identical");
    same_logits(got_logits, expected_logits, "COW no-MTP replay logits bit-identical");

    require(nc.select_slot(1, err) && nc.reset(err), "COW wrong-slot setup");
    const int64_t other_pos = nc.pos();
    err.clear();
    check(!nc.restore_checkpoint(handle, err) && !err.empty(), "COW wrong-slot refusal reports an error");
    check(nc.pos() == other_pos, "COW wrong-slot refusal preserves position");
    const uint64_t before_release = nc.device_bytes();
    handle = NemoChonk::CheckpointHandle{};
    check(!handle.valid() && nc.device_bytes() == before_release - retained,
          "COW final release frees exactly the retained bytes");

    require(nc.select_slot(0, err) && nc.reset(err) &&
                nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err),
            "COW invalidation prefix");
    NemoChonk::CheckpointHandle invalid;
    require(nc.capture_checkpoint(invalid, err), "COW invalidation capture");
    const size_t invalid_bytes = nc.checkpoint_device_bytes(invalid);
    std::vector<int32_t> scratch_picks;
    std::vector<std::vector<float>> scratch_logits;
    require(run_seq(nc, {11}, vocab, scratch_picks, scratch_logits, err), "COW invalidation clone");
    const uint64_t before_invalidate = nc.device_bytes();
    nc.invalidate_checkpoints();
    check(!invalid.valid() && nc.device_bytes() == before_invalidate - invalid_bytes,
          "COW invalidation is visible and releases checkpoint-only owners");
    err.clear();
    check(!nc.restore_checkpoint(invalid, err) && !err.empty(), "COW invalidated restore reports an error");

    require(nc.select_slot(0, err) && nc.reset(err) && nc.select_slot(1, err) && nc.reset(err) &&
                nc.select_slot(0, err),
            "COW allowed-mask reset");
    const int32_t forced = 42;
    const size_t words = (size_t) ((vocab + 31) / 32);
    std::vector<uint32_t> mask(words, 0);
    mask[(size_t) (forced / 32)] |= 1u << (forced % 32);
    require(nc.set_allowed(mask.data(), 1, err) &&
                nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err),
            "COW allowed-mask prefix");
    NemoChonk::CheckpointHandle optional;
    require(nc.capture_checkpoint(optional, err), "COW allowed-mask capture");
    require(run_seq(nc, {7}, vocab, expected_picks, expected_logits, err), "COW allowed-mask expected");
    check(expected_picks.back() == forced, "COW allowed mask forces the reference pick");
    require(nc.set_allowed(nullptr, 0, err) && nc.restore_checkpoint(optional, err), "COW allowed-mask restore");
    require(run_seq(nc, {7}, vocab, got_picks, got_logits, err), "COW allowed-mask replay");
    check(got_picks.back() == forced, "COW allowed mask replays after being cleared");
    same_logits(got_logits, expected_logits, "COW allowed-mask replay logits bit-identical");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: nc_slot_test MODEL.gguf\n");
        return 2;
    }
    try {
        const strata::GgufModel gm = strata::GgufModel::open(argv[1]);
        strata::ModelSpec spec;
        std::string err;
        if (!strata::read_model_spec(gm.meta(), spec, err)) throw std::runtime_error(err);

        NemoChonk::Options opt;
        opt.cells = 4096;
        opt.chunk = 256;
        opt.max_t = 16;
        opt.split = {21};
        opt.devices = {0, 1};
        opt.slots = 2;
        if (std::getenv("NC_COW_TEST") != nullptr) setenv("NC_COW", "1", 1);
        NemoChonk nc;
        if (!nc.load(gm, spec, opt, err)) throw std::runtime_error(err);

        strata::kernels::SamplerParams greedy;
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        greedy.top_k = 0;
        greedy.top_p = 1.0f;
        // the sampler is per-slot state: set it on every slot
        for (int i = 0; i < nc.slot_count(); ++i) {
            if (!nc.select_slot(i, err)) throw std::runtime_error(err);
            nc.set_sampler(greedy);
        }
        if (!nc.select_slot(0, err)) throw std::runtime_error(err);

        const int vocab = (int) nc.vocab();
        std::printf("nc_slot_test: vocab %d, slots %d, %.2f GiB\n", vocab, nc.slot_count(),
                    nc.device_bytes() / 1073741824.0);
        if (std::getenv("NC_COW_TEST") != nullptr) {
            run_cow_tests(nc, vocab, err);
            std::printf("nc_slot_test COW: %s (failures: %d)\n", g_fail ? "FAILED" : "all ok", g_fail);
            return g_fail ? 1 : 0;
        }

        // (a) slot count, current slot, invalid slot rejection
        check(nc.slot_count() == 2, "(a) slot_count() == 2");
        check(nc.slot() == 0, "(a) slot() == 0 initially");
        check(!nc.select_slot(2, err), "(a) select_slot(2) rejected");
        check(!nc.select_slot(-1, err), "(a) select_slot(-1) rejected");
        check(nc.select_slot(1, err), "(a) select_slot(1) accepted");
        check(nc.slot() == 1, "(a) slot() == 1 after select");
        check(nc.select_slot(0, err), "(a) select_slot(0) accepted");
        check(nc.slot() == 0, "(a) slot() == 0 after select");

        // (b) two sequences interleaved across the slots bit-match uninterrupted reference runs
        const std::vector<int32_t> seqA = {1, 100, 200, 300, 400, 500};
        const std::vector<int32_t> seqB = {2, 150, 250, 350, 450, 550, 650};

        // reference: each sequence uninterrupted on slot 0 from reset
        std::vector<int32_t> refA_picks, refB_picks;
        std::vector<std::vector<float>> refA_logits, refB_logits;
        check(nc.select_slot(0, err) && nc.reset(err), "(b) reset slot 0 for refA");
        check(run_seq(nc, seqA, vocab, refA_picks, refA_logits, err), "(b) refA run");
        check(nc.reset(err), "(b) reset slot 0 for refB");
        check(run_seq(nc, seqB, vocab, refB_picks, refB_logits, err), "(b) refB run");

        // interleaved: reset both slots, then alternate slot0/slot1 token by token
        check(nc.select_slot(0, err) && nc.reset(err), "(b) reset slot 0");
        check(nc.select_slot(1, err) && nc.reset(err), "(b) reset slot 1");
        check(nc.select_slot(0, err), "(b) back to slot 0");

        std::vector<int32_t> gotA_picks, gotB_picks;
        std::vector<std::vector<float>> gotA_logits, gotB_logits;
        const size_t n = std::max(seqA.size(), seqB.size());
        for (size_t i = 0; i < n; ++i) {
            if (i < seqA.size()) {
                if (!nc.select_slot(0, err)) { check(false, "(b) select slot 0"); break; }
                int32_t pick = -1;
                std::vector<float> lg((size_t) vocab);
                if (!nc.forward(&seqA[i], 1, true, &pick, lg.data(), false, err)) {
                    check(false, "(b) forward A"); break;
                }
                gotA_picks.push_back(pick);
                gotA_logits.push_back(std::move(lg));
            }
            if (i < seqB.size()) {
                if (!nc.select_slot(1, err)) { check(false, "(b) select slot 1"); break; }
                int32_t pick = -1;
                std::vector<float> lg((size_t) vocab);
                if (!nc.forward(&seqB[i], 1, true, &pick, lg.data(), false, err)) {
                    check(false, "(b) forward B"); break;
                }
                gotB_picks.push_back(pick);
                gotB_logits.push_back(std::move(lg));
            }
        }
        check(gotA_picks == refA_picks, "(b) interleaved A picks bit-match reference");
        check(gotB_picks == refB_picks, "(b) interleaved B picks bit-match reference");
        same_logits(gotA_logits, refA_logits, "(b) interleaved A logits bit-match reference");
        same_logits(gotB_logits, refB_logits, "(b) interleaved B logits bit-match reference");

        // (b2) cross the indexer's top-k threshold with different long histories in the two slots.  The short
        // interleaving above cannot catch a shared ikc: at these positions every attention layer reads it.
        std::vector<int32_t> longA(2100), longB(2200);
        for (size_t i = 0; i < longA.size(); ++i) longA[i] = 1 + (int32_t) ((i * 37) % 10000);
        for (size_t i = 0; i < longB.size(); ++i) longB[i] = 2 + (int32_t) ((i * 91) % 10000);
        const std::vector<int32_t> probeA = {901, 902, 903}, probeB = {904, 905, 906};
        std::vector<int32_t> refLongA_picks, refLongB_picks, gotLongA_picks, gotLongB_picks;
        std::vector<std::vector<float>> refLongA_logits, refLongB_logits, gotLongA_logits, gotLongB_logits;
        check(nc.select_slot(0, err) && nc.reset(err), "(b2) reset slot 0 for long A reference");
        check(run_prefixed_seq(nc, longA, probeA, vocab, refLongA_picks, refLongA_logits, err),
              "(b2) long A reference");
        check(nc.reset(err), "(b2) reset slot 0 for long B reference");
        check(run_prefixed_seq(nc, longB, probeB, vocab, refLongB_picks, refLongB_logits, err),
              "(b2) long B reference");
        check(nc.select_slot(0, err) && nc.reset(err), "(b2) reset slot 0");
        check(nc.select_slot(1, err) && nc.reset(err), "(b2) reset slot 1");
        check(nc.select_slot(0, err), "(b2) slot 0 long prefill");
        check(nc.forward(longA.data(), (int64_t) longA.size(), nullptr, err), "(b2) slot 0 long A prefill");
        check(nc.select_slot(1, err), "(b2) slot 1 long prefill");
        check(nc.forward(longB.data(), (int64_t) longB.size(), nullptr, err), "(b2) slot 1 long B prefill");
        check(nc.select_slot(0, err), "(b2) slot 0 long probes");
        check(run_seq(nc, probeA, vocab, gotLongA_picks, gotLongA_logits, err), "(b2) slot 0 long A probes");
        check(nc.select_slot(1, err), "(b2) slot 1 long probes");
        check(run_seq(nc, probeB, vocab, gotLongB_picks, gotLongB_logits, err), "(b2) slot 1 long B probes");
        check(gotLongA_picks == refLongA_picks, "(b2) long A picks isolate the indexer cache");
        check(gotLongB_picks == refLongB_picks, "(b2) long B picks isolate the indexer cache");
        same_logits(gotLongA_logits, refLongA_logits, "(b2) long A logits isolate the indexer cache");
        same_logits(gotLongB_logits, refLongB_logits, "(b2) long B logits isolate the indexer cache");

        // (c) per-slot save/restore replay is bit-identical, even with slot 1 active in between
        check(nc.select_slot(0, err) && nc.reset(err), "(c) reset slot 0");
        check(nc.select_slot(1, err) && nc.reset(err), "(c) reset slot 1");
        check(nc.select_slot(0, err), "(c) back to slot 0");

        const std::vector<int32_t> prefix = {7, 77, 777};
        const std::vector<int32_t> suffix = {88, 888};
        for (int32_t tok : prefix) {
            int32_t pick = -1;
            if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(c) prefix forward"); break; }
        }
        const int64_t save_pos = nc.pos();
        std::vector<std::vector<uint8_t>> saved;
        std::vector<uint8_t> typesize;
        check(nc.save(save_pos, saved, typesize, err), "(c) save slot 0");

        std::vector<int32_t> exp_picks;
        std::vector<std::vector<float>> exp_logits;
        check(run_seq(nc, suffix, vocab, exp_picks, exp_logits, err), "(c) suffix run (expected)");

        // disturb: run slot 1, then come back
        check(nc.select_slot(1, err), "(c) select slot 1");
        for (int32_t tok : seqB) {
            int32_t pick = -1;
            if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(c) slot1 forward"); break; }
        }
        check(nc.select_slot(0, err), "(c) back to slot 0");

        check(nc.restore(save_pos, saved, err), "(c) restore slot 0");
        check(nc.pos() == save_pos, "(c) pos restored");
        std::vector<int32_t> got_picks;
        std::vector<std::vector<float>> got_logits;
        check(run_seq(nc, suffix, vocab, got_picks, got_logits, err), "(c) replay run");
        check(got_picks == exp_picks, "(c) replay picks bit-identical");
        same_logits(got_logits, exp_logits, "(c) replay logits bit-identical");

        // (d) a snap/rollback on slot 0 leaves slot 1's subsequent output bit-identical
        const int32_t probe = 999;
        int32_t ref_probe_pick = -1;
        std::vector<float> ref_probe_logits((size_t) vocab);
        {
            // setup: prefix on slot 0, seqB on slot 1, then probe slot 1 -> reference
            check(nc.select_slot(0, err) && nc.reset(err), "(d) reset slot 0");
            check(nc.select_slot(1, err) && nc.reset(err), "(d) reset slot 1");
            check(nc.select_slot(0, err), "(d) slot 0");
            for (int32_t tok : prefix) {
                int32_t pick = -1;
                if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(d) slot0 prefix"); break; }
            }
            check(nc.select_slot(1, err), "(d) slot 1");
            for (int32_t tok : seqB) {
                int32_t pick = -1;
                if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(d) slot1 prefix"); break; }
            }
            check(nc.forward(&probe, 1, true, &ref_probe_pick, ref_probe_logits.data(), false, err),
                  "(d) slot1 probe (reference)");
        }
        {
            // same setup, but snap+rollback on slot 0 before probing slot 1
            check(nc.select_slot(0, err) && nc.reset(err), "(d) reset slot 0 (2)");
            check(nc.select_slot(1, err) && nc.reset(err), "(d) reset slot 1 (2)");
            check(nc.select_slot(0, err), "(d) slot 0 (2)");
            for (int32_t tok : prefix) {
                int32_t pick = -1;
                if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(d) slot0 prefix (2)"); break; }
            }
            check(nc.select_slot(1, err), "(d) slot 1 (2)");
            for (int32_t tok : seqB) {
                int32_t pick = -1;
                if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(d) slot1 prefix (2)"); break; }
            }
            // snap+rollback on slot 0 only
            check(nc.select_slot(0, err), "(d) slot 0 for snap");
            const int64_t p0 = nc.pos();
            const std::vector<int32_t> window = {5, 6, 7};
            std::vector<int32_t> win_picks(window.size());
            check(nc.forward(window.data(), (int64_t) window.size(), true, win_picks.data(), nullptr, true, err),
                  "(d) slot0 snap window");
            check(nc.rollback(p0, 1, err), "(d) slot0 rollback");
            // slot 1's probe must be bit-identical to the reference
            check(nc.select_slot(1, err), "(d) slot 1 for probe");
            int32_t got_probe_pick = -1;
            std::vector<float> got_probe_logits((size_t) vocab);
            check(nc.forward(&probe, 1, true, &got_probe_pick, got_probe_logits.data(), false, err),
                  "(d) slot1 probe (after slot0 snap/rollback)");
            check(got_probe_pick == ref_probe_pick, "(d) slot1 probe pick bit-identical");
            same_logits({got_probe_logits}, {ref_probe_logits}, "(d) slot1 probe logits bit-identical");
        }

        // (e) per-slot allowed-tokens state does not leak: a mask on slot 0 must not affect slot 1
        const int32_t forced = 42;
        const size_t words = (size_t) ((vocab + 31) / 32);
        std::vector<uint32_t> mask(words, 0);
        mask[(size_t) (forced / 32)] |= (1u << (forced % 32));
        const int32_t eprobe = 7;
        int32_t ref_e_pick = -1;
        {
            // reference: slot 1's natural pick, no mask anywhere
            check(nc.select_slot(0, err) && nc.reset(err), "(e) reset slot 0");
            check(nc.select_slot(1, err) && nc.reset(err), "(e) reset slot 1");
            check(nc.forward(&eprobe, 1, true, &ref_e_pick, nullptr, false, err), "(e) slot1 ref forward");
        }
        {
            // set the mask on slot 0 only; slot 0 must pick `forced`, slot 1 must match the reference
            check(nc.select_slot(0, err) && nc.reset(err), "(e) reset slot 0 (2)");
            check(nc.select_slot(1, err) && nc.reset(err), "(e) reset slot 1 (2)");
            check(nc.select_slot(0, err), "(e) slot 0 for mask");
            check(nc.set_allowed(mask.data(), 1, err), "(e) set_allowed on slot 0");
            int32_t pick0 = -1;
            check(nc.forward(&eprobe, 1, true, &pick0, nullptr, false, err), "(e) slot0 forward");
            check(pick0 == forced, "(e) slot0 pick forced by its own mask");
            check(nc.select_slot(1, err), "(e) slot 1");
            int32_t pick1 = -1;
            check(nc.forward(&eprobe, 1, true, &pick1, nullptr, false, err), "(e) slot1 forward");
            check(pick1 == ref_e_pick, "(e) slot1 pick unaffected by slot0 mask");
            // clear slot 0's mask for cleanliness
            check(nc.select_slot(0, err), "(e) slot 0 clear");
            check(nc.set_allowed(nullptr, 0, err), "(e) clear slot0 mask");
        }

        // (f) v2 restores the active slot's sampler/history/bias/allowed state, rejects wrong-slot and malformed
        // restores before mutation, and still reads a legacy 24-byte snapshot.
        check(nc.select_slot(0, err) && nc.reset(err), "(f) reset slot 0");
        check(nc.select_slot(1, err) && nc.reset(err), "(f) reset slot 1");
        check(nc.select_slot(0, err), "(f) select slot 0");
        nc.set_sampler(sampled(123));
        const int32_t history[] = {7, 77, 777};
        nc.set_history(history, 3);
        std::vector<float> bias((size_t) vocab, 0.0f);
        bias[(size_t) forced] = 50.0f;
        check(nc.set_logit_bias(bias, err), "(f) set slot 0 bias");
        check(nc.forward(prefix.data(), (int64_t) prefix.size(), nullptr, err), "(f) slot 0 prefix");
        const int64_t v2_pos = nc.pos();
        std::vector<std::vector<uint8_t>> v2_parts;
        std::vector<uint8_t> v2_types;
        check(nc.save(v2_pos, v2_parts, v2_types, err), "(f) save complete slot 0 state");
        const NemoChonk::StateBytes v2_bytes = nc.state_bytes_by_category(v2_pos);
        check(v2_bytes.total == parts_bytes(v2_parts) && nc.state_bytes(v2_pos) == v2_bytes.total,
              "(f) category total equals serialized bytes");
        check(v2_bytes.meta == 96 && v2_bytes.sampler == 67 && v2_bytes.history == sizeof history &&
                  v2_bytes.bias == (size_t) vocab * sizeof(float),
              "(f) metadata and sampling categories have their encoded sizes");
        std::vector<int32_t> v2_exp_picks;
        std::vector<std::vector<float>> v2_exp_logits;
        check(run_seq(nc, suffix, vocab, v2_exp_picks, v2_exp_logits, err), "(f) expected suffix");

        // Poison the active slot as well as the other one: disturbing only slot 1 cannot detect omitted tail state.
        strata::kernels::SamplerParams poison_sampler = sampled(999);
        poison_sampler.greedy = true;
        poison_sampler.temperature = 0.0f;
        poison_sampler.penalty_repeat = 1.0f;
        poison_sampler.penalty_last_n = 0;
        nc.set_sampler(poison_sampler);
        nc.set_history(nullptr, 0);
        check(nc.set_logit_bias(std::vector<float>{}, err), "(f) clear active bias");
        int32_t poison_pick = -1;
        check_err(nc.forward(&probe, 1, true, &poison_pick, nullptr, false, err), "(f) poison active slot", err);
        check(nc.select_slot(1, err), "(f) select disturbing slot");
        strata::kernels::SamplerParams other_sampler = sampled(456);
        other_sampler.penalty_last_n = 0;
        nc.set_sampler(other_sampler);
        for (int32_t tok : seqB) {
            int32_t pick = -1;
            if (!nc.forward(&tok, 1, true, &pick, nullptr, false, err)) { check(false, "(f) disturb slot 1"); break; }
        }
        check(nc.select_slot(0, err) && nc.restore(v2_pos, v2_parts, err), "(f) restore poisoned active slot");
        check(nc.pos() == v2_pos, "(f) v2 position restored");
        std::vector<int32_t> v2_got_picks;
        std::vector<std::vector<float>> v2_got_logits;
        check(run_seq(nc, suffix, vocab, v2_got_picks, v2_got_logits, err), "(f) replay suffix");
        check(v2_got_picks == v2_exp_picks, "(f) sampler/history/bias replay picks bit-identical");
        same_logits(v2_got_logits, v2_exp_logits, "(f) replay logits bit-identical");

        std::fill(mask.begin(), mask.end(), 0);
        mask[(size_t) (forced / 32)] |= (1u << (forced % 32));
        check(nc.set_allowed(mask.data(), 1, err), "(f) set allowed mask before save");
        const int64_t allowed_pos = nc.pos();
        std::vector<std::vector<uint8_t>> allowed_parts;
        std::vector<uint8_t> allowed_types;
        check(nc.save(allowed_pos, allowed_parts, allowed_types, err), "(f) save allowed mask");
        const NemoChonk::StateBytes allowed_bytes = nc.state_bytes_by_category(allowed_pos);
        check(allowed_bytes.allowed == words * sizeof(uint32_t) && allowed_bytes.total == parts_bytes(allowed_parts),
              "(f) allowed bytes are included in the exact total");
        int32_t allowed_exp = -1;
        check(nc.forward(&eprobe, 1, true, &allowed_exp, nullptr, false, err), "(f) expected masked pick");
        check(allowed_exp == forced, "(f) saved mask forces the expected pick");
        check(nc.set_allowed(nullptr, 0, err), "(f) clear active mask");
        check(nc.forward(&probe, 1, true, &poison_pick, nullptr, false, err), "(f) poison past allowed save");
        check(nc.restore(allowed_pos, allowed_parts, err), "(f) restore allowed mask");
        int32_t allowed_got = -1;
        check(nc.forward(&eprobe, 1, true, &allowed_got, nullptr, false, err), "(f) replay masked pick");
        check(allowed_got == forced, "(f) allowed mask round-trips");

        // A slot-0 snapshot refused on slot 1 must leave slot 1's continuation bit-identical.
        check(nc.select_slot(1, err), "(f) select other slot for wrong-slot restore");
        const int64_t other_pos = nc.pos();
        std::vector<std::vector<uint8_t>> other_parts;
        std::vector<uint8_t> other_types;
        check(nc.save(other_pos, other_parts, other_types, err), "(f) save other slot");
        int32_t other_exp = -1;
        std::vector<float> other_exp_logits((size_t) vocab);
        check(nc.forward(&probe, 1, true, &other_exp, other_exp_logits.data(), false, err),
              "(f) other slot expected probe");
        check(nc.restore(other_pos, other_parts, err), "(f) rewind other slot");
        check(!nc.restore(v2_pos, v2_parts, err), "(f) wrong-slot restore rejected");
        check(nc.pos() == other_pos, "(f) wrong-slot refusal does not move the position");
        int32_t other_got = -1;
        std::vector<float> other_got_logits((size_t) vocab);
        check(nc.forward(&probe, 1, true, &other_got, other_got_logits.data(), false, err),
              "(f) other slot probe after refusal");
        check(other_got == other_exp, "(f) wrong-slot refusal leaves picks bit-identical");
        same_logits({other_got_logits}, {other_exp_logits}, "(f) wrong-slot refusal leaves logits bit-identical");

        const int64_t format_pos = nc.pos();
        std::vector<std::vector<uint8_t>> format_parts;
        std::vector<uint8_t> format_types;
        check(nc.save(format_pos, format_parts, format_types, err), "(f) save before malformed restore");
        int32_t format_exp = -1;
        std::vector<float> format_exp_logits((size_t) vocab);
        check(nc.forward(&eprobe, 1, true, &format_exp, format_exp_logits.data(), false, err),
              "(f) expected post-format probe");
        check(nc.restore(format_pos, format_parts, err), "(f) rewind before malformed restore");
        std::vector<std::vector<uint8_t>> malformed = format_parts;
        check(!malformed.empty() && malformed[0].size() > 24, "(f) v2 header has a magic tail");
        if (!malformed.empty() && malformed[0].size() > 24) malformed[0][24] ^= 0xff;
        check(!nc.restore(format_pos, malformed, err), "(f) malformed v2 header rejected");
        check(nc.pos() == format_pos, "(f) malformed refusal does not move the position");
        std::vector<std::vector<uint8_t>> bad_pend = format_parts;
        check(!bad_pend.empty() && bad_pend[0].size() > 16, "(f) v2 header has pend_ok");
        if (!bad_pend.empty() && bad_pend[0].size() > 16) bad_pend[0][16] = 2;
        check(!nc.restore(format_pos, bad_pend, err), "(f) invalid pend_ok is rejected");
        check(nc.pos() == format_pos, "(f) pend_ok refusal does not move the position");
        int32_t format_got = -1;
        std::vector<float> format_got_logits((size_t) vocab);
        check(nc.forward(&eprobe, 1, true, &format_got, format_got_logits.data(), false, err),
              "(f) probe after malformed refusal");
        check(format_got == format_exp, "(f) malformed refusal leaves picks bit-identical");
        same_logits({format_got_logits}, {format_exp_logits}, "(f) malformed refusal leaves logits bit-identical");
        std::vector<std::vector<uint8_t>> trailing = format_parts;
        trailing.emplace_back(1, 0);
        check(!nc.restore(format_pos, trailing, err), "(f) direct device restore rejects an opaque trailing part");

        // Strip the v2 header and four sampling tails to make a genuine legacy device snapshot.  Slot 1 had no
        // history/bias/allowed state, and its sampler is reset to the saved values because legacy cannot restore them.
        check(nc.set_logit_bias(std::vector<float>{}, err) && nc.set_allowed(nullptr, 0, err),
              "(f) clear legacy-absent sampling state");
        nc.set_history(nullptr, 0);
        nc.set_sampler(other_sampler);
        if (other_parts.size() >= 5 && other_parts[0].size() >= 24) {
            std::vector<std::vector<uint8_t>> legacy;
            legacy.emplace_back(other_parts[0].begin(), other_parts[0].begin() + 24);
            legacy.insert(legacy.end(), other_parts.begin() + 1, other_parts.end() - 4);
            check(nc.restore(other_pos, legacy, err), "(f) legacy 24-byte snapshot restores");
            check(nc.pos() == other_pos, "(f) legacy position restored");
            int32_t legacy_got = -1;
            std::vector<float> legacy_got_logits((size_t) vocab);
            check(nc.forward(&probe, 1, true, &legacy_got, legacy_got_logits.data(), false, err),
                  "(f) legacy replay probe");
            check(legacy_got == other_exp, "(f) legacy replay pick bit-identical");
            same_logits({legacy_got_logits}, {other_exp_logits}, "(f) legacy replay logits bit-identical");
        } else {
            check(false, "(f) legacy fixture shape");
        }

        const char* verdict = g_fail ? "FAILED" : "all ok";
        std::printf("nc_slot_test: %s (failures: %d)\n", verdict, g_fail);
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_slot_test: %s\n", e.what());
        return 1;
    }
}
