// SPDX-License-Identifier: LGPL-3.0-or-later
// nc_plain_slot_test MODEL.gguf MTP.gguf: PlainModel's two time-sliced NemoChonk requests (GPU window).
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/runtime.hpp"
#include "strata/program/phase_sampling.hpp"
#include "../core/nemochonk_snapshot.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::core::PlainModel;
using strata::core::PlainOptions;
using strata::core::Runtime;
using strata::kernels::SamplerParams;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("  FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void require(bool ok, const std::string& what, const std::string& err) {
    if (!ok) throw std::runtime_error(what + (err.empty() ? "" : ": " + err));
}

struct Round {
    std::vector<int32_t> emitted;
    int64_t pending_pos = -1;
    std::vector<int32_t> drafts;
};

void compare_round(const Round& expected, const Round& got, const std::string& what) {
    check(expected.emitted == got.emitted, what + " emitted tokens");
    check(expected.pending_pos == got.pending_pos, what + " pending position");
    check(expected.drafts == got.drafts, what + " pending drafts");
    if (expected.emitted != got.emitted) {
        std::printf("    expected emitted:");
        for (int32_t t : expected.emitted) std::printf(" %d", t);
        std::printf("\n    got emitted:");
        for (int32_t t : got.emitted) std::printf(" %d", t);
        std::printf("\n");
    }
    if (expected.drafts != got.drafts) {
        std::printf("    expected drafts:");
        for (int32_t t : expected.drafts) std::printf(" %d", t);
        std::printf("\n    got drafts:");
        for (int32_t t : got.drafts) std::printf(" %d", t);
        std::printf("\n");
    }
}

SamplerParams sampled(uint64_t seed) {
    SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.top_k = 20;
    sp.top_p = 0.95f;
    sp.min_p = 0.0f;
    sp.seed = seed;
    sp.penalty_last_n = 0;
    sp.logit_bias = nullptr;
    sp.allowed = nullptr;
    return sp;
}

bool start_request(PlainModel& model, const std::vector<int32_t>& tokens, const SamplerParams& sp,
                   int32_t& first, std::string& err) {
    if (!model.reset(err)) return false;
    model.set_sampler(sp);
    first = -1;
    if (!model.prompt(tokens.data(), (int64_t) tokens.size(), 0, &first, nullptr, err)) return false;
    return model.spec_start(first, (int64_t) tokens.size(), err);
}

bool step_request(PlainModel& model, Round& round, std::string& err) {
    int32_t emitted[16] = {};
    int n_emit = 0;
    if (!model.spec_step({}, 4, emitted, n_emit, nullptr, err)) return false;
    round.emitted.assign(emitted, emitted + n_emit);
    round.pending_pos = model.pending_pos();
    round.drafts = model.pending_drafts();
    return true;
}

// Force every proposed row to be accepted, so the copy gate's confirmed streak advances deterministically.
bool copy_step(PlainModel& model, int32_t pending, const std::vector<int32_t>& ext, int32_t bonus,
               Round& round, std::string& err) {
    std::vector<int32_t> win{pending};
    win.insert(win.end(), ext.begin(), ext.end());
    int32_t follow[16] = {};
    for (size_t i = 0; i + 1 < win.size(); ++i) follow[i] = win[i + 1];
    follow[win.size() - 1] = bonus;
    int32_t emitted[16] = {};
    int n_emit = 0;
    if (!model.spec_step({}, 4, emitted, n_emit, nullptr, err, follow, ext.data(), (int) ext.size(), 0, false))
        return false;
    if (n_emit <= 0) {
        err = "copy window emitted no token";
        return false;
    }
    round.emitted.assign(emitted, emitted + n_emit);
    round.pending_pos = model.pending_pos();
    round.drafts = model.pending_drafts();
    return true;
}

// Force a first-row mismatch: both proposals are offered, but only the first comparison can execute.
bool mismatch_step(PlainModel& model, const std::vector<int32_t>& ext, int32_t first_pick,
                   Round& round, std::string& err) {
    if (ext.empty() || ext.size() >= 16 || first_pick == ext[0]) {
        err = "mismatch window needs 1..15 proposals and a different first pick";
        return false;
    }
    int32_t follow[16] = {};
    follow[0] = first_pick;
    int32_t emitted[16] = {};
    int n_emit = 0;
    if (!model.spec_step({}, 4, emitted, n_emit, nullptr, err, follow, ext.data(), (int) ext.size(), 0, false))
        return false;
    round.emitted.assign(emitted, emitted + n_emit);
    round.pending_pos = model.pending_pos();
    round.drafts = model.pending_drafts();
    return true;
}

void print_actual_memory() {
    for (int dev = 0; dev < 2; ++dev) {
        strata::core::OnDevice on(dev);
        size_t free_bytes = 0, total_bytes = 0;
        require(strata::gpu::mem_info(&free_bytes, &total_bytes), "gpu mem_info", "");
        std::printf("NC_CHECKPOINT_MEMORY dev=%d used_mib=%zu free_mib=%zu total_mib=%zu\n", dev,
                    (total_bytes - free_bytes) >> 20, free_bytes >> 20, total_bytes >> 20);
    }
}

void run_cow_tests(PlainModel& model, const std::vector<int32_t>& a, const std::vector<int32_t>& b,
                   const SamplerParams& sp_a, const SamplerParams& sp_b, std::string& err) {
    int32_t first_a = -1, first_b = -1;
    require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, first_a, err), "COW PlainModel start A", err);
    const int64_t tokens = model.pending_pos();
    const auto before = model.nc_cow_stats();
    PlainModel::NcCowSnapshot snap;
    require(model.nc_save_cow(tokens, snap, err), "COW PlainModel save A", err);
    const auto captured = model.nc_cow_stats();
    check(captured.captures == before.captures + 1 && captured.clone_sets == before.clone_sets &&
              captured.clone_bytes == before.clone_bytes,
          "PlainModel COW capture adds no clone");
    check(snap.handle.valid() && snap.slot == 0 && snap.tokens == tokens && snap.host_bytes == snap.host_part.size() &&
              snap.device_total() > 0 && snap.device_bytes.size() == 2,
          "PlainModel COW snapshot metadata and separate budgets");
    size_t device_sum = 0;
    for (const auto& entry : snap.device_bytes) device_sum += entry.second;
    check(device_sum == snap.device_total(), "PlainModel COW per-device budget sum");
    strata::core::nc_snapshot::HostState host;
    require(strata::core::nc_snapshot::read_host_part(snap.host_part, host), "COW PlainModel host part", err);
    check(host.slot == 0 && host.pending_pos == tokens && host.drafts == model.pending_drafts(),
          "PlainModel COW host pending state and drafts");

    Round ref_a1, ref_a2;
    require(step_request(model, ref_a1, err) && step_request(model, ref_a2, err), "COW PlainModel reference A", err);
    check(model.nc_cow_stats().clone_sets == captured.clone_sets + 2,
          "PlainModel first mutation clones both device stages");
    Round poison;
    require(model.nc_select_slot(1, err) && start_request(model, b, sp_b, first_b, err) &&
                step_request(model, poison, err),
            "COW PlainModel disturb B", err);
    require(model.nc_select_slot(0, err), "return to COW PlainModel A", err);
    PlainModel::NcCowSnapshot bad = snap;
    bad.host_part[24] ^= 0xff;
    const int64_t before_bad = model.pending_pos();
    check(!model.nc_restore_cow(bad, err), "PlainModel malformed COW host state is refused");
    check(model.pending_pos() == before_bad, "PlainModel malformed COW refusal preserves host position");
    require(model.nc_restore_cow(snap, err), "COW PlainModel restore A", err);
    check(model.pending_pos() == tokens && model.sampler().seed == sp_a.seed && !model.pending_drafts().empty(),
          "PlainModel COW restores pending position, sampler, and drafts");
    Round got_a1, got_a2;
    require(step_request(model, got_a1, err) && step_request(model, got_a2, err), "COW PlainModel replay A", err);
    compare_round(ref_a1, got_a1, "PlainModel COW first replay window");
    compare_round(ref_a2, got_a2, "PlainModel COW second replay window");

    require(model.nc_select_slot(1, err), "select COW PlainModel B", err);
    const int64_t b_tokens = model.pending_pos();
    PlainModel::NcCowSnapshot snap_b;
    require(model.nc_save_cow(b_tokens, snap_b, err), "COW PlainModel save B", err);
    Round b_ref, b_got;
    require(step_request(model, b_ref, err), "COW PlainModel B reference", err);
    require(model.nc_restore_cow(snap_b, err), "COW PlainModel rewind B", err);
    check(!model.nc_restore_cow(snap, err), "PlainModel cross-slot COW restore is refused");
    check(model.pending_pos() == b_tokens, "PlainModel wrong-slot COW refusal preserves B position");
    require(step_request(model, b_got, err), "COW PlainModel B replay", err);
    compare_round(b_ref, b_got, "PlainModel wrong-slot refusal leaves B bit-identical");

    require(model.nc_select_slot(0, err) && model.nc_restore_cow(snap, err), "COW PlainModel mid-verify setup", err);
    require(model.spec_start(first_a, tokens + 1, err, true), "COW PlainModel make mid-verify state", err);
    PlainModel::NcCowSnapshot mid;
    check(!model.nc_save_cow(tokens, mid, err), "PlainModel mid-verify COW save is refused");
    require(model.nc_restore_cow(snap, err), "COW PlainModel restore after mid-verify refusal", err);

    require(start_request(model, a, sp_a, first_a, err), "COW PlainModel gate start", err);
    Round gate_first, gate_ref, gate_got;
    require(copy_step(model, first_a, {101, 102}, 9001, gate_first, err), "COW PlainModel first copy window", err);
    const int64_t gate_tokens = model.pending_pos();
    PlainModel::NcCowSnapshot gate_snap;
    require(model.nc_save_cow(gate_tokens, gate_snap, err), "COW PlainModel gate save", err);
    require(copy_step(model, gate_first.emitted.back(), {103, 104}, 9002, gate_ref, err),
            "COW PlainModel gate reference", err);
    check(gate_ref.drafts.empty(), "PlainModel COW gate reference skips the second draft chain");
    require(model.nc_restore_cow(gate_snap, err), "COW PlainModel gate restore", err);
    require(copy_step(model, gate_first.emitted.back(), {103, 104}, 9002, gate_got, err),
            "COW PlainModel gate replay", err);
    compare_round(gate_ref, gate_got, "PlainModel COW preserves the lazy draft gate");
    check(gate_got.drafts.empty(), "PlainModel COW gate replay skips the second draft chain");

    const int64_t last_tokens = model.pending_pos();
    PlainModel::NcCowSnapshot invalid;
    require(model.nc_save_cow(last_tokens, invalid, err), "COW PlainModel invalidation save", err);
    model.nc_invalidate_cow();
    check(!invalid.handle.valid(), "PlainModel COW invalidation marks the handle invalid");
    check(!model.nc_restore_cow(invalid, err), "PlainModel invalidated COW restore is refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: nc_plain_slot_test MODEL.gguf MTP.gguf\n");
        return 2;
    }
    try {
        // The test is explicitly opt-in; the production default remains NC_SLOTS=1.
        setenv("NC_SLOTS", "2", 1);
        setenv("NC_MAX_T", "4", 1);
        setenv("NC_WARMUP", "1", 1);
        setenv("NC_MTP_LAZY", "1", 1);
        setenv("NC_MTP_LAZY_STREAK", "2", 1);
        if (std::getenv("NC_COW_TEST") != nullptr) setenv("NC_COW", "1", 1);
        PlainOptions opt;
        opt.gguf = argv[1];
        opt.mtp_gguf = argv[2];
        const char* memory_cells = std::getenv("NC_MEMORY_CELLS");
        opt.max_cells = memory_cells != nullptr ? std::atoll(memory_cells) : 4096;
        opt.max_t = 4;
        opt.split_at = {21};
        opt.pipeline_windows = 0;
        opt.spec = 3;
        opt.draft = "mtp";
        std::string err;
        require(Runtime::count() >= 2, "nc_plain_slot_test requires at least two compute GPUs", err);
        PlainModel model;
        require(model.load(opt, err), "load", err);
        check(model.nc_slot_count() == 2, "two NemoChonk slots");
        check(model.nc_slot() == 0, "slot zero is initially selected");
        check(model.batch_slot_count() == 0, "dense batching stays disabled");
        check(model.window_drafts() > 0, "MTP drafts are active");
        check(!model.nc_select_slot(-1, err), "negative slot is rejected");
        check(!model.nc_select_slot(2, err), "slot past the end is rejected");
        require(model.nc_select_slot(0, err), "reselect slot zero", err);

        const std::vector<int32_t> a{1, 100, 200, 300, 400, 500, 600, 700};
        const std::vector<int32_t> b{2, 150, 250, 350, 450, 550, 650, 750, 850};
        const SamplerParams sp_a = sampled(123);
        const SamplerParams sp_b = sampled(456);
        if (std::getenv("NC_CHECKPOINT_MEMORY_ONLY") != nullptr) {
            const int vocab = (int) model.vocab();
            const size_t words = (size_t) ((vocab + 31) / 32);
            std::vector<int32_t> history(strata::kernels::kPenaltyWindowCap, 7);
            std::vector<float> bias((size_t) vocab, 0.0f);
            bias[42] = 50.0f;
            std::vector<uint32_t> allowed(4 * words, 0);
            int32_t first = -1;
            require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, first, err),
                    "memory request A", err);
            require(model.nc_select_slot(1, err) && start_request(model, b, sp_b, first, err),
                    "memory request B", err);
            for (int slot = 0; slot < 2; ++slot) {
                require(model.nc_select_slot(slot, err), "select memory slot", err);
                SamplerParams sp = slot == 0 ? sp_a : sp_b;
                sp.penalty_last_n = strata::kernels::kPenaltyWindowCap;
                sp.penalty_repeat = 1.1f;
                model.set_sampler(sp);
                require(model.set_history(history.data(), (int) history.size(), err), "set memory history", err);
                require(model.set_logit_bias(bias, err), "set memory bias", err);
                require(model.set_allowed_rows(allowed.data(), 4, err), "set memory allowed rows", err);
                const size_t total = model.state_bytes(opt.max_cells);
                const size_t host = strata::core::nc_snapshot::kHostFixedBytes +
                                    model.pending_drafts().size() * sizeof(int32_t);
                require(total >= host, "host bytes fit in the checkpoint total", "");
                std::printf("NC_CHECKPOINT_MEMORY slot=%d cells=%lld device_total=%zu host=%zu total=%zu drafts=%zu\n",
                            slot, (long long) opt.max_cells, total - host, host, total, model.pending_drafts().size());
            }
            print_actual_memory();
            return 0;
        }
        if (std::getenv("NC_COW_TEST") != nullptr) {
            run_cow_tests(model, a, b, sp_a, sp_b, err);
            std::printf("nc_plain_slot_test COW: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
            return failures ? 1 : 0;
        }
        int32_t first_a = -1, first_b = -1;
        Round ref_a1, ref_a2, ref_b1, ref_b2;

        // Independent references: each request runs alone on slot zero with its own sampled chain.
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, first_a, err) &&
                    step_request(model, ref_a1, err) && step_request(model, ref_a2, err),
                "reference A", err);
        const int32_t reference_first_a = first_a;
        require(model.nc_select_slot(0, err) && start_request(model, b, sp_b, first_b, err) &&
                    step_request(model, ref_b1, err) && step_request(model, ref_b2, err),
                "reference B", err);
        const int32_t reference_first_b = first_b;

        // Interleave the same requests.  A's second window runs only after B has prompted, sampled, and drafted.
        Round got_a1, got_a2, got_b1, got_b2;
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, first_a, err) &&
                    step_request(model, got_a1, err),
                "interleaved A first window", err);
        check(first_a == reference_first_a, "A prompt pick matches its reference");
        require(model.nc_select_slot(1, err), "select B slot", err);
        require(start_request(model, b, sp_b, first_b, err) && step_request(model, got_b1, err),
                "interleaved B first window", err);
        check(first_b == reference_first_b, "B prompt pick matches its reference");
        require(model.nc_select_slot(0, err), "return to A slot", err);
        check(model.sampler().seed == sp_a.seed, "A sampler record is restored");
        require(step_request(model, got_a2, err), "interleaved A second window", err);
        require(model.nc_select_slot(1, err), "return to B slot", err);
        check(model.sampler().seed == sp_b.seed, "B sampler record is restored after A");
        require(step_request(model, got_b2, err), "interleaved B second window", err);

        compare_round(ref_a1, got_a1, "A first window");
        compare_round(ref_a2, got_a2, "A second window after B disturbance");
        compare_round(ref_b1, got_b1, "B first window");
        compare_round(ref_b2, got_b2, "B second window after A disturbance");

        // Offered still counts both proposals after a first-row mismatch; evaluated counts only the comparison that ran.
        int32_t metric_first = -1;
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, metric_first, err),
                "metric mismatch start", err);
        int64_t offered_before = model.spec_drafted(), accepted_before = model.spec_accepted();
        int64_t evaluated_before = model.spec_evaluated();
        Round metric_mismatch;
        require(mismatch_step(model, {101, 102}, 10101, metric_mismatch, err), "metric mismatch window", err);
        check(model.spec_drafted() - offered_before == 2, "mismatch offers both drafts");
        check(model.spec_evaluated() - evaluated_before == 1, "mismatch evaluates only the first draft");
        check(model.spec_accepted() - accepted_before == 0, "mismatch accepts no draft");
        check(metric_mismatch.emitted.size() == 1, "mismatch stops after the first row");

        require(start_request(model, a, sp_a, metric_first, err), "metric accepted start", err);
        offered_before = model.spec_drafted();
        accepted_before = model.spec_accepted();
        evaluated_before = model.spec_evaluated();
        Round metric_accepted;
        require(copy_step(model, metric_first, {101, 102}, 9001, metric_accepted, err), "metric accepted window", err);
        check(model.spec_drafted() - offered_before == 2, "accepted window offers both drafts");
        check(model.spec_evaluated() - evaluated_before == 2, "accepted window evaluates both drafts");
        check(model.spec_accepted() - accepted_before == 2, "accepted window accepts both drafts");

        // Two confirmed copy windows make the lazy gate skip the second draft chain.  Run the same sequences solo and
        // interleaved so a shared or reset-on-switch gate streak cannot pass unnoticed.
        const std::vector<int32_t> a_ext1{101, 102}, a_ext2{103, 104};
        const std::vector<int32_t> b_ext1{201, 202}, b_ext2{203, 204};
        Round gate_ref_a1, gate_ref_a2, gate_ref_b1, gate_ref_b2;
        int32_t gate_first_a = -1, gate_first_b = -1;
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, gate_first_a, err) &&
                    copy_step(model, gate_first_a, a_ext1, 9001, gate_ref_a1, err) &&
                    copy_step(model, gate_ref_a1.emitted.back(), a_ext2, 9002, gate_ref_a2, err),
                "gate reference A", err);
        require(model.nc_select_slot(0, err) && start_request(model, b, sp_b, gate_first_b, err) &&
                    copy_step(model, gate_first_b, b_ext1, 9101, gate_ref_b1, err) &&
                    copy_step(model, gate_ref_b1.emitted.back(), b_ext2, 9102, gate_ref_b2, err),
                "gate reference B", err);
        check(!gate_ref_a1.drafts.empty(), "A first copy window keeps its MTP chain");
        check(gate_ref_a2.drafts.empty(), "A second copy window skips its MTP chain");
        check(!gate_ref_b1.drafts.empty(), "B first copy window keeps its MTP chain");
        check(gate_ref_b2.drafts.empty(), "B second copy window skips its MTP chain");

        Round gate_got_a1, gate_got_a2, gate_got_b1, gate_got_b2;
        int32_t gate_got_first_a = -1, gate_got_first_b = -1;
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, gate_got_first_a, err) &&
                    model.nc_select_slot(1, err) && start_request(model, b, sp_b, gate_got_first_b, err),
                "gate interleaved starts", err);
        require(model.nc_select_slot(0, err) &&
                    copy_step(model, gate_got_first_a, a_ext1, 9001, gate_got_a1, err) &&
                    model.nc_select_slot(1, err) &&
                    copy_step(model, gate_got_first_b, b_ext1, 9101, gate_got_b1, err) &&
                    model.nc_select_slot(0, err) &&
                    copy_step(model, gate_got_a1.emitted.back(), a_ext2, 9002, gate_got_a2, err) &&
                    model.nc_select_slot(1, err) &&
                    copy_step(model, gate_got_b1.emitted.back(), b_ext2, 9102, gate_got_b2, err),
                "gate interleaved windows", err);
        check(gate_got_first_a == gate_first_a, "gate A prompt pick matches its reference");
        check(gate_got_first_b == gate_first_b, "gate B prompt pick matches its reference");
        compare_round(gate_ref_a1, gate_got_a1, "gate A first copy window");
        compare_round(gate_ref_a2, gate_got_a2, "gate A second copy window after B");
        compare_round(gate_ref_b1, gate_got_b1, "gate B first copy window");
        compare_round(gate_ref_b2, gate_got_b2, "gate B second copy window after A");

        // A v2 checkpoint resumes the pending token, drafts, sampler, and per-slot gate, and includes the host part in
        // its byte total.  The expected rounds are the independent references above.
        PlainModel::Snapshot snap_a;
        int32_t ck_first_a = -1, ck_first_b = -1;
        require(model.nc_select_slot(0, err) && start_request(model, a, sp_a, ck_first_a, err),
                "checkpoint A start", err);
        const int64_t ck_tokens = model.pending_pos();
        require(model.save_state(ck_tokens, snap_a, err), "save A pending state", err);
        check(model.state_bytes(ck_tokens) == snap_a.bytes(), "checkpoint host bytes equal the serialized total");
        check(!model.pending_drafts().empty(), "checkpoint A starts with a pending draft chain");
        require(model.spec_start(ck_first_a, ck_tokens + 1, err, true), "make a mid-verify host state", err);
        PlainModel::Snapshot mid_verify;
        check(!model.save_state(ck_tokens, mid_verify, err), "mid-verify host state is not saveable");
        require(model.restore_state(snap_a, err), "restore after the mid-verify refusal", err);

        // Poison active A after the save, then restore it while B has an independent in-flight request.
        Round ck_poison;
        require(step_request(model, ck_poison, err) && start_request(model, b, sp_b, ck_first_b, err) &&
                    step_request(model, ck_poison, err),
                "poison active checkpoint slot", err);
        Round ck_b1, ck_b2;
        require(model.nc_select_slot(1, err) && start_request(model, b, sp_b, ck_first_b, err) &&
                    step_request(model, ck_b1, err),
                "checkpoint B first window", err);
        compare_round(ref_b1, ck_b1, "checkpoint B first window");
        require(model.nc_select_slot(0, err) && model.restore_state(snap_a, err),
                "restore A after active and other-slot disturbance", err);
        check(model.pending_pos() == ck_tokens, "checkpoint pending position restored");
        check(model.sampler().seed == sp_a.seed, "checkpoint sampler restored");
        check(!model.pending_drafts().empty(), "checkpoint pending drafts restored");
        Round ck_a1, ck_a2;
        require(step_request(model, ck_a1, err) && step_request(model, ck_a2, err),
                "checkpoint A replay windows", err);
        compare_round(ref_a1, ck_a1, "checkpoint A first replay window");
        compare_round(ref_a2, ck_a2, "checkpoint A second replay window");
        require(model.nc_select_slot(1, err) && step_request(model, ck_b2, err),
                "checkpoint B continuation after A restore", err);
        compare_round(ref_b2, ck_b2, "checkpoint B continuation after A restore");

        // A corrupt host pending position is refused before the device restore; the current continuation is unchanged.
        require(model.nc_select_slot(0, err), "select A for malformed host restore", err);
        PlainModel::Snapshot pre_bad;
        const int64_t pre_bad_tokens = model.pending_pos();
        require(model.save_state(pre_bad_tokens, pre_bad, err), "save before malformed host restore", err);
        Round bad_ref, bad_got;
        require(step_request(model, bad_ref, err), "expected post-refusal window", err);
        require(model.restore_state(pre_bad, err), "rewind before malformed host restore", err);
        PlainModel::Snapshot bad_host = snap_a;
        check(!bad_host.parts.empty() && bad_host.parts.back().size() >= 32, "host pending position is present");
        if (!bad_host.parts.empty() && bad_host.parts.back().size() >= 32) {
            const uint64_t wrong_pos = (uint64_t) (ck_tokens + 1);
            for (int i = 0; i < 8; ++i) bad_host.parts.back()[(size_t) 24 + i] = (uint8_t) (wrong_pos >> (8 * i));
        }
        check(!model.restore_state(bad_host, err), "mismatched host pending position is rejected");
        check(model.pending_pos() == pre_bad_tokens, "host format refusal does not move the pending position");
        require(step_request(model, bad_got, err), "post-refusal replay window", err);
        compare_round(bad_ref, bad_got, "host format refusal leaves the continuation bit-identical");

        // A slot-0 snapshot refused on slot 1 leaves B's next window bit-identical.
        require(model.nc_select_slot(1, err), "select B for wrong-slot host restore", err);
        PlainModel::Snapshot snap_b;
        const int64_t b_tokens = model.pending_pos();
        require(model.save_state(b_tokens, snap_b, err), "save B before wrong-slot restore", err);
        Round b3_ref, b3_got;
        require(step_request(model, b3_ref, err), "B expected post-refusal window", err);
        require(model.restore_state(snap_b, err), "rewind B before wrong-slot restore", err);
        const int64_t before_wrong = model.pending_pos();
        check(!model.restore_state(snap_a, err), "wrong-slot host restore is rejected");
        check(model.nc_slot() == 1 && model.pending_pos() == before_wrong,
              "wrong-slot host refusal leaves B selected and positioned");
        require(step_request(model, b3_got, err), "B post-refusal replay window", err);
        compare_round(b3_ref, b3_got, "wrong-slot host refusal leaves B bit-identical");

        // Strip the v2 metadata, four device tails, and host part to exercise the documented legacy drop behavior.
        require(model.nc_select_slot(0, err), "select A for legacy host restore", err);
        model.set_sampler(sp_a);
        PlainModel::Snapshot legacy;
        legacy.tokens = snap_a.tokens;
        const bool legacy_shape = snap_a.parts.size() >= 6 && snap_a.typesize.size() == snap_a.parts.size() &&
                                  snap_a.parts[0].size() >= 24;
        check(legacy_shape, "legacy host fixture shape");
        if (legacy_shape) {
            legacy.parts.emplace_back(snap_a.parts[0].begin(), snap_a.parts[0].begin() + 24);
            legacy.typesize.push_back(0);
            legacy.parts.insert(legacy.parts.end(), snap_a.parts.begin() + 1, snap_a.parts.end() - 5);
            legacy.typesize.insert(legacy.typesize.end(), snap_a.typesize.begin() + 1, snap_a.typesize.end() - 5);

            // A failed legacy restore must not drop the live host pending state before device preflight passes.
            PlainModel::Snapshot pre_legacy;
            const int64_t pre_legacy_tokens = model.pending_pos();
            require(model.save_state(pre_legacy_tokens, pre_legacy, err), "save before failed legacy restore", err);
            Round legacy_ref, legacy_got;
            require(step_request(model, legacy_ref, err), "expected window after failed legacy restore", err);
            require(model.restore_state(pre_legacy, err), "rewind before failed legacy restore", err);
            const std::vector<int32_t> drafts_before = model.pending_drafts();
            check(!drafts_before.empty(), "failed legacy restore test starts with pending drafts");
            PlainModel::Snapshot bad_legacy = legacy;
            bad_legacy.parts[0][0] ^= 0xff;
            check(!model.restore_state(bad_legacy, err), "malformed legacy snapshot is rejected");
            check(model.pending_pos() == pre_legacy_tokens && model.pending_drafts() == drafts_before,
                  "failed legacy restore preserves host pending state");
            require(step_request(model, legacy_got, err), "replay after failed legacy restore", err);
            compare_round(legacy_ref, legacy_got, "failed legacy restore leaves the continuation bit-identical");

            require(model.restore_state(legacy, err), "legacy host snapshot restores", err);
            check(model.pending_drafts().empty(), "legacy restore drops pending drafts");
            Round legacy_round;
            require(step_request(model, legacy_round, err), "legacy dropped-pending step", err);
            check(legacy_round.emitted.empty(), "legacy restore drops the pending token");
        }

        require(model.nc_select_slot(1, err), "restore the phase-guard starting slot", err);
        strata::program::PhaseSampling phase;
        phase.think_temperature = 0.8f;
        model.set_phase_sampling(sp_b, phase, strata::program::SamplingPhase::Answer, false, 0);
        check(!model.nc_select_slot(0, err), "phase sampling cannot cross a slot switch");
        check(model.nc_slot() == 1, "a refused phase switch leaves the active slot unchanged");
        PlainModel::Snapshot phase_snap;
        const int64_t phase_pos = model.pending_pos();
        check(!model.save_state(phase_pos, phase_snap, err), "phase-active checkpoint save is refused");
        check(!model.restore_state(snap_b, err), "phase-active checkpoint restore is refused");
        check(model.pending_pos() == phase_pos, "phase-active refusals leave the pending position unchanged");
        SamplerParams edt = sp_b;
        edt.edt = true;
        model.set_phase_sampling(edt, strata::program::PhaseSampling{}, strata::program::SamplingPhase::Answer, false, 0);
        check(!model.save_state(phase_pos, phase_snap, err), "EDT-active checkpoint save is refused");
        check(!model.restore_state(snap_b, err), "EDT-active checkpoint restore is refused");
        check(model.pending_pos() == phase_pos, "EDT-active refusals leave the pending position unchanged");

        std::printf("nc_plain_slot_test: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nc_plain_slot_test: %s\n", e.what());
        return 1;
    }
}
