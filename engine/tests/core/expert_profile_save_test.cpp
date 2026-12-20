// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
// #477: --expert-profile-save's profile - rank_learned_profile's order (resident first, then the counted routing, then
// the profile the engine started from) and write_expert_profile's file, byte for byte tools/make_profile.py's format,
// read back by read_expert_profile.  CPU only: no device is touched.
#include "strata/core/expert_cache.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    std::vector<uint8_t> resident(12, 0);
    resident[5] = 1;              // (1, 1)
    resident[2] = 1;              // (0, 2)
    std::vector<double> heat(12, 0.0);
    heat[2] = 1.0;
    heat[5] = 7.0;
    heat[11] = 9.0;               // (2, 3): the hottest, but not resident
    heat[0] = 3.0;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = strata::core::rank_learned_profile(L, E, resident, heat, prior);
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "resident by heat, then the rest by heat, then the prior, then the index");
    // no counts at all: the resident ones, then the prior's order
    const std::vector<Pair> r0 = strata::core::rank_learned_profile(L, E, resident, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(0, 2) && r0[1] == Pair(1, 1) && r0[2] == Pair(2, 0) &&
          r0[3] == Pair(1, 3) && r0[4] == Pair(0, 1) && r0[5] == Pair(0, 0), "without heat: resident, then prior");

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "strata_profile_save_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(strata::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the bytes make_profile.write_profile would write for the same ranking
    std::vector<uint8_t> want(4);
    std::memcpy(want.data(), "STRP", 4);
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is make_profile.py's format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    check(strata::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0, "replaced");
    check(!strata::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(strata::core::read_expert_profile(path, L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");

    const std::string live = path + ".live";
    std::vector<double> live_heat(12);
    for (size_t i = 0; i < live_heat.size(); ++i) live_heat[i] = (double) i;
    live_heat[0] = -1.0;                       // clamped to zero
    live_heat[2] = 1.9;                        // truncated to one, as the profile's FREQ trailer does
    auto live_bytes = [&]() {
        std::vector<uint8_t> out(4);
        std::memcpy(out.data(), "FREQ", 4);
        for (double v : live_heat) {
            const uint32_t n = v <= 0 ? 0 : (uint32_t) v;
            for (int b = 0; b < 4; ++b) out.push_back((uint8_t) (n >> (8 * b)));
        }
        return out;
    };
    auto read_live = [&]() {
        std::vector<uint8_t> out(live_bytes().size());
        if (std::FILE* f = std::fopen(live.c_str(), "rb")) {
            out.resize(std::fread(out.data(), 1, out.size(), f));
            std::fclose(f);
        }
        return out;
    };
    check(strata::core::write_expert_usage(live, L, E, live_heat, err), "live histogram written");
    check(read_live() == live_bytes(), "live histogram is FREQ plus little-endian uint32 counts");
    check(!std::filesystem::exists(live + ".tmp"), "no live temporary file left");
    live_heat[3] = 42.0;
    check(strata::core::write_expert_usage(live, L, E, live_heat, err), "live histogram replaced");
    check(read_live() == live_bytes(), "the replacement is complete");
    const std::vector<uint8_t> before = read_live();
    check(!strata::core::write_expert_usage(live, L, E, {1.0}, err), "a wrong-sized live histogram is refused");
    check(read_live() == before, "a refused live save keeps the file");
    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
