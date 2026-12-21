// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/program/id_list.hpp"

#include <cstdio>
#include <string_view>
#include <vector>

int main() {
    using strata::program::append_default_eos_id;
    int checks = 0;
    auto expect = [&](bool condition, const char* message) {
        ++checks;
        if (!condition) std::fprintf(stderr, "eos_policy_test FAIL: %s\n", message);
        return condition;
    };
    constexpr std::string_view eos = "tokenizer.ggml.eos_token_id";
    constexpr std::string_view eot = "tokenizer.ggml.eot_token_id";
    constexpr std::string_view eom = "tokenizer.ggml.eom_token_id";

    std::vector<int32_t> ids;
    append_default_eos_id("muse-glimmer", eos, 200001, ids);
    append_default_eos_id("muse-glimmer", eot, 200008, ids);
    append_default_eos_id("muse-glimmer", eom, 200007, ids);
    append_default_eos_id("muse-glimmer", eot, 200008, ids);
    if (!expect(ids == std::vector<int32_t>{200008}, "Glimmer defaults to one deduplicated EOT id")) return 1;

    ids.clear();
    append_default_eos_id("qwen4exp", eos, 200001, ids);
    append_default_eos_id("qwen4exp", eot, 200008, ids);
    append_default_eos_id("qwen4exp", eom, 200007, ids);
    if (!expect(ids == std::vector<int32_t>({200001, 200008, 200007}),
                "other architectures keep EOS, EOT and EOM defaults")) return 1;

    ids.clear();
    append_default_eos_id("muse-glimmer", "tokenizer.ggml.other_stop_id", 42, ids);
    if (!expect(ids.empty(), "Glimmer does not acquire non-EOT default stop keys")) return 1;

    std::printf("eos_policy_test OK (%d checks)\n", checks);
    return 0;
}
