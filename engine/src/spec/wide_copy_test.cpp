// SPDX-License-Identifier: LGPL-3.0-or-later
// src/spec/wide_copy_test.cpp - host-only checks of wide-copy calibration's candidate and stopping rules.
#include "strata/spec/wide_copy.hpp"

#include <cstdio>
#include <set>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

struct FakeChunks {
    int fail_width = 0;
    std::set<int> starts;

    bool run(const int32_t* toks, int n, int64_t pos0, int32_t* out, std::string&) {
        if (pos0 == 0) starts.insert(n);
        for (int j = 0; j < n; ++j) {
            const int64_t pos = pos0 + j;
            out[j] = 1 + (int32_t) (((int64_t) toks[j] * 17 + pos * 13) % 31);
            if (n == fail_width && j == 0) out[j] = out[j] % 31 + 1;
        }
        return true;
    }

    bool reset(std::string&) { return true; }
};

strata::spec::WideCalibResult calibrate(FakeChunks& fake, int max_t, bool every_width) {
    std::string err;
    auto run = [&](const int32_t* toks, int n, int64_t pos0, int32_t* out, std::string& e) {
        return fake.run(toks, n, pos0, out, e);
    };
    auto reset = [&](std::string& e) { return fake.reset(e); };
    auto result = strata::spec::calibrate_wide_copy(max_t, 128, 64, run, reset, err, every_width);
    check(err.empty(), "calibration completes without an error");
    return result;
}

}  // namespace

int main() {
    std::printf("wide_copy_test\n");
    {
        FakeChunks fake;
        const auto result = calibrate(fake, 6, true);
        check(result.calibrated && result.max_exact_width == 6, "every width: the largest exact width wins");
        check(fake.starts.count(4) && fake.starts.count(5) && fake.starts.count(6),
              "every width: intermediate widths are probed");
    }
    {
        FakeChunks fake;
        fake.fail_width = 5;
        const auto result = calibrate(fake, 8, true);
        check(result.calibrated && result.max_exact_width == 4, "first mismatch caps the contiguous exact range");
        check(fake.starts.count(5) && !fake.starts.count(6) && !fake.starts.count(7) && !fake.starts.count(8),
              "first mismatch stops later width probes");
    }
    {
        FakeChunks fake;
        const auto result = calibrate(fake, 8, false);
        check(result.calibrated && result.max_exact_width == 8, "default candidates keep their existing result");
        check(fake.starts.count(4) && fake.starts.count(8) && !fake.starts.count(5) && !fake.starts.count(6),
              "default candidates remain sparse");
    }
    std::printf("wide_copy_test: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
