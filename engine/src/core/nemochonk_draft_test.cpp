// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#include "strata/core/nemochonk_draft.hpp"

#include <cstdio>

using strata::core::NemoChonkDraftGate;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}
}  // namespace

int main() {
    std::printf("nemochonk_draft_test\n");
    {
        NemoChonkDraftGate gate;
        check(gate.observe(true, 4, 3), "a fully accepted copy window confirms");
        check(gate.should_skip(true, true), "default min_streak=1 skips on first full copy");
        check(gate.copy_draft_skips == 1, "the skip is counted once");
        check(!gate.should_skip(false, true), "an explicit off gate never changes behavior");
    }
    {
        NemoChonkDraftGate gate;
        check(gate.observe(true, 4, 3), "min_streak=2: first full copy confirms");
        check(!gate.should_skip(true, true, 2), "min_streak=2: an isolated copy keeps the MTP fallback");
        check(gate.observe(true, 4, 3), "min_streak=2: a second consecutive copy confirms");
        check(gate.should_skip(true, true, 2), "min_streak=2: a sustained copy streak skips the redundant chain");
        check(gate.copy_draft_skips == 1, "min_streak=2: the skip is counted once");
    }
    {
        NemoChonkDraftGate gate;
        gate.observe(true, 4, 3);
        check(!gate.observe(true, 4, 2), "a partial copy does not confirm");
        check(!gate.should_skip(true, false), "a partial copy keeps drafting");
        check(gate.copy_streak == 0, "a partial copy resets the streak");
        gate.observe(true, 4, 3);
        check(!gate.should_skip(true, true, 2), "min_streak=2: a new streak starts at one");
        check(!gate.observe(false, 1, 0), "a non-copy window does not confirm");
        check(gate.copy_streak == 0, "a non-copy window resets the streak");
    }
    {
        NemoChonkDraftGate gate;
        check(!gate.observe(true, 1, 0), "a one-row window is not a copy confirmation");
        check(gate.copy_windows == 1, "copy windows are counted independently of confirmation");
        gate.reset_streak();
        check(gate.copy_streak == 0, "reset clears only the streak");
        check(gate.copy_windows == 1, "reset preserves the counters");
    }
    std::printf("nemochonk_draft_test: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
