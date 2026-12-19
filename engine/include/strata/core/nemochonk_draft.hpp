// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Host-side copy/MTP arbitration for NemoChonk.  The device-side MTP feed is mandatory; this gate only decides
// whether the PlainModel-side draft chain is worth running after a copy-filled verification window.
#pragma once

#include <cstdint>

namespace strata::core {

struct NemoChonkDraftGate {
    int copy_streak = 0;
    int64_t copy_windows = 0;
    int64_t copy_draft_skips = 0;

    void reset_streak() { copy_streak = 0; }

    // A copy window confirms the streak only when every proposed row was accepted.  Isolated or partially accepted
    // copies keep the ordinary MTP fallback, avoiding a solo window in exchange for a one-off draft saving.
    bool observe(bool copy_filled, int rows, int accepted) {
        if (copy_filled) ++copy_windows;
        const bool confirmed = copy_filled && rows > 1 && accepted == rows - 1;
        copy_streak = confirmed ? copy_streak + 1 : 0;
        return confirmed;
    }

    bool should_skip(bool lazy, bool confirmed) {
        const bool skip = lazy && confirmed && copy_streak >= 2;
        if (skip) ++copy_draft_skips;
        return skip;
    }
};

}  // namespace strata::core
