// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/geometries/flash_next_tp4.hpp - one GPU's quarter of Qwen3.8-Flash-Next in TP4.
// Quarter the attention/GDN heads and FFN widths of flash_next.hpp (with KV heads replicated 2x across the 4 ranks:
// ranks 0-1 hold KV head 0, ranks 2-3 hold KV head 1, so each rank keeps n_head_kv = 1).
// Build with -DSTRATA_GEOMETRY=flash_next_tp4.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "flash_next_tp4";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};            // the rest is Flash-Next's defaults
    g.ssm_k_heads = 4;
    g.ssm_v_heads = 12;
    g.ssm_conv_channels = 2560;   // 2*128*4 + 128*12
    g.ssm_value_dim = 1536;       // 128 * 12
    g.n_head = 6;
    g.n_head_kv = 1;              // KV head replicated across rank pairs (0-1 -> kv0, 2-3 -> kv1)
    g.n_ff = 160;
    return g;
}();

}  // namespace strata::core
