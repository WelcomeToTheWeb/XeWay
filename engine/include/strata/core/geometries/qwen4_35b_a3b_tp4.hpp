// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/geometries/qwen4_35b_a3b_tp4.hpp - one GPU's quarter of Qwen4-35B-A3B in TP4.
// Quarter the attention/GDN heads and FFN widths of qwen4_35b_a3b.hpp (with KV heads replicated 2x across the 4 ranks:
// ranks 0-1 hold KV head 0, ranks 2-3 hold KV head 1, so each rank keeps n_head_kv = 1).
// Build with -DSTRATA_GEOMETRY=qwen4_35b_a3b_tp4.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "qwen4_35b_a3b_tp4";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 4;
    g.ssm_v_heads = 8;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2048;   // 2*128*4 + 128*8
    g.ssm_value_dim = 1024;       // 128 * 8
    g.n_head = 4;
    g.n_head_kv = 1;              // KV head replicated across rank pairs (0-1 -> kv0, 2-3 -> kv1)
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 128;
    return g;
}();

}  // namespace strata::core
