// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/kernels/autoround_g64.hpp - NemoChonk's AutoRound W4A16 group-64 pre-rotated dense format.
//
// The AutoRound W4A16-g64 NemoChonk checkpoint stores its gated-delta projections as symmetric 4-bit codes
// (value = (code - 8) * fp16 scale) with one fp16 scale per 64 input values, pre-rotated by the normalized
// 128-wide Sylvester block-Hadamard R (W' = W R; the runtime multiplies by R on the activation side).  The
// native pack's AutoRoundG64Rot128 store keeps one 34-byte block per 64 values:
//
//   offset 0..31  : 32 code bytes = 8 little-endian int32 words (8 codes a word along input, code 2j low nibble,
//                   code 2j+1 high nibble, lowest code first)
//   offset 32..33 : the group's little-endian fp16 scale; value = (code - 8) * scale
//
// A row of n values is (n / 64) blocks.  The type id is XeStrata's own (kXeTypeBase + 10 = 0x5853000A).  The
// rotation is a property of this type: the engine de-rotates on load (W = W' R) or rotates activations before a
// direct product.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::autoround_g64 {

inline constexpr int kType = 0x5853000A;
inline constexpr int kGroup = 64;
inline constexpr int kBlockBytes = 34;
inline constexpr int kCodeBytes = 32;
inline constexpr int kScaleOff = 32;
inline constexpr int kHadamardBlock = 128;

inline constexpr size_t row_bytes(int64_t n) noexcept {
    return n > 0 && n % kGroup == 0 ? (size_t) (n / kGroup) * kBlockBytes : 0;
}

}  // namespace strata::kernels::autoround_g64
