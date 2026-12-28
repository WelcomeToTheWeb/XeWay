// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/kernels/autoround4.hpp - XeWay's native AutoRound W4A16 group-128 expert format.
//
// The AutoRound checkpoint stores each expert matrix as packed 4-bit codes (8 codes per int32 word) and one FP16
// scale per 128 values.  Rather than unpacking it to generic Q4_0 blocks (which repeats the scale four times and
// raises the expert bytes from 4.125 to 4.5 bpw), the native pack keeps the checkpoint's packed words and puts each
// 128-value group in one 66-byte block:
//
//   offset 0..63  : the 128 packed codes (16 unchanged little-endian int32 words; byte j holds element 2j in its
//                   low nibble and element 2j+1 in its high nibble, as AutoRound compressed-tensors packs them)
//   offset 64..65 : the group's FP16 scale (little-endian); value = (code - 8) * scale
//
// A row of n values is (n / 128) of those blocks.  The type id is XeStrata's own (kXeTypeBase + 6 = 0x58530006),
// below no ggml type; the dictionary parser, GEMM dequantizer and CPU rows handle it by name.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::autoround4 {

inline constexpr int kType = 0x58530006;   ///< kXeTypeBase + 6
inline constexpr int kGroup = 128;         ///< values sharing one fp16 scale
inline constexpr int kBlockBytes = 66;     ///< 64 code bytes + 2 scale bytes
inline constexpr int kSub = 32;            ///< one q8_1 activation block / kernel call

/// Bytes of one row of n values, or 0 when n is not a positive multiple of 128.
inline constexpr size_t row_bytes(int64_t n) noexcept {
    return n > 0 && n % kGroup == 0 ? (size_t) (n / kGroup) * kBlockBytes : 0;
}

}  // namespace strata::kernels::autoround4
