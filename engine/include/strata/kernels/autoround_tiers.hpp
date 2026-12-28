// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: MIT
// include/strata/kernels/autoround_tiers.hpp - XeWay's native group-128 AutoRound INT8/INT3/INT2 expert layouts.
//
// These are the lower/upper precision companions of AutoRound4 (autoround4.hpp): every 128-value group shares
// FP16 scale (and, for the affine INT3/INT2 formats, FP16 bias), giving 8.125, 3.25 and 2.25 bits per weight:
//
//   AutoRound8 (0x58530007), 130 B / 128 values:
//     [0..127] 128 signed int8 codes (symmetric, [-127..127]); value = code * scale (fp16 at [128..129])
//   AutoRound3 (0x58530008), 52 B / 128 values:
//     [0..47] 128 unsigned 3-bit codes, packed little-endian in a continuous bitstream (code i at bit 3*i);
//     [48..49] fp16 scale; [50..51] fp16 bias; value = code * scale + bias (affine, code 0..7)
//   AutoRound2 (0x58530009), 36 B / 128 values:
//     [0..31] 128 unsigned 2-bit codes, 4 codes per byte low-first (code i at bits 2*(i%4) of byte i/4);
//     [32..33] fp16 scale; [34..35] fp16 bias; value = code * scale + bias (affine, code 0..3)
//
// A row is (n / 128) blocks.  Type ids are XeStrata's own (kXeTypeBase + 7, +8, +9).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

namespace autoround8 {

inline constexpr int kType = 0x58530007;   ///< kXeTypeBase + 7
inline constexpr int kGroup = 128;
inline constexpr int kBlockBytes = 130;    ///< 128 int8 codes + 2 scale bytes
inline constexpr int kCodeBytes = 128;
inline constexpr int kScaleOff = 128;
inline constexpr int kSub = 32;            ///< one q8_1 activation block / kernel call

inline constexpr size_t row_bytes(int64_t n) noexcept {
    return n > 0 && n % kGroup == 0 ? (size_t) (n / kGroup) * kBlockBytes : 0;
}

}  // namespace autoround8

namespace autoround3 {

inline constexpr int kType = 0x58530008;   ///< kXeTypeBase + 8
inline constexpr int kGroup = 128;
inline constexpr int kBlockBytes = 52;     ///< 48 packed code bytes + fp16 scale + fp16 bias
inline constexpr int kCodeBytes = 48;
inline constexpr int kScaleOff = 48;
inline constexpr int kBiasOff = 50;
inline constexpr int kMaxCode = 7;
inline constexpr int kSub = 32;

inline constexpr size_t row_bytes(int64_t n) noexcept {
    return n > 0 && n % kGroup == 0 ? (size_t) (n / kGroup) * kBlockBytes : 0;
}

}  // namespace autoround3

namespace autoround2 {

inline constexpr int kType = 0x58530009;   ///< kXeTypeBase + 9
inline constexpr int kGroup = 128;
inline constexpr int kBlockBytes = 36;     ///< 32 packed code bytes + fp16 scale + fp16 bias
inline constexpr int kCodeBytes = 32;
inline constexpr int kScaleOff = 32;
inline constexpr int kBiasOff = 34;
inline constexpr int kMaxCode = 3;
inline constexpr int kSub = 32;

inline constexpr size_t row_bytes(int64_t n) noexcept {
    return n > 0 && n % kGroup == 0 ? (size_t) (n / kGroup) * kBlockBytes : 0;
}

}  // namespace autoround2

/// True for AutoRound4 (declared in autoround4.hpp) and the INT8/INT3/INT2 tiers.
inline constexpr bool is_autoround_tier(int t) noexcept {
    return t == 0x58530006 || t == autoround8::kType || t == autoround3::kType || t == autoround2::kType;
}

}  // namespace strata::kernels
