// SPDX-FileCopyrightText: 2026 the XeWay contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Internal fixed-width codecs for NemoChonk's selected-slot snapshots.  No pointers or native struct padding enter
// the format; floating-point fields keep their exact bits.  Legacy metadata remains the first three little-endian
// int64 values, so the old 24-byte reader rejects (rather than ignores) a v2 header's tail.
#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <utility>
#include <vector>

namespace strata::core::nc_snapshot {

class Writer {
public:
    void u8(uint8_t v) { bytes_.push_back(v); }
    void u32(uint32_t v) {
        for (size_t i = 0; i < 4; ++i) u8((uint8_t) (v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (size_t i = 0; i < 8; ++i) u8((uint8_t) (v >> (8 * i)));
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void f32(float v) {
        uint32_t bits = 0;
        static_assert(sizeof bits == sizeof v);
        std::memcpy(&bits, &v, sizeof bits);
        u32(bits);
    }
    void raw(const void* data, size_t n) {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        bytes_.insert(bytes_.end(), p, p + n);
    }
    const std::vector<uint8_t>& bytes() const { return bytes_; }
    std::vector<uint8_t> take() { return std::move(bytes_); }

private:
    std::vector<uint8_t> bytes_;
};

class Reader {
public:
    explicit Reader(const std::vector<uint8_t>& bytes) : bytes_(bytes) {}
    bool u8(uint8_t& v) {
        if (at_ >= bytes_.size()) return false;
        v = bytes_[at_++];
        return true;
    }
    bool u32(uint32_t& v) {
        if (remaining() < 4) return false;
        v = 0;
        for (size_t i = 0; i < 4; ++i) v |= (uint32_t) bytes_[at_++] << (8 * i);
        return true;
    }
    bool u64(uint64_t& v) {
        if (remaining() < 8) return false;
        v = 0;
        for (size_t i = 0; i < 8; ++i) v |= (uint64_t) bytes_[at_++] << (8 * i);
        return true;
    }
    bool i32(int32_t& v) {
        uint32_t u = 0;
        if (!u32(u)) return false;
        v = static_cast<int32_t>(u);
        return true;
    }
    bool i64(int64_t& v) {
        uint64_t u = 0;
        if (!u64(u)) return false;
        v = static_cast<int64_t>(u);
        return true;
    }
    bool f32(float& v) {
        uint32_t bits = 0;
        static_assert(sizeof bits == sizeof v);
        if (!u32(bits)) return false;
        std::memcpy(&v, &bits, sizeof bits);
        return true;
    }
    bool raw(void* dst, size_t n) {
        if (n == 0) return true;
        if (remaining() < n) return false;
        std::memcpy(dst, bytes_.data() + at_, n);
        at_ += n;
        return true;
    }
    bool skip(size_t n) {
        if (remaining() < n) return false;
        at_ += n;
        return true;
    }
    size_t remaining() const { return bytes_.size() - at_; }

private:
    const std::vector<uint8_t>& bytes_;
    size_t at_ = 0;
};

inline constexpr size_t kSamplerBytes = 67;

inline void put_sampler(Writer& w, const strata::kernels::SamplerParams& sp) {
    w.i32(sp.top_k);
    w.f32(sp.top_p);
    w.f32(sp.min_p);
    w.f32(sp.temperature);
    w.i32(sp.min_keep);
    w.i32(sp.penalty_last_n);
    w.f32(sp.penalty_repeat);
    w.f32(sp.penalty_freq);
    w.f32(sp.penalty_present);
    w.u64(sp.seed);
    w.u64(sp.counter);
    w.u8(sp.greedy ? 1 : 0);
    w.u8(sp.gumbel ? 1 : 0);
    w.u8(sp.edt ? 1 : 0);
    w.f32(sp.edt_min);
    w.f32(sp.edt_max);
    w.f32(sp.edt_kref);
}

inline bool get_sampler(Reader& r, strata::kernels::SamplerParams& sp) {
    strata::kernels::SamplerParams out;
    uint8_t greedy = 0, gumbel = 0, edt = 0;
    const bool ok = r.i32(out.top_k) && r.f32(out.top_p) && r.f32(out.min_p) && r.f32(out.temperature) &&
                    r.i32(out.min_keep) && r.i32(out.penalty_last_n) && r.f32(out.penalty_repeat) &&
                    r.f32(out.penalty_freq) && r.f32(out.penalty_present) && r.u64(out.seed) && r.u64(out.counter) &&
                    r.u8(greedy) && r.u8(gumbel) && r.u8(edt) && r.f32(out.edt_min) && r.f32(out.edt_max) &&
                    r.f32(out.edt_kref) && greedy <= 1 && gumbel <= 1 && edt <= 1;
    if (!ok) return false;
    out.greedy = greedy != 0;
    out.gumbel = gumbel != 0;
    out.edt = edt != 0;
    out.logit_bias = nullptr;
    out.allowed = nullptr;
    sp = out;
    return true;
}

inline std::vector<uint8_t> sampler_part(const strata::kernels::SamplerParams& sp) {
    Writer w;
    put_sampler(w, sp);
    return w.take();
}

inline bool read_sampler_part(const std::vector<uint8_t>& part, strata::kernels::SamplerParams& sp) {
    Reader r(part);
    return part.size() == kSamplerBytes && get_sampler(r, sp) && r.remaining() == 0;
}

inline constexpr size_t kLegacyMetaBytes = 24;
inline constexpr size_t kMetaBytes = 96;
inline constexpr uint8_t kMetaMagic[8] = {'N', 'C', 'S', 'N', 'A', 'P', '2', 0};
inline constexpr uint32_t kVersion = 2;

struct Meta {
    int64_t tokens = 0, mtp_done = 0, pend_ok = 0;
    int32_t slot = 0, slots = 1, stages = 0, device_parts = 0;
    uint64_t vocab = 0;
    int32_t max_t = 0;
    bool mtp = false;
    bool recurrent_only = false;
    bool kv_int8 = false;
    uint64_t history_bytes = 0, bias_bytes = 0;
    uint32_t allowed_rows = 0, allowed_words = 0;
};

inline void put_meta(Writer& w, const Meta& m) {
    w.i64(m.tokens);
    w.i64(m.mtp_done);
    w.i64(m.pend_ok);
    w.raw(kMetaMagic, sizeof kMetaMagic);
    w.u32(kVersion);
    w.u32((uint32_t) kMetaBytes);
    w.i32(m.slot);
    w.i32(m.slots);
    w.i32(m.stages);
    w.i32(m.device_parts);
    w.u64(m.vocab);
    w.i32(m.max_t);
    w.u8(m.mtp ? 1 : 0);
    w.u8(m.recurrent_only ? 1 : 0);
    w.u8(m.kv_int8 ? 1 : 0);
    w.u8(0);
    w.u64(m.history_bytes);
    w.u64(m.bias_bytes);
    w.u32(m.allowed_rows);
    w.u32(m.allowed_words);
}

inline bool get_meta(Reader& r, Meta& m) {
    Meta out;
    uint8_t magic[8] = {}, mtp = 0, rec_only = 0, kv_fmt = 0;
    uint32_t version = 0, header_bytes = 0;
    const bool ok = r.i64(out.tokens) && r.i64(out.mtp_done) && r.i64(out.pend_ok) &&
                    r.raw(magic, sizeof magic) && std::equal(std::begin(magic), std::end(magic), std::begin(kMetaMagic)) &&
                    r.u32(version) && r.u32(header_bytes) && version == kVersion && header_bytes == kMetaBytes &&
                    r.i32(out.slot) && r.i32(out.slots) && r.i32(out.stages) && r.i32(out.device_parts) &&
                    r.u64(out.vocab) && r.i32(out.max_t) && r.u8(mtp) && mtp <= 1 &&
                    r.u8(rec_only) && rec_only <= 1 && r.u8(kv_fmt) && kv_fmt <= 1 && r.skip(1) &&
                    r.u64(out.history_bytes) && r.u64(out.bias_bytes) && r.u32(out.allowed_rows) &&
                    r.u32(out.allowed_words);
    if (!ok) return false;
    out.mtp = mtp != 0;
    out.recurrent_only = rec_only != 0;
    out.kv_int8 = kv_fmt != 0;
    m = out;
    return true;
}

inline std::vector<uint8_t> meta_part(const Meta& m) {
    Writer w;
    put_meta(w, m);
    return w.take();
}

inline bool read_meta_part(const std::vector<uint8_t>& part, Meta& m) {
    Reader r(part);
    return part.size() == kMetaBytes && get_meta(r, m) && r.remaining() == 0;
}

inline bool read_legacy_meta_part(const std::vector<uint8_t>& part, int64_t meta[3]) {
    if (part.size() != kLegacyMetaBytes) return false;
    Reader r(part);
    return r.i64(meta[0]) && r.i64(meta[1]) && r.i64(meta[2]) && r.remaining() == 0;
}

inline constexpr size_t kHostFixedBytes = 135;
inline constexpr size_t kMaxHostDrafts = 64;
inline constexpr uint8_t kHostMagic[8] = {'N', 'C', 'H', 'O', 'S', 'T', '2', 0};

struct HostState {
    int32_t slot = 0, pending_tok = -1;
    int64_t pending_pos = 0;
    std::vector<int32_t> drafts;
    int32_t n_draft = 0, wide_exact = 0;
    bool lazy_mtp = false;
    int32_t copy_streak = 0;
    int64_t copy_windows = 0, copy_draft_skips = 0;
    strata::kernels::SamplerParams sampler;
};

inline bool put_host(Writer& w, const HostState& h) {
    if (h.drafts.size() > kMaxHostDrafts) return false;
    w.raw(kHostMagic, sizeof kHostMagic);
    w.u32(kVersion);
    w.u32((uint32_t) kHostFixedBytes);
    w.i32(h.slot);
    w.i32(h.pending_tok);
    w.i64(h.pending_pos);
    w.u32((uint32_t) h.drafts.size());
    w.i32(h.n_draft);
    w.i32(h.wide_exact);
    w.u8(h.lazy_mtp ? 1 : 0);
    w.u8(0);
    w.u8(0);
    w.u8(0);
    w.i32(h.copy_streak);
    w.i64(h.copy_windows);
    w.i64(h.copy_draft_skips);
    put_sampler(w, h.sampler);
    for (int32_t token : h.drafts) w.i32(token);
    return true;
}

inline bool get_host(Reader& r, HostState& h) {
    HostState out;
    uint8_t magic[8] = {}, lazy = 0;
    uint32_t version = 0, header_bytes = 0, draft_count = 0;
    const bool ok = r.raw(magic, sizeof magic) && std::equal(std::begin(magic), std::end(magic), std::begin(kHostMagic)) &&
                    r.u32(version) && r.u32(header_bytes) && version == kVersion && header_bytes == kHostFixedBytes &&
                    r.i32(out.slot) && r.i32(out.pending_tok) && r.i64(out.pending_pos) && r.u32(draft_count) &&
                    draft_count <= kMaxHostDrafts && r.i32(out.n_draft) && r.i32(out.wide_exact) && r.u8(lazy) && lazy <= 1 &&
                    r.skip(3) && r.i32(out.copy_streak) && r.i64(out.copy_windows) && r.i64(out.copy_draft_skips) &&
                    get_sampler(r, out.sampler) && r.remaining() == (size_t) draft_count * 4;
    if (!ok) return false;
    out.lazy_mtp = lazy != 0;
    out.drafts.resize(draft_count);
    for (uint32_t i = 0; i < draft_count; ++i)
        if (!r.i32(out.drafts[i])) return false;
    h = std::move(out);
    return true;
}

inline std::vector<uint8_t> host_part(const HostState& h) {
    Writer w;
    if (!put_host(w, h)) return {};
    return w.take();
}

inline bool read_host_part(const std::vector<uint8_t>& part, HostState& h) {
    Reader r(part);
    return part.size() >= kHostFixedBytes && get_host(r, h) && r.remaining() == 0;
}

}  // namespace strata::core::nc_snapshot
