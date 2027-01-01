// SPDX-License-Identifier: LGPL-3.0-or-later
// CPU-only format tests for src/core/nemochonk_snapshot.hpp.
#include "../../src/core/nemochonk_snapshot.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using strata::core::nc_snapshot::HostState;
using strata::core::nc_snapshot::Meta;
using strata::core::nc_snapshot::Reader;
using strata::core::nc_snapshot::Writer;
using strata::kernels::SamplerParams;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

SamplerParams sampler() {
    SamplerParams sp;
    sp.top_k = 37;
    sp.top_p = -0.0f;
    sp.min_p = 0.25f;
    sp.temperature = 0.7f;
    sp.min_keep = 3;
    sp.penalty_last_n = 91;
    sp.penalty_repeat = 1.17f;
    sp.penalty_freq = -0.25f;
    sp.penalty_present = 0.5f;
    sp.seed = 0x0123456789abcdefULL;
    sp.counter = 0xfedcba9876543210ULL;
    sp.greedy = true;
    sp.gumbel = true;
    sp.edt = true;
    sp.edt_min = 0.2f;
    sp.edt_max = 0.9f;
    sp.edt_kref = 7.0f;
    sp.logit_bias = reinterpret_cast<const float*>(0x1000);
    sp.allowed = reinterpret_cast<const uint32_t*>(0x2000);
    return sp;
}

Meta meta() {
    Meta m;
    m.tokens = 12345;
    m.mtp_done = 12340;
    m.pend_ok = 1;
    m.slot = 1;
    m.slots = 2;
    m.stages = 2;
    m.device_parts = 77;
    m.vocab = 262144;
    m.max_t = 4;
    m.mtp = true;
    m.history_bytes = 92;
    m.bias_bytes = 262144 * 4;
    m.allowed_rows = 4;
    m.allowed_words = 8192;
    return m;
}

HostState host() {
    HostState h;
    h.slot = 1;
    h.pending_tok = 777;
    h.pending_pos = 12345;
    h.drafts = {3, 1, 4, 1, 5};
    h.n_draft = 2;
    h.wide_exact = 4;
    h.lazy_mtp = true;
    h.copy_streak = 2;
    h.copy_windows = 9;
    h.copy_draft_skips = 6;
    h.sampler = sampler();
    return h;
}

}  // namespace

int main() {
    using namespace strata::core::nc_snapshot;
    {
        Writer w;
        w.u32(0x01020304);
        w.u64(0x0102030405060708ULL);
        w.i64(-2);
        const std::vector<uint8_t> expected{4, 3, 2, 1, 8, 7, 6, 5, 4, 3, 2, 1,
                                           0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
        check(w.bytes() == expected, "independent little-endian integer fixture");
        Reader r(w.bytes());
        uint32_t a = 0;
        uint64_t b = 0;
        int64_t c = 0;
        check(r.u32(a) && r.u64(b) && r.i64(c) && a == 0x01020304 && b == 0x0102030405060708ULL && c == -2 &&
                  r.remaining() == 0,
              "independent integer reader fixture");
        Writer empty_writer;
        empty_writer.raw(nullptr, 0);
        check(empty_writer.bytes().empty(), "zero-length writer raw is a no-op");
        const std::vector<uint8_t> empty;
        Reader empty_reader(empty);
        check(empty_reader.raw(nullptr, 0) && empty_reader.remaining() == 0, "zero-length reader raw is a no-op");
    }

    const SamplerParams sp = sampler();
    const std::vector<uint8_t> encoded_sampler = sampler_part(sp);
    check(encoded_sampler.size() == kSamplerBytes, "sampler record size");
    SamplerParams decoded;
    check(read_sampler_part(encoded_sampler, decoded), "sampler round trip");
    check(sampler_part(decoded) == encoded_sampler, "sampler scalar bits round trip");
    check(decoded.logit_bias == nullptr && decoded.allowed == nullptr, "sampler pointers are never serialized");
    check(std::signbit(decoded.top_p) && decoded.greedy && decoded.gumbel && decoded.edt,
          "negative zero and true sampler booleans survive");
    check(!read_sampler_part(std::vector<uint8_t>(encoded_sampler.begin(), encoded_sampler.end() - 1), decoded),
          "truncated sampler rejected");
    auto trailing_sampler = encoded_sampler;
    trailing_sampler.push_back(0);
    check(!read_sampler_part(trailing_sampler, decoded), "trailing sampler byte rejected");
    auto bad_sampler_bool = encoded_sampler;
    bad_sampler_bool[52] = 2;   // greedy, after the two uint64 values
    check(!read_sampler_part(bad_sampler_bool, decoded), "invalid sampler boolean rejected");
    {
        SamplerParams nan_sp = sp;
        const uint32_t payload = 0x7fc12345;
        std::memcpy(&nan_sp.min_p, &payload, sizeof payload);
        const std::vector<uint8_t> part = sampler_part(nan_sp);
        check(read_sampler_part(part, decoded) && std::isnan(decoded.min_p) &&
                  std::memcmp(&decoded.min_p, &payload, sizeof payload) == 0,
              "NaN payload survives bit-for-bit");
    }

    const Meta m = meta();
    const std::vector<uint8_t> encoded_meta = meta_part(m);
    check(encoded_meta.size() == kMetaBytes, "metadata record size");
    check(encoded_meta[0] == 0x39 && encoded_meta[1] == 0x30 && encoded_meta[2] == 0 &&
              encoded_meta[8] == 0x34 && encoded_meta[9] == 0x30,
          "independent little-endian legacy prefix fixture");
    Meta decoded_meta;
    check(read_meta_part(encoded_meta, decoded_meta), "metadata round trip");
    check(decoded_meta.tokens == m.tokens && decoded_meta.mtp_done == m.mtp_done && decoded_meta.pend_ok == m.pend_ok &&
              decoded_meta.slot == m.slot && decoded_meta.slots == m.slots && decoded_meta.stages == m.stages &&
              decoded_meta.device_parts == m.device_parts && decoded_meta.vocab == m.vocab &&
              decoded_meta.max_t == m.max_t && decoded_meta.mtp == m.mtp &&
              decoded_meta.history_bytes == m.history_bytes && decoded_meta.bias_bytes == m.bias_bytes &&
              decoded_meta.allowed_rows == m.allowed_rows && decoded_meta.allowed_words == m.allowed_words,
          "metadata fields round trip");
    {
        Writer w;
        w.i64(1);
        w.i64(-2);
        w.i64(1);
        const std::vector<uint8_t> legacy_part = w.take();
        int64_t legacy[3] = {};
        check(legacy_part.size() == kLegacyMetaBytes && read_legacy_meta_part(legacy_part, legacy) &&
                  legacy[0] == 1 && legacy[1] == -2 && legacy[2] == 1,
              "genuine legacy metadata accepted");
        check(!read_meta_part(legacy_part, decoded_meta), "v2 reader rejects legacy metadata");
        check(!read_legacy_meta_part(encoded_meta, legacy), "legacy reader rejects complete v2 metadata");
    }
    check(!read_meta_part(std::vector<uint8_t>(encoded_meta.begin(), encoded_meta.end() - 1), decoded_meta),
          "truncated metadata rejected");
    auto trailing_meta = encoded_meta;
    trailing_meta.push_back(0);
    check(!read_meta_part(trailing_meta, decoded_meta), "trailing metadata byte rejected");
    auto bad_magic = encoded_meta;
    bad_magic[kLegacyMetaBytes] ^= 1;
    check(!read_meta_part(bad_magic, decoded_meta), "bad metadata magic rejected");
    auto bad_version = encoded_meta;
    bad_version[32] = 3;
    check(!read_meta_part(bad_version, decoded_meta), "unknown metadata version rejected");
    auto bad_header_bytes = encoded_meta;
    bad_header_bytes[36] = 95;
    check(!read_meta_part(bad_header_bytes, decoded_meta), "wrong metadata header size rejected");
    auto bad_meta_bool = encoded_meta;
    bad_meta_bool[68] = 2;
    check(!read_meta_part(bad_meta_bool, decoded_meta), "invalid metadata boolean rejected");
    {
        Meta rec = m;
        rec.recurrent_only = true;
        const std::vector<uint8_t> rec_bytes = meta_part(rec);
        Meta rec_dec;
        check(rec_bytes.size() == kMetaBytes && read_meta_part(rec_bytes, rec_dec) && rec_dec.recurrent_only &&
                  !rec_dec.kv_int8,
              "recurrent_only metadata round trip");
        auto bad_rec = rec_bytes;
        bad_rec[69] = 2;
        check(!read_meta_part(bad_rec, rec_dec), "invalid recurrent_only boolean rejected");
    }
    {
        Meta q8 = m;
        q8.kv_int8 = true;
        const std::vector<uint8_t> q8_bytes = meta_part(q8);
        Meta q8_dec;
        check(q8_bytes.size() == kMetaBytes && read_meta_part(q8_bytes, q8_dec) && q8_dec.kv_int8 &&
                  !q8_dec.recurrent_only,
              "kv_int8 metadata round trip");
        auto bad_kv = q8_bytes;
        bad_kv[70] = 2;
        check(!read_meta_part(bad_kv, q8_dec), "invalid kv_int8 boolean rejected");
    }

    const HostState h = host();
    const std::vector<uint8_t> encoded_host = host_part(h);
    check(encoded_host.size() == kHostFixedBytes + h.drafts.size() * 4, "host record size");
    HostState decoded_host;
    check(read_host_part(encoded_host, decoded_host), "host round trip");
    check(decoded_host.slot == h.slot && decoded_host.pending_tok == h.pending_tok &&
              decoded_host.pending_pos == h.pending_pos && decoded_host.drafts == h.drafts &&
              decoded_host.n_draft == h.n_draft && decoded_host.wide_exact == h.wide_exact &&
              decoded_host.lazy_mtp == h.lazy_mtp && decoded_host.copy_streak == h.copy_streak &&
              decoded_host.copy_windows == h.copy_windows && decoded_host.copy_draft_skips == h.copy_draft_skips &&
              sampler_part(decoded_host.sampler) == encoded_sampler,
          "host fields and drafts round trip");
    for (size_t n : {size_t(0), size_t(1), kLegacyMetaBytes, kHostFixedBytes - 1, encoded_host.size() - 1}) {
        check(!read_host_part(std::vector<uint8_t>(encoded_host.begin(), encoded_host.begin() + n), decoded_host),
              "truncated host record rejected");
    }
    auto trailing_host = encoded_host;
    trailing_host.push_back(0);
    check(!read_host_part(trailing_host, decoded_host), "trailing host byte rejected");
    auto bad_host_bool = encoded_host;
    bad_host_bool[44] = 2;
    check(!read_host_part(bad_host_bool, decoded_host), "invalid host boolean rejected");
    auto bad_draft_count = encoded_host;
    bad_draft_count[32] = 6;
    check(!read_host_part(bad_draft_count, decoded_host), "draft count and byte length mismatch rejected");
    bad_draft_count[32] = 65;
    check(!read_host_part(bad_draft_count, decoded_host), "excess draft count rejected before allocation");
    {
        HostState boundary = h;
        boundary.drafts.resize(kMaxHostDrafts);
        const std::vector<uint8_t> part = host_part(boundary);
        check(!part.empty() && read_host_part(part, decoded_host) && decoded_host.drafts.size() == kMaxHostDrafts,
              "64 drafts accepted");
        boundary.drafts.resize(kMaxHostDrafts + 1);
        check(host_part(boundary).empty(), "writer rejects 65 drafts");
    }

    std::printf("nc_snapshot_test: %s (failures: %d)\n", failures ? "FAILED" : "all ok", failures);
    return failures ? 1 : 0;
}
