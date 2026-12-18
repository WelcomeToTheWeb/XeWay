// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/nemochonk.hpp - NemoChonk (llama.cpp's `nemochonk`, Mistral 5 Nano) on one GPU or a layer
// range on each of several: the bring-up runner.  Every weight resident; the routed experts through iq_mmq's grouped
// products (one launch a product for any number of tokens), the rest through the native MMVQ and the NemoChonk
// kernels (kernels/nemochonk.hpp).  The reference it is checked against is src/reference/nc_host.cpp.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class NemoChonk {
public:
    struct Options {
        int64_t layers = -1;     ///< the first `layers` layers only (a bring-up check; no head then)
        int64_t cells = 4096;    ///< the K/V cache's positions
        int64_t chunk = 256;     ///< the most tokens a forward takes at once (longer prompts go in chunks)
        std::vector<int64_t> split;   ///< the first layer of each GPU after the first (empty: one GPU)
        std::vector<int> devices;     ///< the GPU (runtime ordinal) of each layer range (empty: 0)
    };
    /// A dump of a device buffer of `rows` rows of `width` floats, under llama.cpp's name for it (attn_norm, gdp_out,
    /// kqv_out, l_out, result_norm) and its layer (-1: none).
    using Dump = std::function<void(const char* name, int64_t layer, const float* dev, int64_t width, int64_t rows)>;

    NemoChonk();
    ~NemoChonk();
    NemoChonk(const NemoChonk&) = delete;
    NemoChonk& operator=(const NemoChonk&) = delete;

    bool load(const GgufModel& m, const ModelSpec& s, const Options& opt, std::string& err);
    /// The next T tokens from position pos() on; `logits` (host, vocab floats; null: none) the last token's.
    bool forward(const int32_t* tokens, int64_t T, float* logits, std::string& err);
    /// Forget the sequence (states, conv histories, the cache's positions).
    bool reset(std::string& err);
    int64_t pos() const;
    int64_t vocab() const;
    uint64_t device_bytes() const;
    void set_dump(Dump d);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::core
