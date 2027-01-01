// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/nemochonk.hpp - NemoChonk (llama.cpp's `nemochonk`, Mistral 5 Nano) on one GPU or a layer
// range on each of several: the bring-up runner.  Every weight resident; the routed experts through iq_mmq's grouped
// products (one launch a product for any number of tokens), the rest through the native MMVQ and the NemoChonk
// kernels (kernels/nemochonk.hpp).  The reference it is checked against is src/reference/nc_host.cpp.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::artifact {
class NativeTensorStore;
}

namespace strata::core {

class NemoChonk {
public:
    struct Options {
        int64_t layers = -1;     ///< the first `layers` layers only (a bring-up check; no head then)
        int64_t cells = 4096;    ///< the K/V cache's positions
        int64_t chunk = 256;     ///< the most tokens a forward takes at once (longer prompts go in chunks)
        std::vector<int64_t> split;   ///< the first layer of each GPU after the first (empty: one GPU)
        std::vector<int> devices;     ///< the GPU (runtime ordinal) of each layer range (empty: 0)
        int64_t max_t = 1;       ///< the most rows a draft-checking window has (its rows' recurrent states are kept)
        std::string mtp;         ///< the MTP head's GGUF (llama.cpp's --mtp draft: blk.<n_layer>.nextn.*); empty: none
        int slots = 1;           ///< time-sliced sequence slots (1: the existing single-sequence behavior; >1:
                                 ///<   independent recurrent/KV/sampler/MTP state per slot, switched between whole
                                 ///<   forwards)
        bool usage = false;      ///< count every routed (layer, expert) on the device (`usage_counts`), for the web
                                 ///<   console's heat grid; off: the routing is not counted
        bool kv_int8 = false;    ///< --kv int8: store MQA K and V as group-64 int8 codes + FP16 scales (indexer FP16)
    };
    /// A dump of a device buffer of `rows` rows of `width` floats, under llama.cpp's name for it (attn_norm, gdp_out,
    /// kqv_out, l_out, result_norm) and its layer (-1: none).
    using Dump = std::function<void(const char* name, int64_t layer, const float* dev, int64_t width, int64_t rows)>;

    NemoChonk();
    ~NemoChonk();
    NemoChonk(const NemoChonk&) = delete;
    NemoChonk& operator=(const NemoChonk&) = delete;

    bool load(const GgufModel& m, const ModelSpec& s, const Options& opt, std::string& err);
    /// Load from a GGUF-free XeWay native pack (xeway_model.json + model.meta + tensors.txt/tensors.bin); the
    /// store must outlive this object (the embedding rows point into its mapping).  MTP block 40 in the same
    /// pack is used when opt.mtp is empty.
    bool load(const strata::artifact::NativeTensorStore& m, const ModelSpec& s, const Options& opt, std::string& err);
    /// The next T tokens from position pos() on; `logits` (host, vocab floats; null: none) the last token's.
    bool forward(const int32_t* tokens, int64_t T, float* logits, std::string& err);
    /// The same, sampled on the GPU with the sampler set (set_sampler; a row's draw counter is its position): `picks`
    /// (host; null: none) gets every row's token (all_rows) or the last one's, `logits` (host; null: none) their rows.
    /// `snap` (T <= max_t): each row's recurrent state is kept, for rollback().  A window of all_rows is one chunk.
    bool forward(const int32_t* tokens, int64_t T, bool all_rows, int32_t* picks, float* logits, bool snap,
                 std::string& err);
    /// After a forward with snap of the window at pos0: keep its first `keep` rows (the sequence ends at pos0 + keep).
    bool rollback(int64_t pos0, int64_t keep, std::string& err);
    void set_sampler(const strata::kernels::SamplerParams& sp);
    bool set_logit_bias(const std::vector<float>& bias, std::string& err);   ///< empty: none
    bool set_allowed(const uint32_t* rows, int T, std::string& err);           ///< row t's mask; null: none
    void set_history(const int32_t* tokens, int n);                              ///< the penalties' window
    /// Whether the MTP head loaded; draft(): the head reads `tok`, the token at pos(), after the trunk's last row,
    /// and chains n greedy drafts for the positions after it into `out`.
    bool has_mtp() const;
    bool draft(int32_t tok, int n, std::vector<int32_t>& out, std::string& err);
    /// Draft rows that reused step 0's indexer selection (on by default; NC_MTP_SEL_REUSE=0 disables it).  Reuse is
    /// draft-only and requires pos > idx_top_k, so step 0 never held the attend-all sentinel.
    uint64_t mtp_sel_reused() const;
    struct StateBytes {
        size_t meta = 0, recurrent = 0, conv_history = 0, kv = 0, indexer = 0;
        size_t mtp_kv = 0, mtp_indexer = 0, mtp_pending = 0;
        size_t sampler = 0, history = 0, bias = 0, allowed = 0, host = 0, total = 0;
        size_t sum() const {
            return meta + recurrent + conv_history + kv + indexer + mtp_kv + mtp_indexer + mtp_pending +
                   sampler + history + bias + allowed + host;
        }
    };
    /// The selected slot's sequence state (pos() must be `tokens`): its parts (typesize: 4 F32, 2 F16, 0 bytes).
    /// New saves use the slotted v2 header and include sampler/history/bias/allowed.  Restore accepts that format or
    /// the legacy 24-byte-header format; allow_any_slot permits restoring a parked snapshot into another slot.
    bool save(int64_t tokens, std::vector<std::vector<uint8_t>>& parts, std::vector<uint8_t>& typesize,
              std::string& err);
    /// trailing_parts is the opaque host-part count used by PlainModel; direct device restores leave it zero.
    bool restore(int64_t tokens, const std::vector<std::vector<uint8_t>>& parts, std::string& err,
                 size_t trailing_parts = 0, bool allow_any_slot = false);
    /// Lightweight recurrent-only checkpoint (~30 MiB regardless of context): saves/restores only the GDP recurrent
    /// states, conv histories, and MTP pending row while relying on the slot's append-only K/V/indexer caches holding
    /// cells [0, tokens).
    bool save_recurrent(int64_t tokens, std::vector<std::vector<uint8_t>>& parts, std::vector<uint8_t>& typesize,
                        std::string& err);
    bool restore_recurrent(int64_t tokens, const std::vector<std::vector<uint8_t>>& parts, std::string& err,
                           size_t trailing_parts = 0);
    /// Clamp MTP's fed position back to pos()-1 before a fresh prompt continuation reads at pos() > 0, so a prior
    /// turn's draft() for a different pending token never leaves stale K/V in MTP cell pos()-1.
    void prepare_prompt_resume();
    /// Dynamic Vision Loan: borrow stage-0 VRAM (free VRAM fast path, or temporary host-backed eviction of native
    /// routed-expert blobs on all-VRAM layouts) and restore them on vision_return().
    bool vision_borrow(const std::vector<uint64_t>& block_sizes,
                       std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, void*& out_stream,
                       std::string& err);
    bool vision_return(std::string& err);
    /// Opt-in device copy-on-write checkpoints (NC_COW=1 before load).  Capture shares each stage's whole slot
    /// allocation set and copies metadata by value; the first later mutation clones shared sets.
    /// Restore is same-slot and model-scoped.  The handle owns no host-serialized parts and changes no default path.
    struct CheckpointHandle {
        struct Impl;
        bool valid() const;
    private:
        std::shared_ptr<Impl> p_;
        friend class NemoChonk;
    };
    struct CowStats {
        uint64_t captures = 0, clone_sets = 0, clone_bytes = 0, restores = 0, invalidations = 0;
    };
    bool capture_checkpoint(CheckpointHandle& out, std::string& err);
    bool restore_checkpoint(const CheckpointHandle& handle, std::string& err);
    void invalidate_checkpoints();
    CowStats cow_stats() const;
    int checkpoint_slot(const CheckpointHandle& handle) const;
    int64_t checkpoint_tokens(const CheckpointHandle& handle) const;
    size_t checkpoint_device_bytes(const CheckpointHandle& handle) const;
    std::vector<std::pair<int, size_t>> checkpoint_device_bytes_by_device(const CheckpointHandle& handle) const;
    bool checkpoint_sampler(const CheckpointHandle& handle, strata::kernels::SamplerParams& out) const;
    StateBytes state_bytes_by_category(int64_t tokens) const;
    size_t state_bytes(int64_t tokens) const;
    /// A token's embedding row (n_embd floats, host)
    bool embed(int32_t tok, float* dst) const;
    /// Optional per-position FP32 embedding overrides (host `[pos] -> float[n_embd]`; null disables).
    /// Used by --vision (GENI / BGENI) to substitute image embeddings in place of [IMG] placeholders during prompt
    /// reads and MTP prompt feeding.  The pointed-to vector and rows must outlive the forward calls while set.
    void set_embeddings(const std::vector<const float*>* rows);
    /// Forget the sequence (states, conv histories, the cache's positions) on the selected slot.
    bool reset(std::string& err);
    /// Sticky flag raised when head_logits contained any NaN or Inf (checked on the last stage before sampling).
    bool nonfinite_logits() const;
    /// Clear the sticky non-finite logit flag on host and device.
    bool clear_nonfinite(std::string& err);
    /// Time-sliced slots (Options::slots): forward/save/restore/rollback/reset/draft and the sampler setters
    /// (set_sampler/set_logit_bias/set_allowed/set_history) operate on the currently selected slot.  Slots share
    /// the weights and the chunk scratch; each has its own recurrent state, K/V/indexer caches, position and
    /// last-stage sampler/history/bias/allowed state, and the MTP head's cells/pending row when present.  A switch
    /// happens only between whole forwards.
    int slot_count() const;
    int slot() const;
    bool select_slot(int slot, std::string& err);
    int64_t pos() const;
    int64_t vocab() const;
    uint64_t device_bytes() const;
    /// Routed expert weights held in pinned host USM (NC_SPILL=1); device_bytes() never includes these.
    uint64_t host_bytes() const;
    /// The routing counted since load (Options::usage), layer-major: a row of `n_expert` doubles a trunk layer that
    /// routes, summed over the stages.  False with `err` when the histogram was not asked for.
    bool usage_counts(std::vector<double>& heat, std::string& err) const;
    void set_dump(Dump d);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::core
