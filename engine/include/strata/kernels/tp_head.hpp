// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The tensor-parallel layout's split head: each GPU scores its share of the vocabulary (a row range of the same head
// weights), takes each row's greedy pick over that share, and the two picks cross in one exchange of 4 floats a row
// (tp_allreduce, exact).  The merge keeps sample_tokens' greedy rule: the larger value, the lower id of a tie, NaN and
// -inf never taken, 0 where nothing was.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Row t's pick over this GPU's share [v0, v0 + vn) of an n_vocab vocabulary, from `logits` (rows of vn floats):
/// pick[rank * 2T + t] = its value, pick[rank * 2T + T + t] = its id (n_vocab: none); all other ranks' 2T floats are 0.
void tp_head_pick_local_n(const float* logits, int T, int vn, int v0, int n_vocab, int rank, int nranks, float* pick,
                          void* stream);
/// After the exchange (all `nranks` GPUs' `2 * nranks * T` floats in `pick`): out[t] = row t's greedy pick.
void tp_head_pick_merge_n(const float* pick, int T, int nranks, int n_vocab, int* out, void* stream);

/// 2-GPU compatibility overloads (`nranks == 2`).
void tp_head_pick_local(const float* logits, int T, int vn, int v0, int n_vocab, int gpu, float* pick, void* stream);
void tp_head_pick_merge(const float* pick, int T, int n_vocab, int* out, void* stream);

// The split DRAFT head (MtpDrafter, XESTRATA_TP_DRAFT_HEAD_SPLIT): each GPU scores its share of the draft head's rows
// for one row, and its greedy pick crosses with the softmax mass of its share - 3 floats a GPU, one exact exchange.
/// x[rank * 3 + 0, 1, 2] = the share's largest logit, its token id (`ids[local index]`; -1: none taken), and
/// sum(exp(l - max)) over the share; all other ranks' 3 floats are 0.  NaN and -inf never taken, lower index keeps tie.
void tp_draft_pick_local_n(const float* logits, int vn, const int32_t* ids, int rank, int nranks, float* x,
                           void* stream);
/// After the exchange (all `nranks` GPUs' `3 * nranks` floats in `x`): global greedy pick and softmax probability
/// `1 / sum(exp(l - max))` folded in ascending rank order 0..nranks-1 (bit-identical across all GPUs).
void tp_draft_pick_merge_n(const float* x, int nranks, int32_t* out_id, float* out_prob, void* stream);

/// 2-GPU compatibility overloads (`nranks == 2`).
void tp_draft_pick_local(const float* logits, int vn, const int32_t* ids, int gpu, float* x, void* stream);
void tp_draft_pick_merge(const float* x, int32_t* out_id, float* out_prob, void* stream);

}  // namespace strata::kernels
