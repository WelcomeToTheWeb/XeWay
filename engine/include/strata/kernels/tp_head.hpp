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
/// pick[gpu * 2T + t] = its value, pick[gpu * 2T + T + t] = its id (n_vocab: none); the other GPU's 2T floats are 0.
void tp_head_pick_local(const float* logits, int T, int vn, int v0, int n_vocab, int gpu, float* pick, void* stream);
/// After the exchange (both GPUs' 4T floats in `pick`): out[t] = row t's pick of the whole vocabulary.
void tp_head_pick_merge(const float* pick, int T, int n_vocab, int* out, void* stream);

// The split DRAFT head (MtpDrafter, XESTRATA_TP_DRAFT_HEAD_SPLIT): each GPU scores its share of the draft head's rows
// for one row, and its greedy pick crosses with the softmax mass of its share - 3 floats a GPU, one exact exchange.
/// x[gpu * 3 + 0, 1, 2] = the share's largest logit, its token id (`ids[local index]`; -1: none taken), and
/// sum(exp(l - max)) over the share; the other GPU's 3 floats are 0.  NaN and -inf never taken, the first of a tie kept.
void tp_draft_pick_local(const float* logits, int vn, const int32_t* ids, int gpu, float* x, void* stream);
/// After the exchange (both GPUs' 6 floats in `x`): the pick of the two (GPU 0's share holds the lower draft indices,
/// so it keeps a tie, as one head's argmax keeps the first), and its probability under the whole draft head's softmax
/// 1 / sum(exp(l - max)).  Both GPUs compute the same bits from the same 6 floats.
void tp_draft_pick_merge(const float* x, int32_t* out_id, float* out_prob, void* stream);

}  // namespace strata::kernels
