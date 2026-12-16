<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# KVA: Approximate Long-Prompt Prefill (opt-in)

> **Inherited XeStrata documentation.** For XeMaya's current model support, qualification limits and
> direct oneAPI build, start with the [XeMaya documentation map](../DOCUMENTATION.md).
> Upstream measurements and feature descriptions below are not fresh XeMaya validation.


KVA (upstream 0.2.7) reads the early layers of a long prompt exactly during prefill and builds only the state of the late layers.
What a late layer builds is its GDN recurrence state and convolution history, its QSA K/V pages and its indexer keys.
Its attention output, its output projection, its MoE half (router, experts, shared expert) and the transfers of those experts are skipped.
For the approximated positions, every late layer takes as its input the residual entering the first late layer.
The last part of the prompt (the tail) is read exactly through every layer, as before.
Decode runs on the usual path over the state KVA built.

**KVA** accelerates long-prompt prefill by computing early layers exactly while updating only state (GDN recurrent
state, conv history, QSA KV pages, and indexer keys) in late layers, skipping attention output projections and MoE
compute/transfers. The prompt suffix is always computed exactly across all layers, and decode runs normally.

Because this approximation can change answers, it is **off by default**. Enable with `XESTRATA_KVA=1` (approximates
layers 36-47 and keeps the final 2,048 tokens exact).

## When it applies

Applies only when all of the following hold (otherwise a single log line states why it was skipped):

- Model is Qwen3.8-Flash-Next (48 layers, 512 experts; other models require `XESTRATA_KVA_ANY_MODEL=1` for research).
- Single GPU (no layer split) and no `--batch` slots.
- Starting from position 0 (subsequent turns read new tokens exactly) with no images.
- Prompt length >= `XESTRATA_KVA_MIN_PROMPT` (4,096) and > `suffix + 64`.

- Approximates whole chunks before the suffix (incompatible with `XESTRATA_PREFILL_LAYER_MAJOR=1`).
- **MTP:** builds draft KV from the split-boundary residual for approximated chunks; the main model verifies every
  token, so only draft acceptance rate (speed) can change.
- **Conversation cache:** cached approximated cells are reused across turns; new turns compute new tokens exactly.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `XESTRATA_KVA` | off | `1` enables KVA (split 36, suffix 2,048) |
| `XESTRATA_KVA_SPLIT` | `36` | First approximated layer (0-based) |
| `XESTRATA_KVA_SUFFIX` | `2048` | Trailing tokens computed exactly |
| `XESTRATA_KVA_MIN_PROMPT` | `4096` | Minimum prompt length to trigger KVA |
| `XESTRATA_KVA_SKIP` | `state` | `moe` keeps full attention and skips only MoE |
| `XESTRATA_KVA_ONLY` | `all` | `gdn` or `qsa` to approximate only that layer type |
| `XESTRATA_KVA_MODE` | `identity` | `identity` or `oracle` |
| `XESTRATA_KVA_ANY_MODEL` | off | `1` allows other architectures with a warning (research) |
| `XESTRATA_KVA_CAPTURE` / `XESTRATA_KVA_ORACLE` | — | Research: capture / replay `L<layer>.bin` residuals (`*_FP32=1` for FP32) |
