<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay 2.0 release preparation — Intel Native engine featured

Updated: 2026-12-27. Status: **preparation / staged artifacts**; the 2.0 version bump and promotion of native variants
as release-qualified defaults stay gated on the frozen-release checks below.

## What 2.0 features

XeWay 2.0 is the Intel Native release: the engine reads self-contained, GGUF-free **XeWay Native** packs directly
from local storage, and the TUI/CLI installs the staged packs from private Hugging Face repositories.

1. **Qwen4-35B-A3B XeWay Native** (one entry: `qwen4-35b-autoround-native`, model **XeWay Native**, quants INT4
   INT3 INT2 + planned INT8): AutoRound4 W4A16 group-128 routed experts (`0x58530006`) with Q8_0 dense/PLE/head,
   native MTP and Qwen3-VL vision. INT4 is staged at `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` revision
   `64a617d17ab977a2fd406132563b4e57de79caea`; INT3/INT2 are derived from the same compressed-tensors AutoRound
   checkpoint's own INT4 experts (not another model's quantization) and staged at
   `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3` rev `ebbc2d0332eeeaf0f55a0102e433362056524207` (40,649,581,590 B pack)
   and `…-INT2` rev `ed71770ad557501cd1b43d56373dcc54c5f9b103` (36,623,049,695 B pack).  All three tiles download the
   complete staged pack prebuilt through the TUI; INT4 remains the qualified pack, INT3/INT2 gates stay open.
2. **Qwen3.8-Flash-Next XeWay Native** (one entry: `qwen38-flash-next-autoround-native`, family
   **Qwen3.8-Flash-Next**, model **XeWay Native**, quants **INT4 INT3 INT2**): built directly from
   `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897` by
   `tools/autoround_qwen4_native.py`; the checkpoint's own GPTQ g128 experts become native AutoRound4 blocks with
   no requantization, and the checkpoint's own BF16 PLE shards become the Q8_0 `ple.bin` table. The native writer
   derives INT3/INT2 from the same checkpoint's INT4 experts; dense/head/PLE, native `mtp-rt` and
   `vision.safetensors` are shared from the INT4 pack.  Staged privately: INT4
   `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4` (127,149,168,097 B), INT3 `…-INT3` rev
   `be01cd8ef0ddfdac92d460b3342557529f1e8be1` (113,937,110,727 B), INT2 `…-INT2` rev
   `903266cbd555e5ac6c3c3b2b5ad2dc55b57a40d9` (98,837,616,321 B).  One-card measured on xe0: basic 5/5 all tiers,
   fixed quality native INT4 19/24 vs Unsloth UD-Q4_K_XL 20/24, decode 38.2/40.9 tok/s c1/c2 vs baseline
   **c=1 29.6 tok/s (30.4, 28.8); c=2 30.5 tok/s (30.6, 30.4)**. See [`QWEN38_AUTOROUND_NATIVE.md`](QWEN38_AUTOROUND_NATIVE.md).
3. **NemoChonk Nano XeWay Native**: AutoRound W4A16 g64 rotated GDP linears in `AutoRoundG64Rot128`
   (`0x5853000A`), exact BF16/F32 dense, lossless MXFP4 routed experts, converted tekken tokenizer and Pixtral
   vision store (see [`NEMOCHONK_NATIVE_PACK.md`](NEMOCHONK_NATIVE_PACK.md)); staged in the TUI as a local native pack.
4. **Intel Native release profile:** Linux-only, Intel Arc Alchemist/Battlemage builds via
   `-DXEWAY_INTEL_ONLY=ON`; `release/xeway-<version>` carries a `flash_next` engine and a `qwen4_35b_a3b` engine
   from the same source tree, plus the native vision reader.
5. **Prebuilt-pack TUI fetch:** `xeway get`/TUI downloads a staged native pack directly from its private Hub repo
   (token-aware API listing and curl auth), verifies sizes/LFS hashes, and writes the `--pack` config with the pack's
   own tokenizer, MTP and vision. No local re-quantization is needed for the staged tiers.

## Release checklist for the 2.0 bump

- [ ] Rebuild both engine shapes from the current branch (`install.sh --rebuild` or `tools/make_release.sh`) and
      record engine/vision/tp2 SHA-256 in `BUILDINFO`; do not reuse pre-native rcs.
- [ ] Point `VERSION`, `README.md`, `CHANGELOG.md` and `MODELS.md` at `2.0.0` only after the gates below are signed.
- [x] Freeze and upload the private staged repositories for Qwen3.8 INT4/INT3/INT2 and Qwen4 INT4/INT3/INT2; pin
      their commit revisions and pack byte sizes in the catalog entries.  Keep **one XeWay Native entry per model
      family** (tiers are tiles inside that entry); leave the other GGUF variants as they are.  Done 2026-12-28:
      Qwen3.8 INT4 rev `92f3c3ac…`, INT3 rev `be01cd8e…`, INT2 rev `903266cb…`; Qwen4 INT4
      rev `64a617d1…`, INT3 rev `ebbc2d03…`, INT2 rev `ed71770a…`.  Uninstalled prebuilt tiles report their staged
      pack byte size in the TUI.
- [ ] Run the Qwen3.8 INT4/INT3/INT2 smoke/gate matrix on the frozen release from local storage only
      (`xe0`/`xe1`, production on `xe2` untouched and restored/verified with `python3 xeway status`): text/streaming/
      Anthropic API, tools, fixed quality probe, comparable Unsloth `UD-Q4_K_XL` baseline, MTP parity and local
      throughput cells c=1/c=2, vision, and a long-context needle.
- [ ] Run the same release smoke on the Qwen4 native pack/tiers (`qwen4-35b-autoround-native` + INT4/INT3/INT2).
- [ ] Record measured vs. host-tested vs. unmeasured shapes honestly per `docs/INTEL_SUPPORT_CONTRACT.md`; no
      hardware cap is derived from this 2-card B70 machine.
- [ ] Keep GGUF families as the fallback route until each native variant passes its gate.

## Honest open items

- **Glimmer 1.5, Inkling-2-Mini, SenseNova-Loop-9B:** TUI families still lack an AutoRound-native engine binding and
  their own AutoRound-calibrated INT4/INT3/INT2 builds; do not point them at another model's AutoRound pack.
- **NemoChonk INT3/INT2:** the base AutoRound checkpoint's routed experts are lossless MXFP4 and its native
  AutoRound work covers only the gated-delta linears; INT3/INT2 need new AutoRound quantization of the base and/or
  engine kernels.
- **Qwen3.8 fine-tunes** (Swift/DavidAU/GSQ/huihui variants) must be quantized from their own checkpoints; the base
  Qwen3.8 native pack is not a substitute for them.
- **Full multi-card/smaller-VRAM/Alchemist matrix** for the new Qwen3.8 native packs remains unmeasured on this
  reference machine (only the one-B70 qualification shape is measured here).
