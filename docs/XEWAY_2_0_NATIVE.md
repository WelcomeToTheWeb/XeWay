<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay 2.0 release preparation — Intel Native engine featured

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Updated: 2026-12-28. Status: **local 2.0.0 test build** of the merged XeWay Native engine; promotion of native
variants as release-qualified defaults stays gated on the frozen-release checks below.

## What 2.0 features

XeWay 2.0 is the Intel Native release: the engine reads self-contained, GGUF-free **XeWay Native** packs directly
from local storage, and the TUI/CLI installs the staged packs from public Hugging Face repositories.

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
   `vision.safetensors` are shared from the INT4 pack.  Staged publicly: INT4
   `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4` (127,149,168,097 B), INT3 `…-INT3` rev
   `be01cd8ef0ddfdac92d460b3342557529f1e8be1` (113,937,110,727 B), INT2 `…-INT2` rev
   `903266cbd555e5ac6c3c3b2b5ad2dc55b57a40d9` (98,837,616,321 B).  One-card measured on xe0: basic 5/5 all tiers,
   fixed quality native INT4 19/24 vs Unsloth UD-Q4_K_XL 20/24, decode 38.2/40.9 tok/s c1/c2 vs baseline
   **c=1 29.6 tok/s (30.4, 28.8); c=2 30.5 tok/s (30.6, 30.4)**. See [`QWEN38_AUTOROUND_NATIVE.md`](QWEN38_AUTOROUND_NATIVE.md).
3. **NemoChonk Nano XeWay Native** (one entry: `nemochonk-autoround-native`, family **NemoChonk Nano 95B-A7B**,
   model **XeWay Native**, quants **INT4 INT3 INT2**): the 224 gated-delta linears stay in AutoRound W4A16 g64
   `AutoRoundG64Rot128` (`0x5853000A`), exact BF16/F32 dense, the 29 routed-expert layers (including MTP block 40)
   use AutoRound4/3/2 group-128 derived from the checkpoint's own MXFP4 experts, and the native Pixtral
   `vision.bin`/`vision.txt` store and converted `tekken` tokenizer are included.  Public staged repos:
   INT4 `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT4` rev
   `ac677e09c4f3939bb951fdc99eb10a05d7adde93` (58,812,868,526 B), INT3
   `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT3` rev
   `6f1ccab9f3c3f8306dcf4fd1ca836c14d896ed58` (48,595,543,936 B), INT2
   `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT2` rev
   `a366487b350f37d87bd2e5661d5d633aadf34abb` (36,918,601,539 B).  All three packs passed a two-B70 native
   load/generate smoke (`tokens:
   1035,1032`; 189.6/180.1/137.5 s loads, 51.57/42.05/31.18 GiB on xe0+xe1, production on xe2 ready after each
   window); the base pack's recorded qualification is basic 7/7, tools 40/40, vision, 120K needle and quality 21/24,
   decode 77.8/80.2 tok/s c=1/c=2 (see [`NEMOCHONK_NATIVE_PACK.md`](NEMOCHONK_NATIVE_PACK.md)).
4. **Intel Native release profile:** Linux-only, Intel Arc Alchemist/Battlemage builds via
   `-DXEWAY_INTEL_ONLY=ON`; `release/xeway-<version>` carries a `flash_next` engine and a `qwen4_35b_a3b` engine
   from the same source tree, plus the native vision reader.
5. **Prebuilt-pack TUI fetch:** `xeway get`/TUI downloads a staged native pack directly from its public Hub repo
   (token-aware API listing and curl auth), verifies sizes/LFS hashes, and writes the `--pack` config with the pack's
   own tokenizer, MTP and vision. No local re-quantization is needed for the staged tiers.

## Release checklist for the 2.0 bump

- [ ] Rebuild both engine shapes from the current branch (`install.sh --rebuild` or `tools/make_release.sh`) and
      record engine/vision/tp2 SHA-256 in `BUILDINFO`; do not reuse pre-native rcs.
- [ ] Point `VERSION`, `README.md`, `CHANGELOG.md` and `MODELS.md` at `2.0.0` only after the gates below are signed.
- [x] Freeze and upload the public staged repositories for Qwen3.8 INT4/INT3/INT2 and Qwen4 INT4/INT3/INT2; pin
      their commit revisions and pack byte sizes in the catalog entries.  Keep **one XeWay Native entry per model
      family** (tiers are tiles inside that entry); leave the other GGUF variants as they are.  Done 2026-12-28:
      Qwen3.8 INT4 rev `92f3c3ac…`, INT3 rev `be01cd8e…`, INT2 rev `903266cb…`; Qwen4 INT4
      rev `64a617d1…`, INT3 rev `ebbc2d03…`, INT2 rev `ed71770a…`.  Uninstalled prebuilt tiles report their staged
      pack byte size in the TUI.  NemoChonk Nano INT4/INT3/INT2 staged publicly and pinned: INT4
      rev `ac677e09…` (58,812,868,526 B), INT3 rev `6f1ccab9…`
      (48,595,543,936 B), INT2 rev `a366487b…` (36,918,601,539 B).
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
- **NemoChonk tier gates:** the NemoChonk INT4/INT3/INT2 native packs are staged publicly and all three passed a
  two-B70 load/generate smoke; separate quality/speed gates for the derived tiers, the full frozen-release matrix
  (4/6/8-card pairs, Alchemist/smaller-VRAM shapes, long multi-slot soak, same-base comparison against the source
  MXFP4 pack), and release promotion remain open.
- **Qwen3.8 fine-tunes** (Swift/DavidAU/GSQ/huihui variants) must be quantized from their own checkpoints; the base
  Qwen3.8 native pack is not a substitute for them.
- **Full multi-card/smaller-VRAM/Alchemist matrix** for the new Qwen3.8 native packs remains unmeasured on this
  reference machine (only the one-B70 qualification shape is measured here).
