<!--
SPDX-FileCopyrightText: 2026-2027 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay 2.0 — Intel Native Release Overview & Qualification Status

Updated: **2027-01-01**. Status: **XeWay 2.0.0** (`VERSION = 2.0.0`, `release/xeway-2.0.0`). This document summarizes
the Intel Native architecture shipped in XeWay 2.0.0, all six consolidated XeWay Native model families in `xeway`,
what is completed for 2.0.0, and the remaining open qualification items. For authoritative per-model benchmark tables
and catalog fit numbers, see [MODELS.md](../MODELS.md) and each family's native-pack record; for hardware, artifact
tier, quality-over-speed, and local-storage rules, see [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md).

---

## 1. What XeWay 2.0.0 ships

XeWay 2.0.0 makes **Tier A XeWay Native** (GGUF-free, Intel-native packs) the primary runtime path across Intel Arc
Alchemist (Xe1) and Battlemage (Xe2) GPUs on Linux, alongside first-class **Tier B GGUF** support:

- **Consolidated MXFP4-default native catalog (`xeway`):** One XeWay Native catalog entry per model family across
  **all 6 families**, each offering **MXFP4** (lossless default, never double-quantized to RTN INT4) plus opt-in
  sensitivity-ranked mixed-precision **INT3** and (for MoE families) **INT2** tiers per
  [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md) and
  [NATIVE_TIERED_EXPERTS.md](NATIVE_TIERED_EXPERTS.md). Pre-consolidation duplicate Qwen4 GGUF/vLLM/separate-MXFP4
  entries and double-quantized RTN `INT4` tiers were retired.
- **Intel-only engine profile (`-DXEWAY_INTEL_ONLY=ON`):** Linux x86-64, `-DSTRATA_LICENSE=free` (no CUDA/HIP/oneMKL),
  shipping `flash_next` + `qwen4_35b_a3b` and TP2 geometries in `release/xeway-2.0.0/` with verified `BUILDINFO`
  features (`hy4flash*`, `nemochonk*`, `glimmer*`, `deepseek41*`, `tensor-parallel`, `tensor-cache`, `tensor-save`).
- **Native formats & KV cache:** Lossless `kNativeMxfp4` (`BlockX8`, `0x58530005`) and `MXFP4X4` (`BlockX4`,
  `0x5853000C` for 128-aligned widths such as Qwen3.8 `down_proj`), `AutoRound4`/`3`/`2`, `AutoRoundG64Rot128`
  (`0x5853000A`, rotated GDP linears + prefill), `Q8_0` (`kNativeQ8Rows`) dense/PLE, `MXFP8Rows` (`0x5853000B`)
  streamed Engram tables, and opt-in INT8 KV cache (`--kv int8`) for NemoChonk Nano and Hy4.1-Flash.
- **Intel oneAPI 2026.3 engine upgrades (Workstreams #1–#4):**
  - **WS #1:** oneDNN v3.14.2 MXFP4/INT8 GEMM and SDPA `host_scalar` hardening.
  - **WS #2:** `Runtime::wait_low_power` / `gpu::stream_sync_sleep` for long GPU waits, SKU-independent `ip_version` /
    `XeGen` detection, and `SYCL_LAUNCH_BLOCKING=1` fault diagnostics.
  - **WS #3:** Scalable `2..8` GPU `TpComm` (`HostRing` + dynamically loaded optional `oneCCL 2022.3`, `libccl.so.2`)
    and generalized N-stage TP peer wiring (`--tp-pack`/`--tp-native`/`--tp-mtp`/`--tp-device`/`--tp-shards`, plus
    `flash_next_tp4` and `qwen4_35b_a3b_tp4` geometries).
  - **WS #4:** Backported UR Level Zero v2 PR #24258 deadlock fix (`libur_adapter_level_zero_v2.so.0.12.0` bundled in
    `release/xeway-2.0.0/engine/lib/`); plain-queue L0 stream memops enabled by default, captured-graph L0 memops kept
    opt-in (`XESTRATA_STREAM_MEMOP_L0_GRAPH=1`).
- **Textual TUI & direct pack delivery:** Modern Textual terminal UI (`xeway_tui/`, bundled `.tui-venv` in
  `install.sh` and `.run`/`.deb`/`.rpm` packages) and `xeway get` fetch prebuilt public `XeWay/*` packs across all 6
  native families (with local rebuild converters retained under `tools/`) with SHA-256 verification, local-storage
  checks, and automatic `--pack`/`--native` config generation.

---

## 2. XeWay Native catalog families (6 families, 17 tiers)

Each family has one native catalog entry in `xeway` with **MXFP4** (default) plus opt-in Playbook mixed **INT3** (and
**INT2** on MoE families; exact catalog pins as of 2027-01-01):

| Family (`xeway` ID) | Source Checkpoint (pinned) | Native Components | Tiers & Pack / Resident Sizes | Prebuilt Hub Repos (`XeWay/*`) | Spec / Record |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4-35b-autoround-native`) | `intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound` (`2e67c19a…`) | `BlockX8` MXFP4 experts, Q8_0 dense/PLE/head, native MTP & Qwen3-VL vision/video (`qwen4_35b_a3b`) | **MXFP4**: 44.68 GB / 19.6 GiB<br>**INT3**: 41.35 GB / 16.5 GiB<br>**INT2**: 37.33 GB / 12.8 GiB | `…-MXFP4` (`f9a4a1be…`),<br>`…-INT3` (`2fb5444e…`),<br>`…-INT2` (`10b52799…`) | [AUTOROUND4_NATIVE_FORMAT.md](AUTOROUND4_NATIVE_FORMAT.md) |
| **Qwen3.8-Flash-Next** (`qwen38-flash-next-autoround-native`) | `intel-ai/Qwen3.8-Flash-Next-MXFP4-BF16Attn-PLEMXFP8-CT-AutoRound` (`702d1104…`) | `BlockX8` gate/up + `BlockX4` (`0x5853000C`) down_proj, Q8_0 dense/PLE/head, native MTP & vision/video (`flash_next`) | **MXFP4**: 129.04 GB / 66.1 GiB<br>**INT3**: 116.35 GB / 54.2 GiB<br>**INT2**: 101.25 GB / 40.2 GiB | `…-MXFP4` (`a037c0ef…`),<br>`…-INT3` (`34b94e50…`),<br>`…-INT2` (`661bbee0…`) | [QWEN38_AUTOROUND_NATIVE.md](QWEN38_AUTOROUND_NATIVE.md) |
| **NemoChonk Nano** (`nemochonk-autoround-native`) | `urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound` (`0014ce43…`) | Lossless MXFP4 experts + block-40 MTP, `AutoRoundG64Rot128` GDP linears, Q8_0 dense/embed/head, native Pixtral vision, INT8 KV | **MXFP4**: 57.41 GB / 50.3 GiB<br>**INT3**: 47.74 GB / 41.3 GiB<br>**INT2**: 37.68 GB / 31.9 GiB | `…-MXFP4` (`9ac102df…`),<br>`…-INT3` (`14e5c1ab…`),<br>`…-INT2` (`ffe3a758…`) | [NEMOCHONK_NATIVE_PACK.md](NEMOCHONK_NATIVE_PACK.md) |
| **Hy4.1-Flash** (`hy41flash-autoround-native`) | `intel-ai/Hy4.1-flash-MXFP4-AutoRound` (`ef8237b5…`) | `xeway-native-plain-v1`, lossless MXFP4 experts, Q8_0 dense/head & streamed Engram (67.3 GB), native `vision.{bin,txt}`, DFly2.1 (`dfly/`), INT8 MLA KV | **MXFP4**: 156.07 GB / 80.7 GiB<br>**INT3**: 140.66 GB / 66.4 GiB<br>**INT2**: 122.09 GB / 49.1 GiB | `…-MXFP4` (`98743de8…`),<br>`…-INT3` (`e3f77b3e…`),<br>`…-INT2` (`b0d97c64…`) | [HY41FLASH_NATIVE_PACK.md](HY41FLASH_NATIVE_PACK.md) |
| **DeepSeek-V4.1-Flash-1214** (`ds41-autoround-native`) | `intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` (`e54d252f…`) | `xeway-native-plain-v1`, lossless MXFP4 experts, Q8_0 dense/head, `MXFP8Rows` streamed Engram (202.8 GB), native `deepseek4v` vision (0.97 GB), lossless-MXFP4 DSpark (7.94 GB), DSML tools | **MXFP4**: 510.22 GB (9.1 GiB dense)<br>**INT3**: 454.17 GB (3.425 bpw)<br>**INT2**: 386.22 GB (2.425 bpw) | `…-MXFP4` (`3686043b…`),<br>`…-INT3` (`a2d2fef8…`),<br>`…-INT2` (`9f24028a…`) | [DEEPSEEK41_NATIVE_PACK.md](DEEPSEEK41_NATIVE_PACK.md) |
| **Muse Glimmer 1.5 30B** (`glimmer-autoround-native`) | `intel-ai/Muse-Glimmer-1.5-30B-MXFP4-Mixed-W4A16` (`cad6c568…`) + `meta-models/Muse-Glimmer-1.5-30B-assistant` | `xeway-native-plain-v1`, dense lossless MXFP4 BlockX8 (`0x58530005`) / Playbook mixed `INT3`, native 50L `vision.{bin,txt}` (images + video), native `dflash2.pack` (1.71 GB), ATEM tokenizer | **MXFP4**: 20.38 GB / 15.4 GiB<br>**INT3**: 17.80 GB / 13.0 GiB | `…-MXFP4` (`deabc4aa…`),<br>`…-INT3` (`7d172322…`) | [MUSE_GLIMMER_1_5_IMPLEMENTATION.md](MUSE_GLIMMER_1_5_IMPLEMENTATION.md) |

> **Note:** On `ds41-autoround-native`, routed experts (153.5–268.9 GiB) and Engram tables (188.8 GiB) stream via
> VRAM/RAM/NVMe tiering while only the ~9.1 GiB dense path must sit on-card; see
> [DEEPSEEK41_NATIVE_PACK.md](DEEPSEEK41_NATIVE_PACK.md) and [MODELS.md](../MODELS.md#deepseek-v41-flash-1214).

---

## 3. Release 2.0.0 checklist

### Completed for 2.0.0

- [x] **Intel-only 2.0.0 engine builds & manifest verification:** Built and synced all 4 release geometries into
      `release/xeway-2.0.0/` (`flash_next`, `qwen4_35b_a3b`, plus TP2 geometries) with `BUILDINFO` SHA-256 hashes,
      patched `libur_adapter_level_zero_v2.so.0.12.0` (PR #24258), and verified `MANIFEST.sha256`.
- [x] **Version & release docs bumped to 2.0.0:** Updated `VERSION`, [README.md](../README.md),
      [CHANGELOG.md](../CHANGELOG.md), [MODELS.md](../MODELS.md), [docs/README.md](README.md), and
      [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md).
- [x] **Consolidated native catalog & clean public Hub staging:** Unified all 6 native families (17 tiers) to one
      catalog entry each with Playbook-aligned **MXFP4** (default) / **INT3** / **INT2** tiers (MXFP4 + INT3 on dense
      Muse Glimmer 1.5), pinned revisions, exact byte sizes, zero orphaned LFS blobs (`usedStorage == HEAD` across all
      `XeWay/*` repos), and Basalt Hugging Face model cards.
- [x] **Muse Glimmer 1.5 & Qwen4-35B-A3B 2.0.0 live gates:** Qualified `glimmer-autoround-native` (`MXFP4` 57.2 tok/s,
      mixed `INT3` 48.1 tok/s, 5/5 sanity, ATEM tools, dynamic GPU vision, DFlash2) and `qwen4-35b-autoround-native`
      (`MXFP4` 145.5 tok/s, Playbook mixed v2 `INT3` 156.5 tok/s, `INT2` 142.0 tok/s, tools & vision PASS) on 1× Arc
      Pro B70 (`release/xeway-2.0.0`, local NVMe).
- [x] **DeepSeek-V4.1-Flash-1214 native qualification:** Qualified `MXFP4`, mixed `INT3`, and mixed `INT2` with
      native `deepseek4v` vision, lossless-MXFP4 DSpark drafting, and DSML tool calling on 3× Arc Pro B70 from local
      NVMe (`engine/data/records/ds41-native-qual-2027-01-01.json`).
- [x] **Workstreams #1–#4 & Textual TUI:** Qualified oneAPI 2026.3 engine upgrades (2×/3× B70 `TpComm` / `oneCCL`,
      TP2 exact greedy parity, UR L0 v2 deadlock fix + coherency stress) and migrated the terminal UI to Textual
      with bundled `.tui-venv` packaging.

### Remaining qualification items (post-2.0.0)

- [ ] **Frozen `release/xeway-2.0.0` full-tier quality & speed gates:** Complete full 24-question quality, 40-call
      tool, long-context needle, vision, and matched GGUF baseline A/B gates on the frozen `2.0.0` binaries (local
      NVMe/SSD only) for every derived mixed `INT3` / `INT2` tier across Qwen4-35B-A3B, Qwen3.8-Flash-Next,
      NemoChonk Nano, and Hy4.1-Flash.
- [ ] **Multi-card / smaller-VRAM / Alchemist hardware matrix:** Record measured hardware results beyond the local
      Arc Pro B70 reference rig (Alchemist Xe1 A-series 6–16 GB, Battlemage B570/B580/B60 10–24 GB, and 4–8 card
      splits/TP4/TP8); today those shapes are supported by scalable fit/layout code and host tests, and remain
      labelled **unmeasured** per [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md).
- [ ] **Keep Tier B GGUF families first-class** alongside XeWay Native while per-tier and multi-hardware native
      qualification expands.

---

## 4. Honest open items

- **Muse Glimmer 1.5 (`glimmer-autoround-native`):** `MXFP4` and Playbook mixed `INT3` (with native 50L vision/video
  and native DFlash2) passed live `xe2` gating and are shipped in 2.0.0. Derived `INT2` on this dense 30B model failed
  the live quality gate (`0/5` sanity, repetition collapse) and is withheld under XeWay's quality-over-speed contract
  pending calibrated AutoRound W2A16 from BF16. Full 24-question quality, paired-frame video (`ffmpeg`), and 128K
  long-context native gates remain open.
- **DeepSeek-V4.1-Flash-1214 native limits:** Single-chat serving (`max_par: 1`), FP16-only KV cache, GGUF
  `mmproj`/DSpark loading, and >32K long-context / Alchemist qualification remain open (tracked in
  [DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md](DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md)).
- **Fine-tunes stay distinct from base native packs:** Fine-tuned variants (such as Qwen3.8 Swift/huihui, Qwen4
  Swift/Unbound/AtomicChat, NemoChonk Unbound/AtomicChat, Hy4.1 Unbound) must be built from their own checkpoints;
  base native packs are never substituted for fine-tunes.
- **Hardware coverage disclosure:** Local qualification runs on Intel Arc Pro B70 (32 GB, Xe2). Smaller VRAM classes,
  4–8 card setups, and Alchemist (Xe1) hardware remain unmeasured until run on those machines, with no local machine
  caps baked into the engine, fit logic, or catalog.
