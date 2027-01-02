<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay Documentation Index

This folder holds XeWay's contracts, native pack specifications, quantization playbooks, and per-model qualification
records. For user-facing quick start, commands, and current catalog tables, start with:

- **[README.md](../README.md)** — Overview, installation, terminal UI, APIs, multi-GPU layouts, and troubleshooting
- **[MODELS.md](../MODELS.md)** — Authoritative catalog summary, sizes, fit guidance, and reference benchmarks
- **[CHANGELOG.md](../CHANGELOG.md)** — Version-by-version release history

---

## Core Contracts & Engineering Guides

| Document | Scope |
| --- | --- |
| [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md) | Authoritative Intel-only hardware contract (Alchemist Xe1 & Battlemage Xe2, 1–8 GPUs, VRAM classes, Tier A/B artifacts, local-storage benchmark rule, required evidence identity) |
| [MODEL_IMPLEMENTATION.md](MODEL_IMPLEMENTATION.md) | Reusable new-model capability contract, XeWay Native engine implementation path, and release gate |
| [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md) | Practical Intel AutoRound / MXFP4 / INT4 / INT3 / INT2 quantization and verification playbook |
| [NATIVE_TIERED_EXPERTS.md](NATIVE_TIERED_EXPERTS.md) | Sensitivity-ranked mixed-precision expert tiering (`tools/tier_plans/`) for native packs |
| [XEWAY_2_0_NATIVE.md](XEWAY_2_0_NATIVE.md) | XeWay 2.0 Intel Native release overview, native catalog summary, checklist, and open qualification items |

---

## XeWay Native Pack & Kernel Design Specs

| Document | Scope |
| --- | --- |
| [AUTOROUND4_NATIVE_FORMAT.md](AUTOROUND4_NATIVE_FORMAT.md) | On-disk and kernel spec for native `AutoRound4` group-128 W4A16 packs |
| [QWEN38_AUTOROUND_NATIVE.md](QWEN38_AUTOROUND_NATIVE.md) | Qwen3.8-Flash-Next GGUF-free native pack conversion and single-card qualification record |
| [NEMOCHONK_NATIVE_PACK.md](NEMOCHONK_NATIVE_PACK.md) | NemoChonk Nano (`AutoRoundG64Rot128` + `MXFP4`/`INT3`/`INT2` tiers + Pixtral native vision) |
| [HY41FLASH_NATIVE_PACK.md](HY41FLASH_NATIVE_PACK.md) | Hy4.1-Flash native `xeway-native-plain-v1` pack (`MXFP4`/`INT3`/`INT2` + DFly2.1 drafter) |
| [HY41FLASH_KV_INT8_DESIGN.md](HY41FLASH_KV_INT8_DESIGN.md) | Hy4.1-Flash INT8 MLA latent KV cache (`--kv int8`) design and parity verification |
| [DEEPSEEK41_NATIVE_PACK.md](DEEPSEEK41_NATIVE_PACK.md) | DeepSeek-V4.1-Flash-1214 native pack (`MXFP4`/`INT3`/`INT2`, `MXFP8Rows` Engram tables, vision, DSpark) |

---

## Model Capability & Qualification Records

Living per-family implementation and qualification records following [MODEL_IMPLEMENTATION.md](MODEL_IMPLEMENTATION.md):

| Document | Model Family |
| --- | --- |
| [QWEN4_35B_A3B_IMPLEMENTATION.md](QWEN4_35B_A3B_IMPLEMENTATION.md) | Qwen4-35B-A3B |
| [QWEN38_FLASH_NEXT_IMPLEMENTATION.md](QWEN38_FLASH_NEXT_IMPLEMENTATION.md) | Qwen3.8-Flash-Next |
| [NEMOCHONK_IMPLEMENTATION.md](NEMOCHONK_IMPLEMENTATION.md) | NemoChonk Nano (Mistral 5 Nano 95B-A7B) |
| [HY41FLASH_IMPLEMENTATION.md](HY41FLASH_IMPLEMENTATION.md) | Hy4.1-Flash (220B A12B) |
| [DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md](DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md) | DeepSeek-V4.1-Flash-1214 (748B A16B) |
| [MUSE_GLIMMER_1_5_IMPLEMENTATION.md](MUSE_GLIMMER_1_5_IMPLEMENTATION.md) | Muse Glimmer 1.5 (30B multimodal; GGUF & XeWay Native `MXFP4`/`INT3`) |

---

## Historical & Superseded Architecture Records

These documents are preserved as dated engineering history. Where they mention retired catalog entries (such as
pre-consolidation Qwen4 GGUF/vLLM AutoRound entries), `xeway` and [MODELS.md](../MODELS.md) are authoritative:

| Document | Status |
| --- | --- |
| [XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md](XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md) | Phase 2b Intel-only native engine plan (superseded in part by 2026-12-30 catalog consolidation) |
| [VLLM_XPU_SIDECAR_IMPLEMENTATION.md](VLLM_XPU_SIDECAR_IMPLEMENTATION.md) | Phase 2a vLLM-XPU sidecar backend reference (superseded as primary path by XeWay Native) |
| [AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md](AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md) | Historical Qwen4 W4A16 AutoRound bring-up record |
| [XPU_NATIVE_THROUGHPUT_IMPLEMENTATION.md](XPU_NATIVE_THROUGHPUT_IMPLEMENTATION.md) | Historical Phase 0 XPU-native throughput contract & artifact manifests (`docs/XPU_NATIVE_*_ARTIFACTS.json`) |
