<!--
SPDX-FileCopyrightText: 2026-2027 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# Intel-only support contract

Status: **Active contract (updated 2027-01-01 for XeWay 2.0.0).** This document defines what hardware and OS XeWay
supports, how its Intel artifact tiers and quality-over-speed rules work, the local-storage rule, and what evidence a
qualification or benchmark must carry. It is the root contract that model records and release gates refer to; it is
not evidence that any particular model or hardware shape has been qualified. Current catalog entries and measured
results live in `xeway`, [MODELS.md](../MODELS.md), and each model's qualification record.

## 1. Supported hardware

XeWay supports **Intel Arc GPUs only**, on Linux x86-64 with Intel's Level Zero compute runtime and the `xe` or `i915`
kernel driver. Release engines build with the Intel-only profile (`-DXEWAY_INTEL_ONLY=ON`, `-DSTRATA_LICENSE=free`,
no CUDA/HIP/oneMKL).

| Generation | Kernel path | Target VRAM classes | Target card scaling |
|---|---|---|---|
| **Alchemist** (Xe1, Arc A-series) | Xe1 DPAS (`8x8x16`), `mma_gemm` fallback where required | entry 6–8 GB, mid 12–16 GB | 1, 2, 3–4, and up to 8 cards |
| **Battlemage** (Xe2, Arc B-series) | Xe2 XMX (`8x16x16`), oneDNN MXFP4/SDPA, and Intel matrix-engine paths | 10–16 GB, 24–32 GB | 1, 2, 3–4, and up to 8 cards |

Support targets are defined by **generation, VRAM class, and card count**, not by any single development or reference
machine.

- Features, fit calculations, layouts, catalog entries, and defaults must scale across those shapes. Never hard-code a
  card count, VRAM size, slot cap, or model limit from a reference rig.
- Detect hardware capabilities dynamically (such as GPU IP version / `XeGen` class, free VRAM, and link bandwidth)
  rather than relying on fixed SKU tables.
- Every advertised layout — one card, layer split (`2..N` cards), tensor parallel (`2..8` GPUs via `HostRing` and
  optional dynamically loaded `oneCCL`), replicas, or helper card — must be implemented for both generations where the
  engine supports that layout. A layout blocked by a hardware or driver limitation needs an explicit documented
  limitation and evidence, not silence.
- Label evidence accurately: **measured on hardware**, **verified only by host/unit/mock tests**, or **unmeasured**.
  An unmeasured shape may be supported by design, but it must not be described as tested.
- Current measured hardware evidence lives in [MODELS.md](../MODELS.md) and each model's qualification record. This
  contract states the acceptance target; passing tests on one shape does not qualify every shape.

### Out of scope

- **NVIDIA and AMD GPUs receive no XeWay support.** Do not add their compatibility promises, catalog entries, release
  gates, qualification runs, benchmark claims, or optimization work.
- Inherited engine code may still contain vendor-neutral or multi-vendor paths from upstream XeStrata. Those paths are
  incidental and unsupported by XeWay. Do not remove them only for tidiness, do not advertise them as XeWay support,
  and do not spend test or release effort on them.
- CPU-only execution, Windows, and other accelerator vendors are not XeWay support targets.

## 2. Artifact tiers and quality-over-speed

XeWay supports two first-class Intel artifact tiers, unified in the same catalog, fit engine, CLI, and TUI flow so
users choose by fit, quality, and hardware support rather than format jargon.

### Tier A — XeWay Native (GGUF-free Intel-native packs)

**Primary runtime path** for Intel-native models (`kind: native`, `local_kind: native-pack`). Self-contained,
GGUF-free packs built directly from pinned upstream safetensors checkpoints and served natively by XeWay's Intel-only
SYCL engine across Alchemist and Battlemage without a container runtime.

- **Formats and quantization policy:** governed by [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md)
  and [NATIVE_TIERED_EXPERTS.md](NATIVE_TIERED_EXPERTS.md):
  - Preserve calibrated upstream Intel formats losslessly as the primary tier: **`MXFP4`** (`BlockX8` / `BlockX4`,
    E2M1 + E8M0/32) when the source checkpoint is MXFP4-calibrated, and **`AutoRound4`** (group-128 symmetric W4A16)
    when the source checkpoint is AutoRound W4A16-calibrated. Never double-quantize calibrated MXFP4 to uncalibrated
    RTN INT4.
  - Pre-pack eligible dense linears and LM heads to `Q8_0` (`kNativeQ8Rows`) or calibrated `AutoRoundG64Rot128`, keep
    small outlier-sensitive tensors exact (`BF16`/`F32`/`F16`), compress streamed PLE/Engram tables as `Q8_0` or
    `MXFP8Rows` (never raw BF16), and protect speculative drafters (MTP/DFly/DSpark/DFlash2) at high precision
    (`Q8_0`, lossless `MXFP4`, or calibrated `AutoRound4` — never 2–3 bit).
  - Smaller tiers (**`INT3`**, **`INT2`**) must use real AutoRound calibration or sensitivity-ranked mixed-precision
    tier plans (`tools/tier_plans/`) with MSE-optimal clipping — never uniform min-max RTN — and record their exact
    source and quantization method in `xeway_model.json`.
- **Catalog and packaging rules:** one consolidated XeWay Native entry per model family with selectable quant tiers
  (for example **MXFP4** default plus opt-in **INT3** / **INT2**), zero `.gguf` shards, SHA-256-verified manifests,
  and native tokenizer, vision, and drafter sidecars from the same pinned checkpoint. See
  [MODEL_IMPLEMENTATION.md](MODEL_IMPLEMENTATION.md) §2A for the native implementation contract and
  [MODELS.md](../MODELS.md) for current catalog entries and measured status.
- **Optional fallback — vLLM-XPU sidecar (`backend: vllm-xpu`):** the `xeway_sidecar.py` supervisor remains in the
  codebase as an optional, non-catalog fallback for upstream compressed-tensors or FP8 checkpoints that do not yet
  have a native engine kernel (the former `qwen4-35b-autoround-vllm` catalog entry was retired in the 2026-12-30
  catalog consolidation). When used, a sidecar config must:
  - pin an immutable stock `vllm/vllm-openai-xpu@sha256:...` image digest (do not build or maintain a custom vLLM
    image while stock works);
  - keep graph mode enabled (no `--enforce-eager`), reject CUDA-only flags such as `--moe-backend marlin`, use local
    storage, and set explicit context/concurrency/MTP limits;
  - qualify vision separately from language-only serving, and document any Battlemage-only limitation if upstream
    vLLM-XPU does not support Alchemist.
  See [VLLM_XPU_SIDECAR_IMPLEMENTATION.md](VLLM_XPU_SIDECAR_IMPLEMENTATION.md) for the historical Phase 2a reference.

### Tier B — GGUF

Existing GGUF models and GGUF-only releases remain first-class supported. GGUF work is optimized for Intel Arc
kernels, memory layout, VRAM/RAM/NVMe expert tiering, and offload behavior rather than treated as a generic fallback.

- An Intel-tuned checkpoint converted to GGUF is a Tier B artifact. Catalog promotion requires the same qualification
  gates and an honest statement of whether the result is a speed win, parity, or a quality trade-off.

### Quality over speed (both tiers)

Quality and numerical accuracy always come before speed. Any quantization tier, KV-cache setting, kernel, or engine
flag that trades output quality or numerical accuracy for speed or memory **must be opt-in and never enabled by
default**, and its trade-off must be unmistakably labeled in CLI output, TUI Engine Options (`less accurate`), and the
Review step (`↔ / ⚡` trade-off badges).

## 3. Local storage rule

Large model weights, expert tables, and PLE/Engram tables must be placed on **local storage** (NVMe/SSD) for
qualification, benchmarking, and production.

- A CIFS/SMB/NFS network share is **not valid storage for a qualified benchmark**. Network storage may be used for
  downloads or staging only.
- Benchmarks and qualification must record the storage filesystem/path class. If a run used storage outside local
  storage, label it as a **storage-regression experiment**, not an artifact or engine comparison.
- XeWay inspects model artifact paths (`--native`, `--ple-gguf`, `--pack`, `--mtp`, `--mtp-gguf`, `--draft-model`,
  `--tp-native`, `--tp-pack`, `vision.mmproj`, `vision.model`, and `vllm.checkpoint`) via `storage_warnings` in
  `xeway` when writing a config and before starting a server, warning when a mount is CIFS, SMB, NFS, SSHFS, or
  another network filesystem (covered by `tests/test_storage.py`).
- Historical reference example: moving the same Qwen4 AutoRound artifacts from CIFS staging to local disks improved
  decode by ~14–18% and cut load time from 118 s to 58 s, turning an apparent ~14% slowdown into throughput parity
  ([AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md](AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md)).

## 4. Qualification and benchmark record

Every performance or quality result quoted in a model record, catalog, changelog, or README must name:

- machine and GPU generation/model, card count, and VRAM per card;
- model family, artifact tier, quant/format, and artifact revision or pin;
- context length, concurrency, modality, and layout;
- XeWay release and engine SHA-256;
- storage location and filesystem class;
- command/config and the evidence path.

A number without those identifiers is not reusable evidence and must not be advertised. Speed claims must distinguish
measured gains from parity, regressions, or noise; do not narrow weights or add a format without a cheaper Intel
kernel or a measured memory/scheduling advantage. For exact greedy A/B token-parity runs, disable wall-clock-adaptive
window sizing (`--adapt-every 0 --spec-window min-p --spec-min-p 0 --suffix-draft 0`) and verify both intra-arm and
cross-arm equality.

## 5. Release gate integration

- [ ] Target hardware is Intel Arc Alchemist and Battlemage; no NVIDIA/AMD cells are required or claimed.
- [ ] The advertised hardware shapes are listed as measured, host-tested, or unmeasured; smaller/larger card and VRAM
  classes have scalable fit/layout logic and host tests even when not locally measured.
- [ ] The artifact tier and runtime path are recorded (Tier A XeWay Native pack, optional vLLM-XPU sidecar, or Tier B
  GGUF; no hidden prototype backend).
- [ ] Every benchmark/qualification number satisfies section 4, including local storage (no CIFS/SMB/NFS).
- [ ] Any lossy quantization tier, KV-cache setting, or speed-for-quality switch is opt-in (never default) and
  explicitly labeled in CLI, TUI, and docs.
- [ ] Any hardware, format, or modality limitation is written in the model record and catalog rather than implied.
- [ ] Vendor-neutral inherited engine code is not advertised as XeWay support.
