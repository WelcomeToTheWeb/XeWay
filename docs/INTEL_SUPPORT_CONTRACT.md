# Intel-only support contract

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Status: **Phase 0 contract, frozen 2026-12-26.** This document defines what XeWay supports, how its Intel artifact
tiers work, and what evidence a qualification or benchmark must carry. It is the root contract that model records and
release gates refer to; it is not evidence that any particular model or hardware shape has been qualified.

## 1. Supported hardware

XeWay supports **Intel Arc GPUs only**, on Linux x86-64 with Intel's compute runtime and the `xe` or `i915` driver.

| Generation | Kernel path | Target VRAM classes | Target card scaling |
|---|---|---|---|
| **Alchemist** (Xe1, Arc A-series) | Xe1 DPAS (`8x8x16`), `mma_gemm` fallback where required | entry 6–8 GB, mid 12–16 GB | 1, 2, 3–4, and up to 8 cards |
| **Battlemage** (Xe2, Arc B-series) | Xe2 XMX (`8x16x16`) and Intel matrix-engine paths | 10–16 GB, 24–32 GB | 1, 2, 3–4, and up to 8 cards |

Support targets are defined by **generation, VRAM class, and card count**, not by the local reference machine.

- Features, fit calculations, layouts, catalog entries, and defaults must scale across those shapes. Never hard-code a
  card count, VRAM size, slot cap, or model limit from this machine.
- Every advertised layout (one card, layer split, tensor parallel, replica, or helper card) must be implemented for
  both generations where the engine supports that layout. A layout blocked by a hardware or driver limitation needs an
  explicit documented limitation and evidence, not silence.
- Label evidence accurately: **measured on hardware**, **verified only by host/unit/mock tests**, or **unmeasured**.
  An unmeasured shape may be supported by design, but it must not be described as tested.
- Current measured hardware evidence lives in [MODELS.md](../MODELS.md) and each model's qualification record. This
  contract states the acceptance target; passing tests on one shape does not qualify every shape.

### Out of scope

- **NVIDIA and AMD GPUs receive no XeWay support.** Do not add their compatibility promises, catalog entries, release
  gates, qualification runs, benchmark claims, or optimization work.
- Inherited engine code may still contain vendor-neutral or multi-vendor paths from upstream XeStrata. Those paths are
  incidental and unsupported by XeWay. Do not remove them only for tidiness, and do not spend test or release effort on
  them.
- CPU-only execution, Windows, and other accelerator vendors are not XeWay support targets.

## 2. Artifact tiers

XeWay has two first-class Intel artifact tiers. The existing GGUF catalog remains supported while Intel-native
safetensors become the strategic path for Intel-specific formats.

### Tier A — Intel-native safetensors

Intel formats such as **AutoRound W4A16 / compressed-tensors**, FP8, and later Intel-specific quantizations.

- **Runtime order:** **vLLM-XPU sidecar first.** Use a pinned stock `vllm/vllm-openai-xpu` image and integrate it into
  normal XeWay config, lifecycle, routing, health, fit, and logging. Do not build or maintain a custom vLLM image while
  stock compressed-tensors WNA16 works.
- Required sidecar behavior: graph mode enabled, no `--enforce-eager`, no CUDA-only flags such as
  `--moe-backend marlin`, local model/offload storage, and explicit context/concurrency/MTP limits.
  Phase 2a implements this as `backend: vllm-xpu` with the `xeway_sidecar.py` supervisor and the
  `qwen4-35b-autoround-vllm` local catalog entry; see
  [docs/VLLM_XPU_SIDECAR_IMPLEMENTATION.md](VLLM_XPU_SIDECAR_IMPLEMENTATION.md).
- Vision, if offered, must be qualified separately from language-only serving.
- A sidecar may be limited to Battlemage if upstream vLLM-XPU does not support Alchemist; that limitation must be
  recorded in the model record and catalog. Alchemist stays on Tier B until a qualified native path exists.
- **Native engine W4A16/compressed-tensors support is deferred** until a concrete capability gap requires it: Alchemist
  support, single-binary/no-container deployment, low-VRAM CPU expert tiering, XeWay conversation cache, or tighter fit
  prediction. Start any native work with a measured spike, not a wholesale reimplementation. Phase 2b implements and
  qualifies that path as the GGUF-free native pack and local catalog variant `qwen4-35b-autoround-native`
  (**XeWay Native**): the promoted Tier A artifact uses **AutoRound4** group-128 experts (unchanged AutoRound packed
  words + one FP16 scale per 128 values, 4.125 bpw), Q8_0 dense/PLE/head, native MTP drafts and native vision, with
  no GGUF weight or metadata shard. Qualified 2026-12-27 on one B70 (131K core 20/20, tools 40/40, MTP parity 3/3,
  vision 4/6 known test-image ambiguity, fixed quality 22/24 vs matched UD-Q4_K_XL 21/24, throughput
  **161.2 vs 148.2 tok/s c=1 (+8.8%) and 203.2 vs 189.6 c=2 (+7.2%)** with the native HC_Q8 dense path), and on a
  two-B70 tensor-parallel pair (load 24.01 s, parity 3/3, core 20/20, tools 40/40, vision 4/6, quality 21/24 parity
  with baseline, **188.3 vs 148.2 tok/s c=1 (+27.1%) / 232.6 vs 189.6 c=2 (+22.7%)**, prompt cells 1.96–2.23 s
  vs 1.68–1.88 s single-card). The AutoRound quant plan is INT8, INT4, INT3 and INT2; the native engine implements
  the INT8/INT3/INT2 `AutoRound8/3/2` expert formats and parity tests.  On 2026-12-28 Qwen4 INT3/INT2 were rebuilt
  from Qwen4's own AutoRound compressed-tensors checkpoint and staged privately (one XeWay Native family entry;
  INT4/INT3/INT2 prebuilt tiles, INT8 planned), and Qwen3.8-Flash-Next XeWay Native INT4/INT3/INT2 were staged and
  one-card measured (basic 5/5, INT4 quality 19/24 vs UD-Q4_K_XL 20/24, decode 38.2/40.9 vs 29.6/30.5 tok/s c1/c2;
  see [`QWEN38_AUTOROUND_NATIVE.md`](QWEN38_AUTOROUND_NATIVE.md)).  INT4 remains the qualified Qwen4 pack; full
  quality/speed gates for the new INT3/INT2 tiers stay open. The native MXFP4 writer/kernels and real pack are also implemented and qualified (parity 3/3,
  load 28.02 s, core 20/20, tools 40/40, vision 6/6, fixed quality 20/24 vs AR4 22/24, decode 155.7/202.2 tok/s
  c=1/c=2 vs AR4 161.2/203.2); it is a selectable native alternative with an explicit quality trade-off while AR4
  remains primary. The TUI/`xeway get` can download the public upstream checkpoint and pack native AR4/MXFP4
  automatically, and `xeway self-update`/TUI `U` updates the program through the normal installer upgrade path.
  See
  [XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md](XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md) and
  [AUTOROUND4_NATIVE_FORMAT.md](AUTOROUND4_NATIVE_FORMAT.md).

### Tier B — GGUF

Existing GGUF models and GGUF-only releases remain supported. GGUF work is optimized for Intel Arc kernels, memory
layout, and offload behavior rather than treated as a generic fallback.

- An Intel-tuned checkpoint converted to GGUF (for example AutoRound W4A16 experts with a local BF16 PLE table) is a
  Tier B artifact. Catalog promotion still requires the normal qualification gates and an honest statement of whether
  the result is a speed win, parity, or a quality trade-off.
- Keep the two tiers in the same fit/catalog/UI flow so users choose by fit, quality, and hardware support, not by
  format jargon.

## 3. Local storage rule

Large model weights, expert tables, and PLE/engram tables must be placed on **local storage** (NVMe/SSD) for
qualification, benchmarking, and production.

- A CIFS/SMB/NFS network share is **not valid storage for a qualified benchmark**. Network storage may be used for
  downloads or staging only.
- Benchmarks and qualification must record the storage filesystem/path class. If a run used storage outside local
  storage, label it as a storage-regression experiment, not an artifact or engine comparison.
- XeWay checks large main/`--ple-gguf`/`--pack`/vision paths when it writes a config and before it starts a server
  (`storage_warnings` in `xeway`), and warns when the mount is CIFS, SMB, NFS, or another network filesystem. The
  warning names the flag, path, filesystem type, and local-storage recommendation; fit/config/start checks are
  covered by `tests/test_storage.py`.
- The dated AutoRound retest is the reference example: moving the same artifacts from CIFS staging to local disks
  improved decode by about 14–18% and cut load time from 118 s to 58 s, changing the conclusion from "~14% slower" to
  throughput parity. See
  [docs/AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md](AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md) and
  `qualification-20261226/local-retest-20261226/`.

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
kernel or a measured memory/scheduling advantage.

## 5. Release gate integration

- [ ] Target hardware is Intel Arc Alchemist and Battlemage; no NVIDIA/AMD cells are required or claimed.
- [ ] The advertised hardware shapes are listed as measured or unmeasured; smaller/larger card and VRAM classes have
  scalable fit/layout logic and host tests even when not locally measured.
- [ ] The artifact tier and runtime path are recorded (Tier A sidecar or Tier B GGUF; no hidden prototype backend).
- [ ] Every benchmark/qualification number satisfies section 4, including local storage.
- [ ] Any hardware, format, or modality limitation is written in the model record and catalog rather than implied.
- [ ] Vendor-neutral inherited engine code is not advertised as XeWay support.
