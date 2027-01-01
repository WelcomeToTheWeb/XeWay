<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# Intel Arc Model Setup & Quantization Playbook

**Purpose:** a step-by-step operational guide for quantizing, packing, verifying, and shipping models specifically for **Intel Arc GPUs** (Alchemist Xe1 and Battlemage Xe2) in **XeWay Native** (`kind: native`, GGUF-free Tier A artifacts).

This playbook complements [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md) (the Intel-only hardware, storage, and evidence rules) and [MODEL_IMPLEMENTATION.md](MODEL_IMPLEMENTATION.md) (the capability matrix and release gates). Follow it whenever onboarding a new model family, adding a quantization tier, or auditing an existing native pack.

---

## 1. Intel Arc quantization principles

Quantizing for Intel Arc (Xe1 DPAS `8x8x16` and Xe2 XMX `8x16x16` via DPC++/SYCL) has different sweet spots from CPU/CUDA GGUF presets:

1. **Preserve upstream Intel-calibrated formats losslessly first.**
   - If upstream publishes a calibrated **AutoRound W4A16** (`compressed-tensors` or `auto_gptq`, group-128 symmetric) checkpoint, pack experts losslessly into **`AutoRound4`** (`0x58530006`, 66 B / 128 values, **4.125 bpw**). Do not repack to Q4_0 (4.5 bpw).
   - If upstream publishes a calibrated **MXFP4** (`compressed-tensors`, E2M1 + E8M0 per 32 values) checkpoint, pack experts losslessly into **`kNativeMxfp4` (`BlockX8`)** (`0x58530005`, 136 B / 256 values, **4.25 bpw**).
   - **Never double-quantize MXFP4 → RTN INT4.** Decoding group-32 E2M1 MXFP4 to float32 and running uncalibrated group-128 RTN saves only **~2.9% expert bytes** (4.25 → 4.125 bpw) while destroying calibrated per-32 scales and degrading quality. When the source checkpoint's experts are MXFP4, **lossless `MXFP4` is the primary 4-bit tier**.
2. **Pre-pack eligible dense linears and heads to `Q8_0` (`kNativeQ8Rows`).**
   - Storing BF16 dense projections on disk forces the engine to re-quantize BF16 → Q8_0 on CPU at every startup (adding 40–60+ s to load time) and bloats downloads.
   - Pre-pack eligible dense projections and `output.weight` as Q8_0 (or `kNativeQ8Rows` kind 6), and enable `XESTRATA_HC_Q8` where the architecture has hyper-connection projections.
   - Keep **small or outlier-sensitive tensors exact (`BF16`/`F32`/`F16`)**: norms, biases, routers, short `conv1d`, `alpha`/`beta` decay projections, lightning indexers, and stream gates.
   - Where a calibrated rotated INT4 dense recipe exists (e.g., NemoChonk's 224 gated-delta projections in **`AutoRoundG64Rot128`**, `0x5853000A`, 34 B / 64 values + runtime Sylvester H128 rotation), preserve those blocks losslessly and run direct int4 SYCL kernels rather than expanding to Q8_0 at load.
3. **Never leave giant streamed tables (PLE / Engram) in raw BF16.**
   - Streamed n-gram/PLE/Engram tables (tens to hundreds of GB) are read from local NVMe/SSD during inference.
   - Store them as **`Q8_0`** (raw `ple.bin`, as on Qwen4/Qwen3.8) or **`MXFP8Rows`** (`0x5853000B`, 33 B / 32 values, as on DeepSeek-V4.1) — cutting disk footprint and SSD bandwidth roughly in half relative to BF16 with negligible quality loss.
   - Always mark streamed tables explicitly in `xeway_model.json` so fit accounting never miscounts them as resident VRAM/RAM.
4. **Protect speculative drafters (MTP / DFly / DSpark).**
   - Draft weights are tiny (<1–2% of total model size), yet speculative decoding provides 25–45%+ of decode throughput.
   - **Never crush drafter experts to 2-bit or 3-bit.** Keep MTP/drafter experts in `Q8_0`, lossless `MXFP4`, or calibrated `AutoRound4` — even in `INT3` / `INT2` target packs.
5. **No naive min-max RTN for `< 4 bpw` tiers — and honest naming.**
   - Uncalibrated round-to-nearest (RTN) min-max quantization over 128-value groups collapses at 3-bit and breaks at 2-bit (a single outlier stretches `[min, max]` and wipes out the remaining 127 weights).
   - **Preferred path for INT8 / INT3 / INT2:** run **real Intel AutoRound** (`auto-round` signSGD + learned clipping bounds) directly from a **BF16 or FP8 base checkpoint** on a calibration dataset (128–512 samples).
   - **If no BF16/FP8 base exists** and a smaller tier must be derived from a 4-bit source for lower-VRAM cards:
     - Do **not** use raw min-max RTN over unrotated group-128.
     - Use **sensitivity-ranked mixed-precision tier plans** (`xs1`/`xs3` in `tools/tier_plans/*.json` — keep early/late layers and `down_proj` at 4-bit/MXFP4, compress middle `gate`/`up` first; see [NATIVE_TIERED_EXPERTS.md](NATIVE_TIERED_EXPERTS.md)), plus **MSE-optimal clipping / activation-weighted imatrix** and, where kernels support it, **block-Hadamard rotation (`H128`) + smaller groups (`g64`/`g32`)**.
     - **Label honestly:** reserve the name `AutoRound INT3` / `AutoRound INT2` for weights actually calibrated by Intel AutoRound; label derived tiers honestly (e.g., `Derived INT3` / `Mixed INT3`) with their exact source and method in `xeway_model.json`.
6. **Design for all Intel Arc shapes (1–8 cards, 6–32 GB VRAM, Alchemist & Battlemage).**
   - Never hard-code the local reference rig's card count, VRAM size, or slot cap into pack layouts, converters, fit math, or catalog metadata.

---

## 2. Supported native format reference

| Format | Engine ID | Group | Block bytes | Bits/weight | Best use on Intel Arc |
|---|---|---:|---:|---:|---|
| `AutoRound4` | `0x58530006` | 128 | 66 | 4.125 | Primary routed experts from calibrated AutoRound W4A16 (`compressed-tensors` / `auto_gptq` g128) |
| `MXFP4` (`BlockX8` / ggml 39) | `0x58530005` / `39` | 32 (×8) | 136 / 17 | 4.25 | Primary routed experts & MTP experts from calibrated MXFP4 checkpoints (lossless regroup) |
| `AutoRoundG64Rot128` | `0x5853000A` | 64 | 34 | 4.25 | Pre-rotated (Sylvester H128) sensitive dense/recurrent linears (e.g., NemoChonk GDP) |
| `Q8_0` / `kNativeQ8Rows` | `8` / kind `6` | 32 | 34 | 8.50 | Pre-packed dense projections, LM head, `XESTRATA_HC_Q8`, MTP dense/experts, raw `ple.bin` |
| `MXFP8Rows` | `0x5853000B` | 32 | 33 | 8.25 | Streamed Engram/PLE tables from MXFP8 (`F8_E4M3` + `E8M0`) checkpoints |
| `AutoRound8` | `0x58530007` | 128 | 130 | 8.125 | High-precision expert tier (must be quantized from BF16/FP8, never from 4-bit) |
| `AutoRound3` | `0x58530008` | 128 | 52 | 3.25 | Calibrated 3-bit affine experts or mixed-tier `gate`/`up` roles (requires real calibration or clipping/imatrix) |
| `AutoRound2` | `0x58530009` | 128 | 36 | 2.25 | Calibrated 2-bit affine experts in mixed-precision plans only (never uniform RTN min-max) |

---

## 3. Decision tree: picking the right quantization recipe

```text
Inspect upstream safetensors checkpoint (config.json / params.json + index.json)
│
├── Routed experts are BF16 / FP8?
│   └── Run real Intel AutoRound (W4A16 g128, and optionally W3A16 / W2A16 with calibration)
│       → Pack as AutoRound4 (primary) + calibrated INT3/INT2/INT8 tiers.
│
├── Routed experts are calibrated AutoRound W4A16 (g128 symmetric)?
│   └── Pack losslessly as AutoRound4 (0x58530006) — PRIMARY TIER.
│       (For INT8/INT3/INT2: source from BF16/FP8 base with real AutoRound;
│        otherwise use sensitivity-ranked mixed xs1/xs3 + clipping/imatrix, never raw RTN.)
│
└── Routed experts are calibrated MXFP4 (E2M1 + E8M0/32)?
    └── Pack losslessly as MXFP4 (BlockX8 / ggml 39) — PRIMARY TIER.
        • Do NOT emit a double-quantized MXFP4 → RTN-INT4 tier.
        • Keep MTP/drafter experts lossless MXFP4 (or Q8_0).
        • Keep any calibrated AutoRound dense linears lossless (e.g. AutoRoundG64Rot128).
        • Pre-pack remaining eligible BF16/MXFP8 dense linears & head as Q8_0.
        • Compress streamed PLE/Engram tables as Q8_0 or MXFP8Rows (never raw BF16).
```

---

## 4. Step-by-step model setup procedure

Follow these seven stages in order. Do not skip Stage 4 (the pre-publish gate) before pushing any pack to Hugging Face or wiring a non-experimental tile in the catalog/TUI.

### Step 0 — Audit the upstream checkpoint and write the precision map

Before downloading full weights or writing converter code:

1. Inspect `config.json` (or `params.json`), `model.safetensors.index.json`, `tokenizer.json` / `tekken.json`, and `chat_template.jinja` at a **pinned git commit revision**.
2. Record the exact license, architecture geometry, native context length, and every tensor family:
   - Routed experts (format, group size, packing order, scale dtype, zero-point symmetry);
   - Dense projections (attention, recurrent/SSM/GDP, shared experts, hyper-connections, LM head, token embeddings);
   - Sensitive small tensors (norms, biases, routers, conv1d, indexers, stream logits);
   - Streamed tables (PLE / Engram: rows, width, source dtype, target `Q8_0` or `MXFP8Rows`);
   - Speculative drafter (MTP block, DFly, DSpark: source layers, target precision — **never INT2/INT3**);
   - Vision / multimodal tower (projector type, patch geometry, special image tokens, `vision.safetensors` vs `vision.bin`/`vision.txt`).
3. Copy the **Per-Model Quantization Recipe Table** from Section 6 into `docs/<MODEL>_NATIVE_PACK.md` and lock every row before coding.

### Step 1 — Check local storage and fetch the pinned source

1. Enforce the **local storage rule** (`docs/INTEL_SUPPORT_CONTRACT.md` §3): all packs, checkpoints used during packing, and every qualification/benchmark run must live on **local NVMe/SSD** — never CIFS/SMB/NFS.
2. Check free disk space:
   - Standard build: `checkpoint_bytes + pack_bytes + 8 GiB` headroom.
   - Large models where checkpoint + pack exceed the drive (e.g., DeepSeek-V4.1): stream shards one at a time and unlink consumed shards (`--stream-shards --delete-shards`), requiring `pack_bytes + max_shard_bytes + 8 GiB`.
3. Never mix weights, PLE/Engram tables, tokenizers, or drafters from a different model or fine-tune into the pack.

### Step 2 — Convert and verify the GGUF-free native pack

1. Implement or extend `tools/<model>_native.py` (sharing block quantizers rather than duplicating math).
2. Write a complete, self-contained pack directory with **zero `.gguf` files**:
   - `xeway_model.json`: format version, pinned source repo/revision (and base repo/revision), geometry, quantization provenance per component, file inventory with exact byte sizes and SHA-256 hashes, `resident_bytes` / `dense.pool_bytes` / `experts.bytes` / streamed table bytes, and sidecar statuses (`mtp`/`drafter`, `vision`, `tokenizer`).
   - `model.meta`: exact architecture keys validated by `XewayMetaView` / `read_*`.
   - Dense store (`dense.bin` + `index.txt` or `tensors.bin` + `tensors.txt`) and routed experts (`experts.bin` + `native_experts.txt` or native tensor store).
   - Native tokenizer (`tokenizer/`) with exact protocol/control-token promotion (`<think>`, `<tool_call>`, etc.) verified against the reference tokenizer.
   - Native vision store (`vision.safetensors` or `vision.bin` + `vision.txt`) and native drafter (`mtp-rt/`, `dfly/`, or combined block) where present.
3. Run **offline integrity and parity checks** before touching a GPU:
   - Synthetic tiny-checkpoint unit test (`tests/test_<model>_native.py`): builds a pack with no GPU/network, checks zero `.gguf`, manifest hashes, shape orientation, lossless expert regroup exactness, and refusal of invalid `qzeros`/dtypes/shapes.
   - Real-pack value checks: sample unquantized tensors byte-exact to source; sample lossless MXFP4/AutoRound4/AutoRoundG64 experts exact against source formulas; verify tokenizer vocab/merges/chat template parity; verify CPU vision embeddings match reference (`max abs diff == 0.0` or documented tolerance).

### Step 3 — Engine loader, Intel-only build, and kernel parity

1. Build with **`-DXEWAY_INTEL_ONLY=ON`** (Linux x86-64, Intel Arc Alchemist + Battlemage, DPC++ free mode).
2. Register any new format ID across all paths:
   - Type/row geometry (`gguf_reader.hpp` / `xeway_tensor_store.hpp` / `native_fmt`),
   - GPU decode (`iq_kernels.cpp` / `native_mmvq_kernels.hpp`),
   - GPU prompt MMQ + FP16 fallback (`iq_mmq_kernels.hpp` / `dq_*`),
   - CPU reference/fallback (`cpu/native_expert.cpp`),
   - Parity binary (`native_expert_parity` / `ar64_parity` — must report **0 failures** CPU vs GPU vs float).
3. Verify `xeway` fit & layout unit tests across **1, 2, 4, 6, 8 cards** and **Alchemist (6–16 GB) + Battlemage (10–32 GB)** shapes (`tests/test_native_variant.py`, `tests/test_storage.py`).

### Step 4 — Mandatory pre-publish GPU gate (on local storage & frozen release)

Run on the **frozen release binary** (e.g., `release/xeway-<version>/engine/xestrata-engine` + `xestrata-vision`), never only a scratch build, from **local NVMe/SSD**. Wrap long windows in `systemd-run --user --unit=...` with an `EXIT` trap that restores any pre-existing production server via `systemd-run --user --scope` and checks `python3 xeway status`.

#### Stage 4a — Fast capability & sanity gate (fail-fast, ~5–10 min)

Must pass **100%** before spending time on the long quality probe or pushing to Hugging Face:

| Check | Requirement |
|---|---|
| Manifest & storage check | Zero `.gguf`, all listed files present and hash-verified, local NVMe/SSD path (no CIFS/SMB/NFS) |
| Load & VRAM HWM | Clean load on target layout; record load time (s) and per-card VRAM high-water mark (GiB) |
| `basic` suite (7/7) | Short math, greedy 2× identical repeatability, SSE streaming, strict JSON schema, Anthropic `/v1/messages`, 8K needle, 32K needle |
| Long-context & boundary | 120K needle exact recall + over-limit prompt (> `max_context`) cleanly refused with HTTP 400 |
| Tool calling | `tools` **40/40** exact tool names & arguments |
| Vision (if present) | Single image, multi-image ordering, and concurrent text + image (`max_tokens >= 512` when thinking is on) |
| Speculative drafter (if present) | MTP/DFly loaded cleanly; `draft_n` / `draft_n_accepted` reported in timings/metrics; acceptance rate healthy (no collapse vs baseline) |
| Fast quality sanity (`q0..q8`) | 9 fast deterministic greedy math/coding questions (~2 min) — immediately catches broken RTN / mis-ordered rows / tokenizer bugs |

#### Stage 4b — Full quality & matched A/B gate (before catalog promotion)

1. **Full 24-question fixed quality probe** (`q` 12 greedy + `s` 12 seeded sampled at `max_tokens=24576`):
   - Primary lossless tier (AutoRound4 / MXFP4) must match or beat the matched GGUF baseline (or record any delta honestly against the exact same base weights).
   - Any derived `< 4 bpw` tier must record its quality delta vs the lossless primary tier on the exact same base weights and engine binary; a tier with severe degradation (e.g., failing basic arithmetic or losing >3–4 points) **must not** be promoted as a normal catalog tile.
2. **Matched throughput A/B** (`c=1`, `c=2`, and `c=4` where supported; ≥2 repeats × 4 writing prompts × 512 tokens + 5.4K prompt cells):
   - Record median aggregate tok/s, per-chat decode tok/s, TTFT, prompt read time, and MTP/DFly draft acceptance rate.
   - Record every required benchmark identity field (`docs/INTEL_SUPPORT_CONTRACT.md` §4): machine, GPU gen/model, card count, VRAM, model/tier/revision, context, concurrency, modality, layout, XeWay release, engine SHA-256, storage class, command, and evidence path.

### Step 5 — Catalog, TUI, and multi-card layout wiring

1. Add **one XeWay Native catalog entry per model family** (`author: "XeWay Native"`, `kind: "native"`, `local_kind: "native-pack"`) with tier tiles inside `native_pack.tiers`.
   - Put the **lossless primary tier first** (`AutoRound4` for W4A16 sources, `MXFP4` for MXFP4 sources).
   - Never hide or drop a lossless MXFP4 tier in favor of a double-quantized RTN tier.
   - Mark any un-gated tier explicitly as planned or experimental until Stage 4a + 4b pass.
2. Populate exact `pack_bytes` and `resident_bytes` (or dense/expert split for `spill_experts` models) from the verified `xeway_model.json` so uninstalled TUI tiles never show `0 GiB`.
3. Wire all supported layouts (`one`, `split`, `tensor` via `native_pack_half.py`, `replicas`, `helper`) and verify `xeway sizes`, `xeway get`, `xeway set`, and TUI review/status agree.

### Step 6 — Frozen release, model card, and Hub staging

1. Rebuild the frozen release (`tools/make_release.sh`), verify `sha256sum -c MANIFEST.sha256`, and smoke-test the pack on the frozen release binary.
2. Materialize complete self-contained files (hardlinks/copies, never dangling symlinks) before uploading to Hugging Face.
3. Publish the model card with exact source pins, quantization recipe, manifest SHA-256, and measured vs. host-tested vs. unmeasured hardware shapes.

---

## 5. Reference example: NemoChonk Nano 95B-A7B (Lossless MXFP4 + AutoRoundG64Rot128)

NemoChonk Nano (`urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound` rev `0014ce43…`, based on `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46…`) is the canonical example of an **MXFP4-source hybrid Intel pack**:

| Component | Source format | Intel Native target format | Why |
|---|---|---|---|
| 224 GDP linears (32 `M` blocks × 7) | AutoRound W4A16 g64 + H128 rotation | **`AutoRoundG64Rot128`** (`0x5853000A`, 1.05 GB) | Lossless; direct int4 g64 MMVQ/MMQ SYCL kernels + runtime `hadamard_rows` |
| 28 trunk MoE layers × 512 experts | Compressed-tensors MXFP4 (g32 E8M0) | **Lossless `MXFP4`** (ggml `block_mxfp4` → GPU `BlockX8`, 47.9 GB) | Preserves calibrated per-32 scales; avoids double-quantizing MXFP4 → RTN INT4 |
| MTP block 40 (512 draft experts) | Compressed-tensors MXFP4 | **Lossless `MXFP4`** (1.7 GB; `NC_MTP_MXFP4=1`) | Protects draft acceptance (~55–65%+); never crushed to INT2/INT3 |
| Other dense / attention / head | BF16 / F32 | Current: exact BF16/F32 (converted to Q8 at load); **Planned upgrade: pre-packed `Q8_0`** | `nemochonk.cpp` already accepts `GGML_TYPE_Q8_0` dense/embed directly — pre-packing eliminates ~40–50 s CPU load-time quantization |
| Vision tower (30-layer Pixtral) | Raw BF16/F32 + derived `img_break` | **`vision.bin` + `vision.txt`** (3.34 GB) | Byte-identical embeddings to `mmproj-BF16.gguf`, dynamic CPU/GPU loan |
| Tokenizer | `tekken.json` | Converted BPE (`tokenizer/`, `tekken-num3`, 262,144 vocab) | Byte-identical to qualified GGUF tokenizer |

---

## 6. Copy-paste quantization recipe checklist (for new models)

```markdown
### Quantization recipe — <Model Name>

- **Pinned upstream repo & revision:** `<org>/<repo>` @ `<commit-sha>` (license: `<license>`)
- **Base model (if quantized upstream):** `<org>/<base>` @ `<commit-sha>`
- **Native pack format:** `xeway-native-<format>-v1` (zero `.gguf` files)
- **Primary 4-bit tier:** `<AutoRound4 | MXFP4>` — lossless from upstream checkpoint (no double-quantization)
- **Derived tiers (if any):** `<none | calibrated AutoRound from BF16/FP8 | mixed xs1/xs3 with clipping/imatrix>`
- **Dense projections & LM head:** `Q8_0` (`kNativeQ8Rows` / `GGML_TYPE_Q8_0`), `HC_Q8` where applicable
- **Exact BF16/F32 tensors:** norms, biases, routers, conv1d, small gates, indexers
- **Streamed PLE / Engram table:** `<N/A | Q8_0 | MXFP8Rows>` (marked `streamed` in manifest)
- **Speculative drafter:** `<N/A | MTP / DFly / DSpark>` at `<Q8_0 | lossless MXFP4 | AutoRound4>` (protected)
- **Vision tower:** `<N/A | vision.safetensors | vision.bin + vision.txt>`
- **Pre-publish gate evidence:**
  - [ ] Synthetic converter test + format CPU/GPU/float parity (`0 failures`)
  - [ ] Local NVMe/SSD pack manifest verified (sizes + SHA-256, zero `.gguf`)
  - [ ] Stage 4a passed on frozen `release/xeway-<ver>`: load/VRAM, basic 7/7, 120K needle, over-limit 400, tools 40/40, vision, drafter acceptance, fast greedy sanity (`q0..q8`)
  - [ ] Stage 4b passed on frozen `release/xeway-<ver>`: 24-question fixed probe + matched c=1/c=2 throughput A/B
  - [ ] Catalog single native entry updated with manifest `pack_bytes` / `resident_bytes` and honest measured vs. unmeasured hardware shapes
```
