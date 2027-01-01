# Tiered routed experts in XeWay native packs

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Status: implemented in `tools/autoround_qwen4_native.py` (`--expert-tiers`, `--tier-model`) and documented as
the repeatable procedure for native packs.  The first Qwen4 tier plan is
`tools/tier_plans/qwen4-35b-autoround-tiered.json`; the separate native AutoRound group-128 format is documented in
`docs/AUTOROUND4_NATIVE_FORMAT.md`; the real tiered pack is built at
`/home/webadmin/xeway-native-auto-round-tiered-v1` and GPU-smoke-tested (see Evidence below).  It has not yet
passed a full quality/throughput gate, so it remains local-only.

This document explains **what to tier**, **how to choose the formats**, and **how to repeat the method on another
model** without hard-coding Qwen4's numbers into the engine.

## What "tiered experts" means

An MoE checkpoint has `layers × experts × {gate, up, down}` expert projections.  Tiering changes the storage format
per **tensor group** (a layer × role matrix, containing all experts of that role), for example keeping early
gate/up matrices at 4-bit while spending 5–6 bits on down projections and later layers.

The engine's native expert layout has supported per-layer gate/up and down types since `native_experts.txt` xs1:
one `gate,up_type` and one `down_type` per layer.  When gate and up themselves differ, xs3 writes the gate/up pair
with a comma (`layer gate,up_type d_type offset blob_bytes`).  Both are read by the current engine, and the GPU
grouped kernels have decode paths for every format the writer accepts.

Tiering is **not** per individual expert by default:

- Unsloth's dynamic quant map for the local Qwen4 `UD-Q4_K_XL` is per layer × role tensor (all 256 experts in a
  tensor share one type): layers 0–15 `Q4_K/Q4_K/Q5_K`, 16–23 `Q4_K/Q4_K/Q6_K`, 24–39 `Q5_K/Q5_K/Q6_K`, MTP
  block 40 `Q5_K` (`Q4_K 7.25 GB + Q5_K 9.41 GB + Q6_K 5.28 GB = 21.94 GB` of experts).
- The engine does have an experimental per-expert mixed layout (`experts_k.txt` + `r1q2.txt`, sync v6), but it is
  an R1Q2-specific path and is not what the baseline or this writer uses.  Prefer layer × role tiering unless
  routing evidence shows a few individual experts dominate errors: per-expert tiering needs a per-expert type
  table, larger manifests, and cannot use the uniform per-layer kernels/load plan.

## Supported format ladder

`tools/autoround_qwen4_native.py` accepts these native formats in a tier plan.  All four have CPU and GPU native
expert paths in the engine.

| Plan name | ggml type | Block | Bytes/block | Bits/weight | Row width rule | GPU grouped notes |
|---|---:|---:|---:|---:|---|---|
| `Q4_0` | 2 | 32 | 18 | 4.50 | `% 32 == 0` | baseline AutoRound INT4 re-encode; general path |
| `Q5_0` | 6 | 32 | 22 | 5.50 | `% 32 == 0` | 5-bit general path |
| `Q6_K` | 14 | 256 | 210 | 6.56 | `% 256 == 0` | fused gate/up and LDS down fast path |
| `Q8_0` | 8 | 32 | 34 | 8.50 | `% 32 == 0` | high-precision anchor; larger and slower than Q6_K |
| `AutoRound4` | 0x58530006 | 128 | 66 | 4.125 | `% 128 == 0` | native AutoRound W4A16 (unchanged packed words + fp16 scale); direct from AutoRound checkpoint |
| `AutoRound8` | 0x58530007 | 128 | 130 | 8.125 | `% 128 == 0` | native AutoRound INT8: signed int8 codes + fp16 scale per 128 |
| `AutoRound3` | 0x58530008 | 128 | 52 | 3.25 | `% 128 == 0` | native AutoRound INT3: 3-bit affine codes + fp16 scale/bias per 128 |
| `AutoRound2` | 0x58530009 | 128 | 36 | 2.25 | `% 128 == 0` | native AutoRound INT2: 2-bit affine codes + fp16 scale/bias per 128 |

`Q4_K`, `Q5_K` and the other engine-native formats are supported by the *engine*, but are not emitted by this
writer yet (the writer only carries the four quantizers above).  When adding another format to the writer, add it
to `EXPERT_FORMATS` and `quantize_expert_rows` and add a roundtrip test against the engine's ggml layout.

### Source rule (important)

**Higher tiers must come from a higher-precision source.**  The AutoRound Qwen4 checkpoint is W4A16: its expert
tensors contain 4-bit codes and group-128 scales only.  Dequantizing that INT4 and re-quantizing to Q5_0/Q6_K
cannot recover bits and only adds rounding, so `Q4_0` roles use the AutoRound checkpoint directly (bit-exact
`autoround_packed_to_q4_0_rows`) and every non-`Q4_0` role requires `--tier-model`:

1. Prefer the original BF16/F16/F32 checkpoint (highest fidelity).
2. If that is not local, a blockwise FP8 checkpoint is acceptable (Qwen's `F8_E4M3` + `weight_scale_inv` 128×128
   blocks is implemented); record which source supplied which tiers.
3. Never use the AutoRound INT4 checkpoint as `--tier-model`.
4. Keep provenance in `xeway_model.json` (`source.checkpoint`, `source.tier_source`, `experts.tier_plan` with a
   canonical SHA-256 of the plan).

For Qwen4 the local FP8 checkpoint at
`/home/webadmin/model-staging/Qwen4-35B-A3B-FP8-96ea0a85` (57 GB, blockwise F8_E4M3, 256 experts/layer) is the
available high-precision tier source.  A BF16 base is still preferred when present.

## Tier plan format (version 1)

Plans are JSON files under `tools/tier_plans/` (or passed by path).  Rules apply in order; later rules override
earlier ones.  Select `layer` (one), `range: [start, end]` (inclusive), or `layers: [..]`.

```json
{
  "version": 1,
  "name": "qwen4-35b-autoround-tiered-v1",
  "default": {"gate": "Q4_0", "up": "Q4_0", "down": "Q4_0"},
  "layers": [
    {"range": [0, 15], "down": "Q5_0"},
    {"range": [16, 23], "down": "Q6_K"},
    {"range": [24, 39], "gate": "Q5_0", "up": "Q5_0", "down": "Q6_K"}
  ]
}
```

Validation (all in `load_expert_tier_plan` / `expert_row_bytes` before any weight is written):

- version must be 1; formats must be in `EXPERT_FORMATS`; layers must be inside `0..num_hidden_layers-1`;
- every selected role's input width must divide its format block (Q6_K requires both `hidden` and MoE FF width
  to be multiples of 256; Qwen4 has `2048 × 512`, so all four formats fit);
- non-`Q4_0` roles fail early if `--tier-model` is absent;
- gate/up equal -> xs1 layout; gate/up unequal -> xs3 layout automatically;
- the manifest records `experts.format` (`Q4_0` or `mixed`), `experts.formats` (bytes/roles per format),
  `experts.layout_version`, and `experts.tier_plan.sha256`.

## Repeatable procedure for another model

### 1. Measure the baseline and the budget

Start from a matched baseline built through the same engine/runtime flags (for Qwen4: `UD-Q4_K_XL` at the same
context, KV, MTP and prefill settings).  Record:

- expert bytes and resident VRAM;
- layer/role format map (`python3 engine/tools/quant_formats.py ...`);
- fixed quality probe (greedy + sampled) and matched decode/prefill throughput at `c=1` and `c=2`.

Pick a budget delta (bytes or VRAM) before choosing tiers.  Example Qwen4 baseline expert bytes are ~21.9 GB;
the tiered plan above is ~21.4 GB with native formats.

### 2. Rank layers × roles by sensitivity

The cheapest repeatable ranking uses a small fixed teacher-forced set (e.g. `engine/tools/quant_quality.py` with a
fixed ids file) and the engine's log-probability dump:

1. Build or use a uniform low-tier pack.
2. For each layer/role (or a grouped sweep of candidate layers), promote one group one tier at a time
   (`Q4_0 -> Q5_0 -> Q6_K`, or directly `Q6_K`) and measure KL/top-1 against the high-precision reference.
3. Retain groups with the largest error reduction per added byte (or per measured latency if throughput-bound).
   Down projections and late layers are common first promotions; that is a starting prior, not a rule.
4. Freeze the chosen plan JSON and its SHA-256 in the pack manifest.

If full sweeps are too expensive, copy a baseline map such as the Qwen4 plan above and then verify with two or
three ablations.  Do not treat a copied map as qualified without the quality probe.

### 3. Build the native pack

```bash
python3 tools/autoround_qwen4_native.py \
  --model /path/to/AutoRound-INT4-checkpoint \
  --out   /local/path/native-pack \
  --q8-dense --mtp-experts q8_0 --ple-format q8_0 \
  --expert-tiers tools/tier_plans/qwen4-35b-autoround-tiered.json \
  --tier-model   /local/path/BF16-or-FP8-base
```

`--ple-format` and `--mtp-experts` are separate artifact axes (PLE table precision, draft-layer precision); they
are not part of the expert tier plan.  Keep the pack on local storage for any GPU qualification run.

### 4. Validate before serving

1. Quantizer/layout unit tests: `python3 -m unittest -q tests/test_autoround_qwen4_pack.py` (Q4_0/Q5_0/Q6_K/Q8_0
   roundtrips, FP8 scale decode, xs1/xs3 tiered writer, manifest checks).
2. Inspect `native_experts.txt`: offsets must be contiguous from 0; line types must match `experts.bin` bytes; the
   header is xs1 unless gate/up differ somewhere, then xs3 with `gate,up` tokens.
3. Engine host/loader check: engine rejects a bad type/blob size at layout load (`expert_layout_load`); GPU smoke
   should produce coherent tokens and the same greedy short answers as the checked reference.
4. Run the fixed quality probe against the matched baseline (same engine, flags, storage, thinking mode and
   sampling).  Re-run the 131K/tools/vision/MTP parity gates if the artifact changes.
5. Run matched `c=1`/`c=2` decode and prefill cells.  Compare against the budget chosen in step 1; watch the
   format-specific kernel path (Q6_K has fused GPU paths, Q5_0/Q8_0 use the general grouped path).

### 5. Record evidence and only then promote/upload

Write a dated evidence directory with the plan file, pack manifest, engine SHA-256, commands, quality JSON,
benchmark JSON and gate results.  Update `docs/XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md`/`MODELS.md` with the
measured numbers and keep the variant local until all gates pass.

## Porting the writer to another model

The engine path is model-agnostic once `native_experts.txt` is valid; these parts are Qwen4-converter-specific and
must be mapped for another model:

- **Tensor naming**: `TierSource.read_matrix` reads
  `model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.weight` (+ `.weight_scale_inv` for FP8).
  Map your HF names there (or add a small name schema table) and keep shapes `[out_f, in_f]`.
- **Role geometry**: the existing converter callback supplies `shape = [in_f, out_f, n_expert]`; use it to check
  the tier source shape and validate block divisibility before writing.
- **Layout types**: add any new format to `EXPERT_FORMATS`/`quantize_expert_rows`, and check
  `engine/src/kernels/xe/iq_kernels.cpp` (`native_expert_supported`, `native_expert_grouped`) and
  `engine/src/kernels/cpu/native_expert.cpp` support it.  The GPU fused fast path is currently for Q4_K/Q5_K/Q6_K
  and grid formats; Q5_0/Q8_0 use the general grouped path.
- **Packing**: keep expert blob order `[gate | up | down]` per `(layer, expert)`, offsets in `native_experts.txt`
  absolute from `experts.bin` start, and emit xs1 (or xs3 for mixed gate/up).  The engine requires contiguous
  layers `0..N-1`; MTP layers stay in `mtp-rt/`.
- **Manifest/catalog**: preserve `experts.bytes` (catalog resident sizing), `experts.format`/`formats`,
  `experts.tier_plan`, and file sizes/hashes.  Add the pack variant to the catalog only after gates pass.

## Non-goals / cautions

- Do not mix calibration assumptions without testing: combining AutoRound-calibrated Q4_0 layers with FP8-derived
  higher tiers is a cross-source composition; measure both quality and layer-wise error.  A BF16 base avoids the
  source mismatch.
- Tiering cannot fix a kernel-format mismatch: Q5_0 at 5.5 bits is not automatically faster than Q5_K at the same
  bits because the GPU grouped kernels optimize K-quants separately.
- The local storage rule applies to all tier/A-B measurements; never qualify from CIFS/SMB/NFS.

## Evidence: Qwen4 tiered INT4 (2026-12-27, local candidate)

Built from the AutoRound INT4 checkpoint with the plan above and the local blockwise-FP8 source:

```bash
python3 tools/autoround_qwen4_native.py \
  --model /home/webadmin/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound \
  --out /home/webadmin/xeway-native-auto-round-tiered-v1 \
  --q8-dense --mtp-experts q8_0 --ple-format q8_0 --no-hash \
  --expert-tiers tools/tier_plans/qwen4-35b-autoround-tiered.json \
  --tier-model /home/webadmin/model-staging/Qwen4-35B-A3B-FP8-96ea0a85
```

- Plan: `qwen4-35b-autoround-tiered-v1`, SHA-256 `c2ad3999b7476f253293381810b6d087f809577e34267664540e70f8d5ab8cef`.
- Expert bytes: **21,390,950,400 B** (exactly the same total as the local `UD-Q4_K_XL` baseline's
  `21,390,950,400 B` expert map): `Q4_0 7,247,757,312 B` (48 roles), `Q5_0 8,858,370,048 B` (48 roles),
  `Q6_K 5,284,823,040 B` (24 roles); 40 layers × 256 experts; xs1 layout.
- Whole pack: **48,954,296,189 B** of files (manifest 5,634 B): `dense.bin` 3,966,733,824 B; `ple.bin` Q8_0
  21,760,487,424 B; `vision.safetensors` 902,834,224 B; `mtp-rt/` 923,352,687 B (Q8_0 draft); tokenizer; no GGUF files.
- Direct GPU smoke on `xe0` (Arc Pro B70, production left on `xe2`):
  `model.meta` reached `What is 2+2?` -> token IDs `19 248046` (`4<|im_end|>`), engine logged
  `PLE table format Q8_0`, expert kernels for `gate/up type 2, down type 14` and `gate/up type 6, down type 14`,
  and the tiered pack loaded through `--pack` only.  Evidence log:
  `/tmp/opencode/native-qual/tiered_smoke.log`.
- **Quality probe (same fixed 24 questions, same engine/flags):** **20/24** (greedy **10/12**, sampled
  **10/12**), vs prior uniform-Q4_0 native **19/24** (10/12 + 9/12) and matched `UD-Q4_K_XL` baseline **21/24**
  (10/12 + 11/12).  The tier plan fixes sampled question `s11`; remaining failures are `q9`, `q10`, `s9`, `s10`
  (baseline fails `q9`, `q10`, `s9`).  Quality is still one sampled question below baseline, so the tiered
  candidate stays local-only and is not uploaded.  Result:
  `/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway/tiered-qual-20261227/native_quality.json`.
- **Matched bench (same flags, `xe0`, MTP Q8_0/spec4/MMQ auto):** **140.0 tok/s c=1** and **175.3 tok/s c=2**
  aggregate (149.5 / 92.8 per chat).  Previous uniform-Q4_0 native matched bench was **148.9 / 188.9**; matched
  `UD-Q4_K_XL` baseline was **148.2 / 189.6**.  So the tiered pack is **−6.0% c=1 / −7.2% c=2** vs uniform native
  (−5.5% / −7.5% vs baseline); prefill cells are 1.77–2.12 s vs baseline 1.98–2.11 s.  Result:
  `/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway/tiered-qual-20261227/native_bench.json`.
- A single-question delta is not enough to overfit: next steps are either a BF16-base tier build (removing the
  AutoRound/FP8 cross-source mismatch), a Q4_K/Q5_K-capable writer (same bits as baseline's K-quants and its fused
  GPU paths), or a sensitivity sweep on the remaining failing layer/role groups.  The tiered candidate is local-only.



## Evidence: AutoRound INT8/INT3/INT2 native expert tiers (2026-12-27)

The writer/engine now support the native `AutoRound8`/`AutoRound3`/`AutoRound2` group-128 formats (see
`docs/AUTOROUND4_NATIVE_FORMAT.md`); their quantizers are lossy symmetric/affine quantizers from a tier source,
not AutoRound-calibrated checkpoints.  Plans: `tools/tier_plans/qwen4-35b-autoround-{int8,int3,int2}.json`.
Using the local blockwise-FP8 base source, three expert packs were built with `--reuse-pack` sharing the AR4
dense/PLE/vision/MTP/tokenizer files:

- INT8 `/home/webadmin/xeway-native-auto-round-ar8-v1`: 32,715,571,200 B experts, manifest `d66f513f…`; GPU
  smoke `4` / `Tokyo` (load 98.03 s cold).
- INT3 `/home/webadmin/xeway-native-auto-round-ar3-v1`: 13,086,228,480 B experts, manifest `cafdc9ec…`; GPU
  smoke `4` / `Tokyo` (load 24.01 s).
- INT2 `/home/webadmin/xeway-native-auto-round-ar2-v1`: 9,059,696,640 B experts, manifest `a14e3971…`; GPU
  smoke `2` (wrong) / verbose `Tokyo` (load 26.01 s) — visibly degraded, no quality gate passed.

Engine parity: `native_expert_parity --ar8`, `--ar3`, `--ar2` all 0 failures on a 2048×512 synthetic expert
(CPU/GPU rel ≈1e-2).  Packs use symlinked shared runtime files; experts-only byte costs are 30.47 GiB INT8,
12.19 GiB INT3, 8.44 GiB INT2.  Catalog tiers stay planned until calibrated AutoRound checkpoints + quality/speed
gates are available.
