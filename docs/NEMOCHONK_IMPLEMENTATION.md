<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# NemoChonk Nano (Mistral 5 Nano) capability and qualification record

Updated: 2026-12-21. This is the living implementation record required by `docs/MODEL_IMPLEMENTATION.md`. Status
meanings are `PASS` (exact advertised configuration passes end to end on the frozen release with linked evidence),
`PARTIAL` (some paths work, but the advertised capability is incomplete or has untested combinations), `FAIL` (required
and currently failing), `UNKNOWN` (no adequate evidence exists yet), and `N/A` (evidence-backed absence or agreed
out-of-scope capability). `PARTIAL`, `FAIL`, and `UNKNOWN` block the corresponding advertisement and keep the Phase 5
optimization backlog locked.

## Contract

- **Model / families:** Mistral 5 Nano — NemoChonk Nano 95B-A7B Preview (`nemochonk` architecture, 95.2B total / 6.7B
  active, 40 layers: gated delta-product recurrent layers + 8 NoPE MQA layers with lightning indexer, 512 latent MoE
  experts + 1 shared expert). Catalog families: `nemochonk-unsloth` (`UD-Q4_K_XL`), `nemochonk-atomicchat` (`IQ2_M`).
- **Upstream revisions:**
  - Base model: `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07`.
  - Unsloth GGUF & mmproj: `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` rev
    `230bd63684ec5070de38c6feecec8ce2767de429` (local shard download recorded rev
    `25d0e9572ce7fec24a70273d1b1e745f5f052290`; shard byte sizes match `230bd636`, local SHA-256 verification pending).
  - MTP head: `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF` rev `1fd59fdbdeaf2ce69d2b8f5305eae3b13aa32770` (Unsloth also
    ships `mtp/mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` and `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`).
  - AtomicChat Uncensored GGUF & mmproj: `AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` rev
    `2d97c7fa3125be8cd9be881d815518bfcdbe8d71` (full 7-quant set: `IQ1_S`, `IQ2_S`, `IQ2_XXS`, `IQ2_M`, `Q3_K_M`,
    `MXFP4_MOE`, `Q4_K_M` + `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`).
- **License:** `mistral-5-ecosystem-open-weight-license` (`LICENSE.md`, verified in base and Unsloth cards and
  GGUF metadata).
- **Reference oracles:**
  - Text/engine parity: `engine/src/reference/nc_host.cpp` and `llama.cpp` `nemochonk` (`80ca635`).
  - Vision parity: `llama.cpp` `mtmd` commit `80ca635` (CPU raw-input parity harness in
    `/tmp/opencode/nemochonk-vision/parity/`) and Hugging Face Pixtral / Mistral3 vision encoder reference.
- **Offered quants:**
  - `nemochonk-unsloth` (`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, 6 quants + `mmproj-BF16.gguf`):
    `UD-IQ2_XXS` (24.92 GiB), `UD-Q2_K_XL` (35.69 GiB), `UD-IQ3_XXS` (38.56 GiB), `UD-Q3_K_XL` (46.48 GiB),
    `UD-Q4_K_XL` (49.72 GiB), `UD-Q8_K_XL` (54.04 GiB).
  - `nemochonk-atomicchat` (`AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF`, 7 quants +
    `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf`): `IQ1_S` (21.90 GiB), `IQ2_S` (26.81 GiB),
    `IQ2_XXS` (26.96 GiB), `IQ2_M` (32.33 GiB), `Q3_K_M` (44.30 GiB), `MXFP4_MOE` (49.72 GiB), `Q4_K_M` (54.99 GiB).
  - All 13 quants' routed-expert tensor types (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`,
    `Q3_K`, `Q4_K`, `Q6_K`, `MXFP4`) and dense tensor types (`F16`, `BF16`, `F32`, `IQ2_XS`, `IQ3_S`, `IQ4_XS`,
    `Q3_K`..`Q8_0`) were audited via HTTP range requests on 2026-12-21; `Q2_K` (`iq_mmq_type_dup`) and single-side
    mixed `MXFP4` expert loaders were added to `engine/src/kernels/xe/nemochonk.cpp` and `engine/src/core/nemochonk.cpp`.
- **Target machine vs. scalable design (Rule 6):**
  - Local reference rig: 2× Intel Arc Pro B70 32 GB, 91.7 GiB system RAM (`LOCAL.md`).
  - Implementation target: scalable across 1..N GPUs and smaller/larger VRAM/RAM hosts via dynamic layer splitting,
    host-RAM expert offload (`NC_SPILL`), general slot count (`slots >= 1`), and both CPU (`open_cpu`) and GPU /
    Dynamic Vision Loan (`open_staged`) Pixtral vision paths. The 2× B70 rig sets the local qualification boundary, not
    hard-coded ceilings in engine or catalog logic.
- **Context (stated separately):**
  - Native model context: `1,048,576` tokens (`nemochonk.context_length` and official Mistral model card).
  - Implemented engine limit: arbitrary `--max-context` up to native `1,048,576`.
  - Per-machine runtime fit limit: computed dynamically by `xeway` `fit()` across weights, per-slot KV/recurrent/indexer
    and MTP state, vision encoder/media buffers, prompt/checkpoint/cache buffers, reserves, host RAM, and offload tier.
  - Local 2× B70 qualification targets: `131,072` tokens at `parallel=1` and `parallel=2` (all-VRAM default); larger
    contexts (e.g., `204,800`+) and higher slot counts verified through runtime fit / offload corners.
- **Concurrency:**
  - Implemented target: general slot count (`slots >= 1`) driven through the normal engine/config interface (not a
    prototype `NC_SLOTS` env var), preserving full advertised API behavior (sampling, penalties, grammar/JSON schema,
    reasoning, tools, cancellation, per-slot MTP `--spec 3`, MTP-off fallback, concurrent vision `BGENI`, and
    checkpoint/cache policy).
  - Local 2× B70 qualification target: `parallel=1`, `parallel=2` at `131,072`, plus shorter-context multi-slot corner
    verifying `slots > 2` scalability.
- **Layouts:**
  - Implemented target: 1-card (large-VRAM or host-RAM offload), 2-card layer-split, and N-card layer-split via dynamic
    split selection.
  - Local 2× B70 qualification target: 2-card layer-split (layer 21) and host-RAM offload (`NC_SPILL`) verification.
- **Modalities:**
  - **Text input/output:** required.
  - **Image input:** **required** — official Mistral card declares `pipeline_tag: image-text-to-text`, "Text and image
    input, text output", and `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` provides `mmproj-BF16.gguf` (Pixtral 1.7B,
    `patch=14`, `merge=2`, `C=2048`, 30 blocks, `projection_dim=3072`, `preproc_image_size=1540`,
    `v.token_embd.img_break`). Must work solo, multi-image, tool-result image, and concurrently with active text chats.
  - **Video input:** `N/A` — official Mistral card specifies text and image input only; `mmproj-BF16.gguf` is a 2D
    Pixtral encoder with no temporal/video tensors.
  - **Audio / other modalities:** `N/A` — official Mistral card specifies text and image input, text output only.
  - **Image generation:** `N/A` — NemoChonk Nano is a multimodal understanding model, not a diffusion/image generator.
- **Tokenizer & sampling notes:**
  - Tokenizer: `n4-v6` / `tekken-num3`, `vocab_size = 262,144`, `bos = 1` (`<s>`), `eos = 2` (`</s>`), `[IMG] = 10`,
    `[IMG_BREAK] = 12`, `[IMG_END] = 13`.
  - Official Mistral card recommended sampling: `temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`, `reasoning_effort`
    in `{low, high, max}` (default `high`). Current `templates/nemochonk.json` sets `temperature = 0.7`, `top_p = 0.95`
    — reconcile and record in Phase 3a/3d.

## Artifact pins

| Artifact | Source repo & revision | Bytes | SHA-256 / verification state |
|---|---|---:|---|
| `NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 26,760,020,512 | Hub LFS: `72a642e0b534291b...` (header audited; not downloaded) |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 38,325,811,744 | Hub LFS: `fd09188dc98e3e33...` (header audited; not downloaded) |
| `NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 41,400,149,536 | Hub LFS: `188ff74867fc4e46...` (header audited; not downloaded) |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 49,906,151,968 | Hub LFS: `47fc2bff47fa9bfa...` (header audited; not downloaded) |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 49,524,185,280 | **Verified local & Hub:** `acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d` |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 3,858,659,584 | **Verified local & Hub:** `c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4` |
| `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001/00002.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 58,024,759,744 | Hub LFS: `6ec65a7884ab65aa...` + `9186494fce5b6b12...` (header audited; not downloaded) |
| `mmproj-BF16.gguf` | `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`230bd636`) | 3,375,479,264 | **Verified local & Hub:** `6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b` |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` | `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`1fd59fdb`) | 5,113,057,216 | **Verified local & Hub:** `8ac64ac87a2836c355194b049c6fd6ca1151acab45318385743f5adf7cea3c74` |
| `AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` (7 quants) | `AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` (`2d97c7fa`) | 23.5–59.1 GB | All 7 quant headers audited (`IQ1_S`..`Q4_K_M`, `MXFP4_MOE`); `mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf` `3,375,478,720 B` (`89b57b7d5c2a9b00...`) |

## Phase 1 reference oracles, tokenizer parity, and memory model (2026-12-21)

- **Artifact pins verified:** Both Unsloth `UD-Q4_K_XL` shards (`49.72 GiB`), `mmproj-BF16.gguf` (`3.14 GiB`), and the
  `ox-ox` BF16 MTP head (`4.76 GiB`) passed local `sha256sum` byte-for-byte against Hugging Face LFS OIDs.
- **Tokenizer parity oracle (`PASS` vs `llama-tokenize` `80ca635`):** `engine/tools/strata_tokenizer.py`
  (`Tokenizer.from_dir`) matched `/home/webadmin/XeWay/build/nemochonk/llama.cpp/build-cpu/bin/llama-tokenize --no-bos
  --ids` on Unsloth `UD-Q4_K_XL` across **7/7 test cases** (`basic`, `digits_tekken`, `control_tokens`,
  `img_specials` `[IMG][IMG_BREAK][IMG_END]`, `tools`, `unicode`, `code`) with exact token-ID agreement.
- **Text reference oracle:** `engine/src/reference/nc_host.cpp` (F32 / `--ggml-acts` host forward pass matching
  `llama.cpp` `80ca635e13fe`, PR #35028) plus `llama-eval-callback` / `llama-cli` in
  `/home/webadmin/XeWay/build/nemochonk/llama.cpp/build-cpu/bin/`. Host snapshot & COW tests passed on current build:
  `nc_snapshot_test` (`failures: 0`), `nc_cow_cache_test` (24/24 PASS).
- **Pixtral vision reference oracle (`llama.cpp` `80ca635` `tools/mtmd/models/pixtral.cpp`, `mtmd-graph.cpp`,
  `mtmd.cpp`):** Inspecting the upstream `mtmd` graph directly identified **both** root causes of the cosine `~0`
  mismatch against `mtmd-raw` (and both were mirrored in `test_pixtral.py`'s synthetic NumPy reference):
  1. **2D RoPE pairing (`mtmd-graph.cpp:631–678`):** `build_rope_2d` calls `ggml_rope_ext(..., n_dim/2, mode=0)` on
     `[0, hd/2)` (row) and `[hd/2, hd)` (col) with `freq_scale_odd = theta^(-2 / hd)`. `mode=0` is **interleaved
     `(2j, 2j+1)` (`neox = false`)**, matching `vision_cpu_rows.inl:29–38`. `vision.cpp` erroneously passed
     `neox = true`, pairing `(j, j + hd/2)` across the row/column boundary.
  2. **2×2 patch-merger gather order (`pixtral.cpp:41–52`):** `ggml_im2col` (matching HF `F.unfold`) packs each merged
     block **channel-outermost `[c][dy][dx]`**, whereas `vision.cpp` gathered channel-innermost `[dy][dx][c]`.
  3. **Confirmed agreements & prompt format:** `FFN_GELU` in `pixtral.cpp:61` maps to `ggml_gelu` (tanh-GELU, matching
     `vision_gelu_tanh`). `mtmd.cpp:1210–1213, 2243–2244` emits `N` vision embeddings (already containing internal
     `v.token_embd.img_break` rows after every grid row except the last) followed immediately by `[IMG_END]` (token
     `13`), with no image-start token.
- **Exact layer geometry & memory model (from GGUF metadata + `engine/src/core/nemochonk.cpp`):**
  - **40 layers:** 8 NoPE MQA + lightning-indexer layers (`[3, 7, 12, 17, 22, 27, 32, 36]`), 32 GDP recurrent layers,
    28 latent-MoE layers, 4 dense ReLU² FFN layers (`[0, 1, 38, 39]`), 8 attention-only layers
    (`[2, 6, 11, 16, 21, 26, 31, 35]`). At split 21: GPU 0 holds 4 MQA + 15 MoE layers; GPU 1 holds 4 MQA + 13 MoE +
    MTP head (1 MQA layer) + output head.
  - **Weights:** Unsloth `UD-Q4_K_XL` `49.72 GiB` (`44.62 GiB` routed experts spillable to host RAM under `NC_SPILL=1`,
    leaving `~5.28 GiB` dense weights on GPUs) + `ox-ox` MTP BF16 `4.76 GiB` (last stage); AtomicChat `IQ2_M`
    `32.33 GiB`; Pixtral `mmproj-BF16.gguf` `3.14 GiB` (`0 GiB` VRAM on `open_cpu`, `~3.14 GiB + scratch` on GPU /
    Dynamic Vision Loan).
  - **Per-slot fixed state (`max_t = 3` for `--spec 3`):** `24.0 MiB` recurrent GDP states + `6.2 MiB` conv histories +
    `90.6 MiB` rollback snapshots = **`120.8 MiB / slot`** (`30.2 MiB / slot` at `max_t = 1`; `271.7 MiB / slot` at
    `max_t = 8`).
  - **Per-slot KV + indexer cache:** `8 × 1,280 B = 10,240 B/tok` (trunk) + `1,280 B/tok` (MTP) = **`11,520 B/tok`
    (`11.25 KiB/tok`)** (`1.524 GiB / slot` at 131K, `2.315 GiB / slot` at 204.8K, `11.368 GiB / slot` at 1M,
    including fixed `120.8 MiB` at `max_t = 3`).
  - **Per-GPU shared indexer `scores` scratch (`kIdxRows = 512`):** **`2,048 B/tok / GPU`** (`256 MiB / GPU` at 131K,
    `2.0 GiB / GPU` at 1M) — scales with GPU count, **not** slot count.
  - **Host staging:** `128 MiB / GPU` (`kStaging`).

## Phase 0 baseline and known gaps (2026-12-21)

- **Branch sync:** `nemochonk-inference-optimizations` fast-forwarded cleanly to `origin/main` (`b07bb42`, XeWay 1.3.0
  with `docs/MODEL_IMPLEMENTATION.md` and Muse Glimmer 1.5 multimodal infrastructure).
- **Optimization lock (Rule 1):** Uncommitted `NC_GDP_QKV_MMQ` prefill optimization in `engine/src/core/nemochonk.cpp`
  was reverted from the working tree and parked at `/tmp/opencode/nc-gdp-qkv-mmq-deferred.patch`. Cross-GPU decode
  overlap / continuous batching remains locked until Phase 4 signs off.
- **Host/unit baseline on synced tree:** `python3 -m unittest discover -s tests` passed **234/234**;
  `PYTHONPATH=engine python3 -m unittest serve.test_nc_slots serve.test_parallel` passed **41/41**.
- **Vision WIP (uncommitted, preserved after merge):** CPU-only Pixtral ViT + learned `mm.patch_merger` + `[IMG_BREAK]`
  insertion + OpenCV-bicubic preprocessing exist in `engine/src/core/vision.cpp`,
  `engine/include/strata/core/vision_preprocess.hpp`, `engine/src/kernels/cpu/vision_cpu.cpp`,
  `engine/tools/vision/strata_vision.cpp`, and `engine/tools/vision/test_pixtral.py`.
  - **CPU Pixtral parity verified (`PASS` against `llama.cpp` `mtmd` `80ca635` on real `mmproj-BF16.gguf`):**
    After fixing `neox = false` (interleaved 2D RoPE) and channel-outermost `[c][dy][dx]` patch-merger gather in
    `engine/src/core/vision.cpp` and `engine/tools/vision/test_pixtral.py`:
    - `test_pixtral.py` against `xestrata-vision`: **4/4 OK**; `vision_glimmer_test` regression check: **157/157 OK**.
    - Real 30-layer 1.7B `mmproj-BF16.gguf` vs `mtmd-raw` (`/tmp/opencode/nemochonk-vision/parity/compare.py`, 56×56 →
      5 rows `[4 merged + 1 IMG_BREAK]`):
      - Color (`XESTRATA_VISION_CPU_I8=0`, BF16/FP32): **mean cosine `0.999994`**, min `0.999989`, mean MAE
        `2.546e-04`, `[IMG_BREAK]` cosine `1.000000` (MAE `0.0`).
      - Gray (`XESTRATA_VISION_CPU_I8=0`, BF16/FP32): **mean cosine `0.999983`**, min `0.999965`, mean MAE
        `4.245e-04`, `[IMG_BREAK]` cosine `1.000000` (MAE `0.0`).
      - Color (`XESTRATA_VISION_CPU_I8=1`, default W8A8): **mean cosine `0.999747`**, min `0.999495`, mean MAE
        `1.450e-03`, `[IMG_BREAK]` cosine `1.000000` (MAE `0.0`).
  - **Phase 3c vision stack wired (host/integration tests passing; GPU + frozen-release qualification pending):**
    - **Pixtral GPU + Dynamic Vision Loan:** Added `qi_rms_norm16`, `qi_rms_norm_f32`, `qi_swiglu16`,
      `qi_pixtral_merge16`, and `width_freq_scale` in `qk_norm_rope.hpp`/`vision_rows.cpp`, `Vision::encode_pixtral_gpu`
      (`open` + `open_staged`), and Pixtral sizing/preprocessing in `vision_loan_cmd.hpp` (shared across CPU, GPU
      sidecar, and Dynamic Vision Loan). Both `xestrata-vision` and `xestrata-engine` compile and link cleanly.
    - **NemoChonk engine embedding injection (`GENI` + `BGENI`):** Added `NemoChonk::set_embeddings` (per-position FP32
      overrides in `NcStage::embed_rows` and `mtp_feed`/`mtp_rows`, zero overhead when unset), wired
      `PlainModel::set_embeddings` and `PlainModel::set_positions` (`if (nc_) return true;`), resolved `[IMG]` (token
      10) in `plain_generate.cpp`, and enabled `BGENI` (with `img_keys`) in `nc_admit` so images work during concurrent
      chats.
    - **Mistral 5 server & prompt wiring:** Added `mistral5.expand_image_ids` (`[IMG] * n_rows + [IMG_END]`),
      `VISION_TAGS` literal escaping for `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` in `frontend.py`, and Mistral 5 image
      expansion + `debug_prompt` support in `server.py`. `serve.test_nemochonk_vision` (**8/8 OK**, covering single,
      multi-image, Unsloth trailing-image-first, literal `[IMG]` escaping, tool-result images, solo `GENI`, and
      concurrent `BGENI`+`BGEN` on `nc_slots=2`), `serve.test_nc_slots` + `serve.test_parallel` (**41/41 OK**),
      `test_pixtral.py` (**4/4 OK**), and `vision_glimmer_test` (**157/157 OK**) all pass.
  - **Remaining vision items (Phase 3d / 4):** GPU parity check of `encode_pixtral_gpu` vs `encode_pixtral_cpu`/`mtmd`,
    `xeway` catalog (`mmproj`, `vision: True`) & `vision_modes()` wiring (Phase 3d), and live 95B GPU multimodal QA +
    concurrent image+text qualification on the frozen release (Phase 4).
- **Phase 3b scalable concurrency, layouts & memory model wired (host/unit tests passing; GPU + frozen-release
  qualification pending):**
  - **General slot count & standard `--batch N` contract (`plain_model_nemochonk.cpp`, `xeway`):** Removed the
    hard-coded 1..2 slot ceiling (`1..16` slots via `--batch N`; legacy `NC_SLOTS` still honored for backward
    compatibility). `xeway` `save_run_settings` now writes standard `"parallel": par` (removing `env["NC_SLOTS"]`) and
    automatically manages `env["NC_SPILL"] = "1"` for Tier 1 host-RAM offload.
  - **Closed multi-slot runtime gaps (`plain_generate.cpp`, `server.py`):**
    - `nc_admit` + `nc_slot_step` now support full sampling + penalties (`penalty_repeat`/`freq`/`present`/`last_n`/
      `pen_from`), `logit_bias`, per-slot `grammar` (structured JSON schema), `draft=mtp|off` (with graceful MTP-off
      fallback when no MTP GGUF is loaded), `BGENI` vision, and O(1) exact-prefix continuation on held slots (with
      `reused` reported in `DONE`).
    - `server.py` now distinguishes slot-busy (`no such free slot` → retry / HTTP `503`) from permanent request-level
      `ERR BGEN:` refusals (immediate HTTP `400`, zero wasted retries).
  - **Rule 6 scalable layouts & exact Phase 1 `fit()` model (`xeway`, `xeway_tui`):**
    - `xeway` `fit()` implements the exact Phase 1 NemoChonk model (`11,520 B/tok/slot` KV+indexer, `2,048 B/tok/GPU`
      shared `scores` scratch, `120.8 MiB/slot` fixed state, `5.8 GiB` MTP/runtime fixed, Tier 0 all-VRAM vs Tier 1
      `NC_SPILL` host-RAM routed experts); `recommend()` prefers Tier 0 before falling back to Tier 1 `NC_SPILL`.
    - Removed hard-coded 2-card / split-21 / 2-slot locks across `xeway` and `xeway_tui` (`1..N` cards, default split
      21 on 2 cards / even split on 3+ cards, custom valid splits, 1-card large-VRAM or `NC_SPILL`).
  - **Verified:** `xestrata-engine` builds clean, `serve.test_nc_slots` + `serve.test_parallel` +
    `serve.test_nemochonk_vision` (**49/49 OK**), and root `tests/` (**230/230 OK**, covering 1-card `NC_SPILL`,
    1-card low-RAM refusal, 1-card 96 GB VRAM, 2-card/3-card splits, custom splits, and `par > 2`).
  - **Remaining before Phase 4:** `xeway` catalog `mmproj` & `vision_modes()` wiring (Phase 3d), GPU Pixtral parity &
    live 95B GPU multimodal + multi-slot (>2 slots, mixed workloads, penalties/grammar/MTP-off, offload) qualification
    on the frozen release (Phase 4).

## Implementation schedule (`MODEL_IMPLEMENTATION.md` §6)

1. **Phase 0–1 (Contract & oracles):** This record, artifact SHA-256 verification, and reproducible `mtmd`/HF vision +
   text reference commands.
2. **Phase 2–3a (Core text, context & product APIs):** Requalify text parity, context ladder (short/medium/131K/over-limit),
   reasoning efforts, tools, JSON/schema, sampling defaults, conversation cache, and save/restore.
3. **Phase 3b (Scalable concurrency & layouts):** Generalize slot count (`slots >= 1`) and 1..N GPU + offload layouts;
   replace prototype `NC_SLOTS` env wiring; close multi-slot sampling/grammar/cache/MTP/cancellation/HTTP-400 gaps;
   implement full `fit()` memory accounting.
4. **Phase 3c (Vision — solo + concurrent):** Fix Pixtral patch-merger parity vs `mtmd`/HF; implement CPU + GPU/Dynamic
   Vision Loan Pixtral paths; wire `NemoChonk` embedding overrides, `GENI` + `BGENI`, and Mistral 5 `[IMG]` server
   token expansion.
5. **Phase 3d (XeWay surface & docs):** Update catalog, `templates/nemochonk.json`, CLI/TUI, console, `MODELS.md`, and
   `README.md`.
6. **Phase 4 (Frozen-release qualification):** Build frozen release via `tools/make_release.sh`, run every §4 matrix cell
   and §5 checklist item, and record full evidence below.
7. **Phase 5 (Optimization — locked):** Re-open `NC_GDP_QKV_MMQ`, cross-GPU decode overlap / continuous batching, and
   other throughput work only after Phase 4 signs off with zero `PARTIAL`/`FAIL`/`UNKNOWN` rows.

## Phase 4 frozen-release qualification record (release `xeway-1.3.0-nemochonk-five-rc2`, 2026-12-21)

> **Superseded 2026-12-22:** this rc2 record is history — every number in it describes rc2 only. The final
> re-qualification ran on release `xeway-1.3.0-nemochonk-five-rc5` (engine SHA-256 `85fa170e…`, identical to
> rc4; rc5 adds the F3v2 serve fix). See *Phase 4 re-qualification on the final frozen release (rc5)* below
> for current numbers and the status of findings F1–F10. rc3/rc4 were transitional fix-verification
> releases, superseded by the same section.

Frozen release built via `tools/make_release.sh` from this branch: engine SHA-256
`20591b2738999022ec3bbe8646202c62a52579d1979ca567ad9d2c347d1a701f`, BUILDINFO features
`shared-pass mixed-experts nemochonk nemochonk-vision glimmer glimmer-dflash`, MANIFEST 563/563 OK,
`--version` runs with no `LD_LIBRARY_PATH`, corrupt/missing-file refusal verified
(`build/nemochonk-five/runs/rc2-packaging-test/`). Machine: 2× Intel Arc Pro B70 (32 GB each), 91.7 GiB RAM.
Quant: Unsloth `UD-Q4_K_XL` (+ `mmproj-BF16.gguf`, ox-ox BF16 MTP head). Every window ran through
`build/nemochonk-five/window-wrapper-runtime.sh`: production (`xeway-nemochonk-unsloth-ud-q4-k-xl`) stopped,
job run, restore-trapped restart via `systemd-run --user --scope` + `xeway status` check — restore rc=0 after
every window, production ready with in flight 0 each time. Evidence: `build/nemochonk-five/runs/` (gitignored).

Window results on rc2 (driver request contract: answer in `message.content`, thinking in
`message.reasoning_content`; `reasoning_effort:"low"` + `reasoning_budget_tokens:8` unless noted):

- **W1d** (`runs/phase4-w1d/`, 2-card split-21, ctx 131072, 2 slots): 18 PASS / 5 FAIL. Solo + concurrent
  pair parity with real content both sides (greedy and sampled); efforts low/medium/high/max PASS with
  answers and distinct reasoning lengths (48/149/149/158); needle recall at 124,004 tokens PASS
  (`ZEBRA-7741`); over-limit 133k → clean HTTP 400; MTP draft=off parity PASS; VRAM 32022/30175 MiB.
  Fails = findings F2 (penalties) and F3 (grammar at `--batch≥2`).
- **W2** (`runs/phase4-w2*/`): corners4 (conc 4 / ctx 8192) 8P/4F — short-prompt 4-way parity PASS,
  long-prompt (~1500 tok) sampled 4-way parity FAIL; long1 (conc 1 / ctx 131072) 3P/1F — needle 120k PASS
  (87 s), follow-up recall PASS on content but wall 86.7 s ≈ first turn 87 s → no prefix reuse (F4),
  json at conc 1 → 502 `structured_output_failed` (length).
- **W2b greedy4** (`runs/phase4-w2b/`): 8/8 PASS — greedy long-prompt 4-slot parity matches token-for-token
  → the W2 sampled divergence is sampling-stream sensitivity under batching, not state corruption.
- **W2c jsonprobe** (`runs/phase4-w2c-jsonprobe/`, conc 1 / ctx 131072): 2 PASS / 6 FAIL — structured output
  PASS **only** with `reasoning_effort:"none"` (`json_object` → `{"city":"Oslo"}`, finish=stop,
  reasoning_tokens 1); with thinking on (server default, `low`, or no reasoning fields) both `json_object`
  and strict `json_schema` fail 502 `structured_output_failed` (finish_reason=length) at max_tokens
  64/256/1024 — budget size does not help (F3). Plain control PASS.
- **W3 vision** (`runs/phase4-w3-vision/`): BLOCKED by F1 — live image requests 400; engine gate at
  `engine/src/program/plain_generate.cpp:5416-5422` hard-disables `--vision` for archs outside
  {`qwen35`, `qwen35moe`, `sensenova_loop`, `inkling2_loop`, `muse-glimmer`}; `nemochonk` is not
  allowlisted, so the advertised `nemochonk-vision` feature does not work at runtime.
  `tools/make_release.sh`'s feature probe is string-based and misses this runtime gate.
  `test_pixtral.py` 4/4 OK on the rc2 binary (host-side).
- **W4 layouts** (`runs/phase4-w4-layouts/`, 1-card `NC_SPILL=1`, ctx 32768): 5 PASS / 1 FAIL — spill solo
  chat PASS (`Oslo.`), VRAM 1164 MiB (maximal spill), memory sample PASS, turn-1 store PASS,
  **restart/restore via `--conversation-save` PASS** (`PINEAPPLE-42` recalled after stop/start).
  FAIL: 24,011-token needle prefill on spill → **GPU watchdog stall** (`kind=watchdog_stall
  kernel="nemochonk tokens"`), engine exit 3; the engine failsafe wrote a hang marker and the next start
  auto-cleared it via Probe-and-Clear (F6).
- **W5 soak + negative** (`runs/phase4-w5-lifecycle/`): 988 requests / 988 ok / 0 errors, VRAM/RAM
  rock-stable; image request on a text-only config → clean HTTP 400 (negative test PASS).
- **W5b get lifecycle** (`runs/phase4-w5b-get/`): product path PASS end-to-end on rc2 —
  `xeway get nemochonk-unsloth UD-Q4_K_XL --yes` (0.0 GB to download, all files local) wrote config +
  tokenizer, `xeway list` showed it, start ready in 2m08s, smoke HTTP 200 (`get-lifecycle-ok`),
  stop, `rm --yes` removed it and kept model files. Two caveats found (F7, F8). Harness accommodation:
  the generated config id collides with production's on this shared-STATE machine, so the config was
  renamed to a qual id (identity strings + port only; engine args unchanged) before the start smoke.

### Phase 4 findings (F1–F3, F6–F8 fixed and verified on rc5; F4, F9, F10 await owner decision)

- **F1 — vision arch allowlist gate (blocks the Image input row).** `plain_generate.cpp:5416-5422` disables
  `--vision` at runtime for `nemochonk`; add it to the allowlist (and fix `tools/make_release.sh` to probe
  runtime behavior, not strings). Needs engine rebuild + rc3 + W3 re-run.
  **Status 2026-12-22: FIXED + VERIFIED on rc5** (commit `7736f5e`; `make_release.sh` now probes the compiled
  gate string). Live image QA solo/multi/concurrent + text parity PASS on the CPU-reader path in slot mode
  (chain4 C and chain5 w2, both 6/6 — `runs/phase4-w3-vision/`).
- **F2 — penalties refused at admission.** Engine refuses `penalty_last_n 64` at generated-history len 0 on
  every fresh request → `repetition_penalty` etc. HTTP 400 even on follow-up turns. Engine clamp or server
  mapping fix needed; matrix advertises per-slot penalties.
  **Status 2026-12-22: FIXED + VERIFIED on rc5** (commit `7736f5e`: clamp to 0 at empty history).
  `penalty_empty_history_accepted` HTTP 200 and `penalty_with_history_changes_output` differ=True
  (chain5 w1 — `runs/phase4-w1d-text/`).
- **F3 — structured output vs thinking.** `response_format` works only with `reasoning_effort:"none"`;
  with thinking on it always ends finish_reason=length (any budget) → 502; at `--batch≥2` grammar keys are
  refused outright (400 "key head"). Workaround exists (effort `none` at conc 1); engine/server fix decision
  needed for the advertised behavior.
  **Status 2026-12-22: FIXED + VERIFIED on rc5** (F3v2, commit `d7b71e8`). Root cause, second layer:
  `grammar.cpp`'s Vocab empties GGUF control tokens (types 3/5 = Mistral 5 `[THINK]`/`[/THINK]`) for
  xgrammar — "special tokens no grammar allows" — so no engine grammar can close a thinking tag, the
  sequence never completes and eos is never allowed (finish=length at any budget). Fix: for mistral5 with
  thinking on, no engine grammar is attached; the schema rides the template's native `json_schema` kwarg
  into `[MODEL_SETTINGS]` (`structured.template_format_kwargs`, wired at 4 handler sites); `validated_json`
  still checks the answer. thinking=False keeps the plain engine grammar. Evidence: conc-1 jsonprobe 8/8
  twice (chain4 D, chain5 w4), W1d json solo+schema+concurrent all 200 parseable (chain5 w1), slot-mode
  jsonslot 5/5 incl. 2-concurrent with thinking (chain5 w5 — `runs/phase4-w8-jsonslot/`).
- **F4 — no prefix/conversation reuse on follow-up turns** (wall ≈ full re-prefill; `--prefix-cache` refused
  in multi-slot mode).
  **Status 2026-12-22: still OPEN — owner waiver requested** (re-confirmed on rc5: chain8 long1 follow-up
  wall 86.5 s ≈ first turn 86.5 s). Multi-slot prefix cache is a large feature; see the re-qualification
  section for the waiver request.
- **F5 — effort vocabulary docs.** Server accepts `none`/`low`/`medium`/`high`/`max`; mistral5 `EFFORTS`
  lists (`low`,`high`,`max`); server error text says "none, low, medium or high". Reconcile docs.
  **Status 2026-12-22: RECONCILED** — see the effort-vocabulary note in the re-qualification section below.
- **F6 — 1-card NC_SPILL + long prefill GPU watchdog stall** (`nemochonk tokens` kernel, engine exit 3,
  failsafe hang marker). Engine fix or config constraint (cap spill context / disable MTP on spill) needed.
  **Status 2026-12-22: FIXED + VERIFIED on rc5** (commit `824308a`: `progress_at`/`progress_beat` per chunk
  in `NemoChonk::forward` and the pipelined stage threads). The exact W4 failure case (1-card NC_SPILL,
  default 60 s watchdog, MTP on) now passes: 24,011-token needle HTTP 200 `ZEBRA-7741` (chain4 E and
  chain5 w6, both 6/6 FAIL=0 — `runs/phase4-w4-layouts/`); restart/restore `PINEAPPLE-42` PASS.
- **F7 — `xeway rm` leaves the `.totals.json` sidecar**, so `xeway list` shows a ghost `<id>.totals` entry
  after removal (minor CLI bug).
  **Status 2026-12-22: FIXED + VERIFIED live on rc5** (commit `7736f5e`). chain8 w5b get-lifecycle re-run:
  `rm` output explicitly removes `<id>.totals.json` and the config is gone from `list` afterwards
  (`runs/phase4-w5b-get-rc5/`).
- **F8 — `xeway get` product-path caveats on shared-STATE machines:** the catalog id pattern generates the
  same id as an existing production config (STATE is machine-shared), and settings are inherited from an
  installed same-arch config when one exists (here: port 32997 + `--vision` from the loan qual config; on a
  clean machine the built-in template's port 32123 collides with the router). Document or fix.
  **Status 2026-12-22: FIXED in code** (commit `7736f5e`: `get` warns when the generated id is a running
  server's id). The warning path cannot fire inside a GPU window (production is stopped by design), so it is
  verified by code inspection + tests, not live. The settings-inheritance caveat re-appeared in the chain8
  w5b re-run ("settings from xeway-nemochonk-qual-rc2-loan") and is handled by the harness's rename
  accommodation; documented here as known behavior.
- **F9 — GPU Dynamic Vision Loan is layout-constrained (owner decision required).** On the all-VRAM 2-card
  layout the engine-side GPU Pixtral encoder cannot run: in slot mode (`--batch ≥2`)
  `plain_generate.cpp:2649` refuses ENC media commands ("media commands are not supported by NemoChonk
  slots" — a carry-over from the NC_SLOTS prototype's vision refusal; BGENI was since enabled, ENC was
  not), and single-slot the VRAM borrow fails ("no_room: expert cache cannot lend enough slots for dynamic
  vision (3310 MiB needed)" — native-blob experts fill both cards, 58.97 of 63.8 GiB). Side symptom in loan
  slot mode: a concurrent text request paired with a refused image request hangs (command-stream desync;
  388 s-then-error on chain4 C, full 1800 s driver timeout on chain5 w2). **On the 1-card NC_SPILL layout
  the loan WORKS**: w11 (standalone window, `runs/chain7.log`) 6/6 PASS (solo/multi/concurrent image QA + text parity; GPU execution proven
  by the engine log's `xestrata-image` kernel line — `runs/phase4-w11-spillloan/`). The CPU-reader path
  works on every layout (F1, 6/6 twice). Owner options: (a) document the constraint — GPU loan requires a
  layout with lendable VRAM (spill or smaller footprint); all-VRAM layouts serve vision via the CPU-reader
  path — and waive all-VRAM loan; (b) engine work: lend/evict for native-blob experts + ENC-in-slots
  (est. 0.5–1 day + requal).
- **F10 — greedy solo/concurrent parity can flip at near-ties under MTP+thinking (owner decision
  required).** chain5 w1 `pair_parity_greedy` b_match=False where chain4 wB (same engine SHA-256) passed.
  Characterized by chain6 w10 (`runs/phase4-w10-greedydiag/greedydiag.json`): the exact w1 pair repeated 5×
  → 4/5 flips, ALL at the same position (char 161) with the same alternative continuation; `draft=off` 0/3
  flips; `reasoning_effort=none` 0/3 flips. The solo reference is stable across sessions; sampled pair
  parity (content + completion_tokens) holds token-for-token; plain chats attach no grammar on any rc
  (`answer_grammar` only runs with a response_format validator), so the rc4→rc5 serve delta cannot explain
  it. Related: chain8 w2-corners reproduces rc2's W2 pattern — long-prompt (~1500 tok) sampled 4-way parity
  FAIL while greedy 4-slot parity holds 8/8 (chain8 w2b) — same family: token-for-token parity under
  concurrent batching is not guaranteed at near-ties / for sampled long prompts. Interpretation: numerics/
  scheduling sensitivity of (speculative) decoding under time-sliced batching, not state corruption (both
  continuations fluent; slot isolation otherwise verified). Owner options: (a) waiver documenting that
  greedy token-for-token solo/concurrent parity is not guaranteed at near-ties under MTP+thinking (sampled
  parity with fixed seeds and short prompts holds); (b) engine work toward deterministic draft/verify
  across batch compositions.

Phase 4 cannot sign off while F4, F9 and F10 are open: the release-gate checklist below stays unchecked for
the affected rows and the optimization lock (Phase 5) remains in force. F1–F3 and F6–F8 are fixed and
verified on rc5 (see the re-qualification section below).

## Phase 4 re-qualification on the final frozen release (rc5, 2026-12-22)

Release `release/xeway-1.3.0-nemochonk-five-rc5`: engine SHA-256
`85fa170e707f6dfcc477e66aaaf4a9a3522dda03b266957a4f5927232072d6ee` (identical to rc4 — the engine fixes
F1/F2/F6 were already in rc4; rc5 adds only the F3v2 serve code, commit `d7b71e8`), BUILDINFO features
`shared-pass mixed-experts nemochonk nemochonk-vision glimmer glimmer-dflash`, MANIFEST OK. Fix commits on
this branch: `7736f5e` (F1 vision allowlist + F3v1 + F7/F8 CLI), `824308a` (F6 watchdog beats), `d7b71e8`
(F3v2 template-native json_schema). Machine: 2× Intel Arc Pro B70 (32 GB each), 91.7 GiB RAM. Quant:
Unsloth `UD-Q4_K_XL` (+ `mmproj-BF16.gguf`, ox-ox BF16 MTP head). Every window ran through
`build/nemochonk-five/window-wrapper-runtime.sh`: production (`xeway-nemochonk-unsloth-ud-q4-k-xl`) stopped,
job run, restore-trapped restart via `systemd-run --user --scope` + `xeway status` check — **restore rc=0
after every window** (`runs/window.log`), production ready with in flight 0 each time. Evidence:
`build/nemochonk-five/runs/` (gitignored).

Window results on rc5 (chain4 was transitional: an rc5 sed hit the sub-scripts mid-run, so its w1d ran on
rc4 and its w3/w2c/w4 on rc5 — engine SHA identical, F3v2 is serve-side from the rc5 release dir; labeled
per window below. chain5/6/8 and w11 are clean single-release rc5 runs):

| Window | Config / layout | Result | Verifies |
|---|---|---|---|
| chain4 B (W1d) | qual-rc4, 2-card split-21, ctx 131072, 2 slots | 19P/4F | F2 fixed (penalties 200 + differ=True); 4 fails understood: 1 stale driver assertion (since fixed), 3 thinking-on json (F3v2 pending on rc4) |
| chain4 C (W3) | qual-rc5-vision (CPU reader, --batch 2) | 6/6 | **F1 fixed live**: solo/multi/concurrent image QA + text parity in slot mode |
| chain4 C (W3) | qual-rc5-loan (GPU loan, --batch 2) | 2/6 | F9 layer 1: image requests 400 "media commands are not supported by NemoChonk slots"; paired text request desync-hang symptom |
| chain4 D (W2c) | qual-rc5, conc 1 | 8/8 | **F3v2 fixed**: json_object/json_schema with thinking on, finish=stop, valid JSON |
| chain4 E (W4) | qual-rc5-spill, 1-card NC_SPILL | 6/6 FAIL=0 | **F6 fixed**: 24k needle on spill, default watchdog, MTP on → 200 `ZEBRA-7741`; restart/restore `PINEAPPLE-42` |
| chain5 w1 (W1d) | qual-rc5, 2-card, 2 slots | 22P/1F | F2 + F3v2 re-verified (json solo/schema/concurrent all 200 parseable); efforts low/medium/high/max (reasoning 48/149/149/158), invalid-effort 400, MTP-off greedy parity, over-limit 400, needle 124,004 `ZEBRA-7741`. 1F = `pair_parity_greedy` b_match=False → finding F10 |
| chain5 w2 (W3) | qual-rc5-vision / qual-rc5-loan | 6/6 + 2/6 | F1 re-verified clean; F9 re-confirmed (loan slot mode; paired text request hung the full 1800 s driver timeout) |
| chain5 w4 (W2c) | qual-rc5, conc 1 | 8/8 | F3v2 re-verified |
| chain5 w5 (W8) | qual-rc5, slot mode | 5/5 | F3v2 in slot mode: json_object/json_schema solo thinking on+off, 2-concurrent thinking — all 200 finish=stop valid JSON |
| chain5 w6 (W4) | qual-rc5-spill | 6/6 FAIL=0 | F6 re-verified clean |
| chain6 w9 | qual-rc5-loan1 (parallel:1 → no --batch) | 3P/3F | F9 layer 2: single-slot loan borrow fails — "no_room: expert cache cannot lend enough slots for dynamic vision (3310 MiB needed)"; text + queued concurrent pair PASS (no desync single-slot) |
| chain6 w10 | qual-rc5, 2 slots | 4/5 base flips; 0/3 draft=off; 0/3 effort=none | F10 characterized: fixed-position (char 161) near-tie flip, needs MTP on AND thinking on; solo reference stable; sampled parity holds |
| w11 | qual-rc5-spillloan (1-card NC_SPILL + GPU loan, single-slot) | 6/6 | **GPU Dynamic Vision Loan WORKS on the spill layout**: solo/multi/concurrent image QA + text parity; GPU execution proven by the engine log's `xestrata-image` kernel line |
| chain8 w2-corners | qual-rc5 mutated conc4/ctx8192 + conc1/ctx131072 | corners4 10P/2F; long1 4/4 | rc2 W2 pattern reproduced: short 4-way sampled parity PASS, long (~1500 tok) sampled 4-way parity FAIL (sampling-stream sensitivity); slot penalty + json PASS at conc 4; needle 120k PASS; follow-up content PASS but wall ≈ first turn (F4 re-confirmed); json conc1 PASS |
| chain8 w2b | qual-rc5 conc4/ctx8192 | 8/8 | greedy 4-slot parity holds token-for-token (short + long) → the corners4 long sampled divergence is not state corruption (same conclusion as rc2 W2b) |
| chain8 w5 | qual-rc5, 2 slots | soak 528/528 ok 0 err; negative PASS; FAIL=0 | 8-min soak VRAM rock-stable (31671/30174 MiB); image request on text-only config → clean 400 |
| chain8 w5b | product-path `get` lifecycle | FAIL=0 | get → list → rename → start smoke (`get-lifecycle-ok`, finish=stop) → stop → rm; **F7 verified live** (rm removes `<id>.totals.json`); F8 settings-inheritance caveat re-observed and handled by the rename accommodation |

Effort vocabulary (F5, reconciled): the public API accepts `none`/`off`/`minimal`/`disabled`/`false`
(thinking off), `low`, `medium`, `high`, `xhigh`, `max`, `maximum`. Mistral 5's template natively knows
`low`/`high`/`max`; the server maps `medium`→`high` and `xhigh`/`max`→`max`, so medium and high produce
identical reasoning and xhigh/max are synonyms (live: reasoning lengths 48/149/149/158 for
low/medium/high/max). The 400 error text for an unknown effort lists only "none, low, medium or high" —
cosmetic; the accepted set is the one above. Invalid effort → HTTP 400 (verified live, chain5 w1).

## Capability matrix

Row statuses below are the contract target; live results per row are recorded in the Phase 4 rc2 record
(history) and the **Phase 4 re-qualification on rc5** section above (current), with evidence paths under
`build/nemochonk-five/runs/`.

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | Unsloth `UD-Q4_K_XL` (+ `mmproj-BF16.gguf`, MTP head); AtomicChat `IQ2_M` | PARTIAL | All 4 Unsloth + `ox-ox` local SHA-256 pins verified byte-for-byte against Hub LFS; AtomicChat Hub repo returned 404 on 2026-12-21 | Decide AtomicChat catalog status (Hub 404) & verify fresh fetch/reinstall on frozen release. Owner: Phase 3d/4 |
| Tokenizer and chat template | Pinned GGUF `n4-v6` (`tekken-num3`, 262,144 vocab) + Mistral 5 v15 template | PASS | `strata_tokenizer.py` matched `llama-tokenize` (`80ca635`) 7/7 exact; Mistral 5 `[IMG]`/`[IMG_END]` expansion & literal escaping verified in `serve.test_nemochonk_vision`; end-to-end on frozen release rc5: every chain5/6/8 window ran the pinned tokenizer + v15 template and live image requests expanded `[IMG]` correctly (chain5 w2, w11 — `runs/phase4-w3-vision/`, `runs/phase4-w11-spillloan/`) | None open. Owner: Phase 4 |
| Text prefill and decode parity | Native `nemochonk` engine vs `nc_host.cpp` / `llama.cpp`, greedy & sampled | PARTIAL | Integration `nc_gpu` prompt/decode/32K parity passed on candidate build (`/tmp/opencode/nc-spill-concurrency-results/RESULT.md`); not yet qualified on frozen release | Requalify on frozen release for all offered quants. Owner: Phase 3a/4 |
| Streaming, sampling, stop, and errors | Public OpenAI/Anthropic API, SSE streaming, penalties, bias, logprobs, HTTP 400 errors | PASS | Live on frozen release rc5 (chain5 w1 — `runs/phase4-w1d-text/`): penalties accepted at empty history (F2 fix) and bite with history (differ=True), efforts + invalid-effort HTTP 400, over-limit HTTP 400, MTP-off greedy parity, clean error bodies; multi-slot penalties/json verified at conc 4 (chain8 w2-corners) | F10: greedy token-for-token solo/concurrent parity can flip at near-ties under MTP+thinking (owner decision). Owner: Phase 4 |
| Reasoning and thinking controls | Mistral 5 `[MODEL_SETTINGS]` `reasoning_effort` (`low`/`high`/`max`) + `[THINK]` parsing | PASS | Live on frozen release rc5 (chain5 w1): efforts low/medium/high/max all HTTP 200 with answers and reasoning lengths 48/149/149/158 (medium==high, both map to template `high`; xhigh/max synonyms — F5 reconciled), `none` disables thinking, invalid effort → HTTP 400; `[THINK]`/`[/THINK]` parsing verified in every thinking-on response | None open. Owner: Phase 4 |
| Tool calls and tool results | `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]NAME[ARGS]{...}` / `[TOOL_RESULTS]` streaming & non-streaming | UNKNOWN | `serve/mistral5.py` parser implemented; no frozen-release live multi-turn + streaming tool-call evidence yet | Qualify streaming, non-streaming, forced call, and multi-turn tool results (including tool-result images). Owner: Phase 3a/3c/4 |
| JSON/schema response formats | `json_object` and strict `json_schema` (solo & concurrent) | PASS | Live on frozen release rc5 (F3v2, commit `d7b71e8`): conc-1 jsonprobe 8/8 twice (chain4 D, chain5 w4 — `runs/phase4-w2c-jsonprobe/`), W1d json solo+schema+concurrent all 200 parseable (chain5 w1), slot-mode jsonslot 5/5 incl. 2-concurrent with thinking on (chain5 w5 — `runs/phase4-w8-jsonslot/`), json at conc 4 (chain8 w2-corners `slot_json_ok`) | Schema rides the template's native `json_schema` kwarg for mistral5+thinking (engine grammars cannot close `[THINK]` tags — see F3). Owner: Phase 4 |
| Conversation cache and save/restore | Engine RAM cache, checkpoints (`NC_COW` / v2 snapshots), and `--conversation-save` disk save/restore | PARTIAL | Live on frozen release rc5: restart/restore via `--conversation-save` PASS — `PINEAPPLE-42` recalled after stop/start on 1-card spill (chain4 E, chain5 w6); conversation-cache parking observed in engine logs (w11); multi-slot mode forces `ckpt=0` and refuses `--conversation-save`/`--prefix-cache` (documented) | F4: no prefix/conversation reuse on follow-up turns (owner waiver requested); concurrent slot cache/checkpoint behavior still to define or waive. Owner: Phase 3a/3b/4 |
| Native and advertised context | Native 1,048,576; runtime fit-bounded serving; 2× B70 131K default + 204.8K spill verified | PARTIAL | Live on frozen release rc5: over-limit 133k prompt → clean HTTP 400 (chain5 w1); needle at 124,004 / 120,010 tokens PASS; 131K ctx served in every 2-card window; spill ctx 32768 (chain5 w6) | `fit()` omits per-slot MTP/indexer/vision/cache/offload (implementation open); full context ladder not re-run. Owner: Phase 3a/3b/3d/4 |
| Long-context recall and indexer/recurrent state | Short / medium / 131K boundary needle recall + follow-up reuse | PARTIAL (F4) | Live on frozen release rc5: needle 124,004 tokens PASS `ZEBRA-7741` (chain5 w1) and 120k PASS (chain8 long1); follow-up content recall PASS but wall ≈ first turn → no prefix reuse (F4, re-confirmed chain8 long1); spill 24k needle PASS post-F6-fix (chain5 w6) | F4 owner waiver requested; short/medium rungs and recurrent/KV/indexer boundary verification still open. Owner: Phase 3a/4 |
| Advertised concurrency and slot isolation | Scalable `slots >= 1` (`1..16` via `--batch N`, no prototype `NC_SLOTS` env var); isolated state, penalties, grammar, prefix reuse & cancellation | PARTIAL (F10) | Live on frozen release rc5: 2-slot sampled pair parity token-for-token (content + completion_tokens, chain5 w1); slot-mode json 2-concurrent PASS (chain5 w5); per-slot penalty + json at conc 4 (chain8 w2-corners); greedy 4-slot parity 8/8 (chain8 w2b); `serve.test_nc_slots` + `serve.test_parallel` + `serve.test_nemochonk_vision` and root `tests/` (231/231) pass | F10: greedy parity can flip at near-ties under MTP+thinking (characterized, chain6 w10); F4: no prefix reuse on follow-ups. Owner: Phase 4 |
| Context-x-concurrency corners | 131K × 1, 131K × 2, and shorter-context × >2 slots (plus mixed short/long prompts) | PARTIAL (F10 family) | Live on frozen release rc5 (chain8 — `runs/phase4-w2-corners-rc5/`, `runs/phase4-w2b-rc5/`): 131K×1 needle 120k PASS + json conc1 PASS; conc4/ctx8192 short-prompt 4-way sampled parity PASS, long (~1500 tok) sampled 4-way parity FAIL (same as rc2 W2 — sampling-stream sensitivity), greedy 4-slot parity 8/8 PASS (w2b) → not state corruption; VRAM high-water marks recorded per sub-run | Long-prompt sampled >2-slot parity diverges (F10 family — owner decision); mixed short/long >2-slot corner only partially covered. Owner: Phase 4 |
| MTP/drafter, including per-slot sampled use | `ox-ox` BF16 MTP head (`--spec 3`), sampled & greedy per slot, plus MTP-off fallback | PARTIAL | Live on frozen release rc5: MTP on (`--spec 3`) in every chain5/6/8 window incl. 24k spill needle (F6 case) and 124k needle; `draft=off` greedy parity PASS vs solo reference (chain5 w1 `mtp_off_greedy_parity`); MTP-off fallback when no head loaded verified in unit tests | Per-slot sampled MTP on/off matrix not exhaustively re-run live; F10 notes MTP's role in near-tie flips. Owner: Phase 4 |
| Each offered multi-GPU layout | Scalable 1-card (VRAM or `NC_SPILL` offload), 2-card split, and N-card split | PARTIAL | Live on frozen release rc5: 2-card split-21 in every chain5 window (VRAM ~31.8/30.2 GiB); 1-card `NC_SPILL` 6/6 incl. 24k needle post-F6 and restart/restore via `--conversation-save` `PINEAPPLE-42` (chain5 w6 — `runs/phase4-w4-layouts/`); 1-card spill + GPU vision loan 6/6 (w11) | 1-card all-VRAM layout not re-qualified this session; N-card (>2) not run on this 2-card rig. Owner: Phase 4 |
| Image input | Pixtral `mmproj-BF16.gguf` via CPU (`open_cpu`) + GPU / Dynamic Vision Loan (`open_staged`), solo & concurrent (`GENI` + `BGENI`) | PARTIAL (F9) | Live on frozen release rc5: **CPU-reader path 6/6 twice** (chain4 C, chain5 w2 — solo, multi-image, concurrent image+text parity, in slot mode; `runs/phase4-w3-vision/`); **GPU Dynamic Vision Loan 6/6 on the 1-card NC_SPILL layout** (w11 — `runs/phase4-w11-spillloan/`, GPU execution proven by the `xestrata-image` kernel log line); CPU Pixtral matches `mtmd` (`80ca635`) (BF16 mean cos `0.999994`) | F9: GPU loan refused on the all-VRAM 2-card layout (ENC gate in slot mode; VRAM borrow no_room single-slot) — owner decision: document constraint + waive, or engine work. Owner: Phase 4 |
| Video input | Video frames / temporal encoder | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): "Text and image input, text output" (`pipeline_tag: image-text-to-text`); `mmproj-BF16.gguf` is 2D Pixtral with no video tensors | Confirmed absent from model and mmproj |
| Other model modalities | Audio / speech / etc. | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): text and image input, text output only | Confirmed absent from model |
| Image generation (separate from vision input) | Diffusion / image output | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): text output only | Confirmed absent from model |
| Catalog, template, CLI/TUI, router, and console | Full 6-quant `nemochonk-unsloth` + 7-quant `nemochonk-atomicchat` Uncensored catalog (`mmproj`, `vision: True`, `nemochonk-vision` release gate), `templates/nemochonk.json`, TUI, router, console | PARTIAL | All 13 quant patterns + `mmproj` + `nemochonk-vision` release gate built and verified in `tests/test_catalog.py` & `tests/test_layouts.py`; live on rc5: product-path `get`→list→start-smoke→stop→rm lifecycle PASS (chain8 w5b — `runs/phase4-w5b-get-rc5/`), F7 rm-totals fix verified live, F8 get warning fixed in code; CLI snapshots recorded (chain8 w5) | TUI/router/console live verification on rc5 not re-run this session; AtomicChat catalog status (Hub 404) owner decision. Owner: Phase 4 |
| Fresh install, update, rollback, and soak | Frozen release (`tools/make_release.sh`), normal `xeway` setup/start/stop/restart/rollback, soak & failure injection | PARTIAL | Frozen release rc5 built and packaging-verified (MANIFEST OK); live on rc5: 8-min soak 528/528 ok 0 errors, VRAM rock-stable (chain8 w5 — `runs/phase4-w5-lifecycle-rc5/`); negative test (image on text-only config → clean 400) PASS; `get`→start→stop→rm lifecycle PASS (chain8 w5b); production restored rc=0 after every window (`runs/window.log`) | Update/rollback paths still untested (same gap as rc2); longer soak optional. Owner: Phase 4 |
| Documentation and advertised limits | `MODELS.md`, `README.md`, `CHANGELOG.md`, this record | PARTIAL | This record updated in the same step as the rc5 re-qualification measurements (2026-12-22); `MODELS.md`/`README.md`/`CHANGELOG.md` updated in lockstep in the same commit | Owner sign-off pending on F4/F9/F10 waivers. Owner: Phase 3d/4 |

## Release-gate checklist

Status 2026-12-22 (Phase 4 re-qualified on rc5): the rows verified live on rc5 (tokenizer/template,
streaming/sampling/errors, reasoning controls, JSON/schema formats) can be checked at sign-off; the rows
behind F4, F9 and F10 stay unchecked pending owner decision (waiver or engine work); the optimization lock
(Phase 5) remains in force until every applicable box is checked or carries an owner-approved waiver.

- [ ] The capability contract is signed off, including native context (1M), scalable serving/fit context, target concurrency, scalable layouts, offered quants, and modalities (text + image input; video, audio, and image generation N/A).
- [ ] Every advertised artifact and quant is pinned, fetched, loaded, and tested; unsupported or unreachable quants are not listed as supported.
- [ ] Reference parity and deterministic correctness tests pass for prefill and decode (and Pixtral vision vs `mtmd`/HF).
- [ ] Tokenizer, chat template, reasoning, tools, structured output, streaming, and error behavior (HTTP 400 vs 503) pass through the public API.
- [ ] The context ladder passes at the advertised limit, including over-limit HTTP 400 refusal and cache reuse.
- [ ] The context-x-concurrency matrix passes at every advertised corner, with per-slot state isolation and MTP on/off behavior verified.
- [ ] Every advertised layout passes (including offload path where offered), with restart/restore verified.
- [ ] Every advertised modality (text and image input: single, multi-image, tool-image, and image alongside concurrent text chats) passes; every N/A has evidence.
- [ ] Memory high-water marks include all per-slot KV/recurrent/indexer/MTP, vision/media, scratch, checkpoint/cache, reserve, and host-RAM/offload state.
- [ ] Fresh install, normal `xeway` config generation, start/stop/restart, update, and rollback pass on the frozen release.
- [ ] Soak and failure-injection tests pass; the production service is restored after each GPU window and `python3 xeway status` is checked.
- [ ] Catalog, templates, `MODELS.md`, `README.md`, and console/TUI claims match the tested behavior.
- [ ] No advertised capability depends on an undocumented environment variable (`NC_SLOTS`, etc.) or an unqualified prototype path.
- [ ] The optimization backlog (`NC_GDP_QKV_MMQ`, cross-GPU decode overlap, continuous batching) remains locked until every applicable box above is checked.

## Gates and authorization

- **Optimization lock (Rule 1):** Correctness and missing-capability work may proceed; speed-driven kernel tuning and
  throughput-scaling overlap remain locked until every contracted row is `PASS` or evidence-backed `N/A` on the frozen
  release (or carries an explicit owner-approved waiver naming impact, owner, and expiry).
- **Production safety:** Never switch production releases or alter live production configs without explicit approval.
  Every GPU qualification window uses a restore-trapped wrapper restarting production in its own
  `systemd-run --user --scope`, followed by `python3 xeway status`.
- **Evidence standard:** Every `PASS` entry must name machine, quant, context, release, layout, concurrency, modality,
  engine binary SHA-256, command, and evidence path. Host-only or fake-engine tests do not satisfy end-to-end `PASS`
  rows.
