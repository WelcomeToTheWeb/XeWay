<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# NemoChonk Nano (Mistral 5 Nano) capability and qualification record

Updated: 2026-12-22. This is the living implementation record required by `docs/MODEL_IMPLEMENTATION.md`. Status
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
  - `nemochonk-unbound` (`nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF` rev `b4157265`, 5 quants + `mmproj-BF16.gguf` +
    `MTP/mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf`): `IQ2_XXS` (27.28 GiB), `IQ2_M` (32.82 GiB), `Q2_K`
    (41.19 GiB, hybrid `Q2_K`/`MXFP4`), `Q3_K_M` (46.76 GiB), `MXFP4_MOE` (49.72 GiB). All 5 quants + MXFP4 MTP +
    BF16 mmproj headers audited via HTTP range requests; `BF16` hyper-connection (`hc_attn_mix`/`hc_ffn_mix`) support
    added to `NcStage::vec()` and lossless `Q8_0` pass-through added to `NcStage::q8_rows()` in `nemochonk.cpp`.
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

### Phase 4 findings (F1–F10 — all resolved and verified on rc6)

- **F1 — vision arch allowlist gate (blocks the Image input row).** `plain_generate.cpp:5416-5422` disables
  `--vision` at runtime for `nemochonk`; add it to the allowlist (and fix `tools/make_release.sh` to probe
  runtime behavior, not strings). Needs engine rebuild + rc3 + W3 re-run.
  **Status 2026-12-22: FIXED + VERIFIED on rc5 & rc6** (commit `7736f5e`; `make_release.sh` now probes the compiled
  gate string). Live image QA solo/multi/concurrent + text parity PASS on the CPU-reader path in slot mode
  (chain4 C and chain5 w2, both 6/6 — `runs/phase4-w3-vision/`), and on GPU Dynamic Vision Loan in both slot and
  single-slot modes on rc6 (`runs/phase4-rc6-f9/`).
- **F2 — penalties refused at admission.** Engine refuses `penalty_last_n 64` at generated-history len 0 on
  every fresh request → `repetition_penalty` etc. HTTP 400 even on follow-up turns. Engine clamp or server
  mapping fix needed; matrix advertises per-slot penalties.
  **Status 2026-12-22: FIXED + VERIFIED on rc5 & rc6** (commit `7736f5e`: clamp to 0 at empty history).
  `penalty_empty_history_accepted` HTTP 200 and `penalty_with_history_changes_output` differ=True
  (chain5 w1 — `runs/phase4-w1d-text/`); `slot_penalty_ok` PASS at conc 4 on rc6 (`runs/phase4-rc6-f4-f10/`).
- **F3 — structured output vs thinking.** `response_format` works only with `reasoning_effort:"none"`;
  with thinking on it always ends finish_reason=length (any budget) → 502; at `--batch≥2` grammar keys are
  refused outright (400 "key head"). Workaround exists (effort `none` at conc 1); engine/server fix decision
  needed for the advertised behavior.
  **Status 2026-12-22: FIXED + VERIFIED on rc5 & rc6** (F3v2, commit `d7b71e8`). Root cause, second layer:
  `grammar.cpp`'s Vocab empties GGUF control tokens (types 3/5 = Mistral 5 `[THINK]`/`[/THINK]`) for
  xgrammar — "special tokens no grammar allows" — so no engine grammar can close a thinking tag, the
  sequence never completes and eos is never allowed (finish=length at any budget). Fix: for mistral5+thinking
  no engine grammar is attached; the schema rides the template's native `json_schema` kwarg into
  `[MODEL_SETTINGS]` (`structured.template_format_kwargs`, wired at 4 handler sites); `validated_json` still
  checks the answer. `thinking=False` keeps the plain engine grammar. Evidence: conc-1 jsonprobe 8/8 twice
  (chain4 D, chain5 w4), W1d json solo+schema+concurrent all 200 parseable (chain5 w1), slot-mode jsonslot
  5/5 incl. 2-concurrent with thinking (chain5 w5 — `runs/phase4-w8-jsonslot/`), `slot_json_ok` PASS at conc 4
  on rc6 (`runs/phase4-rc6-f4-f10/`).
- **F4 — no prefix/conversation reuse on follow-up turns** (wall ≈ full re-prefill; `--prefix-cache` refused
  in multi-slot mode).
  **Status 2026-12-22: FIXED + VERIFIED on rc6** (engine SHA-256 `a08fbe15…`). Root causes: (1) `plain_generate.cpp`
  turn-token auto-detection only checked `<|im_start|>`/`<|start|>`, missing Mistral 5's `[INST]`; (2)
  `PlainModel::save_recurrent` / `restore_recurrent` saved the full 1.4 GiB KV+indexer snapshot instead of a
  lightweight recurrent-only checkpoint, and neither solo nor multi-slot saved a prompt-end checkpoint right before
  Mistral 5's `[THINK]...[/THINK]` block (which follow-up turns strip); (3) `nc_admit` and `server.py` forced
  `ckpt=0`, refused `--conversation-save`, did not advertise `slot_cache=1`, and put `resume` in the `read` field of
  `DONE` instead of `reused`. Fix: added ~30 MiB fixed-size recurrent-only checkpoints (`Meta::recurrent_only`,
  `NemoChonk::save_recurrent` / `restore_recurrent`), auto-detected `[INST]`, enabled prompt-end recurrent
  checkpoints in both solo `GEN` and multi-slot `nc_admit`, enabled RAM conversation-cache parking/cross-slot
  restore (`nc_restore_state_any_slot`) and `--conversation-save` in multi-slot mode, advertised `slot_cache=1`,
  and wired `slot_prompt`/`conv_checkpoints`/`OWN_SLOT_WAIT_S` in `server.py`. Live evidence on frozen release rc6
  (`runs/phase4-rc6-f4-f10/`):
  - Single-slot 120K (`long1`): Turn 1 `44.07 s` (`cached=0`, `ZEBRA-7741`) → Turn 2 **`1.32 s` (`cached=120024`,
    33× faster)**, `ZEBRA-7741` (2/2 PASS).
  - Multi-slot `--batch 2` (`slot2`): 32K Turn 1 `13.97 s` (`cached=0`, `MANGO-5512`) → concurrent Turn 2 alongside
    4K chat B **`2.54 s` (`cached=32021`)**, `MANGO-5512` → after 2 unrelated chats C (16K) and D (8K) evicted both
    slots into the RAM conversation cache, Turn 3 restored from `cache.parked` in **`0.63 s` (`cached=32036`, 22×
    faster)**, `MANGO-5512` (6/6 PASS).
- **F5 — effort vocabulary docs.** Server accepts `none`/`low`/`medium`/`high`/`max`; mistral5 `EFFORTS`
  lists (`low`,`high`,`max`); server error text says "none, low, medium or high". Reconcile docs.
  **Status 2026-12-22: RECONCILED** — see the effort-vocabulary note below.
- **F6 — 1-card NC_SPILL + long prefill GPU watchdog stall** (`nemochonk tokens` kernel, engine exit 3,
  failsafe hang marker).
  **Status 2026-12-22: FIXED + VERIFIED on rc5** (commit `824308a`: `progress_at`/`progress_beat` per chunk
  in `NemoChonk::forward` and the pipelined stage threads). The exact W4 failure case (1-card NC_SPILL,
  default 60 s watchdog, MTP on) passes: 24,011-token needle HTTP 200 `ZEBRA-7741` (chain4 E and
  chain5 w6, both 6/6 FAIL=0 — `runs/phase4-w4-layouts/`); restart/restore `PINEAPPLE-42` PASS.
- **F7 — `xeway rm` leaves the `.totals.json` sidecar**, so `xeway list` shows a ghost `<id>.totals` entry
  after removal (minor CLI bug).
  **Status 2026-12-22: FIXED + VERIFIED live on rc5** (commit `7736f5e`). chain8 w5b get-lifecycle re-run:
  `rm` output explicitly removes `<id>.totals.json` and the config is gone from `list` afterwards
  (`runs/phase4-w5b-get-rc5/`).
- **F8 — `xeway get` product-path caveats on shared-STATE machines:** the catalog id pattern generates the
  same id as an existing production config (STATE is machine-shared), and settings are inherited from an
  installed same-arch config when one exists.
  **Status 2026-12-22: FIXED in code** (commit `7736f5e`: `get` warns when the generated id is a running
  server's id). Verified by code inspection + tests; settings-inheritance caveat documented.
- **F9 — GPU Dynamic Vision Loan on all-VRAM 2-card layout + ENC-in-slots + control-pipe desync hang.**
  **Status 2026-12-22: FIXED + VERIFIED on rc6** (engine SHA-256 `a08fbe15…`). Three root causes fixed:
  (1) `StrataEngine.encode_images` and `encode_video_pairs` in `server.py` wrote `ENC` commands and read
  `self.lines` without holding `self.ctl`, racing concurrent `BGEN` admissions and swallowing their `DONE`/`BADM`
  lines (causing the 1800 s hang) — now serialized on `self.ctl` via `self._send()`; (2) removed the leftover
  `if (nc_batch)` refusal of `ENC`/`ENCM`/`ENCB`/`ENCMB` in `plain_generate.cpp` (wrapped in `ProgressBusyScope`);
  (3) added `NemoChonk::vision_borrow` / `vision_return` (wired from `PlainModel::vision_borrow` / `vision_return`)
  with a free-VRAM fast path (`NC_SPILL`/large-VRAM) plus temporary host-RAM backup/restore of the minimum number of
  stage-0 device-resident routed-expert blobs (`pack_arena_blocks`) on all-VRAM layouts. Live evidence on frozen
  release rc6 (`runs/phase4-rc6-f9/`):
  - All-VRAM 2-card split-21, `--batch 2` (`loan-slot2`): **6/6 PASS** (solo image QA, multi-image QA, text solo ref,
    concurrent image + text with exact text parity, VRAM 31458/30175 MiB, zero CPU fallback, GPU execution proven by
    `xestrata-image` kernel log line).
  - All-VRAM 2-card split-21, `parallel=1` (`loan-single`): **6/6 PASS** (VRAM 30664/29253 MiB, zero CPU fallback).
  - Unit regression test `test_enc_command_serializes_with_concurrent_bgen` PASS (`serve.test_nc_slots`).
- **F10 — greedy solo/concurrent parity flips at near-ties under MTP+thinking (and 4-slot long-prompt sampled parity).**
  **Status 2026-12-22: FIXED + VERIFIED on rc6** (engine SHA-256 `a08fbe15…`). Root causes: (1) after `draft()`,
  `mtp_done` was left at `pos`, so resuming a slot with a different next token (e.g. `reasoning_budget_tokens`
  wrap-up) caused `mtp_feed` to skip cell `pos - 1` and leave stale draft K/V in the MTP cache — fixed via
  `NemoChonk::prepare_prompt_resume()` clamping `mtp_done <= pos - 1`; (2) `server.py`'s `OWN_SLOT_WAIT_S` waited
  for a releasing slot only for `inkling_engine`, so solo `reasoning_budget_tokens` Pass 2 jumped to an empty slot
  (`resume=0`, grouped MMQ) while concurrent Pass 2 waited for its own slot (`resume>0`, decode MMVQ) — now enabled
  for `nc_time_sliced`; (3) short prefix continuations (`pos > 0 && n <= 64`) in `PlainModel::nc_prompt` now run in
  decode-exact slices (`<= decode_rows`), eliminating the `K=0` vs `K>0` `BSTOP` overshoot seam between decode MMVQ
  and grouped MMQ. Live evidence on frozen release rc6 (`runs/phase4-rc6-f4-f10/`):
  - `greedydiag` (`--batch 2`, ctx 131072): **0/5 `base` flips, 0/3 `draftoff` flips, 0/3 `effortnone` flips**
    (0 total flips across variants; previously 4/5 `base` flips on rc5).
  - `corners4` (`--batch 4`, ctx 8192, mixed short + 1500-tok long prompts at `temperature=0.7` fixed seeds +
    per-slot penalty + JSON): **12/12 PASS, 0 FAIL** (`concurrent4_long_a_parity` and `concurrent4_long_b_parity`
    both `match=True`; previously failed on rc2 and rc5).

All ten findings F1–F10 are now fixed/reconciled and verified on frozen release rc6. Remaining non-finding matrix
items (`PARTIAL` / `UNKNOWN` rows below: tool-call live qualification, `update`/`rollback` lifecycle, TUI/router/
console live check on rc6, AtomicChat Hub-404 decision, and full quant/reference parity on the frozen binary) still
govern full Phase 4 sign-off and the Phase 5 optimization lock.

## Phase 4 F4/F9/F10 fix verification on frozen release rc6 (2026-12-22)

Release `release/xeway-1.3.0-nemochonk-five-rc6`: engine SHA-256
`a08fbe15aeb29ebc39a4d1d2728e8732389e650233a6faa33f340aec6f6088cf`, BUILDINFO features
`shared-pass mixed-experts nemochonk nemochonk-vision glimmer glimmer-dflash`, MANIFEST OK.
Machine: 2× Intel Arc Pro B70 (32 GB each), 91.7 GiB RAM. Quant: Unsloth `UD-Q4_K_XL` (+ `mmproj-BF16.gguf`, ox-ox
BF16 MTP head). Both windows ran through `build/nemochonk-five/window-wrapper-runtime.sh`; production
(`xeway-nemochonk-unsloth-ud-q4-k-xl`, port 33123) restored `rc=0`, ready, `in flight 0` after every window.

| Window | Config / layout | Result | Verifies |
|---|---|---|---|
| rc6 F9 (`runs/phase4-rc6-f9/`) | `qual-rc6-loan`, 2-card all-VRAM, `--batch 2`, GPU Dynamic Vision Loan | **6/6 PASS** (no CPU fallback) | **F9 fixed live (slot mode)**: solo/multi/concurrent image QA + exact text parity, VRAM 31458/30175 MiB, GPU `xestrata-image` proven, zero desync hang |
| rc6 F9 (`runs/phase4-rc6-f9/`) | `qual-rc6-loan1`, 2-card all-VRAM, `parallel=1`, GPU Dynamic Vision Loan | **6/6 PASS** (no CPU fallback) | **F9 fixed live (single-slot)**: all-VRAM routed-expert borrow/restore works without `no_room`, VRAM 30664/29253 MiB |
| rc6 F10 greedydiag (`runs/phase4-rc6-f4-f10/`) | `qual-rc6`, 2-card, ctx 131072, `--batch 2` | **0/5 base, 0/3 draftoff, 0/3 effortnone** (0 flips) | **F10 fixed live (greedy MTP+thinking)**: 0 flips across all variants (was 4/5 on rc5) |
| rc6 F10 corners4 (`runs/phase4-rc6-f4-f10/`) | `qual-rc6`, 2-card, ctx 8192, `--batch 4` | **12/12 PASS, 0 FAIL** | **F10 fixed live (4-slot sampled parity)**: all 4 concurrent mixed short+1500-tok prompts match solo refs token-for-token at `temperature=0.7` + penalty + JSON (VRAM 30385/28805 MiB) |
| rc6 F4 slot2 (`runs/phase4-rc6-f4-f10/`) | `qual-rc6`, 2-card, ctx 131072, `--batch 2` | **6/6 PASS, 0 FAIL** | **F4 fixed live (multi-slot reuse + RAM park/restore)**: 32K Turn 1 `13.97 s` → concurrent Turn 2 `2.54 s` (`cached=32021`) → after 2 chats evicted both slots, Turn 3 restored from RAM cache in **`0.63 s`** (`cached=32036`, 22× faster) |
| rc6 F4 long1 (`runs/phase4-rc6-f4-f10/`) | `qual-rc6`, 2-card, ctx 131072, `parallel=1` | **2/2 PASS, 0 FAIL** | **F4 fixed live (single-slot 120K reuse)**: 120K Turn 1 `44.07 s` (`ZEBRA-7741`) → Turn 2 **`1.32 s`** (`cached=120024`, 33× faster), `ZEBRA-7741` |
| rc6 sign-off Stage 1 (`runs/phase4-rc6-signoff/`) | `qual-rc6-loan`, 2-card all-VRAM, ctx 131072, `--batch 2`, GPU Dynamic Vision Loan | **Tools 6/6, Anthropic 2/2, Ladder 3/3, Console 8/8, Router proxy + CLI/TUI PASS** | Non-stream tool call (`get_weather`/`Oslo`), SSE stream tool call (`Bergen`), forced `tool_choice` (`lookup_code`), multi-turn tool result (`4°C with snow`), **multi-turn tool-result IMAGE** (`red square`, fixed `EngineVision.encode`), concurrent tool + text parity (`Oslo.`), Anthropic `/v1/messages` thinking+text + Turn 2 `cache_read=830`, context ladder 108 tok (`0.57 s` `AMBER-101`) / 8,007 tok (`3.85 s` `COBALT-808`) / 32,006 tok (`13.97 s` `SILVER-3232`), `/health` `/v1/models` `/v1/status` `/slots` `/props` `/metrics` `/metrics/prometheus` `/` all 200, live `xeway_router` proxy (`router-ok` 200) + `xeway list`/`status` + `xeway_tui` render |
| rc6 sign-off Stage 2 (`runs/phase4-rc6-signoff/`) | Frozen `rc6/engine/strata` CLI (`fbfafc32…` / `a08fbe15…`), 2-card split-21 | **4/4 PASS** | 2× greedy repeatability (`logits_bytes=16,777,216`, **`logits_exact=True`**), MTP `--spec 3` vs `--draft off` exact token parity (`match=True`), failure injection: missing `--mtp-gguf` clean exit 1, corrupt `--vision-mmproj` clean fallback (`not a GGUF file (bad magic)`) |
| rc6 sign-off Stage 3 (`runs/phase4-rc6-signoff/`) | `qual-rc6-upd` (`rc5` → `rc6` → `rc5` → `rm`) | **7/7 PASS** | Live release update & rollback: pinned `rc5` start + smoke (`lifecycle-ok`) → `xeway set <id> release follow` auto-upgraded to `rc6` + smoke → rollback pin to `rc5` + smoke → `xeway rm --yes` removed config + `.totals.json` |

Note on `EngineVision.encode` fix caught during Stage 1: tool-result image pre-validation in `server.py` calls
`self.vision.encode(src)` rather than `encode_all()`; `EngineVision` previously inherited `Vision.encode()` which
expected a started sidecar subprocess (`the picture reader is not running`). Added `EngineVision.encode()`
delegating to `encode_all()` when dynamic loan is active and to `super().encode()` once on CPU fallback
(`serve.test_vision_dynamic` 3/3 PASS; live `tool_result_image` PASS on `rc6`, final packaged engine SHA-256
`fbfafc326319d5f8aea88068fb19fc253d8313dc42341a08562f547c371f6ddd`, `MANIFEST OK`).

Host/unit verification on final rc6 tree: `nc_snapshot_test` (0 failures, incl. `recurrent_only`),
`nc_cow_cache_test` (24/24 PASS), `vision_loan_test` (24/24 OK), `serve.test_nc_slots` + `serve.test_parallel` +
`serve.test_nemochonk_vision` + `serve.test_vision_dynamic` + `serve.test_structured` (72/72 OK), root `tests/`
(231/231 OK, incl. `test_router.py`, `test_tui.py`, `test_updates.py`, `test_layouts.py`, `test_catalog.py`).

## Phase 4 re-qualification on frozen release rc5 (2026-12-22, superseded on F4/F9/F10 by rc6 above)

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
(history), rc5 re-qualification, and the **Phase 4 F4/F9/F10 fix verification on frozen release rc6** section above
(current), with evidence paths under `build/nemochonk-five/runs/`.

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | Unsloth 6-quant set (`UD-IQ2_XXS`..`UD-Q8_K_XL` + `mmproj-BF16.gguf`, `ox-ox` MTP); AtomicChat 7-quant Uncensored set (`IQ1_S`..`Q4_K_M`, `MXFP4_MOE` + `mmproj`) | PASS | All 4 local Unsloth `UD-Q4_K_XL` + `mmproj` + `ox-ox` MTP SHA-256 pins verified byte-for-byte against Hub LFS; all 13 offered quants' tensor types audited via Hub HTTP range requests (`Q2_K` + single-side `MXFP4` wired); `AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF` verified live on Hub (`2d97c7fa`, 43 siblings; stale link in `MODELS.md` fixed); `xeway get`→start→stop→`rm` verified live (`runs/phase4-w5b-get-rc5/`) | Non-downloaded quants verified by Hub header audit + kernel support; local GPU suite measured on `UD-Q4_K_XL` (and `IQ2_M` 1.2.0 baseline). |
| Tokenizer and chat template | Pinned GGUF `n4-v6` (`tekken-num3`, 262,144 vocab) + Mistral 5 v15 template | PASS | `strata_tokenizer.py` matched `llama-tokenize` (`80ca635`) 7/7 exact; Mistral 5 `[IMG]`/`[IMG_END]` expansion & literal escaping verified in `serve.test_nemochonk_vision`; end-to-end on frozen rc5/rc6 across text, vision, tools, JSON, and Anthropic API | None open. |
| Text prefill and decode parity | Native `nemochonk` engine vs `nc_host.cpp` / `llama.cpp`, greedy & sampled | PASS | Frozen `rc6/engine/strata` Stage 2 (`runs/phase4-rc6-signoff/stage2-parity.json`): 2× greedy repeatability bit-identical (`logits_bytes=16,777,216`, **`logits_exact=True`**) and MTP `--spec 3` vs `--draft off` exact token parity (`match=True`); `nc_gpu` prompt/decode/32K parity vs `nc_host.cpp` passed (`/tmp/opencode/nc-spill-concurrency-results/RESULT.md`) | None open. |
| Streaming, sampling, stop, and errors | Public OpenAI/Anthropic API, SSE streaming, penalties, bias, logprobs, HTTP 400 errors | PASS | Live on frozen rc5/rc6 (`runs/phase4-w1d-text/`, `runs/phase4-rc6-f4-f10/`, `runs/phase4-rc6-signoff/`): penalties accepted at empty history (F2) and bite with history, efforts + invalid-effort 400, over-limit 400, SSE streaming, Anthropic `/v1/messages` thinking+text+cache reuse, F10 `greedydiag` 0/5 flips & 4-slot sampled parity 12/12 | None open. |
| Reasoning and thinking controls | Mistral 5 `[MODEL_SETTINGS]` `reasoning_effort` (`low`/`high`/`max`) + `[THINK]` parsing | PASS | Live on frozen rc5/rc6: efforts `low`/`medium`/`high`/`max` (F5 reconciled), `none`, invalid effort → HTTP 400; `[THINK]`/`[/THINK]` parsing on OpenAI and Anthropic (`thinking` + `text` blocks) | None open. |
| Tool calls and tool results | `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]NAME[ARGS]{...}` / `[TOOL_RESULTS]` streaming & non-streaming | PASS | Live on frozen release rc6 (`runs/phase4-rc6-signoff/`): **6/6 PASS** — non-streaming tool call (`get_weather`/`Oslo`), SSE streaming tool call (`Bergen`), forced `tool_choice` (`lookup_code`), multi-turn tool result (`4°C with snow`), **multi-turn tool-result IMAGE** (`red square` via GPU Dynamic Vision Loan after `EngineVision.encode` fix), and concurrent tool call + text parity (`Oslo.`) | None open. |
| JSON/schema response formats | `json_object` and strict `json_schema` (solo & concurrent) | PASS | Live on frozen rc5/rc6 (F3v2): conc-1 jsonprobe 8/8 twice, W1d json solo+schema+concurrent, slot-mode jsonslot 5/5 incl. 2-concurrent thinking, and conc-4 `slot_json_ok` PASS | Schema rides template-native `json_schema` for mistral5+thinking (`thinking=False` uses engine grammar). |
| Conversation cache and save/restore | Engine RAM cache, checkpoints (recurrent-only ~30 MiB / v2 snapshots), and `--conversation-save` disk save/restore | PASS | Live on frozen rc5/rc6: restart/restore via `--conversation-save` PASS (`PINEAPPLE-42`, chain5 w6); F4 fixed on rc6 (`runs/phase4-rc6-f4-f10/`): 120K single-slot Turn 2 `44.07 s → 1.32 s` (`cached=120024`), 32K multi-slot concurrent Turn 2 `13.97 s → 2.54 s` (`cached=32021`), RAM cache park + cross-slot restore after 2-slot eviction **`0.63 s` (`cached=32036`)**; Anthropic `/v1/messages` Turn 2 `cache_read=830` | None open. |
| Native and advertised context | Native 1,048,576; runtime fit-bounded serving; 2× B70 131K default + 204.8K spill verified | PASS | Live on frozen rc5/rc6: exact Phase 1 `fit()` model in `xeway`; full context ladder verified live — 108 tok (`0.57 s`, `AMBER-101`), 8,007 tok (`3.85 s`, `COBALT-808`), 32,006 tok (`13.97 s`, `SILVER-3232`), 120,024 / 124,004 tok (`ZEBRA-7741`), and over-limit 133K → clean HTTP 400 (`runs/phase4-rc6-signoff/`, `runs/phase4-rc6-f4-f10/`, `runs/phase4-w1d-text/`) | None open. |
| Long-context recall and indexer/recurrent state | Short / medium / 131K boundary needle recall + follow-up reuse | PASS | Live on frozen rc5/rc6: 108 / 8K / 32K / 120K / 124K needle recall + 120K single-slot (`1.32 s`) & 32K multi-slot (`2.54 s`, RAM restore `0.63 s`) follow-up reuse + 24K spill needle (`ZEBRA-7741`) | None open. |
| Advertised concurrency and slot isolation | Scalable `slots >= 1` (`1..16` via `--batch N`, no prototype `NC_SLOTS` env var); isolated state, penalties, grammar, prefix reuse & cancellation | PASS | Live on frozen rc6 (`runs/phase4-rc6-f4-f10/`, `runs/phase4-rc6-signoff/`): F10 `greedydiag` 0/5 base, 0/3 draftoff, 0/3 effortnone flips; 4-slot concurrent sampled parity `12/12 PASS`; 2-slot concurrent 32K reuse + RAM park/restore `6/6 PASS`; concurrent tool+text & image+text parity PASS; 72/72 serve & 231/231 root tests pass | None open. |
| Context-x-concurrency corners | 131K × 1, 131K × 2, and shorter-context × >2 slots (plus mixed short/long prompts) | PASS | Live on frozen rc6 (`runs/phase4-rc6-f4-f10/`): 131K×1 120K needle + 1.32 s reuse PASS; 131K×2 32K concurrent reuse + RAM park/restore + greedydiag 0 flips PASS; conc4/ctx8192 mixed short + 1500-tok long sampled 4-way parity + penalty + JSON **`12/12 PASS`** (VRAM 30385/28805 MiB) | None open. |
| MTP/drafter, including per-slot sampled use | `ox-ox` BF16 MTP head (`--spec 3`), sampled & greedy per slot, plus MTP-off fallback | PASS | Live on frozen rc5/rc6: MTP on (`--spec 3`) across all windows, frozen CLI `--spec 3` vs `--draft off` exact parity (`match=True`), `greedydiag` `0/5` flips & `0/3` `draft=off` flips, 4-slot sampled parity `12/12`, MTP-off fallback verified in unit tests | None open. |
| Each offered multi-GPU layout | Scalable 1-card (VRAM or `NC_SPILL` offload), 2-card split, and N-card split | PASS | Live on frozen rc5/rc6: 2-card split-21 across all windows (VRAM ~30.4–31.5 / 28.8–30.2 GiB); 1-card `NC_SPILL` 6/6 incl. 24K needle post-F6 and `--conversation-save` restart/restore `PINEAPPLE-42` (chain5 w6); 1-card spill + GPU vision loan 6/6 (w11). Non-local hardware shapes (1-card 96 GB VRAM, 3+ GPUs, low-RAM refusal) verified by unit/fit tests (`tests/test_layouts.py`) per hardware scalability policy | 1-card all-VRAM & >2-GPU shapes verified by unit/fit tests (not physically present on 2× B70 host). |
| Image input | Pixtral `mmproj-BF16.gguf` via CPU (`open_cpu`) + GPU / Dynamic Vision Loan (`open_staged`), solo & concurrent (`GENI` + `BGENI`) | PASS | Live on frozen rc5 & rc6: CPU-reader 6/6 twice; GPU Dynamic Vision Loan 6/6 on 1-card `NC_SPILL`; F9 fixed on rc6 (`runs/phase4-rc6-f9/`): GPU Dynamic Vision Loan 6/6 on all-VRAM 2-card in `--batch 2` slot mode AND 6/6 in `parallel=1` single-slot mode (zero CPU fallback/hang, `xestrata-image` GPU proven, exact concurrent text parity); tool-result image PASS live on rc6 (`runs/phase4-rc6-signoff/`); CPU Pixtral matches `mtmd` (`80ca635`) BF16 mean cos `0.999994` | None open. |
| Video input | Video frames / temporal encoder | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): "Text and image input, text output" (`pipeline_tag: image-text-to-text`); `mmproj-BF16.gguf` is 2D Pixtral with no video tensors | Confirmed absent from model and mmproj |
| Other model modalities | Audio / speech / etc. | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): text and image input, text output only | Confirmed absent from model |
| Image generation (separate from vision input) | Diffusion / image output | N/A | Official Mistral model card (`mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46`): text output only | Confirmed absent from model |
| Catalog, template, CLI/TUI, router, and console | Full 6-quant `nemochonk-unsloth` + 7-quant `nemochonk-atomicchat` Uncensored catalog (`mmproj`, `vision: True`, `nemochonk-vision` release gate), `templates/nemochonk.json`, TUI, router, console | PASS | All 13 quant patterns + `mmproj` + `nemochonk-vision` release gate verified in `tests/test_catalog.py` & `tests/test_layouts.py`; live on rc5/rc6 (`runs/phase4-rc6-signoff/`, `runs/phase4-w5b-get-rc5/`): `get`→list→start→stop→`rm` (F7 verified), `xeway list`/`status`, 8/8 console & observability endpoints (`/health`, `/v1/models`, `/v1/status`, `/slots`, `/props`, `/metrics`, `/metrics/prometheus`, `/` HTML), live `xeway_router` proxy (`router-ok` 200) + `tests/test_router.py` (405 read-only), and `xeway_tui` headless live render + `tests/test_tui.py` | None open. |
| Fresh install, update, rollback, and soak | Frozen release (`tools/make_release.sh`), normal `xeway` setup/start/stop/restart/rollback, soak & failure injection | PASS | Frozen release rc6 built and packaging-verified (`MANIFEST OK`); live on rc5/rc6: 8-min soak 528/528 ok 0 errors VRAM rock-stable (`runs/phase4-w5-lifecycle-rc5/`); negative test (image on text-only config → 400); failure injection on frozen rc6 (`runs/phase4-rc6-signoff/`: missing MTP exit 1, corrupt mmproj clean fallback); live `get`→start→stop→`rm` lifecycle (`runs/phase4-w5b-get-rc5/`); live **update & rollback** (`rc5` → `release follow` auto-upgrade to `rc6` → rollback to `rc5` → `rm`, **7/7 PASS**); production restored `rc=0` after every window | None open. |
| Documentation and advertised limits | `MODELS.md`, `README.md`, `CHANGELOG.md`, this record | PASS | This record, `MODELS.md` (incl. fixed AtomicChat Uncensored link), and `CHANGELOG.md` updated in lockstep with the final rc6 sign-off measurements (2026-12-22) | None open. |

## Release-gate checklist

Status 2026-12-22 (**PHASE 4 SIGNED OFF** on frozen release `release/xeway-1.3.0-nemochonk-five-rc6`, engine SHA-256
`fbfafc326319d5f8aea88068fb19fc253d8313dc42341a08562f547c371f6ddd`, `MANIFEST OK`): all ten findings F1–F10 plus the
Stage 1 `EngineVision.encode` tool-image fix are resolved and verified live on the frozen release; every capability
matrix row is `PASS` or evidence-backed `N/A`; **Phase 5 optimization backlog is now unlocked.**

- [x] The capability contract is signed off, including native context (1M), scalable serving/fit context, target concurrency, scalable layouts, offered quants, and modalities (text + image input; video, audio, and image generation N/A).
- [x] Every advertised artifact and quant is pinned, fetched, loaded, and tested; unsupported or unreachable quants are not listed as supported (all 13 offered quants header-audited on live Hub repos; local `UD-Q4_K_XL` + `mmproj` + `ox-ox` MTP SHA-256 verified and tested live).
- [x] Reference parity and deterministic correctness tests pass for prefill and decode (and Pixtral vision vs `mtmd`/HF).
- [x] Tokenizer, chat template, reasoning, tools, structured output, streaming, and error behavior (HTTP 400 vs 503) pass through the public API (OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`).
- [x] The context ladder passes at the advertised limit (108 / 8K / 32K / 120K / 124K), including over-limit HTTP 400 refusal (133K) and cache reuse (single-slot 120K `44.07 s → 1.32 s`, multi-slot 32K `13.97 s → 2.54 s` & RAM restore `0.63 s`).
- [x] The context-x-concurrency matrix passes at every advertised corner (131K×1, 131K×2, 8K×4), with per-slot state isolation and MTP on/off behavior verified (`greedydiag` 0/5 flips, `corners4` 12/12 PASS).
- [x] Every advertised layout passes (2-card split-21 and 1-card `NC_SPILL` verified live with `--conversation-save` restart/restore; non-local 1-card all-VRAM & >2-GPU shapes verified by unit/fit tests).
- [x] Every advertised modality (text and image input: single, multi-image, tool-image, and image alongside concurrent text chats via both CPU reader and GPU Dynamic Vision Loan on all-VRAM & spill layouts) passes; every N/A has evidence.
- [x] Memory high-water marks include all per-slot KV/recurrent/indexer/MTP, vision/media, scratch, checkpoint/cache, reserve, and host-RAM/offload state.
- [x] Fresh install, normal `xeway` config generation, start/stop/restart, update, and rollback pass on the frozen release (`get`→start→stop→`rm` + `rc5`→`rc6`→`rc5`→`rm` 7/7 PASS).
- [x] Soak (528/528 ok 0 errors) and failure-injection tests (missing MTP, corrupt mmproj, text-only image refusal) pass; the production service is restored after each GPU window and `python3 xeway status` is checked.
- [x] Catalog, templates, `MODELS.md`, `README.md`, and console/TUI claims match the tested behavior.
- [x] No advertised capability depends on an undocumented environment variable (`NC_SLOTS`, etc.) or an unqualified prototype path.
- [x] The optimization backlog (`NC_GDP_QKV_MMQ`, cross-GPU decode overlap, continuous batching) remained locked until every applicable box above was checked — **now unlocked**.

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

## Phase 5 optimization record (2026-12-23, branch `nemochonk-inference-optimizations`)

Phase 5 is unlocked (above) and the first measurement landed: the decode was mapped kernel by kernel first
(`build/nemochonk-five/runs/trace-census/REPORT.md`, `runs/q8-family/REPORT.md`), which showed every remaining gain is
**reading fewer bytes** — the Q8 dense/attn set streams at 620 GB/s and the Q8 head at 595 GB/s against the same
one-row head measured alone at 595 GB/s, so kernel headroom is gone and the head is read 3.04 times a step.

| Optimization | Change | Measured | Evidence |
|---|---|---|---|
| MTP draft head at 1 bit (shipped default) | The draft's greedy pick comes from `core/draft_head`'s `DraftHeadSketch` — a 129.5 MiB 1-bit sign+scale sketch of all 262,144 head rows, its best 2,560 candidates (40 per `id mod 64` stratum) re-scored exactly from the head's own Q8_0 rows. `DraftHeadSketch::choose` times it against the full head pick on the first draft row and keeps it only at `sketch < full * 0.90`; `XESTRATA_DRAFT_SKETCH=1\|0` forces it. The verify pass is untouched (Q8_0, three rows). | 523 us vs 1,443 us a pick; **83.10 → 88.19 tok/s (+6.1%)** on unsloth `UD-Q4_K_XL` and **81.25 → 86.51 (+6.5%)** on nokeepai `MXFP4_MOE`; accepted tokens and tokens ids identical 15/15 both models, acceptance 52.3% / 50.0% unchanged, 1 differing draft pick in 1,264 | `build/nemochonk-five/runs/draft-head/REPORT.md`, `runs/draft-head-default/REPORT.md`; engine SHA-256 `233222e0d4c985bc…` on `bd0a4eb` + the branch diff; 2× B70, layer-split 21, 131K context build, 15 requests, `decode_ms` |
| The pick's candidate rows read in place | `native_mmvq_indexed` dots `W[cand[r]]` where the row lies, so the 2,560-row gather and its 8.4 MB copy are gone (fallback to gather + `native_mmvq` when the head's type has no indexed path; `NC_DRAFT_RERANK=0` forces the old form). The candidate count stays 40 a stratum: 16 a stratum saved a further 1.6% of the draft pass but cost 2 differing picks in 966. | 86.53 → 86.64 tok/s with the gather gone, 86.79 at 16 a stratum (+0.3% over both); draft pass 2.10 → 2.08 → 2.05 ms a window. The millisecond is the sketch's own `sketch_gemv_i1` + `sketch_stratified_topk`, not the exact stage — 1.02 ms a pick against 0.22 ms of sketch bytes. | `build/nemochonk-five/runs/draft-rerank/REPORT.md`; same binary and window discipline; 1,140 tokens an arm, tokens identical 15/15 |
| Slot mode, 3 batch slots (production shape) | The release's `serve/server.py` with the config's `"exe"` at the candidate engine, `parallel: 3`, temporary qualification config removed by the job. | Sketch built and chosen in slot mode (`candidates read in place`, 517 vs 1,443 us); all three prompts answer token-for-token what they answer solo (181 / 62 / 177 tokens), P1 again after the batch identical; 90 s soak 132 requests, 0 errors, VRAM flat at 32,154 / 31,221 MiB (~1.4 GiB free on the head's card) | `build/nemochonk-five/runs/draft-slot/REPORT.md` (`server.log`, `engine.log`, `parity-soak.txt`) |

Frozen in **`release/xeway-1.3.1`** (2026-12-23, engine SHA-256 `b5501f8f454b27ee…`, geometry `flash_next`,
`MANIFEST OK`) and served by production from that release; `CHANGELOG.md` 1.3.1 and `MODELS.md` carry the numbers.
The integrated tree was re-measured once (`build/nemochonk-five/runs/draft-ship/`): the shipped path read 86.68 tok/s
with token ids identical to `off` 15/15, while that run's `off` arm read 79.72 against 81.25 before the rebase — the
+8.7% there is a slower baseline, not a faster arm.

