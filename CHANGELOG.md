# Changelog

Notable changes to XeWay by release. Measured numbers apply to the setup named on each line; see
[MODELS.md](MODELS.md) for full benchmark tables and hardware details.

## Unreleased — XeWay 2.0 preparation (2026-12-28)

### Qwen3.8-Flash-Next XeWay Native AutoRound INT4/INT3/INT2 (staged, private)

- **GGUF-free native pack pipeline:** `tools/autoround_qwen4_native.py` / `tools/autoround_qwen4_pack.py` read Intel's
  `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (rev `4c67bf68…`) own GPTQ g128 experts + BF16 dense/PLE/vision, write
  `AutoRound4` experts (no requantization), Q8_0 dense/head and Q8_0 PLE from the same checkpoint, native `mtp-rt` and
  `vision.safetensors`; INT3/INT2 tiers derive from the same checkpoint's own INT4 experts. No other model's weights or
  PLE table are used.
- **Tokenizer fix:** `make_tokenizer` promotes template protocol literals marked `special=false` (`<think>`, `</think>`,
  `<tool_call>`, `<tool_response>` and closing tags) to CONTROL tokens so prompts use the checkpoint's own token IDs
  instead of splitting them into byte pieces.
- **Matched TUI wiring:** one XeWay Native entry per family (`qwen38-flash-next-autoround-native`: family
  Qwen3.8-Flash-Next, model XeWay Native, quants INT4 INT3 INT2) with private prebuilt pack download and token auth.
  Staged commits: INT4 `92f3c3ac8934a16d3faad9a24d60e38f7017e832` 127,149,168,097 B; INT3
  `be01cd8ef0ddfdac92d460b3342557529f1e8be1` 113,937,110,727 B; INT2 `903266cbd555e5ac6c3c3b2b5ad2dc55b57a40d9`
  98,837,616,321 B.  Qwen4 INT4/INT3/INT2 staged repos are wired prebuilt too (`XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` rev `64a617d1…`,
  INT3 rev `ebbc2d03…`, INT2 rev `ed71770a…`).
- **Qualification evidence (one B70 xe0, local SSD, 32K, dev engine `xe0.2.23-3`):** INT4 basic 5/5, INT3/INT2 basic
  5/5 each and expert gate bytes exact; matched bench (parallel 2, prefill 4096, resident 52 GiB) native **38.2 c=1 /
  40.9 c=2 tok/s** vs Unsloth `UD-Q4_K_XL` **29.6 / 30.5**; fixed quality probe **19/24 vs baseline 20/24** (q11
  baseline timed out at 1200 s, counted not answered).  Evidence
  `/home/webadmin/model-staging/autoround/qwen38-flash-next-w4a16-xeway/`; details
  [`docs/QWEN38_AUTOROUND_NATIVE.md`](docs/QWEN38_AUTOROUND_NATIVE.md).
- **Baseline MTP helper:** `engine/tools/mtp_rt_gguf.py` now accepts Unsloth MTP GGUF separate `hc_<g>_down.weight` /
  `hc_<g>_inject.weight` tensors.

### DeepSeek-V4.1-Flash-1214 XeWay Native pack (`xeway-native-plain-v1`, converter/catalog first)

- **Native converter:** `tools/deepseek41_native.py` builds a GGUF-free pack from
  `intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` (rev `e54d252f…`): lossless `kNativeMxfp4` regroup of the
  checkpoint's own 40×384 MXFP4 experts, derived `AutoRound4`/`AutoRound3`/`AutoRound2` tiers from the base pack
  (`--from-pack`, no source required), Q8_0 dense/head, BF16 embedding, Engram tables as the new `MXFP8Rows`
  row type, `joyai-llm` tokenizer export and computed Engram token map. Streams source shards
  (`--stream-shards --delete-shards`) so the 510 GB source and ~500 GB pack need not coexist.
- **Native engine loading:** `WeightSource`/`XewayMetaView` route `deepseek41` packs through
  `read_model_spec`/`read_deepseek41` and the plain loader; `MXFP8Rows` (`0x5853000B`, E8M0 scale + 32 E4M3
  codes per 32 values) is registered in the GGUF type geometry, native tensor store and CPU row decoder.
- **Catalog/TUI:** one XeWay Native family entry (`ds41-autoround-native`) with MXFP4/INT4/INT3/INT2 tiles,
  `spill_experts` dense/expert split in `model_need()`, streaming local build/derived-tier fetch path, and
  `tests/test_deepseek41_native.py` synthetic conversion/exactness/streaming tests. Real checkpoint staging and
  GPU qualification are pending; text trunk only (vision/DSpark absent).
  Details: [`docs/DEEPSEEK41_NATIVE_PACK.md`](docs/DEEPSEEK41_NATIVE_PACK.md).

## 1.4.0 — 2026-12-23

### DeepSeek-V4.1-Flash-1214 support (text, 1M context, 1..N cards)

- **Three families, 19 sizes:** `ds41-unsloth` (11 sizes, 233-699 GB), `ds41-gsq` (ISTA-DASLab, 2 of its 3 GSQ-RCO
  builds plus the 110.6 GB Engram file) and `ds41-atomic` (AtomicChat Uncensored, 6 sizes). Gated on `BUILDINFO`
  `deepseek41`, which `tools/make_release.sh` now detects from the engine's DS4.1 runner.
- **A fit for a model larger than VRAM and RAM by design:** the dense path (5.7-15.7 GiB) and the KV (6,400 B/token)
  must be in VRAM; the 60-289 GiB of routed experts are counted against the VRAM tier's free room plus RAM, and what
  neither holds is read from the file (`--mmap-experts`), which runs, slower. Every size fits one 32 GB card at 1M x 1;
  `xeway sizes ds41` shows each size's dense/expert split and the experts that land on the SSD.
- **Measured, not guessed:** the dense/Engram/expert split of every size comes from the GGUFs' own tensor tables
  (`tools/ds41_gguf_split.py`, HTTP range reads, no weights), and reproduces each shard's size to the byte.
- **Written configs** are the plain runner: `--native <first shard> --max-context 131072 --mmap-experts --expert-cache
  auto --spec 0`, the model card's sampling (temperature 1.0, top_p 1.0), 1..N cards through the settings. The ISTA
  builds add `--engram-gguf <the downloaded Engram file>`, and only against a release whose `BUILDINFO` lists
  `deepseek41-engram` (`tools/make_release.sh` detects it from the engine's `--engram-gguf`); an older release writes
  no config rather than one its engine would ignore.
- **Engine gaps recorded, not hidden** (`docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md`): pictures are left out of the
  `--vision` allowlist, no `--draft` value takes the DSpark file, and the block has one set of state, so one chat at a
  time. Both engine gaps (`E1`, `E2`) are closed in the engine source — `--engram-gguf` for the separate Engram table,
  and `Q1_0`'s geometry, host row dot, FP16 dequant route and grouped gate/up and down decode for `IQ1_S`'s experts —
  and `E1`'s device code is now built and parity-run here (icpx 2026.2 with the CMake-fetched llama.cpp `3cf03257f`):
  at the default 2560/640 and at DS4.1's own 5120/2304 the GPU's `Q1_0` dequantizer matches ggml's
  `dequantize_row_q1_0` bit for bit (0 of 11,796,480 values differ at the wide shape) and the grouped kernel sits
  inside the harness's tolerance of the float reference against `ggml_vec_dot_q1_0_q8_0`, 0 failures, with both pairs
  registered in CTest. On ISTA's own weights it passes too: shard 2 of the `IQ1_S` backbone is the one shard of the
  five with complete `Q1_0` expert triples, and its layers 0-3 run with 0 failures, as does `ds41_parity` (the DS4.1
  attention and cache kernels) in both forms. `IQ1_S` is still unlisted by decision rather than for an engine reason:
  it waited for a whole-model run here (103.83 GB backbone plus the 110.6 GB Engram file, then a GPU window), and that
  run happened on 2026-12-24: the set loaded and generated its 24 tokens, so listing it now waits on the catalog's
  per-tier gate (`config_needs` is one string per family) and on the owner's call. The run found three defects the
  parity runs could not: the Engram part was validated as a whole model (`GgufModel::part()` reads a part now),
  `dequant_f16` routed every i-quant but `IQ1_S`'s type 19 to `iq_kernels` (`iq_only` lists it now), and `load_ds41`
  sized four of the eleven window-slot vectors `stage_forward` checks, so the first one-row window refused to run
  (`init_exec_slots()` sizes them all now). The `IQ2_XXS` set (300.5 GB) has somewhere to land on this rig now — a
  2.2 TB staging share at `/home/webadmin/model-staging` — so what is left there is the download and a window.
- **Evidence:** the artifact and fit figures plus 10 catalog tests (`tests/test_catalog.py:DeepSeek41`). The one 1214
  build run here is that `IQ1_S` set (214.4 GB): 4.06 s for a five-token prompt and 7.24 s for 24 greedy tokens on two
  B70 with the experts read from the SSD, the text in the record; the other sizes have not been run. Host suite: 249
  tests pass.

## 1.3.0 — 2026-12-21

### Muse Glimmer 1.5 (30B) multimodal support

- **Full multimodal stack (text, images, and video):** added `muse-glimmer` architecture support (`glimmer-unsloth`,
  Unsloth `UD-Q4_K_XL`, pinned revision `3fd47b689ebdc2e160b537717cae869a85e1811a`), gated on `BUILDINFO` features
  `glimmer` and `glimmer-dflash` (auto-detected by `tools/make_release.sh`).
- **Vision and paired-frame video:** complete 50-layer ViT encoder with host FP32 reference (`open_cpu`, HF parity
  allclose), GPU sidecar (`xestrata-vision --gpu`, `cos = 0.999984` image / `0.999997` video), and in-engine Dynamic
  Vision Loan (`--vision dynamic`, bit-exact with direct GPU, 0 idle vision VRAM). Supports images, temporal-pair video
  (`ENCV` / `ENCVM` via `video_frames.py`), and interleaved `[video, image]` requests with exact left-to-right embedding
  order.
- **DFlash2 speculative decoding:** `dflash2_fetch.py` / `dflash2_pack.py` convert `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  to `muse-glimmer-1.5-dflash.q4_0.pack` (1,709,249,536 bytes, 1,753 MiB VRAM) and configure `--draft dflash2 --draft-model`.
  100% greedy match vs base; 36–48 tok/s greedy/sampled (up to 2.4× over 31–35 tok/s base) on single-GPU `parallel=1`.
- **APIs, long context, and layouts:** ATEM chat dialect (`glimmer_dialect.py`), SSE streaming, `reasoning_effort`
  (`low`/`medium`/`high`/`xhigh`), streaming & multi-turn tool calls, `json_object` and strict `json_schema` response
  formats, 2-slot `--batch 2`, 2-card `--layer-split 26`, cold-restart `--conversation-save` disk cache restore (99.5%
  hit on reload), and 131K `--kv int8` context with exact needle recall at 19.6K, 77.1K, and 125.5K tokens
  (1,370–1,510 tok/s prefill) plus HTTP 400 refusal over 131K.
- **Long-context fixes caught during qualification:** prevented Glimmer prefill from bypassing `post_attention_norm` on
  `T >= kLlmW8a8Rows` (`plain_prompt.cpp`), and routed windowed prompt attention (`window > 0`) through XeStrata's
  `flash_pools` instead of oneDNN SDPA (`prompt_attn.cpp`) while keeping oneDNN SDPA for full-attention layers.
- **Qualification record:** full evidence and signed-off release gate in
  [`docs/MUSE_GLIMMER_1_5_IMPLEMENTATION.md`](docs/MUSE_GLIMMER_1_5_IMPLEMENTATION.md).

### NemoChonk Nano (95B A7B) speedups, multi-slot concurrency, and host-RAM spill

- **Default-on decode and prefill speedups (exact token and finish parity on 2× Arc Pro B70, `UD-Q4_K_XL`, `--layer-split 21`, `--spec 3`):**
  - Contiguous-chunk indexer top-k selection replacing 256-cell steps (`NC_TOPK_OLD=1` keeps old path): **+5.4%** decode
    at ~88K context (112.12 → 118.17 tok/s), **+2.1%** at ~32K.
  - Lazy MTP (`NC_MTP_LAZY_STREAK=1`, off via `NC_MTP_LAZY=0`), draft-only indexer selection reuse
    (`NC_MTP_SEL_REUSE=0` disables), and prompt GDP pair scan (`NC_SCAN_SHARE=0` disables): 15-request w9 suite decode
    **86.21 → 90.67 tok/s** (+5.17%), prompt **4,839 → 4,900 tok/s** (+1.26%).
  - Small-T lightning indexer kernel (`T <= 8`, 4× less DRAM traffic; `NC_IDX_SMALL=0` disables): decode **+12.94%** at
    100K context (48.24 → 54.48 tok/s), **+8.11%** on 20K control (118.52 → 128.12 tok/s), **+7.36%** on 28.5K doc
    (102.40 → 109.94 tok/s), and **90.73 → 92.22 tok/s** overall on w9.
  - Load-time `iq_mmq` form warmup persisted in `TuneCache` (`NC_MMQ_TUNE=0` disables, `=2` routed experts only):
    31,901-token prompt **11.025 s → 10.100 s** (chunk 2048) and **12.300 s → 10.700 s** (chunk 1024).
- **Prompt parity and draft metrics:** FP16 prompt copies are now opt-in so free-VRAM sizing cannot alter prefill
  numerics; added contiguous wide-copy calibration, copy-aware draft gating, rollback test coverage, and evaluated draft
  comparison counts (`nc_drafts_evaluated`) in `DONE` lines and server stats.
- **Two-slot concurrency, v2 snapshots, and COW checkpoints:**
  - Time-sliced multi-slot foundation (`NC_SLOTS=1|2`) across engine and server; `server.py` supplies `ckpt=0`
    automatically in nc slot mode and avoids stacking `--batch` with `NC_SLOTS>1`.
  - Versioned v2 snapshot codec (`nemochonk_snapshot.hpp`) preserving sampler bits, penalty history, logit bias, allowed
    mask, and pending/draft/gate state with legacy restore compatibility.
  - Opt-in runtime COW checkpoints and retention cache (`NC_COW=1`, default off).
  - TUI and CLI picker now offer only the validated two-card layer-21 split (refusing one-card hosts and invalid writes
    before touching configs), remove the hard-coded catalog context/concurrency caps in favor of per-machine fit checks
    and `NC_SLOTS` (1 or 2), wire `NC_SLOTS=2` on concurrency 2, and refuse `--conversation-save` / `--prefix-cache` in
    2-slot mode.
- **Opt-in host-RAM expert spill (`NC_SPILL=1`, default off):** places routed expert blobs in pinned host USM (44.62 GiB
  host; HTTP VRAM at 131K drops from ~30–31.5 GiB to ~7.1–7.2 GiB per card; 32K prefill 10.11 s → 299.60 s).

### Web console

- **Request-flow board:** visualises a request moving from prompt speed through each card (side by side in tensor layout)
  to decode speed, with animated traces during active work and per-card PCIe lane indicators.
- **Overview landing page:** opens on summary tiles for Requests, Slots, Totals, Hardware (with 2-minute power history),
  Log, and About; sections are numbered 1–7 with keyboard shortcuts.
- **Live expert and layer heat grids:** true-black theme with blue accents; shows resident expert heat grids (grouped on
  tensor cards via an atomic per-run `.live` FREQ sidecar polled every second, flashing active groups during requests)
  and per-layer heat grids for whole-layer models such as NemoChonk.
- **Whole-layer models show their experts too:** NemoChonk counts every routed (layer, expert) on the device
  (`--expert-usage PATH`, a FREQ histogram rewritten at most once a second), and each card's routed experts are drawn
  as the same grouped heat grid, flashing the groups a request used. A flash follows the busiest groups first: each
  card's busiest tenth lights, once past a tenth of its hottest group's new use, and its brightness and duration grow
  with that share. Every expert and layer grid is exactly five rows; more cells become columns.
- **Error display fix:** refused requests show their error message instead of `[object Object]` and no longer inherit the
  next request's metrics.

### Terminal UI, CLI, and fixes

- **Setup Review step:** added step 10 of 11 (**Review**) showing every setting in one panel with speed/quality
  trade-offs marked (`⚡` faster, blue better); editing a preset opens directly on Review. Catalog model names drop the
  redundant family prefix, and TUI footer hints describe actions instead of repeating key names.
- **Vision reader attachment on first turn-on:** `xeway set ID vision ...` attaches a family's vision reader on first
  enable (covering Unsloth UD Flash-Next's `mmproj-BF16.gguf`) with restore and refusal tests.
- **Image generation on two-shape releases:** `image_engine_exe()` in `engine/setup.py` resolves `xestrata-image` from
  the release's `engine/` directory when a model's own engine folder (`engine-qwen4_35b_a3b/`, `tp2`) does not carry one,
  fixing `"the image engine is missing"` during `xeway set <model> images on`.
- **Docs and process:** added [`docs/MODEL_IMPLEMENTATION.md`](docs/MODEL_IMPLEMENTATION.md) (reusable new-model
  capability contract and release gate, linked from `AGENTS.md`), updated `README.md` for the 11-step setup and Bench
  tab, and regenerated all README screenshots (with Review capture and headless Chrome support).

### NemoChonk Phase 4 qualification fixes (2026-12-22, frozen-release `xeway-1.3.0-nemochonk-five-rc6`)

- **Vision input + all-VRAM GPU Dynamic Vision Loan (F1, F9):** allowlisted `nemochonk` in `--vision` and
  updated `tools/make_release.sh` to probe the compiled gate string. Added `NemoChonk::vision_borrow` /
  `vision_return` (free-VRAM fast path plus temporary host-backed lending of stage-0 routed-expert blobs on
  all-VRAM layouts), enabled `ENC`/`ENCM`/`ENCB`/`ENCMB` in NemoChonk slot mode (`--batch >= 2`), and serialized
  `encode_images`/`encode_video_pairs` on `self.ctl` in `server.py` to prevent control-pipe desync hangs. Verified
  live on rc6 (engine SHA-256 `a08fbe15…`): GPU Dynamic Vision Loan **6/6 PASS** on all-VRAM 2-card in both
  `--batch 2` slot mode (VRAM 31458/30175 MiB, zero CPU fallback, exact concurrent text parity) and `parallel=1`
  single-slot mode (VRAM 30664/29253 MiB), plus CPU-reader 6/6 and 1-card `NC_SPILL` loan 6/6.
- **Prefix & conversation reuse across single-slot and multi-slot turns (F4):** implemented fixed ~30 MiB
  recurrent-only checkpoints (`Meta::recurrent_only`, `NemoChonk::save_recurrent` / `restore_recurrent`),
  auto-detected Mistral 5's `[INST]` turn token, saved prompt-end recurrent checkpoints in both solo `GEN` and
  multi-slot `nc_admit`, enabled RAM conversation-cache parking/cross-slot restore (`nc_restore_state_any_slot`)
  and `--conversation-save` in multi-slot mode, advertised `slot_cache=1`, and wired `slot_prompt` +
  `conv_checkpoints` in `server.py`. Verified live on rc6: 120K single-slot Turn 2 **`44.07 s → 1.32 s`**
  (`cached=120024`, 33× faster), 32K multi-slot concurrent Turn 2 **`13.97 s → 2.54 s`** (`cached=32021`), and
  RAM conversation-cache park + cross-slot restore after 2-slot eviction **`0.63 s`** (`cached=32036`, 22× faster).
- **Deterministic greedy & 4-slot sampled parity under MTP + thinking (F10):** clamped `mtp_done <= pos - 1`
  via `NemoChonk::prepare_prompt_resume()` so prior `draft()` tokens never linger in MTP cell `pos - 1`, enabled
  `OWN_SLOT_WAIT_S` in `server.py` for `nc_time_sliced`, and ran short prefix continuations (`pos > 0 && n <= 64`)
  through decode-exact slices (`<= decode_rows`). Verified live on rc6: `greedydiag` **0/5 base, 0/3 draftoff,
  0/3 effortnone flips** (was 4/5 on rc5) and 4-slot `corners4` mixed short+1500-tok sampled parity **12/12 PASS**
  (previously failed on rc2/rc5).
- **Penalties accepted (F2):** `penalty_last_n` at empty generated history clamped to 0 instead of throwing;
  verified live (HTTP 200 at empty history; penalties change output with history; `slot_penalty_ok` PASS at conc 4).
- **Structured output with thinking on (F3):** for mistral5+thinking the schema rides the template's native
  `json_schema` kwarg into `[MODEL_SETTINGS]` (validated server-side) while `thinking=False` retains the plain
  engine grammar; verified live across conc-1 (8/8), slot-mode solo + 2-concurrent (5/5), and conc-4.
- **Spill prefill watchdog stall fixed (F6):** `NemoChonk::forward` and pipelined stage threads emit progress
  beats per chunk; 1-card `NC_SPILL` 24k-token needle with default 60 s watchdog + MTP on passes 6/6, and
  restart/restore via `--conversation-save` is verified.
- **CLI fixes (F7/F8):** `xeway rm` removes the `<id>.totals.json` sidecar (verified live); `xeway get` warns
  when the generated config id is a running server's id.
- **Tool-result images with Dynamic Vision Loan (`EngineVision.encode`):** fixed `EngineVision` inheriting
  `Vision.encode()` (which expected a started sidecar subprocess), so tool-returned images now encode through the
  in-engine GPU loan path cleanly and fall back to CPU sidecar when needed.
- **Phase 4 sign-off complete on rc6:** live tools (non-streaming, SSE streaming, forced `tool_choice`, multi-turn
  tool result, tool-result image, concurrent tool+text parity 6/6), Anthropic `/v1/messages` + cache reuse, full
  context ladder (108 / 8K / 32K / 120K / 124K / 133K-400), console/metrics/status/router/TUI, frozen CLI greedy
  repeatability (`logits_exact=True`) + MTP-vs-no-MTP parity + missing/corrupt auxiliary file refusal, and live
  `rc5 → rc6 → rc5 → rm` update/rollback lifecycle (7/7) all passed. Full evidence and signed-off release gate in
  [`docs/NEMOCHONK_IMPLEMENTATION.md`](docs/NEMOCHONK_IMPLEMENTATION.md); production restored `rc=0` after every
  window.

---

### Qwen3.8-Flash-Next qualification record (2026-12-22, release `xeway-1.3.0`)

- **Living record:** [`docs/QWEN38_FLASH_NEXT_IMPLEMENTATION.md`](docs/QWEN38_FLASH_NEXT_IMPLEMENTATION.md) now carries
  the contract, artifact pins for all 30 offered quant groups (first-shard GGUF headers audited: `qwen4exp`,
  262,144 context, 48 layers, 512 experts), and the first release-1.3.0 runs for this family.
- **Core (Unsloth `UD-IQ4_XS`, 2 cards, `--max-context 131072`, `--batch 4`):** 20/20 checks pass — streaming, tools,
  strict JSON schema, `reasoning_effort` on/off, Anthropic `/v1/messages`, exact needle recall at 7,917 / 31,437 /
  117,677 prompt tokens, HTTP 400 over-limit refusal, 117,687-token prefix reuse (96.19 s → 0.51 s), two 94K chats and
  four 24K chats at once, cancel-then-serve.
- **Images and video:** 6/6 checks pass — one image, two images in order, an image beside a text chat, and a 3-frame
  `video_url` clip through the CPU picture reader.
- **One card (Swift 1.5 `IQ3_XXS`, xe0 only, 131072):** 14/14 in the corrected run — the API surface, exact recall at
  117,677 tokens, a 58,887-token prefix reuse (121.6 s → 0.46 s) and the soak (100/100, p50 0.775 s). The earlier
  `FAIL` was the harness: its first request used the thinking template and the follow-up did not, so the prefix
  differed at token 0 (F13, withdrawn as an engine fault).
- **262,144 native context:** 7/7 at the limit with one chat, including an exact needle from a **245,077-token** prompt
  (VRAM 24.92 / 30.63 GiB). The 24-question quality gate scores **20/24** (20–22 is the 2026-12-12 baseline) and a
  40-call tool probe passes **40/40**; the same gate on one-card Swift scores **19/24**.
- **The two unrun families:** `xeway get` installed DavidAU `IQ3_S` and ISTA-DASLab `Q2_0`; each serves 8/8 smoke
  checks at 32,768 context (text, streaming, tools, strict JSON schema, 30,459-token needle).
- **Finding F10 (fixed):** `--expert-cache auto` reserved nothing for a batched prompt path. The cache sizing now
  treats `--batch` as non-borrowing, reserves the chunk buffers (`+789 MiB` at `--prefill 2048`) and the 4-slot 128K
  start reaches ready; the fix ships with the next engine release (1.3.0 keeps the explicit-cache workaround).
- **Reference and catalog:** the `native_*` reference revision (llama.cpp `3cf03257`) is recorded in `engine/docs/XE.md`
  (F1), and DavidAU's unrun `UD-IQ4_XS` is explicitly not offered (F12).
- **Catalog fix:** `huihui-unsloth` is no longer advertised as text-only; its repository ships
  `mmproj-Qwen3.8-Flash-Next-BF16.gguf`. `MODELS.md` records the qualified Unsloth vision/video run and the measured
  quality/tool gate.

## 1.2.0 — 2026-12-18

- **NemoChonk Nano 95B A7B (Mistral 5 Nano):** AtomicChat and Unsloth GGUFs with MTP drafts, MXFP4 experts, tool calls,
  and reasoning (~98 tok/s sampled on two 32 GB Arc Pro B70 cards at 131K context).
- **Read-only web console:** replaced the old web chat/settings/bench UI with a read-only console (speed, expert
  placement, requests, slots, hardware, totals, engine log, in nine languages). The router's `/settings` and `/bench`
  pages and `xeway bench lan` were removed; settings and benchmarks live in the TUI and `xeway` CLI.
- **Engine merge:** merged upstream XeStrata `xe0.2.23-3`; kept `--coupled-draft` opt-in.
