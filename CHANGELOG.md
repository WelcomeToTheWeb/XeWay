# Changelog

Notable changes to XeWay by release. Measured numbers apply to the setup named on each line; see
[MODELS.md](MODELS.md) for full benchmark tables and hardware details.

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

---

## 1.2.0 — 2026-12-18

- **NemoChonk Nano 95B A7B (Mistral 5 Nano):** AtomicChat and Unsloth GGUFs with MTP drafts, MXFP4 experts, tool calls,
  and reasoning (~98 tok/s sampled on two 32 GB Arc Pro B70 cards at 131K context).
- **Read-only web console:** replaced the old web chat/settings/bench UI with a read-only console (speed, expert
  placement, requests, slots, hardware, totals, engine log, in nine languages). The router's `/settings` and `/bench`
  pages and `xeway bench lan` were removed; settings and benchmarks live in the TUI and `xeway` CLI.
- **Engine merge:** merged upstream XeStrata `xe0.2.23-3`; kept `--coupled-draft` opt-in.
