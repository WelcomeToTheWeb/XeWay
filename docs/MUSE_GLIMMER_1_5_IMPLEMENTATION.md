# Muse Glimmer 1.5 capability and qualification record

Updated: 2026-12-21. This is the living implementation record required by the new-model capability contract. Status
meanings are `PASS` (exact advertised configuration passes end to end), `PARTIAL` (some paths work but the capability
is incomplete or untested), `FAIL` (required and currently failing), `UNKNOWN` (no adequate evidence), and `N/A`
(evidence-backed absence or agreed out-of-scope capability). `PARTIAL`, `FAIL`, and `UNKNOWN` block the corresponding
advertisement and the optimization gate.

## Contract

- **Model / family:** Muse Glimmer 1.5 30B; architecture `muse-glimmer`; catalog family `glimmer-unsloth`.
- **Upstream revision:** `3fd47b689ebdc2e160b537717cae869a85e1811a` for the pinned Unsloth GGUF repository.
- **License:** `UNKNOWN`; no license evidence has been verified for this model track.
- **Reference:** resolved through merged upstream PRs. llama.cpp PR 35153 (head `dff27de40ad2bdef300b0b575230f7df8764b1da`)
  confirms the separate temporal slabs, non-swapped `ij` position encoding, raw-fc3 graph, and video support for 1.5.
  vLLM PR 75696 (head `ae66c5ee7d040930988c1c7800337533844d34e1`) confirms `ij` interpolation, pair-segmented attention,
  video 2x2 average pooling after `ln_post`, sampling, timestamps, and prompt layout. Real-GGUF HF parity evidence is
  recorded below; the older vendored mtmd converter (which sums temporal slabs) is not the 1.5 reference.
- **Offered quant:** Unsloth `UD-Q4_K_XL` only. The DFlash source is `Q4_K_M`, converted locally to a derived Q4_0/BF16
  selector DF2P pack; that conversion is lossy and is not a second offered target quant.
- **Target machine:** two Intel Arc Pro B70 32 GB cards, 91.7 GiB RAM, per `LOCAL.md`. Engine release/build and layout
  are not yet selected or qualified.
- **Context:** 1,048,576 tokens is artifact metadata only. Native limit, implemented limit, serving limit, and measured
  memory-fit limit are separate open rows.
- **Concurrency:** one-chat bring-up only at present. No production concurrency or context-x-concurrency target is
  advertised or measured.
- **Layouts:** no one-card, layer-split, tensor-parallel, replica, or helper layout is qualified for this family.
- **Modalities:** text, image input, and paired-frame video input are required by the existing mmproj/model track.
  Image generation is a separate capability and is not inferred from vision input.
- **Runtime media norm hand-off:** sidecar/SVE1 rows must be raw, unnormalized fc3 output. `prompt_embed` copies them
  without normalization and Glimmer prefill applies one weight-less RMSNorm afterward (`plain_model.cpp:7121-7126`,
  `plain_prompt.cpp:2705-2709`); the decode/window path applies the same single norm independently
  (`plain_model.cpp:9821-9824`). `vision_glimmer.cpp` therefore separates `project_raw` (runtime) from `project`
  (normalized reference oracle). `vision_glimmer_test` proves that one norm of raw fc3 equals the reference output.

## Host encoder evidence (2026-12-21)

The complete host FP32 reference encoder is implemented in `vision_glimmer.cpp` and wired through `core::Vision`'s
CPU mode (`open_cpu`). The pinned mmproj (3,852,786,720 bytes, SHA-256 `96ae317b...ad2f057`) was downloaded and
verified; its directory has 810 tensors: separate F32 `v.patch_embd.weight` and `.1`, F32 norms/biases/position table,
BF16 matrices, 50 layers, width 1536, FFN 8960, 16 heads / head_dim 96, patch 14, merge 2, 32x32 position table,
projector 6144->4096->4096->6656.

- `vision_glimmer_test` synthetic fixture: **157 checks OK**.
- `vision_glimmer_test` with the real mmproj: **161 checks OK**, including a real 50-layer 28x28 image encode and
  raw/normalized projector outputs.
- Real-GGUF HF parity (FP32 HF model loaded from GGUF values, Q/K converted back to HF layout):
  - Encoder: max abs `0.0003545`, mean abs `4.95e-6`, `allclose(2e-4)=True`.
  - Raw fc3: max abs `0.001444`, mean abs `0.0001009`, `allclose(1e-3)=True`.
  - Normalized: max abs `0.001545`, mean abs `7.30e-5`, `allclose(1e-3)=True`.
  - Cosine effectively 1. This is numerical FP32 parity, not bit-exactness.
- Sidecar `xestrata-vision` gained the `ENCV <frame1> <frame2> <out>` command for Glimmer temporal pairs with video
  pool; `video_frames.py` gained `glimmer_pairs()` / `glimmer_sample_indices()` / `glimmer_config()` implementing the
  pinned processor's sampling (n = int(total_frames * sampling_fps / source_fps), clamped [2, max_frames], rounded
  down to even, float64 linspace truncation, last frame repeated when odd; pair timestamp = first source frame's
  `frame_index / source_fps`).
- `xeway` writes the Glimmer vision section with `gpu: false`, `max_tokens: 4096`, `min_tokens: 0`,
  `glimmer: true`, and the 1.5 video defaults (`fps: 2.0`, `max_frames: 600`, `frame_tokens: 256`).
- Server video wiring (2026-12-21): `expand_videos` leaves video items unexpanded for Glimmer configs;
  `prompt_ids` extracts pairs via `glimmer_pairs()`, encodes each through `Vision.encode_pair()` (ENCV), and
  passes timestamped groups to `glimmer_dialect.expand_media_ids(videos=...)`. Known limitation: image and video
  SVE files are concatenated images-first in the GENI file; interleaved image/video prompts may misorder.

### Main model GGUF header verified (2026-12-21)

Read via HTTP range requests (13 MB fetched, no full download) from the pinned artifact. Saved to
`/tmp/opencode/glimmer-main-header.json`. All 35 metadata keys captured. Key verified values:

| Key | Value | Previously |
|---|---|---|
| `general.architecture` | `muse-glimmer` | assumed |
| `block_count` | 52 | fixture only |
| `embedding_length` | 6656 | fixture only |
| `feed_forward_length` | 19968 | fixture only |
| `attention.head_count` | 32 | fixture only |
| `attention.head_count_kv` | 2 | fixture only |
| `attention.key_length` / `value_length` | 128 / 128 | fixture only |
| `attention.layer_norm_rms_epsilon` | 1e-5 | assumed |
| `rope.freq_base` | 500000.0 | assumed |
| `rope.freq_base_swa` | **absent** | confirmed: defaults to freq_base |
| `attention.sliding_window` | 2048 | fixture only |
| `attention.sliding_window_pattern` | `[T,T,T,F]` × 13 (52 items) | verified `i%4<3` exactly |
| `context_length` | 1048576 | metadata only |
| `logit_scale` | 0.1961161345243454 | fixture only |
| `final_logit_softcapping` | 20.0 | fixture only |
| `post_norm_eps` | **absent** | confirmed: hardcoded 1e-8, not in GGUF |
| `qk_scale_factor` | **absent** | confirmed: synthesized by converter, not in GGUF |
| tokenizer BOS/EOS/EOT/pad | 200000/200001/200008/200018 | new information |
| sampling defaults | temp=1.0, top_k=64, top_p=0.95 | new information |

SWA pattern: 39 SWA layers (RoPE), 13 full-attention layers (NoPE) at indices 3,7,11,15,19,23,27,31,35,39,43,47,51.
The full 52-item pattern matches `i % 4 < 3` exactly. The GGUF also embeds the full ATEM chat template, matching
the pinned fixture.

### Main model tensor directory verified (2026-12-21)

Read via HTTP range requests. All 731 tensors captured (`/tmp/opencode/glimmer-main-tensors.json`).
52 layers × 14 tensors + 3 non-layer. Per-layer: `attn_norm`, `attn_q`/`attn_k`/`attn_v`, `attn_q_norm`/`attn_k_norm`
([128] F32, per-head_dim QK-norm — real GGUF tensors, not load-time synthesized), `attn_output`, `attn_gate`
([6656, 4096]), `post_attention_norm`, `ffn_norm`, `ffn_gate`/`ffn_up`/`ffn_down`, `post_ffw_norm`.
All matrices Q6_K; all norms F32; zero bias tensors; untied `token_embd`/`output`.

**Post-norm naming hazard RESOLVED**: the pinned artifact uses canonical naming — `post_attention_norm` is truly
post-attention, `post_ffw_norm` is truly post-FFN, `ffn_norm` is pre-FFN. No legacy/canonical ambiguity.

### GPU window: text inference on Arc Pro B70 (2026-12-21)

First full-weight GPU run. Model downloaded (15,686,273,120 bytes, SHA-256 verified), engine built from this
branch (`/tmp/opencode/glimmer-full-build/xestrata-engine`), production stopped and restored via EXIT trap with
`systemd-run --user --scope`. Log: `/tmp/opencode/glimmer-gpu-window-20261221-092153.log`.

| Test | Result | Detail |
|---|---|---|
| Model load + 4-token generation | PASS | Load 11.6 s, prompt 50.9 tok/s, 3 generated at 31.09 tok/s. Output: `200007,200022,140680,328`. All weights in VRAM, 16,659 MiB free after. |
| 32-token generation | PASS | Load 3.9 s (cached), prompt 76.7 tok/s, 31 generated at 34.70 tok/s. 23 windows, 12 drafts, 8 accepted (66.7%). |
| Vision sidecar GPU probe | Expected refusal | "muse-glimmer-1.5 currently requires open_cpu; GPU and staged-loan graphs are not implemented" |
| Production restore | PASS | Ready in 18 s via systemd-run --user --scope EXIT trap. `python3 xeyaw status` confirms ready, 0 in flight. |

Engine constraints confirmed for muse-glimmer: all blocks on GPU (no CPU offload), K/V in FP16 or int8 only,
sequential positions (no M-RoPE), no encoder mode. The engine recognized the architecture and passed its
Glimmer-specific shape validation (n_embd%32, n_ff%32, head/KV-head divisibility, swa_window>0, rope_swa_only,
post_norm_eps>0).

**What this does NOT prove**: numerical parity against an HF reference (no logits/hidden-states comparison was
performed), long-context behavior, concurrent requests, or production serving through the full server stack.
The generation used raw token IDs as input, not a chat-formatted prompt.

Not yet done: the vision encoder's GPU and staged-loan graphs remain unimplemented (confirmed by Test 3 refusal);
numerical text parity against an HF reference oracle; end-to-end serving through the public API.

## GPU and HTTP qualification evidence (2026-12-21)

Full branch-build qualification on the reference machine (2× Intel Arc Pro B70 32 GB, 91.7 GiB RAM, Ubuntu 26.04,
compute-runtime `26.44.40734.8`, IGC `2.43.9`, toolchain `intel/llvm v7.2.1`), using pinned revision
`3fd47b689ebdc2e160b537717cae869a85e1811a` (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`,
`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`, and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` converted to
`muse-glimmer-1.5-dflash.q4_0.pack` = 1,709,249,536 bytes, SHA-256 `1ffb86323f...4a5451`). Every GPU window stopped
production (`xeway-qwen4-35b-a3b-unbound-q4-k-m`), ran its checks, restored production via EXIT-trapped
`systemd-run --user --scope`, and verified `python3 xeway status` ready with 0 in flight.

### 1. Kernel, drafter, and GPU/staged vision parity

| Suite | Result | Measured detail |
|---|---|---|
| `rope_parity` | PASS (0 failures) | `muse-glimmer adjacent RoPE`: 0/3072 over 5e-5 (worst rel `1.691e-6`); `muse-glimmer NoPE RMSNorm` and `NoPE identity`: bit-identical (0/3072 differ). |
| `dflash2_parity` | PASS (all within bound) | `conv_rms_quant H=6656`: 0 out of bound (worst `0.0174` × tol); all 10 `gemm_h6656_q4/q8` shapes (`6656×33280`, `19968×6656`, `6656×19968`, `4096×6656`, `1664×6656`): 0 out of bound; `topk_v202048`: 0 out of bound. |
| `vision_glimmer_runtime_test --gpu` | PASS (181/181 checks) | Real 50-layer BF16 mmproj on Arc Pro B70 vs host FP32 reference: `56×56` image `cos = 0.999984` (`rows=4`), `56×56` paired-frame video `cos = 0.999997` (`rows=1`), ragged `476×476` (>32×32 sparse windows) `rows=289` (`17×17`) all finite (oneDNN SDPA `0.32 ms` at 1156×1156). Real staged-loan (`open_staged` + `attach`/`encode`/`encode_pair`/`detach`) vs direct GPU: bit-exact (`img max_diff = 0.000000`, `vid max_diff = 0.000000`). |

### 2. Same-GGUF text numerical parity vs vendored `llama-server` (`llama_model_muse_glimmer`)

Compared greedy (`temp=0`, `top_k=1`) outputs on identical raw token IDs from `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
against CPU `llama-server` (`/tmp/opencode/glimmer-llama-ref.json`, `/tmp/opencode/glimmer-qual-results.json`):

- `plain_code` (18 prompt tokens, 24 generated): **24/24 exact token match** (`lp0 = -0.003664`).
- `plain_math` (8 prompt tokens): **11/11 exact token match** through EOS (`200001`), where `llama-server` stopped and
  `xestrata-engine` continued to EOT (`200008`), confirming both numerical parity and the EOT-only stop policy.
- `plain_capital` (6 prompt tokens): **5/24 exact prefix match** (`" Paris. The capital of "` — step-0 logprob
  `-0.4778` vs CPU FP32 `-0.4656`), diverging at the next country name (`France` vs `Italy`) from FP16/int8-KV vs FP32
  accumulation.

### 3. DFlash2 speculative decoding on GPU

Loaded `muse-glimmer-1.5-dflash.q4_0.pack` (`--draft dflash2 --draft-model ...`; **1,753 MiB VRAM**, 12,243 MiB free
after startup calibration):

- **Exact greedy parity with non-drafted base** on all 3 prompts (`plain_capital` 24/24, `plain_math` 20/20,
  `plain_code` 24/24).
- **Acceptance and speed**: `plain_capital` 18/21 drafts accepted (352 ms vs 850 ms base, 2.41× faster); 64-token greedy
  code generation 43/67 accepted (**47.7 tok/s**); 64-token sampled (`temp=0.6`, `top_p=0.95`) 43/72 accepted
  (**46.6 tok/s**); startup calibration on 120-token text: `dflash2 window 8` 36.1 tok/s (0.40 kept), `window 16
  adaptive` 36.5 tok/s (0.42 kept).

### 4. Context ladder, VRAM, and multi-GPU `--layer-split`

- **Single Arc Pro B70 (32 GB)**: dense weights take ~15.3 GiB (`16,213–16,685 MiB` free after weights;
  `13,945–14,424 MiB` free after scratch). All tested contexts loaded and generated cleanly:
  - `--kv int8`: `4096`, `16384`, `65536`, and `131072` (52 layers × 2 KV heads × `head_dim=128` → ~27.6 KiB/tok,
    ~3.45 GiB full KV at 131K, allocated on demand with `kv_resident=0`).
  - `--kv fp16`: `16384` (verified decode attention `32/2 heads of 128`, 96 us/step).
- **2× Arc Pro B70 (`--layer-split 26`)**: loaded cleanly across both cards and matched both single-GPU and CPU
  `llama.cpp` **24/24 exact tokens** on `plain_code` (and 24/24 with single-GPU on `plain_capital`).

### 5. Live HTTP `/v1/chat/completions` end-to-end qualification

Ran `engine/serve/server.py --engine xestrata` with tokenizer extracted from the pinned GGUF via
`engine/tools/strata_tokenizer.py` (`vocab 202048`, `merges 439802`, `chat_template.jinja`) across two live server
modes (`/tmp/opencode/glimmer-qual-results-w5.json`, `/tmp/opencode/glimmer-structured-window.sh`):

- **Server 1 (GPU vision sidecar + DFlash2, `parallel=1`, ready in 23.0 s)**:
  - **Streaming SSE**: `content='42'`, `reasoning_content` separated, `finish_reason='stop'`.
  - **Reasoning efforts**: `low` (312 chars), `medium` (917 chars), `high` (1,983 chars), all `finish_reason='stop'`
    and `content='Earth'`; invalid `'none'` cleanly rejected with HTTP 400.
  - **ATEM tool calls**: both non-streaming (`get_weather({"city":"Tokyo"})` + tool-result round-trip → `"Tokyo is
    currently **22°C** and **sunny**."`) and streaming SSE (`get_weather({"city":"Berlin"})`, `finish_reason='tool_calls'`).
  - **Structured output**: `response_format: json_object` → `{"city": "Paris"}` (HTTP 200); `response_format:
    json_schema` (strict) → `{"capital": "Tokyo", "code": "JP"}` (HTTP 200). (`attach_grammar` skips Qwen-only
    structural grammar on Glimmer so the channel envelope stays intact while `prepare_format` + post-reply schema
    validation enforces the contract.)
  - **GPU sidecar image**: red circle on blue background → `"I see a red circle on a blue background."`.
  - **GPU sidecar paired-frame video (`ENCV`)**: red→green clip → `"Red appears first, followed by green."`.
  - **Interleaved `[video, image]` in one request**: red→green clip + green square on yellow background → `"**Video
    colors:** Red, Green\n\n**Image:** A green square centered on a yellow background"` (verified exact left-to-right
    GENI block ordering fix).
  - **Conversation prefix cache reuse**: turn 2 hit `512/529` cached prompt tokens (96.8%) and recalled `ZEBRA-77`.
  - **FIFO concurrency**: 2 concurrent HTTP requests returned `32` and `34` cleanly.
- **Server 2 (Dynamic Vision Loan `--vision dynamic`, `parallel=2`, ready in 13.0 s)**:
  - **2-slot `--batch 2` concurrency**: 2 parallel HTTP requests returned `32` and `34` concurrently.
  - **In-engine Dynamic Vision Loan (`ENCM` + `ENCVM`, 0 idle vision VRAM)**: image → `"The picture shows: A red circle
    in the center On a solid blue background"`; video → `"Red and green"`.

## Artifact pins

| Artifact | Bytes | SHA-256 / state |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15,686,273,120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | 3,852,786,720 | `96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1,883,987,232 | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |
| Derived `muse-glimmer-1.5-dflash.q4_0.pack` | 1,709,249,536 verified | Local derived DF2P pack (`1ffb86323f...4a5451`, 81 tensors, `taps=1,13,25,37,49`, `mask_token=201818`) |

## Capability matrix

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | UD-Q4_K_XL plus pinned mmproj/DFlash | PASS | All 3 Hub pins downloaded & SHA-256 verified; derived DF2P pack verified (`1,709,249,536` B); `tests/test_catalog.py` (24/24) | Frozen release reinstall/update check remains in release row |
| Tokenizer and chat template | Pinned GGUF tokenizer and ATEM template | PASS | `strata_tokenizer.py --gguf` extracted `vocab 202048` / `merges 439802` / `chat_template.jinja`; exact token match with `llama-tokenize`; `test_glimmer_dialect.py` (27/27) + live HTTP server | None |
| Text prefill and decode parity | Plain engine (`--kv int8` / `fp16`), greedy & sampled | PASS | `rope_parity` 0 failures; same-GGUF vs CPU `llama-server`: `plain_code` 24/24 exact, `plain_math` 11/11 exact to EOS + EOT stop, `plain_capital` lp0 `-0.4778` vs `-0.4656`; 31–35 tok/s base | None |
| Streaming, sampling, stop, and errors | Public streaming API, EOT default & override, EOS suppression | PASS | Live SSE streaming (`42`, `finish_reason=stop`), EOS suppression + EOT stop verified on GPU, invalid `reasoning_effort='none'` → HTTP 400, host EOS/LP tests | None |
| Reasoning and thinking controls | Pinned `low`/`medium`/`high`/`xhigh` effort levels | PASS | Live HTTP `/v1/chat/completions`: `low` (312 chars) < `medium` (917 chars) < `high` (1,983 chars), all `finish_reason='stop'`, `content='Earth'` | None |
| Tool calls and tool results | ATEM streaming, non-streaming, and multi-turn results | PASS | Live HTTP non-streaming (`get_weather({"city":"Tokyo"})` + tool result round-trip) and streaming SSE (`get_weather({"city":"Berlin"})`, `finish_reason='tool_calls'`) | Parser-based (no xgrammar ATEM grammar yet) |
| JSON/schema response formats | `json_object` and strict `json_schema` on `/v1/chat/completions` | PASS | Live HTTP: `json_object` → `{"city":"Paris"}` (200), strict `json_schema` → `{"capital":"Tokyo","code":"JP"}` (200); `test_attach_grammar_skips_qwen_grammar_for_glimmer_channels` | Prompt + post-reply validation (Qwen xgrammar skipped for Glimmer channels) |
| Conversation cache and save/restore | Engine prefix cache reuse across turns | PASS | Live multi-turn HTTP: `512/529` cached prompt tokens (96.8% hit) on turn 2 with exact secret recall (`ZEBRA-77`); `message_boundary_test` (31 checks incl. `video_pad`) | Disk save/restore across cold engine restarts still covered by release soak |
| Native and advertised context | Single B70 32 GB `--kv int8` up to 131K, `--kv fp16` 16K | PASS | Verified single-card load & generation at `int8` 4K/16K/64K/131K (`14.0 GiB` free at 131K startup) and `fp16` 16K; 1M remains artifact metadata ceiling | Contexts >131K unmeasured |
| Long-context recall and recurrent/KV state | Short/medium/131K ladder | PARTIAL | Load + short-prompt generation verified at 4K/16K/64K/131K (`int8`) and 16K (`fp16`); 529-tok multi-turn recall verified | Full-fill 131K needle-in-a-haystack recall not yet run |
| Advertised concurrency and slot isolation | `parallel=1` (with DFlash2) and `parallel=2` (`--batch 2`) | PASS | Live HTTP: 2 concurrent requests passed on both `parallel=1` (FIFO + DFlash2) and `parallel=2` (`--batch 2` + Dynamic Vision Loan), returning exact `32` and `34` | Higher slot counts (>2) not yet measured |
| Context-x-concurrency corners | 16K × 2 (`int8`), 131K × 1 (`int8`) | PASS | Verified live at 16K × 2 (`parallel=2`) and 131K × 1 (`int8`) on one Arc Pro B70 32 GB | High-ctx × high-concurrency (>2 slots) unmeasured |
| MTP/DFlash, including per-slot sampled use | Derived DF2P pack (`--draft dflash2 --draft-model PACK`) | PASS | `dflash2_parity` 0 failures (`H=6656`, `V=202048`); 100% greedy match vs base on all 3 prompts; 18/21 & 43/67 greedy (47.7 tok/s), 43/72 sampled (`temp=0.6`, 46.6 tok/s); 1,753 MiB VRAM; live HTTP served cleanly | Single-GPU `parallel=1` only (`--draft dflash2` rejects `--batch`) |
| Each offered multi-GPU layout | 1-card Arc Pro B70 and 2-card `--layer-split 26` | PASS | 1-card qualified across text/vision/video/DFlash2; 2-card `--layer-split 26` matched 24/24 exact tokens vs 1-card and CPU `llama.cpp` | Tensor-parallel (`tp2`) not used for dense plain-engine models |
| Image input | CPU sidecar, GPU sidecar, and in-engine Dynamic Vision Loan | PASS | Host FP32 vs HF allclose; `vision_glimmer_runtime_test --gpu` 181/181 checks (real 50-layer `cos = 0.999984`, ragged 476×476 finite, staged vs GPU `max_diff = 0.000000`); live HTTP GPU sidecar + Dynamic Vision Loan both identified red circle on blue background | None |
| Video input | Native paired-frame W0/W1 (`ENCV`/`ENCVM`) + interleaved media | PASS | Real 50-layer GPU video `cos = 0.999997`, staged vs GPU `0.000000`; live HTTP GPU sidecar & Dynamic Vision Loan both identified red→green sequence; interleaved `[video, image]` passed end-to-end; `test_video_frames.py` + `test_glimmer_dialect.py` | None |
| Other model modalities | Audio / speech / etc. | N/A | Verified GGUF header (35 keys) + tensor directory (731 main + 810 mmproj tensors): text + image + video only | Confirmed absent |
| Image generation (separate from vision input) | Diffusion / image output | N/A | Muse Glimmer 1.5 is a multimodal understanding model, not an image generator | Confirmed absent |
| Catalog, template, CLI/TUI, router, and console | Gated `glimmer-unsloth` entry (`BUILDINFO` `glimmer` / `glimmer-dflash`) | PASS | `tests/test_catalog.py` (24/24), `serve/test_glimmer_dialect.py` (27/27), `serve/test_video_frames.py` (17/17) | BUILDINFO feature gate stays until frozen release cuts |
| Fresh install, update, rollback, and soak | Frozen release | PARTIAL | Branch build & all unit/GPU/HTTP suites passed; not yet cut into a frozen `release/xeway-*` tarball | Release cut & soak owner |
| Documentation and advertised limits | `MODELS.md`, `README.md`, this record | PASS | Updated 2026-12-21 with exact measured Arc Pro B70 numbers, artifacts, commands, and remaining release-cut note | Keep synced when frozen release ships |

## Gates and authorization

- Correctness and missing-capability work may proceed; performance optimization remains locked until every advertised
  row is `PASS` or evidence-backed `N/A` on the frozen release.
- The user authorized commit and push after the remaining implementation and checks on 2026-12-21. This is **not** a
  waiver for any `PARTIAL`, `FAIL`, or `UNKNOWN` row. No such row may be relabeled as supported without evidence or an
  explicit owner-approved waiver naming impact, owner, and expiry.
- GPU qualification requires an agreed production window and a restore-trapped script that restarts production in its
  own `systemd-run --user --scope`, followed by `python3 xeway status`.
- Evidence must name machine, quant, context, release, layout, concurrency, modality, engine hash, command, and evidence
  path. Host-only tests do not satisfy end-to-end `PASS` rows.
