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

## Artifact pins

| Artifact | Bytes | SHA-256 / state |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15,686,273,120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | 3,852,786,720 | `96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1,883,987,232 | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |
| Derived `muse-glimmer-1.5-dflash.q4_0.pack` | 1,709,249,536 expected | Local derived file; verify size/index after conversion, not a Hub pin |

Real download, reinstall, update, corrupt-artifact, and frozen-release integrity behavior remains to be qualified.

## Capability matrix

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | UD-Q4_K_XL plus pinned mmproj/DFlash | PARTIAL | Pins and fake-Hub/catalog tests; `tests/test_catalog.py` | Real fetch/reinstall/release verification; artifacts owner |
| Tokenizer and chat template | Pinned GGUF tokenizer and ATEM template | PARTIAL | `engine/serve/test_glimmer_dialect.py`; pinned fixtures | Real-artifact tokenizer/template parity; server owner |
| Text prefill and decode parity | Normal plain engine, greedy prefill/decode | PARTIAL | GPU window 2026-12-21: engine loaded the full 15.7 GB model on Arc Pro B70, generated tokens at 31-35 tok/s (log: `/tmp/opencode/glimmer-gpu-window-20261221-092153.log`). Header + tensor directory verified via range requests | No numerical parity against HF reference (no logits/hidden-states comparison); no long-context or concurrency testing; engine owner |
| Streaming, sampling, stop, and errors | Public streaming API, EOT default and explicit override | PARTIAL | Dialect/server/EOS policy host tests | Full-weight streaming/sampling/error matrix; server owner |
| Reasoning and thinking controls | Pinned and upstream effort styles | PARTIAL | Template/dialect/mock-service tests | Real-model reasoning quality and controls; server owner |
| Tool calls and tool results | ATEM streaming and history conversion | PARTIAL | Parser, parallel-call, forced-prefix, history tests | Parser-only; no constrained grammar or real-model tool qualification; server owner |
| JSON/schema response formats | Normal public API | UNKNOWN | No Glimmer-specific end-to-end evidence | Server/API owner |
| Conversation cache and save/restore | Normal engine cache and restart | UNKNOWN | No Glimmer-specific evidence | Engine owner |
| Native and advertised context | Metadata 1M; serving target undecided | UNKNOWN | Metadata inspection only | Native/serving/memory limits; qualification owner |
| Long-context recall and recurrent/KV state | Short/medium/boundary/over-limit ladder | UNKNOWN | No Glimmer ladder | Engine/qualification owner |
| Advertised concurrency and slot isolation | One-chat bring-up; production target undecided | UNKNOWN | No multi-chat qualification | Engine/qualification owner |
| Context-x-concurrency corners | Every advertised corner | UNKNOWN | No advertised corner yet | Qualification owner |
| MTP/DFlash, including per-slot sampled use | Gated derived DF2P pack | PARTIAL | Converter/fetch/catalog host tests | Lossy conversion; runtime acceptance, quality, fallback, per-slot behavior; draft owner |
| Each offered multi-GPU layout | No layout qualified or advertised | UNKNOWN | No layout matrix | Engine/qualification owner |
| Image input | Pinned mmproj through normal `xeway` config/start/API | PARTIAL | Complete host FP32 encoder; `vision_glimmer_test` 161 checks with real mmproj; HF parity allclose; sidecar ran end-to-end (READY 6656, ENC OK 4 2 2, valid SVE1, min_tokens refused); `xeway` writes CPU vision config; server image path unchanged | No end-to-end image request through the public API with the Glimmer config; engine GPU/staged graphs unimplemented; vision owner |
| Video input | Native paired-frame W0/W1 path through normal API | PARTIAL | Sidecar `ENCV` ran end-to-end (OK 1 1 1, valid SVE1); `video_frames.glimmer_pairs()` implements pinned sampling; server wiring in `prompt_ids` encodes pairs and passes groups to `expand_media_ids`; main model header verified via range requests | No end-to-end video request through the public API; GENI ordering limitation for interleaved image+video prompts; engine GPU/staged graphs unimplemented; video owner |
| Other model modalities | Only capabilities proven by model/artifacts | UNKNOWN | No evidence reviewed | Model/artifact owner |
| Image generation (separate from vision input) | Not inferred from mmproj | UNKNOWN | No model/artifact evidence | Model/product owner |
| Catalog, template, CLI/TUI, router, and console | Experimental gated entry | PARTIAL | Catalog/TUI/server host tests | Normal frozen-release path and console/API qualification; product owner |
| Fresh install, update, rollback, and soak | Frozen release | UNKNOWN | No release qualification | Release/qualification owner |
| Documentation and advertised limits | Experimental, unmeasured limitations explicit | PARTIAL | `MODELS.md`, `README.md`, this record | Update every row as evidence lands; documentation owner |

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
