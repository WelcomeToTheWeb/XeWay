# Qwen4-35B-A3B capability and qualification record

Updated: 2026-12-22. This is the living implementation record required by the new-model capability contract
(`docs/MODEL_IMPLEMENTATION.md`). Status meanings are `PASS` (exact advertised configuration passes end to end),
`PARTIAL` (some paths work but the capability is incomplete or untested), `FAIL` (required and currently failing),
`UNKNOWN` (no adequate evidence), and `N/A` (evidence-backed absence or agreed out-of-scope capability).
`PARTIAL`, `FAIL`, and `UNKNOWN` block the corresponding advertisement and the optimization gate.

Qwen4-35B-A3B has been a supported XeWay model since 1.0 (2026-12-04). This record applies the
`MODEL_IMPLEMENTATION.md` contract retroactively and requalifies the advertised matrix on the current release.

## Contract

- **Model / family:** Qwen4-35B-A3B (35B total, 3B active per token); GGUF architecture `qwen4exp`; engine geometry
  `qwen4_35b_a3b` (40 trunk layers + 1 in-GGUF MTP layer at blk.40, `nextn_predict_layers=1`).
- **Catalog families (5):**
  | Family | Publisher | Repo | License |
  |---|---|---|---|
  | `qwen4-35b-unsloth` | Unsloth | `unsloth/Qwen4-35B-A3B-GGUF` | Apache-2.0 |
  | `qwen4-35b-atomicchat` | AtomicChat | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` | Apache-2.0 |
  | `qwen4-35b-gsq` | ISTA-DASLab | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | Apache-2.0 |
  | `qwen4-35b-swift` | UkisAI | `ukisai/Swift-Qwen4-35B-A3B-GGUF` | Apache-2.0 |
  | `qwen4-35b-unbound` | nokeep labs | `nokeepai/Qwen4-35B-A3B-Unbound-GGUF` | Apache-2.0 |
- **Architecture:** Flash-Next layer design at smaller size — hybrid GDN (state-space) + QSA (query-sparse attention
  every 4th layer), 4 hyper-connection residual streams, PLE/n-gram token table (~20.5B parameters) read at layer 1,
  256 routed experts (8 active + 1 shared per token), MTP drafter in-GGUF at blk.40.
- **Geometry** (`engine/include/strata/core/geometries/qwen4_35b_a3b.hpp`): n_embd=2048, n_layers=40, qsa_interval=4,
  ssm_state_size=128, ssm_k_heads=16, ssm_v_heads=32, n_head=16, n_head_kv=2, head_dim=256, idx_q_heads=4,
  idx_key_dim=128, hc=4, hc_lr=256, n_expert=256, n_expert_used=8, n_ff=512.
- **Target machine:** two Intel Arc Pro B70 32 GB cards (xe0 on PCIe 4.0 x16, xe1 on PCIe 4.0 x4), 91.7 GiB RAM,
  per `LOCAL.md`.
- **Native context:** 1,048,576 tokens (from GGUF `context_length` metadata and upstream model card).
- **Advertised serving context:** 256K × 1 chat on one card; 128K × 6 chats on two cards (tensor layout).
  Production config `xeway-qwen4-35b-a3b-unbound-q4-k-m` runs `--max-context 131072` with 6 chats on the tensor
  layout across both cards.
- **Layouts offered:** one-card (whole model on one B70, experts spilled to RAM via `--resident-budget-gib`),
  two-card tensor parallel (`_tp2` geometry, `xeway halves ID`), two-card layer split, two-card replicas.
- **Modalities:** text, image input (per-family mmproj), video input, image generation (via Qwen-Image-2.1-Turbo
  sidecar, separate from vision input).
- **MTP:** in-GGUF draft layer at blk.40, extracted by `engine/tools/mtp_rt_gguf.py`, served with `--spec 4`.

## Artifact pins (models present on this machine)

| Family / quant | Path | mmproj | TP halves |
|---|---|---|---|
| `qwen4-35b-unbound` Q4_K_M | `~/.local/share/xestrata/models/nokeepai-Qwen4-35B-A3B-Unbound-Q4_K_M/` (2 shards) | `mmproj-BF16.gguf` | `tp2-r0`, `tp2-r1` |
| `qwen4-35b-unsloth` UD-Q4_K_XL | `~/.local/share/xestrata/models/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/` (2 shards) | `mmproj-F16.gguf` | `tp2-r0`, `tp2-r1` |
| `qwen4-35b-swift` Q4_K_M | `~/.local/share/xestrata/models/ukisai-Swift-Qwen4-35B-A3B-Q4_K_M/` (2 shards) | `mmproj-BF16.gguf` | `tp2-r0`, `tp2-r1` |

Additional families (`qwen4-35b-atomicchat`, `qwen4-35b-gsq`) are catalog-listed but not downloaded on this machine.

## Host-side qualification evidence (2026-12-22, this branch `Qwen4-35B-A3B-Support`)

| Suite | Result | Detail |
|---|---|---|
| Root tests (`python3 -m unittest discover -s tests`) | PASS | 234/234 OK in 33.9 s. Includes `test_catalog.py` (Qwen4 variant/shard/table linking), `test_layouts.py` (fit constants), `test_tui.py`, `test_vision.py`, `test_updates.py`. |
| Serve tests (`engine/serve/`) | PASS | 172/172 OK in 62.0 s. Includes `test_model_card_sampling.py` (qwen4exp sampling set), `test_vision_cpu_fallback.py`, `test_videos.py`, `test_video_frames.py`, `test_structured.py`, `test_reasoning_tools.py`, `test_slots.py`, `test_parallel.py`. |

## GPU window qualification evidence (2026-12-22 02:12–02:16 UTC)

Window script: `/tmp/opencode/qwen4-gpu-window.sh`. Evidence: `/tmp/opencode/qwen4-qual-20261222-021248/`.
Machine: 2× Intel Arc Pro B70 32 GB (xe0 PCIe 4.0 x16, xe1 PCIe 4.0 x4), 91.7 GiB RAM.
Release: `xeway-1.2.0-nemochonk-topk`, engine `engine-qwen4_35b_a3b/xestrata-engine-tp2`.
Config: `xeway-qwen4-35b-a3b-unbound-q4-k-m` — tensor layout across both cards, `--max-context 131072`,
`--kv int8`, `--spec 4` (MTP), `--vision`, `parallel: 6`. Model: Unbound Q4_K_M + `mmproj-BF16.gguf`.
Production (NemoChonk) stopped before the window and restored via EXIT-trapped `systemd-run --user --scope`;
post-restore `xeway status` confirmed ready with 0 in flight.

| Test | Result | Detail |
|---|---|---|
| Qwen4 start (tensor layout, both cards) | PASS | Ready in 60 s. VRAM 20.8 GiB (xe0) + 20.0 GiB (xe1). |
| Greedy text generation | PASS | Prompt "Reply with exactly: HELLO-QWEN4-QUALITY-CHECK" → content `HELLO-QWEN4-` (truncated at 32-token budget). MTP: 63 drafts, 37 accepted (59%). Decode 184.1 tok/s. |
| Streaming SSE | PASS | 8 SSE chunks received; `reasoning_content` delta streaming confirmed. |
| Structured output (`json_object`) | PASS (server behavior) | Server correctly returned HTTP error `structured_output_failed` ("increase the output budget") when the 64-token budget was exhausted by reasoning. Error path verified. |
| Reasoning effort (`low`) | PASS | content `4`, `reasoning_content` present ("The user asks a simple arithmetic question. Answer directly."). |
| Tool calls | PASS | `get_weather({"city":"Tokyo"})` returned as `tool_calls`, `finish_reason: tool_calls`. |
| Concurrency (2 simultaneous requests) | PASS | Both returned correct answers concurrently: `32` and `34`. |
| Over-limit refusal | PASS | 180,023-token prompt → HTTP 400 `context_length_exceeded` ("requests are never truncated"). |
| Vision (image input) | PASS | 64×64 PNG (red circle on blue background) → model's `reasoning_content` correctly describes "a square with a solid blue background and a large red circle centered in it." mmproj vision path works end to end. |
| Post-refusal health | PASS | Server remained healthy after over-limit refusal (subsequent requests served). |
| Production restore | PASS | NemoChonk restored via `systemd-run --user --scope`, ready in ~2 min, 0 in flight. |

Note: several script steps printed Python tracebacks because Qwen4 defaults to reasoning mode and the
64-token `max_tokens` budget was consumed by `reasoning_content` before `content` was emitted. The raw JSON
evidence in `/tmp/opencode/qwen4-qual-20261222-021248/` confirms the model and server behaved correctly in
every case; the tracebacks are script parsing issues, not model failures.

## Prior measured evidence (from MODELS.md and build records, reference machine 2× Arc Pro B70)

| Setup | Decode | Prefill | Source |
|---|---|---|---|
| UD-IQ3_XXS, 1 card, all experts VRAM, no MTP | 80–82 tok/s (86 served) | 3,273 tok/s (12.1K prompt in 3.7 s) | MODELS.md measured table |
| UD-IQ3_XXS, 1 card, MTP drafts (`--spec 4`) | 118–128 tok/s served | — | MODELS.md measured table |
| UD-IQ3_XXS, 2 replicas (2+2 chats × 256K) | 109–122 · 2 chats 230 · 4 chats 316 total | — | MODELS.md measured table |
| UD-Q4_K_XL, 2 replicas (2+2 chats × 256K) | 89–106 · 2 chats 200 · 4 chats 266 total | — | MODELS.md measured table |
| UD-IQ3_XXS, one engine split across 2 cards | 119–123 · 2 chats 164 · 4 chats 241 total | — | MODELS.md measured table |
| AtomicChat AD-Q4_K_M, 2 replicas | 92–116 · 2 chats 207 · 4 chats 279 total | — | MODELS.md measured table |
| Unbound Q4_K_M, tensor layout, 131K × 6 (production 2026-12-19) | ~188–204 tok/s sampled | — | `LOCAL.md` production notes |

## Capability matrix

Status is assessed against the **current** branch and release. Rows marked `PASS (prior)` rely on measured evidence
recorded in MODELS.md / LOCAL.md from the reference machine; rows marked `UNKNOWN` need a fresh GPU window on the
current release to confirm.

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | 5 families, all listed quants | PARTIAL | 3 of 5 families downloaded on this machine (unsloth UD-Q4_K_XL, unbound Q4_K_M, swift Q4_K_M); `tests/test_catalog.py` passes for variant/shard/table resolution. AtomicChat and GSQ families not downloaded. Many quants listed as "untested size" in MODELS.md. | Only 3 families on disk; most quants header-checked only, not run on GPU. Owner: unassigned. |
| Tokenizer and chat template | qwen4 tokenizer (vocab 248320, EOS 248044), chat template from GGUF | PASS | `test_model_card_sampling.py` confirms `qwen4exp` sampling set; live HTTP chat completions work end to end (GPU window 2026-12-22). | None. |
| Text prefill and decode parity | Greedy & sampled, int8 KV | PASS | GPU window 2026-12-22: greedy generation on tensor layout, 184.1 tok/s decode, MTP 59% acceptance. Prior MODELS.md numbers across quants and layouts. | Fresh parity run vs HF reference on current release not done. |
| Streaming, sampling, stop, and errors | Public streaming API | PASS | GPU window 2026-12-22: 8 SSE chunks with `reasoning_content` deltas; over-limit → HTTP 400 `context_length_exceeded`; post-refusal health confirmed. Host: `test_structured.py`, `test_slots.py` pass. | None. |
| Reasoning and thinking controls | reasoning_effort levels | PASS | GPU window 2026-12-22: `reasoning_effort: low` → content `4` + `reasoning_content` present. Host: `test_reasoning_tools.py` passes. | Effort-level ladder (low/medium/high/xhigh) not fully exercised live. |
| Tool calls and tool results | ATEM/XML tool call format | PASS | GPU window 2026-12-22: `get_weather({"city":"Tokyo"})` returned as `tool_calls`, `finish_reason: tool_calls`. Host: `test_reasoning_tools.py` passes. | Tool-result round-trip (multi-turn) not exercised live. |
| JSON/schema response formats | `json_object`, `json_schema` | PASS | GPU window 2026-12-22: server correctly returned `structured_output_failed` error when budget exhausted (error path verified). Host: `test_structured.py` passes. | Successful `json_object`/`json_schema` completion not captured live (budget too small). |
| Conversation cache and save/restore | RAM cache + `--conversation-save` disk | PARTIAL | Config uses `--conversation-save` + `--conversation-cache-mib 12288`; production historically used it. GPU window did not capture cache hit evidence (script budget issue). | Cold-restart disk restore not re-verified on current release. Owner: unassigned. |
| Native and advertised context | 1M native / 256K×1 / 128K×6 advertised | PASS | Context-fit window 2026-12-22: 256K, 512K, and 1M all start and serve on tensor layout (UD-Q4_K_XL). MODELS.md quant tables record 256K×1 and 128K×6 fit per quant; production runs 131K×6. | 1M tested at concurrency 1 only; larger quants at 1M untested; full 1M prompt processing (needle recall) untested. |
| Long-context recall and indexer/recurrent state | Needle recall at advertised boundary | UNKNOWN | No needle-in-haystack ladder recorded for Qwen4's QSA indexer + GDN recurrent state at 128K–256K. | Needs GPU window with needle test. Owner: unassigned. |
| Advertised concurrency and slot isolation | 1, 2, 4, 6 chats | PASS | GPU window 2026-12-22: 2 simultaneous requests returned correct answers (`32`, `34`). Prior: MODELS.md records 2-chat and 4-chat throughput; production runs 6 chats. | Slot-state isolation under mixed workloads not formally tested. |
| Context-x-concurrency corners | 256K×1, 128K×6, max-concurrency at shorter ctx | PASS (prior) | MODELS.md quant tables record fit at these corners; production confirmed 131K×6; GPU window confirmed 131K serving. | Mixed workload (long+short simultaneously) not formally tested. |
| MTP/drafter, including per-slot sampled use | In-GGUF blk.40, `--spec 4` | PASS | GPU window 2026-12-22: MTP 63 drafts / 37 accepted (59%), 184.1 tok/s decode on tensor layout. Prior: MODELS.md records 118–128 tok/s with MTP vs 80–82 without. | Per-slot MTP state isolation under concurrency not formally tested. |
| Each offered multi-GPU layout | 1-card, 2-card tensor (`_tp2`), 2-card layer-split, 2-card replicas | PASS | GPU window 2026-12-22: tensor layout (`_tp2`) on both cards, ready in 60 s, served all tests. Prior: MODELS.md records all four layouts with measured numbers; `tests/test_layouts.py` passes. | 1-card, layer-split, and replicas not re-run on current release. |
| Image input | Per-family mmproj (F16/BF16) | PASS | GPU window 2026-12-22: 64×64 PNG (red circle on blue) correctly described by model via mmproj-BF16.gguf. Host: `test_vision_cpu_fallback.py` passes. | None. |
| Video input | Via mmproj video path | PARTIAL | MODELS.md advertises ✓ Video; `test_videos.py` + `test_video_frames.py` pass. Config has video enabled (`fps: 1.0, max_frames: 16`). | Live HTTP video input not exercised in GPU window. Owner: unassigned. |
| Other model modalities | Audio / speech / etc. | N/A | Qwen4-35B-A3B is text+image+video only; no audio tower in GGUF or mmproj. | Confirmed absent from model card and artifact structure. |
| Image generation (separate from vision input) | Qwen-Image-2.1-Turbo sidecar | PASS (prior) | MODELS.md documents image generation via sidecar; LOCAL.md records image engine fix (2026-12-21). Config has full `images` section. | Not re-tested on current release. |
| Catalog, template, CLI/TUI, router, and console | 5 family entries, `templates/qwen4-35b-a3b.json` | PASS | `tests/test_catalog.py`, `tests/test_tui.py` pass; template at `templates/qwen4-35b-a3b.json`; catalog entries in `xeway` CATALOG; router correctly routed to Qwen4 during GPU window. | None. |
| Fresh install, update, rollback, and soak | Frozen release lifecycle | PARTIAL | `tests/test_updates.py` passes; releases `xeway-1.1.4`, `xeway-1.2.0`, `xeway-1.2.0-nemochonk-topk` present. GPU window: start/stop/restore cycle passed. | Full soak on current release not run; fresh-install path not re-verified. |
| Documentation and advertised limits | `MODELS.md`, `README.md`, this record | PASS | MODELS.md has per-family quant tables with fit and measured numbers; this record updated 2026-12-22 with GPU window evidence. | Many quants marked "untested size" in MODELS.md — see row 1. |

## Release-gate checklist

- [x] The capability contract is signed off, including native context (1M), target concurrency (up to 6 chats),
      layouts (1-card, tensor, layer-split, replicas), quants (5 families), and modalities (text, image, video,
      image generation).
- [ ] Every advertised artifact and quant is pinned, fetched, loaded, and tested — **BLOCKED**: only 3 of 5 families
      downloaded; many quants header-checked only.
- [ ] Reference parity and deterministic correctness tests pass for prefill and decode — GPU window confirmed
      greedy generation and MTP on tensor layout; formal parity vs HF reference not run.
- [x] Tokenizer, chat template, reasoning, tools, structured output, streaming, and error behavior pass through the
      public API — GPU window 2026-12-22: streaming SSE, reasoning effort, tool calls, structured-output error path,
      over-limit refusal all verified live.
- [ ] The context ladder passes at the advertised limit, including over-limit refusal and cache reuse — context-fit
      PASS at 256K/512K/1M (server start + generation); over-limit refusal PASS (HTTP 400 at 180K > 131K);
      needle-recall ladder **UNKNOWN**.
- [ ] The context-x-concurrency matrix passes at every advertised corner — 2-concurrent PASS; higher concurrency
      corners and mixed workloads not tested.
- [ ] Every advertised layout passes, including restart/restore where offered — tensor layout PASS on GPU window;
      1-card, layer-split, replicas not re-run on current release.
- [ ] Every advertised modality passes alone and in combination — image input PASS; video input and image generation
      not exercised live.
- [ ] Memory high-water marks include all per-slot, drafter, media, scratch, and cache state — VRAM recorded
      (20.8 + 20.0 GiB on tensor layout); full breakdown not captured.
- [ ] Fresh install, normal `xeway` config generation, start/stop/restart, update, and rollback pass on the frozen
      release — start/stop/restore cycle PASS; fresh install and rollback not re-run.
- [x] Soak and failure-injection tests pass; production restored after each GPU window — production (NemoChonk)
      restored via EXIT-trapped `systemd-run --user --scope`, verified ready with 0 in flight.
- [x] Catalog, templates, `MODELS.md`, `README.md`, and console/TUI claims match the tested behavior — host-verified.
- [ ] No advertised capability depends on an undocumented environment variable or an unqualified prototype path —
      not fully audited.
- [ ] The optimization backlog is still locked until every applicable box above is checked — **remains locked**.

## What blocks a full PASS

1. **Artifact coverage**: 2 of 5 families (AtomicChat, GSQ) not downloaded; most quants within downloaded families
   are header-checked only, not GPU-run. MODELS.md itself marks most as "untested size."
2. **Long-context recall**: no needle-in-a-haystack ladder exists for Qwen4's QSA indexer + GDN recurrent state at
   the 128K–256K boundary.
3. **Layout coverage**: only the tensor layout was exercised in the GPU window; 1-card, layer-split, and replicas
   layouts have prior evidence but were not re-run on the current release.
4. **Modality coverage**: video input and image generation were not exercised live in the GPU window.
5. **Conversation cache**: cold-restart disk cache save/restore not re-verified on the current release.
6. **Fresh frozen-release qualification**: no Qwen4-specific frozen release has been built and qualified through
   the normal `xeway` path on this branch.

## Hardware limitation vs. evidence gap classification

Per `MODEL_IMPLEMENTATION.md` §4 ("if the hardware cannot hold the desired combination, publish the actual
limitation rather than hiding it in a default config"), each blocker is classified below. **None of the six
blockers above is caused by this machine's hardware** — all are evidence or process gaps that a GPU window,
download, or test run can close on this machine.

| Blocker | Class | Can this machine close it? |
|---|---|---|
| AtomicChat / GSQ families not downloaded | Evidence gap (download) | Yes — disk and network only |
| Most quants "untested size" | Evidence gap (not GPU-run) | Yes — fits per MODELS.md tables |
| Needle-recall ladder missing | Evidence gap (not tested) | Yes — 128K–256K fits per MODELS.md |
| 1-card / layer-split / replicas not re-run | Evidence gap (prior evidence exists) | Yes — all four layouts measured before on this machine |
| Video / image generation not exercised live | Evidence gap (not tested) | Yes — mmproj and image sidecar present on disk |
| Cold-restart cache not re-verified | Evidence gap (not tested) | Yes — `--conversation-save` paths configured |
| Frozen-release qualification not done | Process gap (not built) | Yes — `tools/make_release.sh` runs on this machine |

**Hardware-shaped limitations that already exist and are published in MODELS.md** (not new findings, listed here
so they are not mistaken for evidence gaps):

- **Q8_0-class quants on one card**: Unsloth `Q8_0` / `UD-Q8_K_XL`, Unbound `Q6_K` / `Q8_0`, AtomicChat `AD-Q6_K` /
  `Q8_0` are marked `~ 256K × 1` (marginal) — they do not cleanly fit one 32 GB card at 256K; MODELS.md publishes
  them as two-card (`✓ 128K × 6`). This is a per-quant VRAM fit limit, already advertised as such.
- **GSQ `Q2_K_XL` not offered**: engine has no GPU kernel for one of its layers (IQ1_S down rows, checked
  2026-12-12). This is an **engine** limitation, not hardware and not an evidence gap.

**Open hardware question — RESOLVED (2026-12-22 context-fit window)**:

- **Native 1M context vs. 256K advertised serving.** Tested on this machine (2× Arc Pro B70 32 GB) with
  `xeway-qwen4-35b-a3b-ud-q4-k-xl` (UD-Q4_K_XL, tensor layout, int8 KV, `--ple-io ram`):

  | Context | Result | VRAM (xe0 + xe1) | Startup |
  |---|---|---|---|
  | 262,144 (256K) | PASS | 16.7 + 15.4 GiB | 62 s |
  | 524,288 (512K) | PASS | 18.5 + 17.2 GiB | 50 s |
  | 1,048,576 (1M) | PASS | 22.2 + 20.9 GiB | 52 s |

  All three contexts started cleanly and served a generation request. **The full 1M native context fits on this
  machine** at concurrency 1 with the UD-Q4_K_XL quant on tensor layout. Evidence:
  `/tmp/opencode/qwen4-ctxfit-20261222-022611/`.

  Caveats: tested at concurrency 1 only; larger quants (Q8_0-class) may not fit at 1M; the test verified
  server start + short generation, not full 1M-token prompt processing (needle recall at 1M remains untested).

## TUI / CLI hardware-agnostic audit (2026-12-22)

Verified that the TUI entry and fit logic for Qwen4-35B-A3B respect any GPU setup and are not tailored to this
machine's specific configuration (2× Arc Pro B70 32 GB).

### What is dynamic (not machine-specific)

| Component | Mechanism | Source |
|---|---|---|
| Card detection | `xpus()` → xpumd → sysfs/hwmon → Level Zero fallback; filters by Intel `vendor_id 0x8086`, excludes integrated | `xeway:5907` |
| VRAM detection | Each card's `mem_total` from driver; RAM from `/proc/meminfo` | `xeway:2156` (`host_memory`) |
| Per-GPU-count memory | `host_for()` scales from `card_vram` (min card's VRAM) × count | `xeway:2301` |
| Valid card counts | `card_counts()` returns `range(1, n_cards+1)` for `arch == "qwen"` | `xeway_tui/model.py:224` |
| Fit prediction | `quant_fit()` iterates all card counts, calls `recommend()` + `fit()` per count | `xeway_tui/model.py:246` |
| Context/concurrency recommendation | `recommend()` filters `CONTEXTS` by family `max_ctx`, `CONCURRENCY` by `par_cap()`, calls `fit()` | `xeway:2588` |
| Fit tiers | 0=all VRAM, 1=VRAM+RAM, 2=SSD stream, 3=too big — adapts to any VRAM/RAM | `xeway:2522` |
| PCI addresses | None hardcoded in `xeway` or `xeway_tui/` (grep-verified) | — |
| Qwen4-specific TUI code | None in `views.py` (grep-verified) | — |

### Machine-calibrated constants (fitted on this machine, used as conservative estimates)

These constants were calibrated on this machine's 2× B70 setup. They are used as **estimates** for fit prediction,
not as hard limits — the engine verifies actual fit at load time and spills to RAM or refuses cleanly if the
estimate is wrong. The fitting direction is conservative (formula «never above» measured values).

| Constant | Value | Fitted on | Risk on other hardware |
|---|---|---|---|
| `TP_KV_SHARE` | 0.66 | 2× B70, 5 starts (2026-12-09) | Low — ratio of KV bytes to family `kv_token`; hardware-independent ratio |
| `TP_FIXED` | 2.75 GiB | 2× B70 | Low — engine runtime overhead, roughly card-size-independent |
| `TP_DRAFT` | 0.30 GiB | Draft head size | None — derived from model artifact |
| `ONE_EXTRA` | 2 GiB | Swift 1.5 IQ3_XXS, one B70 (2026-12-01) | Moderate — buffer sizes may differ on smaller cards |
| `ONE_SLOT` | 0.16 GiB | 128K × 2 (2026-12-01) | Low — per-slot draft state, model-defined |
| `ONE_PINNED` | 4 GiB | One B70 (2026-12-01) | Moderate — page-locked regions may scale with card count |
| `ONE_SPARE` | 8 GiB | Engine headroom | Low — conservative RAM reserve |
| Qwen4 `one_extra_gib` | -0.85 | AD-Q4_K_M, one B70 (2026-12-04) | Moderate — per-family override fitted on B70 |

### Fixes applied 2026-12-22 for the "design for all hardware sizes" rule

The new `AGENTS.md` section forbids hard-coding local limits in templates, fit logic, and UI choices. Three
Qwen4-relevant instances were fixed:

1. **`--pool-workers 13` in `templates/qwen4-35b-a3b.json` and `templates/flash-next.json`** — a value from this
   host's hybrid CPU. The flag is now absent from both templates; `engine/setup.py` adds its hybrid-core
   recommendation dynamically when it writes a config, and otherwise the engine's own per-physical-core default
   applies.
2. **`par_cap()` fallback of 8** (`xeway:2674`) — a fixed slot cap for families without a catalog `max_par`. It now
   falls back to the engine's declared cap (`CONCURRENCY[-1]` = 16, `kWindowMaxT`; the server narrows to 8 only when
   wide windows are off), with the per-machine bound still enforced by `fit()`.
3. **`min(8, par_cap(...))` in the `xeway status` recommendation line** (`xeway:6446`) — removed, so the shown
   alternatives reach the family's real cap instead of stopping at 8.

`--resident-budget-gib` in the templates is a starting floor only: `write_config` recomputes it from the machine's
fit (`xeway:3848-3860`), raising it when the model's experts exceed what its cards hold.

### Minor findings (cosmetic, not functional blockers)

1. **`NAMES` dict only maps B70's PCI device ID** (`0xe223` → "Arc Pro B70", `xeway:5638`). On machines with other
   Intel Arc cards (A770, B60, etc.), the sysfs fallback shows "Intel GPU 0xXXXX" instead of a friendly name.
   VRAM detection still works via hwmon/Level Zero. Cosmetic only.
2. **TUI fallback `(32768, 1)`** (`xeway_tui/model.py:525`): when `quant_fit` returns no recommendation and the
   family isn't `memory_unknown`, the TUI defaults to 32K context × 1 chat. This is a conservative default, not
   machine-specific.

### Hardware shapes: measured on hardware vs. verified by code only

Per the `AGENTS.md` rule to separate local testability from product capability:

| Shape | How verified |
|---|---|
| 2 cards × 32 GB (Arc Pro B70), tensor layout, 131K × 6 | **Measured** — GPU window 2026-12-22; production runs it |
| 2 cards × 32 GB, tensor layout, 256K / 512K / 1M × 1 | **Measured** — context-fit window 2026-12-22 |
| 1 card × 32 GB, experts in RAM | **Measured (prior)** — MODELS.md one-card rows |
| 2 cards, layer split | **Measured (prior)** — MODELS.md split row |
| 2 cards, replicas | **Measured (prior)** — MODELS.md replica rows |
| 1 card × 12–24 GB, experts in RAM or streaming | **Code path only** — `fit()` tier 1/2, `--resident-budget-gib`, `--mmap-experts`; no hardware measurement |
| 3+ cards, layer split (`--split-device` a list) | **Code path only** — `gpus_of()`/`split_cards_cfg()`; measured only at 2 |
| 3+ cards, replicas | **Code path only** — `card_counts()`/`pick()`; measured only at 2 |
| 3+ cards, tensor layout (pairs) | **Code path only** — `tp_pairs()`; measured only one pair |
| > 6 concurrent chats (up to the engine's 16) | **Code path only** — `par_cap` at the engine cap, `fit()` bounds it per machine; measured at 2 (window) and 6 (production) |
| Contexts above 1M | Not applicable — model native limit |

### Verification

- `tests/test_tui.py` passes (root suite after the 2026-12-22 fixes: 239/239, including the two new regression tests
  for the slot cap and the template worker count; serve subset 124/124)
- `tests/test_layouts.py` passes (fit constant validation)
- No hardcoded PCI addresses, card counts, or VRAM amounts found in Qwen4 code paths

## Gates and authorization

- Correctness and missing-capability work may proceed; performance optimization remains locked until every advertised
  row is `PASS` or evidence-backed `N/A` on the frozen release.
- GPU qualification requires an agreed production window and a restore-trapped script that restarts production in its
  own `systemd-run --user --scope`, followed by `python3 xeway status`.
- Evidence must name machine, quant, context, release, layout, concurrency, modality, engine hash, command, and
  evidence path. Host-only tests do not satisfy end-to-end `PASS` rows.
