# Qwen4-35B-A3B W4A16 AutoRound candidate — implementation record

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Updated: 2026-12-26. This is the Intel-first AutoRound Qwen4 variant under the XPU-native throughput initiative
(`docs/XPU_NATIVE_THROUGHPUT_IMPLEMENTATION.md`) and the
[Intel-only support contract](INTEL_SUPPORT_CONTRACT.md). It is a local-only artifact and does not replace the
existing Qwen4 GGUF entries or production service.

Status: **Promoted to the catalog as the local Intel-first variant `qwen4-35b-autoround` (`xeway-qwen4-35b-a3b-autoround-w4a16`)
after local qualification closed.** Matched GPU qualification on xe0+xe1 with release `xeway-1.3.0` pass the fixed
quality/tool gate (21/24 vs UD-Q4_K_XL 19/24; tools 40/40), correctness/context/vision/MTP checks, one-card and
layer-split layouts, media-concurrency corners, and two-card replicas. On local storage it is at throughput parity
with UD-Q4_K_XL (−1.4% at c=1, −1.7% at c=2, within noise; below the ≥+10% win threshold), so **no speed win is
claimed**. Tensor parallel and helper-card layouts are not offered for this variant; Alchemist support follows the
Intel support contract as-is (no separate per-variant Alchemist test run is planned); the full HF logits oracle is
waived for this promotion and remains open on a larger-memory machine (see below).**

## Source and pins

| Item | Pin |
|---|---|
| Candidate repository | `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` |
| Revision | `98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d` |
| Base model declared by model card | `Qwen/Qwen4-35B-A3B`, base revision `c93e56b8` (the same-base reference in the XPU-native contract) |
| License | Apache-2.0 (model card and checkpoint LICENSE) |
| Artifact size | 65.83 GB, 14 safetensors shards, 94,312 tensors (model card; local copy 61.4 GiB on staging) |
| Quantization | AutoRound W4A16, compressed-tensors `pack-quantized`, 4-bit symmetric group 128 with FP16 scales |
| Quantized scope | Routed experts only: 40 decoder layers × 256 experts × `{gate,up,down}_proj` |
| Unquantized scope | PLE n-gram table (128 BF16 shards, 160,003,584 × 128 rows), trunk attention/GDN/shared expert/router/hyper-connection/PLE projections, token embedding/LM head, MTP layer and head, vision tower — all BF16 |

The checkpoint was fetched to `/home/webadmin/model-staging/autoround/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound-98de0d6`
on 2026-12-26. Earlier 2026-12-26 work extracted the routed experts to XeWay's S4 form under
`/home/webadmin/model-staging/autoround/qwen4-35b-w4a16` (40 layers × 3 slots × 256 experts, 16 GB, `VERDICT: OK`
from `verify_artifact.py`).

## Host-side native artifacts built

Tool: `tools/autoround_qwen4_pack.py` (streaming converter), tested by `tests/test_autoround_qwen4_pack.py`.
Output directory on the staging share:
`/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway`.

| Artifact | Size | Contents / verification |
|---|---:|---|
| `Qwen4-35B-A3B-W4A16-AutoRound-00001-of-00001.gguf` | 23,856,446,528 B | 911 qwen4exp tensors: 123 `Q4_0` expert tensors (40 trunk layers × 3 + MTP × 3), 1 `Q8_0` output head, 534 `BF16`, 253 `F32`; `qwen4exp.block_count = 41`, `nextn_predict_layers = 1`, `full_attention_interval = 4`. Engine `xestrata-engine --check-model` reads it as `arch: qwen4exp`, all 40 trunk layers `Q4_0/Q4_0/Q4_0`; its only reported problem is the intentionally external PLE table (`per_layer_token_embd.weight` is in `ple-bf16.gguf`). |
| `ple-bf16.gguf` | 40,960,917,824 B | `per_layer_token_embd.weight` BF16 `[128, 160003584]`; whole-table BF16 `PleTable` format. Sample rows (0, 1,250,028, last) byte-equal to the source shards; sample values match the base FP8 PLE (cosine 0.9996–0.9997). |
| `mmproj-BF16.gguf` | 902,821,856 B | Qwen3-VL vision tower + merger, 334 tensors (10 non-block + 27×12 blocks), matching the working Qwen4 mmproj layout: BF16 linear weights, F32 norms/biases/patch embeddings/position table. All 334 tensor names, shapes, types and sampled values match the working Unbound `mmproj-BF16.gguf` exactly (max diff 0.0 on the sampled tensors). |
| `pack/` | dense.bin 4,636,955,136 B | `engine/tools/iq_pack.py --compat-bf16` output: 901-tensor `index.txt` with `output.weight` served natively from the GGUF, 40-line `native_experts.txt` (all types `2` = `Q4_0`, 18,119,393,280 expert bytes), `dense.bin`, `tokenizer/` |
| `pack/tokenizer/` | 5.5 MB | byte-level BPE exported from `tokenizer-compat` with the engine's `qwen4` pre-split (`\p{M}`, `ignore_merges=true`), padded to vocab 248,320 with unused `[PAD*]` rows, stop ids eos 248046 / pad 248044; encode/decode round-trip passed |
| `pack/mtp-rt/` | 216 MB experts.bin + 65 MB dense.bin | `engine/tools/mtp_rt.py` runtime files built from the in-GGUF `blk.40` MTP layer (Q4_0 MTP experts re-encoded to Q2_0 by `mtp_rt.py`); `draft_vocab.bin` was not produced |

### Conversion details that matter for correctness

- **Routed experts:** AutoRound's packed words are unpacked and repacked from AutoRound's consecutive
  nibble order (element `2j` low / `2j+1` high) into GGUF `Q4_0`'s split-half nibble order (element `j` low
  for `j = 0..15`, element `j+16` high). Each source FP16 group-128 scale is repeated over its four
  32-value `Q4_0` blocks. This is weight-exact: 27 independent decoded expert checks across layers 0/19/39,
  experts 0/127/255, all three projections, matched the earlier S4 artifact exactly (`bad: 0`).
- **Fused GGUF tensors** follow the existing qwen4exp converter layout: `hc_*_down_inject = [down; inject]`,
  `attn_qkv_gate = [in_proj_qkv; in_proj_z]`, `ssm_beta_alpha = [in_proj_b; in_proj_a]`,
  `indexer.index_qk_proj` split `[q; k]`.
- **GDN V-head order:** Hugging Face keeps the GDN value heads in grouped `(k head, v per k, dim)` order while
  llama.cpp's GGUF layout and the engine's GGUF path expect tiled `(v per k, k head, dim)` order (its MIX1 path
  toggles `gdn_set_grouped_heads(true)` instead). The converter reorders the V rows of `attn_qkv_gate` (both the
  past-q/k rows of `in_proj_qkv` and all of `in_proj_z`), both `ssm_beta_alpha` row halves, the V channel rows of
  `ssm_conv1d`, `ssm_a`/`ssm_dt.bias` entries, and the input columns of `ssm_out`. Before this fix the model loaded
  but emitted gibberish; after it, the converted GDN tensors cross-correlate 1.0000–1.0005 with the working
  Unbound Qwen4 GGUF (same base weights, Q8_0 quantization only).
- **Output head:** the engine's `--native` head requires a `native_mmvq`-supported GGUF type and BF16 is not one,
  so the checkpoint's BF16 `lm_head` is quantized to `Q8_0` with ggml reference rounding. The token embedding stays
  BF16 in the GGUF (`NativeEmbed` mapped it in 970 MiB host memory).
- **Normalization and GDN conventions** match the existing engine's HF mapping: zero-centered RMSNorm weights
  get `+1`, `linear_attn.norm` stays as stored, and `A_log` becomes `-exp(A_log)` in `ssm_a`.
- **MTP:** the BF16 checkpoint MTP layer/head is mapped to `blk.40.*` + `blk.40.nextn.*`; its unquantized
  BF16 routed experts are quantized to `Q4_0` by the converter (ggml reference rounding), then `mtp_rt.py`
  re-encodes its draft expert runtime files to Q2_0. Draft acceptance under this double conversion is unmeasured.
- **Vision:** the checkpoint's BF16 Qwen3-VL vision tower and merger are converted to `mmproj-BF16.gguf` by
  `build_mmproj_gguf`. The temporal patch convolution `[1152,3,2,16,16]` is split into two `[1152,3,16,16]`
  frames as the reader expects; norms, biases, patch embeddings and the position table are F32; linear weights are
  BF16. The 334 tensors match the working Qwen4 mmproj layout exactly.
- **Tokenizer parity:** the checkpoint's official tiktoken tokenizer (`tokenization_qwen4.py`) was compared
  against the pack's `qwen4` pre-split tokenizer + compat Jinja template using the server's literal-protection
  path. All 8 protocol cases (plain chat `none/low/high/xhigh`, tool declaration, tool call + result turn,
  anti-injection text containing control tokens, multi-byte Unicode/combining marks) and 6 direct text BPE cases
  matched token-for-token exactly (see `tokenizer-parity.json` beside the artifacts). The upstream warning about
  compat tokenizers is therefore checked for these cases rather than assumed.

## Verification evidence (host-only)

Evidence directory: `/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway/` —
`verification.json`, `build-manifest.json`, and the build log at
`/home/webadmin/model-staging/autoround/logs/pack2.log`.

- `python3 -m unittest -q tests/test_autoround_qwen4_pack.py` — 5 tests OK (expert repacking exactness, Q4_0 and
  Q8_0 helpers, GDN tiled index, synthetic end-to-end GGUF/PLE/mmproj build).
- **Source file pins:** `source-files.json` beside the artifacts records the pinned HF revision
  `98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d`, all 39 source files (18 LFS files with SHA-256 OIDs, 21 regular files),
  sizes, and verifies every local source file size matches the Hub listing (65,917,522,354 bytes total).
- `verification.json`: `main.tensors = 911`, types `{Q4_0: 123, Q8_0: 1, BF16: 534, F32: 253}`, expert shapes
  checked for all 40 layers, expert cross-check 27/27 exact, PLE samples exact, mmproj 334 tensors / 27 blocks
  (layout and sampled values equal to the working Qwen4 mmproj), pack 901 tensors / 40 expert
  layers / `native_types = 2,2` / `output.weight` served natively, tokenizer round-trip OK.
- **Tokenizer/template parity:** official `tokenization_qwen4.py` (tiktoken BPE + `Qwen4ChatEncoder`) against the
  pack tokenizer + compat Jinja template and server literal-protection path: 8/8 protocol cases and 6/6 direct
  text BPE cases matched token-for-token (`qualification-20261226/tokenizer-parity.json`).
- **Dense weight cross-check:** all 788 non-expert tensors of the candidate GGUF were compared with the working
  same-base Unbound Qwen4 GGUF (Q8_0/F32/BF16/Q4_0 values dequantized): 773/788 have correlation ≥ 0.999,
  787/788 ≥ 0.99, median 0.9999825; the minimum is `output.weight` 0.9771 (two independently Q8_0-quantized
  heads), followed by MTP BF16-vs-Q4_0 dense rows 0.9908–0.994. Evidence:
  `qualification-20261226/dense-weight-verify.json`.
- `xestrata-engine --check-model` (release `xeway-1.3.0` qwen4 engine binary) — `readable: true`,
  `arch: qwen4exp`, all 40 trunk layers `Q4_0/Q4_0/Q4_0`; `ok: false` only because the PLE table is supplied as a
  separate `--ple-gguf` file rather than embedded in the main shard.
- **Full HF logits/hidden-state oracle is blocked on this machine, not claimed as PASS:** the AutoRound checkpoint
  loads through Transformers 5.27.1 compressed-tensors either dequantizing the 32.2B routed-expert parameters at
  load (~125 GB dense BF16 total) or on first forward, while the base BF16 checkpoint is 113.6 GB and the pinned
  base/native FP8 reference forward was kernel-blocked earlier; with WebAI-Mini kept up, neither the 64 GiB of
  free VRAM nor available RAM can hold that dense oracle. Tokenizer parity, weight-level conversion checks, the
  same-base dense cross-check, and matched quality/throughput gates are the evidence used here instead.
- **GPU load/inference smoke (2026-12-26, xe0+xe1, WebAI-Max stopped with owner approval; WebAI-Mini on xe2
  untouched):** engine `xeway-1.3.0` qwen4 binary, `--layer-split 20 --split-device 1`, `--mmap-experts`,
  `--ple-io mmap`, `--max-context 8192 --kv int8`; evidence copied under `gpu-smoke-20261226/` beside the
  artifacts (`results.json`, `ext-results.json`, engine/server logs, configs). No-MTP (`--spec 2 --draft off`):
  ready in 110.0 s, 6/6 checks — `/v1/models` loaded, greedy `HELLO-AUTOROUND`, `4` for 2+2, 15-chunk SSE
  `1, 2, 3, 4, 5`, thinking-low `52`, tool_call returned `tool_calls`. MTP (`--spec 4 --draft mtp`, 307 MiB
  draft layer): ready in 114.0 s, `81` for 9×9, draft log `1 of 2` accepted on the 3-token request. Extended
  smoke with `--max-context 131072`, `--spec 4`, `parallel: 2` (2 pipelined batch slots on 2 GPUs): ready in
  114.0 s, 120-token coherent answer (`The sky appears blue because of Rayleigh scattering...`), 40/67 drafts
  accepted, engine log `94.4 tok/s` decode, GPU1 had 16.1 GiB VRAM free with everything loaded; two simultaneous
  requests returned `51` and `Tokyo` in 0.22 s / 0.41 s. This is a smoke, not a parity, quality, context-ladder,
  concurrency-isolation, or throughput gate.
- The later matched qualification run (below) adds the tokenizer/weight checks, fixed quality/tool gate,
  context ladder, vision, MTP parity, one-card smoke and throughput Arms A/B; no catalog, template, config, or
  release change was made.

## Pre-registered qualification gates (2026-12-26, before Arm A/B runs)

These thresholds are fixed before the matched GPU runs below.

- **Tokenizer/template parity:** compare the checkpoint's official `tokenization_qwen4.py` (tiktoken BPE with
  `Qwen4ChatEncoder`) against the exported pack tokenizer (`qwen4` pre-split + the checkpoint's compat
  `chat_template.jinja`). Cases: plain chat at `none/low/high/xhigh`, tool schema declaration, tool result turn,
  anti-injection text containing `<|im_end|>`, multi-byte Unicode/combining marks. Requirement: exact token-ID
  equality for every case; a mismatch in any protocol case blocks the tokenizer row.
- **Weight/numerical parity:** full dense-tensor comparison between the converted GGUF and the source checkpoint,
  and against the working same-base Qwen4 GGUF where the source relation is known (GDN permutation cross-correlation
  ≥ 0.9999, norms/scalars exact up to dtype). A full HF forward oracle is recorded separately; it is not claimed
  unless it actually runs.
- **Correctness/lifecycle:** deterministic greedy repeatability (same answer on repeated requests), MTP-on vs
  MTP-off greedy agreement on short prompts, streaming SSE, JSON schema, reasoning effort ladder, tool call and
  tool-result round trip, over-limit HTTP 400, context ladder (needle at short/medium/long within `131072`), cache
  reuse, concurrency 2, vision single/multi/concurrent and video frames.
- **Quality gate:** the fixed 12 questions × 2 variants from `.out/compare/probe.py` (q: temperature 0,
  top_p 1, seed 0; s: temperature 1, top_p 0.95, top_k 20, seed 11), `max_tokens = 24576`, exact `ANSWER: <integer>`
  scoring = 24 probes, plus `qual.py --scenario tools` = 40 tool calls (20 weather + 20 add_numbers with exact name
  and arguments). **Parity requirement:** Arm B must score at least Arm A on both suites; any lower score is a
  quality regression and blocks advertisement.
- **Throughput gate:** decode test (the same 4 writing prompts × 512 tokens, thinking off, temperature 0, streaming,
  no cache reuse; warmup 16 tokens) at concurrency 1 and 2, 3 repeats per cell, matched machine, release, engine
  binary, layout (xe0+xe1 layer split 20/20), context `131072`, int8 KV, MTP `--spec 4`, mmap experts and host RAM.
  Arm A is `unsloth/Qwen4-35B-A3B-UD-Q4_K_XL` on the existing XeWay pack; Arm B is this AutoRound W4A16 candidate.
  **Improvement threshold:** ≥ 10% median aggregate decode token/s over Arm A; changes inside the observed ±5%
  run-to-run spread are noise, not a win. Report every repeat and the spread, plus prompt tok/s, TTFT, engine
  decode and MTP draft acceptance.

## GPU qualification evidence (2026-12-26, xe0+xe1 layer split 20/20)

Both arms ran on the same release (`xeway-1.3.0`, qwen4 engine binary `353c1ac96a12d203…`), same
`--layer-split 20 --split-device 1`, `ONEAPI_DEVICE_SELECTOR=level_zero:0,1`, `--max-context 131072`,
`--prefill 2048`, `--kv int8 --kv-resident 0`, `--mmap-experts --resident-budget-gib 10`,
`--conversation-cache-mib 12288 --conversation-cache-slots 4 --conversation-cache-min-tokens 4096`,
`--spec 4 --draft mtp`, CPU vision sidecar (`gpu: false`), and `parallel: 2` (2 slots). WebAI-Mini on xe2 was left
running untouched; WebAI-Max on xe0/xe1 stayed stopped during the approved 4-hour window. Evidence:
`qualification-20261226/` beside the artifacts (`candidate/`, `baseline/`, `tokenizer-parity.json`,
`dense-weight-verify.json`, `vision-extra*.json`, `qualification-summary.json`, `local-retest-20261226/`).

**Correctness / capability**

| Check | Candidate (Arm B) | Baseline UD-Q4_K_XL (Arm A) |
|---|---|---|
| Load time | 118.0 s on CIFS / **58.0 s local** | 58.0 s local |
| Health / images | `ok`, `images: true` | `ok`, `images: true` |
| Text, greedy repeatability, SSE, tools call/result, JSON schema, reasoning low, Anthropic, cancel | PASS | PASS |
| Vision single (solid red / rectangle card) | `red` / `red` (PASS); the first mixed card-image test asked about the white field and returned `white`, matching the baseline's same ambiguity | `red` / `red` (PASS); same `white` answer to the ambiguous card prompt |
| Vision multi red+blue, video frames, image+text concurrent | PASS (`1. red 2. blue`, `a red rectangle`, image+text both served) | PASS (`red` / `blue`, `red rectangle`, image+text both served) |
| Needle recall 8K / 32K / 118K tokens | PASS (7,938 / 31,459 / 115,740 prompt tokens; exact codes) | PASS |
| Over-limit request (`131072+8192`) | HTTP 400 `context_length_exceeded`, not truncated | HTTP 400 same |
| 118K cache reuse | 14.07 s → **0.25 s**, 115,763 cached | 15.70 s → **0.23 s**, same cache hit |
| Concurrency 2 × 32K needles | PASS, 9.50 s wall | PASS, 10.73 s wall |
| MTP on vs off greedy parity | 3/3 exact (`4`, `Tokyo`, `AUTOROUND-PARITY`); no-MTP load 114.0 s | not run (Arm A comparator uses the existing pack) |

**Fixed quality gate** (24 probes: 12 greedy + 12 sampled; 40 tool calls)

| Arm | Greedy | Sampled | Total /24 | Tool calls /40 |
|---|---:|---:|---:|---:|
| Candidate AutoRound W4A16 | 11/12 | 10/12 | **21/24** | **40/40** |
| UD-Q4_K_XL baseline | 9/12 | 10/12 | **19/24** | **40/40** |

The candidate failed Q9 (count of sums of two positive squares) in both variants plus sampled Q10 (13326 vs 13358);
the baseline failed both greedy Q9/Q10/Q11 and sampled Q9/Q10. Under the pre-registered rule (candidate ≥
baseline on both suites), the **quality gate passes**. These are single-run reference-machine measurements, not a
claim about other quants or machines.

**Throughput Arms A/B** (4 writing prompts × 512 tokens, thinking off, temp 0, 3 repeats/cell)

The first run placed the AutoRound main GGUF/PLE on the CIFS staging share while the baseline was on local NVMe;
that measured 122.6/149.7 tok/s for the candidate and was **not** a clean format comparison. The matched local
retest below copies the AutoRound main GGUF + pack to local NVMe and the 38.15 GiB BF16 PLE table to local
`/media` storage; both arms then run with identical engine/config/layout/context/MTP from local disks.

| Concurrency | Candidate median tok/s (3 samples, local) | Baseline median tok/s (3 samples, local) | Delta | Candidate / baseline per-chat decode | Drafts |
|---:|---|---|---:|---|---|
| 1 | **144.4** (144.4, 144.9, 143.4; spread 1.0%) | **146.4** (146.2, 148.3, 146.4; spread 1.4%) | **−1.4%** | 155.5 / 158.3 tok/s | 61/60/59% vs 66/64/60% |
| 2 | **170.8** (168.6, 171.2, 170.8; spread 1.5%) | **173.8** (169.7, 174.0, 173.8; spread 2.5%) | **−1.7%** | 88.6 / 90.5 tok/s | — |

Moving the candidate from CIFS to local storage improved it from 122.6 → 144.4 tok/s (+17.8% at c=1) and
149.7 → 170.8 tok/s (+14.1% at c=2), and cut load time 118.0 → 58.0 s. The candidate is therefore at **throughput
parity within noise**, not ~14% slower. It still does **not** meet the pre-registered ≥ +10% win threshold, so the
throughput gate is **not a win** and no speed claim is made. Prompt-reading cells (5,443-token prompts) ran
~1.7–1.9 s per request on both arms in the original matched run; the fresh baseline prompt cell reused 543 prompt
tokens from its old disk cache and is excluded from the prompt comparison. Evidence:
`qualification-20261226/local-retest-20261226/`.

**One-card layout smoke (xe0 only, `parallel: 1`, same 131072 context/spec4/vision):** load 114.0 s, expert cache
10,240 slots (16.88 GiB), image reader on (`images: true`); greedy `2+2 → 4`, `8×8 → 64`, 28,076-token needle
returned its exact code in 5.22 s (5,495 tok/s prompt read), and solid-red image answered `red` in 1.18 s.
Evidence: `qualification-20261226/onecard/`.

### Phase 1 closure: local catalog, storage checks and remaining layouts (2026-12-26)

**2026-12-27 disk cleanup note:** the local GGUF main/PLE/mmproj copies and pack were removed from local XeWay model
storage to free disk for the vLLM-XPU safetensors checkpoint and other Intel-first work; the staged originals and
evidence remain under `/home/webadmin/model-staging/autoround/`. Re-run `tools/autoround_qwen4_pack.py` to restore the
local GGUF variant; the catalog entry remains local-only and reports missing local files until then.

Local catalog storage (installed on this reference rig; the PLE table is a symlink to `/media` so it stays local):
- `~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-AutoRound/` — main GGUF
  `addff6e3a8f0e07cd1431355ec6b9d4e5a7f9937edb8badf9286d85a3282c82e`, `mmproj-BF16.gguf` `356c7b6f57bf119fe993cfbe94461861af1f50a196c05f1cb2a2e81a41ebfad5`, `ple-bf16.gguf` symlink to
  `/media/webadmin/Models/autoround-local/ple-bf16.gguf` `762cea362e502be03031fa62619a092c94a51cf4192295d4558ffa78d30cb42e`;
- `~/.local/share/xestrata/packs/intel-qwen4-35b-a3b-autoround-w4a16/` — dense/experts pack, `mtp-rt` and tokenizer.
- `xeway get qwen4-35b-autoround W4A16` now recognizes this local variant (no Hub download) and writes the Qwen4
  config from the template; `xeway sizes qwen4-35b-autoround` reports `local files ready`.
- **Storage warning implementation:** `xeway` parses `/proc/self/mountinfo` and warns at config write and before start
  when main/`--ple-gguf`/pack/MTP/vision paths are on CIFS, SMB, NFS or another network filesystem; tests are in
  `tests/test_storage.py` (5 tests). `docs/INTEL_SUPPORT_CONTRACT.md` records the rule.
- **Source pins:** `source-files.json` records the pinned revision and all 39 source files (18 LFS SHA-256 OIDs,
  21 regular files; local sizes all match; 65,917,522,354 bytes).
- **Media-concurrency corners (layer split 20/20, parallel 2, local storage):** warm load 22.0 s; two concurrent
  image requests returned `red`/`blue`; video + text concurrent returned `a red rectangle` and `51`; 32K needle + image
  concurrent returned the exact needle code and `red`; post-corner text `8×8 → 64`. Evidence:
  `qualification-20261226/phase1-20261226/corners/`.
- **Replica layout (two cards, one engine per card, `parallel: 2`, local storage):** load 30.0 s; four concurrent
  requests returned `51`, `64`, `Tokyo`, `81`; vision returned `red`. Evidence:
  `qualification-20261226/phase1-20261226/replica/`. On frozen release `xeway-1.3.0` the `engine-qwen4_35b_a3b/`
  folder lacks `xestrata-device`, so the test supplied explicit per-replica `ONEAPI_DEVICE_SELECTOR` (`level_zero:0`,
  `level_zero:1`) and succeeded. `tools/make_release.sh` now copies `xestrata-device` into every geometry folder, and
  `xeway`'s replica layout writes per-replica selectors; the missing file is a frozen-release packaging bug fixed for
  the next release.
- **Not offered / untested limitations:**
  - **Tensor parallel:** not offered for this local variant (`no_tensor`); the external BF16 PLE table and TP halves
    were not built/qualified on this machine. Other Qwen4 families retain tensor parallel.
  - **Helper card:** attempted and failed (`GPU1 experts: no unclaimed experts remain`) because all 10,240 expert
    slots fit the first B70; not offered for this variant (`no_helper`). Evidence kept in
    `qualification-20261226/phase1-20261226/helper/`.
  - **Alchemist:** no separate Alchemist model qualification is planned; per the owner's direction (2026-12-27),
    Alchemist support follows the Intel support contract as-is (same engine/catalog path, dynamic fit/layout logic),
    without a dedicated per-variant Alchemist test run.
- **Reference oracle waiver:** the same-base HF logits/hidden-state oracle remains blocked by dense-oracle memory
  (~125 GB decompressed AutoRound vs 113.6 GB base; 91.7 GiB RAM). For this catalog promotion the accepted evidence is
  tokenizer parity (8 protocol + 6 text cases exact), 788/788 dense tensor cross-check (median 0.9999825), fixed
  quality 21/24 vs 19/24, tools 40/40, and matched local throughput parity. Full logits parity is not claimed and
  requires a larger-memory machine.

### Pinned XeWay Hub mirror (2026-12-27)

The verified upstream checkpoint (revision `98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d`, 39 files, 65,917,522,354 B,
14 safetensors) is mirrored publicly at **`XeWay/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`** for XeWay installs:
`diff -rq --exclude=.cache` against the staged upstream copy had no differences, the 18 LFS files match upstream
sizes, and the repo tree matches the manifest (40 files, 65,917,532,367 B including the new `README.md` and preserved
`UPSTREAM_README.md`). Commits: checkpoint `b38a63be26b74f03ac6e73922699e3d99c900333`, XeWay model card
`0df359abd7517c6695631ebb5054f29868cf10fd`, upstream README preservation
`8eae6e7049cf5b2b942d446e1f92f4694cc5ab51`; renamed/cleaned model card
`cb822ee9dae2b927d8eb4e04af7babe2d068f861` (final `cb822ee9…`). The `.cache/` download metadata is excluded.
The repo is public. `hf download XeWay/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound --local-dir
~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` restores the sidecar checkpoint; XeWay
still performs no automatic Hub download. After the account moved to Pro, the upload completed and storage
verification passed. Evidence:
`verification.json` (`safetensors_hub_mirror_2026_12_27`).

## Direct safetensors route through vLLM-XPU (investigated 2026-12-26)

The AutoRound checkpoint can be served **directly from its safetensors files by stock vLLM-XPU**, with no
GGUF conversion, no re-quantization and no compatibility patch. Tested image: stock
`vllm/vllm-openai-xpu:nightly` (digest `sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03`,
vLLM `0.35.0rc1.dev376+g899943466`, PyTorch `2.15.0+xpu`, Transformers `5.24.1`). The local
`vllm-xpu-qwen4:nightly-1207-int4` image also works and is the same vLLM build plus an online-int4 patch that this
checkpoint does not use. Evidence: `vllm-safetensors-20261226/` beside the artifacts (`summary.json`, probe JSONL,
container logs/inspects).

What vLLM loaded:
- architecture `Qwen4MoeForConditionalGeneration` maps to vLLM's `Qwen4ExpForConditionalGeneration`; the
  checkpoint's official `Qwen4Tokenizer` loads via `--trust-remote-code` (vocab 248,320);
- all 40 routed-expert MoE layers use `CompressedTensorsWNA16MoEMethod` → **`XPUExpertsWNA16 [w=int4, a=none]`**
  (the checkpoint's compressed-tensors pack-quantized symmetric W4A16 group-128 experts); the other 466 dense/
  attention/PLE linear layers stay BF16 (`unquantized [w=bfloat16]`);
- the BF16 MTP layer loads as `Qwen4ExpMTP` with
  `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'`;
- the 40.96 GB BF16 PLE table is served by `--engram-config '{"disk_offload": true}'` (rows read from checkpoint
  shards host-side; no 38 GiB pinned host allocation).

Minimal tested launch (stock image; works on CIFS checkpoint, local PLE shards tested faster):

```bash
docker run -d --name qwen4-vllm-autoround \
  --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path \
  --cap-add SYS_PTRACE -e CCL_ZE_IPC_EXCHANGE=pidfd -e CCL_SYCL_ALLREDUCE_ARC=1 \
  --group-add video --group-add render --ipc=host --shm-size 8g --memory 44g \
  -e ZE_AFFINITY_MASK=0,1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e TRITON_CACHE_DIR=/hf/triton-cache \
  -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  -v ~/.cache/huggingface:/hf \
  -v /home/webadmin/model-staging/autoround/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound-98de0d6:/model:ro \
  -p 127.0.0.1:33198:8000 vllm/vllm-openai-xpu:nightly /model \
  --served-model-name autoround-w4a16 --trust-remote-code --language-model-only \
  --tensor-parallel-size 2 --max-model-len 32768 --max-num-seqs 4 --dtype bfloat16 \
  --gpu-memory-utilization 0.85 --engram-config '{"disk_offload": true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 8000
```

Observed results (xe0+xe1 TP=2, WebAI-Mini left running on xe2):
- **Memory:** 10.89 GiB weights per GPU without MTP / 12.69 GiB with MTP-2; KV cache pool 552,960 tokens without
  MTP and 150,241 tokens with MTP-2 at 4096 context (graph profiling on). Startup ~2–3 min from CIFS, ~2 min from
  local shards; model weights load without conversion.
- **Critical flag:** do **not** add `--enforce-eager`. With it, XPU decode was CPU-bound at ~18–19 tok/s (GPU ~13%
  busy, container ~305% CPU). With default graphs and MTP-2, single-stream decode was ~106–132 tok/s on local PLE
  shards and ~82–107 tok/s from CIFS; a 512-token writing prompt measured 112.5 tok/s at concurrency 1 and 214.6
  tok/s aggregate at concurrency 4 (CIFS). The model card's `--moe-backend marlin` is CUDA-only and must not be
  passed on XPU.
- **Correctness:** greedy `2+2 → 4`, `17×23 → 391`, `Tokyo`, exact `AUTOROUND-VLLM-OK`; coherent 128/256/512-token
  generations; SSE streaming (TTFT 0.078 s, 130 tok/s decode); reasoning-low with reasoning content; qwen4 tool
  parser returned valid `tool_calls`; **40/40** fixed tool calls. Fixed 24-question probe at 32K context:
  **19/24** (10/12 greedy, 9/12 sampled; failures q9, q10, s5, s9, s10), equal to the UD-Q4_K_XL Arm A baseline
  (19/24) in its separate run; the GGUF AutoRound candidate measured 21/24.
- **Offload note:** copying the 9 PLE-containing checkpoint shards locally (~43 GiB) improved single-stream speed
  ~20–25% over CIFS disk-offload; the temporary copy was removed after testing. Default pinned-host PLE needs
  38.15 GiB host RAM and was not tried with WebAI-Mini running.
- **Scope caveats:** `--language-model-only` was used (vision tower not exercised in vLLM); contexts above 32768
  were not tested; these are single-run reference-machine measurements, not a frozen XeWay release qualification.
  Phase 2a now integrates this path into XeWay as `backend: vllm-xpu` with the local catalog variant
  `qwen4-35b-autoround-vllm`; see [VLLM_XPU_SIDECAR_IMPLEMENTATION.md](VLLM_XPU_SIDECAR_IMPLEMENTATION.md). Real
  GPU qualification through the XeWay lifecycle remains open.

## Capability status under `docs/MODEL_IMPLEMENTATION.md`

| Capability | Status | Evidence / blocker |
|---|---|---|
| Artifact conversion and host validation | PASS | Main GGUF, PLE, mmproj, pack built; conversion tests 5/5, dense cross-check 788/788, mmproj layout exact; source manifest 39 files/18 LFS pins created (`source-files.json`); local catalog variant and storage warning implemented and tested |
| Reference parity oracle / tokenizer goldens | WAIVED for promotion; oracle open | Official tokenizer parity exact for 8 protocol + 6 text cases; 788/788 dense tensors cross-checked; full HF logits/hidden-state oracle blocked by dense-oracle memory and not claimed (see waiver above) |
| Engine load smoke / prefill / decode | PASS (offered layouts) | 2026-12-26 matched qualification on xe0+xe1 layer split (20/20), 131072 context, spec4: load 58 s local (118 s CIFS); all basic/API/stream/tool/JSON/reasoning checks passed; context ladder 8K/32K/118K, over-limit refusal, cache reuse and 2×32K concurrency passed; one-card and replica layouts pass |
| Quality parity (24 reasoning / 40 tool probes, reference tolerances) | PASS (vs Arm A, single run) | Fixed gate: candidate 21/24 (11/12 + 10/12) vs UD-Q4_K_XL 19/24 (9/12 + 10/12); tools 40/40 both; pre-registered candidate ≥ baseline rule satisfied |
| Throughput Arms A/B | NO WIN (parity) | Local-disk matched decode 3 repeats: candidate 144.4 vs baseline 146.4 tok/s at n=1 (−1.4%); 170.8 vs 173.8 at n=2 (−1.7%), within noise; below the ≥+10% win gate. Earlier CIFS run (−13.5%/−14.0%) was storage-confounded and superseded |
| Context/concurrency/layouts/MTP/vision | PASS for offered layouts; limitations recorded | 131072 context, 8K/32K/118K needles, 118K cache reuse, 2×32K concurrency, spec4 drafts, no-MTP/spec4 exact greedy parity, vision single/multi/video, media-concurrency corners (two images, video+text, 32K needle+image), one-card, layer split and two-card replicas pass. Tensor parallel and helper card are not offered for this variant; Alchemist follows the support contract as-is without a dedicated test run |
| Catalog/templates/config/docs advertisement | ADVERTISED (local variant) | `qwen4-35b-autoround` in `CATALOG`, Qwen4 template family list and `MODELS.md`; local artifact paths and storage warning documented; quality/parity claims only, no speed-win claim |

## Next steps

1. ~~GPU load smoke / matched capability + quality/throughput qualification~~ — **completed 2026-12-26** as
   recorded above: quality/tool gate passes; throughput is parity within noise after the local-storage retest
   (not a ≥+10% win).
2. ~~Local-storage checks, catalog/config integration, one-card/layer-split/replica layouts, media-concurrency
   corners~~ — **completed 2026-12-26** as recorded in Phase 1 above. Tensor parallel and helper card are explicit
   limitations (`no_tensor`, `no_helper`) rather than unqualified offers.
3. **Reference parity:** complete the same-base HF logits/hidden-state oracle on a machine that can hold the
   decompressed AutoRound (or base BF16) oracle, pre-register numerical tolerances, and compare per-layer/logits
   with greedy-token agreement. The tokenizer/template side already matches exactly for the tested cases.
4. **Intel-specialization next steps:** AutoRound W4A16 is Intel's accuracy-tuned format and now demonstrates a
   quality advantage (21/24 vs 19/24) at throughput parity when stored locally. Given the engine's Intel-first goal,
   prioritize Intel-native paths: local/NVMe artifact storage for large BF16 PLE tables, native W4A16/compressed-
   tensors or vLLM-XPU sidecar support, and Intel-specific quant formats instead of treating generic GGUF as the
   only shape.
5. **Hardware/scale follow-ups:** run the variant on an Alchemist card (unmeasured here), consider tensor-parallel
   halves for external-PLE artifacts where disk/layout is available, and close the remaining frozen-release packaging
   follow-up (fixed in `tools/make_release.sh` for the next release).
6. **Native Intel pack (Phase 2b):** `tools/autoround_qwen4_native.py` now writes the GGUF-free native pack with
   optional native Q8_0 dense rows (`--q8-dense`), native `mtp-rt/` drafts and native `vision.safetensors`, and the
   local catalog variant `qwen4-35b-autoround-native` (displayed as **XeWay Native**; current tier INT4) reads it
   from `MODELS_DIR`; see
   [XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md](XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md). The catalog quant plan lists
   AutoRound INT8, INT4, INT3 and INT2: INT4 is the current pack, the other three are planned and not built yet.
   **Upstream availability check (2026-12-27):** `intel-ai` publishes Qwen4 AutoRound checkpoints for W4A16, MXFP4,
   MXFP8 and MXFP4-Tuning; no INT8/INT3/INT2 checkpoint is published.  Those tiers require AutoRound calibration from
   the base BF16 model, not requantization of the W4A16 pack.
   Engine smoke and host tests pass; full GPU quality/context/concurrency/throughput qualification and release
   packaging remain before any promotion or speed claim.
