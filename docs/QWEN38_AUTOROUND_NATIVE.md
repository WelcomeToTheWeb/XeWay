<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# Qwen3.8-Flash-Next — XeWay Native AutoRound INT4/INT3/INT2 packs

Updated: 2026-12-27. This record covers the GGUF-free XeWay Native pack for **Qwen3.8-Flash-Next** (the
`qwen4exp` architecture at 48 trunk layers + 1 MTP block, hidden 2560, 512 routed experts, 10 active, latent MoE,
PLE n-gram table, lightning indexer and Qwen3-VL vision). The pack is built by XeWay's own
`tools/autoround_qwen4_native.py` from one checkpoint's own tensors; no other model's quantization or PLE table is
mixed into it.

## Source pin

- **Checkpoint:** `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`
  revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897` (license: Qwen; GPTQ `auto_round:auto_gptq` group-128
  symmetric routed experts; BF16 dense, BF16 PLE n-gram shards and BF16 Qwen3-VL vision tensors).
- **Weights used:** the checkpoint's own 48×512 routed-expert `qweight`/`scales`/`qzeros` triplets, BF16 dense and
  MTP tensors, its own 128 shards of BF16 PLE (`ngram_embedding`, 320,001,536 rows × 160), and its own vision
  tensors. The writer does not read another model's weights or another model's PLE table.

## Pack format

The pack is the existing `xeway-native-auto-round-v1` layout (`xeway_model.json` + `model.meta`, `dense.bin` +
`index.txt`, `experts.bin` + `native_experts.txt`, raw `ple.bin`, `mtp-rt/`, `vision.safetensors`, `tokenizer/`);
no GGUF weight or metadata shard is written. Geometry is `flash_next` (48 blocks + MTP = 49).

- **INT4 (`AutoRound4`, type `0x58530006`):** each routed-expert group of 128 values keeps the checkpoint's packed
  AutoRound words (16 little-endian int32 words = 64 code bytes) and its one FP16 scale (66 B/128 values =
  4.125 bpw), transposed from GPTQ `[in/8, out]` column-major words into row-major `[out, in/128, 66]` blocks without
  requantization. The writer validates every `qzeros` word is symmetric `0x77777777`.
- **INT3 / INT2 (`AutoRound3` type `0x58530008` / `AutoRound2` type `0x58530009`):** quantized by the same native
  writer from the same checkpoint's own AutoRound INT4 expert weights (dequantized `(code - 8) * scale`, then
  group-128 affine 3-bit/2-bit codes with FP16 scale+bias). No FP8 or other-model tier source is used.
- **Dense/head:** native Q8_0 rows (`kNativeQ8Rows`) for eligible projections and the Q8_0 head; embedding, norms,
  router/HC/indexer/GDN small tensors stay BF16/F32/F16 as the engine requires.
- **PLE:** `Q8_0` rows quantized by XeWay from the checkpoint's own BF16 PLE table (`ple.bin`, 320,001,536 rows ×
  170 B = 54,400,261,120 B); `qwen4exp.ple.format = Q8_0`.
- **MTP:** native `mtp-rt/` built from the checkpoint's own BF16 MTP layer (Q8_0 draft experts).
- **Vision:** `vision.safetensors` built from the checkpoint's own BF16 Qwen3-VL tower with `qwen3vl_merger`
  metadata (2560 projection dim).
- **Tokenizer:** the engine `tokenizer/` is generated from the checkpoint's own HF tokenizer.  The checkpoint marks
  the protocol literals `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and
  `</tool_response>` as added tokens with `special=false`.  Hugging Face still matches every added token whole, but
  the engine's type-1 tokens go through BPE; `make_tokenizer` promotes the added tokens that appear in the chat
  template to CONTROL (type 3), so rendered prompts and generated tags use the checkpoint's token IDs 248058/248059
  and 248066–248069 instead of splitting them into byte pieces.

## Artifact staging

Private Hugging Face staging repositories (created from the XeWay account, private; no public upload without
sign-off):

| Tier | Hub repository (private) | Pack contents |
|---|---|---|
| INT4 | `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4` | complete pack: 16 payload files + `xeway_model.json` (17 files), 127,149,168,097 B including the 6,319 B manifest; manifest SHA-256 `fc730b7febd3674763559f8959f811d53327d4297e9981ffe18d56f8e1f40cbf`; pack commit `23638005d2518868be179177ebb5054cb67e0cc3` (final model-card commit `92f3c3ac8934a16d3faad9a24d60e38f7017e832`) |
| INT3 | `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT3` | complete pack: shared INT4 dense/PLE/MTP/vision/tokenizer hardlinked materialised in the repo, own `experts.bin` (AutoRound3), manifest; commit `be01cd8ef0ddfdac92d460b3342557529f1e8be1` (16 payload files + manifest, 113,937,110,727 B; manifest SHA-256 `0c1704901b323c029d8590e705ee96df33f2fdf1def9008b7241e1251b7f70fc`) |
| INT2 | `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT2` | complete pack: shared INT4 dense/PLE/MTP/vision/tokenizer hardlinked materialised in the repo, own `experts.bin` (AutoRound2), manifest; commit `903266cbd555e5ac6c3c3b2b5ad2dc55b57a40d9` (16 payload files + manifest, 98,837,616,321 B; manifest SHA-256 `fa179d3c08e0ba2acf50e831f5a8597c881ad1a5ca3640366345cc3880ba40e9`) |

The INT3/INT2 packs are built by `tools/autoround_qwen4_native.py` from the same source checkpoint's own AutoRound
INT4 experts (`--tier-model` same checkpoint, `--reuse-pack` the INT4 pack); they never read FP8 or another model's
weights.  Their shared files are symlinks locally during the build and are converted to hardlinks before upload so
each staged repository is a complete self-contained pack.

The TUI has **one XeWay Native entry per family**: `qwen38-flash-next-autoround-native`, with INT4/INT3/INT2 tier
tiles (the existing GGUF variants stay unchanged).  Each tier carries its prebuilt repo pointer and pinned revision
and downloads the staged pack with private Hub token auth into `MODELS_DIR` without re-running quantization; its
config uses the pack's own `--mtp mtp-rt`, `vision.safetensors` and `tokenizer/`.  The uninstalled tiles report the
staged pack byte size in the quants column instead of 0 GB.

## Qualification evidence

All runs used local storage (`/media/webadmin/Models/offload`, ext4 SSD), one Arc Pro B70 `xe0`, XeWay dev engine
`/home/webadmin/XeWay/build/nemochonk-ar/xestrata-engine` (`xe0.2.23-3`, SHA-256
`9fe728ecec97143d51d0e9cf8315567d71d11aca9bf3cc1c25cec4b8337873b0`), `--max-context 32768`, `--kv int8`,
`--mmap-experts`, `--ple-io direct`, MTP `--spec 4 --draft mtp`, dynamic CPU vision sidecar.  Production stayed on
`xe2:32124` and was verified ready after each run (`python3 xeway status`).  Evidence:
`/home/webadmin/model-staging/autoround/qwen38-flash-next-w4a16-xeway/`.

| Check | Native INT4 | Matched Unsloth `UD-Q4_K_XL` baseline |
|---|---|---|
| Basic (math, capital, SSE stream, Anthropic API, vision) | **5/5** | **5/5** |
| Bench config | parallel 2, prefill 4096, resident budget 52 GiB (matched runs; 40 GiB earlier gave native 31.2/35.4) | parallel 2, prefill 4096, resident budget 52 GiB |
| Bench decode (median of 2 repeats, 4 prompts) | **c=1 38.2 tok/s (37.2, 39.2); c=2 40.9 tok/s (40.9, 41.0)** (load 166.1 s) | **c=1 29.6 tok/s (30.4, 28.8); c=2 30.5 tok/s (30.6, 30.4)** (load 172.1 s; +29% / +34% for native) |
| Tier verification | INT3 / INT2 expert layer0-expert0 + layer47-expert511 gate bytes exact vs source re-quantization; files/meta/PLE/vision ok | same baseline GGUF | 
| INT3 / INT2 basic smoke | **5/5** each (math, capital, SSE stream, Anthropic API, vision; INT3 load 322.1 s under concurrent uploads/build, INT2 load 266.1 s) | — |
| Fixed 24-question quality probe (thinking on, max 24576) | **19/24** (greedy 10/12 + sampled 9/12; failures q4, q9, s9, s10, s11; 5147.6 s) | **20/24** (greedy 9/12 + sampled 11/12; q9, q10, s9 wrong, q11 timed out at 1200 s; answered-only failures q9, q10, s9) |

Baseline notes: a proper Unsloth MTP runtime was made from the repository's own `MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`
with `engine/tools/mtp_rt_gguf.py` (the tool now accepts Unsloth's separate `hc_<g>_down.weight` /
`hc_<g>_inject.weight` tensors as well as combined `hc_<g>_down_inject.weight`).  The baseline quality probe used a
52 GiB resident budget in its final sampled segment (native used 40 GiB); the matched bench above uses 52 GiB for
both arms, while an earlier native 40 GiB bench run scored 31.2 / 35.4 tok/s.  All answers are scored by the same
fixed probe and seeds.  The baseline's q11 answer timed out at the probe's 1200 s request limit and is counted as not
answered; native q11 finished in 393 s.  These are one-card measured results only; smaller-VRAM, multi-card and
Alchemist shapes remain unmeasured (the catalog does not cap by this machine).  Until the frozen-release gates pass
the variants remain staged/local-only, not release-qualified defaults.  The local source checkpoint, INT4/INT3/INT2
packs, Unsloth baseline and build scratch directories were removed on 2026-12-28 after staging and testing; the
private Hub repositories hold the complete packs and the small evidence directory above is kept.
