# XeWay model families

Everything XeWay can run: each family, each model (whose build of it) and every quant on Hugging Face, with what
it needs and whether it fits, plus how fast the models ran on the reference machine.

In the terminal UI the same catalog is **3 Models** (Families › Models › Quants, each quant marked for *your*
machine). From the command line: `xeway families`, `xeway sizes FAMILY` and `xeway recommend ID`.

**Supported hardware:** Intel Arc only — Alchemist (A-series) and Battlemage (B-series), across supported card counts
and VRAM sizes. NVIDIA and AMD are out of scope. See the
[Intel-only support contract](docs/INTEL_SUPPORT_CONTRACT.md).

## How to read the numbers

**The quant tables** list what each repository offered when this file was written (`xeway sizes` asks again).

- **Download** is the files' size; **In memory** is what the model holds while it runs (its per-layer table, where it
  has one, stays on the SSD), before the context's KV cache.
- **1 card / 2 cards** say whether the quant fits the reference machine (32 GB cards, 96 GB of RAM) that way, and
  the suggested start: context × chats at once. **✓** everything in VRAM; **~** it runs, with part of the experts in
  RAM (slower); **✗** it does not fit, and why. The suggestion is conservative (the KV cache kept to a small share of
  VRAM); the setup's Parameters step shows what more context or more chats would cost.
- A dash means no supported or measured layout is listed. Card counts are fit decisions, not fixed architecture
  rules; a newly offered count is a host-fit candidate until that runtime layout is qualified. Benchmark rows name
  only the setups actually measured.

**The benchmark tables:**

- **Decode** is how fast the answer is written, in tokens per second (tok/s), for one chat unless the row says
  otherwise. **Prefill** is how fast the prompt is read.
- **Reference machine:** 2× Intel Arc Pro B70 (32 GB each), Intel Core i7-14700K, Ubuntu 26.04 (kernel 7.0).
  Most runs had 48 GB of DDR5 RAM; the Qwen4-35B-A3B runs and the quant tables' fit had 96 GB.
- **Storage:** qualified benchmark and qualification runs use local storage, never CIFS/SMB/NFS network shares. A
  number measured from a network share is a storage experiment, not a comparable model result. Each benchmark record
  names its release, engine hash, layout, context, concurrency, and storage where applicable.
- The runs used made-up prompts (random words, needle-in-a-haystack tests), mostly one run per row. Treat the
  numbers as a guide, not as guarantees. Decode moves by about ±5% between runs.
- **Quality** is the score on a private set of 24 hard reasoning questions (12 × 2 variants), with the same probe
  used for every model. **Tools** is the number of correct tool calls out of 40.
- Decode is at temperature 0 (greedy) unless marked *sampled*. Most models are served with temperature 1; that
  lowers MTP draft acceptance, so sampled decode is roughly 10–35% slower than greedy.

## Quick comparison

| Family | Engine | Cards | RAM | Decode, 1 chat | Prefill | Vision | Max context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | `engine-qwen4_35b_a3b/` | 1 | 32 GB+ | 118–128 tok/s (MTP) | 3,273 tok/s | images + video | 1M |
| [Qwen3.8 Flash-Next](#qwen38-flash-next) | `engine/` | 1–2 | 48–64 GB | 71–94 tok/s (MTP) | 1,567–1,700 tok/s | images + video* | 256K |
| [DeepSeek-V4.1-Flash-1214](#deepseek-v41-flash-1214) | `engine/` (1.4.0+) | 1–N | 32 GB+ | not measured | not measured | — (engine gap) | 1M |
| [Hy4.1-Flash (AngelSlim)](#hy41-flash-angelslim) | `engine/` (`xeway-1.3.2-hy41`, BUILDINFO `hy4flash`, `hy4flash-mtp`) | 1–3+ (dynamic 1..N fit) | 64–96 GB+ | 23–26 tok/s (3× B70 MTP; up to 43 tok/s warm); 20–22 tok/s base | 321–397 tok/s (3× B70); 40–98 tok/s (2× B70) | blocked: no pinned projector (image gen ✓) | 128K verified (1M metadata) |
| [NemoChonk Nano](#nemochonk-nano) | `engine/` (1.2.0+) | 2 | 16 GB+ | 79–93 tok/s (MTP; +5–13% in 1.3.0) | 2,146–2,929 tok/s | — | 128K |
| [Muse Glimmer 1.5](#muse-glimmer-15-experimental) (experimental) | `engine/` (1.3.0, BUILDINFO `glimmer`) | 1–2 | 32 GB+ | 31–35 tok/s base, 36–48 tok/s (DFlash2) | 1,370–1,510 tok/s (19K–125K) | images + video (GPU/dynamic) | 128K verified (1M metadata) |
| [Inkling-2-Mini](#inkling-2-mini) | `engine/` | 1 | 16 GB+ | 26–29 tok/s | 150–171 tok/s | — | 32K |
| [SenseNova-Loop-9B](#sensenova-loop-9b) | `engine/` | 1 | 16 GB+ | not measured | not measured | images | 512K |
| [GLM-5.3-Flash](#glm-53-flash-experimental) (experimental) | `engine/` | 2 | 96 GB | 13 tok/s | 152 tok/s | — | — |

\* Vision on Flash-Next needs a variation that ships a vision encoder (Swift 1.5, ISTA-DASLab, DavidAU, huihui Swift,
Unsloth UD — its repository now ships `mmproj-BF16.gguf` — and huihui-ai's copies, whose repository ships
`mmproj-Qwen3.8-Flash-Next-BF16.gguf` and `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf`).

"Cards" means 32 GB Intel Arc cards. Smaller Arc cards (B580 12 GB, B60 24 GB, A770 16 GB) also work: more of the
model then sits in RAM and it runs slower. Use `xeway sizes` to see what fits.

---

## Qwen4-35B-A3B

35B parameters with 3B active per token: Qwen3.8 Flash-Next's design at a smaller size. The whole model fits on one
32 GB card. It has its own MTP draft layer, reads pictures and video, and supports up to 1M tokens of context. It
needs the second engine build (`engine-qwen4_35b_a3b/` in the release), which `./install.sh` builds by default.

### Qwen4-35B-A3B (Unsloth UD)

`qwen4-35b-unsloth` · by Qwen; Unsloth's quantizations · [huggingface.co/unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · Apache-2.0

35B, 3B active, on one card; Flash-Next's design at a smaller size; up to 1M context; its own MTP drafts; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ1_S | 21.3 GB | 9.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ1_M | 22.3 GB | 10.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_XXS | 23.4 GB | 11.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_XS | 24.5 GB | 12.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_S | 25.5 GB | 13.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ2_M | 26.6 GB | 14.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q2_K_XL | 27.7 GB | 15.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ3_XXS | 28.7 GB | 16.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant, the bring-up size: 16.0 + 10.7 GiB (n-gram table) |
| UD-IQ3_S | 29.8 GB | 17.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q3_K_XL | 30.9 GB | 18.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-IQ4_XS | 32.0 GB | 19.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit i-quant: 19.1 + 10.7 GiB |
| UD-IQ4_NL | 33.1 GB | 20.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_S | 34.2 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_M | 35.2 GB | 22.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q4_K_XL | 36.2 GB | 23.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit: 23.0 + 10.7 GiB |
| UD-Q5_K_S | 41.3 GB | 24.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q5_K_M | 42.4 GB | 25.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q5_K_XL | 43.2 GB | 25.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 25.9 + 14.3 GiB |
| UD-Q6_K | 50.9 GB | 27.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| UD-Q6_K_XL | 52.2 GB | 28.4 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 6-bit: 28.4 + 20.3 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 35.6 + 20.3 GiB, two cards |
| UD-Q8_K_XL | 62.3 GB | 37.7 GiB | ~ 256K × 1 | ✓ 128K × 6 | untested size |

### Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO)

`qwen4-35b-gsq` · by Qwen; GSQ-RCO quants by ISTA-DASLab · [huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · Apache-2.0

The original model in 2.75 to 3.5 bits, each tensor's type chosen by a search; IQ3_XXS scores as the full model in its authors' tests; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_S | 35.1 GB | 12.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 2.75 bits, the smallest: 12.5 + 20.3 GiB (n-gram table) |
| IQ3_XXS | 37.3 GB | 14.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3.25 bits, its authors' best: 14.5 + 20.3 GiB |
| IQ3_S | 38.4 GB | 15.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3.5 bits: 15.5 + 20.3 GiB |

Every size uses the repository's one Q8_0 n-gram table (21.8 GB of the download). It is the same file as in Unsloth's
Q6 and Q8_0 sizes, so it is linked, not downloaded, when one of those is installed. The repository's fourth size,
Q2_K_XL, is not offered: the engine has no GPU kernel for one of its layers. Checked from the files' headers; not run
on a GPU yet.

### Swift Qwen4-35B-A3B (UkisAI)

`qwen4-35b-swift` · by UkisAI's fine-tune of Qwen4-35B-A3B, Unsloth's quantization recipe · [huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) · Apache-2.0

Thinks shorter (about half the thinking tokens on Terminal-Bench 2.1 by its authors' numbers, its scores at or above the original's in most tests); made for effort xhigh; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_XXS | 23.4 GB | 11.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ2_S | 25.5 GB | 13.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q2_K_XL | 27.7 GB | 15.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ3_XXS | 28.7 GB | 16.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant: 16.0 + 10.7 GiB (n-gram table) |
| IQ3_S | 29.8 GB | 17.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q3_K_XL | 30.9 GB | 18.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| IQ4_XS | 32.0 GB | 19.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit i-quant: 19.1 + 10.7 GiB |
| IQ4_NL | 33.1 GB | 20.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_S | 34.2 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_M | 35.2 GB | 22.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q4_K_XL | 36.2 GB | 23.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit, its authors' everyday pick: 23.0 + 10.7 GiB |
| Q5_K_S | 41.3 GB | 24.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q5_K_M | 42.4 GB | 25.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q5_K_XL | 43.2 GB | 25.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 25.9 + 14.3 GiB |
| Q6_K | 50.9 GB | 27.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| Q6_K_XL | 52.2 GB | 28.4 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 6-bit: 28.4 + 20.3 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 35.6 + 20.3 GiB, two cards |
| Q8_K_XL | 62.3 GB | 37.7 GiB | ~ 256K × 1 | ✓ 128K × 6 | untested size |

The n-gram tables are Unsloth's own files: they are linked when an Unsloth size with the same table is installed.
Checked from the files' headers; not run on a GPU yet.

### Qwen4-35B-A3B Unbound (nokeep labs)

`qwen4-35b-unbound` · by nokeep labs' uncensored fine-tune of Qwen4-35B-A3B · [huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) · Apache-2.0

Uncensored, for roleplay, writing and daily use (0.2% refused in its authors' own test); it answers harmful requests too, with no safety layer of its own; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_M | 25.5 GB | 13.0 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 2-bit i-quant, the smallest: 13.0 + 10.7 GiB (n-gram table) |
| RCO-IQ3_XXS | 27.1 GB | 14.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit, types chosen per tensor: 14.5 + 10.7 GiB |
| IQ3_XXS | 27.9 GB | 15.3 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant: 15.3 + 10.7 GiB |
| RCO-IQ3_S | 28.1 GB | 15.5 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit, types chosen per tensor: 15.5 + 10.7 GiB |
| Q3_K_S | 28.6 GB | 15.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit: 15.9 + 10.7 GiB |
| Q3_K_M | 29.7 GB | 16.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit: 16.9 + 10.7 GiB |
| IQ3_M | 31.5 GB | 18.6 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant, some layers 4 and 5-bit: 18.6 + 10.7 GiB |
| IQ4_XS | 32.2 GB | 19.3 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit i-quant: 19.3 + 10.7 GiB |
| Q4_K_S | 35.8 GB | 20.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit: 20.2 + 13.1 GiB |
| Q4_K_M | 37.3 GB | 21.6 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit, its authors' everyday pick: 21.6 + 13.1 GiB |
| Q5_K_M | 43.1 GB | 25.9 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 25.9 + 14.3 GiB |
| Q6_K | 53.3 GB | 29.4 GiB | ~ 256K × 1 | ✓ 128K × 6 | 6-bit: 29.4 + 20.3 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 35.6 + 20.3 GiB, two cards |

IQ2_M, IQ3_XXS, Q3_K_M, IQ3_M, Q4_K_M, Q5_K_M and Q6_K store the two halves of some experts in different types. They
need an engine release built from this version or a later one; with an older release they are not listed. The n-gram
tables are linked, not downloaded, when a model with the same one is installed. Q4_K_M was run on
one B70 and on two (2026-12-12); the other sizes are checked from the files' headers, not run on a GPU yet.

### Qwen4-35B-A3B W4A16 AutoRound (Intel, local)

`qwen4-35b-autoround` · Intel AutoRound W4A16 experts, local BF16 PLE and converted GGUF/pack · source: `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` · Apache-2.0

Intel's accuracy-tuned W4A16 experts converted locally to XeWay's Qwen4 GGUF path (Q4_0 experts, Q8_0 head, BF16 dense);
pictures and video. This is a **local artifact**: prepare it with `tools/autoround_qwen4_pack.py` into
`models/intel-Qwen4-35B-A3B-W4A16-AutoRound/` and `packs/intel-qwen4-35b-a3b-autoround-w4a16/`; keep the main GGUF, pack
and 38.2 GiB BF16 PLE table on local NVMe/SSD, not CIFS/SMB/NFS. Then `xeway get qwen4-35b-autoround W4A16` writes
its config.

✓ Vision · ✓ Video · – Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| W4A16 | 65.7 GB | 22.2 GiB | ✓ 128K × 1 | ✓ 128K × 2 | AutoRound W4A16 experts + BF16 PLE (38.2 GiB on SSD) |

**Measured** (2× Arc Pro B70, frozen release `xeway-1.3.0`, local storage): fixed quality **21/24** vs UD-Q4_K_XL
**19/24**; tools **40/40** both. Matched decode median (3 repeats): **144.4 vs 146.4 tok/s** at 1 chat (−1.4%) and
**170.8 vs 173.8 tok/s** at 2 chats (−1.7%) — throughput parity within noise, **not a speed win**. One-card layout:
28K needle exact and image `red`; layer-split media-concurrency corners pass (two images, video+text, 32K
needle+image); two replicas on two cards served four concurrent requests plus vision. Tensor parallel is not offered
for this variant yet. Full evidence and limitations:
[`docs/AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md`](docs/AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md).

### Qwen4-35B-A3B XeWay Native (AutoRound, local)

`qwen4-35b-autoround-native` · XeWay Native pack with AutoRound quantization · source: `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` · Apache-2.0

The same AutoRound checkpoint packed directly from safetensors by `tools/autoround_qwen4_native.py` into a
self-contained native directory (`xeway_model.json`, `dense.bin`, **AutoRound4 group-128** `experts.bin` — the
checkpoint's unchanged packed words plus one FP16 scale per 128 values, 4.125 bpw — Q8_0 `ple.bin`, native
`mtp-rt/` and `vision.safetensors`; no GGUF weight or metadata shard). Keep the pack on local NVMe/SSD. `xeway get`/the TUI can download the public upstream checkpoint and run
`tools/autoround_qwen4_native.py` automatically (resume, disk check, SHA-256 verification; source checkpoint kept for
rebuilds); `xeway self-update`/TUI `U` updates the XeWay program from GitHub Releases. The frozen
INT4 pack is at `/home/webadmin/xeway-native-auto-round-ar4-v1` (44.2 GB total; experts **16.61 GB**, 8.33% smaller
than Q4_0 repack; per-file SHA-256 in `xeway_model.json`), linked at
`~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-AutoRound-native`; rebuild with
`python3 tools/autoround_qwen4_native.py --model <checkpoint> --out <dir> --q8-dense --mtp-experts q8_0 --ple-format q8_0 --expert-tiers tools/tier_plans/qwen4-35b-autoround-ar4.json`.
`xeway get qwen4-35b-autoround-native INT4` writes a config that reads only `--pack`, with the pack's native MTP
drafts and dynamic vision.  One XeWay Native catalog entry (`qwen4-35b-autoround-native`) carries the INT4, INT3
and INT2 tiles; staged public repositories are `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` (INT4, rev `64a617d1…`),
`XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3` (rev `ebbc2d03…`) and
`XeWay/Qwen4-35B-A3B-AutoRound-Native-INT2` (rev `ed71770a…`).  The INT3/INT2 packs are derived from the same
AutoRound checkpoint's own INT4 expert weights, not another model's quantization; their complete staged packs are
downloaded directly by the TUI/`xeway get`.

**Qualified 2026-12-27** (one Arc Pro B70 `xe0`, local NVMe, 131K context, rebuilt frozen release
`xeway-1.3.0-native-rc1`, engine SHA-256 `ce7fd1a4...` with the native `XESTRATA_HC_Q8` dense path): 131K core
**20/20**, tools **40/40**, MTP on/off parity **3/3**, vision **4/6** (the known red-rectangle-on-white ambiguity,
same encoding as the GGUF reference). Fixed 24-question probe after seeded deterministic mode: **22/24** (greedy
11/12 + sampled 11/12; only q9/s9 fail) vs matched UD-Q4_K_XL **21/24**; deterministic greedy-24 comparison
**20/24 vs 20/24**. Seeded requests (`seed=N`) now fix the verify windows and disable lookup/copy-edit drafts so the
same seed replays the same sampled text; greedy seedless requests still use the cost-aware window policy. Matched
decode with the HC_Q8 dense path: **161.2 tok/s c=1 / 203.2 c=2** vs baseline **148.2 / 189.6** (**+8.8% / +7.2%**),
prompt cells 1.68–1.88 s vs 1.85–1.97 s, load 30.01 s. The earlier pre-HC_Q8 measurement was 150.5 / 189.3
(+1.6% / −0.2%, parity); see the ablation in the format doc.

**Two-card tensor parallel (2026-12-27, `xe0`+`xe1`, final release `106f9f25…` single / `8b7facf1…` tp2):** the
halves are built by `engine/tools/native_pack_half.py` (`xeway set <id> layout tensor` or `xeway halves ID`; ~24 GB
extra local disk).  Load **24.01 s**, parity **3/3**, core **20/20**, tools **40/40**, vision **4/6**, fixed
quality **21/24** (11/12 + 10/12; failures q9/s9/s10) vs baseline 21/24 and single-card 22/24, deterministic greedy
**20/24 vs 20/24**.  Matched decode **188.3 tok/s c=1 / 232.6 c=2** vs single-card **161.2 / 203.2**
(**+16.8% / +14.5%**) and baseline **148.2 / 189.6** (**+27.1% / +22.7%**); prompt cells **1.96–2.23 s** (slower
than single-card 1.68–1.88 s) — the usual TP trade-off.  Layer split (20/20) and two single-card replicas are
smoke-tested; the helper-card layout is offered and smoke-tested (load 40.02 s, 2/2); 4/6/8-card pairs and Alchemist
are unmeasured/code-only. Evidence and
format details: [`docs/AUTOROUND4_NATIVE_FORMAT.md`](docs/AUTOROUND4_NATIVE_FORMAT.md).

| AutoRound tier | Status |
| --- | --- |
| INT8 | `AutoRound8` native expert kernel implemented and parity-tested; local FP8-derived pack built (`ar8`), catalog tile planned pending AutoRound-calibrated checkpoint + quality gate |
| INT4 | **current native pack** — AutoRound4 group-128 experts, Q8_0 dense/PLE/head, Q8_0 draft, native vision |
| INT3 | `AutoRound3` native expert kernel implemented and parity-tested; staged from Qwen4's own AutoRound INT4 experts at `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3` (40,649,581,590 B pack; manifest `4f17d8a4…`); catalog tile wired prebuilt; full quality/speed gate open |
| INT2 | `AutoRound2` native expert kernel implemented and parity-tested; staged from Qwen4's own AutoRound INT4 experts at `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT2` (36,623,049,695 B pack; manifest `f91dc6ef…`); catalog tile wired prebuilt; full quality/speed gate open |
| MXFP4 | `kNativeMxfp4` native writer/kernel qualified: 20/24 fixed quality, 155.7/202.2 tok/s c=1/c=2; catalog/TUI selectable (AR4 remains primary) |

### Qwen4-35B-A3B XeWay Native MXFP4 (AutoRound, local)

`qwen4-35b-autoround-mxfp4-native` · XeWay Native pack with AutoRound MXFP4 experts · source: `intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound` · Apache-2.0

A second native pack from the upstream MXFP4 checkpoint (revision `2e67c19a…`): routed experts stay in the native
`kNativeMxfp4` BlockX8 layout (E2M1 codes, E8M0 scale per 32 values, 4.25 bpw; **17.11 GB** experts), the PLE table is
decoded from the checkpoint's MXFP8 shards into Q8_0 (`21.76 GB`), dense/head/MTP/vision are the same native forms.
Pack at `/home/webadmin/xeway-native-auto-round-mxfp4-v1` (`44,676,106,912 B`, 16 files, manifest SHA-256
`ed6581643101ee709bd92fa6b097473f2916ee3fa5655162c37d803be9e02f58`), linked at
`~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-MXFP4-AutoRound-native`. The TUI/catalog family downloads the
public checkpoint and runs the packer automatically; `xeway get qwen4-35b-autoround-mxfp4-native MXFP4` writes the
config once ready.

**Qualified 2026-12-27** (one B70 `xe0`, local NVMe, 131K, spec4 MTP, batch 2; build engine `91f94cde…`, evidence
`ar4-qual-20261227/mxfp4_qual/`): parity **3/3**, load **28.02 s**, core **20/20**, tools **40/40**, vision **6/6**,
quality **20/24** (greedy 11/12 + sampled 9/12; failures q9/s9/s10/s11) vs AR4 22/24 and baseline 21/24;
deterministic greedy-24 20/24. Decode **155.7 tok/s c=1 / 202.2 c=2** (prompt cells 1.53–1.88 s) vs AR4
**161.2 / 203.2** and baseline **148.2 / 189.6** — +5.1%/+6.6% over baseline, about 3% slower at c=1 and equal at
c=2 vs AR4. Frozen release `release/xeway-1.3.0-native-rc2` (engine `6c20b085…`, tp2 `dd957faa…`) smoke-loaded it
in 28.02 s (`mxfp4_qual/release_smoke/`). **Trade-off:** slightly lower fixed-probe quality than AutoRound INT4, so
**AR4 remains the primary native pack**; MXFP4 is the qualified alternative for the upstream MXFP4 checkpoint.

### Qwen4-35B-A3B W4A16 AutoRound (vLLM-XPU sidecar, local)

`qwen4-35b-autoround-vllm` · Intel AutoRound W4A16 safetensors served directly by stock vLLM-XPU · source: `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` · Apache-2.0

The same checkpoint as the local AutoRound variant, without GGUF conversion. A pinned byte-identical public mirror is
at **`XeWay/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`** (upstream revision `98de0d6…`; 39 checkpoint files, 65.9 GB; model card
plus preserved `UPSTREAM_README.md`; commit `cb822ee9…`). Download it manually to the local path (XeWay does not
auto-download; the upstream public repo is also usable):
`hf download XeWay/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound --local-dir ~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`.
Place (or symlink) the checkout under `models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/`, then
`xeway get qwen4-35b-autoround-vllm W4A16` writes a `backend: vllm-xpu` config. XeWay runs the pinned stock image
`vllm/vllm-openai-xpu@sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03` through
`xeway_sidecar.py`, with MTP-2, graphs, PLE disk offload, Qwen4 reasoning/tool parsers, and no `--enforce-eager` or
CUDA-only Marlin flag. Docker is required; the checkpoint and BF16 PLE table must be on local NVMe/SSD for
qualification.

The XeWay lifecycle (config, start/stop/restart, status, logs, router/aliases, API key, memory check, local-storage
warning) is implemented and host-tested; real GPU `xeway start/status/stop` lifecycle qualification passed **13/13**
(clean start 90 s, tools 40/40, SSE streaming, reasoning/JSON, 30K needle, over-limit 400, 4×512 at 237 tok/s,
MTP-2 acceptance 2.69–3.00; evidence `ar4-qual-20261227/sidecar_lifecycle/`). No `/v1/status` adapter; vision and
>32K are outside the sidecar scope. The 44 GB figure is an admission estimate / Docker cgroup ceiling, not pinned
host RAM; PLE is disk-offloaded. The standalone vLLM-XPU measurements were tools 40/40 and 19/24 fixed
quality at 32K context, language only. Matched one-card/local-NVMe/32K/MTP A/B against native XeWay AutoRound4
(2026-12-27, 3 repeats): native **145.0 / 237.1 tok/s** at c=1/c=4 vs vLLM-XPU **96.7 / 242.6 tok/s** (native
+50.0% at c=1, −2.3% at c=4); load 34.0 vs 72.1 s, prefill 1.54–1.87 vs 4.26–8.88 s. The sidecar needs
`--gpu-memory-utilization 0.92` on one 32 GB card (0.85 left no KV cache). Real GPU lifecycle qualification through
`xeway start/status/stop` and vision remain open. See
[`docs/VLLM_XPU_SIDECAR_IMPLEMENTATION.md`](docs/VLLM_XPU_SIDECAR_IMPLEMENTATION.md).

### Qwen4-35B-A3B Uncensored (AtomicChat)

`qwen4-35b-atomicchat` · by Qwen; AtomicChat's abliterated quantizations · [huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) · Apache-2.0

Qwen4-35B-A3B with the refusal direction removed (AtomicChat 'AD' builds: 3/20 refusals vs 19/20); same engine build as Unsloth's; pictures and video.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| AD-IQ2_XXS | 23.1 GB | 10.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| AD-IQ2_XS | 24.2 GB | 11.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | untested size |
| AD-IQ3_S | 31.1 GB | 18.2 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 3-bit i-quant: 29.0 GiB with the token table |
| AD-IQ4_XS | 35.4 GB | 21.1 GiB | ✓ 256K × 1 | ✓ 128K × 6 | ~4-bit: 33.0 GiB |
| AD-Q4_K_M | 38.6 GB | 22.8 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 4-bit: 35.9 GiB |
| AD-Q5_K_M | 43.7 GB | 26.3 GiB | ✓ 256K × 1 | ✓ 128K × 6 | 5-bit: 40.7 GiB |
| AD-Q6_K | 54.1 GB | 30.2 GiB | ~ 256K × 1 | ✓ 128K × 6 | 6-bit: 50.4 GiB |
| Q8_0 | 60.0 GB | 35.6 GiB | ~ 256K × 1 | ✓ 128K × 6 | 8-bit: 55.9 GiB |

**Needs:** one 32 GB card and 32 GB of RAM (48 GB or more if you also generate images or use long contexts).
With two cards, the 8-bit sizes fit in VRAM as a layer split, or each card runs a copy (more chats at once).

**Measured:**

| Setup | Decode | Prefill | Quality / tools |
| --- | --- | --- | --- |
| UD-IQ3_XXS, 1 card, all experts in VRAM, no MTP | 80–82 tok/s (86 served) | 3,273 tok/s (12.1K prompt in 3.7 s) | 19/24 · 40/40 |
| UD-IQ3_XXS, 1 card, MTP drafts | 118–128 tok/s served (CLI 123 English / 130 code) | — | 20/24 · 40/40 |
| UD-IQ3_XXS, 2 replicas (2 + 2 chats × 256K) | 109–122 · 2 chats 230 · 4 chats **316** in total | — | |
| UD-Q4_K_XL, 2 replicas (2 + 2 chats × 256K) | 89–106 · 2 chats 200 · 4 chats 266 in total | — | 21/24 · 40/40 |
| UD-IQ3_XXS, one engine split across 2 cards | 119–123 · 2 chats 164 · 4 chats 241 in total | — | |
| AtomicChat AD-Q4_K_M, 2 replicas | 92–116 · 2 chats 207 · 4 chats 279 in total | — | 20/24 · 39/40 |

With two cards, **replicas** (one copy of the model per card) beat a layer split under load. A split only buys more
room for context.

The capability record behind these rows, with its requalification evidence and the rows still open (needle recall
at the long boundary, live video and image generation, the non-tensor layouts on the current release), is in
`docs/QWEN4_35B_A3B_IMPLEMENTATION.md`.

## Qwen3.8 Flash-Next

The large one: a 512-expert MoE whose files are 66–94 GB. The experts that do not fit in VRAM live in RAM, and the
engine keeps the most used ones on the card (an expert cache that learns from your traffic and is saved between
starts). It runs on one card with a lot of RAM, or split across two cards. Its MTP draft layer (about 5 GB, from the
original checkpoint) is downloaded and prepared on the first setup.

### Qwen3.8-Flash-Next XeWay Native (AutoRound INT4/INT3/INT2, staged)

`qwen38-flash-next-autoround-native` · **Family: Qwen3.8-Flash-Next · Model: XeWay Native · Quants: INT4, INT3, INT2**

GGUF-free Intel-native packs built by `tools/autoround_qwen4_native.py` from `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`
revision `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897` (GPTQ group-128 symmetric routed experts + BF16 dense/PLE/vision).
The INT4 pack keeps the checkpoint's packed words/scales in `AutoRound4` (62,285,414,400 B experts; Q8_0 dense/head
and own Q8_0 PLE 54,400,261,120 B; native `mtp-rt/` and `vision.safetensors`; 127,149,168,097 B total including the
6,319 B manifest). INT3/INT2 are quantized by our native writer from that same checkpoint's AutoRound INT4 experts
in `AutoRound3`/`AutoRound2` layouts (49,073,356,800 B / 33,973,862,400 B experts; 113,937,110,727 B / 98,837,616,321 B
complete packs). Dense/head/PLE/MTP/vision/tokenizer come only from the same checkpoint; no other model's weights or
PLE is mixed in. The tokenizer promotes the template's protocol literals (`<think>`, `</think>`, `<tool_call>`,
`<tool_response>` and closing tags) to CONTROL tokens because the checkpoint marks them added tokens with
`special=false`, which Hugging Face matches whole but the engine's BPE path would split.

One catalog entry carries the three quant tiles; public staged Hub repositories are
`XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4` (INT4 pack commit `23638005…` + model card), `…-INT3`
(rev `be01cd8e…`) and `…-INT2` (rev `903266cb…`). The TUI/`xeway get` downloads the complete staged pack from the
public Hub into `MODELS_DIR` (no local re-quantization); uninstalled tiles show their staged pack bytes. The
existing GGUF variants of Qwen3.8-Flash-Next stay unchanged.

**Measured 2026-12-28** (one Arc Pro B70 `xe0`, local ext4 SSD, 32K context, int8 KV, MTP spec4, dynamic CPU vision,
dev engine `xe0.2.23-3`, SHA-256 `9fe728ec…`; production untouched on `xe2:32124`, verified ready after every run):
basic **5/5** native and baseline; INT3/INT2 basic smoke **5/5** each and expert gate bytes exact for layer0-expert0
and layer47-expert511 vs source re-quantization. Matched bench (parallel 2, prefill 4096, 52 GiB resident budget,
4 prompts × 512 tokens, median of 2 repeats): native **c=1 38.2 tok/s (37.2, 39.2); c=2 40.9 tok/s (40.9, 41.0)**
vs Unsloth `UD-Q4_K_XL` **c=1 29.6 tok/s (30.4, 28.8); c=2 30.5 tok/s (30.6, 30.4)** (40 GiB budget earlier gave native 31.2 / 35.4). Fixed 24-question probe
(thinking on): native **19/24** (greedy 10/12 + sampled 9/12; failures q4, q9, s9, s10, s11) vs baseline **20/24**
(greedy 9/12 + sampled 11/12; q9, q10, s9 wrong and q11 timed out at the probe's 1200 s limit, counted not answered).
Evidence: `/home/webadmin/model-staging/autoround/qwen38-flash-next-w4a16-xeway/`; details and format in
[`docs/QWEN38_AUTOROUND_NATIVE.md`](docs/QWEN38_AUTOROUND_NATIVE.md). Only the one-B70 shape is measured here;
smaller VRAM, more cards and Alchemist remain unmeasured (no local cap is baked into the catalog). Until the
frozen-release gates pass the tiers are staged publicly, not release-qualified defaults.

### Swift 1.5 (UkisAI, GSQ-RCO)

`swift` · by UkisAI's fine-tune of Qwen3.8-Flash-Next · [huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

Thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its authors' numbers); reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q2_0 | 66.5 GB | 35.2 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit, the fastest: 66.4 GB, 48 GB of RAM |
| IQ2_XS | 68.2 GB | 36.7 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.0 GB, 48 GB |
| IQ3_XXS | 76.0 GB | 43.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 75.8 GB, 60 GB |
| IQ3_S | 83.7 GB | 51.2 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model: 83.6 GB, 62 GB |
| IQ3_S_G8 | 84.4 GB | 51.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | untested size |

### Qwen3.8-Flash-Next (DavidAU Turbo Brilliance, abliterated GSQ-RCO)

`davidau-turbo` · by SC117's abliterated GSQ-RCO quant, with DavidAU's Turbo Brilliance model card · [huggingface.co/DavidAU/Qwen3.8-Flash-Next-Abliterated-Uncensored-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF](https://huggingface.co/DavidAU/Qwen3.8-Flash-Next-Abliterated-Uncensored-Turbo-Brilliance-50x-Reasoning-Instruct-GSQ-RCO-GGUF) · Apache-2.0

Refusals removed (abliteration): far fewer refusals and reduced safety filtering, so check what it writes. Its reasoning/instruct modes and AI constructs are prompt text from its model card; reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ3_S | 83.9 GB | 51.3 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model, needs a 64 GB PC: 83.9 GB, 62 GB |

Its repository also publishes a 93.7 GB `UD-IQ4_XS`, which XeWay does not offer: this family is catalogued at `IQ3_S`
only, so nobody downloads a size the catalog has never run.

### Qwen3.8-Flash-Next (ISTA-DASLab GSQ-RCO)

`qwen-gsq` · by Qwen; GSQ-RCO quants by ISTA-DASLab · [huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)

The original model, the four GSQ-RCO sizes; reads pictures.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q2_0 | 66.4 GB | 35.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit, the fastest: 66.4 GB, 48 GB of RAM |
| IQ2_XS | 68.0 GB | 36.6 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.0 GB, 48 GB |
| IQ3_XXS | 75.8 GB | 43.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant, better quality, slower: 75.8 GB, 60 GB |
| IQ3_S | 83.6 GB | 51.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3.5-bit, matches the full model, needs a 64 GB PC: 83.6 GB, 62 GB |

### Qwen3.8-Flash-Next (Unsloth UD)

`unsloth` · by Unsloth's 1- to 8-bit quantizations · [huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)

1 to 4 bits (UD-IQ1_M to UD-Q4_K_XL) and 5 to 8 bits; with too little RAM part of the experts is read from the SSD.
Pictures and video through the repository's own vision encoder (`mmproj-BF16.gguf`, added by Unsloth after this
family was first catalogued); qualified on UD-IQ4_XS on release 1.3.0 (2026-12-22): one and two images, a 3-frame
video, and an image beside a text chat.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ1_S | 66.4 GB | 35.0 GiB | ~ 256K × 1 | ✓ 128K × 4 | untested size |
| UD-IQ1_M | 68.0 GB | 36.5 GiB | ~ 256K × 1 | ✓ 128K × 4 | ~1-bit: 68.0 GB |
| UD-Q2_0 | 70.5 GB | 38.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit: 70.5 GB |
| UD-IQ2_XS | 75.8 GB | 43.8 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 75.8 GB |
| UD-Q2_K_XL | 79.6 GB | 47.3 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-3-bit: 79.6 GB |
| UD-IQ3_XXS | 83.6 GB | 51.1 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 83.6 GB |
| UD-Q3_K_XL | 89.5 GB | 56.5 GiB | ~ 256K × 1 | ~ 128K × 4 | 3-bit: 89.5 GB; measured below (closest to UD-IQ4_XS of the 3-bit sizes) |
| UD-IQ4_XS | 93.7 GB | 60.4 GiB | ~ 256K × 1 | ~ 128K × 4 | ~4-bit i-quant: 93.7 GB |
| UD-Q4_K_XL | 111.3 GB | 76.9 GiB | ~ 256K × 1 | ~ 128K × 4 | 4-bit, EXPERIMENTAL: 77 GB of experts |
| UD-Q5_K_XL | 158.3 GB | 120.6 GiB | ✗ needs 104.5 GiB of RAM, 83.7 usable | ~ 128K × 4 | untested size |
| UD-Q6_K_XL | 169.2 GB | 130.7 GiB | ✗ needs 114.6 GiB of RAM, 83.7 usable | ~ 128K × 4 | untested size |
| Q8_0 | 188.2 GB | 148.5 GiB | ✗ needs 132.4 GiB of RAM, 83.7 usable | ✗ streams from the SSD | 8-bit |
| BF16 | 354.0 GB | 302.9 GiB | ✗ needs 286.8 GiB of RAM, 83.7 usable | ✗ streams from the SSD | untested size |

### Qwen3.8-Flash-Next (huihui-ai, abliterated)

`huihui-unsloth` · by huihui-ai's uncensored copy, Unsloth's sizes · [huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)

Refusals removed (abliteration): far fewer refusals and reduced safety filtering, so check what it writes. Unsloth's 4- and 8-bit files.

Its repository also ships `mmproj-Qwen3.8-Flash-Next-BF16.gguf` and `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf`, so the
vision encoder is in place; it has not been run with these quants.

✓ Vision (encoder ships; not yet run) · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| UD-IQ4_XS | 93.7 GB | 60.4 GiB | ~ 256K × 1 | ~ 128K × 4 | ~4-bit i-quant (Unsloth v3.0's three shards): 93.7 GB |
| UD-Q4_K_XL | 111.3 GB | 76.9 GiB | ~ 256K × 1 | ~ 128K × 4 | 4-bit: 77 GB |
| Q8_0 | 188.2 GB | 148.5 GiB | ✗ needs 132.4 GiB of RAM, 83.7 usable | ✗ streams from the SSD | 8-bit |
| BF16 | 354.0 GB | 302.9 GiB | ✗ needs 286.8 GiB of RAM, 83.7 usable | ✗ streams from the SSD | the unquantized weights |

### Swift 1.5 (huihui-ai, abliterated)

`huihui-swift` · by huihui-ai's uncensored version of Swift 1.5 · [huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-GGUF)

Swift 1.5 with its refusals removed: far fewer refusals and reduced safety filtering, so check what it writes.

✓ Vision · ✓ Video · ✓ Image gen · ✓ MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| IQ2_XS | 68.2 GB | 36.7 GiB | ~ 256K × 1 | ✓ 128K × 4 | 2-bit i-quant: 68.1 GB, 48 GB of RAM |
| IQ3_XXS | 76.0 GB | 43.9 GiB | ~ 256K × 1 | ✓ 128K × 4 | 3-bit i-quant: 75.8 GB, 60 GB |

**Needs:** one or two 32 GB cards and 48–64 GB of RAM (see the size list). With one card, 18–31 GiB of RAM is held
for the experts, depending on context and the number of chats. Fast NVMe storage helps the first start.

**Measured:**

| Setup | Decode | Prefill | Quality / tools |
| --- | --- | --- | --- |
| Unsloth UD-IQ3_XXS, 2 cards (layer split), 128K × 2 | median **94 tok/s** | — | **22/24** · 39/40 |
| Swift 1.5 IQ3_XXS, 2 cards (layer split) | median 88 tok/s; 73–76 in a paired run | 962 tok/s (0.9K) · 1,567 tok/s (25.7K) | 19/24 · 39/40 |
| Swift 1.5 IQ3_XXS, **1 card**, 64K × 1, 18 GiB RAM budget | 74–81 tok/s | 0.7K tok/s (1K prompt) · 1.7K tok/s (32K–58K) | |
| Swift 1.5 IQ3_XXS, **1 card**, 128K × 1, 20 GiB RAM budget | 71–79 tok/s (73–79 at 124K) | ~1.6K tok/s (a 124K prompt in 77 s) | |
| Production traffic, 2 cards, sampled | about 84 tok/s (69% of drafts accepted, 2.34 tokens per check) | — | |
| Unsloth UD-Q3_K_XL, 2 cards (layer split 28), 256K × 2, sampled, ~100K-token chats | 77–80 tok/s; 41 tok/s each with two chats at once | ~2,100 tok/s (28–36K fresh) · ~790 ms to the first token on a short turn | vs UD-IQ4_XS: KL 0.044, top-1 93.1% (UD-IQ3_XXS: 0.090, 89.6%) |

A follow-up message in a long chat reuses the conversation cache: on a 124K-token chat it read 248 new tokens in
0.63 s. Image generation beside it (Qwen-Image-2.1-Turbo, below) did not measurably slow decoding.

Quality and tools, measured on release 1.3.0 (2026-12-22): the 24-question gate scores **20/24** on UD-IQ4_XS at
262,144 (11/12 deterministic, 9/12 sampled; the 2026-12-12 tensor run scored 22/24, inside the same 20–22 baseline),
and a 40-call tool probe passes **40/40**. On Swift IQ3_XXS, one card, the same gate scores **19/24** (10/12 and
9/12), the artifact behind the 19/24 here.

**Two cards: where the layers split matters.** Let the engine choose it (`xeway set ID layout split:auto`, the
default for new configs since 1.1.4): it measures each card's speed, free memory and link at start. With the second
B70 on a PCIe x4 link, UD-Q3_K_XL at 256K ran fastest at 28 (the engine's choice) against the old fixed 24: decode
about 12% faster, long prompts 36% faster, short turns 25% faster. The best split moves with the quant, the context
and the link, so a number measured on another machine is not a default.

## DeepSeek-V4.1-Flash-1214

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (MIT): 748B parameters, 16B active a token. Forty blocks of 384 routed experts
(6 a token) and one shared expert; a compressed KV with four source blocks and their lightning indexer; two Engram
n-gram tables, read from the SSD a row at a time; 1M tokens of context.

This family needs a different fit from every other one here. Its **dense path** (attention, the shared experts, the
embeddings, the head) is 5.7–15.7 GiB and fits any one card; its **routed experts** are 60–289 GiB and live in a VRAM
tier, in RAM, or in the file itself, which is what `--mmap-experts` is for. So every size runs on one 32 GB card, and
how fast depends on how many of its experts are in RAM rather than read from the SSD. The Engram table (60–366 GiB)
never needs VRAM or RAM: it is a lookup, one row a token.

✓ Text · ✗ Vision (engine gap) · ✗ Drafts (engine gap) · ✗ Batching: **one chat at a time**

Three limits are the engine's, not the model's, and each has a ticket in
[docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md](docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md): pictures
(`plain_generate.cpp`'s `--vision` allowlist does not name `deepseek41`, though every repository ships a 0.97 GB
projector), the DSpark draft (8.5 GB a copy; no `--draft` value takes it), and more than one chat (the block has no
batch slots). 1214 has not been run on this machine yet — the smallest build is 217 GB — so there are no speeds here
and the figures below are artifact sizes and the engine's own allocation, not measurements.

### DeepSeek-V4.1-Flash-1214 (Unsloth UD)

`ds41-unsloth` · by DeepSeek; Unsloth Dynamic quants, the Engram tables in the shards · [huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) · MIT

Eleven sizes, 233 GB to 699 GB on disk. Each shard set carries its own Engram table.

| Quant | Download | Dense / Engram / Experts | One 32 GB card | Notes |
| --- | ---: | --- | --- | --- |
| UD-IQ1_S | 233.0 GB | 6.7 / 103.0 / 107.3 GiB | ✓ 1M × 1 | 3 GiB of experts from the SSD beside 96 GB of RAM |
| UD-IQ1_M | 250.4 GB | 7.1 / 103.0 / 123.1 GiB | ✓ 1M × 1 | 19 GiB from the SSD |
| UD-IQ2_XXS | 300.5 GB | 7.8 / 125.9 / 146.1 GiB | ✓ 1M × 1 | 43 GiB from the SSD |
| UD-Q2_K_XL | 334.8 GB | 7.9 / 125.9 / 178.0 GiB | ✓ 1M × 1 | 75 GiB from the SSD |
| UD-IQ3_XXS | 394.7 GB | 8.5 / 150.2 / 208.9 GiB | ✓ 1M × 1 | 106 GiB from the SSD |
| UD-IQ3_S | 423.6 GB | 8.4 / 150.2 / 236.0 GiB | ✓ 1M × 1 | 133 GiB from the SSD |
| UD-Q3_K_XL | 491.2 GB | 10.0 / 194.6 / 253.0 GiB | ✓ 1M × 1 | 152 GiB from the SSD |
| UD-Q4_K_XL | 506.9 GB | 8.5 / 194.6 / 269.0 GiB | ✓ 1M × 1 | 166 GiB from the SSD |
| UD-Q8_K_XL | 508.4 GB | 15.7 / 183.1 / 269.0 GiB | ✓ 1M × 1 | FP8 Engram table; 173 GiB from the SSD |
| Q8_0 | 514.5 GB | 15.7 / 194.6 / 269.0 GiB | ✓ 1M × 1 | 173 GiB from the SSD |
| BF16 | 698.8 GB | 15.7 / 366.2 / 269.0 GiB | ✓ 1M × 1 | unquantized; 173 GiB from the SSD |

### DeepSeek-V4.1-Flash-1214 (ISTA-DASLab GSQ-RCO)

`ds41-gsq` · by DeepSeek; GSQ-RCO per-tensor quants by ISTA-DASLab; the Engram table a file of its own · [huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · MIT

The smallest builds (121 GB and 139 GB backbones) plus one 110.6 GB Engram file that serves all of them. XeWay lists,
downloads and configures them: the config names the Engram file with `--engram-gguf`, the engine reads the table from it
by row instead of from the shards (llama.cpp's `--ple` does the same). That option is in the engine source as of 1.4.0
and needs a release whose `BUILDINFO` lists `deepseek41-engram`; against an older release `xeway` writes no config
rather than one its engine would ignore. The engine change is written but not yet compiled or run (`E2` in the record).

| Quant | Backbone | Dense / Experts | One 32 GB card | Notes |
| --- | ---: | --- | --- | --- |
| IQ1_M | 121.0 GB | 5.7 / 107.0 GiB | ✓ 1M × 1 | + 110.6 GB Engram file; 2 GiB from the SSD |
| IQ2_XXS | 138.8 GB | 6.0 / 123.3 GiB | ✓ 1M × 1 | + 110.6 GB; 18 GiB from the SSD |

Its `IQ1_S` (103.8 GB backbone: 5.74 GiB dense, 90.97 GiB of experts, 33.12 GB of them `Q1_0`) is not listed yet: the
engine's `Q1_0` row code is built and passes its parity (synthetic at 2560/640 and 5120/2304, and ISTA's own rows 0-3),
but the size stays out by decision until a whole-model run here, after which the catalog needs a per-tier gate for
this one size.

### DeepSeek-V4.1-Flash-1214 Uncensored (AtomicChat)

`ds41-atomic` · by DeepSeek; uncensored GSQ-RCO quants by AtomicChat, the Engram tables in the shards · [huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) · MIT

Refusals reduced (check what it writes). Six sizes; the two `-Engram-Q*` builds carry a smaller Engram table in their
shards, which is 43–84 GB off the download.

| Quant | Download | Dense / Engram / Experts | One 32 GB card | Notes |
| --- | ---: | --- | --- | --- |
| IQ2_XXS-Engram-Q3_K | 222.9 GB | 5.9 / 78.7 / 123.0 GiB | ✓ 1M × 1 | the smallest download; 18 GiB of experts from the SSD |
| IQ1_M | 231.5 GB | 5.9 / 103.0 / 106.7 GiB | ✓ 1M × 1 | 1 GiB from the SSD |
| IQ2_XS-Engram-Q2_K | 246.1 GB | 5.9 / 60.1 / 163.2 GiB | ✓ 1M × 1 | 58 GiB from the SSD |
| IQ2_XXS | 249.0 GB | 5.9 / 103.0 / 123.0 GiB | ✓ 1M × 1 | 18 GiB from the SSD |
| IQ2_XS | 292.2 GB | 5.9 / 103.0 / 163.2 GiB | ✓ 1M × 1 | 58 GiB from the SSD |
| Q2_K-Fast | 303.7 GB | 5.9 / 103.0 / 174.0 GiB | ✓ 1M × 1 | 69 GiB from the SSD |

"From the SSD" is against this file's reference machine (32 GB card, 96 GB of RAM): the rest of the experts are read
from the file while it generates, which is slower. More RAM moves that boundary; `xeway sizes ds41` computes it for
the machine it runs on.

## Hy4.1-Flash (AngelSlim)

`hy41flash-angelslim` · text-backbone GGUFs by AngelSlim · [huggingface.co/AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · Tencent Hy License 1.0

Pinned revision: `68a67da720ac2fe79f950a713855cbf538ee4915`. Requires a release whose `BUILDINFO` lists `hy4flash`
(plus `hy4flash-mtp` for quantized `Q8e5` MTP sidecar drafting, both emitted automatically by `tools/make_release.sh`).
Installed release `xeway-1.3.2-hy41` (`engine` SHA-256 `249a4479a692c02080ccc4489754c57680517f17796a524d66760e9b715817d8`,
555/555 `MANIFEST.sha256` verified) qualifies **Q4_K_M** across the full capability matrix (1×, 2×, and 3× Intel Arc Pro B70,
32K–128K serving context, `Q8e5` MTP drafting, cold-restart `.xsp` disk cache restore, separate image generation, router,
Web Console live expert heat grid, failure injection, and 24-request mixed soak).

| Build | Exact pinned files (bytes each) | Total bytes | Resident (excl. streamed Engram) | Current status |
| --- | --- | ---: | ---: | --- |
| IQ2_AH | `Hy4.1-flash-IQ2_AH-00001-of-00002.gguf` (71,635,656,736); `Hy4.1-flash-IQ2_AH-00002-of-00002.gguf` (63,360,616,128) | 134,996,272,864 | — | **BLOCKED:** BF16 ordinary trunk projections refused |
| IQ2_CH | `Hy4.1-flash-IQ2_CH-00001-of-00002.gguf` (62,736,392,224); `Hy4.1-flash-IQ2_CH-00002-of-00002.gguf` (63,360,616,128) | 126,097,008,352 | — | **BLOCKED:** BF16 ordinary trunk projections refused |
| Q3_K | `Hy4.1-flash-Q3_K-00001-of-00002.gguf` (92,010,389,536); `Hy4.1-flash-Q3_K-00002-of-00002.gguf` (63,360,616,128) | 155,371,005,664 | unpromoted (full bytes) | Static trunk gate passed only; real-weight runtime **UNVERIFIED** |
| Q4_K_M | `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` (104,986,517,536); `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` (63,360,616,128) | 168,347,133,664 | 104,986,517,728 (97.78 GiB) | **QUALIFIED** full release (`xeway-1.3.2-hy41`, 1–3+ cards, up to 128K ctx, `Q8e5` MTP, `max_par=1`, image gen ✓) |
| SPARK | `Hy4.1-flash-SPARK-4Bit.gguf` (162,509,777,344) | 162,509,777,344 | — | **BLOCKED:** Nvidia DGX Spark only (not an Intel Arc/XPU candidate) |

**Full-release qualification (2026-12-26, `xeway-1.3.2-hy41`, Q4_K_M on local NVMe + `Hy4.1-flash-Q4_K_M-mtp-Q8e5.gguf`, 91.7 GiB RAM):**
- **128K context ladder & cold-restart `.xsp` disk restore (3× Arc Pro B70, `--max-context 131072`, `--resident-experts`, MTP `--spec 3`, 0 B swap):** exact needle recall past the 512-token SWA window at `2,741` tok (`10.05 s`), `31,957` tok (`111.79 s`), `69,538` tok (`262.94 s`), and **`129,717` tok** (98.97% of 128K boundary, `531.68 s`), with a `129,727`-tok follow-up prefix-cache hit in **`0.69 s`** (**770× speedup**) and >128K HTTP 400 refusal (`0.10 s`). Cold-restart disk `.xsp` restore with MTP reloaded `16,357` cached tokens (`768 MiB`) in **`2.11 s` vs `51.70 s` cold (24.5× speedup)** with exact recall. Evidence: `engine/data/records/hy41flash-128k-matrix-2026-12-26.json`.
- **Multi-GPU & single-GPU scale-down layouts (32K ctx, `--mmap-experts`, MTP `--spec 3`, 0 B swap):**
  - **2× Arc Pro B70** (`--layer-split auto --split-device 1`, load `88.04 s`; `xe0` 6,080 slots / 23.94 GiB, `xe1` 5,120/5,120 slots / 21.15 GiB): passed greedy repeatability, sampled thinking, 2,965-tok needle recall, and cold-restart `.xsp` restore (`40.68 s → 9.97 s`).
  - **1× Arc Pro B70** (single 32 GB card, no layer split, load `108.05 s`, restart `76.04 s`; all 42 MoE layers: 5,365 VRAM slots / 21.37 GiB): passed greedy repeatability, sampled thinking, 2,965-tok needle recall, and clean restart. Evidence: `engine/data/records/hy41flash-layouts-matrix-2026-12-26.json`.
- **Image generation beside Hy4.1-Flash (`POST /v1/images/generations`):** `qwen-image-2.1-turbo-uncensored` Q8_0 (`xestrata-image`, `gpu_policy=auto`) generated a verified `1024×1024` PNG (`1.62 MB`, `21.5 s` inference / `56.14 s` cold on `xe1` with `8,492 MiB` free) without unloading Hy4.1-Flash, followed by a `0.73 s` Hy4.1-Flash chat reply (`0 B` swap). Evidence: `engine/data/records/hy41flash-imagegen-2026-12-26.json`.
- **Normal `xeway` lifecycle, router, Web Console, failure injection & soak:** generated config via `write_config()`, ran normal `xeway start` / `status` / `stop` / `restart` (with `.xsp` restore), verified router (`:32123`), verified Web Console (`/api/xpu` 3 stages, `/api/experts` `known=true`, 42×512 live `usage="counts"` heat grid with `21,504` units), passed failure injection (missing shard, corrupt MTP sidecar, non-feature `xeway-1.3.1` refusal), and passed a **24/24 mixed soak** (`62.54 s`, `0 B` service swap) covering greedy/sampled, all 4 reasoning efforts + 400, sync/streamed/forced tool calls + results, `json_object` + strict `json_schema` (with and without thinking), SSE + stops, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages` (sync + SSE), mid-stream cancel recovery, needle + cache reuse, and concurrent queueing (`max_par=1`). Evidence: `engine/data/records/hy41flash-lifecycle-soak-2026-12-26.json` and `hy41flash-qual-2026-12-26.json`.
- **Memory & scaling:** The 59.01 GiB Engram table (`per_layer_token_embd.weight`, 63,360,615,936 B) streams on demand from mmap; resident remainder for Q4_K_M is 97.78 GiB. Measured KV+indexer cost is `~41.1 KB/tok` (matching the exact 12-sparse-layer engine allocation of `41,476 B/tok` plus `70.8 MiB` fixed 30-layer SWA rings; 2,577-token snapshot = 177.68 MB). Peak VRAM at 32K context on 2× B70 was ~31.02 GiB on `xe0` (blocks 0..31, 6,125 expert slots = 197/layer) and ~24.05 GiB on `xe1` (blocks 32..41, 5,120 slots = 100% resident); minimum `MemAvailable` was 29.16 GiB. Card choices scale dynamically across 1..N cards (4+ 32 GB cards hold all resident weights in VRAM).
- **Local NVMe benchmarks (2026-12-26, `xeway-1.3.2-hy41`, Q4_K_M on SAMSUNG MZVL41T0HBLB-00BTW NVMe, 91.7 GiB RAM, `--max-context 32768 --layer-split auto --draft off --spec 0`, 1 chat, unprofiled):**

| Setup & mode | Load | Decode 128 tok (greedy) | Decode 128 tok (sampled / thinking) | Warm short decode | Prefill 741 tok | Prefill 5,756 tok | Prefill 23,082 tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **3× B70**, `--resident-experts` + **MTP Q8e5** (`--spec 3`, 60–62.5% acc) | 158.1 s | **22.6–24.8 tok/s** | **23.0 / 24.2 tok/s** | **39–43 tok/s** | **320.7 tok/s** | **378.9 tok/s** | **365.7 tok/s** |
| **3× B70**, `--resident-experts` (17.13 GiB pinned RAM, 0 file reads) | 148.1 s | 20.8–22.0 tok/s | 21.7 / 19.9 tok/s | 30.3 tok/s | 333.0 tok/s | 397.4 tok/s | 382.4 tok/s |
| **3× B70**, `--mmap-experts` (local NVMe) | 106.0 s | 10.0–16.9 tok/s | 21.7 / 21.1 tok/s | 27.3 tok/s | 128.1 tok/s | 204.3 tok/s | 212.7 tok/s |
| **2× B70**, `--resident-experts` (14.00 GiB pageable RAM) | 208.1 s | 8.4–12.9 tok/s | 13.4 / 12.4 tok/s | 17.5 tok/s | 43.7 tok/s | 59.3 tok/s | 75.7 tok/s |
| **2× B70**, `--mmap-experts` (local NVMe) | 84.0 s | 4.2–6.9 tok/s | 8.0 / 5.9 tok/s | 18.0 tok/s | 40.1 tok/s | 89.8 tok/s | 97.5 tok/s |

  On **3× Arc Pro B70** (`xe0` blocks 0..21 with 313/512 experts/layer = 25.97 GiB; `xe1` blocks 22..31 and `xe2` blocks 32..41 both 100% in VRAM at 20.14 + 20.72 GiB), `--resident-experts --resident-budget-gib 42` page-locks all remaining 17.13 GiB (4,336 experts, including 157 lent prompt slots) in host RAM with exchange-buffer rotation on and **0.00 GiB** of experts left on disk (66.9 GiB RAM free, 0 B swap). Evidence: `engine/data/records/hy41flash-nvme-3gpu-bench-2026-12-26.json` and `hy41flash-nvme-bench-2026-12-26.json`.
- **MTP / NextN drafting (`BUILDINFO` `hy4flash-mtp`):** `engine/tools/hy4flash_mtp_q8.py` extracts and requantizes the embedded BF16 `blk.42` from shard 1 into a 2.44 GiB `Q8e5` sidecar (`Hy4.1-flash-Q4_K_M-mtp-Q8e5.gguf`: Q8_0 projections + Q5_0 experts, 100% byte-identical to ggml Q5_0) beside shard 1; `xeway` builds and configures it automatically (`--mtp-gguf <sidecar> --draft auto --spec 3`) when `hy4flash-mtp` is present and falls back to `--draft off --spec 0` otherwise. Qualified on 3× B70 (`engine` `249a4479…17d8`): 56–62.5% draft acceptance (2.12–2.23 tok/window), 22.6–25.7 tok/s 128-token decode (up to 42.9 tok/s on warm QA/tool turns), full INT8 prompt kernels preserved (321–379 tok/s prefill), and passing greedy prefix parity, sampled/thinking decode, tool calls + results, strict JSON Schema, and 2.5K needle + prefix cache reuse (`6.69 s → 0.48 s`). Evidence: `engine/data/records/hy41flash-mtp-3gpu-bench-2026-12-26.json`.
- **Explicit limitations:** Raw embedded BF16 `blk.42` without a requantized sidecar stays refused (`--draft off --spec 0`); `--batch` and `--kv int8` are explicitly refused (`max_par=1`); vision is blocked because the pinned GGUF repository ships no `mmproj` projector; Q3_K is unmeasured at runtime; IQ2_AH, IQ2_CH, and SPARK (Nvidia DGX Spark only) remain blocked. The pinned `:6124c78e` tokenizer/template is normalized in place to bare control tokens (24/24 mappings, 100% token-ID parity with `llama.cpp`) with a hash-verified sidecar, and a missing template refuses rather than falling back to Qwen.

Full contract, live pins, parity results, high-water marks, and release-gate checklist:
[docs/HY41FLASH_IMPLEMENTATION.md](docs/HY41FLASH_IMPLEMENTATION.md).

## NemoChonk Nano

Mistral AI's 95B mixture-of-experts model (Mistral 5 Nano, 7B active): 32 gated delta-product layers, 8
sparse-attention layers and 512 experts, with thinking and tool calls. By default XeWay's runner keeps every weight on
the cards (two-card layer-21 split); opt-in `NC_SPILL=1` places routed experts in pinned host RAM for lower VRAM use
(~7.1–7.2 GiB per card at 131K vs ~30–31.5 GiB default, at a ~29.6× prefill cost). Image input works via both the
CPU-reader path and GPU Dynamic Vision Loan on every layout (including all-VRAM two-card in both single-slot and
multi-slot modes, temporarily lending stage-0 routed-expert blobs during encoding with 0 MiB idle vision VRAM);
video and image generation are absent from the model. Up to 16 time-sliced concurrent chats (`--batch 1..16`, wired
by `xeway` / TUI from the concurrency setting) with ~30 MiB recurrent-only prompt-end checkpoints, follow-up prefix
reuse (120K follow-up 44.1 s → 1.3 s; 32K multi-slot RAM-cache restore 14.0 s → 0.6 s), and `--conversation-save`.
Structured output (`json_object` / `json_schema`) works with thinking on via the template's native `json_schema`
setting. Context is bounded by each machine's own fit check rather than a hard-coded catalog cap. Needs a release
whose BUILDINFO features list `nemochonk` (1.2.0 on) and `nemochonk-vision` for image input.

`nemochonk-unsloth` · GGUFs by Unsloth · [huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)

`nemochonk-atomicchat` · GGUFs by AtomicChat · [huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)

`nemochonk-unbound` · Unbound GGUFs, Pixtral mmproj & MXFP4 MTP by nokeep labs · [huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF](https://huggingface.co/nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF)

GGUF-free native-pack migration: the geometry pin, converter and real packs are recorded in
[`docs/NEMOCHONK_NATIVE_PACK.md`](docs/NEMOCHONK_NATIVE_PACK.md); the one XeWay Native entry
(`nemochonk-autoround-native`) carries **INT4, INT3 and INT2** tiles.  All three keep the 224 gated-delta linears in
`AutoRoundG64Rot128` (4-bit group-64 with H128 rotation, 4.25 bpw), exact BF16/F32 dense and MTP tensors, the source
Pixtral `vision.bin`/`vision.txt` store (byte-identical embeddings to the qualified `mmproj-BF16.gguf`) and the
`tekken.json`-derived tokenizer, while the 29 routed-expert layers × 512 experts (including MTP block 40) use
AutoRound4/AutoRound3/AutoRound2 group-128 derived from the checkpoint's own MXFP4 experts (4.125/3.25/2.25 bpw).
Public staged repos: `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT4` rev
`ac677e09c4f3939bb951fdc99eb10a05d7adde93` (58,812,868,526 B),
`XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT3` rev
`6f1ccab9f3c3f8306dcf4fd1ca836c14d896ed58` (48,595,543,936 B), and
`XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT2` rev
`a366487b350f37d87bd2e5661d5d633aadf34abb` (36,918,601,539 B); the catalog/TUI downloads them prebuilt
into `intel-NemoChonk-Nano-95B-A7B-W4A16-AutoRound-native` and its `-int3`/`-int2` siblings.  The engine loader,
direct `AutoRoundG64Rot128` MMVQ/MMQ/CPU kernels and `AutoRound4/3/2` expert kernels, native MTP block loading, and
the `nemochonk-autoround-native` catalog/TUI writer are implemented and host-tested.  The source AutoRound pack was
local-qualified on 2× B70 (basic 7/7, tools 40/40, vision, 120K needle, fixed quality 21/24, decode 77.8/80.2 tok/s
at c=1/c=2 against the Unbound comparator 80.8/82.6); all three tiers passed a two-B70 load/generate smoke
(`tokens: 1035,1032`; INT4 189.6 s / 51.57 GiB, INT3 180.1 s / 42.05 GiB, INT2 137.5 s / 31.18 GiB on xe0+xe1,
production on xe2 verified ready after each window), and full per-tier/frozen-release qualification remains open.
The GGUF families remain the default NemoChonk route until that matrix is recorded.

– Vision ✓ (CPU reader and GPU Dynamic Vision Loan on all layouts, solo and concurrent) · – Video · – Image gen · ✓ MTP drafts (a 5.1 GB file by ox-ox, fetched with the model) · ✓ Batching (1–16 time-sliced slots via `--batch N`, with prefix reuse & RAM/disk conversation cache)

| Quant | Download | VRAM at 128K | 2 cards | Notes |
| --- | ---: | ---: | --- | --- |
| Unsloth UD-Q4_K_XL | 53.4 GB | 57.4 GiB | ✓ 128K × 1 | experts in their own 4-bit MXFP4 |
| AtomicChat IQ2_M | 34.7 GB | 40.0 GiB | ✓ 128K × 1 | IQ2_S / IQ3_S experts |

**Needs:** two 32 GB cards (validated on layer split 21; one-card hosts are refused). Optional FP16 prompt copies are
opt-in since 1.3.0 so free-VRAM sizing cannot alter prefill numerics.

**Measured** (1.2.0 baseline, 2026-12-18, two B70s, layer split 21, greedy, `--spec 3`; 128K context, the chats 8K):

| | UD-Q4_K_XL | IQ2_M |
| --- | ---: | ---: |
| Prefill, 31,901 tokens | 2,929 tok/s | 2,838 tok/s |
| Decode after it (repetitive text, every draft accepted) | 153 tok/s | 152 tok/s |
| Decode, three 600-token chats | 79–93 tok/s | 80–112 tok/s |

Through the server UD-Q4_K_XL found a code hidden in a 116,907-token prompt and decoded at 43 tok/s at that length.

**1.3.0 speedups** (2026-12-19 to 2026-12-21, two B70s, `UD-Q4_K_XL`, `--layer-split 21`, BF16 MTP, `--spec 3`, exact
token/finish parity):

- Contiguous-chunk indexer top-k selection: **+5.4%** decode at ~88K context (112.12 → 118.17 tok/s), **+2.1%** at ~32K.
- Lazy MTP (`streak=1`), draft-only indexer selection reuse, and prompt GDP pair scan (all default on in 1.3.0): 15-request
  w9 suite decode **86.21 → 90.67 tok/s** (+5.17%), prompt **4,839 → 4,900 tok/s** (+1.26%).
- Small-T lightning indexer kernel (`T <= 8`, 4× less DRAM traffic, default on): decode **+12.94%** at 100K context
  (48.24 → 54.48 tok/s), **+8.11%** on 20K control (118.52 → 128.12 tok/s), **+7.36%** on 28.5K doc (102.40 → 109.94 tok/s),
  and **90.73 → 92.22 tok/s** overall on the w9 suite.
- Load-time `iq_mmq` form warmup (persisted in `TuneCache`): 31,901-token prompt **11.025 s → 10.100 s** (chunk 2048) and
  **12.300 s → 10.700 s** (chunk 1024).

## Muse Glimmer 1.5 (experimental)

`glimmer-unsloth` · by meta-models; GGUFs by Unsloth · [huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)

Fetch and config generation require a release whose `BUILDINFO` features list `glimmer` (and `glimmer-dflash` for the
DFlash2 drafter; emitted automatically from 1.3.0 on). On the reference machine (Intel Arc Pro B70 32 GB, 1.3.0 /
2026-12-21 build) the full multimodal stack was qualified end to end through `/v1/chat/completions`:

- **Text & layouts:** `UD-Q4_K_XL` (15.7 GB file, ~15.3 GiB in VRAM) fits on one 32 GB card with `--kv int8` up to
  131,072 tokens (+0.71 GiB KV growth from 16K to 131K with 6,144-cell SWA ring on 39/52 layers; exact needle recall
  verified at 19.6K, 77.1K, and 125.5K tokens at 1,370–1,510 tok/s prefill, >131K HTTP 400 refusal) and `--kv fp16` at
  16K; 2-card `--layer-split 26`, 2-slot `--batch 2`, and cold-restart `--conversation-save` disk cache restore also
  passed. Same-GGUF greedy parity matched vendored `llama-server` (`plain_code` 24/24 exact, `plain_math` 11/11 exact
  through EOS).
- **Vision & video:** complete 50-layer encoder on CPU (`open_cpu`, FP32 HF parity allclose), GPU sidecar
  (`xestrata-vision --gpu`, real mmproj `cos = 0.999984` image / `0.999997` video), and in-engine Dynamic Vision Loan
  (`--vision dynamic`, bit-exact with direct GPU, 0 idle vision VRAM). Supports images, paired-frame video (`ENCV` /
  `ENCVM`), and interleaved image + video prompts.
- **DFlash2 speculative decoding (`glimmer-dflash` gate):** converts `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` to
  `muse-glimmer-1.5-dflash.q4_0.pack` (1,709,249,536 bytes, 1,753 MiB VRAM) and configures `--draft dflash2
  --draft-model PACK`. Verified 100% greedy match vs base, 36–48 tok/s greedy/sampled (up to 2.4× speedup over
  31–35 tok/s base), single-GPU `parallel=1` only.
- **API capabilities:** SSE streaming, `reasoning_effort` (`low`/`medium`/`high`/`xhigh`), ATEM tool calls (streaming
  and multi-turn), `json_object` and strict `json_schema` response formats, and multi-turn prefix cache reuse.

| Artifact | Exact bytes | SHA-256 |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15,686,273,120 | `638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa` |
| `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` | 3,852,786,720 | `96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057` |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | 1,883,987,232 | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |

The generated Q4_0/BF16-selector pack is 1,709,249,536 bytes (verified after conversion). Frozen-release packaging
(`tools/make_release.sh` with automatic `glimmer`/`glimmer-dflash` `BUILDINFO` detection, 540/540 `MANIFEST.sha256`),
normal `xeway` lifecycle, 125.5K needle recall, cold-restart cache restore, and mixed-modality soak are all qualified;
full evidence and signed-off release-gate checklist are in `docs/MUSE_GLIMMER_1_5_IMPLEMENTATION.md`.

## Inkling-2-Mini

1.8B active parameters out of 128 experts, with a 3-pass loop and a 32K context. A thinking model: give it enough
`max_tokens`, or the answer ends up in `reasoning_content`.

### Inkling-2-Mini (QSA)

`inkling-qsa` · by Thinking Machines; .strata by strata-engine; QSA indexer by tamanekokoro · [huggingface.co/strata-engine/Inkling-2-Mini-Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · Apache-2.0

1.8B active of 128 experts, a 3-pass loop, hybrid attention; the block-sparse QSA indexer makes long chats faster, though it may miss details far back. Text only, 32K context.

– Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | Notes |
| --- | ---: | ---: | --- | --- |
| SQ-10 | 10.5 GB | 9.8 GiB | ✓ 32K × 8 | 2- and 3-bit experts, the smallest: 10.5 GB, 14.3 GiB of card |
| SQ-15 | 14.3 GB | 13.4 GiB | ✓ 32K × 8 | 4- and 5-bit experts, the middle: 14.3 GB, 17.9 GiB of card |
| SQ-20 | 19.3 GB | 18.0 GiB | ✓ 32K × 8 | NVFP4 and MXFP8 experts as published, the largest: 19.3 GB, 22.5 GiB of card |

### Inkling-2-Mini

`inkling` · by Thinking Machines; .strata by strata-engine · [huggingface.co/strata-engine/Inkling-2-Mini-Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · Apache-2.0

The same model without the QSA indexer: exact recall of many facts at once is better here than with it. Text only, 32K context.

– Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | Notes |
| --- | ---: | ---: | --- | --- |
| SQ-10 | 10.5 GB | 9.8 GiB | ✓ 32K × 3 | 2- and 3-bit experts: 10.5 GB, 14.3 GiB of card |
| SQ-15 | 14.3 GB | 13.4 GiB | ✓ 32K × 3 | 4- and 5-bit experts: 14.3 GB, 17.9 GiB of card |
| SQ-20 | 19.3 GB | 18.0 GiB | ✓ 32K × 3 | NVFP4 and MXFP8 experts as published: 19.3 GB, 22.5 GiB of card |

**Needs:** one card with enough VRAM for the size (all of it stays on the card); RAM use is under 1 GB.

**Measured** (SQ-20, 1 card, 32K × 4): decode 25.8–29 tok/s alone, 59 tok/s in total with 4 chats; prefill
150–171 tok/s. It holds 23.1 GiB of VRAM and 0.3 GiB of RAM.

## SenseNova-Loop-9B

A 9B dense model whose 32-layer block runs in a loop 56 times, with QSA sparse attention, 512K context, text and
pictures.

### SenseNova-Loop-9B (QSA)

`sensenova-loop-qsa` · by SenseNova (Apache-2.0); the QSA GGUFs by MistVVK · [huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF](https://huggingface.co/MistVVK/SenseNova-Loop-9B-QSA-GGUF) · Apache License 2.0

9B dense, 32 layers run 56 times with two-stream mHC; block-sparse QSA attention; text and images, up to 512K context. The plain serve path: one request at a time is what is proven.

✓ Vision · – Video · – Image gen · – MTP drafts · ✓ Batching

| Quant | Download | In memory | 1 card | 2 cards | Notes |
| --- | ---: | ---: | --- | --- | --- |
| Q4_K_M | 6.0 GB | 5.6 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 4-bit, with QSA indexers: 6.0 GB |
| Q5_K_M | 6.8 GB | 6.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 5-bit: 6.8 GB |
| Q8_0 | 9.9 GB | 9.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | 8-bit: 9.9 GB |
| BF16 | 18.6 GB | 17.3 GiB | ✓ 32K × 2 | ✓ 128K × 1 | the unquantized weights: 18.6 GB |

**Needs:** one card with 16 GB or more. Not benchmarked on the reference machine.

## GLM-5.3-Flash (experimental)

Runs on the release's `engine/` (Flash-Next's) with a hand-written config (it is not in the setup wizard yet). Tested with
peasantsmith's Maya-S v2 (96.5 GB) on 2 cards (layer split 31) with 48 GB of RAM: decode 13.3 tok/s, prefill
152 tok/s at 23K, quality 20/24, tools 40/40. About 9× slower than Flash-Next on that machine; more RAM should help,
since about 38 GiB of experts are read through the file cache.

---

## Image generation

Any Flash-Next or Qwen4-35B-A3B server can also generate images with **Qwen-Image-2.1-Turbo** (uncensored text encoder, Q8_0)
on XeStrata's image engine, through `POST /v1/images/generations` on the same port.

| Size | Time |
| --- | --- |
| 768×768 | 8 s (Q4_K_M) |
| 1024×1024 | 4.5 s warm, 11.8 s first (Q8_0) · 9.1 s (Q4_K_M) |
| 1328×1328 | 13.6 s (Q4_K_M) |

It keeps about 5.5 GB of VRAM on its card (`--vram-reserve-mib 5632`).

## Running two models at once

With two cards you can run one server per card, each on its own port. On the reference machine, Flash-Next on
the first card and Qwen4-35B-A3B (4 chats × 128K, with image generation) on the second ran side by side with
96 GB of RAM. `xeway start` checks the RAM before it starts a second server and refuses when there isn't enough.
