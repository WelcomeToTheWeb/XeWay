# Native AutoRound W4A16 group-128 format (`AutoRound4`)

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Updated: 2026-12-27. Status: **qualified XeWay Native INT4 artifact** (Tier A Intel-native safetensors pack): frozen,
catalog-promoted and uploaded publicly to `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` after the gates below.

This is XeWay's Intel-native expert format for the `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` checkpoint.
It keeps the checkpoint's packed AutoRound words and one FP16 scale per 128 values instead of re-encoding experts as
generic Q4_0 (which repeats each group scale over four 32-value blocks and raises expert bytes from 4.125 to 4.5
bpw).

## Layout (engine type `kNativeAutoRound4 = 0x58530006`)

Each 128-value group is one 66-byte block:

| Offset | Bytes | Contents |
|---:|---:|---|
| 0 | 64 | 16 unchanged little-endian AutoRound int32 words (8 4-bit codes per word); byte `j` holds code `2j` in its low nibble and code `2j+1` in its high nibble |
| 64 | 2 | the group's one little-endian FP16 scale |

A row of `n` values is `(n / 128)` blocks (`n % 128 == 0`), so a row of 2048 values is 1056 B instead of Q4_0's
1152 B.  Weight = `(code - 8) * scale`.  An expert blob stays `[gate rows | up rows | down rows]`, one blob per
`(layer, expert)`; MTP draft experts remain in `mtp-rt/` (Q8_0 at present).  The engine reads
`native_experts.txt` with type id `0x58530006` (1481834502).

## Writer and engine paths

- `tools/autoround_qwen4_native.py --expert-tiers tools/tier_plans/qwen4-35b-autoround-ar4.json` writes the format
  directly from the checkpoint's `weight_packed` (I32) and `weight_scale` (F16) tensors; no Q4_0 re-encode, no
  tier source required.
- GPU decode: `Split<autoround4::kType>` in `engine/src/kernels/xe/iq_kernels.cpp` decodes two unchanged code words
  per 16-value call (the same 4-int weight register footprint as Q4_0), reads the shared FP16 scale once per block,
  and dots through the existing grouped expert kernels.  The nibble expansion uses a four-instruction bit spread
  that is bit-identical to the straightforward nibble split (exhaustively checked over all 16-bit inputs).
- GPU prompt path: `Dec<autoround4::kType>` in `engine/src/kernels/xe/iq_mmq_kernels.hpp` feeds the XMX/DP4a int8
  expert products; `dq_autoround4` feeds the FP16 fallback and `iq_dequant_expert_f16`.
- CPU reference/fallback: `engine/src/kernels/cpu/native_expert.cpp` implements row dequant and multi-token rows
  (used by CPU sharing and parity checks).
- Writer tests cover byte-exact packed words, group scales, per-expert interleaving, layout offsets and manifest
  metadata in `tests/test_autoround_qwen4_pack.py`.  Engine parity:
  `build/engine-qwen4-verify/native_expert_parity --ar4` (CMake test `native_expert_parity_ar4`) passes: CPU vs GPU
  relative error `1.46e-2` (int8 activation rounding, no failures) on the synthetic 2048×512 expert.

## Real pack (frozen)

Built at `/home/webadmin/xeway-native-auto-round-ar4-v1` (Q8_0 dense, Q8_0 PLE, Q8_0 draft, vision, frozen
2026-12-27; `xeway_model.json` carries per-file SHA-256 for all 16 files, 44,172,790,344 B total, manifest SHA-256
`a7e18ef5125b7130bb59305fb4e591d199ba32cc8373565220ccc17ef7fb1789`):

```bash
python3 tools/autoround_qwen4_native.py \
  --model /home/webadmin/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound \
  --out /home/webadmin/xeway-native-auto-round-ar4-v1 \
  --q8-dense --mtp-experts q8_0 --ple-format q8_0 \
  --expert-tiers tools/tier_plans/qwen4-35b-autoround-ar4.json
```

- Experts: **16,609,443,840 B** (40 layers × 256 experts; 1,622,016 B per expert, SHA-256
  `3b77b1b040f20153385cccb8efc371fab324f80d73caeb3dc9266726a320d40c`) vs **18,119,393,280 B** for the same
  AutoRound weights in Q4_0 — **1,509,949,440 B (8.33%) smaller**.
- `ple.bin` 21,760,487,424 B Q8_0 (`d992d40ae1d527be13fc1a7aa4b2230aaabee8714fcf844a8da977d0babde9a8`);
  `dense.bin` 3,966,733,824 B (`45e07ca346048447f2f3c5f9fc667728b44c7a0b23f886f63f8c78a809b8c142`);
  `vision.safetensors` 902,834,224 B (`d0664fa9827f5b0781f6086a47e8a7ab7c57736b365ae5a7e8c1b2cdf6488772`).
- Plan `qwen4-35b-autoround-ar4-v1` SHA-256
  `4ee3a31ca269ab049b0a1615a9fe5f6fb4ffde9605cdcb0073ba69fbfa0e29c0`.
- Catalog promotion: `qwen4-35b-autoround-native` (`XeWay Native`) points at this pack via
  `~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-AutoRound-native`; `xeway sizes` reports
  `INT4 44.2 GB needs 19.2 GiB all in VRAM 256K x1 local files ready`, and `xeway get qwen4-35b-autoround-native
  INT4` writes a `--pack`-only config with `--spec 4`, native MTP and dynamic vision.
- Frozen release `release/xeway-1.3.0-native-rc1` rebuilt with the native HC_Q8 hook (engine `xestrata-engine`
  SHA-256 `ce7fd1a4f5dea0e58673a8e1e57a9478128451de459b8c5b5a760f06968a51bd`, build binary before RPATH patch
  `691f63ba2d81f30ca7582b2c170ca5241f35ffcaa00ad0c280a7ef66169a887a`; `MANIFEST.sha256` 544/544 OK, SHA-256
  `0b28c7a395f67cb4f695a03abc3009e29ee777a82b1f560c311975173f93b241`); frozen-release server smoke on the frozen
  pack (`release_smoke_hcq8/`) loaded in 32.02 s and answered `4`.
- Public Hub artifact: `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` (public; `README.md`, `LICENSE`, and the frozen pack
  files with `xeway_model.json`; pack commit `4db5f31750edbbab04ce0743e1aecc9b8d881ae1`, model card refreshed with
  the final HC_Q8 results at commit `c7592c962c166d8a001f848bcc4f57bf788c3f07` and the tensor-parallel
  support/results at commit `bab8c623984c6d578c107d7c1c3e07a627efabce` and MXFP4/helper/sidecar/TUI update at commit
  `676d68b9a305eeeda149786b20ff04e27082c305`, license
  `bedb798fd93b00afeebf5b09aa0b94a2fb8d71db`; remote `xeway_model.json` SHA-256 matches the frozen manifest).

### Performance

**Matched against UD-Q4_K_XL, final HC_Q8 engine** (one B70 `xe0`, local NVMe, context 131072, `--spec 4` MTP,
`--batch 2`, 3 repeats per cell; evidence `ar4-qual-20261227/fullqual_hcq8/native_bench.json` vs
`full-qual-20261227/retune_mmqauto_baseline_bench.json`):

| Arm | c=1 median tok/s | c=2 aggregate median tok/s | 5.4K prompt cells | Load |
|---|---:|---:|---:|---:|
| AR4 native AutoRound4 + HC_Q8 | **161.2** (157.8–162.7) | **203.2** (200.1–205.1) | 1.68–1.88 s | 30.01 s |
| UD-Q4_K_XL baseline | **148.2** (143.8–151.2) | **189.6** (186.1–190.0) | 1.85–1.97 s | 28.02 s |

Native AR4 is **+8.8% c=1 / +7.2% c=2** faster than the matched baseline and faster on prompt cells. Before the
native HC_Q8 dense hook (below), the same pack measured **150.5** (145.7–151.7) / **189.3** (187.1–190.1) tok/s
(parity, +1.6% / −0.2%). Evidence: `fullqual_hcq8/native_bench.json` and `fullqual/native_bench.json`.

**AR4 vs the Q4_0 repack** (same engine/flags, one B70, context 32768, MTP spec3, `--batch 4`, local NVMe,
identical weights):

| Arm | c=1 median tok/s | c=4 aggregate median tok/s | 5.4K prompt cells |
|---|---:|---:|---:|
| AR4 (16.61 GB experts) | 145.0 | 237.1 | 1.54–1.87 s |
| Q4_0 repack (18.12 GB experts) | 149.3 | 238.2 | 1.59–1.92 s |

AR4 saves 1.51 GB (8.33%) of expert bytes and is within ~0.5% at c=4; the spread nibble decode keeps the format at
parity with Q4_0. Evidence: `ar4-qual-20261227/native_bench.json` and `native_q4_bench.json`.

### HC_Q8 rerun after native dense parity (2026-12-27)

After wiring native packs to build the same `XESTRATA_HC_Q8` copies as the GGUF `NativeDense` path, the full gate
rerun (`ar4-qual-20261227/fullqual_hcq8/`, build engine `691f63ba…`) passed: 131K core **20/20**, tools **40/40**,
MTP parity **3/3**, vision **4/6** (known white-field ambiguity), fixed quality probe **22/24** (greedy 11/12 +
sampled 11/12; failures `q9`, `s9`), load 30.01 s.  Decode rose to **161.2 tok/s c=1 / 203.2 tok/s c=2** (vs
baseline 148.2 / 189.6 = **+8.8% / +7.2%**), with prompt cells 1.68–1.88 s vs baseline 1.85–1.97 s.  The frozen
release was then rebuilt with the hook (engine `ce7fd1a4…`, MANIFEST 544/544 OK `0b28c7a3…`) and smoke-tested
(`release_smoke_hcq8/`: load 32.02 s, answer `4`).  Evidence: `ar4-qual-20261227/fullqual_hcq8/`.

## Multi-card layouts (2026-12-27)

The native pack runs on multiple Intel cards as a tensor-parallel pair, a layer split, or replicas:

- **Two-card tensor parallel** (`xeway set <id> layout tensor` or `xeway halves ID`): `engine/tools/native_pack_half.py`
  splits the frozen pack into two halved native packs (`<pack>-tp2-r0` and `<pack>-tp2-r1`; each dense
  3,183,968,000 B, experts 8,304,721,920 B, MTP dense 51,558,400 B + experts 427,819,008 B; PLE/vision/tokenizer are
  symlinks to the shared source files; ~24 GB extra local disk).  The halves keep the source quantization blocks
  whole (AutoRound4 rows/columns, kind-6 Q8_0 blocks, Q8_0 MTP experts), halve `model.meta`, and carry a derived
  `xeway_model.json`.  `xeway` selects `engine/xestrata-engine-tp2`, sets the tensor-layout environment
  (`XESTRATA_TP_BF16=1`, `STRATA_PREFILL_MMQ=1`, ...), and passes `--tp-pack`, `--tp-mtp`, `--tp-device` with no
  GGUF `--native`/`--tp-native`.  On `xe0`+`xe1` (`--tp-device 0000:07:00.0`,
  `ONEAPI_DEVICE_SELECTOR=level_zero:0,1`, local NVMe, 131K, spec4, batch 2):
  - load **24.01 s** (single card 30.01 s), 131K core **20/20**, tools **40/40**, MTP on/off parity **3/3**,
    vision **4/6** (known visible ambiguity), fixed quality probe **21/24** (greedy 11/12 + sampled 10/12; failures
    `q9`, `s9`, `s10`) vs matched UD-Q4_K_XL **21/24** and single-card AR4 **22/24**; deterministic greedy-24 remains
    **20/24 vs 20/24**.
  - matched decode: **188.3 tok/s c=1 / 232.6 tok/s c=2** vs single-card HC_Q8 **161.2 / 203.2**
    (**+16.8% / +14.5%**) and baseline **148.2 / 189.6** (**+27.1% / +22.7%**); 5.4K prompt cells **1.96–2.23 s**
    (single-card 1.68–1.88 s, baseline 1.85–1.97 s) — TP trades slower prefill exchanges for faster decode.
  - Both GPUs build the Q8_0 HC copies, GPU 1 borrows the half pack's kind-6 `output.weight` as its native head
    (split draft head `0..124160` / `124160..248320` on the two cards), and all 10,240 expert halves stay resident
    (7.73 GiB experts on GPU 1; 23.64 GiB expert-cache room on GPU 0).  Seeded requests use the peer-aware `draft()`
    path (`draft_chain_submit` is disabled on TP), so seeded requests run at full speed and no draft-ring waits time
    out.  Evidence: `ar4-qual-20261227/native_tp/full_xestrata_tpbf16/`.
- **Two-card layer split** (`--layer-split 20 --split-device 1`, `ONEAPI_DEVICE_SELECTOR=level_zero:0,1`):
  the last layer-split stage attaches the pack's native `output.weight` as its `NativeHead` (the single-GPU
  native-pack attach path), so the native MTP draft layer binds on the last stage.  On `xe0`+`xe1`: load **32.02 s**,
  `2+2` -> `4`.
- **Two single-card replicas** (the same pack on `xe0` and `xe1`, separate server processes): both loaded
  concurrently (54.02 s wall for both) and each answered `4`.
- **Helper card:** offered (`no_helper` removed); smoke-tested on xe0+xe1 with `--expert-cache 6000
  --expert-cache-device1 3000` (load 40.02 s, 2/2 answers; CUDA1 held 3000 additional experts / 4.53 GiB and served
  2,400+ helper entries per request).  4/6/8-card pair counts and Alchemist/smaller-VRAM hardware remain unmeasured
  (covered by xeway unit tests).
  XeWay's pair layout builds 4/6/8-card pairs as replicas, but only one two-card pair was measured; Alchemist and
  smaller-VRAM shapes are unmeasured.

Evidence: `ar4-qual-20261227/native_tp/full_xestrata_tpbf16/` and `ar4-qual-20261227/multicard/result.json`.

## Full qualification on `xe0` (2026-12-27)

Single Arc Pro B70 (`0000:03:00.0`), local NVMe, production server untouched on `xe2/32124`, build engine SHA-256
`691f63ba2d81f30ca7582b2c170ca5241f35ffcaa00ad0c280a7ef66169a887a` (rebuilt frozen release `ce7fd1a4…`), frozen AR4
pack, `--max-context 131072 --kv int8 --kv-resident 0 --mmap-experts --resident-budget-gib 10 --ple-io direct
--spec 4 --draft mtp --vision` with dynamic vision, `--batch 2`. Evidence:
`ar4-qual-20261227/fullqual_hcq8/native_summary.json` and suite JSON files.

| Gate | Result |
|---|---|
| Load | **30.01 s** |
| 131K core (`qual.py core`, ladder 8K/32K/120K, cache reuse, 2×96K, 4×24K, over-limit, cancel/recovery) | **20/20 PASS** |
| Tools (`qual.py tools`) | **40/40 PASS** |
| Vision (`qual.py vision`) | **4/6** (multi-image + video pass; ambiguous red-rectangle-on-white PNG answers `white`; solid red returns `red`; same known ambiguity as the GGUF reference, engine/SVE bytes identical) |
| MTP on/off parity (`4`, `Tokyo`, `XEWAY-NATIVE-PARITY`) | **3/3 PASS** |
| Throughput vs matched UD-Q4_K_XL (131K, spec4, with HC_Q8) | **161.2 vs 148.2 tok/s c=1 (+8.8%); 203.2 vs 189.6 c=2 (+7.2%); prompt 1.68–1.88 vs 1.85–1.97 s** |
| Quality (fixed 24-question probe) | **22/24 vs 21/24** — see below |

### Quality gate (deterministic seeded requests; fixed 24-question probe)

Seeded serve requests now run a deterministic mode (fixed full MTP verify windows, no suffix/lookup/copy-edit/ngram
drafts, Gumbel auto off): three sequential identical `s10` requests (`temperature=1`, `top_p=0.95`, `top_k=20`,
`seed=11`) returned the same 19,525-token response (SHA-256 `f6860ee7f3426fdc…`, answer 13358); before the change
they returned 1430, 3358 and 20627.  The fresh quality probe on the rebuilt engine (`qual_det_final/`,
937.8 s) scored **22/24** (greedy **11/12**, sampled **11/12**; only `q9` and `s9` fail) vs the matched
UD-Q4_K_XL baseline run **21/24** (10/12 + 11/12; failures `q9,q10,s9`).

For a strict deterministic comparison, the 12 sampled questions were also run greedily (temperature 0) on both arms
(`ar4-qual-20261227/greedy_quality_20261227/summary.json`): **AR4 20/24** (greedy 10/12 + sampled-greedy 10/12,
failures `q9,q10,s9,s10`) vs **UD-Q4_K_XL 20/24** (greedy 10/12 + sampled-greedy 10/12, failures `q9,q10,s9,s11`).
Note the greedy half of the official probe (requests without a seed) still uses the cost-aware window policy, so
individual hard answers such as `q10` can vary between runs (`q10` passed in `qual_det_final`); the seeded sampled
half is reproducible, and a run needing every request bit-reproducible can pass `--spec-window min-p --spec-min-p 0
--suffix-draft 0`.  The quality gate is **pass on parity/improvement**; evidence: `qual_det_final/` and
`greedy_quality_20261227/`.

## Matched A/B against vLLM-XPU

> Note: this A/B ran before the native `XESTRATA_HC_Q8` dense hook; the current native engine is faster on the
> same pack (see the 131K matched result above).

`ar4-qual-20261227/bench_ab.py` runs both arms on one B70 (`xe0`, `0000:03:00.0`), local NVMe storage, context
32768, MTP enabled (native `--spec 3` = one target + two drafts; vLLM-XPU sidecar MTP-2), four 512-token writing
prompts at c=1 and c=4 (3 repeats each) plus 5.4K prompt cells.  Both arms ran through their normal XeWay entry
points (native `serve/server.py` with `--batch 4`; vLLM through `xeway_sidecar.py` with the pinned
`vllm/vllm-openai-xpu` image, one-card `ZE_AFFINITY_MASK=0`, `--language-model-only`, MTP-2, PLE disk offload from the
local checkpoint).  vLLM needed `--gpu-memory-utilization 0.92` on one 32 GB card (0.85 failed with no KV memory);
it started with a 35,918-token KV pool at 32K context.  Local PLE representation differs by implementation: native
Q8_0 pack table vs vLLM checkpoint BF16 disk offload; both are local NVMe, not CIFS.

| Metric | Native AR4 | vLLM-XPU sidecar | Native vs vLLM |
|---|---:|---:|---:|
| Load | 34.03 s | 72.05 s | native 2.1× faster |
| c=1 median tok/s (3 reps) | **145.0** (145.0, 153.6, 134.7) | **96.7** (81.0, 98.8, 96.7) | **+50.0%** native |
| c=4 aggregate median tok/s (3 reps) | **237.1** (233.6, 237.1, 243.7) | **242.6** (79.4 cold, 243.0, 242.6) | **−2.3%** native |
| c=1 per-chat median | 152.9 | 100.5 | native +52% |
| c=4 per-chat median | 64.7 | 72.6 | vLLM +12% |
| 5.4K prompt cells | 1.54–1.87 s | 4.26–8.88 s (warm 4.26–4.53) | native ~2.5× faster |

vLLM's first level repeats (rep 0) include graph/JIT cold time (c=1 81 tok/s TTFT 1.15 s; c=4 79.4 tok/s with
17.6 s TTFT); the median is taken over all three repeats per the pre-registered rule.  Evidence:
`ar4-qual-20261227/{native,vllm}_bench.json` and logs.  Conclusion: **native AR4 is the low-concurrency/load/prompt
winner; the vLLM-XPU sidecar is roughly equal at c=4 (within ~2.3%, inside run spread) and better per-chat at
c=4**, so there is no case for replacing the native path with vLLM for single-stream use on Intel.


## Native INT8 / INT3 / INT2 AutoRound expert tiers (2026-12-27)

The native engine and writer now implement the remaining AutoRound plan tiers as group-128 layouts in
`engine/include/strata/kernels/autoround_tiers.hpp`:

| Plan name | Engine type | Block bytes / 128 values | Bits/weight | Layout | Quantizer source |
|---|---:|---:|---:|---|---|
| `AutoRound8` | `0x58530007` | 130 | 8.125 | 128 signed int8 codes + fp16 scale (symmetric, [-127,127]) | tier source (`--tier-model`) |
| `AutoRound3` | `0x58530008` | 52 | 3.25 | 128 3-bit affine codes (packed bitstream) + fp16 scale + fp16 bias | tier source (`--tier-model`) |
| `AutoRound2` | `0x58530009` | 36 | 2.25 | 128 2-bit affine codes (4 per byte, low-first) + fp16 scale + fp16 bias | tier source (`--tier-model`) |

Engine paths: `Split<type>` decode (`iq_kernels.cpp`), `dq_autoround{8,3,2}` FP16 dequant fallback, `Dec<type>`
MMQ prompt products (with the min/bias term for INT3/INT2 in `has_min`), CPU row/dot reference
(`native_expert.cpp`), `native_expert_supported`/layout geometry, and `native_expert_parity --ar8/--ar3/--ar2`
(2048×512 synthetic expert, CPU vs GPU vs float reference: **0 failures**, CPU/GPU relative error ~1e-2).

Tier plans: `tools/tier_plans/qwen4-35b-autoround-{int8,int3,int2}.json`.  The earlier local blockwise-FP8-derived
experiments were superseded on 2026-12-28.  The catalog INT3/INT2 packs are now derived from the AutoRound
compressed-tensors checkpoint's own INT4 expert weights (`intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`, revision
`98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d`; `--tier-model` same checkpoint) with `--reuse-pack
/home/webadmin/xeway-native-auto-round-ar4-v1`, so dense/PLE/vision/MTP/tokenizer are shared and only
`experts.bin`/`native_experts.txt`/manifest are new.  The complete packs are staged publicly on the Hub and wired
into the one XeWay Native family entry (`qwen4-35b-autoround-native`, INT4/INT3/INT2 tiles):

| Tier | Public staged repository (pack files) | Expert bytes | Pack bytes (files + manifest) | Manifest SHA-256 |
|---|---|---:|---:|---|
| INT4 | `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` rev `64a617d17ab977a2fd406132563b4e57de79caea` | 16,609,443,840 B | 44,172,796,674 B | `xeway_model.json` in repo |
| INT3 | `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3` rev `ebbc2d0332eeeaf0f55a0102e433362056524207` | 13,086,228,480 B | 40,649,581,590 B | `4f17d8a4a14dae89faebe923ed6deab6a0fd4fbe0a259ebd2050609519ed5593` |
| INT2 | `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT2` rev `ed71770ad557501cd1b43d56373dcc54c5f9b103` | 9,059,696,640 B | 36,623,049,695 B | `f91dc6ef9037f90e4e8137b0a07d6be02a72971932ae59d0c20c249b436ad21d` |

The INT4/INT3/INT2 tiles download the complete staged pack from those public repositories via the TUI/`xeway get`
(no local re-quantization or upstream checkpoint download is needed for Qwen4 now).  INT3/INT2 bytes were built and
uploaded; full quality/speed gates for those two tiers remain open, so INT4 stays the qualified primary pack and
MXFP4 stays the qualified alternative.  MXFP8/FP8 compressed-tensors checkpoints remain on the vLLM-XPU sidecar path.

## Native MXFP4 experts (`kNativeMxfp4 = 0x58530005`)

The upstream `intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound` checkpoint (revision
`2e67c19a07784c076feb057d5dc239912941d4e1`, 46.49 GB, 33 shards) stores its routed-expert projections in
compressed-tensors MXFP4: `weight_packed` U8 `[out_f, in_f/2]` (two E2M1 codes per byte, `even_low`: value `2j`
in the low nibble, `2j+1` in the high) plus `weight_scale` U8 `[out_f, in_f/32]` (one E8M0 exponent per 32
values, 4.25 bpw).  Its PLE n-gram shards are MXFP8 (`weight` F8_E4M3 + `weight_scale` U8 E8M0 per 32 columns);
all other tensors are BF16.

XeWay's native pack keeps the experts in the engine's existing `kNativeMxfp4` layout without requantizing:

| Offset in a 136-byte BlockX8 (256 values) | Bytes | Contents |
|---:|---:|---|
| 0 | 8 | E8M0 scale byte for each of the 8 32-value sub-blocks |
| 8 | 128 | 8 sub-blocks of 16 code bytes in `split_half` order: byte `j` low nibble = value `j`, high nibble = value `j+16` |

`tools/autoround_qwen4_native.py` writes this with the `Mxfp4` tier plan
(`tools/tier_plans/qwen4-35b-autoround-mxfp4.json`): the writer checks the upstream U8 shapes, regroups the eight
32-value blocks into `mxfp4::BlockX8`, and permutes nibbles from `even_low` to `split_half` (values and scales are
unchanged).  `_write_ple` decodes the MXFP8 PLE shards (`e4m3fn * 2^(E8M0-127)`) into the pack's Q8_0 PLE table so
no extra PLE format or kernel is needed.  `build_native_pack` accepts a compressed-tensors checkpoint only when its
quantized groups are MXFP4 experts (with optional MXFP8 PLE shards); MXFP8-expert-only checkpoints and other mixed
quantizations are refused with an explicit message.

Engine paths:

- GPU decode: the existing `Split<kNativeMxfp4>` / `Dec<kNativeMxfp4>` grouped-expert kernels in
  `iq_kernels.cpp` / `iq_mmq_kernels.hpp`; `dq_mxfp4` was added to the FP16 dequant dispatch and `native_expert_supported`
  accepts `kNativeMxfp4` for both gate/up and down.
- CPU reference/fallback: `native_expert.cpp` decodes `BlockX8` rows, multi-token Q8_0 rows and layout geometry.
- Parity: `build/engine-qwen4-verify/native_expert_parity --mxfp4` (CMake test `native_expert_parity_mxfp4`) on a
  synthetic 2048×512 expert: CPU-vs-float `1.00e-2`, GPU-vs-float `1.22e-2`, CPU-vs-GPU `1.43e-2`, **0 failures**.
- Writer tests: `tests/test_autoround_qwen4_pack.py` covers the nibble/scale regroup byte-for-byte, a full
  synthetic MXFP4 checkpoint with MXFP8 PLE build (expert bytes, manifest, PLE decode to Q8_0 1.0 rows) and refusal
  of mixed non-PLE MXFP8 modules.

### Real MXFP4 pack and qualification (2026-12-27)

Built at `/home/webadmin/xeway-native-auto-round-mxfp4-v1` (linked as
`~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-MXFP4-AutoRound-native`; checkpoint at
`/home/webadmin/mxfp4-ckpt`, linked as `.../intel-Qwen4-35B-A3B-MXFP4-AutoRound`; local NVMe).  `xeway_model.json`
hashes 16 files totalling **44,676,106,912 B** (manifest SHA-256
`ed6581643101ee709bd92fa6b097473f2916ee3fa5655162c37d803be9e02f58`):

| File | Bytes | SHA-256 |
|---|---:|---|
| `experts.bin` | 17,112,760,320 | `3cf38cbdddd09e7f4bb031586d2d8c6b808c6ada91638c95420be8f7aa88cd02` |
| `dense.bin` | 3,966,733,824 | `45e07ca346048447f2f3c5f9fc667728b44c7a0b23f886f63f8c78a809b8c142` |
| `ple.bin` (MXFP8 decoded Q8_0) | 21,760,487,424 | `8b2222954b860739bab4f3a2f185a40d469af2e0853ef732ea803aeec390679c` |
| `vision.safetensors` | 902,834,224 | `d0664fa9827f5b0781f6086a47e8a7ab7c57736b365ae5a7e8c1b2cdf6488772` |

Qualification on one B70 (`xe0`, local NVMe, 131K context, `--spec 4` MTP, `--batch 2`; evidence
`ar4-qual-20261227/mxfp4_qual/`, build engine `91f94cde…`):

- Parity **3/3**, load **28.02 s** (parity mtp 34.02 s / nomtp 24.01 s), 131K core **20/20**, tools **40/40**,
  vision **6/6** (video frame included), deterministic greedy-24 parity 20/24.
- Fixed 24-question quality probe **20/24** (greedy 11/12 + sampled 9/12; failures q9, s9, s10, s11) vs native AR4
  **22/24** and matched UD-Q4_K_XL **21/24** — MXFP4 is slightly lower quality than AR4 (consistent with the
  upstream model card's 99.36% average recovery / NO-GO gate), so AR4 remains the primary INT4 native pack.
- Matched decode **155.7 tok/s c=1** (153.5–163.1) / **202.2 c=2** (197.4–202.7), 5.4K prompt cells **1.53–1.88 s**
  vs native AR4 **161.2 / 203.2**, **1.68–1.88 s**, and baseline UD-Q4_K_XL **148.2 / 189.6**.  MXFP4 is **+5.1%**
  c=1 / **+6.6%** c=2 over the GGUF baseline, about **3% slower c=1** and equal c=2 vs AR4, with 0.5 GB more
  experts on disk (4.25 vs 4.125 bpw).
- Frozen release `release/xeway-1.3.0-native-rc2` (engine `6c20b085…`, tp2 `dd957faa…`, `MANIFEST.sha256`
  `32c2acb1…`, 546/546 OK) smoke-loaded this pack in 28.02 s and answered `4` / `Tokyo` (`mxfp4_qual/release_smoke/`).

TUI/CLI: `qwen4-35b-autoround-mxfp4-native` (and `qwen4-35b-autoround-native`) now carry a `native_pack` source;
the TUI setup / `xeway get FAMILY SIZE` can download the upstream public checkpoint to local NVMe, run
`tools/autoround_qwen4_native.py` with Q8_0 dense/PLE/MTP, validate the pack and write the `--pack` config (resume,
disk check, SHA-256 verification, source checkpoint kept for rebuilds).

## Tier roadmap (AutoRound quant plan and MXFP native support)

| Tier | Upstream checkpoint status (2026-12-27) | Native engine status |
|---|---|---|
| INT4 W4A16 | `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` present | **implemented and qualified** (`AutoRound4`, this pack) |
| INT8 / INT3 / INT2 | no AutoRound-calibrated INT8/3/2 checkpoint published; INT3/INT2 are quantized from Qwen4's own AutoRound INT4 experts | **native formats/kernels implemented** (`AutoRound8/3/2`, parity pass); INT3/INT2 packs staged publicly and wired as tiles; INT8 tile planned; full INT3/INT2 quality/speed gates remain open |
| MXFP4 | `MXFP4-AutoRound`, `MXFP4-Tuning-AutoRound` present (`compressed-tensors`, E2M1 + E8M0/32) | **implemented and qualified** (`kNativeMxfp4` BlockX8 + MXFP8 PLE decoded to Q8_0; real pack, parity/load/core/tools/vision/quality/bench above); catalog/TUI selectable with trade-off note (AR4 remains primary) |
| MXFP8 | `MXFP8-AutoRound` present (`compressed-tensors`, E4M3 + UE8M0/32) | not yet wired for the Qwen4 native pack (writer refuses MXFP8 experts; use the vLLM-XPU sidecar) |
| FP8 generic | — | native FP8/compressed-tensors kernels remain deferred (sidecar/GGUF path) |
