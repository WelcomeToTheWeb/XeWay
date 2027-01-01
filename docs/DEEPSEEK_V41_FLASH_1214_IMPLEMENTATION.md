# DeepSeek-V4.1-Flash-1214 capability record

Updated: 2026-12-24. This is the implementation record `docs/MODEL_IMPLEMENTATION.md` requires for a new model. Status
meanings are `PASS` (the exact advertised configuration passes end to end), `PARTIAL` (some paths work, the advertised
capability is incomplete or untested), `FAIL` (required and currently failing), `UNKNOWN` (no adequate evidence) and
`N/A` (evidence-backed absence or agreed out-of-scope). `PARTIAL`, `FAIL` and `UNKNOWN` block the advertisement of the
row they belong to and keep the optimization gate locked.

**Update 2027-01-01 — Full XeWay Native (`MXFP4`, Playbook mixed `INT3`/`INT2`), Vision (`E3`), DSpark (`E4`), and DSML (`E6`) GPU-qualified on 3× Arc Pro B70:**
On `xeway-2.0.0` (engine SHA-256 `1938ad8a06ff7e442996c413bfff3e5da4c287f327685e3b30449f463b88b1b0`, local NVMe, 3× Intel Arc Pro B70 32 GB, `--layer-split 13,26 --split-device 1,2 --max-context 32768 --mmap-experts --expert-cache auto --vram-reserve-mib 512`), all three Playbook-aligned native tiers (each bundling native `vision.{bin,txt}` 0.97 GB + lossless MXFP4 `dspark/` 7.94 GB) passed end-to-end GPU qualification ([`engine/data/records/ds41-native-qual-2027-01-01.json`](../engine/data/records/ds41-native-qual-2027-01-01.json)):
- **3-card watchdog fix (`PASS`):** `MXFP4` (510.22 GB) loaded in `79.9 s`, decoded at **3.65–3.67 tok/s** (`draft=off`); mixed `INT3` (454.17 GB) loaded in `151.4 s`, **2.39 tok/s** (`draft=off`), coherent text & code; mixed `INT2` (386.22 GB) loaded in `114.2 s`, **3.85 tok/s** (`draft=off`), coherent text & clean iterative Fibonacci.
- **Native Vision (`E3`, `PASS` for XeWay Native):** CPU `xestrata-vision` encoded 336×336 in `1,274 ms` (`184` tokens), `GENI` on 3× B70 `MXFP4` answered `"The square is red and the number inside it is 42."`.
- **Native DSpark (`E4`, `PASS` for XeWay Native):** synthetic GPU `d_cstate_` rollback parity (`ratio=2`, odd & even prompts, 24/24 greedy tokens) and real 748B `MXFP4` greedy parity (`exact=True`) both passed; code acceptance hit **80.0%** (`36/45`, `MXFP4`), **78.3%** (`36/46`, `INT3`), and **97.1%** (`33/34`, `INT2`).
- **DSML Tool Calling (`E6`, `PASS` at engine+parser level):** live weather tool prompt on 3× B70 `MXFP4` emitted `<｜DSML｜ calls>` parsed by `serve/dsml.py` into `[('get_weather', {'city': 'Tokyo'})]`; fixed `engine/tools/strata_tokenizer.py` to decode literal added tokens (`｜DSML｜`, id `128825`) cleanly across all 129,280 vocab entries.
- **Remaining open items:** fixed 24-question quality probe, long-context needle (131K–1M), HTTP `/v1/chat/completions` multi-turn soak, Alchemist/smaller-VRAM runs, batching (`E5`), and INT8 KV (`E7`). Details: [`DEEPSEEK41_NATIVE_PACK.md`](DEEPSEEK41_NATIVE_PACK.md).

**Update 2026-12-28 — XeWay Native pack built and smoke-run:** the GGUF rows below remain the record for the
Unsloth/ISTA/AtomicChat GGUF artifacts. A GGUF-free XeWay Native pack was built from
`intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` and staged in the private Hub repository
`XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4` revision
`3baf8adde2083f10ca18f20168d1e1115ea3cece` (**501,312,262,954 B**). On `xeway-2.0.0` (engine SHA-256
`eca3a8c996320470f65995455311b831c5d407b62088924165425da8ebe78dd4`, local SATA SSD, 32K context,
`--mmap-experts --expert-cache auto --spec 0 --draft off`) the MXFP4 pack loaded and answered the short
prompt with `Paris.` on **one** Arc Pro B70 (load 188.05 s; 18-token prompt TTFT 48.25 s; decode **0.368 tok/s**)
and on **two** Arc Pro B70s (`--layer-split 20 --split-device 1`, load 302.09 s; TTFT 38.67 s; decode
**0.367 tok/s**). The **3-card** layout (`--layer-split 13,26 --split-device 1,2`) became ready in 242–302 s
but every first 18-token prompt failed with the engine's GPU-copy `watchdog_stall` (exit 3, no tokens),
also with `--vram-reserve-mib 1024`; 3-card prompt-path support is open and unqualified. Derived
INT4/INT3/INT2 tiers are being built and staged separately; no fixed quality probe, long-context needle, derived-tier
runtime, GGUF 1214 run or Alchemist/smaller-VRAM run is recorded. Details and evidence:
[`DEEPSEEK41_NATIVE_PACK.md`](DEEPSEEK41_NATIVE_PACK.md).

**Where this record stands (2026-12-24):** phase 0 (contract) is written and phase 3 has started on the product side —
the XeWay catalog, fetch plan, per-machine fit and config writer — while four engine rows are still open (`E1`-`E4`
below).  No DeepSeek-V4.1-Flash-1214 file has been run on this machine: the smallest offered build is 217 GB (unsloth
`UD-IQ1_S`) against 259 GB free, and the engine-side gaps would stop two of the three repositories before a prompt.
The engine-side evidence cited here is from upstream XeMaya's runs of the **1017** release of the same architecture
(`engine/xemaya/STATUS.md`, `engine/xemaya/benchmarks/`), which says the code path works, not that 1214 works; the
exception is `E1`'s `Q1_0` row code, which is built and parity-run on this machine's own toolchain (synthetic weights,
no 1214 file).

## Contract

- **Model / family:** DeepSeek-V4.1-Flash-1214 (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, MIT), GGUF architecture
  `deepseek41`, released 2026-12-14.  748B parameters, 16B active a token; 763.2B counting the Engram tables
  (ISTA-DASLab's card).
- **Catalog families (3), group `ds41`:**
  | Family | Publisher | Repo | Quants offered |
  |---|---|---|---|
  | `ds41-unsloth` | Unsloth | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | 11: `UD-IQ1_S` … `UD-Q8_K_XL`, `Q8_0`, `BF16` |
  | `ds41-gsq` | ISTA-DASLab (GSQ-RCO) | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | 2: `IQ1_M`, `IQ2_XXS` (`IQ1_S` withheld, `E1`) |
  | `ds41-atomic` | AtomicChat (Uncensored) | `AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` | 6: `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q2_K-Fast`, two `-Engram-Q*` variants |
- **Architecture** (GGUF metadata, verified on all three repositories): 40 blocks; hidden 5,120; 64 heads of
  `key_length` 512 with **one** KV head (MQA over a compressed cache); `q_lora_rank` 1,280; `o_lora_rank` 1,024 in 8
  output groups; 4 hyper-connection residual streams (Sinkhorn 20); 384 routed experts of 2,304 (6 a token, sqrt-softplus
  gating, noaux-tc, scale 1.5) plus one shared expert; sliding window 128.
- **Attention state (CSA/HCA):** four KV-source blocks `[2, 8, 14, 20]` with compress ratios `2, 2, 2, 1`; eight
  indexer sources `[2, 8, 14, 20, 24, 28, 32, 36]` of 32 heads × 128, top-512; candidate blocks from block 20 (2,048
  blocks of 8).  Blocks 0-1 and 40-42 in `compress_ratios` are outside `block_count` and unused.
- **Engram** (the PLE n-gram table): blocks 1 and 14, 4-gram hash, 8 heads × 256, 16M-entry heads, rows read from the
  SSD one at a time; one tensor, `per_layer_token_embd.weight`.
- **Context:** native 1,048,576 tokens (`deepseek41.context_length`); YaRN ×16 from 65,536; vocabulary 129,280.
- **Advertised serving context and concurrency:** 1M × **1 chat**.  The DS4.1 block keeps one set of rings and
  compressed caches and has no batch slots (`E5`); the catalog therefore carries `max_par: 1`, and a config is written
  at 131,072 tokens (`write_plain_config`'s conservative start), which the settings raise to 1M.
- **Layouts offered:** one card, or a layer split over any 2..N cards of the machine (`--layer-split auto`, or explicit
  points; `layout_cfg`), every expert not in the VRAM tier going to RAM or the file.
- **Target machine for the fit figures:** 2 × Intel Arc Pro B70 (32 GB), 91.7 GiB RAM — the local reference rig
  (`LOCAL.md`).  Nothing below is a claim about another machine's speed.
- **Modalities:** text **advertised**; image input is a model capability that the engine does not implement yet (`E3`);
  the DSpark draft exists as a file but no engine argument takes it (`E4`).

## Artifacts and measured sizes

The dense/expert split is measured, not estimated: `tools/ds41_gguf_split.py` reads every shard's tensor table (HTTP
range requests, no weights) and sums each tensor's bytes by role with ggml's block geometry.  The totals reproduce each
shard's file size to the byte (the tool prints 1,043 tensors for a shard set, the same count XeMaya's manifest test
found for 1017).

| Family · quant | Download | Dense path | Engram table | Routed experts |
|---|---:|---:|---:|---:|
| unsloth `UD-IQ1_S` | 233.0 GB | 6.66 GiB | 103.00 GiB | 107.31 GiB |
| unsloth `UD-IQ1_M` | 250.4 GB | 7.07 GiB | 103.00 GiB | 123.13 GiB |
| unsloth `UD-IQ2_XXS` | 300.5 GB | 7.84 GiB | 125.89 GiB | 146.11 GiB |
| unsloth `UD-Q2_K_XL` | 334.8 GB | 7.90 GiB | 125.89 GiB | 178.01 GiB |
| unsloth `UD-IQ3_XXS` | 394.7 GB | 8.52 GiB | 150.21 GiB | 208.89 GiB |
| unsloth `UD-IQ3_S` | 423.6 GB | 8.37 GiB | 150.21 GiB | 235.95 GiB |
| unsloth `UD-Q3_K_XL` | 491.2 GB | 9.96 GiB | 194.56 GiB | 252.96 GiB |
| unsloth `UD-Q4_K_XL` | 506.9 GB | 8.54 GiB | 194.56 GiB | 268.95 GiB |
| unsloth `UD-Q8_K_XL` | 508.4 GB | 15.68 GiB | 183.11 GiB (FP8) | 268.95 GiB |
| unsloth `Q8_0` | 514.5 GB | 15.68 GiB | 194.56 GiB | 268.95 GiB |
| unsloth `BF16` | 698.8 GB | 15.68 GiB | 366.22 GiB | 268.95 GiB |
| ISTA `IQ1_S` | 103.8 GB + 110.6 GB Engram | 5.74 GiB | — (separate file) | 90.97 GiB |
| ISTA `IQ1_M` | 121.0 GB + 110.6 GB Engram | 5.74 GiB | — (separate file) | 106.98 GiB |
| ISTA `IQ2_XXS` | 138.8 GB + 110.6 GB Engram | 5.97 GiB | — (separate file) | 123.30 GiB |
| AtomicChat `IQ1_M` | 231.5 GB | 5.88 GiB | 103.00 GiB | 106.69 GiB |
| AtomicChat `IQ2_XXS` | 249.0 GB | 5.88 GiB | 103.00 GiB | 123.00 GiB |
| AtomicChat `IQ2_XS` | 292.2 GB | 5.88 GiB | 103.00 GiB | 163.21 GiB |
| AtomicChat `Q2_K-Fast` | 303.7 GB | 5.88 GiB | 103.00 GiB | 173.96 GiB |
| AtomicChat `IQ2_XXS-Engram-Q3_K` | 222.9 GB | 5.88 GiB | 78.68 GiB | 123.00 GiB |
| AtomicChat `IQ2_XS-Engram-Q2_K` | 246.1 GB | 5.88 GiB | 60.08 GiB | 163.21 GiB |

Auxiliary files (pinned in the catalog where used):

| File | Size | SHA-256 | Use |
|---|---:|---|---|
| ISTA `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` | 110,595,290,720 | `ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a` | the shared Engram table of the ISTA builds, read by `--engram-gguf` (`E2`) |
| unsloth `mmproj-BF16.gguf` | 972,208,288 | `22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346` | vision projector (`E3`) |
| ISTA `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 972,208,096 | `2ea2e7ba633ce29279d184392314874258cf34fb6d7f9be4572e2cc2e6f82cde` | vision projector (`E3`) |
| AtomicChat `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 972,208,064 | not pinned (nothing fetches it) | vision projector (`E3`) |
| unsloth `dspark-…-Q8_0.gguf` | 7,976,914,912 | `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887` | DSpark draft (`E4`) |
| ISTA `dspark-…-MXFP4.gguf` | 8,506,280,032 | `f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd` | DSpark draft (`E4`) |
| AtomicChat `DeepSeek-V4.1-Flash-1214-DSpark.gguf` | 8,506,279,680 | `d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c` | DSpark draft (`E4`) |

XeWay does not fetch the projectors or the drafts: nothing in an engine release takes them yet, so a fetch would be
hundreds of MB (or 8.5 GB) of unusable weights.  The pins stay in this record for the ticket that wires them.

## Engine support: what exists, and what blocks it

The architecture is compiled into the engine's plain path.  Evidence, by file:

| Piece | Where | State |
|---|---|---|
| Architecture registry and hyper-parameters | `engine/include/strata/artifact/model_spec.hpp:833`, `read_deepseek41` at `:401` | `PASS`: all required keys are in the three repositories' GGUFs (checked 2026-12-23), `nextn_predict_layers` absent, `hash_layer_count` 0 |
| Tensor manifest (1,043 tensors, llama.cpp's shapes) | `engine/include/strata/artifact/ds41_manifest.hpp` | `PASS` for 1017 (`ds41_manifest_test`); `UNKNOWN` for 1214 (its tensor names and shapes need the same run once a file is here) |
| Block forward, KV/compressor/indexer/candidate state | `engine/src/core/plain_ds41.cpp`, `engine/src/kernels/xe/ds41.cpp` | `PASS` on 1017 (XeMaya: 16/16 forced tokens against llama.cpp, median 0.012) |
| Kernel parity | `engine/src/kernels/ds41_parity.cpp` | `PASS` on 1017, 18/18 on the CPU device and each Arc card (`engine/xemaya/STATUS.md`) |
| Chunked prompt | `engine/src/prefill/plain_prompt_ds41.cpp` | `PASS` on 1017 (prefill 36.3 tok/s at 576 tokens, 91.8 at 8,192 on B70+B65) |
| Engram rows | `engine/src/core/plain_ds41.cpp:241-266` | `PASS` when the table is in the model's shards, and `PASS` when it is a file of its own (`--engram-gguf` with `GgufModel::part`, loaded and generated on 2026-12-24: `E2`) |
| KV a token | `plain_ds41.cpp:256-290`: rings bounded by the window, `cells/ratio + 1` rows of `(512 + 128)` floats for each of blocks 2/8/14 at 1/2 and block 20 at 1/1 | **6,400 B/token**, derived from the allocation; `--kv int8` refused (`load_ds41`) |
| Serving | `engine/src/program/plain_generate.cpp` | `PARTIAL`: text, streaming, sampling, stop; one chat (`E5`) |

### Open engine rows

- **E1 — `Q1_0`'s row code is built, and its parity passes on synthetic weights and on ISTA-DASLab's real rows.** ggml
  type 41 is 128 values in 18 bytes: an FP16 scale and 16 bytes of sign bits, each value `+d` or `-d`
  (`dequantize_row_q1_0`, and the block in `engine/third_party/main/ggml/ggml-common.h:180-185`).  At the pinned ggml
  (`3cf03257`) both host traits exist — `to_float` in `ggml.c`'s type table and `vec_dot = ggml_vec_dot_q1_0_q8_0`
  with Q8_0 activations in `ggml-cpu.c`'s — so `native_row_bytes`/`native_row_to_float`/`native_fmt` already take the
  type: **no new host decoder is needed**, and a CPU-tier expert of this type runs on ggml's own rows.
  `block_geometry` now has case 41 (`engine/include/strata/artifact/gguf_reader.hpp:236-240`), which two load-time
  checks needed: a Q1_0 tensor measured 0 bytes, so `expert_layout_from_gguf`'s `in_bounds` called the shard
  truncated (`expert_source.cpp:5737`), and a Q1_0 tensor that is a shard's last refused the file outright
  (`gguf_reader.hpp:629-633`).
  The device side: `Split<41>`/`Fmt<41>` give the row dot its per-32-value sum (the block's sign
  bytes as one 32-bit word, the plain 32-step loop for now), `dq_q1_0` decodes a 256-value piece for the prompt's F16
  route (`dequant_bf16.cpp`'s `geometry()` and `launch()`, `iq_kernels.cpp`'s `dq_dispatch`), `dq_covered` widens the
  five F16-route dequantizers' `is_iq` guard to it, `iq_row_bytes` sizes its rows, and `native_expert_supported` plus
  the grouped gate/up and down dispatch (`launch_gu_rows`, the down switch) take it.  Left out on purpose:
  `in_iq_gemm` and `iq_mmq_type_ok` (the int8 MMQ route keeps its types, so a Q1_0 layer takes the F16 dequant route),
  and `native_mmvq` (that one is the dense GEMV and never sees an expert row).  The DS4.1 window path is
  `native_expert_grouped` through `MoeWindow::experts` (`engine/src/core/moe_window.cpp:710-795`); its `fused_gu` and
  `lds_down` modes stay off for this type, so the grouped `seg_dot_multi` and the plain down kernel carry it.
  **Built and run here** (2026-12-23/24): icpx 2026.2 with `-DXEMAYA_ALLOW_ICPX=ON`, llama.cpp `3cf03257f` fetched by
  CMake; `strata_kernels` and `native_expert_parity` link, and `native_expert_parity --synthetic` passes at both
  widths — 2560/640: `cpu rel 1.23e-02  gpu rel 1.40e-02  cpu-gpu 1.57e-02`, gate and down dequant `0 of 1638400
  values differ`; 5120/2304 (DS4.1's own hidden and expert width): `cpu rel 1.16e-02  gpu rel 1.33e-02  cpu-gpu
  1.46e-02`, `0 of 11796480 values differ`, 0 failures at both.  `q4_K/q8_0` re-ran unchanged (0 failures) as the
  control.  The bit-exact claim is the f32 dequantizer's against ggml's `dequantize_row_q1_0`; the row sums are held
  to the harness's 3e-2 against the float reference, because `canon_layer` is false for this type — the CPU leg is
  ggml's `ggml_vec_dot_q1_0_q8_0`, not a canon CPU kernel, so its sums are not bit-comparable to the grouped
  kernel's.  Both pairs are registered in `engine/CMakeLists.txt` (`q1_0/q1_0`, `q1_0/q1_0@5120x2304`), and the run
  fixed one gap it found: `iq_dequant_f32`'s guard (`embed_type_supported`, the embedding's i-quant and BF16) refused
  type 41 before `dq_dispatch` was reached.  Two environment facts for anyone repeating it: the device link writes a
  196 MB `sycl-device/strata_kernels.pic.o`, so `TMPDIR` has to be off this machine's tmpfs (mounted `usrquota`, and
  the link failed with `Disk quota exceeded` twice before the build tree moved to a real disk); and the binary needs
  `LD_LIBRARY_PATH` = a release's `engine/lib` plus the compiler's `lib`, with `ONEAPI_DEVICE_SELECTOR=level_zero:N`.
  On the real thing: shard 2 of ISTA's `IQ1_S` backbone (20.67 GB of the 103.83 GB set) is the only shard carrying
  complete Q1_0 expert triples, and `native_expert_parity <that shard> 0 1 2 3` reports `cpu rel 1.14e-02 .. 1.22e-02`,
  `gpu rel 1.33e-02 .. 1.38e-02`, 0 failures on all four layers.  `ds41_parity` — the DS4.1 kernel set around the
  experts (MQA with sinks on the matrix engines, the compressed caches at ratios 1, 2 and 3, the block selections) —
  passes too, `--selftest` and the full run, on one B70.  Its own header offers `ONEAPI_DEVICE_SELECTOR=opencl:cpu
  XEMAYA_CPU_DEVICE=1` for a host whose cards are leased, but nothing in this tree reads `XEMAYA_CPU_DEVICE` and the
  engine refuses a device list without a GPU, so that recipe does not work and the run needs a card.
  With these green, the parity gate this record set for offering `IQ1_S` is met.  The size stays unlisted by decision
  (2026-12-24) until a whole-model run exists: that run happened the same day (the 103.83 GB backbone plus the 110.6 GB
  Engram file, `E2`), so listing it now waits only on the catalog's per-tier gate — `config_needs` is one string per
  family today and `deepseek41-q1_0` has to hold this single size back while the family's other sizes (`IQ1_M`,
  `IQ2_XXS`) stay listed — and on the owner's call.  Any throughput or long-context claim needs that run's own numbers
  (`E8`).  One gap stays open in this row: `iq_parity`'s fixture set (`tools/iq_fixture.py`) has no `IQ1_S` fixture,
  because the repository it reads carries none, so `dq_iq1_s` is exercised by the model run and by the down experts'
  dequant, not by a fixture comparison.
- **E2 — a separate Engram file: built, not yet loaded.** `--engram-gguf PATH` in `plain_main`
  (`plain_generate.cpp:5096` the usage, `:5519` the parse, `:5769` a refusal on any architecture but `deepseek41`)
  opens the second GGUF once in `PlainModel::load_ds41` (`plain_ds41.cpp:241-266`): the table's type, row bytes and
  row count come from it, its bytes stay mapped through `engram_model_` (a member, so the mapping outlives the
  block), and `d_eng_tab_` points into that file.  ISTA-DASLab's three builds keep the table in
  `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf`, exactly as llama.cpp's `--ple` expects; `xeway` now writes their
  configs with `--engram-gguf <the downloaded part>`, and only against a release whose `BUILDINFO` lists
  `deepseek41-engram` (`tools/make_release.sh` greps the binary for the option; the family's `config_needs`), so an
  older release writes no config instead of one its engine would ignore.  **Built here** (2026-12-24, the same tree
  and toolchain as `E1`): the `strata` target links `xestrata-engine`, the binary carries `--engram-gguf` and
  `deepseek41` (what the release's grep reads), and `ds41_manifest_test` passes — 1,043 tensors, the count llama.cpp
  reads off the GSQ-RCO file, with the compressors, the indexer queries and Engram on two layers.  **Run here, twice,
  on the real set** (2026-12-24, ISTA `IQ1_S` backbone 103.84 GB + `Engram-IQ4_NL` 110.6 GB = 214.4 GB, one window
  each, production stopped and restored both times):
  the first load refused the Engram part in 9 s — `GgufModel`'s constructor validates a whole model's split keys, and
  ISTA's Engram file declares `split.count 6 / split.no 5 / split.tensors.count 1043` while its backbone declares
  `count 5 / 1042`, so no set either file names exists.  A part is not a model: `GgufModel::part(path)` now reads one
  file's own tensors without whole-model validation, and `--engram-gguf` opens the part with it.  The second load then
  passed everything the table needs — 40 blocks, 384 experts, 2 Engram layers, a window of 131072, `READY 131072` and
  `RESUME 0` — and failed on the first prompt at `dequant: unsupported type 19` (5120 x 2304), the IQ1_S down experts
  reaching `dequant_f16` through `prefill/plain_prompt.cpp:1901` while `iq_only` in `kernels/xe/dequant_bf16.cpp`
  listed every i-quant except 19, even though `iq_kernels` implements `dq_iq1_s`.  Type 19 is in that list now.  The
  third load passed that and stopped at `window graph slots are not initialized for T=1`, `load_ds41` having sized four
  of the eleven slot vectors `stage_forward` bounds-checks; it calls `init_exec_slots()` now.  The fourth load generated
  its 24 tokens (`DONE 24 5 4055.3 7241.5`; the text is under Evidence), so `E2`'s row is closed as far as this rig can
  take it: the part reads, the table pages in, and the decode runs.  What it does not carry is parity — no llama.cpp
  run of the same set was made.
  **Not yet run:** the `IQ2_XXS` set (300.5 GB), which the 2.2 TB staging share (`/home/webadmin/model-staging`,
  2.2 TB free, 234 MB/s write and 274 MB/s read) now has room for: its download and a window.  The root
  suite covers the `xeway` half (249 tests, 2026-12-23/24): the gate with and without the
  feature, the argument pointing at the part, and a missing part writing no config.
- **E3 — image input (`PASS` for XeWay Native `deepseek41-vision`, 2027-01-01; GGUF `mmproj` remains `PARTIAL`).**
  `plain_generate.cpp` enables `--vision` for `deepseek41` (`<｜deepseek_image｜>`, id 129264, sequential 1D positions)
  and `plain_model.cpp::set_positions()` accepts 1D positions for `ModelArch::DeepSeek41`. `vision.cpp` /
  `vision_preprocess.hpp` / `strata_vision.cpp` / `vision_loan_cmd.hpp` implement the full `deepseek4v` 32-layer ViT +
  3×3 unfold aligner + reading-order sentinels + `ImageOps.pad` preprocessing (`1.000000` synthetic cosine parity),
  `plain_ds41.cpp` / `plain_prompt_ds41.cpp` / `ds41.cpp` wire `DEAD` Engram masking + `keep=0` + `bias_vl` VL routing
  biases from `vision.bin`, and `serve/frontend.py` + `serve/server.py` handle bare `<｜deepseek_image｜>` expansion
  and literal escaping. Qualified live on 3× Arc Pro B70 (`MXFP4`, `vis_cpu=1,274 ms`, 184 image tokens, answered
  `"The square is red and the number inside it is 42."`).
- **E4 — native DSpark drafter (`PASS` for XeWay Native `deepseek41-dspark`, 2027-01-01; GGUF DSpark remains `PARTIAL`).**
  `tools/deepseek41_native.py --attach-dspark` extracts `mtp.0..2` into `dspark/` (Q8_0 dense projections, BF16 host
  `markov_embed`, Q8_0 `markov_head`, F32 `confidence_head`, and 3×128 routed draft experts protected in lossless
  `MXFP4` `BlockX8`). `plain_ds41.cpp` / `plain_prompt_ds41.cpp` / `plain_model.cpp` / `ds41.cpp` implement
  `load_dspark`, `ds41_dspark_seed` (128-slot sliding KV cache seeded from target layers 37–39), `ds41_dspark_draft`
  (CPU expert-pool MXFP4 evaluation, 0 extra VRAM for draft experts, Markov + confidence heads), and exact `d_cstate_`
  rollback snapshots for multi-token verify windows. Qualified live on 3× Arc Pro B70 (`exact=True` greedy parity on
  both synthetic `ratio=2` rollback and real 748B `MXFP4`; real code acceptance **80.0%** `MXFP4`, **78.3%** `INT3`,
  **97.1%** `INT2`).
- **E5 — one chat.** The block allocates one set of rings, compressed caches and candidate state per stage
  (`plain_ds41.cpp:256-290`); there is no `max_t` axis and no batch slot.  Consequence: `max_par: 1`.
- **E6 — tool calls and thinking are unqualified.** The server reads DS4.1's DSML tool calls (`engine/serve/dsml.py`),
  but upstream never ran them against the model ("read by the server; not exercised with the model"), and the
  `reasoning_effort` control has not been checked against 1214's template.  `PARTIAL` until a chat with tools and a
  thinking request pass through `/v1/chat/completions`.
- **E7 — KV is FP16 only.** `load_ds41` refuses `--kv int8`; there is no measured alternative to 6,400 B/token.
- **E8 — 1214 itself is unrun.** No parity run, needle, soak or throughput for the 1214 revision on this engine.  The
  1017 runs are the evidence that the code path works; they are not 1214 measurements.

## XeWay wiring (this change)

- **Catalog** (`xeway`, group `ds41`): three families, sizes from each repository's file list, the measured split in
  `split_gib`, `needs: "deepseek41"` (the release must list it), `max_par: 1`, `max_ctx: 1048576`, `tokenizer: "gguf"`
  (taken from the GGUF), the model card's sampling (temperature 1.0, top_p 1.0).
- **Fetch:** shards from the Hub with each file's SHA-256; ISTA's shared Engram file as a `part`, downloaded once for
  every one of its sizes; disk plan and resume unchanged.  The projector and the DSpark draft are not fetched (`E3`,
  `E4`).
- **Fit** (`xeway`'s `fit`, the `spill_experts` branch): the dense path and the KV must fit VRAM; the experts are
  counted against the VRAM tier's free room plus host RAM; whatever neither holds is read from the file, which is the
  engine's supported mode, so it is tier 2 ("fits, slower"), not a refusal.  Tier 3 is dense + KV past the card at that
  context.  `recommend()` then returns the largest context whose KV stays inside the share rule, one chat.
  `start_ram` reports the experts outside VRAM as the RAM the server needs beside another one, so a second model is
  refused rather than evicted.
- **Config** (`write_plain_config`): `--native <first shard> --max-context 131072 --mmap-experts --expert-cache auto
  --spec 0`, the family's `sampling`, release gated on `deepseek41`.  `--ple-gguf` is **not** written: the table is in
  the shards and the plain path finds it.  A family with `config_gap` (ISTA) is refused with the reason, before any
  release is looked for.
- **Layouts:** one card by default; the settings offer a layer split over 1..N cards of the machine
  (`gpu_choices` for a `spill_experts` family), `--layer-split auto` or explicit points.
- **Release detection:** `tools/make_release.sh` lists `deepseek41` when the engine carries the DS4.1 runner (its shape
  refusal string) and the server is present.  A release built before this change does not list it, so the catalog
  refuses rather than writing a config for an engine that may not have the path.

## Capability matrix

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | unsloth 11 sizes, ISTA 2, AtomicChat 6; every shard's SHA-256 from the Hub | `PASS` (listing and pins) / `UNKNOWN` (load) | `tools/ds41_gguf_split.py` on each build; `tests/test_catalog.py:DeepSeek41` | no size loaded here; `IQ1_S` withheld (`E1`) |
| Tokenizer and chat template | `tokenizer: "gguf"`, extracted by `tools/strata_tokenizer.py`; the GGUF's own template | `UNKNOWN` | not run | template and 129,280-token vocab need a load |
| Text prefill and decode parity | one request, greedy | `UNKNOWN` for 1214 / `PASS` for 1017 | `engine/xemaya/STATUS.md`, `benchmarks/` | `E8` |
| Streaming, sampling, stop, errors | `/v1/chat/completions` SSE | `PARTIAL` | shared plain-path server code | not run on DS4.1 |
| Reasoning and thinking controls | `reasoning_effort` low/high/max, 1-100 | `PARTIAL` | `serve/dsml.py` reads the format | `E6` |
| Tool calls and tool results | DSML | `PARTIAL` | `serve/dsml.py` (read-only check) | `E6` |
| JSON/schema response formats | grammar-constrained | `UNKNOWN` | shared server path | not run |
| Conversation cache and save/restore | `--conversation-save` | `UNKNOWN` | shared plain path | not run |
| Native and advertised context | 1,048,576 native; 131,072 in a written config; 1M through the settings | `PARTIAL` | GGUF metadata; KV arithmetic | no 1M measurement; `E8` |
| Long-context recall and indexer/recurrent state | needle at 0.9 × context | `UNKNOWN` | — | needs a 1214 run |
| Advertised concurrency and slot isolation | 1 chat | `PASS` (by construction: 1) | `max_par: 1`; `plain_ds41.cpp:256-290` | `E5` is a capability gap, not an advert |
| Context × concurrency corners | 1M × 1, 131K × 1 | `PARTIAL` (fit) | `fit`'s `spill_experts` branch; `tests/test_catalog.py` | no runtime measurement |
| MTP/drafter | DSpark, 8.5 GB, `--spec 0` today | `FAIL` | `E4` | not configurable |
| Each offered multi-GPU layout | 1..N cards, `--layer-split auto` | `PARTIAL` | XeMaya ran 1017 on 2 and 3 cards | not run on 1214 |
| Image input | mmproj 0.97 GB | `FAIL` | `plain_generate.cpp:5759` (`E3`) | `vision: False` |
| Video input | — | `N/A` | the model takes images, not video | — |
| Other model modalities | none | `N/A` | model card | — |
| Image generation | — | `N/A` | not a capability of this model | — |
| Catalog, template, CLI/TUI, router, and console | 3 families, fit, fetch, config | `PASS` (host) | `tests/test_catalog.py` (36 tests), TUI tests | — |
| Fresh install, update, rollback, and soak | release with `deepseek41` | `UNKNOWN` | — | needs a release build and a download |
| Documentation and advertised limits | this record, `MODELS.md` | `PASS` | this file | — |

## What is advertised today, and what is not

Advertised: text generation on the unsloth and AtomicChat families, up to 1M tokens of context, one chat, one card or a
layer split over N cards, any of their quants (5.7-15.7 GiB dense path; 60-289 GiB of experts in VRAM/RAM/SSD).

One row needs a newer release than the runner alone: ISTA-DASLab's builds get a config only from a release whose
engine takes `--engram-gguf` (`BUILDINFO` feature `deepseek41-engram`, `E2`, built here but not yet loaded with a
model).

Not advertised, each with an owner row: Unsloth's and AtomicChat's projectors
(`E3`), all three DSpark drafts (`E4`), more than one chat (`E5`), tool calls and thinking as qualified behaviour
(`E6`), `--kv int8` (`E7`), and any throughput or long-context claim (`E8`).

## Fit and the numbers a machine sees

- **KV:** 6,400 B a token (FP16), from the engine's allocation: blocks 2, 8 and 14 store every second token,
  block 20 every token, each row 512 keys + 128 indexer values in floats.  1M tokens = 6.25 GiB.  The rings and window
  buffers are bounded by the sliding window, not by the context.
- **Fixed VRAM:** 1.0 GiB (rings, window buffers, hand-off sections, expert-tier bookkeeping), an estimate from the
  allocations in `plain_ds41.cpp:256-330`, not a measurement.
- **One card, 32 GB, `UD-IQ1_S`, 96 GB of RAM:** dense 6.66 + KV 6.25 (1M) + 1.0 = 13.9 GiB, leaving ~16 GiB of
  the card for the expert tier and ~88 GiB of RAM; 107.3 GiB of experts leave ~3 GiB read from the SSD.  With 64 GB
  of RAM the same size reads ~35 GiB from the SSD.  `xeway sizes` computes this for the machine it runs on.
- **12 GB card:** 1M does not fit (dense + KV + fixed = 13.9 GiB > 11.5 usable); 131,072 does.
- **Advertised context in a written config:** 131,072 (the shared conservative start), raised in the settings; the
  catalog's 1M is the model metadata's ceiling, not a measured production limit.

## Evidence and the commands behind it

```bash
# the measured split of any build (HTTP range reads; no weights fetched)
python3 tools/ds41_gguf_split.py \
  hf:unsloth/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf
# 5 shards, 1043 tensors, 40 blocks, 384 experts, context 1048576
#   dense 6.66 GiB, engram 103.00 GiB, experts 107.31 GiB

# the catalog, the fit and the fetch plan without a GPU or a download
python3 -m unittest discover -s tests -p "test_catalog.py"
python3 xeway families          # the ds41 group
python3 xeway sizes ds41        # dense + experts per quant, the recommended context, the disk it needs
```

What was run for this record: `tools/ds41_gguf_split.py` on every offered build (the table above; `IQ1_S` too, for
`E1`: a 103.83 GB backbone = 5.74 GiB dense + 90.97 GiB of experts, 33.12 GB of them Q1_0, the tool's byte total
matching the five shards to the 5.85 MB of headers), the metadata comparison of the three repositories, the 249-test
root suite (249 passed, 34 s, this branch, 2026-12-23), and the CLI listings shown above.  For `E1`, the engine was
built here on 2026-12-23/24 with icpx 2026.2 and the CMake-fetched llama.cpp `3cf03257f`
(`native_expert_parity`, and `engine/tools/lint/run.sh` over the changed files: no finding of its own, the two that
remain are in lines HEAD already carries — the `STRATA_DOWN_GRID` name from XPUWay 1.0 and seven long `CMakeLists`
lines), and the synthetic `q1_0/q1_0` pairs ran on one B70 at 2560/640 and 5120/2304 with 0 failures (the numbers are
under `E1`).  `E1` also ran on real weights: shard 2 of ISTA's `IQ1_S` backbone (20.67 GB, the one shard of the five
with complete Q1_0 expert triples), then the whole set — the five backbone shards and the separate Engram file,
214,435,721,541 bytes, every file byte-exact against the Hub — went to `/home/webadmin/.cache/ds41-iq1s` (machine-local;
the rig's 2.2 TB staging share at `/home/webadmin/model-staging` is the long-term home for sets this size), and
`native_expert_parity` passed on the backbone's layers 0-3, as did `ds41_parity` (`--selftest` and the full run) on
one B70.  `E2`'s `strata` binary was built here too: `xestrata-engine` links and `ds41_manifest_test` passes (1,043
tensors).  Four GPU windows were opened on 2026-12-24, each stopping production and restarting it through the script's `EXIT`
trap (`python3 xeway status` ready afterwards, every time).  The 19:41 one closed in nine seconds: `--engram-gguf`
refused its part, which declares itself shard 6 of a six-file split (1,043 tensors) while the published backbone
declares five (1,042), so no set either file names exists; `GgufModel::part()` reads one file's own tensors instead.
The 20:15 one loaded the whole 214.4 GB set — `READY 131072`, `RESUME 0`, 3,997 of 15,360 expert slots in VRAM, 19 CPU
workers — and stopped at `dequant: unsupported type 19`: IQ1_S down experts reaching `prefill/plain_prompt.cpp:1901`,
where `iq_only` (`kernels/xe/dequant_bf16.cpp`) listed every i-quant but 19 although `iq_kernels` implements
`dq_iq1_s`.  The 20:24 one loaded and stopped at `window graph slots are not initialized for T=1`: `load_ds41` sized
four of the eleven slot vectors `stage_forward` bounds-checks, and calls `init_exec_slots()` now.  The 20:28 one
generated: prompt `The capital of France is` (ids 671 6102 294 8760 344), 24 greedy tokens
`11111 16 455 4787 13769 46012 54994 1060 270 41638 6397 16 455 6102 294 8760 344 11111 16 455 4787 13769 46012 54994`,
which decode to ` Paris. The quick brown fox jumps over the lazy dog. The capital of France is Paris. The quick brown
fox jumps` — the right first token, then the loop a one-bit quant falls into when decoded greedily.  Its own line,
`DONE 24 5 4055.3 7241.5`, times 4.06 s for the five-token prompt and 7.24 s for the 24 tokens (302 ms a token) with
the experts streamed from the SSD through 3,997 slots.  What this does not show is parity: no llama.cpp run of the
same set was made, so the tokens prove the path works end to end, not that its logits match a reference.

## Order of work from here

1. **`E2`** — built (2026-12-24): `strata` links, the binary carries `--engram-gguf` (so a release built from this
   tree puts `deepseek41-engram` on its `BUILDINFO`) and `ds41_manifest_test` passes.  Owed: an ISTA load with its
   separate part: its 300.5 GB `IQ2_XXS` set fits the rig's 2.2 TB staging share now, so the cost is download time
   and a window.  The `IQ1_S` backbone (103.83 GB plus its 110.6 GB Engram file) is already here and closes `E1`'s
   last item first.
2. **`E1`** — engine evidence complete: built, and its parity passes on synthetic weights (both pair widths), on
   ISTA's real rows (layers 0-3 of shard 2) and in `ds41_parity`.  The size is held out of the catalog by decision
   until a whole-model run (103.83 GB backbone + 110.6 GB Engram file, then a GPU window); its per-tier
   `config_needs` follows only if that run passes, and any speed figure comes from it too.
3. **A 1214 run on this machine** — one unsloth `UD-IQ1_S` (217 GB, fits the free disk), `xeway get`, a GPU window with
   `xeway status` checked after it (`AGENTS.md`): tokenizer, template, greedy parity against llama.cpp for the same
   build, a needle at 0.9 × 131072, and a measured high-water mark against this record's estimates.  `E8` closes.
4. **`E3`** — `deepseek41` in the `--vision` allowlist, the projector loaded as the plain path's encoder, an image
   request through the API.
5. **`E4`** — `--draft dspark`: the file, its per-slot Markov state, acceptance; then advertise the draft and fetch it.
6. **`E5`** — batch slots for DS4.1 (per-slot rings and compressed caches), which also unlocks the context ×
   concurrency matrix.
7. **`E6`** — tools and `reasoning_effort` against 1214's template; then the JSON/schema and cache rows.

The optimization gate stays locked until steps 1-4 have evidence: no speed-driven change to this path before the
capability rows above are `PASS` or `N/A`.
