# Changelog

Notable changes to XeWay by release. Measured numbers apply to the setup named on each line; see
[MODELS.md](MODELS.md) for full benchmark tables and hardware details.

## 2.0.0 — 2027-01-01 (XeWay Native, Textual TUI, and Intel oneAPI 2026.3 engine)

### Textual Terminal UI & Packaging

- **Modern Textual TUI (`xeway_tui/`):** Replaced the legacy curses UI (`canvas.py`/`views.py`) with a modular
  Textual application (`screens/running.py`, `installed.py`, `models.py`, `presets.py`, `bench.py`, `logs.py`,
  `wizard.py`; `widgets/dialogs.py`, `header.py`, `xpu_grid.py`; `styles.tcss`) supporting keyboard, mouse, Command
  Palette (`Ctrl+P`), and 6 screens (`1 Dashboard`, `2 Installed`, `3 Catalog`, `4 Presets`, `5 Bench`, `6 Logs`).
- **TUI virtual environment packaging:** `install.sh`, `packaging/build_package.sh`, `packaging/setup.sh`, and
  `packaging/system-setup.sh` now provision `.tui-venv` cleanly (and bundle offline wheels for packaged releases).

### Consolidated XeWay Native Catalog, `MXFP4X4`, and INT8 KV Cache

- **Consolidated MXFP4-default native catalog (`xeway`):** Unified XeWay Native entries across **all 6 catalog model
  families (17 tiers)** with **MXFP4** as the default tier (`qwen4-35b-autoround-native`,
  `qwen38-flash-next-autoround-native`, `hy41flash-autoround-native`, `ds41-autoround-native`,
  `nemochonk-autoround-native`, and `glimmer-autoround-native`: **MXFP4 / INT3 / INT2** on MoE families, **MXFP4 /
  INT3** on dense Muse Glimmer 1.5 per the Intel Quantization Playbook), retiring duplicate pre-consolidation Qwen4
  GGUF/vLLM/separate-MXFP4 entries and legacy double-quantized RTN `INT4` tiers/Hub repositories.
- **Muse Glimmer 1.5 30B XeWay Native (`glimmer-autoround-native`):**
  - Added dense `Mxfp4` (`0x58530005`), `AutoRound3`, and `AutoRound2` `iq_gemv`/`native_mmvq` support and
    `PlainModel` native pack loading (`plain_model.cpp`, `plain_generate.cpp`, `xeway_native.hpp`), plus native
    50-layer `muse-glimmer-1.5` vision loading (`vision.bin`/`vision.txt`, CPU + GPU dynamic loan) in `vision.cpp`.
  - Added `tools/glimmer_native.py` and offline synthetic tests (`tests/test_glimmer_native.py`) packing lossless
    MXFP4 BlockX8 weights (with lossless Q/K RoPE row unpermutation, exact `+1.0` block norm shifts, and synthesized
    `3.87`/`1.0` QK-norms), split-slab 50-layer vision (3.85 GB), native 5-layer `dflash2.pack` (1.71 GB), and ATEM
    tokenizer. Catalog entry defaults to exact FP16 KV (`kv_token = 13312`; `--kv int8` opt-in).
  - Verified live on 1× Arc Pro B70 (`release/xeway-2.0.0`, local NVMe): `MXFP4` (20.38 GB / 15.38 GiB resident)
    passed 5/5 sanity, math `391`, ATEM tools, dynamic GPU single+multi-image vision, **57.2 tok/s** (DFlash2 60.3%);
    Playbook mixed `INT3` (17.80 GB / 12.98 GiB resident) passed 5/5 sanity, ATEM tools, dynamic GPU vision,
    **48.1 tok/s** (DFlash2 57.7%). Derived dense `INT2` failed the live quality gate (`0/5` sanity, repetition
    collapse) and is withheld under XeWay's quality-over-speed contract pending calibrated AutoRound W2A16.
- **Qwen4-35B-A3B Native `MXFP4` & Playbook Mixed v2 `INT3`/`INT2` + HF Repo Hygiene:**
  - Published prebuilt `XeWay/Qwen4-35B-A3B-AutoRound-Native-MXFP4` (`f9a4a1be…`, 44.68 GB) and upgraded `INT3`
    (`2fb5444e…`, 41.35 GB, 3.425 bpw mixed) and `INT2` (`10b52799…`, 37.33 GB, 2.425 bpw mixed) with Playbook v2
    boundary + interior QSA `down_proj` protection (`tools/tier_plans/qwen4-35b-autoround-*.json`), all passing live
    `xe2` verification (145.5 / 156.5 / 142.0 tok/s with native MTP, tools, and vision).
  - Deleted retired legacy `INT4` HF repos, super-squashed history and purged orphaned historical LFS blobs across all
    `XeWay/*` repos (~1.29 TB reclaimed, `usedStorage == HEAD`, strictly monotonic `MXFP4 > INT3 > INT2`), and updated
    all pinned `prebuilt_revision` SHAs in `xeway`.
- **DeepSeek-V4.1-Flash-1214 Full XeWay Native Integration (`deepseek41`, `deepseek41-vision`, `deepseek41-dspark`):**
  - Added Playbook-aligned mixed-precision MSE-clipped `INT3` (`3.425 bpw`, 454.17 GB) and `INT2` (`2.425 bpw`,
    386.22 GB) derivation with a fused C/OpenMP F16C fast-path in `tools/deepseek41_native.py` (with automatic
    pure-NumPy fallback), native 32-layer `deepseek4v` vision tower (`vision.{bin,txt}`, 0.97 GB, `--attach-vision`,
    1.000000 synthetic cosine parity, VL `bias_vl` routing + `DEAD` Engram masking), and 3-layer lossless-MXFP4 DSpark
    speculative drafter (`dspark/`, 7.94 GB, `--attach-dspark`, CPU expert-pool evaluation, exact `d_cstate_` rollback
    snapshots).
  - Fixed 3-card prefill watchdog stalls (`plain_prompt_ds41.cpp`), 1D-RoPE vision `set_positions()` (`plain_model.cpp`),
    `d_dkeep_` 4-float alignment (`plain_ds41.cpp`), and DSML literal added-token decoding (`engine/tools/strata_tokenizer.py`,
    token `128825` `｜DSML｜`).
  - Qualified on 3× Intel Arc Pro B70 (32 GB each, local NVMe, 32K ctx, `engine SHA-256 1938ad8a…`, record
    `engine/data/records/ds41-native-qual-2027-01-01.json`): `MXFP4` 3.65–3.67 tok/s (`draft=off`), 80.0% DSpark
    acceptance (`exact=True` greedy parity), Vision `"The square is red and the number inside it is 42."` (1.27 s CPU
    encode), DSML `get_weather(city="Tokyo")`; mixed `INT3` 2.39 tok/s (78.3% DSpark acc); mixed `INT2` 3.85 tok/s
    (97.1% DSpark acc). Published all three tiers with Basalt HF model cards and updated cards across all other
    `XeWay/*` Hugging Face repositories.
- **Native `MXFP4X4` BlockX4 format (`0x5853000C`):** Added 128-value (68 B) MXFP4 block support across `gguf_reader`,
  `xeway_tensor_store`, GPU `iq_kernels`/`iq_mmq`, and CPU fallback for expert shapes divisible by 128 but not 256
  (such as Qwen3.8-Flash-Next `down_proj` width 640).
- **NemoChonk Nano & Hy4.1-Flash INT8 KV cache (`--kv int8`):** Added group-64 INT8 KV cache kernels, runners,
  multi-slot/COW snapshot integration, and parity tests (`nc_kv_int8_test`, `hy4kv_q8_parity`,
  `tests/test_nemochonk_kv_int8.py`), plus NemoChonk `AutoRoundG64Rot128` prefill (`nc_ar64_prefill_test`) and
  Mistral-5 / dynamic vision / unclosed tool-call serving fixes (`engine/serve/mistral5.py`, `frontend.py`, `vision.cpp`).

### Intel oneAPI 2026.3 Engine Upgrades (Workstreams #1–#4)

- **Workstream #1 (oneDNN v3.14.2 MXFP4 & SDPA `host_scalar`):** Hardened native MXFP4/INT8 GEMM and oneDNN SDPA
  `host_scalar` paths (`i8_gemm.cpp`, `sdpa_onednn.cpp`, `i8_gemm_parity.cpp`).
- **Workstream #2 (SYCL `low_power` sleep waits, GPU `ip_version`, fault diagnostics):** Added `Runtime::wait_low_power`
  / `gpu::stream_sync_sleep` for long waits (prefill drains, DiT diffusion steps), SKU-independent Intel GPU GMDID
  `ip_version` probing (`device_ip_version` / `xestrata-device`), and `SYCL_LAUNCH_BLOCKING=1` fault-isolation hints.
- **Workstream #3 (Scalable N-rank `2..8` GPU collectives & N-stage TP):**
  - Implemented `TpComm` (`tp_comm.hpp`/`tp_comm.cpp`, `tp_comm_test`, `tp_comm_bench`) supporting `HostRing` and
    runtime-loaded Intel `oneCCL 2022.3` (`libccl.so.2`, no link dependency) across `AllReduce`, `AllGather`,
    `ReduceScatter`, and MoE EP `AllToAllV`. Qualified on 2× and 3× Arc Pro B70 (`HostRing` saturates PCIe at
    3.20 GB/s 2-GPU and 1.55–2.01 GB/s 3-GPU; 320/320 exact greedy TP2 token parity on `Qwen4-35B-A3B-Unbound-Q4_K_M`,
    3,820 tok/s 8K prefill and 223.5 tok/s decode).
  - Generalized `generate.cpp`, `Verifier`, `Prefill`, `MtpDrafter`, `DraftSubset`, `TpAgree`, `TpLayerGate`, and
    `tp_shard.py` from 2 GPUs to **2..8 Intel Arc GPUs**, adding repeatable/comma-separated `--tp-pack`/`--tp-native`/
    `--tp-mtp`/`--tp-device` and `--tp-shards` shorthand plus `flash_next_tp4` / `qwen4_35b_a3b_tp4` geometries and
    TP4/TP2 GDN chunked-scan shapes (`qwen4_35b_a3b_tp4` compile-verified).
- **Workstream #4 (UR Level Zero v2 PR #24258 deadlock fix & opt-in L0 graph stream memops):**
  - Backported upstream `intel/llvm` PR #24258 (`35-l0v2-cmdbuf-native-handle-deadlock.patch`, fixes `intel/llvm#17847`)
    and bundled the patched `libur_adapter_level_zero_v2.so.0.12.0` into `release/xeway-2.0.0/engine/lib/`.
  - Implemented Level Zero captured-graph stream memops (`stream_memop.cpp`) and verified 100% bit-exactness on Arc
    Pro B70 (64 KiB × 64-replay coherency stress `bad_rounds=0`; 1,600/1,600 tokens across 3 `Qwen4-35B-A3B` regimes).
    Kept plain-queue L0 stream memops ON by default and gated graph L0 memops opt-in (`XESTRATA_STREAM_MEMOP_L0_GRAPH=1`)
    because UR's 2× `zeCommandListAppendBarrier()` around native graph commands adds +58.5% per wait and -1.2% on
    partial-residency decode (`--expert-cache 4096`).

### Qwen3.8-Flash-Next XeWay Native AutoRound (staged, public)

- **GGUF-free native pack pipeline:** `tools/autoround_qwen4_native.py` / `tools/autoround_qwen4_pack.py` read Intel's
  `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (rev `4c67bf68…`) own GPTQ g128 experts + BF16 dense/PLE/vision, write
  `AutoRound4` experts (no requantization), Q8_0 dense/head and Q8_0 PLE from the same checkpoint, native `mtp-rt` and
  `vision.safetensors`; INT3/INT2 tiers derive from the same checkpoint's own INT4 experts. No other model's weights or
  PLE table are used.
- **Tokenizer fix:** `make_tokenizer` promotes template protocol literals marked `special=false` (`<think>`, `</think>`,
  `<tool_call>`, `<tool_response>` and closing tags) to CONTROL tokens so prompts use the checkpoint's own token IDs
  instead of splitting them into byte pieces.
- **Matched TUI wiring:** one XeWay Native entry per family (`qwen38-flash-next-autoround-native`: family
  Qwen3.8-Flash-Next, model XeWay Native, quants INT4 INT3 INT2) with prebuilt pack download from public Hub repos.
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

### NemoChonk Nano XeWay Native AutoRound INT4/INT3/INT2 (public staged)

- **Expert tiers:** `tools/nemochonk_native.py` now accepts `--expert-tier INT4|INT3|INT2` for source builds and
  `--from-pack` derivations from a completed MXFP4 native pack.  The 29 routed-expert layers × 512 experts
  (including MTP block 40) are decoded to float32 and quantized to AutoRound4/AutoRound3/AutoRound2 group-128
  (4.125/3.25/2.25 bpw); the 224 `AutoRoundG64Rot128` gated-delta linears, exact BF16/F32 dense/MTP tensors,
  Pixtral `vision.bin`/`vision.txt` and converted tokenizer stay shared.
- **Engine:** `gguf_reader.hpp`/`xeway_tensor_store.hpp` accept `AutoRound4`/`AutoRound8`/`AutoRound3`/`AutoRound2`
  type names and block geometry; `nemochonk.cpp` keeps native MTP block 40 expert format instead of forcing Q8_0;
  the shared AutoRound tier kernels serve the routed experts.
- **Catalog/TUI:** one `nemochonk-autoround-native` entry with INT4/INT3/INT2 prebuilt tiles and per-tier repos
  (`XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT4` rev `ac677e09c4f3939bb951fdc99eb10a05d7adde93`, 58,812,868,526 B; `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT3` rev
  `6f1ccab9f3c3f8306dcf4fd1ca836c14d896ed58`, 48,595,543,936 B; `XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT2` rev `a366487b350f37d87bd2e5661d5d633aadf34abb`,
  36,918,601,539 B), public Hub repos with model cards.  `xeway` detects the manifest tier and passes
  `--expert-tier` for source builds; tests cover the three tiers and prebuilt downloads.
- **Smoke/qualification:** all three tiers loaded on xe0+xe1 (layer split 21, 4096 context, spec 3) and each
  generated `tokens: 1035,1032`: INT4 189.6 s / 51.57 GiB, INT3 180.1 s / 42.05 GiB, INT2 137.5 s / 31.18 GiB;
  production stayed on xe2 and `xeway status` was verified ready after every window.  The base AutoRound native
  pack's 2026-12-27 qualification remains basic 7/7, tools 40/40, vision, 120K needle exact, fixed quality 21/24,
  decode 77.8/80.2 tok/s c=1/c=2.  Full per-tier and frozen-release matrix remains open; details in
  [`docs/NEMOCHONK_NATIVE_PACK.md`](docs/NEMOCHONK_NATIVE_PACK.md).

### Hy4.1-Flash XeWay Native pack (`xeway-native-plain-v1`, converter/catalog first)

- **Native converter:** `tools/hy41flash_native.py` builds a GGUF-free pack from
  `intel-ai/Hy4.1-flash-MXFP4-AutoRound` (rev `ef8237b5…`): lossless `kNativeMxfp4` regroup of the
  checkpoint's own MXFP4 experts, derived `AutoRound4`/`AutoRound3`/`AutoRound2` expert tiers from the same
  experts, Q8_0 dense/head, BF16 embedding and BF16 Engram table, and the checkpoint's `hy_v4` tokenizer.
- **Native engine loading:** `WeightSource`/`XewayMetaView` route `hy_v4_flash` packs through
  `read_model_spec` and the plain loader (`--native <pack>`, `--spec 0`), including native expert layout and
  Engram table; `load_stage` supports the same native pack.
- **Catalog/TUI:** one XeWay Native family entry (`hy41flash-autoround-native`) with MXFP4/INT4/INT3/INT2 tiles;
  `xeway` accepts `xeway-native-plain-v1`, sizes resident memory from dense pool + experts, and writes plain
  native configs; `tests/test_hy41flash_native.py` covers the synthetic conversion and exact MXFP4 regroup.
  **Real pack built (2026-12-28):** 213,749,935,739 B MXFP4 pack from the pinned checkpoint, loaded and
  ran a prompt/decode smoke on one B70 (44.2 s load), staged publicly at
  `XeWay/Hy4.1-Flash-AutoRound-Native-MXFP4` rev `404d24db…`; derived INT4/INT3/INT2 packs built
  from the base pack's own MXFP4 experts and staged publicly at `XeWay/Hy4.1-Flash-AutoRound-Native-INT4`
  rev `6503d977…`, `…-INT3` rev `4232cf49…`, `…-INT2` rev `92b68aa1…` (with the DFly2.1 sidecar
  and model cards); the derived INT4 pack also passed a one-B70 load/generate smoke. **DFly2.1 drafter wired:** converter exports the
  checkpoint's own `model.dfly_layers.*` tensors into `dfly/` (97 tensors, 2,064,383,232 B:
  F32 vectors, BF16 projections, Q8_0 per-head split `k_b`/`v_b` and private `lm_head`) and the
  engine loads/drafts with it on the last split stage (`--layer-split 12,25 --split-device 1,2`
  keeps target layers 25..41 there), with tap capture guarded against calibration widths. On the
  INT2 pack the DFly drafter loads and drafts (single B70 9.8–14.3% acceptance; 3× B70 benchmark
  `1700 drafts offered / 302 accepted`, 17.8%, decode `15.49–43.33 tok/s` vs ~38 tok/s non-DFly
  baseline on this derived 2-bit pack; full acceptance tuning/qualification remains open). Full
  qualification remains open; text pack only (vision absent).
  Details: [`docs/HY41FLASH_NATIVE_PACK.md`](docs/HY41FLASH_NATIVE_PACK.md).

### DeepSeek-V4.1-Flash-1214 XeWay Native pack (`xeway-native-plain-v1`, Playbook-aligned)

- **Native converter:** `tools/deepseek41_native.py` builds a GGUF-free pack from
  `intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` (rev `e54d252f…`): lossless `kNativeMxfp4` regroup of the
  checkpoint's own 40×384 MXFP4 experts, sensitivity-aware mixed-precision MSE-clipped `INT3`/`INT2` tiers from
  the base pack (`--from-pack`, protecting boundary layers `blk.0, 1, 38, 39` and interior indexer/KV/Engram/DSpark
  `down_proj` roles; legacy CLI `--expert-tier INT4` kept out of the catalog), Q8_0 dense/head, BF16 embedding
  (optional `--embed-format Q8_0`), Engram tables as the `MXFP8Rows` row type, `joyai-llm` tokenizer export and
  computed Engram token map. Streams source shards (`--stream-shards --delete-shards`) so the 510 GB source and
  ~500 GB pack need not coexist.
- **Native engine loading:** `WeightSource`/`XewayMetaView` route `deepseek41` packs through
  `read_model_spec`/`read_deepseek41` and the plain loader; `MXFP8Rows` (`0x5853000B`, E8M0 scale + 32 E4M3
  codes per 32 values) is registered in the GGUF type geometry, native tensor store and CPU row decoder;
  `plain_prompt_ds41.cpp` now emits per-layer `progress_tick()` and chunk `progress_beat()` heartbeats for slow
  file-tier prompts.
- **Catalog/TUI:** one XeWay Native family entry (`ds41-autoround-native`) with Playbook **MXFP4 / INT3 / INT2**
  tiles (double-quantized `INT4` dropped; top-level `prebuilt_repo` leak onto derived tiers fixed), `spill_experts`
  dense/expert split in `model_need()`, conversation-cache/save and expert-profile config defaults, streaming local
  build/derived-tier fetch path, and `tests/test_deepseek41_native.py` / `tests/test_deepseek41_native_config.py`
  tests. `MXFP4` is staged publicly (`3baf8add…`, 1–2× B70 smoke PASS); mixed `INT3`/`INT2` Hub staging,
  model cards, and full GPU qualification remain pending; text trunk only (vision/DSpark absent).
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

## 1.3.2 — 2026-12-26

### Hy4.1-Flash (220B A12B) full release support

- **Full-matrix qualification (`hy41flash-angelslim`, pinned `AngelSlim/Hy4.1-flash-GGUF` rev `68a67da7`):** gated on
  `BUILDINFO` features `hy4flash` and `hy4flash-mtp` (emitted automatically by `tools/make_release.sh`). Qualified end
  to end for **Q4_K_M** on frozen release `xeway-1.3.2-hy41` (`engine` SHA-256 `249a4479…17d8`, 555/555
  `MANIFEST.sha256` OK) across **1×, 2×, and 3× Intel Arc Pro B70** with dynamic 1..N card scaling and streamed 59.01 GiB
  Engram accounting (97.78 GiB resident remainder).
- **MTP / NextN `Q8e5` sidecar drafting:** `engine/tools/hy4flash_mtp_q8.py` streams and requantizes embedded BF16
  `blk.42` into a 2.44 GiB `Q8e5` sidecar (Q8_0 projections + Q5_0 experts, byte-identical to ggml Q5_0);
  `expert_layout_from_gguf()` prefers `--mtp-gguf` over embedded same-index blocks (keeping INT8 XMX SG16 prompt
  kernels active and saving 4.43 GiB VRAM on `xe2`). Auto-built and wired by `xeway` (`--draft auto --spec 3`) with
  clean `--draft off --spec 0` fallback. Delivers **22.6–25.7 tok/s** 128-token decode (up to **42.9 tok/s** warm QA/tool
  turns, 60–62.5% acceptance) and **321–397 tok/s** prefill on 3× Arc Pro B70 with `--resident-experts`.
- **128K context ladder & cold-restart `.xsp` disk restore:** exact needle recall past the 512-token SWA window at
  2.7K, 32K, 69.5K, and **129.7K** tokens (98.97% of 128K boundary), 770× follow-up prefix-cache hit (`0.69 s`), >128K
  HTTP 400 refusal, and cold-restart `.xsp` disk restore with MTP (`16,357` cached tokens in `2.11 s` vs `51.70 s` cold,
  24.5× speedup).
- **APIs, layouts, image generation & soak:** verified full OpenAI (`/v1/chat/completions`, `/v1/completions`,
  `/v1/responses`) and Anthropic (`/v1/messages` sync + SSE) APIs, all 4 reasoning efforts (`none`/`low`/`high`/`max` +
  400, fixing `no_think` parser state), sync/streamed/forced tool calls + results, `json_object` + strict `json_schema`
  (with and without thinking), 1×/2×/3× B70 layouts + restarts, `Qwen-Image-2.1-Turbo` Q8_0 image generation beside
  Hy4.1-Flash (`21.5 s` inference on `xe1` without unloading, `0.73 s` follow-up chat), failure injection, and a 24/24
  mixed soak through the router (`:32123`, `0 B` service swap).
- **Web Console plain-tiered multi-card expert heat:** `console_view.py`, `xpu_stats.py`, and `console.js` now parse
  `xestrata plain:` tiered MoE startup lines and multi-card `--layer-split auto --split-device 1,2,...` ordinal/PCI
  stages, rendering sequential stage pipelines and live `--expert-usage` 42×512 heat grids out of the box.
- **Qualification record:** full contract, pins, parity, benchmarks, and signed-off release gate in
  [`docs/HY41FLASH_IMPLEMENTATION.md`](docs/HY41FLASH_IMPLEMENTATION.md).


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
