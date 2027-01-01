# DeepSeek-V4.1-Flash-1214 XeWay Native pack (`xeway-native-plain-v1`)

This branch adds a GGUF-free XeWay Native pack for
`intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` (revision
`e54d252f14cb0022f0b1bf67885e1fc403309cfa`) and the engine/catalog wiring that loads it through the
existing plain `deepseek41` runner. It uses only that checkpoint's own weights, routing tensors,
Engram tables and tokenizer.

## Converter — `tools/deepseek41_native.py`

The checkpoint is about 510.5 GB; the base MXFP4 pack is about 500 GB. They cannot coexist on the
usual 826 GB drive, so the converter supports streaming and shard deletion and stores the pack in
the final layout from the start:

| File | Contents |
|---|---|
| `xeway_model.json` | manifest: format `xeway-native-plain-v1`, source pin, geometry, tiers and file hashes |
| `model.meta` | `deepseek41.*` metadata keys including router/compression/source-layer/Engram constants |
| `tensors.bin` / `tensors.txt` | canonical `blk.N.*` dense/auxiliary tensors (Q8_0 projections, BF16/F32 small tensors, BF16 `token_embd.weight`, Q8_0 `output.weight`) and the concatenated Engram table `per_layer_token_embd.weight` stored as `MXFP8Rows` |
| `experts.bin` | 40 trunk layers × 384 routed experts, blobs `[gate | up | down]` |
| `native_experts.txt` | xs1 layout with `expert_embd 5120`, `expert_ff 2304`, one line per layer |
| `tokenizer/` | engine byte-level BPE export (`joyai-llm` pre-tokenizer) from the checkpoint's own tokenizer and chat template |

Source mapping and quantization:

- **Experts, MXFP4 (default, lossless):** source `layers.N.ffn.experts.E.w{1,2,3}` compressed-tensors
  MXFP4 pairs (`weight_packed` U8 + E8M0 `weight_scale` per 32) are regrouped into `kNativeMxfp4`
  (`BlockX8`, type `0x58530005`) with w1=gate, w3=up, w2=down, no re-quantization.
- **Derived mixed INT3 / INT2 (`--from-pack`, Playbook-aligned):** built directly from an existing
  MXFP4 pack's `experts.bin` using sensitivity-aware mixed precision (`expert_role_tier()`) and
  vectorized MSE-optimal clipped affine quantization (`tools/autoround_qwen4_native.py`):
  - **Mixed `INT3`** (`3.425 bpw` avg, `232,720,957,440 B` experts): the 4 boundary layers
    (`blk.0, 1, 38, 39`) and `down_proj` on the 9 interior critical layers
    (`blk.2, 8, 14, 20, 24, 28, 32, 36, 37` — all KV sources, lightning indexers, Engram layer 14,
    and DSpark target 37; `21/120` roles = `17.5%`) stay in **lossless `MXFP4`** (verbatim byte
    carry-over); the remaining `99` roles use MSE-clipped `AutoRound3` (`0x58530008`).
  - **Mixed `INT2`** (`2.425 bpw` avg, `164,773,232,640 B` experts): the same `21` protected roles
    use MSE-clipped `AutoRound3`; the remaining `99` roles use MSE-clipped `AutoRound2` (`0x58530009`).
  - `--expert-tier INT4` (`AutoRound4`, `0x58530006`) remains available for CLI compatibility only
    and is **not** offered in the catalog (Playbook Rule #1 forbids double-quantized MXFP4 → RTN INT4).
  The derived pack symlinks the base `tensors.bin`/`tensors.txt`/`model.meta` and copies the
  tokenizer, so it needs no source checkpoint and no duplicate Engram or dense store. On filesystems
  that do not support symlinks it falls back to a hardlink or copy of those shared files; the
  manifest keeps the base SHA-256 for those unchanged files and records `engine_format: "mixed"`,
  `primary_format`, per-format `formats`, `min_blob_bytes`, and `derived_from`.
- **Dense:** MXFP8 projections (`F8_E4M3` + row-wise U8 E8M0 `weight_scale` per 32) are decoded and
  quantized to Q8_0 (or kept exact F32 for the indexer query projection); BF16 sources stay
  BF16/F32 as the loader expects; `token_embd.weight` stays BF16 by default (keeping byte-exact
  compatibility with the staged 212.5 GB `tensors.bin`; `--embed-format Q8_0` is supported for
  new source builds, saving 0.62 GB); the head is Q8_0; the Engram gate is the exact F32 product
  of `engram.q_weight` and `engram.k_weight`.
- **Engram tables:** each layer's `engram.embed.weight` (`F8_E4M3`, [rows, 256]) and
  `engram.embed.scale` (`F8_E8M0`, [rows, 8]) are repacked per 32 values as `MXFP8Rows` (33 bytes:
  one E8M0 scale then 32 E4M3 codes). The two layers (`1`, `14`) are concatenated in order; their
  rows match `engram_num_embeddings` and the prime bucket sizes computed from
  `engram_vocab_size=16000000`, `engram_max_ngram_size=4`, `engram_n_heads=8`.
- **Tokenizer / Engram token map:** `Tokenizer.from_hf` now handles the three-`Split` + `ByteLevel`
  pre-tokenizer sequence and empty normalizer sequence. The export uses the `joyai-llm` pre-tokenizer
  type, maps added tokens and vocabulary tokens to the compressed Engram token ids (the computed
  compressed vocabulary count is checked against `engram_compressed_vocab_size=99092`) and records
  BOS/EOS/padding ids.
- **Native Vision Sidecar (`--attach-vision`, `E3`):** `vision.bin` + `vision.txt` (`xeway-native-vision-v1`,
  `projector_type=deepseek4v`, 970.6 MB, 266 ViT/aligner/sentinel tensors + 40 per-layer `layers.L.ffn.gate.bias_vl`
  VL routing biases). Extracted from `--model` or directly via HTTP Range requests from HF (~0.97 GB instead of
  downloading the 510 GB checkpoint) without rewriting `tensors.bin` or `experts.bin`, and preserved automatically by
  `--from-pack`.
- **Native DSpark Drafter Sidecar (`--attach-dspark`, `E4`):** `dspark/{config.txt,tensors.bin,tensors.txt,experts.bin}`
  (`xeway-dspark-native-v1`, ~7.91 GB total: 3 MTP layers, block size 5, Markov rank-256 head, scalar confidence head,
  Q8_0 dense projections, BF16 host-table `markov_embed`, and 3×128 routed draft experts protected in **lossless
  `MXFP4` `BlockX8`** per Playbook Rule #4, evaluated on the CPU expert pool with 0 extra VRAM for draft experts).
  Extracted from `--model` or via HTTP Range requests across the 3 MTP shards (~7.95 GB) and preserved by `--from-pack`.

Streaming build:

```bash
python3 tools/deepseek41_native.py \
  --model <checkpoint-dir> --out <pack-dir> \
  --repository intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound \
  --revision e54d252f14cb0022f0b1bf67885e1fc403309cfa \
  --stream-shards --delete-shards
# derived mixed tier from the MXFP4 base pack (no source checkpoint)
python3 tools/deepseek41_native.py --from-pack <pack-dir> --out <pack-int3> --expert-tier INT3
```

`--stream-shards` waits for shard files to appear in sorted filename order while a downloader feeds
them one at a time; `--delete-shards` unlinks each shard as soon as all of its needed tensors are
written into `tensors.bin` / `experts.bin`. The converter plans dense tensor offsets and the Engram
table offset from `config.json` and writes each target at its final offset, so out-of-order Engram
shards do not need a second copy of the tables.

## Real base pack built (2026-12-28)

The real MXFP4 pack was built by streaming the pinned checkpoint shards through `tools/deepseek41_native.py`
with `--stream-shards --delete-shards` and deleted each source shard after its tensors were written:

- path: `/media/webadmin/Models/intel-DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound-native` (linked at
  `~/.local/share/xestrata/models/intel-DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound-native`), local SATA SSD.
- `xeway_model.json` SHA-256 `5b2ed8f7cfc59d69b6e0db42c4aad04fc89e4eb3bac8ab307f7ceed07fb9d15b`;
  manifest `total_bytes` **501,312,262,954**; 11 listed files plus the manifest.
- `tensors.bin` **212,528,986,128 B** (883 dense tensors including the streamed `MXFP8Rows` Engram table
  **202,758,032,400 B**, `dense.pool_bytes` **9,770,947,008 B**); `experts.bin` **288,777,830,400 B**
  (40 × 384 lossless MXFP4 experts); `model.meta` 749,588 B; `tensors.txt` 48,531 B;
  `native_experts.txt` 2,028 B; tokenizer/chat-template and `LICENSE` included.
- Staged in the private Hub repository `XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4`
  revision `3baf8adde2083f10ca18f20168d1e1115ea3cece` (all 11 manifest files plus `xeway_model.json`
  were verified against the local manifest sizes and LFS SHA-256 values).

### Real-weight qualification on `xeway-2.0.0` (2027-01-01, local NVMe — supersedes 2026-12-28 SATA smoke)

- **Machine:** `llmway` (3× Intel Arc Pro B70 32 GB, Xe2 Battlemage, 91.7 GiB RAM, Ubuntu Linux), **local NVMe** (`/home/webadmin/.local/share/xestrata/models`).
- **Release & Engine:** `xeway-2.0.0`, `/home/webadmin/XeWay/release/xeway-2.0.0/engine/strata` (`xestrata xe0.2.23-3`, SHA-256 `1938ad8a06ff7e442996c413bfff3e5da4c287f327685e3b30449f463b88b1b0`, features include `deepseek41`, `deepseek41-engram`, `deepseek41-vision`, `deepseek41-dspark`).
- **Evidence:** [`engine/data/records/ds41-native-qual-2027-01-01.json`](../engine/data/records/ds41-native-qual-2027-01-01.json).
- **Layout:** 3× Arc Pro B70 (`--layer-split 13,26 --split-device 1,2 --max-context 32768 --mmap-experts --expert-cache auto --vram-reserve-mib 512`), `c=1`, greedy (`temp=0`).

| Tier / Pack | Pack Size | Load (3× B70) | Prefill (TTFT) | Decode (`draft=off`) | Decode (DSpark `spec=6, min-p 0.50`) | DSpark Accept | Capabilities Verified |
|---|---:|---:|---:|---:|---:|---:|---|
| **`MXFP4`** (lossless) | 510.22 GB | 79.9 s | 9.04 s (17 tok text); 32.51 s (184 tok vision, 1,274 ms CPU encode) | **3.65–3.67 tok/s** | 3.03 tok/s (code) / 1.98 tok/s (parity `min-p 0`) | **80.0%** (`36/45`, code) / 71.4% (`5/7`, cap) | **PASS:** 3-card watchdog fix; synthetic + real 748B greedy parity (`exact=True`); Vision (`"The square is red and the number inside it is 42."`); DSML tool call (`get_weather(city="Tokyo")`) |
| **`INT3`** (Playbook mixed) | 454.17 GB | 151.4 s | 7.63 s (17 tok) | **2.39 tok/s** (code) / 2.08 tok/s (cap) | 1.58 tok/s (code) | **78.3%** (`36/46`, code) | **PASS:** coherent text & Python Fibonacci; lossless MXFP4 DSpark sidecar active |
| **`INT2`** (Playbook mixed) | 386.22 GB | 114.2 s | 3.60 s (17 tok) | **3.85 tok/s** (code) / 3.84 tok/s (cap) | 3.18 tok/s (code) | **97.1%** (`33/34`, code) | **PASS:** coherent text & clean iterative Fibonacci; lossless MXFP4 DSpark sidecar active |

**Key findings from the 2027-01-01 qualification window:**
1. **3-card watchdog fix verified (`PASS`):** per-layer `progress_tick()` / `progress_beat()` in `plain_prompt_ds41.cpp` completely resolved the 2026-12-28 3-card `watchdog_stall` across all three tiers (`MXFP4`, `INT3`, `INT2`).
2. **DSpark exactness & SSD-spill trade-off:** both synthetic GPU rollback parity (`ratio=2` compressor `d_cstate_` snapshots across odd & even prompts, 24/24 tokens) and real 748B `MXFP4` greedy parity (`draft=off` vs `draft=mtp spec=6 spec_min_p=0`) matched bit-for-bit (`exact=True`), reaching **78.3%–97.1%** acceptance on real prompts and cutting NVMe read bytes per token by ~30% (`2,980` vs `4,255 MB/tok` on `MXFP4`). On 3× 32 GB cards where routed experts still spill to NVMe, `draft=off` remained slightly faster in tok/s than `spec=6` because verifying 6 rows activates more unique cold SSD experts per step; DSpark pays off most when experts stay VRAM/RAM-resident (4–8 cards or larger RAM).
3. **Native Vision (`E3`) & DSML Tool Calling (`E6`) verified end to end:** CPU `xestrata-vision` encoded a 336×336 test image in `1,274 ms` (`184` tokens), `GENI` on 3× B70 `MXFP4` answered `"The square is red and the number inside it is 42."`, and a live weather prompt emitted a valid `<｜DSML｜ calls>` invocation parsed by `serve/dsml.py` into `('get_weather', {'city': 'Tokyo'})` (also surfacing and fixing a `strata_tokenizer.py` decode `KeyError` on DeepSeek's literal `｜DSML｜` added token `128825`).
4. **Still unmeasured:** 24-question fixed quality probe, long-context needle at 131K–1M, multi-turn `/v1/chat/completions` soak, and Alchemist / smaller-VRAM hardware shapes.

#### Earlier 2026-12-28 SATA SSD smoke run (historical, superseded above)

Engine: `/home/webadmin/XeWay/release/xeway-2.0.0/engine/strata`, SHA-256
`eca3a8c996320470f65995455311b831c5d407b62088924165425da8ebe78dd4` (`main` commit `69f3227740e5`,
`xestrata xe0.2.23-3`), with `--native <base pack> --max-context 32768 --mmap-experts
--expert-cache auto --spec 0 --draft off` against the local SATA SSD copy. Evidence:
`/tmp/opencode/ds41-real-bench/results.json` and the per-arm directories.

| layout | load | first prompt (18 tokens) + 3 generated tokens | result |
|---|---:|---|---|
| 1× Arc Pro B70 | 188.05 s | TTFT 48.25 s, decode **0.368 tok/s**, output `Paris.` | PASS (smoke) |
| 2× Arc Pro B70 (`--layer-split 20 --split-device 1`) | 302.09 s | TTFT 38.67 s, decode **0.367 tok/s**, output `Paris.` | PASS (smoke) |
| 3× Arc Pro B70 (`--layer-split 13,26 --split-device 1,2`) | 242–302 s ready | 0 tokens; first prompt hit engine `watchdog_stall` (GPU copy, exit 3): no file-tier read for 39–42 s and no layer finished for 60 s | **FAIL / open** |

The 3-card failure reproduced across three controlled windows (default arguments, a retry, and with
`--vram-reserve-mib 1024`); a `XEMAYA_DS41_PROMPT=windows` fallback test was aborted to restore
production before completing. Production was restored after every window and verified with
`python3 xeway status`. This is a short smoke/readiness probe only: no fixed quality probe,
long-context needle, throughput sweep, derived-tier runtime or Alchemist/smaller-VRAM run is
recorded yet.

## Engine support

- `XewayMetaView` routes native `deepseek41` metadata through the existing `read_deepseek41()` /
  `read_engram()` validators (shape, compress ratios/source layers, Engram bucket checks).
- `WeightSource` lets the plain loader read dense/head/Engram tensors from `NativeTensorStore`,
  and `open_experts()` loads `experts.bin`/`native_experts.txt` from the pack directory.
- **New native row type:** `kNativeMxfp8Rows` (`0x5853000B`, name `MXFP8Rows`, 32 values = one
  E8M0 scale + 32 OCP E4M3 codes, 33 bytes) is registered in `gguf_reader.hpp`,
  `xeway_tensor_store.hpp` and `cpu/native_expert.cpp` (`native_row_bytes`/
  `native_row_to_float`). `plain_ds41.cpp` reads the Engram table through the same row decoder as
  GGUF tables.
- `load_ds41` uses the native store for the embedding, head, dense blocks and Engram table; no
  `GgufModel` is required.

## Catalog / TUI wiring

One XeWay Native family entry (`ds41-autoround-native`, group `ds41`) has `author: "XeWay Native"`,
`kind: "native"`, `local: true`, `local_kind: "native-pack"`, `tier: "MXFP4"` and `quants`
`MXFP4`, `INT3`, `INT2` (double-quantized `INT4` removed per [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md)
Rule #1); existing Unsloth/ISTA/AtomicChat GGUF entries are unchanged.
`model_need()` splits `dense.pool_bytes` from `experts.bytes` for `spill_experts` families so the
planner/tier estimate treats dense weights as VRAM-resident and experts as VRAM/RAM/SSD. Prebuilt
Hub pins are scoped per tier (`native_pack.tiers["MXFP4"]` only until `INT3`/`INT2` are rebuilt
under the Playbook and staged) so derived tiers never inherit the base repo. Generated configs
include `--mmap-experts`, `--expert-cache auto`, `--vram-reserve-mib 512`, `--conversation-cache-*`,
`--conversation-save`, `--expert-profile-save`, and `--expert-usage`. The local fetch path streams
the checkpoint shards through the converter with `--stream-shards --delete-shards`, gates disk use
on `pack + one source shard + headroom`, and builds derived tiers from the base pack. TUI card
counts include `deepseek41` and plain native families.

## Tests

`tests/test_deepseek41_native.py` builds a small synthetic checkpoint (with the full tensor-name
mapping, a tiny valid DeepSeek tokenizer and two Engram layers' worth of test data) and verifies:

- base manifest, tensor index shapes (`token_embd.weight` `[hidden, vocab]`), the new
  `MXFP8Rows` Engram tensor and byte-exact regroup of the source E4M3/E8M0 rows;
- MXFP4 expert bytes are byte-exact against the source packed/scales regroup;
- derived INT4/INT3/INT2 packs have the expected format ids and reuse the base dense store;
  a separate test covers the hardlink/copy fallback when symlinks are unsupported (CIFS staging),
  including manifest SHA-256 reuse from the base pack;
- streaming mode removes source shards after consuming them;
- Engram prime/token-map constants match the config's compressed vocabulary.

`python3 -m unittest tests/test_deepseek41_native.py` passes. A host C++ test compiles the branch
headers, parses the synthetic `model.meta` into `ModelSpec` (`deepseek41`, 40-layer/Engram fields)
and validates `NativeTensorStore` accepts `MXFP8Rows` and its byte count. The DeepSeek engine binary
is also built on this branch; a one-token GPU prompt with the synthetic native pack loaded, ran both
layers and the head, and returned a token id (the FP16 prompt fallback routes custom native expert
formats through the iq dequant kernels; the int8 element-wise prompt path is used where the GPU
finds it faster). Real-weight qualification is still pending.

## Playbook audit & upgrade (2027-01-01)

Audited `tools/deepseek41_native.py`, the `ds41-autoround-native` catalog entry, `plain_prompt_ds41.cpp`,
and the staged Hugging Face repositories against [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md):

- **Converter (`tools/deepseek41_native.py`):** upgraded to sensitivity-aware mixed-precision MSE-clipped
  `INT3` (21 lossless `MXFP4` + 99 MSE-`AutoRound3` roles = `232,720,957,440 B` experts) and `INT2`
  (21 MSE-`AutoRound3` + 99 MSE-`AutoRound2` roles = `164,773,232,640 B` experts), per-layer `xs1`
  layouts, verbatim `MXFP4` carry-over on protected roles, Playbook manifest `formats`/`primary_format`/
  `min_blob_bytes`/`derived_from`, and optional `--embed-format Q8_0`.
- **Catalog & fetch (`xeway`):** removed double-quantized `INT4` tile (Playbook Rule #1); fixed a bug
  where top-level `native_pack.prebuilt_repo` caused `INT3`/`INT2` fetches to download the `MXFP4` repo
  instead of deriving; updated `INT3`/`INT2` `pack_bytes` to the mixed-precision totals; wired
  `--vram-reserve-mib 512`, conversation cache/save, and `--expert-profile-save` into
  `write_plain_native_config`.
- **Engine (`plain_prompt_ds41.cpp`):** added per-layer `progress_tick()` and chunk `progress_beat()`
  heartbeats (matching `plain_prompt_hy4flash.cpp`) so slow file-tier prompts are not misclassified as
  stalled layers by the serve watchdog (awaiting frozen release rebuild + 3-card re-test).
- **Published Hugging Face repositories (2027-01-01 — all public, Playbook-compliant, Basalt cards, native Vision + lossless MXFP4 DSpark included):**
  - `XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4` (`public`, rev `3686043b0827aa0b4961a05eacd503cbae4cb3fc`, `510,223,507,524 B` = 510.22 GB, 20 files).
  - `XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-INT3` (`public`, rev `a2d2fef8aba13b77af26c8f918d8e81256945654`, `454,166,635,455 B` = 454.17 GB, 20 files — mixed `3.425 bpw` avg: 21 lossless `MXFP4` + 99 MSE-clipped `AutoRound3` roles).
  - `XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-INT2` (`public`, rev `0595e2ab472070979bde725dc686016cb60b2774`, `386,218,910,640 B` = 386.22 GB, 20 files — mixed `2.425 bpw` avg: 21 MSE-clipped `AutoRound3` + 99 MSE-clipped `AutoRound2` roles; replaces earlier private uniform-RTN build).

## Open items (remaining after 2027-01-01 GPU qualification)

- Fixed 24-question quality probe, long-context needle (131K–1M), multi-turn HTTP `/v1/chat/completions` soak, and Alchemist / smaller-VRAM (12–24 GB) hardware qualification runs.
- Multi-chat batching (`E5`, currently `max_par: 1`) and INT8 KV cache (`E7`, currently FP16 6,400 B/tok).
- DSpark adaptive window / SSD-residency auto-gating so NVMe-spilling 1–3 card setups avoid unnecessary verify fan-out while VRAM/RAM-resident 4–8 card setups automatically run full DSpark `spec=6`.
