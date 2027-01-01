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
- **Derived INT4 / INT3 / INT2 (`--from-pack`):** built directly from an existing MXFP4 pack's
  `experts.bin` (decoded from `BlockX8` to float32, then written as `AutoRound4`
  `0x58530006`, `AutoRound3` `0x58530008` or `AutoRound2` `0x58530009`). The derived pack symlinks
  the base `tensors.bin`/`tensors.txt`/`model.meta` and copies the tokenizer, so it needs no source
  checkpoint and no duplicate Engram or dense store. On filesystems that do not support symlinks it
  falls back to a hardlink or copy of those shared files; the manifest keeps the base SHA-256 for
  those unchanged files.
- **Dense:** MXFP8 projections (`F8_E4M3` + row-wise U8 E8M0 `weight_scale` per 32) are decoded and
  quantized to Q8_0 (or kept exact F32 for the indexer query projection); BF16 sources stay
  BF16/F32 as the loader expects; the BF16 embedding stays BF16 and the head is Q8_0; the Engram
  gate is the exact F32 product of `engram.q_weight` and `engram.k_weight`.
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
- **Excluded from the trunk pack:** `mtp.*` (the separate DSpark drafter), `vision.*` / `aligner.*` /
  `image_*` (vision tower/aligner) and the vision-only `ffn.gate.bias_vl`; the manifest records
  `dspark.status = absent` and `vision.status = absent`. No tensor of another model is used.

Streaming build:

```bash
python3 tools/deepseek41_native.py \
  --model <checkpoint-dir> --out <pack-dir> \
  --repository intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound \
  --revision e54d252f14cb0022f0b1bf67885e1fc403309cfa \
  --stream-shards --delete-shards
# derived tier from the MXFP4 base pack (no source checkpoint)
python3 tools/deepseek41_native.py --from-pack <pack-dir> --out <pack-int4> --expert-tier INT4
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

### Real-weight qualification on `xeway-2.0.0` (2026-12-28)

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
`MXFP4`, `INT4`, `INT3`, `INT2`; existing Unsloth/ISTA/AtomicChat GGUF entries are unchanged.
`model_need()` splits `dense.pool_bytes` from `experts.bytes` for `spill_experts` families so the
planner/tier estimate treats dense weights as VRAM-resident and experts as VRAM/RAM/SSD. The local
fetch path streams the checkpoint shards through the converter with `--stream-shards
--delete-shards`, gates disk use on `pack + one source shard + headroom`, and builds derived tiers
from the base pack. TUI card counts include `deepseek41` and plain native families.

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

## Open items

- Derived INT4/INT3/INT2 tier builds and Hub staging are in progress; catalog pins and byte sizes
  are updated when each real manifest is verified.
- 3-card prompt-path `watchdog_stall` (GPU copy; exit 3) is open; 1- and 2-card MXFP4 smoke runs
  passed. No real-weight run of the derived tiers, fixed quality probe, long-context needle or
  Alchemist/smaller-VRAM shape is recorded yet.
- DeepSeek-V4.1 vision projector and DSpark drafter in the native pack.
- Any throughput/quality numbers await real-weight measurement on Intel Arc.
