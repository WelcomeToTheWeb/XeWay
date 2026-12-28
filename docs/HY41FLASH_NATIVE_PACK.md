# Hy4.1-Flash XeWay Native pack (`xeway-native-plain-v1`)

This branch adds a GGUF-free XeWay Native pack for `intel-ai/Hy4.1-flash-MXFP4-AutoRound`
(revision `ef8237b5816e966177ce025a6420dca28d3944fc`) and the engine/catalog wiring that
loads it through the existing plain `hy_v4_flash` runner. It uses only that checkpoint's own
weights, quantization and Engram tables; no other model's weights or PLE table are consulted.

## Converter — `tools/hy41flash_native.py`

The converter reads the checkpoint's safetensors after `config.json` model metadata and writes a
self-contained pack directory:

| File | Contents |
|---|---|
| `xeway_model.json` | manifest: format `xeway-native-plain-v1`, source pin, geometry, tiers, file inventory (`files` describe the manifest-listed files), sizes/hashes |
| `model.meta` | `hy_v4_flash.*` metadata keys read by `read_model_spec()` through `XewayMetaView` |
| `tensors.bin` / `tensors.txt` | dense/auxiliary tensors in canonical `blk.N.*` names and GGUF type ids: Q8_0 projections, BF16 embedding and head-Q8_0, exact F32 small tensors, and the concatenated BF16 Engram table `per_layer_token_embd.weight` |
| `experts.bin` | routed expert blobs `[gate | up | down]` for the 41 MoE layers (512 experts each, latent 1536, FF 1536) |
| `native_experts.txt` | xs1 layout (`expert_embd`/`expert_ff` in the header, one layer per line) |
| `tokenizer/` | engine tokenizer export from the checkpoint's own `tokenizer.json` and `chat_template.jinja` |
| `dfly/tensors.bin` / `tensors.txt` / `config.txt` | optional DFly2.1 drafter sidecar (`xeway-dfly-native-v1`, 97 tensors / 2,064,383,232 B): F32 vectors, BF16 drafter projections, Q8_0 per-head split `k_b`/`v_b` and Q8_0 private `lm_head`, plus the checkpoint's `dfly_*` geometry |

Quantization decisions:

- **Experts, MXFP4 (default, lossless):** each source `gate_up_proj` / `down_proj` compressed-tensors
  MXFP4 pair (`weight_packed` U8 + E8M0 `weight_scale` per 32 values) is regrouped into the engine's
  `kNativeMxfp4` (`BlockX8`, 136 B / 256 values, type `0x58530005`) without re-quantizing.
  Gate and up are split from `gate_up_proj` along the row axis and written as `[gate | up | down]`.
- **Experts, derived INT4 / INT3 / INT2:** the converter decodes the same checkpoint's MXFP4
  experts to float32 and writes `AutoRound4` (type `0x58530006`, 66 B / 128 values),
  `AutoRound3` (`0x58530008`, 52 B / 128) or `AutoRound2` (`0x58530009`, 36 B / 128). Derived tiers
  can reuse the dense/PLE/tokenizer side through `--reuse-pack`.
- **Dense:** source MXFP8 projections (`F8_E4M3` + row-wise U8 E8M0 scale per 32) are decoded to
  float32 and quantized to Q8_0; BF16/F32 norms and small tensors are kept exact (F32 or BF16 as
  the loader requires); `model.embed_tokens.weight` stays BF16; the head is Q8_0.
- **Engram:** the checkpoint's BF16 multi-head embedding tables are concatenated in Engram-layer
  order into one BF16 `per_layer_token_embd.weight` tensor; the lookup table and per-layer
  vocab sizes are exported to `hy_v4_flash.ple.*`, `engram.token_map` and `hy_v4_flash.engram.pad_token_id`.
- **Tokenizer:** `Tokenizer.from_hf` now understands the DeepSeek/Hy three-`Split` + `ByteLevel`
  pre-tokenizer `Sequence` and an empty normalizer `Sequence`; the Hy export declares `hy_v4`
  with its three regexes shipped in `tokenizer/tokenizer.json`, promotes template literals to
  CONTROL tokens, pads to the embedding vocabulary, records stop/pad ids and keeps the
  `:opensource` special renaming/template rewrite.
- **DFly2.1 drafter (the checkpoint's own MTP/draft head):** `plan_dfly()` exports the
  checkpoint's `model.dfly_layers.*` tensors into a separate `dfly/` native tensor store
  (`xeway-dfly-native-v1`: F32 norms/gates/sinks/confidence scalars; BF16 drafter projections
  decoded from the checkpoint's MXFP8/MXFP4/BF16 tensors; Q8_0 per-head split `k_b` / `v_b` and
  Q8_0 private `lm_head`; 97 tensors, 2,064,383,232 B) and `dfly/config.txt`, and records its
  `dfly_*` config (5 layers, `fuse012`, logit correction, confidence head, target layers
  `[25, 29, 33, 37, 41]`, block size 8, mask id 120009) under `drafter` in `xeway_model.json`.
  `--attach-dfly --model <shards> --out <pack>` adds that sidecar to a pack built earlier without
  re-reading the trunk; derived tiers reuse the same sidecar through `--reuse-pack`.

The pack is text-only in this step: `model.meta` carries no vision tensors and the manifest marks
`vision.status = absent` ("native Hy4.1 vision adapter not wired yet; text pack").

CLI:

```bash
python3 tools/hy41flash_native.py \
  --model <checkpoint-dir> --out <pack-dir> \
  --repository intel-ai/Hy4.1-flash-MXFP4-AutoRound \
  --revision ef8237b5816e966177ce025a6420dca28d3944fc
# derived tier (reuses dense/PLE/tokenizer from the same built pack)
python3 tools/hy41flash_native.py --model <checkpoint-dir> --out <pack-int4> \
  --expert-tier INT4 --reuse-pack <pack-dir>
```

## Engine support

- `strata/artifact/xeway_native.hpp`: `XewayMetaView` feeds `model.meta` through the existing
  `read_model_spec()` / `read_hy4flash()` validators, so native and GGUF packs share shape checks.
- `WeightSource` in `plain_model.hpp`: the plain loaders call `upload`/`upload_f32` and direct
  tensor lookups against either GGUF shards or `NativeTensorStore` (`tensors.bin`/`tensors.txt`).
- `PlainModel::load()` streams native `xeway-native-plain-v1` packs with `Hy4Flash` or `DeepSeek41`
  architecture through the common setup and `load_arch()`; `load_stage()` supports the same.
- `open_experts()` reads `native_experts.txt` and `experts.bin` from the pack directory for the
  native store (same `expert_layout_load`/`ExpertLayout` path as the other native packs).
- `plain_hy4flash.cpp` uses `WeightSource` for dense/head/table lookups; the optional native PLE
  table and the no-embedded-MTP path (`--spec 0`) work without a GGUF shard.
- **DFly2.1 drafting (`PlainModel::load_dfly`, `hy4df_draft`):** the last layer-split stage loads
  `dfly/` (`F32` vectors, `BF16` projections, Q8_0 per-head `k_b`/`v_b`, private Q8_0 `lm_head`),
  validates the Hy4.1 geometry and requires target KV/index layers `25,29,33,37,41` on that stage
  (3-GPU split `--layer-split 12,25 --split-device 1,2` keeps them on xe2). Decode windows capture
  the final normed hidden rows and target indexer selections into tap buffers; the tap copies are
  skipped for prompt/calibration widths above the tap capacity (`T <= tap_cap`) and invalidated at
  prompt start. `spec_start`/`spec_step` run the 5 dense MLA layers with target KV sharing,
  fuse012 anchor fusion, rank-128 logit correction and the confidence head, drafting up to
  `min(--spec - 1, 7)` tokens per block (`--draft off` still disables drafting). The private
  `lm_head` base-logit projection quantizes its activation rows into `g_xq_` before the Q8_0
  matvec.

## Catalog / TUI wiring

One XeWay Native family entry (`hy41flash-autoround-native`, group `hy41flash`) has
`author: "XeWay Native"`, `kind: "native"`, `local: true`, `local_kind: "native-pack"`,
`tier: "MXFP4"` and `quants` `MXFP4`, `INT4`, `INT3`, `INT2`; the existing GGUF families in the
same group are untouched. `xeway` accepts `xeway-native-plain-v1` manifests in `local_sizes()`,
computes resident bytes from `dense.pool_bytes + experts.bytes` (PLE streamed separately) and
writes a plain-engine config for the pack directory (`--native <pack>`, `--spec 0`,
`--mmap-experts`). The TUI card-count logic includes `hy_v4_flash`/plain native families for
multi-card layouts.

## Built artifact (2026-12-28, local storage)

Built from the pinned `intel-ai/Hy4.1-flash-MXFP4-AutoRound` checkpoint (217,889,697,906 bytes) with
`tools/hy41flash_native.py` on the local `/media/webadmin/Models` disk:

- pack total **213,749,935,739 B** (`~213.7 GB`): `tensors.bin` 134,812,209,792 B (dense pool
  8,090,970,420 B + BF16 Engram table 126,721,231,872 B / 660,006,416 rows × 96), `experts.bin`
  78,932,606,976 B (41 × 512 blobs of 3,760,128 B, lossless MXFP4 regroup), 1,257 tensor records.
- tokenizer exported as `hy_v4` with 120,832 tokens, 119,744 merges and the 24 `:opensource`
  specials renamed to the bare names (same IDs; BOS 120000, EOS 120025, PAD 120002).
- `xeway_model.json` hashes all pack files; the catalog's Hy4 native byte estimates were updated
  from this build.
- **Real-weight GPU smoke (one B70 xe0, local NVMe, dev engine built from this branch, `--spec 0
  --mmap-experts --resident-budget-gib 8`):** loaded in 44.2 s (41 MoE layers × 512 experts, 4
  Engram layers, 2,102 VRAM slots), prompt `The capital of France is` (5 tokens) in 18.76 s,
  3 greedy tokens in 5.06 s (0.59 tok/s with experts streamed from the SSD; not a performance
  result). The pack ran end to end through the native loader and prompt/decode paths; full
  capability/quality/throughput qualification is still pending.
- **DFly2.1 drafter sidecar:** from the checkpoint's own shards (`model-00002-of-00132` and
  `model-00133-of-00133.safetensors` at the pinned revision `ef8237b5…`) `plan_dfly()` +
  `write_dfly()` produced 97 tensors / 2,064,383,232 B in `dfly/tensors.bin` (5 layers, F32
  vectors, BF16 projections, Q8_0 per-head split `k_b`/`v_b`, Q8_0 private `lm_head`), with
  `dfly/config.txt` and the manifest `drafter` record (target layers `25,29,33,37,41`). Attached
  to the local INT2 pack, total pack size is **178,669,571,129 B**. Runtime DFly drafting loads
  and runs from this sidecar.
- **DFly2.1 runtime smoke/benchmark (2026-12-28):**
  - Single B70 (`xe0`, `--spec 8 --max-t 8 --draft mtp`, `--resident-budget-gib 1`,
    `--max-context 512`, local SATA pack): engine logs `DFly2.1 drafter loaded: 5 layers, 7 drafts
    a block, target layers 25 29 33 37 41, BF16 projections, Q8_0 k_b/v_b/head`; DFly drafts are
    produced and verified (`15 generated`, `51-64 drafts checked`, `5-6 accepted` ≈9.8–14.3% on
    the test prompts). Wide-copy calibration probes up to 64 rows no longer overrun the tap
    buffers.
  - 3× Arc Pro B70 (`xe0/xe1/xe2`, `--layer-split 12,25 --split-device 1,2`, `--max-context
    32768`, `--spec 8 --max-t 8 --draft mtp`, engine `sha256 4767b8d2…` at commit `6caa8f7`):
    DFly loader line present on the split tail stage, load 94.03 s, 16 benchmark requests,
    `1700 drafts offered / 302 accepted` (17.8% acceptance). Decode speeds with speculative
    decoding active: `15.49–43.33 tok/s` across warmup/decode/prefill arms (warmup 26.84,
    greedy 23.96/22.56, sampled 28.40, thinking 43.33, prefill 512/4096/16384 19.03/17.64/15.49
    tok/s; prefill 1282.6–1359.4 tok/s at long context). On this derived INT2 pack the low
    acceptance makes 8-row verification slower than the earlier non-DFly baseline (~38 tok/s
    decode), so speculative DFly is functionally active but not yet a throughput win here;
    acceptance/window tuning and a non-INT2 qualification remain open.
  - Local `/tmp/opencode/hy41-int2-bench/int2-3gpu-dfly-spec8/` holds the benchmark engine/server
    logs and `int2-3gpu-results.json`; production was restored via the EXIT trap and verified
    ready on xe2 (`python3 xeway status`) after the window.
- **Derived tier smoke:** the INT4 derived pack loaded and generated a token on the same B70
  (`load 358 s` while sharing the local SSD with a concurrent upload, prompt 5 tokens 47.0 s,
  1 token 2.13 s; experts from RAM/files with `--mmap-experts --resident-budget-gib 8`), so the
  derived layout and distribution are exercised by the native loader too.
- **Public staging:** the MXFP4 pack is staged at `XeWay/Hy4.1-Flash-AutoRound-Native-MXFP4`
  (revision `404d24db137673f141e8a8b7521db6637cfdecc6`, 215,814,327,302 B including the DFly2.1
  sidecar), wired as the prebuilt repo for its catalog tile. Derived tiers are packaged locally
  from the base pack's MXFP4 experts with the same layout and exact quantization; their packs are
  213,492,780,093 B (INT4), 197,241,949,244 B (INT3) and 178,669,571,129 B (INT2 with the DFly2.1
  sidecar, 2,064,383,232 B), each reusing the base dense/PLE/meta files through symlinks. Their
  public staging repos (all carrying model cards and the DFly2.1 sidecar):
  `XeWay/Hy4.1-Flash-AutoRound-Native-INT4` rev `6503d977f603cd080afa841bcdb5f589302af666`,
  `…-INT3` rev `4232cf490974cd8cbc94b96ffb1d5e03205b037b`, `…-INT2` rev
  `92b68aa1cfabadf6772a1d1902940a985bcb72a6` (DFly2.1 sidecar added in rev
  `1a9efa430297a8a0d5069ce84a4ed40b8eaa51f9`, manifest updated in `8fbb5933…`, later card/final
  upload commits above). The local source checkpoint and local pack copies were removed after the
  base pack and tiers were built and staged; the INT2 pack was re-downloaded locally to exercise
  the DFly sidecar.

## Tests

`tests/test_hy41flash_native.py` builds a small synthetic checkpoint in a temporary directory and
verifies:

- manifest/format and tensor-index shape orientation (`token_embd.weight` `[hidden, vocab]`,
  Engram table BF16);
- MXFP4 expert bytes are the exact lossless regroup of the source packed/scales;
- derived INT4/INT3/INT2 packs write the expected engine formats and reuse the base dense store;
- the exported tokenizer declares `hy_v4`, the padded vocabulary and special ids.

`python3 -m unittest tests/test_hy41flash_native.py` passes. A host C++ smoke test compiled from
the branch headers parses the synthetic `model.meta` into `ModelSpec` and validates the tensor
store; a GPU smoke of the synthetic pack on one B70 loaded the pack (including native experts)
and reached the prompt kernel. The toy config's `kv_lora_rank`/head count is outside that kernel's
production contract; the shared prompt FP16 fallback now routes custom native expert formats
through the iq dequant kernels. Real-weight qualification is still pending.

## Open items

- Staging the built pack and its derived tiers to private HF repos and removing the local source
  artifacts after verification (catalog prebuilt repos not yet pinned).
- Real-weight GPU qualification on 1/2/3+ Arc cards and any speed figures on Intel Arc; the 3-GPU
  INT2 DFly run above is a functional benchmark with low acceptance on the derived INT2 target.
- Tune/qualify DFly draft acceptance and window policy (e.g. smaller windows when acceptance is
  low) and consider BF16 `k_b`/`v_b` per-head kernels to match the reference DFly2.1 precision.
- Native Hy4.1 vision adapter in the native pack.
- The source checkpoint's tokenizer/template parity test against the reference prompt protocol.
