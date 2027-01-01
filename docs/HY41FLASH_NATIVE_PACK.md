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
| `vision.bin` / `vision.txt` | native vision store (`xeway-native-vision-v1`): the checkpoint's own `vit.*` vision tower (27-layer ViT + rmsnorm_mlp_adapter projector) as raw source tensors with `hy_v4_flash` config metadata; `--no-vision` skips it |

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

The pack carries the checkpoint's own `vit.*` vision tower as a native vision store
(`vision.bin` + `vision.txt`, `xeway-native-vision-v1`): 441 raw source tensors (27-layer ViT
with LayerNorm blocks + rmsnorm_mlp_adapter projector) with `hy_v4_flash` config metadata.
The engine's `Vision::read_xeway_vision` maps the `vit.*` source names through
`hy4_vision_canonical_name()` and builds the same graph the GGUF mmproj loader builds for
`clip.projector_type = "hy_v4_flash"` — including the `mm.0` 2x2 conv permutation from
PyTorch `[oc][ic][kh][kw]` to the engine's merge-order `[oc][kh][kw][ic]`. Pass `--no-vision`
for a text-only pack.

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
- **Native vision store (`Vision::read_xeway_vision`, `build_hy4_vit`):** the pack's `vision.bin` +
  `vision.txt` (`xeway-native-vision-v1`, `projector_type = hy_v4_flash`) loads through the same
  `Vision` struct the GGUF mmproj path uses. `hy4_vision_canonical_name()` maps the checkpoint's
  `vit.*` source names to the canonical `v.patch_embd.*`, `v.blk.N.*`, `mm.*` and `v.image_newline`
  names; `build_hy4_vit()` reads them with the Hy4 graph semantics (LayerNorm weight+bias ViT
  blocks, separate Q/K/V concatenated into QKV, learned 2D position embeddings, RMSNorm
  `mm.pre_norm` → permuted 2x2 conv `mm.0` → GELU(erf) → 1x1 conv `mm.2` → `v.image_newline` row
  append). CPU, GPU and Dynamic Vision Loan modes all work without a GGUF reader.
- **INT8 KV cache (`--kv int8`, `hy4flash_kv_store_q8` / `hy4flash_mla_attn_q8` / `ds41_sink_attn_q8`):**
  the MLA latent row (512 content + 64 RoPE dims) is stored as group-64 int8 codes + FP16 scales
  for the content dims and FP16 for the RoPE tail — 656 B/row vs 2,304 B FP32 (71.5% smaller).
  The attention kernels dequantize inline; the DFly drafter gathers through dequantizing variants.
  See [`HY41FLASH_KV_INT8_DESIGN.md`](HY41FLASH_KV_INT8_DESIGN.md) for the full design.

## Catalog / TUI wiring

One XeWay Native family entry (`hy41flash-autoround-native`, group `hy41flash`) has
`author: "XeWay Native"`, `kind: "native"`, `local: true`, `local_kind: "native-pack"`,
`tier: "MXFP4"`, `vision: True` and `quants` `MXFP4`, `INT4`, `INT3`, `INT2`; the existing GGUF families in the
same group are untouched. `xeway` accepts `xeway-native-plain-v1` manifests in `local_sizes()`,
computes resident bytes from `dense.pool_bytes + experts.bytes` (PLE streamed separately) and
writes a plain-engine config for the pack directory (`--native <pack>`, `--spec 0`,
`--mmap-experts`). When the manifest marks `vision.status = ready` and the release lists
`hy4flash-vision`, `write_plain_native_config` emits `--vision` plus a dynamic-loan vision
section pointing at the pack's `vision.txt`/`vision.bin`. The TUI card-count logic includes
`hy_v4_flash`/plain native families for multi-card layouts.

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
- the exported tokenizer declares `hy_v4`, the padded vocabulary and special ids;
- **vision export:** a checkpoint with `vit.*` tensors produces `vision.bin` + `vision.txt`
  (`xeway-native-vision-v1`, `projector_type = hy_v4_flash`) with the banner, config metadata,
  64-byte-aligned tensor rows and manifest `vision.status = ready`; `--no-vision` and
  no-`vit.*` checkpoints produce `vision.status = absent` with no vision files.

`python3 -m unittest tests/test_hy41flash_native.py` passes. A host C++ smoke test compiled from
the branch headers parses the synthetic `model.meta` into `ModelSpec` and validates the tensor
store; a GPU smoke of the synthetic pack on one B70 loaded the pack (including native experts)
and reached the prompt kernel. The toy config's `kv_lora_rank`/head count is outside that kernel's
production contract; the shared prompt FP16 fallback now routes custom native expert formats
through the iq dequant kernels. Real-weight qualification is still pending.

## Open items

- Real-weight GPU qualification on 1/2/4/6/8 Arc cards, Alchemist / smaller-VRAM shapes, and the full 24-question sampled+greedy quality probe.
- Rebuild frozen `release/xeway-2.0.0` (or next release) to pick up the two C++ fixes landed in source: `plain_hy4flash.cpp` (`hy4df_draft` early-exit below `min-p`) and `plain_generate.cpp` (`default_eos` reading `tokenizer/tokenizer.json` `special_ids` on native packs so `json_schema` xgrammar works without empty `override_stop_tokens`).
- Resolve the open 3-card `dev=2` spilled-expert batched-prompt stall in `plain_prompt.cpp` (affects `MXFP4` with DFly2.1 `--layer-split 12,25` on 3× 32 GB cards; workaround is `XEMAYA_HY4FLASH_PROMPT=windows` or `--spec 0 --layer-split 14,28`).
- Native vision store GPU qualification: encode parity vs the GGUF mmproj reference, dynamic vision loan attach/detach, and multi-image/video paths on real weights.
- KV INT8 for the MLA latent cache — implemented in source (kernels, cache allocation, attention path, DFly, snapshot/restore); GPU qualification pending. Design: [`HY41FLASH_KV_INT8_DESIGN.md`](HY41FLASH_KV_INT8_DESIGN.md).

## Intel Quantization Playbook upgrade, frozen `xeway-2.0.0` gate & DFly2.1 tuning (2026-12-29)

Updated `tools/hy41flash_native.py`, the `hy41flash-autoround-native` catalog entry in `xeway`, and all three public Hugging Face repositories to comply with [INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md):

1. **Streamed Engram & embedding compressed to `Q8_0` (Playbook Rules #2 & #3):**
   - `per_layer_token_embd.weight` (`660,006,416 × 96`): `BF16` (`126.72 GB`) → **`Q8_0`** (`102 B/row`, **`67,320,654,432 B` / `62.7 GiB`**, saving **59.40 GB** disk and ~2× SSD streaming bandwidth).
   - `token_embd.weight` (`120,832 × 3072`): `BF16` (`742.4 MB`) → **`Q8_0`** (`394.4 MB`, saving **348 MB** disk and host RAM).
   - `tools/hy41flash_native.py` defaults to `--engram-format Q8_0 --embed-format Q8_0` on both `--model` builds and `--from-pack --expert-tier MXFP4` upgrades (`upgrade_pack_tensors_q8`, parallel `fork` workers).
2. **Sensitivity-aware mixed-precision MSE-clipped `INT3` & `INT2` (Playbook Rule #5):**
   - Replaced uniform naive min-max RTN with vectorized per-block MSE-optimal clipping + closed-form least-squares `(scale, bias)` (`tools/autoround_qwen4_native.py::_autoround_small_rows`) plus per-layer / per-role `expert_role_tier()` in `tools/hy41flash_native.py` (`xs1` layout):
     - **Mixed `INT3`:** 4 boundary MoE layers (`blk.1, 2, 40, 41`) and `down_proj` on the 9 interior sparse-attention / DFly-target layers (`blk.5, 9, 13, 17, 21, 25, 29, 33, 37`, 21 roles / `13.48 GB`) stay in **lossless `MXFP4`** (verbatim carry-over); remaining 102 roles (`50.05 GB`) use MSE-clipped `AutoRound3`.
     - **Mixed `INT2`:** same 21 protected roles (`10.31 GB`) use MSE-clipped `AutoRound3`; remaining 102 sliding-window middle roles (`34.65 GB`) use MSE-clipped `AutoRound2`.
   - Protected the **DFly2.1** drafter sidecar (`2,064,383,232 B`, `BF16` projections + `Q8_0` `k_b`/`v_b`/`lm_head`) unchanged across all tiers (Playbook Rule #4).
3. **Removed double-quantized `INT4` from catalog (Playbook Rule #1):**
   - Removed the `MXFP4 → RTN AutoRound4` tile from `hy41flash-autoround-native` in `xeway` (lossless `MXFP4` is the primary 4-bit tier); `--expert-tier INT4` remains in `tools/hy41flash_native.py` for CLI compatibility.

### Rebuilt artifacts & verified Hugging Face revisions (2026-12-29)

All three packs carry zero `.gguf` files, materialized shared files, and updated Basalt model cards; 14/14 manifest files + `xeway_model.json` + `README.md` verified against remote sizes & LFS SHA-256 (0 mismatches; evidence `/tmp/opencode/hy41-playbook-stage/upload_result.json`):

| Tier | Hugging Face Repo & Revision | Total Pack (Delta) | Resident (Dense + Experts) | Manifest SHA-256 |
|---|---|---:|---:|---|
| **`MXFP4`** (primary) | `XeWay/Hy4.1-Flash-AutoRound-Native-MXFP4` @ `11bc4184ed71fdacea7798158612b078ec83ff53` | **156,065,753,704 B** (−59.75 GB) | 86,675,581,236 B | `11eea34d…` |
| **`INT3`** (mixed) | `XeWay/Hy4.1-Flash-AutoRound-Native-INT3` @ `a7954cd59c68c62c9c16ed5667fbcd1fb3fb6003` | **140,664,270,290 B** (−56.58 GB) | 71,274,096,948 B | `ffaa6874…` |
| **`INT2`** (mixed) | `XeWay/Hy4.1-Flash-AutoRound-Native-INT2` @ `163f358782eafaf4919c7255deb03872e4ebc361` | **122,091,892,196 B** (−56.58 GB) | 52,701,718,836 B | `6b63b188…` |

### Frozen `release/xeway-2.0.0` 3-GPU gate (2026-12-29)

- **Identity:** 3× Intel Arc Pro B70 32 GB (`xe0` + `xe1` + `xe2`), 91.7 GiB RAM, local SATA SSD (`MXFP4`) / NVMe (`INT3`, `INT2`), frozen `release/xeway-2.0.0` (`engine/xestrata-engine` SHA-256 `6924dd8e5814532721ccb598651c8050e3befc8498bb6d34165e53bae493ae5b`, `-DXEWAY_INTEL_ONLY=ON`), `--layer-split 12,25 --split-device 1,2 --mmap-experts --spec 8 --max-t 8 --draft mtp`. Evidence: `/tmp/opencode/hy41-playbook-gate/all_summary.json` (`systemd-run --user --unit=xeway-hy41-playbook-gate`).

| Tier (Context / Prompt) | Load | Needles & Boundary | Tools (40) | `q0..q8` | Decode `c=1` (agg / chat) | DFly2.1 Acc (`--spec 8`) |
|---|---:|---|---|---|---:|---:|
| **`MXFP4`** (32K, `windows`, `--resident-budget-gib 10`) | 184.1 s | 2.5K + 8K + 400 PASS | 35/40 (`get_weather` 20/20, `add_numbers` 15/20) | **9/9 PASS** | 23.1 / 27.1 tok/s | 22.9% (2,504 / 10,953) |
| **`INT3`** (32K, batched, 100% VRAM, `--vram-reserve-mib 256`) | 92.0 s | 8K + 28K + 400 PASS | **40/40 PASS** | **9/9 PASS** | 25.6 / 29.2 tok/s | 22.5% (2,492 / 11,051) |
| **`INT2`** (131K, batched, 100% VRAM `20,992/20,992`) | 66.0 s | 8K + 32K + **120K** (117,685 tok, 135.6 s) + 400 PASS | **40/40 PASS** | **9/9 PASS** | 29.0 / 34.0 tok/s | 22.7% (2,497 / 10,980) |

(`json_schema` returned HTTP 400 on frozen `release/xeway-2.0.0` due to `plain_generate.cpp:201-204` returning empty `default_eos` for non-NemoChonk native packs — fixed in source for the next release.)

### DFly2.1 speculative window tuning (2026-12-29)

15-arm A/B sweep on `INT2` (3× Arc Pro B70, 32K, 100% VRAM, frozen `release/xeway-2.0.0`, 4 writing prompts × 384 tokens, thinking off; evidence `/tmp/opencode/hy41-dfly-tune/results.json`):

| Policy | Agg tok/s | Per-Chat tok/s | Drafts Acc / Offered | Accept % | vs old `spec8_all` | vs `spec0` (off) |
|---|---:|---:|---|---:|---:|---:|
| `off_spec0` (DFly off) | 33.5 | 34.1 | 0 / 0 | — | +37.9% | baseline |
| `spec8_all` (old default) | 24.3 | 27.0 | 913 / 4,265 | 21.4% | baseline | −27.5% |
| `spec8_auto` | 31.2 | 33.5 | 751 / 1,190 | 63.1% | +28.4% | −6.9% |
| `spec8_minp_065` | 40.5 | 42.1 | 811 / 1,527 | 53.1% | +66.7% | +20.9% |
| `spec4_all` | 41.9 | 45.0 | 853 / 2,013 | 42.4% | +72.4% | +25.1% |
| `spec4_minp_045` | 44.0 | 46.1 | 806 / 1,536 | 52.5% | +81.1% | +31.3% |
| `spec4_minp_060` | 44.4 | 46.1 | 771 / 1,315 | 58.6% | +82.7% | +32.5% |
| **`spec4_minp_070` (new default)** | **45.1** | **47.8** | **759 / 1,169** | **64.9%** | **+85.6%** | **+34.6%** |
| `spec5_minp_060` | 44.4 | 46.6 | 821 / 1,466 | 56.0% | +82.7% | +32.5% |
| `spec3_all` | 43.1 | 44.8 | 761 / 1,528 | 49.8% | +77.4% | +28.7% |

`xeway` (`write_native_config`) now emits `--spec 4 --max-t 8 --draft mtp --spec-window min-p --spec-min-p 0.70` for DFly2.1 packs (matching `fuse012`'s 3 anchored slots + confidence-head floor), and `engine/src/core/plain_hy4flash.cpp` (`hy4df_draft`) now early-exits the sequential logit-correction GPU→CPU copy loop once `dprob_` falls below the `min-p` floor. Post-window `python3 xeway status` confirmed `stopped`, all three Arc Pro B70 cards idle.
