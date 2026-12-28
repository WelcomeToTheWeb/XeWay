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

The pack is text-only in this step: `model.meta` carries no vision tensors and the manifest marks
`vision.status = absent` ("native Hy4.1 vision adapter not wired yet; text pack"). The checkpoint's
DFly draft tensors are not part of this pack.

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

## Catalog / TUI wiring

One XeWay Native family entry (`hy41flash-autoround-native`, group `hy41flash`) has
`author: "XeWay Native"`, `kind: "native"`, `local: true`, `local_kind: "native-pack"`,
`tier: "MXFP4"` and `quants` `MXFP4`, `INT4`, `INT3`, `INT2`; the existing GGUF families in the
same group are untouched. `xeway` accepts `xeway-native-plain-v1` manifests in `local_sizes()`,
computes resident bytes from `dense.pool_bytes + experts.bytes` (PLE streamed separately) and
writes a plain-engine config for the pack directory (`--native <pack>`, `--spec 0`,
`--mmap-experts`). The TUI card-count logic includes `hy_v4_flash`/plain native families for
multi-card layouts.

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

- Real checkpoint download/build (`217.9 GB` source + `~211 GB` pack) and staging to private HF
  repos; the catalog scale numbers are estimates until the real pack is built.
- Real-weight 1/2/3+ card qualification and any speed figures on Intel Arc.
- Native Hy4.1 vision adapter and DFly draft in the native pack.
- The source checkpoint's tokenizer/template parity test against the reference prompt protocol.
