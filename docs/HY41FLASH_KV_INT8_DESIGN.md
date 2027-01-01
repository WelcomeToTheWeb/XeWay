<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# Hy4.1-Flash KV INT8 — Design Document

> **Status: IMPLEMENTED (source-level) — GPU qualification pending.** The kernels, cache allocation, call sites,
> snapshot/restore, and DFly path are implemented in source. The rejection at `plain_hy4flash.cpp:651` is removed.
> GPU compile + parity + quality qualification is pending (requires an engine build + GPU window).

## 1. Current State

### 1.1 Rejection

`engine/src/core/plain_hy4flash.cpp:651`:
```cpp
if (opt_.kv_int8) { err = "plain model: --kv int8 is not available for Hy4-flash"; return false; }
```

The same rejection exists for DeepSeek-V4.1-Flash at `engine/src/core/plain_ds41.cpp:151`.

### 1.2 KV Cache Layout (FP32 today)

Hy4.1-Flash uses an **MLA (Multi-head Latent Attention)** shared-latent KV cache, fundamentally
different from the per-head MQA caches that NemoChonk and the QSA path quantize today.

| Cache | Dimensions | Bytes/token/layer (FP32) | Allocation |
|---|---|---:|---|
| **MLA latent** `h_kv_[l]` | KW = 512 (`kv_lora_rank`) + 64 (`rope_dims`) = **576 floats** | 2,304 B | `plain_hy4flash.cpp:897` |
| **Indexer rows** `h_icache_[l]` | `cells * 2 * ID` where ID = 128 | 1,024 B | `plain_hy4flash.cpp:898` |
| **Indexer pools** `h_pooled_[l]` | `h_pools_ * ID` | (pooled, small) | `plain_hy4flash.cpp:898` |

- **SWA (sliding-window) layers**: ring buffer of `h_ring_ = WIN + max(MT, prompt_chunk)` entries
- **Sparse layers**: `cells = opt_.max_cells` entries  
- **Measured**: 41,476 B/tok (base) / 44,932 B/tok (with MTP) at 128K context across all layers
  (from `docs/HY41FLASH_IMPLEMENTATION.md` §5)

### 1.3 Why the Existing INT8 KV Pattern Doesn't Directly Transfer

The engine's existing int8 KV (`kv_q8.hpp`, NemoChonk's `kNcKvQ8Group`) quantizes **per-head MQA
K/V caches**: each KV head has its own `head_dim`-wide row, quantized in groups of 64 with one
FP16 scale per group. The attention kernels read through a **gather step** (`kv_gather_q8_step`)
that dequantizes selected cells into FP16 scratch before the attention kernel runs — the attention
kernels themselves are untouched.

Hy4's MLA cache is different in three ways:

1. **Shared latent, not per-head**: all attention heads read the **same** 576-dim row. There is no
   per-head dimension to group over — the row is the latent itself.
2. **Direct cache reads**: `hy4flash_mla_attn` and `ds41_sink_attn` read `h_kv_[l]` **directly**
   (the `raw`/`comp` parameters ARE the cache pointer). There is no gather step to intercept.
3. **RoPE tail**: the last 64 dims are RoPE-rotated at store time. They are position-dependent
   cos/sin-scaled values, not content activations.

## 2. Proposed Quantization Scheme

### 2.1 Scheme: Group-64 INT8 Codes + FP16 Scales (per 576-dim row)

Following the engine's established `kv_q8.hpp` pattern:

```
scale[g] = fp16(max|x[group g]| / 127)     // one FP16 scale per 64 values
code[i]  = clamp(rint(x[i] / scale[i/64]), -127, 127)
x'[i]    = code[i] * scale[i/64]            // dequantized value
```

| Parameter | Value |
|---|---|
| Group size | 64 values (matches `KV_Q8_GROUP` / `kNcKvQ8Group`) |
| Groups per row | 576 / 64 = **9 groups** |
| Codes per row | 576 × int8 = **576 B** |
| Scales per row | 9 × FP16 = **18 B** |
| **Total per row** | **594 B** (vs 2,304 B FP32) |
| **Savings** | **74.2%** |

### 2.2 RoPE Tail Treatment

The 64 RoPE dims (dims 512..575) are position-dependent. Two options:

| Option | Description | Precision risk |
|---|---|---|
| **A — Quantize uniformly** | All 576 dims in the same group-64 scheme | RoPE phase information lossy at int8; cos/sin values near zero quantize poorly |
| **B — Split treatment** (recommended) | Dims 0..511 (content) in group-64 int8; dims 512..575 (RoPE) stored as **FP16** | RoPE kept at FP16 precision; content still 8× smaller |

**Recommendation: Option B.** The RoPE tail is only 64 dims (11% of the row). Keeping it FP16
costs 128 B/row extra but avoids phase degradation that would compound over long contexts.

With Option B:
| Component | Bytes/row |
|---|---:|
| Content codes (512 dims) | 512 B |
| Content scales (8 groups) | 16 B |
| RoPE tail (64 dims FP16) | 128 B |
| **Total** | **656 B** (vs 2,304 B FP32) |
| **Savings** | **71.5%** |

### 2.3 Indexer Cache

The indexer cache (`h_icache_`, 128-dim keys + gates) is **separate** from the MLA latent cache.
Recommendation: **keep the indexer in FP32 initially**. It is 1,024 B/token/layer vs the MLA
cache's 2,304 B — quantizing it saves less and the indexer's top-k selection is sensitive to
score precision. A follow-up could quantize indexer keys to FP16 (halving to 512 B) with lower risk.

### 2.4 Memory Savings at Scale

| Context | FP32 MLA (per layer) | INT8 MLA (Option B) | Savings |
|---|---:|---:|---:|
| 32K | 73.7 MB | 21.0 MB | 52.7 MB |
| 128K | 294.9 MB | 84.0 MB | 210.9 MB |
| 1M (native max) | 2.30 GB | 656 MB | 1.65 GB |

Across 42 layers at 128K: **~8.9 GB saved** (FP32: 12.4 GB → INT8: 3.5 GB).

## 3. Kernel Changes Required

### 3.1 Store Path (FP32 → INT8 write)

| Kernel | File | Change |
|---|---|---|
| `hy4flash_kv_store` | `hy4flash.cpp` | New `hy4flash_kv_store_q8` variant: after `kv_finish` + RoPE, quantize content dims to int8 codes + FP16 scales, write RoPE tail as FP16 |
| `ds41_ring_store` | `ds41.cpp` | New `_q8` variant for SWA ring buffer stores |

### 3.2 Attention Path (INT8 read + dequantize-on-the-fly)

Since `hy4flash_mla_attn` reads the cache directly, the attention kernels need int8 variants
that dequantize during the dot product:

| Kernel | File | Change |
|---|---|---|
| `hy4flash_mla_attn` | `hy4flash.cpp` | New `hy4flash_mla_attn_q8`: read int8 codes + FP16 scales, dequantize inline during Q·K and softmax(V) products |
| `ds41_sink_attn` | `ds41.cpp` | New `ds41_sink_attn_q8` variant |
| `hy4flash_attn_xmx` | `hy4flash_attn_xmx.cpp` | New `_q8` XMX variant (dequantize to FP16 tiles before XMX) |
| `ds41_attn_xmx` | `ds41_attn_xmx.cpp` | New `_q8` XMX variant |

### 3.3 DFly Drafter Path

| Kernel | File | Change |
|---|---|---|
| `hy4flash_gather_rows` | `hy4flash.cpp` | New `_q8` variant: dequantize during gather for DFly target KV sharing |
| `hy4flash_copy_f32` | `hy4flash.cpp` | New dequantize-copy variant for DFly context construction |

### 3.4 Indexer Path (if quantized in follow-up)

| Kernel | File | Change |
|---|---|---|
| `hy4flash_rows_store2` | `hy4flash.cpp` | FP16 store variant |
| `hy4flash_idx_pool` | `hy4flash.cpp` | FP16 read variant |
| `hy4flash_idx_scores` | `hy4flash.cpp` | FP16 read variant |

## 4. Non-Kernel Changes

### 4.1 Cache Allocation (`plain_hy4flash.cpp:897`)

```cpp
// Current FP32:
dalloc(h_kv_[l], (b.swa ? h_ring_ : cells) * KW)                    // 4 B/elem

// INT8 (Option B):
//   codes:  (b.swa ? h_ring_ : cells) * 512  int8
//   scales: (b.swa ? h_ring_ : cells) * 8    uint16 (FP16)
//   rope:   (b.swa ? h_ring_ : cells) * 64   uint16 (FP16)
```

New member pointers needed: `h_kv_q8_[l]` (int8 codes), `h_kv_scales_[l]` (FP16 scales),
`h_kv_rope_[l]` (FP16 RoPE tail). The existing `h_kv_[l]` FP32 pointers are used when
`--kv int8` is off.

### 4.2 Snapshot/Save-Restore (`plain_hy4flash.cpp:1033-1078`)

Byte counts change from `(tokens * KW) * 4` to the int8 layout sizes. The snapshot format
needs a version bump or a format flag to distinguish FP32 from INT8 caches. Conversation
snapshot compatibility: old FP32 snapshots must be refused (or converted) when loading
with `--kv int8`.

### 4.3 DFly Drafter (`plain_hy4flash.cpp:560-568`)

The DFly drafter reads target KV cells directly as `const float*`. With int8, the gather
and copy operations need dequantizing variants. The drafter's `kv_cells` pointer type
changes based on `opt_.kv_int8`.

### 4.4 Memory Fit Accounting (`xeway`)

The `kv_token` catalog entry (currently 41,500 B/tok) needs an int8 variant. The `xeway`
fit computation must use the reduced per-token cost when `--kv int8` is selected.

### 4.5 CLI and Config

- Remove the rejection at `plain_hy4flash.cpp:651`
- `xeway` `write_plain_native_config` gains a `--kv int8` option
- Config template gains a KV format selector

## 5. Implementation Phases

### Phase 2a — Design review (this document) — DONE
- [x] Quantization scheme: Option B (content group-64 int8 + FP16 scales, RoPE tail FP16)
- [x] Indexer decision: stays FP32 initially

### Phase 2b — Store path + allocation — DONE (source)
- [x] `hy4flash_kv_store_q8` kernel + header declaration (`hy4flash.hpp` / `hy4flash.cpp`)
- [x] `hy4flash_kv_dequant_q8` + `hy4flash_gather_rows_q8` helpers
- [x] Cache allocation changes in `load_hy4flash` (`h_kv_q8_codes_`/`h_kv_q8_scales_`/`h_kv_q8_rope_`)
- [x] Python unit test: quantization math roundtrip (`test_kv_int8_quantization_math`)
- [x] C++ GPU parity test: `hy4kv_q8_parity.cpp` (registered in CMakeLists.txt)

### Phase 2c — Attention path — DONE (source)
- [x] `hy4flash_mla_attn_q8` kernel (inline dequantization, same split-k structure as FP32)
- [x] `ds41_sink_attn_q8` kernel (reference attention path)
- [x] Decode call sites updated (`plain_hy4flash.cpp`)
- [x] Prompt call sites updated (`plain_prompt_hy4flash.cpp`); XMX path disabled for int8 (no XMX variant yet)
- [ ] GPU parity test: FP32 vs INT8 attention outputs (tolerance-bounded) — pending engine build

### Phase 2d — DFly + snapshot + integration — DONE (source)
- [x] DFly gather/dequantize variants (`hy4flash_gather_rows_q8`, `hy4flash_kv_dequant_q8`)
- [x] Snapshot format update (`hy4flash_parts`, `hy4flash_recurrent_parts`, `reset_hy4flash`)
- [x] Rejection removed at `plain_hy4flash.cpp:651`
- [x] `xeway` fit accounting (`HY4KV_INT8_TOKEN = 15500`, `kv_token_for` handles `hy_v4_flash`)
- [ ] GPU smoke test on real weights — pending engine build + GPU window

### Phase 2e — Qualification — PENDING
- [ ] Engine build with the new kernels (SYCL compile)
- [ ] `hy4kv_q8_parity` GPU run
- [ ] Quality probe (24-question) at FP32 vs INT8
- [ ] Throughput benchmark (decode + prefill)
- [ ] Context ladder (32K/128K) with INT8 KV
- [ ] Multi-card layout verification
- [ ] Documentation + catalog update

## 6. Risks and Open Questions

| Risk | Mitigation |
|---|---|
| RoPE phase degradation over long contexts | Option B keeps RoPE at FP16; validate with 128K needle tests |
| Attention kernel complexity (dequantize inline) | Pattern follows `kv_gather_q8_step`; dequant is cheap (int8→FP16 multiply) |
| DFly drafter compatibility | DFly reads target KV cells; dequantizing gather variants needed |
| Snapshot backward compatibility | Format flag + refuse old FP32 snapshots when INT8 is active |
| Quality impact on 24-question probe | Phase 2e qualification gate before any catalog promotion |
| XMX kernel complexity | XMX variants may be deferrable; scalar path first, XMX as optimization |

## 7. References

- `engine/include/strata/kernels/kv_q8.hpp` — existing group-64 INT8 KV pattern
- `engine/include/strata/kernels/hy4flash.hpp` — Hy4 kernel declarations
- `engine/src/core/plain_hy4flash.cpp` — Hy4 runner (cache allocation, attention calls)
- `engine/src/kernels/xe/hy4flash.cpp` — Hy4 kernel implementations (936 lines)
- `engine/src/kernels/xe/ds41.cpp` — shared DS41/Hy4 attention kernels (594 lines)
- `engine/src/core/nemochonk.cpp` — NemoChonk INT8 KV reference implementation
- `docs/HY41FLASH_IMPLEMENTATION.md` §3 — current code-inspection findings
