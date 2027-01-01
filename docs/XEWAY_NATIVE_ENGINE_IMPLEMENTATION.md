# XeWay native Intel engine + AutoRound artifact (Phase 2b)

> **Superseded 2026-12-30 (catalog consolidation):** the Qwen4-35B-A3B AutoRound catalog entries were merged into
> ONE entry, `qwen4-35b-autoround-native`, offering tiers **MXFP4** (default), **INT3** and **INT2**. Retired from
> the catalog: `qwen4-35b-autoround` (GGUF), `qwen4-35b-autoround-mxfp4-native`, `qwen4-35b-autoround-vllm`, and
> the INT4 default tier / INT8-planned tile. This document remains the historical implementation and
> qualification record; where it names a retired entry as a current catalog offering, the catalog in `xeway`
> and the consolidated section in `MODELS.md` are authoritative.

Updated: 2026-12-27. This replaces the vLLM-XPU sidecar as the strategic primary runtime for Intel-native
safetensors checkpoints. The sidecar remains a temporary reference/fallback until the native path passes the same
quality, tool, context, MTP, vision and throughput gates.

Status: **Qualified and promoted (2026-12-27).** Stage A Intel-only engine build profile is implemented and tested;
Stage B native AutoRound pack v1 writer, the C++ loader (Stage B2), optional Q8_0 dense (Stage B3), native MTP/vision
adapters (Stage B4) and the local catalog/config variant `qwen4-35b-autoround-native` (`XeWay Native`, Stage B5) are
implemented and GPU-qualified. The first Q4_0-repack qualification (Stage B6) failed quality (19/24 vs 21/24) and
throughput; the native **AutoRound4** W4A16 layout (`docs/AUTOROUND4_NATIVE_FORMAT.md`, Stage B7) keeps the checkpoint's
own packed words/scales and closes the gates on `xe0` (local NVMe, production untouched on `xe2/32124`). Final gates
after adding the native `XESTRATA_HC_Q8` dense path (`fullqual_hcq8/`): 131K core **20/20**, tools **40/40**, MTP
on/off parity **3/3**, vision **4/6** (known test-image ambiguity shared with the GGUF reference), fixed 24-question
probe **22/24 vs matched UD-Q4_K_XL 21/24** (deterministic greedy-24 check 20/24 vs 20/24), load 30.01 s, and
throughput **161.2 vs 148.2 tok/s c=1 (+8.8%) / 203.2 vs 189.6 tok/s c=2 (+7.2%)** with prompt cells **1.68–1.88 s
vs 1.85–1.97 s**. The earlier pre-HC_Q8 result was 150.5/189.3 tok/s (parity). The frozen release was rebuilt with the
HC_Q8 hook (`release/xeway-1.3.0-native-rc1`, engine `xestrata-engine` SHA-256
`ce7fd1a4f5dea0e58673a8e1e57a9478128451de459b8c5b5a760f06968a51bd`), the catalog points at the frozen AR4 pack, and
the public Hub artifact `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` was uploaded. Seeded serve requests run a deterministic
window/draft mode (Stage B8), so the seeded sampled probe replays; greedy seedless requests still use the cost-aware
window policy (see the AR4 doc).**


## Stage A — Intel-only engine profile

`engine/CMakeLists.txt` now has `-DXEWAY_INTEL_ONLY=ON`:

- Linux only; forces `-DSTRATA_LICENSE=free` (refuses contrib/CUDA/oneMKL);
- forces `STRATA_CUDA_ARCHS=""`, `STRATA_HIP_ARCHS=""`, `STRATA_ONEMKL=OFF`;
- defines `XEWAY_INTEL_ONLY=1` for later pruning of vendor branches.

`install.sh` passes `-DXEWAY_INTEL_ONLY=ON` to both geometry builds (normal and tensor-parallel). The profile is
checked by `tests/test_engine_intel_profile.py`. This is the first stage of cutting NVIDIA/AMD/Windows bloat; physical
deletion of the remaining vendor-only sources, docs, package scripts and tests follows after the native loader runs
so a working Intel build stays available throughout.

## Stage B — native AutoRound pack v1 (`tools/autoround_qwen4_native.py`)

`python3 tools/autoround_qwen4_native.py --model CHECKPOINT_DIR --out NATIVE_DIR` reads the AutoRound safetensors
checkpoint directly and writes a **GGUF-free runtime artifact**:

| File | Purpose |
|---|---|
| `xeway_model.json` | format/version, source pins, config summary, quant spec, per-file sizes/SHA-256, statuses |
| `model.meta` | text key/type/value metadata (same semantic keys as the GGUF `qwen4exp.*` metadata) for the engine manifest parser |
| `dense.bin` | engine-form dense tensors: BF16/F32/F16 raw16/32, Q8_0 in separated code/scale planes, or native `kNativeQ8Rows` rows with `--q8-dense` (index kind 6) |
| `index.txt` | `WeightTable` pack index v3 rows for `dense.bin` |
| `experts.bin` | native expert blobs, one `[gate \| up \| down]` blob per layer/expert: Q4_0 by default, or **AutoRound4** (`--expert-tiers tools/tier_plans/qwen4-35b-autoround-ar4.json`) keeping the checkpoint's unchanged packed words + one FP16 scale per 128 values (the promoted real pack) |
| `native_experts.txt` | xs1 native expert layout for `experts.bin` (Q4_0 type 2, or AutoRound4 type 1481834502 in the promoted pack) |
| `ple.bin` | raw PLE table (Q8_0 by default, ~21.8 GB; `--ple-format bf16` for the exact 40.96 GB BF16 rows; no GGUF wrapper) |
| `mtp-rt/` | native MTP draft runtime: `dense.bin`/`dense.txt` (26 tensors) and Q2_0 `experts.bin` (256 experts, block 40) |
| `vision.safetensors` | native Qwen3-VL vision tower: 334 tensors (BF16 linears, F32 norms/biases/embeddings) + `xeway.vision.*` metadata |
| `tokenizer/` | engine tokenizer/chat template exported from the checkpoint when present |

The writer reuses the proven HF-to-engine tensor
mapping from `tools/autoround_qwen4_pack.py` (GDN V-head order, fused projections, HC, PLE, normalization, output
head) through a `NativePackWriter` callback sink, so no GGUF tensor or metadata shard is created for the main/dense/
expert/PLE pack. Tests in `tests/test_autoround_qwen4_pack.py::NativePackBuild` verify:

- no `.gguf` files, manifest files/sizes/hashes match;
- `model.meta` matches the converter's GGUF metadata semantically (architecture, block/nextn counts, recurrent layers, PLE constants);
- dense index rows encode BF16 raw16, F32, and Q8_0 head code/scale planes with the engine's packed sizes, and
  `--q8-dense` rows encode native Q8_0 rows (kind 6) with the exact `kNativeQ8Rows` per-row qs-then-d split;
- `experts.bin` has 4 synthetic trunk layers × 256 Q4_0 blobs, contiguous offsets, and excludes the MTP expert block;
- `ple.bin` is the raw Q8_0 table (or exact BF16 with `--ple-format bf16`) built from the checkpoint PLE shards;
- native `mtp-rt/` has the 26-tensor `dense.txt`, Q8_0 linear/norm/merge layout and Q2_0 expert blob;
- native `vision.safetensors` carries the `qwen3vl_merger` metadata and tensor payload matching the GGUF mmproj.

**Real pack built 2026-12-27** at `/home/webadmin/xeway-native-auto-round-v1` from the local 62 GB checkpoint:
`experts.bin` 40 layers × 256 experts × Q4_0 = 18,119,393,280 B (matches the source expert bytes; MTP block 40
excluded); `ple.bin` is now 160,003,584 × 128 Q8_0 = 21,760,487,424 B raw (was BF16 40,960,917,504 B; BF16 backup at `/home/webadmin/xeway-native-auto-round-v1-ple-bf16.bin`); tokenizer exported; no `.gguf` file in the pack.
Built with `--no-hash` (the manifest records sizes; run with hashing enabled when freezing the final artifact). The
writer now splits Qwen4's four fused converter tensors into the engine names (`attn_qkv_gate` → `attn_qkv` +
`attn_gate`, `hc_*_down_inject` → `hc_*_down` + `hc_*_inject`, `ssm_beta_alpha` → `ssm_beta` + `ssm_alpha`) and stores
`blk.1.ple_conv1d.weight` as F16, matching `engine/tools/iq_pack.py`'s engine contract. The already-built real pack was
patched in place to the same layout: index/dense now hold **930 dense tensors** / 5,284,007,424 B (the 901 trunk
tensors match the staging reference pack and the 29 extra rows are the MTP block 40 dense tensors), and sampled dense
bytes (all split tensors, PLE conv1d/key/value, attention projections, embedding start/end) compare byte-identical to
the staging reference pack.

## Stage B2 — C++ native loader wiring

Implemented in the engine:

- `engine/include/strata/artifact/xeway_native.hpp` maps `model.meta` into `ModelSpec` (qwen4exp geometry, recurrent
  pattern, rope, SSM/indexer/HC/expert fields) and `PleConsts` (n-gram multipliers, 16 head sizes/offsets, EOS/image
  tokens) without constructing a `GgufFile`. `tests/test_xeway_meta.py` compiles and runs the mapping against a
  synthetic `model.meta`, including refusal of wrong architecture and partial PLE metadata.
- `generate.cpp` detects a native pack by `xeway_model.json` in `--pack`. When present and no GGUF `--native` shard is
  given, it reads `model.meta` for geometry/PLE constants, sets the raw PLE path to `<pack>/ple.bin` unless
  `--ple-gguf` overrides it, rejects mixing it with `--native`, and does not require `--native SHARD1` or
  `--ple-gguf`. It still requires `--spec T (T >= 2)` and `--prefill CHUNK` for the native-expert verify-window path.
- Canonical dense/head/embedding load through the existing `WeightTable` (`dense.bin` + `index.txt`) with an empty
  skip set. `embed_table` now accepts the BF16 `token_embd.weight` as ggml type 30 (`EmbedTable::type = 30`), which
  the GPU embed kernel already supports; `lm_head` quantizes its activation as Q8_0 for `act_kind = 0` weights (the
  native pack's Q8_0 head) and as Q8_K for K-quants.
- `PleTable::open_raw_bf16(path, head_dim, err, io)` opens a headerless raw BF16 table, derives rows from the file
  size, and supports both Direct (PleReader) and Mmap (MappedFile) modes plus the shared lock/pre-touch policy. The
  host test exercises both modes, row decode, batch gather and malformed-size refusal.
- Native experts load from `native_experts.txt` + `experts.bin` (xs1; Q4_0 type 2 or AutoRound4 type 1481834502) with no `--native` GGUF; the
  manifest-native path keeps the canonical PLE key/embedding/head resident and does not load `NativeEmbed`,
  `NativeDense` or `NativeHead`. `--mmap-experts` maps `experts.bin` in place as usual.

Host verification on 2026-12-27:

- qwen4 geometry build (`-DXEWAY_INTEL_ONLY=ON -DSTRATA_GEOMETRY=qwen4_35b_a3b`, host compile only, no GPU run)
  built `xestrata-engine` and `xestrata-gguf` successfully.
- `tests/test_xeway_meta.py`, `tests/test_autoround_qwen4_pack.py`, `tests/test_native_variant.py`, and the full root suite (339 tests) pass.
- Native pack fixes found during GPU bring-up: canonical S8 `output.weight` codes are unsigned with `code_bias = -128`
  (the GGUF Q8_0 signed codes shifted by +128); the index `dst_off`/pool layout uses the expanded engine form (fp16
  scales widened to f32) while `src_off` addresses the physical `dense.bin` span; and prompt-path canonical BF16
  projections convert the FP16 activation inputs (`mixed_h`/`y_h`/`attn_h`/`sh_h`) to BF16 through
  `Gemm::bf16_with_f16_act` before the BF16 GEMM. Legacy packs that also carry native GGUF dense blocks keep taking
  the native path (`use_bf16_proj` requires `native_data == nullptr && iq == nullptr`).
- Standalone host checks: `model.meta` maps to the compiled qwen4 geometry (`n_embd=2048, n_layers=40, n_expert=256,
  n_used=8, n_ff=512, n_head=16, n_kv=2, hc_lr=256`), raw BF16 `PleTable` decode/gather passes in Mmap and Direct
  modes, and `xestrata-engine` early-error paths confirm native-pack detection (missing `ple.bin`, wrong architecture
  in `model.meta`) before any GPU initialization.

## Stage B3 — INT8 (Q8_0) dense tensor support

`tools/autoround_qwen4_native.py --q8-dense` writes the same 250 native-eligible dense projections the GGUF
`NativeDense` path serves as Q8_0 plus `output.weight` as **index kind 6 (`kNativeQ8Rows`)**: each row is GGUF
Q8_0 blocks split into a contiguous qs array then a d array (n_in must be a multiple of 64). Embedding, norms/biases,
hyper-connection/router/alpha-beta/indexer projections and PLE key/value stay BF16/F32; the PLE table stays raw BF16
in `ple.bin`.

Engine wiring:

- `engine/src/core/weights.cpp` parses index kind 6, validates the native Q8_0 row size/alignment, copies the raw
  bytes into the arena, attaches `native_data` + `native_type = kNativeQ8Rows`, and allocates one shared Q8_1 scratch
  (`native_q8_1`) for the plain projection path. `engine/src/core/layer.cpp` lets native-data rows bypass canonical
  S-form plane requirements and adds a native branch in `lm_head`.
- With `native_data` attached, the existing native paths are used directly: `prefill.cpp native_proj` calls
  `Gemm::native_llm(..., kNativeQ8Rows, ...)`, `verify.cpp` dispatches `native_mmvq`/`native_mmvq_pair2`,
  `shared_expert` uses its native Q8 path, and `layer.cpp gemv_quantized` uses `native_mmvq`.

Real pack patched on 2026-12-27: `/home/webadmin/xeway-native-auto-round-v1` now has 251 native Q8_0 rows
(2,033,254,400 B), `dense.bin` **3,966,733,824 B** (down from 5,284,007,424 B; 930 rows, pool 3,966,733,824 B), with
the non-targeted rows still BF16/F32/F16. `tests/test_autoround_qwen4_pack.py` adds a synthetic `--q8-dense` check
(including the native rows layout and contiguous arena offsets).

GPU smoke on `xe0` (same flags as BF16 smoke; no `--mtp`/`--vision`):

- `What is 2+2? Answer with the number only.` -> `4<|im_end|>`; capital prompt -> `Tokyo<|im_end|>`.
- 32-token list prompt (`List the numbers from 1 to 20 separated by commas.`) produced the **same token IDs** as the
  staging GGUF-backed Q8_0 dense reference; native Q8 dense decode **87.62 tok/s** (default prefill, 538.62 tok/s
  prefill) vs the staging reference 82.93 tok/s decode / 293.82 tok/s prefill on the same prompt. Earlier BF16 native
  smoke prompts were ~27–29 tok/s decode. `STRATA_PREFILL_WOQ=1` gave 90.00 tok/s decode but only 63.70 tok/s prefill,
  so it is not recommended for this path.
- Two-token logits vs the staging GGUF reference: `corr = 0.99944`, max abs difference `0.36` (BF16 dense had
  `corr = 0.9974`, max diff `1.13`), showing the Q8_0 dense path recovers the reference quantization closely.
- These are smoke/benchmark observations, not a full quality/tool/context/concurrency qualification or release gate.
  The native engine still uses the exact GGUF `kNativeQ8Rows` arithmetic; compare against the fixed quality probes
  before catalog promotion.

GPU smoke on 2026-12-27 (Arc Pro B70, `xe0`, production Mini left running on `xe2`):

- Native pack at `/home/webadmin/xeway-native-auto-round-v1` loads with no GGUF file or `--native` shard, prefills,
  runs the verify window and generates coherent greedy output.
- Prompt `What is 2+2? Answer with the number only.` with `reasoning_effort=off` produced token IDs `19, 248046`
  (`4<|im_end|>`).
- Prompt `What is the capital of Japan? Answer with the city name only.` produced `51076, 15560, 248046`
  (`Tokyo<|im_end|>`).
- BF16-dense native pack (before Stage B3) two-token logits matched the staging GGUF-backed reference
  (`corr = 0.9974`, max abs difference `1.13`), the expected BF16-pack vs Q8_0-reference dense serving difference.
  Single-token `Hello` output matched the staging reference (`11`, `<|im_end|>`). Stage B3 Q8_dense results above
  supersede this dense serving path.

## Stage B4 — native MTP and vision adapters

**MTP (`mtp-rt/`).** `NativePackWriter._write_mtp_rt` builds the draft runtime directly from the checkpoint's block 40
tensors (no GGUF): splits `nextn.eh_proj.weight` into `fc_embedding` / `fc_hidden` Q8_0 rows, splits the fused
`hc_*_down_inject` matrices back into `input_mix_weight_down` and `block_inject_weight`, writes F32 norms and BF16
HC/router/shared-expert inputs, and decodes the converter's Q4_0 MTP expert callbacks to the engine's Q2_0 expert
blobs (`gate`/`up` interleaved codes then scales). For the real checkpoint the generated `dense.txt`, `dense.bin`
(67,713,024 B) and `experts.bin` (226,492,416 B) are **byte-identical** (same SHA-256) to the staging
`pack/mtp-rt/` reference. `NativeHead::attach` lets the draft layer borrow the pack's resident Q8_0 `output.weight`
rows (data + `native_type`, allocating only Q8_1 scratch), and `generate.cpp` attaches the manifest-native head when
`--mtp` is enabled.

GPU smoke on `xe0`: `--mtp /home/webadmin/xeway-native-auto-round-v1/mtp-rt` loads the draft layer (302 MiB VRAM,
0.16 s), attaches the native head (2048 × 248320, 540,344,320 B), and generates the same first two greedy tokens
(`4<|im_end|>`) as the no-MTP run. Raw 32-token continuation decode was 97.97 tok/s with MTP (24 rounds, 8/13 drafts
accepted, 0.615) vs 88.72 tok/s without MTP on the same prompt; the continuation beyond the EOS token is not
bit-identical after ~7 tokens (verify-window batching), which the full qualification parity gate must check.

**Q4_0 draft experts (2026-12-27).** `tools/autoround_qwen4_native.py --mtp-experts q4_0` now writes Q4_0 draft expert
blobs (`mtp-rt/format.txt = q4_0`, `experts.bin` 452,984,832 B; Q2_0 remains the default) and the engine has a matching
`moe_grouped_q4` grouped kernel. On the same 512-token bench prompts, Q4 draft experts raised c=1 draft acceptance from
42–44% to ~52–60% and improved spec4 decode from 133.7 to 140.2 tok/s (+4.9%). Spec2 with Q4 was slower at c=1
(124.3 tok/s, 174.7 c=2) than spec4 (140.2 tok/s, 175.4 c=2); spec3 sat between them at 137.7 tok/s c=1 / 174.9 c=2.
Matched UD-Q4_K_XL baseline was 142.9 tok/s c=1 and 188.9 c=2, so native is now −1.9% at c=1 and −7.1% at c=2
(quality still 19/24 vs 21/24). No upload.

**Q8_0 draft experts (2026-12-27).** `--mtp-experts q8_0` now writes Q8_0 draft expert blobs (`format.txt = q8_0`,
`experts.bin` 855,638,016 B; draft layer 901 MiB VRAM) with a matching `moe_grouped_q8` kernel. Bench with Q8 draft
experts: spec4 **145.7 tok/s c=1 / 182.1 tok/s c=2** (c=1 now **+2.0%** vs matched UD-Q4_K_XL baseline 142.9, c=2
**−3.6%** vs 188.9; +3.9%/+3.8% over the Q4-draft spec4 140.2/175.4), spec3 140.1/181.3, spec2 128.2/180.6. Spec4
remains the best setting; quality gate still fails (19/24 vs 21/24), so no upload.

**Prefill gap closed (2026-12-27).** The native config carried `STRATA_PREFILL_MMQ=0` (inherited from the Qwen4
template), forcing the FP16 prompt-expert path. Removing that override lets the engine's auto form choose the int8
prompt-expert products (below 152 rows/expert on B70 for Q4_0): native server prompt read dropped from 1913 ms to
1254 ms (vs baseline 1336 ms at the same settings; native direct prefill was already 1091 vs 1238 ms). Matched bench
with Q8 draft experts + spec4 + MMQ auto: **native 148.9 tok/s c=1 / 188.9 c=2** vs baseline **148.2 / 189.6**
(+0.5% c=1, −0.4% c=2), prefill cells 1.77–1.95 s vs 1.84–1.97 s — throughput parity within noise. The quality probe
still measures 19/24 vs 21/24, so the model remains local-only and is not uploaded.

**PLE Q8_0 (2026-12-27).** `ple.bin` was raw BF16 (40,960,917,504 B). `tools/autoround_qwen4_native.py --ple-format q8_0`
(now the default; `bf16` keeps the exact table) writes Q8_0 blocks per 128-value row; `PleTable::open_raw` selects the
raw quantized format from `qwen4exp.ple.format` in `model.meta`. The real pack is now 21,760,487,424 B (saves 19.2 GB;
catalog download 64.3 -> 45.7 GB), backup at `/home/webadmin/xeway-native-auto-round-v1-ple-bf16.bin`. Direct engine
smoke with `--ple-io direct` reports `PLE table format Q8_0` and still returns `4<|im_end|>`.

**Native AutoRound W4A16 group-128 (`AutoRound4`, 2026-12-27).** XeWay's own expert type
`kNativeAutoRound4 = 0x58530006` keeps the checkpoint's packed AutoRound words and one FP16 scale per 128 values
(66-byte block, 4.125 bpw, no Q4_0 repack).  `tools/tier_plans/qwen4-35b-autoround-ar4.json` builds it directly from
the AutoRound checkpoint; `tools/autoround_qwen4_native.py` wrote the real pack
`/home/webadmin/xeway-native-auto-round-ar4-v1` (experts **16,609,443,840 B**, **1,509,949,440 B / 8.33%** smaller
than the same weights as Q4_0; Q8_0 dense/PLE/draft, 41 GB total).  Engine paths: GPU `Split`/`Fmt` grouped decode,
`Dec` MMQ int8 prompt products, `dq_autoround4` FP16 fallback, CPU rows/row-dequant in `native_expert.cpp`, type
parsing/geometry in `native_expert_layout`/`native_fmt`, and a `native_expert_parity --ar4` parity test.  Direct
build and frozen-release (`10b0910074d11ed99b04e564ceba078830c9142c16eb26f840e0f59bd4ad3196`) smokes both match the
Q4_0 pack output (`4<|im_end|>`).  Matched at 32K/MTP spec3 one card: AR4 **145.0 tok/s c=1, 237.1 tok/s c=4**
(vs same-config Q4_0 repack 149.3/238.2; c=1 −2.9%, c=4 −0.5%).  Matched vLLM-XPU sidecar A/B on the same card,
storage, 32K context and MTP-enabled settings: native AR4 **145.0 c=1 / 237.1 c=4** vs vLLM-XPU **96.7 c=1 /
242.6 c=4** (native +50.0% at c=1, −2.3% at c=4; vLLM cold first rep excluded by median; 5.4K prompt cells
1.54–1.87 s native vs 4.26–8.88 s vLLM).  Full details and commands: `docs/AUTOROUND4_NATIVE_FORMAT.md` and
`ar4-qual-20261227/`.  The AR4 pack was subsequently frozen, catalog-promoted and uploaded — see Stage B7 below.

**Tiered experts (2026-12-27).** `tools/autoround_qwen4_native.py` now accepts `--expert-tiers PLAN.json` and
`--tier-model DIR`: `Q4_0` roles stay the exact AutoRound INT4 re-encode, while higher tiers (`Q5_0`, `Q6_K`,
`Q8_0`) are quantized from a BF16/F16/F32 or blockwise F8_E4M3 safetensors source.  `native_experts.txt` writes
per-layer `gu_type`/`d_type` (xs1) and automatically switches to xs3 (`gate,up` pair) when gate and up differ; the
manifest records format bytes/roles and the plan SHA-256.  The first plan,
`tools/tier_plans/qwen4-35b-autoround-tiered.json`, mirrors the baseline Q4_K/Q5_K/Q6_K layer/role map with native
Q4_0/Q5_0/Q6_K.  The repeatable method, source rule, plan schema and porting checklist are in
`docs/NATIVE_TIERED_EXPERTS.md`; unit tests cover Q5_0/Q6_K roundtrips, FP8 scale decode, xs1/xs3 tiered packs and
plan validation.  A real tiered candidate is built at `/home/webadmin/xeway-native-auto-round-tiered-v1`:
21,390,950,400 B of experts (Q4_0 7.25 GB / Q5_0 8.86 GB / Q6_K 5.28 GB; same total as UD-Q4_K_XL's expert map),
48.95 GB pack with Q8_0 PLE, Q8_0 dense and Q8_0 draft.  Direct `xe0` GPU smoke with `--pack` only loads the
tiered layouts (gate/up type 2 down 14, gate/up type 6 down 14), logs `PLE table format Q8_0`, and answers
`What is 2+2?` with `4<|im_end|>`.  Fixed 24-question probe: **20/24** (greedy 10/12, sampled 10/12) vs prior
uniform native 19/24 (10/12 + 9/12) and matched `UD-Q4_K_XL` 21/24 (10/12 + 11/12); tiered fixes `s11` and still
misses `s10` plus the shared `q9`/`q10`/`s9`.  Quality gate still fails by one sampled question; matched bench is
matched bench is **140.0 tok/s c=1 / 175.3 c=2** (vs uniform native 148.9 / 188.9 and baseline 148.2 / 189.6;
−6.0%/−7.2% vs uniform, prefill 1.77–2.12 s vs baseline 1.98–2.11 s).  Quality and throughput gates both still
fail, so the tiered candidate is local-only.

**Vision (`vision.safetensors`).** `NativePackWriter._write_vision` writes the Qwen3-VL tower as a standard
safetensors file with the config in `__metadata__` (`xeway.vision.projector_type=qwen3vl_merger`, block count,
embedding/FFN/projection dims, patch/merge/temporal geometry, norm epsilon). All 334 tensor payloads match the
staging GGUF `mmproj-BF16.gguf` byte-for-byte (dtypes F32 norms/biases/position/patch frames, BF16 attention/MLP/
merger linears; standard `[out, in]` safetensors shapes). `Vision::read` probes safetensors files and dispatches to
`Vision::read_safetensors`, which maps the file and calls `build_qwen3vl_vit` (same `Vision` structs as the GGUF
path, so GPU staging, CPU mode and dynamic vision loan all work without a GGUF reader).

GPU tests on `xe0`:

- `--vision --vision-mmproj /home/webadmin/xeway-native-auto-round-v1/vision.safetensors --serve` stages the encoder
  in host RAM: **0.83 GiB weights, 0 MiB idle VRAM, 1.8 s**, `vision_dynamic=1` in the INFO line.
- `ENC docs/images/xeway-logo.png` with the native safetensors and with the staging GGUF mmproj both return
  `ENC OK 660 30 22 2048`; the SVE output files are **byte-identical** (5,406,740 B, max abs diff 0.0, SHA-256
  `cb52a8dc60835bb3…`).

## Stage B5 — XeWay catalog/config integration

`xeway` adds the local-only catalog variant `qwen4-35b-autoround-native` (`kind: native`, `local_kind: native-pack`,
`author`/model label **XeWay Native**, title `Qwen4-35B-A3B XeWay Native`, `geometry: qwen4_35b_a3b`,
`tier: INT4`, `dir: intel-Qwen4-35B-A3B-W4A16-AutoRound-native`) and reads a self-contained pack directory
(`xeway_model.json`, `dense.bin`, `experts.bin`, `ple.bin`, `mtp-rt/`, `vision.safetensors`, `tokenizer/`) from
`MODELS_DIR/<dir>`:

- the quants pane lists the AutoRound quant plan **INT8, INT4, INT3, INT2** in one XeWay Native entry; INT4/INT3/INT2
  download complete prebuilt public staged packs (Qwen4 INT4/INT3/INT2 and Qwen3.8 INT4/INT3/INT2 are wired), while
  INT8 stays planned.  INT3/INT2 tiers are derived by the native writer from the same checkpoint's own AutoRound INT4
  experts (2026-12-28); full quality/speed gates for the new tiers stay open;

- catalog sizes and install checks come from the manifest's file list (sizes, dense/expert resident bytes, PLE bytes);
- `model_need` uses the pack's `dense.pool_bytes + experts.bytes` as resident and the PLE table as the non-resident
  table; `model_layers` reads `config.num_hidden_layers` from the manifest;
- `write_native_config` writes a Qwen4 config with `--pack <dir>`, `--mtp <dir>/mtp-rt`, `--spec 4`, `--ple-io direct`,
  a uniform expert profile, the pack tokenizer copied beside the config, and a `vision` section with
  `"mode": "dynamic", "mmproj": <dir>/vision.safetensors` (the server adds `--vision-mmproj` at launch, and
  `vision off/images` toggles keep working); it never emits `--native` or `--ple-gguf`;
- `tests/test_native_variant.py` covers catalog fields, missing/ready pack detection, resident/download memory,
  native config generation, and vision toggle reattachment. The full root suite is **339 tests OK**.

The promoted real pack is `/home/webadmin/xeway-native-auto-round-ar4-v1` (frozen, 44,172,790,344 B), linked at
`~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-AutoRound-native`; the older Q4_0 repack
`/home/webadmin/xeway-native-auto-round-v1` remains as a comparison artifact. `xeway sizes qwen4-35b-autoround-native`
reports `INT4 44.2 GB needs 19.2 GiB all in VRAM 256K x1 local files ready`, and `xeway get qwen4-35b-autoround-native
INT4` wrote the promoted `--pack`-only config (spec 4, native MTP, dynamic vision).

Partial server-stack qualification on `xe0` (2026-12-27, build `build/engine-qwen4-verify/xestrata-engine`, XeWay
1.3.0 server, dynamic vision, MTP `--mtp mtp-rt --spec 4`, local pack read through `--pack` only; production Mini
untouched on `xe2/32124`; evidence in `/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway/native-qual-20261227/`):

- load 18.0 s; `qual.py basic --ladder 8000,32000` **8/8 PASS** (short text `391` 2/2, SSE stream, tool call, JSON
  schema, 8K and 32K needles exact);
- `qual.py tools` **40/40 PASS**;
- `qual.py vision` **4/6 PASS**: server health/status, multi-image red+blue, and video frames (`red rectangle`) pass;
  the single-image and image+text checks answered `white` for the scenario's 448×448 red-rectangle-on-white PNG, while
  a solid red PNG returns `red`; no native-vision encoding difference (the engine and GGUF SVE bytes are identical);
- single-arm throughput sample: 99.55 tok/s at c=1, 153.96 tok/s aggregate at c=2 (not a matched A/B, no speed claim).

Still open: 131K context/cache-reuse/concurrency 2×96K and 4×24K, fixed 24-question quality probe, matched throughput
A/B, and packaging this engine into a frozen release.

## Stage B6 — full qualification and frozen release (2026-12-27, initial Q4_0-repack gate NOT passed; superseded by B7)

Full single-card (`xe0`, `0000:03:00.0`) qualification ran through the XeWay 1.3.0 server stack with the candidate
engine build (`build/engine-qwen4-verify/xestrata-engine`, SHA-256
`10b0910074d11ed99b04e564ceba078830c9142c16eb26f840e0f59bd4ad3196`, `xe0.2.23-3` free mode), dynamic vision,
`--mtp mtp-rt --spec 4 --draft mtp`, `--max-context 131072 --kv int8 --kv-resident 0 --mmap-experts
--resident-budget-gib 10 --ple-io direct`, with production untouched on `xe2/32124`. Evidence:
`/home/webadmin/model-staging/autoround/qwen4-35b-w4a16-xeway/full-qual-20261227/`.

| Gate | Native XeWay INT4 | Matched UD-Q4_K_XL baseline (same engine/build/flags) | Result |
|---|---:|---:|---|
| Load | 20.01 s | 28.02 s | pass |
| 131K core (`qual.py core`, ladder 8K/32K/120K) | **20/20 PASS** (needles exact at 7,928/31,448/117,688; 120K cache reuse 34.38 s → 0.16 s, 117,698 cached; 2×96K 55.98 s; 4×24K 29.91 s; over-limit 400; cancel/recovery) | not rerun (previously qualified) | pass |
| Tools 40 | **40/40 PASS** | **40/40 PASS** | pass |
| Vision (`qual.py vision`) | **4/6** (multi-image + video pass; ambiguous red-rectangle-on-white PNG answered `white`; solid red returns `red`; no encoding difference) | — | partial (known test-image ambiguity) |
| Fixed 24-question probe | **19/24** (greedy 10/12, sampled 9/12; failures q9, q10, s9, s10, s11) | **21/24** (greedy 10/12, sampled 11/12; q9, q10, s9) | **FAIL** (below baseline and below prior AutoRound GGUF 21/24) |
| Decode c=1 median | **133.7 tok/s** (142.4 per chat) | **142.9 tok/s** (152.3 per chat) | **FAIL** (−6.4%) |
| Decode c=2 aggregate median | **175.1 tok/s** (95.1 per chat) | **188.9 tok/s** (101.0 per chat) | **FAIL** (−7.3%) |
| Prefill 5.4K prompt | ~2,800 tok/s (2.5–2.7 s cells) | ~3,800 tok/s (2.0–2.1 s cells) | slower (~−26%) |
| MTP parity | **3/3 PASS** (`4`, `Tokyo`, `XEWAY-NATIVE-PARITY`) | — | pass |
| MTP vs no-MTP (native) | **133.7 vs 92.9 tok/s c=1 (+43.9%)**, **175.1 vs 135.5 c=2 (+29.2%)** | — | MTP clearly net-positive |

Draft acceptance on the long c=1 write prompts was 42–44% (baseline 49–50% in the same matched run), while the c=2
batch engine logs showed 73–74% accepted; the no-MTP comparison confirms the drafter is worth keeping despite the
c=1 acceptance percentage. The model still does not pass the quality or matched-throughput gates, so it stays local
and is not uploaded or advertised as qualified.

**Frozen release:** `release/xeway-1.3.0-native-rc1` (869 MB, geometry `qwen4_35b_a3b`, engine SHA-256
`10b0910074d11ed99b04e564ceba078830c9142c16eb26f840e0f59bd4ad3196`, features `shared-pass mixed-experts nemochonk
nemochonk-vision glimmer glimmer-dflash`; `sha256sum -c MANIFEST.sha256` **544/544 OK**). The frozen engine direct
smoke returned `4<|im_end|>` and the frozen release server stack loaded in 20.0 s, answered math `4` and solid-red
vision `red`. The release is a single-shape (qwen4) build under the worktree and was verified; it is not yet installed
into the main checkout.

**HF upload:** withheld. `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` was not created and nothing was pushed because the gates did
not check out.

## Stage B7 — AutoRound4 qualification, promotion and Hub upload (2026-12-27)

The native `AutoRound4` expert format (`kNativeAutoRound4 = 0x58530006`, 66 B per 128 values = 4.125 bpw) was
implemented in the writer/engine and qualified as the promoted INT4 pack; full layout, evidence and tables are in
[`docs/AUTOROUND4_NATIVE_FORMAT.md`](AUTOROUND4_NATIVE_FORMAT.md).

- **Pack:** `/home/webadmin/xeway-native-auto-round-ar4-v1`, frozen with per-file SHA-256 in `xeway_model.json`
  (manifest SHA-256 `a7e18ef5125b7130bb59305fb4e591d199ba32cc8373565220ccc17ef7fb1789`); 16 expert bytes reduced from
  18,119,393,280 B (Q4_0 repack) to **16,609,443,840 B** (1,509,949,440 B / 8.33% smaller).
- **Qualification (`xe0`, local NVMe, 131K, spec 4):** load 30.02 s; 131K core **20/20**; tools **40/40**; MTP
  parity **3/3**; vision **4/6** (known red-rectangle-on-white ambiguity, identical encoding to GGUF reference);
  throughput **150.5/189.3 tok/s c=1/c=2** vs matched UD-Q4_K_XL **148.2/189.6**; prompt cells 1.66–1.89 s vs
  1.85–1.97 s; deterministic greedy quality **20/24 vs 20/24** (shared failures q9/q10; AR4 misses s9/s10, baseline
  misses s9/s11). After the Stage B8 deterministic seeded-request mode, the fixed probe (`qual_det_final/`) scored
  **22/24** (greedy 11/12 + sampled 11/12; only q9/s9 fail) vs baseline 21/24; deterministic greedy-24 remains
  20/24 vs 20/24. Evidence: `ar4-qual-20261227/` (fullqual + `qual_det_final/` + `greedy_quality_20261227/`).
- **Release:** interim `release/xeway-1.3.0-native-rc1` build (engine SHA-256 `61bce113…`) was superseded by the
  final HC_Q8 rebuild below (engine `ce7fd1a4…`, MANIFEST 544/544 OK `0b28c7a3…`, smoke `release_smoke_hcq8/`
  returned `4`).
- **Catalog:** `qwen4-35b-autoround-native` points at the frozen AR4 pack; `xeway sizes` shows `INT4 44.2 GB needs
  19.2 GiB ... 256K x1 local files ready`, and `xeway get ... INT4` generated the config without stale
  `STRATA_PREFILL_MMQ=0`.
- **Hub:** public model repository `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` with the frozen pack files, `README.md` and
  `LICENSE`.
- **vLLM-XPU sidecar:** catalog `--gpu-memory-utilization` raised to 0.92 (one 32 GB card needs it for KV); matched
  A/B and docs updated in `docs/VLLM_XPU_SIDECAR_IMPLEMENTATION.md` and `MODELS.md`.

## Stage B8 — seeded determinism, two-card native layouts, Stage A prune slice (2026-12-27)

**Deterministic seeded requests.**  The temperature-1 sampled quality probe was not bit-reproducible because the
default `--spec-window auto` cost-aware rule and prompt-lookup drafts pick window sizes from measured round times
(`draft_policy.hpp` documented that a run needing identical answers had to pass `--spec-window min-p --spec-min-p 0
--suffix-draft 0`).  The serve loop now applies that deterministic mode automatically to every request with an
explicit sampling seed (`seed=N`): fixed full MTP verify windows (`req_minp_rule=true`, `req_spec_min_p=0`),
suffix/lookup/copy-edit/ngram drafts off for the request, and Gumbel auto forced off.  Verified on the AR4 pack:
three sequential identical `s10` requests (`temperature=1`, `top_p=0.95`, `top_k=20`, `seed=11`) returned the
same 19,525-token response (SHA-256 `f6860ee7f3426fdc…`, answer 13358), whereas before the change the same requests
returned 1430, 3358 and 20627.  A fresh quality probe on the rebuilt engine (`qual_det_final/`, 937.8 s) scored
**22/24** (greedy 11/12 + sampled 11/12; only q9/s9 fail) vs baseline 21/24; the deterministic greedy-24 check
remains 20/24 vs 20/24.  `engine/src/program/generate.cpp`, `engine/include/strata/spec/draft_policy.hpp`.

**Native pack on multiple cards.**  Layer-split MTP failed on the second stage with `mtp: the draft layer needs the
native head (--native)` because only the single-GPU native-pack branch attached `output.weight` as a `NativeHead`.
The last layer-split stage now attaches the pack's native `output.weight` (same attach path as one card), so
`--layer-split 20 --split-device 1` with MTP works on two B70s: load 32.02 s, `2+2` -> `4`.  Two single-card replicas
of the same pack on `xe0` and `xe1` also loaded (54.02 s concurrent) and each answered `4`.  Evidence:
`ar4-qual-20261227/multicard/result.json`.  Helper-card layout remains not offered (`no_helper`); tensor parallel was
added in Stage B10 below.

**Stage A prune slice.**  Removed the NVIDIA CUTLASS int8 kernel/module block
(`src/kernels/cuda/i8_gemm_cutlass.{cu,hpp}`, CMake FetchContent/object rules), the AMD HIP/comfy-kitchen module
(`src/kernels/hip/`, `third_party/main/comfy-kitchen/`, `third_party/main/cutlass/`,
`third_party/main/rocm-device-libs/`, `cmake/StrataEmbed.cmake`, `HIP_KITCHEN`/`CUTLASS` CMake blocks and
packaging/notice entries).  Also reduced `src/core/hip_arena.cpp` (838 -> 34 lines) and
`src/kernels/xe/cublaslt_gemm.cpp` (580 -> 28 lines) to the no-op coherent-host/USM and false stubs the shared callers
need on Intel.  A fresh CMake configure with the `XEWAY_INTEL_ONLY` profile succeeds.  Stage A remainder (2026-12-27):
removed the cuDNN-Frontend and AOTriton CMake build blocks, `third_party/main/{cudnn-frontend,aotriton}` license
trees, the Windows cross-toolchain and packaging scripts (`cmake/toolchain-windows-msvc.cmake`,
`tools/package/{windows.sh,windows_bundle.py,win_rocm.sh,obs/rocm7_stubs_build.py}`, `tools/xemaya/win_build.sh`),
the Windows branch of `tools/package/build.sh` and the vendor notice rows; CMake reconfigure with
`XEWAY_INTEL_ONLY=ON` succeeds and `tests/test_engine_intel_profile.py` asserts the removals.  Inherited vendor prose
in upstream engine docs and `setup.py` paths remain incidental upstream code, not XeWay support.

## Stage B9 — AutoRound INT8/INT3/INT2 expert tiers (2026-12-27)

Implemented the remaining AutoRound expert tiers as `AutoRound8` (0x58530007, 130 B/128, 8.125 bpw, signed int8 +
fp16 scale), `AutoRound3` (0x58530008, 52 B/128, 3.25 bpw, affine 3-bit + fp16 scale/bias) and `AutoRound2`
(0x58530009, 36 B/128, 2.25 bpw, affine 2-bit + fp16 scale/bias) in
`engine/include/strata/kernels/autoround_tiers.hpp`, `iq_kernels.cpp` (`Split`/`dq`/dispatch/layout),
`iq_mmq_kernels.hpp`/`iq_mmq.cpp` (`Dec` + min/bias term `has_min`), CPU `native_expert.cpp`, parity test
(`native_expert_parity --ar8/--ar3/--ar2`) and CTest entries.  Writer support (quantizers, `EXPERT_FORMATS`,
tier plans `qwen4-35b-autoround-{int8,int3,int2}.json`), writer preflight, and `--reuse-pack` (symlink shared
dense/PLE/vision/MTP/tokenizer files) were added with unit tests.

Parity on the final build (`native_expert_parity --ar8/--ar3/--ar2`, 2048×512 synthetic expert, CPU vs GPU vs float):
all **0 failures**, CPU/GPU relative error ~1e-2.  Real packs built from the local FP8 base tier source (not an
AutoRound-calibrated checkpoint) at `xeway-native-auto-round-ar{8,3,2}-v1`: experts 32,715,571,200 B (INT8),
13,086,228,480 B (INT3), 9,059,696,640 B (INT2); manifests `d66f513f…`, `cafdc9ec…`, `a14e3971…`; GPU smoke on
`xe0`: INT8 `4`/`Tokyo`, INT3 `4`/`Tokyo`, INT2 `2` (wrong)/verbose `Tokyo` (quality degraded, no quality gate).
Frozen release rebuilt then (engine `61bce113…`, MANIFEST 544/544 OK `d011da77…`; later rebuilt with the HC_Q8 hook
to final engine `ce7fd1a4…`, MANIFEST `0b28c7a3…`).  On 2026-12-28 INT3/INT2 were rebuilt from Qwen4's own
AutoRound compressed-tensors checkpoint (not FP8) and staged publicly at `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3`
(rev `ebbc2d03…`) and `…-INT2` (rev `ed71770a…`), wired as prebuilt tiles; INT4 is staged at
`XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` (rev `64a617d1…`).  Qwen3.8-Flash-Next native INT4/INT3/INT2 is staged at
`XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4/INT3/INT2` (see [`QWEN38_AUTOROUND_NATIVE.md`](QWEN38_AUTOROUND_NATIVE.md)).
Full quality/speed gates for the new tiers remain open.

## Why native was only at parity with UD-Q4_K_XL (2026-12-27 ablation)

The native pack path missed `XESTRATA_HC_Q8`: the GGUF `NativeDense` path converts the hyper-connection
down/up projections from BF16 to Q8_0 copies (`NativeDense::load` + `XESTRATA_HC_Q8`), while a native pack's
canonical BF16 HC rows skipped that path (`hc_side_on` required non-empty `native_dense_gguf`).  The lost saving is
large: disconnecting it on the baseline (`XESTRATA_HC_Q8=0`) drops baseline decode from **148.2 / 189.6** to
**134.1 / 176.2 tok/s** (c=1/c=2, 131K/spec4, 3 repeats), i.e. HC_Q8 alone is worth **+10.5% / +7.6%** on baseline.
The engine now calls `native_dense.load_hc_q8_only(wt, err)` for native packs when no GGUF dense shards are present
(`engine/src/program/generate.cpp`); the native pack immediately gains **150.5 / 189.3 -> 161.8 / 204.4 tok/s**
(+7.5% / +8.0%) and is now **+9.2% / +7.8% over the baseline** at the same settings.  The hook is in the build engine
(`build/engine-qwen4-verify/xestrata-engine`, SHA-256 `691f63ba2d81f30ca7582b2c170ca5241f35ffcaa00ad0c280a7ef66169a887a`);
full gate rerun (`ar4-qual-20261227/fullqual_hcq8/`) passed: core 20/20, tools 40/40, MTP parity 3/3, vision 4/6,
quality 22/24 (q9/s9 fail), load 30.01 s, **161.2 / 203.2 tok/s c=1/c=2** (+8.8% / +7.2% vs baseline 148.2/189.6)
and prompt cells 1.68–1.88 s vs 1.85–1.97 s.  The frozen release was rebuilt with the hook (engine `ce7fd1a4…`,
MANIFEST 544/544 OK `0b28c7a3…`) and smoke-tested (`release_smoke_hcq8/`: load 32.02 s, math `4`).

Other contributors to the earlier parity:
- Both models fit all 10,240 experts in 32 GB VRAM (native 15.47 GiB, baseline 19.92 GiB); active expert bytes are
  ~0.52 GB/token (AR4) vs ~0.67 GB/token (Q4_K/Q5_K/Q6_K), only ~78 vs ~100 GB/s at 150 tok/s — far below GPU
  bandwidth. The 22% expert-byte saving buys VRAM headroom (4.7 vs 1.7 GiB free) and smaller-card fit, not latency.
- Baseline uses tuned mode-8 K-quant expert kernels; AR4's generic decode was ~2.9% slower c=1 than a Q4_0 repack of
  the same weights (145.0 vs 149.3 tok/s at 32K/spec3).
- Native used Q8_0 MTP draft experts (816 MiB) vs baseline Q2_0 (216 MiB); native at 32K/spec3 was ~3% slower
  c=1 than the same AR4 weights with Q4_0 draft/repack.  With the native Q2_0 draft at 131K/spec4, native was
  135.0/182.0 vs baseline 148.2/189.6.
- Baseline uses a native Q5_K LM head (417 MB) vs native Q8_0 head (540 MB), IQ4_NL PLE rows (smaller direct-SSD
  reads) vs raw Q8_0 PLE rows, and a 29-tensor MTP dense layout with indexer tensors vs native's 26.

Evidence: `ar4-qual-20261227/ablation_summary.json` and `ablate/{baseline_hc0,native_hcq8,native_q2mtp}/`.

## Stage B10 — native-pack tensor-parallel layout (2026-12-27)

Native packs support all five xeway layouts for Qwen4: `one`, `split`, `tensor`, `replicas`, and `helper` (the catalog's
native family no longer sets `no_helper`).

- **Half splitter:** `engine/tools/native_pack_half.py --pack SRC --out HALF0 HALF1` writes the two halved native
  packs used by the `qwen4_35b_a3b_tp2` engine: dense/index tensors cut by the same head/GDN/FFN rules as
  `tools/tp_shard.py` (rows, columns, 1-D elements; native kind-6 Q8_0 rows cut by whole 32-value blocks), every
  expert blob cut by half gate/up rows and half down columns, the native `mtp-rt/` dense tensors and Q8_0 expert
  blobs cut the same way, `model.meta` with the seven halved shape keys, a derived `xeway_model.json` (`tp.rank`,
  `tp.size`, source manifest SHA-256), and symlinks for the shared PLE/vision/tokenizer files.  No weight is
  re-quantized.  Real AR4 halves at
  `~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-AutoRound-native-tp2-r{0,1}`: each dense
  3,183,968,000 B, experts 8,304,721,920 B, MTP dense 51,558,400 B + experts 427,819,008 B (~11.95 GB per half).
- **xeway:** `tp_family` accepts `kind: native` native packs; `tp_halves` returns `<pack>-tp2-r0/r1` for native packs
  (no `--native`/`--tp-native`); `tp_missing` checks the half manifest + native experts/index; `make_tp_halves`
  calls the splitter with a local-disk headroom check; `layout_cfg` writes `--pack`/`--tp-pack`/`--mtp`/`--tp-mtp`/
  `--tp-device`, selects `engine/xestrata-engine-tp2`, adds `--no-prefill-borrow`, and sets `TP_ENV`
  (`XESTRATA_TP_BF16=1`, `STRATA_PREFILL_MMQ=1`, ...).  `xeway set <id> layout tensor`, the TUI, and
  `xeway halves ID` build missing halves automatically.  `layout_choices` now honors `no_helper` independently.
- **Engine:** the TP path accepts a manifest native pack without `--tp-native`, GPU 1 attaches the half pack's
  whole kind-6 `output.weight` as its `NativeHead` (enabling the split target/draft head), GPU 1 builds its own
  `NativeDense::load_hc_q8_only` Q8_0 HC copies, `FileExpertSource` only calls `set_gguf` when `--tp-native` is
  present, and the single-sync `draft_chain_submit` path is bypassed on TP in favor of peer-aware `draft()` (the dev
  chain has no TP-peer implementation; this fixed seeded fixed-window requests, which previously rejected every
  draft and timed out the drafters' exchange ring).
- **Build/release:** `build/engine-qwen4-verify-tp2` (`STRATA_GEOMETRY=qwen4_35b_a3b_tp2`) is packaged beside the
  single engine by `tools/make_release.sh ... qwen4_35b_a3b:BUILD:TP_BUILD`.  Final release
  `release/xeway-1.3.0-native-rc1`: `engine/xestrata-engine` SHA-256
  `106f9f2524275889eabc344bc5134c5381b51fbcb2be2105b4d1f60caf1291fa`, `engine/xestrata-engine-tp2` SHA-256
  `8b7facf13bb60b2243127848cfba8e819fa25e5534abe7688fda4d4d236e8340`, `MANIFEST.sha256` 544/544 OK
  (`ddaa9cf2…`), features `... tensor-parallel tensor-cache tensor-save`.  Build binaries before RPATH patch:
  single `19addb973a59d5642f616789745a5aedcedb15fffc9b72b18a4639d77a4638d7`, tp2
  `23b98e23d328c55182e4600ad0e1c0e6bfa080250161331cd8614a5898304dd1`.
- **Qualification (`ar4-qual-20261227/native_tp/full_xestrata_tpbf16/`, `xe0`+`xe1`, local NVMe, 131K, spec4,
  batch 2, xeway `TP_ENV`):** parity **3/3**, load **24.01 s** (parity mtp 32.02 s / nomtp 24.01 s), 131K core
  **20/20**, tools **40/40**, vision **4/6** (known white-field ambiguity), quality probe **21/24** (greedy 11/12 +
  sampled 10/12; failures `q9`, `s9`, `s10`) vs baseline 21/24 and single-card 22/24; deterministic greedy-24
  remains 20/24 vs 20/24.  Matched decode **188.3 tok/s c=1** (172.2–190.1) / **232.6 c=2** (230.3–238.2) vs
  single-card 161.2 / 203.2 (**+16.8% / +14.5%**) and baseline 148.2 / 189.6 (**+27.1% / +22.7%**); prompt cells
  **1.96–2.23 s** vs single 1.68–1.88 s and baseline 1.85–1.97 s.  No draft-ring wait warnings.  Tests:
  `tests/test_native_tp_halves.py` (tool split exactness + xeway layout round-trip/fit) plus the focused suite.
- **Helper card (`xe0`+`xe1`, local NVMe, `ar4-qual-20261227/native_tp/helper_smoke/result.json`):** the native pack
  runs with the AR4 helper expert tier (`--expert-cache 6000 --expert-cache-device1 3000`; load **40.02 s**, math 4
  and capital Tokyo **2/2**).  Engine log confirms `CUDA1: 3000 additional experts, 4.53 GiB` and 2,400+ helper
  expert entries per request, so `RemoteExperts` accepts AR4 via `native_expert_grouped`; the earlier refusal was a
  full-primary-cache artifact ("no unclaimed experts remain"), not missing kernel support.  xeway unit tests cover
  helper config/undo, 4/6/8-card tensor pairs and 16/24 GiB fit.
- **Still open:** measured 4/6/8-card pair runs (built by xeway's pair layout; only the 2-card pair is
  hardware-measured here), smaller-VRAM/Alchemist hardware measurement (fit is covered by unit tests), and a full
  quality gate for the tokenizer-free local tier packs.

## Stage B11 — native MXFP4 pack, TUI auto-pack and self-update (2026-12-27)

- **Native MXFP4:** `kNativeMxfp4` (`0x58530005`) writer + engine paths are documented and qualified in
  [AUTOROUND4_NATIVE_FORMAT.md](AUTOROUND4_NATIVE_FORMAT.md): MXFP4 experts regrouped from compressed-tensors
  `even_low` U8+E8M0 into `BlockX8` split_half (no requantization), MXFP8 PLE decoded into Q8_0, `dq_mxfp4`/CPU
  decode paths, parity `--mxfp4` (0 failures) and `native_expert_parity_mxfp4` CTest.
  Real pack `/home/webadmin/xeway-native-auto-round-mxfp4-v1` (44,676,106,912 B, manifest `ed658164…`), linked at
  `~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-MXFP4-AutoRound-native`; catalog variant
  `qwen4-35b-autoround-mxfp4-native` is selectable and carries a `native_pack` download source.
- **Qualification (`ar4-qual-20261227/mxfp4_qual/`, build engine `91f94cde…`, one B70 xe0, local NVMe, 131K, spec4,
  batch 2):** parity **3/3**, load **28.02 s**, core **20/20**, tools **40/40**, vision **6/6**, quality **20/24**
  (greedy 11/12 + sampled 9/12; failures q9/s9/s10/s11) vs AR4 22/24 / baseline 21/24, deterministic greedy-24
  20/24; decode **155.7 tok/s c=1 / 202.2 c=2** vs AR4 **161.2 / 203.2** and baseline **148.2 / 189.6**; prompt cells
  1.53–1.88 s.  AR4 remains the primary INT4 native pack; MXFP4 is the selectable alternative with honest trade-off.
  Frozen release `release/xeway-1.3.0-native-rc2`: engine `6c20b085…`, `xestrata-engine-tp2` `dd957faa…`,
  `MANIFEST.sha256` `32c2acb1…` 546/546 OK; frozen-release smoke loaded the MXFP4 pack in 28.02 s
  (`mxfp4_qual/release_smoke/result.json`) and answered `4` / `Tokyo`.
- **TUI/CLI auto-pack:** `xeway.get`/TUI install for native families with `native_pack` downloads the public upstream
  checkpoint (resume, SHA-256 LFS check, disk headroom), runs the bundled `tools/autoround_qwen4_native.py` with
  Q8_0 dense/PLE/MTP, validates `xeway_model.json`, and writes the native `--pack` config; AR4 and MXFP4 are wired
  (CPU/unit tests `tests/test_native_variant.py`).  The source checkpoint is kept under `MODELS_DIR` for rebuilds.
- **Self-update:** `xeway self-update [--check] [--yes]`, `xeway version --check`, and TUI `U` check GitHub Releases
  (`WelcomeToTheWeb/XeWay`), verify the release asset against `SHA256SUMS`, and run the normal installer upgrade for
  per-user Linux/WSL installs (`sh <.run> --yes --prefix HERE`; configs/presets/models/old releases stay); system
  installs download the `.deb`/`.rpm` and show the package-manager command; source checkouts are never mutated.
  Tests: `tests/test_self_update.py`.
- **Sidecar lifecycle:** real `xeway start/status/stop` qualification 13/13 (90 s clean start, tools 40/40, SSE,
  reasoning/JSON, 30K needle, over-limit 400, 4×512 237 tok/s, MTP-2 acceptance 2.69–3.00); no `/v1/status` adapter,
  vision/>32K remain sidecar-excluded; 44 GiB is admission estimate/cgroup ceiling, not pinned RAM.  See its doc.
- **Stage A remainder:** AOTriton/cuDNN CMake blocks, vendor license trees, Windows packaging scripts and notices
  removed; `XEWAY_INTEL_ONLY` configure re-verified (see Stage B8 note).

## Remaining work

1. **AutoRound quant tiers INT8/INT3/INT2:** native formats/kernels (`AutoRound8/3/2`) and local expert packs are
   built and parity-tested.  Qwen4 INT3/INT2 and Qwen3.8 INT4/INT3/INT2 are staged publicly as complete prebuilt
   packs and wired into one XeWay Native entry per family (Qwen3.8 measured 2026-12-28: basic 5/5 all tiers,
   INT4 quality 19/24 vs Unsloth UD-Q4_K_XL 20/24, decode 38.2/40.9 vs 29.6/30.5 tok/s c1/c2; see
   [`QWEN38_AUTOROUND_NATIVE.md`](QWEN38_AUTOROUND_NATIVE.md)).  INT8 stays planned; full quality/speed gates for the
   new tiers remain open.  MXFP4 native is implemented and qualified; MXFP8/FP8 remain on the sidecar path.
2. **Native-pack multi-card scaling:** tensor parallel on one two-B70 pair is qualified (Stage B10), layer split,
   two replicas and the helper-card tier are smoke-tested, and xeway exposes all five layouts.  Measured 4/6/8-card
   pair runs and Alchemist / smaller-VRAM hardware runs remain open (covered by xeway unit tests, not claimed as
   measured).
3. **vLLM-XPU sidecar GPU lifecycle/vision:** the matched A/B and real `xeway start/status/stop` lifecycle
   qualification (13/13: tools 40/40, SSE streaming, reasoning/JSON, 30K needle, over-limit refusal, concurrency,
   4×512 at 237 tok/s, MTP-2 acceptance) are done; vision/>32K remain outside the sidecar scope and `/v1/status` has
   no adapter (see its doc).
4. **Stage A physical pruning:** CUTLASS/HIP-kitchen modules, AOTriton/cuDNN CMake blocks, vendor license trees and
   Windows packaging scripts are removed and the `XEWAY_INTEL_ONLY` configure is re-verified; remaining inherited
   vendor prose/setup.py paths are incidental upstream code outside the Intel support contract.
5. **Hub distribution:** `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT4` holds the public AR4 pack and HC_Q8 model card; Qwen4
   INT3/INT2 are in `XeWay/Qwen4-35B-A3B-AutoRound-Native-INT3` (rev `ebbc2d03…`) and `…-INT2` (rev `ed71770a…`);
   Qwen3.8 INT4/INT3/INT2 are in `XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT4/INT3/INT2` (final revisions
   `92f3c3ac…`, `be01cd8e…`, `903266cb…`).  The AutoRound safetensors checkpoints remain mirrored publicly at
   `XeWay/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` (39 files, 65.9 GB) and source `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`.
   INT8 tiles stay planned.
6. **Other models / NemoChonk Nano:** Hy4-Flash and Qwen3.6-35B families are removed from the catalog.  NemoChonk
   Nano already has a dedicated XeStrata native runner and qualified GGUF catalog families; the GGUF-free native-pack
   migration pinned the base revision/72->40(+MTP) geometry, resolved local storage, and built the AutoRound-first
   pack at `/home/webadmin/.local/share/xestrata/models/intel-NemoChonk-Nano-95B-A7B-W4A16-AutoRound-native` (224
   `AutoRoundG64Rot128` GDP linears, lossless MXFP4 experts, exact BF16 elsewhere, combined MTP block 40, native
   Pixtral `vision.bin`/`vision.txt`, converted `tekken.json` tokenizer) with `tools/nemochonk_native.py`; the
   earlier lossless MXFP4 pack is archived on CIFS.  The native engine loader, direct int4 G64 MMVQ/MMQ/CPU kernels
   (H128 activation rotation; `ar64_parity` 0 failures), `--serve` text+image lifecycle, native vision reader
   (CPU/GPU/staged; output matches the qualified GGUF mmproj byte-for-byte), and the `nemochonk-autoround-native`
   catalog/TUI config writer are implemented, and the local comparator qualification (21/24 fixed quality, tools
   40/40, text/vision/120K needle, 77.8/80.2 tok/s against 80.8/82.6 different-fine-tune GGUF, exact tokenizer/vision
   parity) plus slot-mode `BDONE` draft telemetry is recorded.  See
   [NEMOCHONK_NATIVE_PACK.md](NEMOCHONK_NATIVE_PACK.md) for the evidence and remaining full-matrix/frozen-release
   items; GGUF remains the default catalog route until those are recorded.

Local-storage rule still applies to any GPU run.
