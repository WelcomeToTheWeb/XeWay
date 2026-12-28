# XPU-native throughput models — Phase 0 contract

Updated: 2026-12-25 (UTC)

Branch: `Potential-XeWay-Specific-Models`

Status: **Phase 0, evidence collection. Native load was attempted; no native runtime support is implemented or advertised, and no parity or throughput result exists.**

This is the living contract required by `docs/MODEL_IMPLEMENTATION.md`. It describes an additive XeWay path for
Intel Arc throughput work; it does not replace the existing GGUF catalog, configs, engine, or production service.
A document validator can check this contract, but it is not evidence that a model runs.

## 1. Objective and hypothesis

**Objective:** add a side-by-side XPU-native model/artifact path that can deliver **higher Intel Arc throughput at
quality parity**, while preserving every current GGUF model and runtime path.

The working hypothesis is artifact/kernel co-design: use a same-base native artifact and a XeWay reader/kernel path
that makes better use of Arc memory and compute. GGUF is an inference container, not a training format, and is not
intrinsically Nvidia-specific. The expected advantage must come from the native artifact, kernels, memory layout,
and runtime integration, not from the file extension alone.

This initiative is **not** a from-scratch “Intel training” project, not a wholesale vLLM replacement, and not a
proposal to narrow weights without a cheaper kernel. Training is a fallback only if the native artifact is faster
but cannot meet the quality gate (Arm D below).

## 2. Phase 0 boundaries and authorization

| Allowed in this phase | Deferred until separately authorized |
|---|---|
| Read-only metadata and explicitly authorized small regular-file/reference-source fetches | Base model-weight shards and any unapproved LFS/tokenizer artifacts |
| The approved 2026-12-25 native-FP8-only fetch, environment lock, and bounded load/forward-smoke window | `kernels-community/activation` or `finegrained-fp8` downloads and any further GPU attempt |
| Host-only documentation, manifest schemas, and synthetic fixtures | Engine readers, kernels, catalog entries, templates, or production configs |
| Document/contract unit tests with no GPU and no real model server | GPU benchmarks, qualification, training, or performance claims |
| Read-only `xeway status` and repository inspection | Production changes outside the approved restore-trapped window or editing the Hy4.1-Flash work |

This contract does not authorize a future GPU window, weight download, training run, engine build, or Hy4.1-Flash edit.
The separate Hy4.1-Flash worktree is explicitly out of scope. The 2026-12-25 approvals covered the small regular files
and reference source, then **native FP8 only**: exactly 33 pinned main shards plus 20 regular files, an offline
environment lock, and production-restoring load attempts. That window is complete. Base weights, excluded
tokenizer/other LFS artifacts, both missing kernel packages, further compute, and parity/throughput gates remain
unauthorized.

Any future GPU benchmark that stops production must restore it in the same script with an `EXIT` trap whose start
runs in its own `systemd-run --user --scope`, including on failure, and must then check `python3 xeway status`.
A benchmark must not leave production stopped.

## 3. Evidence baseline and the constraint on the hypothesis

### 3.1 Production snapshot (context, not a Qwen4 benchmark)

A read-only `python3 /home/webadmin/XeWay/xeway status` during this investigation reported:

- router on `:32123`, one model behind it; server pid `178179`, config
  `xeway-nemochonk-unbound-mxfp4-moe`, ready on port `33123`, xe0 + xe1, 0 requests in flight;
- release `xeway-1.3.1`, engine SHA-256
  `b5501f8f454b27ee2570fdaebf24bcab836910434538aae460ab4f77098cd02c`, engine
  `xestrata xe0.2.23-3`;
- two Arc Pro B70 32 GB cards, approximately 30.7/31.9 and 30.5/31.9 GiB VRAM used, 91.7 GiB RAM;
- native NemoChonk GGUF, `--max-context 131072`, `--layer-split 21`, `--spec 3`, vision enabled, and
  `parallel: 3` in the inspected non-secret config fields.

This is the current production context only. It is **not** a same-base Qwen4 GGUF-versus-native measurement and
must not be quoted as one.

### 3.2 Local measurement that rules out “lower bits automatically means faster”

`build/README.md` records a dated NemoChonk experiment on this machine: changing Q8_0 dense/attention weights to
Q6_K was bit-true and used 23% fewer bytes, but was slower (**80.4 against 94.5 tok/s**). The same record measures
about **380–400 GB/s** per card, **63–65%** of the **608 GB/s** datasheet peak, and states the settled rule:

> Do not narrow weights without a kernel that is cheaper a weight.

That result is machine-, model-, quant-, context-, and release-specific. It does not predict Qwen4 performance,
but it does reject lower-bit-only optimization as the leading Phase 0 hypothesis. Every candidate must show a
cheaper kernel or a better memory/schedule path, not just fewer bytes.

### 3.3 Historical numbers are not the new baseline

`MODELS.md` and `docs/QWEN4_35B_A3B_IMPLEMENTATION.md` contain prior Qwen4 measurements. They are useful for choosing
test shapes, but a new Arm A baseline must be measured again at the exact machine, artifact revision, quant,
context, release, layout, concurrency, modality, and engine hash used for Arm B. `MODELS.md` also warns that decode
varies by about **±5% between runs**; one fast run is not a win.

## 4. Candidate identity and artifact contract

### 4.1 Primary comparison

| Role | Identity | Pin / status |
|---|---|---|
| Existing baseline family | `qwen4-35b-unsloth` | Existing XeWay GGUF family; leave unchanged |
| Baseline repository | `unsloth/Qwen4-35B-A3B-GGUF` | Revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` |
| Baseline quant | `UD-Q4_K_XL` | Two main GGUF shards, MTP, and mmproj metadata pins recorded below; final auxiliary selection remains open |
| Proposed native family placeholder | `qwen4-35b-xpu-fp8` | **Contract placeholder only; not added to `xeway` or advertised** |
| Native repository | `Qwen/Qwen4-35B-A3B-FP8` | Revision `96ea0a8503cae69ab63ba4710bce595e50d2998e` |
| Same-base reference repository | `Qwen/Qwen4-35B-A3B` | Revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`; declared Transformers `5.26.0.dev0`; complete inventory and 20 verified regular-file hashes in `docs/XPU_NATIVE_REFERENCE_ARTIFACTS.json`; actual load UNKNOWN |
| Reference source candidate | `huggingface/transformers` | Commit `71365fe15f003d4a0b405d9b2587bc7b6934e279` (2026-12-08 06:03:51Z), source version `5.28.0.dev0`; 24 selected source pins in the reference manifest; checkpoint/source compatibility UNKNOWN |
| Native license | Apache License 2.0 | Native `LICENSE` begins `Apache License / Version 2.0, January 2004`; SHA-256 `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a` verified |

The native candidate was selected because its metadata declares a standard
`Qwen4MoeForConditionalGeneration` architecture and `model_type: qwen4_moe`. The native Nokeepai repository remains
an alternate, not a second implementation to start implicitly: it uses `params.json` and consolidated safetensors,
requires a custom reference-implementation decision, and its `LICENSE.md` is a modified MIT-style
“Mistral 5 Ecosystem Open-Weight License” with additional commercial conditions, not plain MIT.

### 4.2 Native config facts observed at the pinned revision

These are metadata facts, not runtime capability results:

| Field | Observed value |
|---|---|
| Architectures | `["Qwen4MoeForConditionalGeneration"]` |
| Quantization | `quant_method: fp8`, dynamic activation scheme, weight block size `[128, 128]` |
| Text context | `.text_config.max_position_embeddings = 1048576` |
| Text geometry | 40 hidden layers; 256 experts; 8 experts per token |
| Vision | `.vision_config.model_type = qwen4_moe_vision`; depth 27; hidden size 1152; patch size 16; temporal patch size 2; spatial merge size 2; out hidden size 2048 |
| Media tokens | image `248056`, video `248057`, vision start `248053`, vision end `248054` |
| MTP metadata | `.text_config.mtp.num_hidden_layers = 1`, `.text_config.mtp_num_hidden_layers = 1`, dedicated embeddings `false`; top-level `.mtp_config` and `.num_nextn_predict_layers` are null |

The MTP config fields do not prove that XeWay can load or serve the native MTP tensors. Native tensor names,
modality preprocessing, and MTP/drafter mapping remain `UNKNOWN` until inspected and tested.

### 4.2.1 Reference source and version relationship

The leading source candidate is Transformers commit `71365fe15f003d4a0b405d9b2587bc7b6934e279`, dated
2026-12-08 06:03:51Z and reporting `5.28.0.dev0`. The checkpoint declares `5.26.0.dev0`, so compatibility remains
**UNKNOWN**: the approved native load reached forward but failed on an uncached FP8 kernel, and no successful forward
or parity run exists. Current `main` at `f49b28caecaa62d8ada68f639d06aad8b2aea7b6`
reports `5.28.0.dev0` but has a different `modeling_qwen4_moe.py` SHA-256 (`9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947`
versus candidate `6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce`); it must not be substituted
silently.

The candidate source contains generic MTP implementation in `MTPCandidateGenerator`, `MtpModel`, `MtpCache`, and
`use_mtp`, plus Qwen4 conversion mappings and FP8 quantizer hooks. Source presence makes loading plausible; it does
not prove native FP8 expert/MTP tensor compatibility, XeWay support, draft acceptance, or rollback behavior. Those
runtime rows remain `UNKNOWN`.

### 4.3 Artifact inventory and pins

**Pin rule:** every offered artifact needs a source repository, immutable revision, path, byte size, role, and
SHA-256 content hash. An LFS OID can serve as the SHA-256 pin for an LFS file. A regular Hugging Face git OID is
provenance, **not** a SHA-256 content pin; regular files must be hashed as content before they are accepted.

| Artifact | Size (bytes) | Observed pin / provenance | Phase 0 state |
|---|---:|---|---|
| Baseline `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | LFS SHA-256 `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` | Pinned metadata; no download performed |
| Baseline `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | LFS SHA-256 `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | Pinned metadata; no download performed |
| Baseline `MTP/mtp-Qwen4-35B-A3B-BF16.gguf` | 3,763,559,936 | LFS SHA-256 `4e5f55ce1e550633125d821aa82f55a7f1223d7d19c57ad887f5ab453806a899` | Pinned metadata; serving mapping open |
| Baseline `mmproj-F16.gguf` | 899,283,200 | LFS SHA-256 `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` | Metadata pinned; recorded as the Arm A selection in the manifest |
| Baseline `mmproj-BF16.gguf` | 902,822,144 | LFS SHA-256 `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` | Metadata pinned; alternative selection remains open |
| Baseline `mmproj-F32.gguf` | 1,786,304,768 | LFS SHA-256 `15a5c0d161a770948e7abfc0388d77f9af93bb7b66b9507bbdc7fed592befd4a` | Metadata pinned; alternative selection remains open |
| Native 33 safetensors shards | 60,165,780,266 total | All 33 LFS SHA-256 pins are recorded in `docs/XPU_NATIVE_THROUGHPUT_ARTIFACTS.json` | All 33 size/content SHA-256 pins verified on fetch 2026-12-25; raw bytes are not a fit result |
| Native first shard `model-00001-of-00033.safetensors` | 1,920,045,114 | LFS SHA-256 `590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554` | One of the 33 pins in the complete shard manifest |
| Native last shard `model-00033-of-00033.safetensors` | 1,775,814,456 | LFS SHA-256 `59865f32c67e822cb00fec3e8ba42fc2c5e151618d2d912c725619882c13ff58` | One of the 33 pins in the complete shard manifest |
| Native `model.safetensors.index.json` | 7,340,981 | SHA-256 `2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28`; git OID `4e1fa250a8d8620c7883d28f880c31abb3eec2e6` | Content hash verified; tensor-role/load mapping evaluated in the reference manifest |
| Native `config.json` | 62,190 | SHA-256 `fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f`; git OID `7ee2e3fb7c53edae755b8602eacdd29c92c2c283` | Content hash verified |
| Native `LICENSE` | 11,544 | SHA-256 `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`; git OID `f938136e3adacfd92be087f6e113b5d6d97f678f` | Content hash verified; Apache-2.0 text observed |
| Native `tokenizer-compat/tokenizer.json` | 13,305,274 | LFS SHA-256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` | Metadata pin observed; reference and compatibility token-ID goldens open |
| Native `tiktoken.model` | 4,579,414 | LFS SHA-256 `8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd` | Metadata pin observed; tokenizer behavior open |
| Native `tokenizer-compat/chat_template.jinja` | 11,897 | SHA-256 `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`; git OID `b197b4ac286fe3d94b5958305738eb4467f7fd0c` | Content hash verified; rendering goldens open |
| Native `tokenizer-compat/merges.txt` | 3,600,846 | SHA-256 `c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd`; git OID `082fa0b34cdf962184f3a67d538477c5dc2ee7d8` | Content hash verified |
| Native `tokenizer-compat/tokenizer_config.json` | 8,645 | SHA-256 `316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9`; git OID `3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca` | Content hash verified |
| Native `tokenizer-compat/vocab.json` | 6,970,804 | SHA-256 `af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42`; git OID `c36b3f76fb349636411f482a284d25df1bf7fdd1` | Content hash verified |

Following the Hub's `Link rel="next"` cursors produced a complete metadata inventory of 56 native entries: 55
files, 35 LFS files, one directory, and 33 safetensors shards. The baseline inventory contains 96 entries: 71 files,
62 LFS files, and 25 directories. The machine-checkable companion `docs/XPU_NATIVE_THROUGHPUT_ARTIFACTS.json`
records every file, its role and owner, and repository-level test/evidence defaults. All 20 native regular files
(18,128,264 bytes) and all 20 base regular files (10,878,886 bytes) now have verified content SHA-256 values and
matching sizes/git OIDs. The 9 GGUF baseline regular files intentionally remain pending. All 33 native main-shard
LFS pins were verified by size and SHA-256 during the approved fetch on 2026-12-25; every other LFS pin, including
the excluded native tokenizer artifacts and all baseline LFS files, still requires on-fetch verification. No base
weights were downloaded. The baseline combined main-shard size is 36,239,364,384 bytes; this is a download-size
observation, not an apples-to-apples native-versus-GGUF memory or quality comparison.

### 4.3.1 Base/native index-layout evidence

The base index has 1,466 keys: 82 packed expert tensors, 31 MTP keys, 128 PLE shard keys, and 333 vision keys. The
native FP8 index has 64,361 keys: 62,976 per-expert weight-and-scale keys (31,488 weight and 31,488 `_scale_inv`),
1,565 MTP keys, 128 PLE shard keys, and 333 vision keys. They share 1,384 keys and 29 MTP keys; the
base has 82 base-only keys and the native has 62,977 native-only keys. The native PLE set also adds
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale`.

Reference mapping evidence is recorded at `conversion_mapping.py:1540-1553` (per-expert gate/up and down stacking),
`conversion_mapping.py:2626-2669` (MTP prefix removal and Qwen4 projection/hyper-connection mapping), and
`quantizers/base.py:316-370` (scale conversion and expert scale handling). These hooks make a loader plausible; the
substantial layout difference still requires an actual base/native FP8 load and complete tensor-mapping report.

### 4.3.2 Reference tokenizer and compatibility path

The base README requires `trust_remote_code=True` for the reference tokenizer. `tokenizer_config.json` maps
`AutoTokenizer` to `tokenization_qwen4.Qwen4Tokenizer`, and `processor_config.json` maps `AutoProcessor` to
`processing_qwen4.Qwen4VLProcessor`. README line 107 says the compatibility Jinja template can produce the same
formatted text but **different token IDs**. Reference token-ID/formatted-text goldens and the compatibility path
must therefore be evaluated separately; no tokenizer parity claim is made.

### 4.3.3 PLE and oracle memory constraints

The pinned config and reference source derive a padded PLE vocabulary of 160,003,584 with 16 heads of width 128:
20,480,458,752 embedding parameters. That is 19.07 GiB at one byte/parameter (the native FP8 layout) or 38.15 GiB at
two bytes/parameter (the base BF16 layout), before scales and projections. This **supersedes the earlier approximately
95 GiB estimate**, which did not match this checkpoint's config or pinned index totals. The generic `model-can-it-fit`
calculator does not model Qwen4's PLE/MTP layout, so its unmodified weight verdicts are not launch evidence. Pinned
index `total_size` values are 60,156,564,986 native and 113,646,523,896 base bytes; complete shard-file totals are
60,165,780,266 and 113,646,722,552 bytes respectively.

`conversion_mapping.py:2616-2623` uses `Concatenate(..., force_cpu=True)` for the 128 PLE shards, and
`modeling_qwen4_moe.py` marks the PLE weight as `_no_placement_params`. Base raw weights total 113,646,722,552 bytes
(105.84 GiB), exceeding this machine's 91.7 GiB RAM before runtime overhead; native FP8 weights total 60,165,780,266
bytes (56.03 GiB). A full base oracle therefore needs an explicit CPU/disk-offload or different-hardware plan. These
are local test constraints, not product limits.

### 4.4 Required manifest schema

The Phase 0 metadata manifest is `docs/XPU_NATIVE_THROUGHPUT_ARTIFACTS.json`. It covers main shards, index, config,
tokenizer and chat template, processor/vision files, mmproj or native vision tower, MTP/drafter, indexer/PLE/table
files, sidecars, license, and reference code. Each repository records `repository`, `revision`, `tree`, and
`contract_defaults`; each file records `path`, `role`, `bytes`, `sha256`, `provenance`, `phase0_use`, and `owner`.
The defaults record `required_or_optional`, `fetch_test`, `integrity_test`, `update_test`, `reinstall_test`, and
`evidence_path`, so those fields apply to every file without being duplicated.

The base/reference companion is `docs/XPU_NATIVE_REFERENCE_ARTIFACTS.json`. It records the complete 55-file base
inventory, 20 verified base regular-file hashes, 24 selected reference-source files at commit `71365fe15f003d4a0b405d9b2587bc7b6934e279`,
the exact index comparison, and oracle/tokenizer/memory constraints. Its source inventory is a **selected source
set, not by itself a full dependency lock**; the separate approved image/environment lock is recorded under
`gpu_window`. A real oracle still requires successful base/native FP8 forward loads, complete tensor-mapping reports,
repeated outputs, and pre-registered tolerances.

No artifact may be silently omitted because it is large, inconvenient to download, or not present on this machine.
Inventory inclusion is not a runtime support claim, and `required_or_optional: TBD` must be resolved before Phase 1.

## 5. Side-by-side integration and scaling contract

The existing catalog already has additive format precedent (`kind: "gguf"` and `kind: "strata"`). The native path
must follow that pattern rather than rewriting existing families. Relevant integration points inspected but not
changed in Phase 0 are `CATALOG`, `fetch_plan()`, `fetch()`, `build_tokenizer()`, and `write_config()` in `xeway`,
plus the engine's GGUF/strata/rad readers and `safetensors_dir.hpp` artifact support.

A future native entry must have its own artifact identity, reader, config generation, fit calculation, tests, and
release feature gate. It must not change the meaning or defaults of an existing GGUF entry. A prototype runner or
environment variable is not a supported path.

All limits must be computed from the actual hardware and artifact. The implementation and tests must cover smaller
and larger shapes, including one card, multiple cards, smaller VRAM/RAM, larger card counts, context lengths, and
concurrency. Examples such as 12/24/32 GB cards or 1/2/4/8 cards are test shapes, **not product ceilings**. Do not
hard-code this machine's two-card layout, 32 GB VRAM, PCIe topology, slot count, or catalog fit into engine code,
metadata, templates, or UI choices. Record which shapes are measured on hardware and which are covered only by
host/mock tests.

Native context (1,048,576 tokens in metadata), implemented engine context, per-machine fit context, and advertised
serving context are separate values. Concurrency and context-x-concurrency targets must be signed off before
qualification; no native fit or concurrency claim is made here.

## 6. Benchmark arms and acceptance gates

### 6.1 Arms

| Arm | Purpose | Runtime / artifact | Quality and interpretation |
|---|---|---|---|
| **A — current GGUF baseline** | Establish the matched existing-path baseline | Current XeWay GGUF reader/kernels; `qwen4-35b-unsloth` `UD-Q4_K_XL` at the pinned revision | Run the fixed quality and tool probes; this is the comparator, not a new optimization |
| **B — native XPU candidate** | Test the additive artifact/kernel hypothesis without training | Future XeWay native reader/kernel path using `Qwen/Qwen4-35B-A3B-FP8` at the pinned revision | Must use the same-base reference oracle and the same quality probes as A; no runtime result exists yet |
| **C — optional vLLM-XPU sidecar reference** | Separate runtime/reference evidence and identify kernel opportunities | Optional vLLM-XPU native FP8 sidecar, only after separate authorization | Useful as a reference, but not a clean format-only A/B because the runtime, scheduler, and kernels differ; not a wholesale replacement |
| **D — quality-recovery training fallback** | Recover quality only if B is faster but misses parity | Explicitly approved QAT/QAD/minimal fine-tuning recipe with pinned data, base revision, and evaluation | Not started in Phase 0; requires a new training contract, license review, and authorization |

Arm B is the decisive additive-path experiment. Arm C may inform kernel design but cannot by itself prove that
XeWay's native path is faster. Arm D must not be used to hide an artifact or kernel correctness failure.

### 6.2 Matched run matrix

Reuse `xeway_bench.py` and its fake-server-tested repeat/config-restoration behavior rather than creating a second
production benchmark runner in Phase 0. Before any GPU run, pre-register and record:

- machine and card topology, driver, compiler/IGC, clocks/power, release, engine binary SHA-256, and command;
- artifact repository/revision and every artifact SHA-256, quant/format, reader/kernel version, and KV/cache dtype;
- layout and card count, native context, serving context, concurrency/slots, modality, MTP/drafter setting, and
  sampling settings;
- prompt sets, warmup, repeat count, random seeds where applicable, output hashes, and evidence directory;
- decode, prefill, TTFT, per-chat and aggregate throughput, draft acceptance, correctness counts, and failures.

Compare A and B at fixed machine/quant-or-artifact/context/release/layout/concurrency settings. Use repeated
measurements and report spread, not only a best run. A proposed throughput gate for sign-off before Phase 1 is a
**≥10% median aggregate decode improvement** with the paired repeat distribution reported; any difference inside
the observed **±5%** run-to-run drift is noise, not a win. The final threshold and statistical rule must be signed
off before measurement, not chosen after seeing the results.

### 6.3 Quality parity gate

Use the existing fixed **24 hard reasoning questions** (12 × 2 variants) and **40 tool calls** from `MODELS.md`,
with identical prompts, scoring, decoding settings, and output-budget rules for every arm. Also pre-register the
reference logits/hidden-state comparison, greedy-token agreement, and KL/top-k tolerances before Arm B runs.
The source candidate is pinned at `71365fe15f003d4a0b405d9b2587bc7b6934e279`, but the checkpoint declares
`5.26.0.dev0` while that source reports `5.28.0.dev0`; compatibility remains **UNKNOWN**. The reference tokenizer
requires `trust_remote_code=True`, the compatibility Jinja path must be checked separately for token-ID differences,
and the PLE offload/memory plan must be signed before a full base oracle.

Those numerical tolerances are currently **UNKNOWN** and must be derived from actual repeated outputs of the pinned
reference implementation and signed off; they are not invented after a candidate output looks acceptable. The approved
native-FP8 window downloaded only the 33 native main shards and attempted a pinned load/forward smoke; it produced no
numerical outputs. Base weights, further oracle compute, and parity runs have not been authorized or run.

Parity requires no material regression on the fixed reasoning/tool suites and compliance with the pre-registered
numerical tolerances. Report exact scores and failures. A fast but quality-regressed Arm B goes to Arm D only after
review; it is not accepted as “higher throughput at quality parity.”

## 7. Capability matrix

Status meanings and gates are those in `docs/MODEL_IMPLEMENTATION.md`: `PASS` requires the exact advertised
configuration to pass end to end on the release binary; `PARTIAL`, `FAIL`, and `UNKNOWN` block advertisement and
the optimization gate. **Every native runtime row below is intentionally `UNKNOWN` in Phase 0.** Role owners are
identified, but named owners and dated evidence links must be assigned before the row can leave `UNKNOWN`.

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Reference implementation and parity oracle | Base `c93e56b88723044caa5fb44d752795e41f7a0cc8` plus candidate Transformers `71365fe15f003d4a0b405d9b2587bc7b6934e279`; hidden-state/logit/tokenizer/MTP dumps | UNKNOWN | Reference manifest source pins and environment lock; attempt 2 loaded 1,389/1,389 weight groups and reached forward; preserved logs/device map under `/tmp/opencode/gpu-plan/results/` | Forward blocked by uncached `finegrained-fp8` v4; source `5.28.0.dev0` versus checkpoint `5.26.0.dev0`, base load, tolerances, and named owner open; Owner: reference/QA |
| Main artifacts and every offered quant | Arm A GGUF pins plus Arm B native FP8; every shard and auxiliary file | UNKNOWN | Complete native/base/reference manifests and `FETCH_OK.json`; fetch/integrity/update/reinstall tests; evidence under `build/xpu-native/artifacts/` | Native regular files and 33 main shards verified; 9 GGUF regular files, non-main LFS, auxiliary selection, and complete tensor mapping open; Owner: artifacts |
| Tokenizer and chat template | Reference tokenizer/processor and native `tokenizer-compat` path evaluated separately | UNKNOWN | Reference token-ID/formatted-text and compatibility goldens, then public API tests on the integration build | `trust_remote_code=True` reference path and compatibility token-ID differences require goldens; Owner: serving/tokenizer |
| Text prefill and decode parity | Same-base greedy and sampled prefill/decode against the reference oracle | UNKNOWN | Per-layer/logit comparisons, repeated greedy runs, prefill-versus-decode checks | Native load completed but the forward smoke produced no logits; expert kernel/layout conversion and parity are unproven; Owner: engine/correctness |
| Streaming, sampling, stop, and errors | Normal XeWay public API for the native family | UNKNOWN | Streaming SSE, sampling, stop, over-limit and error-response tests | No normal native config/start path exists; Owner: serving/API |
| Reasoning and thinking controls | Native reasoning controls through the public API | UNKNOWN | Reasoning effort ladder and reasoning-content streaming tests | Native reasoning behavior unverified; Owner: serving/API |
| Tool calls and tool results | Native tool-call parsing and multi-turn tool results | UNKNOWN | Fixed 40-call probe plus multi-turn round trips | Native parser and tool-result behavior unverified; Owner: serving/API |
| JSON/schema response formats | Native `json_object` and `json_schema` success and error paths | UNKNOWN | Structured-output success, schema validation, and budget-error tests | No native structured-output evidence; Owner: serving/API |
| Conversation cache and save/restore | Native cache hit, checkpoint, cold restart, and restore | UNKNOWN | Cache-hit evidence, save/restore and cold-restart tests | Native state layout and restore behavior unknown; Owner: engine/serving |
| Native and advertised context | 1,048,576 native metadata limit; implemented/serving/fit limits separately signed | UNKNOWN | Context ladder, boundary start, over-limit refusal, and fit report | No native context or fit measurement; Owner: engine/QA |
| Long-context recall and indexer/recurrent state | Needle recall at each advertised boundary, including QSA/indexer/recurrent state | UNKNOWN | Long-prompt needle ladder and state-boundary tests | No native long-context evidence; Owner: engine/QA |
| Advertised concurrency and slot isolation | 1, 2, and the signed advertised maximum; mixed workloads and cancellation | UNKNOWN | Concurrent chats, slot-state isolation, queueing and cancellation tests | No native slot or concurrency implementation; Owner: engine/serving |
| Context-x-concurrency corners | Maximum context at 1 chat and at advertised maximum; maximum concurrency at shorter context | UNKNOWN | Full corner matrix with memory high-water marks | No native corner measurements; Owner: QA/fit |
| MTP/drafter, including per-slot sampled use | Native MTP tensor mapping, draft acceptance, greedy/sampled and per-slot state | UNKNOWN | MTP load, acceptance, fallback, and per-slot isolation tests | Candidate source has generic MTP implementation; native per-expert FP8/MTP mapping and draft/rollback parity are unrun; Owner: engine/speculative decoding |
| Each offered multi-GPU layout | Signed set of one-card, layer-split, tensor-parallel, replica, and 3+ card scalable paths | UNKNOWN | Each layout through normal config/start, restart and restore tests | Offered set and native layout support undecided; Owner: engine/layouts |
| Image input | Native vision tower/preprocessor or explicitly pinned vision artifact | UNKNOWN | Image goldens, public API image requests, mixed text/media tests | Native vision mapping and preprocessing unknown; Owner: multimodal |
| Video input | Native video/frame path if present in the artifact and product scope | UNKNOWN | Frame sampling, video API, mixed-media and concurrency tests | Native video support unverified; Owner: multimodal |
| Other model modalities | Audio/other modalities only if artifact evidence shows them; otherwise evidence-backed N/A review | UNKNOWN | Modality inventory and reviewer-signed N/A evidence if absent | No absence claim is accepted yet; Owner: multimodal/review |
| Image generation (separate from vision input) | Separate sidecar only if explicitly contracted; not implied by vision input | UNKNOWN | Sidecar artifact pins and independent image-generation qualification | No native image-generation path is assumed; Owner: multimodal/product |
| Catalog, template, CLI/TUI, router, and console | Additive native family through normal XeWay surfaces without changing GGUF entries | UNKNOWN | Catalog/config/CLI/TUI/router/console host tests, then frozen-release tests | Placeholder family is not in the catalog; Owner: product/integration |
| Fresh install, update, rollback, and soak | Native fresh install, update/rollback, missing/corrupt artifacts, restart and soak | UNKNOWN | Lifecycle/failure-injection suite and production-restoration evidence | No native lifecycle path exists; Owner: release/QA |
| Documentation and advertised limits | `MODELS.md`, `README.md`, catalog and this record match tested behavior | UNKNOWN | Documentation audit against the signed qualification report | No native advertisement is allowed yet; Owner: docs/review |

## 8. Phase 0 exit checklist

- [x] Side-by-side objective, quality-parity goal, and no-replacement boundary recorded.
- [x] Primary native candidate, same-base repository, baseline family, and immutable revisions recorded.
- [x] Baseline main-shard/MTP/mmproj pins and all 33 native LFS shard pins recorded with provenance distinguished from SHA-256.
- [x] Native and base regular-file content hashes (20 + 20) and 24 reference-source file pins recorded; all sizes and git OIDs matched.
- [x] Fetch and verify all 33 native main-shard LFS pins by size and SHA-256; preserve `FETCH_OK.json` and exclude every non-main LFS artifact.
- [ ] Hash the 9 remaining GGUF baseline regular files and verify every remaining non-main-shard LFS pin on fetch; preserve the verified native/base hashes.
- [ ] Sign off the Arm A mmproj choice and audit baseline engram/PLE, imatrix, DFlash, and other sidecar roles; inventory pins do not qualify their use.
- [ ] Complete a successful pinned reference forward/load and reproducible parity oracle; resolve checkpoint `5.26.0.dev0` versus source `5.28.0.dev0`, prove native FP8 expert/MTP mappings, and pre-register logits/KL/greedy tolerances.
- [ ] Produce reference tokenizer/processor token-ID and formatted-text goldens; evaluate compatibility Jinja separately and sign the PLE offload/memory plan.
- [ ] Resolve native tensor roles, vision/video preprocessing, MTP/drafter mapping, and every auxiliary artifact.
- [ ] Sign off target layouts, native versus serving context, concurrency, fit/offload tiers, and synthetic hardware-shape coverage.
- [ ] Assign a named owner and concrete evidence path to every capability row.
- [ ] Add host-only mocked tests for manifest/fetch behavior, tokenizer/template goldens, reader fixtures, and config/fit across synthetic hardware shapes; these are future tests, not existing evidence.
- [x] Pass the host document validator: `python3 -m unittest -q tests/test_xpu_native_phase0.py` — 29 tests OK on 2026-12-25; contract validation only.
- [ ] Obtain separate authorization before base-weight/kernel downloads, further oracle compute, engine implementation, training, or another GPU window; the completed native-only window does not authorize these. Use the production-restoring procedure for every future GPU window.

Phase 0 exit does not authorize Phase 1 by itself. The following order remains mandatory: reference/artifacts,
correctness vertical slice, capability completion, frozen-release qualification, then optimization. No native
runtime row may be advertised while it is `UNKNOWN`, and the optimization backlog remains locked.

## 9. Evidence log and open decisions

| Date (UTC) | Evidence | Result / limitation |
|---|---|---|
| 2026-12-25 | Read-only production `xeway status` and non-secret config/BUILDINFO inspection | Recorded in §3.1; no service was stopped or started |
| 2026-12-25 | Hugging Face `hf models info` with `sha,lastModified,cardData,config,safetensors` expansion and cursor-paginated resolve/tree metadata queries | Revisions, complete tree inventories, and metadata pins in §4 and both artifact manifests; no model-weight shards had been downloaded at that step |
| 2026-12-25 | Explicitly authorized streamed small regular files and reference source | 20 native + 20 base regular files and 24 source files verified by size, git OID, and content SHA-256; exact base/native index comparison recorded in `docs/XPU_NATIVE_REFERENCE_ARTIFACTS.json`; no oracle run at that step |
| 2026-12-25 | Approved native-FP8-only fetch into `/home/webadmin/model-staging` | `FETCH_OK.json`: 53 files (33 main shards + 20 regular files), 60,183,908,530 total bytes; all sizes/SHA-256 matched. Main shards total 60,165,780,266 bytes; tokenizer/other non-main LFS artifacts and all base weights excluded |
| 2026-12-25 | Offline reference environment lock | `vllm/vllm-openai-xpu:nightly` digest `2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03`; Python 3.14.10, torch 2.15.0+xpu, pinned Transformers source `71365fe15f003d4a0b405d9b2587bc7b6934e279` (`5.28.0.dev0`); no package installation |
| 2026-12-25 | Native load attempt 1 with default hub kernels | All 1,389 weight groups loaded, then optional setup failed because `kernels-community/activation` v2 was not cached offline; production restored |
| 2026-12-25 | Native load attempt 2 with `use_kernels=False`, forward smoke, and restoration | All 1,389 weight groups loaded and forward began, then failed because `kernels-community/finegrained-fp8` v4 was not cached offline. Device map: 4 modules on device 0, 29 on device 1, 42 on CPU; not an XPU throughput result. Production restored ready on port 33123 with zero in flight; no numerical outputs, parity, or throughput evidence |
| 2026-12-25 | Qwen4 PLE config/source reconciliation against both pinned indexes | Exact 160,003,584 padded vocabulary and 20,480,458,752 embedding parameters supersede the earlier approximately 95 GiB estimate; 128 actual embedding shards confirmed in each index; generic fit weight verdicts rejected for Qwen4 PLE/MTP; no tensor headers or runtime placement measured |
| 2026-12-25 | Read-only preflight on xe0 and xe1, production/disk inspection, and `/home/webadmin/model-staging` inventory | Each GPU: 16 PASS, 2 WARN, 0 FAIL (`READY WITH WARNINGS`); `/` below 50 GiB free, proxy unset, some health fields `Unknown`, and kernel messages retained for review; staging had 2.0 TB free and neither Qwen4 checkpoint at that step; no workload or production stop |
| 2026-12-25 | `MODELS.md`, `docs/MODEL_IMPLEMENTATION.md`, `docs/QWEN4_35B_A3B_IMPLEMENTATION.md`, `xeway_bench.py`, and local `build/README.md` inspection | Benchmark and capability gates copied into this contract; historical numbers are not new measurements |
| 2026-12-25 | Host document validator and full root suite after the GPU-evidence closeout | Focused validator: 29 tests OK in 0.003 s; `python3 -m unittest discover -s tests`: 286 tests OK in 33.677 s (33.80 s wall). The earlier PLE-correction runs were 26/283 tests OK in 33.757–34.287 s. Existing socket `ResourceWarning`s came from `tests/test_bench.py`; contract/host validation only, not runtime qualification |

Open decisions for the named owners are: the native on-disk representation and reader, whether native FP8 tensors
are used directly or recalibrated with an Arc-supported quantizer, checkpoint/source compatibility and actual oracle
execution after the kernel-blocked forward smoke, the offered layouts/context/concurrency, and the training fallback
recipe if Arm D becomes necessary. AutoRound or
Intel Neural Compressor may be evaluated later for calibration/PTQ, but an export format is acceptable only when
its exact runtime kernel and accuracy are proved together. Upstream PyTorch XPU (>=2.8) is the preferred training
reference path; end-of-life IPEX/ipex-llm is not the foundation for this initiative.
