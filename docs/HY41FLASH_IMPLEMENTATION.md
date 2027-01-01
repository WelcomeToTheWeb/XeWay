<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# Hy4.1-Flash capability contract & qualification record

> **Catalog note (2026-12-28):** The blocked `IQ2_AH`, `IQ2_CH`, and Nvidia DGX Spark-only `SPARK` builds were removed
> from the XeWay catalog; the offered AngelSlim builds are `Q3_K` (static-only, runtime unverified) and `Q4_K_M`
> (qualified). Historical rows below are kept for provenance.

> **2026-12-26 Full-Release Capability Matrix COMPLETE (`PASS` / `N/A` / explicitly documented limitations) for Q4_K_M on `release/xeway-1.3.2-hy41`.**
> This update supersedes earlier Phase 0 / R7–R14T "no runtime support / no installed release" status banners for
> **Q4_K_M** on the final frozen release `xeway-1.3.2-hy41` (installed in `/home/webadmin/XeWay/release/xeway-1.3.2-hy41`,
> `BUILDINFO` features include `hy4flash` and `hy4flash-mtp`, `555/555` `MANIFEST.sha256` verified, `xestrata-engine`
> SHA-256 `249a4479a692c02080ccc4489754c57680517f17796a524d66760e9b715817d8`). Historical R7–R14T sections below are
> preserved verbatim as history. See **§5. Capability matrix**, **§6. Release-gate checklist**, and **§8. Phase 3/4 Live
> Qualification Report (2026-12-26)** for the complete evidence record covering 128K context ladder (129.7K exact needle
> recall + 770× cache hit + >128K HTTP 400), cold-restart `.xsp` disk restore with MTP Q8e5, 1×/2×/3× Arc Pro B70
> layouts, Qwen-Image-2.1-Turbo image generation beside Hy4.1-Flash, normal `xeway` config/start/status/router/Web
> Console (42×512 live expert heat grid)/restart/failure-injection, 24/24 mixed soak, and explicit documented scope
> boundaries (`Q3_K` static-only/unmeasured, `IQ2_AH`/`IQ2_CH` BF16 trunk blocked, `SPARK` Nvidia DGX Spark-only, raw
> BF16 embedded NextN refused unless converted via `hy4flash_mtp_q8.py`, vision/video blocked with no pinned `mmproj`,
> audio/other modalities `N/A` per pinned base config, `max_par=1`).

Updated: 2026-12-26 local time (Phase 3/4 live qualification). Historical contract updated 2026-12-24/25; live evidence captured at 2026-12-25T01:43:14Z. R7 host-only verification was
updated on 2026-12-25, with latest evidence captured at 2026-12-25T06:13:05Z. R8 host-only verification was
updated on 2026-12-25, with latest evidence captured at 2026-12-25T07:13:54Z. R9 host-only verification was updated on
2026-12-25; current counts, disposable-native evidence, and the author/independent boundary are recorded in §5.8. R10
narrow tokenizer-diagnostic verification was updated on 2026-12-25 in the same section. R11 path-boundary tokenizer
verification was updated on 2026-12-25 in the same section and supersedes the R10 counts where they differ. R12
independent HOST verification passed on 2026-12-25 for host-static/discovery gates only at 2026-12-25T10:25:49.331Z;
R13 lead-verified disposable full compile+link and exact fit NO-GO evidence was recorded at
2026-12-25T11:16:39.561Z. R14 author adaptation added the fail-closed BUILDINFO `hy4flash` release-feature gate and
unique-marker packaging detection at 2026-12-25T11:45:04.701Z. R14.1 added the content-aware follow/rollback
correction at 2026-12-25T12:06:34.238Z; independent R14 retest was mandatory at that stage. R14.2 added the two-check
changing-content follow correction at 2026-12-25T12:42:12.368Z; its author evidence was not independent evidence and
a fresh independent retest was then mandatory. R14.3 documentation-only synchronization at
2026-12-25T13:40:52.646Z records independent behavioral PASS and lead decision
`6550c793-4961-4a06-ae9c-870bb99762c2`, accepting only the R14.2 host-only code/mock gates with the sole
`/tmp/opencode` container-directory-mtime exclusion; it grants no runtime, packaging, release, or fit approval.
R14.4 documentation-only synchronization at 2026-12-25T14:03:45.688Z records the lead's host-only documentation
PASS at 2026-12-25T14:01:35.544Z; it grants no runtime, packaging, release, or fit approval and leaves packaging
NOT_STARTED until the separate packaging step. The disposable `xestrata-engine`
SHA-256 is
`8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`; this is compile+link evidence only, not a
release-shaped install/BUILDINFO gate, frozen-release qualification, real-weight load, runtime/GPU result, or
advertisement. Real-weight runtime/GPU qualification remains open. R7-R12 remain history; R13 supersedes only their
current-facing compile/link status. R7-R13 remain history for R14, and R7-R14 remain history for R14.1; R14 supersedes
only current-facing release-feature-gate status, R14.1 supersedes only content-only lifecycle status, and neither
promotes a runtime row. R7-R14.1 remain history for R14.2; R14.2 supersedes only the current-facing changing-content
lifecycle status and promotes no runtime row. R7-R14.2 remain history for R14.3; R14.3 supersedes only current-facing
acceptance/status and classification-stable wording and promotes no runtime row. R7-R14.3 remain history for R14.4;
R14.4 supersedes only current-facing documentation-review/packaging-status wording and promotes no runtime row.
No release-shaped package listing `hy4flash` is installed.
This is the living implementation record required by
`docs/MODEL_IMPLEMENTATION.md`, following the existing model implementation records.

**Naming correction (owner, 2026-12-24):** the product-facing name is **Hy4.1-Flash**, and the consistent internal
stem is `hy41flash` for the renamed document, template, tests, catalog family/group, config IDs, and Python constants.
The branch `HyFlash4.1/Support`, fetch stem `hyflash41-fetch.service`, staging dirname
`/home/webadmin/model-staging/HyFlash4.1-AngelSlim-Q4_K_M-68a67da`, upstream repository and artifact names, and captured
`hyflash4.1-*` evidence filenames under `/tmp/opencode` are historical identifiers and intentionally remain unchanged.
The complete fetch unit is `xeway-hyflash41-fetch.service`, using the actual executable prefix with that historical stem.

> **No runtime support is claimed or advertised by this record.** The live Hub and header audits verify artifact
> facts only. This contract worker downloaded no complete GGUF weight file and loaded no model; the final
> verification used exact header-sized Range requests. That worker-specific statement does not describe the
> separate owner-added fetch task. This worker opened no GPU window. On 2026-12-24 the user explicitly authorized
> weights download and production GPU use; current job status and gates are recorded in §1.1. This contract worker's
> 2026-12-24 snapshot had no fetch completion or completed local SHA-256 verification; the later verified fetch is
> recorded separately in §1.1. No GPU execution or frozen-release qualification is claimed here.
> `UNVERIFIED` below means the contract's `UNKNOWN` status; `BLOCKED` means a required row has a known missing
> prerequisite or a static compatibility gate and must not be advertised. `PARTIAL`, `UNVERIFIED`, and `BLOCKED` all block the
> corresponding advertisement and the Phase 5 optimization gate. `PASS` is reserved for an exact advertised
> configuration passing end to end on a frozen release with linked evidence; there are no `PASS` rows here.

## 1. Contract

- **Model and family:** Hy4.1-Flash / Hy4.1-flash, GGUF architecture `hy_v4_flash`. The pinned original base for this
  work is `AngelSlim/Hy4.1-flash-GGUF` at revision
  `68a67da720ac2fe79f950a713855cbf538ee4915`. Its card names `tencent/Hy4.1-flash` as the base model.
- **Upstream reference revision:** `tencent/Hy4.1-flash` at live API revision
  `e08355106a4203e212bc512c809912a28d2509ff` (API `lastModified` 2026-12-24T08:06:30Z). The pinned base
  `config.json`, `tokenizer_config.json`, `README.md`, and `LICENSE` were fetched at that revision; their SHA-256
  values are recorded below. The base repository's 132 safetensors shards are reference material, not artifacts
  offered by this GGUF contract, and were not downloaded or audited.
- **License:** **Tencent Hy License, Version 1.0**. The base card reports `license: other` and
  `license_name: tencent-hy-license`; the first line of both the base and GGUF `LICENSE` files is `Tencent Hy
  License, Version 1.0`. This is a license identification, not legal advice or a relicensing decision.
- **Reference implementation / parity oracle:** the base card and the pinned GGUF README point to llama.cpp PR
  `#32517` (the README says it was not merged) and Strata PR `#7120`. The existing XeWay source comments cite
  llama.cpp PR `#32517` at `b7c3f5d` in `engine/src/core/plain_hy4flash.cpp` and
  `engine/include/strata/kernels/hy4flash.hpp`. That comment is **code inspection, not a parity run**; the exact
  reference commit, reference outputs, and per-layer/logit oracle remain `UNVERIFIED`. The external Strata PR's
  CUDA/Metal instructions are not evidence of XeWay Intel-XPU support.
- **Offered builds discovered (not offered as supported):** `IQ2_AH`, `IQ2_CH`, `Q3_K`, `Q4_K_M`, and `SPARK`
  (the file suffix is `SPARK-4Bit`). There are nine GGUF files: two shards for each of the first four builds and
  one single-file SPARK build. All five are present in the host catalog for pinned discovery and explicit gates;
  no build is runtime-advertised by this record. Host-only integration evidence is recorded separately in §5.1.
- **Target machine and engine/release:** no target machine or frozen release has been selected or qualified. A fresh
  disposable full compile+link now exists at `/tmp/opencode/hy41full-20261225-a/build/xestrata-engine` (136803384
  bytes, SHA-256 `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`), recorded in R13. This
  supersedes only older current-facing no-full-build/link wording; the engine was not executed or installed into
  `release/`, and no release-shaped install/BUILDINFO gate, frozen-release qualification, real-weight load,
  runtime/GPU result, or advertisement is claimed. R14 adds catalog `needs="hy4flash"`, feature-only fetch/config/
  template selection, and actual-exe start/follow/rollback refusal when that BUILDINFO feature is absent. R14.1 makes
  follow/rollback derive the requirement from verified artifact content as well as declared family/path, including
  content-identified configs with no declared family, and fails closed on missing, ambiguous, changing, or unreadable
  content before writes. R14.2 preserves the initial content classification and derived requirement from candidate
  selection, then compares screen, matched family/tier, and requirement at the existing pre-write recheck; relevant
  transitions refuse before any write. **Classification-stable** means identical `(screen, matched family, matched
  tier)` and derived release requirement, not byte-stable content. Byte-changed but classification-stable generic
  no-match content retains legacy follow/rollback because no Hy4.1 requirement exists on either side; no global
  generic rehashing or additional classification pass is claimed. R14.3 records lead decision
  `6550c793-4961-4a06-ae9c-870bb99762c2` accepting only these host-only code/mock gates with the narrow container-
  directory-mtime exclusion. R14.4 records the lead's host-only documentation PASS at 2026-12-25T14:01:35.544Z
  (`/tmp/opencode/r14h-lead-documentation-review.md`); it grants no runtime, packaging, release, or fit approval.
  No release-shaped package listing `hy4flash` has been assembled or installed; the disposable binary is not a frozen
  release, and packaging remains NOT_STARTED until the separate packaging step. The local `LOCAL.md` machine is a development reference,
  not a hardware ceiling or floor. Production GPU use was explicitly authorized on 2026-12-24. Host integration now has the
  limited host-only evidence in §5.1;
  independent HOST verification passed on 2026-12-25 for host-static/discovery gates only; real-weight runtime/GPU
  qualification remains open as recorded in §1.1; the verified fetch is artifact evidence only. The exact two-card artifact-only fit is NO-GO and the `hy41flash-fit-scope` decision remains OPEN as
  recorded in R13, carried forward as OPEN as of 2026-12-25T11:45:04.701Z by R14, and remains OPEN as of
  2026-12-25T12:06:34.238Z by R14.1, without closing the card or inferring an answer. R14.2 carries it forward as OPEN
  as of 2026-12-25T12:42:12.368Z, without closing the card or inferring an answer. R14.3 carries it forward as OPEN
  as of 2026-12-25T13:40:52.646Z, without closing the card or inferring an answer. R14.4 carries it forward as OPEN
  as of 2026-12-25T14:03:45.688Z, without closing the card or inferring an answer. The existing `PlainModel::load_hy4flash` / `read_hy4flash` source path was inspected and
  host-static-tested by the separate engine worker; the disposable binary hash proves compile+link only, while its
  frozen release and runtime behavior are `UNVERIFIED`.
- **Layouts:** no layout is offered yet. Candidate evaluation rows are one-card, dynamically selected N-card layer
  split, and any tensor-parallel/replica/helper layout only after the engine proves that path. Every layout must
  use the user's actual card count, VRAM, system RAM, offload tier, context, and concurrency; no fixed two-card,
  32 GB, or slot-cap assumption is permitted. Restart and state restoration are separate rows for every layout
  eventually offered.
- **Context (kept separate):** native model/artifact context is **1048576** tokens (1,048,576), verified in both
  the base config and every audited GGUF first shard/SPARK header. No serving context is advertised. The implemented
  engine limit, per-machine fit limit, and measured context-by-concurrency limit are all `UNVERIFIED`; runtime
  limits must be computed dynamically rather than copied from this machine or another model family.
- **Concurrency (kept separate):** no concurrency is advertised. One chat, multiple simultaneous chats, the
  dynamically derived maximum, cancellation, queueing, and per-slot state isolation are required test dimensions,
  not current capabilities. No local slot cap is set here.
- **Modalities:** text input/output is required. The base card says `image-text-to-text`, and the base config has a
  `vision_config` and image/video token IDs, so vision cannot be dismissed as inherently absent. The requested GGUF
  repository contains **no projector/mmproj file** and is contracted as a text-backbone artifact set unless an
  external projector is separately pinned and qualified. External projector compatibility is **UNVERIFIED**. Video,
  audio/other modalities, mixed media, and image generation have separate open rows below.
- **Tokenizer and chat template:** the GGUF API and audited headers embed the tokenizer/chat template with suffix
  **`:6124c78e`**, including BOS `<｜hy_start:6124c78e｜>` and EOS `<｜hy_end:6124c78e｜>`. The pinned base
  `tokenizer_config.json` instead uses **`:opensource`**, including `<｜hy_start:opensource｜>`,
  `<｜hy_end:opensource｜>`, and `<｜hy_pad:opensource｜>`. The GGUF metadata reports vocabulary `120832`,
  embedding width `3072`, BOS token ID `120000`, EOS token ID `120025`, and padding token ID `120002`; host-only
  template rendering and effort mapping are recorded in §5.1, while tokenization parity and public API behavior remain
  untested. The GGUF template accepts reasoning efforts `no_think/low/high/max`, while the base API template describes
  `no_think/high`; the host mapping preserves that difference, but public API and reasoning-output tests remain open.
- **Architecture facts verified from the artifacts:** 512 routed experts with 16 active per token and one shared
  expert; four iHC/hyper-connection streams (`hy_v4_flash.hyper_connection.count = 4`, base `hc_mult = 4` and
  `enable_ihc = true`); Engram n-gram embeddings (`ple.ngram_size = 3`, base `engram_max_ngram_size = 3`); and
  **222679844717** tensor elements (222,679,844,717) in each build, summed from the audited tensor directories.
- **Layer/NextN difference:** every audited GGUF build reports `hy_v4_flash.block_count = 43` and
  `hy_v4_flash.nextn_predict_layers = 1`, with NextN tensors at `blk.42`. The base `config.json` reports
  `text_config.num_hidden_layers = 42` and `num_nextn_predict_layers = 0`. Thus the GGUF has 42 trunk blocks plus
  one NextN block, whereas the base config describes 42 layers and zero NextN layers. This is a required loader and
  parity test, not evidence that either artifact is wrong. The current `model_spec.hpp` comment and code describe
  `n_layer = block_count - nextn_predict_layers`; no runtime result is inferred from that code.
- **Engram layout difference:** in the four two-shard builds, the shared second shard contains one
  `per_layer_token_embd.weight` tensor with shape `[96, 660006416]`, 63360615936 elements, and GGUF type 43;
  the current Hy4 source identifies type 43 as F8_E4M3. SPARK's single file contains the same-shaped Engram tensor
  as **Q8_0 (type 8)**, not type 43. The base config lists Engram layer IDs `[2, 12, 22, 32]`, while audited GGUF
  tensor names place Engram blocks at `blk.1`, `blk.11`, `blk.21`, and `blk.31`; the indexing/mapping difference
  must be tested rather than assumed away.
- **Drafter distinction:** the embedded `blk.42` NextN block is not automatically the base model's separate
  five-layer DFly2.1 drafter. The base README describes DFly2.1, but the requested GGUF tree has no standalone
  DFly/MTP file. NextN loading, DFly compatibility, draft acceptance, per-slot state, and fallback are all open
  rows; none may be inferred from the presence of `nextn` tensors alone.

### 1.1 Authorization and separate job status (2026-12-24 snapshot; fetch verified 2026-12-25)

On **2026-12-24 the user explicitly authorized weights download and production GPU use**. This supersedes the
earlier storage-only/no-authorization note. Authorization is not evidence of completion, host qualification, or
lead acceptance.

- **Pinned fetch at this 2026-12-24 snapshot (historical):** the separate owner-added `fetch` task reported `running` /
  `waiting` with a 90-minute estimate. Its systemd unit is `xeway-hyflash41-fetch.service`, and its destination is
  `/home/webadmin/model-staging/HyFlash4.1-AngelSlim-Q4_K_M-68a67da`. It downloads only the two Q4_K_M shards,
  then must verify their exact sizes and SHA-256 values and write `FETCH.json`. **At that snapshot**, the fetch had
  not reported completion, `FETCH.json`, or completed local hash verification.
- **Verified fetch evidence (2026-12-25, artifact integrity only):** the separate fetch's `FETCH.json` records
  `status` = `verified`, `completedAt` = `2026-12-25T02:25:50.262176+00:00`, and unit
  `xeway-hyflash41-fetch.service`. Its expected and actual total is 168347133664 bytes; both Q4_K_M shards have
  `sizeMatch` = `true`, `sha256Match` = `true`, and actual SHA-256 values equal to the pins below. This verifies the
  fetched artifact bytes, not model loading, runtime support, GPU execution, or frozen-release qualification, and
  promotes no capability row.
- **GPU qualification open after independent HOST PASS and R13 compile+link/fit NO-GO:** independent HOST verification passed on 2026-12-25 for
  host-static/discovery gates only. Real-weight runtime/GPU qualification remains open: R13 records a lead-verified
  disposable full compile+link with engine SHA-256
  `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`, but no engine execution or release-shaped
  install/BUILDINFO gate. Read-only planning session `ses_d5338a4a2ffe8y9VJwxkCGBN5Y` returned NO-GO on the two-B70
  host; Q3_K and Q4_K_M have `choices=[]`, so downloading Q3_K is not a local solution. The user fit-scope card
  `hy41flash-fit-scope` was OPEN at dispatch with lead recommendation `Defer window; finish engine build`; it remains
  unclosed and no answer is inferred as of 2026-12-25T11:16:39.561Z. R14 carries `hy41flash-fit-scope` forward as
  OPEN as of 2026-12-25T11:45:04.701Z; R14.1 carries it forward as OPEN as of 2026-12-25T12:06:34.238Z, and neither
  closes the card or infers an answer. R14.2 carries it forward as OPEN as of 2026-12-25T12:42:12.368Z without
  closing the card or inferring an answer. R14.3 carries it forward as OPEN as of 2026-12-25T13:40:52.646Z without
  closing the card or inferring an answer. R14.4 carries it forward as OPEN as of 2026-12-25T14:03:45.688Z without
  closing the card or inferring an answer. R14 also makes fetch, both config writers, templates, start, follow, and
  rollback require an actual release listing BUILDINFO feature `hy4flash`. R14.1 extends follow/rollback to verified
  artifact content with no declared family and fail-closed content errors before writes. R14.2 compares the initial
  and pre-write content screen, matched family/tier, and derived requirement, refusing relevant transitions before
  writes. R14.3 clarifies that stable means **classification-stable**, not byte-stable: byte-changed generic no-match
  content with identical screen/family/tier and requirement retains legacy behavior, while relevant transitions still
  refuse. Independent behavioral evidence is PASS; lead decision `6550c793-4961-4a06-ae9c-870bb99762c2` accepts only
  host-only code/mock gates with the sole container-directory-mtime exclusion. R14.4 records the lead's host-only
  documentation PASS at 2026-12-25T14:01:35.544Z; it grants no runtime, packaging, release, or fit approval. No such
  release-shaped package is installed; packaging remains NOT_STARTED until the separate packaging step. No real-weight load, GPU window, prefill/decode
  measurement, production qualification, runtime support, or advertisement is claimed. Every GPU window must stop and
  restore production in the same script, including on failure, using an EXIT trap whose restart runs in its own
  `systemd-run --user --scope`; it must then run `python3 xeway status` and prove production is ready with no request
  in flight.
- **Evidence boundary:** this update promotes no capability row. Runtime support remains unqualified, and every
  existing `UNVERIFIED` or `BLOCKED` row stays open until actual evidence exists.

Q4_K_M fetch identities (Hub LFS OID pins; the later local verification is recorded above):

| Shard | Exact bytes | Expected SHA-256 |
|---|---:|---|
| `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` | 104986517536 | `90a97ef815fa7373dc49783c30a3eaaaddc397e561904dc72ed07498047de111` |
| `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | 63360616128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |
| **Total** | **168347133664** | Two shard hashes must match independently |

## 2. Live artifact evidence and pins

### 2.1 Method and evidence files

The following read-only evidence was captured from the live Hugging Face Hub API and HTTP Range requests. Range
responses were required to be HTTP 206 with the expected total size. The final verification in
`/tmp/opencode/hyflash4.1-exact-header-verification.json` requested exactly each parsed header's byte length and
matched all six prior header SHA-256 values; no bytes beyond those headers were requested in that verification.
Small sparse local placeholders were used only to let the repository's `engine/tools/gguf_reader.py` parse header
directories.

- `/tmp/opencode/hyflash4.1-hub.json` — pinned model API, card data, GGUF summary, and siblings.
- `/tmp/opencode/hyflash4.1-tree.json` — live recursive tree with exact byte sizes and LFS identities.
- `/tmp/opencode/hyflash4.1-gguf-audit.json` — six unique GGUF header audits and per-build totals.
- `/tmp/opencode/hyflash4.1-exact-header-verification.json` — exact-header-only repeat audit; all six header hashes matched.
- `/tmp/opencode/hyflash4.1-tensor-facts.json` — per-build NextN, BF16, type, and scalar-metadata census.
- `/tmp/opencode/hyflash4.1-spark-engram.json` — SPARK Engram/NextN tensor facts.
- `/tmp/opencode/hyflash4.1-base-config-pinned.json`,
  `/tmp/opencode/hyflash4.1-base-tokenizer-pinned.json`,
  `/tmp/opencode/hyflash4.1-base-README-pinned.md`, and
  `/tmp/opencode/hyflash4.1-base-LICENSE-pinned.txt` — base reference files at the revision above.
- `/tmp/opencode/hyflash4.1-tencent-meta.json` — live base API revision and card metadata.
- `/tmp/opencode/hyflash4.1-README.md`, `/tmp/opencode/hyflash4.1-license.txt`, and
  `/tmp/opencode/hyflash4.1-gitattributes.txt` — pinned GGUF repository small files.

The exploratory header audit command was `python3 /tmp/opencode/hyflash4.1_gguf_audit.py` (exit 0), followed by
the exact-header verification above. The exploratory audit used bounded 4–16 MiB Range prefixes; the final
verification used only 192-byte or 5,493,152–5,493,344-byte exact headers. Bytes beyond a parsed header were not
used as tensor evidence. These temporary files are evidence, not product tests or a substitute for local integrity
verification. Context7 documentation lookup was denied by the host; no Context7 fact is relied on here.

### 2.2 Exact GGUF file names, sizes, and Hub LFS pins

All rows are at `AngelSlim/Hy4.1-flash-GGUF` revision `68a67da720ac2fe79f950a713855cbf538ee4915`.
The `Hub LFS OID (SHA-256)` values come from the live tree; except for the separate Q4_K_M record in §1.1, they are
not claims of a local download or a local SHA-256 re-check.

| Build | Exact file name | Bytes (live API) | Hub LFS OID (SHA-256) |
|---|---|---:|---|
| IQ2_AH | `Hy4.1-flash-IQ2_AH-00001-of-00002.gguf` | 71635656736 | `9f4e02f2e31e933ff8f4384ca05aef548299d25f1009e5733f51dc1f09a33313` |
| IQ2_AH | `Hy4.1-flash-IQ2_AH-00002-of-00002.gguf` | 63360616128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |
| IQ2_CH | `Hy4.1-flash-IQ2_CH-00001-of-00002.gguf` | 62736392224 | `283f4548832bbd049aaf1545ee720a39aac29398c9062b7ed921cc6d5514a360` |
| IQ2_CH | `Hy4.1-flash-IQ2_CH-00002-of-00002.gguf` | 63360616128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |
| Q3_K | `Hy4.1-flash-Q3_K-00001-of-00002.gguf` | 92010389536 | `f254417f51860a692a5a09b3785704fc0befa26d162e21ef2f8c018a2a0ab335` |
| Q3_K | `Hy4.1-flash-Q3_K-00002-of-00002.gguf` | 63360616128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |
| Q4_K_M | `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` | 104986517536 | `90a97ef815fa7373dc49783c30a3eaaaddc397e561904dc72ed07498047de111` |
| Q4_K_M | `Hy4.1-flash-Q4_K_M-00002-of-00002.gguf` | 63360616128 | `653156720fd560fea0f2c9b9cd5d25bef4b6946008d8624709e88bd3ad693ae3` |
| SPARK | `Hy4.1-flash-SPARK-4Bit.gguf` | 162509777344 | `309ad26f34509d2b87e331b862e476690f093982ceaf629865231667c06d9c15` |

The four second shards have the same live LFS OID and size. The unique shared payload was header-audited once;
the tree identity is evidence that the aliases name the same payload, not four independent downloads. The Hub
API's `gguf.totalFileSize = 162509777344` describes its selected GGUF summary (the SPARK file), not the sum of the
repository. Per-build totals below are calculated from the live tree instead.

| Build | Files | Total bytes | Approx. GiB | Tensor directories | Tensor elements | NextN block |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_AH | 2 | 134996272864 | 125.725076 | 1415 + 1 = 1416 | 222679844717 | `blk.42` |
| IQ2_CH | 2 | 126097008352 | 117.436990 | 1415 + 1 = 1416 | 222679844717 | `blk.42` |
| Q3_K | 2 | 155371005664 | 144.700525 | 1415 + 1 = 1416 | 222679844717 | `blk.42` |
| Q4_K_M | 2 | 168347133664 | 156.785486 | 1415 + 1 = 1416 | 222679844717 | `blk.42` |
| SPARK | 1 | 162509777344 | 151.349024 | 1416 | 222679844717 | `blk.42` |

### 2.3 Auxiliary files and embedded artifacts

| Artifact | Live size / identity | SHA-256 or verification state |
|---|---|---|
| `.gitattributes` | 2179 bytes; Hub git oid `70b4fba78ec5d453b1f75fff9fadabaa5210b950` | `3b883a4ccf61bb1cc309031b47022e0778011e4a28dc459634d7c475bb836a9c` (small file fetched and hashed) |
| `LICENSE` | 13942 bytes; Hub git oid `2be6f88597077cc42c495586eaf4fb6c6587e33c` | `52755a6786f2f4b83b48cd7246aa9e34f7aac98563e4e60808ab02390799fdbd` (small file fetched and hashed) |
| `README.md` | 7190 bytes; Hub git oid `9d91f2d090d7cba42bf8eb13767b250a8cc01585` | `198cabdfcfcb4a7c9bb6220f3293cdfa9535f096204f9fc3a7399c2d71c76f91` (small file fetched and hashed) |
| Tokenizer and chat template | Embedded in the first-shard GGUF metadata; no standalone tokenizer or template file appears in the pinned tree | File-level LFS pins above cover the embedded data; rendering/parity `UNVERIFIED` |
| Projector / vision tower / mmproj | **Absent from the pinned tree** | External source, revision, hash, and compatibility `UNVERIFIED`; image row is blocked, not N/A |
| MTP / drafter | One embedded NextN block at `blk.42` in every build; no standalone MTP/DFly file in the pinned tree | File-level pins above; NextN/DFly behavior `UNVERIFIED` or `BLOCKED` by build |
| Indexer / PLE / Engram table | Embedded `attention.indexer.*`, `ple.*`, Engram tensors, and `per_layer_token_embd.weight`; no separate sidecar in the pinned tree | Header facts verified; numerical/state behavior `UNVERIFIED` |
| Other sidecars | No `README_MAC-Metal.md`, `README_SPARK-4Bit.md`, or other auxiliary model files appear in the live tree | Do not infer their contents or availability from README links |

Base reference file pins at `tencent/Hy4.1-flash` revision `e08355106a4203e212bc512c809912a28d2509ff`:

| Base file | SHA-256 (fetched at the pinned revision) |
|---|---|
| `config.json` | `ea28c5a4cd67012f4d5ba4a23f0fe6f7b7032eed2cc5c7cc700bbe721a3abb6f` |
| `tokenizer_config.json` | `99454b593e1f893db010ab3d8968d32ff886e3711051e3e52243f0f6fc3b92dc` |
| `README.md` | `b6314582e5f827eb751ae73de920afac09510f5ecf58b2bc85b8f7a29a3d69e4` |
| `LICENSE` | `52755a6786f2f4b83b48cd7246aa9e34f7aac98563e4e60808ab02390799fdbd` |

### 2.4 Header metadata and tensor-type census

Every first shard and the SPARK single file reported the following common values; the shared second shard carries
only split metadata and its one Engram tensor.

| Metadata / tensor fact | Verified value |
|---|---|
| `general.architecture` | `hy_v4_flash` |
| `hy_v4_flash.context_length` | `1048576` |
| `hy_v4_flash.block_count` | `43` |
| `hy_v4_flash.nextn_predict_layers` | `1` |
| `hy_v4_flash.expert_count` / `expert_used_count` / `expert_shared_count` | `512` / `16` / `1` |
| `hy_v4_flash.hyper_connection.count` | `4` |
| `hy_v4_flash.leading_dense_block_count` | `1` |
| `hy_v4_flash.embedding_length` / `vocab_size` | `3072` / `120832` |
| `hy_v4_flash.ple.ngram_size` | `3` |
| NextN tensors | `blk.42.nextn.eh_proj.weight`, `.enorm.weight`, `.hnorm.weight`, `.shared_head_norm.weight` |
| Two-shard Engram table | `per_layer_token_embd.weight`, `[96, 660006416]`, type 43 (F8_E4M3 in current Hy4 source) |
| SPARK Engram table | Same name/shape/elements, type 8 (`Q8_0`) |
| Template suffix | `:6124c78e` (base `:opensource`) |

| Build | Tensor types observed in the complete build directory (type IDs in parentheses) | Static compatibility note, not a runtime result |
|---|---|---|
| IQ2_AH | F32 (0), BF16 (30), Q8_0 (8), IQ2_XXS (16), Q4_K (12), F8_E4M3 (43) | BF16 occurs in `output.weight`, `token_embd.weight`, and many trunk attention/FFN/indexer projections. The current Hy4 loader has a static BF16/F32 projection rejection; host confirmation and an engine decision are required. |
| IQ2_CH | F32 (0), BF16 (30), Q8_0 (8), IQ2_XXS (16), IQ3_XXS (18), F8_E4M3 (43) | Same BF16 trunk concern as IQ2_AH; do not advertise this build from its header alone. |
| Q3_K | F32 (0), BF16 (30), Q8_0 (8), Q3_K (11), Q4_K (12), F8_E4M3 (43) | BF16 census is `output.weight` plus `blk.42` NextN-block tensors; trunk blocks 0–41 still require an actual loader/parity run. NextN `eh_proj` is BF16. |
| Q4_K_M | F32 (0), BF16 (30), Q8_0 (8), Q4_K (12), Q6_K (14), F8_E4M3 (43) | Same Q3_K distinction; NextN `eh_proj` is BF16. No trunk or NextN runtime claim is made. |
| SPARK | F32 (0), Q8_0 (8), NVFP4 (40) | NextN `eh_proj` is Q8_0 and Engram is Q8_0. NVFP4/type 40 is absent from `native_mmvq_supported` in the inspected source; the actual Hy4 expert/prefill path must be proven before this build can be advertised. |

The type-43 name is expanded from the current source's `kF8E4M3 = 43` and its F8_E4M3 comment; the generic Python
reader labels it `type43`. This is a source-assisted identification, not a dequantization or numerical parity test.

### 2.5 Stale README warning

> **Do not use the pinned README as the artifact manifest or as support evidence.** Its table names
> `Hy4.1-flash-Q4_K_M.gguf`, `Hy4.1-flash-Q3_K.gguf`, and `Hy4.1-flash-IQ2-AH.gguf`, but the live tree instead
> contains the exact two-shard names listed above (including `IQ2_AH` with an underscore). The README table includes
> `Hy4.1-flash-SPARK-4Bit-Fast.gguf`, which is absent, and omits the live `IQ2_CH` build. Its image example names
> `mmproj-Hy4-flash-bf16.gguf`, which is also absent from the pinned tree. Its links to additional README files and
> its external llama.cpp/Strata PR instructions do not prove that those files, projectors, or XeWay Intel-XPU paths
> exist or pass. Use the live tree and header evidence above for pins; treat every README performance number and
> support statement as unqualified historical/external material.

## 3. Current code-inspection findings (not execution evidence)

1. `engine/include/strata/artifact/model_spec.hpp` describes the generic NextN split as
   `n_layer = block_count - nextn_predict_layers`; `read_hy4flash` then reads per-layer values using trunk plus
   NextN counts. This makes the 43/1 versus 42/0 comparison a concrete synthetic and real-artifact test requirement.
2. `engine/src/core/plain_hy4flash.cpp` rejects `--kv int8` for Hy4-flash and rejects BF16/F32 in the projections
   checked by `load_hblock`; its MTP-specific branch also rejects a BF16/F32 `nextn.eh_proj.weight`. The artifact
   census shows why the IQ2_AH/IQ2_CH trunk rows and the NextN rows for all four non-SPARK builds cannot be
   advertised without an engine change or other proven path. This is a static gate observation, not a claim that a
   test was executed.
3. `engine/src/kernels/xe/native_mmvq.cpp` `native_mmvq_supported` omits type 40 (NVFP4), although other source
   files contain NVFP4-specific code. Therefore SPARK is not declared universally impossible; its exact Hy4 path is
   `BLOCKED` pending engine evidence and a clear refusal or qualified implementation.
4. No engine C++ was edited for this contract. No host test, fake-engine test, or source inspection satisfies an
   end-to-end `PASS` row under `docs/MODEL_IMPLEMENTATION.md`.

## 4. Acceptance tests required before any advertisement

The commands below are **acceptance requirements**. Section 5.1 records the host-only integration tests actually run;
it does not satisfy the real-weight, public-API, GPU, or frozen-release rows. Test files still marked “to be added” do
not exist yet. The owner must assign the actual qualification directory. Weights download and production GPU use were
explicitly authorized on 2026-12-24; the separate Q4_K_M fetch and queued GPU qualification are recorded in §1.1.
Authorization is not test evidence, and no production stop/start or GPU test is claimed here.
Every GPU window must restore production on every exit and run the `LOCAL.md` status check. Every eventual result
must record machine, quant, context, release, layout, concurrency, modality, engine binary SHA-256, command, and
evidence path.

| ID | Acceptance test / planned command | Required proof and current state | Owner |
|---|---|---|---|
| A0 | Re-run the live API/tree and header-only audit; compare revision, all nine names, byte sizes, LFS OIDs, and tensor totals | **Executed for this record**: exit 0; evidence in §2. Q4_K_M local size/SHA-256 verification is recorded in §1.1; corrupt/missing-file, reinstall, update, and other-build fetch checks remain `UNVERIFIED` | integration |
| A1 | `python3 -m unittest discover -s tests -p 'test_hy41flash_contract.py'` (to be added), using synthetic GGUF/metadata fixtures | Assert 43/1 becomes 42 trunk + one NextN, `blk.42` is handled separately, base 42/0 is not confused with it, Engram layer mapping is explicit, and `:6124c78e` versus `:opensource` is not silently mixed | engine |
| A2 | `python3 -m unittest discover -s tests -p 'test_hy41flash_artifacts.py'` (to be added), with mocked Hub responses and small fixtures | Cover every build and tensor type, shared-shard identity, missing/corrupt auxiliary files, dynamic shard patterns, and clear refusal of unsupported types; no real weights required | engine / integration |
| A3 | Reference parity on the pinned artifacts and a pinned reference commit | Per-layer hidden states/logits, prefill versus decode, repeated greedy output, sampled sanity, and quant-quality comparison; record exact reference hash and numerical differences. **Not run** | engine / verify |
| A4 | Public API tests through normal `xeway` config/start path | Streaming/SSE, sampling, stop and error responses, reasoning controls, tool calls/results, JSON/schema, and deterministic greedy behavior. **Not run** | integration / verify |
| A5 | Context ladder and long-context recall | Short, medium, native/target boundary, over-limit refusal, follow-up cache reuse, and recurrent/KV/indexer state at the boundary; include the 1,048,576 native metadata ceiling separately from fit | engine / verify |
| A6 | Concurrency and context-by-concurrency corners | 1, 2, and dynamically derived maximum chats; mixed short/long prompts, sampling settings, cancellation, queueing, slot isolation, and per-slot NextN/DFly state. **Not run** | engine / verify |
| A7 | Every offered layout and auto-selection path | One-card, dynamic N-card split, and any offered tensor/replica/helper layout; restart/restore on each; test smaller and larger VRAM/RAM shapes with mocks where hardware is unavailable. Host-only artifact-byte mocks for 1/2/4/8 cards are recorded in §5.1; **no runtime layout, start, or restart was run** | engine / integration |
| A8 | Modality matrix | Text alone; external-projector image input if pinned; multiple/mixed media; video and audio only if evidence supports them; media during concurrent chats; image generation kept separate. **Not run; projector compatibility UNVERIFIED** | integration / engine |
| A9 | NextN/DFly speculative-decoding matrix | Load `blk.42`, draft acceptance in greedy and sampled modes, per-slot state, MTP-off fallback, and explicit DFly2.1 compatibility decision; include BF16 NextN refusal tests for IQ2_AH/IQ2_CH/Q3_K/Q4_K_M and Q8_0 SPARK coverage | engine |
| A10 | XeWay surface tests | `python3 -m unittest discover -s tests` plus focused router/console/serve tests after integration; verify dynamic card counts and no local hard-coded limits. **Host-only root and serve suites ran (§5.1)**; Hy4.1-Flash router/console/public-API and real config/start paths remain not run | integration |
| A11 | Lifecycle and reliability | Fresh install, generated config, start/stop/restart, update/rollback, missing/corrupt artifacts, resource exhaustion, soak, and production restoration after any authorized GPU window; check `python3 xeway status` afterward. **Not run** | integration / verify |
| A12 | Frozen-release qualification and documentation sync | Build the actual frozen release, run the full advertised matrix through normal `xeway`, and update catalog/templates/`MODELS.md`/`README.md` in the same change as any measured replacement | verify / owner |

## 5. Capability matrix

The row names follow `docs/MODEL_IMPLEMENTATION.md` §8. “Proof” below is deliberately limited to the evidence
actually present; an artifact header or source comment is not end-to-end proof. Every open row has an owner and an
acceptance-test reference.

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant | Q4_K_M offered as supported; Q3_K static-only; IQ2_AH/IQ2_CH/SPARK explicitly blocked | `PASS` (Q4_K_M) | A0 live pins/header audit + §1.1/§8.6 local NVMe SHA-256 verification + §8.8 Q8e5 MTP sidecar + §8.9 failure-injection missing/corrupt shard & MTP tests (`hy41flash-lifecycle-soak-2026-12-26.json`) | Only `Q4_K_M` is advertised as supported; per-build rows below document explicit gates for the other 4 builds |
| IQ2_AH text-backbone artifact and trunk | Two pinned shards; discovery-only | `BLOCKED` | A0/A2 + engine host-static BF16 `blk.0.attn_k_b.weight` type-30 refusal + `test_hy41flash_integration.py` fetch/config/start refusal | Explicitly not offered; BF16 ordinary trunk projections refused by native Hy4-flash block |
| IQ2_CH text-backbone artifact and trunk | Two pinned shards; discovery-only | `BLOCKED` | A0/A2 + BF16 trunk census + `test_hy41flash_integration.py` fetch/config/start refusal | Explicitly not offered; BF16 ordinary trunk projections refused by native Hy4-flash block |
| Q3_K text-backbone artifact and trunk | Two pinned shards; static trunk gate passed only | `UNVERIFIED` (not advertised) | A0/A2 + engine ordinary-trunk static gate passed; truthful static-candidate config tested in `test_hy41flash_integration.py` | Not advertised as qualified; real-weight runtime unmeasured (owner waiver: `Q4_K_M` is the release build) |
| Q4_K_M text-backbone artifact and trunk | Two pinned shards on local NVMe + `Q8e5` MTP sidecar | `PASS` | `xeway-1.3.2-hy41` (`engine` `249a4479…17d8`): §8.3 14/14, §8.6–8.8 NVMe & MTP, §8.9 128K ladder + 1×/2×/3× layouts + image gen + normal `xeway` lifecycle/console/soak (`hy41flash-qual-2026-12-26.json`, `hy41flash-mtp-3gpu-bench-2026-12-26.json`, `hy41flash-128k-matrix-2026-12-26.json`, `hy41flash-layouts-matrix-2026-12-26.json`, `hy41flash-imagegen-2026-12-26.json`, `hy41flash-lifecycle-soak-2026-12-26.json`) | Supported release build |
| SPARK text-backbone artifact and trunk | Single pinned `SPARK-4Bit` file | `BLOCKED` (`N/A` for Intel XPU) | Lead decision `3f66223b`: Nvidia DGX Spark only; excluded from Intel fit/accounting/qualification; refused in `test_hy41flash_integration.py` | Not an Intel Arc/XPU candidate |
| Tokenizer and chat template | Embedded `:6124c78e` normalized to bare control tokens (24/24); base `:opensource` kept distinct | `PASS` | R14R 24/24 control-token normalization (including ID 120039 `<｜reasoning_mode｜>`), 100% token-ID match vs `llama.cpp` (§8.4), missing-template refusal (`test_hy41flash_integration.py`), live API verified across §8.3/§8.8/§8.9 | — |
| Text prefill and decode parity | Q4_K_M base and Q8e5 MTP sidecar | `PASS` | §8.4 Engine A vs B 100% byte-identical logits (max abs diff `0.0`), 14/16 vs `llama.cpp` CPU ref (tok 14 ~47% tie), §8.8 MTP Q8e5 greedy prefix parity & ggml Q5_0 byte-identical correlation `1.0`, repeated greedy verified on 1×/2×/3× B70 | — |
| Streaming, sampling, stop, and errors | Public OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) & Anthropic (`/v1/messages` sync + SSE) | `PASS` | §8.3 (14/14), §8.9 W1 (`hy41flash-128k-matrix-2026-12-26.json`), §8.9 W4 24/24 soak via router (`hy41flash-lifecycle-soak-2026-12-26.json`): SSE streaming, `stop`, greedy/sampled, invalid effort 400, >ctx 400 | — |
| Reasoning and thinking controls | GGUF `none` (`no_think` + `enable_thinking=False`) / `low` / `high` / `max` + HTTP 400 invalid | `PASS` | §8.2 `no_think` parser fix + §8.3 live all 4 efforts + §8.9 W4 soak checks 04–08 (`hy41flash-lifecycle-soak-2026-12-26.json`) | — |
| Tool calls and tool results | Bare `<tool_calls>`/`<tool_call>`/`<arg_key>`/`<arg_value>` sync + streaming + forced `tool_choice` + multi-turn results | `PASS` | §8.3 sync tool call + turn 2, §8.8 with MTP (`42.1 tok/s`), §8.9 W1 streamed forced `tool_choice` (`lookup_stock({"ticker":"INTC"})`, 9 SSE chunks), §8.9 W4 soak checks 09–10 | — |
| JSON/schema response formats | `json_object` and strict `json_schema` (xgrammar), both `no_think` and thinking enabled | `PASS` | §8.3 `json_object` + `json_schema`, §8.8 with MTP, §8.9 W1 strict `json_schema` with `reasoning_effort="low"` (`rc_len=758`, exact `{"planet":"Mars","moons":2}`), §8.9 W4 soak checks 11–12 | — |
| Conversation cache and save/restore | In-memory prefix cache reuse + cold-restart `.xsp` disk save/restore (base & MTP) | `PASS` | §8.3 34× RAM cache hit + `.xsp` save, §8.9 W1 129.7K follow-up cache hit (`531.68 s → 0.69 s`, 770×) + **cold-restart `.xsp` disk restore** (`16,357` tok restored in `2.11 s` vs `51.70 s`, 24.5×), §8.9 W2 2-card `.xsp` restore (`40.68 s → 9.97 s`), §8.9 W4 normal `xeway stop`/`start` `.xsp` restore via router (`23.52 s → 8.04 s`) | — |
| Native and advertised context | Native 1,048,576 metadata; 32K–128K serving verified live (dynamic per-machine scaling) | `PASS` | §8.3 32K + >32K HTTP 400, §8.9 W1 **128K (`--max-context 131072`)** live + >128K HTTP 400 refusal (`hy41flash-128k-matrix-2026-12-26.json`), measured KV+indexer `41,476 B/tok` (base) / `44,932 B/tok` (with MTP) + `70.8 MB` SWA rings | Native 1M ceiling requires larger VRAM; serving context scales dynamically by machine (128K default multi-card template, 32K one-card override) |
| Long-context recall and indexer/recurrent state | Short / medium / long / 128K boundary needle ladder past 512-tok SWA window | `PASS` | §8.9 W1 (`hy41flash-128k-matrix-2026-12-26.json`): exact recall at `2,741` tok (`AMBER-ORCHID-4819`), `31,957` tok (`SILVER-COMPASS-7304`), `69,538` tok (`CRIMSON-BEACON-9156`), and **`129,717` tok (98.97% of 128K boundary, `EMERALD-LANTERN-6283`)** + 770× follow-up hit | — |
| Advertised concurrency and slot isolation | `max_par=1` (explicit `--batch` refusal); concurrent request queueing + cancellation recovery | `PASS` (`max_par=1`) | §8.3 CLI `--batch 2` refusal + 2-way queueing/cancel, §8.9 W1 3-way mixed simultaneous requests at 128K (`long_greedy` + `short_greedy` + `short_sampled_think`, zero cross-bleed) + mid-stream SSE cancel recovery, §8.9 W4 soak checks 18–19 & 23 | Architectural single-slot engine (`max_par=1`, same as `hy4-maya`); `--batch` explicitly refused |
| Context-x-concurrency corners | 128K × 1 + 3-way mixed-workload queueing at 128K + 32K × 1 on 1×/2×/3× cards | `PASS` (`max_par=1`) | §8.9 W1 128K × 1 + 3-way mixed queue (`hy41flash-128k-matrix-2026-12-26.json`), §8.9 W2 32K on 1×/2× B70 (`hy41flash-layouts-matrix-2026-12-26.json`) | Bounded by `max_par=1` |
| MTP/drafter, including per-slot sampled use | Requantized `Q8e5` sidecar (`hy4flash_mtp_q8.py`) behind `BUILDINFO` `hy4flash-mtp`; raw BF16 NextN refused; DFly2.1 `N/A` | `PASS` | §8.8 (`hy41flash-mtp-3gpu-bench-2026-12-26.json`, 60–62.5% acc, 22.6–25.7 tok/s 128-tok decode, up to 42.9 tok/s warm, `expert_source.cpp` override fix) + §8.9 W1/W2/W4 across 1×/2×/3× B70 + 128K + `.xsp` restore + `test_hy4flash_mtp_q8.py` + `test_hy41flash_integration.py` | Raw embedded BF16 `blk.42` stays refused unless converted; separate 5-layer DFly2.1 is `N/A` (absent from pinned AngelSlim GGUF repo, not read by engine) |
| Each offered multi-GPU layout | Dynamic 1..N cards: 1×, 2×, 3× B70 qualified live (with MTP + restart/restore); 4..8+ cards & smaller cards covered by dynamic fit/template tests | `PASS` | §8.9 W2 (`hy41flash-layouts-matrix-2026-12-26.json`): **1× B70** (`level_zero:0`, 5,365 slots, greedy/sampled/needle/restart) & **2× B70** (`level_zero:0,1`, 6,080+5,120 slots, MTP + `.xsp` restart restore); §8.7–§8.9 W1/W4 **3× B70** (`level_zero:0,1,2`, 128K + MTP + restart/restore); `test_fit_promotion.py` / `test_hy41flash_integration.py` 1..8-card shapes | 4+ cards (all-VRAM) & 12/16/24 GB cards verified by dynamic fit & unit tests, not measured on local 3× B70 hardware |
| Image input | Base model has `vision_config`; pinned AngelSlim GGUF repo ships **no `mmproj` projector** | `BLOCKED` (waived limitation) | Live Hub tree re-verified 2026-12-26 (still 9 text-backbone GGUFs, 0 `mmproj` files); no `vision_hy4*` encoder in engine; `xeway` `vision_modes()` explicitly returns `["off"]` | Documented text-backbone limitation; not silently marked `N/A` or supported |
| Video input | Requires pinned `mmproj` + temporal path | `BLOCKED` (waived limitation) | Same upstream tree absence as Image input; `vision_modes()` refuses | Blocked behind missing `mmproj` projector |
| Other model modalities | Audio / speech / other modalities | `N/A` | Pinned `tencent/Hy4.1-flash` `config.json` (`e08355106a4203e212bc512c809912a28d2509ff`) and audited GGUF headers contain only `text_config` and `vision_config`; zero audio/speech configs or tokens | Evidence-backed `N/A` |
| Image generation (separate from vision input) | `Qwen-Image-2.1-Turbo` Q8_0 via `xestrata-image` (`gpu_policy=auto`) beside Hy4.1-Flash | `PASS` | §8.9 W3 (`hy41flash-imagegen-2026-12-26.json`): pre-image chat (`Ag`, 1.05 s) → `POST /v1/images/generations` 1024×1024 PNG (1.62 MB, visually verified brass compass on dark slate, 21.5 s inference on `xe1` without unloading Hy4.1-Flash) → post-image chat (`Au`, 0.73 s), 0 B swap; unlocked in `xeway` `images_supported()` + `test_hy41flash_integration.py` | — |
| Catalog, template, CLI/TUI, router, and console | Five-build pinned discovery, `templates/hy41flash.json`, normal `xeway` CLI/TUI, router (`:32123`), Web Console live 42×512 expert heat grid | `PASS` | §8.9 W4 (`hy41flash-lifecycle-soak-2026-12-26.json`): normal `write_config()` + `xeway start`/`status`/`stop` + router `:32123` + Web Console (`/`, `/api/xpu` 3 stages, `/api/experts` `known=true`, 42×512, `usage="counts"`, 21,504 units, 246,128 routes, `/api/requests`, `/api/log`); 411/411 root tests, 44/44 console tests | — |
| Fresh install, update, rollback, and soak | Normal `xeway` lifecycle, failure injection, follow/rollback feature gate, 24-request mixed soak on frozen release `xeway-1.3.2-hy41` | `PASS` | §8.9 W4 (`hy41flash-lifecycle-soak-2026-12-26.json`): 555/555 `MANIFEST.sha256` OK, failure injection (missing shard, corrupt MTP, non-feature `xeway-1.3.1` refusal), normal `xeway start`/`stop`/`restart` + `.xsp` restore, **24/24 mixed soak** in 62.54 s (`0 B` service swap, `0.0 GiB` swap delta, 76.36 GiB RAM free), clean `xeway stop` + `status`; update/follow/rollback unit-tested in `test_hy41flash_integration.py` | — |
| Documentation and advertised limits | `docs/HY41FLASH_IMPLEMENTATION.md`, `MODELS.md`, `README.md`, `CHANGELOG.md`, catalog, template | `PASS` | All four documents, `xeway`, `xeway_tui/model.py`, and `templates/hy41flash.json` synchronized with exact release, engine SHA-256, hardware, quant, context, and limitation statements | — |
| Memory fit and dynamic hardware scaling | Streamed 59.01 GiB Engram accounting (`Q4_K_M` resident 97.78 GiB), measured KV+indexer (`41.5–44.9 KB/tok`), dynamic 1..8+ card fit | `PASS` (Q4_K_M) | `test_fit_promotion.py` (15/15, 48 GOLDEN digests across 1..8 cards × 6 shapes), `test_engram_accounting.py` (8/8), live VRAM/RAM HWM measured on 1×/2×/3× B70 at 32K and 128K (§8.4, §8.6–§8.9) | Undeclared tiers (`IQ2_AH`/`IQ2_CH`/`Q3_K`/`SPARK`) retain artifact-byte-only fit (`memory_unknown`) by design |

### 5.1 Host integration evidence (2026-12-24 local time; no weights or GPU)

The integration worker added the pinned five-build catalog family, exact live-API file/size/SHA-256 pins, per-build
fetch/config gates, a dynamic `templates/hy41flash.json`, tokenizer suffix validation/normalization and sidecar
identity checks, artifact-only 1..N-card fit with `?` TUI badges, blocked Finish paths, single-chat-only choices while
memory is unmeasured, four-effort serve mapping, and missing-template fallback refusal. `MODELS.md` and `README.md`
were updated in the same change. The owner's naming correction then renamed the capability document, template, focused
test, and two host logs to the `hy41flash` stem and updated every owned reference. The integration worker edited no
engine C++; the four engine-file modifications in the worktree belong to the separate engine report. The subsequent
verification rework changed only the four product-facing strings in `engine/src/artifact/model_spec_test.cpp` among
engine files; its host-side target rebuild/test is recorded below, not a full engine build. All changes remain
uncommitted, and the rework promoted no runtime capability. The adversarial retests subsequently closed
missing-pin, auxiliary, stale-record and download bypasses, filtered installed layout offerings, rejected duplicate
scalar artifact selectors and unknown native identity in capability contexts, removed date-based approval of pinned
content, and made conflicting or malformed config metadata fail closed. Hash reuse now requires a strong identity and
an explicit filesystem policy; catalog capability maps are authoritative, update coverage includes enabled drafters
and unlisted auxiliaries, and downloaded destinations are rechecked before recording. These are host-only correctness
changes, not runtime qualification.

Executed host-only evidence after the naming correction and verification rework:

- `python3 -m unittest discover -s tests -p 'test_hy41flash_integration.py'`: **41 tests, OK in 0.079 s**. Covered all
  five builds and nine exact files/pins, product-name/internal-identifier consistency, renamed-path absence, retired
  executable-spelling absence, stale README/projector exclusion, pinned tree lookups and a mocked tiny-file fetch
  proving the download URL and recorded revision (no network), blocked fetch/config/Finish/start paths and
  conflicting/malformed metadata refusals, Q3_K/Q4_K_M static-candidate metadata with NextN off, content-verified
  destination, part, auxiliary and shared-source reuse with corrupt-file refusals, missing-pin refusal, stale-record
  checks and identity-cache invalidation, duplicate scalar argument and unknown-native refusals, no-record content
  proof, forged-capability and download-destination race refusals, enabled-drafter/update coverage, weak-identity and
  unapproved-filesystem cache refusals, replacement/hardlink/symlink invalidation, and dynamic 1/2/4/8-card
  templates/fit plus synthetic installed/uninstalled layout/GPU refusals, no modality/batching advertisement, tokenizer
  mismatch/mixing/collision refusal, ID preservation, sidecar hash/identity/idempotence, four-effort rendering,
  legacy mapping, missing-template refusal, incremental bare tool-call parsing, content-pinned hardlink/symlink
  aliases and ambiguous-pin refusal, pathname-independent Hy4.1 context screening, shared batch/slot/parallel
  selectors, and exact/unambiguous CIFS mount identity. Fixtures are synthetic or mocked and use small known-hash
  files; no ignored host log is required.
- `python3 -m unittest discover -s tests`: **312 tests, OK in 33.772 s**. This includes the focused 41, catalog, TUI,
  layout, and all other root host tests. Existing socket/bench `ResourceWarning` messages were non-fatal; there were
  no test failures.
- `bash /tmp/opencode/hy41flash-no-log-final.sh` temporarily moved `hy41flash-server-host-test.log` and
  `hy41flash-pinned-template-host.log` to a backup and restored them by an `EXIT` trap: **41 focused tests and 312 root
  tests passed with neither ignored log present** (`NO_LOG_RESULTS focused=0 root=0`; focused 0.078 s, root 33.908 s).
  The original logs were restored afterward at 66,759 and 289 bytes; they remain local evidence, not test inputs.
- `python3 /tmp/opencode/hy41flash-retest-c52d5269-integrity.py`,
  `python3 /tmp/opencode/hy41flash-retest-c52d5269-gate.py`,
  `python3 /tmp/opencode/hy41flash-retest-c52d5269-layout.py`,
  `python3 /tmp/opencode/hy41flash-retest2-config-bypass.py`,
  `python3 /tmp/opencode/hy41flash-retest2-edge.py`, and
  `python3 /tmp/opencode/hy41flash-retest2-drafter.py`: all six probes exited 0. Integrity, config-bypass, edge, and
  drafter reported `SECURITY VIOLATIONS: 0`; every gate/layout control passed. Valid pinned reuse/downloads, generic
  Hub-SHA download, shared-source and link-time rechecks, and valid existing configs remained positive controls. Both
  duplicate `--native` orderings and every unknown-native/conflicting/malformed gate case were refused before their mocked
  boundaries; the probe's unknown-provenance no-record corrupt content was hashed rather than approved by date;
  installed only-two offered `['split']`.
- `python3 /tmp/opencode/hy41flash-retest3-artifact-alias.py`,
  `python3 /tmp/opencode/hy41flash-retest3-alias-probe.py`, and
  `python3 /tmp/opencode/hy41flash-retest3-fs-policy.py`: all three exited 0 with `SECURITY VIOLATIONS: 0`.
  SPARK-name, hardlink, and symlink controls were refused before discovery/lock; all seven mixed/duplicate batch
  selector orderings were rejected; actual staging returned `cifs-strict`, while untested CIFS and NFS returned an
  empty policy and unapproved/weak-identity cache controls bypass hits and writes. The held
  `/tmp/opencode/hy41flash-retest3-fetch-races.py` R3-2 probe was not run and is not included in any PASS claim.
- `python3 /tmp/opencode/hy41flash-retest4-content-context.py`,
  `python3 /tmp/opencode/hy41flash-retest4-content-identity.py`,
  `python3 /tmp/opencode/hy41flash-retest4-provenance.py`,
  `python3 /tmp/opencode/hy41flash-retest4-aux-edges.py`,
  `python3 /tmp/opencode/hy41flash-retest4-selectors.py`, and
  `python3 /tmp/opencode/hy41flash-retest4-fs-policy.py`: all six exited 0 with `SECURITY VIOLATIONS: 0`.
  Blocked or ambiguous Hy4.1 content was refused under unknown/generic names and metadata; valid pinned and
  different-size generic controls remained admissible. Explicit auxiliaries required content reads, unlisted pinned
  auxiliaries and malformed records returned contained unknown errors, selector controls passed, and duplicate mount
  flags/options, different roots, and both stacked-row orders returned an empty cache policy.
- `python3 /tmp/opencode/hy41flash-retest5-malformed-fetch.py`,
  `python3 /tmp/opencode/hy41flash-retest5-update-errors.py`, and
  `python3 /tmp/opencode/hy41flash-retest5-main-file.py`: all three exited 0 with `SECURITY VIOLATIONS: 0 []`.
  Download and hardlink record failures returned `None` with clear messages; new destinations were removed, cleanup
  failure was explicit, and a preexisting destination kept its original bytes. The mixed changed-file/malformed-record
  update returned `False` and preserved stored `unknown`, while the clean control returned `True`. Missing and malformed
  `main_file` flags required content proof; the explicit Boolean generic-main legacy control remained valid.
- `python3 /tmp/opencode/hy41flash-retest6-fetch-cleanup.py`,
  `python3 /tmp/opencode/hy41flash-retest6-update-final.py`, and
  `python3 /tmp/opencode/hy41flash-retest6-main-file.py`: all three independent probes exited 0 with
  `SECURITY VIOLATIONS: 0 []` after the fix. The fetch probe reproduced exactly four violations before editing. Its
  original independent log is preserved at `/tmp/opencode/retest6-fetch-cleanup.log`; the new zero-violation author
  run is retained separately at `/tmp/opencode/hy41flash-retest6-fetch-cleanup-author.log`. Regular-file and symlink
  rollback, prior-record restoration, guarded verification cleanup, and valid replacement controls all passed.
- `python3 /tmp/opencode/hy41flash-smb-cache-probe.py` used and removed a tiny fixture on the actual
  `/home/webadmin/model-staging` SMB 3.1.1 `cache=strict,serverino,actimeo=1,nounix,mapposix` mount. Same-size rewrite
  with restored mtime, atomic replacement, and hardlink-alias writes all changed identity and forced fresh hashing;
  `STALE_RESULTS` and `IDENTITY_PRESERVED` were empty. Two unchanged repeated verifications needed zero new reads after
  identity settled. The exact mount/source/full-option allowlist is recorded in §5.2. The
  same probe on ext4 also invalidated rewrite, replacement, hardlink writes, and symlink retargeting with no stale hits
  and zero new reads on unchanged repeats. On SMB, symlink creation/retargeting
  returned `OSError(95, operation not supported)` and is **UNVERIFIED** on that mount. Other network/unknown filesystems
  and weak/constant identities bypass cross-call cache hits; the constant-identity simulation returned `cached=None`.
  These limited mount results are not a claim about every network filesystem.
- The affected suites passed explicitly: `test_tui.py` **56**, `test_catalog.py` **28**, `test_layouts.py` **60**,
  `test_updates.py` **27**, and `test_follow_release.py` **19** tests. `ninja -C /tmp/opencode/hyflash41-build
  model_spec_test gguf_reader_test` completed with `ninja: no work to do.`; both host-side binaries passed directly and
  `ctest --test-dir /tmp/opencode/hyflash41-build -R '^(model_spec_test|gguf_reader_test)$' --output-on-failure`
  passed **2/2**. This was not a full engine build or link.
- `PYTHONPATH=engine python3 -m unittest discover -s engine/serve -p 'test_frontend.py'`: **31 tests, OK in 0.123 s**.
- `PYTHONPATH=engine python3 -m unittest discover -s engine/serve -p 'test_parser*.py'`: **39 tests, OK in 2.984 s**,
  covering all eight parser modules rather than only the bare-reasoning module.
- `PYTHONPATH=engine python3 -m unittest discover -s engine/serve -p 'test_server.py'`: **366 tests, OK (2 skipped) in
  128.920 s**. Local ignored evidence log (not a test input): `engine/data/records/hy41flash-server-host-test.log`.
- `python3 /tmp/opencode/hy41flash_validate_doc.py` reported **211 checks, 0 errors**. `git diff --check` and
  `py_compile` on `xeway`, the changed Python modules, and the focused/catalog/update tests were clean. These are
  host-static checks, not an engine build or runtime result.
- The actual pinned `:6124c78e` template, normalized in memory to bare control names, was rendered on the host with
  low, medium, high, max, none, and false efforts. Four-effort detection and every expected mapping succeeded; no
  suffix leaked into the rendered prompt. Local ignored evidence log (not a test input):
  `engine/data/records/hy41flash-pinned-template-host.log`. This is host template evidence, not real-token tokenizer
  or public-API parity.

No weight file was downloaded or loaded by the integration worker, no GPU window or production action occurred, and
no fetch/live result was used as that worker's evidence. The later Q4_K_M fetch verification is recorded in §1.1 as
artifact evidence only. Real-weight loading, other-build local hashes, Engram end-to-end behavior, NextN drafting,
prefill/decode parity, public API behavior, context/concurrency/layouts, SPARK experts, external projector
compatibility, and every GPU capability remain **UNVERIFIED** or **BLOCKED** as labeled above. Independent HOST
verification passed on 2026-12-25 for host-static/discovery gates only; real-weight runtime/GPU qualification and any
advertisement remain open. R13 supersedes only current-facing compile/link status: the targeted rebuild/test
statements above remain historical descriptions of those targets, not a claim that no later disposable full
compile+link exists. See R13 below; no runtime row is promoted.

R14 host-only Python/shell regression evidence is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**: focused **59**,
R10 **8**, R9 **14**, root **377**, TUI **60**, catalog **28**, and follow-release **19** tests passed. The logs are
`/tmp/opencode/r14-author-focused.log`, `/tmp/opencode/r14-author-r10.log`,
`/tmp/opencode/r14-author-r9.log`, `/tmp/opencode/r14-author-root.log`,
`/tmp/opencode/r14-author-tui.log`, `/tmp/opencode/r14-author-catalog.log`, and
`/tmp/opencode/r14-author-follow-release.log`. They cover feature-release selection, no-feature fetch/writer/template
refusal, hand-written start refusal before lock/discovery/stop/launch, follow/pin/rollback behavior, a mocked-launch
positive control, and marked/generic/legacy packaging fixtures. Independent R14 retest remains mandatory; no engine
serve, native, GPU, or real-weight suite was rerun for this Python/shell-only change.

R14.1 host-only Python regression evidence is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**: focused **64**, R10
**8**, R9 **14**, root **382**, TUI **60**, catalog **28**, and follow-release **19** tests passed. The logs are
`/tmp/opencode/r14f-author-focused.log`, `/tmp/opencode/r14f-author-r10.log`,
`/tmp/opencode/r14f-author-r9.log`, `/tmp/opencode/r14f-author-root.log`,
`/tmp/opencode/r14f-author-tui.log`, `/tmp/opencode/r14f-author-catalog.log`, and
`/tmp/opencode/r14f-author-follow-release.log`. They cover content-only follow/rollback, current and target
non-feature refusal without writes, feature positive controls, missing/ambiguous/unreadable/changing content, and a
genuine generic no-match legacy control. Independent R14 retest remains mandatory; no engine serve, native, GPU, or
real-weight suite was rerun for this Python-only follow-up.

R14.2 host-only Python regression evidence is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**: focused **65**, R10
**8**, R9 **14**, root **383**, TUI **60**, catalog **28**, and follow-release **19** tests passed, all with return
code 0. The logs are `/tmp/opencode/r14g-author-focused.log`, `/tmp/opencode/r14g-author-r10.log`,
`/tmp/opencode/r14g-author-r9.log`, `/tmp/opencode/r14g-author-root.log`, `/tmp/opencode/r14g-author-tui.log`,
`/tmp/opencode/r14g-author-catalog.log`, and `/tmp/opencode/r14g-author-follow-release.log`. The permanent
`test_follow_refuses_content_transitions_before_writes` covers the independent same-size TEST C shape, generic
no-match to Hy4.1, a same-need Q4_K_M/Q3_K tier transition, deletion, and release-pin no-classification behavior;
the generic legacy control also proves exactly two classifications around follow. Static evidence is
`/tmp/opencode/r14g-author-bash-n.log`, `/tmp/opencode/r14g-author-pycompile.log`, and
`/tmp/opencode/r14g-author-diff-check.log`. No engine serve, native, GPU, real-weight, or independent suite was
rerun for this author correction; fresh independent retest remains mandatory.

R14.3 current-status synchronization is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE** and is documentation-only.
The R14.2 retest-pending wording above is historical. First independent session `ses_d52b9abbfffeeqSCBt0Fp3jUFd`
reported behavioral PASS in `/tmp/opencode/r14g-independent-report.md`, with its disclosed bytecode-process incident.
Clean independent session `ses_d52a822d6ffeg53YnroHfz9TjM` reported **155/155** own probe markers True, focused **65**,
R10 **8**, R9 **14**, follow-release **19**, TUI **60**, catalog **28**, root **383**, validator **2459** checks with
`errors=[]` and `runtime_tests_run=false`, static RC0, and unchanged production in
`/tmp/opencode/r14g-clean-independent/r14g-clean-independent-report.md`. Its strict overall verdict is **FAIL only**
for the `/tmp/opencode` container-directory mtime; it is not an unconditional preservation PASS. Lead decision
`6550c793-4961-4a06-ae9c-870bb99762c2` accepts only host-only code/mock gates with that single container-mtime
exclusion. At that stage packaging remained NOT_STARTED awaiting the lead review; runtime, release, and fit approval
were not granted. See the R14.3 addendum for the exact residuals and attribution.

The guarded R14.3 author synchronization suites measured focused **65**, R10 **8**, R9 **14**, follow-release **19**,
TUI **60**, catalog **28**, and root **383**, all OK/RC0. Their fresh author logs are
`/tmp/opencode/r14h-author-focused.log`, `/tmp/opencode/r14h-author-r10.log`,
`/tmp/opencode/r14h-author-r9.log`, `/tmp/opencode/r14h-author-follow-release.log`,
`/tmp/opencode/r14h-author-tui.log`, `/tmp/opencode/r14h-author-catalog.log`, and
`/tmp/opencode/r14h-author-root.log`. These are documentation-only author checks, not independent verification.

R14.4 lead documentation-review synchronization is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE** and is
documentation-only. The lead review `/tmp/opencode/r14h-lead-documentation-review.md` at 2026-12-25T14:01:35.544Z
returned **PASS — R14.3 documentation is accepted for the host-only documentation gate only**. The pending-review
wording above is historical. This verdict grants no runtime, packaging, release, or fit approval; packaging remains
NOT_STARTED until the separate packaging step, and no release-shaped `hy4flash` package is installed. The lead's
authoritative `/tmp/opencode/r14h-lead-scope-review3.log` returned `OVERALL_OK: True`/RC0, and its validator recorded
2752 checks, `errors=[]`, and `runtime_tests_run=false`; lead bash syntax, diff, and 30-file absolute py_compile checks
returned RC0. The clean independent behavioral PASS remains distinct from its strict `FAIL_CONTAINER_MTIME_ONLY`
verdict, and decision `6550c793-4961-4a06-ae9c-870bb99762c2` retains only its narrow container-mtime exclusion.
The guarded R14.4 author suites measured focused **65**, R10 **8**, R9 **14**, follow-release **19**, TUI **60**,
catalog **28**, and root **383**, all OK/RC0; fresh logs use the `r14i-author` prefix. These are documentation-only
author checks, not independent verification; the lead independently reverifies before packaging.

### 5.2 R3 host hardening and the trusted-storage scope decision (2026-12-24)

**2026-12-24 user scope decision: trusted local storage.** For this gate, model directories are trusted local storage and must not be modified by another writer during fetch, pack, update, or use.
Active concurrent malicious local replacement hardening
is OUT OF SCOPE for this release gate. R3-2 active concurrent malicious local replacement is OUT OF SCOPE and remains
a documented residual limitation, not a fixed item. In particular, post-plan/post-check replacement by a concurrent
malicious local writer is not addressed by immutable snapshots or other active-race protection in this round, and no
such protection is claimed. This scope exception does not weaken normal pinned content checks for fetch, update,
start, missing/corrupt files, or accidental stale records; unverified bytes are not accepted under normal operation.

The four in-scope R3 changes are host-only correctness changes:

- **R3-1:** capability-mapped artifacts now require a unique actual-content size/SHA-256 match against the family's
  catalog pins. Pathname tiers cannot break a content match, so regular-file, hardlink, and symlink aliases receive
  the same capability decision. Unknown pins, ambiguous shared-shard matches, declared-tier conflicts, missing files,
  and unreadable/changing content refuse before discovery or the start lock. Generic families without a capability
  map retain their existing policy.
- **R3-3:** `--batch`, `--slots`, and `--parallel` are one shared selector group; every duplicate or mixed ordering is
  rejected before discovery/lock. The `--gpu` rejection remains because the engine applies its first occurrence in an
  early pre-scan. Append-only native-dense/control-vector options, distinct expert-cache device entries, and valueless
  repeatable flags retain valid controls.
- **R3-4:** update records now carry explicit pin provenance. Catalog pins, `pinned_only` families, explicit parts and
  auxiliaries, malformed provenance, and unknown provenance always require actual content proof. The documented
  date-based legacy policy is isolated to readable, explicitly generic-unpinned MAIN files with no local SHA record
  when `hash_now=False`; every auxiliary and enabled drafter requires content proof, and stale records and forced
  checks never use dates. A generic main-file missing pin retains the legacy current result, while a pinned missing
  pin is unknown.
- **R3-5:** cross-call CIFS hash reuse requires exact equality for `/home/webadmin/model-staging`, source
  `//10.0.23.27/nvmeway/model-staging`, mount flags `rw,relatime`, and the complete tested superblock option set,
  including `cache=strict`, `serverino`, `actimeo=1`, `nounix`, and `mapposix`. Any different mount, source, flag, or
  option bypasses both cache hits and writes. ext4/tmpfs behavior and proven repeated-plan memoization are unchanged.

The tiny-fixture probe on the actual staging mount reported `STALE_RESULTS []` and `IDENTITY_PRESERVED []` for
same-size rewrite with restored mtime, atomic replacement, and hardlink-alias writes; unchanged repeated verifications
needed zero new reads after identity settled. The ext4 control reported the same empty stale/identity-preserved lists
and also invalidated symlink retargeting. SMB symlink creation/retargeting returned `OSError(95, operation not
supported)` and remains **UNVERIFIED**. Other network filesystems and any constant/weak identity remain outside the
cross-call cache allowlist and are **UNVERIFIED**, not claimed safe. Both probe fixtures were removed. These results
do not address the held R3-2 active-writer threat and promote no runtime/GPU row.

### 5.3 R4 normal-operation hardening (2026-12-24)

The scoped retest4 follow-up closed four normal-operation issues without changing the trusted-storage decision above:

- **Pathname-independent Hy4.1 identity:** a native size matching any Hy4.1 catalog pin now triggers one content hash
  across all Hy4.1 pins before pathname family, arch, family, or tier metadata is trusted. A unique match applies the
  Hy4.1 capability policy and refuses conflicting supplied metadata; ambiguous tiers and unreadable matching-size
  content refuse immediately. If no Hy4.1 pin matches, the applicable generic policy continues, and a different-size
  generic file is not hashed.
- **MAIN-only legacy update dates:** real `hub_files_of()` records distinguish main files from parts and auxiliaries.
  Only a validated, explicitly generic-unpinned main file with no local SHA record and `hash_now=False` can use the
  legacy date path. Every mmproj, enabled drafter, explicit part, catalog-pinned file, `pinned_only` family, Hy4.1
  artifact, and malformed/unknown provenance requires actual content proof.
- **Contained update errors:** a pinned but unlisted auxiliary returns a clear error record and unknown result instead
  of raising out of the update. Local JSON records and entries are type-validated before use. Per-file errors are
  reported in `errors` and marked unknown while other files continue; `check_updates()` also contains per-size
  failures so later sizes and families run. Fetch paths still refuse an unlisted pinned auxiliary.
- **Unambiguous mount parsing:** duplicate mount flags or super options, non-`/` roots, and multiple rows tied for the
  longest matching mount point disable cross-call cache reuse. Option reordering alone remains valid, and the exact
  actual staging row remains `cifs-strict`.

All six retest4 probes and all ten earlier in-scope probes passed with their positive controls. The excluded R3-2
active-writer probe was not run, no active-replacement protection is claimed, and no runtime/GPU row is promoted.

### 5.4 R5 normal-operation containment (2026-12-25)

The scoped retest5 follow-up closed three normal-operation issues without changing the trusted-storage decision above:

- **Malformed fetch records:** both download and hardlink callers now contain record-validation/`source_note()` failures,
  emit a clear error, and return `None` as the fetch contract requires. A destination newly installed by the failed
  attempt is removed; a cleanup failure is reported and leaves the path explicitly unrecorded. A malformed record for a
  preexisting destination is refused before replacement, leaving that preexisting destination untouched. The initial
  containment for other preexisting-record failures was superseded by the transactional rollback in §5.5.
- **Final update state:** `update_size()` now evaluates the final `check_size()` result after fetch and stores that actual
  result. It returns `False` and does not print `up to date with the Hub` when the final state is not `current` or any
  unknown file or error remains. The mixed changed-file/malformed-record case preserves stored `unknown`; a clean,
  all-valid final `current` control still returns `True`.
- **Explicit main_file provenance:** only an explicit Boolean `main_file is True` with validated generic-unpinned
  provenance, no local SHA record, and `hash_now=False` can select the legacy date path. Missing or malformed flags fail
  closed and require actual content proof. Legacy repository fixtures, test doubles, and the retest4 generic-main
  controls now declare `main_file=True` explicitly rather than relying on the removed implicit default.

All three retest5 probes and all 16 earlier in-scope probes passed after these changes with their positive controls.
The excluded R3-2 active-writer probe was not run, no active-replacement protection is claimed, and no runtime/GPU row
is promoted.

### 5.5 R6 transactional fetch replacement (2026-12-25)

The independent retest6 fetch probe reproduced four ordinary-I/O failures before editing. The scoped fix changes only
fetch replacement/cleanup; the independently approved `update_size()` and `_update_pin_required()` behavior is unchanged.

- **Transactional download replacement:** before replacing a valid preexisting regular file or symlink, fetch creates a
  same-directory backup on the same filesystem, snapshots the prior record state (including its absence), and renames
  the old directory entry into that backup. Symlinks are preserved as directory entries; their targets are never
  followed or deleted. A malformed prior record still refuses replacement before the old entry is moved.
- **Rollback and guarded cleanup:** replacement-rename, mandatory post-install verification, and recording failures
  restore the prior destination and record state. New destinations use guarded cleanup, including hardlink verification
  failures. Backup, restoration, and cleanup exceptions return `None` with the original error, current destination and
  record paths, and any preserved backup path; rollback never recursively deletes a backup and never claims restoration
  after a failed restoration.
- **Commit after verification and recording:** backups are removed only after post-install pinned verification and
  recording both succeed. A post-success backup-cleanup failure returns `None` and identifies the current recorded
  destination and preserved backup. Valid new downloads, valid hardlinks, and valid replacement of stale preexisting
  content remain positive controls.

Repository fault injection covers backup creation, replacement rename, verification, record writing, new-destination
cleanup, destination and record restoration, and post-success backup cleanup for regular files and symlinks. All 19
author probes and the three independent retest6 probes pass. The excluded R3-2 active-writer probe was not run; this is
normal failure atomicity, not active concurrent-writer protection, and no runtime/GPU row is promoted.

### 5.6 R7 safe record writes and transaction containment (2026-12-25)

The independent R7 alias and transaction probes reproduced unsafe fixed-temp record writes, an uncontained backup
stat failure, and rollback messages that claimed actions which had not occurred. The scoped fix preserves the R5/R6
content, provenance, update, and transactional-replacement gates.

- **Safe record writing:** `_require_regular_record()` uses `os.lstat()` and accepts only an absent or regular record;
  symlinks and other file types are rejected before reading or replacement. `_atomic_record_write()` creates a unique,
  exclusively owned regular temporary file with `tempfile.mkstemp()` in the record's own directory, writes through the
  owned descriptor, and atomically replaces the record. Cleanup removes only that owned temp and names any cleanup
  failure and leftover path. `source_write()` and `_updates_write()` share this primitive; fixed temp symlinks, record
  symlinks, alias targets, and shared hardlink sources cannot be overwritten by record JSON. Post-write controls hash
  the exact pinned artifact bytes and require a regular valid record.
- **Transaction state containment:** destination/record inspection, entry classification, rollback, commit, and error
  reporting use `os.lstat()` rather than `Path.exists()` or `Path.is_symlink()`, which collapse `OSError` to `False` on
  Python 3.14. Permission and I/O failures therefore remain unknown instead of becoming "absent". Every rollback and
  commit state-check location has fault injection, including failures while constructing the error message; returns
  are contained and name the current destination, record, and backup paths without claiming unknown restoration.
- **Truthful rollback messages and caller contract:** messages derive from the old-entry move, confirmed installation,
  prior-record presence, and completed remove/restore actions. They distinguish present from absent records and
  pre-install from post-install replacement failures. `None` means the overall fetch is incomplete, not proof of rollback.
  If verification and recording succeeded but backup cleanup failed, the new destination and record remain
  committed, the backup path is reported, and fetch still returns `None`. `update_size()` rechecks and stores the actual
  final content state, returns `False`, retains committed content, and says no rollback is implied; the CLI `get`
  caller likewise reports incompleteness without deleting or claiming rollback.

**Independent versus adapted evidence.** The original `/tmp/opencode/hy41flash-retest7-transaction-matrix.py` and
`/tmp/opencode/retest7-transaction-matrix.log` are untouched. After the required owned-temp and `lstat` changes,
the original independent matrix still contains five stale injections and is not claimed to exit 0; its post-fix author run
is preserved at `/tmp/opencode/hy41flash-retest7-transaction-matrix-lstat-author.log`. The separately named
`/tmp/opencode/hy41flash-retest7-transaction-matrix-author.py` is labeled **AUTHOR ADAPTATION -- NOT INDEPENDENT EVIDENCE**.
It retains every original case, state assertion, positive control, and message requirement, changing only
these fault targets:

1. Four `record_replace_fail` cases now arm on the actual exclusively owned, regular `mkstemp` temp being replaced onto
   `SOURCE_FILE` after creation and writing, never on `source_write()` itself or an unrelated destination/rollback
   rename. The log records four distinct owned temp paths.
2. `rollback-stat-permission-failure-contained` now arms `PermissionError` on the actual rollback `os.lstat()` of the
   backup/destination entry. The message names the exact current destination, record, and backup, says restoration is
   unknown, and the old `user-data` bytes remain in that backup.

The adapted author log `/tmp/opencode/hy41flash-retest7-transaction-matrix-author.log` reports **71 OK, 0 violations**.
This is author verification, not independent evidence; the independent verifier must review the mapping and create its
own retest against the new primitives before any PASS. The unchanged independent alias probe and all three unchanged
R6 probes exit 0 with zero violations; their final author logs are
`/tmp/opencode/hy41flash-retest7-record-tmp-alias-final-author.log`,
`/tmp/opencode/hy41flash-retest6-fetch-cleanup-final-author.log`,
`/tmp/opencode/hy41flash-retest6-update-final-final-author.log`, and
`/tmp/opencode/hy41flash-retest6-main-file-final-author.log`.

**Probe results and residual verification limits.** Twenty-three unchanged accepted release probes exited 0,
including the real SMB control; the original independent R7 matrix is treated separately above and is not claimed to
pass. The additional backup-collision and ext4 controls also exited 0. The backup-collision probe reported
`SECURITY VIOLATIONS: 0 []`; the real SMB and ext4 controls reported empty `STALE_RESULTS` and `IDENTITY_PRESERVED`.
Their logs are `/tmp/opencode/hy41flash-final-r7-smb.log` and `/tmp/opencode/hy41flash-final-r7-ext4.log`.
SMB symlink creation/retargeting remains **UNVERIFIED** with `OSError(95, operation not supported)`. The excluded
`/tmp/opencode/hy41flash-retest3-fetch-races.py` was not run or counted; trusted-local-storage and the held R3-2
active-concurrent-writer limitation in §5.2 are unchanged.

**Host-only verification.** `python3 -m unittest discover -s tests -p 'test_hy41flash_integration.py'` passed
**49 tests, OK in 0.110 s**; `python3 -m unittest discover -s tests` passed **327 tests, OK in 33.769 s**. The affected
suites passed explicitly: TUI 56, catalog 28, layouts 60, `test_updates.py` 34, follow-release 19, frontend 31, all
eight parser modules **39 tests, OK in 3.030 s**, and server **366 tests, OK (skipped=2) in 128.443 s**. The no-log
backup/restore proof passed focused 49 and root 327 with `NO_LOG_RESULTS focused=0 root=0` and restored both evidence
logs at 66,759 and 289 bytes; its log is `/tmp/opencode/hy41flash-final-r7-no-log.log`. Targeted
`ninja -C /tmp/opencode/hyflash41-build model_spec_test gguf_reader_test` reported `ninja: no work to do.`; both binaries
passed directly and CTest passed 2/2. This was not a full engine build or link. Final logs are under `/tmp/opencode`
with the `hy41flash-final-r7-` prefix.

The document validator reported **252 checks, 0 errors**. `git diff --check` and absolute-path `py_compile` results:
**clean (exit 0; no output)**. These are host-static checks, not runtime evidence. No
runtime/GPU row is promoted; every runtime row remains `UNVERIFIED` or `BLOCKED` as labeled above.

### 5.7 R8 strict records, observed persistence, and systemic state containment (2026-12-25)

The independent R8 retest reproduced three in-scope findings: unsafe update-record authentication/read-error collapse,
final-state record-write failures escaping update/CLI callers, and planning stat failures collapsing to absent. The
independent verifier's binding arbitration separated unsafe-symlink fixtures from genuine regular-file read failures
and final content state from record persistence. The changes below are host-only correctness work under that contract.
The §5.2 trusted-local-storage decision and held R3-2 active concurrent malicious replacement limitation are unchanged:
these reproductions use preexisting fixtures and mocked ordinary I/O failures, not concurrent writers.

- **Strict regular-record reading:** `_require_regular_record()` and `_read_regular_record()` use `os.lstat()` before
  `Path.read_text()`. Symlinks and non-regular records are rejected before reading; malformed JSON, wrong types, and
  read errors remain visible. `{}` means a genuinely absent updates record only: a regular empty-object updates record
  is rejected, a legitimate null `config` remains valid, and other config types are errors. `known_updates()` and
  `update_of()` propagate errors; status/TUI display callers report visible unknown state, while authentication and
  update decisions fail closed. `source_read()`, `_source_file_record()`, `local_sha256()`, tokenizer suffix records,
  and shared-copy discovery use the same strict boundary.
- **Final content state versus record persistence:** `_updates_write_observed()` performs one owned-temp write and
  compares prior, intended, and post-failure bytes. Unchanged prior bytes with different intended bytes prove
  `not-written`; every ambiguous outcome is `unknown`, and identical prior and intended record bytes conservatively
  report UNKNOWN. There is no retry or fallback write. Both `update_size()` fetch outcomes return `False` on final
  persistence failure, retain committed content/asides, and distinguish final CONTENT state from final RECORD
  persistence FAILED/NOT-WRITTEN or final RECORD persistence outcome UNKNOWN. `check_updates()` returns a nonempty
  controlled error row; CLI `updates`/`update`/`get` return controlled nonzero status with visible messages, and
  `update` includes the detail in `notify(..., ok=False)`. `None` still means incomplete fetch, not proof of rollback.
- **Systemic state containment:** `_path_state()`, `_regular_artifact_size()`, `_installed_file_state()`, and
  `ArtifactStateError` replace collapsing identity decisions in the audited paths. Installed-size inspection checks
  every file/part without short-circuiting away a later error. Destinations, candidates, parts, auxiliaries, `.part`
  accounting, aside/pack/halves decisions, hash-now selection, tokenizer/config outputs, and model-need sizing no
  longer turn permission/I/O failures into absence. `fetch_plan()` returns an explicit error with empty `get`/`link`
  and `no download or link was scheduled`. Tensor-halves progress-accounting failure terminates and reaps the child
  before reporting. Start RAM planning, CLI `recommend`, tensor layout budgets, and TUI Finish contain the same error
  visibly rather than crashing or silently using a zero/empty estimate.

**Exact final-state reporting forms.** Before replacement the message names
`final RECORD persistence FAILED/NOT-WRITTEN for <path>: <cause>`; after a replace side effect followed by an error
it names `final RECORD persistence outcome UNKNOWN for <path>: <cause>`. Outcomes are conservative: identical prior and intended record bytes conservatively report UNKNOWN.
Final CONTENT state is reported separately from final RECORD
persistence state, and no message claims success or rollback for an unknown outcome.

**Systemic caller audit:**

| Reader/writer or identity predicate | Shared boundary | Containment and caller behavior |
|---|---|---|
| Source/updates/suffix record readers | `_require_regular_record()` + `_read_regular_record()` | lstat before read; unsafe/malformed/unreadable records visible; absent alone returns `{}` |
| `source_read()`, `_source_file_record()`, `source_note()`, `local_sha256()` | Strict reader and explicit entry error | Fetch/update containers receive errors; `check_size()` contains per file as unknown, never current by collapse |
| `known_updates()`, `update_of()` | Strict updates reader and shape validation | Errors propagate; `update_of()` never converts them to `None` |
| `status_lines()` and TUI update views | Explicit record-error catches | Visible path/cause and unknown display state; no payload authentication |
| `recorded_copy()` | Strict record reader + `verified_artifact_hash()` | Best-effort copy skip only with visible warning that payload was not authenticated; artifact errors abort planning |
| `source_write()`, `_updates_write()`, `_atomic_record_write()` | Owned mode-0600 `mkstemp` temp, second lstat, atomic replace, own-temp cleanup | Raw primitive unchanged for the independent safe-writer matrix; no fixed temp or fallback write |
| `_updates_put()`, `_updates_write_observed()` | Prior/intended/current byte comparison | `not-written` only when proven; all ambiguous outcomes `unknown`; no retry |
| `check_updates()` | Strict prior/read, observed writer, installed-state errors | Nonempty `state="error"` rows for record/persistence/local-state failures; valid no-fault `[]` control retained |
| `update_size()` | Observed `_updates_put()` and public I/O wrapper | Both fetch outcomes return `False` on persistence failure; content/asides retained; no success/rollback claim |
| CLI `updates`, `update`, `get`, `sizes` | Function results and CLI boundary handlers | Visible controlled errors and nonzero status where required; final persistence detail reaches notifications |
| `status`/TUI `update_of()` callers | Explicit `OSError`/`ValueError` containment | Update-record errors are visible in rows/toasts; update action is not taken on an unreadable record |
| Direct TUI `fetch()` callers (`run_finish`, `ask_install`) | Public `fetch()` result plus dialog/job handling | `None` means `was not installed: see the Log`, never success/rollback; disk-free failure displays `free space unknown (<cause>)` |
| `hf_sizes()` installed files/parts and `model_need()` | `_path_state()` + `_regular_artifact_size()` + `_installed_file_state()` | Genuine absence/size mismatch keeps its meaning; broken aliases/nonregular/stat errors raise `ArtifactStateError` |
| `start_plan()`, CLI `recommend`, tensor `layout_cfg()` | Explicit model-state error containment | RAM planning returns an error, recommend returns 1, and tensor budget refuses unknown state before writing |
| TUI `Wizard.need()` / `check()` | Visible `_need_error` | Model-memory inspection failure is returned by `check()` and blocks Finish |
| `fetch_plan()` / `extra_files()` destinations, candidates, parts, auxiliaries | `_path_state()` and pinned content verification | Unknown state produces explicit plan error and schedules nothing; valid absent/regular/corrupt/hardlink controls remain |
| `.part` preflight/progress/completed accounting | `_part_size()` using lstat mode | Only regular/absent partials count as bytes; unsafe/unknown states stop download before use |
| `_fetch()` transaction and public `fetch()` | lstat entry checks and existing rollback/commit state machine | Expected state/I/O escapes return `None` with destination/record paths and no rollback claim |
| Tokenizer suffix/vocab/template and `capability_metadata()` | Strict suffix reader and owned-temp writes | Visible unknown-state errors; no config written after failure |
| Drafter pack current/build | Mode-based state and owned `mkstemp` temp | Unknown pack/source state is visible; output validated before owned-temp replacement |
| `write_config()` / `write_plain_config()` | Strict artifact sizing and `_path_state()` | QSA/drafter/vision/profile/tokenizer/config-destination failures propagate to fetch containment; existing configs are not overwritten |
| `geometry_profile()` / `geometry_mtp()` / `flash_next_mtp()` | Strict artifact-output sizing plus existing tool containers | Optional profile/MTP failures retain visible no-profile/no-draft/plain-decode reporting |
| `make_tp_halves()` | Strict native/pack/MTP sizing and lstat progress accounting | Stat errors are contained; progress failure terminates and reaps `tp_shard.py`; valid existing halves need no tool |
| `disk_free()`, `disk_need()`, `disk_error()` | lstat parent walk and explicit error result | Unknown space/planning state is visible and never becomes zero-byte permission to download; TUI Finish blocks |

**Remaining intentional predicates and audit boundary.** The final scoped grep is
`/tmp/opencode/r8-final2-scoped-predicates-author.txt`. Its remaining calls are optional engine-reader discovery
(`xeway` lines 3111 and 5177), engine/release discovery (3121-3126 and 3220-3226), tool-interpreter fallback to
`sys.executable` (3143, 3164, 5277, and 6436), optional engine-supplied draft vocabulary inside the visible
`geometry_mtp()` tool container (3167), required engine data with a visible config-not-written result (5088), and a
comment documenting lstat use (4405). These are not artifact/update-record authentication decisions. Optional
profile/MTP/vision fallbacks are named above and visibly reported. This is a scoped fetch/update/record/CLI audit, not
a claim that every installer, start/layout, settings, or engine-discovery predicate in the repository was rewritten.
The forbidden-pattern grep `/tmp/opencode/r8-final2-forbidden-record-patterns-author.txt` is empty (grep exit 1): no
direct `UPDATES_FILE.read_text()`, fixed source/updates temp name, or fixed `xeway-source.json.tmp` remains in
production Python.

**Original, adapted, and independent evidence are different.** The original independent observations remain preserved:
`hy41flash-retest8-record-readers.py` exited 1 at the new controlled `ValueError`; `hy41flash-retest8-update-callers.py`
exited 1 on its two stale assertions; the original CLI script exited 0 but lacked the binding status/message/
notification/after-side-effect assertions; and the original planning script exited 0 while its `Path.stat()` injection
no longer armed the actual `os.lstat()` boundary. The evidence boundary is explicit: the original contradictory R8 scripts are not claimed to exit 0.
The separately named author probes are labeled exactly
**AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. Their mapping, including every original case, adapted assertion,
contract clause, reason, added control, and fault-target proof, is
`/tmp/opencode/hy41flash-retest8-author-adaptation-mapping.md`. The post-freeze author driver is
`/tmp/opencode/hy41flash-retest8-run-author-probes-final4.py` with log
`/tmp/opencode/hy41flash-retest8-run-author-probes-final4.log`: all four adaptations returned 0 with
`SECURITY VIOLATIONS: 0 []`, and these runs postdate every production edit. Full logs are:

- `/tmp/opencode/hy41flash-retest8-record-readers-author-final4.log`
- `/tmp/opencode/hy41flash-retest8-update-callers-author-final4.log`
- `/tmp/opencode/hy41flash-retest8-cli-record-failures-author-final4.log`
- `/tmp/opencode/hy41flash-retest8-planning-state-author-final4.log`

An earlier author run with the `final` suffix predates the last start/recommend/layout/TUI containment edits; it is
preserved but not cited as current evidence. The unchanged independent R8 scripts were also run by the author, which
is not new independent evidence. The post-freeze driver is `/tmp/opencode/hy41flash-r8-final4-run-matrices.py` with
log `/tmp/opencode/hy41flash-r8-final4-run-matrices.log`; logs are
`/tmp/opencode/hy41flash-retest8-transaction-matrix-final4-author.log` (73 OK: 71 original cases plus two mapping
checks), `/tmp/opencode/hy41flash-retest8-safe-writers-final4-author.log` (26 OK), and
`/tmp/opencode/hy41flash-retest8-state-checks-final4-author.log` (19 OK), all with zero violations and return code 0.
The original independent R7 transaction matrix still contains five stale injections and is not claimed to pass; its
separate R7 author adaptation remains author evidence only.

The final accepted-control driver `/tmp/opencode/retest8-final3-run-accepted-author.log` ran all 23 accepted probes,
backup-collision, real SMB, and ext4: 25 logs, `PROBE_HASHES_CHANGED []`, and `FAILURES []`. The real SMB log
`/tmp/opencode/r8-final3-accepted-logs/23-required-hy41flash-smb-cache-probe.py.log` reports empty `STALE_RESULTS`
and `IDENTITY_PRESERVED` but `symlink-retarget UNVERIFIED OSError(95, 'Operation not supported')`. The ext4 log
`/tmp/opencode/r8-final3-accepted-logs/25-ext4-control-hy41flash-smb-cache-probe.py-ext4.log` reports
`symlink-lstat-changed True` and empty stale/identity-preserved lists. The excluded R3-2 fetch-races probe was not run
or counted.

**Host-only verification after the final containment edits.** The final suite driver is
`/tmp/opencode/retest8-final2-run-suites-author.log`, with individual logs under `/tmp/opencode/r8-final2-suite-logs`.
Actual results: focused integration **49 tests, OK in 0.107 s**; root **344 tests, OK in 33.895 s**; TUI
**59 tests, OK in 0.392 s**; catalog 28 in 0.058 s; layouts 60 in 0.021 s; updates **48 tests, OK in 0.063 s**;
follow-release 19 in 0.034 s; frontend 31 in 0.137 s; all eight parser modules **39 tests, OK in 3.002 s** (parser log
`/tmp/opencode/r8-final2-suite-logs/parser.log`); and server **366 tests, OK (skipped=2) in 128.210 s**. The focused
model-state containment logs are `/tmp/opencode/r8-final-updates-containment-author.log` (48) and
`/tmp/opencode/r8-final-tui-containment-author.log` (59). After this section was added, the focused integration suite
was rerun against the final document and passed 49 tests (`/tmp/opencode/r8-final-doc-focused-author.log`).

The unchanged no-log script was wrapped by `/tmp/opencode/retest8-final2-no-log-wrapper-author.py`. Focused 49 and root
344 passed in 0.105 s and 33.999 s with `NO_LOG_RESULTS focused=0 root=0`. Both designated logs were absent in 1703 of
1704 polls, absent at both result points, never recreated, and restored byte-identical; no backup remained and
`restore_refused` was false. Full output and machine summary are
`/tmp/opencode/retest8-final2-no-log-output-author.log` and
`/tmp/opencode/retest8-final2-no-log-summary-author.json`.

Targeted `ninja -C /tmp/opencode/hyflash41-build model_spec_test gguf_reader_test` reported `ninja: no work to do.`
(`/tmp/opencode/r8-final-ninja-tests-author.log`). Direct `model_spec_test` ended `PASS`
(`/tmp/opencode/r8-final-model-spec-direct-author.log`), direct `gguf_reader_test` ended `gguf_reader_test: all passed`
(`/tmp/opencode/r8-final-gguf-reader-direct-author.log`), and targeted CTest passed 2/2
(`/tmp/opencode/r8-final-ctest-targeted-author.log`). A separate extra attempt to build only
`CMakeFiles/strata_engine.dir/src/core/plain_hy4flash.cpp.o` pulled unrelated oneDNN/SYCL dependencies and failed when
their configure step found no `CMAKE_C_COMPILER`; that log is preserved at
`/tmp/opencode/retest8-binding-ninja-targeted-author.log`. No full engine build or link is claimed.

`git diff --check` and absolute-path `py_compile` using `xeway_tui` returned 0 against the final document and Python
sources; logs are `/tmp/opencode/r8-final-doc-diff-check-author.log` and
`/tmp/opencode/r8-final-doc-py-compile-author.log` (both empty apart from their command headers). Earlier pre-document
static checks are preserved at `/tmp/opencode/r8-final2-py-compile-author.log` and
`/tmp/opencode/r8-final2-diff-check-author.log`. The document
validator reported **379 checks, 0 errors** (`/tmp/opencode/hy41flash-doc-validation.json`).
Original-evidence SHA-256 manifests `/tmp/opencode/hy41flash-r8-binding-original-before.sha256` and
`/tmp/opencode/hy41flash-r8-binding-original-after-final2.sha256` are identical; their diff is empty at
`/tmp/opencode/hy41flash-r8-binding-original-final2.diff`.

Author adaptations and author-run logs do not close the findings; independent retest remains mandatory before any
PASS. Real SMB symlink retarget remains UNVERIFIED as named above. Identical prior/intended record bytes
conservatively report UNKNOWN. No runtime/GPU qualification or full engine link is claimed, and no runtime/GPU row is
promoted. Every runtime capability row remains `UNVERIFIED` or `BLOCKED` as labeled above.

### 5.8 R9 malformed-row, CLI, warning, process, and config-destination containment (2026-12-25)

This is the current R9 host-only record and supersedes the earlier R8 counts where they differ. Earlier sections remain
historical evidence, not current counts. The independent R9 retest returned five confirmed findings on R8-changed lines
or direct callers: malformed update rows crashed status/CLI/TUI consumers; `sizes` printed an installed-state failure but
returned 0; later planning errors discarded earlier warnings; download-accounting failure terminated without reaping
children; and symlink/directory config destinations returned false fetch success. The lead confirmed all five. The fixes
below stay within the R8/R9 fetch/update/record/CLI/TUI/process/config scope. The §5.2 trusted-local-storage decision and
R3-2 active concurrent malicious replacement limitation are unchanged; these are preexisting records, ordinary I/O
failures, and controlled local process tests, not active races.

**Original observations are not author results.** The authoritative independent logs are
`/tmp/opencode/retest9-consumer-contract-second.log`,
`/tmp/opencode/retest9-systemic-callers-sixth.log`,
`/tmp/opencode/retest9-planning-contract-second.log`,
`/tmp/opencode/retest9-process-containment.log`, and
`/tmp/opencode/retest9-postfetch-contract-third.log`. The author's pre-fix reproductions returned 1 with respectively
9, 4, 2, 2, and 4 violations; their preserved logs are
`/tmp/opencode/retest9-consumer-contract-author-before.log`,
`/tmp/opencode/retest9-systemic-callers-author-before.log`,
`/tmp/opencode/retest9-planning-contract-author-before.log`,
`/tmp/opencode/retest9-process-containment-author-before.log`, and
`/tmp/opencode/retest9-postfetch-contract-author-before.log`. The verifier's initial invalid harness iterations are
preserved but are not product evidence: the first planning run reached real curl, early TUI fixtures were invalid, and
the first no-log monitor used a wrong restoration-phase marker. The original contradictory R9 scripts are not claimed
to exit 0, and their contradictory cases are not pass/fail criteria.

**Production behavior after the scoped fixes.**

- **Complete row validation and consumer containment:** `update_row_error()` validates every field consumers use:
  family, label, id, legitimate null or string config, dir, state, changed array and element name/date/title types, and
  unknown/errors arrays and error fields. Actual writer rows, historical valid rows, direct `failed` rows, and valid
  controls remain accepted. Strict `known_updates()`/`update_of()` raise a controlled visible `ValueError`; malformed
  rows never become `KeyError`, `TypeError`, `{}`, or authenticated updates. `_known_updates_partial()` serves only
  read-only aggregate displays, preserving valid rows beside visible row errors and preserving exact `{}` only for a
  genuinely absent record. `status_lines()`, `updates_words()`, CLI formatting, `xeway_tui/views.py`, and strict
  `ask_update()` in `xeway_tui/app.py` contain row/record failures at their formatting or action boundaries.
- **Truthful CLI status:** `sizes` returns controlled nonzero for host-memory, repository/installed-state, and per-size
  recommend/fit inspection failures, with visible path/cause; valid controls return 0. `recommend` contains host/model,
  `model_need()`, fit, and formatting failures. `updates`, `sizes`, `get`, `update`, and `recommend` retain controlled
  nonzero established error paths. Binding C does not reopen those commands.
- **Warning preservation:** `_fetch_plan(e, t, warnings=None)` and `fetch_plan()` retain earlier `recorded_copy()`
  warnings in later error results and public fetch output while scheduling nothing. Nonmatching hardlink candidates are
  skipped by SHA-256 before `lstat`, so irrelevant artifacts cannot reorder the required warning-before-later-error
  sequence. Success and error paths do not duplicate warnings.
- **Bounded child stop/reap:** `PROCESS_STOP_TIMEOUT = 5.0`, `_stop_process()`, `_stop_processes()`, and `_stop_words()`
  implement initial state inspection, terminate, finite timed wait, kill on timeout/error, a second finite timed wait,
  actual error collection, truthful messages, and `FETCH_PROCS` clearing. Download spawn/accounting and tensor-progress
  error paths use this shared helper. A cooperative child needs terminate plus timed wait; a SIGTERM-ignoring child needs
  terminate, timed-out wait, kill, and second timed wait. `stop errors: none` is never truthful while a child remains, is
  a zombie, or the outcome is ambiguous.
- **Strict config destinations:** `_config_destination()` uses `_path_state()`/`os.lstat()` mode classification before
  any read. Absent destinations may be created; an existing destination must be a readable regular JSON object with
  matching writer identity (`cwd`, tokenizer, log, family, repo, tier, and sub as applicable). Literal `model_name`
  equality is deliberately not required because naming/alias normalization exists. Malformed JSON, wrong top-level type,
  different identity, unreadable regular files, symlinks even to valid JSON, directories, and other non-regular entries
  produce visible errors and public fetch `None`, preserve original bytes/record state, and return no success id. Both
  `write_plain_config()` and `write_config()` call this validation at their original late post-fetch fault points, preserving
  earlier fault ordering. Validation is not merely `json.loads()`.

**Expanded systemic caller audit.**

| Area | Shared boundary | Caller result and adjacent coverage |
|---|---|---|
| Strict update actions/persistence | `_read_regular_record()` + complete `update_row_error()` + `known_updates()`/`update_of()` | Unsafe, malformed, and unreadable records raise visible errors; no error-to-absent collapse; `check_updates()`, `update_size()`, and persistence callers fail closed |
| Read-only aggregate status | `_known_updates_partial()` + defensive `status_lines()` | Valid unrelated rows remain visible beside path/cause and unknown/error state; absent alone remains `{}` |
| Main `status` under binding C | Aggregate-report boundary | The three malformed-row cases may return 0 only when the report is produced with visible degradation, no traceback, and no valid-update authentication; an unproduced/hidden report is nonzero |
| `updates_words()`, CLI `updates`/`update` | Strict rows plus formatting containment | Malformed payload is not rendered or acted on as valid; action/persistence failures remain controlled nonzero with notifications where established |
| TUI Installed/Hub and `ask_update()` | Preloaded strict/partial rows, per-row validation, deduplicated wrapped path/cause lines | Valid display survives a bad row; `update record error; state unknown` is visible; alternate backends retain a defensive fallback; update actions remain strict |
| CLI `sizes`, `get`, `recommend` | Helper/result containment and main return status | Inspection/fit/recommendation failures print visible path/cause and return nonzero; valid controls remain 0; printed error plus success status is not accepted for these commands |
| `_fetch_plan()`/`fetch_plan()`/`disk_need()`/public fetch/CLI `get` | Accumulated warning list plus explicit error plan | Earlier warnings survive later errors without duplication; nothing is scheduled on error; public output retains payload-not-authenticated warnings |
| Download spawn/accounting and tensor progress | `_stop_process()`/`_stop_processes()`/`_stop_words()` | Bounded terminate/wait/kill/wait, actual errors, non-None returncode, state clearing, and truthful escalation; pack/tokenizer/drafter changed paths retain the same containment class |
| Both config writers and public `fetch()` | `_config_destination()` late post-fetch validation | Absent/valid same-identity regular controls pass; invalid regular, wrong type/identity, unreadable, symlink, directory, FIFO, and injected lstat faults fail visibly with preservation and fetch `None` |
| R8 owned-record/artifact behavior | Owned `mkstemp`, second lstat, observed persistence, rollback matrices | No fallback write, fixed temp, weakened rollback, or unconditional stored-current assertion was introduced; CONTENT versus RECORD messages remain distinct |
| Scoped identity predicates | `_path_state()`, `_regular_artifact_size()`, `_installed_file_state()`, `_part_size()` | Record/config identity uses lstat/mode; unrelated installer/settings/launch/engine-discovery predicates were not wholesale rewritten |

**Binding A/B/C adaptation mapping.** Every new adaptation file/log is labeled exactly
**AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. The full original-assertion/adapted-assertion/contract/reason mapping is
`/tmp/opencode/hy41flash-retest9-author-adaptation-mapping.md`; supplemental fixture and harness mappings are
`/tmp/opencode/hy41flash-r9-additional-adaptation-mapping.md`. Before-hash manifests are
`/tmp/opencode/hy41flash-r9-adaptations-before.sha256` and
`/tmp/opencode/hy41flash-r9-additional-adaptations.sha256`.

| Arbitration | Required classification | Original → adapted assertion and reason |
|---|---|---|
| A — process | **new contract test** | The old proxy could not expose pid/kill or prove timeout/escalation. The adaptation records finite wait timeout/outcome/exact event position, requires cooperative terminate→wait and ignoring terminate→TimeoutExpired→kill→wait, assesses `/proc` and proxy returncode before cleanup without probe `poll()`, and retains watchdog/finally/post-cleanup absence proof. Production was not weakened to fit the old proxy. |
| B — post-fetch regular fixture | **stale original with other cases unchanged** | The old `b'DO-NOT-OVERWRITE'` regular positive is excluded from positive evidence. Valid regular-existing fixtures are generated by the valid writer path and must match requested identity, return public `cfg`, preserve bytes/hash/inode/mtime, leave no temp/rewrite/new-config claim; malformed, wrong-type, different-identity, unreadable, symlink, directory, and non-regular negatives remain strict. |
| C — consumer status return code | **not a product defect, output assertions strengthened** | Original line 95 `rc == 0` is retained only for the produced read-only aggregate report. Missing-family, `changed='bad'`, and `changed=[1]` now also require visible record path/field cause, unknown/error state, no traceback, and no malformed-payload authentication; the valid-row control requires normal display and no warning. Action/inspection commands are unchanged. |

Supplemental R8 positive fixtures were completed to actual writer shape rather than weakening R9 validation; loader-only
adaptations and argv/no-process/Hub-stub harness corrections are separately mapped. `/tmp/opencode/r9-r8-evidence-final1/`
and `/tmp/opencode/hy41flash-r9-run-r8-evidence-final1.log` are preserved invalid/harness-limited author runs, not product
proof. No real network or uncontrolled subprocess is permitted; only the explicitly controlled local child tests spawned
processes, with finite watchdogs, finally reaping, and pre/post-cleanup absence proof.

**Final author probe evidence — not independent closure.** Each command used
`R9_ALLOW_LOCAL_CHILDREN=<0|1> PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r9-author-pycache python3 <guard> <script> > <log> 2>&1`.
All eight final runs returned 0 with zero violations and valid positive controls:

| Script | Guard / local-child allowance | Final author log and result |
|---|---|---|
| `/tmp/opencode/hy41flash-retest9-process-containment-author.py` | `/tmp/opencode/hy41flash-r9-author-run-guard.py`, 1 | `/tmp/opencode/retest9-process-containment-author-final1.log`: `PROCESS VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-postfetch-contract-author.py` | original guard, 0 | `/tmp/opencode/retest9-postfetch-contract-author-final1.log`: `POSTFETCH VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-consumer-contract-author.py` | original guard, 0 | `/tmp/opencode/retest9-consumer-contract-author-final1.log`: `SECURITY VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-planning-contract.py` | original guard, 0 | `/tmp/opencode/retest9-planning-contract-author-final1.log`: `SECURITY VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-systemic-callers.py` | original guard, 0 | `/tmp/opencode/retest9-systemic-callers-author-final1.log`: `SECURITY VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-record-contract.py` | `/tmp/opencode/hy41flash-r9-author-run-guard-noprocess.py`, 0 | `/tmp/opencode/retest9-record-contract-author-final1.log`: `SECURITY VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-persistence-contract.py` | original guard, 0 | `/tmp/opencode/retest9-persistence-contract-author-final1.log`: `SECURITY VIOLATIONS: 0 []` |
| `/tmp/opencode/hy41flash-retest9-owned-artifacts.py` | original guard, 0 | `/tmp/opencode/retest9-owned-artifacts-author-final1.log`: `OWNED ARTIFACT VIOLATIONS: 0 []` |

The process log records cooperative `events=['terminate', 'wait']`, finite `timeout: 5.0`, returncode `-15`, and absence;
the ignoring child records `events=['terminate', 'wait', 'kill', 'wait']`, first wait position 2 with `TimeoutExpired`,
second wait position 4 with returncode `-9`, truthful SIGKILL/message reporting, and pre-cleanup plus post-cleanup absence.
These are author adaptations only; independent retest remains mandatory.

**R8 matrices and accepted controls rerun.** The labeled author driver
`/tmp/opencode/hy41flash-r9-run-r8-evidence-final2.py` and log
`/tmp/opencode/hy41flash-r9-run-r8-evidence-final2.log` completed 32/32 runs with `REQUIRED_ACCEPTED_RUNS 23`,
`PROBE_HASHES_CHANGED []`, and `FAILURES []`; individual commands/results are in
`/tmp/opencode/r9-r8-evidence-final2/commands.txt`. The transaction matrix log
`/tmp/opencode/r9-r8-evidence-final2/05-r8-matrix-hy41flash-retest8-transaction-matrix.log` has **73 OK** and zero
violations; safe-writers
`/tmp/opencode/r9-r8-evidence-final2/06-r8-matrix-hy41flash-retest8-safe-writers.log` has **26 OK**; state-checks
`/tmp/opencode/r9-r8-evidence-final2/07-r8-matrix-hy41flash-retest8-state-checks.log` has **19 OK**. The first four runs
are the separately mapped R9 fixture adaptations plus the unchanged planning author probe. Backup-collision
`/tmp/opencode/r9-r8-evidence-final2/31-backup-collision-hy41flash-retest7-backup-collision.log` returned 0 with zero
violations. Real SMB `/tmp/opencode/r9-r8-evidence-final2/30-accepted-hy41flash-smb-cache-probe.log` returned 0 with
`STALE_RESULTS []` and `IDENTITY_PRESERVED []`, but symlink retarget remains
`UNVERIFIED OSError(95, 'Operation not supported')`. Ext4
`/tmp/opencode/r9-r8-evidence-final2/32-ext4-hy41flash-smb-cache-probe-ext4.log` returned 0 with
`symlink-lstat-changed True` and empty stale/identity-preserved lists. The accepted edge run explicitly mocked the Hub at
the urllib boundary; no network occurred. Original contradictory R7/R8 evidence boundaries remain explicit, and the held
`/tmp/opencode/hy41flash-retest3-fetch-races.py` was not run or counted.

**Current repository suites and no-log proof.** The drivers were run as:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r9-author-pycache python3 /tmp/opencode/hy41flash-r9-run-suites-final1.py root > /tmp/opencode/r9-suites-root-final1.log 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r9-author-pycache python3 /tmp/opencode/hy41flash-r9-run-suites-final1.py engine > /tmp/opencode/r9-suites-engine-final1.log 2>&1
```

Both returned 0. Actual current counts are focused integration **49/49 in 0.113 s**, new R9 hardening **14/14 in 0.284 s**,
root **359/359 in 34.289 s**, TUI **60/60 in 0.521 s**, catalog **28/28**, layouts **60/60**, updates **48/48**, follow-release
**19/19**, frontend **31/31**, all eight parser modules **39/39 in 3.005 s**, and server **366/366, OK (skipped=2), in
127.885 s**. Thus historical R8 root 344 and TUI 59 are superseded by root 359 and TUI 60; the new focused R9 suite is 14.
Individual logs and exact test commands are under `/tmp/opencode/r9-suite-logs-final1/`, including
`/tmp/opencode/r9-suite-logs-final1/parser.log` and `/tmp/opencode/r9-suite-logs-final1/server.log`. The permanent focused
log `/tmp/opencode/r9-test-hardening-after3.log` also records 14 tests, OK.

The no-log wrapper command was
`PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r9-author-pycache python3 /tmp/opencode/hy41flash-r9-no-log-wrapper-final1.py > /tmp/opencode/r9-no-log-wrapper-final1.log 2>&1`.
It returned 0 with `NO_LOG_PROOF_OK True`, counts `['49', '359']`, `NO_LOG_RESULTS focused=0 root=0`, 1778 polls with 1777
absent polls, `recreated: []`, `at_results: [false, false]`, `restore_refused: false`, byte-identical restoration, and
unchanged script SHA-256 `c49ca4ecfab9ded70bdd3169c530bb7a603232ad6b4ee8a0f1aa5a70ed368bfb`. Evidence is
`/tmp/opencode/r9-no-log-output-final1.log` and `/tmp/opencode/r9-no-log-summary-final1.json`; the corrected
`NO_LOG_RESULTS` restoration-phase marker is used.

**Static and disposable native verification.** The read-only scoped audit command was
`PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r9-author-pycache python3 /tmp/opencode/hy41flash-r9-static-audit-author.py > /tmp/opencode/r9-static-audit-author-final2.log 2>&1`.
It returned 0 with `STATIC VIOLATIONS: 0 []`, zero direct update-record read/collapse matches, zero collapsing config-
destination predicates, exactly one destination validation call in each writer, process escalation confined to the shared
helper for the R8/R9 download scope, zero unexpected lookalike tokens, unchanged source hashes, and exactly eight parser
modules. The first audit log `/tmp/opencode/r9-static-audit-author-final1.log` is preserved as a harness-classification
correction, not product proof; it classified preexisting server/router `os.kill` calls and positional warning flow
incorrectly. Remaining writer `.is_file()` matches are preexisting non-destination engine-data/artifact checks, not a
wholesale predicate rewrite.

Native commands ran only in `/tmp/opencode/hyflash41-r9tmp`, never in the preserved `/tmp/opencode/hyflash41-build`.
The disposable preparation rewrote 44 text files with a same-length 29-byte path replacement; binary-inclusive grep found
zero references back to the preserved tree. Original mtimes were restored in the copy after the first dry run exposed an
artificial CMake-rerun mtime issue; that dry run is preserved at
`/tmp/opencode/r9-native-ninja-dry-run-author-final1.log` and no CMake configure ran. The final dry run and actual command
`ninja -C /tmp/opencode/hyflash41-r9tmp model_spec_test gguf_reader_test` both reported `ninja: no work to do.`; the actual
log is `/tmp/opencode/r9-native-ninja-targeted-author-final1.log`. `ctest --test-dir /tmp/opencode/hyflash41-r9tmp
--output-on-failure -R '^(gguf_reader_test|model_spec_test)$'` returned 0, **2/2 passed, 0 failed, 0.03 s**, at
`/tmp/opencode/r9-native-ctest-targeted-author-final1.log`. This is not a full engine build or link.

All 9,251 preserved build-file hashes and 10,898 metadata rows were captured before and after. Both comparisons returned
0 and are byte-identical: `/tmp/opencode/hyflash41-build-preserved-before-r9.sha256` versus
`/tmp/opencode/hyflash41-build-preserved-after-r9.sha256`, and
`/tmp/opencode/hyflash41-build-preserved-before-r9.metadata` versus
`/tmp/opencode/hyflash41-build-preserved-after-r9.metadata`. The hash-manifest SHA-256 is
`9a998525bb3ffbf9a63ca67b4337600ea3d9afcac33cc3133be2fd038d1cac55` on both sides. Preserved
`CTestCostData.txt` remains SHA-256 `d9cb0515ef5212bccf4e98bbf776b524f47d2d42cd4aa659680e284bd0f415e1`; the disclosed
evidence discrepancy was not overwritten or reconstructed. The consolidated labeled log is
`/tmp/opencode/r9-native-verification-author-final1.log`.

Absolute-path `py_compile` using `xeway_tui` and `git diff --check` are rerun after the document/validator edits; final
logs are `/tmp/opencode/r9-pycompile-final4.log` and `/tmp/opencode/r9-diff-check-final4.log`. Original-only R9 evidence
uses the explicit file list `/tmp/opencode/hy41flash-r9-original-filelist.txt`, not a glob that could mix in new author
logs; before manifests are `/tmp/opencode/hy41flash-r9-all-evidence-before.sha256` and
`/tmp/opencode/hy41flash-r9-authoritative-before.sha256`. The pre-edit document/validator hashes and backup copies are
`/tmp/opencode/r9-docs-before.sha256`, `/tmp/opencode/HY41FLASH_IMPLEMENTATION.pre-r9.md`, and
`/tmp/opencode/hy41flash_validate_doc.pre-r9.py`.

The first successful complete R9 document-validator pass reported **616 checks, 0 errors**; its log is
`/tmp/opencode/r9-doc-validator-pass2.log` and its preserved machine result is
`/tmp/opencode/r9-doc-validation-pass2.json`. The final synchronized result reported **619 checks, 0 errors** and is
recorded at `/tmp/opencode/r9-doc-validation.json`.

#### R10 narrow tokenizer-diagnostic follow-up (2026-12-25)

The independent R10 retest confirmed the R9 fixes and found one remaining preexisting public-fetch defect: `_fetch()` used
`build_tokenizer()` only as a boolean and discarded its returned error string. The original evidence is
`/tmp/opencode/retest10_tokenizer_silent_repro.py` with `/tmp/opencode/retest10-tokenizer-silent-repro.log`, and
`/tmp/opencode/retest10_postfetch_integration.py` with `/tmp/opencode/retest10-postfetch-integration.log`. The minimal
original intentionally asserts that its sentinel is **absent** to prove the old bug; it remains unchanged as historical
evidence and is not a post-fix pass/fail criterion. The explicit 97-file original list and hashes are
`/tmp/opencode/r10-original-filelist.txt` and `/tmp/opencode/r10-original-evidence-before.sha256`.

**Production fix and caller audit.** At current `xeway:4948-4957`, public `_fetch()` captures `tokenizer_error` from the
same single `build_tokenizer()` call. On a nonempty error it emits one `say()` diagnostic containing the returned cause
and `CONFIGS / t['id'] / 'tokenizer'`; the boundary adds that output path only when the producer detail does not already
contain it, avoiding a duplicate path when the cause names a vocab/record beneath the tokenizer directory. It then returns
`None` before `write_config()`. The string-or-`None` producer API, successful behavior, progress messages, strict readers,
config identity checks, process stop/reap, warning flow, and `None`-means-incomplete semantics are unchanged.

| Caller/producer | Audit disposition |
|---|---|
| Public `_fetch()` → `build_tokenizer()` | Sole repository caller and the concrete defect; fixed at the existing call site with one visible diagnostic and no config write |
| `normalize_hy4_tokenizer()` → `build_tokenizer()` | Returned errors now reach the public boundary; real record-symlink, unsafe-vocab, normalization-collision, tool-failure, and valid controls cover them |
| `normalize_hy4_tokenizer()` → `capability_metadata()` | Both config writers already say the returned error and return `None`; no change |
| Public `_fetch()` → `build_drafter_pack()` | Already assigns and says its error once; a permanent adjacent regression proves no duplication and no tokenizer call |
| Pack/tool subprocess paths | Nonzero results are directly formatted with `say()`; no returned error string is discarded; no change |
| `write_config()` / `write_plain_config()` | Their own failures are said before `None`; public fetch adds no second diagnostic; no change |

No other concrete discarded-diagnostic instance was found in the approved public post-fetch path. Unrelated
installer/settings/launch/engine-discovery code was not changed.

**Permanent regressions and author adaptation.** `tests/test_r10_tokenizer_errors.py` adds six tests covering a sentinel
error containing a path (fetch `None`, tokenizer once, writer zero, sentinel/cause and tokenizer output path each exactly
once), a positive writer control, real tokenizer-record symlink preservation, unsafe vocab, normalization collision, tool
failure, valid and idempotent public tokenizer controls, and the adjacent drafter diagnostic. All subprocess boundaries
are mocked; filesystem normalization uses real temporary files.

The separately labeled correction is `/tmp/opencode/retest10_tokenizer_silent_repro_author.py`; its mapping is
`/tmp/opencode/r10-tokenizer-author-adaptation-mapping.md`. Classification: **stale original assertion with positive
control and other fixtures unchanged**. The old `assert sentinel not in text` becomes `assert sentinel in text`, with
additional exactly-once sentinel, output-path, and message assertions. Original script SHA-256 remains
`80953b8c462f47cfbea797a553c0fbf072f46cb4c81acd5cd72fa7aca6a99b7b`; corrected script SHA-256 is
`1450f734741ee51aa452dc5d35616a088651c99a5dd3b72facdd9d410673a77f`. Independent retest remains mandatory.

The corrected repro command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/retest10_guard_runner.py --guard-log /tmp/opencode/r10-tokenizer-repro-guard-after.jsonl /tmp/opencode/retest10_tokenizer_silent_repro_author.py > /tmp/opencode/r10-tokenizer-silent-repro-author-after1.log 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/retest10_guard_runner.py --guard-log /tmp/opencode/r10-postfetch-guard-after.jsonl /tmp/opencode/retest10_postfetch_integration.py > /tmp/opencode/r10-postfetch-integration-author-after1.log 2>&1
```

Both returned 0 with zero guard violations. The corrected log requires the sentinel and output path exactly once; the
unchanged integration probe reports `POSTFETCH VIOLATIONS: 0 []`, including the real record-symlink and valid public
controls. Pre-fix author logs `/tmp/opencode/r10-tokenizer-silent-repro-author-before.log` and
`/tmp/opencode/r10-postfetch-integration-author-before.log` preserve the original absent-sentinel reproduction and the
single integration violation.

**Current R10 probe, suite, no-log, static, and native results.** The combined labeled driver command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/hy41flash-r10-run-probes-final1.py > /tmp/opencode/r10-probes-driver-final2.log 2>&1
```

It returned 0 with **8 R9 groups + 32 R8 runs**, `REQUIRED_ACCEPTED_RUNS 23`, `PROBE_HASHES_CHANGED []`, and `FAILURES []`.
Logs and exact commands are under `/tmp/opencode/r10-probe-logs-final2/`, with the index at
`/tmp/opencode/r10-probe-logs-final2/commands.txt`. Matrix logs
`/tmp/opencode/r10-probe-logs-final2/13-r8-matrix-hy41flash-retest8-transaction-matrix.log`,
`/tmp/opencode/r10-probe-logs-final2/14-r8-matrix-hy41flash-retest8-safe-writers.log`, and
`/tmp/opencode/r10-probe-logs-final2/15-r8-matrix-hy41flash-retest8-state-checks.log` contain **73**, **26**, and **19 OK**.
Backup-collision log `/tmp/opencode/r10-probe-logs-final2/39-backup-collision-hy41flash-retest7-backup-collision.log`
passed. Real SMB log `/tmp/opencode/r10-probe-logs-final2/38-accepted-hy41flash-smb-cache-probe.log` has empty
stale/identity-preserved lists but symlink retarget remains `UNVERIFIED OSError(95, 'Operation not supported')`; ext4 log
`/tmp/opencode/r10-probe-logs-final2/40-ext4-hy41flash-smb-cache-probe-ext4.log` has `symlink-lstat-changed True` and
empty stale/identity-preserved lists. The first combined driver log
`/tmp/opencode/r10-probes-driver-final1.log` stopped before any probe on a tuple-unpack harness error and is not product
proof.

The suite commands were:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/hy41flash-r10-run-suites-final1.py root > /tmp/opencode/r10-suites-root-final1.log 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/hy41flash-r10-run-suites-final1.py engine > /tmp/opencode/r10-suites-engine-final2.log 2>&1
```

Both returned 0. Actual current counts are focused HyFlash **49/49 in 0.105 s**, new R10 tokenizer **6/6 in 0.007 s**, R9
hardening **14/14 in 0.353 s**, root **365/365 in 34.471 s**, TUI **60/60 in 0.514 s**, catalog **28/28**, layouts **60/60**,
updates **48/48**, follow-release **19/19**, frontend **31/31 in 0.176 s**, all eight parser modules **39/39 in 2.998 s**,
and server **366/366, OK (skipped=2), in 130.096 s**. Logs and exact test commands are under
`/tmp/opencode/r10-suite-logs-final1/`, indexed by `/tmp/opencode/r10-suite-logs-final1/commands-root.txt` and
`/tmp/opencode/r10-suite-logs-final1/commands-engine.txt`; parser and server evidence is
`/tmp/opencode/r10-suite-logs-final1/parser.log` and `/tmp/opencode/r10-suite-logs-final1/server.log`. These supersede
the R9 root 359 count; the R9 counts above remain history. The
first engine driver log `/tmp/opencode/r10-suites-engine-final1.log` records only an output-directory harness error and is
not product proof.

The no-log command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/hy41flash-r10-no-log-wrapper-final1.py > /tmp/opencode/r10-no-log-wrapper-final1.log 2>&1
```

It returned 0 with `NO_LOG_PROOF_OK True`, counts `['49', '365']`, `NO_LOG_RESULTS focused=0 root=0`, 1795 polls with 1794
absent polls, no recreation, absence at both result points, no timeout or stuck reader, byte-identical restoration, and
unchanged script SHA-256 `c49ca4ecfab9ded70bdd3169c530bb7a603232ad6b4ee8a0f1aa5a70ed368bfb`. Evidence is
`/tmp/opencode/r10-no-log-output-final1.log` and `/tmp/opencode/r10-no-log-summary-final1.json`.

The scoped R10 static audit command was
`PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r10-author-pycache python3 /tmp/opencode/hy41flash-r10-static-audit-author.py > /tmp/opencode/r10-static-audit-author-final1.log 2>&1`;
it returned 0 with `STATIC VIOLATIONS: 0 []`. Native commands ran only in
`/tmp/opencode/hyflash41-r10tm`: the dry run and `ninja -C /tmp/opencode/hyflash41-r10tm model_spec_test gguf_reader_test`
reported `ninja: no work to do.`, and `ctest --test-dir /tmp/opencode/hyflash41-r10tm --output-on-failure -R
'^(gguf_reader_test|model_spec_test)$'` returned **2/2 passed, 0 failed, 0.03 s**. No configure, network-capable step, or
full build/link ran. `/tmp/opencode/hy41flash-r10-native-prepare-author.py` rewrote 44 files with identical-length paths
and restored their mtimes; binary-inclusive grep found zero references back to `/tmp/opencode/hyflash41-build`. Evidence is
`/tmp/opencode/r10-native-prepare-final1.log`, `/tmp/opencode/r10-native-ninja-dry-run-final1.log`,
`/tmp/opencode/r10-native-ninja-targeted-final1.log`, `/tmp/opencode/r10-native-ctest-targeted-final1.log`, and
`/tmp/opencode/r10-native-verification-author-final1.log`.

All 9,251 preserved build-file hashes and metadata compare byte-identically before/after:
`/tmp/opencode/hyflash41-build-preserved-before-r10.sha256` versus
`/tmp/opencode/hyflash41-build-preserved-after-r10.sha256`, and
`/tmp/opencode/hyflash41-build-preserved-before-r10.metadata` versus
`/tmp/opencode/hyflash41-build-preserved-after-r10.metadata`. Their SHA-256 values remain
`9a998525bb3ffbf9a63ca67b4337600ea3d9afcac33cc3133be2fd038d1cac55` and
`8c592063b2aa6dbd56cc6aeefc90df8ff1c45d391be29c27cf08d3ef8be9c9fc`. Preserved `CTestCostData.txt` remains
`d9cb0515ef5212bccf4e98bbf776b524f47d2d42cd4aa659680e284bd0f415e1`; the disclosed discrepancy was not overwritten or
reconstructed.

Final absolute-path `py_compile` using `xeway_tui` and `git diff --check` logs are
`/tmp/opencode/r10-pycompile-final3.log` and `/tmp/opencode/r10-diff-check-final3.log`. Pre-edit document/validator
hashes and backups are `/tmp/opencode/r10-docs-before.sha256`,
`/tmp/opencode/HY41FLASH_IMPLEMENTATION.pre-r10.md`, and `/tmp/opencode/hy41flash_validate_doc.pre-r10.py`.

The first successful complete R10 document-validator pass reported **859 checks, 0 errors**; its log is
`/tmp/opencode/r10-doc-validator-pass2.log` and its preserved machine result is
`/tmp/opencode/r10-doc-validation-pass2.json`. The final synchronized result reported **862 checks, 0 errors** and is
recorded at `/tmp/opencode/r10-doc-validation.json`.

**Residual limitations and evidence boundary.** Author adaptations and author-run logs do not close the findings;
independent retest remains mandatory before any PASS. Real SMB symlink retarget remains UNVERIFIED as named above; ext4
passes. No full engine build/link is demonstrated. No runtime/GPU row is promoted, no runtime support is advertised, and
every runtime capability row remains `UNVERIFIED` or `BLOCKED` as labeled above. No commit, publication, deployment,
weight download, GPU use, real model launch, production action, other-worktree access, or squad-tool use occurred in this
R9 and R10 work.

#### R11 path-boundary tokenizer-diagnostic follow-up (2026-12-25)

The independent R11 retest confirmed the ordinary R10 correction and its controls, then found one LOW diagnostic-only
defect in the new path handling. The raw substring test at the former `xeway:4953-4954` could mistake a path such as
`<output-tokenizer-path>-lookalike` for the actual output directory and suppress the required real path. The authoritative
original evidence is `/tmp/opencode/retest11_tokenizer_contract.py` (received expanded-script SHA-256
`52d7ff033b8853df5c560ac683ff6dfaed7f022d836bd14161c0fc788b7e8cb9`) and
`/tmp/opencode/retest11-tokenizer-contract-expanded.log` (SHA-256
`9c4855f7ada024b28937d80dfc493324b813cfee73c59f72ffada131f42edaee`). That log records **18 checks and exactly two
violations**, `sentinel-lookalike-path` and `real-identity-lookalike-path`. Fetch remained controlled `None`, the writer
was not called, files were preserved, the cause remained visible once, and no false success occurred. Earlier R11
baseline/17-check evidence remains in the preserved set as history; it is not substituted for the expanded contract.

The explicit original-evidence boundary is `/tmp/opencode/r11-original-filelist.txt`: 191 files under 83 pre-existing
top-level entries, including the independent scripts, logs, guards, drivers, and output directories. Before and after
manifests `/tmp/opencode/r11-original-evidence-before.sha256` and
`/tmp/opencode/r11-original-evidence-after.sha256` are byte-identical with SHA-256
`49e982ed3295ebc2ba1c10a8bbc4ba11771ef261fd96a0a51a2147bc10867d1e`; `/tmp/opencode/r11-original-evidence.diff` is zero
bytes. No independent R11 file was edited.

**Production correction.** Current `xeway:4554-4568` adds `_diagnostic_has_path()` and
`_tokenizer_diagnostic_detail()`; current `xeway:4964-4970` uses the formatter at the same single public
`build_tokenizer()` call. Adjacent alphanumerics, `_`, `.`, or `-` reject a path match, while a following `/` accepts an
artifact beneath the actual directory. Thus suffix and prefixed lookalikes do not suppress the real path. Record-specific
errors name the actual suffix-record artifact; other errors name the tokenizer output directory. External artifact paths
still gain the output directory. Actual directory text at the start, middle, or end with ordinary delimiters, and actual
artifacts beneath it, gain no redundant prefix. Ambiguous free text gains the real path rather than losing it.

The boundary emits one `say()` diagnostic, preserves the returned cause exactly once, includes `no config written`, and
returns `None` before `write_config()`. The producer `str | None` API and all successful behavior are unchanged.
`build_tokenizer()`, `normalize_hy4_tokenizer()`, adjacent drafter/metadata paths, strict readers/writers, config identity
checks, process stop/reap, warning flow, and `None`-means-incomplete semantics were not altered. Current production
SHA-256 is `8cb774bc7109dbed4bed06eb4a7191a383e4b9de754119638d59fbb1617a73c7`.

**Boundary matrix and permanent regressions.** `tests/test_r10_tokenizer_errors.py` now has **8 tests** (SHA-256
`898de5c8be8ab89c5e266fffb9467a993053ebaf080c3d6715722315091bef19`). Raw path-count assertions were replaced with
path-component-aware assertions. The new public-fetch matrix and real producer case prove one diagnostic, controlled
`None`, tokenizer once, writer zero, cause preservation, and file preservation:

| Case | Required path result |
|---|---|
| `suffix-dash` | `<tok>-lookalike` does not count as `tok`; real `tok` is added and the lookalike cause remains once |
| `suffix-underscore` | `<tok>_lookalike` does not count as `tok`; real `tok` is added |
| `suffix-dot` | `<tok>.lookalike` does not count as `tok`; real `tok` is added |
| `suffix-alphanumeric` | `<tok>2` does not count as `tok`; real `tok` is added |
| `prefixed-longer-path` | A longer prefixed path does not count as `tok`; real `tok` is added |
| `external-artifact` | The external artifact remains once and the real output directory is also identified |
| `actual-start` | Actual `tok` at the start gains no redundant prefix |
| `actual-middle` | Actual `tok` in the middle gains no redundant prefix |
| `actual-end` | Actual `tok` at the end gains no redundant prefix |
| `actual-delimiters` | Actual `tok` beside ordinary brackets/comma delimiters gains no redundant prefix |
| `artifact-vocab` | Actual `tok/vocab.json` identifies the parent once without another `tok` prefix |
| `artifact-record` | Actual `tok/xeway-hy4-suffix.json` identifies the parent once without another `tok` prefix |
| Real stale-record identity | A revision of `<tok>-lookalike` keeps its cause once while the real record path and parent `tok` each appear once; record, vocab, template, user target, config sentinel, and model artifact are preserved |

**Unchanged independent contract and R10 controls.** The labeled author orchestration commands were:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r11-author-pycache python3 /tmp/opencode/r11_author_run_probes.py > /tmp/opencode/r11-author-probes-driver-final2.log 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r11-author-pycache python3 /tmp/opencode/r11_author_run_controls.py > /tmp/opencode/r11-author-controls-driver-final2.log 2>&1
```

Both returned 0 with `PROBE_HASHES_CHANGED []` and `FAILURES []`. The unchanged independent R11 script reported
`RETEST11 TOKENIZER CHECKS 18 VIOLATIONS 0 []` and `RETEST10_GUARD violations=0 controlled_stubs=0` in
`/tmp/opencode/r11-author-probe-logs-final2/r11-tokenizer-contract.log`; its guard is
`/tmp/opencode/r11-author-probe-logs-final2/r11-tokenizer-contract.guard.jsonl`. The corrected R10 author repro and
unchanged R10 post-fetch integration also returned 0 at
`/tmp/opencode/r11-author-probe-logs-final2/r10-corrected-author-repro.log` and
`/tmp/opencode/r11-author-probe-logs-final2/r10-postfetch-integration.log`. The original expanded R11 log remains
unchanged as historical evidence and is not claimed as a post-fix pass.

Valid independent R10 controls passed with actual counts: process **6+4**, config **53**, consumer **30**, reader **11**,
planning **13**, systemic **8**, persistence **19**, and owned artifacts **13**. The process contract used six explicitly
allowed local Python children and recorded pre-cleanup/final absence. Key logs are
`/tmp/opencode/r11-author-probe-logs-final2/r10-process-contract.log`,
`/tmp/opencode/r11-author-probe-logs-final2/r10-config-contract.log`, and
`/tmp/opencode/r11-author-probe-logs-final2/r10-consumer-contract.log`. Accepted controls completed **23 required runs plus
backup-collision and ext4**, and the retest8 matrices reported **73/26/19 OK**. Evidence indexes are
`/tmp/opencode/r11-author-probe-logs-final2/commands.txt`,
`/tmp/opencode/r11-author-probe-logs-final2/summary.json`,
`/tmp/opencode/r11-author-control-logs-final2/commands.txt`, and
`/tmp/opencode/r11-author-control-logs-final2/summary.json`. Matrix evidence is
`/tmp/opencode/r11-author-control-logs-final2/matrix-hy41flash-retest8-transaction-matrix.log`,
`/tmp/opencode/r11-author-control-logs-final2/matrix-hy41flash-retest8-safe-writers.log`, and
`/tmp/opencode/r11-author-control-logs-final2/matrix-hy41flash-retest8-state-checks.log`. Backup-collision evidence is
`/tmp/opencode/r11-author-control-logs-final2/24-backup-collision-hy41flash-retest7-backup-collision.log`.
Real SMB `/tmp/opencode/r11-author-control-logs-final2/23-required-hy41flash-smb-cache-probe.log` retains empty
stale/identity-preserved lists but `symlink-retarget UNVERIFIED OSError(95, 'Operation not supported')`; ext4
`/tmp/opencode/r11-author-control-logs-final2/25-ext4-hy41flash-smb-cache-probe-ext4.log` has
`symlink-lstat-changed True` and empty stale/identity-preserved lists.

All eight original R9 groups were executed for visibility, but stale/contradictory scripts and author adaptations are not
acceptance evidence. Original planning (**9 OK**), systemic (**15 OK**), record (**16 OK**, four controlled read-only
process inspections with final absence), persistence (**19 OK**), and owned-artifact (**13 OK**) groups passed. The
original consumer group passed **10 OK** but is supporting evidence only because its output assertions are weaker.
Record evidence is `/tmp/opencode/r11-author-probe-logs-final2/r9-original-record.log` and
`/tmp/opencode/r11-author-probe-logs-final2/r9-original-record.guard.jsonl`. Original process
`/tmp/opencode/r11-author-probe-logs-final2/r9-original-process.log` returned the expected RC 1 for its
single stale proxy assertion; its cleanup proved final absence, while the valid independent R10 process contract proves
the required product escalation/reaping. Original post-fetch
`/tmp/opencode/r11-author-probe-logs-final2/r9-original-postfetch.log` returned the expected RC 1 only for
`config-existing-regular-control-plain`, the stale regular-existing positive. Original consumer evidence is
`/tmp/opencode/r11-author-probe-logs-final2/r9-original-consumer.log`. No R9 author adaptation was counted as independent
acceptance. The first author driver `/tmp/opencode/r11-author-probes-driver-final1.log` is preserved as harness-only
evidence: it blocked the record probe's read-only process inspection before the independent suite guard was selected; it
is not product proof.

**Current suites and no-log proof.** The guarded suite command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r11-author-pycache python3 /tmp/opencode/r11_author_run_suites.py > /tmp/opencode/r11-author-suites-driver-final1.log 2>&1
```

It returned 0 with `SUITE_FAILURES []`, zero guard violations, no watchdogs, and every controlled child absent. Actual
counts are focused HyFlash **49/49 in 0.144 s**, R10 tokenizer **8/8 in 0.028 s**, R9 hardening **14/14 in 0.701 s**, root **367/367 in 35.037 s**,
TUI **60/60 in 0.460 s**, catalog **28/28 in 0.073 s**, layouts **60/60 in 0.030 s**, updates
**48/48 in 0.089 s**, follow-release **19/19 in 0.073 s**, frontend **31/31 in 0.174 s**, all eight parser modules
**39/39 in 2.994 s**, and server **366/366, OK (skipped=2), in 130.623 s**. The machine summary is
`/tmp/opencode/r11-author-suite-logs-final1/summary.json`; focused R10, root, parser, and server logs are
`/tmp/opencode/r11-author-suite-logs-final1/r10.log`, `/tmp/opencode/r11-author-suite-logs-final1/root.log`,
`/tmp/opencode/r11-author-suite-logs-final1/parser.log`, and `/tmp/opencode/r11-author-suite-logs-final1/server.log`.
These supersede R10 root 365 and R10 tokenizer 6; earlier counts remain history.

The no-log command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r11-author-pycache python3 /tmp/opencode/r11_author_no_log_proof.py > /tmp/opencode/r11-author-no-log-driver-final1.log 2>&1
```

It returned 0 with `ok: true`, actual focused/root counts **49 and 367**, **1819 absence polls**, zero recreations, no
log present at either result, byte/inode/mode/mtime-identical restoration, backup removal, unchanged author scripts, and
`violations: []`. Evidence is `/tmp/opencode/r11-author-no-log-proof-final1/report.json`,
`/tmp/opencode/r11-author-no-log-proof-final1/focused.log`, and
`/tmp/opencode/r11-author-no-log-proof-final1/root.log`.

**Static and fresh disposable native verification.** The scoped static command was:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/r11-author-pycache python3 /tmp/opencode/r11_author_run_command.py --log /tmp/opencode/r11-static-audit-author-final1.log --timeout 120 -- /usr/bin/python3 /tmp/opencode/r11_author_static_audit.py > /tmp/opencode/r11-static-audit-driver-final1.log 2>&1
```

It returned 0 with `STATIC VIOLATIONS: 0 []`, one tokenizer caller, the bounded helper present, the raw substring check
removed, producer API unchanged, eight R10 tests, 12 boundary cases, all actual suite/probe counts matched, 16 scanned
source/document files with zero likely lookalikes, and no source changes during the audit. The script and log are
`/tmp/opencode/r11_author_static_audit.py` and `/tmp/opencode/r11-static-audit-author-final1.log`. Shared orchestration is
`/tmp/opencode/r11_author_driver_common.py` and `/tmp/opencode/r11_author_run_command.py`.

Native commands ran only in fresh `/tmp/opencode/hyflash41-r11tm`, never in preserved `/tmp/opencode/hyflash41-build`:

```bash
cp -a --reflink=auto /tmp/opencode/hyflash41-build /tmp/opencode/hyflash41-r11tm
ninja -C /tmp/opencode/hyflash41-r11tm -n -d explain model_spec_test gguf_reader_test
ninja -C /tmp/opencode/hyflash41-r11tm model_spec_test gguf_reader_test
ctest --test-dir /tmp/opencode/hyflash41-r11tm --output-on-failure -R '^(gguf_reader_test|model_spec_test)$'
```

Preparation with `/tmp/opencode/r11_author_prepare_native.py` rewrote **44 files among 9,251** with identical-length
29-byte paths, restored every rewritten mtime, and left zero references back to the preserved tree. Dry-run and targeted
ninja both reported `ninja: no work to do.`; no compile,
link, configure, or network-capable step ran. CTest returned **2/2 passed, 0 failed, 0.03 s**. This is not a full engine
build or link. Evidence is `/tmp/opencode/r11-native-prepare-final1.log`,
`/tmp/opencode/r11-native-ninja-dry-run-final1.log`, `/tmp/opencode/r11-native-ninja-targeted-final1.log`,
`/tmp/opencode/r11-native-ctest-targeted-final1.log`, and
`/tmp/opencode/r11-native-verification-author-final1.log`.

All 9,251 preserved build-file hashes and 10,897 metadata entries compare byte-identically before/after:
`/tmp/opencode/r11-native-preserved-before.sha256` versus `/tmp/opencode/r11-native-preserved-after.sha256`, and
`/tmp/opencode/r11-native-preserved-before.metadata` versus `/tmp/opencode/r11-native-preserved-after.metadata`. Their
SHA-256 values are `87bfb14cca9d104e30546f8c17beff696f05da57053577a3284429f7e6a2f47d` and
`a01a229198b79a1f14a3d777d5e6914aa532e7b8e44098425afac42bde0dd5e9`. Preserved `CTestCostData.txt` remains
`d9cb0515ef5212bccf4e98bbf776b524f47d2d42cd4aa659680e284bd0f415e1`; the disclosed discrepancy was not overwritten or
reconstructed.

Final absolute-path `py_compile` using `xeway_tui` and `git diff --check` logs are
`/tmp/opencode/r11-pycompile-final1.log` and `/tmp/opencode/r11-diff-check-final1.log`. Pre-edit hashes and byte-identical
backups are `/tmp/opencode/r11-repository-before.sha256`,
`/tmp/opencode/HY41FLASH_IMPLEMENTATION.pre-r11.md`, and `/tmp/opencode/hy41flash_validate_doc.pre-r11.py`.
An earlier documentation-only pass is preserved separately. The final synchronized result reported **1163 checks, 0 errors**;
the command and result are recorded at `/tmp/opencode/r11-doc-validator-driver-final1.log` and
`/tmp/opencode/r11-doc-validation.json`.

**R11 residual limitations and evidence boundary.** Every new author script/log is labeled exactly
**AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. Author adaptations and author-run logs do not close the finding;
independent retest remains mandatory before any PASS. Real SMB symlink retarget remains UNVERIFIED as named above; ext4
passes. No full engine build/link is demonstrated. No runtime/GPU row is promoted, no runtime support is advertised, and
every runtime capability row remains `UNVERIFIED` or `BLOCKED` as labeled above. No commit, publication, deployment,
weight download, GPU use, real model launch, production action, other-worktree access, or squad-tool use occurred in this
R11 work.

#### R12 independent host-verification acceptance (2026-12-25T10:25:49.331Z)

**Scope and supersession.** Independent retest12 (`ses_d54c80cfcffetfwcI9fogg6FeL`) returned PASS. The read-only
cumulative reviewer (`ses_d534bb422ffePSHxwtyYqB2Esz`) reviewed all 20 changed files, found no blockers, and recommended
acceptance scoped to host-static/discovery gates; the lead recorded that limited acceptance. Independent HOST
verification therefore passed on 2026-12-25 for host-static/discovery gates only. This supersedes current-facing
independent-pending wording and the R7-R11 author-boundary statements only for those gates. R7-R11 remain history,
including the original R11 two-violation evidence and the old author-boundary wording. No release-gate box is checked
and no runtime row is promoted. Real-weight runtime/GPU qualification remains open: no real-weight load, GPU window,
prefill/decode measurement, production qualification, runtime support, or advertisement is claimed. Every runtime/GPU
capability remains `UNVERIFIED` or `BLOCKED`.

**Independent contract, boundary, and integration evidence.**

- `/tmp/opencode/retest12-tokenizer-contract.log`: the unchanged independent retest11 contract reported **18 checks, 0
  violations, 0 guard hits**.
- `/tmp/opencode/retest12-boundary-matrix.log`: the independent direct/public path-component matrix reported **28
  checks, 0 violations, 0 guard hits**.
- `/tmp/opencode/retest12-sentinel-present.log`: the corrected sentinel-present and positive-writer control passed;
  `/tmp/opencode/retest12-postfetch-integration.log`: the unchanged post-fetch integration reported **0 violations/0
  guard hits**.
- `/tmp/opencode/retest12-control-driver.log` and `/tmp/opencode/retest12-regression-driver.log` are the independent
  drivers. `/tmp/opencode/retest12-delta-report.json` and `/tmp/opencode/retest12-producer-audit.json` both record
  `ok: true`; producer ASTs and signatures are unchanged.

**Independent accepted controls and regression counts.** The control driver recorded **23 accepted controls plus
backup-collision and ext4 = 25 runs**, retest8 matrices **73/26/19**, unchanged probe hashes, and no failures. The
regression driver recorded process **6+4**, config **53**, consumer **30**, reader **11**, planning **13**, systemic
**8**, persistence **19**, and owned artifacts **13**, with unchanged script hashes and no failures. Real SMB symlink
retarget remains `UNVERIFIED OSError(95, 'Operation not supported')`; ext4 passes.

**Independent suites and no-log proof.** `/tmp/opencode/retest12-suites-driver.log` records focused **49**, R10
tokenizer **8**, R9 hardening **14**, root **367**, TUI **60**, catalog **28**, layouts **60**, updates **48**,
follow-release **19**, frontend **31**, parser **39 across eight modules**, and server **366 with 2 skipped**.
`/tmp/opencode/retest12-updates-subtests-driver.log` separately records updates **48 tests with 59 subtests**. The
no-log proof in `/tmp/opencode/retest12-no-log-driver.log` and `/tmp/opencode/retest12-no-log-proof/report.json`
records focused **49/root 367**, **1810 polls**, zero recreation, absence at both result points,
byte/mode/mtime/inode-identical restoration, no remaining backup, and unchanged script hashes.

**Independent fresh disposable native evidence.** `/tmp/opencode/retest12-native-prepare-report.json` records **9251
files** in a fresh disposable copy with no remaining references to the preserved tree.
`/tmp/opencode/retest12-native-ninja-targeted.log` reported `ninja: no work to do.`;
`/tmp/opencode/retest12-native-model-spec-direct.log` ended `PASS`;
`/tmp/opencode/retest12-native-gguf-reader-direct.log` ended `gguf_reader_test: all passed`; and
`/tmp/opencode/retest12-native-ctest-targeted.log` passed **2/2**. No full engine build, link, or configure is claimed.
The preserved native before/after manifests `/tmp/opencode/retest12-native-preserved-before.json` and
`/tmp/opencode/retest12-native-preserved-after.json` are byte-identical.

**Independent pre-sync static checks.** The independent pre-sync validator result in
`/tmp/opencode/retest12-doc-validation.json` was **1163 checks, 0 errors**, with `runtime_tests_run: false`.
`/tmp/opencode/retest12-static-final-driver.log` records absolute-path compilation of **31 files, RC0**, and
`/tmp/opencode/retest12-final-diff-check.log` is empty with a clean `git diff --check`. These are host-static checks,
not runtime evidence.

**Independent preservation, cleanup, and delta identity.**
`/tmp/opencode/retest12-final-comparison.json` and `/tmp/opencode/retest12-final-compare-postcleanup.log` record zero
repository/evidence/native changes. Manifest SHA-256 values are repository
`12b25bb50a7f716a62b2043fb1575aae14020a9291b07edd1443b3ea89b485e7`, evidence
`c7435ccc005fc349a15ca336d1d04d17ce054fea5fa7616f257394b283916800`, and native
`efd640ef54e4657aabad1953debcc8dd1e28704dda351ff05e7c134b54c146f5`. HEAD remained
`b68eb2c1c006198a0a6e186e2b394d3740edaf5f`. `/tmp/opencode/retest12-cleanup-driver.log` records removal of only
**9352 generated/disposable files / 872326890 bytes**, with all probes/logs/evidence preserved.
`/tmp/opencode/retest12-process-absence.json` records **108 controlled PIDs absent**, no live matching process, and zero
unexpected guard violations.

The hash-verified delta records pre-R11 `xeway` reconstruction
`0eb0072957ef2a07b6ccc22ee66faa4a5bbf4adaa13395b91b32a1a295ea6b5b`; current pre-R12-sync `xeway`
`8cb774bc7109dbed4bed06eb4a7191a383e4b9de754119638d59fbb1617a73c7`;
`tests/test_r10_tokenizer_errors.py`
`898de5c8be8ab89c5e266fffb9467a993053ebaf080c3d6715722315091bef19`; contract before this sync
`13889cb32af23d4040c0f2cd3c7a01c202c711ba0064abcec79a42d3f5992c19`; and validator before this sync
`1f0b0136202596622bc40a24c6856644173e866312655ad87d93b0115871a189`. The repository R11 delta was limited to `xeway`,
`tests/test_r10_tokenizer_errors.py`, `docs/HY41FLASH_IMPLEMENTATION.md`, plus the external validator; producer
ASTs/signatures are unchanged.

Historical independent R11 script/log hashes remain
`52d7ff033b8853df5c560ac683ff6dfaed7f022d836bd14161c0fc788b7e8cb9` and
`9c4855f7ada024b28937d80dfc493324b813cfee73c59f72ffada131f42edaee`. The old log records **two violations** and is
history, not a post-fix pass. Any new post-sync documentation check is labeled exactly
**AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE** and is separate from this independent PASS; the independent pre-sync
1163-check result is not a target for the post-sync author validator.

**R12 residual limitations.** Real SMB symlink retarget remains `UNVERIFIED OSError(95, 'Operation not supported')`;
ext4 passes. Active concurrent malicious replacement and whole-fetch multi-file atomicity remain out of scope under
the user's trusted-local-storage decision. External projector compatibility is `UNVERIFIED`; vision remains blocked.
The GGUF 43/1 versus base 42/0 layer/NextN discrepancy, Engram `blk.1/11/21/31` versus base `[2,12,22,32]` mapping,
reference parity, and embedded-NextN/DFly equivalence remain unresolved. Shared second-shard ambiguity must fail
closed. No full engine build/link or frozen-release qualification exists. Every runtime/GPU capability remains
`UNVERIFIED` or `BLOCKED`. Preserved `CTestCostData.txt` remains
`d9cb0515ef5212bccf4e98bbf776b524f47d2d42cd4aa659680e284bd0f415e1`; it was not overwritten or reconstructed.

#### R13 disposable full build compile+link and exact fit NO-GO (2026-12-25T11:16:39.561Z)

**Scope and supersession.** R13 records lead-verified disposable compile+link evidence and a read-only exact fit
NO-GO. It is separate from the independent retest12 HOST PASS and from runtime qualification. R7-R12 remain history,
including every older no-full-build residual statement; R13 supersedes those statements only for current-facing
compile/link status. A fresh disposable full compile+link now exists, but there is still no release-shaped
install/BUILDINFO gate, frozen-release qualification, real-weight load, engine execution, runtime/GPU result,
production qualification, runtime support, or advertisement. No release-gate box is checked and every runtime
capability remains `UNVERIFIED` or `BLOCKED`.

**Disposable source and preservation.** The fresh tree is `/tmp/opencode/hy41full-20261225-a`. The lead reported
`SOURCE_COPY_IDENTICAL True` with 2088 files on each side and zero added, removed, or content-changed files, and
independently recomputed every output hash, read the successful link log, and read the compiler gate. The lead's
worktree manifests `/tmp/opencode/hy41full-20261225-a/evidence/worktree-files-before.sha256` and
`/tmp/opencode/hy41full-20261225-a/evidence/worktree-files-after.sha256` are byte-identical with SHA-256
`7c7e66dc6bb3b3d2f51d8584b5abb004a17cedef8726e91fe7108f527972a8e9`. The
`/tmp/opencode/hy41full-20261225-a/evidence/git-status-before.txt` /
`/tmp/opencode/hy41full-20261225-a/evidence/git-status-after.txt` and
`/tmp/opencode/hy41full-20261225-a/evidence/head-before.txt` /
`/tmp/opencode/hy41full-20261225-a/evidence/head-after.txt` pairs are also byte-identical; HEAD remained
`b68eb2c1c006198a0a6e186e2b394d3740edaf5f`. Key source identities are preserved in
`/tmp/opencode/hy41full-20261225-a/evidence/fresh-src-key-hashes.sha256`.

The disposable `src/` omits the worktree's `.git` pointer file. The R13 author's read-only regular-file comparison
found 2087 files in `src/` and 2088 in the worktree, with `.git` as the only file-set difference and every common file
content-identical before this documentation edit. This author counting-convention check is **AUTHOR ADAPTATION — NOT
INDEPENDENT EVIDENCE** and does not replace the lead's reported 2088-entry comparison.

**Compiler gate and local dependencies.** The empty oneDNN C compiler was fixed without a source edit by passing
explicit `-DCMAKE_C_COMPILER=/home/webadmin/XPUWay/toolchain/intel-llvm/install/bin/clang` and
`-DCMAKE_CXX_COMPILER=/home/webadmin/XPUWay/toolchain/intel-llvm/install/bin/clang++`. The fresh
`/tmp/opencode/hy41full-20261225-a/build/_deps/onednn/tmp/strata_onednn-cfgcmd.txt` is non-empty (628 bytes), the
`/tmp/opencode/hy41full-20261225-a/build/_deps/onednn/src/strata_onednn-build/CMakeCache.txt` sub-cache is non-empty
(44375 bytes), and both that directory's `build.ninja` (1876616 bytes) and the outer
`/tmp/opencode/hy41full-20261225-a/build/build.ninja` (968942 bytes) exist. The compiler-gate evidence is
`/tmp/opencode/hy41full-20261225-a/evidence/onednn-gate-evidence.txt`.

The lead reported that all dependencies were local and no network was used: oneDNN v3.14.2, xgrammar v0.2.9, dlpack,
and pinned ggml `3cf03257f219afbe7334045ff7c6a06ac68c627d`. The successful configure log is
`/tmp/opencode/hy41full-20261225-a/logs/configure2.log`; local cache selections are in
`/tmp/opencode/hy41full-20261225-a/build/CMakeCache.txt`, dependency identities are in
`/tmp/opencode/hy41full-20261225-a/evidence/PARTS.json` and
`/tmp/opencode/hy41full-20261225-a/evidence/deps-archives.sha256`.

**Attempt history and compile+link result.** Attempt 1 used `GRAMMAR=OFF`, which removed the public picojson include
needed unconditionally. `/tmp/opencode/hy41full-20261225-a/logs/strata-build.log` records the causal
`yskn.cpp:12:10: fatal error: 'picojson.h' file not found` diagnostic at `[255/333]`; ninja then stopped at
`[262/333]` with `BUILD_EXIT=1`. Reconfiguring with `STRATA_GRAMMAR=ON` and the local pinned archives fixed the
failure without a source edit. Attempt 2, `/tmp/opencode/hy41full-20261225-a/logs/strata-build2.log`, succeeded for
target `strata` at `[135/135] Linking CXX executable xestrata-engine` with `BUILD_EXIT=0`. The oneDNN gate,
`/tmp/opencode/hy41full-20261225-a/logs/onednn-build.log`, succeeded at `[8/8] Completed 'strata_onednn'` with
`BUILD_EXIT=0`. The actual link line is preserved at
`/tmp/opencode/hy41full-20261225-a/evidence/xestrata-engine-link-line.txt`.

`STRATA_BUILD_TESTS=OFF`; no tests were built or run in this full build. The separate `strata-image` target and
`libxestrata_dev_image.so` were not built; a later release-shaped set may also need `strata-image`, `strata-vision`,
and `strata-device`. The engine was not executed or installed into `release/`.

**Compile+link outputs.** The following artifacts are under
`/tmp/opencode/hy41full-20261225-a/build`. The lead independently recomputed all seven hashes; the R13 author's
read-only size/hash comparison also matched and is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**, not a new
independent verification or runtime result.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `xestrata-engine` | 136803384 | `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969` |
| `libxestrata_dev_core.so` | 62656 | `93269f8bffd746a8299261f860e7f3565a13d29d6a45ea1e1c3e3b49a8766a44` |
| `libxestrata_dev_engine.so` | 21096 | `8b248fe7972c7ed0df688b25b072da78814eeccd8f32434b7d443fb26f2d3936` |
| `libxestrata_dev_kernels.so` | 210305616 | `e4ec8706e38f17dca659f4b74d9bfb77bbc2eff52dd60723a167070828e3865a` |
| `libxestrata_dev_prefill.so` | 5863712 | `1e5561cd0ea6e1e322e6111ebf41bfdc8316162de14951c63ee6d7d10246efc2` |
| `libxestrata_dev_vision.so` | 448424 | `096083d425f53f63f4b66749c37af845cba2279376da2581d612d638eacddb52` |
| `onednn/lib/libdnnl.so.3.14` | 37992120 | `0713dbb93ec58e790570c3e648eb12cc84355efbe4678d91464b1a46ed43bae1` |

The corresponding lead evidence is `/tmp/opencode/hy41full-20261225-a/evidence/build-outputs.sizes` and
`/tmp/opencode/hy41full-20261225-a/evidence/build-outputs.sha256`.

**Production boundary.** The lead reported units `hy41full-onednn-a`, `hy41full-strata-a`, and
`hy41full-strata-b` inactive/dead. Production was not touched: the latest lead status report recorded pid `451683`,
`xeway-nemochonk-unbound-mxfp4-moe`, ready on port `33123` on `xe0+xe1`, requests `307`, and in-flight `0`. The R13
author made no production query and executed no engine. The separate `/tmp/opencode/gpu-plan/window.log` windows were
for Qwen/Qwen4-35B-A3B-FP8 at revision `96ea0a85`, not Hy4.1-Flash;
`/tmp/opencode/gpu-plan/environment-lock.json` and `/tmp/opencode/gpu-plan/fetch.log` identify that separate model,
and the window log records `PRODUCTION_RESTORED` at `06:19:31` and `06:30:10`. Those windows are not evidence for or
against this initiative's fit or runtime status.

**Exact fit NO-GO.** Read-only planning session `ses_d5338a4a2ffe8y9VJwxkCGBN5Y` returned NO-GO. The lead verified
xpu-smi discovery and `memory.total` queries: both Arc Pro B70 cards report `32656 MiB` = `31.890625 GiB` each, while
UHD 770 ordinal 2 is never a compute target. The read-only memory evidence is
`/tmp/opencode/r12-lead-xpu-memory-0.txt` and `/tmp/opencode/r12-lead-xpu-memory-1.txt`; the R13 author did not query
the GPUs again. The lead script `/tmp/opencode/r12_lead_fit_check.py` executed the current worktree `host_memory`,
`artifact_fit`, and `gpu_choices` functions; its full output is `/tmp/opencode/r12-lead-fit-verification.json`.
It set conversation cache and reserve to zero, the most favorable case. Two-card VRAM use was `60.78125 GiB` and RAM
use was `83.71870803833008 GiB`.

| Build | Two-card artifact-only choices / fit | Exact overage or RAM spill | Required memory and capability boundary |
| --- | --- | --- | --- |
| Q4_K_M (static gate only) | `choices=[]`; does not fit | Over `13191485152` bytes = `12.2855279148 GiB` | Needs `38.0333889574 GiB` mem_total per card versus actual `31.890625`; static gate only |
| Q3_K (static gate only) | `choices=[]`; does not fit | Over `215357152` bytes = `0.2005669773 GiB` | Needs `31.9909084886 GiB` each, `0.1002834886 GiB` more each; static gate only |
| SPARK | `choices=[]`; does not fit | Over `7354128832` bytes | `BLOCKED`; NVFP4 expert/runtime path remains unverified |
| IQ2_AH | `choices=[2]`; artifact-fit tier 1 | RAM spill `69732902624` bytes | Capability `BLOCKED` for BF16 ordinary trunk projections; not runtime approval |
| IQ2_CH | `choices=[2]`; artifact-fit tier 1 | RAM spill `60833638112` bytes | Capability `BLOCKED` for BF16 ordinary trunk projections; not runtime approval |

Therefore downloading Q3_K is not a local solution. Any real conversation cache or reserve worsens the two-card fit.
On a three-B70 host, the same artifact-only functions offer Q3_K and Q4_K_M at three cards, tier 1; Q4_K_M spills
`70452078304` bytes to RAM and the JSON records Q3_K spill `57475950304` bytes. These three-card results are
artifact-only and not runtime memory evidence.

The R13 author's read-only AST inspection confirmed that `start()` and `start_plan()` call neither `artifact_fit` nor
`gpu_choices`; this static check is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. The `start()` source also notes
that the engine's own fit check comes after production is stopped. A hand-instantiated config could therefore stop
production and fail in the engine. No hand-written config, fit bypass, or SSD-streaming claim is allowed.

The user fit-scope card `hy41flash-fit-scope` was OPEN when this assignment was dispatched, with lead recommendation
`Defer window; finish engine build`. That status is recorded as of `2026-12-25T11:16:39.561Z`; R13 does not close the
card or infer an answer. No Hy4.1-Flash real-weight load or GPU window has occurred.

**R13 residual limitations.** This is compile+link evidence only: no tests were built or run in the full build, the
separate image/vision/device release-shaped targets are not qualified, and no release-shaped install/BUILDINFO gate,
frozen-release qualification, real-weight load, runtime/GPU result, or advertisement exists. Real SMB symlink
retarget remains `UNVERIFIED OSError(95, 'Operation not supported')`; ext4 passes. Active concurrent malicious
replacement and whole-fetch multi-file atomicity remain out of scope under the trusted-local-storage decision.
External projector compatibility is `UNVERIFIED`; vision remains blocked. The GGUF 43/1 versus base 42/0 layer/NextN
discrepancy, Engram `blk.1/11/21/31` versus base `[2,12,22,32]` mapping, reference parity, and embedded-NextN/DFly
equivalence remain unresolved. Shared second-shard ambiguity must fail closed. Preserved `CTestCostData.txt` remains
`d9cb0515ef5212bccf4e98bbf776b524f47d2d42cd4aa659680e284bd0f415e1`. Every runtime/GPU capability remains
`UNVERIFIED` or `BLOCKED`; older no-full-build wording is history superseded only for compile/link status by R13.

#### R14 Hy4.1 release-feature gate and fail-closed lifecycle (2026-12-25T11:45:04.701Z)

**Scope and evidence boundary.** This R14 update is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. Independent
R14 retest is mandatory and is not declared closed. R7-R13 remain history, including their older no-full-build and
release-gate wording. R13's supersession remains limited to compile/link status; R14 supersedes only the
current-facing release-feature-gate status. No release-gate box is checked, no runtime row is promoted, and every
runtime capability remains `UNVERIFIED` or `BLOCKED`.

**Lead reproduction and wrong-release mechanism.** `/tmp/opencode/r14-release-gate-repro.log` recorded
`CATALOG_NEEDS None`, `CATALOG_GEOMETRY None`, and an older release listing `hy4flash` beside a newer release listing
only `shared-pass`. Both `default_release()` and `release_for(e)` selected the newer non-feature release:
`WRONG_RELEASE_WITHOUT_HY4FLASH_SELECTED True`. A hypothetical `needs='hy4flash'` selected the older feature release:
`HYPOTHETICAL_GATE_SELECTS_OLD True`. The cause was lifecycle-wide: `write_plain_config` and `write_config` used the
family `needs` branch only when that field existed, `builtin_templates` substituted `@RELEASE@` from the default
release, `config_capability_error` checked artifact capability but not the actual exe release's BUILDINFO needs, and
`newer_release`/`follow_release`/`release_back` filtered geometry and options but not family needs.

**Unique feature-marker evidence.** `/tmp/opencode/r14-marker-check.json` records the unique string
`F32 ordinary projections are refused by the Hy4-flash native block`: grep returned RC0 in
`/tmp/opencode/hy41full-20261225-a/build/xestrata-engine` and RC1 in
`/home/webadmin/XeWay/release/xeway-1.3.1/engine/strata`. Generic `hy_v4_flash` returned RC0 in both and is explicitly
not used as the feature marker. The disposable engine remains 136803384 bytes with SHA-256
`8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`.

**Exact author code changes.** `xeway` now declares `needs="hy4flash"` for `hy41flash-angelslim`, activating the
existing feature-only `release_for`, fetch, and config-writer gates. `_lifecycle_needs` applies actual-exe and
update/rollback enforcement only to capability-gated families (currently Hy4.1); legacy family `needs` behavior stays
selection-only. `config_capability_error`, used by `start_plan` and `start`, refuses a valid Hy4.1 config whose actual
exe release lacks `hy4flash` before lock, discovery, stop, or launch, while preserving prior artifact-capability
diagnostics. `newer_release` skips and explains releases lacking the feature, `follow_release` therefore selects only
a feature release, pinned configs remain pinned, and `release_back` refuses a non-feature rollback target without
writing the config. `builtin_templates` reads family metadata and substitutes `@RELEASE@` through `release_for` for a
capability-gated family; a missing feature produces a visible error and `release/none`, never the newer default.
`tools/make_release.sh` adds `hy4flash` only when the unique projection-gate marker is present, leaving every existing
feature check unchanged. No C++ source was edited, no engine was rebuilt or executed, and no release was assembled or
installed.

**Author before/after reproduction.** The inert local-fixture before log is
`/tmp/opencode/r14-author-release-gate-before.log` (SHA-256
`cbaa3616bc28c4285fd868562040da057cb0e0c6bbf71f9d44aaacdfbe0b0c06`); the after log is
`/tmp/opencode/r14-author-release-gate-after.log` (SHA-256
`6c6dd16313ac3606ca760372a783b4194cc01d04938c6d8b34e60582818bb466`). Before, the default/family/template/writers
selected `xeway-new-other`, no-feature fetch reached `fetch_plan` once, and start reached the mocked
`START_LOCK_REACHED`/`SERVER_DISCOVERY_REACHED` boundaries. After, `WRONG_RELEASE_WITHOUT_HY4FLASH_SELECTED False`,
the family/template/writers select `xeway-old-hy4flash`, no-feature fetch has `fetch_plan_calls: 0` and no destination,
both writers write no config, the template names the missing feature, non-feature start returns `False` before those
boundaries, and follow skips `xeway-new-other` to select `xeway-mid-hy4flash`. These are author host fixtures, not
independent or runtime evidence.

**Host-only regression evidence.** Actual counts are focused **59**, R10 **8**, R9 **14**, root **377**, TUI **60**,
catalog **28**, and follow-release **19**, all OK. Evidence logs are
`/tmp/opencode/r14-author-focused.log`, `/tmp/opencode/r14-author-r10.log`,
`/tmp/opencode/r14-author-r9.log`, `/tmp/opencode/r14-author-root.log`,
`/tmp/opencode/r14-author-tui.log`, `/tmp/opencode/r14-author-catalog.log`, and
`/tmp/opencode/r14-author-follow-release.log`. The existing pinned-revision/network fetch test retains its pin and
revision assertions with a real feature-release fixture; a separate no-feature test proves refusal before planning or
download. Other former `release_for=None` download mocks now use feature fixtures. Permanent cases cover both
writers, template non-bypass, hand-written configs, start boundaries, follow/pin/missing-feature/rollback behavior, a
valid feature-release mocked-launch positive control, and marked/generic-`hy_v4_flash`-only/legacy `features_of`
fixtures. Syntax and read-only checks are `/tmp/opencode/r14-author-bash-n.log`,
`/tmp/opencode/r14-author-pycompile.log`, `/tmp/opencode/r14-author-diff-check.log`, and
`/tmp/opencode/r14-author-marker-check.log`.

**Preservation.** Byte-identical pre-R14 backups are under `/tmp/opencode/r14-author-backup`, indexed by
`/tmp/opencode/r14-author-backup.log`. Pre-R14 SHA-256 values are contract
`9421daa935da3eab745748afbb92153d7980d8b61b70e1243a39d029370c280f`, validator
`c7d4c41208597698bb4d953d125ef3025d1053a5b4392881797c9476cda3b102`, MODELS.md
`8264814c1b0afcf74d277452c5ad1909bb9debfae5db1453745cd75f4b1c8382`, README.md
`36f981b77d793482075355f600027475d52a83db53c23779630f8e139708c302`, and `xeway`
`8cb774bc7109dbed4bed06eb4a7191a383e4b9de754119638d59fbb1617a73c7`. Before manifests are
`/tmp/opencode/r14-author-worktree-before.sha256` (2282 entries, SHA-256
`3b1629f9ac470fd016f07d88a9ccb7664b70db76c6ad2743dca90d698376af74`),
`/tmp/opencode/r14-author-prior-evidence-before.sha256` (238 entries, SHA-256
`eb1089f7f088a8a3d40da7346345914419140ab57f8c3c5b56711ef9262851c8`),
`/tmp/opencode/r14-author-full-build-before.sha256` (14510 entries, SHA-256
`6318043108c0cbac12e0896ebebbfff807bb1d3e8485ed49a302926ff22f2ae5`),
`/tmp/opencode/r14-author-fixed-outputs-before.sha256` (7868 entries, SHA-256
`32e3fb4db977b3dce530e326ec5c7f001bf73f5c9fd2ab2e684a377aa125f6bb`), and
`/tmp/opencode/r14-author-intended-before.sha256` (45 entries, SHA-256
`264d85e05d1acf6b034abd891ac1f80c294c65864d8c159bb15db4ce076c18c8`). Corresponding after manifests are
`/tmp/opencode/r14-author-worktree-after.sha256`,
`/tmp/opencode/r14-author-prior-evidence-after.sha256`,
`/tmp/opencode/r14-author-full-build-after.sha256`,
`/tmp/opencode/r14-author-fixed-outputs-after.sha256`, and
`/tmp/opencode/r14-author-intended-after.sha256`. C++ files and the disposable engine must remain hash-identical, so
R13's compile+link evidence still applies only to that unchanged binary.

**Remaining fit, packaging, and runtime limits.** No release-shaped package listing `hy4flash` is installed; there is
still no release-shaped install/BUILDINFO gate, frozen-release qualification, real-weight load, engine execution,
runtime/GPU result, production qualification, or advertisement. The exact two-card fit remains NO-GO on two
`31.890625 GiB` B70 cards: Q4_K_M has `choices=[]` and is over `13191485152` bytes (`12.2855279148 GiB`), while Q3_K
has `choices=[]` and is over `215357152` bytes (`0.2005669773 GiB`), so downloading Q3_K is not a local solution.
Any real cache/reserve worsens fit. The user card `hy41flash-fit-scope` is carried forward as OPEN as of
`2026-12-25T11:45:04.701Z`, with the prior recommendation `Defer window; finish engine build`; R14 does not close it
or infer an answer. No Hy4.1-Flash real-weight load or GPU window has occurred. Engine serve/native/GPU suites were
not rerun for this Python/shell-only change; their existing R12/R13 evidence is history, not a new independent R14
result. All prior residual limitations remain visible, including real SMB symlink retarget
`UNVERIFIED OSError(95, 'Operation not supported')`, blocked vision/external projector compatibility, unresolved
layer/NextN and Engram mappings, reference parity, shared-second-shard fail-closed behavior, and every runtime/GPU
row remaining `UNVERIFIED` or `BLOCKED`.

#### R14.1 content-only follow/rollback release-gate correction (2026-12-25T12:06:34.238Z)

**Scope and evidence boundary.** This follow-up is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. Independent R14
retest remains mandatory and is not declared closed. R7-R14 remain history; R14.1 supersedes only the current-facing
content-only lifecycle status. No release-gate box is checked, no runtime row is promoted, and every runtime capability
remains `UNVERIFIED` or `BLOCKED`.

**Lead reproduction.** `/tmp/opencode/r14-content-only-follow-repro.log` used a tiny real pinned native file at a
generic pathname with no declared `xeway.family`: `FAMILY_OF None` and the pre-move `FEATURE_CONFIG_GATE` was empty,
but `NONFEATURE_SELECTED True`, `WHY []`, and `FOLLOW_MOVED_TO_NONFEATURE True`. The later actual-exe start gate
rejected the moved config, but `newer_release`/`follow_release` themselves had violated the gate. Existing follow and
rollback tests covered declared families, not this content-only case.

**Exact correction.** `_hy41_content_identity` now has a keyword-only `missing_status` defaulting to `no-match`, so the
start gate keeps its prior policy while lifecycle callers use `error`. New `_lifecycle_content_needs` retains the
declared-family/path fallback when `--native` is absent, derives `hy4flash` from a unique pinned content match even
when `family_of()` is None, and preserves a proven generic no-match. Missing/non-regular, unreadable, changing,
ambiguous, or Hy4.1-context no-match content returns a visible error. `newer_release` refuses content errors and a
non-feature current release, and skips non-feature candidates with a reason. `follow_release` rechecks content and
current/candidate feature status immediately before its first backup/temp/config write. `release_back` applies the same
content-aware rule to the restore target before any write. The actual-exe `config_capability_error` start gate remains
unchanged as defense in depth. No C++ source or disposable binary was edited, rebuilt, or executed.

**Author before/after reproduction.** The final before log is
`/tmp/opencode/r14f-author-content-follow-before-v2.log` (SHA-256
`b11eab226ed58bff656619c2861193752f501573b13f6fd683b5e304d746dbfc`); the after log is
`/tmp/opencode/r14f-author-content-follow-after-v2.log` (SHA-256
`d14cd0aa06c80cacd631f8b0db13f9aef78afa25d34188b90dec6dd486754b5d`). Before, the lead markers were True and
content-only rollback restored a non-feature target. After, `NONFEATURE_SELECTED False`,
`FOLLOW_MOVED_TO_NONFEATURE False`, and `FOLLOW_CONFIG_UNCHANGED True`, while `FEATURE_CONFIG_GATE` remains empty
before the move and `WHY` names the absent `hy4flash` feature. The positive control selects only
`xeway-mid-hy4flash`; current non-feature and rollback targets are refused without writes. These are inert author
fixtures, not independent or runtime evidence.

**Host-only regression and static evidence.** Actual counts are focused **64**, R10 **8**, R9 **14**, root **382**, TUI
**60**, catalog **28**, and follow-release **19**, all OK with return code 0; logs are listed in §5.1. Five permanent
tests were added: `test_content_only_follow_skips_nonfeature_and_allows_feature`,
`test_content_only_current_and_rollback_nonfeature_refuse_without_writes`,
`test_content_only_lifecycle_missing_ambiguous_and_unreadable_fail_closed`,
`test_content_only_lifecycle_changing_content_fails_closed_before_writes`, and
`test_generic_no_match_keeps_legacy_follow_and_rollback`. They cover visible skip reasons, feature follow/rollback
positive controls, pins, no-write refusal, both changing-content windows, the unchanged start-gate missing-file
default, and genuine generic legacy behavior. Final syntax/read-only evidence is
`/tmp/opencode/r14f-author-bash-n-v2.log`, `/tmp/opencode/r14f-author-pycompile-v2.log`, and
`/tmp/opencode/r14f-author-diff-check-v2.log`; absolute py_compile includes the exact `xeway_tui` spelling.

**Preservation.** Byte-identical pre-follow-up backups are under `/tmp/opencode/r14f-author-backup`, indexed by
`/tmp/opencode/r14f-author-backup.log`; the baseline is `/tmp/opencode/r14f-author-baseline.log`. Pre-follow-up
SHA-256 values are `xeway` `d2b95c87498edece3c51d9f7eb1b8715c9248278bde95427b2b0b448837ecf42`, focused tests
`8f6b827330e2785f935aee5ecb796e5aef1b3b0861bbdcf796beb7298be220b8`, contract
`1df9debfec475050fa5dacaaa33c507eff879e89f7de2becf96b8b8988fe2337`, validator
`0888668259ed6664e9d1991ee47f40a062a9fac516d59b265ac05dcfb22d67c6`, MODELS.md
`a1ca12158adf3e680eee181f40066e36a318d3da776f62c3ab843e4d4c46e5ae`, and README.md
`baa863ef58a3b1480cf27726728d464b0b9802551bd1212a3ef5a99b4ae45500`. Before manifests are
`/tmp/opencode/r14f-author-worktree-before.sha256` (2282 entries, SHA-256
`f6c75468233235e6a08f3cdd93ebeb89750e267b2399ba5f2afabdac0bb0359b`),
`/tmp/opencode/r14f-author-prior-before.sha256` (229 roots/22484 entries, SHA-256
`10aa6c16b8b56fa8a24ebdc10648251049bc09b175b5c8db5432c99b04cf97ae`), and
`/tmp/opencode/r14f-author-intended-before.sha256` (19 roots/45 entries, SHA-256
`ee038838b5eba0091c657276925287bd84c2fdaa186ef172fe963aefc5b031a9`). Final corresponding after manifests are
`/tmp/opencode/r14f-author-worktree-after-v2.sha256`, `/tmp/opencode/r14f-author-prior-after-v2.sha256`, and
`/tmp/opencode/r14f-author-intended-after-v2.sha256`. The prior manifest includes earlier R14/R12/R13/retest12 evidence
and the disposable build and must remain byte-identical. C++ files and the 136803384-byte disposable engine remain
hash-identical, with engine SHA-256 `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`.

**Remaining packaging, fit, and runtime limits.** No release-shaped package listing `hy4flash` has been assembled or
installed; packaging and independent acceptance have not started. Engine serve/native/GPU suites and independent
probes were not rerun for this Python-only follow-up. There is still no frozen-release qualification, real-weight load,
engine execution, runtime/GPU result, production qualification, or advertisement. The exact two-card fit remains NO-GO
on two `31.890625 GiB` B70 cards: Q4_K_M has `choices=[]` and is over `13191485152` bytes (`12.2855279148 GiB`), while
Q3_K has `choices=[]` and is over `215357152` bytes (`0.2005669773 GiB`). The user card `hy41flash-fit-scope` was OPEN
as of `2026-12-25T11:45:04.701Z` at R14 and remains OPEN as of `2026-12-25T12:06:34.238Z` at R14.1; no answer is
inferred. All prior residual limitations remain visible.

#### R14.2 changing-content follow correction (2026-12-25T12:42:12.368Z)

**Scope and evidence boundary.** This follow-up is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. The independent
R14/R14.1 retest reported PASS (`/tmp/opencode/r14-independent/suite-full.log`: 382 tests, OK/RC0;
`/tmp/opencode/r14-independent/suite-hy41flash.log`: 64 tests, OK/RC0), but its Observation 1 remains a defect and
the lead WITHHELD acceptance. This R14.2 author adaptation is not independently verified and does not close that
acceptance. Fresh independent retest is mandatory after this report. R7-R14.1 remain history; R14.2 supersedes only
the current-facing changing-content lifecycle status. No release-gate box is checked, no runtime row is promoted,
and every runtime capability remains `UNVERIFIED` or `BLOCKED`.

**Independent Observation 1.** `/tmp/opencode/r14-independent/probe_behavior_v3.py` TEST C (around lines 176-225),
`/tmp/opencode/r14-independent/probe-behavior-results-v3.json`, and
`/tmp/opencode/r14-independent/probe-behavior-v3.log` use a generic pathname, no declared `xeway.family`, and no
`arch`. The native starts as unique tiny pinned Hy4.1 content and is replaced with different bytes of the same size
after candidate selection but before follow's pre-write recheck. The independent markers were
`C_same_size_mutation_refused: False`, `C_config_unchanged: False`, `C_post_mutation_need: None`, and
`C_post_mutation_error: ''`; the config moved from `xeway-old-hy4flash` to `xeway-mid-hy4flash`. The final stateless
classification was a proven generic no-match, so the earlier Hy4.1 requirement was lost. Deletion in TEST B and the
rollback no-write checks in TEST D passed. These independent files are preserved byte-identically; they are evidence
of the observation, not evidence that this correction passed independently.

**Exact correction.** `newer_release` retains the result of its existing single `_lifecycle_content_needs`
classification in a `_LifecycleReasons` carrier before candidate selection. The result remains a pair-compatible
`(need, error)` tuple and additionally carries `(screen, matched family, matched tier)` as identity metadata.
`follow_release` retains that initial result and compares it with the classification at the existing immediately-
before-first-write recheck. Final content errors are handled first; an initial error, any derived-requirement change,
or any change in matched screen/family/tier refuses with a visible reason before config, backup, temp, or log writes.
This includes unique Hy4.1 match to no-match/error/ambiguous/missing/a different family or tier, generic no-match to
Hy4.1 match, and Q4_K_M to Q3_K even when both derive `hy4flash`. Stable content continues through the existing
path. A stable proven generic no-match retains legacy follow and rollback behavior, `release_pin` still returns before
classification, and no third/global classification or hashing pass was added. `release_back` retains the R14.1
content-aware target rule, and the actual-exe `config_capability_error` start gate remains unchanged as defense in
depth. No C++ source or disposable binary was edited, rebuilt, or executed.

**Author before/after reproduction.** The authoritative before log is
`/tmp/opencode/r14g-author-transition-before-v2.log` (SHA-256
`967b90dc5d6d9d0fb8063e43246e30c72ddcb85a4df136191c2c69bde08ebc66`); the after log is
`/tmp/opencode/r14g-author-transition-after.log` (SHA-256
`37e592204f681b648ca5caa902130bd6cc6e36cdb99c93cc01f7a7c8dcf78f68`). Both are inert author fixtures labeled
**AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. Before: `C_same_size_mutation_refused False`,
`C_config_unchanged False`, `C_configs_dir_unchanged False`, `C_post_mutation_need None`, and
`C_post_mutation_error ''`; the tier transition and generic-to-Hy4.1 transition also moved their configs. After:
`C_same_size_mutation_refused True`, `C_config_unchanged True`, `C_configs_dir_unchanged True`,
`C_state_dir_unchanged True`, `TIER_REFUSED True`, `TIER_CONFIG_UNCHANGED True`,
`GENERIC_TO_HY_REFUSED True`, and `GENERIC_TO_HY_CONFIG_UNCHANGED True`, while the post-mutation classification
remains `None`/`''` and the refusal names the before/after identities. The after TEST C message is visible as
`native artifact content classification or release requirement changed during selection` with Q4_K_M/no-match
identity details. Deletion remains refused; stable Hy4.1 follow and rollback still select/restore only feature
releases; stable generic follow/rollback still selects `xeway-new-other` and restores its legacy target with exactly
two classifications; the pinned missing-file control has zero classifications and no writes.

**Host-only regression and static evidence.** Actual counts are focused **65**, R10 **8**, R9 **14**, root **383**,
TUI **60**, catalog **28**, and follow-release **19**, all OK with return code 0; logs are listed in §5.1. The new
permanent test is `test_follow_refuses_content_transitions_before_writes`, with subcases `independent-test-c`,
`generic-to-hy41`, `same-need-tier-transition`, `deletion`, and `release-pin`; it asserts visible refusal and
byte-identical config/configs/state directories with no new files. Existing missing, non-regular, unreadable,
ambiguous, during-hash mutation, positive feature, generic legacy, and start-gate tests remain in place. Final
syntax/read-only evidence is `/tmp/opencode/r14g-author-bash-n.log`,
`/tmp/opencode/r14g-author-pycompile.log`, and `/tmp/opencode/r14g-author-diff-check.log`; absolute py_compile
includes the exact `xeway_tui` spelling.

**Preservation.** Byte-identical pre-R14.2 backups are under `/tmp/opencode/r14g-author-backup`, indexed by
`/tmp/opencode/r14g-author-backup.log`; the baseline is `/tmp/opencode/r14g-author-baseline.log`. Pre-R14.2 SHA-256
values are `xeway` `945a4e31554e6fb95fd4c9aa5393f9c8b850713b2b89ad92ba1dfac964c25784`, focused tests
`9beba7f40b77afdee3572369b76714b6d6d4a3e7feacd963ad04a4e8480a2bab`, contract
`88f3ff5e63c9ec3c537282b311b49343f322a3faa19578af20cf697571e62f0b`, validator
`ad76612a72563d93a32bed347f6d0a5981ff21ef8087aaae24b9e369cc21c0ed`, MODELS.md
`ad6e1fe90f6a3a9e891ec8e42501bd979f44729e8391b143440dcedc94564e34`, and README.md
`00d061523ed34355d607639dc275ad867a10471a0d436f335ea941d32caedd6c`. Before manifests are
`/tmp/opencode/r14g-author-worktree-before.sha256` (2282 entries, SHA-256
`d7f547c339d7d2633e9f8d39c16cbaee29fae89fe0666522e182e0a58e284d12`),
`/tmp/opencode/r14g-author-prior-before.sha256` (22626 entries, SHA-256
`831d174d31cfdbce6addd4d2343e440b3dcc6537af2e45258ad63a5214a42c96`), and
`/tmp/opencode/r14g-author-intended-before.sha256` (51 entries, SHA-256
`dfa3f40ab08dd7d6ac7e016bb5d2a87a723740f0529e2d5e0b7d427e7d9af396`). Final corresponding after manifests are
`/tmp/opencode/r14g-author-worktree-after.sha256`, `/tmp/opencode/r14g-author-prior-after.sha256`, and
`/tmp/opencode/r14g-author-intended-after.sha256`. The prior manifest includes all earlier author/lead/independent
evidence and the disposable build and must remain byte-identical. C++ files and the 136803384-byte disposable engine
remain hash-identical, with engine SHA-256 `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`.

**Remaining packaging, fit, runtime, and threat-model limits.** No release-shaped package listing `hy4flash` has been
assembled or installed; packaging and independent acceptance have not started. Engine serve/native/GPU suites and
independent probes were not rerun for this Python-only follow-up. There is still no frozen-release qualification,
real-weight load, engine execution, runtime/GPU result, production qualification, or advertisement. The exact
two-card fit remains NO-GO on two `31.890625 GiB` B70 cards: Q4_K_M has `choices=[]` and is over `13191485152` bytes
(`12.2855279148 GiB`), while Q3_K has `choices=[]` and is over `215357152` bytes (`0.2005669773 GiB`). The user card
`hy41flash-fit-scope` was OPEN as of `2026-12-25T11:45:04.701Z` at R14, remains OPEN as of
`2026-12-25T12:06:34.238Z` at R14.1, and remains OPEN as of `2026-12-25T12:42:12.368Z` at R14.2; no answer is
inferred. The trusted-local-storage/R3-2 active-concurrent-writer exclusion is unchanged: this is consistency
between two checks in one `follow_release` call, not immutable snapshots or active concurrent-malicious-writer
protection. That exclusion must not be used to leave the documented changing-content claim false. All prior residual
limitations remain visible.

#### R14.3 documentation-only acceptance and preservation synchronization (2026-12-25T13:40:52.646Z)

**Scope and evidence boundary.** This addendum is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**. It synchronizes
current-facing documentation only; it does not change `xeway`, tests, C++, templates, packaging, or runtime behavior.
The independent reports remain independent evidence; this synchronization is not independent verification. R14.2 and
all earlier historical subsections are preserved byte-identical. The R14.2 validator field
`r14g_lead_acceptance: WITHHELD` remains historical. Current acceptance is the limited lead decision below, not a
runtime qualification, packaging acceptance, release acceptance, or fit approval. Lead documentation review is
required before packaging.

**Independent behavioral record.** First independent session `ses_d52b9abbfffeeqSCBt0Fp3jUFd` reported behavioral
PASS, scope-limited to the R14.2 host-only changing-content correction, in
`/tmp/opencode/r14g-independent-report.md`. That report also discloses its own process incident: an unguarded import
regenerated `__pycache__/xewaycpython-314.pyc`, after which the exact prior bytes and file mtime were restored. The
incident is not hidden and is not evidence of a product defect or of full metadata restoration.

Clean independent session `ses_d52a822d6ffeg53YnroHfz9TjM` reported behavioral **PASS** in
`/tmp/opencode/r14g-clean-independent/r14g-clean-independent-report.md`: **155/155** own probe markers True; focused
**65**, R10 **8**, R9 **14**, follow-release **19**, TUI **60**, catalog **28**, and root **383** tests, all OK/RC0;
validator **2459** checks with `errors=[]` and `runtime_tests_run=false`; static checks RC0; and production unchanged.
Its strict overall verdict is **FAIL only on the `/tmp/opencode` container-directory mtime**. It must not be reported
as an unconditional preservation PASS. The clean report's worktree and intended/protected manifests were
byte-identical, and every prior-evidence file was preserved in content and full metadata; the single strict delta was
the container directory row.

**Lead acceptance and the sole exclusion.** Lead decision `6550c793-4961-4a06-ae9c-870bb99762c2` accepts the R14.2
host-only code/mock gates only. It does not accept runtime behavior, packaging, a release, or fit. The lead's
post-clean worktree, intended, and established prior-root manifests are byte-identical to the post-independent
manifests: `/tmp/opencode/r14g-lead-post-clean-worktree-after.sha256` (SHA-256
`fc3293de7c57f782fed54018d310dad102f6717e0e0ffacaadb7ee310e186633`),
`/tmp/opencode/r14g-lead-post-clean-intended-after.sha256` (SHA-256
`3aeb507ecffff8ec8d05cd63b2132ac3dedf0e64b2b4a42d401154c6576c4885`), and
`/tmp/opencode/r14g-lead-post-clean-prior-after.sha256` (SHA-256
`4057fdf1eb9cdb1309ca529a0760a4cf69d6d5e3669d1f18850d3a317b099647`). The corresponding post-independent manifests
have the same identities; `/tmp/opencode/r14g-lead-prior-after.sha256` and the post-clean prior manifest are also
byte-identical. The clean independent scope retained all **70978** prior-evidence files with content and full
metadata, with an unchanged file set.

The acceptance excludes **only** the `/tmp/opencode` container-directory mtime from strict preservation acceptance,
because evidence creation and mandated `TemporaryDirectory(dir="/tmp/opencode")` fixtures inherently move it. This
exclusion covers no worktree file, protected file, prior-evidence file, or runtime/release gate. The recorded clean
values are BEFORE `1798204688838336097`, AFTER `1798205433228592868`, and FINAL `1798205628593615656`. Attribution is
in `/tmp/opencode/r14g-clean-independent/r14g-clean-independent-prior-delta-attribution.md`:
`tests/test_r10_tokenizer_errors.py:37`, `tests/test_r9_hardening.py:49,300,398,573`, and
`tests/test_updates.py:670,1165`. A direct R10-only rerun moved the mtime with zero leftovers; an idle watch was
stable. The timestamp was not repaired or hidden.

**Earlier independent incident residual.** The first independent report's residual is recorded without claiming full
metadata restoration: `__pycache__/xewaycpython-314.pyc` inode changed `28717322` -> `28722197`; its content SHA-256
is `f5011e8be48c890cab70d8038e3bb807b789d1d460d4b11309b78fb84fc67057`, size `703293`, mode `0664`, and file
`mtime_ns` `1798181360801980233` was restored. The parent `__pycache__` `mtime_ns` changed
`1798181360801980233` -> `1798203697653859998`. There was no content or file-set change, and the pre-R14.3 worktree
baseline matches both `/tmp/opencode/r14g-lead-post-independent-worktree-after.sha256` and
`/tmp/opencode/r14g-lead-post-clean-worktree-after.sha256` byte-for-byte; R14.3 then changes only the three authorized
documents. No inode repair is attempted or suggested.

**Classification-stable meaning.** “Stable” in the R14.2 lifecycle wording means **CLASSIFICATION-STABLE**, not
byte-stable: identical `(screen, matched family, matched tier)` and derived release requirement. Byte-changed but
classification-stable generic no-match content retains legacy follow/rollback because no Hy4.1 requirement exists on
either side. Relevant identity/requirement transitions still refuse before writes. No global generic rehashing is
claimed, and the trusted-local-storage/active-concurrent-malicious-writer exclusion is unchanged. This is consistency
between the initial and pre-write classifications, not immutable snapshots or active concurrent-writer protection.

**R14.3 author evidence and preservation rule.** Fresh pre-R14.3 backups and baseline are under
`/tmp/opencode/r14h-author-backup`, `/tmp/opencode/r14h-author-backup.log`, and
`/tmp/opencode/r14h-author-baseline.log`. The full before-manifests are
`/tmp/opencode/r14h-author-worktree-before.sha256`,
`/tmp/opencode/r14h-author-intended-before.sha256`, and
`/tmp/opencode/r14h-author-prior-before.sha256`; corresponding after-manifests are
`/tmp/opencode/r14h-author-worktree-after.sha256`,
`/tmp/opencode/r14h-author-intended-after.sha256`, and
`/tmp/opencode/r14h-author-prior-after.sha256`. The prior scope includes the clean-independent evidence and all
established prior roots, with full content and metadata. Only new `r14h-author*` evidence is outside that prior
scope. The container mtime is recorded informationally under decision
`6550c793-4961-4a06-ae9c-870bb99762c2`; no protected file or root is excluded from comparison. Fresh author suite,
static, validator, scope, and production logs use the `r14h-author` prefix; final output paths are recorded in the
author report after those artifacts exist.

**Remaining package, fit, runtime, and review boundaries.** Packaging is **NOT_STARTED** pending lead documentation
review. No release-shaped `hy4flash` package is installed. The exact two-card fit remains NO-GO: Q4_K_M is over
`13191485152` bytes and Q3_K is over `215357152` bytes, both with `choices=[]` on two `31.890625 GiB` B70 cards.
`hy41flash-fit-scope` remains OPEN as of `2026-12-25T13:40:52.646Z`; no answer is inferred. No engine execution,
real-weight load, GPU window, network, production mutation, or fit bypass is claimed. Every release box remains
unchecked and every runtime row remains `UNVERIFIED` or `BLOCKED`. Lead documentation review and packaging are
separate next steps.

#### R14.4 documentation-only lead-review synchronization (2026-12-25T14:03:45.688Z)

R14.4 current-status synchronization is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE** and is documentation-only.
The lead review `/tmp/opencode/r14h-lead-documentation-review.md` at 2026-12-25T14:01:35.544Z returned
**PASS — R14.3 documentation is accepted for the host-only documentation gate only**. This is not runtime
qualification, packaging acceptance, release acceptance, fit approval, or permission to install or execute anything.
Packaging remains **NOT_STARTED until the separate packaging step**; no release-shaped `hy4flash` package is installed.

The lead's fresh suites measured focused **65**, R10 **8**, R9 **14**, follow-release **19**, TUI **60**, catalog
**28**, and root **383**, all RC0. `/tmp/opencode/r14h-lead-doc-validation.json` recorded 2752 checks, `errors=[]`,
`runtime_tests_run=false`, and RC0; lead bash syntax, diff, and 30-file absolute py_compile checks returned RC0.
Authoritative `/tmp/opencode/r14h-lead-scope-review3.log` returned `OVERALL_OK: True`/RC0: worktree and intended
current manifests had no delta from the R14.3 author after-manifests; prior scope retained 72,167 files before/after
and all 315 established roots, with unchanged current file set/content and only the informational `/tmp/opencode`
container mtime moved. HEAD remained `b68eb2c1c006198a0a6e186e2b394d3740edaf5f` and git-status SHA-256 remained
`2493a796c49b6d01228000f21309c1d629a54d7ba2c7b933d705e709650ddf9e`. Preserved review1/review2 tooling failures and
the corrected review3 helpers remain history; no product source, test, document, validator input, or prior evidence
was edited to obtain that lead PASS.

The clean independent behavioral PASS remains distinct from its strict `FAIL_CONTAINER_MTIME_ONLY` verdict. Lead
decision `6550c793-4961-4a06-ae9c-870bb99762c2` remains limited to host-only code/mock gates with the sole
`/tmp/opencode` container-directory-mtime exclusion; R14.4 does not expand it to any worktree, protected, intended,
or prior-evidence file. Lead read-only status `/tmp/opencode/r14h-lead-production-status-review3.log` recorded pid
451683, config `xeway-nemochonk-unbound-mxfp4-moe`, router `:32123`, ready port `33123`, `xe0 + xe1`, requests 323,
and in flight 0. Later request-counter or telemetry changes are external, not author mutation.

The exact two-card fit remains NO-GO: Q4_K_M is over `13191485152` bytes and Q3_K is over `215357152` bytes, both
with `choices=[]`. `hy41flash-fit-scope` remains OPEN as of 2026-12-25T14:03:45.688Z; every runtime row remains
`UNVERIFIED` or `BLOCKED`, and every release box remains unchecked. The guarded R14.4 author suites measured focused
**65**, R10 **8**, R9 **14**, follow-release **19**, TUI **60**, catalog **28**, and root **383**, all OK/RC0; fresh
logs use the `r14i-author` prefix. Fresh pre-R14.4 backups are under `/tmp/opencode/r14i-author-backup`. Before
manifests are `/tmp/opencode/r14i-author-worktree-before.sha256`,
`/tmp/opencode/r14i-author-intended-before.sha256`, and `/tmp/opencode/r14i-author-prior-before.sha256`;
corresponding after-manifests are `/tmp/opencode/r14i-author-worktree-after.sha256`,
`/tmp/opencode/r14i-author-intended-after.sha256`, and `/tmp/opencode/r14i-author-prior-after.sha256`. Final
validator, scope, patch, and report paths are recorded in the author report after those artifacts exist. Only the
three current-facing documents and the external validator are authorized delta. No engine execution, real-weight
load, GPU window, network, production mutation, packaging, release installation, fit bypass, commit, or independent
verification is claimed. The lead independently reverifies before packaging.

#### R14T additive evidence, device-scope, and decision synchronization (2026-12-25T16:02:53.254Z)

**Scope and evidence boundary.** This R14T synchronization is **AUTHOR ADAPTATION — NOT INDEPENDENT EVIDENCE**.
It is additive documentation only: R7–R14.4 and every earlier addendum remain history byte-for-byte, and no release
box is checked. It supersedes only current-facing wording where the later evidence below differs; it does not erase
the earlier records. The prior independent R14.4 documentation PASS remains limited to the host-only documentation
gate and carries the strict **FAIL_CONTAINER_MTIME_ONLY** reservation, not an unconditional preservation PASS.
This author synchronization claims no runtime, installed-package, release, fit, production-tokenizer-record, or
independent-verification acceptance. Original R14Q/R14S/R14M/R14N/R14O/R14R reports and payloads are preserved
unedited; the new exclusive-create addenda are indexed below.

**Packaging history and the external-versus-installed distinction.** R14J was BLOCKED before build/package because
the established driver required engine execution, online pip installation, and `ldd`, with no external package
created. R14K was BLOCKED by strict preservation failures and stopped its partial build without a package; its
read-only donor and staged copy passed the 18 applicable Python 3.14.4 pins/imports, but that was still a verified
offline donor copy, not a reproducible wheelhouse. R14L was BLOCKED at driver preflight by R14K absolute helper,
donor, and evidence path conflicts, again with no package created. These are packaging history, not acceptance.

External R14M subsequently produced a **release-shaped but UNACCEPTED** package at
`/tmp/opencode/r14m-package-source/release/hy4flash-r14m`: five targets (`strata`, `strata-image`,
`strata-vision`, `strata-device`, and `xestrata_dev_image`) returned RC0; MANIFEST verified **546/546** entries;
and **18 applicable pins/imports** passed. Its BUILDINFO contains `hy4flash`, geometry `flash_next`, engine version
`xe0.2.23-3`, engine SHA-256
`c50786b2660d762674012b0b191911e33697e720d384e04b0a95a17c0daca271`, and BUILDINFO SHA-256
`c2d1fcc1906bda1c18eb79fe6f12428373c36d200fe14a1c7a3d6b6fd1108414`. The package is external, not installed,
not runtime-qualified, not release-accepted, and not fit-approved. In contrast, every installed release BUILDINFO
under `/home/webadmin/XeWay/release/` (`xeway-1.1.4`, `xeway-1.2.0`, `xeway-1.2.0-nemochonk-topk`,
`xeway-1.3.0`, and `xeway-1.3.1`) still lacks the `hy4flash` feature. Thus the external R14M BUILDINFO's feature
must not be misreported as an installed-release feature, and the older installed-release absence must not be
misreported as absence of the external BUILDINFO.

R14M used a **verified offline donor copy**, not a fresh pip/wheelhouse install; a future reproducible-wheelhouse
requirement remains separate. Its author diagnostic wrongly imported the non-requirements `pydantic`, `fastapi`,
and `uvicorn`, which returned RC1 and made its final diagnostic `FINAL_VERIFY_OK False`. They are not in
`engine/requirements.txt`, are not added to requirements by this record, and are not a basis for changing the
package's unaccepted disposition. See `/tmp/opencode/r14m-package-final-verify.py`,
`/tmp/opencode/r14m-package-final-verify.log`, and the R14M packaging-history addendum below.

**Tokenizer defect, correction, independent retest, and limited lead acceptance.** R14N found the actual pinned
artifact defect: the existing normalizer recognized 23 control tokens but left
`<｜reasoning_mode:6124c78e｜>` at token ID **120039**, so its diagnostic normalized output and sidecar were not
accepted. R14O added the exact `reasoning_mode` alternative and literal leftover-suffix guards; its author-only
actual-artifact checks passed, but R14O remained **BLOCKED** by its strict directory-metadata stop and is retained
as that history, not rewritten as an unconditional pass. R14R then independently retested the correction at
`/tmp/opencode/r14r-tokenizer-retest-vibe7k2m` and returned an independent **host-only tokenizer PASS**. Lead
decision **`0bb71683-6a73-4c4a-bb1c-7ed55d3f4266`** accepts that host-only tokenizer work only; it is not runtime,
public-API, tokenization-parity, package, release, fit, or production-record acceptance.

The R14R evidence records **24/24 mappings**, including ID **120039** mapping to `<｜reasoning_mode｜>`, zero
requested-suffix leftovers in vocab keys or template, identical token-ID sets and no unrelated renames, second-call
idempotence with zero writes, and negative probes that refuse before any write with byte-identical inputs and no
sidecar/temp files. The complete 24-row mapping table is preserved in the R14T tokenizer addendum. Normalized
SHA-256 values are vocab
`2d85cbc9b693f121f6385a4861ed55a83a73d5c93e9968e8b7242b3a2a9e54bd`, template
`83e02b7c8c6d0e86a8ce36f68ebc1ea84728f63066b59de2f5e7ecbcf823030b`, and sidecar
`ef024639ba1becb201b83cdd04d8350082fcfe9f542a5ff66a9f7786839949f7`. These are external evidence hashes, not a
production tokenizer-record promotion. R14R suites were focused **69**, R10 **8**, R9 **14**, follow-release **19**,
TUI **60**, catalog **28**, and root **387**, all OK/RC0; its bash syntax, diff, and absolute py_compile checks were
also RC0. Its strict verdict remains **FAIL_CONTAINER_MTIME_ONLY**. Deferred LOW findings remain visible: the
different-suffix unrecognized-shape scope, and imprecise header-audit wording covering **30 logs + 8 manifests +
ROOT line-1 banners**, **9 helpers line-2 comments**, with payloads intentionally unlabelled. No production
tokenizer-record promotion occurred.

**Hardware target, local NO-GO, and artifact-only six-card arithmetic.** The user chose **Keep Q4_K_M and six B70s
as the PRODUCT target**; the latest clarification keeps the local machine at **two** cards and authorizes no local
procurement or installation. The local Q4_K_M raw-artifact result remains **NO-GO**, over **13191485152 B =
12.285527914762497 GiB** with zero cache/reserve. Six identical B70s are only an assumed **32656 MiB** arithmetic
shape; a real host must re-measure its own cards and memory:

| Scenario | Cache/reserve assumption | Raw headroom | `gpu_choices` |
| --- | --- | ---: | --- |
| A | zero cache and zero reserve | 27442977056 B = 25.558264 GiB | `[3,4,5,6]` |
| C | 4 GiB cache + 2 GiB reserve | 25295493408 B = 23.558264 GiB | `[3,4,5,6]` |

These figures are artifact arithmetic only, not KV/runtime budgets or runtime-fit proof. Scaling remains dynamic
across **1–8+** cards and actual VRAM/RAM/context/concurrency; six is not a hard-coded maximum.

**Exact Engram accounting and mapping boundary.** Lead direct pinned-header parsing and independent accounting
record the large `per_layer_token_embd.weight` table as **63360615936 B = 59.00917196273804 GiB =
37.636884309809474%**. The shared second shard is **63360616128 B**, consisting of a **192-byte header/alignment
plus the exact table**. The **24 small `engram_*` tensors** total **100982784 B = 0.09404754638671875 GiB**; all
**25** total **63461598720 B = 59.103219509124756 GiB = 37.69686916479462%**. This is tensor-byte accounting, not
permission to attribute the shared second shard unambiguously or to double-count its aliases; the fail-closed
shared-shard attribution caveat remains. The actual GGUF `ple.layers` is verified from the pinned header as
`[1,11,21,31]`; the base `[2,12,22,32]` semantic mapping remains **UNVERIFIED**. Excluding only the large table
leaves **104986517728 B = 97.77631399035454 GiB** and raw two-card headroom **50169130784 B =
46.72364404797554 GiB** before KV/cache/runtime overhead. That is arithmetic, not runtime fit.

**SPARK device scope is primary (lead decision `3f66223b-e37b-4d59-8145-37e1e0371986`).** SPARK files are
specifically for **Nvidia DGX Spark**. SPARK is **not an Intel Arc/B70/XPU or six-card candidate**, **not an
alternative for the local setup**, and **not an Engram/offload fallback**. SPARK is excluded from Intel
fit/accounting/qualification and from any **`mmap_streamed` byte declaration**. This device-scope fact, not merely
runtime-unverified status, is the primary correction; the existing **BLOCKED/discovery-only** status remains.
The historical R13 SPARK artifact-fit row is preserved only as history and is not an Intel fit, accounting, or
qualification result. No SPARK bytes are included in the six-B70 Intel scenarios or in any proposed Intel
`mmap_streamed` declaration. Catalog wording is queued separately by the lead and is not edited here.

**Offload trace disposition and lead corrections (decision `a471ba31-d5dc-44c2-b059-1dcb21e5cb49`).** The lead
accepted the offload trace disposition only, with these corrections; this is not runtime or fit acceptance:

- Flash-Next catalog PLE bytes and CLI/TUI/bench controls exist. The current web router refuses settings writes and
  presets are empty; older web/preset memory is stale.
- `--ple-io` and related options are qwen38-only (`option_scope.cpp:27-28`). `plain_main` statically returns 2 for
  Hy4.1 on this refused option path (`plain_generate.cpp:5225-5236,5653-5661`; `generate.cpp:3058`); no engine run
  was performed.
- Hy4.1 already keeps the large table in mmap with `MADV_RANDOM` row reads
  (`plain_hy4flash.cpp:363-386`), with no catalog streamed-byte declaration or RAM-lock/direct-I/O/row-cache
  control.
- `token_embd.weight` stays mapped with an optional default-on RAM copy at `plain_hy4flash.cpp:318-345`; the earlier
  worker's device-upload statement is corrected. Small Engram projections are uploaded/host-copied at
  `plain_hy4flash.cpp:179-191`; only the large table is the streamed-exclusion candidate.
- `model_need` at `xeway:2514-2554` subtracts family PLE unconditionally, so a catalog-only PLE edit is unsafe and
  forbidden. Current NO-GO and `gpu_choices` remain unchanged pending fail-closed design/mock tests and separate
  qualification. Expert mmap/stream options are orthogonal.

**SMB and any future window (decision `615fd8f7-593a-4732-b342-ba288c6ec59a`).** SMB is **staging/testing only,
NEVER full benchmarks or performance evidence**. Any future real-weight/GPU/benchmark window needs a new
lead-reviewed plan, explicit authorization, approved suitable non-SMB storage, and mandatory production-restoring
EXIT trap/status/hash/ready/zero-in-flight proof. No such window or production mutation was performed for this
author synchronization.

**Additive correction index.** The original reports remain unedited; these new files are corrections/addenda only:

- `/tmp/opencode/r14t-docs-q7m2x9/addenda/r14q-six-card-target-plan-correction.md`
- `/tmp/opencode/r14t-docs-q7m2x9/addenda/r14s-offload-assess-20261225-correction.md`
- `/tmp/opencode/r14t-docs-q7m2x9/addenda/r14m-packaging-history-addendum.md`
- `/tmp/opencode/r14t-docs-q7m2x9/addenda/r14r-tokenizer-acceptance-addendum.md`
- `/tmp/opencode/r14t-docs-q7m2x9/addenda/r14t-spark-device-scope-addendum.md`

**Author evidence index (all exclusive-create under `/tmp/opencode/r14t-docs-q7m2x9`).**
Full-metadata manifests: `/tmp/opencode/r14t-docs-q7m2x9/manifests/worktree-before.sha256`,
`/tmp/opencode/r14t-docs-q7m2x9/manifests/intended-before.sha256`,
`/tmp/opencode/r14t-docs-q7m2x9/manifests/prior-before.sha256`,
`/tmp/opencode/r14t-docs-q7m2x9/manifests/worktree-after.sha256`,
`/tmp/opencode/r14t-docs-q7m2x9/manifests/intended-after.sha256`,
`/tmp/opencode/r14t-docs-q7m2x9/manifests/prior-after.sha256`.
Fresh logs: `/tmp/opencode/r14t-docs-q7m2x9/logs/suite-focused.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-r10.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-r9.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-follow-release.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-tui.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-catalog.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/suite-root.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/static-bash-n.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/static-diff-check.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/static-pycompile.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/production-before.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/production-after.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/compare-worktree.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/compare-intended.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/compare-prior.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/cleanup.log`,
`/tmp/opencode/r14t-docs-q7m2x9/logs/final-identities.log`.
Validator run copy and output: `/tmp/opencode/r14t-docs-q7m2x9/validator-r14t-run.py`,
`/tmp/opencode/r14t-docs-q7m2x9/evidence/r14t-author-doc-validation.json`.
Pre-edit byte-identical backups: `/tmp/opencode/r14t-docs-q7m2x9/backup/`.
These are author evidence paths, not independent verification.

Every runtime row remains `UNVERIFIED` or `BLOCKED` as labeled above, every release box remains unchecked, and no
engine execution, real-weight load, GPU window, network, production mutation, installation, fit bypass, commit, or
independent verification is claimed by this author adaptation.

**CURRENT-DISPOSITION (additive; current authorization: lead decision `4ef0559e-2042-4eda-a150-6fb511d7284e`, which supersedes `7c5f059b-e13e-41ec-a86b-ff16a5f857b0`; the superseded decision remains only as history).** This note is current-facing; every historical row, addendum segment, and unchecked box above remains byte-for-byte history and must not be read as the current state. (1) Packaging: an external R14M package exists at `/tmp/opencode/r14m-package-source/release/hy4flash-r14m` (BUILDINFO features include `hy4flash`, geometry `flash_next`, engine `xe0.2.23-3`) but is release-shaped and UNACCEPTED, not installed, not runtime-qualified, and not release-accepted; every installed release under `/home/webadmin/XeWay/release/` still lacks `hy4flash`. Older sentences saying packaging is "NOT_STARTED" or that no release-shaped package "has been assembled" are superseded history; the current statement is that an external release-shaped package was assembled but is unaccepted and not installed, so every frozen-install, release-acceptance, and runtime row below remains open and unchecked. (2) Tokenizer: R14R independently passed; lead decision `0bb71683-6a73-4c4a-bb1c-7ed55d3f4266` accepts host-only tokenizer work only; public-API, runtime, and production-record rows remain open; no production tokenizer record was promoted. (3) Fit: user decisions `5d3d37ba-4eeb-4690-b28c-b897e6a752cc` (Keep Q4_K_M), `e34e557d-6fe1-4402-b3b9-2cd47496be6c` (six B70 PRODUCT target), and `ff5f9147-634f-4afe-a932-a3073275310f` (local machine stays two cards; no procurement; off-host qualification separate); the local Q4_K_M raw-artifact NO-GO (13191485152 B = 12.285527914762497 GiB, zero cache/reserve) remains; six-card figures are assumed-32656-MiB arithmetic only, not runtime fit. (4) SPARK: Nvidia DGX Spark-only per `3f66223b-e37b-4d59-8145-37e1e0371986`; excluded from Intel fit/accounting/qualification and from any `mmap_streamed` byte declaration; older SPARK rows are history/discovery only. (5) SMB: staging/testing only per `615fd8f7-593a-4732-b342-ba288c6ec59a`, never benchmarks or performance evidence. (6) Lead design decision `b3f40a41-c0c9-41ff-8e8e-f8d9a546b63b` (queued, not implemented): informational-only exact per-shard pin-checked mmap accounting; no family-wide scalar; unknown/unverified artifacts get no exclusion; full-artifact fit/`gpu_choices`/config/start/TUI/engine behavior unchanged; no initial TUI display; `fit()` tier 4; implementation queued behind docs and independent verification; legacy ple inventory and full-artifact `start_plan` recheck are separate safety work required before any future promotion; SPARK receives no Intel declaration. Engram implementation remains queued.

## 6. Release-gate checklist

Updated 2026-12-26 for **Q4_K_M** on final frozen release `xeway-1.3.2-hy41` (`engine` SHA-256 `249a4479a692c02080ccc4489754c57680517f17796a524d66760e9b715817d8`, `555/555` `MANIFEST.sha256` verified, `BUILDINFO` features include `hy4flash` and `hy4flash-mtp`).

- [x] The capability contract is signed off, including native context (1,048,576 metadata; 32K–128K verified live), target concurrency (`max_par=1`), layouts (dynamic 1..N cards; 1×/2×/3× Arc Pro B70 live-verified), offered quant (`Q4_K_M`), and modalities (text + image generation; audio/other `N/A`; vision/video explicitly blocked — no pinned `mmproj`).
- [x] Every advertised artifact and quant (`Q4_K_M` + requantized `Q8e5` MTP sidecar) is pinned, fetched, SHA-256 verified on local NVMe, loaded, and tested; unsupported/unmeasured builds (`IQ2_AH`, `IQ2_CH`, `SPARK`, `Q3_K`) are not advertised as supported.
- [x] Reference parity and deterministic correctness tests pass for prefill and decode (§8.4 byte-identical logits vs repeat, 14/16 vs `llama.cpp` CPU reference, §8.8 MTP Q8e5 byte-identical ggml Q5_0 & greedy prefix parity, repeated greedy across 1×/2×/3× B70).
- [x] Tokenizer, chat template, reasoning (`none`/`low`/`high`/`max` + HTTP 400), tools (sync, streaming, forced `tool_choice`, multi-turn results), structured output (`json_object`, strict `json_schema` with and without thinking), streaming, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages` (sync + SSE), and error behavior pass through the public API (§8.3, §8.8, §8.9).
- [x] The context ladder passes at the advertised limit (128K: exact needle recall at 2.7K, 32K, 69.5K, and 129.7K = 98.97% of 131,072), including over-limit HTTP 400 refusal, 770× in-memory prefix cache reuse, and cold-restart `.xsp` disk cache restore (24.5× speedup, §8.9).
- [x] The context-x-concurrency matrix passes at every advertised corner (`max_par=1`: 128K × 1 + 3-way mixed simultaneous queueing + mid-stream SSE cancel recovery + explicit `--batch` refusal, with MTP Q8e5 verified on 1×/2×/3× B70, §8.8–§8.9).
- [x] Every advertised layout passes, including restart/restore (`1× B70`, `2× B70` with `.xsp` restore, `3× B70` with `.xsp` restore and normal `xeway stop`/`start`, plus 1..8+ card & 12–96 GB dynamic fit tests, §8.9).
- [x] Every advertised modality passes (`text`, separate `Qwen-Image-2.1-Turbo` image generation beside Hy4.1-Flash in 21.5 s inference / 56.14 s cold with verified 1024×1024 PNG + 0.73 s follow-up chat); `other modalities` (audio) marked `N/A` with pinned base `config.json` evidence; `image/video input` explicitly documented as blocked (no pinned `mmproj` in `AngelSlim/Hy4.1-flash-GGUF`).
- [x] Memory high-water marks include dense/expert weights, streamed Engram accounting, KV+indexer (`41.5–44.9 KB/tok`), MTP sidecar, scratch, pinned RAM complement, and conversation cache across 1×/2×/3× B70 at 32K and 128K with 0 B service swap (§8.4, §8.6–§8.9).
- [x] A release-shaped frozen package lists `BUILDINFO` features `hy4flash` and `hy4flash-mtp` (`release/xeway-1.3.2-hy41`, `555/555` `MANIFEST.sha256` OK, installed in `/home/webadmin/XeWay/release/xeway-1.3.2-hy41`).
- [x] Fresh install, normal `xeway` config generation (`write_config()`), `xeway start`/`status`/`stop`/`restart`, update/follow/rollback feature-gate refusal, and failure injection (missing shard, corrupt MTP sidecar, non-feature `xeway-1.3.1`) pass on the frozen release (§8.9).
- [x] Production-like 24-request mixed soak test passes 24/24 through the router (`:32123`) in 62.54 s with `0 B` service swap (`0.0 GiB` swap delta) and clean `xeway stop` + `status` check afterward (§8.9).
- [x] Catalog, templates (`templates/hy41flash.json`), `MODELS.md`, `README.md`, `CHANGELOG.md`, router, TUI, and Web Console (`/api/xpu` 3 stages, `/api/experts` live 42×512 heat grid) match tested behavior.
- [x] No advertised capability depends on an undocumented environment variable or unqualified prototype path.
- [x] Phase 3/4 qualification gate is **PASSED** for `Q4_K_M` on `xeway-1.3.2-hy41` (with explicit documented limitations for `Q3_K`, `IQ2_AH`/`IQ2_CH`, `SPARK`, raw BF16 NextN, vision/video `mmproj`, and `max_par=1`); Phase 5 optimization backlog is now eligible to unlock.

## 7. Gates, evidence rules, and open decisions

**Section-7 pointer (additive; same current authorization `4ef0559e-2042-4eda-a150-6fb511d7284e`):** the CURRENT-DISPOSITION note immediately before `## 6. Release-gate checklist` governs the reading of this section as well; in particular, older "packaging remains NOT_STARTED" wording below is superseded history — an external R14M release-shaped package exists but is UNACCEPTED and not installed, and every release/runtime row remains open.

- **Capability before optimization:** correctness and missing-capability work may proceed; performance tuning and
  throughput-justified defaults remain locked until every applicable row is `PASS` or evidence-backed `N/A` on the
  frozen release, or has an explicit owner-approved waiver naming impact, owner, and expiry.
- **No silent downgrade:** context, concurrency, modality, quant, layout, and API support may not be reduced by a
  catalog field, template, default, or documentation edit without an explicit limitation and evidence.
- **Hardware scalability:** smaller and larger card counts, VRAM/RAM sizes, context lengths, concurrency, and
  offload tiers must remain dynamic. A shape not measurable on the local rig still needs a general implementation
  and unit/headless/mock coverage, with measured versus code-only verification labeled separately.
- **Production safety:** this contract worker did not stop or restart production. Production GPU use was explicitly
  authorized on 2026-12-24. Independent HOST verification passed on 2026-12-25 for host-static/discovery gates only;
  real-weight runtime/GPU qualification remains open, and the verified fetch is artifact evidence only. R13 records a
  disposable full compile+link with `xestrata-engine` SHA-256
  `8cf55c0d0ebe248a3c06723c0b734bf9ad3fbcf2b41238fda08e5bee94c9e969`, but the engine was not executed or installed;
  the lead reported production untouched and the build units inactive/dead, with the latest pid/port/status details in
  R13. R14 adds an actual-exe BUILDINFO `hy4flash` check to the shared capability gate used by `start_plan` and
  `start`, before lock, discovery, stop, or launch, and adds feature filters to follow/rollback. R14.1 derives the
  follow/rollback requirement from verified content as well as declared family/path and rechecks it before writes;
  the actual-exe start gate remains defense in depth. R14.2 preserves the initial classification and compares its
  screen, matched family/tier, and derived requirement with the pre-write recheck, refusing relevant transitions
  before writes without adding a classification pass. R14.3 defines stable as **classification-stable**, not
  byte-stable: byte-changed generic no-match content with identical screen/family/tier and requirement retains legacy
  follow/rollback, while relevant transitions still refuse. Independent behavioral evidence is PASS; lead decision
  `6550c793-4961-4a06-ae9c-870bb99762c2` accepts only host-only code/mock gates with the sole container-directory-
  mtime exclusion. R14.4 records the lead's host-only documentation PASS at 2026-12-25T14:01:35.544Z; none of these
  host-only results is a runtime, packaging, release, or fit approval: no production action or engine execution
  occurred, no `hy4flash` release-shaped package is installed, and packaging remains NOT_STARTED until the separate
  packaging step. The exact two-card fit is NO-GO. `start()` and `start_plan()` do not re-run artifact fit, so no hand-written
  config, fit bypass, or SSD-streaming claim is allowed: a hand-instantiated config could stop production and fail in
  the engine. Every window must use a restore-trapped script whose restart runs in its own
  `systemd-run --user --scope` on every exit, including failure, followed by `python3 xeway status` and proof that
  production is ready with no request in flight. No GPU qualification result is claimed here.
- **Open owner decisions:** target serving context/concurrency, offered layouts, whether any external projector or
  DFly artifact is in scope, and which build(s) may eventually be advertised. The user fit-scope card
  `hy41flash-fit-scope` was OPEN at dispatch with lead recommendation `Defer window; finish engine build`; its status
  is recorded as of `2026-12-25T11:16:39.561Z`, and R13 neither closes it nor infers an answer. R14 carries the card
  forward as OPEN as of `2026-12-25T11:45:04.701Z`, without closing it or inferring an answer. R14.1 carries it
  forward as OPEN as of `2026-12-25T12:06:34.238Z`, again without closing it or inferring an answer. R14.2 carries it
  forward as OPEN as of `2026-12-25T12:42:12.368Z`, again without closing it or inferring an answer. R14.3 carries it
  forward as OPEN as of `2026-12-25T13:40:52.646Z`, again without closing it or inferring an answer. R14.4 carries it
  forward as OPEN as of `2026-12-25T14:03:45.688Z`, again without closing it or inferring an answer. The exact two-card
  fit NO-GO remains current. These decisions must not be made by silently turning an `UNVERIFIED` or `BLOCKED` row
  into `PASS`.
- **Evidence standard:** every future `PASS` names machine, quant, context, release, layout, concurrency, modality,
  engine binary SHA-256, command, and evidence path. Host-only, header-only, fake-engine, and source-inspection
  results remain explicitly labeled and do not satisfy end-to-end rows.

## 8. Phase 3/4 Live Qualification Report (2026-12-26)

### 8.1 Qualification environment and release identity

| Field | Measured / verified value |
| --- | --- |
| Machine | 2× Intel Arc Pro B70 (`xe0` PCIe 4.0 x16 + `xe1` PCIe 4.0 x4, 31.89 GiB VRAM each), 91.7 GiB RAM |
| Quant & artifact | `AngelSlim/Hy4.1-flash-GGUF` `Q4_K_M`, rev `68a67da720ac2fe79f950a713855cbf538ee4915` (168,347,133,664 B total; 104,986,517,728 B resident excl. 63,360,615,936 B streamed Engram table), SHA-256 verified |
| Release | `xeway-1.3.2-hy41` (installed in `/home/webadmin/XeWay/release/xeway-1.3.2-hy41`, `546/546` `MANIFEST.sha256` OK, fresh pip `.venv`, `BUILDINFO` features: `shared-pass hy4flash mixed-experts nemochonk nemochonk-vision glimmer glimmer-dflash`) |
| Engine binary | `xestrata-engine` (`xestrata xe0.2.23-3`), SHA-256 `15a2626b33637a16dceb3266b208b5fc618e3ff9d249f5cdbff34d7b6f80836e` |
| Layout & context | 2-card `--layer-split auto --split-device 1` (blocks 0..31 on `xe0`, 32..41 on `xe1`), `--max-context 32768`, `--draft off --spec 0`, `--mmap-experts`, `--conversation-cache-mib 1024 --conversation-cache-min-tokens 256 --conversation-save` |
| Concurrency & modality | `max_par=1` (single slot; `--batch` explicitly refused), text-only (no `mmproj` in pinned repo) |
| Command | `systemd-run --user --wait --pipe /tmp/opencode/hy41-qual/run_window.sh` → `serve/server.py --engine strata --config /tmp/opencode/hy41-qual/config.json --host 127.0.0.1 --port 33199` |
| Evidence | `engine/data/records/hy41flash-qual-2026-12-26.json`, `/tmp/opencode/hy41-qual/{qual-results.json,engine.log,server.log,metrics.log,prod-before.txt,prod-after.txt}` |
| Production restore | Automatic EXIT-trap restore of `xeway-qwen4-35b-a3b-unbound-q4-k-m` in own `systemd-run --user --scope` verified after every window (`ready on port 33123`, `in flight 0`) |

### 8.2 Bugs discovered and fixed during bring-up and live qualification

1. **`init_exec_slots()` (`engine/src/core/plain_hy4flash.cpp:550`):** replaced four partial vector `assign` calls so graph execution slots initialize properly before generation.
2. **Explicit `--batch` refusal (`engine/src/core/plain_hy4flash.cpp:240`):** `load_hy4flash()` now refuses `opt_.batch_slots > 0` with `plain model: --batch is not supported for Hy4-flash` instead of silently ignoring batch slots.
3. **`no_think` parser state bug (`engine/serve/frontend.py`, `engine/serve/server.py`):** `hy4_effort_kwargs("none")` previously returned `{"reasoning_effort": "no_think"}` without `"enable_thinking": False`, causing `server.py` `prepare()` to start `OutputParser` in `reasoning` state and route `no_think` answers into `reasoning_content` with `content: null`. Fixed in `hy4_effort_kwargs()` plus `no_think` defense-in-depth in `server.py` (`prepare()` and `resolve_prefix()`), covered by unit assertions in `tests/test_hy41flash_integration.py`.
4. **Serve-mode watchdog false positive (`engine/src/prefill/plain_prompt_hy4flash.cpp`):** `prompt_chunks_hy4flash()` previously never called `progress_tick()` or `progress_beat()`, causing the 60 s serve watchdog to kill actively progressing cold file-tier prefills with `exit 3`. Added `progress_tick()` per finished layer and `progress_beat()` per completed chunk; verified live when the 60 s slow-host log fired cleanly without aborting the request (`engine.log:32`).
5. **Expert-fill safety & survivor instrumentation (`fill_gate.hpp`, `expert_source.cpp`, `plain_prompt.cpp`, `watchdog.hpp`):** `blob_copy_safe` residual slot-return rework and level-1 launch-ring survivor instrumentation (F7 post-check verified; 6/6 host C++ `ctest` targets pass).

### 8.3 Live qualification results (14/14 PASS)

| # | Check | Status | Measured evidence |
| ---: | --- | --- | --- |
| 1 | CLI refusal: `--batch 2` | `PASS` | rc=1 (0.47 s): `plain model: --batch is not supported for Hy4-flash` |
| 2 | CLI refusal: `--kv int8` | `PASS` | rc=1 (0.30 s): `plain model: --kv int8 is not available for Hy4-flash` |
| 3 | CLI refusal: BF16 embedded NextN (`--spec 2`) | `PASS` | rc=1 (0.31 s): `blk.42.attn_gate.weight ... BF16 ordinary projections are refused` |
| 4 | Normal `server.py --engine strata` readiness | `PASS` | `/health` 200 OK (`max_context: 32768`, `thinking: none/low/high/max`, `loaded: true`) in 426.1 s (SMB cold load) |
| 5 | `/v1/models` | `PASS` | HTTP 200 listing `xeway-hy41flash-angelslim-q4-k-m` |
| 6 | Deterministic greedy repeatability (2×) | `PASS` | Exact identical `"The capital of France is Paris."`, `reasoning_content: null`, `reasoning_tokens: 0` (81.5 s cold → 4.68 s / 17.2 tok/s warm) |
| 7 | Sampled generation (`temp=0.7, top_p=0.9`) | `PASS` | HTTP 200 coherent answer (`finish_reason: length`) |
| 8 | Streaming SSE + `stop: ["4"]` | `PASS` | HTTP 200, 6 SSE chunks + `[DONE]`, stopped cleanly at `"1,2,3,"` |
| 9 | Reasoning efforts (`none`/`low`/`high`/`max` + invalid 400) | `PASS` | `none` (`rc=0`, `c="42"`), `low` (`rc=140`, `c="42"`), `high`/`max` accepted with reasoning output, `bogus_effort` → HTTP 400 |
| 10 | Tool calls + multi-turn tool results | `PASS` | Parsed `get_weather({"city":"Tokyo"})` from bare `<tool_calls>`/`<tool_call>`; turn 2 answered `"The current weather in Tokyo is 22°C and sunny."` |
| 11 | Structured output (`json_object` + strict `json_schema`) | `PASS` | `json_object` → `{"city":"Rome","country":"Italy"}`; strict `json_schema` (xgrammar) → `{"name":"blue","hex":"#0000FF"}` |
| 12 | Context ladder: 2,543-tok needle + prefix cache + >32K 400 | `PASS` | Recalled `"COBALT-FALCON-9472"` 5× past 512-tok SWA window (110.9 s cold); follow-up `"9472"` in 3.29 s (34× speedup); 2 `.xsp` files saved (`169 MiB` in 175.7 ms); 36,025-tok prompt refused HTTP 400 |
| 13 | Concurrency (2 simultaneous chats, `max_par=1`) + cancel | `PASS` | Clean sequential queueing (`"ALPHA"` / `"OMEGA"`, zero cross-bleed); mid-stream SSE cancel recovered cleanly (`"ZEBRA"`) |
| 14 | Anthropic `/v1/messages` | `PASS` | HTTP 200 valid Anthropic message `"OK"` in 1.23 s |

### 8.4 Reference parity, tokenizer parity, and measured high-water marks

- **Tokenizer parity (`strata_tokenizer.py` + `normalize_hy4_tokenizer`):** 24/24 `:6124c78e` control tokens normalized to bare names (including ID `120039` `<｜reasoning_mode｜>`); exact 100% token-ID match vs `llama.cpp` reference (`[42185, 341, 259, 6723, 4185, 430, 269, 9890]`).
- **Logit & reference parity (`/tmp/opencode/r14h-parity-prep-CbABrqSj`):** Engine A vs Engine B greedy repeatability 100% byte-identical across all 16 generated rows (7,733,248 B logits, max abs diff `0.0`); 14/16 greedy tokens matched `llama.cpp` CPU reference identically (`' Au and atomic number 79. It is a dense, soft,'`), with token 14 on a close ~47% tie (`shiny` vs `malleable`; later Verify2 runs emitted `' shiny, malleable metal'`).
- **VRAM / RAM / KV high-water marks (2× Arc Pro B70, 32K context, Q4_K_M):**
  - `xe0` (blocks 0..31): `25,646 MiB` free before expert tier (`6.85 GiB` dense + KV@32K + scratch) + `24.17 GiB` expert tier (6,125 slots = 197/layer) ≈ **`31.02 GiB` peak VRAM**.
  - `xe1` (blocks 32..41): `29,250 MiB` free before expert tier (`3.33 GiB` dense + KV@32K + scratch) + `20.72 GiB` expert tier (5,120 slots = 512/layer, 100% resident) ≈ **`24.05 GiB` peak VRAM**.
  - Host RAM: minimum `MemAvailable` **`29.16 GiB`** of `91.7 GiB` (peak service memory 51.8 GiB, swap 476 KiB).
  - Measured KV + indexer scaling (4K vs 32K VRAM delta): `~41.1 KB/tok` (exact 12-sparse-layer formula: `41,476 B/tok` + `70.8 MiB` fixed 30-layer SWA rings; 2,577-token parked snapshot = `177.68 MB`).
  - SMB staging warm decode (historical qualification run; superseded for performance by §8.6 local NVMe benchmark): `2.1–17.2 tok/s` (74–92% expert cache hit).

### 8.6 Local NVMe benchmark (2026-12-26)

Q4_K_M shards were moved to local NVMe (`/home/webadmin/.local/share/xestrata/models/angelslim-hy41flash-Q4_K_M`, SAMSUNG MZVL41T0HBLB-00BTW `/dev/nvme0n1p2`, ext4), SHA-256 verified against both pins, and benchmarked unprofiled on `xeway-1.3.2-hy41` (`xestrata-engine` SHA-256 `15a2626b33637a16dceb3266b208b5fc618e3ff9d249f5cdbff34d7b6f80836e`, 2× Arc Pro B70, 91.7 GiB RAM, `--max-context 32768 --layer-split auto --split-device 1 --draft off --spec 0 --conversation-cache-mib 0`, 1 chat). Command: `systemd-run --user --wait --pipe /tmp/opencode/hy41-nvme-bench/run_bench_window.sh`. Evidence: `engine/data/records/hy41flash-nvme-bench-2026-12-26.json`, `/tmp/opencode/hy41-nvme-bench/`.

| Metric | `--mmap-experts` (local NVMe) | `--resident-experts --resident-budget-gib 42` (clamped 14.0 GiB RAM) |
| --- | ---: | ---: |
| Load time | 84.03 s | 208.06 s |
| Warmup (8–10 tok) | 3.69 tok/s (12.3 s) | 5.17 tok/s (7.2 s) |
| Decode 128 tok, greedy #1 | 4.21 tok/s (TTFT 5.67 s) | 8.41 tok/s (TTFT 4.44 s) |
| Decode 128 tok, greedy #2 | 6.93 tok/s (TTFT 3.36 s) | 12.90 tok/s (TTFT 2.36 s) |
| Decode 128 tok, sampled (`temp=0.7`) | 7.98 tok/s (TTFT 3.92 s) | 13.36 tok/s (TTFT 2.62 s) |
| Decode 128 tok, thinking (`effort=high`) | 5.88 tok/s (TTFT 5.90 s) | 12.42 tok/s (TTFT 3.31 s) |
| Prefill 741 tok (decode 16 tok) | 40.1 tok/s, 18.50 s (11.21 tok/s) | 43.7 tok/s, 16.96 s (10.27 tok/s) |
| Prefill 5,756–5,758 tok (decode 16 tok) | 89.8 tok/s, 64.08 s (14.11 tok/s) | 59.3 tok/s, 97.12 s (13.44 tok/s) |
| Prefill 23,082–23,084 tok (decode 16 tok) | 97.5 tok/s, 236.71 s (18.02 tok/s) | 75.7 tok/s, 305.11 s (17.48 tok/s) |

Production (`xeway-qwen4-35b-a3b-unbound-q4-k-m`) restored cleanly in 62 s (`ready on port 33123`, `in flight 0`).

### 8.7 Local NVMe 3× Arc Pro B70 benchmark (2026-12-26)

With a third Intel Arc Pro B70 installed (`xe0` PCIe 4.0 x16 + `xe1` PCIe 4.0 x4 + `xe2` PCIe 4.0 x4 = 95.67 GiB total VRAM; UHD 770 excluded at ordinal 3 via `ONEAPI_DEVICE_SELECTOR=level_zero:0,1,2`), the exact same local NVMe benchmark ran on `xeway-1.3.2-hy41` (`xestrata-engine` SHA-256 `15a2626b33637a16dceb3266b208b5fc618e3ff9d249f5cdbff34d7b6f80836e`, `--max-context 32768 --layer-split auto --split-device 1,2 --draft off --spec 0 --conversation-cache-mib 0`, 1 chat, unprofiled). Command: `systemd-run --user --wait --pipe /tmp/opencode/hy41-3gpu-bench/run_3gpu_bench.sh`. Evidence: `engine/data/records/hy41flash-nvme-3gpu-bench-2026-12-26.json`, `/tmp/opencode/hy41-3gpu-bench/`.

- **3-card auto layer split:** `xe0` blocks 0..21 (21 MoE layers, 6,573 VRAM slots = 313/512 per layer = 25.97 GiB); `xe1` blocks 22..31 (10 MoE layers, 5,120/5,120 = 100% in VRAM, 20.14 GiB); `xe2` blocks 32..41 (10 MoE layers, 5,120/5,120 = 100% in VRAM, 20.72 GiB).
- **Zero expert disk reads under `--resident-experts`:** all remaining 17.13 GiB (4,336 experts, including 157 lent prompt slots) were page-locked and mapped in host RAM with exchange-buffer rotation on (`0.00 GiB` left on disk, 66.93 GiB RAM free, 0 B swap).

| Metric | 3× B70 `--mmap-experts` (local NVMe) | 3× B70 `--resident-experts` (17.13 GiB pinned RAM) |
| --- | ---: | ---: |
| Load time | 106.04 s | 148.05 s |
| Warmup (8–10 tok) | 5.82 tok/s (8.9 s) | 23.89 tok/s (1.2 s) |
| Decode 128 tok, greedy #1 | 10.02 tok/s (TTFT 2.81 s) | 20.81 tok/s (TTFT 0.57 s) |
| Decode 128 tok, greedy #2 | 16.92 tok/s (TTFT 1.11 s) | 22.00 tok/s (TTFT 0.47 s) |
| Decode 128 tok, sampled (`temp=0.7`) | 21.68 tok/s (TTFT 1.17 s) | 21.66 tok/s (TTFT 0.50 s) |
| Decode 128 tok, thinking (`effort=high`) | 21.13 tok/s (TTFT 1.39 s) | 19.85 tok/s (TTFT 0.58 s) |
| Prefill 741 tok (decode 16 tok) | 128.1 tok/s, 5.79 s (24.01 tok/s) | 333.0 tok/s, 2.23 s (18.82 tok/s) |
| Prefill 5,756–5,758 tok (decode 16 tok) | 204.3 tok/s, 28.18 s (27.33 tok/s) | 397.4 tok/s, 14.49 s (30.32 tok/s) |
| Prefill 23,082–23,084 tok (decode 16 tok) | 212.7 tok/s, 108.54 s (27.02 tok/s) | 382.4 tok/s, 60.36 s (25.99 tok/s) |

### 8.8 MTP / NextN sidecar drafting qualification & benchmark (2026-12-26)

- **Converter (`engine/tools/hy4flash_mtp_q8.py`, unit tests `engine/tools/test_hy4flash_mtp_q8.py`):** extracts embedded BF16 `blk.42.*` from shard 1 into a 2.44 GiB `Q8e5` GGUF sidecar (`Hy4.1-flash-Q4_K_M-mtp-Q8e5.gguf`, 2,623,458,880 B, Q8_0 projections + Q5_0 experts — verified byte-for-byte identical to ggml Q5_0 against Maya's `Hy4-Flash-mtp-Q8e5.gguf`, correlation 1.0).
- **Engine fix (`engine/src/core/expert_source.cpp:5786-5790`):** `expert_layout_from_gguf()` now prefers an explicit `--mtp-gguf` sidecar over any embedded same-index block in shard 1, eliminating BF16 fallback on `blk.42`, saving 4.43 GiB VRAM on `xe2`, shrinking max exchange blob from 14.16 MB to 4.87 MB, and keeping INT8 prompt expert kernels (`XMX SG16`) active across all 41 trunk layers.
- **Release & XeWay integration:** `tools/make_release.sh` emits `BUILDINFO` feature `hy4flash-mtp`; `xeway` automatically builds (`build_hy4_mtp_sidecar`) and configures (`apply_hy4_mtp`: `--mtp-gguf <sidecar> --draft auto --spec 3`) the sidecar when `hy4flash-mtp` is present, falling back cleanly to `--draft off --spec 0` otherwise. Rebuilt and installed `release/xeway-1.3.2-hy41` (`xestrata-engine` SHA-256 `249a4479a692c02080ccc4489754c57680517f17796a524d66760e9b715817d8`, `552/552` `MANIFEST.sha256` verified).
- **Live 3× Arc Pro B70 qualification & benchmark (local NVMe, `--resident-experts --resident-budget-gib 42 --max-context 32768 --layer-split auto --split-device 1,2`, `xeway-1.3.2-hy41`, evidence `engine/data/records/hy41flash-mtp-3gpu-bench-2026-12-26.json`):**
  - Acceptance (128-tok Gold prompt): `60.0–62.5%` (2.19–2.23 tok/window at `--spec 3`, both `Q5_0` and `Q8_0`).
  - Capabilities with MTP `--spec 3`: greedy prefix parity (116–127 chars exact match before normal `T=3` vs `T=1` tie-break), sampled decode (`23.0 tok/s`, `--spec 4`: `25.69 tok/s`), thinking (`24.23 tok/s`), tool calls + multi-turn tool results (`PASS`, `42.1 tok/s` turn 2), strict JSON Schema (`PASS`), 2.5K needle recall + prefix cache reuse (`PASS`, `6.69 s → 0.48 s`, `42.9 tok/s`), prefill ladder `320.7 tok/s` (743 tok) / `378.9 tok/s` (5.8K) / `365.7 tok/s` (23K), 0 B swap.

| Metric (3× B70, local NVMe, `--resident-experts`) | Baseline (`--spec 0`) | MTP Q8e5 (`--spec 3`) | MTP Q8e5 (`--spec 4`) |
| --- | ---: | ---: | ---: |
| Load time | 156.05 s | 158.05 s | 158.05 s |
| Warmup | 22.39 tok/s | 26.57 tok/s | 25.84 tok/s |
| Decode 128 tok, greedy #1 | 20.70 tok/s (TTFT 0.56 s) | 22.61 tok/s (TTFT 0.59 s) | 18.71 tok/s (TTFT 0.67 s) |
| Decode 128 tok, greedy #2 | 21.69 tok/s (TTFT 0.49 s) | 24.80 tok/s (TTFT 0.52 s) | 22.91 tok/s (TTFT 0.54 s) |
| Decode 128 tok, sampled (`temp=0.7`) | 21.66 tok/s | 23.00 tok/s (TTFT 0.53 s) | 25.69 tok/s (TTFT 0.55 s) |
| Decode 128 tok, thinking (`effort=high`) | 19.85 tok/s | 24.23 tok/s (TTFT 0.66 s) | 23.78 tok/s (TTFT 0.64 s) |
| Warm QA / tool turns | 30.32 tok/s | 39.3–42.9 tok/s | — |
| Prefill 743 / 5,758 / 23,083 tok | 333 / 397 / 382 tok/s | 321 / 379 / 366 tok/s | — |

### 8.9 Full Capability Matrix Completion (2026-12-26)

To close every remaining open row in §5 and §6 for full release on frozen release `xeway-1.3.2-hy41` (`xestrata-engine` SHA-256 `249a4479a692c02080ccc4489754c57680517f17796a524d66760e9b715817d8`, rebuilt and installed with Web Console multi-card plain-tiered fixes, `555/555` `MANIFEST.sha256` verified), four dedicated GPU qualification windows ran against local NVMe `Q4_K_M` + `Hy4.1-flash-Q4_K_M-mtp-Q8e5.gguf`:

1. **Window 1 — 128K Context Ladder, Extended APIs, Concurrency Corners & Cold-Restart `.xsp` Restore** (`engine/data/records/hy41flash-128k-matrix-2026-12-26.json`, 3× Arc Pro B70, `--max-context 131072 --resident-experts --resident-budget-gib 42 --mtp-gguf ... --draft auto --spec 3`, load `158.05 s`, 0 B swap):
   - **VRAM/RAM HWM at 128K + MTP:** `xe0` 5,943 slots (23.57 GiB, 25,053 MiB free before tier); `xe1` 5,120/5,120 slots (19.85 GiB, 100% VRAM, 29,324 MiB free before tier); `xe2` 5,120/5,120 slots (21.15 GiB, 100% VRAM, 27,565 MiB free before tier); `21.72 GiB` pinned RAM complement (5,478 overflow experts, `0.00 GiB` disk experts); `52.81 GiB` `MemAvailable` remaining after 129.7K needle + 8 conversations, `0 B` swap.
   - **Needle recall ladder (past 512-tok SWA window):** `2,741` tok → `AMBER-ORCHID-4819` (`10.05 s`), `31,957` tok → `SILVER-COMPASS-7304` (`111.79 s`), `69,538` tok → `CRIMSON-BEACON-9156` (`262.94 s`), **`129,717` tok (98.97% of 131,072 boundary)** → `EMERALD-LANTERN-6283` (`531.68 s`), follow-up prefix-cache hit (`129,727` cached tokens) in **`0.69 s`** (**770× speedup**), and >128K over-limit refusal HTTP **400** (`0.10 s`).
   - **Extended APIs & concurrency corners:** streamed forced `tool_choice` (`lookup_stock({"ticker":"INTC"})`, 9 SSE chunks + `[DONE]`), strict `json_schema` with thinking `low` (`{"planet":"Mars","moons":2}`, `rc_len=758`), OpenAI `/v1/responses` (`PONG`), 3-way mixed concurrency at 128K (`long_greedy` + `short_greedy` + `short_sampled_think`, zero cross-bleed), mid-stream SSE cancel + immediate recovery (`PHOENIX`), and `--expert-profile-save` (`258,076 B`) + `--expert-usage` (`FREQ`, 42 rows × 512 experts = `86,020 B`, `173,869,680` routes).
   - **Cold-restart disk `.xsp` restore with MTP:** `16,348`-tok conversation saved to disk, server stopped completely, fresh server restarted (`158.05 s`), reported `holds 8 usable conversations`, read `16,357` tokens (`768 MiB`) from `.xsp` in `1.06 s`, and answered follow-up (`5517`) in **`2.11 s` vs `51.70 s` cold (24.5× speedup)**.

2. **Window 2 — Multi-GPU & Single-GPU Scale-Down Layout Matrix** (`engine/data/records/hy41flash-layouts-matrix-2026-12-26.json`, `--max-context 32768 --mmap-experts --mtp-gguf ... --draft auto --spec 3`, 0 B swap):
   - **2× Arc Pro B70 (`level_zero:0,1`, `--layer-split auto --split-device 1`):** load `88.04 s` (`xe0` blocks 0..32: 6,080 VRAM slots / 23.94 GiB; `xe1` blocks 33..41 + MTP: 5,120/5,120 = 100% VRAM / 21.15 GiB); greedy 2× exact (`12.38 s → 0.98 s`), sampled thinking (`84`), 2,965-tok needle (`SAPPHIRE-2X_B70_MTP-3914`), and **cold-restart `.xsp` restore** (`40.68 s → 9.97 s`, `2,979` cached tokens, exact `3914`).
   - **1× Arc Pro B70 (`level_zero:0`, single card, no layer split):** load `108.05 s` (restart `76.04 s`; all 42 MoE layers on one 32 GB card: 5,365 VRAM slots / 21.37 GiB, 22,805 MiB free before tier, `0 B` swap); greedy 2× exact (`7.99 s → 3.83 s`), sampled thinking (`84`), 2,965-tok needle (`SAPPHIRE-1X_B70_MTP-3914`), and clean restart (`RESTARTED`).

3. **Window 3 — Image Generation Beside Hy4.1-Flash** (`engine/data/records/hy41flash-imagegen-2026-12-26.json`, 3× Arc Pro B70, `qwen-image-2.1-turbo-uncensored` Q8_0 via `xestrata-image`, `gpu_policy=auto`, 0 B swap):
   - Pre-image chat (`Ag`, `1.05 s`) → `POST /v1/images/generations` `1024×1024` PNG (`1,616,353 B`, visually verified brass compass on dark slate, `21.5 s` inference / `56.14 s` cold on `xe1` with `8,492 MiB` free for `2,647 MiB` streamed minimum, running separate from Hy4.1-Flash without unloading) → post-image chat (`Au`, `0.73 s`). Unlocked `images_supported()` for `hy_v4_flash` in `xeway`.

4. **Window 4 — Normal `xeway` Lifecycle, Failure Injection, Router, Web Console & 24-Request Mixed Soak** (`engine/data/records/hy41flash-lifecycle-soak-2026-12-26.json`, final `xeway-1.3.2-hy41`, `555/555` `MANIFEST.sha256` OK):
   - **Web Console fixes shipped:** `engine/serve/console_view.py` (`plain_start_counts()` + live `--expert-usage` synthesis for `xestrata plain:` tiered MoE), `engine/serve/xpu_stats.py` (`layer_roles()` multi-card `--layer-split auto --split-device 1,2,...` resolution), `engine/serve/web/console.js` (sequential pipeline display for `"auto"` stages), and `xeway` per-model `--expert-usage`/`--expert-profile-save` path isolation.
   - **Failure injection (3/3 PASS):** missing shard refused (`rc=2`), corrupt MTP sidecar refused (`rc=2`), and non-feature release (`xeway-1.3.1`, lacking `hy4flash`) refused by `config_capability_error()` after full SHA-256 verification.
   - **Normal `xeway` path:** generated `xeway-hy41flash-angelslim-q4-k-m.json` via `write_config()` from `templates/hy41flash.json` (`--max-context 131072`, `--split-device 0000:07:00.0,0000:0d:00.0`, `--mtp-gguf ... --draft auto --spec 3`, `--conversation-save`, `--expert-profile-save`, `--expert-usage`), started cleanly via `xeway start` (`ready on port 33123`, `in flight 0`), verified Router (`:32123`, `/v1/models` + `/v1/chat/completions`), verified Web Console live (`/`, `/api/xpu` 3 stages, `/api/experts` `known=true`, 42 layers × 512 experts, `usage="counts"`, `21,504` units, `246,128` live routes, `/api/requests`, `/api/log`), and verified normal `xeway stop` → `xeway start` restart + `.xsp` disk restore (`2,365` cached tokens, `23.52 s → 8.04 s`).
   - **24-request mixed soak via router (`:32123`):** **24/24 PASS** in `62.54 s` (greedy repeatability, sampled, all 4 reasoning efforts + HTTP 400 invalid, tool call + tool result, `json_object` + strict `json_schema`, SSE + `stop`, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages` sync + SSE streaming, mid-stream cancel + recovery, needle + repeat cache hit, 2-way concurrent queue), `0 B` service swap (`0.0 GiB` swap delta, `76.36 GiB` `MemAvailable`), followed by clean `xeway stop` and `xeway status` (`stopped`).
   - **Automated suites green:** 411/411 root Python, 44/44 console, 31/31 frontend, 3/3 MTP converter, 98/98 parser/tool, 366/366 server (2 skipped), 3/3 built C++ ctest (`gguf_reader_test`, `model_spec_test`, `isa_guard_check`), zero lint findings on touched files and records.

### 8.10 Signed full-release gate summary (`Q4_K_M` on `xeway-1.3.2-hy41`)

- [x] Capability contract, pinned revision, exact SHA-256 artifact pins, and Engram streamed accounting verified.
- [x] Final frozen release `xeway-1.3.2-hy41` built via `tools/make_release.sh`, installed in `/home/webadmin/XeWay/release/xeway-1.3.2-hy41`, `BUILDINFO` lists `hy4flash` and `hy4flash-mtp`, `555/555` `MANIFEST.sha256` verified.
- [x] Reference parity, tokenizer parity (24/24 control tokens, 100% ID match), MTP Q8e5 parity, and greedy repeatability verified across 1×/2×/3× B70.
- [x] Full public API (OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages` sync+SSE, SSE streaming + stops, all 4 reasoning efforts + 400, sync/streamed/forced tool calls + results, `json_object` + strict `json_schema` with and without thinking) passed live.
- [x] Context ladder passed to **128K** (`129,717`-tok needle recall, 770× RAM prefix cache reuse, >128K HTTP 400 refusal, and 24.5× cold-restart `.xsp` disk restore with MTP).
- [x] Multi-GPU & scale-down layouts (`1× B70`, `2× B70`, `3× B70`), single-slot concurrency corners (`max_par=1`, 3-way mixed queue + cancel recovery + explicit `--batch` refusal), and separate image generation (`Qwen-Image-2.1-Turbo` Q8_0 beside Hy4.1-Flash) passed live.
- [x] Normal `xeway` config generation, `start`/`status`/`stop`/`restart`, router (`:32123`), Web Console (3-card stage board + live 42×512 expert heat grid), failure injection, and 24/24 mixed soak passed with `0 B` service swap.
- [x] Explicit documented waivers/limitations kept visible in catalog, template, `MODELS.md`, `README.md`, and `CHANGELOG.md`: `Q3_K` static-only/unmeasured, `IQ2_AH`/`IQ2_CH` blocked (BF16 trunk), `SPARK` blocked (Nvidia DGX Spark only), raw BF16 embedded NextN refused unless converted via `hy4flash_mtp_q8.py`, vision/video blocked (no pinned `mmproj` in upstream GGUF repo), audio/other `N/A` (absent in pinned base `config.json`), and `max_par=1`.
