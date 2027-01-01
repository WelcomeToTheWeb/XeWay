# New-model implementation plan

**Purpose:** make “supported” mean the whole advertised model, not a bring-up binary that answers one prompt.  A new
model goes through correctness bring-up, capability completion, and release qualification **before** performance
optimization starts.

This process covers both artifact tiers in [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md): **Tier B GGUF**
and **Tier A XeWay Native** (`kind: native`, `local_kind: native-pack`).  New Intel-native model work should target
the XeWay Native Engine path in section 2A unless the capability contract records a specific reason for a GGUF-only
or sidecar phase.

This is a reusable process document.  The NemoChonk section at the end is a dated example, not a new benchmark or a
claim about the currently running production server.

## 1. The rule

1. **Capability completion and optimization are separate phases.**  Correctness fixes and missing-capability work are
   always allowed.  Performance tuning, speed-driven kernel rewrites, and throughput-justified default changes wait
   until the release-qualification gate in section 3 passes.
2. **Full potential means the capabilities of the actual model and artifacts, exposed through XeWay's normal product
   surface.**  It does not mean inventing vision for a text-only model.  It does mean that every capability the model
   has, and every capability XeWay offers for it, is either implemented and tested or explicitly marked N/A with
   evidence.
3. **A prototype is not a supported capability.**  An environment variable, a special runner, a fake-engine test, or a
   single successful request does not count until the normal `xeway` setup/config/start path exercises it on the
   frozen release.
4. **No silent downgrades.**  Context, concurrency, modality, quant, layout, and API support may not be reduced by a
   config default, catalog field, template, or documentation edit without an explicit limitation and its evidence.
5. **No half-state releases.**  A model may be developed internally while incomplete, but it is not advertised as
   supported, made the default, or used as the basis for an optimization program until its capability matrix is
   complete.
6. **Design for scale, not just this machine.**  A model's implementation, layouts, context, concurrency, memory/offload
   tiering, and catalog/UI wiring must scale to machines with both less hardware (fewer cards, smaller VRAM/RAM) and
   more hardware (more cards, larger VRAM/RAM) than the local reference rig.  Never omit a capability or hard-code a
   ceiling merely because this machine cannot fit or run it at full scale; distinguish between *implemented/scalable
   capability*, *per-machine runtime fit*, and *locally measured qualification*.

## 2. Start with a capability contract

Before writing engine code, create a tracked implementation record for the model and copy the matrix in section 8 into
it.  Record at least:

- model and family IDs, upstream model revision, license, and the reference implementation/version used for parity;
- every artifact: main shards, tokenizer, chat template, mmproj/vision tower, MTP/drafter, indexer, PLE/table, sidecars,
  and their SHA-256 pins;
- the target machine, engine shape/release, and each layout XeWay will offer;
- the native model context, the intended serving context, and the intended concurrency, stated separately;
- every quant that will be listed, and every modality/API feature that will be advertised;
- the test command and evidence location for each row, plus an owner for every gap.

Use these statuses:

| Status | Meaning |
|---|---|
| `PASS` | The exact advertised configuration passes end to end on the release binary; evidence is linked. |
| `PARTIAL` | Some paths work, but the advertised capability is incomplete or has untested combinations. |
| `FAIL` | The capability is required and currently fails. |
| `UNKNOWN` | No adequate evidence exists yet. |
| `N/A` | The capability is genuinely absent from the model/artifact or outside the agreed product scope, with a source and reviewer sign-off. |

`PARTIAL`, `FAIL`, and `UNKNOWN` block the corresponding advertised capability and block the optimization gate.
“Not implemented yet” is never N/A.  If a model has no vision tower, record the model-card/config/GGUF evidence for
that fact; if a vision variant or mmproj exists, vision is an implementation row, not an N/A row.

### Capability groups to cover

| Group | Rows that must be considered |
|---|---|
| Artifacts | Every offered quant and tensor type; every auxiliary file; fetch, integrity, update, and reinstall behavior. |
| Text correctness | Model spec/loader, tokenizer, chat template, prefill, decode, stop handling, streaming, sampling, and deterministic greedy behavior. |
| Product behavior | Reasoning/thinking, tool calls and tool results, JSON/schema response formats, conversation cache, save/restore, and error responses. |
| Context | Native and serving limits, long-prompt recall, recurrent/KV/indexer state, prompt chunking, cache reuse, and over-limit refusal. |
| Concurrency | One and multiple simultaneous chats, slot isolation, prefill/decode interleaving, cancellation, queueing, MTP per slot, and checkpoint/cache behavior. |
| Layouts | Every offered one-card, layer-split, tensor-parallel, replica, or helper layout, including restart and state restoration. |
| Modalities | Text, image input, video input, audio/other modalities when present, mixed-media requests, and media during concurrent chats. Image generation is a separate row from vision input. |
| Speculative decoding | MTP/drafter loading, draft acceptance, sampled and greedy operation, per-slot draft state, and fallback when drafting is unavailable. |
| XeWay surface | Catalog, template/config generation, CLI and TUI setup/review/status, router/API behavior, read-only console, and `MODELS.md`/`README.md` documentation. |
| Reliability | Soak, stop/start/restart, update/rollback, missing or corrupt artifacts, resource exhaustion, and GPU-window restoration. |

## 2A. XeWay Native Engine implementation path

A XeWay Native model is not "a GGUF with a different extension."  It is a first-class **GGUF-free artifact** with a
converter, manifest, engine loader, quantization contract, fit model, catalog/TUI entry, and release/qualification
evidence.  Use the existing native families as precedents (`Qwen4`, `Qwen3.8-Flash-Next`, `NemoChonk`, `Hy4.1-Flash`,
`DeepSeek-V4.1-Flash-1214`) and read
[XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md](XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md),
[INTEL_QUANTIZATION_PLAYBOOK.md](INTEL_QUANTIZATION_PLAYBOOK.md),
[AUTOROUND4_NATIVE_FORMAT.md](AUTOROUND4_NATIVE_FORMAT.md),
[NATIVE_TIERED_EXPERTS.md](NATIVE_TIERED_EXPERTS.md), and the model's native-pack record before coding.

### 2A.1 Artifact and converter contract

- **One source checkpoint, one family.** Every tensor, tokenizer, vision tower, drafter, and PLE/Engram table must
  come from the pinned checkpoint revision (or be explicitly derived from that same checkpoint's own quantized
  weights).  Record the upstream repo/revision/license and the reference implementation/version used for parity.
  Never mix another model's weights, PLE table, tokenizer, or quantized experts into a pack.
- **No GGUF weight or metadata shard** may be hidden in the native pack.  Choose and record the pack manifest format
  (`xeway-native-auto-round-v1`, `xeway-native-plain-v1`, `xeway-native-nemochonk-v1`, or a new versioned format with
  a reviewed contract):
  - `xeway_model.json`: format/version, source repo/revision, architecture/geometry, config summary, quantization
    recipe and tier plan, file inventory with bytes and SHA-256, and sidecar status (`mtp`, `vision`, `drafter`,
    tokenizer).
  - `model.meta`: text key/type/value metadata consumed by the engine's `XewayMetaView` / existing `read_*`
    validators (same semantic geometry as the GGUF path, including layer/block counts, KV/indexer/Engram constants,
    recurrent/attention pattern, and any architecture-specific fields).
  - Dense/aux tensors: a self-contained native store (`dense.bin` + `index.txt` or `tensors.bin` + `tensors.txt`)
    with canonical tensor names, exact shapes, engine type IDs, offsets, and alignment.
  - Routed experts: `experts.bin` + `native_experts.txt` in the engine's xs1/xs3 layout, with one accepted native
    format per layer/role (`AutoRound4/3/2/8`, `MXFP4`/`BlockX8`, `AutoRoundG64Rot128`, or a reviewed additive format ID).
  - Streamed tables: PLE/Engram tables stored in their own native file or tensor store and explicitly marked
    `streamed` in the manifest; their bytes must not be counted as resident VRAM/RAM unless the implementation
    actually holds them resident.
  - Optional sidecars: native `mtp-rt/` or `dfly/` drafter, native `vision.safetensors` or `vision.bin` + index,
    and `tokenizer/` with the exact chat-template/tokenizer normalization rules.
- **Quantization is an artifact gate, not a post-processing afterthought.** Preserve the source checkpoint's own
  quantized experts where possible (for example lossless MXFP4 regrouping or AutoRound4's packed words + FP16 scale
  per 128 values); any derived tier (INT3/INT2/INT8/Q8_0 dense/PLE) must state its source, group size, symmetric vs
  affine rule, bit cost, and exact byte-size expectation.  Record the tier plan (e.g. `tools/tier_plans/*.json`) and
  reject stale or mismatched plans.  Quantization quality is compared against the reference/GGUF baseline before a
  tier is advertised as qualified.
- **Converter deliverables:** add `tools/<model>_native.py` (or extend a shared converter), a synthetic-checkpoint
  host test that writes a tiny pack without network/GPU, and a host C++/Python check that parses the pack's
  `model.meta`, validates every tensor record, manifest size/SHA-256, expert blob byte counts, and round-trip
  dequantization/parity for every new format ID.  The converter must support derived tiers from the base pack
  without reading external weights; where a base/derived pack shares files locally, the staged upload must materialize
  complete files (hardlinks/copies) so each prebuilt repo is self-contained.
- **Large-checkpoint builds:** if the checkpoint and pack cannot coexist on the target disk, support streaming and
  shard deletion (`--stream-shards --delete-shards` or equivalent) and gate disk use on
  `pack_bytes + max_source_shard + headroom` (or the exact streaming minimum); never leave an unverified partial pack
  advertised as ready.  Use local storage for qualification and record any network-storage fetch separately.

### 2A.2 Engine loader and runtime contract

- Route `model.meta` through the existing architecture validators (`XewayMetaView`, `read_*`) and reject geometry,
  dtype/type, or missing-tensor mismatches at load time with explicit errors.
- Wire `NativeTensorStore` / `WeightSource` into the dense/head/embedding/PLE/Engram readers and the existing
  `open_experts()` / `ExpertSource` path into routed experts.  A native pack must load through the normal engine
  command path without requiring a GGUF `--native` shard; keep any legacy GGUF compatibility path separate and
  never silently select it for a native config.
- Register every new tensor/expert format in the shared type/row registry, GPU decode/MMQ paths, CPU fallback,
  layout validation, and the native parity test (CPU vs GPU vs reference) before advertising the tier.  New formats
  are additive; existing family behavior must remain byte-identical unless a model record says otherwise.
- Native sidecars must use the same server/API/vision/drafting paths as the rest of XeWay: `NativeHead`/draft loader
  for MTP/DFly, native vision store/reader with the same dynamic vision loan rules, and the same tokenizer/template
  normalization contract as the GGUF family.  If the architecture's split layout has sidecar placement constraints
  (e.g. DFly targets must remain on the last split stage), encode and test that constraint in the layout/config
  writer, not in a comment.
- Every offered layout (`one`, `split`, `tensor` where the geometry has a TP build, `replicas`, `helper` where
  supported) must be wired in config/layout selection, fit, and engine launch.  Tensor-parallel native packs use
  the derived half packs/`native_pack_half.py` path; do not fake a tensor layout by falling back to a single-card
  engine.
- Release gating: family/catalog `needs` features in `BUILDINFO` (for example `hy4flash`, `nemochonk`,
  `deepseek41`, `hy4flash-vision`) must match the engine/geometry build.  A release without the family's runner,
  vision, or drafter feature must refuse before download/config/start, not after stopping another server.

### 2A.3 Fit, memory accounting, and catalog/TUI integration

- Add the family's memory model from the manifest, not from file size alone.  `model_need()` must expose at least:
  dense/resident weight bytes, routed-expert bytes (separate when the runner supports VRAM/RAM/SSD spill),
  streamed PLE/Engram bytes, KV/indexer/recurrent state per slot, fixed scratch/draft/vision overhead, conversation
  cache, and reserves.  For `spill_experts` families split `dense.pool_bytes` from `experts.bytes`; for
  non-spill families state whether experts are resident or streamed and account for each.
- **Fit and tier metadata are required, never defaulted to zero.** Give every offered tier its `resident_bytes`
  (or exact dense/expert split), `pack_bytes`, `size_bytes`, and native manifest geometry before install; derive the
  same values from `xeway_model.json` once installed.  Uninstalled sizes must not report `0 GiB` or claim “fits on
  1 card” based on missing metadata.  Verify the fit across 1..N cards and VRAM/RAM classes, including offload
  tiers; prefer the fewest cards that hold all weights in VRAM, then least spill.
- Keep the two unmeasured cases honest: runtime-unmeasured families use the artifact-bytes-only fit with
  “runtime memory is unmeasured”; `memory_unknown` families show `?`/unmeasured rather than a runtime checkmark.
  Documentation and UI must distinguish measured runtime fit from artifact-byte placement.
- Add one XeWay Native catalog entry per family (not one per tier) with `author: "XeWay Native"`,
  `kind: "native"`, `local: true`, `local_kind: "native-pack"`, `local`/`geometry`, default `tier`, `quants`, native
  manifest fields, and per-tier **prebuilt repo + pinned revision** or converter/checkpoint source.  Planned tiers
  are marked planned, never offered as downloadable.  Pin `native_pack.checkpoint_bytes`/`pack_bytes` and per-tier
  sizes from the verified pack; update them from the real manifest in the same change that builds/freezes the pack.
  Update catalog docs/model cards and tests for `local_sizes`/`hf_sizes`, missing-pack detection, prebuilt fetch,
  derived-tier fetch, disk headroom, config writing, and vision/drafter toggles.
- Config writers: emit the family's normal native config (`--pack`/`--native` pack directory, context/concurrency,
  cache/offload flags, sidecars), copy tokenizer files beside the config, and never emit a GGUF shard flag when the
  pack is native.  `xeway sizes`, `xeway list`, `xeway families`, the TUI cards/quants pane, and model cards must
  agree on tier names, sizes, resident accounting, fit, and release gates.

### 2A.4 Native qualification must include

- manifest/file hashes and missing/corrupt/extra-file refusal;
- synthetic converter tests plus byte-exact quant/dequant/parity checks for every new format and tier;
- loader/metadata/geometry tests and logits/token parity against the reference/GGUF baseline on the frozen engine;
- fit-accounting unit tests for dense/expert/PLE/Engram/draft/vision/cache terms across 1..8 cards and smaller/larger
  VRAM/RAM shapes (labelled measured vs host-tested vs unmeasured);
- native config/start/stop/restart, missing sidecar refusal, release-feature refusal, disk-headroom refusal, and
  update/rollback behavior;
- model-card, catalog, `MODELS.md`/`README.md`, CLI/TUI, and API parity for one family entry with tier tiles;
- local-storage qualification evidence for every advertised quant/layout/context/concurrency corner, with the
  identity fields in section 4.  A converter smoke or single token is Phase 2 evidence, never release qualification.

## 3. Implementation phases and exit gates

| Phase | Work | Exit gate |
|---|---|---|
| **0. Contract** | Inventory the model and artifacts; choose the advertised capability matrix and target context/concurrency/layouts; write the acceptance tests. | Every row has an owner, target, and test.  Unknowns are resolved or explicitly block the affected advertisement. |
| **1. Reference and artifacts** | Pin the reference implementation and model revision; select the artifact route (section 2A for XeWay Native) and pack manifest/converter; inspect config/metadata; build a host/reference path; dump hidden states/logits and tokenizer behavior; account for all auxiliary artifacts (including streamed PLE/Engram and sidecars) and estimate memory. | Reference outputs are reproducible, artifact/manifest pins verify, and the implementation has a correctness oracle. |
| **2. Correctness vertical slice** | Implement the model spec/loader, required kernels, tokenizer/template, prefill, and decode for one request; for native, implement `model.meta`/native-store/expert reader and converter synthetic tests.  Compare per-layer values and final logits against the reference; compare prompt-read and decode paths. | Short-prompt and decode parity pass, greedy output is repeatable, and known numerical differences are explained.  This is an internal milestone, not public support. |
| **3. Capability completion** | Implement every contracted row across engine, server, config/catalog, CLI/TUI, native conversion/quant tiers, and docs: context ladder, concurrency, modalities, layouts, quants, MTP/cache/restore, sidecars, and product APIs. | Every contracted row passes on the integration build, or is evidence-backed N/A.  No required row remains PARTIAL, FAIL, or UNKNOWN.  Optimization tickets stay locked. |
| **4. Release qualification** | Build the actual frozen release (including native engine/geometry builds and sidecars); stage/pin native packs and model cards where applicable; install/configure through the normal XeWay path; run the full advertised matrix and reliability tests; verify docs, catalog, and fit accounting match behavior. | The signed qualification report records PASS/N/A for every advertised row on the release binary.  No advertised capability requires a hidden prototype flag or an unpinned native pack. |
| **5. Optimization** | Capture a full-capability baseline, profile, change one variable at a time, and A/B against that baseline with correctness, quality, and performance gates. | A measured improvement lands with parity evidence, updated docs in the same step, and a repeated qualification run. |
| **6. Maintenance** | Requalify when the model, quant, engine, layout, context, concurrency, or modality support changes. | A regression reopens phase 3 or 4; the catalog and docs are corrected in the same change. |

A vertical slice is useful for debugging, but it must not be mistaken for the finish line.  In particular, a fast
bring-up runner must not become the production path merely because it already produces tokens.

## 4. Minimum qualification matrix

Run every cell that XeWay advertises.  Do not infer a cell from a nearby one.

| Dimension | Required evidence |
|---|---|
| Hardware | Intel Arc only, per [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md): label each shape as measured on hardware, verified only by host/unit/mock tests, or unmeasured. Record GPU generation, model, card count, and VRAM class. |
| Correctness | Reference per-layer/logit comparisons; prefill versus decode parity; repeated greedy runs; sampled-output sanity; quant-quality comparison where quants are offered. |
| Context ladder | Short, medium, native/target boundary, and over-limit requests; long-context recall; follow-up cache reuse; recurrent/KV/indexer behavior at the boundary. |
| Concurrency | 1, 2, and the advertised maximum; simultaneous short and long prompts; mixed sampling settings; MTP on/off where offered; cancellation and queue behavior; slot-state isolation. |
| Context x concurrency | The maximum context at 1 chat and at the advertised maximum, plus the maximum concurrency at a shorter context.  Include mixed workloads, not only identical synthetic requests. |
| Layouts | Each offered layout and auto-selection path; multi-card handoff; save/restore and restart on each layout that advertises them. |
| Modalities | Text-only, each supported input modality, multiple media items, mixed text/media, and media while other chats are active.  Record evidence for each N/A. |
| Product API | OpenAI/Anthropic endpoints as advertised, streaming, tools, structured output, reasoning controls, router behavior, TUI setup/review/status, and console reporting. |
| Lifecycle | Fresh install, generated config, start/stop/restart, update, rollback, missing/corrupt auxiliary files, and release feature gates. |
| Reliability | A production-like soak, resource-high-water marks, leak/fault checks, and restoration of the pre-existing production service after every GPU window. |

Every result records **machine, quant, context, release**, and also layout, concurrency, modality, engine binary hash,
storage filesystem/path class, command, and evidence path.  A number without those identifiers is not reusable
evidence.  Benchmarks and qualification use local storage only (no CIFS/SMB/NFS); a network-share result is a storage
experiment and must be labelled as such.

### Memory and advertised limits

The fit calculation must include more than weights and a single KV cache:

- weights and quant-specific dense/expert copies (for native packs: `dense.pool_bytes`, `experts.bytes`, and any
  PLE/Engram table marked streamed);
- KV and recurrent state per slot;
- indexer/top-k state and attention scratch;
- MTP/drafter state per slot (including DFly/native sidecar targets);
- vision encoder, media preprocessing, and media tokens;
- prompt buffers, rollback/checkpoint state, and conversation cache;
- per-card reserves, fragmentation, host RAM, and any disk/offload tier.

`max_ctx` and `max_par` must distinguish between the model's native limit, the implemented engine limit, the user's
per-machine fit limit, and the measured context-x-concurrency matrix on the reference rig.  They must not be copied
from another family, raised because one single-chat test passed, or hard-capped in the catalog merely because the
local reference rig runs out of VRAM or cards.  Calculate runtime limits from the user's actual hardware, and when the
reference machine cannot hold a larger (or smaller) combination, record the local measurement boundary explicitly
while keeping the scalable implementation and fit logic intact.

## 5. Release-gate checklist

Copy this into the model's qualification report:

- [ ] The capability contract is signed off, including native context, target concurrency, layouts, quants, and modalities.
- [ ] Supported hardware is Intel Arc only (Alchemist and Battlemage); advertised shapes follow
  [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md), with measured vs. host-tested vs. unmeasured shapes labelled
  and scalable fit/layout logic for smaller and larger card/VRAM counts.
- [ ] The artifact tier and runtime path are recorded (Tier A Intel-native: XeWay Native pack or vLLM-XPU sidecar; or
  Tier B GGUF), with the native pack manifest/quantization contract and engine/geometry release recorded when applicable.
- [ ] Every benchmark/qualification number records local storage (no CIFS/SMB/NFS) and the required identity fields
  from section 4; no NVIDIA/AMD support is claimed.
- [ ] Every advertised artifact and quant is pinned, fetched, loaded, and tested; unsupported quants are not listed as supported.
- [ ] Reference parity and deterministic correctness tests pass for prefill and decode.
- [ ] Tokenizer, chat template, reasoning, tools, structured output, streaming, and error behavior pass through the public API.
- [ ] The context ladder passes at the advertised limit, including over-limit refusal and cache reuse.
- [ ] The context-x-concurrency matrix passes at every advertised corner, with per-slot state isolation and MTP behavior verified.
- [ ] Every advertised layout passes, including restart/restore where offered.
- [ ] Every advertised modality passes alone and in combination with concurrent text chats; every N/A has evidence.
- [ ] Memory high-water marks include all per-slot, drafter, media, scratch, and cache state.
- [ ] Fresh install, normal `xeway` config generation, start/stop/restart, update, and rollback pass on the frozen release.
- [ ] Soak and failure-injection tests pass; the production service is restored after each GPU window and `xeway status` is checked.
- [ ] Catalog, templates, `MODELS.md`, `README.md`, and console/TUI claims match the tested behavior.
- [ ] For XeWay Native models: the pack is GGUF-free, its manifest/source pins/per-file hashes and quantization
  provenance verify, every derived tier comes only from the same checkpoint, and staged repos are self-contained.
- [ ] For XeWay Native models: converter synthetic tests, native loader/metadata tests, expert/tensor format parity
  tests, and fit accounting across dense/expert/PLE/Engram/draft/vision/cache terms pass for every offered tier,
  including 1..N-card and Alchemist/Battlemage host-test coverage where not hardware-measured.
- [ ] For XeWay Native models: prebuilt repo/revision pins, pack download/derived build, disk-headroom refusal,
  missing/corrupt pack refusal, config writing, one family entry with tier tiles, and update/rollback behavior pass
  through the normal XeWay CLI/TUI and are reflected in `xeway sizes`/`families` and docs.
- [ ] No advertised capability depends on an undocumented environment variable or an unqualified prototype path.
- [ ] The optimization backlog is still locked until every applicable box above is checked.

If a release must ship with a gap, the gap needs an explicit owner-approved waiver naming the affected capability,
user impact, owner, and expiry.  The catalog and docs must show it as a limitation; the waiver is not a silent
half-state and does not make the missing capability “done.”

## 6. How to schedule the work

Create implementation tickets in this order:

1. contract and reference oracle;
2. core correctness;
3. context and state management;
4. concurrency and scheduling;
5. modalities and auxiliary models;
6. catalog/config/API/TUI/docs integration;
7. frozen-release qualification;
8. optimization backlog, unlocked only by the qualification report.

Each ticket names its capability row, test command, evidence, and the other rows it can affect.  A change to shared
state, scheduling, memory allocation, or the serving protocol triggers requalification of all affected rows, not just
the row that motivated the change.

## 7. Applying the plan to NemoChonk

This is a snapshot of the inspected tree on 2026-12-21, included to show how the gate prevents the current pattern.
It is not a request to flip settings before the tests exist.

> **Update:** NemoChonk also has a GGUF-free Tier A native-pack path (`docs/NEMOCHONK_NATIVE_PACK.md`).  Its pack,
> converter, native loader, vision/quantization tiers, and remaining qualification items are examples of the
> section 2A process, not a waiver of it.

### What is visible now

- The checked-in catalog entries set `max_ctx: 131072`, `max_par: 1`, and `vision: False` for both NemoChonk families
  (`xeway:1797` and `xeway:1812`).  The built-in template also describes one chat and sets `--max-context 131072`
  (`templates/nemochonk.json`).  The local config inspected at
  `configs/xeway-nemochonk-unsloth-ud-q4-k-xl.json` has the same context cap and no vision section.
- `xeway:3707-3708` explicitly refuses NemoChonk pictures as not read by the engine.
- There is already an **opt-in, default-off** `NC_SLOTS=1|2` foundation
  (`engine/src/core/plain_model_nemochonk.cpp:131-136`), with a separate time-sliced BGEN path in
  `engine/src/program/plain_generate.cpp:1407-1414` and fake-engine server tests in
  `engine/serve/test_nc_slots.py`.  Commit `08e7240` describes it as a correctness foundation with unchanged default
  single-slot behavior and no throughput claim.  Code existence therefore does not justify changing the advertised
  concurrency to two.
- The existing NemoChonk notes say the inspected GGUFs did not include a vision tower.  Re-check the exact upstream
  model and artifact before recording vision as N/A; do not turn that historical note into an unverified permanent
  limitation.

### The order of work

1. Write the NemoChonk capability contract first.  Establish the native context from upstream evidence and distinguish
   it from the engine limit, the current 131072-token config cap, and the memory-fit limit.  Set the target concurrency
   and layouts explicitly.
2. Requalify the existing text path and context ladder before changing any limits.  Identify which component imposes
   the current cap and test the intended target, including long-prompt indexer/recurrent behavior and cache reuse.
3. Finish and qualify concurrency rather than enabling a flag.  Exercise the normal server with production-like MTP
   and sampled decoding, multiple simultaneous long/short requests, cancellation, slot isolation, checkpoint/cache
   behavior, multi-card operation, and memory high-water marks.  If the target is more than two chats, implement the
   general slot count rather than treating the current two-slot prototype as the finish line.  Only then update
   `max_par`, the template, generated configs, and docs.
4. Resolve vision from evidence.  If the model/artifact genuinely has no vision capability, mark it N/A with the
   upstream source.  If a vision variant or mmproj exists, implement and test loading, preprocessing, position/state
   routing, public API behavior, and vision-plus-concurrency before advertising it.
5. Run the complete frozen-release matrix across the offered quants, contexts, concurrency, layouts, and modalities.
6. Only after that report passes, resume performance work.  Existing opt-in kernel experiments remain experiments
   until they pass the same capability and regression gates.

The anti-pattern to avoid is changing `max_par`, `max_ctx`, or `vision` to make the catalog look complete while the
normal serving path still has untested state, memory, or modality gaps.

## 8. Copy-paste capability matrix

| Capability | Target configuration | Status | Test / evidence | Limitation / owner |
|---|---|---|---|---|
| Main artifacts and every offered quant |  |  |  |  |
| Tokenizer and chat template |  |  |  |  |
| Text prefill and decode parity |  |  |  |  |
| Streaming, sampling, stop, and errors |  |  |  |  |
| Reasoning and thinking controls |  |  |  |  |
| Tool calls and tool results |  |  |  |  |
| JSON/schema response formats |  |  |  |  |
| Conversation cache and save/restore |  |  |  |  |
| Native and advertised context |  |  |  |  |
| Long-context recall and indexer/recurrent state |  |  |  |  |
| Advertised concurrency and slot isolation |  |  |  |  |
| Context-x-concurrency corners |  |  |  |  |
| MTP/drafter, including per-slot sampled use |  |  |  |  |
| Each offered multi-GPU layout |  |  |  |  |
| Image input |  |  |  |  |
| Video input |  |  |  |  |
| Other model modalities |  |  |  |  |
| Image generation (separate from vision input) |  |  |  |  |
| Catalog, template, CLI/TUI, router, and console |  |  |  |  |
| Fresh install, update, rollback, and soak |  |  |  |  |
| Documentation and advertised limits |  |  |  |  |

For Tier A / XeWay Native models, attach these checks to the rows above rather than dropping them:

- **Main artifacts and every offered quant:** native pack format/manifest, source pins, file hashes, converter
  synthetic tests, quant provenance, and derived-tier same-checkpoint proof.
- **Text prefill and decode parity:** native `model.meta`/geometry parsing, tensor/expert format registration and
  CPU/GPU/reference parity.
- **Each offered multi-GPU layout:** native config/layout writer, pack half/replica/helper support, and sidecar
  target-layer constraints (for example DFly split placement).
- **Native and advertised context / memory limits:** manifest-based dense/expert/PLE/Engram accounting, tier
  `resident_bytes`/`pack_bytes`, fit across 1..N cards and VRAM/RAM shapes, and honest measured vs artifact-only
  wording.
- **Conversation cache and save/restore:** native config cache/save paths and cleanup/update behavior.
- **Catalog, template, CLI/TUI, router, and console:** one native family entry with tier tiles, prebuilt repo/revision
  pins, fetch/build disk gates, missing/corrupt pack refusal, and `xeway sizes`/TUI fit agreement.
- **Fresh install, update, rollback, and soak:** native pack install/update/rollback and staged-pack integrity on
  local storage.

## 9. Keeping the plan honest

Follow the repository's documentation rule: when a measurement replaces a number, update the affected document in the
same step or add a dated supersession note.  Keep `LOCAL.md` for this machine's current production facts, and label
reference-machine numbers with their machine, quant, context, and release.  A capability matrix is a living
qualification record, not a one-time planning artifact.
