# New-model implementation plan

**Purpose:** make “supported” mean the whole advertised model, not a bring-up binary that answers one prompt.  A new
model goes through correctness bring-up, capability completion, and release qualification **before** performance
optimization starts.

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

## 3. Implementation phases and exit gates

| Phase | Work | Exit gate |
|---|---|---|
| **0. Contract** | Inventory the model and artifacts; choose the advertised capability matrix and target context/concurrency/layouts; write the acceptance tests. | Every row has an owner, target, and test.  Unknowns are resolved or explicitly block the affected advertisement. |
| **1. Reference and artifacts** | Pin the reference implementation and model revision; inspect GGUF/config metadata; build a host/reference path; dump hidden states/logits and tokenizer behavior; account for all auxiliary artifacts and estimate memory. | Reference outputs are reproducible, artifact pins verify, and the implementation has a correctness oracle. |
| **2. Correctness vertical slice** | Implement the model spec, loader, required kernels, tokenizer/template, prefill, and decode for one request.  Compare per-layer values and final logits against the reference; compare prompt-read and decode paths. | Short-prompt and decode parity pass, greedy output is repeatable, and known numerical differences are explained.  This is an internal milestone, not public support. |
| **3. Capability completion** | Implement every contracted row across engine, server, config/catalog, CLI/TUI, and docs: context ladder, concurrency, modalities, layouts, quants, MTP, cache/restore, and product APIs. | Every contracted row passes on the integration build, or is evidence-backed N/A.  No required row remains PARTIAL, FAIL, or UNKNOWN.  Optimization tickets stay locked. |
| **4. Release qualification** | Build the actual frozen release; install/configure through the normal XeWay path; run the full advertised matrix and reliability tests; verify docs and catalog match behavior. | The signed qualification report records PASS/N/A for every advertised row on the release binary.  No advertised capability requires a hidden prototype flag. |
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

- weights and quant-specific dense/expert copies;
- KV and recurrent state per slot;
- indexer/top-k state and attention scratch;
- MTP/drafter state per slot;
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
- [ ] The artifact tier and runtime path are recorded (Tier A Intel-native safetensors, sidecar-first; or Tier B GGUF).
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

## 9. Keeping the plan honest

Follow the repository's documentation rule: when a measurement replaces a number, update the affected document in the
same step or add a dated supersession note.  Keep `LOCAL.md` for this machine's current production facts, and label
reference-machine numbers with their machine, quant, context, and release.  A capability matrix is a living
qualification record, not a one-time planning artifact.
