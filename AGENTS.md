<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay: notes for coding agents

## Intel-only support contract

XeWay supports **Intel Arc GPUs only**: Alchemist (Xe1, Arc A-series) and Battlemage (Xe2, Arc B-series), on Linux.
NVIDIA and AMD are out of scope: do not add compatibility promises, catalog entries, release gates, qualification
runs, benchmark claims, or optimization work for them. Inherited vendor paths in `engine/` may remain as incidental
upstream code, but they are not XeWay support and receive no release effort.

The authoritative contract is [`docs/INTEL_SUPPORT_CONTRACT.md`](docs/INTEL_SUPPORT_CONTRACT.md). It defines:

- the hardware matrix (both generations, single card through 8 cards, entry to 32 GB VRAM classes, measured vs.
  host-tested vs. unmeasured labelling);
- the two artifact tiers: **Tier A** XeWay Native packs (GGUF-free Intel-native MXFP4 / AutoRound packs, primary;
  optional pinned vLLM-XPU sidecar fallback for formats without a native kernel); **Tier B** GGUF, supported and
  Intel-optimized;
- the **local-storage rule**: benchmarks and qualifications must read model/PLE/expert artifacts from local storage,
  never CIFS/SMB/NFS; a network-share run is a storage experiment, not a model comparison;
- the required benchmark identity: machine, GPU generation, card count, VRAM, model/quant/revision, context,
  concurrency, modality, layout, XeWay release, engine SHA-256, storage class, command, and evidence path.

A model or feature does not become supported or catalog-advertised until it passes the normal capability/quality gates
and records its supported hardware shapes honestly.

## Design for all hardware sizes (scale up and down)

Do not scope XeWay, its features, or its models to this machine (`LOCAL.md`). Within Intel Arc, users run XeWay on both
smaller setups (single card, smaller VRAM such as 6–16 GB on Alchemist or 10–16 GB on Battlemage, less system RAM) and
larger setups (more cards, more VRAM, more RAM). Support and test card scaling for **both Alchemist and Battlemage**.

- **Never cap, drop, or omit a feature because this machine cannot run it.** This machine is a development and
  reference rig, not the ceiling or floor of what XeWay supports.
- **Build every feature and model to scale** across card counts (1 card, 2 cards, 3+ / 4 / 6 / 8 cards), VRAM sizes,
  system RAM sizes, context lengths, concurrency/slot counts, and memory/offload tiers.
- **Do not hard-code local machine limits** (such as fixed 2-card assumptions, fixed 32 GB card sizes, fixed slot
  caps, or catalog limits derived only from what fits here) into engine code, catalog metadata, templates, fit logic,
  or UI choices. Compute limits dynamically from the user's actual hardware and the model's/engine's real capability.
- **Separate local testability from product capability.** When a larger or smaller hardware shape cannot be tested on
  this machine, still build the general, scalable path, cover it with unit/headless/mock tests where possible, and
  record clearly which shapes were measured on hardware vs. verified only by code and unit tests.

## Quality over speed

Quality always comes before speed. Any feature, kernel, quantization tier, KV-cache setting, or engine switch that
sacrifices output quality or numerical accuracy for speed or memory **must be opt-in and never enabled by default**.
Whenever a user selects a lossy option, make the trade-off unmistakable in CLI output, TUI Engine Options (`less
accurate`), and the Review step (`↔ / ⚡` trade-off badges) so the user always knows they are trading quality for
speed.

## Which documents to trust for numbers

A measured number belongs to one machine, one quant, one context and one release. Before you quote or reuse one,
check all four against what runs now.

| Source | Use it for |
|---|---|
| `docs/INTEL_SUPPORT_CONTRACT.md` | the Intel-only hardware, artifact-tier, quality-over-speed, storage, and evidence contract |
| `docs/INTEL_QUANTIZATION_PLAYBOOK.md` | Intel Arc native quantization, packing, and verification playbook (`MXFP4`, `AutoRound4`, mixed `INT3`/`INT2`) |
| `docs/VLLM_XPU_SIDECAR_IMPLEMENTATION.md` | historical Phase 2a reference for the optional vLLM-XPU sidecar backend (`xeway_sidecar.py`) |
| `docs/XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md` | historical Phase 2b record for the Intel-only engine profile and native AutoRound pack v1 bring-up |
| `LOCAL.md` (this folder, not in git) | this machine: its cards, links, production config and the commands to start and stop it. Read it first. |
| `build/README.md` (not in git) | the current state of this machine's studies, and the ideas already measured and settled |
| `MODELS.md`, `README.md` | what XeWay runs and how fast it ran on the reference machine; each row names its setup |
| `docs/MODEL_IMPLEMENTATION.md` | the reusable new-model capability contract, implementation phases, and release gate; complete capabilities before optimization |
| `engine/docs/*.md` | the engine's behaviour and options. Its version sections (XE.md, CHANGELOG) are history: they say what a release changed, not what is true now |
| `engine/xemaya/*.md` | upstream XeMaya's own notes about another machine (B65 / B60, its lease tools): background only |
| `engine/bench/`, `engine/xemaya/benchmarks/` | dated records of other machines and builds |
| `build/*/REPORT.md` older than `build/README.md` lists as current, `build/research/archive/` | history; banners at the top say which numbers no longer hold |

When a measurement replaces a number in a document, change the document in the same step, or put a dated note at
its top saying which number is superseded and where the new one is.

## Running anything on the GPUs

Production serves from this machine (`LOCAL.md`). A benchmark that needs the cards stops it, and the same script
must start it again, also when the benchmark fails: a `trap` on EXIT whose start runs in its own
`systemd-run --user --scope` (a start inside the job's own scope dies with the job). Check `python3 xeway status`
after every window.

Long work — a build, a fetch, a window — belongs in a `systemd-run --user --unit=...` unit, not in a shell the agent
owns: an app server restart kills every child it started, and jobs have died that way. Where the machine keeps a probe
that samples those units and raises an alert, read its events after a crash before deciding what to retry; `LOCAL.md`
names it.

## Benchmarking & incremental builds

- **Deterministic greedy A/B parity:** `--spec-window auto` and `--suffix-draft` vary window size `T` from wall-clock
  timing (which can switch GEMV/GDN kernel forms and flip near-tie logits). For exact token-parity A/B runs, pass
  `--adapt-every 0 --spec-window min-p --spec-min-p 0 --suffix-draft 0` and verify both intra-arm (`r1 == r2`) and
  cross-arm equality.
- **Incremental engine builds:** Put `build/venv/bin` on `PATH` for `cmake`/`ninja` (system `PATH` does not include
  `cmake`). Note that `ur_loader` resolves Level Zero adapters via `libsycl.so`'s `$ORIGIN` RPATH, not `LD_LIBRARY_PATH`
  alone.

## Git commits and pushes

- Always use the repository's `WelcomeToTheWeb` identity (`git config user.name` / `git config user.email`) as both
  commit author and committer.
- Never add `Co-Authored-By:`, collaborator trailers, or AI attribution lines to commits, merges, or pushes.
- Before pushing, check unpushed commits to confirm `WelcomeToTheWeb` authorship and zero collaborator trailers.
