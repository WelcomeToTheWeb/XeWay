<!--
SPDX-FileCopyrightText: 2026 the XeWay contributors
SPDX-License-Identifier: MIT
-->
# XeWay: notes for coding agents

## Which documents to trust for numbers

A measured number belongs to one machine, one quant, one context and one release. Before you quote or reuse one,
check all four against what runs now.

| Source | Use it for |
|---|---|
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
