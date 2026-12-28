<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
-->
# Notes for coding agents

- **XeWay scope:** this engine is used by XeWay as an **Intel Arc only** engine (Alchemist/Xe1 and Battlemage/Xe2).
  Inherited XeStrata docs, build modes, and code that mention NVIDIA, AMD, ROCm, CUDA, or `contrib-llvm` are upstream
  history and are outside XeWay's support contract; do not add XeWay tests, release gates, or compatibility claims for
  them. Keep the Intel/free build working and scale Intel features across card counts and VRAM sizes.
  Per-project contract: `../docs/INTEL_SUPPORT_CONTRACT.md`. XeWay builds configure with
  `-DXEWAY_INTEL_ONLY=ON` (Linux/free only, no CUDA/HIP/oneMKL); see `../docs/XEWAY_NATIVE_ENGINE_IMPLEMENTATION.md`.
- Read `LOCAL.md` (gitignored) before running builds, tests, containers, or measuring locks; store logs in `<data>/records/`.
- Run `tools/lint/run.sh` before committing, test affected targets (`free`, `contrib-llvm`, touched Windows `.obj`, or Python/launcher tests), and mark unrun checks `unverified`.
- Share one runtime-capability-dispatched compute stack across both text engines and image models with smaller-device fallbacks, keeping `free` working without non-free libraries.
- Keep `setup.py` and all CLI/GUI entries in parity; keep weight-creation scripts in `MistVVK/llm-weight-tools` and fetch pinned SHA-256 model artifacts from Hugging Face.
