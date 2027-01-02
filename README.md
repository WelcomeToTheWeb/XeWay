<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/xeway-logo-transparent.png">
  <img src="docs/images/xeway-logo.png" alt="XeWay logo" width="480">
</picture></p>

# XeWay

**Run large open-weight AI models fast on Intel Arc GPUs.**

XeWay builds an Intel-native inference engine for **Intel Arc (Alchemist & Battlemage)** on Linux, downloads and
prepares models from Hugging Face, and serves them over drop-in **OpenAI** and **Anthropic** APIs — all managed from
a single terminal UI and live web console.

```bash
xeway                                    # launch the terminal UI (press `n` to set up a model)
# or from the CLI:
xeway get qwen4-35b-autoround-native MXFP4
xeway start xeway-qwen4-35b-a3b-autoround-native
```

Version **2.0.0** · Linux · **Intel Arc only** (Battlemage & Alchemist) ·
[Models & Benchmarks](MODELS.md) · [Changelog](CHANGELOG.md) · [Docs Index](docs/README.md)

---

## Why XeWay

- **Quality over speed — by default.** Anything that trades answer quality or numerical accuracy for speed or memory is
  **opt-in and never enabled by default**. Every speed/quality trade-off is explicitly labeled in the setup wizard and
  Review screen (`same answers`, `same quality`, or `less accurate`, with `↔ / ⚡` markers) so you always know when
  you are giving up quality for speed. Default speedups — speculative decoding, VRAM/RAM expert tiering, shared-pass
  overlap, batched sampling, and multi-GPU execution — speed up inference without silently degrading output quality.
- **XeWay Native packs (GGUF-free) + GGUF support.** Run Intel AutoRound native packs (**MXFP4** default, plus opt-in
  sensitivity-ranked mixed **INT3** and **INT2** tiers) directly on Intel Arc — no GGUF conversion required — alongside
  full support for GGUF quants from Unsloth, AtomicChat, AngelSlim, UkisAI, and more.
- **Big MoE models on desktop & workstation Arc cards.** Models from 6 GB up to 500+ GB run smoothly by caching hot
  experts in VRAM and streaming cold experts from RAM or local NVMe while the GPU stays busy.
- **Scales across 1 to 8 Intel Arc GPUs.** Run one model per card, replicate across cards, split layers across cards,
  dedicate a helper card for expert cache, or run **tensor parallel (`2..8` GPUs)** with XeWay's `HostRing` and
  optional `oneCCL 2022.3` collectives.
- **Fast decode & long context.** Speculative decoding (MTP, DFlash2, DFly2.1), INT8 KV cache (`--kv int8`), shared
  prefill/decode overlap, batched multi-chat sampling, and 128K–1M context with RAM and disk conversation caching.
- **Drop-in OpenAI & Anthropic APIs.** Supports `/v1/chat/completions`, `/v1/responses`, `/v1/completions`,
  `/v1/messages`, tool calling, strict JSON Schema, vision (images & video), image generation
  (`/v1/images/generations`), and a single-port multi-model router (`:32123`).
- **Modern Textual TUI & Neural Atlas Web Console.** A keyboard- and mouse-driven Textual TUI (`xeway`) with an
  11-step setup wizard (Presets & Custom context/concurrency tabs, live VRAM/RAM fit check, and explicit trade-off
  badges) configures and monitors your rig, while each server hosts a read-only **Hybrid Sidebar Workspace + Neural
  Atlas** web console with an Expert Observatory, full-canvas **Atlas Focus** mode (`F`), and per-card telemetry.

---

## Quick Model Picks

XeWay's catalog includes **6 model families** (25 catalog entries: 6 XeWay Native + 19 GGUF). Every quant is sized
for *your* cards and RAM inside `xeway` or `xeway sizes <family>`.

| Model Family | Highlights | Typical Setup (32 GB Arc Pro B70 ref.) | Measured Decode (1 chat, MTP/draft) | Details |
| --- | --- | --- | --- | --- |
| **[Qwen4-35B-A3B](MODELS.md#qwen4-35b-a3b)** | Best single-card all-rounder; vision, video, tools, 1M ctx | 1× 32 GB card (or 12–16 GB + RAM) | **156 tok/s** (XeWay Native MXFP4) · ~125–210 tok/s (GGUF / TP2) | [XeWay Native](MODELS.md#qwen4-35b-a3b-xeway-native-autoround-local) · [GGUF](MODELS.md#qwen4-35b-a3b) |
| **[Qwen3.8 Flash-Next](MODELS.md#qwen38-flash-next)** | 512-expert flagship MoE; vision, video, tools, 256K ctx | 1–2× 32 GB cards + 48–64 GB RAM | **71–97 tok/s** (GGUF) · **38 tok/s** 1-card (Native) | [XeWay Native](MODELS.md#qwen38-flash-next-xeway-native-autoround-int4int3int2-staged) · [GGUF](MODELS.md#qwen38-flash-next) |
| **[NemoChonk Nano](MODELS.md#nemochonk-nano)** | Mistral 5 Nano 95B (7B active); Pixtral vision, 1–16 slots, 128K ctx | 2× 32 GB cards (or `NC_SPILL=1` lower VRAM) | **78–93 tok/s** (Native / GGUF) | [NemoChonk](MODELS.md#nemochonk-nano) |
| **[Hy4.1-Flash](MODELS.md#hy41-flash-angelslim)** | 220B (12B active) MoE; Engram table, 128K verified, image gen | 1–3+× 32 GB cards + 64–96 GB RAM | **23–26 tok/s** (3× B70 `Q8e5` MTP; up to 43 warm) | [Hy4.1-Flash](MODELS.md#hy41-flash-angelslim) |
| **[DeepSeek-V4.1-Flash-1214](MODELS.md#deepseek-v41-flash-1214)** | 748B (16B active) MoE; native Vision, DSpark, DSML tools, 1M ctx | 1–N× 32 GB cards + 96 GB RAM + NVMe | **3.65–3.85 tok/s** (3× B70 NVMe, Native MXFP4/INT2; DSpark 78–97% acc) | [DeepSeek-V4.1](MODELS.md#deepseek-v41-flash-1214) |
| **[Muse Glimmer 1.5](MODELS.md#muse-glimmer-15-experimental)** | 30B multimodal; native vision, video, ATEM tools, DFlash2, 128K ctx | 1–2× 32 GB cards | **48–57 tok/s** (XeWay Native DFlash2) · **36–48 tok/s** (GGUF DFlash2) | [XeWay Native](MODELS.md#muse-glimmer-15-30b-xeway-native-autoround-playbook-aligned) · [GGUF](MODELS.md#muse-glimmer-15-30b-unsloth-ud) |

> **Note on hardware sizes:** Smaller Intel Arc cards (Arc B580 12 GB, B570 10 GB, A770 16 GB, A750 8 GB, B60 24 GB)
> work too — experts that exceed VRAM stay in RAM or NVMe. Keep model packs and tables on **local NVMe/SSD** (never
> CIFS/SMB/NFS). See [MODELS.md](MODELS.md) for every quant size, qualification status, and full benchmark tables.

---

## Screenshots

**Textual Terminal UI — Dashboard & Catalog.** Monitor live servers, slot activity, cache reuse, and per-card Intel
Arc load, VRAM, clocks, temperatures, and PCIe link status from a TUI-native sidebar layout (`1`–`6`, mouse, or
`Ctrl+P` Command Palette). Browse `Families › Models › Quants` with instant search (`/`) and live fit badges calculated
for your machine.

| Dashboard (`1`) | Model Catalog (`3`) |
| --- | --- |
| ![Textual TUI Dashboard showing running models, router status, and 3x Arc Pro B70 telemetry](docs/screenshots/tui-running.png) | ![Textual TUI Model Catalog showing Families, Models, Quants, search filter, and live fit badges](docs/screenshots/tui-models.png) |

**11-Step Guided Setup Wizard (`n`).** Choose multi-card placement (`C` cycles card combinations), configure context
length and concurrent chats via **Presets** or the **Custom** tab with a live VRAM/RAM fit gauge, review accuracy
trade-offs (`↔` / `⚡`), and jump straight to any step from the Review panel before downloading or restarting.

| Card Layouts (Step 4) | Parameters & Custom Fit (Step 5) | Review & Trade-Offs (Step 10) |
| --- | --- | --- |
| ![Setup wizard Cards step with clickable step rail, multi-card split options, and live VRAM gauge](docs/screenshots/tui-setup-cards.png) | ![Setup wizard Parameters step with Presets and Custom tabs, KV cache accuracy label, and live VRAM gauge](docs/screenshots/tui-setup-fit.png) | ![Setup wizard Review panel highlighting trade-off badges before applying settings](docs/screenshots/tui-setup-review.png) |

**Live Web Console — Hybrid Sidebar Workspace & Neural Atlas.** Every server hosts a read-only web console
(`http://127.0.0.1:<port>/`, or `:32123` via the router) pairing a TUI-aligned left sidebar and pinned rig summary
with the **Expert Observatory** (per-column activity ribbons, layer ticks, click-to-lock cell inspector, and a
persisted `Flash: On/Off` toggle). Press **`F`** for full-canvas **Atlas Focus** mode with slide-up inspect drawers.

| Workspace Overview (`1`) | Atlas Focus Mode (`F`) | Hardware Telemetry (`4`) |
| --- | --- | --- |
| ![Web console Hybrid Sidebar Workspace with KPI cards, Expert Observatory, and pinned rig summary](docs/screenshots/web-overview.png) | ![Web console full-canvas Atlas Focus mode showing expanded Expert Observatory and bottom dock](docs/screenshots/web-atlas-focus.png) | ![Web console Hardware tab showing per-card Arc Pro B70 telemetry, power sparklines, and host stats](docs/screenshots/web-hardware.png) |

---

## Requirements

| Component | Requirement |
| --- | --- |
| **GPU** | **Intel Arc only** — Alchemist (Arc A-series: A380, A750, A770, …) or Battlemage (Arc B-series: B570, B580, Arc Pro B60, Arc Pro B70). Scales across 1–8 cards and entry-to-32 GB VRAM classes. |
| **CPU** | x86-64 with AVX2 |
| **RAM** | 16–32 GB for single-card models (Qwen4-35B-A3B, Glimmer 1.5); 48–64 GB for Qwen3.8 Flash-Next; 96 GB+ for Hy4.1-Flash, DeepSeek-V4.1, or running multiple models at once |
| **Storage** | ~10 GB for XeWay & compiler + model files (6–500+ GB; **local NVMe/SSD recommended**) |
| **OS & Drivers** | Linux with glibc 2.38+ (Ubuntu 24.04+, Fedora 40+), `xe` or `i915` kernel driver, Intel Level Zero compute runtime, Python 3.10+ |
| **Optional** | `ffmpeg` (video input), Intel oneCCL 2022.3 (optional multi-GPU collective backend), Docker ([monitoring stack](#monitoring)) |

**Intel-only support:** XeWay supports Intel Arc Alchemist and Battlemage on Linux only. **NVIDIA and AMD GPUs are out
of scope.** See the [Intel-only support contract](docs/INTEL_SUPPORT_CONTRACT.md) for the hardware matrix, artifact
tiers, and local-storage benchmark rules.

---

## Install

### Option A — Packaged Installer (Fastest)

Download the latest release package from GitHub Releases (`.run`, `.deb`, or `.rpm`):

```bash
# Universal Linux installer (.run)
sh xeway-2.0.0-linux-x86_64.run --check   # verify drivers and permissions first
sh xeway-2.0.0-linux-x86_64.run           # installs binaries, .tui-venv, and `xeway`

# Or Debian/Ubuntu (.deb) / Fedora/RHEL (.rpm)
sudo apt install ./xeway_2.0.0-1_amd64.deb
sudo dnf install ./xeway-2.0.0-1.x86_64.rpm
```

### Option B — Build from Source

```bash
git clone https://github.com/WelcomeToTheWeb/XeWay.git
cd XeWay
./install.sh --check      # checks drivers, render group, and build tools (changes nothing)
./install.sh --deps       # installs missing system packages via apt/dnf (optional)
./install.sh              # builds DPC++, engines, .tui-venv, and links ~/.local/bin/xeway
```

On Ubuntu, the typical system prerequisites are:

```bash
sudo apt install libze1 libze-intel-gpu1 intel-opencl-icd build-essential git curl rsync lld libzstd-dev python3-venv
sudo usermod -aG render $USER    # log out and back in for GPU access
```

What `./install.sh` builds (once):
1. **DPC++ compiler** (`intel/llvm` 7.2.1 with XeWay patches, including the UR Level Zero v2 deadlock fix) into
   `engine/.tools/` (15–40 min, ~3.5 GB). Reuse an existing build with `--intel-llvm /path/to/install`.
2. **Engine geometries** into `release/xeway-2.0.0/`: `engine/` (Flash-Next & plain-path models + TP2) and
   `engine-qwen4_35b_a3b/` (Qwen4-35B-A3B + TP2). Pass `--only flash_next` or `--only qwen4_35b_a3b` to build one.
3. **Python environments** (`release/xeway-2.0.0/.venv` for the server, `.tui-venv` for the Textual UI) and a symlink
   at `~/.local/bin/xeway`.

To uninstall a source checkout: `./install.sh --uninstall` and delete the folder (downloaded models remain in
`~/.local/share/xestrata/`).

---

## Quick Start

### Terminal UI (`xeway`)

Run `xeway` to open the Textual terminal UI. Use keys `1`–`6`, the mouse, or `Ctrl+P` (Command Palette) to jump
anywhere:

| Key / Section | What you can do |
| --- | --- |
| **`1` Dashboard** | Live server table, decode/prefill speeds, active slots, cache reuse, and 1–8 Intel Arc XPU telemetry grid (`s` stop, `r` restart, `e` settings, `l` logs, `o` router) |
| **`2` Installed** | Manage downloaded models & native packs (`Enter` start, `s` stop, `e` settings, `p` save preset, `u` update, `c` check Hub, `x` remove) |
| **`3` Catalog** | Searchable (`/`) Families › Models › Quants browser with live fit badges (`✓ fits`, `~ RAM`, `✗ too big`) (`Enter` setup, `i` install, `r` refresh) |
| **`4` Presets** | Launch, edit, or delete saved model + layout + parameter presets |
| **`5` Bench** | Run quick A/B benchmarks on a model and compare tok/s and TTFT across settings |
| **`6` Logs** | Inspect session activity and live server/engine logs |

Global keys: **`n`** 11-step setup wizard (with clickable step rail, **Presets** & **Custom** context/concurrency tabs,
live VRAM/RAM gauge, and Review trade-off badges) · **`U`** check/install XeWay updates · **`Ctrl+P`** command palette ·
**`?`** help · **`q`** quit (running servers keep serving in the background).

### Command Line

```bash
xeway families                                     # list model families
xeway sizes qwen4                                  # show quants/tiers and what fits here
xeway get qwen4-35b-autoround-native MXFP4         # download/prepare XeWay Native pack + write config
xeway list                                         # list configured models
xeway start xeway-qwen4-35b-a3b-autoround-native   # start server and wait until ready
xeway status                                       # show running servers and GPU health
```

---

## Using the APIs & Router

New servers bind to `127.0.0.1` by default (see [Settings & Multi-GPU Layouts](#settings--multi-gpu-layouts) to expose to your LAN with an API key). Every
server speaks both **OpenAI** (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/images/generations`)
and **Anthropic** (`/v1/messages`) APIs.

**curl**

```bash
curl http://127.0.0.1:32124/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "xeway-qwen4-35b-a3b-autoround-native",
       "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}]}'
```

**Python (OpenAI SDK)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:32124/v1", api_key="none")
reply = client.chat.completions.create(
    model="xeway-qwen4-35b-a3b-autoround-native",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

### Multi-Model Router (`:32123`)

Run multiple models behind a single OpenAI/Anthropic endpoint:

```bash
xeway router on                        # listen on 127.0.0.1:32123 (add `network` for LAN)
xeway router off                       # stop the router
```

Requests are routed by the `"model"` field (model ID, alias, or display name), `GET /v1/models` lists every running
model, and the web console adds a model switcher. Unknown model names fall back to the default model.

---

## Everyday Commands

| Command | Description |
| --- | --- |
| `xeway` | Launch the Textual terminal UI |
| `xeway status` | Show running servers, active requests, RAM, and every Intel Arc GPU |
| `xeway start ID` / `xeway stop [ID]` | Start one model / stop one (or all servers when `ID` is omitted) |
| `xeway log [ID] [N]` | Show the last `N` lines of a server's log |
| `xeway router [on \| off]` | Toggle the single-port multi-model router (`:32123`) |
| `xeway xpu` | Per-GPU load, VRAM, temperature, power, clock, PCIe link, and owner |
| `xeway recommend [ID]` | Suggest context length and parallel chat counts for your VRAM/RAM |
| `xeway families` / `xeway sizes FAMILY` | Inspect catalog families and sizes/tiers with fit checks |
| `xeway get FAMILY SIZE` | Download, verify, prepare, and configure a model |
| `xeway presets` / `xeway preset start NAME` | List or launch saved setups |
| `xeway rm ID [--files]` | Delete a model's config (and downloaded weights with `--files`) |
| `xeway version [--check]` / `xeway self-update` | Check version or upgrade XeWay from GitHub Releases |

---

## Settings & Multi-GPU Layouts

Edit any model with `xeway set` (or press `e` in the TUI) and restart the server for changes to take effect:

```bash
xeway set ID context 128k           # context tokens per chat
xeway set ID concurrency 4          # parallel chats served concurrently
xeway set ID gpus 2                 # number of Intel Arc cards (1..N)
xeway set ID layout split:20        # one | replicas | split[:L1[,L2..]] | tensor | helper[:MiB]
xeway set ID cards xe0,xe2          # pin specific cards (first card holds the first layers)
xeway set ID kv int8                # KV cache format: int8 | fp16 | q4_0 | k8v4
xeway set ID shared on              # overlap long prompt prefill with active decode on layer splits
xeway set ID vision images          # off | images | video
xeway set ID images on Q8_0         # enable Qwen-Image-2.1-Turbo image generation beside chat
xeway set ID port 32125             # server port (each running model needs a unique port)
xeway set ID apikey on              # generate & require an API key before opening to LAN
xeway set ID access network         # local (127.0.0.1) | network (0.0.0.0)
xeway set ID alias my-model         # add a friendly model name for clients & the router
xeway set ID flags "--prefill 2048" # pass custom engine flags (`-` clears them)
xeway set ID compiler 2.41.16       # pin an installed Intel IGC compiler version
```

**Multi-GPU layouts:**
- **`split`** — Splits transformer layers across `2..N` cards (`split:16,32` for 3 cards; omit points for auto split).
  Turn on `shared on` to overlap incoming long prompts with decoding chats.
- **`replicas`** — Runs one full copy of the model per card behind one server for higher multi-chat throughput.
- **`helper`** — Uses a second card to expand VRAM expert caching for a model running on the primary card.
- **`tensor`** — Splits every projection across cards (`2..8` GPUs supported in the engine via `HostRing` + optional
  `oneCCL 2022.3`; `TP2` is built into every release and hardware-qualified on Qwen4-35B-A3B and Qwen3.8-Flash-Next;
  `TP4`/`TP8` geometries and N-stage CLI `--tp-shards` / multi-peer `--tp-pack` are wired in the engine).

> Always turn on `xeway set ID apikey on` before switching `access` to `network`. Clients authenticate with
> `Authorization: Bearer <key>` or `x-api-key`.

---

## Architecture & Folder Layout

```text
  ┌──────────────┐   start / stop / settings   ┌──────────────────────────────────────────┐
  │    xeway     │ ──────────────────────────▶ │ serve/server.py  (one process per model) │
  │ Textual TUI  │                             │  OpenAI + Anthropic APIs, Web Console,   │
  │   and CLI    │ ◀── status, logs, GPU stats │  slot scheduler & conversation cache     │
  └──────┬───────┘                             └──────┬──────────────┬──────────────┬─────┘
         │ download + verify + prepare                │              │              │
         ▼                                            ▼              ▼              ▼
  HF Native Pack / GGUF                       xestrata-engine  xestrata-vision  xestrata-image
  (SHA-256 verified)                          (Intel Arc SYCL) (image + video)  (image gen)
```

| Path | Purpose |
| --- | --- |
| `xeway`, `xeway_router.py` | Control CLI and multi-model HTTP router |
| `xeway_tui/` | Textual terminal UI (`app.py`, `model.py`, `theme.py`, `styles.tcss`, `screens/`, `widgets/`) |
| `engine/` | Intel-only SYCL engine source (XeStrata + XeMaya + XeWay native/oneAPI 2026.3 work) |
| `engine/serve/web/` | Read-only Hybrid Sidebar Workspace + Neural Atlas Web Console (`index.html`, `console.js`, `console.css`, 9 locales) |
| `tools/` | Native pack converters (`autoround_qwen4_native.py`, `nemochonk_native.py`, `hy41flash_native.py`, `deepseek41_native.py`, `glimmer_native.py`), tier plans, and `make_release.sh` |
| `templates/` | Built-in launch config templates per model family |
| `packaging/`, `install.sh` | `.run`, `.deb`, `.rpm` builders and source installer |
| `docs/` | Contracts, quantization playbook, native format specs, and qualification records ([Docs Index](docs/README.md)) |
| `tests/` | Headless unit tests (`python3 -m unittest discover -s tests`) |
| `configs/`, `presets/`, `build/`, `release/` | Local user configs, builds, and frozen releases (not tracked in git) |

Models and packs are stored in `~/.local/share/xestrata/`. Logs and learned expert profiles live in
`~/.local/state/xeway/`. Each model config pins a frozen `release/xeway-<version>/` directory so rebuilding never breaks
a running server.

---

## Monitoring

Every server hosts a read-only **Web Console** at `http://127.0.0.1:<port>/` (or `http://<host>:32123/` via the router,
with a live model switcher) using a **Hybrid Sidebar Workspace + Neural Atlas** layout:

- **Sidebar Workspace (`1`–`7`):** TUI-aligned left navigation (`Overview`, `Requests`, `Slots`, `Hardware`, `Totals`,
  `Log`, `About`) with a pinned rig summary (`VRAM`, `RAM`, power, CPU) and top-bar live telemetry chips (`Prompt`,
  `Decode`, `Slots`, `Power`).
- **Expert Observatory:** Live per-card (`1..8` Intel Arc GPUs) expert usage heat maps with per-column activity
  ribbons, layer axis ticks, `Cold` / `Hot` / `Live burst` legend, click-to-lock cell inspector, and a persisted
  **`Flash: On/Off`** accessibility toggle.
- **Atlas Focus Mode (`F`):** Press `F` (or click **Atlas Focus**) to expand the Expert Observatory full-canvas, with
  a bottom dock and slide-up inspect drawers for `Requests`, `Slots`, `Hardware`, `Totals`, `Log`, and `About`.
- **Themes, Languages & Security:** Dark/light themes and 9 built-in locales (`de`, `en`, `es`, `fr`, `ja`, `ko`, `pt`,
  `ru`, `zh`). The console is strictly read-only; if an API key is configured, it prompts for it in-browser, and
  setting `"api_monitor": false` in a model's config disables prompt recording.

For Prometheus metrics and Grafana dashboards, install Intel's optional monitoring stack (Docker + Compose required):

```bash
./install.sh --monitoring
```

This starts XPU Manager's exporter (`http://127.0.0.1:9471/metrics`), Prometheus, and Grafana (`http://localhost:3000`).
XeWay and the Web Console detect the exporter automatically. Stop it with `cd monitoring && docker compose down`.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| No GPU detected or `Permission denied` on `/dev/dri` | Run `sudo usermod -aG render $USER`, then log out and back in. |
| `install.sh` stops during the compiler build | Ensure `lld`, `libzstd-dev`, and ~3.5 GB free disk space are available, then re-run `./install.sh` (resumes automatically). |
| `xeway start` refuses due to RAM/VRAM | Run `xeway recommend ID` and reduce context length or parallel chats, or stop another running model. |
| First few answers are slower than expected | The expert cache is warming up and learning from traffic; rankings are saved automatically for faster restarts. |
| Empty `content` with full `reasoning_content` | Thinking models need a higher `max_tokens` or `"reasoning_effort": "low"`. |
| Inspecting crashes or hangs | Check `xeway log ID 200` and `~/.local/state/xeway/ID.engine.log`. On Intel oneAPI 2026.3+ runtimes, `SYCL_LAUNCH_BLOCKING=1 XESTRATA_TRACE=1` isolates faulting kernels. |

**Linux kernel note:** Ubuntu's `7.0.0-40`+ kernels have a known `xe` driver shared-virtual-memory regression (XeWay
warns at startup). Ubuntu `7.0.0-38`, mainline `7.4`+, or Fedora 44+ are unaffected.

---

## Documentation

- **[MODELS.md](MODELS.md)** — Complete catalog, quant/tier sizes, fit tables, and reference benchmarks
- **[CHANGELOG.md](CHANGELOG.md)** — Version history and 2.0.0 release highlights
- **[docs/README.md](docs/README.md)** — Full index of architecture specs, native formats, quantization playbook, and
  per-model qualification records
- **[docs/INTEL_SUPPORT_CONTRACT.md](docs/INTEL_SUPPORT_CONTRACT.md)** — Hardware matrix, artifact tiers, and
  benchmarking rules

---

## Credits & Licenses

- **XeWay** (`xeway`, `xeway_tui/`, `install.sh`, `tools/`, `templates/`, `packaging/`, docs): **MIT License**
  ([LICENSE](LICENSE)).
- **Engine** (`engine/`): based on [XeStrata](https://github.com/MistVVK/XeStrata), Strata, and
  [XeMaya](https://github.com/Jumbomuffin777/XeMaya), with code from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).
  Distributed under **LGPL-3.0-or-later** ([engine/COPYING.LESSER](engine/COPYING.LESSER),
  [engine/COPYING](engine/COPYING), [engine/NOTICE](engine/NOTICE)). Third-party dependencies keep their own licenses
  (`engine/third_party/`, `engine/LICENSES/`).
- **Models:** Subject to each model author's license on Hugging Face (`xeway families` displays licenses where known).
