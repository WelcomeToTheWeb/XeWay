<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/xeway-logo-transparent.png">
  <img src="docs/images/xeway-logo.png" alt="XeWay logo" width="480">
</picture></p>

# XeWay

**Run large open-weight AI models on your own Intel Arc GPUs.** XeWay builds a fast inference engine for Intel
Arc, downloads and prepares models from Hugging Face, and runs them as a local server that speaks the OpenAI and
Anthropic APIs. You manage everything from one terminal app.

```text
$ xeway start xeway-qwen4-35b-a3b-ud-iq3-xxs
$ curl http://127.0.0.1:32124/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello!"}]}'
```

Version **2.0.0** · Linux · Intel Arc only (Battlemage and Alchemist) · [model list and benchmarks](MODELS.md) · [changelog](CHANGELOG.md)

---

## What you get

- **Big models on desktop GPUs.** Mixture-of-experts models from 6 GB up to 94 GB: the experts that don't fit in VRAM
  sit in RAM, and the most used ones are cached on the card. Example: Qwen3.8 Flash-Next (an 84 GB model) decodes at
  about 75 tok/s on a single 32 GB Arc Pro B70.
- **Intel-native quantization.** XeWay Native carries the GGUF-free AutoRound packs for **Qwen4-35B-A3B** (AutoRound
  W4A16 INT4: higher fixed quality than UD-Q4_K_XL, 21/24 vs 19/24, at throughput parity; INT3/INT2 staged privately)
  and **Qwen3.8-Flash-Next** (one **XeWay Native** model entry with INT4/INT3/INT2, built from Intel's own AutoRound
  checkpoint; one-card measured: basic 5/5, quality 19/24 vs matched Unsloth UD-Q4_K_XL 20/24, decode 38.2/40.9 vs
  29.6/30.5 tok/s c=1/c=2). Keep the packs on local NVMe/SSD; the TUI/`xeway get` downloads the staged private packs
  prebuilt (private Hub token). See [MODELS.md](MODELS.md#qwen4-35b-a3b-w4a16-autoround-intel-local) and
  [MODELS.md](MODELS.md#qwen38-flash-next-xeway-native-autoround-int4int3int2-staged).
- **Fast decoding.** Speculative decoding with each model's MTP draft layer: about 125 tok/s on Qwen4-35B-A3B on one
  card.
- **Drop-in APIs.** OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`), Anthropic (`/v1/messages`),
  tool calls, JSON schema output, pictures and video input, and image generation (`/v1/images/generations`).
- **One or more cards.** Split one model across cards, run a copy per card, or run a different model on each card,
  each on its own port.
- **A terminal UI.** Pick a model, a size, a context length and a number of parallel chats. XeWay checks what fits,
  then downloads, verifies, prepares and starts it. A Review step shows every setting in one panel, with speed/quality
  trade-offs marked. Live GPU load, VRAM, temperatures and power are shown too.
- **A web console.** Each server has a read-only page of its own: a live board of the request's path through the cards, speed, where the experts live, requests, hardware and log.

## Screenshots

Taken on the reference machine: two Arc Pro B70 cards running Qwen4-35B-A3B UD-Q4_K_XL, with its layers split
across both cards.

**Terminal UI: Running.** Each server's live speed, slots and prompt-cache reuse. Below it, each card: load, VRAM,
power, clocks, history, and which model is on it. The PCIe link is shown too, and is flagged when a card runs below
its rated link (xe1 here sits in an x4 slot).

![The terminal UI's Running section: one model answering two chats at 117 tok/s on two cards](docs/screenshots/tui-running.png)

**Terminal UI: Models.** The catalog as Families › Models › Quants, with sizes from Hugging Face. Model names drop the
family prefix, leaving the maker or fine-tune. Each quant gets a fit badge worked out for this machine's cards and RAM,
and the panel below spells the fit out ("fits on 1 card, all in VRAM: 256K context x 1 chat") along with what the model
can do.

![The Models section: Qwen4-35B-A3B quants with download sizes and fit badges](docs/screenshots/tui-models.png)

**Setup.** `n` walks through a new model. You pick where it runs: one card, a copy on each card, one engine with the
layers split across cards, one card plus a helper card for extra expert cache, or tensor parallel. Then context,
parallel chats and KV cache, with the VRAM the KV will take and whether everything still fits, before anything
downloads. A Review step lists every setting in one panel, with speed/quality trade-offs marked.

| Where it runs | What fits | Review |
| --- | --- | --- |
| ![Setup step 4: card layouts, tensor parallel among them](docs/screenshots/tui-setup-cards.png) | ![Setup step 5: context, chats and the fit check](docs/screenshots/tui-setup-fit.png) | ![Setup step 10: every setting in one panel, speed/quality trade-offs marked](docs/screenshots/tui-setup-review.png) |

**Web console.** The way a request takes through the machine: the prompt comes in on the left, goes through each card and
leaves as the answer on the right, and the traces run while it does. A chip's columns are its layers, filled by where their
experts live (VRAM, RAM, disk; resident experts on black); the lines below it are its PCIe link, one for every four lanes. Under the board is an
overview with a tile for each section: requests, slots, totals, hardware, the engine's log and the versions. A tile opens
its section, as the keys 1 to 7 do. It only shows; settings and benchmarks are in the
terminal UI.

| Overview | Hardware |
| --- | --- |
| ![The web console: a request on its way through two cards, with prompt and decode speed, and the overview](docs/screenshots/web-overview.png) | ![The web console's Hardware tab: each card's load, VRAM, temperature and PCIe link](docs/screenshots/web-hardware.png) |

## Requirements

| | |
| --- | --- |
| **GPU** | An Intel Arc GPU only: Alchemist (Arc A-series, such as A770 / A750 / A380) or Battlemage (Arc B-series, such as Arc Pro B70 / B60, Arc B580 / B570). 32 GB cards run everything in [MODELS.md](MODELS.md); smaller cards run the smaller models, using RAM for experts that do not fit. |
| **CPU** | x86-64 with AVX2 |
| **RAM** | 32 GB for the one-card models (Qwen4-35B-A3B); 48–64 GB for Qwen3.8 Flash-Next; 96 GB for DeepSeek-V4.1-Flash-1214's experts and to run two models at once |
| **Disk** | About 10 GB for XeWay and its compiler, plus the models (6–699 GB each; NVMe recommended) |
| **System** | Linux with glibc 2.38+ (Ubuntu 24.04+, Fedora 40+), the `xe` or `i915` driver, Intel's compute runtime (Level Zero), Python 3.10+ |
| **Optional** | `ffmpeg` (video input); Docker for the vLLM-XPU sidecar and the [monitoring stack](#monitoring) |

**Intel-only support.** XeWay supports Intel Arc Alchemist and Battlemage, from one card to multiple cards and from
small to large VRAM. NVIDIA and AMD GPUs are out of scope. See the
[Intel-only support contract](docs/INTEL_SUPPORT_CONTRACT.md) for the hardware matrix, artifact tiers, and local-storage
benchmark rules. See [MODELS.md](MODELS.md) for exactly what each model needs.

## Install

```bash
git clone https://github.com/WelcomeToTheWeb/XeWay.git
cd XeWay
./install.sh --check      # checks drivers, groups and tools; changes nothing
./install.sh              # builds everything and puts `xeway` on your PATH
```

`install.sh --check` tells you what is missing and the command to install it. `./install.sh --deps` installs the
missing system packages for you (apt or dnf, asks for sudo). On Ubuntu that is typically:

```bash
sudo apt install libze1 libze-intel-gpu1 intel-opencl-icd build-essential git curl rsync lld libzstd-dev python3-venv
sudo usermod -aG render $USER     # then log out and back in
```

The full install takes a while, but only once:

1. **DPC++ compiler** (intel/llvm 7.2.1), built from source into `engine/.tools/`: 15–40 minutes and 3.5 GB.
   If you already have one, pass `--intel-llvm /path/to/install`.
2. **The engines**, into one release, `release/xeway-<version>`: Qwen3.8 Flash-Next's shape in `engine/` (most
   models) and Qwen4-35B-A3B's in `engine-qwen4_35b_a3b/`, each with its tensor-layout engine. 20–40 minutes each
   engine. Use `--only flash_next` or `--only qwen4_35b_a3b` to build just one shape.
3. **A link** from `~/.local/bin/xeway` to this folder's `xeway`.

Everything stays inside the XeWay folder, except that link and your models (`~/.local/share/xestrata/`). To
uninstall, run `./install.sh --uninstall` and delete the folder.

## Your first model

Open the terminal UI:

```bash
xeway
```

Press **n** for a new setup. It walks you through each choice, one step at a time:

1. **Family**: the architecture (Qwen4-35B-A3B, Qwen 3.8 Flash-Next, DeepSeek-V4.1-Flash-1214, Hy4.1-Flash, NemoChonk, Muse Glimmer 1.5 (experimental), Inkling, SenseNova, GLM-5.3-Flash).
2. **Model**: whose build of it (Unsloth, Swift 1.5, AtomicChat, huihui-ai, ISTA-DASLab, ...). Names drop the family prefix, leaving the maker or fine-tune.
3. **Quant**: every size on Hugging Face, each marked **✓ fits**, **~ RAM** (runs, partly from RAM), **✗ too big**,
   or **? artifact bytes only / runtime unmeasured** for your machine.
4. **Cards**: one card, or any fit-supported multi-card count in a *layout*: a layer split (one engine, its layers
   split at a point you choose), a copy of the model on each card (replicas), a helper card that holds more of its
   experts, or tensor parallel.
5. **Parameters**: context length, chats at once, KV cache type, custom engine flags, with a live memory gauge.
6. **Engine options**: the engine's own switches, each labeled with what it costs (same answers, same quality, or less accurate).
7. **Vision**: pictures and video, when the model reads them.
8. **Image gen**: Qwen-Image-2.1-Turbo beside the chat model, when the model supports it.
9. **Access**: this machine only or your local network, the port, and an API key (on or off).
10. **Review**: every setting in one panel. Speed/quality trade-offs are marked (⚡ leans faster, blue leans better); Enter on a row jumps to its step.
11. **Finish**: save it as a preset, start it now, or both.

Steps that don't apply to a model are skipped. Nothing is written until **Finish**: then XeWay downloads the files
(resumable, checked against Hugging Face's SHA-256), prepares them for the engine, writes the config and starts the
server. The first download takes a while; later starts take seconds to a few minutes.

**DeepSeek-V4.1-Flash-1214 is gated behind `BUILDINFO` `deepseek41`** (auto-detected by `tools/make_release.sh`) and
advertises text at up to 1M tokens on one chat; its projector, DSpark draft and multi-chat slots are engine gaps
with tickets, listed in [MODELS.md](MODELS.md#deepseek-v41-flash-1214) and
[docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md](docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md). ISTA-DASLab's builds
keep the Engram table in a file beside the shards and their configs need a release that also lists `deepseek41-engram`
(`--engram-gguf`); that engine change is written but not yet compiled here.

**Muse Glimmer 1.5 is gated behind `BUILDINFO` `glimmer` (and `glimmer-dflash` for DFlash2), emitted automatically by
`tools/make_release.sh`.** On the reference Arc Pro B70 32 GB machine, the frozen release is fully qualified end to end
across text, 19.6K–125.5K needle recall (1,370–1,510 tok/s prefill), cold-restart disk cache restore, GPU/staged-loan
image and paired-frame video, interleaved media, ATEM tool calls, JSON/schema output, DFlash2 speculative decoding
(36–48 tok/s), `parallel=2` batching, and 2-card `--layer-split 26`.
[MODELS.md](MODELS.md#muse-glimmer-15-experimental) lists the exact pinned artifacts, measured numbers, and generated-pack size.

**Hy4.1-Flash (`AngelSlim/Hy4.1-flash-GGUF`, pinned revision `68a67da720ac2fe79f950a713855cbf538ee4915`) is gated
behind `BUILDINFO` `hy4flash` and `hy4flash-mtp`, emitted automatically by `tools/make_release.sh`.** **Q4_K_M** is
fully qualified across the complete capability matrix on frozen release `xeway-1.3.2-hy41` (`engine` SHA-256
`249a4479…17d8`, 555/555 `MANIFEST.sha256` OK) across **1×, 2×, and 3× Intel Arc Pro B70** (dynamic 1..N card scaling,
`Q4_K_M` resident 97.78 GiB excluding the 59.01 GiB streamed Engram table): up to **128K serving context** (exact
needle recall at 2.7K, 32K, 69.5K, and **129.7K** tokens, 770× prefix-cache hit in 0.69 s, >128K HTTP 400 refusal),
**cold-restart `.xsp` disk restore** with MTP (16.4K tokens in 2.11 s vs 51.70 s cold, 24.5× speedup), quantized
**`Q8e5` MTP sidecar drafting** (**22.6–25.7 tok/s** 128-tok decode, up to **42.9 tok/s** warm, 60–62.5% acceptance,
**321–397 tok/s** prefill on 3× B70 with `--resident-experts`; 20–22 tok/s base; 12.4–13.4 tok/s on 2× B70), full
OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages` sync + SSE) APIs,
all four reasoning efforts (`none`/`low`/`high`/`max` + 400), sync/streamed/forced tool calls + results,
`json_object` and strict `json_schema` (with and without thinking), separate **image generation**
(`Qwen-Image-2.1-Turbo` Q8_0 via `xestrata-image`, 21.5 s inference beside Hy4.1-Flash without unloading), normal
`xeway` config/start/status/stop/restart + router (`:32123`) + Web Console (3-card stage board & live 42×512 expert
heat grid), failure injection, and a **24/24 mixed soak** (0 B service swap). Explicit limitations: **Q3_K** passes
the static trunk gate only (unmeasured at runtime); **IQ2_AH** and **IQ2_CH** remain blocked (BF16 ordinary trunk
projections); **SPARK** is blocked as Nvidia DGX Spark-only; raw embedded BF16 NextN stays refused unless converted via
`hy4flash_mtp_q8.py`; vision/video remain blocked (the pinned GGUF repository ships no `mmproj` projector); audio/other
modalities are `N/A`; and `max_par=1`. See [MODELS.md](MODELS.md#hy41-flash-angelslim) and
[docs/HY41FLASH_IMPLEMENTATION.md](docs/HY41FLASH_IMPLEMENTATION.md).

### The terminal UI

| Section | What it shows | Keys |
| --- | --- | --- |
| **1 Running** | each server: state, speed, slots, last request, cache reuse; each card: load, VRAM, power, temperature, clock, PCIe link, history | `s` stop, `r` restart, `e` settings, `l` log, `o` router on/off |
| **2 Presets** | the ways to run a model: settings, cards and layout | `Enter` start, `e` edit, `x` delete |
| **3 Models** | the catalog as columns: Families › Models › Quants, with fit badges and install state | `←→` switch pane, `Enter` set up, `i` install, `r` refresh |
| **4 Installed** | each downloaded model and quant, once | `Enter` start, `s` stop, `e` settings, `p` save preset, `u` update, `c` check Hub, `x` remove |
| **5 Log** | this session's activity and each server's log | `←→` log source, `↑↓` scroll, `G` end |
| **6 Bench** | benchmark a model: pick a test, compare one setting, see tok/s and TTFT | `←→` change, `Space` pick value, `Enter` start, `s` stop |

Everywhere: `1`-`6` jump to a section, `Tab` moves between the sidebar and the content, `n` starts a setup, `U`
checks GitHub Releases and updates XeWay through the normal installer upgrade path, `?` lists every key, `q` quits
(servers keep running). Starting, stopping and removing always ask first. The UI needs at least
80 x 24; it follows `NO_COLOR` and falls back to plain symbols on terminals without UTF-8.

Or do the same from the command line:

```bash
xeway families                              # what XeWay can run
xeway sizes qwen4                           # sizes on Hugging Face, and which fit here
xeway get qwen4-35b-unsloth UD-IQ3_XXS      # download + prepare + write the config
xeway list                                  # your configured models
xeway start xeway-qwen4-35b-a3b-ud-iq3-xxs # start it; waits until it is ready
```

A good first pick with one 32 GB card is **Qwen4-35B-A3B UD-IQ3_XXS** (16 GB, everything on the card, about
125 tok/s). With two cards and 64 GB of RAM, try **Qwen3.8 Flash-Next UD-IQ3_XXS** (Unsloth).

## Using it

Each server prints its address when it is ready (`xeway status` shows it too). New servers listen on this machine
only (`127.0.0.1`); see [Settings](#settings) to open one to your network.

**curl**

```bash
curl http://127.0.0.1:32124/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "xeway-qwen4-35b-a3b-ud-iq3-xxs",
       "messages": [{"role": "user", "content": "Explain mixture-of-experts in two sentences."}]}'
```

**Python (OpenAI SDK)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:32124/v1", api_key="none")
reply = client.chat.completions.create(
    model="xeway-qwen4-35b-a3b-ud-iq3-xxs",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

Any OpenAI- or Anthropic-compatible app works the same way: point its base URL at the server. Open
`http://127.0.0.1:<port>/` in a browser for that server's [console](#monitoring).

**One address for every model.** `xeway router on` (or `o` on the UI's Running screen) puts a router on port 32123
(`xeway router on PORT local|network` picks another). A request goes to the running model its `"model"` field names:
the model's id, one of its aliases, or the name the UI shows. `GET /v1/models` lists every running model, the web
console gets a model picker. The server set to the router's port moves to a port of its own on this machine (1000 higher)
at its next start; servers on other ports keep answering there too. The router holds no key: an API key goes to the
model's server, which checks it as before. A name no running model answers to goes to the default model (the one
picked in the web console or in the UI, else the oldest running), as a lone server would take it; the router's log says so.
The router refuses the web writes of versions before 1.2 (`/config`, `/settings` and the like): settings are changed in the
terminal UI or with `xeway set`. `xeway router off` turns it off.

## Everyday commands

| Command | What it does |
| --- | --- |
| `xeway` | the terminal UI (Running, Presets, Models, Installed, Log, Bench; press `?` for the keys) |
| `xeway status` | what is running, each server's state and every GPU |
| `xeway start ID` / `xeway stop [ID]` | start a model / stop one (or every server, without ID) |
| `xeway log [ID] [N]` | the last N lines of a server's log |
| `xeway router [on \| off]` | one address (port 32123) for every running model, chosen by the request's `model` |
| `xeway xpu` | each Intel GPU: load, VRAM, temperature, power, clock, who uses it |
| `xeway recommend [ID]` | the context and parallel chats your VRAM and RAM allow |
| `xeway families` / `xeway sizes FAMILY` | the model families / the sizes you can download |
| `xeway get FAMILY SIZE` | download, prepare and configure a model |
| `xeway presets` / `xeway preset start NAME` | saved setups (a model plus how it runs) |
| `xeway rm ID [--files]` | remove a model's config (and, with `--files`, its downloaded files) |
| `xeway version [--check]` | the XeWay version, or its version against the latest GitHub release |
| `xeway self-update [--check] [--yes]` | update XeWay itself from the latest GitHub release (normal installer upgrade; per-user `.run`; system installs download the package for the package manager) |

## Settings

Change how a model runs with `xeway set` (or **e** on a model in the UI, which reopens the setup on it). Restart the
model for changes to apply.

On a machine with more than two cards a model can use any number of them: the setup's Cards step offers each count
(free cards first), and the Models list shows the fewest cards that hold a quant all in VRAM, or, when it needs RAM
anyway, the count that leaves the least of it in RAM. A split over N cards takes N-1 split points, the first layer of
each later card (`split:16,32` for three cards; none shares the layers evenly).

**Tensor parallel** (`layout tensor`, Qwen4-35B-A3B on two cards): both cards run every layer, each its half of
every projection, and add their results twice a layer (sent between the cards in bf16); each card scores its half
of the vocabulary. Up to four chats decode faster than on the layer split (tok/s on two B70s: 1 chat about 210
against 175, 2 chats 225 against 120-140, 4 chats 250 against 225); prompts read about half as fast (the cards' link
carries the exchange); pictures and video work as on the split, image generation is off. Conversations are kept
in RAM between turns as on the split, on releases that list `tensor-cache` (a chat's next turn after 27K tokens
starts in 0.3 s instead of 12 s), but not yet on disk across restarts. Chats at once draft on both
cards, but at six chats the split serves more (about 260 against 315 tok/s). On four, six or eight cards the tensor
layout runs a pair on each two cards behind the model's one server, each pair its own chats (as vLLM's data parallel
over tensor-parallel groups); this has not been run on four cards yet. The first switch cuts the
model's file in two (`xeway halves ID`, about as much disk again). A start that fails on it goes back to the layer
split. Qwen3.8-Flash-Next has it too, on releases built with its second engine (the features line lists
`tensor-parallel`): on two B70s with UD-IQ3_XXS one chat decodes at about 97 tok/s against 72 on the split and a 67K prompt
reads at 1,750 tok/s against 2,400; every expert has to fit on the cards, so 128K is one chat at a time.

A model starts from the newest release whose engine is the same as its own, byte for byte (only the server and the web
page are newer); `"release_pin": true` in a config's `xeway` section keeps it on its own release.

```bash
xeway set ID context 128k          # tokens of context per chat
xeway set ID concurrency 4         # chats served at the same time
xeway set ID gpus 2                # run on one card or split across 2 (or more) cards
xeway set ID layout split:20       # one | replicas | split[:LAYER[,LAYER..]] | tensor | helper[:MiB]
xeway set ID compiler 2.41.16      # another installed version of Intel's GPU compiler (default: the system's)
xeway set ID shared on             # a split's shared pass: prompts read while the other chats keep decoding
xeway set ID cards xe0,xe2         # which cards a split or a copy per card uses (the first holds the first layers)
xeway set ID card xe1              # which card a one-card model uses
xeway set ID port 32125            # each running server needs its own port
xeway set ID access network        # listen on every interface (default: local)
xeway set ID alias my-model        # extra names the server answers to
xeway set ID vision images         # off | images | video
xeway set ID apikey on             # make an API key (printed) and require it; off removes it
xeway set ID kv int8               # KV cache type: int8 | fp16 | q4_0 | k8v4 (Qwen families)
xeway set ID flags "--prefill 2048" # custom engine flags; "-" removes them again
xeway set ID images on Q8_0        # add Qwen-Image-2.1-Turbo image generation (off removes it)
xeway image-vram streamed          # image model's VRAM beside the loaded text model: none | streamed | resident,
                                   # for every config with image generation (setup's --image-vram; reads at start)
```

Before opening a server to your network, turn on an API key (`xeway set ID apikey on`, or the setup's Access step).
Clients then send it as `Authorization: Bearer <key>` (or `x-api-key`). The key lives in `configs/ID.json`
(`"api_key"`); presets only remember whether one is required.

A model's full config is `configs/ID.json`: the engine flags (`args`), the server settings, and an `xeway` block
(description, port, network, custom flags, environment knobs). The UI's setup changes the common ones safely.

## How XeWay works

```text
  ┌──────────────┐   start / stop / settings   ┌────────────────────────────────────────────┐
  │    xeway    │ ──────────────────────────▶ │ server  (serve/server.py, one per model)   │
  │ terminal UI  │                             │  OpenAI + Anthropic APIs, web page,         │
  │  and CLI     │ ◀── status, logs, GPU stats │  scheduling of parallel chats               │
  └──────┬───────┘                             └───────┬──────────────┬──────────────┬──────┘
         │ download + prepare                          │              │              │
         ▼                                             ▼              ▼              ▼
  Hugging Face GGUF ──▶ pack + tokenizer      xestrata-engine   xestrata-vision  xestrata-image
  (sha256-checked)      + config JSON         (text, on the     (pictures and    (image
                                              Arc GPU)          video frames)    generation)
```

**xeway** (this folder's `xeway`, one Python file) is the control program. It knows the model families and their
Hugging Face repositories, works out what fits your VRAM and RAM, downloads and prepares models, writes their
configs, and starts and stops servers. It also reads GPU statistics from sysfs, `xpu-smi`, or XPU Manager's
exporter.

**The server** (`serve/server.py` in each release) runs one model. It serves the APIs and the web console, keeps a
conversation cache so a follow-up message doesn't re-read the whole chat, and decides which chat goes next when
several are active, so a short question doesn't wait behind a long prompt.

**The engine** (`xestrata-engine`) does the computing on the GPU. It is a fork of
[XeStrata](https://github.com/MistVVK/XeStrata) (a SYCL port of Strata for Intel GPUs) with
[XeMaya](https://github.com/Jumbomuffin777/XeMaya) merged in and XeWay's own changes on top. The source is in
`engine/`, and `install.sh` compiles it with intel/llvm's DPC++. Some of its key ideas:

- **Expert tiering.** In a mixture-of-experts model only a few experts run for each token. The engine keeps the
  most used experts in VRAM, the rest in RAM (or read from the file), and runs the RAM experts on the CPU while the
  GPU works. Usage is learned from your traffic and saved, so the cache warms up across restarts.
- **Speculative decoding.** A small draft layer (the model's MTP layer) proposes several tokens; the full model
  checks them in one pass. On the reference machine that accepts about 70% of drafts and doubles decode speed.
- **Several cards.** A *layer split* puts the first layers on one card and the rest on the next. *Replicas* run a
  full copy per card behind one server. A *helper card* keeps more of the experts for a model on the first card.
  *One server per card* runs different models side by side. Each is a setting (the setup's Cards step, a preset, or
  `xeway set ID layout`), never a config of its own.
- **Shared pass** (a layer split, from release r14). While a long prompt is read, the other chats keep decoding: their
  tokens' expert work rides in the prompt's own passes over the experts, which read those weights anyway. With
  4096-token prompts arriving under 4 chats (Qwen4-35B-A3B Q8_0 on two B70s) it gives 89 instead of 54-60 tok/s and a
  first token in 1.3 instead of 3.6-4.0 s. Turn it on with `xeway set ID shared on` or on the setup's Parameters step.
- **Batched sampling** (from release r15). When several chats decode together, each picks its next token with the
  fast multi-core sampler and its own settings (r14 and older used a one-core sampler there, ~3 ms per step). Sampled
  chats, 4 at once on Qwen4-35B-A3B Q8_0 split over two B70s: 162-168 instead of 141 tok/s; Flash-Next on two cards,
  2 chats: 74.5 instead of 66 tok/s. Greedy output and single chats are unchanged.
- **Model shapes.** Qwen4-35B-A3B is compiled as its own engine build (its "geometry"). Since 1.1.3 both builds
  live in one release: `engine/` (Qwen3.8 Flash-Next shape, which also runs the plain-path models) and
  `engine-qwen4_35b_a3b/`, sharing the release's libraries, server, tools and venv.

**Releases** (`release/<name>/`) are frozen builds: the engine programs with their libraries, the server, the tools
and a Python venv. A config names the release it runs in its `exe` path, so rebuilding never changes a running
model.

## Folder layout

```text
XeWay/
├── xeway            the control program (CLI; starts the terminal UI)
├── xeway_tui/       the terminal UI (stdlib curses: theme, canvas, state, views, app)
├── xeway_router.py  the router: one address for every running model (xeway router on)
├── tests/            headless tests: the UI, layouts, the router (python3 -m unittest discover -s tests)
├── install.sh        checks the machine, builds the compiler and engine, links xeway
├── VERSION           2.0.0
├── CHANGELOG.md      release history and changes by version
├── LICENSE           MIT (XeWay's own files)
├── MODELS.md         every family, model and quant: sizes, what each needs, benchmarks
├── engine/           engine source (XeStrata + XeMaya + XeWay changes; LGPL-3.0-or-later)
├── templates/        built-in launch settings for new models
├── tools/            make_release.sh (used by install.sh); screenshots/ makes the README's pictures
├── docs/screenshots/ the README's pictures
├── configs/          your models' configs (written by xeway; not in git)
├── presets/          your saved presets (not in git)
├── build/            build folders (made by install.sh; not in git)
├── release/          built engines, one folder a version (made by install.sh; not in git)
└── monitoring/       Intel's monitoring stack (install.sh --monitoring; not in git)
```

Models and packs go to `~/.local/share/xestrata/` (models/, packs/, mtp/). Logs and learned expert profiles go to
`~/.local/state/xeway/`.

## Monitoring

Every server has a read-only console at its address (`http://127.0.0.1:<port>/`, or `http://HOST:32123/` with the router):
- **The board:** prompt reading and decode speed, live or of the last request, and between them the cards the model runs
  on, in the order a request takes them (beside each other in the tensor layout). Each chip shows its layers with their
  experts by where they live: VRAM, RAM or disk; resident experts (kept on the card) show on black. The order is the
  engine's own ranking by use, saved every few minutes.
- **Overview:** a tile for each section below, with the essentials; a click opens the section.
- **Requests:** the recent ones with their speeds and how their time split; open one for its prompt and answer.
- **Slots, Hardware, Totals, Log, About:** what each slot does, each card's load, VRAM, temperature and PCIe link, the
  sums since the start, the engine's log, and the versions.

With an API key set, the console asks for it. Without one, whoever reaches the port can read the recent prompts there
(`"api_monitor": false` in a model's config turns those records off). `/dashboard` and `/api-monitor` lead to its tabs.

`xeway xpu` and the terminal UI's Running section show the same per-card figures. All of this works without anything
extra: the cards are read from sysfs and `xpu-smi`.

For more accurate per-card power, temperatures and engine load, plus Grafana dashboards, add Intel's monitoring
stack ([full-system-monitoring](https://github.com/intel/full-system-monitoring): XPU Manager's exporter,
Prometheus and Grafana, in Docker):

```bash
./install.sh --monitoring
```

It clones the stack into `monitoring/` and starts it with `docker compose up -d`. Everything listens on this machine
only. xeway and the web console pick up the exporter automatically (`http://127.0.0.1:9471/metrics`, or set
`XEWAY_XPUMD`). Grafana is at `http://localhost:3000` (`XEWAY_GRAFANA`), and the UI's `g` key opens it. Stop
the stack with `cd monitoring && docker compose down`. It needs Docker with the Compose plugin, and your user in the
`docker` group.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| No GPU found, or `Permission denied` on `/dev/dri` | Add yourself to the `render` group (`sudo usermod -aG render $USER`), then log out and in. |
| `install.sh` stops at the compiler build | It needs `lld`, `libzstd-dev` and about 3.5 GB free; run it again and it continues where it stopped. |
| `xeway start` refuses: not enough RAM | Lower the context or the number of chats (`xeway recommend ID`), or stop the other server. |
| A model is slow on its first answers | The expert cache is still learning; it is saved, so later starts are fast. |
| An answer is empty but `reasoning_content` is full | Thinking models (Inkling, Qwen) need a larger `max_tokens`, or `reasoning_effort: "low"`. |
| Something else | `xeway log ID 200` shows the server's log; the engine's log is in `~/.local/state/xeway/ID.engine.log`. |

**Kernel note:** Ubuntu's 7.0.0-40 and later kernels have a known bug in the `xe` driver's shared virtual memory.
The engine warns about it at startup. Ubuntu's 7.0.0-38, or Fedora 44 and later, are not affected.

## Credits and licenses

- XeWay's own files (`xeway`, `install.sh`, `tools/`, `templates/`, the documents) are under the
  **MIT License** (`LICENSE`).
- The engine in `engine/` is based on [XeStrata](https://github.com/MistVVK/XeStrata) by MistVVK and contributors,
  Strata by Niko1221 and contributors, and
  [XeMaya](https://github.com/Jumbomuffin777/XeMaya) by Jumbomuffin777 and contributors, with code from
  [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). It is distributed under the
  **LGPL-3.0-or-later** (`engine/COPYING.LESSER`, `engine/COPYING`, `engine/NOTICE`). Third-party code keeps its own
  license (`engine/third_party/`, `engine/LICENSES/`).
- The models are their authors' work under their own licenses: check each model's Hugging Face page.
  `xeway families` shows the license where it is known.
