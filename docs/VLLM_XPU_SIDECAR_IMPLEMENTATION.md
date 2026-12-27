# vLLM-XPU sidecar backend (Phase 2a)

Updated: 2026-12-27. An Intel-first Tier A runtime path under [INTEL_SUPPORT_CONTRACT.md](INTEL_SUPPORT_CONTRACT.md):
safetensors checkpoints (AutoRound W4A16/compressed-tensors, FP8, later Intel formats) served by a stock pinned
vLLM-XPU container, wrapped in ordinary XeWay config/lifecycle/routing/logging.

Status: **Host-side lifecycle, catalog/config generation, routing, logging, storage checks, command validation and
delete/stop cleanup are implemented and covered by tests (`tests/test_sidecar.py`). Real GPU qualification through
the XeWay lifecycle for the AutoRound checkpoint is still open; the earlier standalone vLLM-XPU measurements are
recorded in [AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md](AUTOROUND_QWEN4_W4A16_IMPLEMENTATION.md).**

## Architecture

- **No native engine fork.** `xeway_sidecar.py` (root, stdlib only) is the supervisor XeWay launches as the config's
  server process. It validates the config, removes a stale container of the same name, runs the pinned vLLM-XPU image
  in the foreground, maps `HOST:PORT -> container:8000`, and stops/removes the container on SIGTERM/SIGINT.
- **Pinned runtime.** The image is always `image@sha256:<64 hex>` (no mutable tag-only launch). Current catalog pin:
  `vllm/vllm-openai-xpu@sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03`.
- **Hard command guards.** `--enforce-eager` and `--moe-backend marlin` (CUDA-only) are rejected in both
  `launch_gap` and `xeway_sidecar.build_vllm_command`. The supervisor refuses to start if the digest, checkpoint or
  container runtime is missing.
- **Device mapping.** `vllm.gpus` is a list of Intel PCI addresses. `xeway` maps them to `XEWAY_GPU_INDICES`, the
  supervisor passes `ZE_AFFINITY_MASK`, and Docker/Podman gets `/dev/dri` (and `/dev/dri/by-path` when present),
  video/render groups, `SYS_PTRACE`, `--ipc=host`, shared memory and memory limit. Tensor parallel is `vllm.gpus`
  length > 1; `--tensor-parallel-size` is added unless the config args already set it.
- **Checkpoint and PLE storage.** The checkpoint is mounted read-only at `/model`; vLLM's own tokenizer runs with
  `--trust-remote-code`. The BF16 PLE table stays in the checkpoint shards and reads through
  `--engram-config '{"disk_offload": true}'`. `xeway_sidecar` mounts `~/.cache/huggingface` at `/hf` with
  `HF_HOME=/hf`, `HF_HUB_OFFLINE=1`, and spawn workers. `xeway` checks the checkpoint path with the same network-FS
  rule as GGUF/PLE artifacts and warns on CIFS/SMB/NFS.
- **MTP and graphs.** The catalog config passes
  `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true}'` and never
  `--enforce-eager`, so vLLM's XPU graph path remains enabled.
- **Language-only scope.** The catalog entry passes `--language-model-only`; vision and >32K context are not yet
  qualified for this sidecar route.

## Config shape

A sidecar config is a normal `configs/<id>.json` file with `"backend": "vllm-xpu"` and a `vllm` block (no `exe`
engine binary):

```json
{
  "backend": "vllm-xpu",
  "args": [],
  "parallel": 4,
  "vllm": {
    "runtime": "docker",
    "image": "vllm/vllm-openai-xpu",
    "digest": "sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03",
    "checkpoint": "/path/to/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound",
    "gpus": ["0000:03:00.0", "0000:07:00.0"],
    "max_model_len": 32768,
    "memory_gb": 44,
    "shm_size": "8g",
    "served_model_name": "xeway-qwen4-35b-a3b-autoround-vllm",
    "args": ["--trust-remote-code", "--language-model-only", "--dtype", "bfloat16",
             "--gpu-memory-utilization", "0.92",
             "--engram-config", "{\"disk_offload\": true}",
             "--speculative-config",
             "{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}",
             "--reasoning-parser", "qwen4", "--enable-auto-tool-choice", "--tool-call-parser", "qwen4"]
  },
  "xeway": {"backend": "vllm-xpu", "port": 32124, "network": false,
            "family": "qwen4-35b-autoround-vllm"}
}
```

`xeway_sidecar.build_vllm_command` fills `--served-model-name`, `--tensor-parallel-size`, `--max-num-seqs`,
`--max-model-len`, `--host 0.0.0.0` and `--port 8000` when the config omits them. It never duplicates an explicit flag.

## Lifecycle integration

- **Catalog/config:** `qwen4-35b-autoround-vllm` is a local catalog entry (`local_kind: "checkpoint"`): place or
  symlink the checkpoint under `MODELS_DIR/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/` (requires `config.json` and
  `model.safetensors.index.json`) and run `xeway get qwen4-35b-autoround-vllm W4A16`. It writes the sidecar config,
  choosing two non-busy Intel cards for tensor parallel when available. XeWay performs **no automatic** Hub download;
  restore the checkpoint manually from the pinned private mirror `XeWay/Qwen4-35B-A3B-W4A16-AutoRound` (upstream
  revision `98de0d6…`, 39 files, 65.9 GB, verified byte-identical to upstream; card commit `0df359ab…`, final
  `8eae6e70…`) with `hf download XeWay/Qwen4-35B-A3B-W4A16-AutoRound --local-dir
  ~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`, or use the public upstream repo.
- **Health/status:** `loaded()` treats a vLLM `/v1/models` response with entries lacking XeWay's status block as
  loaded only when `/health` also answers 200. `servers()` recognizes the `xeway_sidecar.py` supervisor, reports
  `backend: vllm-xpu`, the card list and the log; `xeway status` shows the backend. `/v1/status` is not provided by
  vLLM (status falls back to running/ready rather than engine metrics).
- **Start/stop/restart:** `start` runs `launch_gap` before stopping anything, replaces servers on the same cards or
  same id, waits for `loaded`, and reports a failed sidecar with its log path. `stop` TERMs the supervisor, which
  stops and removes the container. `xeway log` shows the supervisor/container output.
- **Router and aliases:** the existing router forwards to the sidecar's OpenAI-compatible port; alias lookup now checks
  the config's `aliases` list as well as `/v1/models` ids, labels and ids. API keys use `VLLM_API_KEY` from the
  config's `api_key`.
- **Settings:** `xeway set`/TUI can update a sidecar config's port, access, aliases, API key, context
  (`max_model_len`), concurrency (`parallel`/`--max-num-seqs`) and GPU list. Native XeWay layer/helper layouts, `--kv`,
  PLE mode and vision settings are refused with a clear message because they are not sidecar capabilities.
- **Memory planning:** `start_plan` uses the sidecar's `memory_gb` for the beside-another-server RAM check and its GPU
  list for card conflicts. It does not run the native GGUF fit estimator.
- **Storage:** `storage_paths`/`storage_warnings` include `vllm.checkpoint`; starting a sidecar whose checkpoint is on
  CIFS/SMB/NFS warns and records the local-storage requirement.

## Catalog entry

`qwen4-35b-autoround-vllm` (`xeway-qwen4-35b-a3b-autoround-vllm`):
- source checkpoint `intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` (revision
  `98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d`, Apache-2.0);
- pinned private XeWay mirror `XeWay/Qwen4-35B-A3B-W4A16-AutoRound` (same revision, 39 checkpoint files, 65.9 GB,
  XeWay model card at commit `0df359ab…`, preserved `UPSTREAM_README.md`; final repo commit `8eae6e70…`);
- local checkpoint directory `intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound` under the model directory;
- stock pinned vLLM-XPU image above; MTP-2, graph mode, PLE disk offload, Qwen4 reasoning/tool parsers;
- language only, 32K tested in the standalone route; no vision or >32K claim.

## Host test coverage

`python3 -m unittest -q tests/test_sidecar.py` covers:
- digest validation and image pinning;
- container command construction (devices, mounts, env, port mapping, generated flags, no duplicates);
- rejection of `--enforce-eager` and `--moe-backend marlin`;
- supervisor execution and stop/remove cleanup with a fake runtime;
- XeWay helpers (`is_sidecar`, `cards_of`, `gpus_of`, `ctx_of`, `par_of`, `layout_of`, storage paths);
- vLLM-style `loaded()` detection;
- `launch_gap` failure messages and `launch()` supervisor environment;
- `start_plan` without a native engine;
- sidecar settings updates and refusals;
- router alias matching;
- catalog checkpoint detection and config generation;
- full `xeway start -> status -> stop` lifecycle against a fake runtime and fake HTTP vLLM server.

## Matched A/B against native XeWay (2026-12-27)

One Arc Pro B70 (`xe0`, `0000:03:00.0`), local NVMe checkpoint, context 32768, MTP enabled (vLLM MTP-2 vs native
`--spec 3` = one target + two drafts), four 512-token writing prompts at c=1 and c=4 (3 repeats each) plus 5.4K
prompt cells.  The sidecar needed `--gpu-memory-utilization 0.92` on one 32 GB card (0.85 failed with no KV cache
memory; 0.92 started with 35,918 KV tokens).  Native AR4:

| Metric | Native AutoRound4 | vLLM-XPU sidecar |
|---|---:|---:|
| Load | 34.03 s | 72.05 s |
| c=1 median tok/s | **145.0** | **96.7** (native +50.0%) |
| c=4 aggregate median tok/s | **237.1** | **242.6** (native −2.3%) |
| c=4 per-chat median tok/s | 64.7 | 72.6 |
| 5.4K prompt cells | 1.54–1.87 s | 4.26–8.88 s |

vLLM's first level repeats (rep 0) include cold graph/JIT time (81.0 tok/s c=1, 79.4 c=4); medians include all three
repeats.  Evidence: `ar4-qual-20261227/{native,vllm}_bench.json`.  Native wins c=1, load and prefill; vLLM is within
run spread at c=4 (better per-chat c=4).  This sidecar remains a fallback/high-concurrency option, not the primary
single-stream path.

## Open qualification items

1. The checkpoint is now copied to local NVMe at
   `~/.local/share/xestrata/models/intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound/` (65,917,522,354 bytes, 39 files; the
   local GGUF model zoo was removed on 2026-12-27 to make room). Run the catalog sidecar config through
   `xeway start/status/stop`, tools 40/40, quality probes, streaming/reasoning/JSON, MTP-2, concurrency and 32K
   context on the real GPU window. A 2026-12-27 `xeway start` attempt with the production server still up was refused
   by the RAM guard (`needs about 44.0 GiB and 18.1 GiB is left`); the matched A/B above ran the supervisor directly
   on `xe0`.
2. ~~Complete a matched XeWay-native-GGUF vs vLLM-XPU-sidecar A/B and record storage/card/context/release identity.~~ **Done 2026-12-27 (native AutoRound4 vs sidecar, one card, 32K, local NVMe, MTP): see table above.**
3. Decide whether the sidecar needs an XeWay-style `/v1/status` adapter or console page; currently language-only
   OpenAI endpoints and router forwarding work, but the native web console/status metrics do not exist on vLLM.
4. Vision and >32K context remain outside this phase; native W4A16/compressed-tensors engine support remains deferred
   until a concrete capability gap justifies it (contract Phase 3).
