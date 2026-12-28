#!/usr/bin/env python3
"""XeWay vLLM-XPU sidecar supervisor: runs a pinned vLLM-XPU container in the foreground, cleaning it up on stop.

Invoked by `xeway launch()` for configs with `"backend": "vllm-xpu"`; not usually run by hand.

    xeway_sidecar.py --config CONFIG.json --port PORT --host HOST

The container maps HOST:PORT to vLLM's HTTP server (port 8000 inside the container). The container command is built
from the config's `vllm` section: a pinned image digest, the read-only checkpoint mount, Intel GPU device nodes, and
explicit vLLM arguments. The supervisor validates the command, removes any stale container of the same name, runs
`docker run --rm` (or podman) with its stdout/stderr inherited by the caller's log file, and stops/removes the
container on SIGTERM/SIGINT. Standard library only; it imports no XeWay modules.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

SIDECAR_BACKEND = "vllm-xpu"
PORT_INSIDE = 8000
FORBIDDEN_VLLM_FLAGS = ("--enforce-eager",)
FORBIDDEN_VLLM_VALUES = {("--moe-backend", "marlin")}
RUNTIME_ENV = "XEWAY_CONTAINER_RUNTIME"


def log(msg: str) -> None:
    print(f"[xeway-sidecar] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def pinned_image(vllm: dict) -> str:
    """image@sha256:<64 hex>: sidecar images must be digest-pinned, not a mutable tag."""
    image = str(vllm.get("image") or "").strip()
    digest = str(vllm.get("digest") or "").strip()
    if not image:
        raise ValueError("vllm.image is required")
    if "@" in image:
        if digest and not image.endswith("@" + digest):
            raise ValueError("vllm.image already names a digest different from vllm.digest")
        _image, _, got = image.partition("@")
        digest = digest or got
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("vllm.digest must be a pinned sha256:<64 hex> digest")
    return image if "@" in image else f"{image}@{digest}"


def container_name(cfg: dict, config_path: Path | str | None = None) -> str:
    base = str(cfg.get("model_name") or (Path(config_path).stem if config_path else "model"))
    name = "xeway-vllm-" + re.sub(r"[^a-zA-Z0-9_.-]+", "-", base).strip("-")
    return name[:63].rstrip("-") or "xeway-vllm"


def affinity_mask(vllm: dict) -> str:
    """ZE_AFFINITY_MASK from vllm.affinity or the GPUs list's indices in XEWAY_GPU_INDICES (set by xeway launch)."""
    if vllm.get("affinity"):
        return str(vllm["affinity"])
    env = os.environ.get("ZE_AFFINITY_MASK")
    if env:
        return env
    idx = os.environ.get("XEWAY_GPU_INDICES")
    if idx:
        return idx
    n = len(vllm.get("gpus") or [])
    return ",".join(str(i) for i in range(n)) if n else "0"


def check_vllm_args(args: list[str]) -> None:
    for a in args:
        if a in FORBIDDEN_VLLM_FLAGS:
            raise ValueError(f"{a} is not allowed in a vLLM-XPU sidecar: it disables graphs and tanks XPU throughput")
    for i, a in enumerate(args[:-1]):
        if (a, str(args[i + 1]).strip().lower()) in FORBIDDEN_VLLM_VALUES:
            raise ValueError(f"{a} {args[i + 1]} is CUDA-only and not allowed on XPU")


def build_vllm_command(cfg: dict, port: int, host: str, config_path: Path | str | None = None,
                       runtime: str | None = None, check_devices: bool = True) -> tuple[list[str], str]:
    """The container command for a `backend: vllm-xpu` config, and the container name."""
    if cfg.get("backend") != SIDECAR_BACKEND:
        raise ValueError(f"not a {SIDECAR_BACKEND} config: backend={cfg.get('backend')!r}")
    v = cfg.get("vllm")
    if not isinstance(v, dict):
        raise ValueError("the config has no vllm section")
    checkpoint = Path(str(v.get("checkpoint") or "")).expanduser()
    if not str(v.get("checkpoint") or "").strip():
        raise ValueError("vllm.checkpoint is required")
    rt = runtime or v.get("runtime") or os.environ.get(RUNTIME_ENV) or "docker"
    image = pinned_image(v)
    args = [str(a) for a in (v.get("args") or [])]
    check_vllm_args(args)
    name = container_name(cfg, config_path)
    cmd = [rt, "run", "--rm", "--name", name]
    cmd += ["--device", "/dev/dri"]
    if check_devices and Path("/dev/dri/by-path").is_dir():
        cmd += ["-v", "/dev/dri/by-path:/dev/dri/by-path"]
    cmd += ["--cap-add", "SYS_PTRACE", "--group-add", "video", "--group-add", "render", "--ipc=host"]
    shm = v.get("shm_size") or "8g"
    mem = v.get("memory") or "44g"
    cmd += ["--shm-size", str(shm), "--memory", str(mem)]
    bind = f"{host}:{int(port)}:{PORT_INSIDE}"
    cmd += ["-p", bind]
    hf = Path(str(v.get("hf_cache") or "~/.cache/huggingface")).expanduser()
    env = {
        "HF_HOME": "/hf",
        "HF_HUB_OFFLINE": "1",
        "TRITON_CACHE_DIR": "/hf/triton-cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "CCL_ZE_IPC_EXCHANGE": "pidfd",
        "CCL_SYCL_ALLREDUCE_ARC": "1",
        "ZE_AFFINITY_MASK": affinity_mask(v),
    }
    env.update({str(k): str(val) for k, val in (v.get("env") or {}).items()})
    for k, val in env.items():
        cmd += ["-e", f"{k}={val}"]
    # an API key is passed by name only: docker reads the value from this process's environment, never the argv
    if os.environ.get("VLLM_API_KEY") and "VLLM_API_KEY" not in env:
        cmd += ["-e", "VLLM_API_KEY"]
    cmd += ["-v", f"{hf}:/hf", "-v", f"{checkpoint}:/model:ro"]
    cmd += [image, "/model"]
    served = v.get("served_model_name") or cfg.get("model_name")
    if "--served-model-name" not in args and served:
        cmd += ["--served-model-name", str(served)]
    if "--tensor-parallel-size" not in args:
        n = len(v.get("gpus") or [])
        if n > 1:
            cmd += ["--tensor-parallel-size", str(n)]
    if "--max-num-seqs" not in args and cfg.get("parallel"):
        cmd += ["--max-num-seqs", str(int(cfg["parallel"]))]
    if "--max-model-len" not in args:
        ctx = v.get("max_model_len") or cfg.get("max_context")
        if ctx:
            cmd += ["--max-model-len", str(int(ctx))]
    cmd += args
    if "--host" not in args:
        cmd += ["--host", "0.0.0.0"]
    if "--port" not in args:
        cmd += ["--port", str(PORT_INSIDE)]
    return cmd, name


def runtime_available(runtime: str) -> bool:
    try:
        subprocess.run([runtime, "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                       check=True)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def remove_container(runtime: str, name: str, say=log) -> None:
    try:
        subprocess.run([runtime, "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass


def stop_container(runtime: str, name: str, say=log) -> None:
    try:
        subprocess.run([runtime, "stop", "-t", "20", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=30)
    except (OSError, subprocess.SubprocessError):
        pass
    remove_container(runtime, name, say)


def run(config_path: Path, port: int, host: str, runtime: str | None = None, max_runtime_s: float | None = None) -> int:
    try:
        cfg = json.loads(Path(config_path).read_text())
    except (OSError, ValueError) as e:
        log(f"cannot read config {config_path}: {e}")
        return 2
    try:
        cmd, name = build_vllm_command(cfg, port, host, config_path, runtime=runtime)
    except ValueError as e:
        log(f"invalid sidecar config: {e}")
        return 2
    rt = runtime or cfg.get("vllm", {}).get("runtime") or os.environ.get(RUNTIME_ENV) or "docker"
    if not runtime_available(rt):
        log(f"container runtime {rt!r} is not available")
        return 2
    cp = Path(str(cfg["vllm"]["checkpoint"])).expanduser()
    if not cp.is_dir():
        log(f"checkpoint directory is missing: {cp}")
        return 2
    hf = Path(str(cfg["vllm"].get("hf_cache") or "~/.cache/huggingface")).expanduser()
    hf.mkdir(parents=True, exist_ok=True)
    remove_container(rt, name)
    log("starting: " + " ".join(cmd))
    proc = subprocess.Popen(cmd)
    stopping = {"flag": False}

    def on_signal(signum, _frame):
        if not stopping["flag"]:
            stopping["flag"] = True
            log(f"signal {signum}: stopping {name}")
            stop_container(rt, name)

    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    t0 = time.monotonic()
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                if not stopping["flag"]:
                    log(f"container command exited with code {rc}")
                    remove_container(rt, name)
                return rc
            if max_runtime_s is not None and time.monotonic() - t0 > max_runtime_s:
                log("runtime limit reached; stopping")
                stop_container(rt, name)
                proc.wait(timeout=30)
                return 0
            if stopping["flag"]:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    stop_container(rt, name)
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                return 0
            time.sleep(0.5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        if proc.poll() is None:
            stop_container(rt, name)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="XeWay vLLM-XPU sidecar supervisor")
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--host", required=True)
    ap.add_argument("--runtime", default=None)
    args = ap.parse_args(argv)
    return run(Path(args.config), args.port, args.host, runtime=args.runtime)


if __name__ == "__main__":
    raise SystemExit(main())
