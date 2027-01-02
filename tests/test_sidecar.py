"""vLLM-XPU sidecar: command validation, XeWay lifecycle, catalog generation and status/health (no GPU, no Docker).
Run: python3 -m unittest -q tests/test_sidecar.py"""
import importlib.machinery
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_sidecar", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_sidecar", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)
sys.path.insert(0, str(ROOT))
import xeway_sidecar as S  # noqa: E402
import xeway_router as R  # noqa: E402

A, B = "0000:03:00.0", "0000:07:00.0"
DIGEST = "sha256:" + "a" * 64


class SidecarConfig:
    def __init__(self, checkpoint="/tmp/model", **vllm):
        self.cfg = {
            "backend": "vllm-xpu", "args": [], "parallel": 4, "model_name": "xeway-vllm-test",
            "gpu_pci": A, "api_key": "secret",
            "vllm": {
                "runtime": "docker", "image": "vllm/vllm-openai-xpu", "digest": DIGEST,
                "checkpoint": checkpoint, "gpus": [A, B], "max_model_len": 32768,
                "memory_gb": 44, "shm_size": "8g", "served_model_name": "xeway-vllm-test",
                "args": ["--trust-remote-code", "--language-model-only", "--dtype", "bfloat16"],
            },
            "log": "/tmp/xeway-vllm-test.engine.log",
            "xeway": {"backend": "vllm-xpu", "port": 32124, "network": False, "family": "qwen4-35b-autoround-vllm"},
        }
        self.cfg["vllm"].update(vllm)


class SidecarCommand(unittest.TestCase):
    def test_pinned_image_requires_digest(self):
        self.assertEqual(S.pinned_image({"image": "vllm/vllm-openai-xpu", "digest": DIGEST}),
                         "vllm/vllm-openai-xpu@" + DIGEST)
        self.assertEqual(S.pinned_image({"image": "vllm/vllm-openai-xpu@" + DIGEST}),
                         "vllm/vllm-openai-xpu@" + DIGEST)
        for bad in ({}, {"image": "x", "digest": "sha256:abc"}, {"image": "x", "digest": "md5:" + "a" * 64}):
            with self.assertRaises(ValueError):
                S.pinned_image(bad)

    def test_command_has_devices_mounts_env_and_generated_flags(self):
        cfg = SidecarConfig().cfg
        cfg["vllm"]["affinity"] = "0,1"
        with mock.patch.object(Path, "is_dir", return_value=False):
            cmd, name = S.build_vllm_command(cfg, 32124, "127.0.0.1", "/cfg/xeway-vllm-test.json",
                                             runtime="docker", check_devices=False)
        self.assertEqual(name, "xeway-vllm-xeway-vllm-test")
        self.assertEqual(cmd[:4], ["docker", "run", "--rm", "--name"])
        self.assertIn("127.0.0.1:32124:8000", cmd)
        self.assertEqual(cmd[cmd.index("-p") + 1], "127.0.0.1:32124:8000")
        self.assertIn(f"vllm/vllm-openai-xpu@{DIGEST}", cmd)
        self.assertEqual(cmd[cmd.index(f"vllm/vllm-openai-xpu@{DIGEST}") + 1], "/model")
        self.assertIn("/tmp/model:/model:ro", cmd)
        self.assertIn("ZE_AFFINITY_MASK=0,1", cmd)
        self.assertIn("CCL_SYCL_ALLREDUCE_ARC=1", cmd)
        self.assertIn("--served-model-name", cmd)
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], "xeway-vllm-test")
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")
        self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "4")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "32768")
        self.assertEqual(cmd[-4:], ["--host", "0.0.0.0", "--port", "8000"])
        self.assertNotIn("--enforce-eager", cmd)

    def test_api_key_is_passed_by_name_not_value(self):
        cfg = SidecarConfig().cfg
        with mock.patch.dict(os.environ, {"VLLM_API_KEY": "secret-token"}):
            cmd, _ = S.build_vllm_command(cfg, 32124, "127.0.0.1", runtime="docker", check_devices=False)
        self.assertIn("VLLM_API_KEY", cmd)
        self.assertNotIn("secret-token", " ".join(cmd))

    def test_forbidden_vllm_flags_are_rejected(self):
        for args in (["--enforce-eager"], ["--moe-backend", "marlin"], ["--moe-backend", "Marlin"]):
            cfg = SidecarConfig(args=args).cfg
            with self.assertRaises(ValueError):
                S.build_vllm_command(cfg, 32124, "127.0.0.1", runtime="docker")

    def test_explicit_args_are_not_duplicated(self):
        cfg = SidecarConfig(args=["--tensor-parallel-size", "1", "--max-num-seqs", "2",
                                  "--max-model-len", "8192", "--served-model-name", "other",
                                  "--host", "127.0.0.1", "--port", "8001"]).cfg
        cmd, _ = S.build_vllm_command(cfg, 32124, "127.0.0.1", runtime="docker", check_devices=False)
        self.assertEqual(cmd.count("--tensor-parallel-size"), 1)
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
        self.assertEqual(cmd.count("--max-num-seqs"), 1)
        self.assertEqual(cmd.count("--max-model-len"), 1)
        self.assertEqual(cmd.count("--served-model-name"), 1)
        self.assertEqual(cmd.count("--host"), 1)
        self.assertEqual(cmd.count("--port"), 1)

    def test_supervisor_runs_and_cleans_a_fake_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ckpt = td / "model"
            ckpt.mkdir()
            # argument order: xeway_sidecar.py --config CFG --port PORT --host HOST --runtime RT
            rt = td / "fake-runtime"
            rt.write_text("#!/bin/sh\n"
                          "echo \"$@\" >> " + str(td / "calls") + "\n"
                          "case \"$1\" in --version) exit 0;; rm) exit 0;; stop) exit 0;; esac\n"
                          "sleep 1\n")
            rt.chmod(0o755)
            cfg = SidecarConfig(checkpoint=str(ckpt)).cfg
            cfgp = td / "xeway-vllm-test.json"
            cfgp.write_text(json.dumps(cfg))
            self.assertEqual(S.run(cfgp, 32124, "127.0.0.1", runtime=str(rt), max_runtime_s=0.2), 0)
            calls = (td / "calls").read_text().splitlines()
            self.assertTrue(any("run --rm --name xeway-vllm-xeway-vllm-test" in c for c in calls))
            self.assertTrue(any("stop -t 20" in c for c in calls))
            self.assertTrue(any("rm -f" in c for c in calls))


class XeWaySidecar(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = SidecarConfig(str(self.root / "model")).cfg
        self.path = self.root / "m.json"
        self.path.write_text(json.dumps(self.cfg))

    def test_helpers_read_sidecar_config(self):
        with mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]):
            self.assertTrue(X.is_sidecar(self.cfg))
            self.assertFalse(X.is_sidecar({"args": []}))
            self.assertEqual(X.cards_of(self.cfg), [A, B])
            self.assertEqual(X.gpus_of(self.cfg), 2)
            self.assertEqual(X.ctx_of(self.cfg), 32768)
            self.assertEqual(X.par_of(self.cfg), 4)
            self.assertEqual(X.layout_of(self.cfg)["layout"], "tensor")
        self.assertIn("vllm.checkpoint", [label for label, _ in X.storage_paths(self.cfg)])

    def test_loaded_accepts_vllm_models_plus_health_only_when_ready(self):
        with mock.patch.object(X, "http_json", side_effect=lambda path, *a, **k:
                               (404, None) if path == "/v1/status" else
                               (200, {"data": [{"id": "m"}]}) if path == "/v1/models" else
                               (200, {"status": "ok"}) if path == "/health" else (0, None)):
            self.assertTrue(X.loaded(1))
        with mock.patch.object(X, "http_json", side_effect=lambda path, *a, **k:
                               (200, {"data": [{"id": "m"}]}) if path == "/v1/models" else (503, None)):
            self.assertFalse(X.loaded(1))
        with mock.patch.object(X, "http_json", side_effect=lambda path, *a, **k:
                               (200, {"data": [{"id": "m", "status": {"value": "loading"}}]}) if path == "/v1/models"
                               else (0, None)):
            self.assertFalse(X.loaded(1))

    def test_launch_gap_checks_runtime_digest_checkpoint_and_arguments(self):
        with mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]), \
                mock.patch.object(X.shutil, "which", lambda name: "/usr/bin/docker"):
            self.assertIn("checkpoint", X.launch_gap({"id": "m", "cfg": self.cfg}))
            (self.root / "model").mkdir()
            self.assertIsNone(X.launch_gap({"id": "m", "cfg": self.cfg}))
            bad = json.loads(json.dumps(self.cfg))
            bad["vllm"]["digest"] = "sha256:bad"
            self.assertIn("digest", X.launch_gap({"id": "m", "cfg": bad}))
            bad = json.loads(json.dumps(self.cfg))
            bad["vllm"]["args"].append("--enforce-eager")
            self.assertIn("--enforce-eager", X.launch_gap({"id": "m", "cfg": bad}))
            with mock.patch.object(X.shutil, "which", lambda name: None):
                self.assertIn("runtime", X.launch_gap({"id": "m", "cfg": self.cfg}))

    def test_launch_starts_supervisor_with_cards_and_key(self):
        (self.root / "model").mkdir()
        self.cfg["api_key"] = "tok"
        self.path.write_text(json.dumps(self.cfg))
        fake = mock.Mock()
        fake.pid = 123
        with mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]), \
                mock.patch.object(X.shutil, "which", lambda name: "/usr/bin/docker"), \
                mock.patch.object(X, "STATE", self.root / "state"), \
                mock.patch.object(X.subprocess, "Popen", return_value=fake) as popen:
            proc = X.launch({"id": "m", "path": self.path, "cfg": self.cfg})
        self.assertIs(proc, fake)
        argv, kwargs = popen.call_args
        self.assertEqual(argv[0][:3], [sys.executable, str(ROOT / "xeway_sidecar.py"), "--config"])
        self.assertIn("--port", argv[0])
        self.assertEqual(kwargs["env"]["XEWAY_CARDS"], f"{A},{B}")
        self.assertEqual(kwargs["env"]["XEWAY_GPU_INDICES"], "0,1")
        self.assertEqual(kwargs["env"]["VLLM_API_KEY"], "tok")

    def test_start_plan_allows_sidecar_without_native_engine(self):
        with mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]), \
                mock.patch.object(X, "servers", lambda: []), \
                mock.patch.object(X, "orphans", lambda: []), \
                mock.patch.object(X, "port_busy", lambda p: False), \
                mock.patch.object(X, "mem_available", lambda: 80 * X.GiB), \
                mock.patch.object(X, "card_error", lambda c: ""):
            plan = X.start_plan({"id": "m", "cfg": self.cfg})
        self.assertEqual(plan["error"], "")
        self.assertEqual(plan["cards"], [A, B])

    def test_apply_settings_updates_sidecar_fields_and_rejects_layouts(self):
        with mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]), \
                mock.patch.object(X, "busy_cards", lambda but=None: set()):
            m = {"id": "m", "path": self.path, "cfg": self.cfg}
            X.apply_settings(m, {"context": 65536, "concurrency": 2, "gpus": 2,
                                 "port": 32130, "network": True, "aliases": ["MySidecar"], "api_key": "k2"})
            cfg = json.loads(self.path.read_text())
            self.assertEqual(cfg["vllm"]["max_model_len"], 65536)
            self.assertEqual(cfg["parallel"], 2)
            self.assertEqual(cfg["vllm"]["gpus"], [A, B])
            self.assertEqual(cfg["xeway"]["port"], 32130)
            self.assertTrue(cfg["xeway"]["network"])
            self.assertEqual(cfg["aliases"], ["MySidecar"])
            self.assertEqual(cfg["api_key"], "k2")
            with self.assertRaises(ValueError):
                X.apply_settings(m, {"layout": "split", "split_at": 20})
            with self.assertRaises(ValueError):
                X.apply_settings(m, {"vision": "images"})

    def test_router_matches_sidecar_alias(self):
        t = R.Table(lambda: [{"port": 32130, "id": "xeway-vllm", "label": "Label", "key": None,
                              "aliases": ["MySidecar"]}],
                    lambda p, k: ["xeway-vllm"])
        self.assertEqual(t.find("mysidecar")["port"], 32130)
        self.assertEqual(t.find("xeway-vllm")["port"], 32130)


class SidecarLifecycle(unittest.TestCase):
    """Real supervisor process + a fake container runtime/HTTP server: xeway start/status/stop without a GPU."""

    def test_start_status_stop_with_fake_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            models, configs, state = td / "models", td / "configs", td / "state"
            for d in (models, configs, state):
                d.mkdir()
            ckpt = models / "model"
            ckpt.mkdir()
            fake = td / "fake_vllm.py"
            fake.write_text(
                "import http.server, json, sys\n"
                "port = int(sys.argv[1])\n"
                "class H(http.server.BaseHTTPRequestHandler):\n"
                "    protocol_version = 'HTTP/1.0'\n"
                "    def log_message(self, *a): pass\n"
                "    def do_GET(self):\n"
                "        if self.path == '/health':\n"
                "            b = json.dumps({'status':'ok'}).encode()\n"
                "        elif self.path == '/v1/models':\n"
                "            b = json.dumps({'object':'list','data':[{'id':'fake-sidecar'}]}).encode()\n"
                "        else:\n"
                "            self.send_response(404); self.end_headers(); return\n"
                "        self.send_response(200); self.send_header('Content-Type','application/json');\n"
                "        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "    def do_POST(self):\n"
                "        n = int(self.headers.get('Content-Length') or 0); req = json.loads(self.rfile.read(n) or b'{}')\n"
                "        b = json.dumps({'choices':[{'message':{'role':'assistant','content':'4'}}]}).encode()\n"
                "        self.send_response(200); self.send_header('Content-Type','application/json');\n"
                "        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)\n"
                "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n")
            pidfile = td / "fake.pid"
            rt = td / "fake-docker"
            rt.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = \"--version\" ]; then exit 0; fi\n"
                "if [ \"$1\" = \"stop\" ] || [ \"$1\" = \"rm\" ]; then\n"
                "  [ -f '" + str(pidfile) + "' ] && kill $(cat '" + str(pidfile) + "') 2>/dev/null || true\n"
                "  exit 0\n"
                "fi\n"
                "PORT=8000; prev=\"\"\n"
                "for a in \"$@\"; do if [ \"$prev\" = \"-p\" ]; then PORT=$(echo \"$a\" | cut -d: -f2); fi; prev=\"$a\"; done\n"
                "python3 '" + str(fake) + "' \"$PORT\" &\n"
                "echo $! > '" + str(pidfile) + "'\n"
                "wait $!\n")
            rt.chmod(0o755)
            cfg = SidecarConfig(str(ckpt), runtime=str(rt), args=["--language-model-only"]).cfg
            # fake PCI addresses: X.start plans by card, and real PCI ids could stop a live qualification server
            fake_a, fake_b = "0000:aa:00.0", "0000:ab:00.0"
            cfg["gpu_pci"] = fake_a
            cfg["vllm"].update({"gpus": [fake_a, fake_b]})
            cfg["xeway"].update({"port": 32131, "network": False, "family": "qwen4-35b-autoround-vllm"})
            cfg["log"] = str(state / "sidecar.engine.log")
            cfg["model_name"] = "sidecar-e2e"
            cfg["xeway"]["family"] = "qwen4-35b-autoround-vllm"
            cfg["vllm"]["served_model_name"] = "sidecar-e2e"
            cfg.pop("api_key", None)
            cfgp = configs / "sidecar-e2e.json"
            cfgp.write_text(json.dumps(cfg))
            with mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "STATE", state), \
                    mock.patch.object(X, "_intel_cards", lambda: [(fake_a, "/a"), (fake_b, "/b")]), \
                    mock.patch.object(X, "MODELS_DIR", models), \
                    mock.patch.object(X, "router_settings", lambda: {"on": False, "port": 32123, "network": True}), \
                    mock.patch.object(X, "port_busy", lambda p: False), \
                    mock.patch.object(X, "mem_available", lambda: 200 * X.GiB):
                m = next(x for x in X.models() if x["id"] == "sidecar-e2e")
                says = []
                try:
                    self.assertTrue(X.start(m, say=says.append), says)
                    sv = X.running("sidecar-e2e")
                    self.assertIsNotNone(sv)
                    self.assertEqual(sv["backend"], "vllm-xpu")
                    self.assertEqual(sv["cards"], [fake_a, fake_b])
                    self.assertTrue(X.loaded(32131))
                    lines = X.status_lines()
                    self.assertTrue(any("vllm-xpu sidecar" in l for l in lines), lines)
                    self.assertTrue((state / "server-sidecar-e2e.log").is_file())
                finally:
                    sv = X.running("sidecar-e2e")
                    if sv:
                        self.assertTrue(X.stop(sv, say=lambda s: None))
                self.assertIsNone(X.running("sidecar-e2e"))


class SidecarCatalog(unittest.TestCase):
    def test_local_checkpoint_generation_and_existing_config(self):
        """The qwen4-35b-autoround-vllm catalog entry was retired on 2026-12-30 (catalog consolidated to the one
        XeWay Native entry); the vLLM-XPU sidecar config writer stays covered here through a synthetic entry
        shaped like the retired one."""
        e = {"family": "qwen4-35b-autoround-vllm", "group": "qwen4", "author": "Intel (AutoRound, vLLM-XPU)",
             "title": "Qwen4-35B-A3B W4A16 AutoRound (vLLM-XPU sidecar)", "arch": "qwen",
             "kind": "safetensors", "backend": "vllm-xpu", "local": True, "local_kind": "checkpoint",
             "by": "Intel AutoRound W4A16 served directly by stock vLLM-XPU", "engine": "vllm-xpu",
             "source": "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound",
             "dir": "intel-Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound",
             "id": "xeway-qwen4-35b-a3b-autoround-vllm", "tier": "W4A16",
             "max_ctx": 32768, "max_par": 4, "vision": False, "one_card": True, "sidecar_gpus": 2,
             "memory_unknown": True, "resident_bytes": 13636521165, "size_bytes": 65917522354,
             "match": "BF16PLE-AutoRound", "license": "Apache-2.0",
             "quants": {"W4A16": "AutoRound W4A16 safetensors served by vLLM-XPU"},
             "required_files": ["config.json", "model.safetensors.index.json"],
             "vllm": {"runtime": "docker", "image": "vllm/vllm-openai-xpu",
                      "digest": "sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03",
                      "memory_gb": 44, "shm_size": "8g",
                      "args": ["--trust-remote-code", "--language-model-only", "--dtype", "bfloat16",
                               "--gpu-memory-utilization", "0.92",
                               "--engram-config", "{\"disk_offload\": true}",
                               "--speculative-config",
                               "{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}",
                               "--reasoning-parser", "qwen4", "--enable-auto-tool-choice", "--tool-call-parser", "qwen4"]}}
        self.assertIsNone(X.variant("qwen4-35b-autoround-vllm"))  # retired from the catalog
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            models, configs, state = td / "models", td / "configs", td / "state"
            for d in (models, configs, state):
                d.mkdir()
            ckpt = models / e["dir"]
            ckpt.mkdir()
            (ckpt / "config.json").write_text("{}")
            (ckpt / "model.safetensors.index.json").write_text("{}")
            with mock.patch.object(X, "MODELS_DIR", models), mock.patch.object(X, "CONFIGS", configs), \
                    mock.patch.object(X, "STATE", state), mock.patch.object(X, "models", lambda: []), \
                    mock.patch.object(X, "_intel_cards", lambda: [(A, "/a"), (B, "/b")]), \
                    mock.patch.object(X, "busy_cards", lambda but=None: set()), \
                    mock.patch.object(X, "running", lambda id_=None: None), \
                    mock.patch.object(X, "MOUNTINFO", td / "none"):
                t = X.hf_sizes(e)[0]
                self.assertTrue(t["installed"])
                mid = X.fetch(e, t, say=lambda s: None)
                cfg = json.loads((configs / f"{mid}.json").read_text())
            self.assertEqual(mid, "xeway-qwen4-35b-a3b-autoround-vllm")
            self.assertEqual(cfg["backend"], "vllm-xpu")
            self.assertEqual(cfg["vllm"]["checkpoint"], str(ckpt.resolve()))
            self.assertEqual(cfg["vllm"]["image"], "vllm/vllm-openai-xpu")
            self.assertEqual(cfg["vllm"]["digest"],
                             "sha256:2bc19772cd5db314baa35f49767cba2feb484bda3ce8920614e99ea0f4f93e03")
            self.assertEqual(cfg["vllm"]["gpus"], [A, B])
            self.assertEqual(cfg["vllm"]["max_model_len"], 32768)
            self.assertIn("--language-model-only", cfg["vllm"]["args"])
            self.assertNotIn("--enforce-eager", cfg["vllm"]["args"])
            self.assertEqual(cfg["xeway"]["family"], "qwen4-35b-autoround-vllm")
            with mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "MODELS_DIR", models):
                self.assertEqual(X.local_sizes(e)[0]["config"], mid)


if __name__ == "__main__":
    unittest.main()
