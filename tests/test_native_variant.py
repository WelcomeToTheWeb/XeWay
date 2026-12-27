# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Catalog/config integration for the GGUF-free AutoRound native pack variant (no GPU, no Hub)."""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_native", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_native", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

GiB = 2 ** 30
FAMILY = "qwen4-35b-autoround-native"


def build_native_pack(out: Path, *, dense: int = 1000, experts: int = 2000, ple: int = 4000) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "model.meta": b"meta\n",
        "index.txt": b"index\n",
        "dense.bin": b"d" * dense,
        "experts.bin": b"e" * experts,
        "native_experts.txt": b"n_expert 4\n",
        "ple.bin": b"p" * ple,
        "mtp-rt/dense.txt": b"dense\n",
        "mtp-rt/dense.bin": b"m" * 8,
        "mtp-rt/experts.bin": b"x" * 8,
        "vision.safetensors": b"v" * 16,
        "tokenizer/vocab.json": b"{}\n",
        "tokenizer/merges.txt": b"\n",
    }
    for rel, data in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest = {
        "format": "xeway-native-auto-round-v1",
        "version": 1,
        "config": {"num_hidden_layers": 40},
        "dense": {"file": "dense.bin", "index": "index.txt", "pool_bytes": dense},
        "experts": {"file": "experts.bin", "bytes": experts},
        "ple": {"file": "ple.bin", "bytes": ple},
        "mtp": {"status": "ready", "dir": "mtp-rt"},
        "vision": {"status": "ready", "file": "vision.safetensors"},
        "files": [{"path": rel, "bytes": len(data)} for rel, data in files.items()],
    }
    (out / "xeway_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class NativeVariant(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models, self.configs, self.state = self.root / "models", self.root / "configs", self.root / "state"
        for d in (self.models, self.configs, self.state):
            d.mkdir()
        def fake_models():
            out = []
            for f in sorted(self.configs.glob("*.json")):
                try:
                    cfg = json.loads(f.read_text())
                except (OSError, ValueError) as ex:
                    out.append({"id": f.stem, "path": f, "error": str(ex), "cfg": {}})
                else:
                    out.append({"id": f.stem, "path": f, "error": None, "cfg": cfg})
            return out
        for name, val in (("MODELS_DIR", self.models), ("PACKS_DIR", self.root / "packs"),
                          ("CONFIGS", self.configs), ("STATE", self.state), ("models", fake_models)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant(FAMILY)
        self.pack = self.models / self.e["dir"]

    def make_release(self) -> Path:
        rel = self.root / "release" / "xeway-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "engine" / "xestrata-vision").write_bytes(b"V")
        (rel / "BUILDINFO").write_text("release: xeway-test\ngeometry: qwen4_35b_a3b\n")
        return rel

    def test_catalog_variant_and_quant(self):
        e = self.e
        self.assertEqual(e["family"], FAMILY)
        self.assertEqual(e["id"], "xeway-qwen4-35b-a3b-autoround-native")
        self.assertTrue(e["local"])
        self.assertEqual(e["local_kind"], "native-pack")
        self.assertEqual(e["kind"], "native")
        self.assertEqual(e["geometry"], "qwen4_35b_a3b")
        self.assertEqual(e["author"], "XeWay Native")
        self.assertEqual(e["title"], "Qwen4-35B-A3B XeWay Native")
        self.assertEqual(e["tier"], "INT4")
        self.assertEqual(list(e["quants"]), ["INT8", "INT4", "INT3", "INT2"])
        m = {"id": e["id"], "cfg": {"args": ["--pack", str(self.pack)],
                                    "xeway": {"family": FAMILY}}}
        self.assertEqual(X.quant_of(m), "INT4")
        self.assertIs(X.family_of(m), e)
        # also recognized by its pack folder name when the config has no family yet
        build_native_pack(self.pack)
        m["cfg"]["xeway"] = {}
        self.assertIs(X.family_of(m), e)

    def test_missing_pack_is_reported_without_hub(self):
        with mock.patch.object(X, "hf_files", side_effect=AssertionError("Hub must not be called")):
            sizes = X.hf_sizes(self.e)
        self.assertEqual([t["tier"] for t in sizes], ["INT8", "INT4", "INT3", "INT2"])
        self.assertEqual([bool(t.get("planned")) for t in sizes], [True, False, True, True])
        t = next(x for x in sizes if not x.get("planned"))
        self.assertFalse(t["installed"])
        self.assertIn("xeway_model.json", t["local_missing"])
        self.assertEqual(t["download"], 0)
        self.assertEqual(t["resident"], 0)
        self.assertEqual(X.fetch_plan(self.e, t), {"link": {}, "get": [], "bytes": 0})
        self.assertEqual(X.native_pack_estimate(self.e), (65917522354, 44172796674))
        self.make_release()
        said = []
        with mock.patch.object(X, "hf_files", side_effect=OSError("offline")):
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertTrue(any("cannot read the checkpoint file list" in s for s in said))
        planned = next(x for x in sizes if x["tier"] == "INT8")
        said = []
        with mock.patch.object(X, "write_native_config") as w:
            self.assertIsNone(X.fetch(self.e, planned, say=said.append))
        w.assert_not_called()
        self.assertTrue(any("planned, not built yet" in s for s in said))

    def test_mxfp4_native_catalog_and_autopack_fields(self):
        e = X.variant("qwen4-35b-autoround-mxfp4-native")
        self.assertEqual(e["id"], "xeway-qwen4-35b-a3b-autoround-mxfp4-native")
        self.assertEqual((e["tier"], e["local_kind"], e["geometry"]), ("MXFP4", "native-pack", "qwen4_35b_a3b"))
        self.assertEqual(e["native_pack"]["repo"], "intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound")
        self.assertEqual(e["native_pack"]["revision"], "2e67c19a07784c076feb057d5dc239912941d4e1")
        self.assertEqual(X.native_pack_estimate(e), (46539536050, 44676106912))
        sizes = X.hf_sizes(e)
        self.assertEqual([t["tier"] for t in sizes], ["MXFP4"])
        self.assertFalse(sizes[0]["installed"])
        self.assertTrue(sizes[0]["outpack"])
        pack = self.models / e["dir"]
        build_native_pack(pack)
        t = X.hf_sizes(e)[0]
        self.assertTrue(t["installed"])
        self.assertIs(X.family_of({"id": "m", "cfg": {"args": ["--pack", str(pack)], "xeway": {}}}), e)

    def test_autopack_downloads_reuses_checkpoint_and_runs_packer(self):
        e = X.variant("qwen4-35b-autoround-mxfp4-native")
        ap = e["native_pack"]
        ckpt = self.models / ap["dir"]
        ckpt.mkdir()
        (ckpt / "config.json").write_text("{}")
        (ckpt / "model.safetensors.index.json").write_text("{}")
        here = self.root / "prefix"
        (here / "tools").mkdir(parents=True)
        script = here / "tools" / "autoround_qwen4_native.py"
        script.write_text(
            "import argparse, json, pathlib\n"
            "p = argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--out'); p.add_argument('--q8-dense', action='store_true')\n"
            "p.add_argument('--expert-tiers'); p.add_argument('--mtp-experts'); p.add_argument('--ple-format')\n"
            "a = p.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)\n"
            "files = {'dense.bin': b'D', 'experts.bin': b'E', 'native_experts.txt': b'n_expert 1\\n',\n"
            "         'ple.bin': b'P', 'model.meta': b'm', 'index.txt': b'i'}\n"
            "for n, d in files.items(): (out / n).write_bytes(d)\n"
            "(out / 'xeway_model.json').write_text(json.dumps({'format': 'xeway-native-auto-round-v1',\n"
            "  'dense': {'pool_bytes': 1}, 'experts': {'bytes': 1},\n"
            "  'files': [{'path': n, 'bytes': len(d)} for n, d in files.items()]}))\n"
            "pathlib.Path(str(out) + '.args.json').write_text(json.dumps(vars(a)))\n")
        rel = here / "release" / "xeway-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "engine" / "xestrata-engine").write_bytes(b"E")
        (rel / "BUILDINFO").write_text("release: xeway-test\ngeometry: qwen4_35b_a3b\n")
        fake_list = [{"type": "file", "path": "config.json", "size": 2},
                     {"type": "file", "path": "model.safetensors.index.json", "size": 2}]
        said = []
        with mock.patch.object(X, "HERE", here), mock.patch.object(X, "hf_files", return_value=fake_list), \
                mock.patch.object(X, "disk_free", return_value=10 ** 12), \
                mock.patch.object(X, "write_native_config", return_value="mid") as w:
            t = X.hf_sizes(e)[0]
            out = X.fetch(e, t, say=said.append)
            self.assertEqual(out, "mid", said)
            w.assert_called_once()
            self.assertTrue(any("checkpoint ready" in s for s in said))
            self.assertTrue(any("building the native pack" in s for s in said))
            # the marker file written by the fake packer records the checkpoint and temp output arguments
            marks = list(self.models.glob("*.args.json"))
            self.assertEqual(len(marks), 1)
            args = json.loads(marks[0].read_text())
            self.assertEqual(args["model"], str(ckpt))
            self.assertTrue(args["out"].endswith(".new"))
            self.assertTrue(args["q8_dense"])
            self.assertEqual(args["ple_format"], "q8_0")

    def test_ready_pack_sizes_and_memory(self):
        manifest = build_native_pack(self.pack)
        sizes = X.hf_sizes(self.e)
        t = next(x for x in sizes if x["tier"] == "INT4")
        manifest_bytes = (self.pack / "xeway_model.json").stat().st_size
        self.assertTrue(t["installed"])
        self.assertEqual(t["local_missing"], [])
        self.assertEqual(t["resident"], 3000)
        self.assertEqual(t["download"], manifest_bytes + sum(f["bytes"] for f in manifest["files"]))
        self.assertEqual(t["mmproj"], self.pack / "vision.safetensors")
        for planned in (x for x in sizes if x.get("planned")):
            self.assertFalse(planned["installed"])
            self.assertEqual((planned["download"], planned["resident"], planned["config"]), (0, 0, None))
        cfg = {"args": ["--pack", str(self.pack), "--conversation-cache-mib", "2048",
                        "--vram-reserve-mib", "512", "--kv", "int8"],
               "xeway": {"family": FAMILY, "port": 32124}}
        (self.configs / f"{t['id']}.json").write_text(json.dumps(cfg))
        self.assertEqual(next(x for x in X.hf_sizes(self.e) if x["tier"] == "INT4")["config"], t["id"])
        self.assertEqual(X.local_config_for(self.pack), t["id"])
        need = X.model_need({"id": t["id"], "cfg": cfg})
        self.assertEqual(need["resident"], 3000)
        self.assertEqual(need["ple"], 4000)
        self.assertEqual(need["download"], t["download"])
        self.assertEqual(need["conv_cache"], 2048 * 2 ** 20)
        self.assertEqual(need["reserve"], 0)
        self.assertGreater(need["kv_token"], 0)
        self.assertEqual(X.model_layers(cfg), 40)

    def test_fetch_ready_writes_native_config(self):
        build_native_pack(self.pack)
        rel = self.make_release()
        t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "INT4")
        profile = self.state / "profile.bin"
        host = {"cards": 1, "vram": 32 * GiB, "ram": 64 * GiB, "card_vram": 32 * GiB,
                "vram_use": 30.5 * GiB, "ram_use": 56 * GiB}
        with mock.patch.object(X, "release_for", lambda e: rel), \
                mock.patch.object(X, "geometry_profile", lambda *a, **k: profile), \
                mock.patch.object(X, "host_memory", lambda cards=None: host), \
                mock.patch.object(X, "fit", lambda *a, **k: {"words": "all in VRAM", "over": 0, "unknown": False}), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "/sys/a")]):
            self.assertEqual(X.fetch(self.e, t, say=lambda s: None), t["id"])
        path = self.configs / f"{t['id']}.json"
        cfg = json.loads(path.read_text())
        a = cfg["args"]
        self.assertEqual(cfg["exe"], str(rel / "engine" / "strata"))
        self.assertEqual(X.arg_of(cfg, "--pack"), str(self.pack))
        self.assertEqual(X.arg_of(cfg, "--mtp"), str(self.pack / "mtp-rt"))
        self.assertEqual(X.arg_of(cfg, "--spec"), "4")
        self.assertEqual(X.arg_of(cfg, "--expert-profile"), str(profile))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(X.arg_of(cfg, "--ple-io"), "direct")
        self.assertIn("--vision", a)
        self.assertNotIn("--native", a)
        self.assertNotIn("--ple-gguf", a)
        self.assertNotIn("--vision-mmproj", a)
        self.assertEqual(cfg["vision"]["mode"], "dynamic")
        self.assertEqual(cfg["vision"]["mmproj"], str(self.pack / "vision.safetensors"))
        self.assertEqual(cfg["vision"]["exe"], str(rel / "engine" / "xestrata-vision"))
        self.assertEqual(cfg["vision"]["video"], {"enabled": True, "fps": 1.0, "max_frames": 16,
                                                  "frame_tokens": 256})
        self.assertEqual(cfg["xeway"]["family"], FAMILY)
        self.assertNotIn("STRATA_PREFILL_MMQ", cfg["env"])
        self.assertEqual(cfg["xeway"]["port"], 32124)
        self.assertEqual(cfg["gpu_pci"], "0000:03:00.0")
        self.assertTrue((self.configs / t["id"] / "tokenizer" / "vocab.json").is_file())

    def test_vision_toggle_reattaches_dynamic_section(self):
        build_native_pack(self.pack)
        rel = self.make_release()
        with mock.patch.object(X, "release_for", lambda e: rel), \
                mock.patch.object(X, "geometry_profile", lambda *a, **k: None), \
                mock.patch.object(X, "host_memory", lambda cards=None: {
                    "cards": 1, "vram": 32 * GiB, "ram": 64 * GiB, "card_vram": 32 * GiB,
                    "vram_use": 30.5 * GiB, "ram_use": 56 * GiB}), \
                mock.patch.object(X, "fit", lambda *a, **k: {"words": "all in VRAM", "over": 0, "unknown": False}), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "/sys/a")]):
            t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "INT4")
            self.assertEqual(X.fetch(self.e, t, say=lambda s: None), t["id"])
        path = self.configs / f"{t['id']}.json"
        m = {"id": t["id"], "path": path, "cfg": json.loads(path.read_text())}
        X.save_vision(m, "off")
        self.assertNotIn("vision", m["cfg"])
        self.assertNotIn("--vision", m["cfg"]["args"])
        self.assertEqual(X.vision_modes(m["cfg"])[0], ["off", "images", "video"])
        X.save_vision(m, "images")
        self.assertEqual(m["cfg"]["vision"]["mode"], "dynamic")
        self.assertEqual(m["cfg"]["vision"]["mmproj"], str(self.pack / "vision.safetensors"))
        self.assertIn("--vision", m["cfg"]["args"])


if __name__ == "__main__":
    unittest.main()
