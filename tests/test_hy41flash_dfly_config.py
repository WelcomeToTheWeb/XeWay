# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Hy4.1 native-pack config writing: a ready DFly2.1 sidecar gets --draft mtp/--spec/--max-t, absent stays plain."""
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
_loader = importlib.machinery.SourceFileLoader("xeway_cli_hy41_dfly_config", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_hy41_dfly_config", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

FAMILY = "hy41flash-autoround-native"
PACK_DIR = "intel-Hy4.1-flash-MXFP4-AutoRound-native-int2"


class Hy41DflyConfig(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "packs", "configs", "state", "release"):
            (self.root / name).mkdir()
        for name, value in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                            ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                            ("STATE", self.root / "state"), ("models", list), ("_intel_cards", lambda: []),
                            ("running", lambda _new: None),
                            ("geometry_profile", lambda *_a, **_k: None)):
            patch = mock.patch.object(X, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.e = X.variant(FAMILY)

    def release(self) -> Path:
        rel = self.root / "release" / "xeway-hy-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "BUILDINFO").write_text("release: xeway-hy-test\ngeometry: flash_next\nfeatures: hy4flash\n",
                                       encoding="utf-8")
        return rel

    def pack(self, *, dfly: bool = True) -> Path:
        self.release()
        pack = self.root / "models" / PACK_DIR
        tok = pack / "tokenizer"
        tok.mkdir(parents=True)
        files = {
            "model.meta": b"meta\n",
            "tokenizer/vocab.json": b"{}\n",
            "tokenizer/merges.txt": b"\n",
            "tokenizer/token_type.json": b"[]\n",
            "tokenizer/tokenizer.json": b"{}\n",
            "tokenizer/chat_template.jinja": b"{{ messages }}\n",
        }
        if dfly:
            files.update({"dfly/tensors.bin": b"D" * 16, "dfly/tensors.txt": b"# index\n",
                          "dfly/config.txt": b"layers 5\nmax_drafts 7\n"})
        for rel, data in files.items():
            p = pack / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        manifest = {
            "format": "xeway-native-plain-v1",
            "dense": {"pool_bytes": 1000},
            "experts": {"bytes": 2000, "format": "AutoRound2"},
            "files": [{"path": rel, "bytes": len(data)} for rel, data in files.items()],
        }
        if dfly:
            manifest["drafter"] = {
                "kind": "dfly2.1", "format": "xeway-dfly-native-v1", "dir": "dfly",
                "status": "ready", "layers": 5, "block_size": 8, "max_drafts": 7,
                "target_kv_layers": [25, 29, 33, 37, 41],
                "target_index_layers": [25, 29, 33, 37, 41]}
        (pack / "xeway_model.json").write_text(json.dumps(manifest) + "\n")
        return pack

    def test_ready_dfly_sidecar_configures_speculative_mtp(self):
        pack = self.pack(dfly=True)
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "INT2")
        self.assertTrue(t["installed"])
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        self.assertEqual(new, t["id"])
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        a = cfg["args"]
        self.assertEqual(X.arg_of(cfg, "--native"), str(pack))
        self.assertEqual(X.arg_of(cfg, "--draft"), "mtp")
        self.assertEqual(X.arg_of(cfg, "--spec"), "4")
        self.assertEqual(X.arg_of(cfg, "--max-t"), "8")
        self.assertEqual(X.arg_of(cfg, "--spec-window"), "min-p")
        self.assertEqual(X.arg_of(cfg, "--spec-min-p"), "0.70")
        self.assertEqual(cfg["xeway"]["drafter"]["kind"], "dfly2.1")
        self.assertEqual(cfg["xeway"]["drafter"]["dir"], str(pack / "dfly"))
        self.assertTrue((self.root / "configs" / new / "tokenizer" / "vocab.json").is_file())

    def test_pack_without_ready_dfly_stays_plain(self):
        self.pack(dfly=False)
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "INT2")
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--draft"), "off")
        self.assertEqual(X.arg_of(cfg, "--spec"), "0")
        self.assertNotIn("--max-t", cfg["args"])
        self.assertNotIn("drafter", cfg["xeway"])


if __name__ == "__main__":
    unittest.main()
