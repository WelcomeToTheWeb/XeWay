# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1 native-pack config writing (host-only, no GPU, no Hub)."""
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
_loader = importlib.machinery.SourceFileLoader("xeway_cli_ds41_native_config", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_ds41_native_config", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

FAMILY = "ds41-autoround-native"
PACK_DIR = "intel-DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound-native"


class DS41NativeConfig(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "packs", "configs", "state", "release"):
            (self.root / name).mkdir()
        for name, value in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                            ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                            ("STATE", self.root / "state"), ("models", list),
                            ("_intel_cards", lambda: []), ("running", lambda _new: None)):
            patch = mock.patch.object(X, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.e = X.variant(FAMILY)

    def release(self) -> Path:
        rel = self.root / "release" / "xeway-ds-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "BUILDINFO").write_text(
            "release: xeway-ds-test\ngeometry: flash_next\nfeatures: deepseek41 deepseek41-engram\n",
            encoding="utf-8")
        return rel

    def pack(self, *, tokenizer: bool = True) -> Path:
        self.release()
        pack = self.root / "models" / PACK_DIR
        tok = pack / "tokenizer"
        if tokenizer:
            tok.mkdir(parents=True)
        files = {
            "model.meta": b"meta\n",
            "tensors.txt": b"# index\n",
            "tensors.bin": b"T" * 32,
            "experts.bin": b"E" * 32,
            "native_experts.txt": b"# layout\n",
        }
        if tokenizer:
            files.update({
                "tokenizer/vocab.json": b"{}\n",
                "tokenizer/merges.txt": b"\n",
                "tokenizer/token_type.json": b"[]\n",
                "tokenizer/tokenizer.json": b"{}\n",
                "tokenizer/chat_template.jinja": b"{{ messages }}\n",
            })
        for rel, data in files.items():
            p = pack / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        manifest = {
            "format": "xeway-native-plain-v1",
            "architecture": "deepseek41",
            "dense": {"pool_bytes": 1000},
            "experts": {"bytes": 2000, "format": "MXFP4"},
            "ple": {"bytes": 3000, "rows": 10, "format": "MXFP8Rows"},
            "files": [{"path": rel, "bytes": len(data)} for rel, data in files.items()],
        }
        (pack / "xeway_model.json").write_text(json.dumps(manifest) + "\n")
        return pack

    def test_installed_native_pack_writes_plain_runner_config(self):
        pack = self.pack()
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "MXFP4")
        self.assertTrue(t["installed"])
        self.assertEqual(t["tier"], "MXFP4")
        # spill_experts: dense path and routed experts are reported apart (not one whole-pack resident figure)
        self.assertEqual(t["resident"], 1000)
        self.assertEqual(t["experts"], 2000)
        self.assertEqual(t["ple"], 3000)
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        self.assertEqual(new, t["id"])
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--native"), str(pack))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(X.arg_of(cfg, "--spec"), "0")
        self.assertEqual(X.arg_of(cfg, "--draft"), "off")
        self.assertIn("--mmap-experts", cfg["args"])
        self.assertIn("--expert-cache", cfg["args"])
        self.assertEqual(cfg["parallel"], 1)
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0})
        self.assertNotIn("--ple-gguf", cfg["args"])
        self.assertTrue((self.root / "configs" / new / "tokenizer" / "vocab.json").is_file())

    def test_not_downloaded_prebuilt_tier_estimates_dense_experts_and_ple(self):
        import copy
        self.release()
        e = copy.deepcopy(self.e)
        cfg = e["native_pack"]["tiers"]["MXFP4"]
        cfg["pack_bytes"] = 501306816528
        cfg["prebuilt_repo"] = "XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4"
        cfg["prebuilt_revision"] = "0" * 40
        t = next(x for x in X.local_sizes(e) if x["tier"] == "MXFP4")
        self.assertFalse(t["installed"])
        self.assertEqual(t["download"], 501306816528)
        self.assertEqual(t["resident"], e["resident_bytes"])
        self.assertGreater(t["experts"], 280e9)
        self.assertEqual(t["ple"], int(e["ple"] * X.GiB))
        self.assertEqual(t["prebuilt_repo"], "XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4")

    def test_missing_tokenizer_writes_no_config(self):
        self.pack(tokenizer=False)
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "MXFP4")
        said = []
        self.assertIsNone(X.write_plain_native_config(self.e, t, say=said.append))
        self.assertIn("tokenizer", said[-1])
        self.assertFalse((self.root / "configs" / f"{t['id']}.json").exists())


if __name__ == "__main__":
    unittest.main()
