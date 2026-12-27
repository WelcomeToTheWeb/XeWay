"""Locally prepared catalog variants (no Hub download): AutoRound W4A16 artifact layout, fit and fetch path.
Run: python3 -m unittest -q tests/test_local_variant.py"""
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
_loader = importlib.machinery.SourceFileLoader("xeway_cli_local", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_local", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)


def local_entry(main: int = 1000, ple: int = 4000, mm: int = 100, pack: str = "test-pack"):
    return {
        "family": "qwen4-test-local", "group": "qwen4", "author": "Intel (AutoRound)",
        "title": "Qwen4 Test (Intel AutoRound)", "arch": "qwen", "kind": "gguf",
        "engine": "unsloth", "geometry": "qwen4_35b_a3b", "local": True,
        "dir": "intel-Test-Local", "pack": pack, "id": "xeway-test-local",
        "ple": 1, "ple_file": "ple-bf16.gguf", "kv_token": 11.4e3, "seq_gib": 0.09,
        "max_ctx": 1048576, "one_card": True, "one_extra_gib": -0.85, "vision": True,
        "match": "AutoRound-Test", "license": "Apache-2.0", "quants": {"W4A16": "AutoRound W4A16"},
        "mmproj": {"path": "mmproj-BF16.gguf"},
        "local_files": [
            {"name": "Qwen4-Test-W4A16-00001-of-00001.gguf", "size": main, "role": "main"},
            {"name": "ple-bf16.gguf", "size": ple, "role": "ple"},
            {"name": "mmproj-BF16.gguf", "size": mm, "role": "mmproj"},
        ],
    }


class LocalVariant(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.models, self.packs = root / "models", root / "packs"
        self.models.mkdir()
        self.packs.mkdir()
        for name, val in (("MODELS_DIR", self.models), ("PACKS_DIR", self.packs), ("models", list)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = local_entry()

    def make(self, e=None):
        e = e or self.e
        d, p = self.models / e["dir"], self.packs / e["pack"]
        d.mkdir(parents=True, exist_ok=True)
        for f in e["local_files"]:
            (d / f["name"]).write_bytes(b"x" * f["size"])
        p.mkdir(parents=True, exist_ok=True)
        (p / "native_experts.txt").write_text("n_expert 4\n")
        return d, p

    def test_missing_local_files_are_reported_without_hub(self):
        with mock.patch.object(X, "hf_files", side_effect=AssertionError("Hub must not be called")):
            sizes = X.hf_sizes(self.e)
        self.assertEqual(len(sizes), 1)
        t = sizes[0]
        self.assertFalse(t["installed"])
        self.assertEqual(t["tier"], "W4A16")
        self.assertEqual(t["label"], "W4A16")
        self.assertIn("Qwen4-Test-W4A16-00001-of-00001.gguf", t["local_missing"])
        self.assertEqual(t["download"], 5100)
        self.assertEqual(t["resident"], 1000)
        self.assertEqual(X.fetch_plan(self.e, t), {"link": {}, "get": [], "bytes": 0})

    def test_ready_local_files_are_installed(self):
        d, p = self.make()
        with mock.patch.object(X, "hf_files", side_effect=AssertionError("Hub must not be called")):
            t = X.hf_sizes(self.e)[0]
        self.assertTrue(t["installed"])
        self.assertEqual(t["local_missing"], [])
        self.assertEqual((t["dir"], t["pack"], t["mmproj"]), (d, p, d / "mmproj-BF16.gguf"))

    def test_external_ple_is_excluded_from_resident_model_need(self):
        d, _p = self.make()
        cfg = {"args": ["--native", str(d / "Qwen4-Test-W4A16-00001-of-00001.gguf"),
                        "--ple-gguf", str(d / "ple-bf16.gguf")],
               "xeway": {"family": self.e["family"]}}
        with mock.patch.object(X, "CATALOG", [self.e]):
            need = X.model_need({"id": "m", "cfg": cfg})
        self.assertEqual(need["download"], 5000)
        self.assertEqual(need["ple"], 4000)
        self.assertEqual(need["resident"], 1000)

    def test_fetch_local_missing_fails_and_writes_nothing(self):
        t = X.hf_sizes(self.e)[0]
        said = []
        with mock.patch.object(X, "write_config") as w:
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        w.assert_not_called()
        self.assertTrue(any("local artifact files are missing" in s for s in said))

    def test_fetch_local_ready_goes_straight_to_config(self):
        self.make()
        t = X.hf_sizes(self.e)[0]
        (t["pack"] / "tokenizer").mkdir()
        with mock.patch.object(X, "write_config", return_value=t["id"]) as w:
            self.assertEqual(X.fetch(self.e, t, say=lambda s: None), t["id"])
        w.assert_called_once_with(self.e, t, mock.ANY)

    def test_quant_label_and_family_match(self):
        m = {"id": "xeway-test-local", "cfg": {
            "args": ["--native", "/m/Qwen4-Test-W4A16-00001-of-00001.gguf"],
            "xeway": {"family": "qwen4-test-local"}}}
        with mock.patch.object(X, "CATALOG", [self.e]):
            self.assertEqual(X.quant_of(m), "W4A16")
            self.assertIs(X.family_of(m), self.e)


if __name__ == "__main__":
    unittest.main()
