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
        self.assertEqual(X.arg_of(cfg, "--vram-reserve-mib"), "512")
        self.assertEqual(X.arg_of(cfg, "--conversation-cache-mib"), "2048")
        self.assertTrue(X.arg_of(cfg, "--conversation-save"))
        self.assertTrue(X.arg_of(cfg, "--expert-profile-save"))
        self.assertTrue(X.arg_of(cfg, "--expert-usage"))
        self.assertIn("--mmap-experts", cfg["args"])
        self.assertIn("--expert-cache", cfg["args"])
        self.assertEqual(cfg["parallel"], 1)
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0})
        self.assertNotIn("--ple-gguf", cfg["args"])
        self.assertTrue((self.root / "configs" / new / "tokenizer" / "vocab.json").is_file())

    def test_mixed_tier_manifest_and_non_mxfp4_fetch_routing(self):
        import copy
        self.release()
        rows = {x["tier"]: x for x in X.local_sizes(self.e)}
        self.assertEqual(list(rows), ["MXFP4", "INT3", "INT2"])
        self.assertEqual(rows["MXFP4"]["prebuilt_repo"], "XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-MXFP4")
        self.assertEqual(rows["INT3"]["prebuilt_repo"], "XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-INT3")
        self.assertEqual(rows["INT2"]["prebuilt_repo"], "XeWay/DeepSeek-V4.1-Flash-1214-AutoRound-Native-INT2")
        # Each published tier fetches from its own dedicated prebuilt_repo
        with mock.patch.object(X, "fetch_prebuilt_native_pack", return_value="prebuilt-ok") as fpb:
            for tier in ("MXFP4", "INT3", "INT2"):
                self.assertEqual(X.fetch_native_pack(self.e, rows[tier], say=lambda _s: None), "prebuilt-ok")
            self.assertEqual(fpb.call_count, 3)
        # A tier without prebuilt_repo must route to local derivation rather than hijacking MXFP4's prebuilt_repo
        e_unpinned = copy.deepcopy(self.e)
        e_unpinned["native_pack"]["tiers"]["INT3"].pop("prebuilt_repo", None)
        e_unpinned["native_pack"]["tiers"]["INT3"].pop("prebuilt_revision", None)
        r_unpinned = {x["tier"]: x for x in X.local_sizes(e_unpinned)}
        self.assertIsNone(r_unpinned["INT3"]["prebuilt_repo"])
        with mock.patch.object(X, "fetch_prebuilt_native_pack", side_effect=AssertionError("wrong path")), \
             mock.patch.object(X, "fetch_deepseek_native_pack", return_value="derived-ok") as fds:
            self.assertEqual(X.fetch_native_pack(e_unpinned, r_unpinned["INT3"], say=lambda _s: None), "derived-ok")
            self.assertEqual(fds.call_count, 1)
        # Mixed-precision INT3 pack manifest resolves tier and writes config cleanly
        int3_dir = Path(rows["INT3"]["dir"])
        (int3_dir / "tokenizer").mkdir(parents=True)
        files = {"model.meta": b"m", "tensors.txt": b"t", "tensors.bin": b"T" * 16,
                 "experts.bin": b"E" * 16, "native_experts.txt": b"n",
                 "tokenizer/vocab.json": b"{}", "tokenizer/merges.txt": b"\n",
                 "tokenizer/token_type.json": b"[]", "tokenizer/tokenizer.json": b"{}",
                 "tokenizer/chat_template.jinja": b"{{ messages }}"}
        for rel, data in files.items():
            (int3_dir / rel).write_bytes(data)
        (int3_dir / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1", "architecture": "deepseek41",
            "dense": {"pool_bytes": 1000},
            "experts": {"bytes": 1600, "format": "INT3", "engine_format": "mixed", "primary_format": "AutoRound3"},
            "ple": {"bytes": 3000, "rows": 10, "format": "MXFP8Rows"},
            "files": [{"path": rel, "bytes": len(data)} for rel, data in files.items()],
        }))
        self.assertEqual(X._native_pack_tier(int3_dir), "INT3")
        t3 = next(x for x in X.local_sizes(self.e) if x["tier"] == "INT3")
        self.assertTrue(t3["installed"])
        self.assertEqual((t3["resident"], t3["experts"]), (1000, 1600))
        self.assertEqual(X.write_native_config(self.e, t3, say=lambda _s: None), t3["id"])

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

    def test_vision_config_gated_by_manifest_and_release_feature(self):
        pack = self.pack()
        rel = self.root / "release" / "xeway-ds-test"
        (rel / "engine" / "xestrata-vision").write_bytes(b"V")
        (pack / "vision.txt").write_text("# xeway native vision source index v1\n", encoding="utf-8")
        (pack / "vision.bin").write_bytes(b"V" * 64)
        man_path = pack / "xeway_model.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["vision"] = {"status": "ready", "projector_type": "deepseek4v", "index": "vision.txt", "file": "vision.bin"}
        man_path.write_text(json.dumps(man) + "\n", encoding="utf-8")

        # Without deepseek41-vision in BUILDINFO, vision stays off
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "MXFP4")
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("vision", cfg)

        # With deepseek41-vision in BUILDINFO, --vision and vision block are written
        (self.root / "configs" / f"{new}.json").unlink()
        (rel / "BUILDINFO").write_text(
            "release: xeway-ds-test\ngeometry: flash_next\nfeatures: deepseek41 deepseek41-engram deepseek41-vision\n",
            encoding="utf-8")
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertIn("--vision", cfg["args"])
        self.assertEqual(cfg["vision"]["mmproj"], str(pack / "vision.txt"))
        self.assertIs(cfg["vision"]["gpu"], False)
        self.assertEqual(cfg["vision"]["max_tokens"], 1024)
        self.assertEqual(cfg["vision"]["min_tokens"], 0)

    def test_dspark_config_gated_by_manifest_and_release_feature(self):
        pack = self.pack()
        rel = self.root / "release" / "xeway-ds-test"
        ds_dir = pack / "dspark"
        ds_dir.mkdir()
        (ds_dir / "config.txt").write_text("layers 3\nblock_size 5\n", encoding="utf-8")
        (ds_dir / "experts.bin").write_bytes(b"X" * 64)
        man_path = pack / "xeway_model.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["dspark"] = {"status": "ready", "kind": "dspark", "format": "xeway-dspark-native-v1",
                         "dir": "dspark", "max_drafts": 5}
        man_path.write_text(json.dumps(man) + "\n", encoding="utf-8")

        # Without deepseek41-dspark in BUILDINFO, stays --spec 0 --draft off
        t = next(x for x in X.local_sizes(self.e) if x["tier"] == "MXFP4")
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--spec"), "0")
        self.assertEqual(X.arg_of(cfg, "--draft"), "off")
        self.assertNotIn("drafter", cfg["xeway"])

        # With deepseek41-dspark in BUILDINFO, enables DSpark speculative decoding
        (self.root / "configs" / f"{new}.json").unlink()
        (rel / "BUILDINFO").write_text(
            "release: xeway-ds-test\ngeometry: flash_next\nfeatures: deepseek41 deepseek41-engram deepseek41-dspark\n",
            encoding="utf-8")
        new = X.write_native_config(self.e, t, say=lambda _s: None)
        cfg = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--spec"), "6")
        self.assertEqual(X.arg_of(cfg, "--max-t"), "6")
        self.assertEqual(X.arg_of(cfg, "--draft"), "mtp")
        self.assertEqual(X.arg_of(cfg, "--spec-window"), "min-p")
        self.assertEqual(cfg["xeway"]["drafter"]["kind"], "dspark")


if __name__ == "__main__":
    unittest.main()
