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


def build_nemochonk_native_pack(out: Path, *, dense: int = 3000, experts: int = 2000,
                                tier: str = "MXFP4") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "model.meta": b"general.architecture string nemochonk\n",
        "tensors.txt": b"# index\n",
        "tensors.bin": b"t" * (dense + experts),
        "vision.bin": b"v" * 32,
        "vision.txt": b"# xeway native vision source index v1\n",
        "tokenizer/vocab.json": b"{}\n",
        "tokenizer/merges.txt": b"\n",
        "tokenizer/token_type.json": b"[]\n",
        "tokenizer/tokenizer.json": b"{}\n",
        "tokenizer/chat_template.jinja": b"{{ messages }}\n",
        "LICENSE.md": b"license\n",
    }
    for rel, data in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest = {
        "format": "xeway-native-nemochonk-v1",
        "version": 1,
        "tier": tier,
        "architecture": "nemochonk",
        "geometry": {"trunk_blocks": 40, "mtp_blocks": 1, "pack_blocks": 41},
        "config": {"num_hidden_layers": 72, "hidden_size": 3072},
        "tensor_store": {"file": "tensors.bin", "index": "tensors.txt", "tensors": 10,
                         "bytes": dense + experts},
        "experts": {"format": {"MXFP4": "MXFP4", "INT4": "AutoRound4", "INT3": "AutoRound3", "INT2": "AutoRound2"}[tier],
                    "bytes": experts},
        "mtp": {"status": "ready", "block": 40},
        "vision": {"status": "ready", "format": "xeway-native-vision-v1", "projector_type": "pixtral",
                   "file": "vision.bin", "index": "vision.txt", "tensors": 277},
        "tokenizer": {"status": "ready", "dir": "tokenizer", "pre": "tekken-num3",
                      "files": ["chat_template.jinja", "merges.txt", "token_type.json", "tokenizer.json",
                                "vocab.json"]},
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
        self.assertEqual(e["tier"], "MXFP4")
        self.assertEqual(list(e["quants"]), ["MXFP4", "INT3", "INT2"])
        m = {"id": e["id"], "cfg": {"args": ["--pack", str(self.pack)],
                                    "xeway": {"family": FAMILY}}}
        self.assertEqual(X.quant_of(m), "MXFP4")
        self.assertIs(X.family_of(m), e)
        # also recognized by its pack folder name when the config has no family yet
        build_native_pack(self.pack)
        m["cfg"]["xeway"] = {}
        self.assertIs(X.family_of(m), e)

    def test_missing_pack_is_reported_without_hub(self):
        with mock.patch.object(X, "hf_files", side_effect=AssertionError("Hub must not be called")):
            sizes = X.hf_sizes(self.e)
        self.assertEqual([t["tier"] for t in sizes], ["MXFP4", "INT3", "INT2"])
        self.assertEqual([bool(t.get("planned")) for t in sizes], [False, False, False])
        t = sizes[0]
        self.assertFalse(t["installed"])
        self.assertIn("xeway_model.json", t["local_missing"])
        self.assertEqual(t["download"], 44676113114)
        self.assertEqual(t["resident"], 21079494144)
        self.assertEqual(X.fetch_plan(self.e, t), {"link": {}, "get": [], "bytes": 0})
        self.assertEqual(X.native_pack_estimate(self.e), (46539536050, 44676113114))
        self.make_release()
        said = []
        with mock.patch.object(X, "hf_files", side_effect=OSError("offline")):
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertTrue(any("cannot read the staged pack file list" in s for s in said), said)

    def test_mxfp4_native_catalog_and_autopack_fields(self):
        """The consolidated entry (2026-12-30, updated 2027-01-01): one XeWay Native family carries MXFP4
        (default, prebuilt) plus Playbook mixed INT3/INT2 prebuilt tiers; the former split entries are retired."""
        e = X.variant(FAMILY)
        self.assertEqual(e["id"], "xeway-qwen4-35b-a3b-autoround-native")
        self.assertEqual((e["tier"], e["local_kind"], e["geometry"]), ("MXFP4", "native-pack", "qwen4_35b_a3b"))
        self.assertEqual(e["native_pack"]["repo"], "intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound")
        self.assertEqual(e["native_pack"]["revision"], "2e67c19a07784c076feb057d5dc239912941d4e1")
        self.assertEqual(e["native_pack"]["tiers"]["MXFP4"]["prebuilt_repo"], "XeWay/Qwen4-35B-A3B-AutoRound-Native-MXFP4")
        self.assertEqual(X.native_pack_estimate(e), (46539536050, 44676113114))
        for retired in ("qwen4-35b-autoround", "qwen4-35b-autoround-mxfp4-native", "qwen4-35b-autoround-vllm"):
            self.assertIsNone(X.variant(retired), retired)
        sizes = X.hf_sizes(e)
        self.assertEqual([t["tier"] for t in sizes], ["MXFP4", "INT3", "INT2"])
        self.assertFalse(sizes[0]["installed"])
        self.assertTrue(sizes[0]["outpack"])
        self.assertEqual(sizes[0]["download"], 44676113114)
        pack = self.models / e["dir"]
        build_native_pack(pack)
        t = X.hf_sizes(e)[0]
        self.assertTrue(t["installed"])
        self.assertIs(X.family_of({"id": "m", "cfg": {"args": ["--pack", str(pack)], "xeway": {}}}), e)

    def test_autopack_downloads_reuses_checkpoint_and_runs_packer(self):
        import copy
        e = copy.deepcopy(X.variant(FAMILY))
        e["native_pack"]["tiers"]["MXFP4"].pop("prebuilt_repo", None)
        e["native_pack"]["tiers"]["MXFP4"].pop("prebuilt_revision", None)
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

    def test_uninstalled_native_tiers_fit_from_catalog_resident_bytes(self):
        from xeway_tui import model as M
        host = {"cards": 3, "vram": 3 * 31.9 * GiB, "ram": 96 * GiB, "card_vram": 32 * GiB,
                "vram_use": 3 * 30.5 * GiB, "ram_use": 84 * GiB}
        for fam, tiers in (
                ("qwen4-35b-autoround-native",
                 {"MXFP4": 21079494144, "INT3": 17757605376, "INT2": 13731073536}),
                ("qwen38-flash-next-autoround-native",
                 {"MXFP4": 70930601472, "INT3": 58242831872, "INT2": 43143337472}),
                ("hy41flash-autoround-native",
                 {"MXFP4": 86675581236, "INT3": 71274096948, "INT2": 52701718836})):
            e = X.variant(fam)
            rows = {t["tier"]: t for t in X.local_sizes(e) if not t.get("planned")}
            self.assertEqual({k: v["resident"] for k, v in rows.items()}, tiers)
            self.assertTrue(all(v["download"] > 0 for v in rows.values()), fam)
        q4 = M.quant_fit(X, X.variant("qwen4-35b-autoround-native"),
                         next(t for t in X.local_sizes(X.variant("qwen4-35b-autoround-native")) if t["tier"] == "MXFP4"), host)
        self.assertEqual((q4["gpus"], q4["sym"]), (1, "ok"))
        q38 = M.quant_fit(X, X.variant("qwen38-flash-next-autoround-native"),
                          next(t for t in X.local_sizes(X.variant("qwen38-flash-next-autoround-native")) if t["tier"] == "MXFP4"), host)
        self.assertEqual(q38["gpus"], 3)
        self.assertEqual(q38["sym"], "ok")
        hy4 = M.quant_fit(X, X.variant("hy41flash-autoround-native"),
                          next(t for t in X.local_sizes(X.variant("hy41flash-autoround-native")) if t["tier"] == "INT2"), host)
        self.assertEqual(hy4["gpus"], 2)
        self.assertEqual(hy4["sym"], "ok")

    def test_hy4_native_offers_and_writes_a_multi_card_split(self):
        e = X.variant("hy41flash-autoround-native")
        t = next(x for x in X.local_sizes(e) if x["tier"] == "MXFP4")
        need = {"family": e, "resident": t["resident"], "experts": t.get("experts", 0),
                "download": t["download"], "ple": t.get("ple", 0), "conv_cache": 0}
        host = {"cards": 3, "vram": 3 * 31.9 * GiB, "ram": 96 * GiB, "card_vram": 32 * GiB,
                "vram_use": 3 * 30.5 * GiB, "ram_use": 84 * GiB}
        pcis = ["0000:03:00.0", "0000:07:00.0", "0000:0d:00.0"]
        cards = [(p, f"/sys/{i}") for i, p in enumerate(pcis)]
        dummy = {"args": [], "xeway": {"family": e["family"]}}
        self.assertEqual(X.gpu_choices(dummy, need, host), ([2, 3], ""))
        self.assertEqual(X.gpus_error(dummy, need, host, 3, 262144, 1), "")

        pack = self.root / "minimal-hy4-pack"
        pack.mkdir()
        (pack / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1", "architecture": "hy_v4_flash",
            "geometry": {"num_hidden_layers": 42}, "files": []}))
        cfg = {"exe": str(self.root / "release/xeway-test/engine/strata"),
               "args": ["--native", str(pack), "--max-context", "131072"],
               "xeway": {"family": e["family"]}, "gpu_pci": pcis[-1]}
        self.assertEqual(X.model_layers(cfg), 42)
        with mock.patch.object(X, "_intel_cards", return_value=cards):
            self.assertEqual(X.layout_choices({"cfg": cfg})[0], ["one", "split"])
            split = X.layout_cfg(cfg, "split", cards=pcis)
            self.assertEqual((X.gpus_of(split), X.arg_of(split, "--layer-split"),
                              X.arg_of(split, "--split-device")),
                             (3, "14,28", f"{pcis[1]},{pcis[2]}"))
            # with the DFly2.1 sidecar, layers 25..41 stay on the last card; a split past layer 25 is refused
            (pack / "xeway_model.json").write_text(json.dumps({
                "format": "xeway-native-plain-v1", "architecture": "hy_v4_flash",
                "geometry": {"num_hidden_layers": 42}, "files": [],
                "drafter": {"kind": "dfly2.1", "format": "xeway-dfly-native-v1", "status": "ready",
                            "target_kv_layers": [25, 29, 33, 37, 41]}}))
            dfly = X.layout_cfg(cfg, "split", cards=pcis)
            self.assertEqual(X.arg_of(dfly, "--layer-split"), "12,25")
            with self.assertRaisesRegex(ValueError, "DFly2.1 drafter needs layers 25"):
                X.layout_cfg(cfg, "split", split_at="14,28", cards=pcis)

    def test_tui_handles_native_family_without_catalog_repo_key(self):
        from types import SimpleNamespace
        from xeway_tui import model as M
        from xeway_tui.screens.models import format_model_detail
        from xeway_tui.theme import Glyphs
        e = X.variant("hy41flash-autoround-native")
        self.assertNotIn("repo", e)
        t = next(x for x in X.local_sizes(e) if x["tier"] == "MXFP4")
        wz = object.__new__(M.Wizard)
        wz.X, wz.e, wz.t, wz.m = X, e, t, None
        wz.f = {"save": False, "start": False, "images": None}
        wz.had_images = False
        wz.disk = lambda: None
        plan = "\n".join(line for line, _style in wz.plan_text())
        self.assertIn("XeWay/Hy4.1-Flash-AutoRound-Native-MXFP4", plan)

        class FakeApp:
            g = Glyphs(True)
            X = globals()["X"]
            cat = SimpleNamespace(models=lambda _g: [e])

            def fit_of(self, _e, _t):
                return M.quant_fit(self.X, _e, _t, self.X.host_memory())

        app = FakeApp()
        for selected in (None, t):
            detail = format_model_detail(app, ("hy41flash", "Hy4.1-Flash", "text"), e, selected)
            self.assertTrue(detail.strip())

    def test_hy41_native_pack_int2_identity_and_capability_gate(self):
        """Regression: _artifact_family_and_tier must pick longest match (not qwen4-35b-autoround) and
        _native_pack_tier must read INT2/engine_format from xeway-native-plain-v1 manifests."""
        pack = Path(self.tmp.name) / "intel-Hy4.1-flash-MXFP4-AutoRound-native-int2"
        pack.mkdir()
        (pack / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1",
            "architecture": "hy_v4_flash",
            "experts": {"format": "INT2", "engine_format": "AutoRound2"},
        }))
        cfg = {
            "args": ["--native", str(pack)],
            "xeway": {"family": "hy41flash-autoround-native", "hf": {"local": True, "tier": "INT2"}},
        }
        fam, tier = X._artifact_family_and_tier(cfg)
        self.assertIsNotNone(fam)
        self.assertEqual(fam["family"], "hy41flash-autoround-native")
        self.assertEqual(tier, "INT2")
        self.assertEqual(X.config_capability_error({"id": "xeway-hy41flash-autoround-native-int2", "cfg": cfg}), "")
        need, err = X._lifecycle_content_needs(cfg)
        self.assertEqual((need, err), ("hy4flash", ""))
        self.assertNotIn("prefill", [o["key"] for o in X.engine_options(cfg)])

    def test_prebuilt_native_pack_cleans_oversized_part_and_links_sibling_file(self):
        """Regression: oversized .part files (> Hub size) must be deleted instead of looping on HTTP 416,
        and identical verified files in sibling tiers (like 134 GB tensors.bin) should be linked."""
        import hashlib
        e = X.variant("hy41flash-autoround-native")
        t3 = next(x for x in X.local_sizes(e) if x["tier"] == "INT3")
        t2 = next(x for x in X.local_sizes(e) if x["tier"] == "INT2")
        d2, d3 = Path(t2["dir"]), Path(t3["dir"])
        d2.mkdir(parents=True, exist_ok=True)
        d3.mkdir(parents=True, exist_ok=True)
        payload = b"shared-tensors-payload-bytes"
        sha = hashlib.sha256(payload).hexdigest()
        (d2 / "tensors.bin").write_bytes(payload)
        (d2 / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1", "architecture": "hy_v4_flash",
            "files": [{"path": "tensors.bin", "bytes": len(payload), "sha256": sha}],
        }))
        # Put an oversized corrupt .part in INT3
        (d3 / "tensors.bin.part").write_bytes(payload + b"EXTRA-CORRUPT-BYTES")
        (d3 / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1", "architecture": "hy_v4_flash",
            "experts": {"format": "INT3", "engine_format": "mixed"},
            "files": [{"path": "tensors.bin", "bytes": len(payload), "sha256": sha}],
        }))
        (d3 / "model.meta").write_bytes(b"meta")
        (d3 / "tensors.txt").write_bytes(b"txt")
        (d3 / "experts.bin").write_bytes(b"exp")
        (d3 / "native_experts.txt").write_bytes(b"nexp")
        (d3 / "tokenizer").mkdir(exist_ok=True)
        (d3 / "tokenizer/tokenizer.json").write_text("{}")

        hub_files = [
            {"path": "tensors.bin", "name": "tensors.bin", "size": len(payload), "sha256": sha},
        ]
        msgs = []
        with mock.patch.object(X, "release_for", return_value=Path("/tmp/fake-rel")), \
             mock.patch.object(X, "prebuilt_native_pack_files", return_value=(hub_files, len(payload))), \
             mock.patch.object(X, "write_native_config", return_value=t3["id"]):
            got = X.fetch_prebuilt_native_pack(e, t3, say=msgs.append)
        self.assertEqual(got, t3["id"])
        self.assertFalse((d3 / "tensors.bin.part").exists())
        self.assertEqual((d3 / "tensors.bin").read_bytes(), payload)
        self.assertTrue(any("oversized partial download" in m for m in msgs))
        self.assertTrue(any("reused identical file" in m for m in msgs))

    def test_deepseek_native_spill_fit_reports_ssd_and_uses_the_cards(self):
        from xeway_tui import model as M
        host = {"cards": 3, "vram": 3 * 31.9 * GiB, "ram": 96 * GiB, "card_vram": 32 * GiB,
                "vram_use": 3 * 30.5 * GiB, "ram_use": 84 * GiB}
        e = X.variant("ds41-autoround-native")
        t = next(x for x in X.local_sizes(e) if x["tier"] == "MXFP4")
        ft = M.quant_fit(X, e, t, host)
        self.assertEqual((ft["gpus"], ft["short"]), (3, "3 cards+SSD"))
        self.assertIn("read from the SSD", ft["words"])

    def test_ready_pack_sizes_and_memory(self):
        manifest = build_native_pack(self.pack)
        sizes = X.hf_sizes(self.e)
        t = next(x for x in sizes if x["tier"] == "MXFP4")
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
        self.assertEqual(next(x for x in X.hf_sizes(self.e) if x["tier"] == "MXFP4")["config"], t["id"])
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
        t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "MXFP4")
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
        self.assertEqual(X.arg_of(cfg, "--prefill"), "4096")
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

    def test_one_native_entry_per_family_with_tiers(self):
        for fam, group, tiers, geometry in (
                (FAMILY, "qwen4", ("MXFP4", "INT3", "INT2"), "qwen4_35b_a3b"),
                ("qwen38-flash-next-autoround-native", "qwen38", ("MXFP4", "INT3", "INT2"), "flash_next")):
            e = X.variant(fam)
            self.assertIsNotNone(e)
            self.assertEqual((e["group"], e["geometry"]), (group, geometry))
            self.assertEqual(list(e["quants"]), list(tiers))
            sizes = X.hf_sizes(e)
            self.assertEqual([t["tier"] for t in sizes], list(tiers))
            for tier in tiers:
                self.assertNotIn("planned", next(t for t in sizes if t["tier"] == tier))
                cfg = e["native_pack"]["tiers"][tier]
                self.assertTrue((ROOT / cfg["tier_plan"]).is_file())
                plan = json.loads((ROOT / cfg["tier_plan"]).read_text())
                fmt = {"MXFP4": "Mxfp4", "INT4": "AutoRound4", "INT3": "AutoRound3", "INT2": "AutoRound2"}[tier]
                down_fmt = "Mxfp4X4" if (fam == "qwen38-flash-next-autoround-native" and tier == "MXFP4") else fmt
                self.assertEqual(plan["default"], {"gate": fmt, "up": fmt, "down": down_fmt})
                t = next(t for t in sizes if t["tier"] == tier)
                if tier != e["tier"]:
                    self.assertTrue(t["prebuilt_repo"].endswith("-" + tier))
                    self.assertTrue(t["id"].endswith("-" + tier.lower()))
        # no per-GGUF, per-tier or retired split catalog entries (consolidated 2026-12-30)
        for name in ("qwen4-35b-autoround-native-int3", "qwen38-flash-next-autoround-native-int4",
                     "qwen4-35b-autoround", "qwen4-35b-autoround-mxfp4-native", "qwen4-35b-autoround-vllm"):
            self.assertIsNone(X.variant(name))

    def test_prebuilt_qwen38_pack_downloads_staged_files_and_configures(self):
        import io
        import shutil
        import urllib.parse
        e = X.variant("qwen38-flash-next-autoround-native")
        src = self.root / "staged-src"
        build_native_pack(src)
        files = [{"type": "file", "path": p.relative_to(src).as_posix(), "size": p.stat().st_size}
                 for p in sorted(src.rglob("*")) if p.is_file()]
        t_int2 = next(t for t in X.hf_sizes(e) if t["tier"] == "INT2")
        dst_pack = self.models / e["native_pack"]["tiers"]["INT2"]["dir"]
        class FakePopen:
            def __init__(self, cmd, **kw):
                out = Path(cmd[cmd.index("-o") + 1])
                url = cmd[-1]
                path = urllib.parse.unquote(url.split("/resolve/", 1)[1].split("/", 1)[1])
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / path, out)
                self.returncode = 0
                self.stderr = io.BytesIO(b"")
            def poll(self):
                return 0
            def wait(self):
                return 0
        rel = self.root / "release" / "xeway-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "BUILDINFO").write_text("release: xeway-test\ngeometry: flash_next\n")
        host = {"cards": 1, "vram": 32 * GiB, "ram": 64 * GiB, "card_vram": 32 * GiB,
                "vram_use": 30.5 * GiB, "ram_use": 56 * GiB}
        said = []
        with mock.patch.object(X, "hf_files", return_value=files), \
                mock.patch.object(X, "release_for", lambda ev: rel), \
                mock.patch.object(X, "geometry_profile", lambda *a, **k: None), \
                mock.patch.object(X, "host_memory", lambda cards=None: host), \
                mock.patch.object(X, "fit", lambda *a, **k: {"words": "all in VRAM", "over": 0, "unknown": False}), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "/sys/a")]), \
                mock.patch.object(X, "running", lambda *a, **k: None), \
                mock.patch.object(X.subprocess, "Popen", FakePopen):
            self.assertFalse(t_int2["installed"])
            self.assertEqual(X.fetch(e, t_int2, say=said.append), t_int2["id"])
        self.assertTrue(any("downloading staged pack" in s for s in said))
        self.assertTrue((dst_pack / "xeway_model.json").is_file())
        cfg = json.loads((self.configs / f"{t_int2['id']}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--pack"), str(dst_pack))
        self.assertEqual(X.arg_of(cfg, "--prefill"), "4096")
        self.assertEqual(cfg["xeway"]["family"], e["family"])
        self.assertEqual(X.native_pack_estimate(e)[0], 133042118947)

    def test_prebuilt_qwen38_int3_tier_download_uses_tier_repo_and_dir(self):
        import io
        import shutil
        import urllib.parse
        e = X.variant("qwen38-flash-next-autoround-native")
        src = self.root / "staged-int3-src"
        man = build_native_pack(src)
        man["experts"]["format"] = "AutoRound3"
        man["experts"]["formats"] = {"AutoRound3": {"ggml_type": 0x58530008, "roles": 144, "bytes": 2000}}
        (src / "xeway_model.json").write_text(json.dumps(man))
        files = [{"type": "file", "path": p.relative_to(src).as_posix(), "size": p.stat().st_size}
                 for p in sorted(src.rglob("*")) if p.is_file()]
        seen_urls = []
        class FakePopen:
            def __init__(self, cmd, **kw):
                out = Path(cmd[cmd.index("-o") + 1])
                url = cmd[-1]
                seen_urls.append(url)
                path = urllib.parse.unquote(url.split("/resolve/", 1)[1].split("/", 1)[1])
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / path, out)
                self.returncode = 0
                self.stderr = io.BytesIO(b"")
            def poll(self):
                return 0
            def wait(self):
                return 0
        rel = self.root / "release" / "xeway-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "BUILDINFO").write_text("release: xeway-test\ngeometry: flash_next\n")
        host = {"cards": 1, "vram": 32 * GiB, "ram": 64 * GiB, "card_vram": 32 * GiB,
                "vram_use": 30.5 * GiB, "ram_use": 56 * GiB}
        with mock.patch.object(X, "hf_files", return_value=files), \
                mock.patch.object(X, "release_for", lambda ev: rel), \
                mock.patch.object(X, "geometry_profile", lambda *a, **k: None), \
                mock.patch.object(X, "host_memory", lambda cards=None: host), \
                mock.patch.object(X, "fit", lambda *a, **k: {"words": "all in VRAM", "over": 0, "unknown": False}), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "/sys/a")]), \
                mock.patch.object(X, "running", lambda *a, **k: None), \
                mock.patch.object(X.subprocess, "Popen", FakePopen):
            t = next(x for x in X.hf_sizes(e) if x["tier"] == "INT3")
            self.assertEqual(X.fetch(e, t, say=lambda s: None), t["id"])
        self.assertTrue(any("XeWay/Qwen3.8-Flash-Next-AutoRound-Native-INT3/resolve/" in u for u in seen_urls))
        self.assertTrue((self.models / "intel-Qwen3.8-Flash-Next-AutoRound-native-int3" / "xeway_model.json").is_file())
        cfg = json.loads((self.configs / f"{t['id']}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--pack"),
                         str(self.models / "intel-Qwen3.8-Flash-Next-AutoRound-native-int3"))
        self.assertEqual(X.quant_of({"id": t["id"], "cfg": cfg}), "INT3")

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
            t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "MXFP4")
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


class NemoChonkNativeVariant(unittest.TestCase):
    FAMILY = "nemochonk-autoround-native"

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
        for name, val in (("MODELS_DIR", self.models), ("CONFIGS", self.configs), ("STATE", self.state),
                          ("models", fake_models)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant(self.FAMILY)
        self.pack = self.models / self.e["dir"]

    def make_release(self) -> Path:
        rel = self.root / "release" / "xeway-nemochonk-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "engine" / "xestrata-vision").write_bytes(b"V")
        (rel / "BUILDINFO").write_text("release: xeway-nemochonk-test\ngeometry: flash_next\n"
                                       "features: nemochonk nemochonk-vision\n")
        return rel

    def test_catalog_and_ready_pack_detection(self):
        e = self.e
        self.assertEqual(e["arch"], "nemochonk")
        self.assertEqual(e["title"], "NemoChonk Nano 95B-A7B XeWay Native AutoRound")
        self.assertEqual(e["tier"], "MXFP4")
        self.assertEqual(list(e["quants"]), ["MXFP4", "INT3", "INT2"])
        ap = e["native_pack"]
        self.assertEqual(ap["repo"], "urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound")
        self.assertEqual(ap["revision"], "0014ce4321ab80f8347e16149e6bddeae0a8c6de")
        self.assertEqual(ap["config_file"], "params.json")
        self.assertEqual(ap["converter"], "tools/nemochonk_native.py")
        self.assertEqual(ap["tiers"]["MXFP4"]["dir"], "intel-NemoChonk-Nano-95B-A7B-W4A16-AutoRound-native-mxfp4")
        self.assertEqual(ap["tiers"]["INT3"]["dir"], "intel-NemoChonk-Nano-95B-A7B-AutoRound-native-int3")
        self.assertEqual(ap["tiers"]["INT2"]["dir"], "intel-NemoChonk-Nano-95B-A7B-AutoRound-native-int2")
        self.assertTrue(ap["tiers"]["MXFP4"]["prebuilt_repo"].endswith("-MXFP4"))
        self.assertTrue(ap["tiers"]["INT3"]["prebuilt_repo"].endswith("-INT3"))
        self.assertTrue(ap["tiers"]["INT2"]["prebuilt_repo"].endswith("-INT2"))
        for tier in ("MXFP4", "INT3", "INT2"):
            self.assertEqual(len(ap["tiers"][tier]["prebuilt_revision"]), 40)
        self.assertEqual(X.native_pack_estimate(e), (60447863241, ap["pack_bytes"]))
        sizes = X.hf_sizes(e)
        self.assertEqual([t["tier"] for t in sizes], ["MXFP4", "INT3", "INT2"])
        self.assertEqual([t["id"] for t in sizes],
                         ["xeway-nemochonk-autoround-native",
                          "xeway-nemochonk-autoround-native-int3", "xeway-nemochonk-autoround-native-int2"])
        for t in sizes:
            self.assertFalse(t["installed"])
            self.assertEqual(t["prebuilt_repo"], ap["tiers"][t["tier"]]["prebuilt_repo"])
            self.assertEqual(t["download"], ap["tiers"][t["tier"]]["pack_bytes"])
        self.assertIn("xeway_model.json", sizes[0]["local_missing"])
        build_nemochonk_native_pack(self.pack, tier="MXFP4")
        t = next(x for x in X.hf_sizes(e) if x["tier"] == "MXFP4")
        self.assertTrue(t["installed"])
        self.assertEqual(t["local_missing"], [])
        self.assertEqual(t["resident"], 5000)
        self.assertEqual(t["mmproj"], self.pack / "vision.bin")
        self.assertIs(X.family_of({"id": "m", "cfg": {"args": ["--native", str(self.pack)], "xeway": {}}}), e)
        self.assertEqual(X.native_pack_dir({"args": ["--native", str(self.pack)]}), self.pack)
        self.assertEqual(X.model_dir_of({"args": ["--native", str(self.pack)]}), self.pack)
        self.assertEqual(X.model_layers({"args": ["--native", str(self.pack)]}), 40)
        need = X.model_need({"id": t["id"], "cfg": {"args": ["--native", str(self.pack)],
                                                     "xeway": {"family": self.FAMILY}}})
        self.assertEqual(need["resident"], 5000)
        self.assertEqual(need["download"], t["download"])
        self.assertEqual(X.quant_of({"id": t["id"], "cfg": {"args": ["--native", str(self.pack)],
                                                            "xeway": {}}}), "MXFP4")

    def test_fetch_writes_scalable_plain_path_config(self):
        build_nemochonk_native_pack(self.pack, tier="MXFP4")
        rel = self.make_release()
        t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "MXFP4")
        host = {"cards": 3, "vram": 3 * 31 * GiB, "ram": 96 * GiB, "card_vram": 31 * GiB,
                "vram_use": 3 * 29.5 * GiB, "ram_use": 80 * GiB}
        cards = [("0000:03:00.0", "a"), ("0000:07:00.0", "b"), ("0000:0d:00.0", "c")]
        with mock.patch.object(X, "release_for", lambda e: rel), \
                mock.patch.object(X, "host_memory", lambda cards=None: host), \
                mock.patch.object(X, "_intel_cards", lambda: cards):
            self.assertEqual(X.fetch(self.e, t, say=lambda s: None), t["id"])
        cfg = json.loads((self.configs / f"{t['id']}.json").read_text())
        a = cfg["args"]
        self.assertEqual(cfg["exe"], str(rel / "engine" / "strata"))
        self.assertEqual(X.arg_of(cfg, "--native"), str(self.pack))
        self.assertNotIn("--pack", a)
        self.assertNotIn("--mtp-gguf", a)
        self.assertEqual(X.arg_of(cfg, "--spec"), "3")
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(X.arg_of(cfg, "--layer-split"), "13,27")
        self.assertEqual(X.arg_of(cfg, "--split-device"), "0000:07:00.0,0000:0d:00.0")
        self.assertEqual(cfg["layer_split"], "13,27")
        self.assertEqual(cfg["gpu_pci"], "0000:03:00.0")
        self.assertEqual(cfg["env"], {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1,2"})
        self.assertIn("--vision", a)
        self.assertEqual(cfg["vision"]["mode"], "dynamic")
        self.assertEqual(cfg["vision"]["mmproj"], str(self.pack / "vision.bin"))
        self.assertEqual(cfg["vision"]["model"], str(self.pack / "xeway_model.json"))
        self.assertEqual(cfg["vision"]["exe"], str(rel / "engine" / "xestrata-vision"))
        self.assertEqual(cfg["vision"]["max_tokens"], 2116)
        self.assertEqual(cfg["xeway"]["family"], self.FAMILY)
        self.assertEqual(cfg["xeway"]["port"], 32123)
        self.assertTrue((self.configs / t["id"] / "tokenizer" / "vocab.json").is_file())
        self.assertTrue((self.configs / t["id"] / "tokenizer" / "chat_template.jinja").is_file())

    def test_one_card_config_has_no_layer_split(self):
        build_nemochonk_native_pack(self.pack, tier="MXFP4")
        rel = self.make_release()
        t = next(x for x in X.hf_sizes(self.e) if x["tier"] == "MXFP4")
        with mock.patch.object(X, "release_for", lambda e: rel), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "a")]):
            self.assertEqual(X.fetch(self.e, t, say=lambda s: None), t["id"])
        cfg = json.loads((self.configs / f"{t['id']}.json").read_text())
        self.assertNotIn("--layer-split", cfg["args"])
        self.assertNotIn("--split-device", cfg["args"])
        self.assertNotIn("layer_split", cfg)
        self.assertEqual(cfg["gpu_pci"], "0000:03:00.0")
        self.assertNotIn("env", cfg)

    def test_prebuilt_nemochonk_int3_tier_download_uses_tier_repo_and_dir(self):
        import io
        import shutil
        import urllib.parse
        e = self.e
        src = self.root / "staged-int3-src"
        build_nemochonk_native_pack(src, tier="INT3")
        files = [{"type": "file", "path": p.relative_to(src).as_posix(), "size": p.stat().st_size}
                 for p in sorted(src.rglob("*")) if p.is_file()]
        seen_urls = []
        class FakePopen:
            def __init__(self, cmd, **kw):
                out = Path(cmd[cmd.index("-o") + 1])
                url = cmd[-1]
                seen_urls.append(url)
                path = urllib.parse.unquote(url.split("/resolve/", 1)[1].split("/", 1)[1])
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / path, out)
                self.returncode = 0
                self.stderr = io.BytesIO(b"")
            def poll(self):
                return 0
            def wait(self):
                return 0
        rel = self.make_release()
        host = {"cards": 2, "vram": 2 * 31 * GiB, "ram": 96 * GiB, "card_vram": 31 * GiB,
                "vram_use": 2 * 29.5 * GiB, "ram_use": 80 * GiB}
        cards = [("0000:03:00.0", "a"), ("0000:07:00.0", "b")]
        with mock.patch.object(X, "hf_files", return_value=files), \
                mock.patch.object(X, "release_for", lambda ev: rel), \
                mock.patch.object(X, "host_memory", lambda cards=None: host), \
                mock.patch.object(X, "_intel_cards", lambda: cards), \
                mock.patch.object(X, "running", lambda *a, **k: None), \
                mock.patch.object(X.subprocess, "Popen", FakePopen):
            t = next(x for x in X.hf_sizes(e) if x["tier"] == "INT3")
            self.assertEqual(X.fetch(e, t, say=lambda s: None), t["id"])
        self.assertTrue(any("XeWay/NemoChonk-Nano-95B-A7B-AutoRound-Native-INT3/resolve/" in u for u in seen_urls))
        dst = self.models / e["native_pack"]["tiers"]["INT3"]["dir"]
        self.assertTrue((dst / "xeway_model.json").is_file())
        cfg = json.loads((self.configs / f"{t['id']}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--native"), str(dst))
        self.assertEqual(X.quant_of({"id": t["id"], "cfg": cfg}), "INT3")

    def test_autopack_downloads_and_invokes_nemochonk_converter(self):
        import copy
        e = copy.deepcopy(self.e)
        for cfg in e["native_pack"]["tiers"].values():
            cfg.pop("prebuilt_repo", None)
            cfg.pop("prebuilt_revision", None)
        ap = e["native_pack"]
        ckpt = self.models / ap["dir"]
        ckpt.mkdir()
        (ckpt / "params.json").write_text("{}")
        (ckpt / "consolidated-00001-of-00001.safetensors").write_bytes(b"S")
        here = self.root / "prefix"
        (here / "tools").mkdir(parents=True)
        script = here / "tools" / "nemochonk_native.py"
        script.write_text(
            "import argparse, json, pathlib\n"
            "p = argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--out')\n"
            "p.add_argument('--repository'); p.add_argument('--revision')\n"
            "p.add_argument('--q8-dense', action='store_true')\n"
            "p.add_argument('--expert-tier', default='MXFP4')\n"
            "p.add_argument('--base-repository', default=''); p.add_argument('--base-revision', default='')\n"
            "a = p.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)\n"
            "files = {'model.meta': b'm', 'tensors.txt': b'i', 'tensors.bin': b'T', 'vision.bin': b'V',\n"
            "         'vision.txt': b'v', 'tokenizer/vocab.json': b'{}', 'tokenizer/merges.txt': b'\\n',\n"
            "         'tokenizer/token_type.json': b'[]', 'tokenizer/tokenizer.json': b'{}',\n"
            "         'tokenizer/chat_template.jinja': b'{{}}'}\n"
            "for n, d in files.items(): p=out/n; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(d)\n"
            "(out / 'xeway_model.json').write_text(json.dumps({'format': 'xeway-native-nemochonk-v1',\n"
            "  'architecture': 'nemochonk', 'geometry': {'trunk_blocks': 40},\n"
            "  'config': {'num_hidden_layers': 72}, 'tensor_store': {'bytes': 1},\n"
            "  'experts': {'bytes': 0}, 'vision': {'status': 'ready', 'file': 'vision.bin', 'index': 'vision.txt'},\n"
            "  'files': [{'path': n, 'bytes': len(d)} for n, d in files.items()]}))\n"
            "pathlib.Path(str(out) + '.args.json').write_text(json.dumps(vars(a)))\n")
        rel = here / "release" / "xeway-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "engine" / "xestrata-vision").write_bytes(b"V")
        (rel / "BUILDINFO").write_text("release: xeway-test\ngeometry: flash_next\nfeatures: nemochonk nemochonk-vision\n")
        fake_list = [{"type": "file", "path": "params.json", "size": 2},
                     {"type": "file", "path": "consolidated-00001-of-00001.safetensors", "size": 1}]
        said = []
        with mock.patch.object(X, "HERE", here), mock.patch.object(X, "hf_files", return_value=fake_list), \
                mock.patch.object(X, "disk_free", return_value=10 ** 12), \
                mock.patch.object(X, "release_for", lambda ev: rel), \
                mock.patch.object(X, "write_native_config", return_value="nc") as w:
            t = X.hf_sizes(e)[0]
            self.assertEqual(X.fetch(e, t, say=said.append), "nc", said)
            w.assert_called_once()
            args = json.loads(next(self.models.glob("*.args.json")).read_text())
            self.assertEqual(args["model"], str(ckpt))
            self.assertTrue(args["out"].endswith(".new"))
            self.assertEqual(args["repository"], e["native_pack"]["repo"])
            self.assertEqual(args["revision"], e["native_pack"]["revision"])
            self.assertEqual(args["base_repository"], e["native_pack"]["base_repo"])
            self.assertEqual(args["base_revision"], e["native_pack"]["base_revision"])
            self.assertEqual(args["expert_tier"], "MXFP4")
            self.assertTrue(args["q8_dense"])


def build_glimmer_native_pack(out: Path, *, tensors: int = 4000, vision: int = 64, dflash: int = 32,
                              tier: str = "MXFP4") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "model.meta": b"general.architecture string muse-glimmer\nmuse-glimmer.block_count u32 52\n",
        "tensors.txt": b"# xeway native tensor store index v1\n",
        "tensors.bin": b"t" * tensors,
        "vision.bin": b"v" * vision,
        "vision.txt": b"# xeway native vision source index v1\n",
        "dflash2.pack": b"d" * dflash,
        "tokenizer/vocab.json": b"{}\n",
        "tokenizer/merges.txt": b"\n",
        "tokenizer/token_type.json": b"[]\n",
        "tokenizer/tokenizer.json": b"{}\n",
        "tokenizer/chat_template.jinja": b"{{ messages }}\n",
    }
    for rel, data in files.items():
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    manifest = {
        "format": "xeway-native-plain-v1",
        "version": 1,
        "tier": tier,
        "architecture": "muse-glimmer",
        "geometry": {"num_hidden_layers": 52, "hidden_size": 6656},
        "tensor_store": {"file": "tensors.bin", "index": "tensors.txt", "tensors": 526, "bytes": tensors},
        "vision": {"status": "ready", "format": "xeway-native-vision-v1", "projector_type": "muse-glimmer-1.5",
                   "file": "vision.bin", "index": "vision.txt", "tensors": 462, "bytes": vision},
        "drafter": {"kind": "dflash2", "status": "ready", "file": "dflash2.pack", "bytes": dflash},
        "tokenizer": {"status": "ready", "dir": "tokenizer"},
        "files": [{"path": rel, "bytes": len(data)} for rel, data in files.items()],
    }
    (out / "xeway_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class GlimmerNativeVariant(unittest.TestCase):
    FAMILY = "glimmer-autoround-native"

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
        for name, val in (("MODELS_DIR", self.models), ("CONFIGS", self.configs), ("STATE", self.state),
                          ("models", fake_models)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant(self.FAMILY)
        self.pack = self.models / self.e["dir"]

    def make_release(self) -> Path:
        rel = self.root / "release" / "xeway-glimmer-test"
        (rel / "engine").mkdir(parents=True)
        (rel / "engine" / "strata").write_bytes(b"E")
        (rel / "engine" / "xestrata-vision").write_bytes(b"V")
        (rel / "BUILDINFO").write_text("release: xeway-glimmer-test\ngeometry: flash_next\n"
                                       "features: glimmer glimmer-dflash\n")
        return rel

    def test_glimmer_native_catalog_and_config(self):
        e = self.e
        self.assertIsNotNone(e)
        self.assertEqual(e["arch"], "muse-glimmer")
        self.assertEqual(e["tier"], "MXFP4")
        self.assertEqual(list(e["quants"]), ["MXFP4", "INT3"])
        self.assertEqual(e["kv_token"], 13312)
        ap = e["native_pack"]
        self.assertEqual(ap["repo"], "intel-ai/Muse-Glimmer-1.5-30B-MXFP4-Mixed-W4A16")
        self.assertEqual(ap["converter"], "tools/glimmer_native.py")
        for tier in ("MXFP4", "INT3"):
            self.assertTrue(ap["tiers"][tier]["prebuilt_repo"].endswith("-" + tier))
            self.assertEqual(len(ap["tiers"][tier]["prebuilt_revision"]), 40)

        build_glimmer_native_pack(self.pack, tier="MXFP4")
        rel = self.make_release()
        t = next(x for x in X.hf_sizes(e) if x["tier"] == "MXFP4")
        self.assertTrue(t["installed"])
        self.assertEqual(t["local_missing"], [])
        self.assertIs(X.family_of({"id": "m", "cfg": {"args": ["--native", str(self.pack)], "xeway": {}}}), e)

        with mock.patch.object(X, "release_for", lambda ev: rel), \
                mock.patch.object(X, "_intel_cards", lambda: [("0000:03:00.0", "a")]):
            self.assertEqual(X.fetch(e, t, say=lambda s: None), t["id"])
        cfg = json.loads((self.configs / f"{t['id']}.json").read_text())
        a = cfg["args"]
        self.assertEqual(X.arg_of(cfg, "--native"), str(self.pack))
        self.assertNotIn("--kv", a)  # exact FP16 KV default (quality over speed)
        self.assertEqual(X.arg_of(cfg, "--draft"), "dflash2")
        self.assertEqual(X.arg_of(cfg, "--draft-model"), str(self.pack / "dflash2.pack"))
        self.assertIn("--vision", a)
        self.assertEqual(cfg["vision"]["mode"], "dynamic")
        self.assertEqual(cfg["vision"]["mmproj"], str(self.pack / "vision.txt"))
        self.assertEqual(cfg["vision"]["model"], str(self.pack / "xeway_model.json"))
        self.assertTrue(cfg["vision"]["glimmer"])
        self.assertTrue(cfg["vision"]["video"]["enabled"])
        self.assertEqual(cfg["xeway"]["family"], self.FAMILY)
        self.assertTrue((self.configs / t["id"] / "tokenizer" / "tokenizer.json").is_file())


if __name__ == "__main__":
    unittest.main()
