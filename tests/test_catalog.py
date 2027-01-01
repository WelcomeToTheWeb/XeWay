"""xeway's catalog against a repository's file list, without the Hub or a GPU: the Qwen4-35B-A3B variants whose n-gram
table is shared (ISTA-DASLab keeps it once for every size, UkisAI's is Unsloth's own file).
Run: python3 -m unittest discover -s tests"""
import hashlib
import importlib.machinery
import importlib.util
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_catalog", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_catalog", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

TABLE = b"the n-gram table"
TABLE_SHA = hashlib.sha256(TABLE).hexdigest()


def rec(path: str, size: int = 10, oid: str = "") -> dict:
    return {"type": "file", "path": path, "size": size,
            "lfs": {"oid": oid or hashlib.sha256(path.encode()).hexdigest()}}


GSQ = "Qwen4-35B-A3B-GSQ-RCO-{}-00001-of-00002.gguf"
UNBOUND = "{0}/Qwen4-35B-A3B-Unbound-{0}-0000{1}-of-00002.gguf"
SWIFT = "{0}/Swift-Qwen4-35B-A3B-{0}-0000{1}-of-00002.gguf"
HUB = {
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF":
        [rec(GSQ.format(q)) for q in ("IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S")] +
        [rec("ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40),
         rec("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", len(TABLE), TABLE_SHA),
         rec("mmproj-Qwen4-35B-A3B-BF16.gguf", 3)],
    "nokeepai/Qwen4-35B-A3B-Unbound-GGUF":
        [rec(UNBOUND.format(q, i)) for q in ("IQ2_M", "IQ3_M", "IQ3_XXS", "Q3_K_M", "Q3_K_S", "IQ4_XS", "Q4_K_M", "Q4_K_S",
                                             "Q5_K_M", "Q6_K", "RCO-IQ3_S", "RCO-IQ3_XXS") for i in (1, 2)] +
        [rec(UNBOUND.format("Q8_0", 1)), rec(UNBOUND.format("Q8_0", 2), len(TABLE), TABLE_SHA),
         rec("engram/Qwen4-35B-A3B-Unbound-engram-Q8_0.gguf_file", 40), rec("MTP/mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf"),
         rec("mmproj-BF16.gguf", 3)],
    "ukisai/Swift-Qwen4-35B-A3B-GGUF":
        [rec(SWIFT.format("Q4_K_XL", 1)), rec(SWIFT.format("Q4_K_XL", 2), len(TABLE), TABLE_SHA),
         rec(SWIFT.format("Q8_0", 1)),                                  # its second shard is not uploaded yet
         rec("Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf"), rec("mmproj-BF16.gguf", 3)],
}


class Qwen4Variants(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name) / "models"
        self.models.mkdir()
        for name, val in (("MODELS_DIR", self.models), ("PACKS_DIR", Path(tmp.name) / "packs"),
                          ("hf_files", lambda repo, refresh=False, revision=None: HUB[repo]), ("models", list)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.gsq, self.swift = X.variant("qwen4-35b-gsq"), X.variant("qwen4-35b-swift")
        self.unbound = X.variant("qwen4-35b-unbound")

    def size(self, e: dict, tier: str) -> dict:
        return next(t for t in X.hf_sizes(e) if t["tier"] == tier)

    def test_par_cap_is_the_engines_ceiling_not_a_local_default(self):
        # AGENTS.md "design for all hardware sizes": a family without a catalog max_par must recommend up to the
        # engine's own batch-window cap (16), not a fixed 8; per-machine fit still bounds it in recommend().
        for fam in ("qwen4-35b-unsloth", "qwen4-35b-unbound", "qwen4-35b-swift", "qwen4-35b-gsq",
                    "qwen4-35b-atomicchat"):
            e = X.variant(fam)
            self.assertNotIn("max_par", e, fam)
            self.assertEqual(X.par_cap(e), X.CONCURRENCY[-1], fam)

    def test_update_pin_provenance_separates_generic_listings_from_catalog_pins(self):
        t = self.size(self.gsq, "IQ3_S")
        self.assertTrue(t["files"])
        self.assertFalse(any(x["pin_required"] for x in t["files"]))
        files = X.hub_files_of(self.gsq, t)
        self.assertTrue(files)
        main = [x for x in files if x["main_file"]]
        auxiliary = [x for x in files if not x["main_file"]]
        self.assertTrue(main and not any(x["pin_required"] for x in main))
        self.assertTrue(auxiliary and all(x["pin_required"] for x in auxiliary))

        path = t["files"][0]["path"]
        size, sha256 = t["files"][0]["size"], t["files"][0]["sha256"]
        with mock.patch.dict(self.gsq, {"pin": {path: (size, sha256)}}):
            pinned = self.size(self.gsq, "IQ3_S")
            by_path = {x["path"]: x for x in pinned["files"]}
            self.assertTrue(by_path[path]["pin_required"])
            self.assertFalse(any(x["pin_required"] for p, x in by_path.items() if p != path))

    def test_templates_do_not_hardcode_a_local_cpu_worker_count(self):
        # AGENTS.md "design for all hardware sizes": a template may not carry this host's --pool-workers; setup adds
        # its hybrid-core recommendation at config write time, and the engine's per-core default applies otherwise.
        import json
        for f in sorted((ROOT / "templates").glob("*.json")):
            cfg = json.loads(f.read_text())
            self.assertNotIn("--pool-workers", cfg["args"], f.name)

    def unsloth_table(self) -> Path:
        f = self.models / "unsloth-Qwen4-35B-A3B-Q8_0" / "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
        f.parent.mkdir()
        f.write_bytes(TABLE)
        X.source_note(f.parent, f.name, TABLE_SHA)
        return f

    def test_the_shared_table_is_every_sizes_last_shard(self):
        t = self.size(self.gsq, "IQ3_S")
        self.assertEqual([(x["path"], x["name"]) for x in t["files"]],
                         [(GSQ.format("IQ3_S"), GSQ.format("IQ3_S")),
                          ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf")])
        self.assertEqual((t["download"], t["resident"]), (10 + len(TABLE), 10))

    def test_the_size_the_engine_cannot_run_is_not_offered(self):
        self.assertEqual({t["tier"] for t in X.hf_sizes(self.gsq)}, {"IQ2_S", "IQ3_XXS", "IQ3_S"})

    def test_sizes_with_mixed_experts_need_a_release_that_takes_them(self):
        rel = self.models.parent / "release"
        rel.mkdir()
        one = {"RCO-IQ3_XXS", "RCO-IQ3_S", "Q3_K_S", "IQ4_XS", "Q4_K_S", "Q8_0"}
        with mock.patch.object(X, "release_for", lambda e: rel):
            for features, want in (("shared-pass tensor-parallel", one),
                                   ("shared-pass mixed-experts", one | set(self.unbound["mixed"]))):
                (rel / "BUILDINFO").write_text(f"features:     {features}\n")
                self.assertEqual({t["tier"] for t in X.hf_sizes(self.unbound)}, want)
            self.assertEqual(len(want), 13)
            self.assertEqual(want, set(self.unbound["quants"]))

    def test_only_complete_sizes_with_their_table(self):
        self.assertEqual([t["tier"] for t in X.hf_sizes(self.swift)], ["Q4_K_XL"])

    def test_another_publishers_same_table_is_linked(self):
        f = self.unsloth_table()
        for e, tier in ((self.gsq, "IQ3_XXS"), (self.swift, "Q4_K_XL"), (self.unbound, "Q8_0")):
            plan = X.fetch_plan(e, self.size(e, tier))
            self.assertEqual(list(plan["link"].values()), [f])
            self.assertEqual(plan["bytes"], 10 + 3)                    # the weights and the vision encoder

    def test_a_table_changed_since_its_record_is_not_linked(self):
        self.unsloth_table().write_bytes(b"another table!!!!")
        self.assertEqual(X.fetch_plan(self.gsq, self.size(self.gsq, "IQ3_S"))["link"], {})

    def test_a_linked_table_is_recorded(self):
        f = self.unsloth_table()
        t = self.size(self.gsq, "IQ3_S")
        plan = {"link": {t["files"][1]["name"]: f}, "get": [], "bytes": 0}
        with mock.patch.object(X, "fetch_plan", lambda e, t: plan), \
                mock.patch.object(X, "release_for", lambda e: None):
            X.fetch(self.gsq, t, say=lambda s: None)
        dst = t["dir"] / t["files"][1]["name"]
        self.assertTrue(dst.samefile(f))
        self.assertEqual(X.local_sha256(dst), TABLE_SHA)

    def test_an_installed_model_is_its_own_variant(self):
        for e, tier in ((self.gsq, "IQ3_S"), (self.swift, "Q4_K_XL"), (self.unbound, "RCO-IQ3_S"),
                        (self.unbound, "Q8_0")):
            t = self.size(e, tier)
            m = {"id": t["id"], "cfg": {"args": ["--native", str(t["dir"] / t["files"][0]["name"])]}}
            self.assertIs(X.family_of(m), e)
            self.assertEqual(X.quant_of(m), tier)


NEMO = "{0}/NemoChonk-Nano-95B-A7B-Preview-{0}-0000{1}-of-00002.gguf"
NEMO_AC = "NemoChonk-Nano-95B-A7B-Preview-Uncensored-{0}/NemoChonk-Nano-95B-A7B-Preview-Uncensored-{0}"
NEMO_HUB = {
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": [
        rec("NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", 26760020512),
        rec("NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL.gguf", 38325811744),
        rec("NemoChonk-Nano-95B-A7B-Preview-UD-IQ3_XXS.gguf", 41400149536),
        rec("NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf", 49906151968),
        rec(NEMO.format("UD-Q4_K_XL", 1), 49524185280), rec(NEMO.format("UD-Q4_K_XL", 2), 3858659584),
        rec(NEMO.format("UD-Q8_K_XL", 1), 49963182176), rec(NEMO.format("UD-Q8_K_XL", 2), 8061577568),
        rec("mmproj-BF16.gguf", 3375479264), rec("mmproj-F16.gguf", 3339516384),
        rec("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", 3530492736),
    ],
    "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF": [
        rec(NEMO_AC.format("IQ1_S") + ".gguf", 23510710784),
        rec(NEMO_AC.format("IQ2_S") + ".gguf", 28788947456),
        rec(NEMO_AC.format("IQ2_XXS") + ".gguf", 28946523744),
        rec(NEMO_AC.format("IQ2_M") + ".gguf", 34709497440),
        rec(NEMO_AC.format("Q3_K_M") + ".gguf", 47567111936),
        rec(NEMO_AC.format("MXFP4_MOE") + "-00001-of-00002.gguf", 31282506496),
        rec(NEMO_AC.format("MXFP4_MOE") + "-00002-of-00002.gguf", 22100037408),
        rec(NEMO_AC.format("Q4_K_M") + "-00001-of-00002.gguf", 32013086016),
        rec(NEMO_AC.format("Q4_K_M") + "-00002-of-00002.gguf", 27039804640),
        rec("mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 3375478720),
    ],
    "nokeepai/Mistral-5-Nano-95B-A7B-Unbound-GGUF": [
        rec("Mistral-5-Nano-95B-A7B-Unbound-IQ2_XXS.gguf", 29286363040),
        rec("Mistral-5-Nano-95B-A7B-Unbound-IQ2_M.gguf", 35238080416),
        rec("Mistral-5-Nano-95B-A7B-Unbound-Q2_K.gguf", 44222279584),
        rec("Q3_K_M/Mistral-5-Nano-95B-A7B-Unbound-Q3_K_M-00001-of-00002.gguf", 44848706528),
        rec("Q3_K_M/Mistral-5-Nano-95B-A7B-Unbound-Q3_K_M-00002-of-00002.gguf", 5363039360),
        rec("MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00001-of-00002.gguf", 44928393152),
        rec("MXFP4_MOE/Mistral-5-Nano-95B-A7B-Unbound-MXFP4_MOE-00002-of-00002.gguf", 8454246304),
        rec("MTP/mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf", 3530461664),
        rec("mmproj-BF16.gguf", 3375477984),
        rec("mmproj-Q8_0.gguf", 1827189984),
    ],
    "ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF": [rec("mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 5113057216)],
}


class NemoChonk(unittest.TestCase):
    """Unsloth's NemoChonk: the one size that has run, the release that has its runner, and a fit in VRAM alone."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("models", "configs", "state"):
            (self.root / d).mkdir()
        for name, val in (("HERE", self.root), ("MODELS_DIR", self.root / "models"), ("CONFIGS", self.root / "configs"),
                          ("STATE", self.root / "state"), ("models", list),
                          ("hf_files", lambda repo, refresh=False, revision=None: NEMO_HUB[repo])):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant("nemochonk-unsloth")
        self.atomic = X.variant("nemochonk-atomicchat")
        self.unbound = X.variant("nemochonk-unbound")
        self.host = {"cards": 2, "vram_use": 2 * (31.9 - 1.5) * X.GiB, "ram_use": 84 * X.GiB}

    def release(self, name: str, features: str) -> Path:
        r = self.root / "release" / name
        (r / "engine").mkdir(parents=True, exist_ok=True)
        (r / "engine/strata").touch()
        (r / "BUILDINFO").write_text(f"geometry:     flash_next qwen4_35b_a3b\nfeatures:     {features}\n")
        return r

    def need(self, e: dict, resident: float) -> dict:
        return {"family": e, "resident": resident, "conv_cache": 2 * X.GiB}

    def test_full_quant_sets_and_mmproj_extras_are_offered(self):
        ts = X.hf_sizes(self.e)
        self.assertEqual([t["tier"] for t in ts],
                         ["UD-IQ2_XXS", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q8_K_XL"])
        self.assertTrue(all(t["known"] for t in ts))
        q4 = next(t for t in ts if t["tier"] == "UD-Q4_K_XL")
        self.assertEqual(q4["id"], "xeway-nemochonk-unsloth-ud-q4-k-xl")
        self.assertEqual([x["path"] for x in X.extra_files(self.e, q4)],
                         ["mmproj-BF16.gguf", "mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"])

        ac = X.hf_sizes(self.atomic)
        self.assertEqual([t["tier"] for t in ac],
                         ["IQ1_S", "IQ2_S", "IQ2_XXS", "IQ2_M", "Q3_K_M", "MXFP4_MOE", "Q4_K_M"])
        self.assertTrue(all(t["known"] for t in ac))
        iq2m = next(t for t in ac if t["tier"] == "IQ2_M")
        self.assertEqual([x["path"] for x in X.extra_files(self.atomic, iq2m)],
                         ["mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
                          "mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"])

        ub = X.hf_sizes(self.unbound)
        self.assertEqual([t["tier"] for t in ub],
                         ["IQ2_XXS", "IQ2_M", "Q2_K", "Q3_K_M", "MXFP4_MOE"])
        self.assertTrue(all(t["known"] for t in ub))
        mx4 = next(t for t in ub if t["tier"] == "MXFP4_MOE")
        self.assertEqual(mx4["id"], "xeway-nemochonk-unbound-mxfp4-moe")
        self.assertEqual(len(mx4["files"]), 2)
        self.assertEqual([x["path"] for x in X.extra_files(self.unbound, mx4)],
                         ["mmproj-BF16.gguf", "MTP/mtp-Mistral-5-Nano-95B-A7B-Unbound-MXFP4.gguf"])

    def test_vision_modes_gated_by_nemochonk_vision_feature(self):
        old = self.release("xeway-1.2.0", "shared-pass nemochonk")
        new = self.release("xeway-1.3.0-nc", "shared-pass nemochonk nemochonk-vision")
        (new / "engine/xestrata-vision").touch()
        mm = self.root / "models/unsloth-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL/mmproj-BF16.gguf"
        mm.parent.mkdir(parents=True)
        mm.touch()
        cfg_old = {"exe": str(old / "engine/strata"),
                   "args": ["--native", str(mm.parent / "model.gguf")],
                   "vision": {"mmproj": str(mm), "gpu": False},
                   "xeway": {"family": "nemochonk-unsloth"}}
        modes_old, why_old = X.vision_modes(cfg_old)
        self.assertEqual(modes_old, ["off"])
        self.assertIn("nemochonk-vision", why_old)
        # Image generation is a separate engine (xestrata-image), available for NemoChonk whenever the release ships it.
        self.assertIn("xestrata-image", X.images_supported(cfg_old, self.e))
        (new / "engine/xestrata-image").touch()
        cfg_new = {**cfg_old, "exe": str(new / "engine/strata")}
        self.assertEqual(X.images_supported(cfg_new, self.e), "")
        self.assertEqual(X.images_supported(None, self.e), "")
        cfg_new = {**cfg_old, "exe": str(new / "engine/strata")}
        modes_new, _ = X.vision_modes(cfg_new)
        self.assertEqual(modes_new, ["off", "images"])

    def test_its_release_is_one_with_the_runner(self):
        self.release("xeway-1.1.4", "shared-pass mixed-experts")
        self.assertIsNone(X.release_for(self.e))
        self.assertIsNone(X.write_config(self.e, X.hf_sizes(self.e)[0], say=lambda s: None))
        new = self.release("xeway-1.2.0", "shared-pass nemochonk")
        self.assertEqual(X.release_for(self.e), new)

    def test_its_config_runs_there_whatever_the_other_models_use(self):
        old = self.release("xeway-1.1.4", "shared-pass")
        new = self.release("xeway-1.2.0", "shared-pass nemochonk")
        t = X.hf_sizes(self.e)[0]
        t["dir"].mkdir()
        t["drafter"].touch()
        cards = [("0000:03:00.0", "B70"), ("0000:07:00.0", "B70")]
        with mock.patch.object(X, "default_release", lambda: old), mock.patch.object(X, "_intel_cards", lambda: cards):
            self.assertEqual(X.write_config(self.e, t, say=lambda s: None), t["id"])
        import json
        cfg = json.loads((self.root / "configs" / f"{t['id']}.json").read_text())
        self.assertEqual(cfg["exe"], str(new / "engine/strata"))
        self.assertEqual(X.arg_of(cfg, "--native"), str(t["dir"] / t["files"][0]["name"]))
        self.assertEqual(X.arg_of(cfg, "--mtp-gguf"), str(t["drafter"]))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(cfg["xeway"]["family"], "nemochonk-unsloth")
        self.assertEqual((X.gpus_of(cfg), X.arg_of(cfg, "--split-device")), (2, "0000:07:00.0"))

    def test_both_families_recommend_what_the_machine_fits(self):
        # Phase 3b (Rule 6): no catalog caps on context or concurrency; par_cap is 16 (--batch N), and recommend()
        # prefers Tier 0 (all in VRAM) on the 2x 32 GB reference host before falling back to NC_SPILL.
        for e, size in ((self.e, 53382844864), (self.atomic, 34709497440)):
            self.assertNotIn("max_ctx", e)
            self.assertNotIn("max_par", e)
            self.assertEqual(X.par_cap(e), 16)
            ctx, par = X.recommend(self.need(e, size), self.host)
            ft = X.fit(self.need(e, size), self.host, ctx, par)
            self.assertEqual((ft["tier"], ft["ok"]), (0, True), ft)
            self.assertGreaterEqual(ctx, 131072)
            self.assertGreaterEqual(par, 2)

    def test_atomicchat_config_uses_the_validated_context(self):
        old = self.release("xeway-1.1.4", "shared-pass")
        new = self.release("xeway-1.2.0", "shared-pass nemochonk")
        t = next(x for x in X.hf_sizes(self.atomic) if x["tier"] == "IQ2_M")
        self.assertEqual(t["tier"], "IQ2_M")
        t["dir"].mkdir()
        t["drafter"].touch()
        cards = [("0000:03:00.0", "B70"), ("0000:07:00.0", "B70")]
        with mock.patch.object(X, "default_release", lambda: old), mock.patch.object(X, "_intel_cards", lambda: cards):
            self.assertEqual(X.write_config(self.atomic, t, say=lambda s: None), t["id"])
        import json
        cfg = json.loads((self.root / "configs" / f"{t['id']}.json").read_text())
        self.assertEqual(cfg["exe"], str(new / "engine/strata"))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(cfg["xeway"]["family"], "nemochonk-atomicchat")

    def test_the_fit_is_what_the_engine_took(self):
        # 2026-12-18, two B70s, 131,072 tokens, without the optional FP16 copies: 57.4 and 40.0 GiB
        for e, size, took in ((self.e, 53382844864, 57.4), (X.variant("nemochonk-atomicchat"), 34709497440, 40.0)):
            ft = X.fit(self.need(e, size), self.host, 131072, 1)
            self.assertAlmostEqual((size + ft["kv"]) / X.GiB + e["fixed_gib"], took, delta=0.3)
            self.assertEqual((ft["tier"], ft["fits"]), (0, True))

    def test_a_size_past_the_cards_spills_to_ram_and_refuses_when_ram_short(self):
        e = X.variant("nemochonk-atomicchat")
        ft = X.fit(self.need(e, 59.05e9), self.host, 131072, 1)          # Q4_K_M: partial per-layer spill (Tier 1)
        self.assertEqual((ft["tier"], ft["fits"], ft["ok"]), (1, True, True), ft)
        self.assertIn("NC_SPILL", ft["words"])
        # Partial spill only moves the overflow layers (~5-6 GiB), so 24 GiB RAM fits whereas 2 GiB RAM is refused.
        mid_ram = {**self.host, "ram": 32 * X.GiB, "ram_use": 24 * X.GiB}
        ft_mid = X.fit(self.need(e, 59.05e9), mid_ram, 131072, 1)
        self.assertEqual((ft_mid["tier"], ft_mid["fits"], ft_mid["ok"]), (1, True, True), ft_mid)
        self.assertLess(ft_mid["over"], 10 * X.GiB)
        low_ram = {**self.host, "ram": 8 * X.GiB, "ram_use": 2 * X.GiB}
        ft_no = X.fit(self.need(e, 59.05e9), low_ram, 131072, 1)
        self.assertFalse(ft_no["fits"] or ft_no["ok"])
        self.assertIn("RAM", ft_no["words"])

    def test_the_installed_files_are_their_own_variants(self):
        for folder, want in (("unsloth-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL", "nemochonk-unsloth"),
                             ("atomicchat-NemoChonk-Nano-95B-A7B-IQ2_M", "nemochonk-atomicchat")):
            m = {"id": "x", "cfg": {"args": ["--native", f"/m/{folder}/NemoChonk-Nano-95B-A7B-Preview-x.gguf"]}}
            self.assertEqual(X.family_of(m)["family"], want)


G_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
G_MAIN = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
G_MMPROJ = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
G_DFLASH = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
G_DFLASH_PACK = "muse-glimmer-1.5-dflash.q4_0.pack"
G_REVISION = "3fd47b689ebdc2e160b537717cae869a85e1811a"
G_PINS = {
    G_MAIN: (15686273120, "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),
    G_MMPROJ: (3852786720, "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057"),
    G_DFLASH: (1883987232, "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9"),
}
# Deliberately wrong mutable Hub metadata: the catalog's pins must be what a plan uses.
G_HUB = {G_REPO: [rec(G_MAIN, 11, hashlib.sha256(b"main hub").hexdigest()),
                  rec(G_MMPROJ, 12, hashlib.sha256(b"mmproj hub").hexdigest()),
                  rec(G_DFLASH, 13, hashlib.sha256(b"dflash hub").hexdigest()),
                  rec("Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 14),
                  rec("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 15)]}


class MuseGlimmer(unittest.TestCase):
    """The pinned multimodal catalog entry, its two release gates, and its explicitly unmeasured fit."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("models", "configs", "state"):
            (self.root / d).mkdir()
        for name, val in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                          ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                          ("STATE", self.root / "state"), ("models", list), ("template_for", lambda e: None),
                          ("hf_files", lambda repo, refresh=False, revision=None: G_HUB[repo])):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant("glimmer-unsloth")

    def release(self, name: str, features: str) -> Path:
        r = self.root / "release" / name
        (r / "engine").mkdir(parents=True, exist_ok=True)
        (r / "engine/strata").touch()
        (r / "engine/xestrata-vision").touch()
        (r / "BUILDINFO").write_text(f"geometry:     flash_next\nfeatures:     {features}\n")
        return r

    def size(self) -> dict:
        sizes = X.hf_sizes(self.e)
        self.assertEqual(len(sizes), 1)
        return sizes[0]

    def files(self, drafter: bool = False) -> dict:
        t = self.size()
        t["dir"].mkdir(parents=True, exist_ok=True)
        for name in (G_MAIN, G_MMPROJ):
            (t["dir"] / name).write_bytes(b"fake")
        if drafter:
            (t["dir"] / G_DFLASH).write_bytes(b"fake")
            (t["dir"] / G_DFLASH_PACK).write_bytes(b"fake pack")
        return t

    def config(self, t: dict) -> dict:
        import json
        return json.loads((self.root / "configs" / f"{t['id']}.json").read_text())

    def tui(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        return importlib.import_module("xeway_tui.model")

    def assert_plan(self, plan: dict, paths: tuple[str, ...]):
        by_path = {x["path"]: x for x in plan["get"]}
        self.assertEqual(set(by_path), set(paths))
        for path in paths:
            size, sha = G_PINS[path]
            self.assertEqual((by_path[path]["size"], by_path[path]["sha256"]), (size, sha))
        self.assertEqual(plan["bytes"], sum(G_PINS[path][0] for path in paths))

    def test_group_quant_family_matching_and_pins(self):
        self.assertIs(X.variant("glimmer"), self.e)
        self.assertIn("glimmer", [g[0] for g in X.GROUPS])
        self.assertEqual(self.e["arch"], "muse-glimmer")
        t = self.size()
        self.assertEqual(t["tier"], "UD-Q4_K_XL")
        self.assertEqual(t["id"], "xeway-glimmer-unsloth-ud-q4-k-xl")
        self.assertEqual([x["path"] for x in t["files"]], [G_MAIN])
        self.assertEqual((t["files"][0]["size"], t["files"][0]["sha256"]), G_PINS[G_MAIN])
        self.assertEqual(t["download"], G_PINS[G_MAIN][0])
        self.assertFalse(t["known"])                 # pinned does not mean tested
        m = {"id": "x", "cfg": {"args": ["--native", str(t["dir"] / G_MAIN)]}}
        self.assertIs(X.family_of(m), self.e)
        self.assertEqual(X.quant_of(m), "UD-Q4_K_XL")

    def test_plain_needs_gate_refuses_fetch_and_config(self):
        self.release("xeway-1.2.0", "shared-pass")
        t = self.size()
        self.assertIsNone(X.release_for(self.e))
        said = []
        self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertIn("nothing downloaded", said[-1])
        self.assertFalse(t["dir"].exists())
        said.clear()
        self.assertIsNone(X.write_config(self.e, t, say=said.append))
        self.assertIn("glimmer", said[-1])
        self.assertFalse((self.root / "configs" / f"{t['id']}.json").exists())

    def test_fetch_plan_pins_mmproj_and_separately_gates_dflash(self):
        rel = self.release("xeway-1.3.0", "glimmer")
        t = self.size()
        self.assert_plan(X.fetch_plan(self.e, t), (G_MAIN, G_MMPROJ))
        (rel / "BUILDINFO").write_text("geometry:     flash_next\nfeatures:     glimmer glimmer-dflash\n")
        self.assert_plan(X.fetch_plan(self.e, t), (G_MAIN, G_MMPROJ, G_DFLASH))

    def test_config_uses_feature_release_mmproj_and_marks_unmeasured(self):
        self.release("xeway-1.2.0", "shared-pass")
        new = self.release("xeway-1.3.0", "glimmer")
        t = self.files()
        self.assertEqual(X.release_for(self.e), new)
        self.assertEqual(X.write_config(self.e, t, say=lambda s: None), t["id"])
        cfg = self.config(t)
        self.assertEqual(cfg["exe"], str(new / "engine/strata"))
        self.assertEqual(X.arg_of(cfg, "--native"), str(t["dir"] / G_MAIN))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "1048576")   # metadata ceiling, not a validated limit
        self.assertNotIn("parallel", cfg)
        self.assertEqual(cfg["vision"]["mmproj"], str(t["dir"] / G_MMPROJ))
        self.assertIn("--vision", cfg["args"])
        # Glimmer vision_cfg: CPU reader, smart_resize budget 4096, no min_tokens, 1.5 video defaults
        self.assertIs(cfg["vision"]["gpu"], False)
        self.assertEqual(cfg["vision"]["max_tokens"], 4096)
        self.assertEqual(cfg["vision"]["min_tokens"], 0)
        self.assertIs(cfg["vision"]["glimmer"], True)
        self.assertEqual(cfg["vision"]["video"]["enabled"], True)
        self.assertEqual(cfg["vision"]["video"]["fps"], 2.0)
        self.assertEqual(cfg["vision"]["video"]["max_frames"], 600)
        self.assertEqual(cfg["vision"]["video"]["frame_tokens"], 256)
        self.assertNotIn("--spec-draft-model", cfg["args"])
        self.assertEqual(cfg["xeway"]["family"], "glimmer-unsloth")
        self.assertIn("unmeasured", cfg["xeway"]["memory_status"])
        self.assertIn("gated", cfg["xeway"]["drafter"]["status"])
        self.assertNotIn("path", cfg["xeway"]["drafter"])

    def test_dflash_feature_configures_the_converted_pack_as_unverified(self):
        self.release("xeway-1.3.0", "glimmer glimmer-dflash")
        t = self.files(drafter=True)
        self.assertEqual(X.write_config(self.e, t, say=lambda s: None), t["id"])
        cfg = self.config(t)
        self.assertEqual(X.arg_of(cfg, "--draft"), "dflash2")
        self.assertEqual(X.arg_of(cfg, "--draft-model"), str(t["drafter_pack"]))
        self.assertNotIn("--spec-draft-model", cfg["args"])
        self.assertNotIn("--spec-type", cfg["args"])
        self.assertIn("not validated", cfg["xeway"]["drafter"]["status"])
        self.assertEqual(cfg["xeway"]["drafter"]["path"], str(t["drafter_pack"]))
        self.assertEqual(cfg["xeway"]["drafter"]["source"], str(t["drafter"]))
        features = dict(self.tui().features(X, self.e))
        self.assertTrue(features["DFlash drafts"])
        self.assertTrue(features["Video"])

    def test_dflash_config_refuses_a_missing_generated_pack(self):
        self.release("xeway-1.3.0", "glimmer glimmer-dflash")
        t = self.files(drafter=True)
        t["drafter_pack"].unlink()
        said = []
        self.assertIsNone(X.write_config(self.e, t, say=said.append))
        self.assertIn(G_DFLASH_PACK, said[-1])
        self.assertFalse((self.root / "configs" / f"{t['id']}.json").exists())

    def test_dflash_pack_conversion_is_atomic_and_checked(self):
        rel = self.release("xeway-1.3.0", "glimmer glimmer-dflash")
        (rel / "tools").mkdir()
        (rel / "tools/dflash2_pack.py").touch()
        t = self.files(drafter=True)
        t["drafter_pack"].unlink()
        e = dict(self.e)
        e["drafter_pack_size"] = 4096       # a minimal index-only DF2P for this host-side test

        def fake_run(cmd, **kwargs):
            out = Path(cmd[cmd.index("--from-gguf") + 2])
            lines = [f"cfg {k} {v}" for k, v in e["drafter_pack_cfg"].items()] + ["end"]
            js = ("\n".join(lines) + "\n").encode()
            js += b" " * ((-(len(js) + 12)) % 4096)
            out.write_bytes(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            self.assertEqual(out.stat().st_size, 4096)
            return X.subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(X.subprocess, "run", side_effect=fake_run) as run:
            self.assertIsNone(X.build_drafter_pack(e, t, rel, say=lambda s: None))
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--source") + 1], f"{G_REPO} {G_REVISION[:8]}")
        self.assertIn("--q4_0", cmd)
        self.assertNotIn("--mask-token", cmd)       # the converter reads tokenizer.ggml.mask_token_id itself
        self.assertTrue(X.drafter_pack_current(e, t, rel))

        before = t["drafter_pack"].read_bytes()
        e["drafter_pack_size"] = 4097             # force reconversion, then reject the new file's size
        with mock.patch.object(X.subprocess, "run", side_effect=fake_run):
            error = X.build_drafter_pack(e, t, rel, say=lambda s: None)
        self.assertIn("expected 4097", error)
        self.assertEqual(t["drafter_pack"].read_bytes(), before)
        self.assertFalse(t["drafter_pack"].with_name(t["drafter_pack"].name + ".tmp").exists())

    def test_unmeasured_fit_and_tui_invent_no_figures(self):
        for key in ("kv_token", "seq_gib", "fixed_gib", "max_par"):
            self.assertNotIn(key, self.e)
        need = {"family": self.e, "resident": G_PINS[G_MAIN][0], "conv_cache": 0}
        ft = X.fit(need, {}, 1048576, 1)
        self.assertTrue(ft["unknown"])
        self.assertIsNone(ft["kv"])
        self.assertIsNone(ft["share"])
        self.assertIsNone(ft["over"])
        self.assertEqual(X.recommend(need, {}), (0, 0))
        M = self.tui()
        wz = object.__new__(M.Wizard)             # the params gauge must not receive None KV figures
        wz.e, wz.f, wz.X = self.e, {"gpus": 1, "ctx": 4096, "par": 1}, X
        wz.need, wz.host_now = lambda: need, lambda: {}
        self.assertIsNone(wz.fit_now())
        self.assertEqual(wz.summary("params"), "4K x 1")
        badge = M.quant_fit(X, self.e, {"resident": G_PINS[G_MAIN][0]}, {"cards": 1})
        self.assertEqual((badge["short"], badge["ctx"], badge["par"]), ("1 card", 0, 0))
        self.assertEqual(badge["sym"], "?")
        self.assertIn("runtime memory is unmeasured", badge["words"])
        self.assertEqual(M.card_counts(X, self.e, 2), [1])
        features = dict(M.features(X, self.e))
        self.assertFalse(features["Batching"])
        self.assertFalse(features["DFlash drafts"])

D_UNSLOTH = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
D_GSQ = "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
D_ATOMIC = "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF"
# the real shard sizes of the unsloth UD-IQ1_S build (bytes), so the split's arithmetic is the real one
D_IQ1_S = [5782365, 49707334240, 49292779104, 40803169120, 110595290592]
D_HUB = {
    D_UNSLOTH: [rec(f"UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{i:05d}-of-00005.gguf", n)
                for i, n in enumerate(D_IQ1_S, 1)],
    D_GSQ: [rec(f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{t}-{i:05d}-of-00005.gguf", 10)
            for t in ("IQ1_S", "IQ1_M", "IQ2_XXS") for i in range(1, 6)],
    D_ATOMIC: [rec(f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{t}-{i:05d}-of-00007.gguf", 10)
               for t in ("Q2_K-Fast", "IQ2_XS-Engram-Q2_K") for i in range(1, 8)] +
              [rec(f"Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-{i:05d}-of-00007.gguf", 10)
               for i in range(1, 8)],
}


class DeepSeek41(unittest.TestCase):
    """DeepSeek-V4.1-Flash-1214: the measured dense/expert split, the two engine gaps that gate it, and the fit that
    lets a 250 GB build run on one card.  docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md holds the record."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for d in ("models", "configs", "state"):
            (self.root / d).mkdir()
        for name, val in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                          ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                          ("STATE", self.root / "state"), ("models", list), ("template_for", lambda e: None),
                          ("hf_files", lambda repo, refresh=False, revision=None: D_HUB[repo])):
            patch = mock.patch.object(X, name, val)
            patch.start()
            self.addCleanup(patch.stop)

    def release(self, features: str) -> Path:
        r = self.root / "release" / "xeway-1.4.0"
        (r / "engine").mkdir(parents=True, exist_ok=True)
        (r / "engine/strata").touch()
        (r / "BUILDINFO").write_text(f"geometry:     flash_next\nfeatures:     {features}\n")
        return r

    def size(self, family: str, tier: str) -> dict:
        return next(t for t in X.hf_sizes(X.variant(family)) if t["tier"] == tier)

    def test_the_family_is_listed_with_its_engine_feature(self):
        e = X.variant("ds41")
        self.assertEqual(e["family"], "ds41-unsloth")
        self.assertIn("ds41", [g[0] for g in X.GROUPS])
        self.assertEqual((e["arch"], e["needs"], e["max_par"], e["max_ctx"]), ("deepseek41", "deepseek41", 1, 1048576))
        self.assertEqual(len(X.variants("ds41")), 4)
        self.assertIn("ds41-autoround-native", [v["family"] for v in X.variants("ds41")])

    def test_a_sizes_dense_table_and_experts_come_from_the_measured_split(self):
        t = self.size("ds41-unsloth", "UD-IQ1_S")
        self.assertEqual([x["path"] for x in t["files"]][0],
                         "UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf")
        self.assertEqual(t["download"], sum(D_IQ1_S))
        self.assertEqual(t["resident"], int(6.66 * X.GiB))          # the dense path, measured from the tensor tables
        self.assertEqual(t["ple"], int(103.00 * X.GiB))             # the Engram table in the shards
        self.assertEqual(t["experts"], t["download"] - t["resident"] - t["ple"])
        self.assertGreater(t["experts"], 120e9)

    def test_the_q1_0_size_is_not_offered(self):
        # 52 of IQ1_S's 120 expert tensors are Q1_0: a type this engine has no block geometry or decoder for
        self.assertEqual([t["tier"] for t in X.hf_sizes(X.variant("ds41-gsq"))], ["IQ1_M", "IQ2_XXS"])
        self.assertNotIn("IQ1_S", X.variant("ds41-gsq")["quants"])

    def test_a_separate_engram_is_a_part_its_config_names(self):
        e = X.variant("ds41-gsq")
        t = self.size("ds41-gsq", "IQ1_M")
        self.assertEqual(len(t["parts"]), 1)
        repo, path, size, sha, dst = t["parts"][0]
        self.assertEqual((repo, path), (D_GSQ, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"))
        self.assertEqual((size, sha), (110595290720, "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a"))
        self.assertEqual(dst.name, path)
        self.assertEqual(t["ple"], 0)                                      # the table is not in the shards
        self.assertEqual(t["experts"], max(0, t["download"] - t["resident"]))
        # a release with the runner but not --engram-gguf: its engine would ignore the flag, so no config
        self.release("deepseek41")
        said = []
        self.assertIsNone(X.write_config(e, t, say=said.append))
        self.assertIn("deepseek41-engram", said[-1])
        self.assertFalse((self.root / "configs" / f"{t['id']}.json").exists())
        # a release that lists it: the config names the part beside the shards
        self.release("deepseek41 deepseek41-engram")
        t["dir"].mkdir(parents=True, exist_ok=True)
        for x in t["files"]:
            (t["dir"] / x["name"]).write_bytes(b"fake")
        for p in t["parts"]:
            p[4].write_bytes(b"fake")
        self.assertEqual(X.write_config(e, t, say=lambda s: None), t["id"])
        cfg = __import__("json").loads((self.root / "configs" / f"{t['id']}.json").read_text())
        self.assertEqual(X.arg_of(cfg, "--engram-gguf"), str(t["parts"][0][4]))
        self.assertNotIn("--ple-gguf", cfg["args"])

    def test_the_engram_part_missing_beside_the_shards_writes_no_config(self):
        self.release("deepseek41 deepseek41-engram")
        e = X.variant("ds41-gsq")
        t = self.size("ds41-gsq", "IQ2_XXS")
        t["dir"].mkdir(parents=True, exist_ok=True)
        for x in t["files"]:
            (t["dir"] / x["name"]).write_bytes(b"fake")
        said = []
        self.assertIsNone(X.write_config(e, t, say=said.append))     # the table was not downloaded: no config
        self.assertIn("Engram", said[-1])
        self.assertFalse((self.root / "configs" / f"{t['id']}.json").exists())

    def test_its_native_pack_entry_reports_dense_engram_and_tier_rows(self):
        e = X.variant("ds41-autoround-native")
        self.assertEqual((e["kind"], e["local"], e["local_kind"], e["tier"]),
                         ("native", True, "native-pack", "MXFP4"))
        self.assertEqual(list(e["quants"]), ["MXFP4", "INT3", "INT2"])
        self.assertNotIn("prebuilt_repo", e["native_pack"])
        self.assertEqual((e["resident_bytes"], e["ple"], e["max_par"], e["spill_experts"]),
                         (9770947008, 188.8331327587366, 1, True))
        rows = X.local_sizes(e)
        self.assertEqual([t["tier"] for t in rows], ["MXFP4", "INT3", "INT2"])
        for t in rows:
            self.assertFalse(t["installed"])
            self.assertEqual(t["resident"], 9770947008)               # dense path only; experts are spilled by design
            self.assertEqual(t["ple"], int(188.8331327587366 * X.GiB))
            self.assertGreater(t["experts"], 100e9)                   # estimated from the tier's catalog pack_bytes

    def test_its_release_is_one_with_the_runner(self):
        e = X.variant("ds41-unsloth")
        self.release("shared-pass")
        self.assertIsNone(X.release_for(e))
        said = []
        self.assertIsNone(X.fetch(e, self.size("ds41-unsloth", "UD-IQ1_S"), say=said.append))
        self.assertIn("deepseek41", said[-1])
        self.release("deepseek41 deepseek41")
        self.assertEqual(X.release_for(e).name, "xeway-1.4.0")

    def test_the_config_is_the_plain_runner_with_its_own_sampling(self):
        rel = self.release("deepseek41")
        e = X.variant("ds41-unsloth")
        t = self.size("ds41-unsloth", "UD-IQ1_S")
        t["dir"].mkdir(parents=True)
        for x in t["files"]:
            (t["dir"] / x["name"]).write_bytes(b"fake")
        self.assertEqual(X.write_config(e, t, say=lambda s: None), t["id"])
        cfg = __import__("json").loads((self.root / "configs" / f"{t['id']}.json").read_text())
        self.assertEqual(cfg["exe"], str(rel / "engine/strata"))
        self.assertEqual(X.arg_of(cfg, "--native"), str(t["dir"] / t["files"][0]["name"]))
        self.assertEqual(X.arg_of(cfg, "--max-context"), "131072")
        self.assertEqual(X.arg_of(cfg, "--spec"), "0")               # no drafter wired for DeepSeek's DSpark yet
        self.assertIn("--mmap-experts", cfg["args"])
        self.assertIn("--expert-cache", cfg["args"])
        self.assertNotIn("--ple-gguf", cfg["args"])                  # the table is in the shards: the engine finds it
        self.assertNotIn("--engram-gguf", cfg["args"])
        self.assertNotIn("--vision", cfg["args"])
        self.assertNotIn("parallel", cfg)
        self.assertEqual(cfg["sampling"], {"temperature": 1.0, "top_p": 1.0})
        self.assertEqual(cfg["xeway"]["family"], "ds41-unsloth")

    def test_an_installed_folder_is_its_own_variant(self):
        for folder, want in (("unsloth-DeepSeek-V4.1-Flash-1214-UD-IQ1_S", "ds41-unsloth"),
                             ("ista-DeepSeek-V4.1-Flash-1214-IQ2_XXS", "ds41-gsq"),
                             ("atomicchat-DeepSeek-V4.1-Flash-1214-Q2_K-Fast", "ds41-atomic")):
            m = {"id": "x", "cfg": {"args": ["--native", f"/m/{folder}/DeepSeek-V4.1-Flash-1214-x-00001-of-00005.gguf"]}}
            self.assertEqual(X.family_of(m)["family"], want)

    def test_the_split_lets_a_250_gb_build_run_on_one_card(self):
        e = X.variant("ds41-unsloth")
        t = self.size("ds41-unsloth", "UD-IQ1_S")
        need = {"family": e, "resident": t["resident"], "experts": t["experts"], "download": t["download"],
                "ple": t["ple"], "conv_cache": 0}
        one = {"cards": 1, "vram": 32 * X.GiB, "vram_use": 30.5 * X.GiB, "ram": 96 * X.GiB,
               "ram_use": 88 * X.GiB, "card_vram": 32 * X.GiB, "one_card": True}
        ft = X.fit(need, one, 1048576, 1)
        self.assertTrue(ft["fits"] and ft["ok"], ft)
        self.assertEqual(ft["tier"], 2)                              # the experts stream from the SSD
        self.assertIn("SSD", ft["words"])
        self.assertAlmostEqual(ft["kv"] / X.GiB, 6400 * 1048576 / X.GiB, places=3)
        small = {**one, "vram": 12 * X.GiB, "vram_use": 10.5 * X.GiB, "card_vram": 12 * X.GiB}
        self.assertEqual(X.fit(need, small, 1048576, 1)["tier"], 3)  # dense + 1M of KV past a 12 GB card
        self.assertTrue(X.fit(need, small, 131072, 1)["fits"])

    def test_the_cards_scale_with_the_machine(self):
        e = X.variant("ds41-unsloth")
        t = self.size("ds41-unsloth", "UD-IQ1_S")
        need = {"family": e, "resident": t["resident"], "experts": t["experts"], "download": t["download"],
                "ple": t["ple"], "conv_cache": 0}
        two = {"cards": 2, "vram": 64 * X.GiB, "vram_use": 61 * X.GiB, "ram": 128 * X.GiB,
               "ram_use": 120 * X.GiB, "card_vram": 32 * X.GiB}
        self.assertEqual(X.gpu_choices({"args": []}, need, two)[0], [1, 2])
        self.assertEqual(X.recommend(need, two)[1], 1)               # one chat: the engine's DS4.1 block has no slots


if __name__ == "__main__":
    unittest.main()

    unittest.main()


class TotalsSidecars(unittest.TestCase):
    def test_totals_files_are_not_counted_as_installed_models(self):
        with tempfile.TemporaryDirectory() as d:
            configs = Path(d)
            cfg = {"exe": "/x/strata", "args": ["--native", "/m/model.gguf"], "xeway": {"family": "ds41-unsloth"}}
            (configs / "xeway-model.json").write_text(__import__("json").dumps(cfg))
            (configs / "xeway-model.totals.json").write_text(__import__("json").dumps({"requests": 3}))
            with mock.patch.object(X, "CONFIGS", configs):
                ms = X.models()
                self.assertEqual([m["id"] for m in ms], ["xeway-model"])
                groups = X.model_groups(ms)
                self.assertEqual(len(groups), 1)
                self.assertEqual(groups[0]["base"]["id"], "xeway-model")

    def test_cleanup_removes_only_sidecars_of_models_not_on_the_machine(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configs, models = root / "configs", root / "models"
            configs.mkdir()
            models.mkdir()
            present = models / "present"
            present.mkdir()
            missing = models / "missing"
            # config whose model is here keeps its sidecar
            (configs / "xeway-present.json").write_text(__import__("json").dumps(
                {"exe": "/x/strata", "args": ["--native", str(present / "model.gguf")]}))
            (configs / "xeway-present.totals.json").write_text("{}")
            # config whose model files are gone loses its sidecar
            (configs / "xeway-gone.json").write_text(__import__("json").dumps(
                {"exe": "/x/strata", "args": ["--native", str(missing / "model.gguf")]}))
            (configs / "xeway-gone.totals.json").write_text("{}")
            # sidecar with no config left is removed too
            (configs / "xeway-orphan.totals.json").write_text("{}")
            said = []
            with mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "MODELS_DIR", models), \
                    mock.patch.object(X, "PACKS_DIR", root / "packs"), \
                    mock.patch.object(X, "servers", return_value=[]):
                removed = X.cleanup_orphan_sidecars(say=said.append)
            self.assertEqual(sorted(p.name for p in removed),
                             ["xeway-gone.totals.json", "xeway-orphan.totals.json"])
            self.assertTrue((configs / "xeway-present.totals.json").is_file())
            self.assertFalse((configs / "xeway-gone.totals.json").exists())
            self.assertFalse((configs / "xeway-orphan.totals.json").exists())
            self.assertTrue(any("xeway-gone.totals.json" in line for line in said))

    def test_cleanup_keeps_a_running_models_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            configs = Path(d)
            (configs / "xeway-running.totals.json").write_text("{}")
            with mock.patch.object(X, "CONFIGS", configs), \
                    mock.patch.object(X, "servers", return_value=[{"id": "xeway-running"}]):
                self.assertEqual(X.cleanup_orphan_sidecars(say=lambda _s: None), [])
            self.assertTrue((configs / "xeway-running.totals.json").is_file())

class ConversationCacheCleanup(unittest.TestCase):
    def test_cleanup_removes_orphan_and_missing_model_conversation_caches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configs, models, state = root / "configs", root / "models", root / "state"
            for x in (configs, models, state):
                x.mkdir()
            present_model = models / "present"
            present_model.mkdir()
            (present_model / "model.gguf").write_bytes(b"m")
            present_cache = state / "conv-save-present"
            present_cache.mkdir()
            (present_cache / "a.xsc").write_bytes(b"x" * 1024)
            (state / "conv-save-present.imgs").write_bytes(b"i")
            missing_cache = state / "conv-save-missing"
            missing_cache.mkdir()
            (missing_cache / "b.xsc").write_bytes(b"y" * 2048)
            orphan = state / "conv-save-orphan"
            orphan.mkdir()
            (orphan / "c.xsc").write_bytes(b"z" * 4096)
            old_layout = state / "conv-save-present-tensor"
            old_layout.mkdir()

            def cfg(native, conv):
                return {"exe": "/x/strata", "args": ["--native", str(native), "--conversation-save", str(conv)]}

            (configs / "xeway-present.json").write_text(__import__("json").dumps(
                cfg(present_model / "model.gguf", present_cache)))
            (configs / "xeway-missing.json").write_text(__import__("json").dumps(
                cfg(models / "gone" / "model.gguf", missing_cache)))
            said = []
            with mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "MODELS_DIR", models), \
                    mock.patch.object(X, "PACKS_DIR", root / "packs"), mock.patch.object(X, "STATE", state), \
                    mock.patch.object(X, "servers", return_value=[]):
                removed = X.cleanup_orphan_conversation_caches(say=said.append)
            self.assertEqual(sorted(p.name for p in removed),
                             ["conv-save-missing", "conv-save-orphan", "conv-save-present-tensor"])
            self.assertTrue((present_cache / "a.xsc").is_file())
            self.assertTrue((state / "conv-save-present.imgs").is_file())
            self.assertFalse(missing_cache.exists())
            self.assertFalse(orphan.exists())
            self.assertFalse(old_layout.exists())
            self.assertTrue(any("conv-save-missing" in line and "model files are not" in line for line in said))
            self.assertTrue(any("conv-save-present-tensor" in line and "no current model config" in line
                                for line in said))

    def test_cleanup_keeps_a_running_models_conversation_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configs, state = root / "configs", root / "state"
            configs.mkdir()
            state.mkdir()
            cache = state / "conv-save-running"
            cache.mkdir()
            (cache / "a.xsc").write_bytes(b"x")
            (configs / "xeway-running.json").write_text(__import__("json").dumps(
                {"exe": "/x/strata", "args": ["--native", str(root / "gone" / "m.gguf"),
                                              "--conversation-save", str(cache)]}))
            with mock.patch.object(X, "CONFIGS", configs), mock.patch.object(X, "STATE", state), \
                    mock.patch.object(X, "MODELS_DIR", root / "models"), mock.patch.object(X, "PACKS_DIR", root / "packs"), \
                    mock.patch.object(X, "servers", return_value=[{"id": "xeway-running"}]):
                self.assertEqual(X.cleanup_orphan_conversation_caches(say=lambda _s: None), [])
            self.assertTrue(cache.is_dir())

