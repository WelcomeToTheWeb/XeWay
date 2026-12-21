"""xeway's catalog against a repository's file list, without the Hub or a GPU: the Qwen4-35B-A3B variants whose n-gram
table is shared (ISTA-DASLab keeps it once for every size, UkisAI's is Unsloth's own file).
Run: python3 -m unittest discover -s tests"""
import hashlib
import importlib.machinery
import importlib.util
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
                          ("hf_files", lambda repo, refresh=False: HUB[repo]), ("models", list)):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.gsq, self.swift = X.variant("qwen4-35b-gsq"), X.variant("qwen4-35b-swift")
        self.unbound = X.variant("qwen4-35b-unbound")

    def size(self, e: dict, tier: str) -> dict:
        return next(t for t in X.hf_sizes(e) if t["tier"] == tier)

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
NEMO_HUB = {
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF":
        [rec(NEMO.format("UD-Q4_K_XL", 1), 49524185280), rec(NEMO.format("UD-Q4_K_XL", 2), 3858659584),
         rec(NEMO.format("UD-Q8_K_XL", 1), 49963182176), rec(NEMO.format("UD-Q8_K_XL", 2), 8061577568),
         rec("mmproj-F16.gguf", 3), rec("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", 4)],
    "AtomicChat/NemoChonk-Nano-95B-A7B-GGUF": [
        rec("NemoChonk-Nano-95B-A7B-Preview-IQ2_M/NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf", 34709497440)],
    "ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF": [rec("mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 5)],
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
                          ("hf_files", lambda repo, refresh=False: NEMO_HUB[repo])):
            p = mock.patch.object(X, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.e = X.variant("nemochonk-unsloth")
        self.atomic = X.variant("nemochonk-atomicchat")
        self.host = {"cards": 2, "vram_use": 2 * (31.9 - 1.5) * X.GiB, "ram_use": 84 * X.GiB}

    def release(self, name: str, features: str) -> Path:
        r = self.root / "release" / name
        (r / "engine").mkdir(parents=True)
        (r / "engine/strata").touch()
        (r / "BUILDINFO").write_text(f"geometry:     flash_next qwen4_35b_a3b\nfeatures:     {features}\n")
        return r

    def need(self, e: dict, resident: float) -> dict:
        return {"family": e, "resident": resident, "conv_cache": 2 * X.GiB}

    def test_only_the_size_that_has_run_is_offered(self):
        ts = X.hf_sizes(self.e)
        self.assertEqual([t["tier"] for t in ts], ["UD-Q4_K_XL"])
        self.assertEqual(ts[0]["id"], "xeway-nemochonk-unsloth-ud-q4-k-xl")
        self.assertEqual([x["path"] for x in X.extra_files(self.e, ts[0])],
                         ["mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"])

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
        # no catalog caps on context or concurrency: the recommendation is bounded by this host's fit and by the
        # engine's NC_SLOTS slots (par_cap), so the smaller size reaches a larger context at two chats
        for e, size, want in ((self.e, 53382844864, (131072, 2)), (self.atomic, 34709497440, (262144, 2))):
            self.assertNotIn("max_ctx", e)
            self.assertNotIn("max_par", e)
            self.assertEqual(X.par_cap(e), 2)
            self.assertEqual(X.recommend(self.need(e, size), self.host), want)

    def test_atomicchat_config_uses_the_validated_context(self):
        old = self.release("xeway-1.1.4", "shared-pass")
        new = self.release("xeway-1.2.0", "shared-pass nemochonk")
        t = X.hf_sizes(self.atomic)[0]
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

    def test_a_size_past_the_cards_never_goes_to_ram(self):
        e = X.variant("nemochonk-atomicchat")
        ft = X.fit(self.need(e, 59.05e9), self.host, 131072, 1)          # Q4_K_M
        self.assertFalse(ft["fits"] or ft["ok"])
        self.assertIn("too big for the cards", ft["words"])

    def test_the_installed_files_are_their_own_variants(self):
        for folder, want in (("unsloth-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL", "nemochonk-unsloth"),
                             ("atomicchat-NemoChonk-Nano-95B-A7B-IQ2_M", "nemochonk-atomicchat")):
            m = {"id": "x", "cfg": {"args": ["--native", f"/m/{folder}/NemoChonk-Nano-95B-A7B-Preview-x.gguf"]}}
            self.assertEqual(X.family_of(m)["family"], want)


if __name__ == "__main__":
    unittest.main()
