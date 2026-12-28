"""Host-only Engram accounting tests: the per-shard mmap declaration of the pinned Hy4.1-Flash Q4_K_M artifact,
its fail-closed pins, and the resident_streamed opt-in that leaves the declared table's bytes out of the fit while
every undeclared tier and the opt-out path keep every byte.  No weights, network, GPU or engine.
Run: python3 -m unittest discover -s tests -p 'test_engram_accounting.py'"""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / bytes([120, 101, 119, 97, 121]).decode()
sys.argv = [CLI.name]
_loader = importlib.machinery.SourceFileLoader("hy41_engram_accounting", str(CLI))
_spec = importlib.util.spec_from_loader("hy41_engram_accounting", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

sys.path.insert(0, str(ROOT))
M = importlib.import_module(bytes([120, 101, 119, 97, 121]).decode() + "_tui.model")   # noqa: E402

GiB = 2 ** 30
TABLE = 63360615936            # per_layer_token_embd.weight: the large Engram table's payload, in bytes
SMALL = 100982784              # the 24 small engram_* projections, in the first shard
HEADER = 192                   # the table's own header/alignment, inside the second shard
FIRST = "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
SECOND = "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
ARTIFACT = 104986517536 + 63360616128          # the pinned two-shard artifact, 168347133664 B
REMAINDER = ARTIFACT - TABLE                   # every byte but the table, 104986517728 B


def rec(path: str, size: int, oid: str) -> dict:
    return {"type": "file", "path": path, "size": size, "lfs": {"oid": oid}}


def host(cards: int, card_gib: int = 32, ram_gib: int = 0) -> dict:
    card = card_gib * GiB
    usable = card - 3 * GiB // 2
    return {"cards": cards, "card_vram": card, "vram": card * cards, "vram_use": usable * cards,
            "ram": ram_gib * GiB, "ram_use": ram_gib * GiB}


class EngramAccounting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "packs", "configs", "state"):
            (self.root / name).mkdir()
        self.files = [rec(name, size, sha) for name, (size, sha) in X.HY41FLASH_PINS.items()]

        def fake_files(repo, refresh=False, revision=None):
            return self.files

        for name, value in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                            ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                            ("STATE", self.root / "state"), ("models", list), ("hf_files", fake_files)):
            patch = mock.patch.object(X, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.e = X.variant("hy41flash-angelslim")
        self.tiers = {t["tier"]: t for t in X.hf_sizes(self.e)}

    def family(self, mutate) -> dict:
        """A copy of the family entry with its Q4_K_M declaration changed; the pins stay as shipped."""
        e = json.loads(json.dumps(self.e))
        mutate(e["mmap_streamed"]["Q4_K_M"])
        return e

    def snapshot(self, e: dict, cards: int, card_gib: int, ram_gib: int) -> dict:
        """Every fit and card figure this family makes for a host: artifact bytes, counts, words and choices."""
        host_ = host(cards, card_gib, ram_gib)
        cfg = {"args": ["--native", f"/models/{FIRST}"]}
        out = {}
        for t in X.hf_sizes(e):
            need = M.need_of(e, t)
            ft = X.artifact_fit(need, host_, cards)
            counts, why = M.quant_counts(X, e, t, host_)
            qf = M.quant_fit(X, e, t, host_)
            choices, choices_why = X.gpu_choices(cfg, need, host_)
            ft4 = X.fit(need, host_, 32768, 1)
            out[t["tier"]] = {"download": t["download"], "resident": t["resident"], "known": t.get("known"),
                              "artifact_fit": {k: ft[k] for k in ("tier", "over", "fits", "ok", "unknown", "words")},
                              "counts": counts, "why": why,
                              "quant_fit": {k: qf[k] for k in ("sym", "short", "words", "gpus")},
                              "choices": choices, "choices_why": choices_why,
                              "fit": {k: ft4[k] for k in ("tier", "fits", "ok", "unknown", "words")}}
        return out

    def test_the_pinned_artifact_declares_the_exact_engram_bytes(self):
        acc = X.mmap_accounting(self.e, "Q4_K_M")
        self.assertTrue(acc["informational"])
        self.assertEqual(acc["tier"], "Q4_K_M")
        self.assertEqual(acc["artifact"], ARTIFACT)
        self.assertEqual(acc["streamed"], TABLE)
        self.assertEqual(acc["remainder"], REMAINDER)
        self.assertEqual(acc["held"], SMALL + HEADER)
        shards = {s["file"]: s for s in acc["shards"]}
        self.assertEqual(set(shards), {FIRST, SECOND})
        self.assertEqual(shards[SECOND]["mapped"], {"per_layer_token_embd.weight": TABLE})
        self.assertEqual(shards[SECOND]["held"], {"table_header_and_alignment": HEADER})
        self.assertEqual(shards[SECOND]["bytes"], 63360616128)
        # the second shard is the table's payload plus its 192 bytes, exactly: no header or padding is excluded
        self.assertEqual(sum(shards[SECOND]["mapped"].values()) + sum(shards[SECOND]["held"].values()),
                         shards[SECOND]["bytes"])
        self.assertEqual(shards[FIRST]["mapped"], {})
        self.assertEqual(shards[FIRST]["held"], {"engram_small_tensors": SMALL})
        self.assertEqual(shards[FIRST]["bytes"], 104986517536)
        # the remainder is the first shard plus that header: the small projections never leave it
        self.assertEqual(acc["remainder"], shards[FIRST]["bytes"] + HEADER)
        self.assertAlmostEqual(100 * TABLE / ARTIFACT, 37.636884309809474, places=9)
        self.assertAlmostEqual(100 * (TABLE + SMALL) / ARTIFACT, 37.69686916479462, places=9)

    def test_every_shard_declaration_carries_its_pin(self):
        acc = X.mmap_accounting(self.e, "Q4_K_M")
        self.assertEqual({s["file"] for s in acc["shards"]}, {FIRST, SECOND})
        for s in acc["shards"]:
            self.assertEqual(s["pin"], X.HY41FLASH_PINS[s["file"]])
            self.assertEqual(s["bytes"], X.HY41FLASH_PINS[s["file"]][0])

    def test_unknown_and_unverified_artifacts_get_no_declaration(self):
        for tier in ("IQ2_AH", "IQ2_CH", "Q3_K", "SPARK", "Q9_K_M"):
            with self.subTest(tier=tier):
                self.assertIsNone(X.mmap_accounting(self.e, tier))
        self.assertEqual(list(X.HY41FLASH_MMAP), ["Q4_K_M"])     # SPARK is DGX Spark only: no Intel declaration
        self.assertEqual(set(self.tiers), {"IQ2_AH", "IQ2_CH", "Q3_K", "Q4_K_M", "SPARK"})

    def test_invalid_present_declarations_raise(self):
        self.assertEqual(X.mmap_accounting(self.e, "Q4_K_M")["streamed"], TABLE)     # the shipped one holds
        sha = X.HY41FLASH_PINS[SECOND][1]
        shipped = json.loads(json.dumps(X.HY41FLASH_MMAP["Q4_K_M"]))
        cases = (
            ("another pin size", {SECOND: {**shipped[SECOND], "pin": (63360616129, sha)}}),
            ("another pin hash", {SECOND: {**shipped[SECOND], "pin": (63360616128, "0" * 64)}}),
            ("a pin that is missing", {SECOND: {**shipped[SECOND], "pin": None}}),
            ("a shard that is not pinned",
             {**shipped, "Hy4.1-flash-Q4_K_M-00003-of-00002.gguf": shipped[SECOND]}),
            ("a shard left out", {SECOND: shipped[SECOND]}),
            ("more bytes than the shard holds",
             {**shipped, SECOND: {**shipped[SECOND],
                                  "mapped": {"per_layer_token_embd.weight": TABLE + 1}}}),
            ("a zero byte count",
             {**shipped, SECOND: {**shipped[SECOND], "mapped": {"per_layer_token_embd.weight": 0}}}),
            ("a float byte count",
             {**shipped, SECOND: {**shipped[SECOND], "held": {"table_header_and_alignment": 192.0}}}),
            ("a bool byte count",
             {**shipped, SECOND: {**shipped[SECOND], "held": {"table_header_and_alignment": True}}}),
            ("a declaration that is not a dict", {**shipped, FIRST: 100982784}),
            ("a tier declaration that is not a dict", "Q4_K_M"),
        )
        for name, change in cases:
            with self.subTest(case=name):
                if isinstance(change, str):
                    e = json.loads(json.dumps(self.e))
                    e["mmap_streamed"][change] = 1
                else:
                    e = self.family(lambda d: (d.clear(), d.update(change)))
                with self.assertRaises(ValueError):
                    X.mmap_accounting(e, "Q4_K_M")

    def test_the_declaration_is_not_read_without_the_opt_in(self):
        plain = json.loads(json.dumps(self.e))
        plain.pop("resident_streamed")
        for t in X.hf_sizes(plain):
            with self.subTest(tier=t["tier"]):
                self.assertNotIn("mmap_streamed", t)             # the size dicts carry no exclusion key
                self.assertNotIn("mmap_accounting", M.need_of(plain, t))
                self.assertEqual(t["resident"], t["download"])   # nothing is left out without the opt-in

    def test_the_promoted_tier_reports_the_exact_remainder(self):
        t = self.tiers["Q4_K_M"]
        self.assertEqual(self.e["ple"], 0)
        self.assertEqual(X.ple_bytes(self.e, FIRST, 0), 0)       # the legacy inventory is untouched, and zero here
        self.assertEqual(t["download"], ARTIFACT)                # the pinned artifact itself is unchanged
        self.assertEqual(t["resident"], REMAINDER)               # every byte but the declared table payload
        plain = json.loads(json.dumps(self.e))
        plain.pop("resident_streamed")
        again = {x["tier"]: x for x in X.hf_sizes(plain)}["Q4_K_M"]
        self.assertEqual(again["resident"], ARTIFACT)            # no opt-in: the whole artifact, exactly as before
        for tier in ("IQ2_AH", "IQ2_CH", "Q3_K", "SPARK"):
            with self.subTest(tier=tier):
                self.assertEqual(self.tiers[tier]["resident"], self.tiers[tier]["download"])

    def test_model_need_keeps_the_whole_artifact(self):
        model = self.root / "models" / "q4"
        model.mkdir()
        for name in (FIRST, SECOND):
            (model / name).write_bytes(b"\0" * 4096)
        cfg = {"args": ["--native", str(model / FIRST), "--conversation-cache-mib", "0"]}
        with mock.patch.object(X, "family_of", return_value=self.e):
            need = X.model_need({"cfg": cfg})
        self.assertEqual(need["download"], 8192)
        self.assertEqual(need["resident"], 8192)                 # 4096-byte shards are not the pins: no exclusion
        self.assertEqual(need["ple"], 0)

    def test_promotion_is_fail_closed_and_leaves_undeclared_tiers_alone(self):
        # an opted-in tier whose declaration is missing or emptied refuses; it never degrades to full counting
        for label, change in (("missing", lambda e: e.pop("mmap_streamed")),
                              ("emptied", lambda e: e.__setitem__("mmap_streamed", {}))):
            broken = json.loads(json.dumps(self.e))
            change(broken)
            with self.subTest(declaration=label):
                with self.assertRaises(ValueError):
                    self.snapshot(broken, 2, 32, 0)
        plain = json.loads(json.dumps(self.e))
        plain.pop("resident_streamed")
        bare = json.loads(json.dumps(plain))
        bare.pop("mmap_streamed")
        for cards in (1, 2, 3, 4, 6, 8):
            for card_gib, ram_gib in ((12, 0), (24, 64), (32, 0), (32, 256), (48, 512)):
                with self.subTest(cards=cards, card_gib=card_gib, ram_gib=ram_gib):
                    now = self.snapshot(plain, cards, card_gib, ram_gib)
                    self.assertEqual(now, self.snapshot(bare, cards, card_gib, ram_gib))
                    promoted = self.snapshot(self.e, cards, card_gib, ram_gib)
                    for tier in now:
                        self.assertEqual(now[tier]["fit"]["tier"], 4)         # unmeasured: still tier 4
                        self.assertTrue(now[tier]["fit"]["unknown"])
                        self.assertFalse(now[tier]["fit"]["ok"])
                        if tier != "Q4_K_M":
                            self.assertEqual(promoted[tier], now[tier])       # the opt-in moves one tier only
        self.assertEqual(self.tiers["Q4_K_M"]["resident"], REMAINDER)
        counts, _why = M.quant_counts(X, self.e, self.tiers["Q4_K_M"], host(8))
        self.assertEqual(counts, [4, 5, 6, 7, 8])                # the promoted fit at 8 cards
        full = {**self.tiers["Q4_K_M"], "resident": ARTIFACT}
        self.assertEqual(M.quant_counts(X, plain, full, host(8))[0], [6, 7, 8])   # and without it, as before
        self.assertEqual(X.gpu_choices({"args": ["--native", f"/models/{FIRST}"]},
                                       M.need_of(plain, full), host(2))[0], [])


if __name__ == "__main__":
    unittest.main()
