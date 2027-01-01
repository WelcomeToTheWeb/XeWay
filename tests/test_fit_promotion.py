"""Host-only fit-promotion tests: the resident_streamed opt-in that leaves a pinned, declared table's
streamed bytes out of a size's resident need, its mandatory fail-closed validation, the start_plan
recheck that refuses before any server is stopped, and proof that every undeclared tier and every other
family keeps the exact fit it had.
No weights, network, GPU or engine.
Run: python3 -m unittest discover -s tests -p 'test_fit_promotion.py'"""
import hashlib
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
_loader = importlib.machinery.SourceFileLoader("hy41_fit_promotion", str(CLI))
_spec = importlib.util.spec_from_loader("hy41_fit_promotion", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

sys.path.insert(0, str(ROOT))
M = importlib.import_module(bytes([120, 101, 119, 97, 121]).decode() + "_tui.model")   # noqa: E402

GiB = 2 ** 30
TABLE = 63360615936            # per_layer_token_embd.weight's payload: the declared streamed table
SMALL = 100982784              # the 24 small engram_* projections, which stay resident
HEADER = 192                   # the table's own header/alignment, which stays resident
FIRST = "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf"
SECOND = "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf"
ARTIFACT = 104986517536 + 63360616128          # the pinned two-shard artifact, 168347133664 B
REMAINDER = ARTIFACT - TABLE                   # every byte but the table, 104986517728 B
PROMOTED = "Q4_K_M"
SD = 63360616128
FS = 104986517536

# SHA-256 of the fit snapshot of every tier but Q4_K_M, captured with resident_streamed opted out
# (re-baselined after removing the IQ2/SPARK AngelSlim tiers from the catalog).
# It is the byte-identical proof: the promotion must reproduce these digests exactly, so any accidental
# change to an undeclared tier, a count, a word or a fit tier fails here.
GOLDEN = {
    '1c-12g-0r': 'afefbf736cd5a4442b89d8e31b9d4c4d5b171870b2785998607b9df919ffefac',
    '1c-24g-64r': 'aeb4a963db77bd7d0850dda1fee7f0f6246adf82f125d2912667d24985bb5aef',
    '1c-32g-0r': '988af53a60f8ee472cd95750bd0461a03c69b161a4d5b8af69af8578e1e9cc14',
    '1c-32g-256r': 'a1ea9c509c52822e3e17b9c1e58df36c137e1462725a2cfc2f549613ea028fe7',
    '1c-48g-512r': '6f4752629f212e6fd3b7a0c87ad23888805357397ad01b3d5edaba5c7a84b015',
    '1c-96g-1024r': 'e018085c4a95e2c6436c228812e5308646d0772d025247b7525dbf91aaf12b29',
    '2c-12g-0r': 'f2d54954bf96d508e99a815fe524cf9e7ad0a4207262241d4865cf8c9c4e4487',
    '2c-24g-64r': '31bac71f3dbaa647f94a66f185ecdffdae76cc8c4ad1b56628d9567cc22a317f',
    '2c-32g-0r': '2d79bbf9725a4d8782598647f7d6b671f2fcad45ba112ae50df9cf46b5a6ca37',
    '2c-32g-256r': '90aecda637fc7cb37b714bbfd6c12e55ecdf7afb7141fc4a0d97358e0008a2b4',
    '2c-48g-512r': 'f36e8be9ca0294e44f9bddfba6495b446dd3a4cd89094e5310260c789cc53d64',
    '2c-96g-1024r': '16f852fd25fe5d358154903ae1b236b238d12a4c2258b2479c1f039975795e81',
    '3c-12g-0r': '85e7da2102a3cf175567938f7299b406bb7ef6f6c475c56088906867b34b1527',
    '3c-24g-64r': 'e223e57819b8530c98f013c1eed578fcb45f24ce637056e17f536fd6cbe040b3',
    '3c-32g-0r': 'ad9f768939369bb32913f7f0f1e325e3c66c6239ade6cbfb545a601328d9e2c1',
    '3c-32g-256r': 'c72e334e71a2930f6aaea3bc42090ee3a5d19e2fd7d3d03bedbd9e85ba37d25c',
    '3c-48g-512r': '57aa4698128f28628a4738358b472104191ec8cb0643a16de3942e09a9035315',
    '3c-96g-1024r': 'ae62eec535ae4a08b3211bb7f7c6d02388d65a36fc83510a678847f57734f042',
    '4c-12g-0r': 'b867d3d368a36f39700d8dccf220c7aef61a0b7a0705a47986fd5b2a7eb7229b',
    '4c-24g-64r': 'de3f24ea9fc13c1d34f312bcc904ac3d225d47ea266bf7ac441cab4a83bdf2e1',
    '4c-32g-0r': 'a7edf504618c0b19524549ae92444774236badb42377d11b390fb3ae4ea86564',
    '4c-32g-256r': '8740911316e99f1faeb94c466ea7502899b7ccbdf5b4d54fc0a5e304b81a1542',
    '4c-48g-512r': 'd50cfd71295f3f0d537a23a5ae04edd1c6769e0d0f0cf100f9ab9b05f56bc450',
    '4c-96g-1024r': 'ac5315acbed7694d30bd1772bfa29794e03f9fcb5946e016565023c2abd3db01',
    '5c-12g-0r': '8849bd2f2b838b0cd866a6668291bcf9355aa1b02a6ded9898c0fbad2422e698',
    '5c-24g-64r': '569be53248bcea3948c520ca04ae399d28084802fa5c044871918ca924d040f0',
    '5c-32g-0r': 'b01dacf48ace1afb22e2b1e4eb3b555cec1cf5fdc09ea1540c6abbb284509e32',
    '5c-32g-256r': '5ba8bfc7bbde655e796041295a0e7f536aa5442af6932da0612574f7628fe4c5',
    '5c-48g-512r': 'e7c58094f46d15eef480983943a8eea16c21f39ece9f64384feb55266bf04852',
    '5c-96g-1024r': '42c414d09b4c18b1da41c18d53f7b6370c3863d338e6c717b839619d01cc1c5d',
    '6c-12g-0r': '56ea3ebaaaeffe7c6b3ba38870f6d5c2fa0dbd131ea6bf77a4d6d58f296eb85f',
    '6c-24g-64r': '1b86a11c77a176720f4dd7961c6cf7f6d36a1402a57deafb9df2328c09985a13',
    '6c-32g-0r': '214d3e6bfc2e0891dbccfc43be5c72ddf93da92d91851d23d3ddc29a95f78341',
    '6c-32g-256r': '5afb69f1bb89eb7310cf74b4da722f2e5219bfff12169cc69696edb2a32a5987',
    '6c-48g-512r': '03baffcf89748b2f7c7a39e1d08ef2d6a1135b53070f9b6a4c90c51c2bf0ca0a',
    '6c-96g-1024r': '9e835d7f46c84bbf43fa0a468c4e4ff99e21835dc986d31a2687a181e4926577',
    '7c-12g-0r': '9a88c18b6404b9a70a4786ef00d465140e82c055cceace1ad59d7cc372ea1195',
    '7c-24g-64r': '8ebc00b8eed398228deef5b2ec5568cb74dd5cb139a68c784c12921ef64b7f43',
    '7c-32g-0r': '3b6e4f88f010982fffa9ab82205bac8dcc74bb3bef222f507908b0f78985f05f',
    '7c-32g-256r': '3cd14e9559fccc42c5ed47ee8a30786c2f50363e43a62c0088c8eabc66771d96',
    '7c-48g-512r': '61c2696cc0f4bc54bf30694c74c751186e111ca1515ce8a5bdea2c528e75392b',
    '7c-96g-1024r': '1afb9399ec81aeddddf9e5d7b5aa5401718b88c3d122dd15aec6b06c47b396ae',
    '8c-12g-0r': 'add5e87d2510754e68a5be6cac914648b51b81fb2563d2930a20aa6b817b4b96',
    '8c-24g-64r': 'f8129ec81c075d1a63d82b541b0da6dea8472f511e746076902ba13f0ce1e87d',
    '8c-32g-0r': '9b9703f2d33d0f743c7f5dd5356bd06423c26d8f1bcd14cd97da851cb5631fdd',
    '8c-32g-256r': 'c1cd2b1dc814cfd46f866feffd6b4f8ba90faa50a36bbb060f08aa4e3d067066',
    '8c-48g-512r': '10bac107464a16100038035cb5608dec25c58fb4d20511454e8c44c2d5de2fe0',
    '8c-96g-1024r': '3616d8d38dcdb1ed8978779e6d8da7eee9dab29c6357ab10ca5b8cacb04a9284',
}
SHAPES = ((12, 0), (24, 64), (32, 0), (32, 256), (48, 512), (96, 1024))
CARDS = (1, 2, 3, 4, 5, 6, 7, 8)


def rec(path: str, size: int, oid: str) -> dict:
    return {"type": "file", "path": path, "size": size, "lfs": {"oid": oid}}


def host(cards: int, card_gib: int = 32, ram_gib: int = 0) -> dict:
    card = card_gib * GiB
    usable = card - 3 * GiB // 2
    return {"cards": cards, "card_vram": card, "vram": card * cards, "vram_use": usable * cards,
            "ram": ram_gib * GiB, "ram_use": ram_gib * GiB}


class FitPromotion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "packs", "configs", "state"):
            (self.root / name).mkdir()
        self.files = [rec(name, size, sha) for name, (size, sha) in X.HY41FLASH_PINS.items()]

        for name, value in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                            ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                            ("STATE", self.root / "state"), ("models", list),
                            ("hf_files", lambda repo, refresh=False, revision=None: self.files)):
            patch = mock.patch.object(X, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.e = json.loads(json.dumps(X.variant("hy41flash-angelslim")))
        self.tiers = {t["tier"]: t for t in X.hf_sizes(self.e)}

    # ---- helpers
    def opted_out(self) -> dict:
        """The same family with the promotion switched off, i.e. the pre-change accounting."""
        e = json.loads(json.dumps(self.e))
        e.pop("resident_streamed")
        return e

    def snapshot(self, e: dict, cards: int, card_gib: int, ram_gib: int) -> dict:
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

    def undeclared_digest(self, e: dict, cards: int, card_gib: int, ram_gib: int) -> str:
        snap = self.snapshot(e, cards, card_gib, ram_gib)
        undeclared = {k: v for k, v in snap.items() if k != PROMOTED}
        return hashlib.sha256(json.dumps(undeclared, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def need(self, sizes: dict):
        model = self.root / "models" / "q4"
        model.mkdir(exist_ok=True)
        cfg = {"args": ["--native", str(model / FIRST), "--conversation-cache-mib", "0"]}

        def fake(path):
            return sizes.get(Path(path).name)

        with mock.patch.object(X, "family_of", return_value=self.e), \
                mock.patch.object(X, "_regular_artifact_size", side_effect=fake):
            return X.model_need({"cfg": cfg})

    def plan(self, m: dict, *, cards=("card0",), host_cards=1, card_gib=32, ram=2 * GiB, servers=None):
        """start_plan with only its environment mocked: the artifact recheck and its room are the real ones."""
        host_ = host(host_cards, card_gib, 0)
        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "servers", return_value=servers or []), \
                mock.patch.object(X, "cards_of", return_value=list(cards)), \
                mock.patch.object(X, "card_error", return_value=""), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "orphans", return_value=[]), \
                mock.patch.object(X, "tp_fit", return_value=None), \
                mock.patch.object(X, "host_memory", return_value=host_), \
                mock.patch.object(X, "mem_available", return_value=ram), \
                mock.patch.object(X, "_regular_artifact_size",
                                  side_effect=lambda p: {FIRST: FS, SECOND: SD}.get(Path(p).name)):
            return X.start_plan(m)

    def model_cfg(self, family: str = "hy41flash-angelslim") -> dict:
        model = self.root / "models" / "q4"
        model.mkdir(exist_ok=True)
        return {"exe": str(self.root / "release" / "engine" / "strata"),
                "args": ["--native", str(model / FIRST)],
                "xeway": {"family": family}}

    # ---- the opt-in and its exact bytes
    def test_the_catalog_opts_in_exactly_one_tier(self):
        self.assertEqual(X.HY41FLASH_RESIDENT_STREAMED, {"Q4_K_M": TABLE})
        self.assertEqual(self.e["resident_streamed"], {"Q4_K_M": TABLE})
        self.assertEqual(X.mmap_accounting(self.e, "Q4_K_M")["streamed"], TABLE)
        for tier in ("Q3_K", "Q9_K_M"):
            with self.subTest(tier=tier):
                self.assertNotIn(tier, self.e["resident_streamed"])
                self.assertIsNone(X.mmap_accounting(self.e, tier))
        for other in X.CATALOG:
            if other["family"] != "hy41flash-angelslim":
                self.assertNotIn("resident_streamed", other)

    def test_promoted_resident_is_the_exact_remainder(self):
        t = self.tiers[PROMOTED]
        self.assertEqual(t["download"], ARTIFACT)
        self.assertEqual(t["resident"], REMAINDER)
        self.assertEqual(X.resident_bytes(self.e, PROMOTED, ARTIFACT), REMAINDER)
        self.assertEqual(X.resident_bytes(self.e, PROMOTED, ARTIFACT, on_disk=[FS, SD]), REMAINDER)
        self.assertEqual(X.streamed_bytes(self.e, PROMOTED, ARTIFACT), TABLE)
        self.assertEqual(X.streamed_bytes(self.e, "Q3_K", 155371005664), 0)
        need = self.need({FIRST: FS, SECOND: SD})
        self.assertEqual(need["resident"], REMAINDER)          # the installed model, same exact bytes
        self.assertEqual(need["download"], ARTIFACT)
        self.assertEqual(need["ple"], 0)

    # ---- every undeclared tier, byte for byte as before
    def test_undeclared_tiers_are_byte_identical_to_the_pre_change_tree(self):
        seen = 0
        for cards in CARDS:
            for card_gib, ram_gib in SHAPES:
                key = f"{cards}c-{card_gib}g-{ram_gib}r"
                with self.subTest(host=key):
                    self.assertEqual(self.undeclared_digest(self.e, cards, card_gib, ram_gib), GOLDEN[key])
                    seen += 1
        self.assertEqual(seen, len(GOLDEN))                    # 8 card counts x 6 shapes, no host skipped

    def test_undeclared_tiers_keep_every_byte_on_every_host(self):
        for cards in CARDS:
            for card_gib, ram_gib in SHAPES:
                for tier, t in self.tiers.items():
                    if tier == PROMOTED:
                        continue
                    with self.subTest(cards=cards, card_gib=card_gib, tier=tier):
                        self.assertEqual(t["resident"], t["download"])

    # ---- what the promotion moves
    def test_promotion_moves_artifact_fit_at_four_cards(self):
        host_ = host(4, 32, 0)
        before = M.need_of(self.opted_out(), {**self.tiers[PROMOTED], "resident": ARTIFACT})
        after = M.need_of(self.e, self.tiers[PROMOTED])
        fb, fa = X.artifact_fit(before, host_, 4), X.artifact_fit(after, host_, 4)
        self.assertEqual((fb["tier"], fb["fits"], fb["over"]), (2, False, 37350631136))
        self.assertEqual((fa["tier"], fa["fits"], fa["over"]), (0, True, 0))
        self.assertEqual(fa["resident"], REMAINDER)

    def test_promotion_moves_gpu_choices_at_four_six_eight(self):
        cfg = {"args": ["--native", f"/models/{FIRST}"]}
        full = {**self.tiers[PROMOTED], "resident": ARTIFACT}
        expected = {4: ([], [4]), 6: ([6], [4, 5, 6]), 8: ([6, 7, 8], [4, 5, 6, 7, 8])}
        for cards, (before, after) in expected.items():
            with self.subTest(cards=cards):
                host_ = host(cards, 32, 0)
                self.assertEqual(X.gpu_choices(cfg, M.need_of(self.opted_out(), full), host_)[0], before)
                self.assertEqual(X.gpu_choices(cfg, M.need_of(self.e, self.tiers[PROMOTED]), host_)[0], after)
                self.assertEqual(M.quant_counts(X, self.opted_out(), full, host_)[0], before)
                self.assertEqual(M.quant_counts(X, self.e, self.tiers[PROMOTED], host_)[0], after)
        self.assertEqual(M.quant_fit(X, self.e, self.tiers[PROMOTED], host(8, 32, 0))["gpus"], 4)

    def test_promotion_invents_no_runtime_memory(self):
        need = M.need_of(self.e, self.tiers[PROMOTED])
        for host_ in (host(1, 32, 0), host(2, 32, 0), host(4, 32, 0), host(8, 32, 0), host(2, 32, 256)):
            ft = X.fit(need, host_, 32768, 1)
            self.assertEqual((ft["tier"], ft["unknown"], ft["ok"], ft["kv"]), (4, True, False, None))
        self.assertNotIn("kv_token", need)                      # no KV or overhead invented for an unmeasured family
        self.assertNotIn("reserve", need)
        self.assertEqual(self.e["ple"], 0)
        self.assertEqual(X.ple_bytes(self.e, FIRST, 0), 0)
        self.assertEqual(X.ple_ram({"args": []}, need), 0)

    # ---- fail-closed negatives
    def test_stale_declarations_raise_from_the_fit_path(self):
        cases = []

        def moved_pin(e):
            e["pin"][SECOND] = (SD + 1, e["pin"][SECOND][1])

        def vanished_pin(e):
            e["pin"].pop(SECOND)

        def over_counted(e):
            e["mmap_streamed"]["Q4_K_M"][SECOND]["mapped"]["per_layer_token_embd.weight"] += 1

        def catalog_typo(e):
            e["resident_streamed"]["Q4_K_M"] = TABLE - 1

        def popped_declaration(e):
            e.pop("mmap_streamed")

        def emptied_declaration(e):
            e["mmap_streamed"] = {}

        def unlisted_tier(e):
            e["resident_streamed"]["Q3_K"] = 1

        def zero_streamed(e):
            e["mmap_streamed"]["Q4_K_M"][SECOND]["mapped"]["per_layer_token_embd.weight"] = 1

        for label, mutate in (("moved pin", moved_pin), ("vanished pin", vanished_pin),
                              ("over-counted streamed", over_counted), ("catalog typo", catalog_typo),
                              ("popped declaration", popped_declaration), ("emptied declaration", emptied_declaration),
                              ("opt-in on an undeclared tier", unlisted_tier), ("zero streamed bytes", zero_streamed)):
            e = json.loads(json.dumps(self.e))
            mutate(e)
            cases.append((label, e))
        for label, e in cases:
            tier = "Q3_K" if label == "opt-in on an undeclared tier" else PROMOTED
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    X.streamed_bytes(e, tier, ARTIFACT if tier == PROMOTED else 155371005664)
        for label, e in cases:
            with self.subTest(fit_path=label):
                if label == "vanished pin":
                    # an unpinned shard leaves the tier incomplete, so no size is offered at all: still no exclusion
                    self.assertEqual([t["tier"] for t in X.hf_sizes(e) if t["tier"] == PROMOTED], [])
                else:
                    with self.assertRaises(ValueError):
                        X.hf_sizes(e)                   # the fit path itself, not a fallback

    def test_declaration_must_cover_the_artifact_being_counted(self):
        with self.assertRaises(ValueError):
            X.streamed_bytes(self.e, PROMOTED, ARTIFACT - 1)
        with self.assertRaises(ValueError):
            X.streamed_bytes(self.e, PROMOTED, ARTIFACT + 1)
        sha = "0" * 64
        # a table that is most of its artifact is a catalog claim to refuse, not to scale
        share = {"pattern": r"^(?P<tier>S)\.gguf$", "pin": {"S.gguf": (1000, sha)},
                 "mmap_streamed": {"S": {"S.gguf": {"pin": (1000, sha), "mapped": {"t": 700}, "held": {}}}},
                 "resident_streamed": {"S": 700}}
        with self.assertRaises(ValueError):
            X.streamed_bytes(share, "S", 1000)
        # and one whose bytes do not add up to the shard is refused by the accessor itself
        lying = {"pattern": r"^(?P<tier>S)\.gguf$", "pin": {"S.gguf": (1000, sha)},
                 "mmap_streamed": {"S": {"S.gguf": {"pin": (1000, sha), "mapped": {"t": 1001}, "held": {}}}},
                 "resident_streamed": {"S": 1001}}
        with self.assertRaises(ValueError):
            X.streamed_bytes(lying, "S", 1000)

    def test_model_need_counts_every_byte_unless_the_shards_match_the_pins(self):
        self.assertEqual(self.need({FIRST: FS, SECOND: SD})["resident"], REMAINDER)
        short = self.need({FIRST: FS, SECOND: SD - 1024})
        self.assertEqual((short["download"], short["resident"]), (ARTIFACT - 1024, ARTIFACT - 1024))
        long = self.need({FIRST: FS, SECOND: SD + 1})
        self.assertEqual((long["download"], long["resident"]), (ARTIFACT + 1, ARTIFACT + 1))
        missing = self.need({FIRST: FS, SECOND: None})
        self.assertEqual((missing["download"], missing["resident"]), (FS, FS))
        self.assertEqual(X.resident_bytes(self.e, PROMOTED, ARTIFACT, on_disk=[FS, SD, 123]), ARTIFACT)

    # ---- start_plan and start
    def test_start_plan_refuses_before_the_early_return(self):
        m = {"id": "q4", "path": str(self.root / "configs" / "q4.json"), "cfg": self.model_cfg()}
        refused = self.plan(m)                                   # one card, and no other server at all
        self.assertEqual(refused["stop"], [])
        self.assertIn("do not fit", refused["error"])
        self.assertIn("runtime memory is unmeasured", refused["error"])
        roomy = self.plan(m, cards=[f"card{i}" for i in range(8)], host_cards=8, card_gib=32, ram=2 * GiB)
        self.assertEqual(roomy["error"], "")                     # eight cards hold the promoted bytes
        # the gate is the family: the same host and bytes, with the recheck stubbed, has no error
        with mock.patch.object(X, "artifact_recheck", return_value=""):
            self.assertEqual(self.plan(m)["error"], "")

    def test_start_refuses_before_any_stop(self):
        m = {"id": "q4", "path": str(self.root / "configs" / "q4.json"), "cfg": self.model_cfg()}
        old = {"id": "q4-old", "pid": 1, "port": 32124, "cards": ["card0"],
               "config": str(self.root / "configs" / "old.json"), "engines": [], "procs": []}
        stopped, launched, said = [], [], []

        class Lock:
            def close(self):
                pass

        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "servers", return_value=[old]), \
                mock.patch.object(X, "cards_of", return_value=["card0"]), \
                mock.patch.object(X, "card_error", return_value=""), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "orphans", return_value=[]), \
                mock.patch.object(X, "tp_fit", return_value=None), \
                mock.patch.object(X, "host_memory", return_value=host(1, 32, 0)), \
                mock.patch.object(X, "mem_available", return_value=2 * GiB), \
                mock.patch.object(X, "_regular_artifact_size",
                                  side_effect=lambda p: {FIRST: FS, SECOND: SD}.get(Path(p).name)), \
                mock.patch.object(X, "_lock", return_value=Lock()), \
                mock.patch.object(X, "follow_release", side_effect=lambda model, s: model), \
                mock.patch.object(X, "tensor_cache_refresh", side_effect=lambda model, s: model), \
                mock.patch.object(X, "launch_gap", return_value=None), \
                mock.patch.object(X, "_stop_one", side_effect=lambda sv, say: stopped.append(sv["id"])), \
                mock.patch.object(X, "launch", side_effect=lambda model: launched.append(model["id"])):
            self.assertFalse(X.start(m, say=said.append))
        self.assertEqual(stopped, [])                            # production was not stopped
        self.assertEqual(launched, [])
        self.assertTrue(any("do not fit" in line for line in said), said)

    def test_the_recheck_runs_unconditionally_before_the_stop(self):
        m = {"id": "q4", "path": str(self.root / "configs" / "q4.json"), "cfg": self.model_cfg()}
        old = {"id": "q4-old", "pid": 1, "port": 32124, "cards": ["card0"],
               "config": str(self.root / "configs" / "old.json"), "engines": [], "procs": []}
        stopped, launched, said, calls = [], [], [], []
        real = X.artifact_recheck
        rooms = iter([200 * GiB, 0])                             # the plan's room, then the room at the stop

        def spy(*args, **kwargs):
            calls.append(True)
            return real(*args, **kwargs)

        class Lock:
            def close(self):
                pass

        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "servers", return_value=[old]), \
                mock.patch.object(X, "cards_of", return_value=["card0"]), \
                mock.patch.object(X, "card_error", return_value=""), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "orphans", return_value=[]), \
                mock.patch.object(X, "tp_fit", return_value=None), \
                mock.patch.object(X, "host_memory", return_value=host(1, 32, 0)), \
                mock.patch.object(X, "mem_available", side_effect=lambda: next(rooms)), \
                mock.patch.object(X, "_regular_artifact_size",
                                  side_effect=lambda p: {FIRST: FS, SECOND: SD}.get(Path(p).name)), \
                mock.patch.object(X, "_lock", return_value=Lock()), \
                mock.patch.object(X, "follow_release", side_effect=lambda model, s: model), \
                mock.patch.object(X, "tensor_cache_refresh", side_effect=lambda model, s: model), \
                mock.patch.object(X, "launch_gap", return_value=None), \
                mock.patch.object(X, "artifact_recheck", side_effect=spy), \
                mock.patch.object(X, "_stop_one", side_effect=lambda sv, say: stopped.append(sv["id"])), \
                mock.patch.object(X, "launch", side_effect=lambda model: launched.append(model["id"])):
            self.assertFalse(X.start(m, say=said.append))
        self.assertEqual(len(calls), 2)                          # start_plan's, then start()'s own
        self.assertEqual(stopped, [])                            # the config never moved: only the room changed
        self.assertEqual(launched, [])
        self.assertTrue(any("do not fit" in line for line in said), said)
        with mock.patch.object(X, "config_capability_error", return_value=""), \
                mock.patch.object(X, "servers", return_value=[]), \
                mock.patch.object(X, "cards_of", return_value=["card0"]), \
                mock.patch.object(X, "card_error", return_value=""), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "orphans", return_value=[]), \
                mock.patch.object(X, "tp_fit", return_value=None), \
                mock.patch.object(X, "host_memory", return_value=host(1, 32, 0)), \
                mock.patch.object(X, "mem_available", return_value=200 * GiB), \
                mock.patch.object(X, "_regular_artifact_size",
                                  side_effect=lambda p: {FIRST: FS, SECOND: SD}.get(Path(p).name)):
            self.assertEqual(X.start_plan(m)["error"], "")       # the same plan with room is not refused

    def test_other_families_keep_their_plan_unchanged(self):
        families = [next(e for e in X.CATALOG if e.get("group") == "nemochonk"),
                    next(e for e in X.CATALOG if e.get("family") == "qwen4-35b-unsloth")]
        for fam in families:
            m = {"id": "other", "path": str(self.root / "configs" / "other.json"),
                 "cfg": self.model_cfg(fam["family"])}
            with self.subTest(family=fam["family"]):
                real = self.plan(m)                              # 1 card, 2 GiB: would never hold this artifact
                with mock.patch.object(X, "artifact_recheck", return_value=""):
                    stubbed = self.plan(m)
                self.assertEqual(real, stubbed)                  # byte-identical start behaviour
                self.assertEqual(real["error"], "")              # and no new refusal path

    def test_mutation_control_the_promotion_is_what_moves_the_fit(self):
        """Sensitivity of the assertions above: without the promotion they see the pre-change numbers."""
        identity = lambda e, tier, artifact, ple=0, on_disk=None: max(0, int(artifact) - int(ple))
        host8 = host(8, 32, 0)
        with mock.patch.object(X, "resident_bytes", side_effect=identity):
            t = {x["tier"]: x for x in X.hf_sizes(self.e)}[PROMOTED]
            counts, _why = M.quant_counts(X, self.e, t, host8)
        self.assertEqual(t["resident"], ARTIFACT)                # the whole artifact again
        self.assertEqual(counts, [6, 7, 8])                      # the pre-change counts
        self.assertNotEqual(t["resident"], REMAINDER)
        self.assertNotEqual(counts, [4, 5, 6, 7, 8])
        self.assertEqual(M.quant_fit(X, self.e, {**t, "resident": ARTIFACT}, host8)["gpus"], 6)


if __name__ == "__main__":
    unittest.main()
