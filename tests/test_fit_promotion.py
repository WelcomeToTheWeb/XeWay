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
# (re-baselined after updating SPARK's blocked reason text to lead with Nvidia DGX Spark device scope).
# It is the byte-identical proof: the promotion must reproduce these digests exactly, so any accidental
# change to an undeclared tier, a count, a word or a fit tier fails here.
GOLDEN = {
    '1c-12g-0r': '8d72766f3c07740de1909a6a0875d585c9ae5b19b2de7d50552c73c26416af52',
    '1c-24g-64r': 'a962231e097bb3874a599719a539e07fb823375f65b073f8e060b9538e9efbbf',
    '1c-32g-0r': '2ae3fdabb3e51b7631f8b1b95641e56b7386c7e9ebe45842dded9bcb85ad936a',
    '1c-32g-256r': 'ab4e18dac57a0cd482e0577d9f2d2f32b44e886da9eeb01fd6ee79be950fd718',
    '1c-48g-512r': 'b5d9bfda2f20948c61a61eedfe8bb2b5a66db73b5e9527e33c8c206b2372cfa8',
    '1c-96g-1024r': '239f04a710a5274f618263738a7d188ab4b5c443e3994d4376d4d41bf3a6972b',
    '2c-12g-0r': 'f4e081211129ffcbc0befb59a4a76e66dd91fb0d2779cc94b3b6c303c78a2fdb',
    '2c-24g-64r': '5554858a487290514f4e927ffb97cd8122742eb86f3627da19ac8ae63cd59428',
    '2c-32g-0r': 'caad2ed51ae2d82a4351bed3c23c007b3c61e720939ebfcf1850551124ceab3f',
    '2c-32g-256r': '93a4e684767425413ef9c8904f0cf69080a3853a1ad21ae44ff7a610f65b708c',
    '2c-48g-512r': '888c175a1cf4424276eceebc332dd27a2d3d7ececc422676cd36dff931b1cb45',
    '2c-96g-1024r': 'c9793b2f6e112c48d36bcf1b9e630b9fa79c09646ce8c91916ffdc6cfe299488',
    '3c-12g-0r': 'd9d2dd878ac5cc8eee8ff030f87e98d350c378c04fe40eb7696ff38be2672b07',
    '3c-24g-64r': 'ece90d186fd93c4c45a1b40fde62c63ee6f88e5735593857fbdc54d6237b2f85',
    '3c-32g-0r': 'd56915249d482f06801ac131ab263e0195780ec977d6aa2c6a29eb58c24ffae1',
    '3c-32g-256r': '9bd9bdbfdda00c74b26345f43dc0689d9f9858acddd6cffbd87d99a771eefb28',
    '3c-48g-512r': '89b97793b21deff51119416d35b3f57320b10071450ba4a5d96f0ffbcb9f4d1f',
    '3c-96g-1024r': '70a6d827a32418986418710bb8fdf73d3b791b798f1a2cdbc8985d49f88b6d1e',
    '4c-12g-0r': 'a3fecd4254e710c10cb036e25cc96051d785456dcd886c76f18d239b926dd48f',
    '4c-24g-64r': '52c7499b8c0d5ed62b43e93356a7b5a026c8f0a70f140db974b54fa07fab7a1e',
    '4c-32g-0r': '21bd49723f626c8174df38236969f90a42238676238681125d39252a54bebbc4',
    '4c-32g-256r': '58884c943ac7b4e477724957e6efa09306045978cc2980d6957244d3017c2b04',
    '4c-48g-512r': 'dea8e79e85a61a6994abb9963735b2da0f6077aca088285425c5648a5d94739a',
    '4c-96g-1024r': '1b98082f966b6e43da0bac744c33db8c91fdfea6c8c8b84d9166c8f38e69dcb4',
    '5c-12g-0r': 'b8a24a56ae7c2b81477d39d5707016de4dbcae9a05bb477b7e94578363cee506',
    '5c-24g-64r': 'db5a8452d2eb7638e257b7d1db6ae37b11c940e8053fac4e2193f8f3716fc197',
    '5c-32g-0r': '98464e6faca9637c92c708a1fd05b07ad52507f09b3353eeb7962d60e6498797',
    '5c-32g-256r': 'fecb9cba6f85e4935c18f5a972469925c858386458aedea432c02d3e52bc5bb2',
    '5c-48g-512r': 'bcfcca82b86490478582ac6e11bf93b582c02dc585b69a41e58d0cea86b32dd3',
    '5c-96g-1024r': '9fedb23e75037a2604ecd29b29529e003deb5dc7579c33b3ff118e6058915022',
    '6c-12g-0r': 'b159306ab258b9c5cc15dfb48b56f446946aa308a5548a185dd4da7070538d86',
    '6c-24g-64r': '3f2def7c939c7b9e939dd10745c7772a8ea4953d7277c42a18f1b63de4823a38',
    '6c-32g-0r': '8964f13ea3fa7252759560fb76edfac90334e72db7c46890cf82c8a1754c394e',
    '6c-32g-256r': '94a3e404ef2f1f9e5d56459723b2738a4ea134255a1398745f0a2703be59382e',
    '6c-48g-512r': 'c4dfa6e22452eaaf64d029068fbdead34346833c54d6f694a050f2cf89a67302',
    '6c-96g-1024r': '4be5b3aa35fdfeb9a07d720aef71627983b4380f8ecda2d45a176a13b9840fda',
    '7c-12g-0r': 'a6fbfc7f61fb1cd9add27df187f6f332d2fad9b38541c6c9a69d29471b970838',
    '7c-24g-64r': '852f615522037ed924210737fe4b5c261ba06b9b0067e128661ef4e86408f0f4',
    '7c-32g-0r': 'c1455225de8cd7e044b6674838ac4c1bf50641aeb4015c8478780c97b4caaaff',
    '7c-32g-256r': '9959bd1901af7b6c588429cfb6c5611c336ecea5f291f4882db9ed6b4efb8855',
    '7c-48g-512r': '53aa3a9b8d469244d082cfbebdd0f664c4b5cddf34543aa97d52e144426858f6',
    '7c-96g-1024r': '8312addf5f28ac05120c7a6ba3e25c3b8a8c7303f352dc8b775be93ea573c590',
    '8c-12g-0r': '58def2766ee3339435ee7e774e48e265a665014a5c91d23d68513d0250c676ab',
    '8c-24g-64r': '17e18922a7372a3d4656bb7ea5cea129cdc445639a18f6ac80b6f1b6e13a8c73',
    '8c-32g-0r': '2dc91a1cd97ae91ee02b8941e7565e587185bdf6e3c4123d45b03092a3acefb6',
    '8c-32g-256r': '633783394eeed56ef7535f3ad297e0c3c07b76158c13cd22aa83351c7d2d7efc',
    '8c-48g-512r': '784ef58602ae47730ce2e0aa8965672553797a01cbbecfcd69981bf567cfc4e3',
    '8c-96g-1024r': 'c32e37242b4fe53c5a3fb69b4868b1301f88c51a335ba029985b55a9cb4cfcec',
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
        for tier in ("IQ2_AH", "IQ2_CH", "Q3_K", "SPARK", "Q9_K_M"):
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
        self.assertEqual((X.streamed_bytes(self.e, "Q3_K", 155371005664), X.streamed_bytes(self.e, "SPARK", 1)), (0, 0))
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
