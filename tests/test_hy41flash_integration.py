"""Host-only Hy4.1-Flash integration tests: pinned artifacts and gates, no weights, network, or GPU.
Run: python3 -m unittest discover -s tests -p 'test_hy41flash_integration.py'"""
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_hy41flash_integration", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_hy41flash_integration", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT))
from serve import frontend                                      # noqa: E402
from xeway_tui import model as M                                # noqa: E402

GiB = 2 ** 30
SUFFIX = ":6124c78e"
NORMALIZE_TEMPLATE = """{%- set HYTK = ':6124c78e' %}
{%- set hy_start_token = '<｜hy_start{}｜>'.format(HYTK) %}
"""
VOCAB = {
    "<｜hy_start:6124c78e｜>": 1,
    "<｜hy_end:6124c78e｜>": 2,
    "<think:6124c78e>": 3,
    "</think:6124c78e>": 4,
    "<tool_calls:6124c78e>": 5,
    "</tool_calls:6124c78e>": 6,
    "<tool_call:6124c78e>": 7,
    "</tool_call:6124c78e>": 8,
    "<arg_key:6124c78e>": 9,
    "</arg_key:6124c78e>": 10,
    "<arg_value:6124c78e>": 11,
    "</arg_value:6124c78e>": 12,
    "hello": 13,
}
ACTUAL_CONTROL_MAPPINGS = (
    ("<｜hy_start:6124c78e｜>", "<｜hy_start｜>", 120000),
    ("<｜hy_middle:6124c78e｜>", "<｜hy_middle｜>", 120001),
    ("<｜hy_pad:6124c78e｜>", "<｜hy_pad｜>", 120002),
    ("<｜hy_end:6124c78e｜>", "<｜hy_end｜>", 120025),
    ("<think:6124c78e>", "<think>", 120029),
    ("</think:6124c78e>", "</think>", 120030),
    ("<tool_call:6124c78e>", "<tool_call>", 120033),
    ("</tool_call:6124c78e>", "</tool_call>", 120034),
    ("<tool_calls:6124c78e>", "<tool_calls>", 120035),
    ("</tool_calls:6124c78e>", "</tool_calls>", 120036),
    ("<tool_response:6124c78e>", "<tool_response>", 120037),
    ("</tool_response:6124c78e>", "</tool_response>", 120038),
    ("<｜reasoning_mode:6124c78e｜>", "<｜reasoning_mode｜>", 120039),
    ("<arg_key:6124c78e>", "<arg_key>", 120040),
    ("</arg_key:6124c78e>", "</arg_key>", 120041),
    ("<arg_value:6124c78e>", "<arg_value>", 120042),
    ("</arg_value:6124c78e>", "</arg_value>", 120043),
    ("<｜hy_image▁start:6124c78e｜>", "<｜hy_image▁start｜>", 120118),
    ("<｜hy_image▁end:6124c78e｜>", "<｜hy_image▁end｜>", 120119),
    ("<｜hy_image▁pad:6124c78e｜>", "<｜hy_image▁pad｜>", 120120),
    ("<｜hy_image▁newline:6124c78e｜>", "<｜hy_image▁newline｜>", 120121),
    ("<｜hy_video▁start:6124c78e｜>", "<｜hy_video▁start｜>", 120122),
    ("<｜hy_video▁end:6124c78e｜>", "<｜hy_video▁end｜>", 120123),
    ("<｜hy_video▁pad:6124c78e｜>", "<｜hy_video▁pad｜>", 120124),
)
RENDER_TEMPLATE = """{%- set HYTK = '' %}
{%- set hy_start_token = '<｜hy_start{}｜>'.format(HYTK) %}
{%- set hy_middle_token = '<｜hy_middle{}｜>'.format(HYTK) %}
{%- set think_begin_token = '<think{}>'.format(HYTK) %}
{%- set think_end_token = '</think{}>'.format(HYTK) %}
{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) %}
{%- if not reasoning_effort is defined %}
{%- set reasoning_effort = 'high' %}
{%- elif reasoning_effort not in ['max', 'high', 'low', 'no_think'] %}
{{- raise_exception('bad effort') }}
{%- endif %}
{{- hy_start_token ~ 'user' ~ hy_middle_token ~ 'hello' ~ think_begin_token ~ reasoning_effort ~ think_end_token -}}
"""
STALE_NAMES = (
    "Hy4.1-flash-Q4_K_M.gguf",
    "Hy4.1-flash-Q3_K.gguf",
    "Hy4.1-flash-IQ2-AH.gguf",
    "Hy4.1-flash-SPARK-4Bit-Fast.gguf",
    "mmproj-Hy4-flash-bf16.gguf",
)
HY4FLASH_MARKER = "F32 ordinary projections are refused by the Hy4-flash native block"


def rec(path: str, size: int, oid: str) -> dict:
    return {"type": "file", "path": path, "size": size, "lfs": {"oid": oid}}


def host(cards: int, card_gib: int = 32, ram_gib: int = 0) -> dict:
    card = card_gib * GiB
    usable = card - 3 * GiB // 2
    return {"cards": cards, "card_vram": card, "vram": card * cards, "vram_use": usable * cards,
            "ram": ram_gib * GiB, "ram_use": ram_gib * GiB}


class Hy41FlashIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("models", "packs", "configs", "state"):
            (self.root / name).mkdir()
        self.calls = []
        self.files = [rec(name, size, sha) for name, (size, sha) in X.HY41FLASH_PINS.items()]
        self.files += [rec(name, 123, "stale") for name in STALE_NAMES]
        self.files += [rec("README.md", 7190, "readme"), rec("LICENSE", 13942, "license")]

        def fake_files(repo, refresh=False, revision=None):
            self.calls.append((repo, refresh, revision))
            return self.files

        for name, value in (("HERE", self.root), ("MODELS_DIR", self.root / "models"),
                            ("PACKS_DIR", self.root / "packs"), ("CONFIGS", self.root / "configs"),
                            ("STATE", self.root / "state"), ("models", list), ("hf_files", fake_files)):
            patch = mock.patch.object(X, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.e = X.variant("hy41flash-angelslim")
        self.tiers = {t["tier"]: t for t in X.hf_sizes(self.e)}
        self.feature_release = self.release_fixture("xeway-old-hy4flash", "hy4flash", 100)
        self.nonfeature_release = self.release_fixture("xeway-new-other", "shared-pass", 200)
        self.feature_exe = str(self.feature_release / "engine/strata")
        self.nonfeature_exe = str(self.nonfeature_release / "engine/strata")
        self.nofeature_root = self.root / "nofeature"
        self.only_nonfeature_release = self.release_fixture(
            "xeway-new-other", "shared-pass", 200, root=self.nofeature_root)

    def release_fixture(self, name: str, features: str, mtime: int, root: Path | None = None) -> Path:
        root = root or self.root
        release = root / "release" / name
        (release / "engine").mkdir(parents=True)
        payload = b"inert release fixture " + name.encode()
        (release / "engine/strata").write_bytes(payload)
        (release / "engine/xestrata-engine").write_bytes(payload)
        (release / "serve").mkdir()
        (release / "serve/server.py").write_text("", encoding="utf-8")
        (release / ".venv/bin").mkdir(parents=True)
        (release / ".venv/bin/python").write_text("", encoding="utf-8")
        (release / "BUILDINFO").write_text(
            f"release: {name}\ngeometry: flash_next\nfeatures: {features}\n", encoding="utf-8")
        os.utime(release / "BUILDINFO", (mtime, mtime))
        return release

    def features_of(self, payload: bytes) -> list[str]:
        """Run only make_release.sh's extracted feature function against an inert engine fixture."""
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            root = Path(temporary)
            build = root / "build"
            build.mkdir()
            (build / "xestrata-engine").write_bytes(payload)
            source = root / "engine-src"
            (source / "tools").mkdir(parents=True)
            (source / "tools/iq_pack.py").write_text("", encoding="utf-8")
            script = (ROOT / "tools/make_release.sh").read_text(encoding="utf-8")
            start = script.index("features_of() {")
            end = script.index('for s in "${SPECS[@]}"; do', start)
            helper = root / "features_of.sh"
            helper.write_text('set -euo pipefail\nE="$1"\n' + script[start:end] + '\nfeatures_of "$2"\n',
                              encoding="utf-8")
            result = subprocess.run(["bash", str(helper), str(source), str(build)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.split()

    def raw_tokenizer(self, name: str, template: str = NORMALIZE_TEMPLATE, vocab: dict | None = None) -> Path:
        tok = self.root / name
        tok.mkdir()
        (tok / "chat_template.jinja").write_text(template, encoding="utf-8")
        (tok / "vocab.json").write_text(json.dumps(vocab or VOCAB), encoding="utf-8")
        return tok

    def normalized_tokenizer(self, t: dict) -> Path:
        tok = self.root / "configs" / t["id"] / "tokenizer"
        tok.mkdir(parents=True)
        (tok / "chat_template.jinja").write_text(NORMALIZE_TEMPLATE, encoding="utf-8")
        (tok / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
        self.assertIsNone(X.normalize_hy4_tokenizer(self.e, t, tok))
        return tok

    def tiny_tier(self, name: str, payload: bytes, label: str) -> dict:
        """One small, fully pinned shard for artifact tests; never the real 168 GB weights."""
        t = dict(self.tiers["Q4_K_M"])
        t.update({"dir": self.root / "models" / name, "label": label, "id": f"tiny-{label}",
                  "download": len(payload), "resident": len(payload), "parts": [], "config": None,
                  "installed": False, "drafter": None, "drafter_pack": None, "mmproj": None})
        t["files"] = [dict(t["files"][1], size=len(payload), sha256=hashlib.sha256(payload).hexdigest())]
        return t

    def tiny_pinned_native(self, tier: str, payload: bytes) -> tuple[Path, mock._patch_dict]:
        """A tiny real native file and a temporary catalog pin for its actual bytes."""
        name = self.tiers[tier]["files"][0]["name"]
        native = self.root / "models" / f"content-{tier}" / name
        native.parent.mkdir(parents=True)
        native.write_bytes(payload)
        # A tiny fixture is not the pinned artifact the promotion describes: opt out for its duration,
        # so this helper keeps testing the release gate and not the Engram accounting.
        pins = mock.patch.dict(self.e, {"pin": {name: (len(payload), hashlib.sha256(payload).hexdigest())},
                                        "resident_streamed": {}})
        return native, pins

    def content_only_cfg(self, exe: str, payload: bytes, arch: str | None = "hy_v4_flash") -> tuple[dict, Path, mock._patch_dict]:
        """A generic-pathname config identified only by tiny pinned Hy4.1 content."""
        native, pins = self.tiny_pinned_native("Q4_K_M", payload)
        generic = native.with_name("generic.gguf")
        native.rename(generic)
        cfg = {"exe": str(exe), "args": ["--native", str(generic)]}
        if arch is not None:
            cfg["arch"] = arch
        return cfg, generic, pins

    def wizard_for_quant(self, t: dict, host_: dict) -> M.Wizard:
        wz = object.__new__(M.Wizard)
        wz.X, wz.e, wz.m, wz.t = X, self.e, None, t
        wz.host = host_
        wz.cards = [(f"card{i}", f"/sys/{i}") for i in range(host_["cards"])]
        wz.snaps = []
        wz.f = {"ctx": 32768, "par": 1, "gpus": 2, "card": None, "layout": "one", "split_at": None,
                "cards": None, "port": "32123", "aliases": "", "save": False, "name": "", "extra": "",
                "options": {}, "images": None, "img_vram": None, "vision": "off",
                "video": dict(getattr(X, "VIDEO_DEFAULT", {})), "network": False, "api_key": False,
                "key": "", "shared": False, "ple": None, "helper_mib": 4000}
        wz.disk = lambda: None
        return wz

    def test_product_name_and_internal_identifiers_are_consistent(self):
        self.assertEqual(self.e["title"], "Hy4.1-Flash (AngelSlim)")
        self.assertEqual(self.e["family"], "hy41flash-angelslim")
        self.assertEqual(self.e["group"], "hy41flash")
        self.assertEqual(self.e["id"], "xeway-hy41flash-angelslim-{tl}")
        self.assertEqual(self.e["dir"], "angelslim-hy41flash-{tier}")
        self.assertEqual(self.e["match"], "angelslim-hy41flash-")
        for t in self.tiers.values():
            self.assertTrue(t["id"].startswith("xeway-hy41flash-angelslim-"))
            self.assertIn("angelslim-hy41flash-", str(t["dir"]))
        # Host logs are local evidence, not inputs: every fixture used by this suite is generated in a tempdir.
        for rel in ("docs/HY41FLASH_IMPLEMENTATION.md", "templates/hy41flash.json",
                    "tests/test_hy41flash_integration.py"):
            self.assertTrue((ROOT / rel).is_file(), rel)
        retired = "hy" + "flash"
        old_paths = (f"docs/{retired.upper()}4_1_IMPLEMENTATION.md",
                     f"templates/{retired}4.1.json",
                     f"tests/test_{retired}4_1_integration.py",
                     f"engine/data/records/{retired}41-server-host-test.log",
                     f"engine/data/records/{retired}41-pinned-template-host.log")
        for rel in old_paths:
            self.assertFalse((ROOT / rel).exists(), rel)
        doc = (ROOT / "docs/HY41FLASH_IMPLEMENTATION.md").read_text(encoding="utf-8")
        self.assertIn("# Hy4.1-Flash capability contract", doc)
        self.assertIn("consistent internal\nstem is `hy41flash`", doc)
        template = json.loads((ROOT / "templates/hy41flash.json").read_text(encoding="utf-8"))
        self.assertIn("hy41flash-angelslim", template["template"]["families"])
        self.assertIn("hy41flash-unbound", template["template"]["families"])
        self.assertIn("Hy4.1-Flash", template["xeway"]["description"])
        self.assertEqual(frontend.HY41FLASH_FAMILY, "hy41flash")
        self.assertTrue(frontend.is_hy41flash({"xeway": {"family": "hy41flash-future-variant"}}))
        self.assertEqual(Path(X.__file__), ROOT / "xeway")
        for rel in ("MODELS.md", "README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("Hy4.1-Flash", text)
            self.assertIn("#hy41-flash-angelslim", text)
        old_product = "Hy" + "Flash" + "4.1"
        bad_spellings = ("xe" + "tway", "xe" + "yaw", "x" + "we" + "ay")
        for rel in ("xeway", "engine/serve/frontend.py", "engine/serve/server.py", "templates/hy41flash.json",
                    "tests/test_hy41flash_integration.py", "engine/src/artifact/model_spec_test.cpp",
                    "MODELS.md", "README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            for bad in bad_spellings:
                self.assertNotIn(bad, text, rel)
            self.assertNotIn(old_product, text, rel)
        contract = (ROOT / "docs/HY41FLASH_IMPLEMENTATION.md").read_text(encoding="utf-8")
        for bad in bad_spellings:
            self.assertNotIn(bad, contract, "docs/HY41FLASH_IMPLEMENTATION.md")
        self.assertIn("xeway-hyflash41-fetch.service", contract)
        self.assertIn("2026-12-25T02:25:50.262176+00:00", contract)

    def test_the_two_offered_builds_and_exact_four_files_are_pinned(self):
        self.assertEqual(set(self.tiers), {"Q3_K", "Q4_K_M"})
        found = {f["path"]: f for t in self.tiers.values() for f in t["files"]}
        self.assertEqual(set(found), set(X.HY41FLASH_PINS))
        self.assertEqual(len(found), 4)
        for name, (size, sha) in X.HY41FLASH_PINS.items():
            self.assertEqual((found[name]["size"], found[name]["sha256"]), (size, sha))
        for tier, t in self.tiers.items():
            self.assertEqual(t["download"], sum(f["size"] for f in t["files"]))
            self.assertFalse(t["known"])
            expected_status = "qualified" if tier == "Q4_K_M" else "static"
            self.assertEqual(t["capability"]["status"], expected_status)
        self.assertTrue(all(revision == X.HY41FLASH_REVISION for _repo, _refresh, revision in self.calls))
        url = X.hf_url(self.e["repo"], "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf", self.e["revision"])
        self.assertIn(f"/resolve/{X.HY41FLASH_REVISION}/", url)

    def test_fetch_uses_pinned_revision_without_network(self):
        t = self.tiers["Q4_K_M"]
        source = t["files"][0]
        payload = b"tiny host fixture, not model weights"
        sha = hashlib.sha256(payload).hexdigest()
        get = {**source, "repo": self.e["repo"], "dst": t["dir"] / source["name"], "size": len(payload), "sha256": sha}
        commands = []

        class Proc:
            returncode = 0
            stderr = io.BytesIO(b"")

            def poll(self):
                return 0

        def fake_popen(cmd, **_kwargs):
            commands.append(cmd)
            Path(cmd[cmd.index("-o") + 1]).write_bytes(payload)
            return Proc()

        with mock.patch.object(X, "fetch_plan", return_value={"link": {}, "get": [get], "bytes": len(payload)}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": len(payload), "headroom": 0, "free": len(payload)}), \
                mock.patch.object(X, "FETCH_PROCS", []), \
                mock.patch.object(X, "build_tokenizer", return_value="intentional test stop"), \
                mock.patch.object(X.subprocess, "Popen", side_effect=fake_popen):
            self.assertIsNone(X.fetch(self.e, t, say=lambda _s: None))   # intentional stop: tokenizer preparation
        self.assertEqual(len(commands), 1)
        url = commands[0][-1]
        self.assertEqual(url, X.hf_url(self.e["repo"], source["path"], X.HY41FLASH_REVISION))
        self.assertIn(f"/resolve/{X.HY41FLASH_REVISION}/", url)
        self.assertEqual(X.source_read(t["dir"])["revision"], X.HY41FLASH_REVISION)

    def test_feature_release_selection_and_plain_writer_ignore_newer_default(self):
        self.assertEqual(self.e["needs"], "hy4flash")
        self.assertEqual(X.default_release(), self.nonfeature_release)
        self.assertEqual(X.release_for(self.e), self.feature_release)
        t = self.tiny_tier("feature-plain-writer", b"tiny", "feature-plain-writer")
        with mock.patch.object(X, "default_release", side_effect=AssertionError("default release used")), \
                mock.patch.object(X, "capability_error", return_value=None), \
                mock.patch.object(X, "capability_metadata", return_value=""), \
                mock.patch.object(X, "_config_destination", return_value=("new", "")):
            self.assertEqual(X.release_for(self.e), self.feature_release)
            new = X.write_plain_config(self.e, t, say=lambda _s: None)
        self.assertEqual(new, t["id"])
        written = json.loads((self.root / "configs" / f"{new}.json").read_text())
        self.assertEqual(written["exe"], self.feature_exe)
        middle = self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
        self.assertEqual(X.release_for(self.e), middle)
        self.assertEqual(X.default_release(), self.nonfeature_release)

    def test_no_feature_fetch_refuses_before_planning_or_download(self):
        t = self.tiny_tier("no-feature-fetch", b"tiny", "no-feature-fetch")
        t["dir"] = self.nofeature_root / "models/fetch"
        said = []
        with mock.patch.object(X, "HERE", self.nofeature_root), \
                mock.patch.object(X, "capability_error", return_value=None), \
                mock.patch.object(X, "fetch_plan", side_effect=AssertionError("fetch planned")), \
                mock.patch.object(X.subprocess, "Popen", side_effect=AssertionError("download started")):
            self.assertEqual(X.default_release(), self.only_nonfeature_release)
            self.assertIsNone(X.release_for(self.e))
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertTrue(any("feature hy4flash" in line and "nothing downloaded" in line for line in said), said)
        self.assertFalse(t["dir"].exists())

    def test_no_feature_writers_and_template_fail_closed(self):
        t = self.tiny_tier("no-feature-writers", b"tiny", "no-feature-writers")
        said = []
        with mock.patch.object(X, "HERE", self.nofeature_root), \
                mock.patch.object(X, "CONFIGS", self.nofeature_root / "configs"), \
                mock.patch.object(X, "STATE", self.nofeature_root / "state"), \
                mock.patch.object(X, "capability_error", return_value=None), \
                mock.patch.object(X, "capability_metadata", side_effect=AssertionError("metadata prepared")), \
                mock.patch.object(X, "running", side_effect=AssertionError("server inspected")), \
                mock.patch.object(X, "_intel_cards", return_value=[]):
            self.assertIsNone(X.write_plain_config(self.e, t, say=said.append))
            self.assertIsNone(X.write_config(self.e, t, say=said.append))
            templates = X.builtin_templates()
        self.assertEqual(sum("no config written" in line for line in said), 2, said)
        self.assertTrue(any("feature hy4flash" in line for line in said), said)
        self.assertFalse((self.nofeature_root / "configs").exists())
        template = next(item for item in templates if item["id"] == "template-hy41flash")
        self.assertIn("feature hy4flash", template["error"])
        self.assertEqual(template["cfg"]["exe"], str(self.nofeature_root / "release/none/engine/strata"))
        with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")):
            self.assertFalse(X.start(template, say=lambda _s: None))

    def test_handwritten_nonfeature_configs_refuse_plan_and_start_before_boundaries(self):
        native, pins = self.tiny_pinned_native("Q4_K_M", b"tiny hand-written release-gate fixture")
        with pins:
            for label, xp in (("declared", {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}),
                              ("content-only", None)):
                with self.subTest(label=label):
                    cfg = {"exe": self.nonfeature_exe, "args": ["--native", str(native)]}
                    if xp is not None:
                        cfg["xeway"] = xp
                    feature_cfg = dict(cfg, exe=self.feature_exe)
                    self.assertEqual(X.config_capability_error({"id": label + "-feature", "cfg": feature_cfg}), "")
                    m = {"id": "handwritten-" + label, "path": str(self.root / "configs" / (label + ".json")),
                         "cfg": cfg}
                    gate = X.config_capability_error(m)
                    self.assertIn("feature hy4flash", gate)
                    with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                        plan = X.start_plan(m)
                    self.assertIn("discovery only", plan["error"])
                    self.assertIn("feature hy4flash", plan["error"])
                    said = []
                    with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                            mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                            mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")), \
                            mock.patch.object(X, "_stop_one", side_effect=AssertionError("server stop")):
                        self.assertFalse(X.start(m, say=said.append))
                    self.assertTrue(any("feature hy4flash" in line for line in said), said)

    def test_feature_release_positive_control_reaches_mocked_launch(self):
        native, pins = self.tiny_pinned_native("Q4_K_M", b"tiny positive release-gate launch fixture")
        cfg = {"exe": self.feature_exe, "args": ["--native", str(native)],
               "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
        m = {"id": "positive", "path": str(self.root / "configs/positive.json"), "cfg": cfg}
        launched, said = [], []

        class Lock:
            closed = False

            def close(self):
                self.closed = True

        lock = Lock()

        def fake_launch(model):
            launched.append(model["cfg"]["exe"])
            return object()

        with pins, \
                mock.patch.object(X, "_lock", return_value=lock), \
                mock.patch.object(X, "start_plan", return_value={"error": None, "stop": [], "cards": []}), \
                mock.patch.object(X, "tensor_cache_refresh", side_effect=lambda model, _say: model), \
                mock.patch.object(X, "launch_gap", return_value=None), \
                mock.patch.object(X, "port_busy", return_value=False), \
                mock.patch.object(X, "serve_port", return_value=32123), \
                mock.patch.object(X, "cards_words", return_value="no cards"), \
                mock.patch.object(X, "serve_host", return_value="127.0.0.1"), \
                mock.patch.object(X, "behind_router", return_value=False), \
                mock.patch.object(X, "router_settings", return_value={"on": False}), \
                mock.patch.object(X, "_stop_one", side_effect=AssertionError("server stop")), \
                mock.patch.object(X, "launch", side_effect=fake_launch):
            self.assertTrue(X.start(m, say=said.append, wait=False))
        self.assertEqual(launched, [self.feature_exe])
        self.assertTrue(lock.closed)
        self.assertTrue(any("stays off release xeway-new-other" in line for line in said), said)
        self.assertTrue(any("starting positive" in line for line in said), said)

    def test_follow_release_skips_nonfeature_and_honors_pin(self):
        cfg = {"exe": self.feature_exe, "args": [], "xeway": {"family": self.e["family"]}}
        path = self.root / "configs/follow.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        m = {"id": "follow", "path": path, "cfg": cfg}
        with mock.patch.object(X, "release_dropped", return_value=[]):  # inert fixtures are never executed
            why = []
            self.assertIsNone(X.newer_release(cfg, why))
            self.assertTrue(any("feature hy4flash is absent" in line for line in why), why)
            said = []
            unchanged = X.follow_release(m, say=said.append)
            self.assertEqual(unchanged["cfg"]["exe"], self.feature_exe)
            self.assertEqual(json.loads(path.read_text())["exe"], self.feature_exe)
            middle = self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
            why = []
            self.assertEqual(X.newer_release(cfg, why), middle)
            self.assertTrue(any("xeway-new-other" in line and "feature hy4flash" in line for line in why), why)
            moved = X.follow_release(m, say=said.append)
            self.assertEqual(moved["cfg"]["exe"], str(middle / "engine/strata"))
            self.assertEqual(json.loads(path.read_text())["exe"], str(middle / "engine/strata"))
            pinned = json.loads(json.dumps(cfg))
            pinned["xeway"]["release_pin"] = True
            self.assertIsNone(X.newer_release(pinned))

    def test_rollback_refuses_nonfeature_and_allows_feature(self):
        middle = self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
        old_cfg = {"exe": self.feature_exe, "args": [], "xeway": {"family": self.e["family"]}}
        mid_cfg = {"exe": str(middle / "engine/strata"), "args": [], "xeway": {"family": self.e["family"]}}
        path = self.root / "configs/rollback-positive.json"
        path.write_text(json.dumps(mid_cfg), encoding="utf-8")
        moved = {"id": "rollback-positive", "path": path, "cfg": mid_cfg,
                 "moved": {"from": self.feature_release.name, "to": middle.name, "engine": True,
                           "gone": False, "text": json.dumps(old_cfg)}}
        said = []
        with mock.patch.object(X, "log_path", return_value=self.root / "state/rollback.log"):
            restored = X.release_back(moved, 1, say=said.append)
        self.assertEqual(restored["cfg"]["exe"], self.feature_exe)
        self.assertEqual(json.loads(path.read_text())["exe"], self.feature_exe)
        self.assertIn(middle.name, json.loads(path.read_text())["xeway"]["release_skip"])

        nonfeature_cfg = {"exe": self.nonfeature_exe, "args": [], "xeway": {"family": self.e["family"]}}
        path = self.root / "configs/rollback-negative.json"
        path.write_text(json.dumps(mid_cfg), encoding="utf-8")
        before = path.read_bytes()
        moved = {"id": "rollback-negative", "path": path, "cfg": mid_cfg,
                 "moved": {"from": self.nonfeature_release.name, "to": middle.name, "engine": True,
                           "gone": False, "text": json.dumps(nonfeature_cfg)}}
        said = []
        with mock.patch.object(X, "log_path", return_value=self.root / "state/rollback.log"):
            self.assertIsNone(X.release_back(moved, 1, say=said.append))
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(any("feature hy4flash is absent" in line and "left unchanged" in line
                            for line in said), said)

    def test_content_only_follow_skips_nonfeature_and_allows_feature(self):
        cfg, _native, pins = self.content_only_cfg(self.feature_exe, b"C" * 64)
        self.assertIsNone(X.family_of({"cfg": cfg}))
        path = self.root / "configs/content-only-follow.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        m = {"id": "content-only-follow", "path": path, "cfg": cfg}
        with pins, mock.patch.object(X, "release_dropped", return_value=[]):  # inert fixtures are never executed
            self.assertEqual(X.config_capability_error(m), "")
            why = []
            self.assertIsNone(X.newer_release(cfg, why))
            self.assertTrue(any("xeway-new-other" in line and "feature hy4flash is absent" in line
                                for line in why), why)
            before = path.read_bytes()
            entries = sorted(p.name for p in path.parent.iterdir())
            said = []
            unchanged = X.follow_release(m, say=said.append)
            self.assertEqual(unchanged["cfg"]["exe"], self.feature_exe)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), entries)
            self.assertTrue(any("stays off release xeway-new-other" in line for line in said), said)

            middle = self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
            why = []
            self.assertEqual(X.newer_release(cfg, why), middle)
            self.assertTrue(any("xeway-new-other" in line and "feature hy4flash" in line for line in why), why)
            moved = X.follow_release(m, say=said.append)
            self.assertEqual(moved["cfg"]["exe"], str(middle / "engine/strata"))
            self.assertEqual(json.loads(path.read_text())["exe"], str(middle / "engine/strata"))
            self.assertEqual(X.config_capability_error(moved), "")
            with mock.patch.object(X, "log_path", return_value=self.root / "state/content-only-positive.log"):
                restored = X.release_back(moved, 1, say=said.append)
            self.assertIsNotNone(restored)
            self.assertEqual(restored["cfg"]["exe"], self.feature_exe)
            on_disk = json.loads(path.read_text())
            self.assertEqual(on_disk["exe"], self.feature_exe)
            self.assertIn(middle.name, on_disk["xeway"]["release_skip"])
            pinned = json.loads(json.dumps(cfg))
            pinned["xeway"] = {"release_pin": True}
            self.assertIsNone(X.newer_release(pinned))

    def test_content_only_current_and_rollback_nonfeature_refuse_without_writes(self):
        cfg, _native, pins = self.content_only_cfg(self.nonfeature_exe, b"N" * 64)
        self.release_fixture("xeway-new-hy4flash", "hy4flash", 300)
        path = self.root / "configs/content-only-current.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        m = {"id": "content-only-current", "path": path, "cfg": cfg}
        with pins, mock.patch.object(X, "release_dropped", return_value=[]):
            self.assertIn("does not list BUILDINFO feature hy4flash", X.config_capability_error(m))
            why = []
            self.assertIsNone(X.newer_release(cfg, why))
            self.assertTrue(any("current release BUILDINFO feature hy4flash is absent" in line
                                for line in why), why)
            before = path.read_bytes()
            entries = sorted(p.name for p in path.parent.iterdir())
            said = []
            unchanged = X.follow_release(m, say=said.append)
            self.assertEqual(unchanged["cfg"]["exe"], self.nonfeature_exe)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), entries)

            middle = self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
            current_cfg = dict(cfg, exe=str(middle / "engine/strata"))
            rollback_path = self.root / "configs/content-only-rollback.json"
            rollback_path.write_text(json.dumps(current_cfg), encoding="utf-8")
            moved = {"id": "content-only-rollback", "path": rollback_path, "cfg": current_cfg,
                     "moved": {"from": self.nonfeature_release.name, "to": middle.name, "engine": True,
                               "gone": False, "text": json.dumps(cfg)}}
            before = rollback_path.read_bytes()
            entries = sorted(p.name for p in rollback_path.parent.iterdir())
            log = self.root / "state/content-only-rollback.log"
            with mock.patch.object(X, "log_path", return_value=log):
                self.assertIsNone(X.release_back(moved, 1, say=said.append))
            self.assertEqual(rollback_path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in rollback_path.parent.iterdir()), entries)
            self.assertFalse(log.exists())
            self.assertTrue(any("feature hy4flash is absent" in line and "left unchanged" in line
                                for line in said), said)

    def test_content_only_lifecycle_missing_ambiguous_and_unreadable_fail_closed(self):
        payload = b"E" * 64
        cfg, native, pins = self.content_only_cfg(self.feature_exe, payload)
        self.assertIsNone(X.family_of({"cfg": cfg}))

        def refused(label: str, candidate: dict) -> None:
            with self.subTest(label=label):
                path = self.root / "configs" / f"content-only-{label}.json"
                path.write_text(json.dumps(candidate), encoding="utf-8")
                m = {"id": f"content-only-{label}", "path": path, "cfg": candidate}
                before = path.read_bytes()
                entries = sorted(p.name for p in path.parent.iterdir())
                why, said = [], []
                with mock.patch.object(X, "release_dropped", return_value=[]):
                    self.assertIsNone(X.newer_release(candidate, why))
                    unchanged = X.follow_release(m, say=said.append)
                self.assertEqual(unchanged["cfg"]["exe"], self.feature_exe)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(sorted(p.name for p in path.parent.iterdir()), entries)
                self.assertTrue(any("could not be verified" in line for line in why), why)
                self.assertTrue(any("could not be verified" in line for line in said), said)

        with pins:
            missing = native.with_name("missing.gguf")
            self.assertEqual(X._hy41_content_identity(str(missing))[0], "no-match")
            self.assertEqual(X._hy41_content_identity(str(missing), missing_status="error")[0], "error")
            refused("missing", dict(cfg, args=["--native", str(missing)]))
            self.assertEqual(X._hy41_content_identity(str(native.parent))[0], "no-match")
            self.assertEqual(X._hy41_content_identity(str(native.parent), missing_status="error")[0], "error")
            refused("nonregular", dict(cfg, args=["--native", str(native.parent)]))
            q3_name = self.tiers["Q3_K"]["files"][0]["name"]
            q4_name = self.tiers["Q4_K_M"]["files"][0]["name"]
            sha = hashlib.sha256(payload).hexdigest()
            with mock.patch.dict(self.e, {"pin": {q3_name: (len(payload), sha), q4_name: (len(payload), sha)}}):
                refused("ambiguous", cfg)
            with mock.patch.object(X, "_cached_artifact_hash", side_effect=OSError("simulated unreadable")):
                refused("unreadable", cfg)

    def test_content_only_lifecycle_changing_content_fails_closed_before_writes(self):
        payload, replacement = b"D" * 64, b"X" * 64
        cfg, native, pins = self.content_only_cfg(self.feature_exe, payload)
        self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
        path = self.root / "configs/content-only-changing.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        m = {"id": "content-only-changing", "path": path, "cfg": cfg}
        with pins:
            real_hash = X._cached_artifact_hash

            def changing_during_hash(f, namespace, hash_now=False):
                got = real_hash(f, namespace, hash_now)
                native.write_bytes(replacement)
                return got

            with mock.patch.object(X, "_cached_artifact_hash", side_effect=changing_during_hash):
                why = []
                self.assertIsNone(X.newer_release(cfg, why))
            self.assertTrue(any("could not be verified" in line for line in why), why)

            native.write_bytes(payload)

            def changing_before_write(_old, _new, _g=None):
                native.write_bytes(replacement)
                return False

            before = path.read_bytes()
            entries = sorted(p.name for p in path.parent.iterdir())
            said = []
            with mock.patch.object(X, "release_dropped", return_value=[]), \
                    mock.patch.object(X, "same_engine", side_effect=changing_before_write):
                unchanged = X.follow_release(m, say=said.append)
            self.assertEqual(unchanged["cfg"]["exe"], self.feature_exe)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), entries)
            self.assertTrue(any("cannot follow release" in line and "could not be verified" in line
                                for line in said), said)

    def test_follow_refuses_content_transitions_before_writes(self):
        payload, replacement = b"T" * 64, b"X" * 64
        cfg, native, pins = self.content_only_cfg(self.feature_exe, payload, arch=None)
        self.release_fixture("xeway-mid-hy4flash", "hy4flash", 150)
        self.assertIsNone(X.family_of({"cfg": cfg}))
        original_newer = X.newer_release
        original_needs = X._lifecycle_content_needs

        def files(directory):
            return {str(path.relative_to(directory)): path.read_bytes()
                    for path in directory.rglob("*") if path.is_file()}

        def assert_refused(label, initial, mutation, expected):
            native.write_bytes(initial)
            path = self.root / "configs" / f"transition-{label}.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            m = {"id": f"transition-{label}", "path": path, "cfg": cfg}
            before = path.read_bytes()
            configs_before = files(self.root / "configs")
            state_before = files(self.root / "state")
            said = []

            def mutating_newer(candidate, why=None):
                result = original_newer(candidate, why)
                mutation()
                return result

            with mock.patch.object(X, "newer_release", mutating_newer), \
                    mock.patch.object(X, "release_dropped", return_value=[]):
                unchanged = X.follow_release(m, say=said.append)
            self.assertIsNone(unchanged.get("moved"))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(files(self.root / "configs"), configs_before)
            self.assertEqual(files(self.root / "state"), state_before)
            self.assertTrue(any(expected in line and "left unchanged" in line for line in said), said)
            return said

        with pins:
            with self.subTest(label="independent-test-c"):
                said = assert_refused("independent-c", payload,
                                      lambda: native.write_bytes(replacement),
                                      "content classification or release requirement changed during selection")
                self.assertTrue(any("Q4_K_M" in line and "no-match" in line for line in said), said)
                self.assertEqual(original_needs(cfg), (None, ""))

            with self.subTest(label="generic-to-hy41"):
                buildinfo = self.nonfeature_release / "BUILDINFO"
                os.utime(buildinfo, (50, 50))  # only the mid feature release is a candidate in this window
                try:
                    assert_refused("generic-to-hy41", replacement,
                                   lambda: native.write_bytes(payload),
                                   "content classification or release requirement changed during selection")
                finally:
                    os.utime(buildinfo, (200, 200))

            q3_payload = b"R" * 64
            q4_name = self.tiers["Q4_K_M"]["files"][0]["name"]
            q3_name = self.tiers["Q3_K"]["files"][0]["name"]
            tier_pins = {q4_name: (64, hashlib.sha256(payload).hexdigest()),
                         q3_name: (64, hashlib.sha256(q3_payload).hexdigest())}
            with mock.patch.dict(self.e, {"pin": tier_pins}):
                with self.subTest(label="same-need-tier-transition"):
                    self.assertEqual(original_needs(cfg)[0], "hy4flash")
                    said = assert_refused("same-need-tier", payload,
                                          lambda: native.write_bytes(q3_payload),
                                          "content classification or release requirement changed during selection")
                    self.assertEqual(original_needs(cfg)[0], "hy4flash")
                    self.assertTrue(any("Q4_K_M" in line and "Q3_K" in line for line in said), said)

            with self.subTest(label="deletion"):
                assert_refused("deletion", payload, lambda: native.unlink(), "could not be verified")

            with self.subTest(label="release-pin"):
                missing = native.with_name("missing.gguf")
                pinned = dict(cfg, args=["--native", str(missing)], xeway={"release_pin": True})
                path = self.root / "configs/transition-pinned.json"
                path.write_text(json.dumps(pinned), encoding="utf-8")
                m = {"id": "transition-pinned", "path": path, "cfg": pinned}
                before = path.read_bytes()
                configs_before = files(self.root / "configs")
                state_before = files(self.root / "state")
                calls = []

                def counting_needs(candidate):
                    calls.append(candidate)
                    return original_needs(candidate)

                with mock.patch.object(X, "_lifecycle_content_needs", counting_needs):
                    unchanged = X.follow_release(m, say=lambda _s: None)
                self.assertIsNone(unchanged.get("moved"))
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(files(self.root / "configs"), configs_before)
                self.assertEqual(files(self.root / "state"), state_before)
                self.assertEqual(calls, [])

    def test_generic_no_match_keeps_legacy_follow_and_rollback(self):
        payload, other = b"G" * 64, b"H" * 64
        cfg, _native, _pins = self.content_only_cfg(self.nonfeature_exe, payload, arch=None)
        self.assertIsNone(X.family_of({"cfg": cfg}))
        name = self.tiers["Q4_K_M"]["files"][0]["name"]
        pin = {name: (len(payload), hashlib.sha256(other).hexdigest())}
        generic_new = self.release_fixture("xeway-generic-new", "shared-pass", 300)
        path = self.root / "configs/generic-no-match.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        m = {"id": "generic-no-match", "path": path, "cfg": cfg}
        with mock.patch.dict(self.e, {"pin": pin}), mock.patch.object(X, "release_dropped", return_value=[]):
            self.assertEqual(X.config_capability_error(m), "")
            self.assertEqual(X.newer_release(cfg, []), generic_new)
            original_needs = X._lifecycle_content_needs
            calls = []

            def counting_needs(candidate):
                calls.append(candidate)
                return original_needs(candidate)

            with mock.patch.object(X, "_lifecycle_content_needs", counting_needs):
                moved = X.follow_release(m, say=lambda _s: None)
            self.assertEqual(len(calls), 2)
            self.assertEqual(moved["cfg"]["exe"], str(generic_new / "engine/strata"))
            with mock.patch.object(X, "log_path", return_value=self.root / "state/generic-no-match.log"):
                restored = X.release_back(moved, 1, say=lambda _s: None)
            self.assertIsNotNone(restored)
            self.assertEqual(restored["cfg"]["exe"], self.nonfeature_exe)
            on_disk = json.loads(path.read_text())
            self.assertEqual(on_disk["exe"], self.nonfeature_exe)
            self.assertIn(generic_new.name, on_disk["xeway"]["release_skip"])
            self.assertEqual(X.config_capability_error(restored), "")

    def test_stale_readme_names_and_projector_are_not_discovered(self):
        found = {f["path"] for t in self.tiers.values() for f in t["files"]}
        self.assertTrue(set(STALE_NAMES).isdisjoint(found))
        self.assertEqual(set(self.tiers), {"Q3_K", "Q4_K_M"})   # removed IQ2/SPARK builds are not discovered
        self.assertFalse(self.e.get("vision"))
        self.assertNotIn("mmproj", self.e)
        cfg = {"arch": "hy_v4_flash", "xeway": {"family": self.e["family"]}}
        modes, why = X.vision_modes(cfg)
        self.assertEqual(modes, ["off"])
        self.assertIn("UNVERIFIED", why)
        # Image generation is qualified via xestrata-image and gated on binary presence in the release
        self.assertIn("xestrata-image", X.images_supported(cfg, self.e))
        img_bin = self.feature_release / "engine" / "xestrata-image"
        img_bin.write_bytes(b"#!/bin/sh\n")
        self.assertEqual(X.images_supported(cfg, self.e), "")

    def test_blocked_tiers_cannot_fetch_or_write_config(self):
        blocked_cap = {"status": "blocked", "about": "Discovery only; test gate",
                       "reason": "BF16 ordinary trunk projections are refused by the host static gate; runtime support is UNVERIFIED"}
        caps = {**self.e["capabilities"], "IQ2_AH": blocked_cap}
        t = dict(self.tiers["Q3_K"], tier="IQ2_AH", label="IQ2_AH",
                 id="xeway-hy41flash-angelslim-iq2-ah", capability=blocked_cap)
        with mock.patch.dict(self.e, {"capabilities": caps}):
            with mock.patch.object(X, "fetch_plan", side_effect=AssertionError("fetch planned")):
                self.assertIsNone(X.fetch(self.e, t, say=lambda _s: None))
            with mock.patch.object(X, "template_for", side_effect=AssertionError("template selected")):
                self.assertIsNone(X.write_config(self.e, t, say=lambda _s: None))
            self.assertIn("UNVERIFIED", X.capability_error(self.e, t))
            forged = dict(t, capability={"status": "static", "reason": ""})
            self.assertIn("UNVERIFIED", X.capability_error(self.e, forged))
            with mock.patch.object(X, "fetch_plan", side_effect=AssertionError("fetch planned")):
                self.assertIsNone(X.fetch(self.e, forged, say=lambda _s: None))
            with mock.patch.object(X, "template_for", side_effect=AssertionError("template selected")):
                self.assertIsNone(X.write_config(self.e, forged, say=lambda _s: None))
        unknown = dict(self.tiers["Q4_K_M"], tier="Q9_K_M", capability={"status": "static", "reason": ""})
        self.assertIn("could not be verified", X.capability_error(self.e, unknown))

    def test_blocked_configs_cannot_plan_or_start(self):
        blocked_cap = {"status": "blocked", "about": "Discovery only; test gate",
                       "reason": "test-blocked; runtime support is UNVERIFIED"}
        native, pins = self.tiny_pinned_native("Q3_K", b"tiny blocked Q3_K capability control")
        caps = {**self.e["capabilities"], "Q3_K": blocked_cap}
        catalog_cfg = {"exe": self.feature_exe,
                       "args": ["--native", str(native), "--max-context", "32768"],
                       "xeway": {"family": self.e["family"], "hf": {"tier": "Q3_K"}}}
        recorded_cfg = {"exe": self.feature_exe, "args": ["--native", str(native)],
                        "xeway": {"family": self.e["family"],
                                  "capability": {"status": "blocked", "detail": "Q3_K is blocked"}}}
        handwritten_cfg = {"exe": self.feature_exe, "args": ["--native", str(native)]}
        malformed_cfg = {"exe": self.feature_exe, "args": ["--native", str(native)],
                         "xeway": "hand-written metadata"}
        conflicting_tier_cfg = {"exe": self.feature_exe, "args": ["--native", str(native)],
                                "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"},
                                          "capability": {"status": "static", "runtime_support": "UNVERIFIED"}}}
        conflicting_family_cfg = {"exe": self.feature_exe, "args": ["--native", str(native)],
                                  "xeway": {"family": "swift", "hf": {"tier": "Q4_K_M"}}}
        with pins, mock.patch.dict(self.e, {"capabilities": caps}):
            for cfg in (catalog_cfg, recorded_cfg, handwritten_cfg, malformed_cfg,
                        conflicting_tier_cfg, conflicting_family_cfg):
                with self.subTest(config=cfg):
                    m = {"id": "blocked", "path": str(self.root / "configs" / "blocked.json"), "cfg": cfg}
                    self.assertTrue(X.config_capability_error(m))
                    with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                        plan = X.start_plan(m)
                    self.assertIn("discovery only", plan["error"])
                    with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                            mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                            mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                        self.assertFalse(X.start(m, say=lambda _s: None))
            unknown_native = native.with_name("Hy4.1-flash-Q9_K_M-00001-of-00002.gguf")
            unknown_cfg = {"exe": self.feature_exe, "args": ["--native", str(unknown_native)],
                           "xeway": {"family": self.e["family"]}}
            self.assertIn("could not be verified", X.config_capability_error({"id": "unknown", "cfg": unknown_cfg}))
        static_native, static_pins = self.tiny_pinned_native("Q4_K_M", b"tiny static Q4_K_M capability control")
        static_cfg = {"exe": self.feature_exe, "args": ["--native", str(static_native)],
                      "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
        with static_pins:
            self.assertEqual(X.config_capability_error({"id": "static", "cfg": static_cfg}), "")

    def test_pinned_capability_aliases_use_content_not_pathnames(self):
        q3_name = self.tiers["Q3_K"]["files"][0]["name"]
        safe_name = self.tiers["Q4_K_M"]["files"][0]["name"]
        blocked_bytes, safe_bytes = b"A" * 64, b"B" * 64
        pins = {q3_name: (len(blocked_bytes), hashlib.sha256(blocked_bytes).hexdigest()),
                safe_name: (len(safe_bytes), hashlib.sha256(safe_bytes).hexdigest())}
        blocked_cap = {"status": "blocked", "about": "Discovery only; test gate",
                       "reason": "test-blocked; runtime support is UNVERIFIED"}
        caps = {**self.e["capabilities"], "Q3_K": blocked_cap}

        def artifact(folder: str, name: str, payload: bytes | None = None, source: Path | None = None,
                     symlink: bool = False) -> Path:
            path = self.root / "models" / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if symlink:
                path.symlink_to(source)
            elif source is not None:
                os.link(source, path)
            else:
                path.write_bytes(payload)
            return path

        blocked = artifact("blocked-source", q3_name, blocked_bytes)
        blocked_aliases = [blocked,
                           artifact("blocked-hardlink", safe_name, source=blocked),
                           artifact("blocked-symlink", safe_name, source=blocked, symlink=True)]
        safe = artifact("safe-source", safe_name, safe_bytes)
        safe_aliases = [safe,
                        artifact("safe-hardlink", q3_name, source=safe),
                        artifact("safe-symlink", q3_name, source=safe, symlink=True)]

        def cfg(native: Path, tier: str) -> dict:
            return {"exe": self.feature_exe, "arch": "hy_v4_flash",
                    "args": ["--native", str(native)],
                    "xeway": {"family": self.e["family"], "hf": {"tier": tier}}}

        with mock.patch.dict(self.e, {"pin": pins, "capabilities": caps}):
            blocked_gates = [X.config_capability_error({"id": "blocked-alias", "cfg": cfg(path, "Q3_K")})
                             for path in blocked_aliases]
            self.assertTrue(all(blocked_gates))
            self.assertEqual(len(set(blocked_gates)), 1)  # the pathname cannot change the content decision
            self.assertIn("test-blocked", blocked_gates[0])
            for path in blocked_aliases:
                m = {"id": "blocked-alias", "cfg": cfg(path, "Q3_K")}
                with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                    self.assertIn("discovery only", X.start_plan(m)["error"])
                with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                        mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                        mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                    self.assertFalse(X.start(m, say=lambda _s: None))

            safe_gates = [X.config_capability_error({"id": "safe-alias", "cfg": cfg(path, "Q4_K_M")})
                          for path in safe_aliases]
            self.assertEqual(safe_gates, ["", "", ""])  # valid bytes stay valid under every alias name
            self.assertIn("conflicts with native artifact tier",
                          X.config_capability_error({"id": "tier-conflict", "cfg": cfg(safe, "Q3_K")}))
            unknown = artifact("unknown", safe_name, b"C" * 64)
            self.assertIn("could not be verified",
                          X.config_capability_error({"id": "unknown-pin", "cfg": cfg(unknown, "Q4_K_M")}))
            missing = self.root / "models" / "missing" / safe_name
            self.assertIn("could not be verified",
                          X.config_capability_error({"id": "missing", "cfg": cfg(missing, "Q4_K_M")}))
            with mock.patch.object(X, "_cached_artifact_hash", return_value=None):
                self.assertIn("could not be verified",
                              X.config_capability_error({"id": "unreadable", "cfg": cfg(safe, "Q4_K_M")}))

            q3_name_alt = self.tiers["Q3_K"]["files"][0]["name"]
            ambiguous_pins = {q3_name_alt: (len(safe_bytes), hashlib.sha256(safe_bytes).hexdigest()),
                              safe_name: (len(safe_bytes), hashlib.sha256(safe_bytes).hexdigest())}
            with mock.patch.dict(self.e, {"pin": ambiguous_pins}):
                self.assertIn("could not be verified",
                              X.config_capability_error({"id": "ambiguous", "cfg": cfg(safe, "Q4_K_M")}))

        generic = {"args": ["--native", str(self.root / "generic" / "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf")]}
        with mock.patch.object(X, "_cached_artifact_hash", side_effect=AssertionError("generic content hashed")):
            self.assertEqual(X.config_capability_error({"id": "generic", "cfg": generic}), "")

    def test_hy41_content_screen_is_independent_of_pathname_and_context(self):
        blocked_name = self.tiers["Q3_K"]["files"][0]["name"]
        safe_name = self.tiers["Q4_K_M"]["files"][0]["name"]
        second_names = [name for name in X.HY41FLASH_PINS if "00002-of-00002.gguf" in name]
        blocked_bytes, safe_bytes, shared_bytes = b"B" * 64, b"S" * 64, b"H" * 64
        pins = {blocked_name: (64, hashlib.sha256(blocked_bytes).hexdigest()),
                safe_name: (64, hashlib.sha256(safe_bytes).hexdigest())}
        pins.update({name: (64, hashlib.sha256(shared_bytes).hexdigest()) for name in second_names})
        blocked_cap = {"status": "blocked", "about": "Discovery only; test gate",
                       "reason": "test-blocked; runtime support is UNVERIFIED"}
        generic_name = "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf"
        cases = (
            ("unknown-no-metadata", "renamed.gguf", blocked_bytes, None, None, "test-blocked"),
            ("generic-no-metadata", generic_name, blocked_bytes, None, None, "test-blocked"),
            ("generic-declared", generic_name, blocked_bytes, {"family": "nemochonk-unsloth"}, None, "conflicts"),
            ("unknown-generic-arch", "renamed.gguf", blocked_bytes, None, "nemochonk", "conflicts"),
            ("generic-shared-second", generic_name, shared_bytes, None, None, "could not be verified"),
            ("unknown-shared-second", "renamed.gguf", shared_bytes, None, None, "could not be verified"),
        )

        def refused(m: dict) -> str:
            gate = X.config_capability_error(m)
            self.assertTrue(gate)
            with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                self.assertTrue(X.start_plan(m)["error"])
            with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                    mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                    mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                self.assertFalse(X.start(m, say=lambda _s: None))
            return gate

        with mock.patch.dict(self.e, {"pin": pins, "capabilities": {**self.e["capabilities"], "Q3_K": blocked_cap}}):
            for label, filename, payload, xp, arch, expected in cases:
                with self.subTest(label=label):
                    native = self.root / "contexts" / label / filename
                    native.parent.mkdir(parents=True, exist_ok=True)
                    native.write_bytes(payload)
                    cfg = {"exe": self.feature_exe, "args": ["--native", str(native)]}
                    if xp is not None:
                        cfg["xeway"] = xp
                    if arch is not None:
                        cfg["arch"] = arch
                    self.assertIn(expected, refused({"id": label, "cfg": cfg}))

            blocked = self.root / "contexts" / blocked_name
            blocked.write_bytes(blocked_bytes)
            blocked_cfg = {"exe": self.feature_exe, "arch": "hy_v4_flash",
                           "args": ["--native", str(blocked)]}
            self.assertIn("test-blocked", refused({"id": "blocked-control", "cfg": blocked_cfg}))

            for label, filename, xp in (("valid-hy-name", safe_name,
                                          {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}),
                                         ("valid-renamed", "renamed-safe.gguf", None),
                                         ("valid-generic-name", generic_name, None)):
                with self.subTest(control=label):
                    native = self.root / "contexts" / label / filename
                    native.parent.mkdir(parents=True, exist_ok=True)
                    native.write_bytes(safe_bytes)
                    cfg = {"exe": self.feature_exe, "arch": "hy_v4_flash",
                           "args": ["--native", str(native)]}
                    if xp is not None:
                        cfg["xeway"] = xp
                    self.assertEqual(X.config_capability_error({"id": label, "cfg": cfg}), "")

            generic = self.root / "contexts" / "different-size" / generic_name
            generic.parent.mkdir(parents=True, exist_ok=True)
            generic.write_bytes(b"generic payload with a different size")
            generic_cfg = {"exe": self.feature_exe, "args": ["--native", str(generic)]}
            with mock.patch.object(X, "_cached_artifact_hash", side_effect=AssertionError("generic file hashed")):
                self.assertEqual(X.config_capability_error({"id": "different-size", "cfg": generic_cfg}), "")

            generic.write_bytes(b"U" * 64)       # same size as the pins, but no Hy SHA match
            with mock.patch.object(X, "_cached_artifact_hash", wraps=X._cached_artifact_hash) as hashed:
                self.assertEqual(X.config_capability_error({"id": "generic-no-pin-match", "cfg": generic_cfg}), "")
                self.assertEqual(hashed.call_count, 1)

    def test_malformed_config_structures_fail_before_start_boundaries(self):
        for cfg in ([], {"args": [], "xeway": []}):
            with self.subTest(config=cfg):
                m = {"id": "malformed-structure", "cfg": cfg}
                self.assertTrue(X.config_capability_error(m))
                with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                    plan = X.start_plan(m)
                self.assertIn("discovery only", plan["error"])
                with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                        mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                        mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                    self.assertFalse(X.start(m, say=lambda _s: None))

    def test_duplicate_scalar_args_fail_before_start_boundaries(self):
        safe = self.tiers["Q4_K_M"]
        other = self.tiers["Q3_K"]
        safe_native = str(safe["dir"] / safe["files"][0]["name"])
        blocked_native = str(other["dir"] / other["files"][0]["name"])
        for first, second in ((safe_native, blocked_native), (blocked_native, safe_native)):
            with self.subTest(first=first, second=second):
                cfg = {"exe": self.feature_exe, "arch": "hy_v4_flash",
                       "args": ["--native", first, "--native", second]}
                m = {"id": "duplicate-native", "cfg": cfg}
                self.assertIn("--native must be supplied only once", X.config_capability_error(m))
                self.assertEqual(X.arg_of(cfg, "--native"), second)  # the engine's last-one-wins view
                with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                    self.assertIn("discovery only", X.start_plan(m)["error"])
                with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                        mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                        mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                    self.assertFalse(X.start(m, say=lambda _s: None))

        for flag, values in (("--draft-model", ("safe.pack", "blocked.pack")),
                             ("--mtp-gguf", ("safe.gguf", "blocked.gguf")),
                             ("--ple-gguf", ("safe.gguf", "blocked.gguf")),
                             ("--draft", ("off", "mtp")), ("--spec", ("0", "3"))):
            with self.subTest(flag=flag):
                cfg = {"args": ["--native", safe_native, flag, values[0], flag, values[1]]}
                self.assertIn("must be supplied only once", X._config_argument_error(cfg["args"]))
        self.assertIn("must be supplied only once",
                      X._config_argument_error(["--loop-ckpt", "a", "--loop-adapter", "b"]))
        self.assertEqual(X._config_argument_error(["--native", safe_native, "--draft", "off", "--spec", "0"]), "")
        self.assertEqual(X._config_argument_error(["--native-dense-gguf", "a", "--native-dense-gguf", "b"]), "")
        valid_native, pins = self.tiny_pinned_native("Q4_K_M", b"tiny valid single-native control")
        valid = {"exe": self.feature_exe, "args": ["--native", str(valid_native)],
                 "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
        with pins:
            self.assertEqual(X.config_capability_error({"id": "valid-single", "cfg": valid}), "")

    def test_batch_slot_parallel_aliases_fail_before_start_boundaries(self):
        native, pins = self.tiny_pinned_native("Q4_K_M", b"tiny shared batch-selector control")
        aliases = ("--batch", "--slots", "--parallel")
        with pins:
            for first in aliases:
                for second in aliases:
                    with self.subTest(first=first, second=second):
                        args = ["--native", str(native), first, "2", second, "3"]
                        cfg = {"exe": self.feature_exe, "arch": "hy_v4_flash", "parallel": 2,
                               "args": args, "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
                        m = {"id": "shared-batch-alias", "cfg": cfg}
                        error = X._config_argument_error(args)
                        self.assertIn("--batch/--slots/--parallel must be supplied only once", error)
                        self.assertEqual(X.config_capability_error(m), error)
                        with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                            self.assertIn("discovery only", X.start_plan(m)["error"])
                        with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                                mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                                mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                            self.assertFalse(X.start(m, say=lambda _s: None))
            for flag in aliases:
                with self.subTest(valid_single=flag):
                    args = ["--native", str(native), flag, "2"]
                    cfg = {"exe": self.feature_exe, "arch": "hy_v4_flash", "args": args,
                           "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
                    self.assertEqual(X._config_argument_error(args), "")
                    self.assertEqual(X.config_capability_error({"id": "valid-single-alias", "cfg": cfg}), "")

        for args in (["--native-dense-gguf", "a", "--native-dense-gguf", "b"],
                     ["--control-vector", "a", "--control-vector", "b"],
                     ["--control-vector-scaled", "a:1", "--control-vector-scaled", "b:0.5"],
                     ["--expert-cache-device1", "1", "--expert-cache-device2", "2",
                      "--expert-cache-device3", "3"],
                     ["--fp8", "--quant", "--fp8"]):       # valueless/repeatable options stay valid
            with self.subTest(repeatable=args):
                self.assertEqual(X._config_argument_error(args), "")
        self.assertIn("--gpu must be supplied only once",
                      X._config_argument_error(["--gpu", "0000:01:00.0", "--gpu", "0000:02:00.0"]))
        self.assertIn("--expert-cache-device1 must be supplied only once",
                      X._config_argument_error(["--expert-cache-device1", "1", "--expert-cache-device1", "2"]))

    def test_unknown_native_identity_fails_closed_in_capability_contexts(self):
        unknown = str(self.root / "renamed-spark.gguf")
        unknown_tier = str(self.root / "angelslim-hy41flash-Q9_K_M" /
                           "Hy4.1-flash-Q9_K_M-00001-of-00002.gguf")
        generic = str(self.root / "unsloth-NemoChonk-Nano-95B-A7B-UD-Q4_K_XL" /
                      "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
        cases = {
            "arch-only": {"arch": "hy_v4_flash", "args": ["--native", unknown]},
            "arch-static-record": {"arch": "hy_v4_flash", "args": ["--native", unknown],
                                   "xeway": {"capability": {"status": "static", "runtime_support": "UNVERIFIED"}}},
            "declared-family": {"args": ["--native", unknown], "xeway": {"family": self.e["family"]}},
            "declared-tier": {"args": ["--native", unknown], "xeway": {"hf": {"tier": "Q4_K_M"}}},
            "record-only": {"args": ["--native", unknown],
                            "xeway": {"capability": {"status": "static", "runtime_support": "UNVERIFIED"}}},
            "renamed-artifact": {"arch": "hy_v4_flash", "args": ["--native", unknown]},
            "unknown-tier": {"arch": "hy_v4_flash", "args": ["--native", unknown_tier]},
            "arch-artifact-conflict": {"arch": "hy_v4_flash", "args": ["--native", generic]},
        }
        for name, cfg in cases.items():
            with self.subTest(name=name):
                cfg.setdefault("exe", self.feature_exe)
                m = {"id": name, "cfg": cfg}
                self.assertTrue(X.config_capability_error(m))
                with mock.patch.object(X, "servers", side_effect=AssertionError("server discovery")):
                    self.assertIn("discovery only", X.start_plan(m)["error"])
                with mock.patch.object(X, "_lock", side_effect=AssertionError("start lock")), \
                        mock.patch.object(X, "follow_release", side_effect=AssertionError("release change")), \
                        mock.patch.object(X, "launch", side_effect=AssertionError("GPU launch")):
                    self.assertFalse(X.start(m, say=lambda _s: None))
                with mock.patch.object(X, "family_of", side_effect=AssertionError("update family metadata used")):
                    self.assertIsNone(X.size_of_config(m))

        valid_native, pins = self.tiny_pinned_native("Q3_K", b"tiny valid Hy arch-only control")
        valid_hy = {"arch": "hy_v4_flash", "args": ["--native", str(valid_native)]}
        with pins:
            self.assertEqual(X.config_capability_error({"id": "valid-hy", "cfg": valid_hy}), "")
        valid_generic = {"args": ["--native", generic]}
        self.assertEqual(X.config_capability_error({"id": "valid-generic", "cfg": valid_generic}), "")

    def test_static_candidates_write_truthful_configs_with_nextn_off(self):
        for tier in ("Q3_K", "Q4_K_M"):
            with self.subTest(tier=tier):
                t = self.tiers[tier]
                self.normalized_tokenizer(t)
                empty = self.root / "empty-tokenizer"
                empty.mkdir(exist_ok=True)
                cfg = {"exe": self.feature_exe, "tokenizer": str(empty),
                       "args": ["--native", "old.gguf", "--max-context", "1048576", "--layer-split", "auto",
                                "--split-device", "card1", "--draft", "off", "--spec", "0"],
                       "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"}, "xeway": {}}
                template = {"id": "template-hy41flash", "cfg": cfg, "template": {"families": [self.e["family"]]}}
                with mock.patch.object(X, "template_for", return_value=template), \
                        mock.patch.object(X, "running", return_value=None):
                    new = X.write_config(self.e, t, say=lambda _s: None)
                self.assertEqual(new, t["id"])
                written = json.loads((self.root / "configs" / f"{new}.json").read_text())
                self.assertEqual(written["exe"], self.feature_exe)
                self.assertEqual(written["arch"], "hy_v4_flash")
                self.assertEqual(X.arg_of(written, "--draft"), "off")
                self.assertEqual(X.arg_of(written, "--spec"), "0")
                self.assertIsNone(X.arg_of(written, "--mtp-gguf"))
                xp = written["xeway"]
                self.assertEqual(xp["hf"]["revision"], X.HY41FLASH_REVISION)
                expected_status = "qualified" if tier == "Q4_K_M" else "static"
                expected_runtime = "QUALIFIED" if tier == "Q4_K_M" else "UNVERIFIED"
                self.assertEqual(xp["capability"]["status"], expected_status)
                self.assertEqual(xp["capability"]["runtime_support"], expected_runtime)
                self.assertEqual(xp["capability"]["embedded_nextn"], "off")
                self.assertIn("unmeasured", xp["memory_status"])
                self.assertEqual(xp["tokenizer"]["suffix"], SUFFIX)

    def test_mtp_sidecar_configures_draft_when_release_and_sidecar_present(self):
        t = self.tiers["Q4_K_M"]
        self.normalized_tokenizer(t)
        sidecar = t["dir"] / "Hy4.1-flash-Q4_K_M-mtp-Q8e5.gguf"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_bytes(b"GGUF-mtp-fixture")
        # Without hy4flash-mtp feature on the release, --mtp-gguf stays off
        cfg_no_feat = {"exe": self.feature_exe, "args": ["--native", "m.gguf", "--draft", "off", "--spec", "0"],
                       "xeway": {}}
        X.apply_hy4_mtp(self.e, t, cfg_no_feat, X.release_of(cfg_no_feat))
        self.assertIsNone(X.arg_of(cfg_no_feat, "--mtp-gguf"))
        self.assertEqual(X.arg_of(cfg_no_feat, "--draft"), "off")
        # With hy4flash-mtp feature on the release, --mtp-gguf/--draft auto/--spec 3 are wired cleanly
        mtp_rel = self.release_fixture("xeway-hy41-mtp", "shared-pass hy4flash hy4flash-mtp", 300)
        cfg_with_feat = {"exe": str(mtp_rel / "engine" / "strata"),
                         "args": ["--native", "m.gguf", "--draft", "off", "--spec", "0"], "xeway": {}}
        X.apply_hy4_mtp(self.e, t, cfg_with_feat, mtp_rel)
        self.assertEqual(X.arg_of(cfg_with_feat, "--mtp-gguf"), str(sidecar))
        self.assertEqual(X.arg_of(cfg_with_feat, "--draft"), "auto")
        self.assertEqual(X.arg_of(cfg_with_feat, "--spec"), "3")
        err = X.capability_metadata(self.e, t, cfg_with_feat)
        self.assertEqual(err, "")
        self.assertEqual(cfg_with_feat["xeway"]["capability"]["embedded_nextn"], "sidecar")
        self.assertEqual(cfg_with_feat["xeway"]["capability"]["mtp_sidecar"], sidecar.name)

    def test_config_requires_a_validated_tokenizer(self):
        error = X.capability_metadata(self.e, self.tiers["Q3_K"], {"args": []})
        self.assertIn("has not been validated and recorded", error)

    def test_existing_destination_is_reused_only_after_content_verification(self):
        payload = b"tiny destination fixture"
        t = self.tiny_tier("destination", payload, "destination")
        dst = t["dir"] / t["files"][0]["name"]
        dst.parent.mkdir(parents=True)
        dst.write_bytes(payload)
        with mock.patch.object(X, "hf_sizes", return_value=[t]):
            plan = X.fetch_plan(self.e, t)
        self.assertEqual(plan["link"], {})
        self.assertEqual(plan["get"], [])

        before = dst.stat()
        dst.write_bytes(b"X" * len(payload))       # same size, different contents
        os.utime(dst, ns=(before.st_atime_ns, before.st_mtime_ns))
        with mock.patch.object(X, "hf_sizes", return_value=[t]):
            plan = X.fetch_plan(self.e, t)
        self.assertEqual(plan["link"], {})
        self.assertEqual([x["name"] for x in plan["get"]], [dst.name])

    def test_shared_source_is_linked_only_after_content_verification(self):
        payload = b"tiny shared shard fixture"
        sha = hashlib.sha256(payload).hexdigest()
        source = self.tiny_tier("source", payload, "source")
        target = self.tiny_tier("target", payload, "target")
        src = source["dir"] / source["files"][0]["name"]
        src.parent.mkdir(parents=True)
        src.write_bytes(payload)
        with mock.patch.object(X, "hf_sizes", return_value=[source, target]):
            plan = X.fetch_plan(self.e, target)
        self.assertEqual(plan["link"].get(target["files"][0]["name"]), src)
        self.assertNotIn(target["files"][0]["name"], {x["name"] for x in plan["get"]})

        before = src.stat()
        src.write_bytes(b"X" * len(payload))       # same size, different contents
        os.utime(src, ns=(before.st_atime_ns, before.st_mtime_ns))
        X.source_note(src.parent, src.name, sha)     # a stale record must not authenticate the bytes
        with mock.patch.object(X, "hf_sizes", return_value=[source, target]):
            plan = X.fetch_plan(self.e, target)
        self.assertEqual(plan["link"], {})
        self.assertEqual([x["name"] for x in plan["get"]], [target["files"][0]["name"]])

    def test_fetch_rechecks_shared_source_and_destination_before_recording(self):
        payload = b"tiny link-time fixture"
        sha = hashlib.sha256(payload).hexdigest()
        source = self.tiny_tier("link-source", payload, "link-source")
        target = self.tiny_tier("link-target", payload, "link-target")
        src = source["dir"] / source["files"][0]["name"]
        dst = target["dir"] / target["files"][0]["name"]
        src.parent.mkdir(parents=True)
        src.write_bytes(payload)
        with mock.patch.object(X, "hf_sizes", return_value=[source, target]):
            plan = X.fetch_plan(self.e, target)
        src.write_bytes(b"X" * len(payload))       # change after planning, before fetch links it
        said = []
        with mock.patch.object(X, "fetch_plan", return_value=plan), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "release_for", return_value=self.feature_release):
            self.assertIsNone(X.fetch(self.e, target, say=said.append))
        self.assertFalse(dst.exists())
        self.assertTrue(any("pinned sha256" in line for line in said), said)

        src.write_bytes(payload)
        with mock.patch.object(X, "hf_sizes", return_value=[source, target]):
            plan = X.fetch_plan(self.e, target)
        with mock.patch.object(X, "fetch_plan", return_value=plan), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "release_for", return_value=self.feature_release):
            self.assertIsNone(X.fetch(self.e, target, say=lambda _s: None))  # intentional stop: no release/tools
        self.assertEqual(X.sha256_of(dst), sha)
        self.assertEqual(X.source_read(target["dir"])["files"][dst.name]["sha256"], sha)

    def test_download_destination_is_rechecked_before_recording(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        t = self.tiny_tier("download-race", good, "download-race")
        dst = t["dir"] / t["files"][0]["name"]
        x = {**t["files"][0], "repo": self.e["repo"], "dst": dst, "size": len(good), "sha256": pin}

        class Proc:
            returncode = 0
            stderr = io.BytesIO(b"")

            def poll(self):
                return 0

        def fake_popen(cmd, **_kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(good)
            return Proc()

        real_rename = Path.rename

        def replace_after_rename(path, target):
            real_rename(path, target)
            if Path(target) == dst:
                dst.write_bytes(evil)               # same-size replacement before the destination check

        said = []
        with mock.patch.object(X, "fetch_plan", return_value={"link": {}, "get": [x], "bytes": len(good)}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "release_for", return_value=self.feature_release), \
                mock.patch.object(X, "FETCH_PROCS", []), \
                mock.patch.object(X.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(Path, "rename", new=replace_after_rename):
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertFalse(dst.exists())
        self.assertNotIn(dst.name, X.source_read(dst.parent).get("files", {}))
        self.assertTrue(any("destination changed" in line for line in said), said)

    def test_fetch_contains_malformed_record_errors_and_preserves_preexisting_data(self):
        good, user_data = b"good", b"user-data"
        pin = hashlib.sha256(good).hexdigest()

        class Proc:
            returncode = 0
            stderr = io.BytesIO(b"")

            def poll(self):
                return 0

        def fake_popen(cmd, **_kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(good)
            return Proc()

        def download(name, preexisting=False, cleanup_failure=False):
            t = self.tiny_tier(name, good, name)
            dst = t["dir"] / t["files"][0]["name"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            x = {**t["files"][0], "repo": self.e["repo"], "dst": dst}
            if preexisting:
                dst.write_bytes(user_data)
            (dst.parent / X.SOURCE_FILE).write_text(json.dumps({"files": {dst.name: "not-an-object"}}))
            said = []
            patches = [mock.patch.object(X, "fetch_plan", return_value={"link": {}, "get": [x], "bytes": len(good)}),
                       mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}),
                       mock.patch.object(X, "release_for", return_value=self.feature_release),
                       mock.patch.object(X, "FETCH_PROCS", []),
                       mock.patch.object(X.subprocess, "Popen", side_effect=fake_popen)]
            if cleanup_failure:
                real_unlink = Path.unlink

                def unlink(path, *args, **kwargs):
                    if Path(path) == dst:
                        raise OSError("simulated cleanup failure")
                    return real_unlink(path, *args, **kwargs)
                patches.append(mock.patch.object(Path, "unlink", new=unlink))
            try:
                for patch in patches:
                    patch.start()
                result = X.fetch(self.e, t, say=said.append)
            finally:
                for patch in reversed(patches):
                    patch.stop()
            return result, said, dst

        result, said, dst = download("malformed-download")
        self.assertIsNone(result)
        self.assertFalse(dst.exists())
        self.assertTrue(any("malformed local record" in line and "removed" in line for line in said), said)

        result, said, dst = download("preexisting-download", preexisting=True)
        self.assertIsNone(result)
        self.assertEqual(dst.read_bytes(), user_data)
        self.assertTrue(any("preexisting" in line and "untouched" in line for line in said), said)

        result, said, dst = download("cleanup-download", cleanup_failure=True)
        self.assertIsNone(result)
        self.assertTrue(dst.exists())
        self.assertTrue(any("cleanup" in line and "unrecorded" in line for line in said), said)

        t = self.tiny_tier("malformed-hardlink", good, "malformed-hardlink")
        dst = t["dir"] / t["files"][0]["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        (dst.parent / X.SOURCE_FILE).write_text(json.dumps({"files": {dst.name: "not-an-object"}}))
        src = self.root / "malformed-hardlink-source.gguf"
        src.write_bytes(good)
        said = []
        with mock.patch.object(X, "fetch_plan",
                               return_value={"link": {dst.name: src}, "get": [], "bytes": 0}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "release_for", return_value=self.feature_release):
            result = X.fetch(self.e, t, say=said.append)
        self.assertIsNone(result)
        self.assertFalse(dst.exists())
        self.assertEqual(src.read_bytes(), good)
        self.assertTrue(any("malformed local record" in line and "removed" in line for line in said), said)

    def run_download_transaction(self, name, kind=None, faults=(), with_record=True, fixed_alias=None):
        faults = set(faults)
        good, old_data = b"good", b"user-data"
        pin = hashlib.sha256(good).hexdigest()
        folder = self.root / "models" / name
        folder.mkdir(parents=True)
        dst = folder / "a.gguf"
        target = folder / "target.gguf"
        if kind == "symlink":
            target.write_bytes(old_data)
            dst.symlink_to(target.name)
        elif kind == "file":
            dst.write_bytes(old_data)
        e = {"family": "generic", "repo": "org/repo", "revision": "test-revision"}
        x = {"repo": e["repo"], "path": dst.name, "name": dst.name, "dst": dst,
             "size": len(good), "sha256": pin, "pin_required": True}
        t = {"label": name, "id": name, "config": None, "dir": folder,
             "files": [{"path": dst.name, "name": dst.name, "size": len(good),
                        "sha256": pin, "pin_required": True}],
             "parts": [], "pack": None, "drafter": None, "drafter_pack": None}
        if kind and with_record:
            X.source_note(folder, dst.name, hashlib.sha256(old_data).hexdigest())
        record = folder / X.SOURCE_FILE
        fixed = folder / f"{X.SOURCE_FILE}.tmp"
        if fixed_alias:
            if fixed_alias == "target" and not target.exists():
                target.write_bytes(old_data)
            fixed.symlink_to(dst.name if fixed_alias == "destination" else target.name)
        prior_record = record.read_bytes() if record.exists() else None
        prior_link = os.readlink(dst) if dst.is_symlink() else None
        part = dst.with_name(dst.name + ".part")

        class Proc:
            returncode = 0
            stderr = io.BytesIO(b"")

            def poll(self):
                return 0

        def fake_popen(cmd, **_kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(good)
            return Proc()

        owned_temps, record_written, verify_done, backup_stats = [], [], [], []
        patches = [mock.patch.object(X, "fetch_plan", return_value={"link": {}, "get": [x], "bytes": len(good)}),
                   mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}),
                   mock.patch.object(X, "release_for", return_value=Path("/fake-release")),
                   mock.patch.object(X, "FETCH_PROCS", []),
                   mock.patch.object(X.subprocess, "Popen", side_effect=fake_popen),
                   mock.patch.object(X, "build_drafter_pack", return_value=None),
                   mock.patch.object(X, "build_tokenizer", return_value=None),
                   mock.patch.object(X, "write_config", return_value="cfg")]
        if "backup_fail" in faults:
            patches.append(mock.patch.object(X.tempfile, "mkdtemp",
                                             side_effect=OSError("simulated backup failure")))
        if "replace_fail" in faults or "replace_fail_after" in faults:
            real_rename = Path.rename
            after = "replace_fail_after" in faults

            def rename(path, target_):
                if Path(path) == part and Path(target_) == dst:
                    if after:
                        real_rename(path, target_)
                    raise OSError("simulated replacement failure")
                return real_rename(path, target_)
            patches.append(mock.patch.object(Path, "rename", new=rename))
        if "installed_fail" in faults:
            real_verify = X.verified_artifact_hash

            def verify(path, size, sha256, hash_now=False):
                if Path(path) == dst and hash_now:
                    verify_done.append(True)
                    return None
                return real_verify(path, size, sha256, hash_now)
            patches.append(mock.patch.object(X, "verified_artifact_hash", side_effect=verify))
        if "record_fail" in faults:
            patches.append(mock.patch.object(X, "source_write",
                                             side_effect=OSError("simulated record write failure")))
        if "record_fail_after" in faults or "stat_fail_record" in faults:
            real_source_write = X.source_write

            def source_write(folder_, rec):
                real_source_write(folder_, rec)
                if "stat_fail_record" in faults:
                    record_written.append(True)
                if "record_fail_after" in faults:
                    raise OSError("simulated post-write record failure")
            patches.append(mock.patch.object(X, "source_write", side_effect=source_write))
        if "record_write_fail" in faults:
            patches.append(mock.patch.object(X.os, "fdopen",
                                             side_effect=OSError("simulated owned-temp write failure")))
        if {"record_replace_fail", "record_replace_fail_after", "record_cleanup_fail"} & faults:
            real_replace = Path.replace
            after = "record_replace_fail_after" in faults

            def replace(path, target_):
                path = Path(path)
                if (Path(target_) == record and path.parent == folder and
                        path.name.startswith(f".{X.SOURCE_FILE}.") and path.suffix == ".tmp"):
                    owned_temps.append(path)
                    if after:
                        real_replace(path, target_)
                    raise OSError("simulated record replace failure")
                return real_replace(path, target_)
            patches.append(mock.patch.object(Path, "replace", new=replace))
        if "cleanup_fail" in faults or "record_cleanup_fail" in faults:
            real_unlink = Path.unlink

            def unlink(path, *args, **kwargs):
                if "cleanup_fail" in faults and Path(path) == dst:
                    raise OSError("simulated cleanup failure")
                if "record_cleanup_fail" in faults and owned_temps and Path(path) == owned_temps[-1]:
                    raise OSError("simulated record temp cleanup failure")
                return real_unlink(path, *args, **kwargs)
            patches.append(mock.patch.object(Path, "unlink", new=unlink))
        if "restore_fail" in faults:
            real_replace = Path.replace

            def replace(path, target_):
                if Path(target_) == dst and Path(path).name == "destination":
                    raise OSError("simulated restoration failure")
                return real_replace(path, target_)
            patches.append(mock.patch.object(Path, "replace", new=replace))
        if "record_restore_fail" in faults:
            real_replace = Path.replace

            def replace(path, target_):
                if Path(target_) == record and Path(path) != record:
                    raise OSError("simulated record restoration failure")
                return real_replace(path, target_)
            patches.append(mock.patch.object(Path, "replace", new=replace))
        if "commit_cleanup_fail" in faults:
            patches.append(mock.patch.object(X.shutil, "rmtree",
                                             side_effect=OSError("simulated backup cleanup failure")))
        stat_faults = {f for f in faults if f.startswith("stat_fail_")}
        if stat_faults:
            real_lstat = X.os.lstat

            def lstat(path):
                path = Path(path)
                is_backup = path.parent == folder and ".xeway-backup-" in path.name
                if is_backup:
                    backup_stats.append(path)
                fail = (("stat_fail_dst" in faults and verify_done and path == dst) or
                        ("stat_fail_old" in faults and path.name == "destination" and
                         ".xeway-backup-" in path.parent.name) or
                        ("stat_fail_record_backup" in faults and path.name == X.SOURCE_FILE and
                         ".xeway-backup-" in path.parent.name) or
                        ("stat_fail_record" in faults and record_written and path == record) or
                        ("stat_fail_backup" in faults and is_backup) or
                        ("stat_fail_error_backup" in faults and is_backup and len(backup_stats) >= 2) or
                        ("stat_fail_commit_backup" in faults and is_backup))
                if fail:
                    raise PermissionError(f"simulated filesystem state failure for {path}")
                return real_lstat(path)
            patches.append(mock.patch.object(X.os, "lstat", new=lstat))
        said, error, result = [], "", None
        try:
            for patch in patches:
                patch.start()
            try:
                result = X.fetch(e, t, say=said.append)
            except Exception as ex:
                error = type(ex).__name__ + ": " + str(ex)
        finally:
            for patch in reversed(patches):
                patch.stop()
        backups = sorted(folder.glob(f".{dst.name}.xeway-backup-*"))
        return {"result": result, "error": error, "said": said, "dst": dst, "target": target,
                "record_path": record, "prior_record": prior_record, "prior_link": prior_link,
                "record": record.read_bytes() if record.exists() else None,
                "record_obj": X.source_read(folder), "backups": backups, "pin": pin,
                "bytes": dst.read_bytes() if dst.is_file() else None,
                "exists": dst.exists() or dst.is_symlink(), "is_symlink": dst.is_symlink(),
                "link": os.readlink(dst) if dst.is_symlink() else None, "owned_temps": owned_temps,
                "fixed": fixed, "fixed_link": os.readlink(fixed) if fixed.is_symlink() else None}

    def test_download_replacement_rolls_back_preexisting_file_and_symlink(self):
        for kind in ("file", "symlink"):
            for fault in ("installed_fail", "record_fail"):
                with self.subTest(kind=kind, fault=fault):
                    r = self.run_download_transaction(f"rollback-{kind}-{fault}", kind, {fault})
                    self.assertEqual(r["error"], "")
                    self.assertIsNone(r["result"])
                    self.assertEqual(r["bytes"], b"user-data")
                    self.assertEqual(r["record"], r["prior_record"])
                    self.assertEqual(r["backups"], [])
                    self.assertTrue(any("restored the prior destination" in line for line in r["said"]), r["said"])
                    if kind == "symlink":
                        self.assertTrue(r["is_symlink"])
                        self.assertEqual(r["link"], r["prior_link"])
                        self.assertEqual(r["target"].read_bytes(), b"user-data")
            with self.subTest(kind=kind, fault="valid-replacement"):
                r = self.run_download_transaction(f"valid-replacement-{kind}", kind)
                self.assertEqual(r["error"], "")
                self.assertEqual(r["result"], "cfg")
                self.assertEqual(r["bytes"], b"good")
                self.assertEqual(r["record_obj"]["files"]["a.gguf"]["sha256"], r["pin"])
                self.assertEqual(r["backups"], [])
                if kind == "symlink":
                    self.assertFalse(r["is_symlink"])
                    self.assertEqual(r["target"].read_bytes(), b"user-data")

    def test_download_transaction_fault_injection_is_contained(self):
        for fault, term in (("backup_fail", "could not create replacement backup"),
                            ("replace_fail", "could not replace the destination")):
            with self.subTest(fault=fault):
                r = self.run_download_transaction(f"fault-{fault}", "file", {fault})
                self.assertEqual(r["error"], "")
                self.assertIsNone(r["result"])
                self.assertEqual(r["bytes"], b"user-data")
                self.assertEqual(r["record"], r["prior_record"])
                self.assertEqual(r["backups"], [])
                self.assertTrue(any(term in line for line in r["said"]), r["said"])

        r = self.run_download_transaction("new-verification-cleanup", None, {"installed_fail", "cleanup_fail"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        self.assertTrue(r["exists"])
        self.assertTrue(any("cleanup could not remove" in line and "unrecorded" in line and
                            str(r["dst"]) in line for line in r["said"]), r["said"])

        good = b"good"
        t = self.tiny_tier("hardlink-verification-cleanup", good, "hardlink-verification-cleanup")
        dst = t["dir"] / t["files"][0]["name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = self.root / "hardlink-verification-cleanup-source.gguf"
        src.write_bytes(good)
        real_verify = X.verified_artifact_hash
        real_unlink = Path.unlink

        def verify(path, size, sha256, hash_now=False):
            return None if Path(path) == dst else real_verify(path, size, sha256, hash_now)

        def unlink(path, *args, **kwargs):
            if Path(path) == dst:
                raise OSError("simulated cleanup failure")
            return real_unlink(path, *args, **kwargs)
        said = []
        with mock.patch.object(X, "fetch_plan", return_value={"link": {dst.name: src}, "get": [], "bytes": 0}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "verified_artifact_hash", side_effect=verify), \
                mock.patch.object(Path, "unlink", new=unlink):
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertTrue(dst.exists())
        self.assertEqual(src.read_bytes(), good)
        self.assertTrue(any("cleanup" in line and "unrecorded" in line and str(dst) in line for line in said), said)

        r = self.run_download_transaction("restore-failure", "file", {"installed_fail", "restore_fail"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        self.assertEqual(len(r["backups"]), 1)
        self.assertEqual((r["backups"][0] / "destination").read_bytes(), b"user-data")
        self.assertTrue(any("rollback did not complete cleanly" in line and "preserved backup" in line and
                            str(r["dst"]) in line for line in r["said"]), r["said"])

        r = self.run_download_transaction("record-restore-failure", "file", {"record_fail", "record_restore_fail"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        self.assertEqual(len(r["backups"]), 1)
        self.assertEqual((r["backups"][0] / X.SOURCE_FILE).read_bytes(), r["prior_record"])
        self.assertTrue(any("record restoration could not restore" in line and "preserved backup" in line and
                            str(r["record_path"]) in line for line in r["said"]), r["said"])

        r = self.run_download_transaction("commit-cleanup-failure", "file", {"commit_cleanup_fail"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        self.assertEqual(r["bytes"], b"good")
        self.assertEqual(r["record_obj"]["files"]["a.gguf"]["sha256"], r["pin"])
        self.assertEqual(len(r["backups"]), 1)
        self.assertEqual((r["backups"][0] / "destination").read_bytes(), b"user-data")
        self.assertTrue(any("verification and recording succeeded" in line and "backup cleanup failed" in line and
                            "current recorded destination" in line and str(r["backups"][0]) in line
                            for line in r["said"]), r["said"])

        r = self.run_download_transaction("valid-new-download")
        self.assertEqual(r["error"], "")
        self.assertEqual(r["result"], "cfg")
        self.assertEqual(r["bytes"], b"good")
        self.assertEqual(r["record_obj"]["files"]["a.gguf"]["sha256"], r["pin"])
        self.assertEqual(r["backups"], [])

    def test_download_record_write_faults_roll_back(self):
        for kind in (None, "file", "symlink"):
            for fault in ("record_write_fail", "record_replace_fail", "record_replace_fail_after"):
                with self.subTest(kind=kind, fault=fault):
                    r = self.run_download_transaction(f"record-{kind}-{fault}", kind, {fault})
                    self.assertEqual(r["error"], "")
                    self.assertIsNone(r["result"])
                    self.assertEqual(r["bytes"], b"user-data" if kind else None)
                    self.assertEqual(r["record"], r["prior_record"])
                    self.assertEqual(r["backups"], [])
                    self.assertTrue(any("simulated" in line for line in r["said"]), r["said"])
                    if kind == "symlink":
                        self.assertTrue(r["is_symlink"])
                        self.assertEqual(r["link"], r["prior_link"])
                        self.assertEqual(r["target"].read_bytes(), b"user-data")

    def test_download_record_temp_cleanup_failure_is_explicit(self):
        for kind in (None, "file", "symlink"):
            with self.subTest(kind=kind):
                r = self.run_download_transaction(f"record-cleanup-{kind}", kind, {"record_cleanup_fail"})
                self.assertEqual(r["error"], "")
                self.assertIsNone(r["result"])
                self.assertEqual(r["bytes"], b"user-data" if kind else None)
                self.assertEqual(r["record"], r["prior_record"])
                self.assertEqual(r["backups"], [])
                self.assertEqual(len(r["owned_temps"]), 1)
                owned = r["owned_temps"][0]
                self.assertTrue(owned.exists())
                self.assertTrue(any("simulated record replace failure" in line and
                                    "simulated record temp cleanup failure" in line and str(owned) in line
                                    for line in r["said"]), r["said"])

    def test_download_rollback_messages_describe_actual_actions(self):
        r = self.run_download_transaction("message-new-before-install", None, {"replace_fail"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        line = next(line for line in r["said"] if "could not replace the destination" in line)
        self.assertIn(f"replacement failed before installation; no new destination was installed at {r['dst']}", line)
        self.assertIn("the prior record was absent and remains absent", line)
        self.assertNotIn("removed the new", line)
        self.assertNotIn("restored the prior record", line)
        self.assertFalse(r["exists"])
        self.assertIsNone(r["record"])

        r = self.run_download_transaction("message-new-after-install", None, {"replace_fail_after"})
        self.assertEqual(r["error"], "")
        self.assertIsNone(r["result"])
        line = next(line for line in r["said"] if "could not replace the destination" in line)
        self.assertIn(f"removed the new unrecorded destination {r['dst']}", line)
        self.assertIn("the prior record was absent and remains absent", line)
        self.assertNotIn("before installation", line)
        self.assertFalse(r["exists"])
        self.assertIsNone(r["record"])

        for kind in ("file", "symlink"):
            for with_record in (True, False):
                with self.subTest(kind=kind, with_record=with_record):
                    r = self.run_download_transaction(f"message-{kind}-{with_record}", kind, {"installed_fail"},
                                                      with_record=with_record)
                    self.assertEqual(r["error"], "")
                    self.assertIsNone(r["result"])
                    line = next(line for line in r["said"] if "downloaded destination changed" in line)
                    self.assertIn(f"restored the prior destination {r['dst']}", line)
                    if with_record:
                        self.assertIn("restored the prior record", line)
                        self.assertNotIn("prior record was absent", line)
                    else:
                        self.assertIn("the prior record was absent and remains absent", line)
                        self.assertNotIn("restored the prior record", line)
                    self.assertEqual(r["bytes"], b"user-data")
                    self.assertEqual(r["record"], r["prior_record"])
                    self.assertEqual(r["backups"], [])
                    if kind == "symlink":
                        self.assertTrue(r["is_symlink"])
                        self.assertEqual(r["link"], r["prior_link"])
                        self.assertEqual(r["target"].read_bytes(), b"user-data")

    def test_download_stat_failures_are_contained_throughout_the_transaction(self):
        cases = (("stat-new-destination", None, {"installed_fail", "stat_fail_dst"},
                  "rollback did not complete cleanly"),
                 ("stat-old-backup", "file", {"installed_fail", "stat_fail_old"},
                  "rollback state check or error reporting failed"),
                 ("stat-record-backup", "file", {"installed_fail", "stat_fail_record_backup"},
                  "rollback did not complete cleanly"),
                 ("stat-new-record", None, {"record_fail_after", "stat_fail_record"},
                  "rollback did not complete cleanly"),
                 ("stat-backup", "file", {"installed_fail", "stat_fail_backup"},
                  "rollback state check or error reporting failed"),
                 ("stat-error-reporting", None, {"installed_fail", "cleanup_fail", "stat_fail_error_backup"},
                  "rollback state check or error reporting failed"),
                 ("stat-commit-reporting", "file", {"commit_cleanup_fail", "stat_fail_commit_backup"},
                  "commit state checking or error reporting failed"))
        results = {}
        for name, kind, faults, term in cases:
            with self.subTest(name=name):
                r = self.run_download_transaction(name, kind, faults)
                results[name] = r
                self.assertEqual(r["error"], "")
                self.assertIsNone(r["result"])
                self.assertTrue(any(term in line for line in r["said"]), r["said"])
                self.assertTrue(any("simulated filesystem state failure" in line for line in r["said"]), r["said"])
                self.assertTrue(any(str(r["dst"]) in line and str(r["record_path"]) in line
                                    for line in r["said"]), r["said"])

        r = results["stat-old-backup"]
        self.assertEqual(len(r["backups"]), 1)
        self.assertEqual((r["backups"][0] / "destination").read_bytes(), b"user-data")
        self.assertTrue(any("restoration state is unknown" in line for line in r["said"]), r["said"])
        self.assertFalse(any("restored the prior destination" in line for line in r["said"]), r["said"])

        r = results["stat-commit-reporting"]
        self.assertEqual(r["bytes"], b"good")
        self.assertEqual(r["record_obj"]["files"]["a.gguf"]["sha256"], r["pin"])
        self.assertEqual(len(r["backups"]), 1)
        self.assertEqual((r["backups"][0] / "destination").read_bytes(), b"user-data")
        self.assertTrue(any("no rollback is implied" in line for line in r["said"]), r["said"])

    def test_download_fixed_temp_aliases_cannot_corrupt_artifacts_or_targets(self):
        for kind in (None, "file"):
            for alias in ("destination", "target"):
                with self.subTest(kind=kind, alias=alias):
                    r = self.run_download_transaction(f"alias-{kind}-{alias}", kind, fixed_alias=alias)
                    self.assertEqual(r["error"], "")
                    self.assertEqual(r["result"], "cfg")
                    self.assertEqual(r["bytes"], b"good")
                    self.assertEqual(r["record_obj"]["files"]["a.gguf"]["sha256"], r["pin"])
                    self.assertEqual(r["backups"], [])
                    self.assertTrue(r["fixed"].is_symlink())
                    self.assertEqual(r["fixed_link"], r["dst"].name if alias == "destination" else r["target"].name)
                    self.assertFalse(r["record_path"].is_symlink())
                    self.assertEqual(X.verified_artifact_hash(r["dst"], 4, r["pin"], hash_now=True), r["pin"])
                    if alias == "target":
                        self.assertEqual(r["target"].read_bytes(), b"user-data")

    def test_hardlink_fixed_temp_alias_preserves_destination_and_source(self):
        good = b"good"
        pin = hashlib.sha256(good).hexdigest()
        folder = self.root / "models" / "hardlink-alias"
        folder.mkdir(parents=True)
        dst, src = folder / "a.gguf", self.root / "hardlink-alias-source.gguf"
        src.write_bytes(good)
        fixed = folder / f"{X.SOURCE_FILE}.tmp"
        fixed.symlink_to(dst.name)
        e = {"family": "generic", "repo": "org/repo", "revision": "test-revision"}
        t = {"label": "hardlink-alias", "id": "hardlink-alias", "config": None, "dir": folder,
             "files": [{"path": dst.name, "name": dst.name, "size": len(good), "sha256": pin,
                        "pin_required": True}],
             "parts": [], "pack": None, "drafter": None, "drafter_pack": None}
        said = []
        with mock.patch.object(X, "fetch_plan", return_value={"link": {dst.name: src}, "get": [], "bytes": 0}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X, "release_for", return_value=Path("/fake-release")), \
                mock.patch.object(X, "build_drafter_pack", return_value=None), \
                mock.patch.object(X, "build_tokenizer", return_value=None), \
                mock.patch.object(X, "write_config", return_value="cfg"):
            self.assertEqual(X.fetch(e, t, say=said.append), "cfg")
        self.assertEqual(dst.read_bytes(), good)
        self.assertEqual(src.read_bytes(), good)
        self.assertTrue(fixed.is_symlink())
        self.assertEqual(os.readlink(fixed), dst.name)
        record = folder / X.SOURCE_FILE
        self.assertTrue(record.is_file() and not record.is_symlink())
        self.assertEqual(X.source_read(folder)["files"][dst.name]["sha256"], pin)
        self.assertEqual(X.verified_artifact_hash(dst, len(good), pin, hash_now=True), pin)

    def test_hardlink_destination_stat_failure_is_contained(self):
        good = b"good"
        pin = hashlib.sha256(good).hexdigest()
        folder = self.root / "models" / "hardlink-stat"
        folder.mkdir(parents=True)
        dst, src = folder / "a.gguf", self.root / "hardlink-stat-source.gguf"
        src.write_bytes(good)
        e = {"family": "generic", "repo": "org/repo", "revision": "test-revision"}
        t = {"label": "hardlink-stat", "id": "hardlink-stat", "config": None, "dir": folder,
             "files": [{"path": dst.name, "name": dst.name, "size": len(good), "sha256": pin,
                        "pin_required": True}],
             "parts": [], "pack": None, "drafter": None, "drafter_pack": None}
        real_lstat = X.os.lstat

        def lstat(path):
            if Path(path) == dst:
                raise PermissionError("simulated hardlink destination stat failure")
            return real_lstat(path)

        said = []
        with mock.patch.object(X, "fetch_plan", return_value={"link": {dst.name: src}, "get": [], "bytes": 0}), \
                mock.patch.object(X, "disk_need", return_value={"bytes": 0, "headroom": 0, "free": 1}), \
                mock.patch.object(X.os, "lstat", new=lstat):
            self.assertIsNone(X.fetch(e, t, say=said.append))
        self.assertEqual(src.read_bytes(), good)
        self.assertFalse(dst.exists())
        self.assertTrue(any("could not inspect link destination" in line and str(dst) in line and
                            "state is unknown" in line for line in said), said)

    def test_cli_get_does_not_treat_incomplete_fetch_as_rollback(self):
        folder = self.root / "models" / "cli-committed"
        folder.mkdir(parents=True)
        committed = folder / "a.gguf"
        committed.write_bytes(b"good")
        e = {"family": "generic", "title": "Generic", "repo": "org/repo"}
        t = {"tier": "Q4", "label": "Q4", "sub": "", "dir": folder}
        with mock.patch.object(X, "migrate_old_name", return_value=None), \
                mock.patch.object(X, "CATALOG", [e]), \
                mock.patch.object(X, "hf_sizes", return_value=[t]), \
                mock.patch.object(X, "capability_error", return_value=None), \
                mock.patch.object(X, "fetch_plan", return_value={"bytes": 0, "link": {}}), \
                mock.patch.object(X, "disk_free", return_value=1), \
                mock.patch.object(X, "fetch", return_value=None), \
                mock.patch.object(X, "notify") as notify:
            self.assertEqual(X.main(["xeway", "get", "generic", "Q4", "--yes"]), 1)
        self.assertEqual(committed.read_bytes(), b"good")
        message, ok = notify.call_args.args
        self.assertFalse(ok)
        self.assertIn("the fetch did not finish", message)
        self.assertIn("no rollback is implied", message)
        self.assertIn("committed paths are named above", message)

    def test_update_coverage_includes_enabled_drafters_and_unlisted_auxiliaries(self):
        good = b"good"
        pin = hashlib.sha256(good).hexdigest()
        folder = self.root / "models" / "update-coverage"
        folder.mkdir()
        drafter = folder / "mtp.gguf"
        e = dict(self.e, mmproj={"repo": self.e["repo"], "path": "mmproj.gguf"},
                 drafter="mtp.gguf", drafter_path="mtp.gguf", pin={"mtp.gguf": (len(good), pin)})
        t = {"dir": folder, "files": [], "parts": [], "drafter": drafter, "drafter_path": "mtp.gguf"}
        with mock.patch.object(X, "drafter_enabled", return_value=True), \
                mock.patch.object(X, "hf_files", return_value=[rec("mtp.gguf", len(good), pin)]):
            files = X.hub_files_of(e, t)
            self.assertEqual({x["name"] for x in files}, {"mmproj.gguf", "mtp.gguf"})
            self.assertIsNone(next(x for x in files if x["name"] == "mmproj.gguf")["sha256"])
            result = X.check_size(e, dict(t, label="coverage", id="coverage", config=None))
            self.assertEqual(result["state"], "unknown")
            self.assertEqual(set(result["unknown"]), {"mmproj.gguf", "mtp.gguf"})
        with mock.patch.object(X, "drafter_enabled", return_value=False), \
                mock.patch.object(X, "hf_files", return_value=[]):
            self.assertEqual([x["name"] for x in X.hub_files_of(e, t)], ["mmproj.gguf"])

    def test_none_pins_and_auxiliaries_fail_closed(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()

        def plan(e, t):
            with mock.patch.object(X, "hf_sizes", return_value=[t]), \
                    mock.patch.object(X, "recorded_copy", return_value=None):
                return X.fetch_plan(e, t)

        t = self.tiny_tier("none-destination", good, "none-destination")
        t["files"][0]["sha256"] = None
        dst = t["dir"] / t["files"][0]["name"]
        dst.parent.mkdir(parents=True)
        dst.write_bytes(evil)
        self.assertEqual([x["name"] for x in plan(self.e, t)["get"]], [dst.name])

        part = self.root / "models" / "none-part" / "tokenizer.json"
        part.parent.mkdir(parents=True)
        part.write_bytes(evil)
        t = self.tiny_tier("none-part", good, "none-part")
        t["files"] = []
        t["parts"] = [(self.e["repo"], "tokenizer.json", len(good), None, part)]
        self.assertIn("tokenizer.json", [x["name"] for x in plan(self.e, t)["get"]])

        t = self.tiny_tier("none-download", good, "none-download")
        x = {**t["files"][0], "repo": self.e["repo"], "dst": t["dir"] / t["files"][0]["name"], "sha256": None}
        said = []
        with mock.patch.object(X, "fetch_plan", return_value={"link": {}, "get": [x], "bytes": len(good)}), \
                mock.patch.object(X.subprocess, "Popen", side_effect=AssertionError("unexpected download")):
            self.assertIsNone(X.fetch(self.e, t, say=said.append))
        self.assertFalse(x["dst"].exists())
        self.assertTrue(any("no expected sha256" in line for line in said), said)

        aux = self.root / "models" / "aux" / "mmproj.gguf"
        aux.parent.mkdir(parents=True)
        e_aux = dict(self.e, mmproj={"repo": self.e["repo"], "path": "mmproj.gguf"},
                     pin={"mmproj.gguf": (len(good), pin)})
        t = self.tiny_tier("aux", good, "aux")
        t["files"] = []
        t["dir"] = aux.parent
        aux.write_bytes(good)
        self.assertEqual(plan(e_aux, t)["get"], [])       # valid pinned regular-file reuse
        aux.write_bytes(evil)
        self.assertEqual([x["name"] for x in plan(e_aux, t)["get"]], ["mmproj.gguf"])
        aux.unlink()
        target = self.root / "models" / "aux-target"
        target.write_bytes(evil)
        aux.symlink_to(target)
        self.assertEqual([x["name"] for x in plan(e_aux, t)["get"]], ["mmproj.gguf"])
        target.write_bytes(good)
        self.assertEqual(plan(e_aux, t)["get"], [])       # valid pinned symlink reuse

    def test_stale_records_are_not_content_proof(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        recdir = self.root / "models" / "recorded"
        recdir.mkdir()
        recorded = recdir / "recorded.gguf"
        recorded.write_bytes(good)
        X.source_note(recdir, recorded.name, pin)
        self.assertEqual(X.recorded_copy(pin, len(good)), recorded)
        recorded_mtime = json.loads((recdir / X.SOURCE_FILE).read_text())["files"][recorded.name]["mtime"]
        recorded.write_bytes(evil)
        os.utime(recorded, (recorded_mtime, recorded_mtime))
        self.assertNotEqual(X.local_sha256(recorded, False), pin)
        self.assertNotEqual(X.local_sha256(recorded, True), pin)
        x = {"repo": self.e["repo"], "path": recorded.name, "dst": recorded,
             "size": len(good), "sha256": pin}
        tt = {"label": "recorded", "id": "recorded", "config": None, "dir": recdir}
        with mock.patch.object(X, "hub_files_of", return_value=[x]), \
                mock.patch.object(X, "hf_last_commits", side_effect=AssertionError("date fallback used")):
            self.assertEqual(X.check_size(self.e, tt, False)["state"], "update")
            self.assertEqual(X.check_size(self.e, tt, True)["state"], "update")

    def test_no_record_hy41flash_updates_require_content_proof(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        real_sha = X.sha256_of
        for forced in (False, True):
            for payload, state in ((evil, "update"), (good, "current")):
                name = f"no-record-{forced}-{state}"
                with self.subTest(forced=forced, state=state):
                    folder = self.root / "models" / name
                    folder.mkdir()
                    artifact = folder / "model.gguf"
                    artifact.write_bytes(payload)
                    x = {"repo": self.e["repo"], "path": artifact.name, "dst": artifact,
                         "size": len(good), "sha256": pin}
                    t = {"label": name, "id": name, "config": None, "dir": folder}
                    reads = []

                    def counting_sha(path):
                        reads.append(Path(path))
                        return real_sha(path)

                    X._ARTIFACT_HASH_CACHE.clear()
                    with mock.patch.object(X, "hub_files_of", return_value=[x]), \
                            mock.patch.object(X, "hf_last_commits",
                                              return_value={artifact.name: {"date": "2020-01-01T00:00:00Z"}}), \
                            mock.patch.object(X, "sha256_of", side_effect=counting_sha):
                        result = X.check_size(self.e, t, forced)
                    self.assertEqual(result["state"], state)
                    self.assertEqual(reads, [artifact])
                    record = X.source_read(folder)["files"][artifact.name]
                    self.assertEqual(record["sha256"], hashlib.sha256(payload).hexdigest())
                    self.assertNotIn("by", record)

    def test_verified_hash_cache_reuses_only_matching_identity(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        t = self.tiny_tier("hash-cache", good, "hash-cache")
        dst = t["dir"] / t["files"][0]["name"]
        dst.parent.mkdir(parents=True)
        dst.write_bytes(good)
        real_sha = X.sha256_of
        calls = []

        def counting_sha(path):
            calls.append(Path(path))
            return real_sha(path)

        with mock.patch.object(X, "_ARTIFACT_HASH_CACHE", {}), \
                mock.patch.object(X, "hf_sizes", return_value=[t]), \
                mock.patch.object(X, "recorded_copy", return_value=None), \
                mock.patch.object(X, "sha256_of", side_effect=counting_sha):
            first = X.fetch_plan(self.e, t)
            second = X.fetch_plan(self.e, t)
            self.assertEqual(first["get"], [])
            self.assertEqual(second["get"], [])
            self.assertEqual(len(calls), 1)               # repeated planning uses the verified identity cache
            before = dst.stat()
            dst.write_bytes(evil)
            os.utime(dst, ns=(before.st_atime_ns, before.st_mtime_ns))
            third = X.fetch_plan(self.e, t)
            self.assertEqual([x["name"] for x in third["get"]], [dst.name])
            self.assertEqual(len(calls), 2)               # restored mtime cannot reuse the stale entry
            dst.write_bytes(good)
            self.assertEqual(X.verified_artifact_hash(dst, len(good), pin, hash_now=True), pin)
            self.assertEqual(X.verified_artifact_hash(dst, len(good), pin, hash_now=True), pin)
            self.assertEqual(len(calls), 4)               # hash_now always requires fresh content proof

    def test_hash_cache_rejects_weak_identity_and_unapproved_filesystems(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        artifact = self.root / "models" / "cache-policy.gguf"
        artifact.parent.mkdir(exist_ok=True)
        artifact.write_bytes(good)
        real_sha = X.sha256_of
        calls = []

        def counting_sha(path):
            calls.append(Path(path))
            return real_sha(path)

        with mock.patch.object(X, "_ARTIFACT_HASH_CACHE", {}), \
                mock.patch.object(X, "sha256_of", side_effect=counting_sha), \
                mock.patch.object(X, "_artifact_identity", return_value=("constant",)):
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            artifact.write_bytes(evil)
            self.assertIsNone(X.verified_artifact_hash(artifact, len(good), pin))
            self.assertEqual(len(calls), 2)           # a constant/weak identity never reuses the first hash

        artifact.write_bytes(good)
        X._ARTIFACT_HASH_CACHE.clear()
        calls.clear()
        with mock.patch.object(X, "sha256_of", side_effect=counting_sha), \
                mock.patch.object(X, "_artifact_fs_policy", return_value=""):
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            self.assertEqual(len(calls), 2)           # an unapproved filesystem always rereads
            self.assertFalse([key for key in X._ARTIFACT_HASH_CACHE if key[0] == str(artifact)])

        X._ARTIFACT_HASH_CACHE.clear()
        calls.clear()
        with mock.patch.object(X, "sha256_of", side_effect=counting_sha), \
                mock.patch.object(X, "_artifact_fs_policy", return_value="tmpfs"):
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            self.assertEqual(len(calls), 1)           # the approved identity policy retains repeated-plan reuse

    def test_cifs_cache_policy_requires_the_exact_tested_staging_mount(self):
        def row(mount=X._CIFS_STAGING_MOUNT, source=X._CIFS_STAGING_SOURCE, mount_options=None, options=None,
                fs="cifs", root="/"):
            mount_options = sorted(X._CIFS_STAGING_MOUNT_OPTIONS) if mount_options is None else list(mount_options)
            options = sorted(X._CIFS_STAGING_OPTIONS) if options is None else list(options)
            return (f"66 45 0:109 {root} {mount} {','.join(mount_options)} shared:790 - {fs} {source} "
                    f"{','.join(options)}\n")

        def policy(text, target):
            with mock.patch("builtins.open", mock.mock_open(read_data=text)), \
                    mock.patch.object(X.os.path, "realpath", return_value=target):
                return X._artifact_fs_policy(Path(target))

        exact = row()
        self.assertEqual(policy(exact, X._CIFS_STAGING_MOUNT + "/file.gguf"), "cifs-strict")
        reordered = row(options=list(reversed(sorted(X._CIFS_STAGING_OPTIONS))))
        self.assertEqual(policy(reordered, X._CIFS_STAGING_MOUNT + "/file.gguf"), "cifs-strict")
        variants = {
            "different-mount": row(mount="/mnt/untested"),
            "different-source": row(source="//192.0.2.1/untested"),
            "different-mount-flags": row(mount_options={"rw", "noatime"}),
            "different-root": row(root="/different-root"),
            "duplicate-mount-flag": row(mount_options=["rw", "rw", "relatime"]),
            "duplicate-super-option": row(options=sorted(X._CIFS_STAGING_OPTIONS) + ["cache=strict"]),
            "old-required-subset": row(options={"rw", "vers=3.1.1", "cache=strict", "nounix", "serverino",
                                                "mapposix", "actimeo=1"}),
            "additional-option": row(options=set(X._CIFS_STAGING_OPTIONS) | {"newoption"}),
            "nfs": row(fs="nfs", source="192.0.2.2:/export"),
        }
        for option in ("cache=strict", "serverino", "actimeo=1", "nounix", "mapposix"):
            variants["missing-" + option] = row(options=set(X._CIFS_STAGING_OPTIONS) - {option})
        for name, text in variants.items():
            with self.subTest(name=name):
                target = "/mnt/untested/file.gguf" if name == "different-mount" else X._CIFS_STAGING_MOUNT + "/f.gguf"
                self.assertEqual(policy(text, target), "")
        other = row(source="//192.0.2.1/other")
        self.assertEqual(policy(exact + other, X._CIFS_STAGING_MOUNT + "/file.gguf"), "")
        self.assertEqual(policy(other + exact, X._CIFS_STAGING_MOUNT + "/file.gguf"), "")
        self.assertEqual(policy(row(mount="/", fs="ext4", source="/dev/sda1", options={"rw"}), "/srv/file.gguf"),
                         "ext4")
        self.assertEqual(policy(row(mount="/", fs="tmpfs", source="tmpfs", options={"rw"}), "/tmp/file.gguf"),
                         "tmpfs")

    def test_hash_cache_invalidates_replacement_hardlink_and_symlink(self):
        good, evil = b"good", b"evil"
        pin = hashlib.sha256(good).hexdigest()
        folder = self.root / "models" / "cache-mutations"
        folder.mkdir()
        artifact = folder / "artifact.gguf"
        real_sha = X.sha256_of
        calls = []

        def counting_sha(path):
            calls.append(Path(path))
            return real_sha(path)

        with mock.patch.object(X, "_ARTIFACT_HASH_CACHE", {}), \
                mock.patch.object(X, "sha256_of", side_effect=counting_sha):
            artifact.write_bytes(good)
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            replacement = folder / "replacement.gguf"
            replacement.write_bytes(evil)
            os.replace(replacement, artifact)
            self.assertIsNone(X.verified_artifact_hash(artifact, len(good), pin))
            self.assertEqual(len(calls), 2)

            artifact.write_bytes(good)
            alias = folder / "hardlink.gguf"
            os.link(artifact, alias)
            X._ARTIFACT_HASH_CACHE.clear()
            calls.clear()
            self.assertEqual(X.verified_artifact_hash(artifact, len(good), pin), pin)
            alias.write_bytes(evil)
            self.assertIsNone(X.verified_artifact_hash(artifact, len(good), pin))
            self.assertEqual(len(calls), 2)

            target1, target2 = folder / "target1.gguf", folder / "target2.gguf"
            target1.write_bytes(good)
            target2.write_bytes(evil)
            fixed_ns = 1_700_000_000_000_000_000
            os.utime(target1, ns=(fixed_ns, fixed_ns))
            os.utime(target2, ns=(fixed_ns, fixed_ns))
            link = folder / "symlink.gguf"
            link.symlink_to(target1)
            X._ARTIFACT_HASH_CACHE.clear()
            calls.clear()
            self.assertEqual(X.verified_artifact_hash(link, len(good), pin), pin)
            link.unlink()
            link.symlink_to(target2)
            self.assertIsNone(X.verified_artifact_hash(link, len(good), pin))
            self.assertEqual(len(calls), 2)

    def test_make_release_marks_the_unique_hy4flash_projection_gate(self):
        features = self.features_of(("STRATA_SHARE_PIECE\nhy_v4_flash\n" + HY4FLASH_MARKER).encode())
        self.assertIn("hy4flash", features)
        self.assertIn("shared-pass", features)

    def test_make_release_generic_hy_v4_flash_does_not_gain_hy4flash(self):
        features = self.features_of(b"hy_v4_flash\n")
        self.assertNotIn("hy4flash", features)

    def test_make_release_legacy_feature_detection_is_unchanged(self):
        features = self.features_of(
            b"STRATA_SHARE_PIECE\nhy_v4_flash\nnemochonk: the MXFP4 experts' layout\n")
        self.assertIn("shared-pass", features)
        self.assertIn("nemochonk", features)
        self.assertNotIn("hy4flash", features)

    def test_template_card_placeholders_scale_from_one_to_eight(self):
        for n in (1, 2, 4, 8):
            with self.subTest(cards=n):
                cards = [(f"card{i}", f"/sys/{i}") for i in range(n)]
                with mock.patch.object(X, "_intel_cards", return_value=cards), \
                        mock.patch.object(X, "default_release", return_value=self.nonfeature_release):
                    templates = X.builtin_templates()
                template = next(t for t in templates if t["id"] == "template-hy41flash")
                cfg = template["cfg"]
                self.assertIsNone(template["error"])
                self.assertEqual(cfg["exe"], self.feature_exe)
                self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"],
                                 "level_zero:" + ",".join(str(i) for i in range(n)))
                if n == 1:
                    self.assertIsNone(X.arg_of(cfg, "--layer-split"))
                    self.assertIsNone(X.arg_of(cfg, "--split-device"))
                else:
                    self.assertEqual(X.arg_of(cfg, "--layer-split"), "auto")
                    self.assertEqual(X.arg_of(cfg, "--split-device"), ",".join(f"card{i}" for i in range(1, n)))
                self.assertEqual(X.arg_of(cfg, "--draft"), "off")
                self.assertEqual(X.arg_of(cfg, "--spec"), "0")
                self.assertIsNone(X.arg_of(cfg, "--mtp-gguf"))
                self.assertIsNone(X.arg_of(cfg, "--vram-reserve-mib"))

    def test_artifact_fit_and_tui_counts_are_dynamic(self):
        small = dict(self.tiers["Q4_K_M"], resident=10 * GiB)
        medium = dict(self.tiers["Q4_K_M"], resident=40 * GiB)
        for n in (1, 2, 4, 8):
            with self.subTest(cards=n, size="small"):
                counts, why = M.quant_counts(X, self.e, small, host(n))
                self.assertEqual(counts, list(range(1, n + 1)))
                self.assertEqual(why, "")
                self.assertEqual(M.quant_fit(X, self.e, small, host(n))["gpus"], 1)
            with self.subTest(cards=n, size="medium"):
                counts, _why = M.quant_counts(X, self.e, medium, host(n))
                self.assertEqual(counts, [] if n == 1 else list(range(2, n + 1)))
                if n > 1:
                    self.assertEqual(M.quant_fit(X, self.e, medium, host(n))["gpus"], 2)
        counts, _why = M.quant_counts(X, self.e, self.tiers["Q4_K_M"], host(8))
        self.assertEqual(counts, [4, 5, 6, 7, 8])   # the declared Engram table streams, not resides
        fit = M.quant_fit(X, self.e, self.tiers["Q4_K_M"], host(8))
        self.assertEqual(fit["gpus"], 4)
        opted_out = json.loads(json.dumps(self.e))
        opted_out.pop("resident_streamed")
        full = {**self.tiers["Q4_K_M"], "resident": 168347133664}
        self.assertEqual(M.quant_counts(X, opted_out, full, host(8))[0], [6, 7, 8])   # and as before
        self.assertEqual(M.quant_fit(X, opted_out, full, host(8))["gpus"], 6)
        self.assertEqual(fit["sym"], "?")       # artifact bytes only, never a qualified-runtime checkmark
        self.assertIn("runtime memory is unmeasured", fit["words"])

    def test_uninstalled_layouts_and_gpu_choices_follow_the_fit_counts(self):
        host_ = host(2, card_gib=8, ram_gib=0)
        only_two = dict(self.tiers["Q4_K_M"], resident=10 * GiB, download=10 * GiB)
        wz = self.wizard_for_quant(only_two, host_)
        self.assertEqual(M.quant_counts(X, self.e, only_two, host_)[0], [2])
        self.assertEqual(wz.layouts(), ["split"])
        self.assertEqual(wz.fit_gpus(), 1)       # layout one never borrows the requested multi-card count

        wz.f.update(layout="one", gpus=2)
        self.assertIn("exactly 1 card", wz.check())
        wz.f.update(layout="one", gpus=1)
        self.assertIn("cards must be 2", wz.check())  # uninstalled choices are validated too
        wz.f.update(layout="split", gpus=1)
        self.assertIn("at least 2 cards", wz.check())
        wz.f.update(layout="split", gpus=2)
        self.assertEqual(wz.check(), "")

        both = dict(self.tiers["Q4_K_M"], resident=5 * GiB, download=5 * GiB)
        self.assertEqual(self.wizard_for_quant(both, host_).layouts(), ["one", "split"])

    def test_installed_layouts_and_boundaries_follow_fit_counts(self):
        host_ = host(2, card_gib=8, ram_gib=0)
        cards = [("card0", "card0"), ("card1", "card1")]
        for resident, expected_counts, expected_layouts, valid in (
                (10, [2], ["split"], {("split", 2)}),
                (5, [1, 2], ["one", "split"], {("one", 1), ("split", 2)})):
            with self.subTest(resident=resident):
                t = dict(self.tiers["Q4_K_M"], resident=resident * GiB, download=resident * GiB)
                need = M.need_of(self.e, t)
                native = t["dir"] / t["files"][0]["name"]
                cfg = {"exe": self.feature_exe,
                       "args": ["--native", str(native), "--max-context", "32768", "--layer-split", "auto",
                                "--split-device", "card1", "--draft", "off", "--spec", "0"],
                       "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"},
                       "xeway": {"family": self.e["family"], "hf": {"tier": "Q4_K_M"}}}
                installed = {"id": "installed-q4", "cfg": cfg,
                             "path": str(self.root / "configs" / "installed-q4.json")}
                wz = self.wizard_for_quant(t, host_)
                wz.m, wz.t = installed, None
                with mock.patch.object(X, "_intel_cards", return_value=cards), \
                        mock.patch.object(X, "card_name", side_effect=lambda pci: pci), \
                        mock.patch.object(X, "family_of", return_value=self.e), \
                        mock.patch.object(X, "model_need", return_value=need), \
                        mock.patch.object(X, "model_layers", return_value=42):
                    self.assertEqual(X.gpu_choices(cfg, need, host_)[0], expected_counts)
                    self.assertEqual(wz.layouts(), expected_layouts)
                    for layout, gpus in (("one", 2), ("one", 1), ("split", 1), ("split", 2)):
                        wz.f.update(layout=layout, gpus=gpus)
                        error = wz.check()
                        if (layout, gpus) in valid:
                            self.assertEqual(error, "", (layout, gpus, error))
                        else:
                            self.assertTrue(error, (layout, gpus))

    def test_blocked_tui_quant_has_no_card_or_finish_path(self):
        blocked_cap = {"status": "blocked", "about": "Discovery only; test gate",
                       "reason": "test-blocked; runtime support is UNVERIFIED"}
        t = dict(self.tiers["Q3_K"], capability=blocked_cap)
        with mock.patch.dict(self.e, {"capabilities": {**self.e["capabilities"], "Q3_K": blocked_cap}}):
            fit = M.quant_fit(X, self.e, t, host(2))
            self.assertEqual((fit["sym"], fit["gpus"]), ("no", 0))
            wz = object.__new__(M.Wizard)
            wz.X, wz.e, wz.m, wz.t = X, self.e, None, t
            wz.f, wz.host, wz.cards, wz.snaps = {"name": ""}, host(2), [], []
            wz.go = lambda _step: None
            wz.take_quant(t)
            self.assertEqual(wz.f["gpus"], 0)
            self.assertIn("discovery only", wz.check())

    def test_unmeasured_family_advertises_no_batch_or_modality(self):
        features = dict(M.features(X, self.e))
        for name in ("Vision", "Video", "Image gen", "MTP drafts", "Batching"):
            self.assertFalse(features[name], name)
        # When a release lists hy4flash-mtp and ships xestrata-image, MTP drafts and Image gen turn on
        mtp_rel = self.release_fixture("xeway-hy41-full", "shared-pass hy4flash hy4flash-mtp", 400)
        (mtp_rel / "engine" / "xestrata-image").write_bytes(b"#!/bin/sh\n")
        features_full = dict(M.features(X, self.e))
        self.assertTrue(features_full["MTP drafts"])
        self.assertTrue(features_full["Image gen"])
        for name in ("Vision", "Video", "Batching"):
            self.assertFalse(features_full[name], name)
        wz = object.__new__(M.Wizard)
        wz.e, wz.X = self.e, X
        self.assertEqual(wz.concurrencies(), [1])
        for key in ("kv_token", "seq_gib", "fixed_gib", "max_par", "one_card", "split_at"):
            self.assertNotIn(key, self.e)

    def test_tokenizer_normalization_preserves_ids_and_is_idempotent(self):
        tok = self.normalized_tokenizer(self.tiers["Q3_K"])
        vocab = json.loads((tok / "vocab.json").read_text())
        expected = {}
        for token, token_id in VOCAB.items():
            parts = X.hy4_token_parts(token)
            expected[parts[0] + parts[2] if parts else token] = token_id
        self.assertEqual(vocab, expected)
        self.assertEqual(X.hy4_template_suffix((tok / "chat_template.jinja").read_text()), "")
        record_path = tok / X.HY4_SUFFIX_FILE
        record = json.loads(record_path.read_text())
        self.assertEqual((record["repo"], record["revision"], record["tier"]),
                         (self.e["repo"], X.HY41FLASH_REVISION, "Q3_K"))
        self.assertEqual(record["suffix"], SUFFIX)
        self.assertEqual(record["renamed_tokens"], len(VOCAB) - 1)
        before = tuple(p.read_bytes() for p in (tok / "vocab.json", tok / "chat_template.jinja", record_path))
        self.assertIsNone(X.normalize_hy4_tokenizer(self.e, self.tiers["Q3_K"], tok))
        after = tuple(p.read_bytes() for p in (tok / "vocab.json", tok / "chat_template.jinja", record_path))
        self.assertEqual(after, before)
        changed = dict(vocab, hello=99)
        (tok / "vocab.json").write_text(json.dumps(changed), encoding="utf-8")
        self.assertIn("changed after validation", X.normalize_hy4_tokenizer(self.e, self.tiers["Q3_K"], tok))

    def test_tokenizer_refuses_suffix_substitution_mixing_and_collisions(self):
        t = self.tiers["Q3_K"]
        base = self.raw_tokenizer("base", NORMALIZE_TEMPLATE.replace(SUFFIX, ":opensource"),
                                  {k.replace(SUFFIX, ":opensource"): v for k, v in VOCAB.items()})
        self.assertIn(":opensource", X.normalize_hy4_tokenizer(self.e, t, base))
        mixed_vocab = dict(VOCAB)
        mixed_vocab["<think:opensource>"] = 99
        mixed = self.raw_tokenizer("mixed", vocab=mixed_vocab)
        self.assertIn("refusing to mix", X.normalize_hy4_tokenizer(self.e, t, mixed))
        collision_vocab = dict(VOCAB, **{"<｜hy_start｜>": 99})
        collision = self.raw_tokenizer("collision", vocab=collision_vocab)
        self.assertIn("already exists", X.normalize_hy4_tokenizer(self.e, t, collision))

    def test_tokenizer_reasoning_mode_exact_name_and_compatibility(self):
        exact = "<｜reasoning_mode:6124c78e｜>"
        self.assertEqual(X.hy4_token_parts(exact), ("<｜reasoning_mode", SUFFIX, "｜>"))
        self.assertEqual(X.hy4_token_parts("<｜reasoning_modeX:6124c78e｜>"),
                         ("<｜reasoning_modeX", SUFFIX, "｜>"))
        self.assertEqual(X.hy4_token_parts("<｜hy_start:6124c78e｜>"),
                         ("<｜hy_start", SUFFIX, "｜>"))
        for malformed in ("<｜reasoning_mode｜>", "<｜reasoning_mode:6124c78e>", "<｜hy_:6124c78e｜>"):
            with self.subTest(malformed=malformed):
                self.assertIsNone(X.hy4_token_parts(malformed))

    def test_tokenizer_normalizes_all_actual_control_mappings(self):
        raw_vocab = {raw: token_id for raw, _bare, token_id in ACTUAL_CONTROL_MAPPINGS}
        raw_vocab["hello"] = 13
        template = NORMALIZE_TEMPLATE + "{%- set reasoning_mode_token = '<｜reasoning_mode{}｜>'.format(HYTK) %}\n"
        tok = self.raw_tokenizer("actual-control-mappings", template, raw_vocab)
        t = self.tiers["Q3_K"]
        self.assertIsNone(X.normalize_hy4_tokenizer(self.e, t, tok))
        normalized = json.loads((tok / "vocab.json").read_text(encoding="utf-8"))
        expected = {bare: token_id for _raw, bare, token_id in ACTUAL_CONTROL_MAPPINGS}
        expected["hello"] = 13
        self.assertEqual(normalized, expected)
        self.assertEqual(normalized["<｜reasoning_mode｜>"], 120039)
        self.assertEqual(len(normalized), len(raw_vocab))
        self.assertEqual(set(normalized.values()), set(raw_vocab.values()))
        normalized_template = (tok / "chat_template.jinja").read_text(encoding="utf-8")
        self.assertEqual(X.hy4_template_suffix(normalized_template), "")
        self.assertNotIn(SUFFIX, normalized_template)
        self.assertIn("reasoning_mode_token = '<｜reasoning_mode{}｜>'.format(HYTK)", normalized_template)
        self.assertFalse(any(SUFFIX in token for token in normalized))
        record_path = tok / X.HY4_SUFFIX_FILE
        record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["renamed_tokens"], 24)
        self.assertEqual(record["renamed_tokens"], len(ACTUAL_CONTROL_MAPPINGS))
        before = tuple(path.read_bytes() for path in (tok / "vocab.json", tok / "chat_template.jinja", record_path))
        self.assertIsNone(X.normalize_hy4_tokenizer(self.e, t, tok))
        after = tuple(path.read_bytes() for path in (tok / "vocab.json", tok / "chat_template.jinja", record_path))
        self.assertEqual(after, before)

    def test_tokenizer_leftover_suffix_fails_before_any_write(self):
        unknown = "<｜unknown:6124c78e｜>"
        cases = (
            ("vocab", dict(VOCAB, **{unknown: 120039}), NORMALIZE_TEMPLATE),
            ("template", VOCAB, NORMALIZE_TEMPLATE + "# :6124c78e\n"),
        )
        for name, vocab, template in cases:
            with self.subTest(name=name):
                tok = self.raw_tokenizer("leftover-" + name, template, vocab)
                paths = (tok / "vocab.json", tok / "chat_template.jinja")
                before = tuple(path.read_bytes() for path in paths)
                error = X.normalize_hy4_tokenizer(self.e, self.tiers["Q3_K"], tok)
                self.assertIn("still contains the requested suffix", error)
                self.assertIn("no files were written", error)
                self.assertEqual(tuple(path.read_bytes() for path in paths), before)
                self.assertFalse((tok / X.HY4_SUFFIX_FILE).exists())
                self.assertEqual({path.name for path in tok.iterdir()}, {"vocab.json", "chat_template.jinja"})

    def test_tokenizer_existing_record_rejects_literal_leftover_suffix(self):
        tok = self.normalized_tokenizer(self.tiers["Q3_K"])
        vocab_path = tok / "vocab.json"
        template_path = tok / "chat_template.jinja"
        record_path = tok / X.HY4_SUFFIX_FILE
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        vocab["<｜unknown:6124c78e｜>"] = 120039
        vocab_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["vocab_sha256"] = X.sha256_of(vocab_path)
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        paths = (vocab_path, template_path, record_path)
        before = tuple(path.read_bytes() for path in paths)
        error = X.normalize_hy4_tokenizer(self.e, self.tiers["Q3_K"], tok)
        self.assertIn("recorded bare tokenizer still has a suffixed template or vocab entry", error)
        self.assertEqual(tuple(path.read_bytes() for path in paths), before)

    def test_unbound_catalog_pins_engram_mmproj_and_vision_gate(self):
        ub = X.variant("hy41flash-unbound")
        self.assertEqual(ub["repo"], "nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF")
        self.assertEqual(ub["revision"], "8d96ace875b6aa88e6a5e63922361092b8b846f7")
        self.assertEqual(ub["tokenizer_suffix"], ":opensource")
        self.assertEqual(ub["needs"], "hy4flash-vision")
        self.assertTrue(ub["vision"])
        self.assertEqual(ub["ple_part"], "Hy4.1-flash-Unbound-v1.0-engram-IQ4_NL.gguf")
        self.assertEqual(ub["mmproj"]["path"], "mmproj-Hy4.1-flash-Unbound-v1.0-BF16.gguf")
        self.assertFalse(ub.get("mtp_extract"))

        ub_files = [{"type": "file", "path": path, "size": sz, "lfs": {"oid": sha}}
                    for path, (sz, sha) in X.HY41FLASH_UNBOUND_PINS.items()]
        with mock.patch.object(X, "hf_files", return_value=ub_files):
            tiers = {t["tier"]: t for t in X.hf_sizes(ub)}
        self.assertEqual(set(tiers), {"IQ2_M", "NKQ-Q3_K_M", "NKQ-IQ4_XS", "NKQ-Q4_K_M", "NKQ-Q6_K", "Q8_0"})
        q4 = tiers["NKQ-Q4_K_M"]
        # Backbone only (3 shards = 91.07 GiB); split Engram stays in parts (33.19 GiB)
        self.assertEqual(len(q4["files"]), 3)
        self.assertEqual(q4["resident"], 44583149024 + 44997067584 + 8203352032)
        self.assertEqual(len(q4["parts"]), 1)
        self.assertEqual(q4["parts"][0][1], "Hy4.1-flash-Unbound-v1.0-engram-IQ4_NL.gguf")
        self.assertEqual(q4["mmproj"].name, "mmproj-Hy4.1-flash-Unbound-v1.0-BF16.gguf")

        # Vision modes require hy4flash-vision on the release
        vis_rel = self.release_fixture("xeway-hy41-vis", "shared-pass hy4flash hy4flash-vision", 500)
        (vis_rel / "engine/xestrata-vision").write_bytes(b"#!/bin/sh\n")
        q4["dir"].mkdir(parents=True, exist_ok=True)
        (q4["dir"] / q4["files"][0]["name"]).write_bytes(b"stub-s1")
        (q4["dir"] / X.HY41FLASH_UNBOUND_ENGRAM).write_bytes(b"stub-engram")
        (q4["dir"] / X.HY41FLASH_UNBOUND_MMPROJ).write_bytes(b"stub-mmproj")

        cfg_no_vis = {"exe": self.feature_exe, "arch": "hy_v4_flash",
                      "args": ["--native", str(q4["dir"] / q4["files"][0]["name"])],
                      "xeway": {"family": ub["family"]}}
        modes_no, why_no = X.vision_modes(cfg_no_vis)
        self.assertEqual(modes_no, ["off"])
        self.assertIn("hy4flash-vision", why_no)

        cfg_vis = {"exe": str(vis_rel / "engine/strata"), "arch": "hy_v4_flash",
                   "args": ["--native", str(q4["dir"] / q4["files"][0]["name"])],
                   "xeway": {"family": ub["family"]}}
        modes_yes, _why_yes = X.vision_modes(cfg_vis)
        self.assertEqual(modes_yes, ["off", "images"])

        # write_config wires --ple-gguf, --vision, vision section, and :opensource tokenizer normalization
        tok_dir = self.root / "configs" / q4["id"] / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        os_vocab = {k.replace(SUFFIX, ":opensource"): v for k, v in VOCAB.items()}
        os_vocab["<｜hy_image▁start:opensource｜>"] = 120118
        os_vocab["<｜hy_image▁end:opensource｜>"] = 120119
        os_vocab["<｜hy_image▁pad:opensource｜>"] = 120120
        (tok_dir / "vocab.json").write_text(json.dumps(os_vocab), encoding="utf-8")
        (tok_dir / "chat_template.jinja").write_text(
            NORMALIZE_TEMPLATE.replace(SUFFIX, ":opensource"), encoding="utf-8")
        self.assertIsNone(X.normalize_hy4_tokenizer(ub, q4, tok_dir))
        norm_vocab = json.loads((tok_dir / "vocab.json").read_text())
        self.assertIn("<｜hy_image▁pad｜>", norm_vocab)
        self.assertEqual(norm_vocab["<｜hy_image▁pad｜>"], 120120)

        empty_tok = self.root / "empty-ub-tok"
        empty_tok.mkdir(exist_ok=True)
        tmpl = {"id": "template-hy41flash",
                "cfg": {"exe": str(vis_rel / "engine/strata"), "tokenizer": str(empty_tok),
                        "args": ["--native", "old.gguf", "--max-context", "131072", "--layer-split", "auto",
                                 "--split-device", "card1", "--draft", "off", "--spec", "0", "--mmap-experts"],
                        "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"}, "xeway": {}},
                "template": {"families": [ub["family"]]}}
        with mock.patch.object(X, "template_for", return_value=tmpl), \
                mock.patch.object(X, "running", return_value=None):
            wrote = X.write_config(ub, q4, say=lambda _s: None)
        self.assertEqual(wrote, q4["id"])
        written = json.loads((self.root / "configs" / f"{wrote}.json").read_text())
        self.assertEqual(X.arg_of(written, "--ple-gguf"), str(q4["dir"] / X.HY41FLASH_UNBOUND_ENGRAM))
        self.assertIn("--vision", written["args"])
        self.assertEqual(written["vision"]["mmproj"], str(q4["dir"] / X.HY41FLASH_UNBOUND_MMPROJ))
        self.assertEqual(written["xeway"]["tokenizer"]["suffix"], ":opensource")


class Hy41FlashServe(unittest.TestCase):
    def setUp(self):
        frontend.set_family(frontend.HY41FLASH_FAMILY)
        self.addCleanup(frontend.set_family, None)

    def render(self, template, effort):
        kwargs = frontend.effort_kwargs(effort)
        return template.render([{"role": "user", "content": "hello"}], **kwargs)

    def test_four_efforts_render_without_losing_low(self):
        template = frontend.ChatTemplate(source=RENDER_TEMPLATE)
        self.assertTrue(template.hy4_four_efforts)
        self.assertEqual(template.thinking, {"levels": ["none", "low", "high", "max"], "default": "high"})
        for effort, expected in (("low", "low"), ("medium", "high"), ("high", "high"), ("max", "max"),
                                 ("xhigh", "max"), ("none", "no_think"), ("off", "no_think"),
                                 (False, "no_think")):
            with self.subTest(effort=effort):
                kw = frontend.effort_kwargs(effort)
                if expected == "no_think":
                    self.assertIs(kw.get("enable_thinking"), False)
                else:
                    self.assertNotIn("enable_thinking", kw)
                self.assertIn(f"<think>{expected}</think>", template.render([{"role": "user", "content": "hello"}], **kw))
        self.assertIn("<think>high</think>", template.render([{"role": "user", "content": "hello"}]))

    def test_legacy_hy4_effort_mapping_is_unchanged(self):
        frontend.set_family(None)
        legacy = RENDER_TEMPLATE.replace("['max', 'high', 'low', 'no_think']", "['no_think', 'high']")
        template = frontend.ChatTemplate(source=legacy)
        self.assertFalse(template.hy4_four_efforts)
        self.assertTrue(template.hy4_two_efforts)
        self.assertIn("<think>high</think>", self.render(template, "low"))
        # Two-effort (:opensource / Unbound) template maps max/xhigh -> high and none -> no_think
        frontend.set_family(frontend.HY41FLASH_FAMILY)
        for effort, expected in (("none", "no_think"), ("off", "no_think"), ("low", "high"),
                                 ("medium", "high"), ("high", "high"), ("max", "high"), ("xhigh", "high")):
            with self.subTest(effort=effort):
                self.assertIn(f"<think>{expected}</think>", self.render(template, effort))

    def test_missing_hy41flash_template_never_uses_qwen_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"arch": "hy_v4_flash", "xeway": {"family": "hy41flash-future-variant"}}
            with self.assertRaisesRegex(ValueError, "will not use the Qwen fallback"):
                frontend.hy41flash_template_path(cfg, tmp)
            path = Path(tmp) / "chat_template.jinja"
            path.write_text(RENDER_TEMPLATE, encoding="utf-8")
            self.assertEqual(frontend.hy41flash_template_path(cfg, tmp), path)
            self.assertIsNone(frontend.hy41flash_template_path({"arch": "qwen"}, Path(tmp) / "missing"))

    def test_normalized_bare_tool_calls_parse_incrementally(self):
        tools = [{"name": "exec", "parameters": {"properties": {"path": {"type": "string"}}}}]
        text = ("<tool_calls><tool_call>exec<arg_key>path</arg_key><arg_value>/tmp/a.py</arg_value>"
                "</tool_call></tool_calls>")
        for step in (0, 1, 7):
            with self.subTest(step=step):
                parser = frontend.GlmOutputParser(thinking=False, tools=tools)
                events = []
                if step:
                    for i in range(0, len(text), step):
                        events += parser.feed(text[i:i + step])
                else:
                    events += parser.feed(text)
                events += parser.finish("stop")
                calls = [e.call for e in events if e.kind == "tool_call"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].name, "exec")
                self.assertEqual(calls[0].arguments, {"path": "/tmp/a.py"})


if __name__ == "__main__":
    unittest.main()
