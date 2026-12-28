"""Headless tests of the TUI: a fake xeway backend (no servers, no network, nothing written), the screens drawn into
a text grid, keys fed in.  Run: python3 -m unittest discover -s tests"""
import sys
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xeway_tui import app as A, model as M, views as V          # noqa: E402
from xeway_tui.canvas import Canvas, clip, tail, width, wrap                   # noqa: E402
from xeway_tui.theme import Glyphs, color_wanted                  # noqa: E402

GiB = 2 ** 30
CARDS = [("0000:03:00.0", "/sys/a"), ("0000:07:00.0", "/sys/b")]


def fake_backend(running=True, presets=True):
    """Just enough of xeway for the TUI: two cards, one family with two models, one installed config."""
    X = types.SimpleNamespace()
    X.__version__ = "1.0"
    X.calls = []
    X.GROUPS = [("qwen4", "Qwen4-35B-A3B", "one card, MTP, pictures"), ("hy4", "Hy4-Flash", "a large MoE on two cards")]
    fams = {
        "qwen4": [{"family": "q4-unsloth", "group": "qwen4", "title": "Qwen4-35B-A3B (Unsloth UD)", "arch": "qwen",
                   "geometry": "qwen4_35b_a3b", "one_card": True, "vision": True, "max_ctx": 1048576,
                   "repo": "unsloth/Qwen4-GGUF", "license": "Apache-2.0", "about": "35B, 3B active", "by": "Qwen"},
                  {"family": "q4-atomic", "group": "qwen4", "title": "Qwen4-35B-A3B Uncensored (AtomicChat)",
                   "arch": "qwen", "geometry": "qwen4_35b_a3b", "one_card": True, "vision": True,
                   "max_ctx": 1048576, "repo": "AtomicChat/Qwen4-GGUF", "about": "abliterated"}],
        "hy4": [{"family": "hy4-maya", "group": "hy4", "title": "Hy4-Flash Maya", "arch": "hy4", "vision": False,
                 "max_ctx": 1048576, "max_par": 1, "repo": "x/hy4", "about": "two cards"}]}
    X.variants = lambda g: fams[g]
    sizes = {"q4-unsloth": [
        {"label": "UD-IQ3_XXS", "tier": "UD-IQ3_XXS", "download": 28.7e9, "resident": 16 * GiB, "installed": True,
         "config": "xeway-q4-iq3", "id": "xeway-q4-iq3", "dir": "/tmp/x", "about": "3-bit", "known": True},
        {"label": "Q8_0", "tier": "Q8_0", "download": 60e9, "resident": 40 * GiB, "installed": False,
         "config": None, "id": "xeway-q4-q8", "dir": "/tmp/y", "about": "8-bit", "known": True}],
        "q4-atomic": [], "hy4-maya": [
        {"label": "Maya-S", "tier": "Maya-S", "download": 53e9, "resident": 40 * GiB, "installed": False,
         "config": None, "id": "xeway-hy4-s", "dir": "/tmp/z", "about": "", "known": True}]}
    X.hf_sizes = lambda e, refresh=False: [dict(t) for t in sizes[e["family"]]]
    X.CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    X.CONCURRENCY = [1, 2, 4, 8]
    X.KV_TYPES = ("int8", "fp16", "q4_0", "k8v4")
    X.VIDEO_DEFAULT = {"fps": 1.0, "max_frames": 16, "frame_tokens": 256}
    X.VIDEO_FPS, X.VIDEO_FRAMES, X.VIDEO_TOKENS = [0.5, 1.0, 2.0], [8, 16, 32], [128, 256, 512]
    X.IMAGE_QUANTS, X.IMAGE_RESERVE_MIB, X.DEFAULT_PORT = ("Q4_K_M", "Q6_K", "Q8_0"), 5632, 32123
    X.host_memory = lambda cards=None: {"cards": 2, "vram": 64 * GiB, "ram": 96 * GiB, "card_vram": 32 * GiB,
                                        "vram_use": 61 * GiB, "ram_use": 88 * GiB}
    X.host_for = lambda h, n: {**h, "cards": n, "vram": 32 * GiB, "vram_use": 30.5 * GiB, "one_card": n == 1}

    def fit(need, host, ctx, par):
        kv = ctx * par * 10000
        vram = host["vram_use"] - need.get("reserve", 0)
        share = kv / host["vram_use"]
        if kv + 8 * GiB > vram:
            tier, words = 3, "the KV does not fit in VRAM"
        elif need["resident"] + kv <= vram:
            tier, words = 0, "all in VRAM"
        elif need["resident"] + kv <= vram + host["ram_use"]:
            tier, words = 1, "VRAM + RAM"
        else:
            tier, words = 2, "streams from the SSD"
        return {"kv": kv, "share": share, "tier": tier, "words": words, "note": "", "fits": tier < 2,
                "ok": tier < 2 and share <= 0.3}
    X.fit = fit

    def recommend(need, host, par=None, ctx=None):
        for c in reversed(X.CONTEXTS):
            for p in (4, 2, 1):
                if fit(need, host, c, p)["ok"]:
                    return c, p
        return 8192, 1
    X.recommend = recommend
    X.fmt_ctx = lambda c: f"{c // 1048576}M" if c >= 1048576 else f"{c // 1024}K"
    X._intel_cards = lambda: list(CARDS)
    X.card_name = lambda p: f"xe{[c for c, _ in CARDS].index(p)}" if p in [c for c, _ in CARDS] else p
    X.cards_words = lambda ps: " + ".join(X.card_name(p) for p in ps)
    cfg = {"args": ["--native", "/m/a.gguf", "--max-context", "131072", "--kv", "int8"], "aliases": ["WebAI"],
           "xeway": {"port": 32124, "network": True}, "vision": {"mmproj": "/m/mm.gguf"}}
    installed = {"id": "xeway-q4-iq3", "path": "/nonexistent/xeway-q4-iq3.json", "cfg": cfg, "error": None}
    X.installed = [installed]
    X.models = lambda: list(X.installed)
    X.family_of = lambda m: fams["qwen4"][0] if m.get("cfg") is cfg else None

    def model_label(m, fallback=""):
        if not (m and m.get("cfg") is cfg):
            return (fallback or (m or {}).get("id", ""), "")
        name = f"{fams['qwen4'][0]['title']} UD-IQ3_XXS"
        return (f"{cfg['aliases'][0]} · {name}" if cfg.get("aliases") else name, "")
    X.model_label = model_label
    X.id_label = lambda i: i
    X.router = {"on": False, "port": 32123, "network": True}
    X.ROUTER_SHIFT = 1000
    X.router_settings = lambda: dict(X.router)
    X.router_words = lambda: (f"router on :{X.router['port']} (network): 1 model behind it" if X.router["on"]
                              else "router off")
    X.router_proc = lambda: {"pid": 1} if X.router["on"] else None

    def save_router(**kw):
        X.calls.append(("save_router", kw))
        X.router.update(kw)
    X.save_router = save_router
    X.ensure_router = lambda say=print: X.calls.append("ensure_router") or True
    X.stop_router = lambda say=print: X.calls.append("stop_router") or True
    X.quant_of = lambda m: "UD-IQ3_XXS" if m.get("cfg") is cfg else ""
    X.model_groups = lambda ms: [{"base": m, "layouts": [], "ids": {m["id"]}} for m in ms]
    X.images_supported = lambda cfg=None, e=None: "" if (e or {}).get("arch", "qwen") == "qwen" else "not here"
    X.image_vram_of = lambda cfg: (cfg.get("images") or {}).get("keep_vram") or "none"
    X.vision_modes = lambda c: (["off", "images", "video"], "")
    X.vision_mode = lambda c: "images"
    X.config_key = lambda c: (c or {}).get("api_key") if isinstance((c or {}).get("api_key"), str) else None
    X.ctx_of = lambda c: 131072
    X.par_of = lambda c: 4
    X.gpus_of = lambda c: 1
    X.one_card_of = lambda c: CARDS[1][0]
    X.cards_of = lambda c: [CARDS[1][0]]
    X.port_of = lambda c: 32124
    X.network_of = lambda c: True
    X.arg_of = lambda c, f: dict(zip(c["args"][::2], c["args"][1::2])).get(f)
    X.preset_of = lambda m: {"model": m["id"], "context": 131072, "concurrency": 4, "gpus": 1,
                             "card": CARDS[1][0], "vision": "images", "port": 32124, "network": True}
    X.model_need = lambda m: {"family": fams["qwen4"][0], "resident": 16 * GiB, "download": 28.7e9,
                              "conv_cache": 0, "reserve": 0}
    X.gpu_choices = lambda c, need, host: ([1, 2], "")
    X.LAYOUTS = ("one", "split", "replicas", "helper")
    X.LAYOUT_WORDS = {"one": "one card", "split": "layer split", "replicas": "a copy per card", "helper": "helper card"}
    X.HELPER_MIB = 4000
    X.layout_choices = lambda m: (list(X.LAYOUTS), "")
    X.layout_of = lambda c: {"layout": "one", "split_at": None, "helper_mib": None}
    X.layout_style = lambda c: "any"
    X.model_layers = lambda c: 40
    X.gpus_error = lambda *a: ""
    X.preset_name_ok = lambda n: bool(n) and len(n) <= 48 and n[0].isalnum() and all(
        ch.isalnum() or ch in "._-" for ch in n)
    X.new_api_key = lambda: "xpw-test-key"
    sv = {"pid": 4242, "id": "xeway-q4-iq3", "port": 32124, "host": "0.0.0.0", "cards": [CARDS[1][0]],
          "since": time.time() - 3700, "log": None, "config": installed["path"]}
    snaps = [{"running": sv, "ready": True, "code": 200,
              "st": {"activity": {"requests": 11, "in_flight": 0}, "machine": {"ram": {"used_gib": 55,
                                                                                      "total_gib": 92}},
                     "last_timings": {"prompt_n": 1103, "prompt_per_second": 1226.1, "predicted_n": 916,
                                      "predicted_per_second": 87.3, "draft_n": 139, "draft_n_accepted": 114},
                     "vision": True}}] if running else []
    X.snapshots = lambda: list(snaps)
    X.stages_of = lambda s: []
    xcards = [{"pci": CARDS[0][0], "idx": 0, "name": "Arc Pro B70", "busy": 0.0, "mem_total": 34e9,
               "mem_used": 2e9, "power": 30.0, "temp": 40.0, "freq": 1200, "freq_max": 2800,
               "link_short": "Gen4 x16 of Gen5 x16"},
              {"pci": CARDS[1][0], "idx": 1, "name": "Arc Pro B70", "busy": 97.0, "mem_total": 34e9,
               "mem_used": 30e9, "power": 200.0, "temp": 71.0, "mem_temp": 72.0, "freq": 2780, "freq_max": 2800,
               "link_short": "Gen4 x4 of Gen5 x16", "link_below": True, "compute": 98.0, "copy": 29.0}]
    X.xpus = lambda stages=None: ("xpumd", [dict(c) for c in xcards])
    X.http_json = lambda path, port, timeout=2.0, key=None: (200, {"live": {
        "state": "generating", "tok_s": 87.0, "parallel": 4, "running": 1,
        "slots": [{"slot": 0, "state": "generating", "held_tokens": 2048}, {"slot": 1, "state": "idle"}]},
        "engine": {"context": 131072, "kv": "int8", "version": "xe0.2.20-1"},
        "conversation_cache": {"prompt_tokens": 100, "reused_tokens": 80}})
    X.server_key = lambda sv: None
    pre = [{"name": "Qwen4-Fast", "model": "xeway-q4-iq3", "context": 262144, "concurrency": 2, "gpus": 1,
            "card": CARDS[1][0], "vision": "images", "port": 32124, "network": True, "error": None},
           {"name": "Broken", "error": "not JSON"}] if presets else []
    X.presets = lambda: list(pre)
    X.preset_line = lambda p: f"{p.get('model')} {p.get('context')}"
    X.logs = lambda: []
    X.log_tail = lambda n, p: []
    X.start_plan = lambda m: {"cards": [CARDS[1][0]], "stop": [sv] if running else [], "keep": [], "error": ""}
    X.plan_words = lambda plan: "It runs on xe1."
    X.previewed = lambda m, p: m
    X.updates_words = lambda rows, name=None: ("the Hub did not answer: nothing was checked", False)
    X.check_updates = lambda say=print: [{"id": "xeway-q4-iq3", "config": "xeway-q4-iq3", "state": "failed"}]

    def record(name, ret=True):
        def f(*a, **k):
            X.calls.append(name)
            return ret
        return f
    for n in ("start", "stop", "delete_preset", "save_preset", "remove_model", "apply_settings", "images_on",
              "images_off", "images_vram"):
        setattr(X, n, record(n))
    def fetch(e, t, say=print, progress=None):
        X.calls.append("fetch")
        X.installed.append({"id": t["id"], "path": "/nonexistent/" + t["id"] + ".json", "cfg": dict(cfg),
                            "error": None})
        return t["id"]
    X.fetch = fetch
    X.removal_plan = lambda m, besides=frozenset(): {"presets": ["Qwen4-Fast"], "files": [("/m", 28e9)], "kept": [],
                                                     "bytes": 28e9}
    X.disk_free = lambda p: 500e9
    return X


class Fixture(unittest.TestCase):
    running, presets = True, True

    def setUp(self):
        self.X = fake_backend(self.running, self.presets)
        self.app = A.App(self.X, Glyphs(True))
        self.app.live.poll()
        self.app.tick()

    def keys(self, *ks):
        for k in ks:
            self.app.key(k)
            self.app.tick()

    def screen(self, w=120, h=36) -> str:
        cv = Canvas(size=(h, w), glyphs=self.app.g)
        V.draw(self.app, cv)
        self.cv = cv
        return cv.text()

    def wait_jobs(self):
        for _ in range(200):
            if not self.app.jobs.busy and not self.app.jobs.done:
                break
            time.sleep(0.01)
            self.app.tick()
        self.app.tick()


class TextHelpers(unittest.TestCase):
    def test_clip_and_wrap(self):
        self.assertEqual(clip("abcdef", 4), "abc…")
        self.assertEqual(clip("abc", 4), "abc")
        self.assertEqual(wrap("one two three", 7), ["one two", "three"])
        self.assertTrue(all(len(x) <= 5 for x in wrap("abcdefghijkl", 5)))

    def test_no_color(self):
        self.assertFalse(color_wanted({"NO_COLOR": "1", "TERM": "xterm"}))
        self.assertFalse(color_wanted({"TERM": "dumb"}))
        self.assertTrue(color_wanted({"TERM": "xterm-256color"}))

    def test_ascii_glyphs(self):
        g = Glyphs(False)
        self.assertTrue(all(ord(c) < 128 for c in g.ok + g.no + g.on + g.off + g.cur + g.full + g.empty))


class Frame(Fixture):
    def test_too_small(self):
        out = self.screen(70, 20)
        self.assertIn("at least 80 x 24", out)

    def test_every_section_draws_at_min_and_wide(self):
        for k in "123456":
            self.keys(k)
            for w, h in ((80, 24), (100, 30), (160, 50)):
                out = self.screen(w, h)
                self.assertIn("? help", out, f"section {k} at {w}x{h}")
                self.assertTrue(all(len(line) <= w for line in out.split("\n")))

    def test_ascii_mode_draws(self):
        self.app.g = Glyphs(False)
        for k in "1234":
            self.keys(k)
            out = self.screen(100, 30)
            self.assertTrue(all(ord(c) < 128 for c in out), f"section {k}")

    def test_header_and_status(self):
        out = self.screen()
        self.assertIn("1 running", out)
        self.assertIn("xe1 71°C 200 W", out)

    def test_tab_and_numbers(self):
        self.assertEqual(self.app.focus, "side")
        self.keys("DOWN", "ENTER")
        self.assertEqual((self.app.section, self.app.focus), ("presets", "main"))
        self.keys("TAB")
        self.assertEqual(self.app.focus, "side")
        self.keys("3")
        self.assertEqual((self.app.section, self.app.focus), ("models", "main"))


class Running(Fixture):
    def test_monitoring(self):
        self.keys("1")
        out = self.screen(120, 40)
        self.assertIn("WebAI", out)                             # the alias first
        self.assertIn("generating 87 tok/s", out)
        self.assertIn("drafts 114/139 kept (82%)", out)
        self.assertIn("Gen4 x4 of Gen5 x16", out)
        self.assertIn("71°C (memory 72°C)", out)
        self.assertIn("RAM", out)
        self.assertIn("55 / 92 GiB", out)

    def test_stop_asks_and_cancel_is_default(self):
        self.keys("1", "s")
        self.assertEqual(self.app.overlay["kind"], "confirm")
        self.assertIn("Stop WebAI · Qwen4-35B-A3B (Unsloth UD) UD-IQ3_XXS?", self.screen())
        self.keys("ENTER")                                      # Cancel is chosen first
        self.wait_jobs()
        self.assertEqual(self.X.calls, [])
        self.keys("s", "RIGHT", "ENTER")
        self.wait_jobs()
        self.assertEqual(self.X.calls, ["stop"])

    def test_log_key(self):
        self.keys("1", "l")
        self.assertEqual(self.app.section, "log")

    def test_router_on_and_off(self):
        self.keys("1", "o")
        self.assertIn("Serve every model on port 32123?", self.screen())
        self.keys("ENTER")                                      # Cancel first
        self.assertEqual(self.X.calls, [])
        self.keys("o", "RIGHT", "ENTER")
        self.assertEqual(self.X.calls, [("save_router", {"on": True}), "ensure_router"])
        self.app.live.poll()
        self.app.live_view = self.app.live.view()
        self.assertIn("router on :32123 (network): 1 model behind it", self.screen())
        self.X.calls.clear()
        self.keys("o")
        self.assertIn("Turn the router on port 32123 off?", self.screen())
        self.keys("RIGHT", "ENTER")
        self.assertEqual(self.X.calls, [("save_router", {"on": False}), "stop_router"])


class EmptyStates(Fixture):
    running, presets = False, False

    def test_nothing_running(self):
        self.keys("1")
        out = self.screen()
        self.assertIn("Nothing is running", out)
        self.assertIn("XPUS", out)                              # the cards are still watched

    def test_no_presets(self):
        self.keys("2")
        self.assertIn("No presets yet", self.screen())


class Presets(Fixture):
    def test_list_and_broken(self):
        self.keys("2")
        out = self.screen()
        self.assertIn("Qwen4-Fast", out)
        self.assertIn("cannot be read", out)

    def test_delete_confirms(self):
        self.keys("2", "x", "RIGHT", "ENTER")
        self.assertEqual(self.X.calls, ["delete_preset"])

    def test_start_applies_then_starts(self):
        self.keys("2", "ENTER")
        self.assertEqual(self.app.overlay["kind"], "confirm")
        self.keys("RIGHT", "ENTER")
        self.wait_jobs()
        self.assertEqual(self.X.calls, ["apply_settings", "start"])


class Models(Fixture):
    def test_columns_and_fit(self):
        self.keys("3", "RIGHT")
        for _ in range(50):
            if (self.app.cat.peek(self.X.variants("qwen4")[0]) or {}).get("state") == "ok":
                break
            time.sleep(0.01)
        self.keys("RIGHT")
        out = self.screen()
        self.assertEqual(self.app.mcol, 2)
        self.assertIn("UD-IQ3_XXS", out)
        self.assertIn("✓", out)
        self.assertIn("fits on 1 card", out)
        self.keys("DOWN")
        self.assertIn("not downloaded", self.screen())

    def test_install_needs_confirm(self):
        self.keys("3", "RIGHT")
        time.sleep(0.05)
        self.keys("RIGHT", "DOWN", "i")
        self.assertEqual(self.app.overlay["kind"], "confirm")
        self.assertIn("Install", self.screen())
        self.keys("ESC")
        self.assertIsNone(self.app.overlay)
        self.keys("i", "RIGHT", "ENTER")
        self.wait_jobs()
        self.assertEqual(self.X.calls, ["fetch"])

    def test_install_disk_error_is_visible_and_failed_fetch_is_not_success(self):
        def disk_free(_path):
            raise OSError("simulated disk stat failure")

        self.X.disk_free = disk_free
        self.keys("3", "RIGHT")
        time.sleep(0.05)
        self.keys("RIGHT", "DOWN", "i")
        self.assertEqual(self.app.overlay["kind"], "confirm")
        out = " ".join(self.app.overlay["lines"])
        self.assertIn("free space unknown", out)
        self.assertIn("simulated disk stat failure", out)
        self.assertNotIn("0 GB free", out)

        def fetch(_e, _t, say=print, progress=None):
            self.X.calls.append("fetch")
            return None

        self.X.fetch = fetch
        self.keys("RIGHT", "ENTER")
        self.wait_jobs()
        messages = str(self.app.jobs.toast) + str(self.app.jobs.log)
        self.assertIn("was not installed", messages)
        self.assertNotIn("installed as configs", messages)
        self.assertEqual(self.X.calls, ["fetch"])

    def test_hy4_fit_decides_card_count(self):
        e = self.X.variants("hy4")[0]
        t = self.X.hf_sizes(e)[0]
        host = self.X.host_memory()
        self.assertEqual(M.card_counts(self.X, e, 1), [1])
        self.assertEqual(M.card_counts(self.X, e, 2), [1, 2])
        fit = M.quant_fit(self.X, e, t, host)
        self.assertEqual(fit["gpus"], 1)       # this fixture's memory fit, not an arch-wide two-card prohibition
        self.assertEqual(fit["sym"], "part")   # one card with host RAM in this fixture


class Installed(Fixture):
    def test_detail(self):
        self.keys("4")
        out = self.screen()
        self.assertIn("Qwen4-35B-A3B (Unsloth UD) UD-IQ3_XXS", out)
        self.assertIn("Presets  Qwen4-Fast", out)
        self.assertIn("running", out)

    def test_update_record_error_is_visible_and_update_key_is_contained(self):
        self.X.UPDATES_FILE = Path("/tmp/opencode/unsafe-updates.json")

        def known_updates():
            raise ValueError(f"unsafe local record {self.X.UPDATES_FILE}")

        def update_of(_config_id):
            raise ValueError(f"unsafe local record {self.X.UPDATES_FILE}")

        self.X.known_updates = known_updates
        self.X.update_of = update_of
        self.X.update_size = lambda *args, **kwargs: True
        self.keys("4")
        out = self.screen(160, 36)
        self.assertIn("update record error", out)
        self.assertIn("state unknown", out)
        self.keys("u")
        self.assertTrue(any("cannot read update record" in line and str(self.X.UPDATES_FILE) in line
                            for line in self.app.jobs.toast), self.app.jobs.toast)

    def test_malformed_row_preserves_valid_display_but_not_the_action(self):
        self.X.UPDATES_FILE = Path("/tmp/opencode/mixed-updates.json")
        valid = {"family": "generic", "label": "Q4", "id": "xeway-q4-iq3", "config": "xeway-q4-iq3",
                 "dir": "", "state": "update", "changed": [{"name": "a.gguf", "date": "2026-01-01",
                                                             "title": "new", "size": 4}],
                 "unknown": [], "errors": []}
        bad = {"label": "Q4", "id": "bad", "config": "bad", "dir": "", "state": "update",
               "changed": [], "unknown": [], "errors": []}          # family is deliberately missing
        self.X.known_updates = lambda: {"checked": 123, "sizes": [bad, valid]}
        self.X.fmt_dur = lambda _seconds: "1s"

        def update_words(u):
            if "family" not in u:
                raise ValueError("size missing family")
            if not isinstance(u.get("changed"), list) or any(not isinstance(c, dict) for c in u["changed"]):
                raise ValueError("size changed must be an array of objects")
            return f"{u['family']} {u['label']}: the Hub has a newer a.gguf"

        self.X.update_words = update_words

        def strict_update_of(_config_id):
            raise ValueError(f"malformed update record {self.X.UPDATES_FILE}: size missing family")

        self.X.update_of = strict_update_of
        self.X.update_size = lambda *args, **kwargs: self.X.calls.append("update_size") or True
        self.keys("4")
        out = self.screen(160, 36)
        self.assertIn("update available", out)                 # the unrelated valid row still renders
        self.assertIn("update record error", out)
        self.assertIn("state unknown", out)
        self.assertIn(str(self.X.UPDATES_FILE), out)
        self.assertIn("size missing family", out)
        self.keys("u")
        self.assertTrue(any("cannot read update record" in line and "size missing family" in line
                            for line in self.app.jobs.toast), self.app.jobs.toast)
        self.assertNotIn("update_size", self.X.calls)

    def test_remove_refused_while_running(self):
        self.keys("4", "x")
        self.assertIsNone(self.app.overlay)
        self.assertIn("stop it first", self.app.jobs.toast[0])

    def test_save_preset_prompt(self):
        self.keys("4", "p")
        self.assertEqual(self.app.overlay["kind"], "input")
        self.keys("ENTER")
        self.assertEqual(self.X.calls, ["save_preset"])


class Wizard(Fixture):
    running = False

    def walk_to(self, step):
        while self.app.wizard.name != step:
            rows = V.wiz_rows(self.app, self.app.wizard)
            sel = V.selectable(rows)
            r = rows[sel[0]] if self.app.wizard.name in ("family", "model", "quant", "cards") else \
                next(x for x in rows if x["key"] == "next")
            self.app.wizard.idx = rows.index(r)
            self.keys("ENTER")
            if self.app.wizard.name == "quant":
                for _ in range(100):
                    if (self.app.cat.peek(self.app.wizard.e) or {}).get("state") == "ok":
                        break
                    time.sleep(0.01)

    def test_disk_planning_error_and_record_warning_block_finish(self):
        self.keys("n")
        wz = self.app.wizard
        wz.e = self.X.variants("qwen4")[0]
        wz.t = self.X.hf_sizes(wz.e)[1]
        wz.m = None
        self.X.disk_error = lambda need: need.get("error", "")
        self.X.disk_need = lambda *args, **kwargs: {"error": "simulated planning stat failure", "warnings": []}
        wz._disk = None
        self.assertIn("simulated planning stat failure", wz.check())
        self.X.disk_need = lambda *args, **kwargs: {"bytes": 0, "headroom": 0, "free": 1,
                                                   "warnings": ["unsafe record was not authenticated"]}
        wz._disk = None
        self.assertIn("resolve the record warning before downloading", wz.check())

        def model_need(_m):
            raise OSError("simulated model memory stat failure")

        self.X.model_need = model_need
        wz.m = self.X.installed[0]
        self.assertIsNone(wz.need())
        self.assertIn("could not inspect model memory state", wz.check())
        self.assertIn("simulated model memory stat failure", wz.check())

    def test_full_walk_new_model(self):
        self.keys("n")
        self.assertIsNotNone(self.app.wizard)
        self.assertIn("Step 1 of 11", self.screen())
        self.walk_to("quant")
        self.keys("DOWN", "ENTER")                              # Q8_0, not here yet
        self.assertEqual(self.app.wizard.name, "cards")
        self.assertIsNone(self.app.wizard.m)
        self.walk_to("access")
        wz = self.app.wizard
        r = next(x for x in V.wiz_rows(self.app, wz) if x["key"] == "api_key")
        wz.idx = V.wiz_rows(self.app, wz).index(r)
        self.keys("ENTER")
        self.assertTrue(wz.f["api_key"])
        self.assertIn("xpw-test-key", self.screen())
        self.walk_to("finish")
        out = self.screen()
        self.assertIn("Download Q8_0", out)
        self.assertNotIn("api_key", str(wz.settings(for_preset=True).get("api_key")))
        self.assertEqual(wz.settings()["api_key"], "xpw-test-key")
        self.assertIs(wz.settings(for_preset=True)["api_key"], True)
        r = next(x for x in V.wiz_rows(self.app, wz) if x["key"] == "do")
        wz.idx = V.wiz_rows(self.app, wz).index(r)
        self.keys("ENTER")
        self.wait_jobs()
        self.assertEqual(self.X.calls[:3], ["fetch", "apply_settings", "save_preset"])
        self.assertIn("start", self.X.calls)

    def test_image_vram_row_and_finish(self):
        self.X.images_vram = lambda choice, say=print, skip=None: self.X.calls.append(
            ("images_vram", choice, skip)) or True
        self.app.open_wizard(model=self.app.live_view["models"][0])
        wz = self.app.wizard
        self.walk_to("images")
        rows = V.wiz_rows(self.app, wz)
        r = next(x for x in rows if x["key"] == "img_vram")
        self.assertIn("none", r["value"])
        self.assertEqual(r["style"], "mute")                  # no image generation yet
        wz.idx = rows.index(r)
        self.keys("RIGHT")
        self.assertEqual(wz.f["img_vram"], "streamed")
        wz.f["images"] = "Q8_0"                               # images already here: the choice, applied at Finish
        wz.had_images = True
        self.walk_to("finish")
        r = next(x for x in V.wiz_rows(self.app, wz) if x["key"] == "do")
        wz.idx = V.wiz_rows(self.app, wz).index(r)
        self.keys("ENTER")
        self.wait_jobs()
        self.assertIn(("images_vram", "streamed", None), self.X.calls)

    def test_engine_options_step(self):
        opts = [{"key": "prefill", "flag": "--prefill", "title": "Prompt chunk size", "accuracy": "bits",
                 "values": ["auto", "2048", "4096"], "current": "4096", "about": "How many prompt tokens a pass."},
                {"key": "aux_cpus", "flag": "--aux-cpus", "title": "Helper threads' cores", "accuracy": "exact",
                 "values": [None, "auto"], "current": None, "about": "Threads only."}]
        self.X.engine_options = lambda cfg: [dict(o) for o in opts]
        self.X.option_flags = lambda: {"--prefill", "--aux-cpus"}
        self.X.option_words = lambda o, v: "engine default" if v is None else str(v)
        self.X.ACCURACY = {"exact": ("same answers", "Speed only."), "bits": ("same quality", "Last bits."),
                           "lossy": ("less accurate", "Trades accuracy.")}
        self.app.open_wizard(model=self.app.live_view["models"][0])
        wz = self.app.wizard
        self.walk_to("options")
        rows = V.wiz_rows(self.app, wz)
        r = next(x for x in rows if x["key"] == ("opt", "prefill"))
        self.assertIn("same quality", r["value"])
        self.assertEqual(next(x for x in rows if x["key"] == ("opt", "aux_cpus"))["style"], "ok")
        wz.idx = rows.index(r)
        self.keys("RIGHT")                                  # 4096 -> auto (round the list)
        self.assertEqual(wz.f["options"]["prefill"], "auto")
        out = self.screen()
        self.assertIn("Engine options", out)
        self.assertIn("Prompt chunk size *", out)
        self.assertEqual(wz.summary("options"), "1 changed")
        self.assertEqual(wz.settings()["options"], {"prefill": "auto", "aux_cpus": None})
        wz.f["extra"] = "--prefill 1024"
        self.assertIn("Engine options step", wz.check())

    def test_engine_options_skipped_for_a_new_model(self):
        self.X.engine_options = lambda cfg: []
        self.keys("n")
        self.walk_to("quant")
        self.keys("DOWN", "ENTER")                              # Q8_0, not here yet
        self.assertIn("once it is installed", self.app.wizard.skipped("options"))

    def test_ngram_table_row(self):
        self.X.ple_mode = lambda cfg: "disk"
        self.X.PLE_MODES = ("disk", "ram")
        self.X.PLE_WORDS = {"disk": "read from disk", "ram": "held in RAM"}
        self.app.open_wizard(model=self.app.live_view["models"][0])
        wz = self.app.wizard
        self.walk_to("params")
        rows = V.wiz_rows(self.app, wz)
        r = next(x for x in rows if x["key"] == "ple")
        self.assertIn("read from disk", r["value"])
        wz.idx = rows.index(r)
        self.keys("RIGHT")
        self.assertEqual(wz.f["ple"], "ram")
        self.assertIn("held in RAM", self.screen())
        self.assertEqual(wz.settings()["ple"], "ram")
        self.keys("RIGHT")
        self.assertEqual(wz.settings()["ple"], "disk")

    def test_no_ngram_row_without_a_table(self):
        self.app.open_wizard(model=self.app.live_view["models"][0])
        self.walk_to("params")
        self.assertNotIn("ple", [x["key"] for x in V.wiz_rows(self.app, self.app.wizard)])
        self.assertNotIn("ple", self.app.wizard.settings())

    def test_layouts_on_two_cards(self):
        m = self.app.live_view["models"][0]
        self.app.open_wizard(model=m)
        wz = self.app.wizard
        self.assertEqual(wz.name, "cards")
        rows = V.wiz_rows(self.app, wz)
        labels = [r["label"] for r in rows]
        self.assertTrue(any("a copy on each" in x for x in labels), labels)
        self.assertTrue(any("layers split" in x for x in labels), labels)
        self.assertTrue(any("helper card" in x for x in labels), labels)
        r = next(x for x in rows if "layers split" in x["label"])
        wz.idx = rows.index(r)
        self.keys("ENTER")
        self.assertEqual((wz.name, wz.f["layout"], wz.f["gpus"]), ("params", "split", 2))
        prow = next(x for x in V.wiz_rows(self.app, wz) if x["key"] == "split_at")
        wz.idx = V.wiz_rows(self.app, wz).index(prow)
        self.keys("LEFT")                                       # half (20) minus one
        self.assertEqual(wz.f["split_at"], 19)
        st = wz.settings()
        self.assertEqual((st["layout"], st["split_at"]), ("split", 19))
        self.assertNotIn("card", st)
        self.assertIn("layer split", wz.summary("cards"))

    def test_skips_steps_a_model_lacks(self):
        self.keys("n")
        self.app.wizard.idx = 1
        self.keys("ENTER", "ENTER")                             # Hy4 > Maya
        for _ in range(100):
            if (self.app.cat.peek(self.app.wizard.e) or {}).get("state") == "ok":
                break
            time.sleep(0.01)
        self.keys("ENTER")
        wz = self.app.wizard
        self.assertTrue(wz.skipped("vision"))
        self.assertTrue(wz.skipped("images"))
        self.walk_to("params")
        self.keys("ESC", "ESC")
        self.assertEqual(wz.name, "quant")

    def test_leave_asks(self):
        self.keys("n", "ESC")
        self.assertEqual(self.app.overlay["kind"], "confirm")
        self.keys("RIGHT", "ENTER")
        self.assertIsNone(self.app.wizard)

    def test_text_edit_and_validation(self):
        self.keys("n")
        self.walk_to("access")
        wz = self.app.wizard
        rows = V.wiz_rows(self.app, wz)
        wz.idx = next(i for i, r in enumerate(rows) if r["key"] == "port")
        self.keys("ENTER", "BS", "BS", "BS", "BS", "BS", "x", "9", "9", "ENTER")
        self.assertEqual(wz.f["port"], "99")                    # the x was refused
        self.assertIn("1024..65535", wz.check())
        wz.f["port"] = "32130"
        wz.f["name"] = "bad name"
        self.assertIn("preset needs a name", wz.check())

    def test_edit_installed_opens_on_cards(self):
        self.keys("4", "e")
        wz = self.app.wizard
        self.assertEqual(wz.name, "cards")
        self.assertEqual(wz.f["port"], "32124")
        self.assertEqual(wz.f["kv"], "int8")

    def test_picking_a_third_card_keeps_that_card(self):
        third = "0000:0d:00.0"
        cards = [*CARDS, (third, "/sys/c")]
        self.X._intel_cards = lambda: list(cards)
        self.X.card_name = lambda p: f"xe{[c for c, _ in cards].index(p)}" if p in [c for c, _ in cards] else p
        self.app._cards_cache = None
        self.app.open_wizard(model=self.app.live_view["models"][0])
        wz = self.app.wizard
        rows = V.wiz_rows(self.app, wz)
        r = next(x for x in rows if "xe2" in x["label"])
        wz.idx = rows.index(r)
        self.keys("ENTER")
        self.assertEqual((wz.f["card"], wz.settings()["card"]), (third, third))

    def test_does_not_fit_blocks_continue(self):
        self.keys("n")
        self.walk_to("params")
        wz = self.app.wizard
        wz.f["ctx"], wz.f["par"] = 1048576, 8
        rows = V.wiz_rows(self.app, wz)
        wz.idx = next(i for i, r in enumerate(rows) if r["key"] == "next")
        self.keys("ENTER")
        self.assertEqual(wz.name, "params")
        self.assertIn("does not fit", wz.err)

    def test_review_step_lists_all_settings_with_tradeoffs(self):
        self.keys("n")
        self.walk_to("review")
        wz = self.app.wizard
        self.assertEqual(wz.name, "review")
        rows = V.wiz_rows(self.app, wz)
        labels = [r["label"] for r in rows]
        # All major settings are listed
        self.assertTrue(any("Model" in l for l in labels), labels)
        self.assertTrue(any("Quant" in l for l in labels), labels)
        self.assertTrue(any("Cards" in l for l in labels), labels)
        self.assertTrue(any("Context" in l for l in labels), labels)
        self.assertTrue(any("Access" in l for l in labels), labels)
        # Trade-off indicators are present
        tradeoffs = wz.tradeoffs()
        self.assertTrue(len(tradeoffs) > 0, "expected at least one trade-off")
        # Enter on a row jumps to its step
        r = next(x for x in rows if x["key"] == ("goto", "params"))
        wz.idx = rows.index(r)
        self.keys("ENTER")
        self.assertEqual(wz.name, "params")

    def test_preset_edit_opens_on_review(self):
        p = self.X.presets()[0]
        self.app.open_wizard(model=self.X.installed[0], preset=p)
        self.assertEqual(self.app.wizard.name, "review")


class Cleanup(Fixture):
    """2026-12-12's clean-up, a test for each fault found by driving the TUI with random keys and through a terminal."""

    def test_wide_and_control_characters_keep_a_line_in_its_width(self):
        self.assertEqual(clip("\x1b[31mred\rx", 20), " [31mred x")
        self.assertEqual(width("\u6a21\u578b a"), 6)
        self.assertLessEqual(width(clip("\u6a21\u578b\u6a21\u578b\u6a21", 6)), 6)
        self.assertEqual(tail("--prefill 4096", 4), "4096")
        cv = Canvas(size=(3, 10), glyphs=self.app.g)
        self.assertEqual(cv.put(1, 0, "\u6a21b"), 3)

    def test_a_failing_then_is_a_message(self):
        self.app.jobs.run("x", lambda s, p: 1, lambda res: 1 / 0)
        self.wait_jobs()
        self.assertIn("ZeroDivisionError", self.app.jobs.log[-1][1])

    def test_a_hub_that_does_not_answer_is_not_called_current(self):
        self.keys(ord("4"), ord("c"))
        self.wait_jobs()
        self.assertIn("did not answer", self.app.jobs.toast[0])

    def test_a_refused_job_says_so(self):
        self.app.jobs.run("the long one", lambda s, p: time.sleep(0.2))
        self.keys(ord("4"), ord("c"))
        self.assertIn("the long one", self.app.jobs.log[-1][1])
        self.wait_jobs()

    def test_a_preset_s_own_kv_flags_and_key_open_in_the_wizard(self):
        p = {**self.X.presets()[0], "kv": "fp16", "extra_args": "--prefill 4096", "api_key": True}
        self.app.open_wizard(model=self.X.installed[0], preset=p)
        f = self.app.wizard.f
        self.assertEqual((f["kv"], f["extra"], f["api_key"]), ("fp16", "--prefill 4096", True))
        self.assertTrue(f["key"])

    def test_a_model_outside_the_catalog_has_no_quant_to_go_back_to(self):
        m = {"id": "by-hand", "path": "/nonexistent/h.json", "error": None,
             "cfg": {**self.X.installed[0]["cfg"], "args": list(self.X.installed[0]["cfg"]["args"])}}
        self.X.installed.append(m)
        self.X.model_need = lambda _m: {"family": None, "resident": 16 * GiB, "download": 0, "conv_cache": 0,
                                        "reserve": 0}
        self.app.open_wizard(model=m)
        for step in ("family", "model", "quant"):
            self.assertTrue(self.app.wizard.skipped(step))
        for _ in range(6):
            if self.app.wizard:
                self.keys(27)
                self.screen()

    def test_a_value_set_by_hand_moves_to_the_next_one_listed(self):
        self.app.open_wizard(model=self.X.installed[0])
        wz = self.app.wizard
        wz.f["ctx"] = 100000
        wz.cycle("ctx", self.X.CONTEXTS, 1)
        self.assertEqual(wz.f["ctx"], 131072)
        wz.f["ctx"] = 100000
        wz.cycle("ctx", self.X.CONTEXTS, -1)
        self.assertEqual(wz.f["ctx"], 65536)

    def test_the_keypad_s_enter_is_enter(self):
        self.keys(ord("4"), 343)
        self.assertEqual(self.app.overlay["kind"], "confirm")

    def test_help_scrolls_to_its_end_at_80x24(self):
        self.keys(ord("?"))
        self.assertNotIn("SYMBOLS", self.screen(80, 24))
        self.keys(*[258] * 60)
        self.assertIn("SYMBOLS", self.screen(80, 24))

    def test_long_flags_are_kept_and_their_end_is_seen(self):
        got = []
        self.app.ask_input("t", "p", "", got.append, "{}", most=200)
        flags = "--prefill 4096 --draft-depth 8 --batch-groups 1 --expert-cache-mib 20000"
        self.keys(*map(ord, flags))
        self.assertIn("20000", self.screen(80, 24))
        self.keys(10)
        self.assertEqual(got, [flags])

    def test_cards_asked_before_the_first_poll_get_their_names_later(self):
        app = A.App(self.X, Glyphs(True))
        self.assertEqual([n for _p, n in app.cards()], ["Intel card"] * 2)
        app.live.poll()
        app.tick()
        self.assertEqual([n for _p, n in app.cards()], ["Arc Pro B70"] * 2)


class Jobs(unittest.TestCase):
    def test_failure_is_a_message(self):
        j = M.Jobs()
        j.run("boom", lambda say, progress: 1 / 0)
        for _ in range(100):
            if not j.busy:
                break
            time.sleep(0.01)
        j.finish()
        self.assertIn("ZeroDivisionError", j.log[-1][1])

    def test_one_at_a_time(self):
        j = M.Jobs()
        self.assertTrue(j.run("a", lambda s, p: time.sleep(0.1)))
        self.assertFalse(j.run("b", lambda s, p: None))


class TuiCleanup(Fixture):
    """Families=model names, Models=authors only, 4+ cards, no untested/fluff messages."""

    def test_real_catalog_families_and_authors(self):
        import importlib.machinery
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        loader = importlib.machinery.SourceFileLoader("xeway_tui_catalog_check", str(root / "xeway"))
        spec = importlib.util.spec_from_loader("xeway_tui_catalog_check", loader)
        real_x = importlib.util.module_from_spec(spec)
        loader.exec_module(real_x)

        group_titles = {gk: gt for gk, gt, _ in real_x.GROUPS}
        self.assertEqual(group_titles["qwen38"], "Qwen3.8-Flash-Next")
        self.assertEqual(group_titles["nemochonk"], "NemoChonk")
        self.assertEqual(group_titles["glimmer"], "Glimmer 1.5")
        self.assertEqual(group_titles["qwen4"], "Qwen4-35B-A3B")
        self.assertNotIn("hy4", group_titles)
        self.assertNotIn("qwen36", group_titles)
        families = {e["family"] for e in real_x.CATALOG}
        self.assertNotIn("hy4-maya", families)
        for gone in ("qwen36", "qwen36-heretic", "qwen36-apex"):
            self.assertNotIn(gone, families)

        banned_model_words = ("qwen", "hy4", "nemochonk", "glimmer", "inkling", "sensenova")
        banned_fluff = ("untested", "unmeasured", "unverified", "experimental", "bring-up",
                        "two 32 gb", "one 32 gb", "64 gb pc", "tested size", "what is proven")
        for gk, gt, desc in real_x.GROUPS:
            for bad in banned_fluff:
                self.assertNotIn(bad, desc.lower(), (gk, desc))
        for e in real_x.CATALOG:
            gtitle = group_titles[e["group"]]
            author = M.model_name(e, gtitle)
            self.assertTrue(e.get("author"), e["family"])
            for mw in banned_model_words:
                self.assertNotIn(mw, author.lower(), (e["family"], author))
            for bad in banned_fluff:
                self.assertNotIn(bad, (e.get("about") or "").lower(), (e["family"], e.get("about")))
                for qtier, qdesc in (e.get("quants") or {}).items():
                    self.assertNotIn(bad, qdesc.lower(), (e["family"], qtier, qdesc))

    def test_unknown_quant_shows_fit_without_untested_warning(self):
        e = self.X.variants("qwen4")[0]
        orig = self.X.hf_sizes
        self.X.hf_sizes = lambda fam, refresh=False: [{**t, "known": False} for t in orig(fam, refresh)]
        self.keys("3", "RIGHT")
        for _ in range(50):
            if (self.app.cat.peek(e) or {}).get("state") == "ok":
                break
            time.sleep(0.01)
        self.keys("RIGHT", "DOWN")
        out = self.screen(120, 32)
        self.assertNotIn("tested", out.lower())
        self.assertIn("runs on 1 card", out)

    def test_zero_cards_quant_fit(self):
        e = self.X.variants("qwen4")[0]
        t = self.X.hf_sizes(e)[0]
        self.assertEqual(M.card_counts(self.X, e, 0), [])
        ft = M.quant_fit(self.X, e, t, {"cards": 0, "vram": 0, "ram": 32 * GiB, "card_vram": 0,
                                        "vram_use": 0, "ram_use": 24 * GiB})
        self.assertEqual((ft["sym"], ft["short"]), ("no", "no cards"))

    def test_four_and_eight_cards_draw_cleanly(self):
        for n in (4, 8):
            pcis = [(f"0000:0{i + 1}:00.0", f"/sys/{i}") for i in range(n)]
            self.X._intel_cards = lambda pcis=pcis: list(pcis)
            self.X.card_name = lambda p, pcis=pcis: f"xe{[c for c, _ in pcis].index(p)}"
            xcards = [{"pci": pcis[i][0], "idx": i, "name": "Arc Pro B70", "busy": 10.0 + i * 5,
                       "mem_total": 34e9, "mem_used": 8e9, "power": 60.0, "temp": 55.0 + i,
                       "link_short": "Gen4 x16"} for i in range(n)]
            self.X.xpus = lambda stages=None, xcards=xcards: ("xpumd", [dict(c) for c in xcards])
            self.X.host_memory = lambda cards=None, n=n: {"cards": n, "vram": n * 32 * GiB, "ram": 256 * GiB,
                                                          "card_vram": 32 * GiB, "vram_use": n * 30.5 * GiB,
                                                          "ram_use": 240 * GiB}
            sn = self.X.snapshots()[0]
            sn["running"]["cards"] = [c for c, _ in pcis]
            self.X.snapshots = lambda sn=sn: [sn]
            self.app._cards_cache = None
            self.app.live.poll()
            self.app.tick()
            self.keys("1")
            for w, h in ((80, 24), (120, 32)):
                out = self.screen(w, h)
                self.assertTrue(all(len(line) <= w for line in out.split("\n")), (n, w, h))
                self.assertIn("RAM", out, (n, w, h))
                self.assertIn(f"xe{n - 1}", out, (n, w, h))
            self.assertIn(f"xe0-xe{n - 1}", self.screen(120, 32))
            if n == 8:
                self.assertIn("8 GPUs", self.screen(80, 24))

    def test_review_ascii_mode_and_family_row(self):
        self.X.ple_mode = lambda cfg: "ram"
        self.X.PLE_MODES = ("disk", "ram")
        self.X.PLE_WORDS = {"disk": "read from disk", "ram": "held in RAM"}
        self.app.open_wizard(model=self.X.installed[0])
        self.app.wizard.f["ple"] = "ram"
        self.app.wizard.goto("review")
        utf8_out = self.screen(120, 30)
        self.assertIn("Family", utf8_out)
        self.assertIn("Unsloth UD", utf8_out)
        self.app.g = Glyphs(False)
        ascii_out = self.screen(100, 30)
        self.assertTrue(all(ord(c) < 128 for c in ascii_out))

    def test_wizard_cards_scroll_indicator_visible_on_4_cards(self):
        pcis = [(f"0000:0{i + 1}:00.0", f"/sys/{i}") for i in range(4)]
        self.X._intel_cards = lambda: list(pcis)
        self.X.card_name = lambda p: f"xe{[c for c, _ in pcis].index(p)}" if p in [c for c, _ in pcis] else p
        self.X.LAYOUTS = ("one", "split", "tensor", "replicas", "helper")
        self.X.LAYOUT_WORDS = {"one": "one card", "split": "layer split", "tensor": "tensor parallel",
                               "replicas": "a copy per card", "helper": "helper card"}
        self.app._cards_cache = None
        self.app.open_wizard(model=self.X.installed[0])
        out = self.screen(120, 24)
        self.assertIn("more", out)
        self.assertNotIn("untested", out.lower())


if __name__ == "__main__":
    unittest.main()
