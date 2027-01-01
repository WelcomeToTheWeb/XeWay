"""Headless tests for XeWay's Textual TUI and domain model (no servers, no network, nothing written).

Run: python3 -m unittest tests/test_tui.py
"""
from __future__ import annotations

import asyncio
import importlib.machinery
import importlib.util
from pathlib import Path
import sys
import time
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xeway_tui import app as A, model as M  # noqa: E402
from xeway_tui.screens.logs import LogsPane  # noqa: E402
from xeway_tui.screens.models import CatalogPane, format_model_detail  # noqa: E402
from xeway_tui.screens.wizard import WizardScreen  # noqa: E402
from xeway_tui.theme import Glyphs, color_wanted, make_textual_theme  # noqa: E402
from xeway_tui.widgets.dialogs import ConfirmModal, HelpModal, InputModal  # noqa: E402
from xeway_tui.widgets.header import JobBanner, parse_progress_pct  # noqa: E402
from xeway_tui.widgets.xpu_grid import XpuCard  # noqa: E402
from textual.widgets import OptionList, Select  # noqa: E402

GiB = 2 ** 30
CARDS = [("0000:03:00.0", "/sys/a"), ("0000:07:00.0", "/sys/b")]


def fake_backend(running: bool = True, presets: bool = True, n_cards: int = 2):
    """Fake xeway backend for headless TUI tests (scales across 1..N cards)."""
    X = types.SimpleNamespace()
    X.__version__ = "2.0.0"
    X.HERE = Path("/tmp/xeway-fake")
    X.UPDATES_FILE = Path("/tmp/xeway-fake/updates.json")
    X.calls = []
    cards_list = [(f"0000:{i + 3:02x}:00.0", f"/sys/c{i}") for i in range(n_cards)]

    X.GROUPS = [
        ("qwen4", "Qwen4-35B-A3B", "one card, MTP, pictures"),
        ("hy4", "Hy4.1-Flash", "a large MoE across cards"),
    ]
    fams = {
        "qwen4": [
            {
                "family": "q4-unsloth", "group": "qwen4", "title": "Qwen4-35B-A3B (Unsloth UD)", "arch": "qwen",
                "geometry": "qwen4_35b_a3b", "one_card": True, "vision": True, "max_ctx": 1048576,
                "repo": "unsloth/Qwen4-GGUF", "license": "Apache-2.0", "about": "35B, 3B active", "by": "Qwen",
            },
            {
                "family": "q4-atomic", "group": "qwen4", "title": "Qwen4-35B-A3B Uncensored (AtomicChat)",
                "arch": "qwen", "geometry": "qwen4_35b_a3b", "one_card": True, "vision": True,
                "max_ctx": 1048576, "repo": "AtomicChat/Qwen4-GGUF", "about": "abliterated",
            },
        ],
        "hy4": [
            {
                "family": "hy4-maya", "group": "hy4", "title": "Hy4.1-Flash (AngelSlim)", "arch": "hy_v4_flash",
                "vision": False, "artifact_bytes_fit": True, "max_ctx": 131072, "max_par": 1,
                "repo": "AngelSlim/Hy4.1-flash-GGUF", "about": "220B MoE",
            }
        ],
    }
    X.variants = lambda g: fams[g]
    sizes = {
        "q4-unsloth": [
            {
                "label": "UD-IQ3_XXS", "tier": "UD-IQ3_XXS", "download": 28.7e9, "resident": 16 * GiB,
                "installed": True, "config": "xeway-q4-iq3", "id": "xeway-q4-iq3", "dir": "/tmp/x",
                "about": "3-bit", "known": True,
            },
            {
                "label": "Q8_0", "tier": "Q8_0", "download": 60e9, "resident": 40 * GiB,
                "installed": False, "config": None, "id": "xeway-q4-q8", "dir": "/tmp/y",
                "about": "8-bit", "known": True,
            },
            {
                "label": "INT2", "tier": "INT2", "download": 0, "resident": 0,
                "installed": False, "config": None, "id": "xeway-q4-int2", "dir": "/tmp/z2",
                "about": "future native tier", "planned": True,
            },
        ],
        "q4-atomic": [],
        "hy4-maya": [
            {
                "label": "Q4_K_M", "tier": "Q4_K_M", "download": 53e9, "resident": 40 * GiB,
                "installed": False, "config": None, "id": "xeway-hy4-q4", "dir": "/tmp/z",
                "about": "artifact-byte checked", "known": True,
            }
        ],
    }
    X.hf_sizes = lambda e, refresh=False: [dict(t) for t in sizes[e["family"]]]
    X.CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    X.CONCURRENCY = [1, 2, 4, 8]
    X.KV_TYPES = ("int8", "fp16", "q4_0", "k8v4")
    X.KV_LABEL = {"int8": "half VRAM", "fp16": "exact", "q4_0": "smallest", "k8v4": "mixed"}
    X.KV_ACCURACY = {"int8": "bits", "fp16": "exact", "q4_0": "lossy", "k8v4": "lossy"}
    X.KV_WORDS = {"int8": "near-lossless", "fp16": "full precision", "q4_0": "lossy", "k8v4": "lossy"}
    X.VIDEO_DEFAULT = {"fps": 1.0, "max_frames": 16, "frame_tokens": 256}
    X.VIDEO_FPS, X.VIDEO_FRAMES, X.VIDEO_TOKENS = [0.5, 1.0, 2.0], [8, 16, 32], [128, 256, 512]
    X.IMAGE_QUANTS, X.IMAGE_RESERVE_MIB, X.DEFAULT_PORT = ("Q4_K_M", "Q6_K", "Q8_0"), 5632, 32123
    X.IMG_VRAM = ("none", "streamed", "resident")
    X.ACCURACY = {"exact": ("exact", "bit-exact"), "bits": ("bits", "minor rounding"), "lossy": ("lossy", "trades quality")}

    X.host_memory = lambda cards=None: {
        "cards": n_cards,
        "vram": n_cards * 32 * GiB,
        "ram": 96 * GiB,
        "card_vram": 32 * GiB,
        "vram_use": n_cards * 30.5 * GiB,
        "ram_use": 88 * GiB,
    }
    X.host_for = lambda h, n: {**h, "cards": n, "vram": n * 32 * GiB, "vram_use": n * 30.5 * GiB, "one_card": n == 1}

    def artifact_fit(need, host, gpus):
        h = X.host_for(host, gpus)
        res = need.get("resident", 0)
        if res <= h["vram_use"]:
            return {"tier": 0, "over": 0, "fits": True, "ok": True, "unknown": True, "artifact": True,
                    "words": "GGUF bytes fit in VRAM; runtime memory is unmeasured",
                    "vram": h["vram_use"], "ram": h["ram_use"], "resident": res,
                    "vram_used": res, "ram_used": 0}
        if res <= h["vram_use"] + h["ram_use"]:
            return {"tier": 1, "over": res - h["vram_use"], "fits": True, "ok": True, "unknown": True, "artifact": True,
                    "words": "GGUF bytes need VRAM + RAM; runtime memory is unmeasured",
                    "vram": h["vram_use"], "ram": h["ram_use"], "resident": res,
                    "vram_used": h["vram_use"], "ram_used": res - h["vram_use"]}
        return {"tier": 2, "over": res - h["vram_use"] - h["ram_use"], "fits": False, "ok": False, "unknown": True,
                "artifact": True, "words": "GGUF bytes exceed VRAM + RAM",
                "vram": h["vram_use"], "ram": h["ram_use"], "resident": res,
                "vram_used": h["vram_use"], "ram_used": h["ram_use"]}

    X.artifact_fit = artifact_fit

    def fit(need, host, ctx, par):
        kv = ctx * par * 10000
        vram = host["vram_use"] - need.get("reserve", 0)
        share = kv / host["vram_use"]
        resident = need["resident"]
        if kv + 8 * GiB > vram:
            tier, words = 3, "the KV does not fit in VRAM"
        elif resident + kv <= vram:
            tier, words = 0, "all in VRAM"
        elif resident + kv <= vram + host["ram_use"]:
            tier, words = 1, "VRAM + RAM"
        else:
            tier, words = 2, "streams from the SSD"
        over = max(0, resident + kv - vram)
        if tier == 0:
            vram_used, ram_used = resident + kv, 0
        elif tier == 1:
            vram_used, ram_used = vram, over
        elif tier == 2:
            vram_used, ram_used = vram, host["ram_use"]
        else:
            vram_used, ram_used = vram, 0
        return {"kv": kv, "share": share, "tier": tier, "words": words, "note": "", "fits": tier < 2,
                "ok": tier < 2 and share <= 0.3, "over": over,
                "resident": resident, "vram": vram, "ram": host["ram_use"],
                "vram_used": vram_used, "ram_used": ram_used}

    X.fit = fit

    def recommend(need, host, par=None, ctx=None):
        for c in reversed(X.CONTEXTS):
            for p in (4, 2, 1):
                if fit(need, host, c, p)["ok"]:
                    return c, p
        return 8192, 1

    X.recommend = recommend
    X.fmt_ctx = lambda c: f"{c // 1048576}M" if c >= 1048576 else f"{c // 1024}K"
    X.fmt_dur = M.fmt_dur
    X._intel_cards = lambda: list(cards_list)
    X.card_name = lambda p: f"xe{[c for c, _ in cards_list].index(p)}" if p in [c for c, _ in cards_list] else p
    X.cards_words = lambda ps: " + ".join(X.card_name(p) for p in ps)

    card0 = cards_list[0][0]
    card_run = cards_list[min(1, n_cards - 1)][0]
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
    X.router_words = lambda: (
        f"router on :{X.router['port']} (network): 1 model behind it" if X.router["on"] else "router off"
    )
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
    X.one_card_of = lambda c: card_run
    X.cards_of = lambda c: [card_run]
    X.port_of = lambda c: 32124
    X.network_of = lambda c: True
    X.arg_of = lambda c, f: dict(zip(c["args"][::2], c["args"][1::2])).get(f)
    X.preset_of = lambda m: {
        "model": m["id"], "context": 131072, "concurrency": 4, "gpus": 1,
        "card": card_run, "vision": "images", "port": 32124, "network": True,
    }
    X.model_need = lambda m: {"family": fams["qwen4"][0], "resident": 16 * GiB, "download": 28.7e9,
                              "conv_cache": 0, "reserve": 0}
    X.gpu_choices = lambda c, need, host: (list(range(1, n_cards + 1)), "")
    X.LAYOUTS = ("one", "split", "replicas", "helper")
    X.LAYOUT_WORDS = {"one": "one card", "split": "layer split", "replicas": "a copy per card", "helper": "helper card"}
    X.HELPER_MIB = 4000
    X.layout_choices = lambda m: (list(X.LAYOUTS), "")
    X.layout_of = lambda c: {"layout": "one", "split_at": None, "helper_mib": None}
    X.layout_style = lambda c: "any"
    X.model_layers = lambda c: 40
    X.gpus_error = lambda *a: ""
    X.preset_name_ok = lambda n: bool(n) and len(n) <= 48 and n[0].isalnum() and all(
        ch.isalnum() or ch in "._-" for ch in n
    )
    X.new_api_key = lambda: "xpw-test-key"

    sv = {
        "pid": 4242, "id": "xeway-q4-iq3", "port": 32124, "host": "0.0.0.0", "cards": [card_run],
        "since": time.time() - 3700, "log": "/tmp/server-q4.log", "config": installed["path"],
    }
    snaps = [
        {
            "running": sv, "ready": True, "code": 200,
            "st": {
                "activity": {"requests": 11, "in_flight": 0},
                "machine": {"ram": {"used_gib": 55, "total_gib": 92}},
                "last_timings": {
                    "prompt_n": 1103, "prompt_per_second": 1226.1,
                    "predicted_n": 916, "predicted_per_second": 87.3,
                    "draft_n": 139, "draft_n_accepted": 114,
                },
                "vision": {"available": True},
            },
        }
    ] if running else []
    X.snapshots = lambda: list(snaps)
    X.stages_of = lambda s: []
    xcards = [
        {
            "pci": pci, "idx": i, "name": "Arc Pro B70",
            "busy": 35.0 if (running and pci == card_run) else 0.0,
            "mem_total": 32 * GiB, "mem_used": (20 if (running and pci == card_run) else 2) * GiB,
            "power": 120.0 if (running and pci == card_run) else 30.0,
            "temp": 60.0 if (running and pci == card_run) else 42.0,
            "freq": 2400, "freq_max": 2800, "link_short": "Gen4 x16", "link_below": False,
        }
        for i, (pci, _sys) in enumerate(cards_list)
    ]
    X.xpus = lambda stages=None: ("xpumd", [dict(c) for c in xcards])
    X.server_key = lambda r: None
    X.http_json = lambda path, port, key=None: (200, {
        "live": {"state": "generating", "tok_s": 85.4, "running": 1, "parallel": 4,
                 "slots": [{"slot": 0, "state": "generating", "held_tokens": 2400}]},
        "engine": {"context": 131072, "kv": "int8", "version": "xe0.2.23-3"},
        "conversation_cache": {"prompt_tokens": 1000, "reused_tokens": 600},
    })
    preset_list = [
        {
            "name": "daily", "model": "xeway-q4-iq3", "context": 131072, "concurrency": 4,
            "gpus": 1, "card": card0, "vision": "images", "port": 32124, "network": True,
            "saved": "2026-12-28 10:00",
        }
    ] if presets else []
    X.presets = lambda: [dict(p) for p in preset_list]
    X.preset_line = lambda p: f"{p['name']}: {X.fmt_ctx(p['context'])} x {p['concurrency']}"
    X.save_preset = lambda name, p: X.calls.append(("save_preset", name, p)) or Path(f"/tmp/{name}.json")
    X.delete_preset = lambda name: X.calls.append(("delete_preset", name))
    X.previewed = lambda m, p: m
    X.start_plan = lambda m: {"stop": [], "free": 30 * GiB}
    X.plan_words = lambda plan: "starts on xe0"
    X.start = lambda m, allow=(), say=print: X.calls.append(("start", m["id"], list(allow))) or True
    X.stop = lambda sv, say=print: X.calls.append(("stop", sv["id"])) or True
    X.apply_settings = lambda m, s, say=print, progress=None: X.calls.append(("apply", m["id"], s))
    X.fetch = lambda e, t, say=print, progress=None: X.calls.append(("fetch", e["family"], t["label"])) or t["id"]
    X.images_on = lambda m, q, unc, vram="none", say=print, progress=None: True
    X.images_off = lambda m: None
    X.images_vram = lambda vram, say=print, skip=None: None
    X.removal_plan = lambda m, besides=(): {"bytes": 10e9, "presets": ["daily"], "files": ["/tmp/x"], "kept": []}
    X.remove_model = lambda m, files=False, say=print, besides=frozenset(): X.calls.append(("remove", m["id"], files)) or True
    X.disk_free = lambda p: 200e9
    X.disk_need = lambda e, t, extra=0: {"need": t.get("download", 0) + extra, "free": 200e9}
    X.disk_error = lambda need: ""
    X.logs = lambda: [("xeway-q4-iq3", "/tmp/server-q4.log")]
    X.log_tail = lambda n, p: ["server ready on :32124", "WARNING slow prompt", "ERROR synthetic failure"]
    X.known_updates = lambda: {"checked": time.time() - 60, "sizes": [{"config": "xeway-q4-iq3", "state": "current"}]}
    X.update_of = lambda i: None
    X.update_words = lambda u: f"{u['config']}: 1 file changed"
    X.updates_words = lambda rows, name_fn: ("all models up to date", True)
    X.check_updates = lambda say=print: []
    X.update_size = lambda *a, **kw: True
    X.check_self_update = lambda refresh=True: {"update": False, "current": "2.0.0", "latest": "2.0.0", "tag": "v2.0.0"}
    return X


class DomainModelTests(unittest.TestCase):
    def test_theme_and_glyphs(self):
        self.assertTrue(color_wanted({"TERM": "xterm-256color"}))
        self.assertFalse(color_wanted({"NO_COLOR": "1", "TERM": "xterm-256color"}))
        self.assertFalse(color_wanted({"XEWAY_NO_COLOR": "1", "TERM": "xterm-256color"}))
        self.assertFalse(color_wanted({"TERM": "dumb"}))
        g_ascii = Glyphs(False)
        self.assertEqual(g_ascii.ok, "+")
        self.assertEqual(g_ascii.no, "x")
        th = make_textual_theme()
        self.assertEqual(th.name, "xeway")

    def test_quant_fit_and_planned(self):
        X = fake_backend()
        e = X.variants("qwen4")[0]
        t_iq3, t_q8, t_planned = X.hf_sizes(e)
        host = X.host_memory()
        self.assertEqual(M.quant_fit(X, e, t_iq3, host)["sym"], "ok")
        self.assertEqual(M.quant_fit(X, e, t_q8, host)["gpus"], 2)
        self.assertEqual(M.quant_fit(X, e, t_planned, host)["short"], "planned")

    def test_artifact_bytes_fit_has_no_share_crash(self):
        X = fake_backend()
        e = X.variants("hy4")[0]
        t = X.hf_sizes(e)[0]
        ft = M.quant_fit(X, e, t, X.host_memory())
        self.assertEqual(ft["sym"], "?")
        self.assertEqual(ft["gpus"], 2)

    def test_wizard_cycle_cards_covers_every_pair(self):
        """With a model running on xe0+xe1 (3 cards), the Cards step offered only the auto-picked pair;
        cycle_cards must walk a multi-card row through every set of that many cards and wrap around."""
        X = fake_backend(True, True, n_cards=3)
        pcis = [p for p, _ in X._intel_cards()]
        run = {"pid": 4242, "id": "xeway-q4-iq3", "port": 32124, "host": "0.0.0.0", "cards": pcis[:2],
               "since": 0, "log": "/tmp/server-q4.log", "config": "/nonexistent/xeway-q4-iq3.json"}
        X.snapshots = lambda: [{"running": run, "ready": True, "code": 200, "st": {}}]
        cards = [(p, "Arc Pro B70") for p in pcis]
        cat = M.Catalog(X)
        wz = M.Wizard(X, cat, X.host_memory(), cards, X.snapshots())
        wz.take_group(1)                      # hy4: artifact_bytes_fit, splits across cards
        wz.take_model_variant(0)
        wz.take_quant(cat.quants(wz.e)["sizes"][0])

        self.assertEqual(wz.busy(), set(pcis[:2]))
        self.assertEqual(wz.f["gpus"], 2)
        first = list(wz.f["cards"])
        self.assertEqual(sorted(first), sorted([pcis[0], pcis[2]]))     # the auto-pick: xe0 + xe2
        sets = wz.card_sets(2)
        self.assertEqual(sets, [[pcis[0], pcis[1]], [pcis[0], pcis[2]], [pcis[1], pcis[2]]])

        seen, cur = [], first
        for _ in range(4):
            cur = wz.cycle_cards(cur, 2)
            seen.append(sorted(cur))
        self.assertEqual(seen[:3], [sorted([pcis[1], pcis[2]]), sorted([pcis[0], pcis[1]]),
                                    sorted([pcis[0], pcis[2]])])
        self.assertEqual(seen[3], seen[0])                               # wrapped around
        self.assertEqual(len({tuple(s) for s in seen[:3]}), 3)           # all three pairs reached

        self.assertEqual(wz.card_sets(0), [])
        self.assertEqual(wz.card_sets(4), [])                            # more cards than the machine has
        self.assertEqual(wz.cycle_cards([pcis[0]], 4), [pcis[0]])         # nothing to cycle to: unchanged

    def test_wizard_helper_row_shows_the_chosen_cards(self):
        """The helper row must show the cards the wizard holds (layout helper), not re-pick its own."""
        X = fake_backend(False, False, n_cards=3)
        pcis = [p for p, _ in X._intel_cards()]
        cards = [(p, "Arc Pro B70") for p in pcis]
        cat = M.Catalog(X)
        wz = M.Wizard(X, cat, X.host_memory(), cards, [])
        wz.take_group(0)                      # qwen4: one_card, arch qwen -> every layout offered
        wz.take_model_variant(0)
        wz.take_quant(cat.quants(wz.e)["sizes"][1])       # Q8_0, not installed -> a new model
        self.assertIn("helper", wz.layouts())
        wz.f["layout"], wz.f["gpus"], wz.f["cards"] = "helper", 2, [pcis[2], pcis[0]]
        rows = [o for o in wz.card_options() if o.get("layout") == "helper"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["cards"], [pcis[2], pcis[0]])
        self.assertIn(f"{X.card_name(pcis[2])} + helper card {X.card_name(pcis[0])}", rows[0]["label"])

    def test_live_poll_caches_updates_and_history(self):
        X = fake_backend()
        live = M.Live(X)
        live.poll()
        v = live.view()
        self.assertTrue(v["loaded"])
        self.assertEqual(len(v["snaps"]), 1)
        self.assertTrue(v["updates"]["loaded"])
        self.assertEqual(len(live.series("tok", "xeway-q4-iq3")), 1)

    def test_xeway_tui_venv_reexec_handles_symlinked_python(self):
        """Regression: .tui-venv/bin/python symlinks to /usr/bin/python3, so tui() must compare sys.prefix, not resolved executable."""
        root = Path(__file__).resolve().parents[1]
        src = (root / "xeway").read_text(encoding="utf-8")
        self.assertIn("Path(sys.prefix).resolve() != py.parents[1].resolve()", src)
        self.assertNotIn("Path(sys.executable).resolve() != py.resolve()", src)

    def test_real_catalog_smoke(self):
        root = Path(__file__).resolve().parents[1]
        loader = importlib.machinery.SourceFileLoader("xeway_tui_catalog_check", str(root / "xeway"))
        spec = importlib.util.spec_from_loader("xeway_tui_catalog_check", loader)
        real_x = importlib.util.module_from_spec(spec)
        loader.exec_module(real_x)
        cat = M.Catalog(real_x)
        self.assertGreater(len(cat.groups()), 0)
        for gk, gt, _ in cat.groups():
            for e in cat.models(gk):
                self.assertTrue(M.model_name(e, gt))


class TextualAppTests(unittest.TestCase):
    def _run(self, coro):
        return asyncio.run(coro)

    def test_all_six_sections_and_narrow_wide_sizes(self):
        X = fake_backend(True, True, n_cards=2)

        async def body():
            for size in ((80, 24), (132, 38)):
                app = A.XeWayApp(X, Glyphs(True), start_live=False)
                app.live.poll()
                async with app.run_test(size=size) as pilot:
                    await pilot.pause()
                    self.assertEqual(app.section, "running")
                    expected = [
                        ("2", "installed"),
                        ("3", "models"),
                        ("4", "presets"),
                        ("5", "bench"),
                        ("6", "log"),
                        ("1", "running"),
                    ]
                    for k, sec in expected:
                        await pilot.press(k)
                        await pilot.pause()
                        self.assertEqual(app.section, sec)

        self._run(body())

    def test_multi_card_scaling_8_gpus(self):
        """AGENTS.md: TUI must scale cleanly to 8 Intel Arc GPUs without truncation crashes."""
        X = fake_backend(True, True, n_cards=8)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(132, 38)) as pilot:
                await pilot.pause()
                cards = list(app.query(XpuCard))
                self.assertEqual(len(cards), 8)

        self._run(body())

    def test_dashboard_actions_and_router_toggle(self):
        X = fake_backend(True, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 32)) as pilot:
                await pilot.pause()
                await pilot.press("o")
                await pilot.pause()
                self.assertIsInstance(app.screen, ConfirmModal)
                await pilot.click("#btn-on")
                await pilot.pause()
                self.assertTrue(X.router["on"])
                # Jump to server log via 'l'
                await pilot.press("l")
                await pilot.pause()
                self.assertEqual(app.section, "log")

        self._run(body())

    def test_installed_corrupted_update_record_contained(self):
        X = fake_backend(True, True)
        X.known_updates = lambda: (_ for _ in ()).throw(ValueError("bad updates json"))

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 32)) as pilot:
                await pilot.pause()
                await pilot.press("2")
                await pilot.pause()
                self.assertEqual(app.section, "installed")
                detail = str(app.query_one("#inst-detail").render())
                self.assertIn("update record error", detail)
                # Save preset modal
                await pilot.press("p")
                await pilot.pause()
                self.assertIsInstance(app.screen, InputModal)
                await pilot.click("#btn-ok")
                await pilot.pause()
                self.assertTrue(any(c[0] == "save_preset" for c in X.calls))

        self._run(body())

    def test_catalog_filter_does_not_steal_keys_and_installs(self):
        X = fake_backend(True, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                await pilot.press("3")
                await pilot.pause(0.1)
                self.assertEqual(app.section, "models")
                # Focus filter input and type characters that are also global shortcuts ('1', 'q', 'n')
                await pilot.press("/")
                await pilot.pause()
                await pilot.press("q", "w", "e", "n")
                await pilot.pause()
                self.assertEqual(app.section, "models")  # not hijacked!
                # Clear filter and install Q8_0 (second row)
                pane = app.query_one("#models", CatalogPane)
                pane.query_one("#catalog-filter").value = ""
                await pilot.pause(0.1)
                qt = pane.query_one("#cat-quants")
                qt.focus()
                qt.move_cursor(row=1)  # Q8_0 (not installed)
                await pilot.pause()
                await pilot.press("i")
                await pilot.pause()
                self.assertIsInstance(app.screen, ConfirmModal)
                await pilot.press("escape")
                await pilot.pause()

        self._run(body())

    def test_logs_many_tabs_wrap_and_filter(self):
        X = fake_backend(True, True)
        X.logs = lambda: [(f"srv-{i}", f"/tmp/s{i}.log") for i in range(6)]

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(100, 28)) as pilot:
                await pilot.pause()
                await pilot.press("6")
                await pilot.pause()
                pane = app.query_one("#log", LogsPane)
                self.assertEqual(len(pane._sources), 7)  # Activity + 6 server logs
                pane.select_source("srv-5")
                await pilot.pause()
                self.assertEqual(pane._active_name, "srv-5")
                await pilot.press("w")
                await pilot.pause()
                self.assertFalse(pane._wrap)
                await pilot.press("f")
                await pilot.pause()
                self.assertFalse(pane._follow)

        self._run(body())

    def test_unified_wizard_new_model_and_artifact_fit_params(self):
        """Regression test: artifact_bytes_fit model on Parameters step must NOT crash on missing share/kv."""
        X = fake_backend(False, False)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                e = X.variants("hy4")[0]
                t = X.hf_sizes(e)[0]
                app.open_wizard(e=e, t=t)
                await pilot.pause()
                self.assertIsInstance(app.screen, WizardScreen)
                self.assertEqual(app.screen.wz.name, "cards")
                # Advance from Cards -> Params (artifact_bytes_fit!)
                await pilot.click("#wiz-btn-next")
                await pilot.pause()
                self.assertEqual(app.screen.wz.name, "params")
                head_txt = str(app.screen.query_one("#wiz-fit-head").render())
                self.assertIn("Artifact byte placement", head_txt)
                # Continue through Access -> Review -> Finish
                for expected_step in ("access", "review", "finish"):
                    await pilot.click("#wiz-btn-next")
                    await pilot.pause()
                    self.assertEqual(app.screen.wz.name, expected_step)
                # Jump back directly to Cards via step rail!
                app.screen.wz.goto("cards")
                await app.screen._render_all()
                await pilot.pause()
                self.assertEqual(app.screen.wz.name, "cards")

        self._run(body())

    def test_wizard_full_option_list_walkthrough_no_duplicate_ids(self):
        """Regression: stepping family -> model -> quant -> cards -> params via OptionList selection must not raise DuplicateIds."""
        X = fake_backend(False, False)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                await pilot.press("n")
                await pilot.pause()
                self.assertEqual(app.screen.wz.name, "family")
                # Select family -> model -> quant -> cards -> params via Enter on OptionList
                for expected in ("model", "quant", "cards", "params"):
                    await pilot.press("enter")
                    await pilot.pause(0.1)
                    self.assertEqual(app.screen.wz.name, expected)
                # Step back and forward again to confirm no DuplicateIds on back-navigation either
                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(app.screen.wz.name, "cards")
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(app.screen.wz.name, "params")

        self._run(body())

    def test_wizard_cards_step_c_cycles_through_every_card_set(self):
        """Regression: with a model running on xe0+xe1 (3 cards), the Cards step offered only the auto-picked
        pair (xe0+xe2). C on a multi-card row now walks it through every set of that many cards, so xe0+xe1
        and xe1+xe2 can be chosen too; the row label follows, and the key is unbound off the Cards step."""
        X = fake_backend(True, True, n_cards=3)
        pcis = [p for p, _ in X._intel_cards()]
        run = {"pid": 4242, "id": "xeway-q4-iq3", "port": 32124, "host": "0.0.0.0", "cards": pcis[:2],
               "since": time.time() - 3700, "log": "/tmp/server-q4.log", "config": "/nonexistent/xeway-q4-iq3.json"}
        X.snapshots = lambda: [{"running": run, "ready": True, "code": 200, "st": {
            "activity": {"requests": 11, "in_flight": 0},
            "machine": {"ram": {"used_gib": 55, "total_gib": 92}},
            "last_timings": {"prompt_n": 1103, "prompt_per_second": 1226.1,
                             "predicted_n": 916, "predicted_per_second": 87.3},
            "vision": {"available": True}}}]

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                e = X.variants("hy4")[0]
                app.open_wizard(e=e, t=X.hf_sizes(e)[0])
                await pilot.pause()
                screen = app.screen
                self.assertIsInstance(screen, WizardScreen)
                wz = screen.wz
                self.assertEqual(wz.name, "cards")
                self.assertEqual(wz.busy(), set(pcis[:2]))
                self.assertTrue(screen.check_action("cycle_cards", ()))

                def row_index(gpus, layout=None):
                    return next(i for i, o in enumerate(wz.card_options())
                                if o["gpus"] == gpus and (layout is None or o.get("layout") == layout))

                ol = screen.query_one("#wiz-opt-list", OptionList)
                ol.highlighted = row_index(2, "split")
                await pilot.pause()
                self.assertEqual(sorted(wz.f["cards"]), sorted([pcis[0], pcis[2]]))   # the old auto-pick

                seen = []
                for _ in range(4):
                    await pilot.press("c")
                    await pilot.pause()
                    seen.append(sorted(wz.f["cards"]))
                    ol = screen.query_one("#wiz-opt-list", OptionList)
                    label = str(ol.get_option_at_index(ol.highlighted).prompt)
                    self.assertIn(" + ".join(X.card_name(c) for c in wz.f["cards"]), label)
                self.assertEqual(seen[:3], [sorted([pcis[1], pcis[2]]), sorted([pcis[0], pcis[1]]),
                                            sorted([pcis[0], pcis[2]])])
                self.assertEqual(seen[3], seen[0])                       # wrapped around
                self.assertEqual(len({tuple(s) for s in seen[:3]}), 3)    # all three pairs reached
                self.assertEqual(wz.f["gpus"], 2)
                self.assertEqual(wz.f["layout"], "split")

                # C on a single-card row changes nothing.
                before = list(wz.f["cards"])
                ol = screen.query_one("#wiz-opt-list", OptionList)
                ol.highlighted = row_index(1)
                await pilot.pause()
                await pilot.press("c")
                await pilot.pause()
                self.assertEqual(wz.f["cards"], before)

                # Off the Cards step the key is not bound at all.
                wz.goto("params")
                await screen._render_all()
                await pilot.pause()
                self.assertFalse(screen.check_action("cycle_cards", ()))

        self._run(body())

    def test_wizard_vision_step_no_render_loop_and_video_rows_toggle(self):
        """Regression: the vision step used to re-render forever. Textual posts Select.Changed
        when a Select is mounted with an initial value, mount() is deferred past the _suppress
        guard, and the wf-vision handler re-rendered the body on every Changed — so the
        Pictures & video choice flashed in and out (~40 renders/second on step entry alone).
        The step must render once and stay stable, and picking a mode must toggle the video
        rows in place without re-rendering."""
        X = fake_backend(False, False)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                e = X.variants("qwen4")[0]  # vision-capable family
                t = X.hf_sizes(e)[0]
                app.open_wizard(e=e, t=t)
                await pilot.pause()
                screen = app.screen
                self.assertIsInstance(screen, WizardScreen)

                renders = {"n": 0}
                orig_render = screen._render_step_body

                async def counting_render():
                    renders["n"] += 1
                    await orig_render()

                screen._render_step_body = counting_render

                screen.wz.goto("vision")
                await screen._render_all()
                await pilot.pause()
                entry = renders["n"]
                # Entering the step and waiting must not keep re-rendering on its own.
                await pilot.pause(0.4)
                await pilot.pause(0.4)
                self.assertEqual(renders["n"], entry, "vision step re-rendered on its own")

                sel = screen.query_one("#wf-vision", Select)
                rows = screen.query_one("#wf-video-rows")
                self.assertFalse(rows.display)
                sel.value = "video"  # same reactive assignment a dropdown pick makes
                await pilot.pause()
                self.assertEqual(screen.wz.f["vision"], "video")
                self.assertTrue(rows.display)
                self.assertEqual(renders["n"], entry, "changing vision must not re-render the step")
                sel.value = "off"
                await pilot.pause()
                self.assertFalse(rows.display)
                self.assertEqual(renders["n"], entry)
                # Video sub-selects write through to the wizard state.
                screen.query_one("#wf-fps", Select).value = 2.0
                await pilot.pause()
                self.assertEqual(screen.wz.f["video"]["fps"], 2.0)

        self._run(body())

    def test_unified_wizard_edit_existing_model_and_help_modal(self):
        X = fake_backend(True, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 34)) as pilot:
                await pilot.pause()
                await pilot.press("?")
                await pilot.pause()
                self.assertIsInstance(app.screen, HelpModal)
                await pilot.press("escape")
                await pilot.pause()
                # Edit running server in unified wizard
                await pilot.press("e")
                await pilot.pause()
                self.assertIsInstance(app.screen, WizardScreen)
                self.assertEqual(app.screen.wz.name, "cards")
                # Verify step rail allows jumping to Review directly when editing existing model
                self.assertTrue(app.screen._can_jump_to(M.STEPS.index("review")))
                await pilot.press("ctrl+x")
                await pilot.pause()
                self.assertIsInstance(app.screen, ConfirmModal)
                await pilot.click("#btn-leave")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, WizardScreen)

        self._run(body())

    def test_job_banner_progress_bar_determinate_and_indeterminate(self):
        self.assertEqual(parse_progress_pct("downloading staged pack 64% (136.5/213.5 GB, 85 MB/s)"), 64.0)
        self.assertEqual(parse_progress_pct("verifying shared tensors.bin 87% (117.0/134.8 GB, 490 MB/s)"), 87.0)
        self.assertIsNone(parse_progress_pct("writing settings"))

        X = fake_backend(True, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 30)) as pilot:
                await pilot.pause()
                banner = app.query_one("#job-banner", JobBanner)
                banner.refresh_job("installing INT4", "verifying shared tensors.bin 62% (83.5/134.8 GB)", time.time() - 5)
                await pilot.pause()
                bar = banner.query_one("#job-bar")
                self.assertTrue(banner.has_class("active"))
                self.assertEqual(bar.total, 100)
                self.assertEqual(bar.progress, 62.0)
                # Indeterminate when no % is present
                banner.refresh_job("starting model", "loading takes a few minutes", time.time() - 10)
                await pilot.pause()
                self.assertIsNone(bar.total)

        self._run(body())

    def test_self_update_and_format_detail_without_repo(self):
        X = fake_backend(True, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                await pilot.press("U")
                await pilot.pause(0.2)
                app._tick_ui()
                self.assertTrue(any("up to date" in m for _, m in app.jobs.log))
                # Format detail on entry with no repo key
                e_local = {"family": "local-x", "group": "qwen4", "title": "Local Pack", "arch": "qwen",
                           "max_ctx": 131072}
                out = format_model_detail(app, ("qwen4", "Qwen4-35B-A3B", "desc"), e_local, None)
                self.assertIn("local artifact", out)

        self._run(body())

    def test_start_failure_surfaces_reason_in_toast_and_wizard(self):
        """Regression: fast X.start() failure (e.g. launch_gap) must surface its exact reason, not clobber the toast."""
        X = fake_backend(False, True)
        reason = "cannot start xeway-q4-iq3: /opt/xeway/release/xeway-2.0.0/.venv/bin/python is missing"

        def fail_start(m, allow=(), say=print):
            say(f"! {reason}")
            return False

        X.start = fail_start

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 32)) as pilot:
                await pilot.pause()
                m = app.model_by_id("xeway-q4-iq3")
                app.do_start(m, [])
                await pilot.pause(0.4)
                app._tick_ui()
                msg, style, _at = app.jobs.toast
                self.assertEqual(style, "bad")
                self.assertIn(".venv/bin/python is missing", msg)
                # Wizard Finish start failure must also keep the reason in the error toast
                app.open_wizard(model=m)
                await pilot.pause()
                self.assertIsInstance(app.screen, WizardScreen)
                app.screen.wz.f["save"] = False
                app.screen.wz.f["start"] = True
                app.finish_wizard(app.screen)
                await pilot.pause(0.4)
                app._tick_ui()
                msg2, style2, _at2 = app.jobs.toast
                self.assertEqual(style2, "bad")
                self.assertIn(".venv/bin/python is missing", msg2)

        self._run(body())

    def test_nemochonk_kv_choices_live_fit_and_reset(self):
        X = fake_backend(False, True)
        nc_fam = {"family": "nemochonk-autoround-native", "group": "nemochonk", "author": "XeWay Native",
                  "title": "NemoChonk Nano 95B-A7B", "arch": "nemochonk", "kind": "native",
                  "kv_token": 11520, "scores_token": 2048, "seq_gib": 0.118, "fixed_gib": 5.8, "layers": 40,
                  "max_ctx": 262144, "vision": True}
        nc_cfg = {"exe": "/r/engine/strata",
                  "args": ["--native", "/m/nc", "--max-context", "131072", "--kv", "int8"],
                  "xeway": {"family": "nemochonk-autoround-native", "port": 32125, "network": False}}
        nc_model = {"id": "xeway-nemochonk-autoround-native", "path": "/nonexistent/nc.json",
                    "cfg": nc_cfg, "error": None}
        X.family_of = lambda m: nc_fam if m.get("cfg") is nc_cfg else None
        X.model_need = lambda m: {"family": nc_fam, "resident": 50 * GiB, "conv_cache": 0, "kv_token": 11520, "reserve": 0}
        X.kv_token_for = lambda e, kv: (7056 if kv == "int8" else 11520) if (e or {}).get("arch") == "nemochonk" else 11400
        has_flag = {"ok": True}
        X.kv_types_for = lambda e, cfg=None: (
            (("int8", "fp16"), "") if has_flag["ok"] else ((), "NemoChonk's --kv int8 needs a release with nemochonk-kv-int8")
        )
        X.arg_of = lambda cfg, flag: (
            cfg["args"][cfg["args"].index(flag) + 1] if flag in cfg.get("args", [])[:-1] else None
        )

        wz = M.Wizard(X, M.Catalog(X), X.host_memory(), X._intel_cards(), [], model=nc_model)
        self.assertEqual(wz.kv_choices(), [None, "int8", "fp16"])
        self.assertEqual(wz.f["kv"], "int8")
        self.assertEqual(wz.need()["kv_token"], 7056)

        # Resetting dropdown to "as configured" (None) updates live kv_token to 11520 and emits kv="default"
        wz.f["kv"] = None
        self.assertEqual(wz.need()["kv_token"], 11520)
        self.assertEqual(wz.settings(for_preset=False)["kv"], "default")
        self.assertNotIn("kv", wz.settings(for_preset=True))

        # Old release without nemochonk-kv-int8 hides dropdown and explains why
        has_flag["ok"] = False
        choices, why = wz.kv_modes()
        self.assertEqual(choices, [None])
        self.assertIn("nemochonk-kv-int8", why)

    def test_custom_context_and_concurrency_tab_in_wizard(self):
        from textual.widgets import Input, TabbedContent

        self.assertEqual(M.parse_context_input("48k"), 49152)
        self.assertEqual(M.parse_context_input("96K"), 98304)
        self.assertEqual(M.parse_context_input("1m"), 1048576)
        self.assertEqual(M.parse_context_input("200,000"), 200000)
        self.assertIsNone(M.parse_context_input("abc"))
        self.assertIsNone(M.parse_context_input("-1"))
        self.assertEqual(M.parse_concurrency_input("5"), 5)
        self.assertIsNone(M.parse_concurrency_input("0"))
        self.assertIsNone(M.parse_concurrency_input("2.5"))

        X = fake_backend(False, True)

        async def body():
            app = A.XeWayApp(X, Glyphs(True), start_live=False)
            app.live.poll()
            async with app.run_test(size=(120, 36)) as pilot:
                await pilot.pause()
                m = app.model_by_id("xeway-q4-iq3")
                app.open_wizard(model=m)
                await pilot.pause()
                scr = app.screen
                self.assertIsInstance(scr, WizardScreen)
                scr.wz.goto("params")
                await scr._render_all()
                await pilot.pause()

                tabs = scr.query_one("#wf-sizing-tabs", TabbedContent)
                self.assertEqual(tabs.active, "tab-sizing-presets")

                # Switch to Custom tab and enter custom context (48k) and concurrency (3)
                tabs.active = "tab-sizing-custom"
                await pilot.pause()
                ctx_in = scr.query_one("#wf-ctx-custom", Input)
                par_in = scr.query_one("#wf-par-custom", Input)
                ctx_in.value = "48k"
                par_in.value = "3"
                await pilot.pause()
                self.assertEqual(scr.wz.f["ctx"], 49152)
                self.assertEqual(scr.wz.f["par"], 3)
                self.assertEqual(scr._custom_ctx_err, "")
                self.assertEqual(scr._custom_par_err, "")

                # Invalid custom value blocks advancing past Parameters
                ctx_in.value = "100"
                await pilot.pause()
                self.assertTrue(scr._custom_ctx_err)
                await scr._advance()
                await pilot.pause()
                self.assertEqual(scr.wz.name, "params")

                # Valid custom value lets wizard advance and preserves custom values in settings
                ctx_in.value = "96k"
                await pilot.pause()
                self.assertEqual(scr.wz.f["ctx"], 98304)
                await scr._advance()
                await pilot.pause()
                self.assertNotEqual(scr.wz.name, "params")
                self.assertEqual(scr.wz.settings()["context"], 98304)
                self.assertEqual(scr.wz.settings()["concurrency"], 3)

        self._run(body())

    def test_preinstall_vision_skipped_when_release_lacks_feature(self):
        X = fake_backend(False, True)
        hy_fam = {"family": "hy41flash-unbound", "group": "hy41flash", "author": "nokeep labs",
                  "title": "Hy4.1-Flash Unbound", "arch": "hy_v4_flash", "vision": True, "max_ctx": 1048576}
        X.release_for = lambda e: Path("/fake/rel")
        X.release_lists = lambda rel, feat: feat != "hy4flash-vision"
        wz = M.Wizard(X, M.Catalog(X), X.host_memory(), X._intel_cards(), [])
        wz.e = hy_fam
        wz.m = None
        self.assertIn("hy4flash-vision", wz.skipped("vision"))
        X.release_lists = lambda rel, feat: True
        self.assertEqual(wz.skipped("vision"), "")


if __name__ == "__main__":
    unittest.main()
