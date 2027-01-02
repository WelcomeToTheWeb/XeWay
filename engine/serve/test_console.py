# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The web console: its read-only data (serve/console_view.py), its addresses, and the page itself (serve/web)."""
from __future__ import annotations

import http.client
import json
import os
import re
import struct
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import console_view as C  # noqa: E402
from serve.server import ChatTemplate, MockEngine, Service, serve  # noqa: E402
from serve.test_server import ByteTokenizer  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
START = """xestrata generate: profile /p/x.bin: 8 ranked pairs, built for 8 slots
xestrata generate: expert cache 2 slots, 1.00 GiB of VRAM; policy is
xestrata generate: layer split: CUDA1 runs layers 1-1, expert cache 1 slots (0.50 GiB), 1 of its 4 profiled pairs
xestrata generate: resident CPU experts: 1.00 GiB, 3 experts
"""


def profile(layers: int, experts: int, ranked, heat=None) -> bytes:
    head = b"STRP" + struct.pack("<IIIII", 1, layers, experts, len(ranked), len(ranked))
    pairs = b"".join(struct.pack("<HH", *p) for p in ranked)
    if heat is None:
        return head + pairs                       # the short form the original reader accepted
    table = [-1] * (layers * experts)
    for rank, (layer, expert) in enumerate(ranked):
        table[layer * experts + expert] = rank
    return (head + pairs + struct.pack("<" + "i" * len(table), *table) + b"FREQ"
            + struct.pack("<" + "I" * len(heat), *heat))


class Placement(unittest.TestCase):
    RANKED = [(0, 0), (1, 3), (0, 1), (1, 0), (0, 2), (1, 1), (0, 3), (1, 2)]

    def view(self, start=START, ranked=None, args=True, heat=None):
        with tempfile.TemporaryDirectory() as d:
            log, prof = Path(d) / "e.log", Path(d) / "p.bin"
            log.write_text("expert cache 99 slots, of an earlier start\n" + start, encoding="utf-8")
            prof.write_bytes(profile(2, 4, self.RANKED if ranked is None else ranked, heat))
            return C.Experts().get(str(log), log.read_text().index("\n") + 1,
                                   ["--expert-profile", str(prof)] if args else [])

    def test_each_card_holds_the_first_of_its_own_layers(self):
        v = self.view()
        self.assertEqual([c["held"] for c in v["cards"]], [2, 1])
        self.assertEqual((v["ram"], v["disk"], v["total"]), (3, 2, 8))
        self.assertEqual(v["by_layer"], [[2, 0, 1, 1], [0, 1, 2, 1]])

    def test_every_expert_is_counted_once(self):
        v = self.view(ranked=self.RANKED[:5])             # the ranking leaves three out: on disk
        self.assertEqual([sum(r) for r in v["by_layer"]], [4, 4])
        self.assertEqual(sum(c["held"] for c in v["cards"]) + v["ram"] + v["disk"], 8)

    def test_frequency_counts_and_locations_reach_the_page(self):
        v = self.view(heat=list(range(8)))
        self.assertEqual(v["usage"], "counts")
        self.assertEqual(v["units"][0], [0, 0, 0, 0, 0])       # zero uses is data, not a missing value
        self.assertEqual(v["units"][1], [1, 3, 1, 1, 7])
        self.assertEqual(v["units"][3], [1, 0, 2, 3, 4])       # len(cards) = RAM
        self.assertEqual(v["units"][-1], [1, 2, 3, 7, 6])      # len(cards) + 1 = disk

    def test_a_newer_live_sidecar_supersedes_the_profile_until_a_newer_save(self):
        with tempfile.TemporaryDirectory() as d:
            log, prof, live = Path(d) / "e.log", Path(d) / "p.bin", Path(d) / "p.bin.live"
            log.write_text("expert cache 99 slots, of an earlier start\n" + START, encoding="utf-8")
            prof.write_bytes(profile(2, 4, self.RANKED, list(range(8))))
            args = ["--expert-profile-save", str(prof)]
            start = log.read_text().index("\n") + 1
            experts = C.Experts()
            base = experts.get(str(log), start, args)
            self.assertEqual((base["units"][0][4], base["live_at"]), (0, None))
            base_at = prof.stat().st_mtime
            live.write_bytes(b"FREQ" + struct.pack("<8I", *range(100, 108)))
            os.utime(live, (base_at + 10, base_at + 10))
            current = experts.get(str(log), start, args)
            self.assertEqual([current["units"][0][4], current["units"][1][4]], [100, 107])
            self.assertEqual(current["live_at"], live.stat().st_mtime)
            live.write_bytes(b"FREQ" + struct.pack("<8I", *range(200, 208)))
            os.utime(live, (base_at + 20, base_at + 20))
            current = experts.get(str(log), start, args)
            self.assertEqual(current["units"][0][4], 200)
            prof.write_bytes(profile(2, 4, self.RANKED, [10] * 8))
            os.utime(prof, (base_at + 30, base_at + 30))
            current = experts.get(str(log), start, args)
            self.assertEqual((current["units"][0][4], current["live_at"]), (10, None))
            live.write_bytes(b"FREQ\\0")
            os.utime(live, (base_at + 40, base_at + 40))
            current = experts.get(str(log), start, args)
            self.assertEqual((current["units"][0][4], current["live_at"]), (10, None))

    def test_the_live_sidecar_uses_the_save_path_before_the_first_save(self):
        with tempfile.TemporaryDirectory() as d:
            log, initial, save = Path(d) / "e.log", Path(d) / "initial.bin", Path(d) / "save.bin"
            log.write_text("expert cache 99 slots, of an earlier start\n" + START, encoding="utf-8")
            initial.write_bytes(profile(2, 4, self.RANKED, list(range(8))))
            live = Path(str(save) + ".live")
            live.write_bytes(b"FREQ" + struct.pack("<8I", *range(100, 108)))
            base_at = initial.stat().st_mtime
            os.utime(live, (base_at + 10, base_at + 10))
            args = ["--expert-profile", str(initial), "--expert-profile-save", str(save)]
            start = log.read_text().index("\n") + 1
            current = C.Experts().get(str(log), start, args)
            self.assertFalse(save.exists())
            self.assertEqual(current["units"][0][4], 100)
            self.assertEqual(current["live_at"], live.stat().st_mtime)

    def test_rank_is_the_fallback_without_a_frequency_trailer(self):
        v = self.view()
        self.assertEqual(v["usage"], "rank")
        self.assertEqual(v["units"][0], [0, 0, 0, 0, None])
        self.assertTrue(all(u[4] is None for u in v["units"]))

    def test_a_short_frequency_trailer_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.bin"
            p.write_bytes(profile(2, 4, self.RANKED, list(range(8)))[:-2])
            self.assertIsNone(C.read_ranking(str(p), True))

    def test_without_a_ranking_the_sums_alone(self):
        v = self.view(args=False)
        self.assertIsNone(v["by_layer"])
        self.assertEqual(([c["held"] for c in v["cards"]], v["ram"], v["disk"]), ([2, 1], 3, 2))

    def test_tensor_cards_mirror_every_expert_without_double_counting(self):
        start = ("expert cache 8 slots\ntensor parallel: CUDA1 holds all 8 experts of its half (1 GiB)\n"
                 "resident CPU experts: 1.17 GiB, 5 experts\n")
        v = self.view(start, heat=list(range(8)))
        self.assertEqual([c["held"] for c in v["cards"]], [8, 8])
        self.assertEqual((v["ram"], v["disk"], v["total"], v["tensor"]), (0, 0, 8, True))
        self.assertEqual(v["by_layer"], [[4, 4, 0, 0], [4, 4, 0, 0]])
        self.assertEqual(len(v["units"]), 8)
        self.assertTrue(all(u[2] is None for u in v["units"]))
        self.assertEqual(v["units"][0], [0, 0, None, 0, 0])

    def test_tensor_ram_and_disk_are_counted_once(self):
        start = ("expert cache 3 slots\ntensor parallel: CUDA1 holds all 3 experts of its half (1 GiB)\n"
                 "resident CPU experts: 0.50 GiB, 2 experts\n")
        v = self.view(start, ranked=self.RANKED[:5])
        self.assertEqual([c["held"] for c in v["cards"]], [3, 3])
        self.assertEqual((v["ram"], v["disk"], v["total"]), (2, 3, 8))
        self.assertEqual(v["by_layer"], [[2, 2, 1, 1], [1, 1, 1, 2]])
        self.assertEqual([u[2] for u in v["units"]], [None, None, None, 2, 2])

    def test_tensor_without_a_ranking_counts_vram_once(self):
        start = ("profile /p/x.bin: 8 ranked pairs, built for 8 slots\n"
                 "expert cache 8 slots\ntensor parallel: CUDA1 holds all 8 experts of its half (1 GiB)\n"
                 "resident CPU experts: 1.17 GiB, 5 experts\n")
        v = self.view(start, args=False)
        self.assertEqual([c["held"] for c in v["cards"]], [8, 8])
        self.assertEqual((v["ram"], v["disk"], v["total"]), (0, 0, 8))
        self.assertIsNone(v["by_layer"])

    def test_an_engine_without_an_expert_cache(self):
        self.assertEqual(self.view("ready\n"), {"known": False})
        self.assertEqual(C.Experts().get(None, None, None), {"known": False})

    def test_layers_loaded_whole_are_all_on_their_cards(self):
        start = ("nemochonk: layer 0 loaded on GPU 0 (0.94 GiB there so far)\n"
                 "nemochonk: layer 1 loaded on GPU 0 (2.50 GiB there so far)\n"
                 "nemochonk: layer 2 loaded on GPU 1 (0.87 GiB there so far)\n")
        v = self.view(start + "xestrata (nemochonk): warm-up window 2.07 s\n")
        self.assertTrue(v["known"] and v["whole"])
        self.assertEqual((v["layers"], v["ram"], v["disk"]), (3, 0, 0))
        self.assertEqual((v["usage"], v["units"]), ("none", []))
        self.assertEqual(v["cards"], [{"first": 0, "last": 1, "gib": 2.5}, {"first": 2, "last": 2, "gib": 0.87}])

    def test_a_whole_layer_moe_model_shows_its_experts_from_the_live_sidecar(self):
        start = ("nemochonk: layer 0 loaded on GPU 0 (0.94 GiB there so far), 4 experts (moe 0)\n"
                 "nemochonk: layer 1 loaded on GPU 0 (2.50 GiB there so far)\n"
                 "nemochonk: layer 2 loaded on GPU 1 (0.87 GiB there so far), 4 experts (moe 1)\n"
                 "xestrata (nemochonk): warm-up window 2.07 s\n")
        with tempfile.TemporaryDirectory() as d:
            log, save = Path(d) / "e.log", Path(d) / "p.bin"
            log.write_text(start, encoding="utf-8")
            live = Path(str(save) + ".usage")
            live.write_bytes(b"FREQ" + struct.pack("<12I", *range(100, 112)))   # the two routed rows, then the MTP's
            v = C.Experts().get(str(log), 0, ["--expert-usage", str(live)])
        self.assertTrue(v["known"] and v["whole"])
        self.assertEqual((v["usage"], v["experts"], v["total"], v["layers"]), ("counts", 4, 8, 3))
        self.assertEqual(v["cards"], [{"first": 0, "last": 1, "gib": 2.5}, {"first": 2, "last": 2, "gib": 0.87}])
        self.assertEqual(v["units"][0], [0, 0, 0, 0, 100])
        self.assertEqual(v["units"][3], [0, 3, 0, 3, 103])
        self.assertEqual(v["units"][4], [2, 0, 1, 4, 104])                    # layer 2's first expert, on card 1
        self.assertEqual(len(v["units"]), 8)
        self.assertNotIn("routed", v)

    def test_the_sidecar_is_expert_usage_s_path_or_the_profile_save_s_live(self):
        self.assertEqual(C.usage_sidecar(["--expert-usage", "/x/u"]), "/x/u")
        self.assertEqual(C.usage_sidecar(["--expert-profile-save", "/x/p"]), "/x/p.live")
        self.assertEqual(C.usage_sidecar(["--expert-profile-save", "/x/p", "--expert-usage", "/x/u"]), "/x/u")
        self.assertIsNone(C.usage_sidecar([]))
        self.assertIsNone(C.usage_sidecar(None))

    def test_a_whole_layer_model_without_a_sidecar_keeps_its_layer_grid(self):
        start = ("nemochonk: layer 0 loaded on GPU 0 (0.94 GiB there so far), 4 experts (moe 0)\n"
                 "xestrata (nemochonk): warm-up window 2.07 s\n")
        v = self.view(start)                                                   # a profile, but no host of the live file
        self.assertEqual((v["usage"], v["units"]), ("none", []))
        self.assertEqual(v["total"], 4)                                        # the placement still names its experts

    def test_the_tensor_layout_names_every_card_it_runs_on(self):
        from serve import xpu_stats
        cards = ["0000:03:00.0", "0000:07:00.0", "0000:0b:00.0"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(xpu_stats, "integrated", lambda p: False):
            cfg = Path(d) / "c.json"
            cfg.write_text(json.dumps({"exe": "/r/engine/xestrata-engine-tp2", "args": [],
                                       "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"}}), encoding="utf-8")
            roles = xpu_stats.layer_roles(str(cfg), None, cards)
        self.assertEqual({p: r["layers"] for p, r in roles.items()}, {cards[0]: "half", cards[1]: "half"})

    def test_auto_layer_split_maps_multi_card_ordinal_stages(self):
        from serve import xpu_stats
        cards = ["0000:03:00.0", "0000:07:00.0", "0000:0d:00.0"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(xpu_stats, "integrated", lambda p: False):
            cfg = Path(d) / "c.json"
            cfg.write_text(json.dumps({
                "exe": "/r/engine/strata",
                "args": ["--layer-split", "auto", "--split-device", "1,2"],
                "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1,2"},
            }), encoding="utf-8")
            roles = xpu_stats.layer_roles(str(cfg), None, cards)
        self.assertEqual({p: (r["layers"], r["stage"]) for p, r in roles.items()},
                         {cards[0]: ("auto", 0), cards[1]: ("auto", 1), cards[2]: ("auto", 2)})

    def test_plain_tiered_moe_multi_card_and_live_usage(self):
        start = (
            "xestrata plain: the experts outside the VRAM tier in RAM: 19.50 GiB (6 experts, pinned)\n"
            "xestrata plain: 2 MoE layers x 4 experts, 4 VRAM slots (2 a layer, 1.00 GiB), 8 CPU workers, 2000 MiB free before the tier\n"
            "xestrata plain: 1 MoE layers x 4 experts, 4 VRAM slots (4 a layer, 1.00 GiB), 8 CPU workers, 2000 MiB free before the tier\n"
            "xestrata plain: 1 MoE layers x 4 experts, 4 VRAM slots (4 a layer, 1.00 GiB), 8 CPU workers, 2000 MiB free before the tier\n"
            "xestrata plain: a layer split: Arc Pro B70 blocks 0..2, Arc Pro B70 blocks 3..3, Arc Pro B70 blocks 4..4\n"
        )
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "e.log"
            live = Path(d) / "u.freq"
            log.write_text(start, encoding="utf-8")
            live.write_bytes(b"FREQ" + struct.pack("<16I", *range(10, 26)))
            v = C.Experts().get(str(log), 0, ["--expert-usage", str(live)])
        self.assertTrue(v["known"])
        self.assertEqual((v["layers"], v["experts"], v["total"]), (4, 4, 16))
        self.assertEqual([c["held"] for c in v["cards"]], [4, 4, 4])
        self.assertEqual((v["ram"], v["disk"], v["usage"]), (4, 0, "counts"))
        self.assertEqual(len(v["units"]), 16)
        self.assertEqual(v["units"][0][4], 10)

    def test_plain_tiered_moe_single_card_without_usage_file(self):
        start = (
            "xestrata plain: 4 MoE layers x 4 experts, 8 VRAM slots (2 a layer, 2.00 GiB), 8 CPU workers, 4000 MiB free before the tier\n"
            "xestrata aux cpus: threads\n"
        )
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "e.log"
            log.write_text(start, encoding="utf-8")
            v = C.Experts().get(str(log), 0, [])
        self.assertTrue(v["known"])
        self.assertEqual((v["layers"], v["experts"], v["total"]), (4, 4, 16))
        self.assertEqual([c["held"] for c in v["cards"]], [8])
        self.assertEqual((v["ram"], v["disk"], v["usage"]), (0, 8, "none"))

    def test_a_damaged_ranking_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.bin"
            good = profile(2, 4, self.RANKED)
            for bad in (b"", good[:10], good[:-2], b"XXXX" + good[4:], profile(2, 4, [(2, 0)]), profile(0, 4, [])):
                p.write_bytes(bad)
                self.assertIsNone(C.read_ranking(str(p)))


class LogTail(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.log = Path(self.dir.name) / "e.log"

    def test_only_whole_lines_of_this_start_and_then_the_new_ones(self):
        self.log.write_text("earlier start\none\ntwo\nthr", encoding="utf-8")
        t = C.log_tail(str(self.log), 14)
        self.assertEqual([x["text"] for x in t["lines"]], ["one", "two"])
        with open(self.log, "a", encoding="utf-8") as f:
            f.write("ee failed\n")
        t = C.log_tail(str(self.log), 14, t["next"])
        self.assertEqual(t["lines"], [{"level": "error", "text": "three failed"}])
        self.assertEqual(C.log_tail(str(self.log), 14, t["next"])["lines"], [])
        # an earlier start's lines are not given out, nor is a place past the end
        self.assertEqual(C.log_tail(str(self.log), 14, 0)["lines"][0]["text"], "one")
        self.assertEqual(C.log_tail(str(self.log), 14, 10 ** 9)["lines"][0]["text"], "one")

    def test_a_long_log_gives_its_end(self):
        self.log.write_text("".join(f"line {i} {'x' * 100}\n" for i in range(9000)), encoding="utf-8")
        t = C.log_tail(str(self.log), 0)
        self.assertTrue(t["skipped"])
        self.assertEqual(len(t["lines"]), C.MAX_LINES)
        self.assertTrue(t["lines"][-1]["text"].startswith("line 8999 "))
        self.assertEqual(t["next"], self.log.stat().st_size)

    def test_the_home_folder_is_not_shown(self):
        self.assertEqual(C.private(f"read {os.path.expanduser('~')}/models/a.gguf"), "read ~/models/a.gguf")

    def test_no_log(self):
        self.assertEqual(C.log_tail(None, None)["lines"], [])
        self.assertEqual(C.log_tail(str(self.log), 0)["lines"], [])


class Addresses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "Hi.", max_context=4096), tok,
                          ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        try:
            c.request("GET", path)
            r = c.getresponse()
            return r.status, r.headers, r.read()
        finally:
            c.close()

    def test_the_page_runs_its_own_files_only(self):
        code, headers, _ = self.get("/")
        self.assertEqual(code, 200)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn("unsafe", headers["Content-Security-Policy"])

    def test_the_banner_asset_is_served(self):
        code, headers, body = self.get("/web/xeway-banner.jpg")
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_the_old_pages_lead_to_their_tabs(self):
        self.addCleanup(setattr, self.svc, "api_monitor", self.svc.api_monitor)
        self.svc.api_monitor = False                           # no request records: no address for them either
        self.assertEqual(self.get("/api-monitor")[0], 404)
        self.svc.api_monitor = True
        for path, to in (("/dashboard", "./#hardware"), ("/api-monitor", "./#requests")):
            code, headers, _ = self.get(path)
            self.assertEqual((code, headers["Location"]), (302, to))

    def test_the_data_asks_for_the_key(self):
        for path in ("/api/log", "/api/experts"):
            self.assertEqual(self.get(path)[0], 200, path)
        self.assertEqual(json.loads(self.get("/api/log?after=x")[2])["lines"], [])
        old, self.svc.api_key = self.svc.api_key, "secret"
        try:
            for path in ("/api/log", "/api/experts"):
                self.assertEqual(self.get(path)[0], 401, path)
        finally:
            self.svc.api_key = old


class Page(unittest.TestCase):
    JS = (WEB / "console.js").read_text(encoding="utf-8")
    HTML = (WEB / "index.html").read_text(encoding="utf-8")
    CSS = (WEB / "console.css").read_text(encoding="utf-8")

    def test_it_only_reads(self):
        for word in ("method:", "POST", "PUT", "DELETE", "XMLHttpRequest", "sendBeacon"):
            self.assertNotIn(word, self.JS)

    def test_text_of_callers_is_never_markup(self):
        for word in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            self.assertNotIn(word, self.JS)

    def test_every_element_the_script_names_is_on_the_page(self):
        ids = set(re.findall(r'\bid="([\w-]+)"', self.HTML))
        self.assertEqual(set(re.findall(r'(?:\$|text|drawChart)\("([\w-]+)"[,)]', self.JS)) - ids, set())
        tabs = re.search(r"const TABS = \[([^\]]*)\]", self.JS).group(1)
        for t in re.findall(r'"(\w+)"', tabs):
            self.assertLessEqual({f"t-{t}", f"p-{t}"}, ids)

    def test_expert_usage_polls_every_second(self):
        poll = re.search(r"^every\(1000, async \(\) => \{(.*?)\n\}\);", self.JS, re.S | re.M).group(1)
        self.assertIn('S.experts = await get("api/experts");', poll)
        self.assertIn("S.expertFlashes = expertUsageDeltas(before, S.experts);", poll)
        self.assertIn('document.querySelectorAll(".expert-group.in-use")', poll)

    def test_the_catalogs_are_complete(self):
        r = subprocess.run([sys.executable, str(WEB.parents[1] / "tools" / "web_i18n.py")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_a_speed_without_figures_is_not_a_zero(self):
        line = next(x for x in self.JS.splitlines() if x.startswith("const mean = "))
        calls = "[mean(100, 2000), mean(0, 2000), mean(5, 0), mean(undefined, 1)]"
        out = subprocess.run(["node", "-e", f"{line}console.log(JSON.stringify({calls}))"],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), [50, None, None, None])

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_expert_heat_brightens_with_use_and_keeps_zero_visible(self):
        heat = re.search(r"const expertHeat = .*?;", self.JS, re.S).group(0)
        rest = re.search(r"const restingHeat = .*?\n\};", self.JS, re.S).group(0)
        burst = re.search(r"const liveBurst = .*?\n\};", self.JS, re.S).group(0)
        script = "\n".join((heat, rest, burst, """
const h = [[null, null, 0, 8], [null, null, 7, 8], [0, 100, 0, 8], [25, 100, 0, 8], [50, 100, 0, 8], [100, 100, 0, 8]].map((a) => expertHeat(...a));
const r = [restingHeat(10, 10, 100), restingHeat(55, 10, 100), restingHeat(100, 10, 100)];
const b = [liveBurst(0, 0, 100), liveBurst(50, 50, 200), liveBurst(125, 50, 200), liveBurst(200, 50, 200)];
console.log(JSON.stringify({h, r, b}));
"""))
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        got = json.loads(out)
        best_rank, last_rank, zero, quarter, half, peak = got["h"]
        self.assertEqual((best_rank, zero, peak), (1, 0.04, 1))
        self.assertAlmostEqual(last_rank, 0.04, places=6)
        # steep contrast curve: low/mid cumulative use stays dim so live peak bursts stand out dramatically
        self.assertLess(zero, quarter)
        self.assertLess(quarter, 0.12)
        self.assertLess(half, 0.30)
        self.assertLess(half, peak)
        # resting baseline fades out to a low ceiling (0.04..0.28)
        self.assertAlmostEqual(got["r"][0], 0.04, places=6)
        self.assertLess(got["r"][1], 0.12)
        self.assertAlmostEqual(got["r"][2], 0.28, places=6)
        # live burst subtracts background floor and peaks sharply at 1.0
        self.assertEqual(got["b"][0], 0)
        self.assertEqual(got["b"][1], 0)
        self.assertLess(got["b"][2], 0.35)
        self.assertAlmostEqual(got["b"][3], 1.0, places=6)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_only_new_expert_use_counts_towards_a_flash(self):
        key = re.search(r"const expertKey = .*?;", self.JS).group(0)
        deltas = re.search(r"const expertUsageDeltas = .*?\n\};", self.JS, re.S).group(0)
        cut = re.search(r"const flashCut = .*?\n\};", self.JS, re.S).group(0)
        lines = [next(x for x in self.JS.splitlines() if x.startswith(f"const {name} = "))
                 for name in ("groupUse", "groupFlash")]
        script = "\n".join((key, deltas, cut, *lines, """
const sample = (a, b, c) => ({usage:"counts", units:[[0,0,null,0,a],[0,1,null,1,b],[0,2,null,2,c]]});
const before = sample(10,20,30), after = sample(10,25,32);
const reset = sample(0,0,0), restarted = sample(0,4,0), changed = expertUsageDeltas(before, after);
console.log(JSON.stringify([
  [...expertUsageDeltas(null, after)], [...expertUsageDeltas(before, before)], [...changed],
  [...expertUsageDeltas(after, reset)], [...expertUsageDeltas(reset, restarted)],
  [...expertUsageDeltas({usage:"rank", units:before.units}, after)],
  groupUse(after.units.slice(0, 2), changed), groupUse(after.units.slice(2), changed),
  flashCut([0, 0, 9, 9, 30, 60, 75, 2], 75), flashCut([...Array(18).fill(0), 60, 75], 75),
  flashCut([0, 0, 1, 1], 1), flashCut([0, 0, 0, 0], 0), flashCut([...Array(14).fill(2), 80, 50], 80),
  groupFlash(75, 75, 60), groupFlash(60, 75, 60), groupFlash(59, 75, 60),
]));
"""))
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), [[], [], [["0:1", 5], ["0:2", 2]], [], [["0:1", 4]], [],
                                          5, 2, 60, 60, 1, None, 50, 1, 0.8, 0])

    def test_expert_grids_do_not_scroll_and_groups_use_columns(self):
        grid = re.search(r"\.die \.expert-grid\{([^}]*)\}", self.CSS).group(1)
        self.assertIn("overflow:visible", grid)
        self.assertNotIn("max-height", grid)
        die = re.search(r"\.die:has\(\.expert-grid\)\{([^}]*)\}", self.CSS).group(1)
        self.assertIn("height:auto", die)
        self.assertIn("min-height:", die)
        groups = re.search(r"\.die \.expert-groups\{([^}]*)\}", self.CSS).group(1)
        self.assertIn("grid-auto-flow:column", groups)
        self.assertIn("minmax(0,1fr)", groups)

    def test_the_layer_grid_fills_full_height_without_holes(self):
        layer = re.search(r"\.die \.layer-grid\{([^}]*)\}", self.CSS).group(1)
        self.assertIn("grid-template-rows:1fr", layer)
        self.assertIn("grid-auto-flow:column", layer)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_the_row_count_is_always_five(self):
        line = next(x for x in self.JS.splitlines() if x.startswith("const groupRows = "))
        out = subprocess.run(["node", "-e",
                              f"{line}console.log(JSON.stringify([0,1,3,5,7].map((n)=>groupRows(Array(n)))))"],
                             capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), [5, 5, 5, 5, 5])

    def test_a_routed_whole_layer_model_gets_the_expert_grid(self):
        die = re.search(r"function die\(i\) \{(.*?)\n\}", self.JS, re.S).group(1)
        self.assertIn("const units = x.units?.length ? unitsOnCard(x, i) : null;", die)
        self.assertIn("if (x.whole && !units)", die)

    def test_an_unused_expert_group_sits_on_a_muted_grey_of_each_theme(self):
        light = re.search(r":root\{([^}]*)\}", self.CSS).group(1)
        dark = re.search(r'\[data-theme="dark"\]\{([^}]*)\}', self.CSS).group(1)
        mute = re.compile(r"--expert-muted:#([0-9a-f]{6})")
        a, b = mute.search(light).group(1), mute.search(dark).group(1)
        self.assertNotEqual(a, b)                       # each theme picks its own cold end
        for hexed in (a, b):
            rgb = [int(hexed[i:i + 2], 16) for i in (0, 2, 4)]
            self.assertLess(max(rgb) - min(rgb), 64)    # a grey, not a second blue
        group = re.search(r"\.die \.expert-group\{([^}]*)\}", self.CSS).group(1)
        self.assertNotIn("opacity", group)              # cold cells keep their own colour, not the card's
        flash = re.search(r"@keyframes expert-use\{(.*?)\}\}", self.CSS, re.S).group(1)
        self.assertNotIn("opacity", flash)              # settling must not dim a cell below its own mix

    def test_new_use_flashes_and_reduced_motion_uses_a_static_highlight(self):
        self.assertIn("min-width:0;background:color-mix(in oklab,var(--vram) calc(var(--heat,1)*100%),"
                      "var(--expert-muted))", self.CSS)
        self.assertIn(
            ".die .expert-group.in-use{position:relative;z-index:1;animation:expert-use "
            "calc(.55s + .55s * var(--flash,1)) ease-out}", self.CSS)
        self.assertIn("@keyframes expert-use{0%{filter:brightness(calc(1.25 + .75 * var(--flash,1)))", self.CSS)
        self.assertIn("100%{filter:brightness(1);", self.CSS)
        reduced = self.CSS.split("@media (prefers-reduced-motion:reduce){", 1)[1]
        self.assertIn(".die .expert-group.in-use{animation:none;"
                      "filter:brightness(calc(1.15 + .5 * var(--flash,1)))", reduced)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_expert_groups_fit_five_rows(self):
        lines = [next(x for x in self.JS.splitlines() if x.startswith(f"const {name} = "))
                 for name in ("groupUnits", "groupRows")]
        calls = ("[0,1,5,21,161,4096,6751,10240,20000].map((n) => {"
                 "const groups = groupUnits(Array.from({length:n},(_,k)=>k));"
                 "const rows = groupRows(groups);"
                 "const total = groups.reduce((s,g)=>s+g.length,0);"
                 "return [groups.length,rows,rows?Math.ceil(groups.length/rows):0,"
                 "Math.max(0,...groups.map((g)=>g.length)),total];})")
        script = "\n".join(lines) + f"\nconsole.log(JSON.stringify({calls}))"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        # every count >= 5 fills complete 5-row columns with zero trailing holes and preserves every unit
        self.assertEqual(json.loads(out), [
            [0, 5, 0, 0, 0], [1, 5, 1, 1, 1], [5, 5, 1, 1, 5],
            [20, 5, 4, 2, 21], [160, 5, 32, 2, 161], [160, 5, 32, 26, 4096],
            [160, 5, 32, 43, 6751], [160, 5, 32, 64, 10240], [160, 5, 32, 125, 20000],
        ])

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_tensor_cards_share_units_without_double_counting(self):
        units = re.search(r"const unitsOnCard = .*?\n\};", self.JS, re.S).group(0)
        held = next(x for x in self.JS.splitlines() if x.startswith("const heldExperts = "))
        calls = ("[unitsOnCard({tensor:true,cards:[{},{}],units:[[0,0,null],[0,1,2]]},0).length,"
                 "unitsOnCard({tensor:true,cards:[{},{}],units:[[0,0,null],[0,1,2]]},1).length,"
                 "unitsOnCard({tensor:true,cards:[{},{}],units:[[0,0,null],[0,1,2]]},2).length,"
                 "unitsOnCard({tensor:false,units:[[0,0,0],[0,1,1]]},0).length,"
                 "unitsOnCard({tensor:false,units:[[0,0,0],[0,1,1]]},1).length,"
                 "heldExperts({known:true,whole:null,tensor:true,cards:[{held:8},{held:8}]}),"
                 "heldExperts({known:true,whole:null,tensor:false,cards:[{held:2},{held:1}]}),"
                 "heldExperts({known:true,whole:true,tensor:true,cards:[{held:8},{held:8}]})]")
        script = "\n".join((units, held)) + f"\nconsole.log(JSON.stringify({calls}))"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), [1, 1, 0, 1, 1, 8, 3, 0])

    def test_flash_off_calm_toggle_disables_flashes_and_pulses(self):
        self.assertIn('id="calm"', self.HTML)
        self.assertIn('[data-calm="true"] .die .expert-group.in-use', self.CSS)
        self.assertIn('[data-calm="true"] .dot[data-state="busy"]', self.CSS)
        self.assertIn('prefers-reduced-motion: reduce', self.JS)
        self.assertIn('store.set("calm", S.calm)', self.JS)

    def test_hybrid_atlas_focus_and_banner_header_exist(self):
        for marker in ('src="web/xeway-banner.jpg"', 'id="focus-top"', 'id="focus-stage"',
                       'id="focus-side"', 'id="atlas-dock"', 'id="atlas-drawer"', 'id="pinned-hud"'):
            self.assertIn(marker, self.HTML)
        for rule in ('.way[data-cards="1"]', '.way[data-cards="2"]', '.way[data-cards="4"]', '.way[data-cards="8"]'):
            self.assertIn(rule, self.CSS)
        self.assertIn('store.set("mode", S.mode)', self.JS)


if __name__ == "__main__":
    unittest.main()
