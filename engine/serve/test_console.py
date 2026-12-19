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

    def test_everything_in_vram_leaves_nothing_for_ram(self):
        start = ("expert cache 8 slots\ntensor parallel: CUDA1 holds all 8 experts of its half (1 GiB)\n"
                 "resident CPU experts: 1.17 GiB, 5 experts\n")
        v = self.view(start)
        self.assertEqual((v["cards"][0]["held"], v["ram"], v["disk"], v["tensor"]), (8, 0, 0, True))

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

    def test_the_tensor_layout_names_every_card_it_runs_on(self):
        from serve import xpu_stats
        cards = ["0000:03:00.0", "0000:07:00.0", "0000:0b:00.0"]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(xpu_stats, "integrated", lambda p: False):
            cfg = Path(d) / "c.json"
            cfg.write_text(json.dumps({"exe": "/r/engine/xestrata-engine-tp2", "args": [],
                                       "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"}}), encoding="utf-8")
            roles = xpu_stats.layer_roles(str(cfg), None, cards)
        self.assertEqual({p: r["layers"] for p, r in roles.items()}, {cards[0]: "half", cards[1]: "half"})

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
        line = re.search(r"const expertHeat = .*?;", self.JS, re.S).group(0)
        calls = "[[null, null, 0, 8], [null, null, 7, 8], [0, 100, 0, 8], [25, 100, 0, 8], [100, 100, 0, 8]]"
        out = subprocess.run(["node", "-e", f"{line}console.log(JSON.stringify({calls}.map((a) => expertHeat(...a))))"],
                             capture_output=True, text=True, check=True).stdout
        best_rank, last_rank, zero, quarter, peak = json.loads(out)
        self.assertEqual((best_rank, last_rank, zero, peak), (1, 0.12, 0.12, 1))
        self.assertGreater(quarter, zero)
        self.assertLess(quarter, peak)


if __name__ == "__main__":
    unittest.main()
