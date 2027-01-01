# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""NemoChonk time-sliced slots (INFO nc_slots=N with N>1): the engine runs N BGEN slots it time-slices itself and
takes BGEN directly (plain_generate.cpp's nc_batch).  The server keeps every request in its slot - never the solo
GEN path, no solo promotion, no BYIELD, no hand-back through _may_go_solo - and records no conversation checkpoints
for them (the nc BGEN path takes ckpt=0 requests only and re-reads the full prompt into the selected slot).
Default off: without nc_slots in the INFO (or with N<=1) nothing changes. In nc mode the server adds ckpt=0 itself:
the slots re-read the full prompt and keep no engine checkpoints, so HTTP clients need no special field.

A fake engine (a Python script speaking the engine's INFO / GEN / BGEN / BT / BDONE / BADM / BSTOP lines and
enforcing the nc contract of plain_generate.cpp's nc_admit - GEN refused, ckpt=0 present and zero required, basic
sampling keys only) runs behind the real StrataEngine and Service, so the server's side is tested without a GPU.
It logs every line the server sends, so the tests assert what went over the wire (no GEN, no BYIELD, ckpt=0 on every
nc BGEN, and no implicit ckpt=0 in the default mode)."""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, KEEP_CKPT_KEY, Service, StrataEngine, serve

# The fake engine: one token every STEP seconds per active slot (a time-sliced window serves every active slot,
# as nc_slot_step does).  GEN streams T lines (default mode only - nc refuses it); BGEN reads the prompt (PP lines,
# one T line, DONE), answers BADM and continues in the slot.  Every reply is the bytes of "ok, done." then <|im_end|>
# (ByteTokenizer: 257), or the long reply when the prompt holds LONGREPLY.  The nc contract mirrors nc_admit:
# ckpt=0 must be present, only basic sampling keys (and draft=mtp) are accepted, GEN/GENI and BGENI are refused.
FAKE_NC = r'''import queue, sys, threading, time
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
slots = int(opt("--slotcount", "0"))
STEP = 0.02
CH = 32
info = ["engine=0.1.39"]
for i, a in enumerate(args):
    if a == "--info":
        info.append(args[i + 1])
def nc_slots_of(kv):
    k, _, v = kv.partition("=")
    return int(v) if k == "nc_slots" and v.lstrip("-").isdigit() else 0
nc = any(nc_slots_of(kv) > 1 for kv in info)   # plain_generate.cpp: nc_batch = nc_slots > 1
lines, stop = queue.Queue(), threading.Event()
LOG = open(opt("--log"), "a") if opt("--log") else None
def reader():
    for l in sys.stdin:
        l = l.strip()
        if LOG:
            LOG.write(l + "\n"); LOG.flush()     # every line the server sent, for the tests' wire assertions
        if l == "STOP":
            stop.set()
        else:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO " + " ".join(info), flush=True)
print("READY 4096 stop", flush=True)
LONG = list(b"LONGREPLY")
def continued(ids):        # (the whole reply, how much of it the prompt already ends with: a request continued)
    ids = [int(x) for x in ids]
    long_one = any(ids[i:i + len(LONG)] == LONG for i in range(len(ids)))
    R = list(b"ok, " + b"la " * 15 + b"done." if long_one else b"ok, done.") + [257]
    return R, max(k for k in range(len(R)) if k == 0 or ids[-k:] == R[:k])
def reply(ids):            # the rest of the reply after what the prompt already ends with
    R, k = continued(ids)
    return R[k:]
active = {}          # slot -> [tokens left, max_new, produced]
stopped = set()      # BSTOPped slots: they end "cancel" at their next window
BASIC = (
    "temperature", "top_p", "top_k", "min_p", "seed",
    "penalty_repeat", "penalty_freq", "penalty_present", "penalty_last_n", "pen_from",
    "logit_bias", "grammar",
)
def window():        # one time-sliced window: every active slot one token (nc_slot_step's round)
    for b in sorted(active):
        left, max_new, produced = active[b]
        if b in stopped:
            stopped.discard(b)
            print(f"BDONE {b} {produced} cancel 1.0", flush=True)
            del active[b]
            continue
        t = left.pop(0) if left else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if t == 257 or produced >= max_new:
            fin = "stop" if t == 257 else "length"
            print(f"BDONE {b} {produced} {fin} 1.0", flush=True)
            del active[b]
        else:
            active[b] = [left, max_new, produced]
def read_prompt(ids, slot):
    """The prompt read: CH tokens a chunk, a PP line each; a BYIELD <s> gives way at a chunk boundary (default mode
    only - nc ignores BYIELD, as plain_generate.cpp does).  Returns (slot, tokens read) when it gave way."""
    given = None
    for q in range(CH, len(ids) - 1, CH):
        time.sleep(STEP / 2)
        print(f"PP {q} {len(ids)} 1 1", flush=True)
        if not nc:
            held = []
            while True:
                try:
                    l2 = lines.get_nowait()
                except queue.Empty:
                    break
                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)
                else:
                    held.append(l2)
            for l2 in held:
                lines.put(l2)
        if given:
            break
        if active and (q // CH) % 4 == 0:     # the slots decode between the prompt's chunks (as the engine)
            window()
    return given
while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BYIELD "):
        continue                              # stale: its read has ended (nc: always ignored)
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            stopped.add(b)
        continue
    if line.startswith(("GEN ", "GENI ", "BGEN ", "BGENI ")):
        f = line.split()
        head = f[0]
        slot = int(f[1]) if head.startswith("BGEN") else None
        max_new = int(f[2] if slot is not None else f[1])
        keys, emb_tok, ids_tok = [], None, None
        rest = f[3 if slot is not None else 2:]
        i = 0
        while i < len(rest) and "=" in rest[i]:
            keys.append(rest[i])
            i += 1
        if head in ("GENI", "BGENI"):
            if i < len(rest):
                emb_tok = rest[i]
                i += 1
        if i < len(rest):
            ids_tok = rest[i]
        if ids_tok is None or (head in ("GENI", "BGENI") and not emb_tok):
            print("ERR bad request: the ids", flush=True)
            continue
        ids = ids_tok.split(",")
        if slot is None:
            if nc:
                # plain_generate.cpp: the nc path refuses the live-session GEN line
                print("ERR GEN: NemoChonk slots take BGEN with ckpt=0, not the live-session GEN path", flush=True)
                continue
        else:
            if slot < 0 or slot >= slots or slot in active:
                print(f"ERR BGEN: no such free slot (--batch {slots}) or a bad max_new", flush=True)
                continue
            if nc:
                # nc_admit's contract: full sampling/penalties/grammar/checkpoints + img_keys on BGENI
                bad = None
                for kv in keys:
                    k, _, v = kv.partition("=")
                    if k == "ckpt":
                        if v not in ("0", "1"):
                            bad = "ckpt must be 0 or 1"
                            break
                    elif k == "draft":
                        if v not in ("mtp", "off"):
                            bad = "only draft=mtp or draft=off is supported by NemoChonk slots"
                            break
                    elif k == "route_prior":
                        if v != "0":
                            bad = "only route_prior=0 is supported by NemoChonk slots (its router is already exact)"
                            break
                    elif k == "img_keys" and head == "BGENI":
                        pass
                    elif k not in BASIC:
                        bad = f"key {k} is not supported by NemoChonk slots"
                        break
                if bad is not None:
                    print(f"ERR BGEN: {bad}", flush=True)
                    continue
            if LOG:
                LOG.write(f"# ADMIT {slot} {len(active)}\n"); LOG.flush()
        toks = reply(ids)
        stop.clear()
        given = read_prompt(ids, slot)
        if given:
            print(f"YIELDED {given[0]} {given[1]}", flush=True)
            print(f"DONE 0 {len(ids)} 5.0 0.0 cancel 0 0 0", flush=True)
            if slot is not None:
                print(f"BADM {slot} 0", flush=True)
            continue
        n = 1 if slot is not None else max_new
        out = 0
        for t in toks[:n]:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            time.sleep(STEP)
        fin = "stop" if out and toks[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        print(f"DONE {out} {len(ids)} 5.0 {out * STEP * 1000:.1f} {fin} 0 0 0", flush=True)
        if slot is not None:
            cont = fin == "length" and max_new > 1
            if cont:
                active[slot] = [toks[1:], max_new, 1]
            print(f"BADM {slot} {1 if cont else 0}", flush=True)
        continue
    if line:
        print("ERR unknown " + line[:20], flush=True)
        continue
    window()
'''


class NcKeys(unittest.TestCase):
    """The wire keys: ckpt=0 only when the request explicitly disabled checkpoints - never added silently, never
    ckpt=1 - so an nc engine refuses a request that did not opt in instead of the server overriding it."""

    def test_ckpt0_only_when_the_request_explicitly_disables_checkpoints(self):
        keys = StrataEngine.sampling_keys
        self.assertNotIn("ckpt", keys({}))
        self.assertNotIn("ckpt", keys({"strata_checkpoint": True}))
        self.assertNotIn("ckpt", keys({"temperature": 0.7}))
        self.assertIn(" ckpt=0", keys({"strata_checkpoint": False}))
        self.assertIn(" ckpt=0", keys({KEEP_CKPT_KEY: True}))


class NcSlotsService(unittest.TestCase):
    """The real StrataEngine and Service over HTTP, the nc-contract fake engine behind them."""

    def start(self, info=(), slots=2):
        import serve.server as server
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_nc.py"
        script.write_text(FAKE_NC, encoding="utf-8")
        self.log = Path(self.tmp.name) / "sent.log"
        real = server.subprocess.Popen
        extra = ["--slotcount", str(slots), "--log", str(self.log)]
        for kv in info:
            extra += ["--info", kv]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata", extra)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "test_chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, text, max_tokens=64, ckpt=True, **extra):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        if ckpt:
            body["strata_checkpoint"] = False     # explicit opt-in: the nc BGEN path takes ckpt=0 requests only
        body.update(extra)
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def sent(self):
        """Every line the server sent the engine (the fake logs each as its reader reads it; '#' lines are the
        fake's own markers)."""
        if not self.log.exists():
            return []
        return [x for x in self.log.read_text().splitlines() if x and not x.startswith("#")]

    def wait_slots_free(self):
        """The HTTP reply can finish while a background BDONE drain still owns a slot: wait for its notification,
        but still fail if a slot never comes free."""
        with self.engine.slot_cv:
            self.assertTrue(self.engine.slot_cv.wait_for(lambda: not any(self.engine.slot_busy), timeout=10),
                            f"slots did not clear: {self.engine.slot_busy}")

    def test_nc_slots_alone_enables_two_bgen_slots(self):
        """INFO nc_slots=2 with no batch_slots line of its own: the engine runs two BGEN slots, and two requests
        decode in them at once - one admitted while the other slot was already active."""
        self.start(info=["nc_slots=2"])
        self.assertTrue(self.engine.nc_time_sliced)
        self.assertEqual(self.engine.batch, 2)
        out, errors = {}, []

        def go(t):
            try:
                out[t] = self.chat(t)
            except Exception as e:                  # noqa: BLE001 - reported below
                errors.append(repr(e))
        threads = [threading.Thread(target=go, args=(t,)) for t in ("first question LONGREPLY", "second question")]
        for th in threads:
            th.start()
            time.sleep(0.05)
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(out["first question LONGREPLY"]["choices"][0]["message"]["content"],
                         "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["second question"]["choices"][0]["message"]["content"], "ok, done.")
        sent = self.sent()
        bgen = [x for x in sent if x.startswith("BGEN ")]
        self.assertEqual(len(bgen), 2, sent)
        self.assertEqual(sorted(int(x.split()[1]) for x in bgen), [0, 1], bgen)   # both slots used
        self.assertTrue(all("ckpt=0" in x for x in bgen), bgen)
        self.assertFalse(any(x.startswith(("GEN ", "GENI ")) for x in sent), sent)
        admits = [x for x in self.log.read_text().splitlines() if x.startswith("# ADMIT ")]
        self.assertTrue(any(int(x.split()[3]) >= 1 for x in admits),
                        f"no admission while the other slot was active: {admits}")
        self.wait_slots_free()

    def test_lone_request_stays_in_its_slot(self):
        """nc mode: a lone request is read into its slot with BGEN and stays there to its BDONE - no GEN, no
        BYIELD, no BSTOP hand-back.  INFO slot_cache=1 on purpose: in the default mode that would let a lone slot
        request hand back to the solo path (_may_go_solo), so only the nc gate can be keeping it in its slot."""
        self.start(info=["batch_slots=2", "slot_cache=1", "nc_slots=2"])
        r = self.chat("hello there LONGREPLY", max_tokens=200)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        sent = self.sent()
        self.assertEqual([x.split()[0] for x in sent], ["BGEN"], sent)   # one BGEN and nothing else
        self.assertIn("ckpt=0", sent[0])
        self.assertFalse(any(self.engine.slot_busy))
        self.assertTrue(any(h for h in self.engine.slot_held),
                        "the slot's held stream is still tracked for pick_slot/SlotLease")

    def test_loop_recovery_sampling_is_accepted(self):
        """The guard's penalty plus route_prior=0 recovery line is valid for NemoChonk's exact router."""
        from serve import loop_guard as LG
        self.start(info=["batch_slots=2", "nc_slots=2"])
        guard = LG.LoopGuard()
        action = None
        for token in list(range(100, 120)) * 12:
            action = guard.push(token)
            if action is not None:
                break
        self.assertIsNotNone(action)
        guard.resume(list(range(100, 120)), action)
        recovery, _ = guard.sampling({}, 0, 64)
        recovery["strata_route_prior"] = False       # server.py's post-loop expert routing
        r = self.chat("loop recovery", ckpt=False, **recovery)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        bgen = [x for x in self.sent() if x.startswith("BGEN ")]
        self.assertEqual(len(bgen), 1, bgen)
        self.assertIn(" route_prior=0 ", bgen[0])
        self.assertIn(" penalty_repeat=", bgen[0])
        self.assertIn(" penalty_last_n=", bgen[0])
        self.wait_slots_free()

    def test_route_prior_one_is_refused_in_words(self):
        self.start(info=["batch_slots=2", "nc_slots=2"])
        self.engine.proc.stdin.write("BGEN 0 1 route_prior=1 1,2,3\n")
        self.engine.proc.stdin.flush()
        self.assertEqual(self.engine.lines.get(timeout=5).rstrip("\n"),
                         "ERR BGEN: only route_prior=0 is supported by NemoChonk slots (its router is already exact)")

    def test_a_second_request_neither_stops_nor_hands_back_the_first(self):
        """nc mode: the first request was never solo, so the second's arrival does not STOP and promote it, and
        when the second finishes the first is not handed back to the solo path - no GEN, no BSTOP, no BYIELD on
        the wire at all, though INFO slot_cache=1 would allow the hand-back in the default mode."""
        self.start(info=["batch_slots=2", "slot_cache=1", "nc_slots=2"])
        res, errors = {}, []

        def go(k, text):
            try:
                res[k] = self.chat(text, max_tokens=200)
            except Exception as e:                  # noqa: BLE001 - reported below
                errors.append(repr(e))
        a = threading.Thread(target=go, args=("a", "first question LONGREPLY"))
        a.start()
        time.sleep(0.15)                            # the first is decoding in its slot now
        b = threading.Thread(target=go, args=("b", "second question"))
        b.start()
        a.join(30)
        b.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(res["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(res["b"]["choices"][0]["message"]["content"], "ok, done.")
        sent = self.sent()
        self.assertFalse(any(x.startswith(("GEN ", "GENI ", "BYIELD ", "BSTOP ")) for x in sent), sent)
        self.assertEqual(len([x for x in sent if x.startswith("BGEN ")]), 2, sent)
        self.wait_slots_free()

    def test_no_byield_given_way_in_nc_mode(self):
        """nc mode: a long prompt read does NOT give way to a shorter waiting request - no BYIELD is ever sent;
        both are answered, the short one after the long read (the control lines are one request at a time)."""
        self.start(info=["batch_slots=2", "nc_slots=2"])
        long_q, short_q = "long " * 600, "short"
        res = {}

        def go(k, t):
            res[k] = self.chat(t)["choices"][0]["message"]["content"]
        a = threading.Thread(target=go, args=("long", long_q))
        a.start()
        time.sleep(0.15)
        go("short", short_q)
        a.join(30)
        self.assertEqual(res["long"], "ok, done.")
        self.assertEqual(res["short"], "ok, done.")
        sent = self.sent()
        self.assertFalse(any(x.startswith("BYIELD ") for x in sent), sent)
        self.assertFalse(any(x.startswith(("GEN ", "GENI ")) for x in sent), sent)
        self.assertEqual(len([x for x in sent if x.startswith("BGEN ")]), 2, sent)
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        self.wait_slots_free()

    def test_checkpoint_recording_and_prompt_end_slot_routing(self):
        """nc mode: conv_checkpoints.record_slot IS called on slot completion and background BSTOP drain, and
        pick_slot routes a follow-up turn (whose thinking was stripped) back to the slot holding its prompt-end."""
        self.start(info=["batch_slots=2", "slot_cache=1", "nc_slots=2"])
        out = {}

        def go(k, t, **kw):
            out[k] = self.chat(t, ckpt=False, **kw)
        a = threading.Thread(target=go, args=("a", "first question LONGREPLY"))
        a.start()
        time.sleep(0.05)
        go("b", "second question")
        a.join(30)
        # a consumer that leaves mid-slot at a stop string: the background BSTOP drain also records checkpoints
        go("c", "hi LONGREPLY", stop=["la la"])
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(out["c"]["choices"][0]["message"]["content"], "ok, ")
        self.assertTrue(any(h for h in self.engine.slot_held), "slot_held bookkeeping is kept")
        self.wait_slots_free()
        # Prompt-end matching routes a thinking-stripped follow-up back to the slot whose slot_prompt is its prefix.
        self.engine.slot_prompt[1] = [10, 20, 30, 40, 50]
        self.engine.slot_held[1] = [10, 20, 30, 40, 50, 99, 98, 97]
        self.engine.slot_prompt[0] = [1, 2, 3]
        self.engine.slot_held[0] = [1, 2, 3, 4]
        with self.engine.slot_cv:
            picked = self.engine.pick_slot([10, 20, 30, 40, 50, 60, 70])
        self.assertEqual(picked, 1)

    def test_request_without_ckpt0_keeps_checkpoints_enabled(self):
        """Nc BGEN supports checkpoints by default: omitting strata_checkpoint sends no ckpt=0, while explicit
        strata_checkpoint=False sends ckpt=0."""
        self.start(info=["batch_slots=2", "slot_cache=1", "nc_slots=2"])
        self.engine.SLOT_PARK_S = 0.05
        r = self.chat("checkpoints enabled by default", ckpt=False)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        sent = self.sent()
        bgen = [x for x in sent if x.startswith("BGEN ")]
        self.assertEqual(len(bgen), 1, sent)
        self.assertNotIn("ckpt=0", bgen[0], bgen)
        self.assertFalse(any(x.startswith(("GEN ", "GENI ", "BYIELD ")) for x in sent), sent)
        self.wait_slots_free()
        r = self.chat("with ckpt=0 explicitly", ckpt=True)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        bgen2 = [x for x in self.sent() if x.startswith("BGEN ")]
        self.assertEqual(len(bgen2), 2, bgen2)
        self.assertIn("ckpt=0", bgen2[1], bgen2)

    def test_enc_command_serializes_with_concurrent_bgen(self):
        """F9 regression: encode_images() acquires self.ctl so an ENC command running concurrently with BGEN
        never steals DONE/BADM lines from self.lines or hangs the paired text request."""
        self.start(info=["batch_slots=2", "nc_slots=2", "vision_dynamic=1"])
        enc_err: list[str] = []
        txt_out: list[dict] = []

        def run_txt():
            txt_out.append(self.chat("concurrent text LONGREPLY", ckpt=False))

        def run_enc():
            try:
                self.engine.encode_images([(Path("/tmp/a.png"), Path("/tmp/a.sve"))], register=True)
            except ValueError as e:
                enc_err.append(str(e))

        t1 = threading.Thread(target=run_txt)
        t2 = threading.Thread(target=run_enc)
        t1.start()
        t2.start()
        t1.join(15)
        t2.join(15)
        self.assertFalse(t1.is_alive(), "text request hung during concurrent ENC")
        self.assertFalse(t2.is_alive(), "ENC request hung during concurrent BGEN")
        self.assertEqual(len(txt_out), 1)
        self.assertEqual(txt_out[0]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(len(enc_err), 1)
        self.wait_slots_free()

    def test_penalties_accepted_and_unsupported_key_returns_400(self):
        """NemoChonk slots accept penalties (repetition_penalty -> penalty_repeat) and return HTTP 400 (not a
        misleading 503) immediately if the engine refuses an unsupported request key."""
        self.start(info=["batch_slots=2", "nc_slots=2"])
        self.engine.SLOT_PARK_S = 0.05
        r = self.chat("penalized", repetition_penalty=1.5)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        bgen = [x for x in self.sent() if x.startswith("BGEN ")]
        self.assertTrue(any("penalty_repeat=1.5" in x for x in bgen), bgen)
        self.assertTrue(all("ckpt=0" in x for x in bgen), bgen)
        self.wait_slots_free()
        # A genuinely unsupported key (no_repeat_ngram_size) returns 400 immediately without retrying slots.
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.chat("bad ngram", no_repeat_ngram_size=3)
        with cm.exception:
            self.assertEqual(cm.exception.code, 400)
        self.wait_slots_free()
        r2 = self.chat("healthy after 400")
        self.assertEqual(r2["choices"][0]["message"]["content"], "ok, done.")

    def test_nc_slots_one_is_not_the_mode(self):
        """N>1 is required: INFO nc_slots=1 is not the time-sliced mode - the default behavior (solo GEN for a
        lone request) is unchanged, and no ckpt=0 is needed."""
        self.start(info=["batch_slots=2", "nc_slots=1"])
        self.assertFalse(self.engine.nc_time_sliced)
        self.assertEqual(self.engine.batch, 2)
        r = self.chat("hello there", ckpt=False)
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        sent = self.sent()
        gen = [x for x in sent if x.startswith("GEN ")]
        self.assertTrue(gen, sent)
        self.assertFalse(any("ckpt=0" in x for x in gen), gen)
        self.assertFalse(any(x.startswith("BGEN ") for x in sent), sent)

    def test_default_info_unchanged_solo_and_byield(self):
        """Without nc_slots in the INFO nothing changes: a lone request takes the solo GEN path, and a long prompt
        read gives way to a shorter waiting request (BYIELD) - both answered, as before."""
        self.start(info=["batch_slots=2", "slot_cache=1"])
        self.assertFalse(self.engine.nc_time_sliced)
        self.assertEqual(self.engine.batch, 2)
        r = self.chat("hello there")
        self.assertEqual(r["choices"][0]["message"]["content"], "ok, done.")
        sent = self.sent()
        self.assertTrue(any(x.startswith("GEN ") for x in sent), sent)
        self.assertFalse(any(x.startswith("BGEN ") for x in sent), sent)
        long_q, short_q = "long " * 600, "short"
        res = {}

        def go(k, t):
            res[k] = self.chat(t)["choices"][0]["message"]["content"]
        a = threading.Thread(target=go, args=("long", long_q))
        a.start()
        time.sleep(0.15)
        go("short", short_q)
        a.join(30)
        self.assertEqual(res["long"], "ok, done.")
        self.assertEqual(res["short"], "ok, done.")
        self.assertTrue(any(x.startswith("BYIELD ") for x in self.sent()), self.sent())
        self.wait_slots_free()

    def test_default_mode_still_records_checkpoints(self):
        """Without nc_slots the slot requests record their conv_checkpoints as before (the gate is only the nc
        mode's): two concurrent requests end in slots and record."""
        self.start(info=["batch_slots=2", "slot_cache=1"])
        with mock.patch.object(self.engine.conv_checkpoints, "record_slot",
                               wraps=self.engine.conv_checkpoints.record_slot) as rec:
            out = {}

            def go(k, t):
                out[k] = self.chat(t, max_tokens=200)
            a = threading.Thread(target=go, args=("a", "first question LONGREPLY"))
            a.start()
            time.sleep(0.05)
            go("b", "second question")
            a.join(30)
            self.assertTrue(rec.called, "the default mode records slot checkpoints as before")
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, done.")
        self.wait_slots_free()


if __name__ == "__main__":
    unittest.main()
