# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""What the web console shows beyond /metrics, read from files the engine writes anyway; nothing here asks the engine.

  GET /api/log?after=N   the engine log's lines since byte N of this start (Tail)
  GET /api/experts       where the model's experts live: how many on each card, in RAM and on disk, layer by layer

The placement comes from two sources.  The engine's start lines give the counts: the slots of each card's expert cache,
the layers a later card runs, the experts copied to RAM.  The ranking it keeps (--expert-profile-save) says which ones:
each card holds the first of its own layers' experts in that order, RAM the next ones, and the rest is read from the
model's files.  The engine writes the ranking every few minutes, so the picture is that old (`ranked_at`).
"""
from __future__ import annotations

import os
import re
import struct
import threading

HEAD_BYTES = 4 << 20        # a start's placement lines are in its first lines; a log beyond this is not read for them
TAIL_BYTES = 256 << 10      # the most one answer reads
MAX_LINES = 400

CACHE = re.compile(r"expert cache (\d+) slots")
SPLIT = re.compile(r"layer split: \w+? ?runs layers (\d+)-(\d+), expert cache (\d+) slots")
IN_RAM = re.compile(r"resident CPU experts: [\d.]+ GiB, (\d+) experts")
OTHER_HALF = re.compile(r"tensor parallel: \w+ holds all (\d+) experts of its half")
PAIRS = re.compile(r"profile .*: (\d+) ranked pairs")
BAD = re.compile(r"\b(fatal|error|failed|failure|device_lost|non-finite|out of memory|refused)\b", re.I)
WARN = re.compile(r"\b(warning|warn|falls? back|stalled|retry|retrying|does not fit)\b", re.I)


def level(line: str) -> str:
    return "error" if BAD.search(line) else "warn" if WARN.search(line) else "info"


def private(line: str) -> str:
    """The line without this machine's home folder (the page may be open to the network)."""
    home = os.path.expanduser("~")
    return line.replace(home + "/", "~/") if len(home) > 1 else line


def log_tail(path: str | None, start: int | None, after: int | None = None) -> dict:
    """The whole lines from byte `after` on, or the last ones when it is absent, lies before this start, or the file
    is shorter than it (a new log).  `next` is what to ask with next time."""
    out = {"lines": [], "next": 0, "skipped": False}
    if not path:
        return out
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            first = min(int(start or 0), size)
            at = first if after is None or after < first or after > size else after
            if size - at > TAIL_BYTES:
                at, out["skipped"] = size - TAIL_BYTES, True
                f.seek(at)
                at += len(f.readline())          # a line cut by the window is left out
            f.seek(at)
            data = f.read(TAIL_BYTES)
    except OSError:
        return out
    end = data.rfind(b"\n") + 1                  # a line still being written waits for the next call
    lines = data[:end].decode("utf-8", "replace").splitlines()
    if len(lines) > MAX_LINES:
        lines, out["skipped"] = lines[-MAX_LINES:], True
    out["lines"] = [{"level": level(x), "text": private(x)[:600]} for x in lines if x.strip()]
    out["next"] = at + end
    return out


def read_ranking(path: str | None):
    """(layers, experts a layer, [(layer, expert), ...] best first) of an expert profile, or None."""
    if not path:
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"STRP":
                return None
            layers, experts, pairs = struct.unpack_from("<III", head, 8)
            if not 0 < layers <= 1024 or not 0 < experts <= 65536 or pairs > layers * experts:
                return None
            body = f.read(pairs * 4)
    except OSError:
        return None
    if len(body) != pairs * 4:
        return None
    ranked = [p for p in struct.iter_unpack("<HH", body)]
    if any(la >= layers or e >= experts for la, e in ranked):
        return None
    return layers, experts, ranked


def start_counts(text: str) -> dict | None:
    """The counts of a start's lines, or None before the engine has sized its cache (or when it has none)."""
    m = CACHE.search(text)
    if not m:
        return None
    later = [{"first": int(a), "last": int(b), "slots": int(n)} for a, b, n in SPLIT.findall(text)]
    ram, half, pairs = IN_RAM.search(text), OTHER_HALF.search(text), PAIRS.search(text)
    return {"slots": int(m.group(1)), "later": later, "ram": int(ram.group(1)) if ram else 0,
            "tensor": half is not None, "pairs": int(pairs.group(1)) if pairs else None, "done": ram is not None}


def place(counts: dict, ranking) -> dict:
    """Where each expert lives.  by_layer: a row a layer, [on each card..., in RAM, on disk]."""
    later = sorted(counts["later"], key=lambda c: c["first"])
    layers, experts, ranked = ranking if ranking else (None, None, [])
    cards = [{"first": 0, "last": later[0]["first"] - 1 if later else (layers - 1 if layers else None),
              "slots": counts["slots"]}] + later
    total = layers * experts if ranking else counts["pairs"]
    out = {"layers": layers, "experts": experts, "total": total, "tensor": counts["tensor"], "by_layer": None}
    if not ranking:
        held = [c["slots"] for c in cards]
        vram = sum(held)
        ram = counts["ram"] if total is None else max(0, min(counts["ram"], total - vram))
        return {**out, "cards": [{**c, "held": n} for c, n in zip(cards, held)], "ram": ram,
                "disk": None if total is None else max(0, total - vram - ram)}
    rows = [[0] * (len(cards) + 2) for _ in range(layers)]
    room, ram = [c["slots"] for c in cards], counts["ram"]
    for la, _ in ranked:
        k = next((i for i in range(len(cards) - 1, 0, -1) if la >= cards[i]["first"]), 0)
        if room[k] > 0:
            room[k] -= 1
            rows[la][k] += 1
        elif ram > 0:
            ram -= 1
            rows[la][-2] += 1
        else:
            rows[la][-1] += 1
    for r in rows:                               # pairs the ranking leaves out were never used: on disk
        r[-1] += experts - sum(r)
    sums = [sum(r[i] for r in rows) for i in range(len(cards) + 2)]
    return {**out, "by_layer": rows, "cards": [{**c, "held": n} for c, n in zip(cards, sums)],
            "ram": sums[-2], "disk": sums[-1]}


def profile_path(args) -> str | None:
    """The ranking the engine keeps, else the one it started from."""
    args = [str(a) for a in args or []]
    for flag in ("--expert-profile-save", "--expert-profile"):
        if flag in args and args.index(flag) + 1 < len(args):
            p = args[args.index(flag) + 1]
            if os.path.isfile(p):
                return p
    return None


class Experts:
    """place() of the running engine, worked out again only when its log's start or the ranking's file changed."""

    def __init__(self):
        self.lock = threading.Lock()
        self.counts_key = self.counts = None
        self.key = self.view = None

    def get(self, log: str | None, start: int | None, args) -> dict:
        with self.lock:
            key = (log, start)
            if key != self.counts_key or not (self.counts and self.counts["done"]):
                self.counts_key, self.counts = key, None
                try:
                    with open(log or "", "rb") as f:
                        f.seek(int(start or 0))
                        self.counts = start_counts(f.read(HEAD_BYTES).decode("utf-8", "replace"))
                except OSError:
                    pass
            if not self.counts:
                return {"known": False}
            path = profile_path(args)
            try:
                at = os.path.getmtime(path) if path else None
            except OSError:
                path = at = None
            full = (key, path, at, tuple(sorted((k, str(v)) for k, v in self.counts.items())))
            if full != self.key:
                self.key, self.view = full, {"known": True, "ranked_at": at, **place(self.counts, read_ranking(path))}
            return self.view
