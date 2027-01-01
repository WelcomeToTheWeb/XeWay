# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""What the web console shows beyond /metrics, read from files the engine writes anyway; nothing here asks the engine.

  GET /api/log?after=N   the engine log's lines since byte N of this start (Tail)
  GET /api/experts       where the model's experts live: how many on each card, in RAM and on disk, layer by layer

The placement comes from two sources.  The engine's start lines give the counts: the slots of each card's expert cache,
the layers a later card runs, the experts copied to RAM.  The ranking it keeps (--expert-profile-save) says which ones:
each card holds the first of its own layers' experts in that order, RAM the next ones, and the rest is read from the
model's files.  The engine writes the ranking every few minutes, so the picture is that old (`ranked_at`).

A whole-layer model (NemoChonk) names each routed layer's experts and their histogram row in its start lines, and
the same sidecar holds their counts: those experts are drawn as the heat grid too, a card's layers whole in VRAM.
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
OTHER_HALF = re.compile(r"tensor parallel: \w+ holds all (\d+) experts of its (?:half|shard)")
WHOLE = re.compile(r"layer (\d+) loaded on GPU (\d+) \(([\d.]+) GiB[^)]*\)(?:, (\d+) experts \(moe (\d+)\))?")
PLAIN_TIER = re.compile(r"xestrata plain: (\d+) MoE layers x (\d+) experts, (\d+) VRAM slots")
PLAIN_RAM = re.compile(r"xestrata plain: the experts outside the VRAM tier in RAM: [\d.]+ GiB \((\d+) experts")
PLAIN_DONE = re.compile(r"(?:xestrata plain: a layer split:|xestrata aux cpus:|xestrata \([^)]+\): )")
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


def read_ranking(path: str | None, with_usage: bool = False):
    """(layers, experts a layer, [(layer, expert), ...] best first) of an expert profile, or None.

    With `with_usage`, a fourth item holds the optional FREQ routing histogram, flattened layer-major, or None when
    the profile has no complete histogram.  The rank table between the pairs and that trailer is skipped here.
    """
    if not path:
        return None
    heat = None
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"STRP":
                return None
            layers, experts, pairs = struct.unpack_from("<III", head, 8)
            if not 0 < layers <= 1024 or not 0 < experts <= 65536 or pairs > layers * experts:
                return None
            body = f.read(pairs * 4)
            if with_usage:
                bytes_per_table = layers * experts * 4
                table = f.read(bytes_per_table)
                if len(table) == bytes_per_table and f.read(4) == b"FREQ":
                    counts = f.read(bytes_per_table)
                    if len(counts) != bytes_per_table:
                        return None
                    heat = [v[0] for v in struct.iter_unpack("<I", counts)]
    except OSError:
        return None
    if len(body) != pairs * 4:
        return None
    ranked = [p for p in struct.iter_unpack("<HH", body)]
    if any(la >= layers or e >= experts for la, e in ranked):
        return None
    return (layers, experts, ranked, heat) if with_usage else (layers, experts, ranked)


def read_live_usage(path: str | None, layers: int, experts: int):
    """The layer-major uint32 histogram of a live FREQ sidecar, or None when it is absent or incomplete."""
    if not path or not 0 < layers <= 1024 or not 0 < experts <= 65536:
        return None
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"FREQ":
                return None
            counts = f.read(layers * experts * 4)
            if len(counts) != layers * experts * 4 or f.read(1):
                return None
    except OSError:
        return None
    return [v[0] for v in struct.iter_unpack("<I", counts)]


def plain_start_counts(text: str) -> dict | None:
    """Placement counts from `xestrata plain:` tiered MoE startup lines (Hy4.1-Flash, Hy4-Flash, GLM-5.3, Qwen3.6)."""
    stages = [(int(la), int(ex), int(sl)) for la, ex, sl in PLAIN_TIER.findall(text)]
    if not stages:
        return None
    experts = stages[0][1]
    later = []
    offset = stages[0][0]
    for la, _ex, sl in stages[1:]:
        later.append({"first": offset, "last": offset + la - 1, "slots": sl})
        offset += la
    ram = PLAIN_RAM.search(text)
    done = PLAIN_DONE.search(text) is not None
    return {"slots": stages[0][2], "later": later, "ram": int(ram.group(1)) if ram else 0,
            "tensor": False, "other_half": None, "pairs": offset * experts,
            "layers": offset, "experts": experts, "done": done}


def start_counts(text: str) -> dict | None:
    """The counts of a start's lines, or None before the engine has sized its cache (or when it has none)."""
    m = CACHE.search(text)
    if not m:
        return plain_start_counts(text)
    later = [{"first": int(a), "last": int(b), "slots": int(n)} for a, b, n in SPLIT.findall(text)]
    ram, half, pairs = IN_RAM.search(text), OTHER_HALF.search(text), PAIRS.search(text)
    return {"slots": int(m.group(1)), "later": later, "ram": int(ram.group(1)) if ram else 0,
            "tensor": half is not None, "other_half": int(half.group(1)) if half else None,
            "pairs": int(pairs.group(1)) if pairs else None, "done": ram is not None}


def whole_layers(text: str) -> dict | None:
    """The placement of an engine that loads every layer whole onto a card and says so, or None.

    A routed layer also names its experts and their row in the routing histogram (`routed`: (layer, gpu, experts,
    moe row)).  That is what lets the console show a whole-layer MoE model's experts, not only its layers.
    """
    found = [(int(la), int(gpu), float(gib), int(n or 0), int(moe) if moe else -1)
             for la, gpu, gib, n, moe in WHOLE.findall(text)]
    if not found:
        return None
    cards = []
    for gpu in sorted({g for _, g, _, _, _ in found}):
        own = [(la, gib) for la, g, gib, _, _ in found if g == gpu]
        cards.append({"first": min(la for la, _ in own), "last": max(la for la, _ in own), "gib": own[-1][1]})
    routed = [(la, gpu, n, moe) for la, gpu, _, n, moe in found if n > 0 and moe >= 0]
    experts = max((n for _, _, n, _ in routed), default=None)
    return {"known": True, "whole": True, "ranked_at": None, "tensor": False, "by_layer": None,
            "experts": experts, "total": len(routed) * experts if routed and experts else None,
            "layers": max(la for la, _, _, _, _ in found) + 1, "cards": cards, "ram": 0, "disk": 0,
            "usage": "none", "units": [], "routed": routed}


def read_usage(path: str | None, experts: int):
    """(rows, layer-major uint32 counts) of a live FREQ sidecar of any layer count, or (0, None).

    A whole-layer model's histogram carries one row a routed layer, and the MTP layer's after them; the rows the
    placement names come first, so a longer file is read as far as the placement needs it.
    """
    if not path or experts <= 0:
        return 0, None
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return 0, None
    body = data[4:]
    if data[:4] != b"FREQ" or not body or len(body) % (4 * experts):
        return 0, None
    return len(body) // (4 * experts), [v[0] for v in struct.iter_unpack("<I", body)]


def whole_usage(view: dict, args) -> dict:
    """A whole-layer view with its experts' routing counts, when the engine writes the live sidecar.

    Every routed layer's experts become console units ([layer, expert, card, rank, uses]), so the page draws the
    same heat grid a tiered model gets; without counts the layer grid stands (the `routed` key stays internal).
    """
    routed = view.get("routed") or []
    out = {k: v for k, v in view.items() if k != "routed"}
    experts = view.get("experts") or 0
    if not routed or experts <= 0:
        return out
    path = usage_sidecar(args)
    _, counts = read_usage(path, experts)
    if not counts or not path:
        return out
    card_of = {gpu: i for i, gpu in enumerate(sorted({g for _, g, _, _ in routed}))}
    units = []
    for la, gpu, n, moe in routed:
        for e in range(min(n, experts)):
            idx = moe * experts + e
            units.append([la, e, card_of[gpu], idx, counts[idx] if idx < len(counts) else None])
    try:
        at = os.path.getmtime(path)
    except OSError:
        at = None
    return {**out, "usage": "counts", "units": units, "live_at": at}


def place(counts: dict, ranking) -> dict:
    """Where each expert lives.  by_layer: a row a layer, [on each card..., in RAM, on disk].

    units holds [layer, expert, location, rank, uses] for every ranked pair.  location is a card index, None when
    the pair is mirrored on every tensor card, len(cards) for RAM or len(cards) + 1 for disk; uses is None when the
    profile has no FREQ histogram.  Tensor rows count a mirrored pair on each card, but its RAM or disk copy once.
    """
    later = sorted(counts["later"], key=lambda c: c["first"])
    layers, experts, ranked = ranking[:3] if ranking else (counts.get("layers"), counts.get("experts"), [])
    heat = ranking[3] if ranking and len(ranking) > 3 else None
    if heat is not None and len(heat) != layers * experts:
        heat = None
    cards = [{"first": 0, "last": later[0]["first"] - 1 if later else (layers - 1 if layers else None),
              "slots": counts["slots"]}] + later
    total = layers * experts if ranking else counts["pairs"]
    tensor = counts["tensor"]
    if tensor:                                  # the other half holds the same expert IDs, with half their weights
        cards.append({**cards[0], "slots": counts["other_half"]})
    out = {"layers": layers, "experts": experts, "total": total, "tensor": tensor, "by_layer": None,
           "usage": "none", "units": []}
    if not ranking:
        held = [c["slots"] for c in cards]
        vram = max(held) if tensor else sum(held)
        ram = counts["ram"] if total is None else max(0, min(counts["ram"], total - vram))
        return {**out, "cards": [{**c, "held": n} for c, n in zip(cards, held)], "ram": ram,
                "disk": None if total is None else max(0, total - vram - ram)}
    if tensor:
        rows = [[0] * (len(cards) + 2) for _ in range(layers)]
        room, ram = min(c["slots"] for c in cards), counts["ram"]
        units = []
        for rank, (la, expert) in enumerate(ranked):
            uses = heat[la * experts + expert] if heat is not None else None
            if room > 0:
                room -= 1
                loc = None
                for k in range(len(cards)):
                    rows[la][k] += 1
            elif ram > 0:
                ram -= 1
                loc = len(cards)
                rows[la][-2] += 1
            else:
                loc = len(cards) + 1
                rows[la][-1] += 1
            units.append([la, expert, loc, rank, uses])
        for r in rows:                           # unranked pairs are on disk; r[0] counts each mirrored pair once
            r[-1] += experts - r[0] - r[-2] - r[-1]
        sums = [sum(r[i] for r in rows) for i in range(len(cards) + 2)]
        return {**out, "by_layer": rows, "cards": [{**c, "held": sums[0]} for c in cards],
                "ram": sums[-2], "disk": sums[-1], "usage": "counts" if heat is not None else "rank", "units": units}
    rows = [[0] * (len(cards) + 2) for _ in range(layers)]
    room, ram = [c["slots"] for c in cards], counts["ram"]
    units = []
    for rank, (la, expert) in enumerate(ranked):
        k = next((i for i in range(len(cards) - 1, 0, -1) if la >= cards[i]["first"]), 0)
        if room[k] > 0:
            room[k] -= 1
            loc = k
            rows[la][k] += 1
        elif ram > 0:
            ram -= 1
            loc = len(cards)
            rows[la][-2] += 1
        else:
            loc = len(cards) + 1
            rows[la][-1] += 1
        units.append([la, expert, loc, rank, heat[la * experts + expert] if heat is not None else None])
    for r in rows:                               # pairs the ranking leaves out were never used: on disk
        r[-1] += experts - sum(r)
    sums = [sum(r[i] for r in rows) for i in range(len(cards) + 2)]
    return {**out, "by_layer": rows, "cards": [{**c, "held": n} for c, n in zip(cards, sums)],
            "ram": sums[-2], "disk": sums[-1], "usage": "counts" if heat is not None else "rank", "units": units}


def profile_path(args) -> str | None:
    """The ranking the engine keeps, else the one it started from."""
    args = [str(a) for a in args or []]
    for flag in ("--expert-profile-save", "--expert-profile"):
        if flag in args and args.index(flag) + 1 < len(args):
            p = args[args.index(flag) + 1]
            if os.path.isfile(p):
                return p
    return None


def profile_save_path(args) -> str | None:
    """The live histogram's path, even before the engine's first save creates the profile."""
    args = [str(a) for a in args or []]
    flag = "--expert-profile-save"
    if flag in args and args.index(flag) + 1 < len(args):
        return args[args.index(flag) + 1]
    return None


def usage_sidecar(args) -> str | None:
    """The live FREQ file the engine keeps: --expert-usage's own path, else .live beside --expert-profile-save's."""
    args = [str(a) for a in args or []]
    for flag in ("--expert-usage", "--expert-profile-save"):
        if flag in args and args.index(flag) + 1 < len(args):
            p = args[args.index(flag) + 1]
            return p if flag == "--expert-usage" else p + ".live"
    return None


class Experts:
    """place() of the running engine, recomputed when its log, profile, or newer live sidecar changes."""

    def __init__(self):
        self.lock = threading.Lock()
        self.counts_key = self.counts = None
        self.key = self.view = self.whole = None

    def get(self, log: str | None, start: int | None, args) -> dict:
        with self.lock:
            key = (log, start)
            if key != self.counts_key or not (self.counts and self.counts["done"]):
                if key != self.counts_key:
                    self.whole = None
                self.counts_key, self.counts = key, None
                if self.whole and self.whole[1]:
                    return whole_usage(self.whole[0], args)
                try:
                    with open(log or "", "rb") as f:
                        f.seek(int(start or 0))
                        text = f.read(HEAD_BYTES).decode("utf-8", "replace")
                    self.counts = start_counts(text)
                    if not self.counts:
                        view = whole_layers(text)
                        self.whole = (view, "warm-up window" in text) if view else None      # (all layers are in)
                except OSError:
                    pass
            if not self.counts:
                return whole_usage(self.whole[0], args) if self.whole else {"known": False}
            path = profile_path(args)
            try:
                at = os.path.getmtime(path) if path else None
            except OSError:
                path = at = None
            live = usage_sidecar(args) or (path + ".live" if path else None)
            try:
                live_at = os.path.getmtime(live) if live else None
            except OSError:
                live = live_at = None
            full = (key, path, at, live, live_at,
                    tuple(sorted((k, str(v)) for k, v in self.counts.items())))
            if full != self.key:
                ranking = read_ranking(path, True)
                live_heat = None
                if ranking and live and live_at is not None and (at is None or live_at >= at):
                    live_heat = read_live_usage(live, ranking[0], ranking[1])
                    if live_heat is not None:
                        ranking = (ranking[0], ranking[1], ranking[2], live_heat)
                elif not ranking and live and live_at is not None and self.counts.get("layers") and self.counts.get("experts"):
                    nl, ne = int(self.counts["layers"]), int(self.counts["experts"])
                    live_heat = read_live_usage(live, nl, ne)
                    if live_heat is not None:
                        synth = [(la, e) for e in range(ne) for la in range(nl)]
                        ranking = (nl, ne, synth, live_heat)
                view = {"known": True, "ranked_at": at, "live_at": live_at if live_heat is not None else None,
                        **place(self.counts, ranking)}
                self.key, self.view = full, view
            return self.view
