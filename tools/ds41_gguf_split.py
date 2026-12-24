#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash's measured split: the dense path, the Engram table and the routed experts of a GGUF build.

    ds41_gguf_split.py hf:OWNER/REPO/PATH-00001-of-0000N.gguf [...] [--json]
    ds41_gguf_split.py /models/unsloth-DeepSeek-V4.1-Flash-1214-UD-IQ1_S/\
        DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf

A DS4.1 build is 100-400 GiB of routed experts around a 6-16 GiB dense path, and XeWay's catalog stores that split per
quant (xeway's "split_gib") because the fit depends on it: the dense weights and the KV must be in VRAM, the experts
may live in a VRAM tier, in RAM or in the file.  This reads every shard's header (HTTP range requests over the Hub, or
local files) and sums each tensor's bytes by role, using ggml's block geometry: "dense" (attention, the shared experts,
the embeddings and the head), "engram" (the per-layer token table), "experts" (ffn_*_exps).  A header needs a few MB;
no weights are fetched.

The numbers land in docs/DEEPSEEK_V41_FLASH_1214_IMPLEMENTATION.md, measured 2026-12-23.
"""
import argparse
import json
import re
import struct
import sys
import urllib.request

# ggml types: (elements per block, bytes per block), as engine/include/strata/artifact/gguf_reader.hpp's block_geometry
BLOCK = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
}
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


class Source:
    """A file's bytes, fetched in growing chunks: a local path, a URL, or hf:OWNER/REPO/PATH."""

    def __init__(self, path: str):
        if path.startswith("hf:"):
            owner, repo, rest = path[3:].split("/", 2)
            path = f"https://huggingface.co/{owner}/{repo}/resolve/main/{rest}"
        self.path, self.buf, self.url = path, b"", path.startswith("http")
        self.f = None if self.url else open(path, "rb")

    def need(self, end: int) -> None:
        while len(self.buf) < end:
            want = max(end - len(self.buf), len(self.buf), 1 << 20)
            if self.url:
                req = urllib.request.Request(self.path, headers={
                    "Range": f"bytes={len(self.buf)}-{len(self.buf) + want - 1}", "User-Agent": "xeway-ds41-split"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    chunk = r.read()
            else:
                chunk = self.f.read(want)
            if not chunk:
                raise EOFError("the file ended inside its header")
            self.buf += chunk


class Reader:
    def __init__(self, src: Source):
        self.s, self.o = src, 0

    def take(self, n: int) -> bytes:
        self.s.need(self.o + n)
        b = self.s.buf[self.o:self.o + n]
        self.o += n
        return b

    def u(self, fmt: str):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.u("Q")).decode("utf-8", "replace")

    def value(self, t: int):
        scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in scal:
            return self.u(scal[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u("I"), self.u("Q")
            if et in scal and n > 64:               # long numeric arrays: skip the bytes
                self.take(n * struct.calcsize(scal[et]))
                return f"<array {n}>"
            if et == 8 and n > 64:
                for _ in range(n):
                    self.string()
                return f"<array {n} strings>"
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown metadata type {t}")


def header(path: str) -> dict:
    """A GGUF file's metadata and tensor table (names, dims, type, offset), without its weights."""
    r = Reader(Source(path))
    if r.take(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    _version, n_t, n_kv = r.u("I"), r.u("Q"), r.u("Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(r.u("I"))
    tensors = []
    for _ in range(n_t):
        name = r.string()
        dims = [r.u("Q") for _ in range(r.u("I"))]
        t, off = r.u("I"), r.u("Q")
        tensors.append({"name": name, "dims": dims, "type": t, "offset": off})
    return {"meta": meta, "tensors": tensors}


def role(name: str) -> str:
    if "per_layer_token_embd" in name:
        return "engram"
    if "_exps" in name:
        return "experts"
    return "dense"                                  # attention, the shared expert, the embeddings and the head


def nbytes(t: dict) -> int:
    if t["type"] not in BLOCK:
        raise KeyError(f"{t['name']}: ggml type {t['type']} has no block geometry here")
    _n, be, bb = BLOCK[t["type"]]
    el = 1
    for d in t["dims"]:
        el *= d
    if el % be:
        raise ValueError(f"{t['name']}: {el} elements is not whole {be}-element blocks")
    return el // be * bb


def shards(first: str) -> list[str]:
    """Every shard of the build `first` names: its own name, or the '<stem>-0000i-of-0000N.gguf' set beside it."""
    m = SHARD.search(first)
    if not m:
        return [first]
    n = int(m.group(2))
    return [SHARD.sub(f"-{i:05d}-of-{m.group(2)}.gguf", first) for i in range(1, n + 1)]


def split(first: str) -> dict:
    """The build's bytes by role, its shard count and the metadata keys that identify it."""
    total = {"dense": 0, "engram": 0, "experts": 0, "other": 0}
    types, meta, n_tensors = {}, {}, 0
    for path in shards(first):
        h = header(path)
        meta.update({k: v for k, v in h["meta"].items() if not k.startswith(("tokenizer.", "split."))})
        for t in h["tensors"]:
            b = nbytes(t)
            total[role(t["name"])] += b
            name = BLOCK[t["type"]][0] if t["type"] in BLOCK else f"type{t['type']}"
            types[name] = types.get(name, 0) + b
            n_tensors += 1
    arch = meta.get("general.architecture")
    if arch != "deepseek41":
        raise ValueError(f"{first}: general.architecture {arch!r}, not deepseek41")
    return {"file": first, "shards": len(shards(first)), "tensors": n_tensors, "arch": arch,
            "layers": meta.get("deepseek41.block_count"), "experts": meta.get("deepseek41.expert_count"),
            "context": meta.get("deepseek41.context_length"), "roles": total, "types": types, "meta": meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", nargs="+", help="a build's first shard: hf:OWNER/REPO/PATH, a URL, or a local path")
    ap.add_argument("--json", action="store_true", help="the whole result as JSON")
    a = ap.parse_args()
    out = []
    for first in a.first:
        try:
            s = split(first)
        except (OSError, ValueError, KeyError, EOFError) as e:
            print(f"{first}: {e}", file=sys.stderr)
            return 1
        out.append(s)
        if not a.json:
            r = s["roles"]
            gib = 2 ** 30
            print(f"{first}  ({s['shards']} shards, {s['tensors']} tensors, {s['layers']} blocks, "
                  f"{s['experts']} experts, context {s['context']})")
            print(f"  dense    {r['dense'] / gib:9.2f} GiB")
            print(f"  engram   {r['engram'] / gib:9.2f} GiB")
            print(f"  experts  {r['experts'] / gib:9.2f} GiB")
            print(f"  types    " + ", ".join(f"{k} {v / gib:.1f}" for k, v in
                                             sorted(s["types"].items(), key=lambda kv: -kv[1])))
    if a.json:
        json.dump(out, sys.stdout, indent=1)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
