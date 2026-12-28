#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Split a Qwen4 XeWay native pack into the two halves of the tensor-parallel layout.

Each GPU of the tensor-parallel layout runs every layer on half of every projection's width, exactly like the
GGUF halves tools/tp_shard.py writes: half the attention heads (and KV head), half the GDN heads (with their conv
channels and state), and half of every expert's and shared expert's FFN width.  The two directories this tool
writes are ordinary XeWay native packs for the halved geometry (-DSTRATA_GEOMETRY=qwen4_35b_a3b_tp2):

  native_pack_half.py --pack SRC --out OUT0 OUT1

  dense.bin + index.txt           dense tensors cut (rows, columns or 1-D elements) by the tp_shard.py rules;
                                  native Q8_0 rows (kind 6) are cut by whole 32-value blocks; other tensors copied
  experts.bin + native_experts.txt every (layer, expert) blob cut by half the gate/up rows and down columns
  mtp-rt/                         the draft layer's dense tensors and expert blobs cut the same way
  model.meta                      the same keys with the halved shape values
  xeway_model.json                a derived manifest (written last: its presence marks a complete half)
  ple.bin, vision.safetensors, tokenizer/  symlinks to the source pack's unchanged files

The cuts keep whole quantization blocks and copy whole rows above the block level, so no weight is re-quantized.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import mmap
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

ALIGN = 64
MTP_ALIGN = 256
HALVED_META = {
    "qwen4exp.attention.head_count",
    "qwen4exp.attention.head_count_kv",
    "qwen4exp.ssm.group_count",
    "qwen4exp.ssm.time_step_rank",
    "qwen4exp.ssm.inner_size",
    "qwen4exp.expert_feed_forward_length",
    "qwen4exp.expert_shared_feed_forward_length",
}
# Raw index kinds (native writer): 2 = F32, 4 = BF16, 5 = F16.  Kind 6 is native Q8_0 rows (32-value blocks,
# each row: all block codes then all block fp16 scales); kind 0 is a quantized plane row copied whole.
RAW_ESZ = {2: 4, 4: 2, 5: 2}
# Expert format ggml type ids (tools/autoround_qwen4_native.py's EXPERT_FORMATS): (values/block, bytes/block).
EXPERT_BLOCK = {
    2: (32, 18),
    6: (32, 22),
    8: (32, 34),
    14: (256, 210),
    0x58530006: (128, 66),
    0x58530007: (128, 130),
    0x58530008: (128, 52),
    0x58530009: (128, 36),
}
# MTP runtime dense tensors cut in rows / columns (engine/tools/mtp_rt_half.py's sets).
MTP_ROWS = {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"}
MTP_COLS = {"self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight"}
# MTP runtime expert format -> (values/block, codes bytes/block, scale bytes/block).
MTP_FORMATS = {
    "q8_0": (32, 32, 2),
    "q4_0": (32, 16, 2),
    "q2_0": (64, 16, 2),
}


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def runs(items: list[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for i in items:
        if out and out[-1][0] + out[-1][1] == i:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


class Shape:
    """The model's head layout from the native pack's model.meta (the same cuts as tp_shard.py)."""

    def __init__(self, meta: dict[str, tuple[str, str]]):
        def u(key: str) -> int:
            if key not in meta:
                raise SystemExit(f"native_pack_half: model.meta has no {key}")
            typ, val = meta[key]
            if typ.startswith("array_"):
                raise SystemExit(f"native_pack_half: {key} is {typ}, expected a scalar")
            return int(val)

        self.hk = u("qwen4exp.ssm.group_count")
        self.hv = u("qwen4exp.ssm.time_step_rank")
        self.ds = u("qwen4exp.ssm.state_size")
        self.nh = u("qwen4exp.attention.head_count")
        self.nkv = u("qwen4exp.attention.head_count_kv")
        self.hd = u("qwen4exp.attention.key_length")
        self.ff = u("qwen4exp.expert_feed_forward_length")
        self.ffs = u("qwen4exp.expert_shared_feed_forward_length")
        if any(x % 2 for x in (self.hk, self.hv, self.nh, self.nkv, self.ff, self.ffs)) or \
                u("qwen4exp.ssm.inner_size") != self.hv * self.ds or self.hv % self.hk:
            raise SystemExit("native_pack_half: the heads or widths do not halve")

    def kheads(self, c: int) -> list[int]:
        n = self.hk // 2
        return list(range(c * n, (c + 1) * n))

    def vheads(self, c: int) -> list[int]:
        own = set(self.kheads(c))
        return [h for h in range(self.hv) if h % self.hk in own]


def heads_rows(heads: list[int], width: int, base: int = 0) -> list[int]:
    return [base + h * width + i for h in heads for i in range(width)]


def rule(name: str, s: Shape, c: int):
    """('rows', row indices) / ('cols', element indices) / ('elems', indices) / None (copy whole)."""
    m = re.match(r"blk\.\d+\.(.+)$", name)
    if not m:
        return None
    t = m.group(1)
    kh, vh = s.kheads(c), s.vheads(c)
    qk = s.hk * s.ds
    if t == "attn_qkv_gate.weight":
        vd = s.hv * s.ds
        return "rows", (heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk) +
                        heads_rows(vh, s.ds, 2 * qk + vd))
    if t == "ssm_beta_alpha.weight":
        return "rows", vh + [s.hv + h for h in vh]
    if t == "attn_qkv.weight":
        return "rows", heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk)
    if t == "attn_gate.weight":
        return "rows", heads_rows(vh, s.ds)
    if t in ("ssm_alpha.weight", "ssm_beta.weight"):
        return "rows", vh
    if t == "ssm_conv1d.weight":
        return "rows", heads_rows(kh, s.ds) + heads_rows(kh, s.ds, qk) + heads_rows(vh, s.ds, 2 * qk)
    if t in ("ssm_a", "ssm_dt.bias"):
        return "elems", vh
    if t == "ssm_out.weight":
        return "cols", heads_rows(vh, s.ds)
    qh = list(range(c * s.nh // 2, (c + 1) * s.nh // 2))
    kv = list(range(c * s.nkv // 2, (c + 1) * s.nkv // 2))
    if t == "attn_q.weight":
        return "rows", heads_rows(qh, 2 * s.hd)
    if t in ("attn_k.weight", "attn_v.weight"):
        return "rows", heads_rows(kv, s.hd)
    if t == "attn_output.weight":
        return "cols", heads_rows(qh, s.hd)
    if t in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
        h = s.ffs // 2
        return "rows", list(range(c * h, (c + 1) * h))
    if t == "ffn_down_shexp.weight":
        h = s.ffs // 2
        return "cols", list(range(c * h, (c + 1) * h))
    return None


def read_meta(path: Path) -> tuple[list[str], dict[str, tuple[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    meta: dict[str, tuple[str, str]] = {}
    for ln in lines:
        if not ln.strip() or ln.startswith("#"):
            continue
        parts = ln.split(None, 2)
        if len(parts) < 3:
            raise SystemExit(f"native_pack_half: {path}: malformed line {ln!r}")
        meta[parts[0]] = (parts[1], parts[2])
    return lines, meta


def write_halved_meta(src: Path, dst: Path) -> None:
    lines, meta = read_meta(src)
    out = []
    for ln in lines:
        if not ln.strip() or ln.startswith("#"):
            out.append(ln)
            continue
        key, typ, val = ln.split(None, 2)
        if key in HALVED_META:
            try:
                n = int(val)
            except ValueError:
                raise SystemExit(f"native_pack_half: {key} is not an integer: {val!r}")
            if n % 2:
                raise SystemExit(f"native_pack_half: {key} = {n} does not halve")
            val = str(n // 2)
        out.append(f"{key} {typ} {val}")
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def parse_index(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split()
        if len(f) != 19:
            raise SystemExit(f"native_pack_half: {path}: index row has {len(f)} fields, expected 19: {ln[:80]}")
        row = {
            "name": f[0], "file": int(f[1]), "kind": int(f[2]),
            "src_off": int(f[3]), "src_bytes": int(f[4]), "dst_off": int(f[5]), "dst_bytes": int(f[6]),
            "ne0": int(f[7]), "ne1": int(f[8]), "extra": f[9:],
        }
        if row["file"] != 0:
            raise SystemExit(f"native_pack_half: {row['name']}: only file 0 (dense.bin) is supported, got {row['file']}")
        rows.append(row)
    return rows


def index_line(row: dict) -> str:
    return " ".join(map(str, [row["name"], row["file"], row["kind"], row["src_off"], row["src_bytes"],
                              row["dst_off"], row["dst_bytes"], row["ne0"], row["ne1"], *row["extra"]]))


class HalfFile:
    """One output file with an incremental SHA-256 and byte count."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = open(path, "wb")
        self.h = hashlib.sha256()
        self.bytes = 0
        self.sha256 = ""

    def write(self, data) -> None:
        if hasattr(data, "tobytes"):
            b = data.tobytes()
        elif isinstance(data, (bytes, bytearray, memoryview)):
            b = data
        else:
            b = bytes(data)
        self.fh.write(b)
        self.h.update(b)
        self.bytes += len(b)

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()
            self.sha256 = self.h.hexdigest()


class HalfDense:
    def __init__(self, out_dir: Path):
        self.file = HalfFile(out_dir / "dense.bin")
        self.rows: list[dict] = []
        self.pool = 0
        self.q8_count = 0
        self.q8_bytes = 0
        self.tensors = 0

    def _pad(self) -> None:
        pos = self.file.fh.tell()
        pad = (-pos) % ALIGN
        if pad:
            self.file.write(b"\0" * pad)

    def add_bytes(self, name: str, kind: int, data: bytes, ne0: int, ne1: int, extra: list[str]) -> None:
        self._pad()
        src_off = self.file.fh.tell()
        self.file.write(data)
        n = len(data)
        dst_off = align_up(self.pool)
        self.pool = dst_off + n
        self.rows.append({"name": name, "file": 0, "kind": kind, "src_off": src_off, "src_bytes": n,
                          "dst_off": dst_off, "dst_bytes": n, "ne0": ne0, "ne1": ne1, "extra": list(extra)})
        if kind == 6:
            self.q8_count += 1
            self.q8_bytes += n
        self.tensors += 1

    def add_stream(self, name: str, kind: int, mm, src_off: int, src_bytes: int, dst_bytes: int,
                   ne0: int, ne1: int, extra: list[str]) -> None:
        self._pad()
        off = self.file.fh.tell()
        chunk = 8 << 20
        for at in range(0, src_bytes, chunk):
            self.file.write(mm[src_off + at:src_off + min(src_bytes, at + chunk)])
        dst_off = align_up(self.pool)
        self.pool = dst_off + (dst_bytes if kind == 0 else src_bytes)
        self.rows.append({"name": name, "file": 0, "kind": kind, "src_off": off, "src_bytes": src_bytes,
                          "dst_off": dst_off, "dst_bytes": dst_bytes if kind == 0 else src_bytes,
                          "ne0": ne0, "ne1": ne1, "extra": list(extra)})
        if kind == 6:
            self.q8_count += 1
            self.q8_bytes += src_bytes
        self.tensors += 1

    def finish(self) -> None:
        self.file.close()
        self.pool = align_up(self.pool)
        with open(self.file.path.parent / "index.txt", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# strata pack index v3 -- generated by tools/native_pack_half.py\n")
            fh.write(f"# align {ALIGN} pool {self.pool} tensors {len(self.rows)}\n")
            for row in self.rows:
                fh.write(index_line(row) + "\n")


def split_raw(raw: bytes, kind: int, ne0: int, ne1: int, action: tuple, idx: list[int]) -> tuple[bytes, int, int]:
    if idx != sorted(set(idx)):
        raise SystemExit("native_pack_half: internal error: cut indices are not sorted and unique")
    typ = action[0]
    if typ == "rows":
        if ne1 <= 0:
            raise SystemExit("native_pack_half: a row cut on a 1-D tensor")
        if kind in RAW_ESZ:
            rb = ne0 * RAW_ESZ[kind]
        elif kind == 6:
            if ne0 % 32:
                raise SystemExit("native_pack_half: kind 6 row width is not a multiple of 32")
            rb = ne0 // 32 * 34
        else:
            raise SystemExit(f"native_pack_half: row cut of unsupported index kind {kind}")
        if len(raw) != rb * ne1:
            raise SystemExit(f"native_pack_half: row cut expected {rb * ne1} B, source has {len(raw)}")
        if idx and idx[-1] >= ne1:
            raise SystemExit(f"native_pack_half: row index {idx[-1]} out of range {ne1}")
        data = b"".join(raw[r * rb:(r + 1) * rb] for r in idx)
        return data, ne0, len(idx)
    if typ == "cols":
        if ne1 <= 0:
            raise SystemExit("native_pack_half: a column cut on a 1-D tensor")
        if idx and idx[-1] >= ne0:
            raise SystemExit(f"native_pack_half: column index {idx[-1]} out of range {ne0}")
        rr = runs(idx)
        if kind in RAW_ESZ:
            esz = RAW_ESZ[kind]
            if len(raw) != ne0 * ne1 * esz:
                raise SystemExit("native_pack_half: column cut byte count mismatch")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, ne0, esz)
            out = np.concatenate([arr[:, f:f + n, :].reshape(ne1, n * esz) for f, n in rr], axis=1)
            return np.ascontiguousarray(out).tobytes(), len(idx), ne1
        if kind == 6:
            if ne0 % 32:
                raise SystemExit("native_pack_half: kind 6 column width is not a multiple of 32")
            nb = ne0 // 32
            if len(raw) != ne1 * nb * 34:
                raise SystemExit("native_pack_half: kind 6 column cut byte count mismatch")
            br = []
            for f, n in rr:
                if f % 32 or n % 32:
                    raise SystemExit("native_pack_half: kind 6 column cut is not whole 32-value blocks")
                br.append((f // 32, n // 32))
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, nb * 34)
            codes = arr[:, :nb * 32].reshape(ne1, nb, 32)
            scales = arr[:, nb * 32:].reshape(ne1, nb, 2)
            c = np.concatenate([codes[:, f:f + n, :].reshape(ne1, n * 32) for f, n in br], axis=1)
            sc = np.concatenate([scales[:, f:f + n, :].reshape(ne1, n * 2) for f, n in br], axis=1)
            return np.ascontiguousarray(np.concatenate([c, sc], axis=1)).tobytes(), len(idx), ne1
        raise SystemExit(f"native_pack_half: column cut of unsupported index kind {kind}")
    if typ == "elems":
        if ne1 != 0 or kind not in RAW_ESZ:
            raise SystemExit(f"native_pack_half: element cut needs a 1-D raw vector (kind {kind}, ne1 {ne1})")
        esz = RAW_ESZ[kind]
        if len(raw) != ne0 * esz:
            raise SystemExit("native_pack_half: element cut byte count mismatch")
        if idx and idx[-1] >= ne0:
            raise SystemExit(f"native_pack_half: element index {idx[-1]} out of range {ne0}")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(ne0, esz)
        return np.ascontiguousarray(arr[idx]).tobytes(), len(idx), 0
    raise SystemExit(f"native_pack_half: unknown cut type {typ}")


def split_dense(src: Path, out_dirs: list[Path], s: Shape, no_hash: bool = False) -> tuple[list[HalfDense], dict]:
    rows = parse_index(src / "index.txt")
    outs = [HalfDense(d) for d in out_dirs]
    dense_path = src / "dense.bin"
    with open(dense_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for row in rows:
                name, kind, ne0, ne1 = row["name"], row["kind"], row["ne0"], row["ne1"]
                if row["src_off"] + row["src_bytes"] > len(mm):
                    raise SystemExit(f"native_pack_half: {name}: source span is beyond dense.bin")
                r0 = rule(name, s, 0)
                if r0 is None:
                    for out in outs:
                        out.add_stream(name, kind, mm, row["src_off"], row["src_bytes"], row["dst_bytes"],
                                       ne0, ne1, row["extra"])
                    continue
                if kind == 0:
                    raise SystemExit(f"native_pack_half: {name}: cannot cut index kind 0; build with --q8-dense")
                raw = mm[row["src_off"]:row["src_off"] + row["src_bytes"]]
                for c, out in enumerate(outs):
                    r = rule(name, s, c)
                    assert r is not None
                    data, nne0, nne1 = split_raw(raw, kind, ne0, ne1, r, r[1])
                    out.add_bytes(name, kind, data, nne0, nne1, row["extra"])
        finally:
            mm.close()
    for out in outs:
        out.file.close()
    info = []
    for out in outs:
        if no_hash:
            out.file.sha256 = ""
        info.append({"pool": out.pool if out.pool % ALIGN == 0 else align_up(out.pool),
                     "q8_count": out.q8_count, "q8_bytes": out.q8_bytes, "tensors": out.tensors,
                     "bytes": out.file.bytes, "sha256": out.file.sha256})
    for out in outs:
        out.finish()
    return outs, {"half": info}


def parse_expert_type(text: str) -> tuple[int, int]:
    """'gate,up' (xs3) or 'gu' (xs1); returns (gate_type, up_type)."""
    if "," in text:
        a, b = text.split(",", 1)
        return int(a), int(b)
    t = int(text)
    return t, t


def expert_row_bytes(tid: int, in_cols: int) -> tuple[int, int]:
    if tid not in EXPERT_BLOCK:
        raise SystemExit(f"native_pack_half: expert type {tid} is not one of the known formats {sorted(EXPERT_BLOCK)}")
    block, bb = EXPERT_BLOCK[tid]
    if in_cols % block:
        raise SystemExit(f"native_pack_half: expert width {in_cols} is not a multiple of {block} (type {tid})")
    return in_cols // block, bb


def split_experts(src: Path, out_dirs: list[Path], s: Shape) -> tuple[dict, dict]:
    path = src / "native_experts.txt"
    if not path.is_file():
        raise SystemExit(f"native_pack_half: {path} is missing")
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0] if lines and lines[0].startswith("#") else ""
    m = re.search(r"n_expert (\d+)", header)
    n_expert = int(m.group(1)) if m else None
    rows = []
    for ln in lines[1:] if header else lines:
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split()
        if len(f) < 5:
            raise SystemExit(f"native_pack_half: malformed native_experts.txt row: {ln!r}")
        gate_t, up_t = parse_expert_type(f[1])
        rows.append({"layer": int(f[0]), "gu_text": f[1], "gate_t": gate_t, "up_t": up_t, "down_t": int(f[2]),
                     "offset": int(f[3]), "blob": int(f[4])})
    if not rows:
        raise SystemExit("native_pack_half: native_experts.txt has no layers")
    if n_expert is None:
        mh = re.search(r"n_expert (\d+)", (src / "model.meta").read_text(encoding="utf-8"))
        if not mh:
            raise SystemExit("native_pack_half: cannot find n_expert in native_experts.txt/model.meta")
        n_expert = int(mh.group(1))
    h, ff = 2048, s.ff
    # role layouts are fixed by the model geometry (validated against the source blob size below)
    meta_lines, meta = read_meta(src / "model.meta")
    h = int(meta["qwen4exp.embedding_length"][1])
    mff = int(meta["qwen4exp.expert_feed_forward_length"][1])
    if ff != mff:
        ff = mff
    writers = [HalfFile(d / "experts.bin") for d in out_dirs]
    src_path = src / "experts.bin"
    with open(src_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            new_rows = {c: [] for c in range(2)}
            offs = [0, 0]
            totals = [0, 0]
            for row in rows:
                gt, ut, dt = row["gate_t"], row["up_t"], row["down_t"]
                nb_g, bb_g = expert_row_bytes(gt, h)
                nb_u, bb_u = expert_row_bytes(ut, h)
                nb_d, bb_d = expert_row_bytes(dt, ff)
                g_bytes = ff * nb_g * bb_g
                u_bytes = ff * nb_u * bb_u
                d_bytes = h * nb_d * bb_d
                if g_bytes + u_bytes + d_bytes != row["blob"]:
                    raise SystemExit(f"native_pack_half: layer {row['layer']}: blob {row['blob']} does not match "
                                     f"gate {g_bytes} + up {u_bytes} + down {d_bytes}")
                if ff % 2 or nb_d % 2:
                    raise SystemExit(f"native_pack_half: layer {row['layer']}: expert width/rows do not halve")
                start = row["offset"]
                count = n_expert * row["blob"]
                if start + count > len(mm):
                    raise SystemExit(f"native_pack_half: layer {row['layer']}: experts span is beyond experts.bin")

                def split_layer(mm, start=start, count=count, row=row, g_bytes=g_bytes, u_bytes=u_bytes,
                                d_bytes=d_bytes, nb_g=nb_g, nb_u=nb_u, nb_d=nb_d, bb_g=bb_g, bb_u=bb_u,
                                bb_d=bb_d, ff=ff, h=h):
                    layer = np.frombuffer(mm, dtype=np.uint8, count=count, offset=start).reshape(n_expert, row["blob"])
                    half_blob = None
                    for c in (0, 1):
                        gate = layer[:, :g_bytes].reshape(n_expert, ff, nb_g * bb_g)
                        gh = gate[:, c * (ff // 2):(c + 1) * (ff // 2), :].reshape(n_expert, -1)
                        up = layer[:, g_bytes:g_bytes + u_bytes].reshape(n_expert, ff, nb_u * bb_u)
                        uh = up[:, c * (ff // 2):(c + 1) * (ff // 2), :].reshape(n_expert, -1)
                        down = layer[:, g_bytes + u_bytes:g_bytes + u_bytes + d_bytes].reshape(
                            n_expert, h, nb_d, bb_d)
                        half_nb = nb_d // 2
                        dh = down[:, :, c * half_nb:(c + 1) * half_nb, :].reshape(n_expert, -1)
                        blob = np.concatenate([gh, uh, dh], axis=1).tobytes()
                        if len(blob) % n_expert:
                            raise SystemExit("native_pack_half: layer blob is not a whole expert count")
                        half_blob = len(blob) // n_expert
                        writers[c].write(blob)
                        new_rows[c].append(f"{row['layer']} {row['gu_text']} {row['down_t']} {offs[c]} {half_blob}")
                        totals[c] += len(blob)
                        offs[c] += len(blob)

                split_layer(mm)
        finally:
            mm.close()
    for c, w in enumerate(writers):
        w.close()
        hdr = header
        if hdr:
            if re.search(r"total \d+", hdr):
                hdr = re.sub(r"total \d+", f"total {totals[c]}", hdr)
            else:
                hdr = hdr + f" (total {totals[c]})"
        else:
            hdr = f"# xestrata native experts xs1: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {totals[c]})"
        with open(out_dirs[c] / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(hdr + "\n")
            for ln in new_rows[c]:
                fh.write(ln + "\n")
    return ({c: {"bytes": writers[c].bytes, "sha256": writers[c].sha256, "total": totals[c]} for c in (0, 1)},
            {"n_expert": n_expert, "layers": len(rows)})


def split_mtp(src: Path, out_dirs: list[Path], s: Shape) -> dict | None:
    rt = src / "mtp-rt"
    if not (rt / "dense.txt").is_file() or not (rt / "dense.bin").is_file() or not (rt / "experts.bin").is_file():
        return None
    lines = [ln for ln in (rt / "dense.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    table = []
    for ln in lines:
        f = ln.split()
        if len(f) != 6:
            raise SystemExit(f"native_pack_half: malformed mtp-rt/dense.txt row: {ln!r}")
        table.append({"name": f[0], "kind": f[1], "rows": int(f[2]), "cols": int(f[3]),
                      "off": int(f[4]), "bytes": int(f[5])})
    shape = {t["name"]: (t["rows"], t["cols"]) for t in table}
    ne, h = shape.get("mlp.gate.weight", (0, 0))
    if not ne or not h:
        raise SystemExit("native_pack_half: mtp-rt/dense.txt has no mlp.gate.weight")
    ff = shape.get("mlp.shared_expert.gate_proj.weight", (0, 0))[0]
    if not ff or ff % 2:
        raise SystemExit(f"native_pack_half: mtp-rt/dense.txt FFN width {ff} does not halve")
    # dense tensors
    for d in out_dirs:
        (d / "mtp-rt").mkdir(parents=True, exist_ok=True)
    writers = [HalfFile(d / "mtp-rt" / "dense.bin") for d in out_dirs]
    out_lines = [[], []]
    offs = [0, 0]
    with open(rt / "dense.bin", "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for t in table:
                name, kind, rows, cols = t["name"], t["kind"], t["rows"], t["cols"]
                raw = mm[t["off"]:t["off"] + t["bytes"]]
                if len(raw) != t["bytes"]:
                    raise SystemExit(f"native_pack_half: mtp-rt {name}: short source read")
                if name in MTP_ROWS:
                    if rows % 2:
                        raise SystemExit(f"native_pack_half: mtp-rt {name}: rows {rows} do not halve")
                    if len(raw) % rows:
                        raise SystemExit(f"native_pack_half: mtp-rt {name}: byte count is not a whole row count")
                    rb = len(raw) // rows
                    hrow = rows // 2
                    for c in (0, 1):
                        data = raw[c * hrow * rb:(c + 1) * hrow * rb]
                        pad = (-offs[c]) % MTP_ALIGN
                        writers[c].write(b"\0" * pad)
                        offs[c] += pad
                        writers[c].write(data)
                        out_lines[c].append(f"{name} {kind} {hrow} {cols} {offs[c]} {len(data)}")
                        offs[c] += len(data)
                    continue
                if name in MTP_COLS:
                    if kind != "q8_0" or cols % 64:
                        raise SystemExit(f"native_pack_half: mtp-rt {name}: columns {cols} {kind} do not halve in 32-value blocks")
                    nb = cols // 32
                    rb = nb * 34
                    if len(raw) != rows * rb:
                        raise SystemExit(f"native_pack_half: mtp-rt {name}: Q8_0 byte count mismatch")
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
                    hnb = nb // 2
                    for c in (0, 1):
                        data = np.ascontiguousarray(arr[:, c * hnb:(c + 1) * hnb, :]).tobytes()
                        pad = (-offs[c]) % MTP_ALIGN
                        writers[c].write(b"\0" * pad)
                        offs[c] += pad
                        writers[c].write(data)
                        out_lines[c].append(f"{name} {kind} {rows} {cols // 2} {offs[c]} {len(data)}")
                        offs[c] += len(data)
                    continue
                for c in (0, 1):
                    pad = (-offs[c]) % MTP_ALIGN
                    writers[c].write(b"\0" * pad)
                    offs[c] += pad
                    writers[c].write(raw)
                    out_lines[c].append(f"{name} {kind} {rows} {cols} {offs[c]} {len(raw)}")
                    offs[c] += len(raw)
        finally:
            mm.close()
    for c, w in enumerate(writers):
        w.close()
        (out_dirs[c] / "mtp-rt" / "dense.txt").write_text("\n".join(out_lines[c]) + "\n", encoding="utf-8")
    # expert blobs
    fmt_path = rt / "format.txt"
    fmt = fmt_path.read_text(encoding="utf-8").strip().lower() if fmt_path.is_file() else "q2_0"
    if fmt not in MTP_FORMATS:
        raise SystemExit(f"native_pack_half: unsupported mtp-rt expert format {fmt!r} (supported {sorted(MTP_FORMATS)})")
    block, cb, sb = MTP_FORMATS[fmt]
    if h % block or ff % block:
        raise SystemExit(f"native_pack_half: mtp-rt h={h} or ff={ff} is not a multiple of {block}")
    nb_h, nb_ff = h // block, ff // block
    if nb_ff % 2:
        raise SystemExit(f"native_pack_half: mtp-rt ff={ff} does not halve in whole {fmt} blocks")
    full_blob = 3 * h * ff * (cb + sb) // block
    src_experts = rt / "experts.bin"
    if src_experts.stat().st_size != ne * full_blob:
        raise SystemExit(f"native_pack_half: mtp-rt/experts.bin holds {src_experts.stat().st_size} B, "
                         f"expected {ne} x {full_blob} B for {fmt}")
    ew = [HalfFile(d / "mtp-rt" / "experts.bin") for d in out_dirs]
    def split_mtp_experts(mm, ne=ne, h=h, ff=ff, nb_h=nb_h, nb_ff=nb_ff, cb=cb, sb=sb, full_blob=full_blob):
        arr = np.frombuffer(mm, dtype=np.uint8).reshape(ne, full_blob)
        gu_codes_n = 2 * ff * nb_h * cb
        dn_codes_n = h * nb_ff * cb
        gu_scales_n = 2 * ff * nb_h * sb
        dn_scales_n = h * nb_ff * sb
        if gu_codes_n + dn_codes_n + gu_scales_n + dn_scales_n != full_blob:
            raise SystemExit("native_pack_half: mtp-rt blob layout size mismatch")
        seg = [arr[:, :gu_codes_n], arr[:, gu_codes_n:gu_codes_n + dn_codes_n],
               arr[:, gu_codes_n + dn_codes_n:gu_codes_n + dn_codes_n + gu_scales_n],
               arr[:, -dn_scales_n:]]
        half_nb = nb_ff // 2
        for c in (0, 1):
            gc = seg[0].reshape(ne, 2 * ff, nb_h, cb)[:, c * ff:(c + 1) * ff, :, :].reshape(ne, -1)
            dc = seg[1].reshape(ne, h, nb_ff, cb)[:, :, c * half_nb:(c + 1) * half_nb, :].reshape(ne, -1)
            gs = seg[2].reshape(ne, 2 * ff, nb_h, sb)[:, c * ff:(c + 1) * ff, :, :].reshape(ne, -1)
            ds = seg[3].reshape(ne, h, nb_ff, sb)[:, :, c * half_nb:(c + 1) * half_nb, :].reshape(ne, -1)
            blob = np.concatenate([gc, dc, gs, ds], axis=1)
            if blob.shape[1] != full_blob // 2:
                raise SystemExit("native_pack_half: mtp-rt half blob size mismatch")
            ew[c].write(blob)

    with open(src_experts, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            split_mtp_experts(mm)
        finally:
            mm.close()
    for c, w in enumerate(ew):
        w.close()
    for extra in sorted(rt.iterdir()):
        if extra.name in ("dense.bin", "dense.txt", "experts.bin", "format.txt"):
            continue
        if extra.is_file():
            for d in out_dirs:
                dst = d / "mtp-rt" / extra.name
                if not dst.exists():
                    shutil.copyfile(extra, dst)
    for d in out_dirs:
        if fmt_path.is_file():
            shutil.copyfile(fmt_path, d / "mtp-rt" / "format.txt")
    return {"dense_bytes": writers[0].bytes, "dense_sha256": writers[0].sha256,
            "experts_bytes": ew[0].bytes, "experts_sha256": ew[0].sha256,
            "format": fmt, "n_expert": ne, "h": h, "ff": ff}


def write_half_manifests(src: Path, out_dirs: list[Path], s: Shape, meta_sha: list[str],
                         dense_info: dict, experts_info: dict, mtp_info: dict | None,
                         no_hash: bool = False) -> None:
    src_manifest_path = src / "xeway_model.json"
    src_raw = src_manifest_path.read_bytes()
    src_manifest_sha = hashlib.sha256(src_raw).hexdigest()
    src_manifest = json.loads(src_raw.decode("utf-8"))
    src_files = {f["path"]: f for f in src_manifest.get("files", [])}
    shared = set()
    for f in src_manifest.get("files", []):
        p = f["path"]
        if p not in ("dense.bin", "index.txt", "experts.bin", "native_experts.txt", "model.meta") and \
                not p.startswith("mtp-rt/"):
            shared.add(p)
    # manifest entries for files written per rank
    for c, d in enumerate(out_dirs):
        new_paths = list(d.glob("mtp-rt/*")) + [d / "dense.bin", d / "index.txt", d / "experts.bin",
                                               d / "native_experts.txt", d / "model.meta"]
        new_entries = {}
        for p in new_paths:
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(d).as_posix()
            if rel in ("dense.bin", "index.txt", "experts.bin", "native_experts.txt", "model.meta") or \
                    rel.startswith("mtp-rt/"):
                if rel == "dense.bin":
                    sha = dense_info["half"][c]["sha256"]
                elif rel == "experts.bin":
                    sha = experts_info[c]["sha256"]
                elif rel == "model.meta":
                    sha = meta_sha[c]
                elif rel.startswith("mtp-rt/") and mtp_info is not None:
                    if rel == "mtp-rt/dense.bin":
                        sha = mtp_info["dense_sha256"]
                    elif rel == "mtp-rt/experts.bin":
                        sha = mtp_info["experts_sha256"]
                    else:
                        if no_hash:
                            sha = ""
                        else:
                            h = hashlib.sha256()
                            with open(p, "rb") as fh:
                                for chunk in iter(lambda: fh.read(8 << 20), b""):
                                    h.update(chunk)
                            sha = h.hexdigest()
                else:
                    if no_hash:
                        sha = ""
                    else:
                        h = hashlib.sha256()
                        with open(p, "rb") as fh:
                            for chunk in iter(lambda: fh.read(8 << 20), b""):
                                h.update(chunk)
                        sha = h.hexdigest()
                new_entries[rel] = {"path": rel, "bytes": p.stat().st_size, "sha256": sha}
        files = []
        for f in src_manifest.get("files", []):
            rel = f["path"]
            if rel in new_entries:
                files.append(new_entries.pop(rel))
            elif rel in shared and (d / rel).exists():
                files.append(copy.deepcopy(f))
        files.extend(new_entries[p] for p in sorted(new_entries))
        half = copy.deepcopy(src_manifest)
        cfg = half.get("config")
        if isinstance(cfg, dict) and isinstance(cfg.get("moe_intermediate_size"), int):
            cfg["moe_intermediate_size"] = cfg["moe_intermediate_size"] // 2
        half["files"] = files
        q = half.get("quantization", {}).get("experts", {})
        if isinstance(q, dict):
            formats = q.get("formats")
            if isinstance(formats, dict):
                for info in formats.values():
                    if isinstance(info, dict) and isinstance(info.get("bytes"), int):
                        info["bytes"] = info["bytes"] // 2
            if isinstance(q.get("bytes"), int):
                q["bytes"] = q["bytes"] // 2
        experts = half.get("experts")
        if isinstance(experts, dict):
            if isinstance(experts.get("bytes"), int):
                experts["bytes"] = experts["bytes"] // 2
            formats = experts.get("formats")
            if isinstance(formats, dict):
                for info in formats.values():
                    if isinstance(info, dict) and isinstance(info.get("bytes"), int):
                        info["bytes"] = info["bytes"] // 2
        dense = half.get("dense")
        if isinstance(dense, dict):
            dense["pool_bytes"] = dense_info["half"][c]["pool"]
            dense["q8_0_native_rows"] = dense_info["half"][c]["q8_count"]
            dense["q8_0_bytes"] = dense_info["half"][c]["q8_bytes"]
            dense["tensors"] = dense_info["half"][c]["tensors"]
            dense["bytes"] = dense_info["half"][c]["bytes"]
        if mtp_info is not None and isinstance(half.get("mtp"), dict):
            half["mtp"]["dense_bytes"] = mtp_info["dense_bytes"]
            half["mtp"]["experts_bytes"] = mtp_info["experts_bytes"]
        half["tp"] = {
            "rank": c,
            "size": 2,
            "geometry": "qwen4_35b_a3b_tp2",
            "source_pack": str(src.resolve()),
            "source_manifest_sha256": src_manifest_sha,
            "halved_model_meta_keys": sorted(HALVED_META),
            "note": "derived tensor-parallel half; weights are bit-identical cuts of the source native pack",
        }
        (d / "xeway_model.json").write_text(json.dumps(half, indent=2) + "\n", encoding="utf-8")


def link_shared(src: Path, out_dirs: list[Path]) -> None:
    for name in ("ple.bin", "vision.safetensors", "tokenizer"):
        p = src / name
        if not p.exists():
            continue
        target = p.resolve()
        for d in out_dirs:
            dst = d / name
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            elif dst.is_dir():
                shutil.rmtree(dst)
            os.symlink(target, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True, help="source XeWay native pack directory")
    ap.add_argument("--out", type=Path, nargs=2, required=True, metavar=("HALF0", "HALF1"))
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 of the derived split files")
    a = ap.parse_args()
    src = a.pack.resolve()
    if not (src / "xeway_model.json").is_file() or not (src / "model.meta").is_file() or \
            not (src / "dense.bin").is_file() or not (src / "index.txt").is_file() or \
            not (src / "experts.bin").is_file() or not (src / "native_experts.txt").is_file():
        raise SystemExit(f"native_pack_half: {src} is not a complete XeWay native pack")
    out_dirs = [p.resolve() for p in a.out]
    if len(set(out_dirs)) != 2 or src in out_dirs:
        raise SystemExit("native_pack_half: --out needs two distinct directories other than --pack")
    for d in out_dirs:
        d.mkdir(parents=True, exist_ok=True)
    _, meta = read_meta(src / "model.meta")
    shape = Shape(meta)
    dense_info = None
    # dense first; keep HalfDense objects closed by split_dense
    outs, dense_sizes = split_dense(src, out_dirs, shape, no_hash=a.no_hash)
    dense_info = dense_sizes
    for c, d in enumerate(out_dirs):
        write_halved_meta(src / "model.meta", d / "model.meta")
    meta_sha = []
    for d in out_dirs:
        if a.no_hash:
            meta_sha.append("")
        else:
            h = hashlib.sha256((d / "model.meta").read_bytes()).hexdigest()
            meta_sha.append(h)
    experts_info, experts_meta = split_experts(src, out_dirs, shape)
    mtp_info = split_mtp(src, out_dirs, shape)
    link_shared(src, out_dirs)
    write_half_manifests(src, out_dirs, shape, meta_sha, dense_info, experts_info, mtp_info, no_hash=a.no_hash)
    print(f"native_pack_half: {src.name} -> {out_dirs[0].name}, {out_dirs[1].name}: "
          f"dense {dense_info['half'][0]['bytes']} B/half, experts {experts_info[0]['bytes']} B/half, "
          f"mtp {'%d B/half' % mtp_info['dense_bytes'] if mtp_info else 'absent'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
