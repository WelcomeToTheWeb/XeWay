# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Native-pack tensor-parallel halves: engine/tools/native_pack_half.py and xeway's tensor layout wiring."""
import hashlib
import importlib.machinery
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "engine/tools/native_pack_half.py"
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_tp", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_tp", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

A, B = "0000:03:00.0", "0000:07:00.0"
GiB = 2 ** 30
FAMILY = "qwen4-35b-autoround-native"
TOK = 26453
H, FF, FFS, HK, HV, DS, NH, NKV, HD, NE, DCONV = 128, 256, 256, 2, 4, 16, 4, 2, 32, 4, 4
QKV = 2 * HK * DS + HV * DS
VAL = HV * DS
AR4 = 0x58530006


def _bytes(n: int, seed: int = 0) -> bytes:
    a = (np.arange(n, dtype=np.uint64) * 37 + seed * 11 + 3) % 251
    return a.astype(np.uint8).tobytes()


def _dtype_size(kind: int) -> int:
    return {2: 4, 4: 2, 5: 2, 6: 34}[kind]


def _row_bytes(kind: int, cols: int) -> int:
    return cols // 32 * 34 if kind == 6 else cols * _dtype_size(kind)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _meta_text() -> list[tuple[str, str, str]]:
    return [
        ("general.architecture", "string", "qwen4exp"),
        ("general.name", "string", "synthetic native TP"),
        ("qwen4exp.block_count", "u32", "4"),
        ("qwen4exp.nextn_predict_layers", "u32", "1"),
        ("qwen4exp.context_length", "u32", "4096"),
        ("qwen4exp.embedding_length", "u32", str(H)),
        ("qwen4exp.expert_count", "u32", str(NE)),
        ("qwen4exp.expert_used_count", "u32", "2"),
        ("qwen4exp.expert_feed_forward_length", "u32", str(FF)),
        ("qwen4exp.expert_shared_feed_forward_length", "u32", str(FFS)),
        ("qwen4exp.attention.head_count", "u32", str(NH)),
        ("qwen4exp.attention.head_count_kv", "u32", str(NKV)),
        ("qwen4exp.attention.key_length", "u32", str(HD)),
        ("qwen4exp.attention.value_length", "u32", str(HD)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", "f32", "1e-06"),
        ("qwen4exp.full_attention_interval", "u32", "4"),
        ("qwen4exp.attention.indexer.head_count", "u32", "2"),
        ("qwen4exp.attention.indexer.key_length", "u32", "16"),
        ("qwen4exp.hyper_connection.count", "u32", "4"),
        ("qwen4exp.hyper_connection.low_rank", "u32", "16"),
        ("qwen4exp.ssm.conv_kernel", "u32", str(DCONV)),
        ("qwen4exp.ssm.group_count", "u32", str(HK)),
        ("qwen4exp.ssm.inner_size", "u32", str(VAL)),
        ("qwen4exp.ssm.state_size", "u32", str(DS)),
        ("qwen4exp.ssm.time_step_rank", "u32", str(HV)),
        ("qwen4exp.ple.format", "string", "Q8_0"),
    ]


def build_source_pack(root: Path) -> Path:
    """A small synthetic Qwen4 native pack with all TP cut kinds, AR4 experts and a Q8_0 MTP runtime."""
    src = root / "pack"
    src.mkdir(parents=True)
    meta = _meta_text()
    (src / "model.meta").write_text("\n".join(f"{k} {t} {v}" for k, t, v in meta) + "\n", encoding="utf-8")
    # (name, kind, ne0, ne1, bytes)
    tensors = [
        ("token_embd.weight", 4, H, 8, _bytes(H * 8 * 2, 1)),
        ("output.weight", 6, H, 8, _bytes(H // 32 * 34 * 8, 2)),
        ("output_hc_norm.weight", 2, H, 0, _bytes(H * 4, 3)),
        ("blk.0.hc_attn_down.weight", 4, H, 4, _bytes(H * 4 * 2, 4)),
        ("blk.0.hc_attn_norm.weight", 2, H, 0, _bytes(H * 4, 5)),
        ("blk.0.ffn_gate_inp.weight", 4, H, NE, _bytes(H * NE * 2, 6)),
        ("blk.0.ffn_gate_shexp.weight", 6, H, FFS, _bytes(H // 32 * 34 * FFS, 7)),
        ("blk.0.ffn_up_shexp.weight", 6, H, FFS, _bytes(H // 32 * 34 * FFS, 8)),
        ("blk.0.ffn_down_shexp.weight", 6, FFS, H, _bytes(FFS // 32 * 34 * H, 9)),
        ("blk.0.ssm_a", 2, HV, 0, _bytes(HV * 4, 10)),
        ("blk.0.ssm_dt.bias", 2, HV, 0, _bytes(HV * 4, 11)),
        ("blk.0.ssm_conv1d.weight", 2, DCONV, QKV, _bytes(DCONV * QKV * 4, 12)),
        ("blk.0.ssm_beta.weight", 4, H, HV, _bytes(H * HV * 2, 13)),
        ("blk.0.ssm_alpha.weight", 4, H, HV, _bytes(H * HV * 2, 14)),
        ("blk.0.attn_qkv.weight", 6, H, QKV, _bytes(H // 32 * 34 * QKV, 15)),
        ("blk.0.attn_gate.weight", 6, H, HV * DS, _bytes(H // 32 * 34 * HV * DS, 16)),
        ("blk.0.ssm_out.weight", 4, VAL, H, _bytes(VAL * H * 2, 17)),
        ("blk.3.attn_q.weight", 6, H, NH * 2 * HD, _bytes(H // 32 * 34 * NH * 2 * HD, 18)),
        ("blk.3.attn_k.weight", 6, H, NKV * HD, _bytes(H // 32 * 34 * NKV * HD, 19)),
        ("blk.3.attn_v.weight", 6, H, NKV * HD, _bytes(H // 32 * 34 * NKV * HD, 20)),
        ("blk.3.attn_output.weight", 6, NH * HD, H, _bytes(NH * HD // 32 * 34 * H, 21)),
        ("blk.3.ffn_down_shexp.weight", 6, FFS, H, _bytes(FFS // 32 * 34 * H, 22)),
    ]
    dense = src / "dense.bin"
    rows = []
    pool = 0
    with open(dense, "wb") as fh:
        for name, kind, ne0, ne1, data in tensors:
            pad = (-fh.tell()) % 64
            fh.write(b"\0" * pad)
            off = fh.tell()
            fh.write(data)
            doff = (pool + 63) // 64 * 64
            pool = doff + len(data)
            rows.append(f"{name} 0 {kind} {off} {len(data)} {doff} {len(data)} {ne0} {ne1} "
                        "0 0 1 0 0 0 0 0 0 0")
    pool = (pool + 63) // 64 * 64
    (src / "index.txt").write_text("# strata pack index v3 -- synthetic\n"
                                   f"# align 64 pool {pool} tensors {len(rows)}\n" + "\n".join(rows) + "\n")
    # AR4 experts: h=H, ff=FF, 2 layers x NE experts
    rowb = 66
    gate = FF * (H // 128) * rowb
    down = H * (FF // 128) * rowb
    blob = gate + gate + down
    (src / "experts.bin").write_bytes(_bytes(2 * NE * blob, 30))
    (src / "native_experts.txt").write_text(
        f"# xestrata native experts xs1: layer gu_type d_type offset blob_bytes (n_expert {NE}, total {2 * NE * blob}; "
        f"AutoRound4={AR4})\n"
        f"0 {AR4} {AR4} 0 {blob}\n"
        f"1 {AR4} {AR4} {NE * blob} {blob}\n")
    # MTP runtime: dense.txt/dense.bin + q8_0 experts
    mtp = src / "mtp-rt"
    mtp.mkdir()
    mtp_table = [
        ("fc_embedding.weight", "q8_0", H, H),
        ("fc_hidden.weight", "q8_0", H, H),
        ("pre_fc_norm_embedding.weight", "f32", 1, H),
        ("self_attn.q_proj.weight", "q8_0", NH * 2 * HD, H),
        ("self_attn.k_proj.weight", "q8_0", NKV * HD, H),
        ("self_attn.v_proj.weight", "q8_0", NKV * HD, H),
        ("self_attn.o_proj.weight", "q8_0", H, NH * HD),
        ("self_attn.q_norm.weight", "f32", 1, HD),
        ("mlp.gate.weight", "bf16", NE, H),
        ("mlp.shared_expert_gate.weight", "bf16", 1, H),
        ("mlp.shared_expert.gate_proj.weight", "q8_0", FF, H),
        ("mlp.shared_expert.up_proj.weight", "q8_0", FF, H),
        ("mlp.shared_expert.down_proj.weight", "q8_0", H, FF),
    ]
    lines = []
    off = 0
    with open(mtp / "dense.bin", "wb") as fh:
        for i, (name, kind, r, c) in enumerate(mtp_table):
            if kind == "q8_0":
                n = r * (c // 32) * 34
            elif kind == "bf16":
                n = r * c * 2
            else:
                n = r * c * 4
            data = _bytes(n, 40 + i)
            pad = (-off) % 256
            fh.write(b"\0" * pad)
            off += pad
            fh.write(data)
            lines.append(f"{name} {kind} {r} {c} {off} {n}")
            off += n
    (mtp / "dense.txt").write_text("\n".join(lines) + "\n")
    mtp_blob = 3 * H * FF * 34 // 32
    (mtp / "experts.bin").write_bytes(_bytes(NE * mtp_blob, 60))
    (mtp / "format.txt").write_text("q8_0\n")
    # shared files
    ple = src / "ple.bin"
    ple.write_bytes(_bytes(96, 70))
    vision = src / "vision.safetensors"
    vision.write_bytes(_bytes(64, 71))
    (src / "tokenizer").mkdir()
    (src / "tokenizer" / "vocab.json").write_bytes(b"{}\n")
    files = []
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src).as_posix()
            if rel != "xeway_model.json":
                files.append({"path": rel, "bytes": p.stat().st_size, "sha256": _sha(p)})
    manifest = {
        "format": "xeway-native-auto-round-v1", "version": 1,
        "source": {"repository": "synthetic"},
        "config": {"hidden_size": H, "num_hidden_layers": 3, "num_experts": NE,
                   "num_experts_per_tok": 2, "moe_intermediate_size": 256, "vocab_size": 8},
        "quantization": {"experts": {"formats": {"AutoRound4": {"ggml_type": AR4, "roles": 6, "bytes": 2 * NE * blob}}}},
        "dense": {"file": "dense.bin", "index": "index.txt", "pool_bytes": pool, "tensors": len(rows),
                  "q8_0_native_rows": sum(1 for t in tensors if t[1] == 6),
                  "q8_0_bytes": sum(len(t[4]) for t in tensors if t[1] == 6)},
        "experts": {"file": "experts.bin", "layout": "native_experts.txt", "format": "AutoRound4",
                    "formats": {"AutoRound4": {"ggml_type": AR4, "roles": 6, "bytes": 2 * NE * blob}},
                    "layers": 2, "experts_per_layer": NE, "bytes": 2 * NE * blob},
        "ple": {"file": "ple.bin", "format": "Q8_0", "bytes": ple.stat().st_size},
        "mtp": {"status": "ready", "dir": "mtp-rt", "dense_tensors": len(mtp_table), "dense_bytes": off,
                "experts_format": "Q8_0", "experts_bytes": NE * mtp_blob},
        "vision": {"status": "ready", "file": "vision.safetensors", "bytes": vision.stat().st_size},
        "tokenizer": {"status": "ready", "dir": "tokenizer", "files": ["vocab.json"]},
        "files": files,
    }
    (src / "xeway_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return src


def parse_index(pack: Path) -> dict[str, dict]:
    rows = {}
    for ln in (pack / "index.txt").read_text().splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split()
        rows[f[0]] = {"kind": int(f[2]), "src_off": int(f[3]), "src_bytes": int(f[4]),
                      "dst_off": int(f[5]), "dst_bytes": int(f[6]), "ne0": int(f[7]), "ne1": int(f[8])}
    return rows


def tensor_bytes(pack: Path, name: str) -> bytes:
    r = parse_index(pack)[name]
    with open(pack / "dense.bin", "rb") as fh:
        fh.seek(r["src_off"])
        return fh.read(r["src_bytes"])


class NativePackHalfTool(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = build_source_pack(self.root)
        self.h0, self.h1 = self.root / "pack-tp2-r0", self.root / "pack-tp2-r1"
        r = subprocess.run([sys.executable, str(TOOL), "--pack", str(self.src), "--out", str(self.h0), str(self.h1)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            self.fail(f"native_pack_half failed:\n{r.stdout}\n{r.stderr}")

    def test_meta_halved_and_manifest_derived(self):
        def meta(pack):
            out = {}
            for ln in (pack / "model.meta").read_text().splitlines():
                if ln.startswith("#") or not ln.strip():
                    continue
                k, t, v = ln.split(None, 2)
                out[k] = v
            return out
        m0, ms = meta(self.h0), meta(self.src)
        for k in ("qwen4exp.attention.head_count", "qwen4exp.attention.head_count_kv",
                  "qwen4exp.ssm.group_count", "qwen4exp.ssm.time_step_rank", "qwen4exp.ssm.inner_size",
                  "qwen4exp.expert_feed_forward_length", "qwen4exp.expert_shared_feed_forward_length"):
            self.assertEqual(int(m0[k]), int(ms[k]) // 2, k)
        self.assertEqual(m0["qwen4exp.embedding_length"], ms["qwen4exp.embedding_length"])
        man = json.loads((self.h0 / "xeway_model.json").read_text())
        self.assertEqual(man["tp"]["rank"], 0)
        self.assertEqual(man["tp"]["size"], 2)
        self.assertEqual(man["tp"]["source_manifest_sha256"], _sha(self.src / "xeway_model.json"))
        entries = {f["path"]: f for f in man["files"]}
        for rel in ("dense.bin", "index.txt", "experts.bin", "native_experts.txt", "model.meta",
                    "mtp-rt/dense.bin", "mtp-rt/dense.txt", "mtp-rt/experts.bin"):
            self.assertEqual(entries[rel]["bytes"], (self.h0 / rel).stat().st_size, rel)
            self.assertEqual(entries[rel]["sha256"], _sha(self.h0 / rel), rel)
        # shared entries keep the source hashes and are symlinks
        for rel in ("ple.bin", "vision.safetensors", "tokenizer"):
            self.assertTrue((self.h0 / rel).is_symlink(), rel)
            self.assertEqual((self.h0 / rel).resolve(), (self.src / rel).resolve(), rel)
        self.assertEqual(man["dense"]["q8_0_native_rows"],
                         sum(1 for r in parse_index(self.h0).values() if r["kind"] == 6))
        self.assertEqual(man["experts"]["bytes"], 2 * NE * 25344)
        self.assertEqual(man["experts"]["formats"]["AutoRound4"]["bytes"], 2 * NE * 25344)
        self.assertEqual(man["mtp"]["experts_bytes"], NE * (3 * H * FF * 34 // 32 // 2))

    def test_dense_cuts_follow_tp_shard_rules(self):
        idx = parse_index(self.h0)
        src_idx = parse_index(self.src)
        # whole copies
        for name in ("token_embd.weight", "output_hc_norm.weight", "blk.0.hc_attn_down.weight",
                     "blk.0.hc_attn_norm.weight", "blk.0.ffn_gate_inp.weight", "output.weight"):
            self.assertEqual(tensor_bytes(self.h0, name), tensor_bytes(self.src, name), name)
            self.assertEqual((idx[name]["ne0"], idx[name]["ne1"]),
                             (src_idx[name]["ne0"], src_idx[name]["ne1"]), name)
        # contiguous rows (attn_q): 256 -> 128 rows
        s, o = tensor_bytes(self.src, "blk.3.attn_q.weight"), tensor_bytes(self.h0, "blk.3.attn_q.weight")
        rb = H // 32 * 34
        self.assertEqual((idx["blk.3.attn_q.weight"]["ne0"], idx["blk.3.attn_q.weight"]["ne1"]), (H, 128))
        self.assertEqual(o, s[:128 * rb])
        s1 = tensor_bytes(self.h1, "blk.3.attn_q.weight")
        self.assertEqual(s1, s[128 * rb:])
        # k/v rows 64 -> 32
        s, o = tensor_bytes(self.src, "blk.3.attn_k.weight"), tensor_bytes(self.h0, "blk.3.attn_k.weight")
        self.assertEqual(o, s[:32 * rb])
        self.assertEqual(tensor_bytes(self.h1, "blk.3.attn_k.weight"), s[32 * rb:])
        # kind 6 columns (attn_output: 128 cols -> 64; 4 blocks -> 2 blocks per row)
        s, o = tensor_bytes(self.src, "blk.3.attn_output.weight"), tensor_bytes(self.h0, "blk.3.attn_output.weight")
        arr = np.frombuffer(s, dtype=np.uint8).reshape(H, 4 * 34)
        codes = arr[:, :4 * 32].reshape(H, 4, 32)
        scales = arr[:, 4 * 32:].reshape(H, 4, 2)
        want0 = np.concatenate([codes[:, :2].reshape(H, 64), scales[:, :2].reshape(H, 4)], axis=1).tobytes()
        want1 = np.concatenate([codes[:, 2:].reshape(H, 64), scales[:, 2:].reshape(H, 4)], axis=1).tobytes()
        self.assertEqual(o, want0)
        self.assertEqual(tensor_bytes(self.h1, "blk.3.attn_output.weight"), want1)
        self.assertEqual((idx["blk.3.attn_output.weight"]["ne0"], idx["blk.3.attn_output.weight"]["ne1"]), (64, H))
        # GDN qkv non-contiguous rows: rank 0 [0..15, 32..47, 64..79, 96..111]
        s = tensor_bytes(self.src, "blk.0.attn_qkv.weight")
        rows0 = list(range(0, 16)) + list(range(32, 48)) + list(range(64, 80)) + list(range(96, 112))
        one = H // 32 * 34
        want = b"".join(s[r * one:(r + 1) * one] for r in rows0)
        self.assertEqual(tensor_bytes(self.h0, "blk.0.attn_qkv.weight"), want)
        self.assertEqual(idx["blk.0.attn_qkv.weight"]["ne1"], 64)
        # GDN alpha/beta: rows = vheads(0) = [0, 2]
        s = tensor_bytes(self.src, "blk.0.ssm_alpha.weight")
        rw = H * 2
        self.assertEqual(tensor_bytes(self.h0, "blk.0.ssm_alpha.weight"), s[0:rw] + s[2 * rw:3 * rw])
        self.assertEqual(tensor_bytes(self.h1, "blk.0.ssm_alpha.weight"), s[rw:2 * rw] + s[3 * rw:4 * rw])
        # ssm_a elements: [0, 2] and [1, 3]
        a = np.frombuffer(tensor_bytes(self.src, "blk.0.ssm_a"), dtype=np.float32)
        b0 = np.frombuffer(tensor_bytes(self.h0, "blk.0.ssm_a"), dtype=np.float32)
        b1 = np.frombuffer(tensor_bytes(self.h1, "blk.0.ssm_a"), dtype=np.float32)
        np.testing.assert_array_equal(b0, a[[0, 2]])
        np.testing.assert_array_equal(b1, a[[1, 3]])
        self.assertEqual(idx["blk.0.ssm_a"]["ne0"], 2)
        self.assertEqual(idx["blk.0.ssm_a"]["ne1"], 0)
        # ssm_conv1d rows use the same qkv selector
        s = tensor_bytes(self.src, "blk.0.ssm_conv1d.weight")
        rb = DCONV * 4
        want = b"".join(s[r * rb:(r + 1) * rb] for r in rows0)
        self.assertEqual(tensor_bytes(self.h0, "blk.0.ssm_conv1d.weight"), want)
        self.assertEqual(idx["blk.0.ssm_conv1d.weight"]["ne1"], 64)
        # ssm_out raw columns = vheads(0)*DS = [0..15, 32..47]
        a = np.frombuffer(tensor_bytes(self.src, "blk.0.ssm_out.weight"), dtype=np.uint16).reshape(H, VAL)
        cols0 = list(range(0, 16)) + list(range(32, 48))
        cols1 = list(range(16, 32)) + list(range(48, 64))
        np.testing.assert_array_equal(
            np.frombuffer(tensor_bytes(self.h0, "blk.0.ssm_out.weight"), dtype=np.uint16).reshape(H, len(cols0)),
            a[:, cols0])
        np.testing.assert_array_equal(
            np.frombuffer(tensor_bytes(self.h1, "blk.0.ssm_out.weight"), dtype=np.uint16).reshape(H, len(cols1)),
            a[:, cols1])
        # shared expert rows and kind-6 down columns
        s = tensor_bytes(self.src, "blk.0.ffn_gate_shexp.weight")
        self.assertEqual(tensor_bytes(self.h0, "blk.0.ffn_gate_shexp.weight"), s[:FFS // 2 * one])
        self.assertEqual(tensor_bytes(self.h1, "blk.0.ffn_gate_shexp.weight"), s[FFS // 2 * one:])
        self.assertEqual(idx["blk.0.ffn_down_shexp.weight"]["ne0"], FFS // 2)
        self.assertEqual(idx["blk.0.ffn_down_shexp.weight"]["ne1"], H)

    def test_experts_split_exact_half_blobs(self):
        txt0 = (self.h0 / "native_experts.txt").read_text().splitlines()
        txt1 = (self.h1 / "native_experts.txt").read_text().splitlines()
        self.assertIn(f"n_expert {NE}", txt0[0])
        self.assertIn("total 202752", txt0[0])
        self.assertEqual(txt0[1], f"0 {AR4} {AR4} 0 25344")
        self.assertEqual(txt0[2], f"1 {AR4} {AR4} 101376 25344")
        self.assertEqual(txt1[1:], txt0[1:])
        self.assertEqual((self.h0 / "experts.bin").stat().st_size, 2 * NE * 25344)
        self.assertEqual((self.h1 / "experts.bin").stat().st_size, 2 * NE * 25344)
        # first expert of layer 0: gate/up first or second half rows, down first or second half columns
        src = (self.src / "experts.bin").read_bytes()
        blob = 3 * 16896
        e = src[:blob]
        gate, up, down = e[:16896], e[16896:2 * 16896], e[2 * 16896:]
        g0 = (self.h0 / "experts.bin").read_bytes()[:25344]
        g1 = (self.h1 / "experts.bin").read_bytes()[:25344]
        hb = 128 * 66
        want_g0 = gate[:hb] + up[:hb]
        want_g1 = gate[hb:] + up[hb:]
        # down: rows=H=128, full cols=FF=256=2 blocks -> half 1 block (66 B per row)
        darr = np.frombuffer(down, dtype=np.uint8).reshape(H, 2, 66)
        self.assertEqual(g0[:2 * hb], want_g0)
        self.assertEqual(g1[:2 * hb], want_g1)
        self.assertEqual(g0[2 * hb:], np.ascontiguousarray(darr[:, 0:1, :]).tobytes())
        self.assertEqual(g1[2 * hb:], np.ascontiguousarray(darr[:, 1:2, :]).tobytes())

    def test_mtp_split(self):
        def table(pack):
            out = {}
            for ln in (pack / "mtp-rt" / "dense.txt").read_text().splitlines():
                f = ln.split()
                out[f[0]] = {"kind": f[1], "rows": int(f[2]), "cols": int(f[3]),
                             "off": int(f[4]), "bytes": int(f[5])}
            return out
        s, t0, t1 = table(self.src), table(self.h0), table(self.h1)
        self.assertEqual((t0["self_attn.q_proj.weight"]["rows"], t0["self_attn.q_proj.weight"]["cols"]),
                         (NH * HD, H))
        self.assertEqual((t1["self_attn.q_proj.weight"]["rows"], t1["self_attn.q_proj.weight"]["cols"]),
                         (NH * HD, H))
        self.assertEqual((t0["self_attn.o_proj.weight"]["rows"], t0["self_attn.o_proj.weight"]["cols"]),
                         (H, NH * HD // 2))
        self.assertEqual(t0["fc_embedding.weight"], {**s["fc_embedding.weight"],
                                                     "off": t0["fc_embedding.weight"]["off"],
                                                     "bytes": t0["fc_embedding.weight"]["bytes"]})
        # exact row/column data checks
        def dat(pack, t):
            path = pack / "mtp-rt" / "dense.bin"
            with open(path, "rb") as fh:
                fh.seek(t["off"])
                return fh.read(t["bytes"])
        srcq = dat(self.src, s["self_attn.q_proj.weight"])
        rb = H // 32 * 34
        self.assertEqual(dat(self.h0, t0["self_attn.q_proj.weight"]),
                         srcq[:(NH * HD) * rb])
        self.assertEqual(dat(self.h1, t1["self_attn.q_proj.weight"]),
                         srcq[(NH * HD) * rb:])
        srco = dat(self.src, s["self_attn.o_proj.weight"])
        arr = np.frombuffer(srco, dtype=np.uint8).reshape(H, (NH * HD) // 32, 34)
        self.assertEqual(dat(self.h0, t0["self_attn.o_proj.weight"]),
                         np.ascontiguousarray(arr[:, :arr.shape[1] // 2, :]).tobytes())
        self.assertEqual(dat(self.h1, t1["self_attn.o_proj.weight"]),
                         np.ascontiguousarray(arr[:, arr.shape[1] // 2:, :]).tobytes())
        # experts: half size; rank 0 has the first ff rows of the interleaved gate/up and half blocks of down
        full = 3 * H * FF * 34 // 32
        self.assertEqual((self.h0 / "mtp-rt" / "experts.bin").stat().st_size, NE * full // 2)
        self.assertEqual((self.h1 / "mtp-rt" / "experts.bin").stat().st_size, NE * full // 2)
        self.assertEqual((self.h0 / "mtp-rt" / "format.txt").read_text(), "q8_0\n")
        srcb = (self.src / "mtp-rt" / "experts.bin").read_bytes()[:full]
        r0 = (self.h0 / "mtp-rt" / "experts.bin").read_bytes()[:full // 2]
        gc_n = 2 * FF * (H // 32) * 32
        dc_n = H * (FF // 32) * 32
        gs_n = 2 * FF * (H // 32) * 2
        ds_n = H * (FF // 32) * 2
        gc = np.frombuffer(srcb[:gc_n], dtype=np.uint8).reshape(2 * FF, H // 32, 32)
        dc = np.frombuffer(srcb[gc_n:gc_n + dc_n], dtype=np.uint8).reshape(H, FF // 32, 32)
        gs = np.frombuffer(srcb[gc_n + dc_n:gc_n + dc_n + gs_n], dtype=np.uint8).reshape(2 * FF, H // 32, 2)
        ds = np.frombuffer(srcb[-ds_n:], dtype=np.uint8).reshape(H, FF // 32, 2)
        want = b"".join([
            np.ascontiguousarray(gc[:FF]).tobytes(),
            np.ascontiguousarray(dc[:, :FF // 64]).tobytes(),
            np.ascontiguousarray(gs[:FF]).tobytes(),
            np.ascontiguousarray(ds[:, :FF // 64]).tobytes(),
        ])
        self.assertEqual(r0, want)

    def test_refuses_incomplete_pack(self):
        bad = self.root / "bad"
        bad.mkdir()
        r = subprocess.run([sys.executable, str(TOOL), "--pack", str(bad), "--out",
                            str(self.root / "b0"), str(self.root / "b1")], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a complete XeWay native pack", r.stderr)


class NativeTensorLayout(unittest.TestCase):
    """xeway's tensor layout wiring for a native pack (no GPU)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cards, self.layers = X._intel_cards, X.model_layers
        X._intel_cards = lambda: [(A, "/sys/a"), (B, "/sys/b")]
        X.model_layers = lambda cfg: 40
        self.addCleanup(setattr, X, "_intel_cards", self.cards)
        self.addCleanup(setattr, X, "model_layers", self.layers)
        self.pack = build_source_pack(self.root / "models" / "intel-native")
        self.rel = self.root / "release" / "xeway-test"
        (self.rel / "engine").mkdir(parents=True)
        (self.rel / "tools").mkdir(parents=True)
        (self.rel / "engine" / "strata").write_bytes(b"E")
        (self.rel / "engine" / X.TP_ENGINE).write_bytes(b"T")
        (self.rel / "tools" / "native_pack_half.py").symlink_to(TOOL)
        (self.rel / "BUILDINFO").write_text(
            "release: xeway-test\ngeometry: qwen4_35b_a3b\nfeatures: tensor-parallel tensor-cache tensor-save\n")
        self.cfg = {"exe": str(self.rel / "engine" / "strata"), "gpu_pci": A, "parallel": 2,
                    "args": ["--pack", str(self.pack), "--mtp", str(self.pack / "mtp-rt"),
                             "--max-context", "4096", "--vram-reserve-mib", "512"],
                    "env": {}, "xeway": {"family": FAMILY}}

    def test_catalog_and_choices_offer_all_five_layouts(self):
        e = X.variant(FAMILY)
        self.assertFalse(e.get("no_tensor"))
        self.assertFalse(e.get("no_helper"))
        self.assertTrue(X.tp_family(e))
        choices, why = X.layout_choices({"id": "x", "cfg": self.cfg})
        self.assertEqual(choices, list(X.LAYOUTS))
        self.assertEqual(why, "")

    def test_helper_layout_shapes_native_config(self):
        cfg = X.layout_cfg(self.cfg, "helper", helper_mib=6000, cards=[A, B])
        self.assertEqual(X.layout_of(cfg)["layout"], "helper")
        self.assertEqual(X.arg_of(cfg, "--expert-cache-device1"), "6000")
        self.assertEqual(cfg["gpu_pci"], A)
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertEqual(X.arg_of(cfg, "--pack"), str(self.pack))
        back = X.undo_layout(cfg)
        self.assertEqual(sorted(back["args"]), sorted(self.cfg["args"]))
        self.assertEqual(back["env"], self.cfg["env"])
        self.assertEqual(back["gpu_pci"], self.cfg["gpu_pci"])

    def test_tensor_pairs_on_four_six_eight_cards(self):
        # xeway pairs cards for the tensor layout (the 2-card pair is hardware-qualified; larger counts are
        # code/unit-covered here, not claimed as measured)
        fake = [f"0000:{i:02x}:00.0" for i in range(1, 9)]
        old_cards = X._intel_cards
        X._intel_cards = lambda: [(c, f"/sys/{i}") for i, c in enumerate(fake)]
        try:
            X.make_tp_halves({"id": "x", "cfg": self.cfg}, say=lambda s: None)
            with mock.patch.object(X, "tp_missing", lambda c: []), \
                    mock.patch.object(X, "model_need", lambda m: {"resident": 20 * GiB}):
                for n, pairs in ((4, 2), (6, 3), (8, 4)):
                    cards = fake[:n]
                    cfg = X.layout_cfg(dict(self.cfg, gpu_pci=cards[0]), "tensor", cards=cards)
                    reps = cfg["replicas"]
                    self.assertEqual(len(reps), pairs, n)
                    self.assertEqual([r["gpus"] for r in reps],
                                     [cards[i:i + 2] for i in range(0, n, 2)], n)
                    self.assertNotIn("ONEAPI_DEVICE_SELECTOR", cfg["env"])
                    self.assertEqual(X.arg_of(cfg, "--tp-device"), cards[1])
                    self.assertEqual(X.arg_of(cfg, "--tp-pack"), str(self.pack) + "-tp2-r1")
                    self.assertTrue(cfg["exe"].endswith(X.TP_ENGINE))
                    back = X.undo_layout(cfg)
                    self.assertEqual(sorted(back["args"]), sorted(self.cfg["args"]))
        finally:
            X._intel_cards = old_cards

    def test_tp_fit_smaller_vram_shapes(self):
        X.make_tp_halves({"id": "x", "cfg": self.cfg}, say=lambda s: None)
        # The synthetic pack is tiny; use an AR4-sized sparse half pack for the fit formula: GPU 0 holds the
        # 8.30 GB expert half beside the 3.18 GB dense half, so 16 GiB fails at 131K x 2 while 24 GiB fits.
        half = self.root / "small-vram-half"
        half.mkdir()
        rows = [f"{i} 1481834502 1481834502 {i * 256 * 811008} 811008" for i in range(40)]
        (half / "native_experts.txt").write_text(
            f"# xestrata native experts xs1: ... (n_expert 256, total {40 * 256 * 811008})\n" + "\n".join(rows) + "\n")
        with open(half / "dense.bin", "wb") as fh:
            fh.truncate(3183968000)
        cfg = X.layout_cfg(self.cfg, "tensor", cards=[A, B])
        with mock.patch.object(X, "tp_halves", lambda c: {"pack": [str(half), str(half)], "native": [],
                                                          "mtp": [None, None]}):
            ft16 = X.tp_fit(cfg, ctx=131072, par=2, card=16 * GiB)
            self.assertFalse(ft16["fits"])
            ft24 = X.tp_fit(cfg, ctx=131072, par=2, card=24 * GiB)
            self.assertTrue(ft24["fits"])

    def test_tp_halves_uses_native_pack_half_dirs(self):
        h = X.tp_halves(self.cfg)
        self.assertEqual(h["native"], [])
        self.assertEqual(h["pack"], [str(self.pack) + "-tp2-r0", str(self.pack) + "-tp2-r1"])
        self.assertEqual(h["mtp"], [str(self.pack) + "-tp2-r0/mtp-rt", str(self.pack) + "-tp2-r1/mtp-rt"])
        miss = X.tp_missing(self.cfg)
        self.assertTrue(any("halves" in m for m in miss), miss)
        self.assertFalse(any("tensor-parallel engine" in m for m in miss), miss)

    def test_make_tp_halves_and_layout_round_trip(self):
        said = []
        self.assertTrue(X.make_tp_halves({"id": "x", "cfg": self.cfg}, say=said.append))
        h0, h1 = self.pack.parent / (self.pack.name + "-tp2-r0"), self.pack.parent / (self.pack.name + "-tp2-r1")
        self.assertTrue((h0 / "xeway_model.json").is_file() and (h1 / "xeway_model.json").is_file())
        self.assertTrue(any("halves are ready" in s for s in said))
        self.assertEqual(X.tp_missing(self.cfg), [])
        cfg = X.layout_cfg(self.cfg, "tensor", cards=[A, B])
        self.assertEqual(cfg["exe"], str(self.rel / "engine" / X.TP_ENGINE))
        self.assertEqual(X.arg_of(cfg, "--pack"), str(h0))
        self.assertEqual(X.arg_of(cfg, "--tp-pack"), str(h1))
        self.assertEqual(X.arg_of(cfg, "--mtp"), str(h0 / "mtp-rt"))
        self.assertEqual(X.arg_of(cfg, "--tp-mtp"), str(h1 / "mtp-rt"))
        self.assertEqual(X.arg_of(cfg, "--tp-device"), B)
        self.assertIsNone(X.arg_of(cfg, "--native"))
        self.assertIsNone(X.arg_of(cfg, "--tp-native"))
        self.assertIsNone(X.arg_of(cfg, "--ple-gguf"))
        self.assertEqual(X.layout_of(cfg)["layout"], "tensor")
        self.assertEqual(X.layout_of(cfg)["cards"], [A, B])
        self.assertEqual(cfg["env"]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertEqual(cfg["env"]["XESTRATA_TP_BF16"], "1")
        self.assertEqual(cfg["env"]["STRATA_PREFILL_MMQ"], "1")
        self.assertIn("--no-prefill-borrow", cfg["args"])
        back = X.undo_layout(cfg)
        self.assertEqual(sorted(back["args"]), sorted(self.cfg["args"]))
        self.assertEqual(back["exe"], self.cfg["exe"])
        self.assertEqual(back["gpu_pci"], self.cfg["gpu_pci"])
        self.assertNotIn("XESTRATA_TP_BF16", back["env"])
        self.assertEqual(back["env"], self.cfg["env"])

    def test_tp_fit_reads_half_pack(self):
        X.make_tp_halves({"id": "x", "cfg": self.cfg}, say=lambda s: None)
        cfg = X.layout_cfg(self.cfg, "tensor", cards=[A, B])
        ft = X.tp_fit(cfg, card=32 * GiB)
        self.assertIsNotNone(ft)
        self.assertEqual(ft["experts"], NE * 2)   # n_expert x layers of the half pack
        self.assertTrue(ft["fits"])


if __name__ == "__main__":
    unittest.main()
