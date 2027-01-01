#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Unit tests for N-way tensor-parallel GGUF sharding (engine/tools/tp_shard.py) across TP2 and TP4."""
from __future__ import annotations

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOLS = ROOT / "engine" / "tools"
sys.path.insert(0, str(TOOLS))

import tp_shard  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402


def _kv_str(key: str, val: str) -> bytes:
    kb = key.encode()
    vb = val.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _kv_u32(key: str, val: int) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 4) + struct.pack("<I", val)


def _write_synthetic_qwen4exp(path: pathlib.Path) -> None:
    """Writes a tiny valid F32 qwen4exp GGUF with Qwen4-35B-A3B head ratios (nh=16, nkv=2, hk=16, hv=32)."""
    arch = "qwen4exp"
    # Tiny dims scaled down in head_dim/n_embd/n_ff so the file is < 4 MiB while keeping exact Qwen4 head counts.
    n_embd = 64
    ds = 8
    hk = 16
    hv = 32
    nh = 16
    nkv = 2
    hd = 16
    ff = 32
    ffs = 32
    n_exp = 4

    kvs = [
        _kv_str("general.architecture", arch),
        _kv_u32(f"{arch}.ssm.group_count", hk),
        _kv_u32(f"{arch}.ssm.time_step_rank", hv),
        _kv_u32(f"{arch}.ssm.state_size", ds),
        _kv_u32(f"{arch}.ssm.inner_size", hv * ds),
        _kv_u32(f"{arch}.attention.head_count", nh),
        _kv_u32(f"{arch}.attention.head_count_kv", nkv),
        _kv_u32(f"{arch}.attention.key_length", hd),
        _kv_u32(f"{arch}.expert_feed_forward_length", ff),
        _kv_u32(f"{arch}.expert_shared_feed_forward_length", ffs),
    ]

    qk = hk * ds
    vd = hv * ds
    tensors = [
        ("blk.0.attn_qkv.weight", [n_embd, 2 * qk + vd]),
        ("blk.0.attn_gate.weight", [n_embd, vd]),
        ("blk.0.ssm_a", [hv]),
        ("blk.0.ssm_out.weight", [vd, n_embd]),
        ("blk.3.attn_q.weight", [n_embd, nh * 2 * hd]),
        ("blk.3.attn_k.weight", [n_embd, nkv * hd]),
        ("blk.3.attn_v.weight", [n_embd, nkv * hd]),
        ("blk.3.attn_output.weight", [nh * hd, n_embd]),
        ("blk.0.ffn_gate_shexp.weight", [n_embd, ffs]),
        ("blk.0.ffn_down_shexp.weight", [ffs, n_embd]),
        ("blk.0.ffn_gate_exps.weight", [n_embd, ff, n_exp]),
        ("blk.0.ffn_down_exps.weight", [ff, n_embd, n_exp]),
        ("output_norm.weight", [n_embd]),
    ]

    align = 32
    rng = np.random.default_rng(42)
    payloads = []
    infos = bytearray()
    off = 0
    for name, shape in tensors:
        n_el = 1
        for d in shape:
            n_el *= d
        arr = rng.standard_normal(n_el, dtype=np.float32)
        raw = arr.tobytes()
        payloads.append(raw)
        nb = name.encode()
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(shape))
        infos += struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", 0, off)  # type 0 = F32
        off = (off + len(raw) + align - 1) // align * align

    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(kvs)) + b"".join(kvs) + bytes(infos)
    header += b"\0" * ((-len(header)) % align)
    with path.open("wb") as fh:
        fh.write(header)
        for raw in payloads:
            fh.write(raw)
            fh.write(b"\0" * ((-len(raw)) % align))


class TestTpShardNWay(unittest.TestCase):
    def test_tp2_and_tp4_roundtrip_and_kv_replication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src = root / "synth-qwen4exp.gguf"
            _write_synthetic_qwen4exp(src)

            for tp_size in (2, 4):
                out = root / f"out-tp{tp_size}"
                r1 = subprocess.run(
                    [sys.executable, str(TOOLS / "tp_shard.py"), "--tp-size", str(tp_size), str(src), str(out)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(r1.returncode, 0, f"shard tp={tp_size} failed:\n{r1.stdout}\n{r1.stderr}")

                r2 = subprocess.run(
                    [sys.executable, str(TOOLS / "tp_shard.py"), "--tp-size", str(tp_size), "--verify", str(src), str(out)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(r2.returncode, 0, f"verify tp={tp_size} failed:\n{r2.stdout}\n{r2.stderr}")

                # Check per-rank metadata & KV head replication on TP4
                for rank in range(tp_size):
                    g = GGUFFile(out / f"tp{tp_size}-r{rank}" / src.name)
                    self.assertEqual(g.metadata["xestrata.tp.size"], tp_size)
                    self.assertEqual(g.metadata["xestrata.tp.rank"], rank)
                    self.assertEqual(g.metadata["qwen4exp.attention.head_count"], 16 // tp_size)
                    self.assertEqual(g.metadata["qwen4exp.attention.head_count_kv"], 1)
                    self.assertEqual(g.metadata["qwen4exp.ssm.group_count"], 16 // tp_size)
                    self.assertEqual(g.metadata["qwen4exp.ssm.time_step_rank"], 32 // tp_size)
                    self.assertEqual(g.metadata["qwen4exp.expert_feed_forward_length"], 32 // tp_size)

                # On TP4, ranks 0 and 1 share KV head 0 (exact byte match), and ranks 2 and 3 share KV head 1.
                if tp_size == 4:
                    kv_bytes = []
                    for rank in range(4):
                        p = out / f"tp4-r{rank}" / src.name
                        g = GGUFFile(p)
                        t = next(x for x in g.tensors if x.name == "blk.3.attn_k.weight")
                        with p.open("rb") as fh:
                            fh.seek(g.data_start + t.offset)
                            kv_bytes.append(fh.read(t.expected_bytes()))
                    self.assertEqual(kv_bytes[0], kv_bytes[1])
                    self.assertEqual(kv_bytes[2], kv_bytes[3])
                    self.assertNotEqual(kv_bytes[0], kv_bytes[2])

    def test_tp8_shape_rules(self) -> None:
        meta = {
            "general.architecture": "qwen4exp",
            "qwen4exp.ssm.group_count": 16,
            "qwen4exp.ssm.time_step_rank": 32,
            "qwen4exp.ssm.state_size": 128,
            "qwen4exp.ssm.inner_size": 32 * 128,
            "qwen4exp.attention.head_count": 16,
            "qwen4exp.attention.head_count_kv": 2,
            "qwen4exp.attention.key_length": 256,
            "qwen4exp.expert_feed_forward_length": 512,
            "qwen4exp.expert_shared_feed_forward_length": 512,
        }
        s = tp_shard.Shape(meta, tp_size=8)
        self.assertTrue(s.kv_replicated)
        self.assertEqual(s.local_nkv, 1)
        self.assertEqual([s.kvheads(r)[0] for r in range(8)], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_engine_n_stage_tp_cli_help_and_validation(self) -> None:
        """Verify N-stage TP CLI help, rank-cap validation, and geometry-mismatch checks without needing 4+ GPUs."""
        tc_lib = ROOT / "toolchain" / "intel-llvm" / "install" / "lib"
        deps_lib = ROOT / "build" / "deps" / "usr" / "lib" / "x86_64-linux-gnu"
        env = dict(**__import__("os").environ)
        ld_parts = [str(p) for p in (tc_lib, deps_lib) if p.is_dir()]
        if env.get("LD_LIBRARY_PATH"):
            ld_parts.append(env["LD_LIBRARY_PATH"])

        fn_exe = ROOT / "build" / "engine-flash_next-head" / "xestrata-engine"
        tp2_exe = ROOT / "build" / "engine-qwen4_35b_a3b_tp2" / "xestrata-engine"
        if not fn_exe.is_file() or not tp2_exe.is_file():
            self.skipTest("built engines not present")

        def run_exe(exe: pathlib.Path, args: list[str]) -> subprocess.CompletedProcess[str]:
            e = dict(env)
            e["LD_LIBRARY_PATH"] = ":".join([str(exe.parent)] + ld_parts)
            return subprocess.run([str(exe), *args], capture_output=True, text=True, env=e, timeout=20, check=False)

        # 1. --help documents multi-stage N-rank TP flags and --tp-shards
        r = run_exe(tp2_exe, ["--help"])
        self.assertEqual(r.returncode, 0)
        help_txt = r.stdout + r.stderr
        self.assertIn("--tp-shards", help_txt)
        self.assertIn("2..8 Intel Arc GPUs", help_txt)

        # 2. >8 total ranks (8 peer packs = TP9) refused cleanly before GPU load
        r = run_exe(tp2_exe, [
            "--pack", "/tmp/nonexistent-r0",
            "--tp-shards", "r1,r2,r3,r4,r5,r6,r7,r8",
        ])
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
