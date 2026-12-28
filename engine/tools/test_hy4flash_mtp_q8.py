# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only unit tests for engine/tools/hy4flash_mtp_q8.py (no real weights or GPU)."""
from __future__ import annotations

import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

TOOLS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import gguf_reader as R  # noqa: E402
import hy4flash_mtp_q8 as M  # noqa: E402


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    # Round-to-nearest-even BF16
    u16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype("<u2")
    return u16.tobytes()


def _write_synthetic_hy4_gguf(path: pathlib.Path, *, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Write a tiny synthetic hy_v4_flash GGUF v3 with blk.1.* BF16 NextN tensors (block_count=2, nextn=1)."""
    kvs = [
        ("general.architecture", 8, M._pack_string("hy_v4_flash")),
        ("hy_v4_flash.block_count", 4, struct.pack("<I", 2)),
        ("hy_v4_flash.nextn_predict_layers", 4, struct.pack("<I", 1)),
        ("hy_v4_flash.embedding_length", 4, struct.pack("<I", 64)),
        ("hy_v4_flash.engram.token_map", 9, struct.pack("<IQ", 4, 4) + struct.pack("<4I", 0, 1, 2, 3)),
    ]
    tensors_spec = [
        ("blk.0.attn_norm.weight", [64], M.TYPE_F32),
        ("blk.1.nextn.eh_proj.weight", [128, 64], M.TYPE_BF16),
        ("blk.1.attn_q_a.weight", [64, 32], M.TYPE_BF16),
        ("blk.1.ffn_gate_exps.weight", [64, 32, 4], M.TYPE_BF16),
        ("blk.1.ffn_up_exps.weight", [64, 32, 4], M.TYPE_BF16),
        ("blk.1.ffn_down_exps.weight", [32, 64, 4], M.TYPE_BF16),
        ("blk.1.indexer.attn_k.weight", [64, 32], M.TYPE_BF16),
        ("blk.1.attn_norm.weight", [64], M.TYPE_F32),
    ]
    arrays: dict[str, np.ndarray] = {}
    blobs: list[tuple[str, list[int], int, bytes, int]] = []
    off = 0
    for name, shape, tid in tensors_spec:
        arr = rng.normal(0.0, 0.5, size=int(np.prod(shape))).astype(np.float32)
        arrays[name] = arr
        raw = _f32_to_bf16_bytes(arr) if tid == M.TYPE_BF16 else arr.astype("<f4").tobytes()
        off += M._pad(off)
        blobs.append((name, shape, tid, raw, off))
        off += len(raw)

    hdr = bytearray()
    hdr += struct.pack("<IIQQ", R.GGUF_MAGIC, 3, len(blobs), len(kvs))
    for k, vt, raw in kvs:
        hdr += M._pack_string(k) + struct.pack("<I", vt) + raw
    for name, shape, tid, _raw, toff in blobs:
        hdr += M._pack_string(name) + struct.pack("<I", len(shape))
        for d in shape:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tid, toff)
    hdr += b"\x00" * M._pad(len(hdr))
    with path.open("wb") as fh:
        fh.write(hdr)
        pos = 0
        for _name, _shape, _tid, raw, toff in blobs:
            if toff > pos:
                fh.write(b"\x00" * (toff - pos))
                pos = toff
            fh.write(raw)
            pos += len(raw)
    return arrays


class Hy4FlashMtpQ8Test(unittest.TestCase):
    def test_q8_0_round_trip_and_zero_block(self):
        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 1.0, size=32 * 16).astype(np.float32)
        x[:32] = 0.0
        raw = M.quantize_q8_0(x)
        self.assertEqual(len(raw), 16 * 34)
        y = M.dequantize_q8_0(raw)
        self.assertTrue(np.all(y[:32] == 0.0))
        rel_err = np.max(np.abs(x[32:] - y[32:])) / np.max(np.abs(x[32:]))
        self.assertLess(rel_err, 0.015)

    def test_q5_0_round_trip_and_zero_block(self):
        rng = np.random.default_rng(456)
        x = rng.normal(0.0, 1.0, size=32 * 16).astype(np.float32)
        x[:32] = 0.0
        raw = M.quantize_q5_0(x)
        self.assertEqual(len(raw), 16 * 22)
        y = M.dequantize_q5_0(raw)
        self.assertTrue(np.all(y[:32] == 0.0))
        rel_err = np.max(np.abs(x[32:] - y[32:])) / np.max(np.abs(x[32:]))
        self.assertLess(rel_err, 0.06)

    def test_synthetic_gguf_conversion_q5_0_and_q8_0(self):
        rng = np.random.default_rng(789)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as td:
            root = pathlib.Path(td)
            src = root / "synth-00001-of-00002.gguf"
            arrays = _write_synthetic_hy4_gguf(src, rng=rng)

            for exp_type, exp_name in (("q5_0", "Q5_0"), ("q8_0", "Q8_0")):
                dst = root / f"mtp-{exp_type}.gguf"
                res = M.convert_hy4flash_mtp(src, dst, expert_type=exp_type, quiet=True)
                self.assertEqual(res["block"], 1)
                self.assertEqual(res["tensors"], 7)
                self.assertEqual(res["quantized"], 5)

                out_g = R.GGUFFile(dst)
                self.assertEqual(out_g.metadata["general.architecture"], "hy_v4_flash")
                self.assertEqual(out_g.metadata["general.type"], "mtp")
                self.assertNotIn("hy_v4_flash.engram.token_map", out_g.metadata)
                by_name = {t.name: t for t in out_g.tensors}
                self.assertNotIn("blk.0.attn_norm.weight", by_name)
                self.assertEqual(by_name["blk.1.nextn.eh_proj.weight"].type_name, "Q8_0")
                self.assertEqual(by_name["blk.1.attn_q_a.weight"].type_name, "Q8_0")
                self.assertEqual(by_name["blk.1.ffn_gate_exps.weight"].type_name, exp_name)
                self.assertEqual(by_name["blk.1.ffn_up_exps.weight"].type_name, exp_name)
                self.assertEqual(by_name["blk.1.ffn_down_exps.weight"].type_name, exp_name)
                self.assertEqual(by_name["blk.1.indexer.attn_k.weight"].type_name, "BF16")
                self.assertEqual(by_name["blk.1.attn_norm.weight"].type_name, "F32")

                # Verify dequantized values match original weights closely
                with dst.open("rb") as fh:
                    t_eh = by_name["blk.1.nextn.eh_proj.weight"]
                    fh.seek(out_g.data_start + t_eh.offset)
                    got_eh = M.dequantize_q8_0(fh.read(t_eh.expected_bytes()))
                    self.assertLess(np.max(np.abs(got_eh - arrays["blk.1.nextn.eh_proj.weight"])), 0.05)

                    t_ex = by_name["blk.1.ffn_gate_exps.weight"]
                    fh.seek(out_g.data_start + t_ex.offset)
                    raw_ex = fh.read(t_ex.expected_bytes())
                    got_ex = M.dequantize_q5_0(raw_ex) if exp_type == "q5_0" else M.dequantize_q8_0(raw_ex)
                    self.assertLess(np.max(np.abs(got_ex - arrays["blk.1.ffn_gate_exps.weight"])), 0.15)


if __name__ == "__main__":
    unittest.main()
