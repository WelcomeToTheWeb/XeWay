# SPDX-License-Identifier: LGPL-3.0-or-later
"""Numerical Pixtral CPU tests against an independent tiny NumPy reference.

Run with the built reader as the first argument, or set XESTRATA_VISION_BIN. The test writes only to a temporary
directory and uses XESTRATA_VISION_CPU_I8=0 (BF16 weights, FP32 activations).
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

BINARY = Path(os.environ.get("XESTRATA_VISION_BIN", sys.argv[1] if len(sys.argv) > 1 else ""))
C, HEADS, HD, FFN, LAYERS = 8, 2, 4, 12, 2
PATCH, MERGE, DIM, LONGEST = 2, 2, 12, 16
THETA, EPS = 100.0, 1e-5
MEAN = np.array([0.4, 0.5, 0.6], dtype=np.float32)
STD = np.array([0.25, 0.5, 0.75], dtype=np.float32)


def f32(value):
    return np.float32(value)


def bf16(array):
    """Round FP32 to BF16 and back, with round-to-nearest-even."""
    a = np.asarray(array, dtype=np.float32)
    u = a.view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def dot(a, b):
    acc = f32(0)
    for av, bv in zip(a, b):
        acc = f32(acc + f32(f32(av) * f32(bv)))
    return acc


def linear(x, weight):
    """The CPU product's ascending-k FP32 chain against BF16 weights."""
    x = np.asarray(x, dtype=np.float32)
    w = bf16(np.asarray(weight, dtype=np.float32).reshape(weight.shape[0], -1))
    out = np.zeros((x.shape[0], w.shape[0]), dtype=np.float32)
    for t in range(x.shape[0]):
        for o in range(w.shape[0]):
            out[t, o] = dot(x[t], w[o])
    return out


def rms(x, weight):
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    for t in range(x.shape[0]):
        ss = f32(0)
        for v in x[t]:
            ss = f32(ss + f32(v * v))
        inv = f32(f32(1) / f32(np.sqrt(f32(f32(ss / f32(x.shape[1])) + f32(EPS)))))
        for c in range(x.shape[1]):
            out[t, c] = f32(f32(f32(x[t, c] * inv) * weight[c]))
    return out


def gelu_tanh(x):
    x = np.asarray(x, dtype=np.float32)
    return f32(0.5) * x * (f32(1) + np.tanh(f32(0.7978845608028654) * (x + f32(0.044715) * x * x * x)))


def pixtral_max_tokens():
    align = PATCH * MERGE
    side = (LONGEST + align - 1) // align
    return side * side


def pixtral_size(width, height, min_tokens=0, max_tokens=0):
    align = PATCH * MERGE
    if max_tokens <= 0:
        max_tokens = pixtral_max_tokens()
    ratio = max(height / LONGEST, width / LONGEST)
    w, h = width, height
    if ratio > 1:
        w = max(round(width / ratio), 1)
        h = max(round(height / ratio), 1)
    w_bar = ((w - 1) // align + 1) * align
    h_bar = ((h - 1) // align + 1) * align
    min_pixels = max(0, min_tokens) * align * align
    max_pixels = max(0, max_tokens) * align * align

    def ceil_by(x):
        return int(np.ceil(f32(x) / f32(align))) * align

    def floor_by(x):
        return int(np.floor(f32(x) / f32(align))) * align

    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        beta = f32(np.sqrt(f32(f32(h) * f32(w)) / f32(max_pixels)))
        h_bar = max(align, floor_by(f32(h) / beta))
        w_bar = max(align, floor_by(f32(w) / beta))
    elif min_pixels > 0 and h_bar * w_bar < min_pixels:
        beta = f32(np.sqrt(f32(min_pixels) / f32(f32(h) * f32(w))))
        h_bar = ceil_by(f32(h) * beta)
        w_bar = ceil_by(f32(w) * beta)
    if max_pixels > 0 and h_bar * w_bar > max_pixels:
        if w_bar > h_bar:
            w_bar = max(align, max_pixels // h_bar // align * align)
        else:
            h_bar = max(align, max_pixels // w_bar // align * align)
    return w_bar, h_bar


def resize_filters(input_size, output_size):
    result = []
    scale = np.float64(input_size) / np.float64(output_size)
    a = f32(-0.75)
    for i in range(output_size):
        pos = f32((i + 0.5) * scale - 0.5)
        base = int(np.floor(pos))
        x = f32(pos - base)
        y = f32(1) - x
        idx = [max(0, min(base + j - 1, input_size - 1)) for j in range(4)]
        w0 = f32(a * x * y * y)
        w1 = f32(f32(f32(f32(a + 2) * x) - f32(a + 3)) * x * x + f32(1))
        w2 = f32(f32(f32(f32(a + 2) * y) - f32(a + 3)) * y * y + f32(1))
        w3 = f32(f32(f32(1) - w0) - w1) - w2
        result.append((idx, [w0, w1, w2, f32(w3)]))
    return result


def preprocess(rgba, max_tokens=0):
    height, width = rgba.shape[:2]
    out_w, out_h = pixtral_size(width, height, max_tokens=max_tokens)
    a = rgba[:, :, 3].astype(np.uint32)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    for c in range(3):
        v = rgba[:, :, c].astype(np.uint32)
        rgb[:, :, c] = ((v * a + 255 * (255 - a) + 127) // 255).astype(np.uint8)
    same = (out_w, out_h) == (width, height)
    cols = None if same else resize_filters(width, out_w)
    rows = None if same else resize_filters(height, out_h)
    out = np.zeros((3, out_h, out_w), dtype=np.float32)
    for y in range(out_h):
        for x in range(out_w):
            value = np.zeros(3, dtype=np.float32)
            if same:
                value[:] = rgb[y, x]
            else:
                ri, rw = rows[y]
                ci, cw = cols[x]
                for j in range(4):
                    for i in range(4):
                        weight = f32(cw[i] * rw[j])
                        for c in range(3):
                            value[c] = f32(value[c] + f32(f32(rgb[ri[j], ci[i], c]) * weight))
            for c in range(3):
                out[c, y, x] = f32(f32(f32(value[c] / f32(255)) - MEAN[c]) / STD[c])
    return out, out_w, out_h


def rope(q, k, positions):
    q = q.copy()
    k = k.copy()
    half, quarter = HD // 2, HD // 4
    width_scale = f32(np.power(f32(THETA), f32(-2.0 / HD)))
    for t, (py, px) in enumerate(positions):
        for h in range(HEADS):
            for j in range(half):
                row = j < quarter
                pos = py if row else px
                f = j if row else j - quarter
                freq = f32(np.power(f32(THETA), f32(-f32(4 * f) / f32(HD))))
                if not row:
                    freq = f32(freq * width_scale)
                angle = f32(f32(pos) * freq)
                cs, sn = f32(np.cos(angle)), f32(np.sin(angle))
                for tensor, scale in ((q, f32(1 / np.sqrt(f32(HD)))), (k, f32(1))):
                    i0, i1 = 2 * j, 2 * j + 1
                    a = f32(tensor[t, h, i0])
                    b = f32(tensor[t, h, i1])
                    tensor[t, h, i0] = f32(f32(a * cs - b * sn) * scale)
                    tensor[t, h, i1] = f32(f32(a * sn + b * cs) * scale)
    return q, k


def attention(qkv, positions):
    total = qkv.shape[0]
    q = qkv[:, :C].reshape(total, HEADS, HD)
    k = qkv[:, C:2 * C].reshape(total, HEADS, HD)
    v = qkv[:, 2 * C:].reshape(total, HEADS, HD)
    q, k = rope(q, k, positions)
    k, v = bf16(k), bf16(v)
    out = np.zeros((total, HEADS, HD), dtype=np.float32)
    for h in range(HEADS):
        for t in range(total):
            scores = np.array([dot(q[t, h], k[s, h]) for s in range(total)], dtype=np.float32)
            maximum = np.max(scores)
            exp = np.array([f32(np.exp(f32(s - maximum))) for s in scores], dtype=np.float32)
            sum_exp = f32(0)
            for e in exp:
                sum_exp = f32(sum_exp + e)
            inv = f32(f32(1) / sum_exp)
            for d in range(HD):
                acc = f32(0)
                for s in range(total):
                    acc = f32(acc + f32(exp[s] * v[s, h, d]))
                out[t, h, d] = f32(acc * inv)
    return out.reshape(total, C)


def encode_reference(model, rgb, width, height):
    ph, pw = height // PATCH, width // PATCH
    positions = [(py, px) for py in range(ph) for px in range(pw)]
    patches = []
    for py, px in positions:
        y0, y1 = py * PATCH, (py + 1) * PATCH
        x0, x1 = px * PATCH, (px + 1) * PATCH
        patches.append(rgb[:, y0:y1, x0:x1].reshape(-1))
    x = linear(np.asarray(patches, dtype=np.float32), model["v.patch_embd.weight"].reshape(C, -1))
    x = rms(x, model["v.pre_ln.weight"])
    for layer in range(LAYERS):
        p = f"v.blk.{layer}."
        norm = rms(x, model[p + "ln1.weight"])
        qkv_weight = np.concatenate([model[p + n + ".weight"] for n in ("attn_q", "attn_k", "attn_v")], axis=0)
        qkv = linear(norm, qkv_weight)
        x = x + linear(attention(qkv, positions), model[p + "attn_out.weight"])
        norm = rms(x, model[p + "ln2.weight"])
        gate = linear(norm, model[p + "ffn_gate.weight"])
        up = linear(norm, model[p + "ffn_up.weight"])
        gated = f32(gate / (f32(1) + np.exp(-gate))) * up
        x = x + linear(gated, model[p + "ffn_down.weight"])
    gh, gw = ph // MERGE, pw // MERGE
    norm = rms(x, model["mm.input_norm.weight"])
    blocks = []
    for y in range(gh):
        for x0 in range(gw):
            block = []
            for c in range(C):
                for dy in range(MERGE):
                    for dx in range(MERGE):
                        block.append(norm[(y * MERGE + dy) * pw + x0 * MERGE + dx, c])
            blocks.append(block)
    merged = linear(np.asarray(blocks, dtype=np.float32), model["mm.patch_merger.weight"])
    merged = linear(merged, model["mm.1.weight"])
    merged = gelu_tanh(merged)
    merged = linear(merged, model["mm.2.weight"])
    rows = []
    for y in range(gh):
        for x0 in range(gw):
            rows.append(merged[y * gw + x0])
        if y + 1 < gh:
            rows.append(model["v.token_embd.img_break"])
    return np.asarray(rows, dtype=np.float32), gh, gw


class GGUF:
    def __init__(self):
        self.kv = []
        self.tensors = []

    @staticmethod
    def string(value):
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def key(self, name):
        return self.string(name)

    def str(self, name, value):
        self.kv.append(self.key(name) + struct.pack("<I", 8) + self.string(value))

    def u32(self, name, value):
        self.kv.append(self.key(name) + struct.pack("<II", 4, value))

    def f32(self, name, value):
        self.kv.append(self.key(name) + struct.pack("<If", 6, value))

    def bool(self, name, value):
        self.kv.append(self.key(name) + struct.pack("<IB", 7, int(value)))

    def array_f32(self, name, values):
        raw = np.asarray(values, dtype="<f4").tobytes()
        self.kv.append(self.key(name) + struct.pack("<IIQ", 9, 6, len(values)) + raw)

    def tensor(self, name, value):
        value = np.asarray(value, dtype="<f4")
        self.tensors.append((name, value))

    def write(self, path):
        header = struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.kv))
        body = bytearray(header + b"".join(self.kv))
        offsets = []
        offset = 0
        for _, value in self.tensors:
            offsets.append(offset)
            offset += (value.nbytes + 31) // 32 * 32
        for (name, value), tensor_offset in zip(self.tensors, offsets):
            body += self.string(name)
            body += struct.pack("<I", value.ndim)
            body += struct.pack("<" + "Q" * value.ndim, *reversed(value.shape))
            body += struct.pack("<IQ", 0, tensor_offset)
        while len(body) % 32:
            body.append(0)
        for _, value in self.tensors:
            body += value.tobytes(order="C")
            while len(body) % 32:
                body.append(0)
        Path(path).write_bytes(body)


def tiny_model():
    rng = np.random.default_rng(20261221)
    model = {}

    def add(name, shape, scale=0.2, offset=0.0):
        value = (rng.standard_normal(shape, dtype=np.float32) * f32(scale) + f32(offset)).astype(np.float32)
        model[name] = value

    add("v.patch_embd.weight", (C, 3, PATCH, PATCH), 0.35)
    add("v.pre_ln.weight", (C,), 0.1, 1.0)
    for layer in range(LAYERS):
        p = f"v.blk.{layer}."
        add(p + "ln1.weight", (C,), 0.1, 1.0)
        add(p + "ln2.weight", (C,), 0.1, 1.0)
        for name in ("attn_q", "attn_k", "attn_v", "attn_out"):
            add(p + name + ".weight", (C, C), 0.25)
        add(p + "ffn_gate.weight", (FFN, C), 0.25)
        add(p + "ffn_up.weight", (FFN, C), 0.25)
        add(p + "ffn_down.weight", (C, FFN), 0.25)
    add("mm.input_norm.weight", (C,), 0.1, 1.0)
    add("mm.patch_merger.weight", (C, C * MERGE * MERGE), 0.2)
    add("mm.1.weight", (DIM, C), 0.25)
    add("mm.2.weight", (DIM, DIM), 0.25)
    add("v.token_embd.img_break", (DIM,), 0.3, 0.05)

    g = GGUF()
    g.str("general.architecture", "clip")
    g.str("clip.projector_type", "pixtral")
    g.bool("clip.has_vision_encoder", True)
    g.bool("clip.use_silu", True)
    g.f32("clip.rope.freq_base", THETA)
    g.u32("clip.vision.patch_size", PATCH)
    g.u32("clip.vision.spatial_merge_size", MERGE)
    g.u32("clip.vision.embedding_length", C)
    g.u32("clip.vision.feed_forward_length", FFN)
    g.u32("clip.vision.block_count", LAYERS)
    g.u32("clip.vision.attention.head_count", HEADS)
    g.u32("clip.vision.projection_dim", DIM)
    g.f32("clip.vision.attention.layer_norm_epsilon", EPS)
    g.u32("clip.vision.preproc_image_size", LONGEST)
    g.u32("clip.vision.image_size", LONGEST)
    g.str("clip.vision.image_resize_algo", "bicubic_opencv")
    g.array_f32("clip.vision.image_mean", MEAN)
    g.array_f32("clip.vision.image_std", STD)
    for name, value in model.items():
        g.tensor(name, value)
    return model, g


def image_rgba(width, height, seed, alpha=False):
    rng = np.random.default_rng(seed)
    rgba = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    if alpha:
        rgba[:, :, 3] = np.arange(width * height, dtype=np.uint8).reshape(height, width) * 37
    return rgba


@unittest.skipUnless(BINARY.is_file(), "set XESTRATA_VISION_BIN or pass the xestrata-vision binary")
class PixtralCpuTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="xestrata-pixtral-test-")
        self.dir = Path(self.temp.name)
        self.model, gguf = tiny_model()
        self.mmproj = self.dir / "tiny-pixtral.gguf"
        gguf.write(self.mmproj)

    def tearDown(self):
        self.temp.cleanup()

    def encode(self, rgba, name, max_tokens=None):
        image_path = self.dir / f"{name}.png"
        out_path = self.dir / f"{name}.sve1"
        Image.fromarray(rgba).save(image_path)
        command = (f"ENC {image_path} {out_path}\n" if max_tokens is None
                   else f"ENCB {max_tokens} 0 {image_path} {out_path}\n")
        env = os.environ.copy()
        env["XESTRATA_VISION_CPU_I8"] = "0"
        result = subprocess.run([str(BINARY), "--mmproj", str(self.mmproj), "--threads", "2"],
                                input=command + "QUIT\n", text=True, capture_output=True, env=env, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK ", result.stdout, result.stdout + result.stderr)
        raw = out_path.read_bytes()
        magic, rows, nx, ny, dim = struct.unpack_from("<5i", raw)
        self.assertEqual(magic, 0x31455653)
        values = np.frombuffer(raw, dtype="<f4", offset=20).reshape(rows, dim).copy()
        return values, (rows, nx, ny, dim), result.stdout

    def check_encode(self, rgba, name, max_tokens=None):
        got, header, _ = self.encode(rgba, name, max_tokens)
        rgb, width, height = preprocess(rgba, 0 if max_tokens is None else max_tokens)
        want, gh, gw = encode_reference(self.model, rgb, width, height)
        self.assertEqual(header, (gh * gw + gh - 1, gh * gw + gh - 1, 1, DIM))
        self.assertEqual(got.shape, want.shape)
        np.testing.assert_allclose(got, want, rtol=5e-4, atol=5e-5)
        for y in range(gh - 1):
            index = (y + 1) * gw + y
            np.testing.assert_array_equal(got[index], self.model["v.token_embd.img_break"])
        cosine = float(np.dot(got.ravel(), want.ravel()) /
                       (np.linalg.norm(got) * np.linalg.norm(want)))
        self.assertGreater(cosine, 0.99999)

    def test_rgb_numerics_and_break_rows(self):
        self.check_encode(image_rgba(12, 8, 1), "rgb")

    def test_downscale_resize_and_white_alpha(self):
        self.check_encode(image_rgba(20, 12, 2, alpha=True), "alpha")

    def test_round_half_even_before_alignment(self):
        rgba = image_rgba(32, 9, 3)
        got, header, _ = self.encode(rgba, "half-even")
        rgb, width, height = preprocess(rgba)
        self.assertEqual((width, height), (16, 4))
        want, _, _ = encode_reference(self.model, rgb, width, height)
        self.assertEqual(header, (4, 4, 1, DIM))
        np.testing.assert_allclose(got, want, rtol=5e-4, atol=5e-5)

    def test_cell_budget_excludes_break_rows(self):
        self.check_encode(image_rgba(12, 8, 4), "budget", max_tokens=4)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
