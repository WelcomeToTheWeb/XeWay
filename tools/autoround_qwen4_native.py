# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build a GGUF-free XeWay native pack (v1) directly from an AutoRound Qwen4-family checkpoint.

Supports the original Qwen4 compressed-tensors pack-quantized checkpoint and Qwen3.8-Flash-Next's
AutoRound GPTQ g128 checkpoint (Intel/Qwen3.8-Flash-Next-W4A16-AutoRound).  Every weight comes from
the selected checkpoint's own tensors: GPTQ qweight/scales/qzeros are transposed into AutoRound4
group-128 blocks without re-quantization, and INT3/INT2 tiers are derived from those same AutoRound
INT4 expert weights by `--tier-model` (no other model's checkpoint is needed).

Output directory (``--out``):

  xeway_model.json   manifest: format/version, source pins, config summary, quant spec, file hashes
  model.meta         text key/type/value metadata the engine will read instead of a GGUF metadata shard
  dense.bin          engine-form dense tensors: BF16/F32/F16 raw16/32, Q8_0 in separated code/scale planes, or
                     --q8-dense native Q8_0 rows (kNativeQ8Rows: per-row block codes then block fp16 scales)
  index.txt          WeightTable pack index v3 for dense.bin (same row format as tools/iq_pack.py; kind 6 is the
                     native Q8_0 rows row)
  experts.bin        native expert blobs, one [gate | up | down] blob per (layer, expert); default Q4_0,
                     optionally mixed per-layer/role formats from --expert-tiers (Q4_0/Q5_0/Q6_K/Q8_0)
  native_experts.txt native expert layout (xs1, or xs3 when gate/up formats differ) for experts.bin
  ple.bin            raw PLE table (Q8_0 by default, --ple-format bf16 for the exact BF16 rows)
  mtp-rt/           native MTP draft runtime: dense.bin/dense.txt + Q2_0/Q4_0/Q8_0 (--mtp-experts) experts.bin (no GGUF)
  vision.safetensors  native Qwen3-VL vision tower (BF16 linear weights, F32 norms/biases/embeddings + metadata)
  tokenizer/        engine tokenizer/chat template when the checkpoint's tokenizer files are present

The native pack carries no GGUF weight or metadata shards; MTP and vision run from the pack's own native files.

Usage:
  python3 tools/autoround_qwen4_native.py --model DIR --out DIR [--no-hash] [--q8-dense]
  # tiered experts: Q4_0 roles come from the AutoRound INT4 checkpoint; higher tiers come from a
  # higher-precision safetensors source (BF16/F16/F32, or blockwise F8_E4M3 with .weight_scale_inv):
  python3 tools/autoround_qwen4_native.py --model DIR --out DIR --q8-dense \
      --expert-tiers tools/tier_plans/qwen4-35b-autoround-tiered.json --tier-model FP8_OR_BF16_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import autoround_qwen4_pack as A  # noqa: E402

ALIGN = 64
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
EXPERT_ROLES = ("gate", "up", "down")
# Supported native expert formats: name -> (ggml type id, values per block, bytes per block, engine notes).
# The engine's native_experts.txt takes one gate/up type and one down type per layer (xs1), or a "gate,up"
# pair when gate and up differ (xs3).  Only formats with complete GPU decode kernels are accepted here.
EXPERT_FORMATS = {
    "Q4_0": (2, 32, 18),
    "Q5_0": (6, 32, 22),
    "Q8_0": (8, 32, 34),
    "Q6_K": (14, 256, 210),
    # XeWay's native AutoRound W4A16 layout: per 128 values, 64 bytes of the checkpoint's packed 4-bit
    # codes (unchanged word/nibble order) followed by the one fp16 group-128 scale = 66 bytes (4.125 bpw).
    # Engine type id kNativeAutoRound4 = kXeTypeBase + 6 (0x58530006).
    "AutoRound4": (0x58530006, 128, 66),
    # XeWay's native AutoRound INT8/INT3/INT2 group-128 tiers (autoround_tiers.hpp): INT8 128 signed codes + fp16
    # scale; INT3 128 3-bit affine codes + fp16 scale + fp16 bias; INT2 128 2-bit affine codes + fp16 scale/bias.
    "AutoRound8": (0x58530007, 128, 130),
    "AutoRound3": (0x58530008, 128, 52),
    "AutoRound2": (0x58530009, 128, 36),
    # Native MXFP4 (kNativeMxfp4 = 0x58530005, BlockX8): 256 values in 136 bytes = 8 split_half 32-value
    # blocks (16 code bytes each) after their 8 E8M0 scale bytes.  Checkpoint compressed-tensors MXFP4 stores
    # even_low nibbles + U8 E8M0 scale per 32 values; the writer regroups and reorders nibbles without
    # requantization.
    "Mxfp4": (0x58530005, 256, 136),
    # Native MXFP4 BlockX4 (kNativeMxfp4X4 = 0x5853000C): 128 values in 68 bytes = 4 split_half 32-value
    # blocks after their 4 E8M0 scale bytes, for expert rows whose width is a multiple of 128 but not 256
    # (e.g. Qwen3.8-Flash-Next down_proj width 640).
    "Mxfp4X4": (0x5853000C, 128, 68),
}


def expert_row_bytes(fmt: str, cols: int) -> int:
    if fmt not in EXPERT_FORMATS:
        raise ValueError(f"unsupported expert format {fmt}; supported: {', '.join(EXPERT_FORMATS)}")
    _type, block, size = EXPERT_FORMATS[fmt]
    if cols <= 0 or cols % block:
        raise ValueError(f"{fmt} expert rows need width % {block} == 0, got {cols}")
    return (cols // block) * size


def expert_matrix_bytes(fmt: str, in_cols: int, out_rows: int) -> int:
    return out_rows * expert_row_bytes(fmt, in_cols)


def q5_0_rows(w: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q5_0_ref over rows: (rows, cols) f32 -> (rows, cols//32, 22) uint8.

    Block (fits ggml block_q5_0): fp16 d, 4-byte qh mask of the 5th bits, then 16 bytes packing elements j and
    j+16 in low/high nibbles.  d = signed-max / -16; code = trunc(clamp(x/d + 16.5, 0, 31)).
    """
    rows, cols = w.shape
    if cols % 32:
        raise ValueError(f"Q5_0 needs cols % 32 == 0, got {cols}")
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(x.shape[0]), idx][:, None]
    d = mx / np.float32(-16.0)
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.trunc(x * inv + np.float32(16.5)).astype(np.int32)
    q = np.minimum(31, q).astype(np.uint8)
    qs = q.reshape(-1, 2, 16)
    packed = (qs[:, 0, :] & 0x0F) | (qs[:, 1, :] << 4)
    qh = np.packbits((q >> 4).reshape(-1, 1, 32), axis=-1, bitorder="little").reshape(-1, 4)
    out = np.empty((x.shape[0], 22), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:6] = qh
    out[:, 6:] = packed
    return out.reshape(rows, cols // 32 * 22)


def _q6_k_make_qx_scales(blocks: np.ndarray, nmax: int = 32) -> np.ndarray:
    """make_qx_quants(16, 32, ..., rmse_type=1) from ggml-quants.c, vectorized over 16-value groups.

    Returns the chosen scale for each group (shape [n_groups]); L values are recomputed afterwards from the
    fp16 stored scale and int8 group scales, exactly as quantize_row_q6_K_ref does.
    """
    x = np.ascontiguousarray(blocks, dtype=np.float32)
    n = x.shape[0]
    amax_idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(n), amax_idx]
    amax = np.abs(mx)
    valid = amax >= np.float32(1e-20)
    safe_mx = np.where(valid, mx, 1.0)
    best_scale = np.zeros(n, dtype=np.float32)
    best = np.zeros(n, dtype=np.float32)
    w = x * x

    def trial(iscale):
        l = np.clip(np.rint(iscale[:, None] * x), -nmax, nmax - 1).astype(np.float32)
        sumlx = np.sum(w * x * l, axis=1, dtype=np.float32)
        suml2 = np.sum(w * l * l, axis=1, dtype=np.float32)
        return sumlx, suml2

    iscale = np.where(valid, np.float32(-nmax) / safe_mx, 0.0).astype(np.float32)
    sumlx, suml2 = trial(iscale)
    scale = np.where(suml2 > 0, sumlx / np.where(suml2 > 0, suml2, 1.0), 0.0).astype(np.float32)
    best = (scale * sumlx).astype(np.float32)
    best_scale = np.where(valid, scale, 0.0)
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        iscale = np.where(valid, np.float32(-(nmax + 0.1 * is_)) / safe_mx, 0.0).astype(np.float32)
        sumlx, suml2 = trial(iscale)
        better = valid & (suml2 > 0) & (sumlx * sumlx > best * suml2)
        new_scale = np.where(better, sumlx / np.where(suml2 > 0, suml2, 1.0), 0.0).astype(np.float32)
        best = np.where(better, new_scale * sumlx, best)
        best_scale = np.where(better, new_scale, best_scale)
    return best_scale


def q6_k_rows(w: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q6_K_ref over rows: (rows, cols) f32 -> (rows, cols//256, 210) uint8.

    Block layout (block_q6_K): ql[128], qh[64], scales[16] int8, d fp16.  16 groups of 16 values each get a
    signed int8 scale; d = 1/iscale after fp16 rounding, matching the reference's second quantization pass.
    """
    rows, cols = w.shape
    if cols % 256:
        raise ValueError(f"Q6_K needs cols % 256 == 0, got {cols}")
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 256)
    nb = x.shape[0]
    groups = x.reshape(nb, 16, 16)
    scales_f = _q6_k_make_qx_scales(groups.reshape(-1, 16)).reshape(nb, 16)
    abs_sc = np.abs(scales_f)
    max_idx = abs_sc.argmax(axis=1)
    max_abs = abs_sc[np.arange(nb), max_idx]
    max_scale = scales_f[np.arange(nb), max_idx]
    valid = max_abs >= np.float32(1e-20)
    safe_ms = np.where(valid, max_scale, 1.0)
    iscale = np.where(valid, np.float32(-128.0) / safe_ms, 0.0).astype(np.float32)
    d32 = np.where(valid, 1.0 / np.where(iscale != 0, iscale, 1.0), 0.0).astype(np.float32)
    d16 = d32.astype(np.float16)
    d16f = d16.astype(np.float32)
    sc_i = np.where(valid[:, None], np.clip(np.rint(iscale[:, None] * scales_f), -128, 127), 0).astype(np.int8)
    d_eff = (d16f[:, None] * sc_i.astype(np.float32)).astype(np.float32)       # [nb, 16]
    nz = d_eff != 0
    # Reference recomputes L from x / (fp16(d) * scale) for each 16-value group, then adds 32.
    ratio = groups.reshape(nb, 16, 16) / np.where(nz[..., None], d_eff[..., None], np.float32(1.0))
    l = np.where(nz[..., None], np.clip(np.rint(ratio), -32, 31), 0).astype(np.int16) + 32
    L = np.where(nz[..., None], l, 32).astype(np.uint8)                       # [nb, 16, 16]
    L = L.reshape(nb, 2, 4, 32)                                              # half, quarter, lane
    ql = np.empty((nb, 2, 2, 32), dtype=np.uint8)
    ql[:, :, 0, :] = (L[:, :, 0, :] & 0x0F) | ((L[:, :, 2, :] & 0x0F) << 4)
    ql[:, :, 1, :] = (L[:, :, 1, :] & 0x0F) | ((L[:, :, 3, :] & 0x0F) << 4)
    qh = ((L[:, :, 0, :] >> 4) | ((L[:, :, 1, :] >> 4) << 2) |
          ((L[:, :, 2, :] >> 4) << 4) | ((L[:, :, 3, :] >> 4) << 6)).astype(np.uint8)
    out = np.empty((nb, 210), dtype=np.uint8)
    out[:, :128] = ql.reshape(nb, 128)
    out[:, 128:192] = qh.reshape(nb, 64)
    out[:, 192:208] = sc_i.view(np.uint8)
    out[:, 208:210] = d16.view(np.uint8).reshape(nb, 2)
    return out.reshape(rows, cols // 256 * 210)


def autoround_packed_to_ar4_blocks(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """AutoRound packed INT4 words + group-128 fp16 scales -> native AutoRound4 blocks.

    packed: [out_f, in_f/8] int32 little-endian (unchanged checkpoint words); scale: [out_f, in_f/128] float16.
    Returns uint8 [out_f, in_f/128, 66]: each block is the 64 bytes of its 128 codes (16 unchanged int32 words),
    then its 2-byte fp16 scale.  This is a layout-only transformation; no Q4_0 requantization or nibble rewrite.
    """
    p = np.ascontiguousarray(packed, dtype="<i4")
    s = np.ascontiguousarray(scale, dtype="<f2")
    if p.ndim != 2 or s.ndim != 2:
        raise ValueError("AutoRound packed/scale must be 2-D")
    out_f, words = p.shape
    in_f = words * 8
    if in_f % 128:
        raise ValueError(f"AutoRound group 128 needs in % 128 == 0, got {in_f}")
    blocks = in_f // 128
    if s.shape != (out_f, blocks):
        raise ValueError(f"AutoRound scale shape {s.shape}, expected {(out_f, blocks)}")
    code_bytes = p.view(np.uint8).reshape(out_f, blocks, 64)
    scale_bytes = s.view(np.uint8).reshape(out_f, blocks, 2)
    out = np.empty((out_f, blocks, 66), dtype=np.uint8)
    out[:, :, :64] = code_bytes
    out[:, :, 64:66] = scale_bytes
    return out


def mxfp4_packed_to_blocks(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """compressed-tensors MXFP4 U8 packed + U8 E8M0 scales -> kNativeMxfp4 BlockX8 rows.

    packed: [out_f, in_f/2] U8, two E2M1 codes per byte in even_low order (value 2j low nibble, 2j+1 high).
    scale: [out_f, in_f/32] U8 E8M0 exponent per 32 values.
    Returns uint8 [out_f, (in_f/256) * 136]: for each 256-value superblock, e[8] (scales of its 8 sub-blocks),
    then qs[128] = the 8 sub-blocks' 16-byte split_half code blocks (byte j low = value j, high = value j+16).
    This is a nibble/order regrouping only; no value is re-quantized.
    """
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    sc = np.ascontiguousarray(scale, dtype=np.uint8)
    if p.ndim != 2 or sc.ndim != 2:
        raise ValueError("MXFP4 packed/scale must be 2-D")
    out_f, half = p.shape
    in_f = half * 2
    if in_f % 256:
        raise ValueError(f"Mxfp4 needs input width % 256 == 0, got {in_f}")
    nb = in_f // 32
    if sc.shape != (out_f, nb):
        raise ValueError(f"MXFP4 scale shape {sc.shape}, expected {(out_f, nb)}")
    b = p.reshape(out_f, nb, 16)
    vals = np.empty((out_f, nb, 32), dtype=np.uint8)
    vals[:, :, 0::2] = b & 0x0F
    vals[:, :, 1::2] = b >> 4
    qs = (vals[:, :, :16] | (vals[:, :, 16:] << 4)).astype(np.uint8)
    ng = nb // 8
    out = np.empty((out_f, ng, 136), dtype=np.uint8)
    out[:, :, :8] = sc.reshape(out_f, ng, 8)
    out[:, :, 8:] = qs.reshape(out_f, ng, 128)
    return out.reshape(out_f, ng * 136)


_MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def mxfp4_packed_to_blocks_x4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """compressed-tensors MXFP4 U8 packed + U8 E8M0 scales -> kNativeMxfp4X4 BlockX4 rows (128 values, 68 B)."""
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    sc = np.ascontiguousarray(scale, dtype=np.uint8)
    if p.ndim != 2 or sc.ndim != 2:
        raise ValueError("MXFP4 packed/scale must be 2-D")
    out_f, half = p.shape
    in_f = half * 2
    if in_f % 128:
        raise ValueError(f"Mxfp4X4 needs input width % 128 == 0, got {in_f}")
    nb = in_f // 32
    if sc.shape != (out_f, nb):
        raise ValueError(f"MXFP4 scale shape {sc.shape}, expected {(out_f, nb)}")
    b = p.reshape(out_f, nb, 16)
    vals = np.empty((out_f, nb, 32), dtype=np.uint8)
    vals[:, :, 0::2] = b & 0x0F
    vals[:, :, 1::2] = b >> 4
    qs = (vals[:, :, :16] | (vals[:, :, 16:] << 4)).astype(np.uint8)
    ng = nb // 4
    out = np.empty((out_f, ng, 68), dtype=np.uint8)
    out[:, :, :4] = sc.reshape(out_f, ng, 4)
    out[:, :, 4:] = qs.reshape(out_f, ng, 64)
    return out.reshape(out_f, ng * 68)


def mxfp4_dequant_rows(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Decode compressed-tensors MXFP4 U8 packed + U8 E8M0 scales to float32 [out_f, in_f]."""
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    sc = np.ascontiguousarray(scale, dtype=np.uint8)
    out_f, half = p.shape
    in_f = half * 2
    if in_f % 32 or sc.shape != (out_f, in_f // 32):
        raise ValueError(f"MXFP4 scale shape {sc.shape} does not match packed {p.shape}")
    b = p.reshape(out_f, in_f // 32, 16)
    codes = np.empty((out_f, in_f // 32, 32), dtype=np.uint8)
    codes[:, :, 0::2] = b & 0x0F
    codes[:, :, 1::2] = b >> 4
    vals = _MXFP4_E2M1_LUT[codes]
    fac = np.ldexp(np.float32(1.0), sc.astype(np.int32) - 127).astype(np.float32)
    return (vals * fac[:, :, None]).reshape(out_f, in_f)


def _fp16_bytes(x: np.ndarray) -> np.ndarray:
    """(rows, blocks) float32 -> (rows, blocks, 2) little-endian fp16 bytes (rounded through float16)."""
    return np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint8).reshape(*x.shape, 2)


def autoround8_rows(w: np.ndarray) -> np.ndarray:
    """Symmetric signed int8 group-128 rows: [128 signed codes][fp16 scale] per 128 values (130 B)."""
    rows, cols = w.shape
    if cols % 128:
        raise ValueError(f"AutoRound8 needs cols % 128 == 0, got {cols}")
    g = np.ascontiguousarray(w, dtype=np.float32).reshape(rows, cols // 128, 128)
    amax = np.max(np.abs(g), axis=2)
    scale16 = np.where(amax > 0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float16)
    sc = scale16.astype(np.float32)
    safe = np.where(sc > 0, sc, np.float32(1.0))
    q = np.where(sc[:, :, None] > 0, np.rint(g / safe[:, :, None]), np.float32(0.0))
    q = np.clip(q, -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 128, 130), dtype=np.uint8)
    out[:, :, :128] = q.view(np.uint8)
    out[:, :, 128:130] = _fp16_bytes(sc)
    return out.reshape(rows, (cols // 128) * 130)


def _autoround_small_rows(w: np.ndarray, bits: int) -> np.ndarray:
    """MSE-optimal clipped affine unsigned 3-bit/2-bit group-128 rows: packed codes, fp16 scale, fp16 bias."""
    if bits not in (2, 3):
        raise ValueError("bits must be 2 or 3")
    rows, cols = w.shape
    if cols % 128:
        raise ValueError(f"AutoRound{bits} needs cols % 128 == 0, got {cols}")
    nb = cols // 128
    max_code = (1 << bits) - 1
    code_bytes = 128 * bits // 8
    block_bytes = code_bytes + 4
    # Guard against non-finite values from synthetic/extreme inputs before fp16 scale/bias quantization.
    g = np.nan_to_num(np.ascontiguousarray(w, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.clip(g, -65504.0, 65504.0).reshape(rows, nb, 128)
    mn0 = g.min(axis=2, keepdims=True)
    mx0 = g.max(axis=2, keepdims=True)
    mu = g.mean(axis=2, keepdims=True)
    nonconst = (mx0 > mn0)[..., 0]

    best_err = np.full((rows, nb), np.inf, dtype=np.float32)
    best_sc = np.zeros((rows, nb), dtype=np.float16)
    best_bi = np.ascontiguousarray(mn0[..., 0], dtype=np.float32).astype(np.float16)
    best_q = np.zeros((rows, nb, 128), dtype=np.uint8)

    ratios = (1.0, 0.92, 0.85, 0.78, 0.72, 0.66, 0.60, 0.54) if bits == 2 else (1.0, 0.94, 0.88, 0.82, 0.76, 0.70)
    for r in ratios:
        lo = mu + (mn0 - mu) * np.float32(r)
        hi = mu + (mx0 - mu) * np.float32(r)
        sc0 = np.where(hi > lo, (hi - lo) / np.float32(max_code), np.float32(0.0)).astype(np.float16).astype(np.float32)
        bi0 = lo.astype(np.float16).astype(np.float32)
        safe0 = np.where(sc0 > 0, sc0, np.float32(1.0))
        q0 = np.clip(np.where(sc0 > 0, np.rint((g - bi0) / safe0), np.float32(0.0)), 0, max_code)
        # Closed-form least-squares (scale, bias) refinement on the quantized codes q0.
        qm = q0.mean(axis=2, keepdims=True)
        qd = q0 - qm
        qvar = (qd * qd).sum(axis=2, keepdims=True)
        cov = ((g - mu) * qd).sum(axis=2, keepdims=True)
        sc_ls = np.where(qvar > 1e-6, cov / np.where(qvar > 1e-6, qvar, np.float32(1.0)), sc0)
        sc_ls = np.clip(sc_ls, np.float32(0.0), np.float32(65504.0)).astype(np.float16)
        sc_f = sc_ls.astype(np.float32)
        bi_ls = np.clip(mu - sc_f * qm, np.float32(-65504.0), np.float32(65504.0)).astype(np.float16)
        bi_f = bi_ls.astype(np.float32)
        safe = np.where(sc_f > 0, sc_f, np.float32(1.0))
        q = np.clip(np.where(sc_f > 0, np.rint((g - bi_f) / safe), np.float32(0.0)), 0, max_code)
        err = ((g - (q * sc_f + bi_f)) ** 2).mean(axis=2)
        better = nonconst & (err < best_err)
        best_err = np.where(better, err, best_err)
        best_sc = np.where(better, sc_ls[..., 0], best_sc)
        best_bi = np.where(better, bi_ls[..., 0], best_bi)
        best_q = np.where(better[:, :, None], q.astype(np.uint8), best_q)

    out = np.empty((rows, nb, block_bytes), dtype=np.uint8)
    if bits == 2:
        qq = best_q.reshape(rows, nb, 32, 4).astype(np.uint32)
        packed = qq[..., 0] | (qq[..., 1] << 2) | (qq[..., 2] << 4) | (qq[..., 3] << 6)
        out[:, :, :code_bytes] = packed.astype(np.uint8)
    else:
        qq = best_q.reshape(rows, nb, 16, 8).astype(np.uint32)
        packed = np.zeros((rows, nb, 16), dtype=np.uint32)
        for k in range(8):
            packed |= qq[..., k] << (3 * k)
        out[:, :, :code_bytes] = np.stack([packed & 0xFF, (packed >> 8) & 0xFF,
                                            (packed >> 16) & 0xFF], axis=-1).astype(np.uint8).reshape(rows, nb, 48)
    out[:, :, code_bytes:code_bytes + 2] = _fp16_bytes(best_sc.astype(np.float32))
    out[:, :, code_bytes + 2:code_bytes + 4] = _fp16_bytes(best_bi.astype(np.float32))
    return out.reshape(rows, nb * block_bytes)


def autoround3_rows(w: np.ndarray) -> np.ndarray:
    return _autoround_small_rows(w, 3)


def autoround2_rows(w: np.ndarray) -> np.ndarray:
    return _autoround_small_rows(w, 2)


def quantize_expert_rows(fmt: str, w: np.ndarray) -> np.ndarray:
    if fmt == "Q4_0":
        return A.q4_0_rows(w)
    if fmt == "Q5_0":
        return q5_0_rows(w)
    if fmt == "Q8_0":
        return A.q8_0_rows(w)
    if fmt == "Q6_K":
        return q6_k_rows(w)
    if fmt == "AutoRound8":
        return autoround8_rows(w)
    if fmt == "AutoRound3":
        return autoround3_rows(w)
    if fmt == "AutoRound2":
        return autoround2_rows(w)
    raise ValueError(f"unsupported expert format {fmt}")


def e4m3fn_to_f32(raw) -> np.ndarray:
    """Decode F8_E4M3 (E4M3FN: bias 7, no inf, 0x7F/0xFF NaN) bytes to float32 exactly."""
    u = np.asarray(raw, dtype=np.uint8)
    sign = np.where(u & 0x80, np.float32(-1.0), np.float32(1.0))
    exp = ((u >> 3) & 0x0F).astype(np.int32)
    man = (u & 0x07).astype(np.float32)
    normal = (np.float32(1.0) + man / np.float32(8.0)) * np.exp2((exp - 7).astype(np.float32))
    subnormal = (man / np.float32(8.0)) * np.float32(2.0 ** -6)
    val = np.where(exp == 0, subnormal, normal).astype(np.float32)
    val = np.where((exp == 15) & ((u & 0x07) == 7), np.float32(np.nan), val)
    return (val * sign).astype(np.float32)


def tier_source_format(path: pathlib.Path) -> str:
    """What one expert matrix in `path` is stored as (for the manifest's tier_source record)."""
    try:
        src = A.SourceCheckpoint(path)
        base = "model.language_model.layers.0.mlp.experts.0.gate_proj"
        if src.has(base + ".qweight"):
            return "AutoRound AutoGPTQ W4A16 group-128 qweight/scales/qzeros"
        if src.has(base + ".weight_packed"):
            if src.require(base + ".weight_packed")[1] == "U8":
                return "AutoRound compressed-tensors MXFP4 group-32 weight_packed/weight_scale"
            return "AutoRound compressed-tensors W4A16 group-128 weight_packed/weight_scale"
    except Exception:  # noqa: BLE001 - a non-standard checkpoint falls through to the generic description
        pass
    return "BF16/F16/F32 or blockwise F8_E4M3 + .weight_scale_inv"


class TierSource:
    """A higher-precision safetensors checkpoint used for expert roles above the AutoRound INT4 tier.

    Supports BF16/F16/F32 tensors and blockwise F8_E4M3 weights with a matching `.weight_scale_inv` tensor
    (128x128 blocks, as in Qwen's FP8 checkpoints).  The tensor names are the HF Qwen4 expert names; other
    models port the same reader to their safetensors naming.
    """

    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"tier model directory not found: {self.path}")
        self.src = A.SourceCheckpoint(self.path)

    def read_matrix(self, layer: int, expert: int, slot: str) -> np.ndarray:
        base = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{slot}.weight"
        if not self.src.has(base):
            # A compressed-tensors AutoRound checkpoint stores weight_packed/weight_scale; decode it to
            # float32 so INT3/INT2 tiers can be derived from this same checkpoint (no other model source).
            pbase = base[:-len(".weight")]
            pname, psname = pbase + ".weight_packed", pbase + ".weight_scale"
            if self.src.has(pname):
                pinfo = self.src.require(pname)
                if len(pinfo[2]) != 2:
                    raise ValueError(f"{pname}: expected a 2-D matrix, got shape {pinfo[2]}")
                if pinfo[1] == "U8":
                    out_f, half = int(pinfo[2][0]), int(pinfo[2][1])
                    in_f = half * 2
                    self.src.require(psname, "U8", [out_f, in_f // 32])
                    packed = np.asarray(self.src.raw_view(pname), dtype=np.uint8).reshape(out_f, half)
                    scale = np.asarray(self.src.raw_view(psname), dtype=np.uint8).reshape(out_f, in_f // 32)
                    vals = mxfp4_dequant_rows(packed, scale)
                else:
                    pinfo = self.src.require(pname, "I32")
                    out_f, words = int(pinfo[2][0]), int(pinfo[2][1])
                    in_f = words * 8
                    self.src.require(psname, "F16", [out_f, in_f // 128])
                    packed = self.src.view(pname, "<i4", [out_f, words])
                    scale = self.src.view(psname, "<f2", [out_f, in_f // 128])
                    vals = A.compressed_autoround_dequant_rows(packed, scale, out_f, in_f)
                if not np.isfinite(vals).all():
                    raise ValueError(f"{pname}: non-finite value in tier source")
                return vals
            # AutoRound auto_gptq checkpoints store qweight/scales/qzeros; decode likewise.
            qbase = base[:-len(".weight")]
            qname, sname, zname = qbase + ".qweight", qbase + ".scales", qbase + ".qzeros"
            if not self.src.has(qname):
                raise KeyError(f"tier model {self.path} has no {base} or {qname}")
            qinfo = self.src.require(qname, "I32")
            qshape = qinfo[2]
            if len(qshape) != 2:
                raise ValueError(f"{qname}: expected a 2-D matrix, got shape {qshape}")
            in_f, out_f = int(qshape[0]) * 8, int(qshape[1])
            sinfo = self.src.require(sname, "F16", [in_f // 128, out_f])
            zinfo = self.src.require(zname, "I32", [in_f // 128, out_f // 8])
            qw = self.src.view(qname, "<i4", [in_f // 8, out_f])
            sc = self.src.view(sname, "<f2", [in_f // 128, out_f])
            qz = self.src.view(zname, "<i4", [in_f // 128, out_f // 8])
            vals = A.gptq_dequant_rows(qw, sc, qz, out_f, in_f)
            if not np.isfinite(vals).all():
                raise ValueError(f"{qname}: non-finite value in tier source")
            return vals
        info = self.src.require(base)
        dtype, shape = info[1], info[2]
        if len(shape) != 2:
            raise ValueError(f"{base}: expected a 2-D matrix, got shape {shape}")
        raw = self.src.raw_view(base)
        if dtype == "BF16":
            vals = A.bf16_to_f32(raw).reshape(shape)
        elif dtype == "F16":
            vals = np.asarray(raw.view("<f2"), dtype=np.float32).reshape(shape)
        elif dtype == "F32":
            vals = np.asarray(raw.view("<f4"), dtype=np.float32).reshape(shape).copy()
        elif dtype in ("F8_E4M3", "F8_E4M3FN"):
            vals = e4m3fn_to_f32(raw).reshape(shape)
            sname = base + "_scale_inv"
            if not self.src.has(sname):
                raise KeyError(f"{base}: F8_E4M3 weight has no {sname}")
            sinfo = self.src.require(sname)
            sraw = self.src.raw_view(sname)
            if sinfo[1] == "F32":
                s = np.asarray(sraw.view("<f4"), dtype=np.float32)
            elif sinfo[1] == "BF16":
                s = A.bf16_to_f32(sraw)
            elif sinfo[1] == "F16":
                s = np.asarray(sraw.view("<f2"), dtype=np.float32)
            else:
                raise ValueError(f"{sname}: unsupported scale dtype {sinfo[1]}")
            s = s.reshape(sinfo[2])
            out_f, in_f = shape
            want = ((out_f + 127) // 128, (in_f + 127) // 128)
            if tuple(s.shape) != want:
                raise ValueError(f"{sname}: scale shape {list(s.shape)}, expected {list(want)}")
            s = np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)[:out_f, :in_f]
            vals = (vals * s).astype(np.float32)
        else:
            raise ValueError(f"{base}: unsupported tier source dtype {dtype}")
        if not np.isfinite(vals).all():
            raise ValueError(f"{base}: non-finite value in tier source")
        return vals


def load_expert_tier_plan(plan, n_layers: int) -> dict:
    """Load and validate an expert tier plan -> per-layer per-role formats plus canonical hash inputs.

    Plan JSON schema (version 1):
      {"version": 1, "name": "...",
       "default": {"gate": "Q4_0", "up": "Q4_0", "down": "Q4_0"},
       "layers": [{"range": [0, 15], "down": "Q5_0"}, {"layer": 39, "gate": "Q8_0"}]}
    Rules apply in order; a later rule overrides an earlier one.  Each rule selects one layer (`layer`),
    an inclusive range (`range: [start, end]`), or a list of layers (`layers: [...]`).  Every selected
    format must be in EXPERT_FORMATS.  With no plan, every layer/role is Q4_0.
    """
    if plan is None:
        return {
            "version": 1, "name": "uniform-Q4_0",
            "formats": {l: {r: "Q4_0" for r in EXPERT_ROLES} for l in range(n_layers)},
            "source": None, "sha256": hashlib.sha256(b"uniform-Q4_0").hexdigest(),
        }
    source_label = None
    if isinstance(plan, (str, os.PathLike)):
        source_label = str(pathlib.Path(plan).resolve())
        plan = json.loads(pathlib.Path(plan).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or int(plan.get("version", 0)) != 1:
        raise ValueError("expert tier plan must be a JSON object with version 1")
    default_in = plan.get("default") or {}
    if not isinstance(default_in, dict):
        raise ValueError("expert tier plan default must be an object")
    for role in EXPERT_ROLES:
        fmt = default_in.get(role, "Q4_0")
        if fmt not in EXPERT_FORMATS:
            raise ValueError(f"expert tier plan default.{role}: unsupported format {fmt}")
    default = {role: default_in.get(role, "Q4_0") for role in EXPERT_ROLES}
    formats = {l: dict(default) for l in range(n_layers)}
    rules = plan.get("layers") or []
    if not isinstance(rules, list):
        raise ValueError("expert tier plan layers must be a list")
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise ValueError(f"expert tier plan layers[{idx}] must be an object")
        if "layer" in rule:
            selected = [rule["layer"]]
        elif "range" in rule:
            r = rule["range"]
            if not isinstance(r, list) or len(r) != 2:
                raise ValueError(f"expert tier plan layers[{idx}].range must be [start, end]")
            selected = list(range(int(r[0]), int(r[1]) + 1))
        elif "layers" in rule:
            selected = list(rule["layers"])
        else:
            raise ValueError(f"expert tier plan layers[{idx}] needs layer, range or layers")
        if not selected:
            raise ValueError(f"expert tier plan layers[{idx}] selects no layers")
        for l in selected:
            if int(l) != l or l < 0 or l >= n_layers:
                raise ValueError(f"expert tier plan layers[{idx}] selects layer {l} outside 0..{n_layers - 1}")
        allowed = {"layer", "range", "layers", *EXPERT_ROLES}
        extra = set(rule) - allowed
        if extra:
            raise ValueError(f"expert tier plan layers[{idx}] has unknown keys: {sorted(extra)}")
        for role in EXPERT_ROLES:
            if role not in rule:
                continue
            fmt = rule[role]
            if fmt not in EXPERT_FORMATS:
                raise ValueError(f"expert tier plan layers[{idx}].{role}: unsupported format {fmt}")
            for l in selected:
                formats[int(l)][role] = fmt
    canonical = json.dumps({"default": default, "layers": rules}, sort_keys=True, separators=(",", ":"))
    return {
        "version": 1,
        "name": str(plan.get("name") or "custom"),
        "formats": formats,
        "source": source_label,
        "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }
# Dense projections that the GGUF path serves through the native Q8_0 MMVQ/GEMM kernels (NativeDense's list).
# Embedding, norms/biases, hyper-connection/router/alpha-beta/indexer and the PLE key/value stay BF16/F32.
Q8_DENSE_SUFFIXES = {
    "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
}


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def q8_0_native_rows(raw_bf16: bytes, ne0: int, ne1: int) -> bytes:
    """BF16 rows [ne1][ne0] -> engine kNativeQ8Rows layout.

    Each row is GGUF Q8_0 blocks split into two arrays: all block codes (32 bytes each, in block order), then all
    block fp16 scales (2 bytes each).  These are the exact bytes native_mmvq/native_llm read for kNativeQ8Rows;
    n_in must be a multiple of 64 (an even number of 32-value blocks, keeping every row 4-byte aligned).
    """
    if ne0 <= 0 or ne0 % 64 or ne1 <= 0:
        raise ValueError(f"native Q8_0 rows need ne0 a positive multiple of 64, got {ne0}x{ne1}")
    if len(raw_bf16) != ne0 * ne1 * 2:
        raise ValueError(f"native Q8_0: {len(raw_bf16)} bytes for {ne1}x{ne0} BF16")
    arr = A.bf16_to_f32(np.frombuffer(raw_bf16, dtype="<u2")).reshape(ne1, ne0)
    q8 = A.q8_0_rows(arr)
    bpr = ne0 // 32
    blocks = q8.reshape(ne1, bpr, 34)
    native = np.concatenate([blocks[:, :, 2:].reshape(ne1, -1), blocks[:, :, :2].reshape(ne1, -1)], axis=1)
    return np.ascontiguousarray(native).tobytes()


def _mtp_q8_0(x: np.ndarray) -> bytes:
    """ggml Q8_0 rows, the exact rounding tools/mtp_rt.py writes for mtp-rt/dense.bin."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def _mtp_quantize_q2_0_rows(w: np.ndarray) -> np.ndarray:
    """mtp_rt.py's Q2_0 row quantizer: (rows, cols) f32 -> (rows, cols // 64, 18) uint8."""
    rows, cols = w.shape
    if cols % 64:
        raise ValueError(f"Q2_0 needs cols % 64 == 0, got {cols}")
    blocks = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 64)
    d = np.max(np.abs(blocks), axis=1)
    safe_d = np.where(d > 0.0, d, 1.0)
    code = np.where(d[:, None] > 0.0,
                    np.clip(np.rint(blocks / safe_d[:, None]).astype(np.int32) + 1, 0, 3), 0).astype(np.uint8)
    c4 = code.reshape(-1, 16, 4)
    packed = (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(rows, cols // 64, 18)


def _mtp_blob_of(gu: np.ndarray, dn: np.ndarray, h: int, ff: int) -> bytes:
    """mtp_rt.py's routed-expert blob: gate/up rows interleaved, Q2_0 codes then fp16 scales."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(),
             inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    want = 3 * (h * ff * 18 // 64)
    if len(out) != want:
        raise RuntimeError(f"MTP expert blob is {len(out)} B, expected {want}")
    return out


def _mtp_blob_of_q8(g: np.ndarray, u: np.ndarray, dn: np.ndarray, h: int, ff: int) -> bytes:
    """Q8_0 draft experts: gate/up interleaved, 32-value signed codes then fp16 scales per block."""
    if h % 32 or ff % 32:
        raise ValueError(f"Q8_0 MTP experts need h/ff multiples of 32, got {h}x{ff}")
    gq = A.q8_0_rows(g).reshape(ff, h // 32, 34)
    uq = A.q8_0_rows(u).reshape(ff, h // 32, 34)
    dq = A.q8_0_rows(dn).reshape(h, ff // 32, 34)
    inter = np.empty((2 * ff, h // 32, 34), dtype=np.uint8)
    inter[0::2] = gq
    inter[1::2] = uq
    parts = [inter[:, :, 2:].tobytes(), dq[:, :, 2:].tobytes(),
             inter[:, :, :2].tobytes(), dq[:, :, :2].tobytes()]
    out = b"".join(parts)
    want = 3 * (h * ff * 34 // 32)
    if len(out) != want:
        raise RuntimeError(f"MTP Q8_0 expert blob is {len(out)} B, expected {want}")
    return out


def _mtp_blob_of_q4(g: np.ndarray, u: np.ndarray, dn: np.ndarray, h: int, ff: int) -> bytes:
    """Q4_0 draft experts in the engine's grouped layout: gate/up rows interleaved, 32-value codes then fp16 scales."""
    if h % 32 or ff % 32:
        raise ValueError(f"Q4_0 MTP experts need h/ff multiples of 32, got {h}x{ff}")
    gq = A.q4_0_rows(g).reshape(ff, h // 32, 18)
    uq = A.q4_0_rows(u).reshape(ff, h // 32, 18)
    dq = A.q4_0_rows(dn).reshape(h, ff // 32, 18)
    inter = np.empty((2 * ff, h // 32, 18), dtype=np.uint8)
    inter[0::2] = gq
    inter[1::2] = uq
    parts = [inter[:, :, 2:].tobytes(), dq[:, :, 2:].tobytes(),
             inter[:, :, :2].tobytes(), dq[:, :, :2].tobytes()]
    out = b"".join(parts)
    want = 3 * (h * ff * 18 // 32)
    if len(out) != want:
        raise RuntimeError(f"MTP Q4_0 expert blob is {len(out)} B, expected {want}")
    return out


_MTP_DIRECT = [
    ("nextn.enorm.weight", "pre_fc_norm_embedding.weight", "f32"),
    ("nextn.hnorm.weight", "pre_fc_norm_hidden.weight", "f32"),
    ("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", "f32"),
    ("hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", "bf16"),
    ("attn_q.weight", "self_attn.q_proj.weight", "q8_0"),
    ("attn_k.weight", "self_attn.k_proj.weight", "q8_0"),
    ("attn_v.weight", "self_attn.v_proj.weight", "q8_0"),
    ("attn_output.weight", "self_attn.o_proj.weight", "q8_0"),
    ("attn_q_norm.weight", "self_attn.q_norm.weight", "f32"),
    ("attn_k_norm.weight", "self_attn.k_norm.weight", "f32"),
    ("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", "f32"),
    ("hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", "bf16"),
    ("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", "q8_0"),
    ("ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", "q8_0"),
    ("ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", "q8_0"),
    ("ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", "bf16"),
    ("ffn_gate_inp.weight", "mlp.gate.weight", "bf16"),
    ("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", "f32"),
    ("nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "bf16"),
    ("nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", "bf16"),
]


class _Writer:
    """File-like object writing to a file while counting bytes; refuses to overrun a declared size."""

    def __init__(self, fh, limit: int | None = None):
        self.fh = fh
        self.written = 0
        self.limit = limit

    def write(self, b) -> int:
        data = bytes(b)
        if self.limit is not None and self.written + len(data) > self.limit:
            raise RuntimeError(f"tensor wrote past its expected {self.limit} bytes")
        self.fh.write(data)
        self.written += len(data)
        return len(data)


class NativePackWriter:
    """Drop-in for StreamingGgufWriter in autoround_qwen4_pack.build_main_gguf, writing native pack files instead.

    It captures the same tensor callbacks (dense tensors and per-role expert tensors), then writes engine-form
    dense.bin/index.txt, experts.bin/native_experts.txt and the parser-friendly metadata file.
    """

    def __init__(self, metadata: list[tuple[str, str, object]], out_dir: pathlib.Path, hash_files: bool = True,
                 q8_dense: bool = False, mtp_experts: str = "q2_0", ple_format: str = "q8_0",
                 expert_tiers=None, tier_model: pathlib.Path | str | None = None,
                 reuse_pack: pathlib.Path | str | None = None,
                 ple_model: pathlib.Path | str | None = None):
        self.metadata = metadata
        self.out_dir = pathlib.Path(out_dir)
        self.hash_files = hash_files
        self.q8_dense = q8_dense
        self.mtp_experts = mtp_experts if mtp_experts in ("q2_0", "q4_0", "q8_0") else "q2_0"
        self.ple_format = ple_format if ple_format in ("bf16", "q8_0") else "q8_0"
        self.expert_tiers_input = expert_tiers
        self.tier_model = pathlib.Path(tier_model) if tier_model else None
        self.ple_model = pathlib.Path(ple_model) if ple_model else None
        self.reuse_dir = pathlib.Path(reuse_pack) if reuse_pack else None
        self._tier_source = None
        self._ar4_source = None
        self.expert_tier_plan: dict | None = None
        self.expert_format_bytes: dict[str, int] = {}
        self.expert_format_roles: dict[str, int] = {}
        self.dense_q8_count = 0
        self.dense_q8_bytes = 0
        self.tensors: list[tuple[str, str, list[int], object]] = []
        self.dense_rows: list[str] = []
        self.dense_pool = 0        # logical engine-form offset (dst_*), widened planes included
        self.dense_file = 0        # physical dense.bin offset (src_*)
        self.expert_rows: list[dict] = []   # layer, formats, offset, blob_bytes
        self.expert_total = 0
        self.meta_keys: dict[str, object] = {}

    def add_tensor(self, name: str, kind: str, shape: list[int], write) -> None:
        self.tensors.append((name, kind, [int(x) for x in shape], write))

    # build_main_gguf calls these around w.write(); the native writer does its work in finalize().
    def header_bytes(self) -> int:
        return 0

    def tensor_data_bytes(self) -> int:
        return 0

    def write(self, _path: pathlib.Path) -> None:
        return None

    def _metadata_file(self) -> None:
        lines = ["# xeway native model meta v1  --  generated by tools/autoround_qwen4_native.py; do not hand-edit"]
        for key, kind, value in self.metadata:
            if kind == "string":
                lines.append(f"{key} string {value}")
                self.meta_keys[key] = value
            elif kind == "array":
                elem, values = value
                if elem == "bool":
                    text = ",".join("1" if x else "0" for x in values)
                else:
                    text = ",".join(str(x) for x in values)
                lines.append(f"{key} array_{elem} {text}")
                self.meta_keys[key] = list(values)
            elif kind == "f32":
                lines.append(f"{key} f32 {float(value):.9g}")
                self.meta_keys[key] = float(value)
            else:
                lines.append(f"{key} {kind} {int(value)}")
                self.meta_keys[key] = int(value)
        ple_fmt = "Q8_0" if self.ple_format == "q8_0" else "BF16"
        lines.append(f"qwen4exp.ple.format string {ple_fmt}")
        self.meta_keys["qwen4exp.ple.format"] = ple_fmt
        (self.out_dir / "model.meta").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _fused_split(self, name: str, shape: list[int]) -> list[tuple[str, int]] | None:
        """Split Qwen4's fused converter tensors into the engine's canonical names, as iq_pack.py does.

        The GGUF converter stacks input_mix_weight_down + block_inject_weight into one row-concatenated
        tensor, attn_gate onto attn_qkv, and alpha onto beta.  iq_pack.py's fused_split_spec splits them
        when building a pack from a GGUF; the native writer bypasses GGUF, so it performs the same split
        here, using the metadata values the converter derived from the checkpoint.
        """
        m = re.match(r"^(blk\.\d+\.)(.+)$", name)
        if not m or len(shape) != 2:
            return None
        pfx, tail = m.group(1), m.group(2)
        arch = str(self.meta_keys.get("general.architecture", "qwen4exp"))
        ne1 = int(shape[1])
        if tail == "attn_qkv_gate.weight":
            n_group = int(self.meta_keys.get(f"{arch}.ssm.group_count", 16))
            d_state = int(self.meta_keys.get(f"{arch}.ssm.state_size", 128))
            d_inner = int(self.meta_keys.get(f"{arch}.ssm.inner_size", 0))
            conv_dim = 2 * n_group * d_state + d_inner
            if d_inner <= 0 or conv_dim + d_inner != ne1:
                raise ValueError(f"{name}: shape ne1={ne1} disagrees with conv_dim({conv_dim}) + inner({d_inner})")
            return [(pfx + "attn_qkv.weight", conv_dim), (pfx + "attn_gate.weight", d_inner)]
        if tail in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
            hc = int(self.meta_keys.get(f"{arch}.hyper_connection.count", 4))
            lr = int(self.meta_keys.get(f"{arch}.hyper_connection.low_rank", 0))
            if lr <= 0 or lr + hc != ne1:
                raise ValueError(f"{name}: shape ne1={ne1} disagrees with hc_lr({lr}) + hc({hc})")
            stem = tail[:-len("_down_inject.weight")]
            return [(pfx + stem + "_down.weight", lr), (pfx + stem + "_inject.weight", hc)]
        if tail == "ssm_beta_alpha.weight":
            v_heads = int(self.meta_keys.get(f"{arch}.ssm.time_step_rank", 0))
            if v_heads <= 0 or 2 * v_heads != ne1:
                raise ValueError(f"{name}: shape ne1={ne1} disagrees with 2 * time_step_rank({v_heads})")
            return [(pfx + "ssm_beta.weight", v_heads), (pfx + "ssm_alpha.weight", v_heads)]
        return None

    def _tensor_bytes_by_name(self, name: str) -> tuple[str, list[int], bytes]:
        for nm, kind, shape, write in self.tensors:
            if nm != name:
                continue
            expected = A._tensor_nbytes(kind, shape)
            with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                tw = _Writer(tmp, expected)
                write(tw)
                if tw.written != expected:
                    raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                tmp.seek(0)
                return kind, shape, tmp.read()
        raise KeyError(name)

    def _write_mtp_rt(self, cfg: dict, mtp_experts: str | None = None) -> dict:
        """Build native MTP draft runtime files (dense.bin/dense.txt + Q2_0 experts.bin) inside `mtp-rt/`.

        Same runtime contract as engine/tools/mtp_rt.py, produced directly from the native converter's blk.<N>
        tensors and Q4_0 expert callbacks (no GGUF).  The native pack already carries blk.<N> dense rows for the
        main model; this directory is what `--mtp` points at.
        """
        mtp_experts = mtp_experts or self.mtp_experts
        meta = self.meta_keys
        block = int(meta.get("qwen4exp.block_count", 0)) - int(meta.get("qwen4exp.nextn_predict_layers", 0))
        if int(meta.get("qwen4exp.nextn_predict_layers", 0)) <= 0:
            return {"status": "absent", "note": "the checkpoint has no nextn/MTP layer"}
        names = {nm for nm, _k, _s, _w in self.tensors}
        if f"blk.{block}.nextn.eh_proj.weight" not in names:
            return {"status": "absent", "note": f"no blk.{block}.nextn.eh_proj.weight in the checkpoint tensors"}
        h = int(meta["qwen4exp.embedding_length"])
        ff = int(meta["qwen4exp.expert_feed_forward_length"])
        ne = int(meta["qwen4exp.expert_count"])
        hc = int(meta["qwen4exp.hyper_connection.count"])
        hc_lr = int(meta["qwen4exp.hyper_connection.low_rank"])
        pfx = f"blk.{block}."
        rt = self.out_dir / "mtp-rt"
        rt.mkdir(parents=True, exist_ok=True)

        # Dense runtime tensors: the same 26 names and forms tools/mtp_rt.py writes.
        lines: list[str] = []
        off = 0

        def emit(f, short: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
            nonlocal off
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

        def raw_matrix(src_name: str) -> tuple[np.ndarray, int, int]:
            kind, shape, raw = self._tensor_bytes_by_name(pfx + src_name)
            if kind not in ("BF16", "F32", "F16"):
                raise ValueError(f"{src_name}: expected raw float tensor, got {kind}")
            ne0 = int(shape[0]) if shape else 1
            ne1 = int(shape[1]) if len(shape) > 1 else 1
            if kind == "BF16":
                arr = A.bf16_to_f32(np.frombuffer(raw, dtype="<u2")).copy()
            elif kind == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            else:
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            return arr.reshape(ne1, ne0), ne1, ne0

        with open(rt / "dense.bin", "wb") as f:
            # eh_proj [H, 2H] in the HF/converter row layout -> fc_embedding (first H cols), fc_hidden (last H)
            eh, eh_rows, eh_cols = raw_matrix("nextn.eh_proj.weight")
            if (eh_rows, eh_cols) != (h, 2 * h):
                raise ValueError(f"blk.{block}.nextn.eh_proj.weight shape {eh_rows}x{eh_cols}, expected {h}x{2*h}")
            emit(f, "fc_embedding.weight", "q8_0", h, h, _mtp_q8_0(np.ascontiguousarray(eh[:, :h])))
            emit(f, "fc_hidden.weight", "q8_0", h, h, _mtp_q8_0(np.ascontiguousarray(eh[:, h:])))
            # The converter supplies the fused hc_*_down_inject contract ([down; inject] output rows);
            # mtp-rt keeps the two matrices separate.
            for pre, dst_pfx in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
                src_tail = pre + "_down_inject.weight"
                kind, shape, raw = self._tensor_bytes_by_name(pfx + src_tail)
                if kind != "BF16":
                    raise ValueError(f"{src_tail}: expected BF16, got {kind}")
                ne0 = int(shape[0]); ne1 = int(shape[1]) if len(shape) > 1 else 1
                if ne0 != hc * h or ne1 != hc_lr + hc:
                    raise ValueError(f"{src_tail}: shape {ne1}x{ne0}, expected {hc_lr + hc}x{hc * h}")
                row_bytes = ne0 * 2
                emit(f, f"{dst_pfx}.input_mix_weight_down.weight", "bf16", hc_lr, ne0,
                     raw[:hc_lr * row_bytes])
                emit(f, f"{dst_pfx}.block_inject_weight.weight", "bf16", hc, ne0,
                     raw[hc_lr * row_bytes:])
            for src_tail, dst_name, want in _MTP_DIRECT:
                kind, shape, raw = self._tensor_bytes_by_name(pfx + src_tail)
                ne0 = int(shape[0]) if shape else 1
                ne1 = int(shape[1]) if len(shape) > 1 else 1
                if want == "f32":
                    if kind != "F32":
                        raise ValueError(f"{src_tail}: expected F32 norm, got {kind}")
                    emit(f, dst_name, "f32", 1, int(np.prod(shape)) if shape else 1, raw)
                elif want == "q8_0":
                    if kind not in ("BF16", "Q8_0", "F32", "F16"):
                        raise ValueError(f"{src_tail}: expected float/Q8_0, got {kind}")
                    if kind == "Q8_0":
                        # rare in the native converter; decode GGUF Q8_0 blocks then re-encode with mtp rounding
                        arr = A.dequant_q8_0_rows(np.frombuffer(raw, dtype=np.uint8), ne1, ne0)
                    else:
                        arr = raw_matrix(src_tail)[0]
                    emit(f, dst_name, "q8_0", ne1, ne0, _mtp_q8_0(arr))
                else:
                    if kind != "BF16":
                        raise ValueError(f"{src_tail}: expected BF16, got {kind}")
                    emit(f, dst_name, "bf16", ne1, ne0, raw)
        (rt / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Routed MTP experts: converter callbacks hold blk.<block> Q4_0 expert rows; decode them and write the
        # engine's Q2_0 blobs (gate/up interleaved, then down).
        role_raw = {}
        for role in ("gate", "up", "down"):
            name = f"blk.{block}.ffn_{role}_exps.weight"
            kind, shape, raw = self._tensor_bytes_by_name(name)
            if kind != "Q4_0":
                raise ValueError(f"{name}: expected Q4_0 expert callback, got {kind}")
            if len(shape) != 3 or int(shape[2]) != ne:
                raise ValueError(f"{name}: shape {shape}, expected [in, out, {ne}]")
            in_f, out_f = int(shape[0]), int(shape[1])
            per = len(raw) // ne
            if per * ne != len(raw) or per != out_f * (in_f // 32) * 18:
                raise ValueError(f"{name}: bad Q4_0 expert byte size")
            role_raw[role] = (raw, in_f, out_f, per)
        if mtp_experts == "q8_0":
            blob_bytes = 3 * (h * ff * 34 // 32)
        elif mtp_experts == "q4_0":
            blob_bytes = 3 * (h * ff * 18 // 32)
        else:
            blob_bytes = 3 * (h * ff * 18 // 64)
        experts_bytes = 0
        with open(rt / "experts.bin", "wb") as f:
            for e in range(ne):
                g_raw, h_g, ff_g, per_g = role_raw["gate"]
                u_raw, h_u, ff_u, per_u = role_raw["up"]
                d_raw, ff_d, h_d, per_d = role_raw["down"]
                if (h_g, ff_g) != (h, ff) or (h_u, ff_u) != (h, ff) or (ff_d, h_d) != (ff, h):
                    raise ValueError("MTP expert role shapes disagree with geometry")
                g = A.dequant_q4_0_rows(np.frombuffer(g_raw[e * per_g:(e + 1) * per_g], dtype=np.uint8), ff, h)
                u = A.dequant_q4_0_rows(np.frombuffer(u_raw[e * per_u:(e + 1) * per_u], dtype=np.uint8), ff, h)
                dn = A.dequant_q4_0_rows(np.frombuffer(d_raw[e * per_d:(e + 1) * per_d], dtype=np.uint8), h, ff)
                if mtp_experts == "q8_0":
                    blob = _mtp_blob_of_q8(g, u, dn, h, ff)
                elif mtp_experts == "q4_0":
                    blob = _mtp_blob_of_q4(g, u, dn, h, ff)
                else:
                    g_q = _mtp_quantize_q2_0_rows(g)
                    u_q = _mtp_quantize_q2_0_rows(u)
                    d_q = _mtp_quantize_q2_0_rows(dn)
                    gu = np.concatenate([g_q, u_q], axis=0).reshape(2 * ff, (h // 64) * 18)
                    blob = _mtp_blob_of(gu, d_q.reshape(h, (ff // 64) * 18), h, ff)
                f.write(blob)
                experts_bytes += len(blob)
        if mtp_experts in ("q4_0", "q8_0"):
            (rt / "format.txt").write_text(mtp_experts + "\n", encoding="utf-8")
        elif (rt / "format.txt").exists():
            (rt / "format.txt").unlink()
        return {
            "status": "ready", "dir": "mtp-rt", "block": block,
            "dense_tensors": len(lines), "dense_bytes": off,
            "experts_per_layer": ne,
            "experts_format": {"q2_0": "Q2_0", "q4_0": "Q4_0", "q8_0": "Q8_0"}[mtp_experts],
            "experts_bytes": experts_bytes,
        }

    def _q8_dense_target(self, name: str) -> bool:
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        return bool(m and self.q8_dense and int(m.group(1)) < self.n_layers and m.group(2) in Q8_DENSE_SUFFIXES)

    def _write_dense(self) -> None:
        dense_path = self.out_dir / "dense.bin"
        with open(dense_path, "wb") as out:
            def pad_file() -> int:
                here = out.tell()
                pad = (-here) % ALIGN
                out.write(b"\0" * pad)
                return here + pad

            def add_row(dst_name, idx_kind, src_off, src_bytes, dst_off, dst_bytes,
                        ne0, ne1, *extra) -> None:
                row = [dst_name, 0, idx_kind, src_off, src_bytes, dst_off, dst_bytes, ne0, ne1]
                row.extend(extra)
                self.dense_rows.append(" ".join(map(str, row)))

            for name, kind, shape, write in self.tensors:
                if EXPERT_RE.match(name):
                    continue
                elems = int(np.prod(shape)) if shape else 1
                expected = A._tensor_nbytes(kind, shape)
                split = self._fused_split(name, shape)
                if split is not None:
                    if kind not in ("BF16", "F16", "F32"):
                        raise ValueError(f"{name}: fused split expects a raw float tensor, got {kind}")
                    with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                        tw = _Writer(tmp, expected)
                        write(tw)
                        if tw.written != expected:
                            raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                        tmp.seek(0)
                        ne0 = int(shape[0]) if shape else 0
                        row_bytes = expected // int(shape[1])
                        idx_kind = {"F32": 2, "BF16": 4, "F16": 5}[kind]
                        for dst_name, dst_rows in split:
                            take = dst_rows * row_bytes
                            data = tmp.read(take)
                            if len(data) != take:
                                raise RuntimeError(f"{dst_name}: short temp read")
                            row_kind = idx_kind
                            if kind == "BF16" and self._q8_dense_target(dst_name):
                                if ne0 % 64:
                                    raise ValueError(f"{dst_name}: n_in {ne0} is not a multiple of 64 for native Q8_0")
                                data = q8_0_native_rows(data, ne0, dst_rows)
                                row_kind = 6
                                self.dense_q8_count += 1
                                self.dense_q8_bytes += len(data)
                            src_off = pad_file()
                            out.write(data)
                            dst_off = align_up(self.dense_pool)
                            add_row(dst_name, row_kind, src_off, len(data), dst_off, len(data),
                                    ne0, dst_rows, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
                            self.dense_pool = dst_off + len(data)
                elif kind == "Q8_0":
                    ne0 = int(shape[0]) if shape else 0
                    ne1 = int(shape[1]) if len(shape) > 1 else 0
                    blocks = elems // 32
                    if expected != blocks * 34:
                        raise RuntimeError(f"{name}: Q8_0 byte count {expected} != {blocks} * 34")
                    src_off = pad_file()
                    if self.q8_dense:
                        # The `--q8-dense` pack serves the head too as kNativeQ8Rows (interleaved GGUF Q8_0 blocks
                        # split per row into qs then d), matching the native MMVQ head path the GGUF packs use.
                        with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                            tw = _Writer(tmp, expected)
                            write(tw)
                            if tw.written != expected:
                                raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                            tmp.seek(0)
                            raw = tmp.read()
                        bpr = ne0 // 32
                        if ne0 % 64 or ne1 <= 0 or blocks != ne1 * bpr:
                            raise ValueError(f"{name}: Q8_0 head shape {ne0}x{ne1} is not native-Q8-row aligned")
                        q = np.frombuffer(raw, dtype=np.uint8).reshape(ne1, bpr, 34)
                        native = np.concatenate([q[:, :, 2:].reshape(ne1, -1), q[:, :, :2].reshape(ne1, -1)], axis=1)
                        data = np.ascontiguousarray(native).tobytes()
                        out.write(data)
                        dst_off = align_up(self.dense_pool)
                        add_row(name, 6, src_off, len(data), dst_off, len(data),
                                ne0, ne1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
                        self.dense_pool = dst_off + len(data)
                        self.dense_q8_count += 1
                        self.dense_q8_bytes += len(data)
                        continue
                    # GGUF Q8_0 writes interleaved {fp16 d; int8 qs[32]} blocks; WeightTable wants two planes:
                    # all codes, then fp16 scales (which it widens to f32 at load).  The on-disk span is the
                    # source form (fp16 scales); the destination arena span is the engine form (f32 scales).
                    with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                        tw = _Writer(tmp, expected)
                        write(tw)
                        if tw.written != expected:
                            raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                        # codes plane: 32 bytes per block (skip the 2-byte fp16 scale).  The canonical
                        # S8 form stores unsigned codes 0..255 and code_bias -128 (the source Q8_0 block
                        # has signed int8): shift +128 so code + code_bias recovers the signed value.
                        tmp.seek(0)
                        remaining = blocks
                        while remaining:
                            take = min(remaining, 8192)
                            raw = tmp.read(take * 34)
                            if len(raw) != take * 34:
                                raise RuntimeError(f"{name}: short temp read")
                            arr = np.frombuffer(raw, dtype=np.uint8).reshape(take, 34)
                            codes = (arr[:, 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8)
                            out.write(codes.tobytes())
                            remaining -= take
                        # scales plane: fp16 scales
                        tmp.seek(0)
                        remaining = blocks
                        while remaining:
                            take = min(remaining, 16384)
                            raw = tmp.read(take * 34)
                            arr = np.frombuffer(raw, dtype=np.uint8).reshape(take, 34)
                            out.write(arr[:, :2].tobytes())
                            remaining -= take
                    codes_bytes = elems
                    scales_bytes = blocks * 4
                    src_bytes = elems + blocks * 2
                    dst_bytes = codes_bytes + scales_bytes
                    dst_off = align_up(self.dense_pool)
                    add_row(name, 0, src_off, src_bytes, dst_off, dst_bytes,
                            ne0, ne1, 8, -128, 32, 0, 0, codes_bytes, scales_bytes, 0, 1, 0)
                    self.dense_pool = dst_off + dst_bytes
                else:
                    src_off = pad_file()
                    ne0 = int(shape[0]) if shape else 0
                    ne1 = int(shape[1]) if len(shape) > 1 else 0
                    idx_kind = {"F32": 2, "BF16": 4, "F16": 5}[kind]
                    if kind == "BF16" and self._q8_dense_target(name):
                        with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                            tw = _Writer(tmp, expected)
                            write(tw)
                            if tw.written != expected:
                                raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                            tmp.seek(0)
                            raw = tmp.read()
                        if ne0 % 64:
                            raise ValueError(f"{name}: n_in {ne0} is not a multiple of 64 for native Q8_0")
                        data = q8_0_native_rows(raw, ne0, ne1)
                        out.write(data)
                        dst_bytes = len(data)
                        idx_kind = 6
                        self.dense_q8_count += 1
                        self.dense_q8_bytes += dst_bytes
                    elif name.endswith(".ple_conv1d.weight") and kind == "BF16":
                        # The PLE conv1d kernel reads F16 (ple.hpp); iq_pack.py's FORM table narrows this
                        # BF16 tensor to F16 when packing from GGUF.  Do the same here (nearest-even).
                        with tempfile.TemporaryFile(dir=self.out_dir) as tmp:
                            tw = _Writer(tmp, expected)
                            write(tw)
                            if tw.written != expected:
                                raise RuntimeError(f"{name}: wrote {tw.written} bytes, expected {expected}")
                            tmp.seek(0)
                            raw = tmp.read()
                        vals = A.bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
                        if not np.isfinite(vals).all():
                            raise ValueError(f"{name}: non-finite value cannot be converted to F16")
                        f16 = np.asarray(vals, dtype="<f2")
                        if not np.isfinite(f16.astype(np.float32)).all():
                            raise ValueError(f"{name}: value out of F16 range")
                        data = np.ascontiguousarray(f16).tobytes()
                        out.write(data)
                        dst_bytes = len(data)
                        idx_kind = 5
                    else:
                        w = _Writer(out, expected)
                        write(w)
                        if w.written != expected:
                            raise RuntimeError(f"{name}: wrote {w.written} bytes, expected {expected}")
                        dst_bytes = expected
                    dst_off = align_up(self.dense_pool)
                    add_row(name, idx_kind, src_off, dst_bytes, dst_off, dst_bytes,
                            ne0, ne1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
                    self.dense_pool = dst_off + dst_bytes
            self.dense_file = pad_file()
            out.write(b"\0" * (self.dense_file - out.tell()))
        # the header pool is the ENGINE-form arena, not the physical dense.bin size
        self.dense_pool = align_up(self.dense_pool)
        with open(self.out_dir / "index.txt", "w", encoding="utf-8", newline="\n") as fh:
            fh.write("# strata pack index v3 -- generated by tools/autoround_qwen4_native.py\n")
            fh.write(f"# align {ALIGN} pool {self.dense_pool} tensors {len(self.dense_rows)}\n")
            for row in self.dense_rows:
                fh.write(row + "\n")

    def _tier_src(self) -> TierSource:
        if self.tier_model is None:
            raise ValueError("tiered expert formats above Q4_0 need --tier-model (a BF16/F16/F32/FP8 safetensors "
                             "source for the higher-precision roles)")
        if self._tier_source is None:
            self._tier_source = TierSource(self.tier_model)
        return self._tier_source

    def _ar4_src(self) -> A.SourceCheckpoint:
        if self._ar4_source is None:
            self._ar4_source = A.SourceCheckpoint(self.ckpt_dir)
        return self._ar4_source

    def _write_ar4_role(self, layer: int, slot: str, in_f: int, out_f: int,
                        n_expert: int) -> tuple[object, int, int]:
        """Write one layer's role in AutoRound4 layout directly from the AutoRound packed words/scales."""
        src = self._ar4_src()
        if in_f % 128:
            raise ValueError(f"AutoRound4 needs expert input width % 128 == 0, got {in_f}")
        blocks = in_f // 128
        row_blocks = out_f * blocks
        per = row_blocks * 66
        tmp = tempfile.TemporaryFile(dir=self.out_dir)
        for e in range(n_expert):
            base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{slot}"
            if src.has(base + ".weight_packed"):
                pname, sname = base + ".weight_packed", base + ".weight_scale"
                src.require(pname, "I32", [out_f, in_f // 8])
                src.require(sname, "F16", [out_f, blocks])
                raw_p = np.asarray(src.raw_view(pname), dtype=np.uint8).reshape(out_f, blocks, 64)
                raw_s = np.asarray(src.raw_view(sname), dtype=np.uint8).reshape(out_f, blocks, 2)
                out = np.empty((out_f, blocks, 66), dtype=np.uint8)
                out[:, :, :64] = raw_p
                out[:, :, 64:66] = raw_s
            elif src.has(base + ".qweight"):
                # AutoRound auto_gptq layout: qweight I32 [in/8, out], scales F16 [groups, out],
                # qzeros I32 [groups, out/8] symmetric 0x77777777.  Transpose the little-endian words and
                # scales into the same row-major group-128 code bytes + fp16 scale as compressed-tensors.
                qname, sname, zname = base + ".qweight", base + ".scales", base + ".qzeros"
                src.require(qname, "I32", [in_f // 8, out_f])
                src.require(sname, "F16", [blocks, out_f])
                src.require(zname, "I32", [blocks, out_f // 8])
                qw = np.asarray(src.raw_view(qname), dtype=np.uint8).view("<i4").reshape(in_f // 8, out_f)
                sc = np.asarray(src.raw_view(sname), dtype=np.uint8).view("<f2").reshape(blocks, out_f)
                qz = np.asarray(src.raw_view(zname), dtype=np.uint8).view("<i4").reshape(blocks, out_f // 8)
                out = A.gptq_to_ar4_blocks(qw, sc, qz, out_f, in_f)
            else:
                raise KeyError(f"{base}: neither weight_packed nor qweight present")
            tmp.write(out.tobytes())
        tmp.flush()
        tmp.seek(0)
        return tmp, per * n_expert, n_expert

    def _write_mxfp4_role(self, layer: int, slot: str, in_f: int, out_f: int,
                          n_expert: int, x4: bool = False) -> tuple[object, int, int]:
        """Write one layer's role in native MXFP4 BlockX8/BlockX4 layout from compressed-tensors weight_packed/scale."""
        src = self._ar4_src()
        blk_n, blk_b = (128, 68) if x4 else (256, 136)
        if in_f % blk_n:
            raise ValueError(f"{'Mxfp4X4' if x4 else 'Mxfp4'} needs expert input width % {blk_n} == 0, got {in_f}")
        blocks = in_f // 32
        row_blocks = out_f * (in_f // blk_n)
        per = row_blocks * blk_b
        tmp = tempfile.TemporaryFile(dir=self.out_dir)
        regroup = mxfp4_packed_to_blocks_x4 if x4 else mxfp4_packed_to_blocks
        for e in range(n_expert):
            base = f"model.language_model.layers.{layer}.mlp.experts.{e}.{slot}"
            pname, sname = base + ".weight_packed", base + ".weight_scale"
            src.require(pname, "U8", [out_f, in_f // 2])
            src.require(sname, "U8", [out_f, blocks])
            raw_p = np.asarray(src.raw_view(pname), dtype=np.uint8).reshape(out_f, in_f // 2)
            raw_s = np.asarray(src.raw_view(sname), dtype=np.uint8).reshape(out_f, blocks)
            tmp.write(regroup(raw_p, raw_s).tobytes())
        tmp.flush()
        tmp.seek(0)
        return tmp, per * n_expert, n_expert

    def _quantize_tier_role(self, layer: int, slot: str, fmt: str, in_f: int, out_f: int,
                            n_expert: int) -> tuple[object, int, int]:
        """Quantize one layer's role from the tier source, returning (temp file, total bytes, per expert bytes)."""
        src = self._tier_src()
        row_bytes = expert_row_bytes(fmt, in_f)
        per = out_f * row_bytes
        tmp = tempfile.TemporaryFile(dir=self.out_dir)
        for e in range(n_expert):
            mat = src.read_matrix(layer, e, slot)
            if tuple(mat.shape) != (out_f, in_f):
                raise ValueError(f"tier source layer {layer} expert {e} {slot}: shape {list(mat.shape)}, "
                                 f"expected [{out_f}, {in_f}]")
            q = quantize_expert_rows(fmt, mat)
            if q.nbytes != per:
                raise RuntimeError(f"tier source layer {layer} expert {e} {slot}: quantized {q.nbytes} B, "
                                   f"expected {per}")
            tmp.write(q.tobytes())
        tmp.flush()
        tmp.seek(0)
        return tmp, per * n_expert, n_expert

    def _write_experts(self) -> None:
        by_name = {name: (kind, shape, write) for name, kind, shape, write in self.tensors}
        self.expert_tier_plan = load_expert_tier_plan(self.expert_tiers_input, self.n_layers)
        plan_formats = self.expert_tier_plan["formats"]
        trunk = []
        mtp_layers = []
        for name in by_name:
            m = EXPERT_RE.match(name)
            if not m:
                continue
            layer = int(m.group(1))
            if layer not in trunk:
                if layer >= self.n_layers:
                    mtp_layers.append(layer)
                else:
                    trunk.append(layer)
        # MTP layer(s) stay out of experts.bin v1; the manifest records why.
        self.mtp_expert_blocks = sorted(set(mtp_layers))
        if not trunk:
            raise ValueError("no trunk expert tensors to pack")
        trunk.sort()
        # Require contiguous 0..N-1 trunk layers
        if trunk != list(range(len(trunk))):
            raise ValueError(f"trunk expert layers are not contiguous 0..N-1: {trunk[:5]}...")
        needs_tier = any(fmt not in ("Q4_0", "AutoRound4", "Mxfp4", "Mxfp4X4")
                         for l in trunk for fmt in plan_formats[l].values())
        if needs_tier and self.tier_model is None:
            raise ValueError("expert tier plan selects formats above Q4_0; pass --tier-model with a "
                             "higher-precision safetensors source (BF16/F16/F32 or blockwise F8_E4M3)")
        exp_path = self.out_dir / "experts.bin"
        with open(exp_path, "wb") as out:
            for layer in trunk:
                roles = {}
                kinds: dict[str, str] = {}
                for role in ("gate", "up", "down"):
                    name = f"blk.{layer}.ffn_{role}_exps.weight"
                    if name not in by_name:
                        raise KeyError(f"missing expert tensor {name}")
                    kind, shape, write = by_name[name]
                    if kind != "Q4_0":
                        raise ValueError(f"{name}: expected Q4_0 geometry callback, got {kind}")
                    expected = A._tensor_nbytes(kind, shape)
                    n_expert = int(shape[2])
                    in_f, out_f = int(shape[0]), int(shape[1])
                    fmt = plan_formats[layer][role]
                    kinds[role] = fmt
                    if fmt == "Q4_0":
                        # Exact AutoRound INT4 source: callback bytes already are per-expert Q4_0 rows.
                        tmp = tempfile.TemporaryFile(dir=self.out_dir)
                        w = _Writer(tmp, expected)
                        write(w)
                        if w.written != expected:
                            raise RuntimeError(f"{name}: wrote {w.written} bytes, expected {expected}")
                        tmp.seek(0)
                        roles[role] = (tmp, expected, n_expert)
                    elif fmt == "AutoRound4":
                        slot = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role]
                        roles[role] = self._write_ar4_role(layer, slot, in_f, out_f, n_expert)
                        want_bytes = expert_matrix_bytes(fmt, in_f, out_f) * n_expert
                        if roles[role][1] != want_bytes:
                            raise RuntimeError(f"{name}: {fmt} bytes {roles[role][1]} != {want_bytes}")
                    elif fmt in ("Mxfp4", "Mxfp4X4"):
                        slot = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role]
                        roles[role] = self._write_mxfp4_role(layer, slot, in_f, out_f, n_expert, x4=(fmt == "Mxfp4X4"))
                        want_bytes = expert_matrix_bytes(fmt, in_f, out_f) * n_expert
                        if roles[role][1] != want_bytes:
                            raise RuntimeError(f"{name}: {fmt} bytes {roles[role][1]} != {want_bytes}")
                    else:
                        slot = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role]
                        roles[role] = self._quantize_tier_role(layer, slot, fmt, in_f, out_f, n_expert)
                        # sanity: the AutoRound callback's geometry must agree with the tier source
                        want_bytes = expert_matrix_bytes(fmt, in_f, out_f) * n_expert
                        if roles[role][1] != want_bytes:
                            raise RuntimeError(f"{name}: tier {fmt} bytes {roles[role][1]} != {want_bytes}")
                n_expert = roles["gate"][2]
                if any(roles[r][2] != n_expert for r in roles):
                    raise ValueError(f"layer {layer}: roles disagree on n_expert")
                per = {r: roles[r][1] // n_expert for r in roles}
                blob = per["gate"] + per["up"] + per["down"]
                off = self.expert_total
                for e in range(n_expert):
                    for role in ("gate", "up", "down"):
                        tmp, _expected, _n = roles[role]
                        tmp.seek(e * per[role])
                        data = tmp.read(per[role])
                        if len(data) != per[role]:
                            raise RuntimeError(f"layer {layer} expert {e} {role}: short temp read")
                        out.write(data)
                for tmp, _e, _n in roles.values():
                    tmp.close()
                for role in ("gate", "up", "down"):
                    fmt = kinds[role]
                    self.expert_format_bytes[fmt] = self.expert_format_bytes.get(fmt, 0) + per[role] * n_expert
                    self.expert_format_roles[fmt] = self.expert_format_roles.get(fmt, 0) + 1
                self.expert_total += blob * n_expert
                self.expert_rows.append({
                    "layer": layer, "gate": kinds["gate"], "up": kinds["up"], "down": kinds["down"],
                    "gate_type": EXPERT_FORMATS[kinds["gate"]][0],
                    "up_type": EXPERT_FORMATS[kinds["up"]][0],
                    "down_type": EXPERT_FORMATS[kinds["down"]][0],
                    "offset": off, "blob": blob,
                })
        mixed_gu = any(row["gate_type"] != row["up_type"] for row in self.expert_rows)
        uniform = len(self.expert_format_bytes) == 1
        with open(self.out_dir / "native_experts.txt", "w", encoding="utf-8", newline="\n") as fh:
            if uniform and "Q4_0" in self.expert_format_bytes:
                fh.write("# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
                         f"(n_expert {n_expert}, total {self.expert_total}; Q4_0 = ggml type 2)\n")
                for row in self.expert_rows:
                    fh.write(f"{row['layer']} 2 2 {row['offset']} {row['blob']}\n")
            elif mixed_gu:
                fmts = ", ".join(f"{k}={v[0]}" for k, v in sorted(EXPERT_FORMATS.items()))
                fh.write("# xestrata native experts xs3: layer gate,up_type d_type offset blob_bytes "
                         f"(n_expert {n_expert}, total {self.expert_total}; {fmts})\n")
                for row in self.expert_rows:
                    fh.write(f"{row['layer']} {row['gate_type']},{row['up_type']} {row['down_type']} "
                             f"{row['offset']} {row['blob']}\n")
            else:
                fmts = ", ".join(f"{k}={v[0]}" for k, v in sorted(EXPERT_FORMATS.items()))
                fh.write("# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
                         f"(n_expert {n_expert}, total {self.expert_total}; {fmts})\n")
                for row in self.expert_rows:
                    fh.write(f"{row['layer']} {row['gate_type']} {row['down_type']} "
                             f"{row['offset']} {row['blob']}\n")

    def _write_vision(self, ckpt: pathlib.Path, cfg: dict) -> dict:
        """Write the checkpoint's Qwen3-VL vision tower as a native `vision.safetensors` (no GGUF mmproj).

        Tensor names and layouts match the engine's Qwen3-VL `clip` graph (`v.*`, `mm.*`): the two temporal patch
        frames are separate F32 tensors, norms/biases/positions/embeddings are F32, the attention/MLP/merger linear
        weights are BF16 as the checkpoint ships them.  The vision config rides in safetensors `__metadata__`.
        """
        vc = cfg.get("vision_config")
        if not vc:
            return {"status": "absent", "note": "the checkpoint has no vision_config"}
        src = A.SourceCheckpoint(ckpt)
        pfx = "model.visual."
        if not src.has(pfx + "patch_embed.proj.weight"):
            return {"status": "absent", "note": "the checkpoint has no vision tensors"}
        depth = int(vc["depth"])
        hidden = int(vc["hidden_size"])
        ffn = int(vc["intermediate_size"])
        out_dim = int(vc["out_hidden_size"])
        patch = int(vc["patch_size"])
        in_ch = int(vc.get("in_channels", 3))
        temporal = int(vc.get("temporal_patch_size", 2))
        num_pos = int(vc["num_position_embeddings"])
        merge = int(vc["spatial_merge_size"])
        num_heads = int(vc["num_heads"])
        merged = hidden * merge * merge
        deepstack = list(vc.get("deepstack_visual_indexes") or [])
        if deepstack:
            raise ValueError("vision deepstack tensors are not supported by the native vision adapter yet")
        if temporal != 2:
            raise ValueError(f"vision temporal patch size must be 2, got {temporal}")

        # The writer's tensor list: (name, safetensors dtype, shape [out, in] standard, bytes producer).
        specs: list[tuple[str, str, list[int], object]] = []

        def f32_from_bf16(src_name: str, dst_name: str, shape: list[int]):
            src.require(src_name, "BF16", shape)
            specs.append((dst_name, "F32", shape,
                          lambda n=src_name: np.asarray(A.bf16_to_f32(src.raw_view(n)), dtype="<f4").tobytes()))

        def bf16_raw(src_name: str, dst_name: str, shape: list[int]):
            src.require(src_name, "BF16", shape)
            specs.append((dst_name, "BF16", shape, lambda n=src_name: src.raw_view(n).tobytes()))

        patch_name = pfx + "patch_embed.proj.weight"
        patch_shape = [hidden, in_ch, temporal, patch, patch]
        src.require(patch_name, "BF16", patch_shape)
        frames = A.bf16_to_f32(src.raw_view(patch_name)).reshape(hidden, in_ch, temporal, patch, patch)
        for t in range(2):
            frame = np.ascontiguousarray(frames[:, :, t, :, :], dtype="<f4").tobytes()
            specs.append(("v.patch_embd.weight" if t == 0 else "v.patch_embd.weight.1", "F32",
                          [hidden, in_ch, patch, patch], lambda d=frame: d))
        f32_from_bf16(pfx + "patch_embed.proj.bias", "v.patch_embd.bias", [hidden])
        f32_from_bf16(pfx + "pos_embed.weight", "v.position_embd.weight", [num_pos, hidden])
        f32_from_bf16(pfx + "merger.norm.weight", "v.post_ln.weight", [hidden])
        f32_from_bf16(pfx + "merger.norm.bias", "v.post_ln.bias", [hidden])
        bf16_raw(pfx + "merger.linear_fc1.weight", "mm.0.weight", [merged, merged])
        f32_from_bf16(pfx + "merger.linear_fc1.bias", "mm.0.bias", [merged])
        bf16_raw(pfx + "merger.linear_fc2.weight", "mm.2.weight", [out_dim, merged])
        f32_from_bf16(pfx + "merger.linear_fc2.bias", "mm.2.bias", [out_dim])
        for i in range(depth):
            hp = f"{pfx}blocks.{i}."
            dp = f"v.blk.{i}."
            f32_from_bf16(hp + "norm1.weight", dp + "ln1.weight", [hidden])
            f32_from_bf16(hp + "norm1.bias", dp + "ln1.bias", [hidden])
            f32_from_bf16(hp + "norm2.weight", dp + "ln2.weight", [hidden])
            f32_from_bf16(hp + "norm2.bias", dp + "ln2.bias", [hidden])
            bf16_raw(hp + "attn.qkv.weight", dp + "attn_qkv.weight", [3 * hidden, hidden])
            f32_from_bf16(hp + "attn.qkv.bias", dp + "attn_qkv.bias", [3 * hidden])
            bf16_raw(hp + "attn.proj.weight", dp + "attn_out.weight", [hidden, hidden])
            f32_from_bf16(hp + "attn.proj.bias", dp + "attn_out.bias", [hidden])
            bf16_raw(hp + "mlp.linear_fc1.weight", dp + "ffn_up.weight", [ffn, hidden])
            f32_from_bf16(hp + "mlp.linear_fc1.bias", dp + "ffn_up.bias", [ffn])
            bf16_raw(hp + "mlp.linear_fc2.weight", dp + "ffn_down.weight", [hidden, ffn])
            f32_from_bf16(hp + "mlp.linear_fc2.bias", dp + "ffn_down.bias", [hidden])

        itemsize = {"F32": 4, "BF16": 2, "F16": 2}
        offsets: list[tuple[str, object, int, int]] = []
        header: dict = {}
        off = 0
        for name, dtype, shape, getter in specs:
            n = int(np.prod(shape)) * itemsize[dtype]
            if n % 4:
                raise RuntimeError(f"{name}: {n} bytes is not 4-byte aligned")
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
            offsets.append((name, getter, off, n))
            off += n
        tc = cfg.get("text_config", {})
        eps = float(tc.get("rms_norm_eps", 1e-6))
        vision_meta = {
            "format": "xeway-native-vision-v1",
            "projector_type": "qwen3vl_merger",
            "block_count": str(depth),
            "embedding_length": str(hidden),
            "feed_forward_length": str(ffn),
            "projection_dim": str(out_dim),
            "attention.head_count": str(num_heads),
            "attention.layer_norm_epsilon": repr(eps),
            "patch_size": str(patch),
            "spatial_merge_size": str(merge),
            "temporal_patch_size": str(temporal),
            "in_channels": str(in_ch),
            "num_position_embeddings": str(num_pos),
            "deepstack_visual_indexes": json.dumps(deepstack),
            "image_mean": json.dumps([0.5, 0.5, 0.5]),
            "image_std": json.dumps([0.5, 0.5, 0.5]),
        }
        header["__metadata__"] = {"xeway.vision." + k: v for k, v in vision_meta.items()}
        hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hdr += b" " * ((-len(hdr)) % 8)
        out_path = self.out_dir / "vision.safetensors"
        with open(out_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr)))
            fh.write(hdr)
            written = 0
            for name, getter, o0, n in offsets:
                if written != o0:
                    raise RuntimeError(f"{name}: offset {o0} != {written}")
                data = getter()
                if len(data) != n:
                    raise RuntimeError(f"{name}: wrote {len(data)} bytes, expected {n}")
                fh.write(data)
                written += n
        total = out_path.stat().st_size
        return {"status": "ready", "file": "vision.safetensors", "format": "xeway-native-vision-v1",
                "projector_type": "qwen3vl_merger", "tensors": len(specs), "blocks": depth,
                "projection_dim": out_dim, "bytes": total,
                "header_bytes": 8 + len(hdr), "data_bytes": off}

    def _write_ple(self, ckpt: pathlib.Path, ple_format: str | None = None) -> dict:
        ple_format = ple_format or self.ple_format
        ple_ckpt = self.ple_model if self.ple_model is not None else ckpt
        src = A.SourceCheckpoint(ple_ckpt)
        # An optional separate FP8 PLE table may carry one scalar scale (F8_E4M3 shards +
        # ngram_embedding.weight_scale BF16 [1]); read it once before the shard loop.  The Qwen3.8
        # pack uses the checkpoint's own BF16 PLE shards, not this path.
        global_scale = None
        for gname in src.where:
            if gname.endswith(".ngram_embedding.weight_scale"):
                ginfo = src.require(gname)
                graw = src.raw_view(gname)
                if ginfo[1] == "BF16":
                    gv = A.bf16_to_f32(graw).reshape(-1)
                elif ginfo[1] == "F16":
                    gv = np.asarray(graw.view("<f2"), dtype=np.float32).reshape(-1)
                elif ginfo[1] == "F32":
                    gv = np.asarray(graw.view("<f4"), dtype=np.float32).reshape(-1)
                else:
                    raise ValueError(f"{gname}: unsupported PLE scale dtype {ginfo[1]}")
                if gv.size != 1 or not np.isfinite(gv).all():
                    raise ValueError(f"{gname}: expected one finite scalar, got shape {ginfo[2]}")
                global_scale = float(gv[0])
        shards = []
        for name in src.where:
            if ".layers." in name and ".ple.ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight"):
                k = int(name.rsplit(".shard_", 1)[1].split(".")[0])
                shards.append((k, name))
        if not shards:
            return {"status": "absent", "rows": 0, "head_dim": 0, "bytes": 0}
        shards.sort()
        if [k for k, _ in shards] != list(range(len(shards))):
            raise ValueError("PLE ngram shards are not numbered 0..N-1 without gaps")
        rows = 0
        dim = None
        ple_path = self.out_dir / "ple.bin"
        mx_decoded = False
        fp8_decoded = False
        e4_lut = None
        e8_lut = None
        with open(ple_path, "wb") as fh:
            for _k, name in shards:
                info = src.where[name]
                if len(info[2]) != 2:
                    raise ValueError(f"{name}: expected 2-D tensor")
                if dim is None:
                    dim = int(info[2][1])
                if int(info[2][1]) != dim:
                    raise ValueError(f"{name}: inconsistent head dim")
                shard_rows = int(info[2][0])
                is_mxfp8 = info[1] in ("F8_E4M3", "F8_E4M3FN") and src.has(name + "_scale")
                if is_mxfp8:
                    mx_decoded = True
                    sinfo = src.require(name + "_scale", "U8", [shard_rows, dim // 32])
                    if dim % 32:
                        raise ValueError(f"MXFP8 PLE needs head_dim % 32 == 0, got {dim}")
                    if e4_lut is None:
                        e4_lut = e4m3fn_to_f32(np.arange(256, dtype=np.uint8))
                    if e8_lut is None:
                        ex = np.arange(256, dtype=np.uint32)
                        bits = np.where(ex == 0, np.uint32(0x00400000), ex << 23).astype(np.uint32)
                        e8_lut = bits.view(np.float32)
                    raw = src.raw_view(name)
                    raw_s = src.raw_view(name + "_scale")
                    chunk = 32768
                    for r0 in range(0, shard_rows, chunk):
                        r1 = min(shard_rows, r0 + chunk)
                        vals = e4_lut[raw[r0 * dim:r1 * dim]].reshape(r1 - r0, dim)
                        srows = raw_s[r0 * (dim // 32):r1 * (dim // 32)].reshape(r1 - r0, dim // 32)
                        scales = e8_lut[srows]
                        arr = vals * np.repeat(scales, 32, axis=1)
                        if ple_format == "q8_0":
                            fh.write(A.q8_0_rows(arr).tobytes())
                        else:
                            u = arr.astype(np.float32).view(np.uint32)
                            bf = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")
                            fh.write(bf.tobytes())
                elif info[1] in ("F8_E4M3", "F8_E4M3FN"):
                    if global_scale is None:
                        raise ValueError(f"{name}: FP8 PLE table has no ngram_embedding.weight_scale")
                    if ple_format == "q8_0" and dim % 32:
                        raise ValueError(f"Q8_0 PLE needs head_dim % 32 == 0, got {dim}")
                    fp8_decoded = True
                    if e4_lut is None:
                        e4_lut = e4m3fn_to_f32(np.arange(256, dtype=np.uint8))
                    raw = src.raw_view(name)
                    chunk = 32768
                    for r0 in range(0, shard_rows, chunk):
                        r1 = min(shard_rows, r0 + chunk)
                        arr = e4_lut[raw[r0 * dim:r1 * dim]].reshape(r1 - r0, dim) * np.float32(global_scale)
                        if ple_format == "q8_0":
                            fh.write(A.q8_0_rows(arr).tobytes())
                        else:
                            u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
                            bf = ((u + np.uint32(0x7FFF) + ((u >> 16) & 1)) >> 16).astype("<u2")
                            fh.write(bf.tobytes())
                elif info[1] == "BF16":
                    if ple_format == "q8_0":
                        if dim % 32:
                            raise ValueError(f"Q8_0 PLE needs head_dim % 32 == 0, got {dim}")
                        raw = src.raw_view(name)
                        chunk = 32768
                        for r0 in range(0, shard_rows, chunk):
                            r1 = min(shard_rows, r0 + chunk)
                            rb = raw[r0 * dim * 2:r1 * dim * 2]
                            arr = A.bf16_to_f32(rb).reshape(r1 - r0, dim)
                            fh.write(A.q8_0_rows(arr).tobytes())
                    else:
                        fh.write(src.raw_view(name))
                else:
                    raise ValueError(f"{name}: unsupported PLE tensor dtype {info[1]}")
                rows += shard_rows
        fmt = "Q8_0" if ple_format == "q8_0" else "BF16"
        status = ("mxfp8-decoded-" if mx_decoded else "fp8-decoded-" if fp8_decoded else "raw-") + \
                 ("q8_0" if ple_format == "q8_0" else "bf16")
        out = {"status": status, "format": fmt, "file": "ple.bin", "shards": len(shards), "rows": rows,
               "head_dim": dim, "bytes": ple_path.stat().st_size}
        if self.ple_model is not None:
            out["ple_checkpoint"] = str(ple_ckpt.resolve())
        if mx_decoded:
            out["source_format"] = "MXFP8 F8_E4M3 group-32 E8M0"
        elif fp8_decoded:
            out["source_format"] = f"F8_E4M3 scalar weight_scale {global_scale}"
        return out

    def _tokenizer(self, ckpt: pathlib.Path, vocab_size: int) -> dict:
        has_tok = (ckpt / "tokenizer-compat" / "tokenizer.json").is_file() or (ckpt / "tokenizer.json").is_file()
        if not has_tok:
            return {"status": "missing-in-checkpoint"}
        A.make_tokenizer(ckpt, self.out_dir, vocab_size)
        return {"status": "ready", "dir": "tokenizer",
                "files": sorted(p.name for p in (self.out_dir / "tokenizer").iterdir() if p.is_file())}

    def finalize(self, ckpt: pathlib.Path, cfg: dict) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = pathlib.Path(ckpt)
        self.n_layers = int(cfg["text_config"]["num_hidden_layers"])
        self.mtp_expert_blocks: list[int] = []
        vocab = int(cfg["text_config"]["vocab_size"])
        reuse_manifest = None
        if self.reuse_dir is not None:
            # Reuse a frozen pack's unchanged dense/PLE/vision/MTP/tokenizer files as symlinks; only experts.bin,
            # native_experts.txt and the manifest are rewritten (tier experiments cost only expert bytes on disk).
            reuse_manifest = json.loads((self.reuse_dir / "xeway_model.json").read_text(encoding="utf-8"))
            for entry in reuse_manifest.get("files", []):
                rel = entry["path"]
                # model.meta is rewritten below: never symlink it back into the frozen pack (writing through
                # that link would touch the reference pack).
                if rel in ("experts.bin", "native_experts.txt", "model.meta", "xeway_model.json"):
                    continue
                src = self.reuse_dir / rel
                dst = self.out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    os.symlink(src.resolve(), dst)
            self._metadata_file()
            self._write_experts()
            dense = reuse_manifest["dense"]
            self.dense_pool = int(dense.get("pool_bytes", 0))
            self.dense_rows = [""] * int(dense.get("tensors", 0))
            self.dense_q8_count = int(dense.get("q8_0_native_rows", 0))
            self.dense_q8_bytes = int(dense.get("q8_0_bytes", 0))
            mtp_rt = reuse_manifest["mtp"]
            vision = reuse_manifest["vision"]
            ple = reuse_manifest["ple"]
            tokenizer = reuse_manifest["tokenizer"]
        else:
            self._metadata_file()
            self._write_dense()
            self._write_experts()
            mtp_rt = self._write_mtp_rt(cfg)
            vision = self._write_vision(ckpt, cfg)
            ple = self._write_ple(ckpt)
            tokenizer = self._tokenizer(ckpt, vocab)

        meta = self.meta_keys
        n_layers = int(meta.get("qwen4exp.block_count", 0)) - int(meta.get("qwen4exp.nextn_predict_layers", 0))
        reuse_entries = {e["path"]: e for e in (reuse_manifest or {}).get("files", [])}
        files = []
        for p in sorted(self.out_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.out_dir).as_posix()
            if rel == "xeway_model.json":
                continue
            if self.reuse_dir is not None and rel in reuse_entries and rel not in (
                    "experts.bin", "native_experts.txt", "model.meta"):
                entry = dict(reuse_entries[rel])
            else:
                entry = {"path": rel, "bytes": p.stat().st_size}
                if self.hash_files:
                    h = hashlib.sha256()
                    with open(p, "rb") as fh:
                        for chunk in iter(lambda: fh.read(8 << 20), b""):
                            h.update(chunk)
                    entry["sha256"] = h.hexdigest()
            files.append(entry)
        tier_plan = self.expert_tier_plan or load_expert_tier_plan(None, n_layers)
        tier_formats = sorted(self.expert_format_bytes)
        tier_format_info = {
            fmt: {
                "ggml_type": EXPERT_FORMATS[fmt][0],
                "roles": self.expert_format_roles.get(fmt, 0),
                "bytes": self.expert_format_bytes.get(fmt, 0),
            }
            for fmt in tier_formats
        }
        uniform_q4 = tier_formats == ["Q4_0"]
        if os.environ.get("XEWAY_SOURCE_REPO"):
            src_repo = os.environ["XEWAY_SOURCE_REPO"]
            src_rev = os.environ.get("XEWAY_SOURCE_REVISION", "unpinned")
        elif "Mxfp4" in self.expert_format_bytes or "Mxfp4X4" in self.expert_format_bytes:
            if self.n_layers == 48:
                src_repo = "intel-ai/Qwen3.8-Flash-Next-MXFP4-BF16Attn-PLEMXFP8-CT-AutoRound"
                src_rev = "702d11040133d16544b1621400b62d164e594b94"
            else:
                src_repo = "intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound"
                src_rev = "unpinned"
        elif cfg.get("quantization_config", {}).get("quant_method") == "auto-round":
            src_repo = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound"
            src_rev = os.environ.get("XEWAY_SOURCE_REVISION", "unpinned")
        else:
            src_repo = "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound"
            src_rev = "98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d"
        source_info = {
            "repository": src_repo,
            "revision": src_rev,
            "checkpoint": str(ckpt.resolve()),
        }
        tcfg = cfg.get("text_config", {})
        hidden_size = int(tcfg.get("hidden_size", 0))
        geometry = os.environ.get("XEWAY_GEOMETRY")
        if not geometry:
            if n_layers == 48 and hidden_size == 2560:
                geometry = "flash_next"
            else:
                geometry = "qwen4_35b_a3b"
        if self.tier_model is not None and not uniform_q4:
            source_info["tier_source"] = {
                "checkpoint": str(self.tier_model.resolve()),
                "roles": "all expert roles whose format is not Q4_0",
                "format": tier_source_format(self.tier_model),
            }
        if uniform_q4:
            expert_quant = {
                "experts": {"method": "AutoRound W4A16 group-128", "engine_pack": "Q4_0", "type_id": 2,
                            "weights_exact": True},
                "dense": ("BF16/F32/F16 source forms in dense.bin; native Q8_0 projections when --q8-dense "
                          f"({self.dense_q8_count} tensors, {self.dense_q8_bytes} B); canonical-or-native Q8_0 lm_head"),
                "ple": f"raw {ple.get('format', 'BF16')} table in ple.bin",
            }
        else:
            if tier_formats == ["Mxfp4"]:
                method = ("AutoRound MXFP4 group-32 native layout: E2M1 split_half BlockX8, E8M0 scale per 32 "
                          "(checkpoint nibble order regrouped, values unchanged)")
            elif tier_formats == ["AutoRound4"]:
                method = "AutoRound W4A16 group-128 native layout: packed codes unchanged, one fp16 scale per 128"
            elif tier_formats == ["AutoRound8"]:
                method = "AutoRound INT8 group-128 native layout: symmetric int8 codes + one fp16 scale per 128"
            elif tier_formats == ["AutoRound3"]:
                method = "AutoRound INT3 group-128 native layout: 3-bit affine codes + fp16 scale/bias per 128"
            elif tier_formats == ["AutoRound2"]:
                method = "AutoRound INT2 group-128 native layout: 2-bit affine codes + fp16 scale/bias per 128"
            else:
                method = ("tiered experts: AutoRound native group-128 formats (AutoRound4/8/3/2 and/or "
                          "Q4_0/Q5_0/Q6_K/Q8_0 roles from the tier source)")
            expert_quant = {
                "experts": {
                    "method": method,
                    "engine_pack": "mixed" if len(tier_formats) > 1 else tier_formats[0],
                    "formats": tier_format_info,
                    "tier_plan": {"name": tier_plan["name"], "sha256": tier_plan["sha256"],
                                  "source": tier_plan["source"]},
                },
                "dense": ("BF16/F32/F16 source forms in dense.bin; native Q8_0 projections when --q8-dense "
                          f"({self.dense_q8_count} tensors, {self.dense_q8_bytes} B); canonical-or-native Q8_0 lm_head"),
                "ple": f"raw {ple.get('format', 'BF16')} table in ple.bin",
            }
        manifest = {
            "format": "xeway-native-auto-round-v1",
            "version": 1,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": source_info,
            "architecture": "qwen4exp",
            "geometry": geometry,
            "config": {
                "hidden_size": int(cfg["text_config"]["hidden_size"]),
                "num_hidden_layers": n_layers,
                "num_experts": int(cfg["text_config"]["num_experts"]),
                "num_experts_per_tok": int(cfg["text_config"]["num_experts_per_tok"]),
                "moe_intermediate_size": int(cfg["text_config"]["moe_intermediate_size"]),
                "vocab_size": vocab,
                "max_position_embeddings": int(cfg["text_config"]["max_position_embeddings"]),
            },
            "quantization": expert_quant,
            "metadata_file": "model.meta",
            "dense": {"file": "dense.bin", "index": "index.txt", "alignment": ALIGN,
                      "pool_bytes": self.dense_pool, "tensors": len(self.dense_rows),
                      "q8_0_native_rows": self.dense_q8_count, "q8_0_bytes": self.dense_q8_bytes},
            "experts": {
                "file": "experts.bin", "layout": "native_experts.txt",
                "layout_version": "xs3" if any(r["gate_type"] != r["up_type"] for r in self.expert_rows) else "xs1",
                "format": tier_formats[0] if len(tier_formats) == 1 else "mixed",
                "formats": tier_format_info,
                "tier_plan": {"name": tier_plan["name"], "sha256": tier_plan["sha256"],
                              "source": tier_plan["source"]},
                "layers": len(self.expert_rows), "experts_per_layer": roles_n_expert(self),
                "bytes": self.expert_total, "mtp_expert_blocks_not_packed": self.mtp_expert_blocks,
            },
            "ple": ple,
            "tokenizer": tokenizer,
            "mtp": mtp_rt,
            "vision": vision,
            "files": files,
            "engine_contract": {
                "loader": "xeway-native-auto-round-v1",
                "no_gguf_weight_shard": True,
                "no_gguf_metadata_shard": True,
                "requires": ["WeightTable canonical dense", "native experts.bin", "raw PLE table",
                             "model.meta geometry parser",
                             "native mtp-rt/ (dense.txt, dense.bin, Q2_0/Q4_0/Q8_0 experts.bin) when MTP is enabled",
                             "native vision.safetensors when vision is enabled"],
            },
        }
        (self.out_dir / "xeway_model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest


def roles_n_expert(writer: NativePackWriter) -> int:
    # native_experts.txt header carries the expert count; keep one canonical number in the manifest too
    for line in (writer.out_dir / "native_experts.txt").read_text(encoding="utf-8").splitlines():
        if "n_expert " in line:
            return int(line.split("n_expert ", 1)[1].split(",", 1)[0].split(")", 1)[0].strip())
    return 0


def build_native_pack(ckpt: pathlib.Path, out_dir: pathlib.Path, hash_files: bool = True,
                      q8_dense: bool = False, mtp_experts: str = "q2_0", ple_format: str = "q8_0",
                      expert_tiers=None, tier_model: pathlib.Path | str | None = None,
                      reuse_pack: pathlib.Path | str | None = None,
                      ple_model: pathlib.Path | str | None = None) -> dict:
    """Run the converter's tensor mapping through NativePackWriter and write the native pack."""
    ckpt = pathlib.Path(ckpt)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    # The native engine implements the AutoRound W4A16 group-128 expert layout (AutoRound4) and MXFP4
    # (compressed-tensors mxfp4-pack-quantized experts, E8M0 scaling, with MXFP8 PLE n-gram shards decoded to the
    # pack's PLE table).  Other compressed-tensors AutoRound exports or planned INT8/INT3/INT2 tiers need their
    # own calibrated checkpoints/kernels; fail early with the actual tier.
    qcfg = cfg.get("quantization_config") or {}
    mxfp4_ckpt = False
    gptq_ckpt = False
    if isinstance(qcfg, dict) and qcfg.get("quant_method") == "auto-round":
        bits = int(qcfg.get("bits", 0) or 0)
        group = int(qcfg.get("group_size", 0) or 0)
        fmt = qcfg.get("packing_format")
        if not (bits == 4 and group == 128 and bool(qcfg.get("sym", True))
                and str(fmt or "").startswith("auto_round:auto_gptq")):
            raise ValueError(f"native pack writer supports AutoRound GPTQ only at 4-bit group-128 symmetric "
                             f"(auto_round:auto_gptq); got bits={bits} group={group} sym={qcfg.get('sym')} "
                             f"format={fmt!r}")
        if qcfg.get("data_type") != "int":
            raise ValueError(f"native pack writer supports integer AutoRound GPTQ, got data_type={qcfg.get('data_type')!r}")
        gptq_ckpt = True
    elif isinstance(qcfg, dict) and qcfg.get("quant_method") == "compressed-tensors":
        groups = qcfg.get("config_groups") or {}
        glist = [g for g in groups.values() if isinstance(g, dict)] if isinstance(groups, dict) else []
        mxfp4_groups = [
            g for g in glist
            if str(g.get("format") or "").startswith("mxfp4")
            and isinstance(g.get("weights"), dict)
            and g["weights"].get("num_bits") == 4
            and str(g["weights"].get("type")) == "float"
            and g["weights"].get("group_size") == 32
        ]
        w = {}
        for g in glist:
            if isinstance(g.get("weights"), dict):
                w = g["weights"]
                break
        bits, kind, group = w.get("num_bits"), w.get("type"), w.get("group_size")
        fmt = qcfg.get("format")
        int4_ok = (kind == "int" and bits == 4 and group == 128 and fmt == "pack-quantized")
        if mxfp4_groups:
            other_groups = [g for g in glist if g not in mxfp4_groups]
            other_ok = all(
                g.get("format") == "mxfp8-quantized"
                and isinstance(g.get("targets"), list) and len(g["targets"]) > 0
                and all(isinstance(t, str) and ("ngram_embedding" in t or "ple_embedding" in t)
                        for t in g["targets"])
                for g in other_groups
            )
            if not other_ok:
                raise ValueError("native pack writer supports MXFP4 expert checkpoints only when the other "
                                 "quantized tensors are MXFP8 PLE n-gram shards; this mixed checkpoint quantizes "
                                 "other modules")
            mxfp4_ckpt = True
        if not (int4_ok or mxfp4_ckpt):
            supported = "AutoRound W4A16 group-128 pack-quantized or MXFP4 experts + MXFP8 PLE"
            if str(fmt or "").startswith("mxfp8") or (kind == "float" and bits == 8):
                why = ("MXFP8 compressed-tensors native expert kernels are not implemented; MXFP4 experts (with "
                       "MXFP8 PLE decoded to the pack PLE table) or the vLLM-XPU sidecar are supported")
            elif bits in (8, 3, 2):
                why = (f"AutoRound INT{bits} needs an AutoRound-calibrated checkpoint plus native expert kernels; "
                       "INT8/INT3/INT2 tiers are planned")
            else:
                why = f"quantization {fmt!r} ({bits}-bit {kind}, group {group}) is not supported"
            raise ValueError(f"native pack writer supports {supported} only; {why}")
    if mxfp4_ckpt and expert_tiers is None:
        expert_tiers = ROOT / "tools/tier_plans/qwen4-35b-autoround-mxfp4.json"
    if gptq_ckpt and expert_tiers is None:
        default_plan = ROOT / "tools/tier_plans/qwen38-flash-next-autoround-int4.json"
        if default_plan.is_file():
            expert_tiers = default_plan
    holder: dict = {}

    def factory(meta):
        w = NativePackWriter(meta, out_dir, hash_files=hash_files, q8_dense=q8_dense, mtp_experts=mtp_experts,
                             ple_format=ple_format, expert_tiers=expert_tiers, tier_model=tier_model,
                             reuse_pack=reuse_pack, ple_model=ple_model)
        holder["w"] = w
        return w

    old = A.StreamingGgufWriter
    old_build = getattr(A, "_build_main_tensors", None)
    A.StreamingGgufWriter = factory
    try:
        # build_main_gguf writes to a dummy path; NativePackWriter.write ignores it.
        A.build_main_gguf(ckpt, out_dir / ".native-noop.gguf", cfg)
    finally:
        A.StreamingGgufWriter = old
    w: NativePackWriter = holder["w"]
    manifest = w.finalize(ckpt, cfg)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="AutoRound checkpoint directory")
    ap.add_argument("--out", required=True, help="native pack output directory")
    ap.add_argument("--no-hash", action="store_true", help="omit per-file sha256 hashes from the manifest")
    ap.add_argument("--q8-dense", action="store_true",
                    help="serve the native-eligible dense projections as Q8_0 kNativeQ8Rows (smaller and faster on "
                         "the native MMVQ/GEMM path; keeps embedding, norms, HC/router/alpha-beta and PLE key/value in "
                         "their original forms)")
    ap.add_argument("--mtp-experts", choices=("q2_0", "q4_0", "q8_0"), default="q2_0",
                    help="MTP draft routed-expert precision written to mtp-rt/experts.bin")
    ap.add_argument("--ple-format", choices=("bf16", "q8_0"), default="q8_0",
                    help="PLE table format in ple.bin (q8_0 halves the raw BF16 table; bf16 is exact)")
    ap.add_argument("--expert-tiers", metavar="PLAN.json",
                    help="per-layer/role expert format plan (version 1 JSON; see docs/NATIVE_TIERED_EXPERTS.md)")
    ap.add_argument("--tier-model", metavar="DIR",
                    help="source checkpoint for roles whose --expert-tiers format is not Q4_0: a BF16/F16/F32 or "
                         "blockwise-FP8 safetensors checkpoint, or an AutoRound checkpoint (compressed-tensors "
                         "weight_packed/weight_scale or GPTQ qweight/scales/qzeros) to derive tiers from its own "
                         "INT4 experts")
    ap.add_argument("--reuse-pack", metavar="DIR",
                    help="an existing native pack whose unchanged dense/PLE/vision/MTP/tokenizer files are symlinked "
                         "into the new pack; only experts.bin, native_experts.txt and the manifest are written")
    ap.add_argument("--ple-model", metavar="DIR",
                    help="optional separate checkpoint directory holding the PLE n-gram table (e.g. the Qwen3.8 "
                         "fp8 PLE table shards, or a checkpoint whose PLE shards were split out)")
    args = ap.parse_args()
    manifest = build_native_pack(pathlib.Path(args.model), pathlib.Path(args.out), hash_files=not args.no_hash,
                                 q8_dense=args.q8_dense, mtp_experts=args.mtp_experts, ple_format=args.ple_format,
                                 expert_tiers=args.expert_tiers, tier_model=args.tier_model,
                                 reuse_pack=args.reuse_pack, ple_model=args.ple_model)
    print(json.dumps({"format": manifest["format"], "dense": manifest["dense"], "experts": manifest["experts"],
                      "ple": manifest["ple"], "tokenizer": manifest["tokenizer"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
