#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Extract and requantize Hy4 / Hy4.1-Flash's embedded BF16 MTP block (blk.<L>) into a compact native GGUF sidecar.

AngelSlim's Hy4.1-Flash GGUFs bundle the NextN / MTP draft layer (blk.42) in unquantized BF16 (~7.5 GB, including
7.25 GB of BF16 routed experts). PlainModel::load_hy4flash requires native quantized projections and experts, loaded
via `--mtp-gguf <sidecar>` beside shard 1.

This tool streams blk.<L>.* out of shard 1 (or a standalone BF16 MTP GGUF) without holding the full layer in RAM:
  - ordinary projections & nextn.eh_proj -> Q8_0 (type 8, ~160 MB)
  - routed experts (ffn_{gate,up,down}_exps) -> Q5_0 (type 6, default "q8e5", ~2.49 GB) or Q8_0 (~3.85 GB)
  - norms, router, sinks, indexer matrices widened by upload_f32 -> copied verbatim
"""
from __future__ import annotations

import argparse
import os
import pathlib
import struct
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUF_MAGIC, GGUFFile  # noqa: E402

TYPE_F32 = 0
TYPE_Q5_0 = 6
TYPE_Q8_0 = 8
TYPE_BF16 = 30
ALIGNMENT = 32

PROJECTION_SUFFIXES = frozenset({
    "attn_q_a.weight",
    "attn_q_b.weight",
    "attn_kv_a_mqa.weight",
    "attn_k_b.weight",
    "attn_v_b.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
    "ffn_routed_down.weight",
    "ffn_routed_up.weight",
    "indexer_compressor_gate.weight",
    "indexer_compressor_value.weight",
    "nextn.eh_proj.weight",
})

EXPERT_SUFFIXES = frozenset({
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
})

META_SKIP = frozenset({
    "hy_v4_flash.engram.token_map",
})

# Exact GGUF metadata type tags for hy_v4_flash.* keys
_META_TYPE_IDS = {
    "u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5,
    "f32": 6, "bool": 7, "string": 8, "array": 9, "u64": 10, "i64": 11, "f64": 12,
}
_SCALAR_PACK = {
    "u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
    "f32": "<f", "bool": "<?", "u64": "<Q", "i64": "<q", "f64": "<d",
}


def bf16_bytes_to_f32(raw: bytes | memoryview) -> np.ndarray:
    """Convert raw little-endian BF16 bytes into a 1-D float32 numpy array."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def quantize_q8_0(x: np.ndarray) -> bytes:
    """Quantize float32 array (size % 32 == 0) to ggml Q8_0 (34 bytes per 32-element block)."""
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size % 32 != 0:
        raise ValueError(f"Q8_0 requires a multiple of 32 elements, got {arr.size}")
    blk = arr.reshape(-1, 32)
    amax = np.max(np.abs(blk), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)[:, None]
    qs = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
    n = blk.shape[0]
    out = np.empty((n, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes) -> np.ndarray:
    """Reference Q8_0 dequantizer matching engine/include/strata/artifact/dequant.hpp."""
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = buf[:, :2].copy().view("<f2").astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def quantize_q5_0(x: np.ndarray) -> bytes:
    """Quantize float32 array (size % 32 == 0) to ggml Q5_0 (22 bytes per 32-element block).

    Layout matches dequantize_q5_0 in engine/include/strata/artifact/dequant.hpp and ggml quantize_row_q5_0_ref:
      - bytes[0..2]: fp16 scale d = signed_max / -16.0
      - bytes[2..6]: uint32 qh (bit j = 5th bit of element j, j in 0..31)
      - bytes[6..22]: uint8 qs[16] (low nibble = elem j, high nibble = elem j + 16)
    """
    arr = np.asarray(x, dtype=np.float32).reshape(-1)
    if arr.size % 32 != 0:
        raise ValueError(f"Q5_0 requires a multiple of 32 elements, got {arr.size}")
    blk = arr.reshape(-1, 32)
    n = blk.shape[0]
    idx = np.argmax(np.abs(blk), axis=1)
    max_signed = blk[np.arange(n), idx]
    d = (max_signed / -16.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 != 0.0)[:, None]
    # ggml quantize_row_q5_0_ref: round((x * inv_d) + 16), clamped to [0, 31]
    q = np.clip(np.floor(blk * inv_d + 16.5), 0, 31).astype(np.uint8)
    lo = q[:, :16]
    hi = q[:, 16:]
    qs = (lo & 0x0F) | ((hi & 0x0F) << 4)
    bits = ((q >> 4) & 1).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)
    qh = np.bitwise_or.reduce(bits << shifts[None, :], axis=1).astype("<u4")
    out = np.empty((n, 22), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(n, 2)
    out[:, 2:6] = qh.view(np.uint8).reshape(n, 4)
    out[:, 6:] = qs
    return out.tobytes()


def dequantize_q5_0(raw: bytes) -> np.ndarray:
    """Reference Q5_0 dequantizer matching engine/include/strata/artifact/dequant.hpp."""
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 22)
    d = buf[:, :2].copy().view("<f2").astype(np.float32)
    qh = buf[:, 2:6].copy().view("<u4").reshape(-1)
    qs = buf[:, 6:]
    j = np.arange(16, dtype=np.uint32)
    x0 = (qs & 0x0F).astype(np.int32) | (((qh[:, None] >> j[None, :]) & 1) << 4).astype(np.int32)
    x1 = (qs >> 4).astype(np.int32) | (((qh[:, None] >> (j[None, :] + 16)) & 1) << 4).astype(np.int32)
    out = np.empty((buf.shape[0], 32), dtype=np.float32)
    out[:, :16] = (x0 - 16) * d
    out[:, 16:] = (x1 - 16) * d
    return out.reshape(-1)


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _read_raw_kv_blobs(path: pathlib.Path) -> list[tuple[str, int, bytes]]:
    """Read raw (key, value_type_id, raw_value_bytes) from a GGUF v3 header for exact type preservation."""
    out: list[tuple[str, int, bytes]] = []
    with path.open("rb") as fh:
        magic, version, _n_tensors, n_kv = struct.unpack("<IIQQ", fh.read(24))
        if magic != GGUF_MAGIC or version < 2:
            raise ValueError(f"{path}: not a GGUF v2/v3 file")

        def read_str_raw() -> bytes:
            n = struct.unpack("<Q", fh.read(8))[0]
            return struct.pack("<Q", n) + fh.read(n)

        def read_val_raw(vtype: int) -> bytes:
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                return fh.read(sizes[vtype])
            if vtype == 8:
                return read_str_raw()
            if vtype == 9:
                etype, count = struct.unpack("<IQ", fh.read(12))
                if etype in sizes:
                    return struct.pack("<IQ", etype, count) + fh.read(sizes[etype] * count)
                parts = [struct.pack("<IQ", etype, count)]
                for _ in range(count):
                    parts.append(read_val_raw(etype))
                return b"".join(parts)
            raise ValueError(f"{path}: unknown GGUF metadata type {vtype}")

        for _ in range(n_kv):
            klen = struct.unpack("<Q", fh.read(8))[0]
            key = fh.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", fh.read(4))[0]
            raw = read_val_raw(vtype)
            out.append((key, vtype, raw))
    return out


def _pad(offset: int, alignment: int = ALIGNMENT) -> int:
    rem = offset % alignment
    return 0 if rem == 0 else alignment - rem


def _target_type_for(suffix: str, src_type: int, expert_type: int) -> int:
    if src_type not in (TYPE_BF16, TYPE_F32):
        return src_type
    if suffix in EXPERT_SUFFIXES:
        return expert_type
    if suffix in PROJECTION_SUFFIXES:
        return TYPE_Q8_0
    return src_type


def _output_bytes(elements: int, dst_type: int, src_bytes: int) -> int:
    if dst_type == TYPE_Q8_0:
        if elements % 32 != 0:
            raise ValueError(f"Q8_0 needs multiple of 32 elements, got {elements}")
        return (elements // 32) * 34
    if dst_type == TYPE_Q5_0:
        if elements % 32 != 0:
            raise ValueError(f"Q5_0 needs multiple of 32 elements, got {elements}")
        return (elements // 32) * 22
    return src_bytes


def convert_hy4flash_mtp(
    src_path: pathlib.Path,
    dst_path: pathlib.Path,
    *,
    expert_type: str = "q5_0",
    block: int | None = None,
    force: bool = False,
    quiet: bool = False,
) -> dict:
    """Extract and requantize blk.<L>.* from src_path into dst_path atomically."""
    exp_tid = {"q5_0": TYPE_Q5_0, "q8_0": TYPE_Q8_0}.get(expert_type.lower())
    if exp_tid is None:
        raise ValueError(f"unsupported expert_type {expert_type!r}: expected 'q5_0' or 'q8_0'")
    if dst_path.exists() and not force:
        raise FileExistsError(f"{dst_path} already exists (pass --force to overwrite)")

    g = GGUFFile(src_path)
    arch = g.metadata.get("general.architecture")
    if arch != "hy_v4_flash":
        raise ValueError(f"{src_path}: expected general.architecture='hy_v4_flash', got {arch!r}")

    if block is None:
        bc = int(g.metadata.get("hy_v4_flash.block_count", 0))
        nn = int(g.metadata.get("hy_v4_flash.nextn_predict_layers", 0))
        if bc <= 0 or nn < 1:
            raise ValueError(f"{src_path}: block_count={bc}, nextn_predict_layers={nn}: no embedded NextN block")
        block = bc - nn
    prefix = f"blk.{block}."
    selected = sorted([t for t in g.tensors if t.name.startswith(prefix)], key=lambda t: t.name)
    if not selected:
        raise ValueError(f"{src_path}: no tensors starting with {prefix!r}")
    names = {t.name for t in selected}
    if prefix + "nextn.eh_proj.weight" not in names:
        raise ValueError(f"{src_path}: missing {prefix}nextn.eh_proj.weight")

    # Preserve hy_v4_flash.* metadata with exact GGUF types; set clean MTP general.* headers.
    raw_kvs = _read_raw_kv_blobs(src_path)
    out_kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", _META_TYPE_IDS["string"], _pack_string("hy_v4_flash")),
        ("general.type", _META_TYPE_IDS["string"], _pack_string("mtp")),
        ("general.name", _META_TYPE_IDS["string"], _pack_string("Hy4.1-flash MTP draft block")),
        ("general.description", _META_TYPE_IDS["string"], _pack_string(
            f"Hy4.1-flash MTP draft block (blk.{block}), projections Q8_0, experts {expert_type.upper()} for XeWay"
        )),
    ]
    for key, vtype, raw in raw_kvs:
        if key.startswith("hy_v4_flash.") and key not in META_SKIP:
            out_kvs.append((key, vtype, raw))

    # Plan tensor table offsets
    plan: list[tuple[object, int, int, int]] = []  # (TensorInfo, dst_type, dst_bytes, rel_offset)
    rel_off = 0
    for t in selected:
        suffix = t.name[len(prefix):]
        src_bytes = t.expected_bytes()
        if src_bytes is None:
            raise ValueError(f"{src_path}: unknown byte size for {t.name} ({t.type_name})")
        dst_type = _target_type_for(suffix, t.type_id, exp_tid)
        dst_bytes = _output_bytes(t.elements, dst_type, src_bytes)
        rel_off += _pad(rel_off)
        plan.append((t, dst_type, dst_bytes, rel_off))
        rel_off += dst_bytes

    # Build header bytes
    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, 3, len(plan), len(out_kvs))
    for key, vtype, raw in out_kvs:
        hdr += _pack_string(key)
        hdr += struct.pack("<I", vtype)
        hdr += raw
    for t, dst_type, _dst_bytes, offset in plan:
        hdr += _pack_string(t.name)
        hdr += struct.pack("<I", len(t.shape))
        for dim in t.shape:
            hdr += struct.pack("<Q", dim)
        hdr += struct.pack("<IQ", dst_type, offset)
    hdr_pad = _pad(len(hdr))
    hdr += b"\x00" * hdr_pad

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=dst_path.parent)
    tmp_path = pathlib.Path(tmp_name)
    t0 = time.monotonic()
    quantized_count = 0
    try:
        with os.fdopen(fd, "wb") as out_f, src_path.open("rb") as in_f:
            out_f.write(hdr)
            data_pos = 0
            for t, dst_type, dst_bytes, offset in plan:
                if offset > data_pos:
                    out_f.write(b"\x00" * (offset - data_pos))
                    data_pos = offset
                in_f.seek(g.data_start + t.offset)
                src_bytes = t.expected_bytes()
                assert src_bytes is not None
                if dst_type == t.type_id:
                    # Copy verbatim in 16 MiB chunks
                    rem = src_bytes
                    while rem > 0:
                        chunk = in_f.read(min(rem, 16 << 20))
                        if not chunk:
                            raise EOFError(f"unexpected EOF reading {t.name}")
                        out_f.write(chunk)
                        rem -= len(chunk)
                else:
                    quantized_count += 1
                    qfn = quantize_q5_0 if dst_type == TYPE_Q5_0 else quantize_q8_0
                    # Stream along outer dimension for 3D expert tensors (16 experts at a time -> ~90 MiB RAM)
                    if len(t.shape) == 3:
                        n_outer = t.shape[2]
                        slice_elems = t.shape[0] * t.shape[1]
                        elem_bytes = 2 if t.type_id == TYPE_BF16 else 4
                        step = 16
                        written = 0
                        for i0 in range(0, n_outer, step):
                            cnt = min(step, n_outer - i0)
                            raw = in_f.read(cnt * slice_elems * elem_bytes)
                            arr = bf16_bytes_to_f32(raw) if t.type_id == TYPE_BF16 else np.frombuffer(raw, dtype="<f4")
                            qbytes = qfn(arr)
                            out_f.write(qbytes)
                            written += len(qbytes)
                        if written != dst_bytes:
                            raise RuntimeError(f"{t.name}: wrote {written} bytes, expected {dst_bytes}")
                    else:
                        raw = in_f.read(src_bytes)
                        arr = bf16_bytes_to_f32(raw) if t.type_id == TYPE_BF16 else np.frombuffer(raw, dtype="<f4")
                        qbytes = qfn(arr)
                        if len(qbytes) != dst_bytes:
                            raise RuntimeError(f"{t.name}: wrote {len(qbytes)} bytes, expected {dst_bytes}")
                        out_f.write(qbytes)
                    if not quiet:
                        print(f"  {t.name}: {t.type_name} -> {'Q5_0' if dst_type == TYPE_Q5_0 else 'Q8_0'} "
                              f"({dst_bytes / (1 << 20):.1f} MiB)", flush=True)
                data_pos += dst_bytes
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(tmp_path, dst_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

    elapsed = round(time.monotonic() - t0, 2)
    final_size = dst_path.stat().st_size
    if not quiet:
        print(f"wrote {dst_path} ({final_size:,} B = {final_size / (1 << 30):.2f} GiB, "
              f"{len(plan)} tensors, {quantized_count} requantized) in {elapsed} s", flush=True)
    return {
        "output": str(dst_path),
        "bytes": final_size,
        "block": block,
        "tensors": len(plan),
        "quantized": quantized_count,
        "expert_type": expert_type.lower(),
        "elapsed_s": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract and requantize Hy4/Hy4.1-Flash's MTP block (blk.<L>) to GGUF.")
    ap.add_argument("src", type=pathlib.Path, help="Input shard-1 or standalone BF16 MTP GGUF")
    ap.add_argument("dst", type=pathlib.Path, help="Output MTP sidecar GGUF path (must sit beside shard 1)")
    ap.add_argument("--expert-type", choices=("q5_0", "q8_0"), default="q5_0",
                    help="Target quant type for routed experts (default: q5_0 = Q8e5, ~2.62 GB; q8_0 = ~3.98 GB)")
    ap.add_argument("--block", type=int, default=None, help="Override MTP block index (default: block_count - nextn)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing destination file")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-tensor progress output")
    args = ap.parse_args(argv)
    convert_hy4flash_mtp(args.src, args.dst, expert_type=args.expert_type, block=args.block,
                         force=args.force, quiet=args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
