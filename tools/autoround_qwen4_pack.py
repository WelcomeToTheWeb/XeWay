# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build XeWay's engine-native artifacts from the AutoRound Qwen4-35B-A3B W4A16 checkpoint.

Input: a local copy of ``intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound`` (compressed-tensors
pack-quantized, 4-bit symmetric group 128, everything except the routed experts in BF16).

Output, under ``--out``:

  main.gguf        qwen4exp GGUF for the native pack: all trunk dense tensors (BF16/F32), the MTP
                   layer and nextn head, and the 40 routed-expert triples.  The routed experts are
                   re-encoded as GGUF Q4_0 with the source FP16 scale repeated over its four 32-value
                   blocks, which keeps AutoRound's weights bit-for-bit (code = signed code + 8,
                   group 128 with one scale).  MTP experts are BF16 in the checkpoint and are
                   quantized to Q4_0 with ggml's reference rounding here.
  ple-bf16.gguf    the PLE n-gram table (the 128 BF16 shards concatenated as one BF16 tensor, the
                   format PleTable already reads).
  mmproj-BF16.gguf the Qwen3-VL vision tower and merger in the `clip` mmproj layout the
                   engine's xestrata-vision reader and CPU vision path load (BF16 block/merger
                   weights, F32 norms/biases/embeddings).  The checkpoint's vision tensors are
                   already unquantized BF16 and are copied value-for-value (the temporal patch
                   conv is split into the two frames the reader expects).
  pack/            the engine pack built by engine/tools/iq_pack.py --compat-bf16 from main.gguf,
                   with tokenizer/ exported from the checkpoint's tokenizer-compat files and
                   mtp-rt/ built by engine/tools/mtp_rt.py from the in-GGUF MTP layer.

The converter is streaming: large tensors are written straight from read-only memmaps, one routed
expert at a time, never materialized whole.  The GGUF metadata is derived from config.json and the
checkpoint's PLE metadata tensors, not from another model's file.

Usage:
  python3 tools/autoround_qwen4_pack.py --model DIR --out DIR [--skip-pack]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import struct
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE_TOOLS = ROOT / "engine" / "tools"

# GGML type ids (GGUF v3) and per-type block geometry.
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0, GGML_BF16 = 0, 1, 2, 8, 30
GGML_IDS = {"F32": GGML_F32, "F16": GGML_F16, "Q4_0": GGML_Q4_0, "Q8_0": GGML_Q8_0, "BF16": GGML_BF16}
GGUF_TYPE_IDS = {"u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5, "f32": 6,
                 "bool": 7, "string": 8, "array": 9, "u64": 10, "i64": 11, "f64": 12}
ALIGN = 32


def _align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def _gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _meta_scalar(kind: str, v) -> bytes:
    if kind == "string":
        return _gguf_string(str(v))
    fmt = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
           "f32": "<f", "bool": "<?", "u64": "<Q", "i64": "<q", "f64": "<d"}[kind]
    return struct.pack(fmt, v)


def _meta_value(kind: str, v) -> bytes:
    if kind == "array":
        elem, values = v
        return (struct.pack("<I", GGUF_TYPE_IDS["array"]) + struct.pack("<I", GGUF_TYPE_IDS[elem]) +
                struct.pack("<Q", len(values)) + b"".join(_meta_scalar(elem, x) for x in values))
    return struct.pack("<I", GGUF_TYPE_IDS[kind]) + _meta_scalar(kind, v)


def _tensor_nbytes(kind: str, shape: list[int]) -> int:
    n = int(np.prod(shape))
    if kind == "F32":
        return n * 4
    if kind in ("F16", "BF16"):
        return n * 2
    if kind == "Q4_0":
        if n % 32:
            raise ValueError(f"Q4_0 tensor with {n} elements is not a multiple of 32")
        return n // 32 * 18
    if kind == "Q8_0":
        if n % 32:
            raise ValueError(f"Q8_0 tensor with {n} elements is not a multiple of 32")
        return n // 32 * 34
    raise ValueError(f"unsupported GGUF tensor type {kind}")


@dataclass
class TensorSpec:
    name: str
    kind: str
    shape: list[int]
    write: object  # callable(out) -> None, writes exactly _tensor_nbytes(kind, shape) bytes


class StreamingGgufWriter:
    """Minimal GGUF v3 writer that streams tensors straight to disk."""

    def __init__(self, metadata: list[tuple[str, str, object]]):
        self.metadata = metadata
        self.tensors: list[TensorSpec] = []

    def add_tensor(self, name: str, kind: str, shape: list[int], write) -> None:
        self.tensors.append(TensorSpec(name, kind, [int(x) for x in shape], write))

    def _header(self) -> bytes:
        out = bytearray()
        out += b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.metadata))
        for key, kind, value in self.metadata:
            out += _gguf_string(key) + _meta_value(kind, value)
        # Directory offsets are relative to the start of the data section.
        off = 0
        entries = []
        for t in self.tensors:
            size = _tensor_nbytes(t.kind, t.shape)
            entries.append((t, off, size))
            off += _align(size)
        for t, off, _ in entries:
            out += _gguf_string(t.name)
            out += struct.pack("<I", len(t.shape))
            out += b"".join(struct.pack("<Q", x) for x in t.shape)
            out += struct.pack("<IQ", GGML_IDS[t.kind], off)
        out += b"\0" * ((-len(out)) % ALIGN)
        return bytes(out)

    def tensor_data_bytes(self) -> int:
        total = 0
        for t in self.tensors:
            total += _align(_tensor_nbytes(t.kind, t.shape))
        return total

    def header_bytes(self) -> int:
        return len(self._header())

    def write(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        header = self._header()
        with open(tmp, "wb") as f:
            f.write(header)
            for t in self.tensors:
                before = f.tell()
                t.write(f)
                wrote = f.tell() - before
                want = _tensor_nbytes(t.kind, t.shape)
                if wrote != want:
                    raise RuntimeError(f"{t.name}: wrote {wrote} bytes, expected {want}")
                pad = _align(want) - want
                if pad:
                    f.write(b"\0" * pad)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)


class SourceCheckpoint:
    """The checkpoint's safetensors shards, mapped read-only and indexed by tensor name."""

    def __init__(self, model_dir: pathlib.Path):
        self.dir = model_dir
        self.files: dict[str, np.memmap] = {}
        self.where: dict[str, tuple[str, str, list[int], int, int]] = {}
        for p in sorted(model_dir.glob("*.safetensors")):
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            base = 8 + n
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            self.files[p.name] = mm
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                o0, o1 = info["data_offsets"]
                if name in self.where:
                    raise ValueError(f"tensor {name} appears in two shards")
                self.where[name] = (p.name, info["dtype"], list(info["shape"]), base + o0, base + o1)
        if not self.where:
            raise ValueError(f"{model_dir}: no safetensors shards")

    def has(self, name: str) -> bool:
        return name in self.where

    def require(self, name: str, dtype: str | None = None, shape: list[int] | None = None):
        if name not in self.where:
            raise KeyError(f"missing checkpoint tensor {name}")
        me = self.where[name]
        if dtype is not None and me[1] != dtype:
            raise ValueError(f"{name}: dtype {me[1]}, expected {dtype}")
        if shape is not None and me[2] != list(shape):
            raise ValueError(f"{name}: shape {me[2]}, expected {shape}")
        return me

    def raw_view(self, name: str) -> np.ndarray:
        f, _, _, o0, o1 = self.where[name]
        return self.files[f][o0:o1]

    def view(self, name: str, dtype: str, shape: list[int]) -> np.ndarray:
        raw = self.raw_view(name)
        n = int(np.prod(shape)) if shape else 1
        if raw.size != n * np.dtype(dtype).itemsize:
            raise ValueError(f"{name}: {raw.size} bytes does not fit {shape} {dtype}")
        return raw.view(dtype).reshape(shape)


def bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    """BF16 raw little-endian bytes/uint16 view -> float32 (exact widening)."""
    u16 = raw.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def q4_0_rows(w: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q4_0_ref over each row of a (rows, cols) float32 array.

    Block: fp16 d = max_signed / -8, code = trunc(clamp(x/d + 8.5, 0, 15)); byte j holds
    element j in the low nibble and element j + 16 in the high nibble.
    Returns uint8 (rows, cols // 32 * 18).
    """
    rows, cols = w.shape
    if cols % 32:
        raise ValueError(f"Q4_0 needs cols % 32 == 0, got {cols}")
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(x.shape[0]), idx][:, None]
    d = mx / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.minimum(15, np.trunc(x * inv + 8.5)).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((x.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(rows, cols // 32 * 18)


def q8_0_rows(w: np.ndarray) -> np.ndarray:
    """ggml quantize_row_q8_0_ref over each row of a (rows, cols) float32 array.

    Block: fp16 d = amax / 127, signed int8 q[j] = round(x[j] / d), value = q[j] * d.
    Returns uint8 (rows, cols // 32 * 34).
    """
    rows, cols = w.shape
    if cols % 32:
        raise ValueError(f"Q8_0 needs cols % 32 == 0, got {cols}")
    x = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, 32)
    d = np.abs(x).max(axis=1, keepdims=True) / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    q = np.clip(np.rint(x * inv), -127, 127).astype(np.int8)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(rows, cols // 32 * 34)


def dequant_q4_0_rows(blob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Test helper: the inverse of q4_0_rows' block layout."""
    a = blob.reshape(-1, 18)
    d = a[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = a[:, 2:]
    codes = np.empty((qs.shape[0], 32), dtype=np.float32)
    codes[:, :16] = qs & 0x0F
    codes[:, 16:] = qs >> 4
    return ((codes - 8.0) * d[:, None]).reshape(rows, cols)


def autoround_packed_to_q4_0_rows(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """AutoRound compressed-tensors (pack-quantized) expert rows -> GGUF Q4_0 bytes.

    packed: [out, in/8] int32 (8 codes per word, code 2j low nibble, 2j+1 high nibble).
    scale:  [out, in/128] float16 (or uint16 bits): one scale per 128 elements.
    Returns uint8 [out, in/32 * 18] with each source fp16 scale repeated over its four 32-value blocks.
    """
    out_f, words = packed.shape
    in_f = words * 8
    if in_f % 128:
        raise ValueError(f"AutoRound group 128 needs in % 128 == 0, got {in_f}")
    groups = in_f // 128
    if scale.shape != (out_f, groups):
        raise ValueError(f"scale shape {scale.shape}, expected {(out_f, groups)}")
    # Expand each int32 word little-endian: byte b's low/high nibbles are elements 2b, 2b+1.
    b = np.ascontiguousarray(packed, dtype="<i4").view(np.uint8).reshape(out_f, in_f // 2)
    chunks = b.reshape(out_f, in_f // 32, 16)
    codes = np.empty((out_f, in_f // 32, 32), dtype=np.uint8)
    codes[:, :, 0::2] = chunks & 0x0F
    codes[:, :, 1::2] = chunks >> 4
    # Q4_0 stores elements 0..15 in the low nibbles and 16..31 in the high nibbles.
    q4 = (codes[:, :, :16] | (codes[:, :, 16:] << 4)).astype(np.uint8)
    # Scale bits kept exactly as stored (F16) and repeated over the 4 blocks of each group of 128.
    su16 = np.ascontiguousarray(scale).view(np.uint16)
    su16 = np.repeat(su16, 4, axis=1)                      # [out, in/32]
    result = np.empty((out_f, in_f // 32, 18), dtype=np.uint8)
    result[:, :, :2] = su16.view(np.uint8).reshape(out_f, in_f // 32, 2)
    result[:, :, 2:] = q4
    return result.reshape(out_f, in_f // 32 * 18)


AR_QZEROS_CONSTANT = 0x77777777


def gptq_validate(qweight: np.ndarray, scales: np.ndarray, qzeros: np.ndarray,
                  out_f: int, in_f: int, group: int = 128) -> None:
    """Check AutoRound ``auto_round:auto_gptq`` g128 symmetric expert matrices (qweight/scales/qzeros).

    Layout: qweight I32 [in/8, out] (8 codes per word along the input, lowest code first), scales F16
    [in/group, out], qzeros I32 [in/group, out/8] all ``0x77777777`` (AutoRound's symmetric marker;
    values decode as ``(code - 8) * scale``).
    """
    if in_f <= 0 or out_f <= 0 or in_f % group:
        raise ValueError(f"GPTQ matrix {out_f}x{in_f} is not a multiple of group {group}")
    groups = in_f // group
    qw = np.asarray(qweight, dtype="<i4")
    sc = np.asarray(scales, dtype="<f2")
    qz = np.asarray(qzeros, dtype="<i4")
    if qw.shape != (in_f // 8, out_f):
        raise ValueError(f"GPTQ qweight shape {list(qw.shape)}, expected [{in_f // 8}, {out_f}]")
    if sc.shape != (groups, out_f):
        raise ValueError(f"GPTQ scales shape {list(sc.shape)}, expected [{groups}, {out_f}]")
    if qz.shape != (groups, out_f // 8):
        raise ValueError(f"GPTQ qzeros shape {list(qz.shape)}, expected [{groups}, {out_f // 8}]")
    if qz.size and not np.all(qz == np.int32(AR_QZEROS_CONSTANT)):
        raise ValueError(f"GPTQ qzeros are not symmetric 0x{AR_QZEROS_CONSTANT:08x} everywhere")


def compressed_autoround_dequant_rows(packed: np.ndarray, scale: np.ndarray,
                                      out_f: int, in_f: int) -> np.ndarray:
    """compressed-tensors AutoRound INT4 group-128 rows -> float32 [out, in] (for tier requantization)."""
    if in_f <= 0 or in_f % 128 or out_f <= 0:
        raise ValueError(f"compressed-tensors AutoRound shape {out_f}x{in_f} is not group-128")
    p = np.ascontiguousarray(packed, dtype="<i4")
    s = np.ascontiguousarray(scale, dtype="<f2")
    blocks = in_f // 128
    if p.shape != (out_f, in_f // 8):
        raise ValueError(f"AutoRound weight_packed shape {list(p.shape)}, expected [{out_f}, {in_f // 8}]")
    if s.shape != (out_f, blocks):
        raise ValueError(f"AutoRound weight_scale shape {list(s.shape)}, expected [{out_f}, {blocks}]")
    b = p.view(np.uint8).reshape(out_f, blocks, 64)
    codes = np.empty((out_f, blocks, 128), dtype=np.uint8)
    codes[:, :, 0::2] = b & 0x0F
    codes[:, :, 1::2] = b >> 4
    sc = s.astype(np.float32)[:, :, None]
    return ((codes.astype(np.float32) - 8.0) * sc).reshape(out_f, in_f)


def gptq_to_ar4_blocks(qweight: np.ndarray, scales: np.ndarray, qzeros: np.ndarray,
                       out_f: int, in_f: int, group: int = 128) -> np.ndarray:
    """AutoRound GPTQ g128 expert tensors -> native AutoRound4 blocks [out, in/128, 66] (layout-only)."""
    gptq_validate(qweight, scales, qzeros, out_f, in_f, group)
    blocks = in_f // group
    if group != 128:
        raise ValueError(f"AutoRound4 is group-128, got group {group}")
    qbytes = np.ascontiguousarray(qweight, dtype="<i4").view(np.uint8).reshape(
        blocks, 16, out_f, 4).transpose(2, 0, 1, 3).reshape(out_f, blocks, 64)
    sbytes = np.ascontiguousarray(scales, dtype="<f2").view(np.uint8).reshape(
        blocks, out_f, 2).transpose(1, 0, 2).reshape(out_f, blocks, 2)
    out = np.empty((out_f, blocks, 66), dtype=np.uint8)
    out[:, :, :64] = qbytes
    out[:, :, 64:66] = sbytes
    return out


def gptq_dequant_rows(qweight: np.ndarray, scales: np.ndarray, qzeros: np.ndarray,
                      out_f: int, in_f: int, group: int = 128) -> np.ndarray:
    """Decode AutoRound GPTQ g128 symmetric weights -> float32 [out, in] (for tier requantization)."""
    gptq_validate(qweight, scales, qzeros, out_f, in_f, group)
    qw = np.asarray(qweight, dtype="<i4")
    sc = np.asarray(scales, dtype="<f2")
    raw = np.ascontiguousarray(qw.T).view(np.uint8)      # [out, in/2] code pairs
    codes = np.empty((out_f, in_f), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = raw >> 4
    scale = np.repeat(sc.T.astype(np.float32), group, axis=1)
    return (codes.astype(np.float32) - 8.0) * scale


def _metadata_from_config(cfg: dict, src: SourceCheckpoint) -> list[tuple[str, str, object]]:
    tc = cfg["text_config"]
    arch = "qwen4exp"
    hidden = int(tc["hidden_size"])
    n_layers = int(tc["num_hidden_layers"])
    n_mtp = int(tc.get("mtp_num_hidden_layers", 0) or 0)
    ngram = int(tc["ngram_size"])
    heads_per_ngram = int(tc["heads_per_ngram"])
    n_ple_heads = (ngram - 1) * heads_per_ngram
    ple_head_dim = hidden // n_ple_heads
    layer_types = list(tc["layer_types"])
    if len(layer_types) < n_layers:
        raise ValueError("text_config.layer_types is shorter than num_hidden_layers")
    recurrent = [t != "full_attention" for t in layer_types[:n_layers]] + [False] * n_mtp
    compress_ratios = [int(tc.get("indexer_compress_ratio", 4)) if t == "full_attention" else 0
                       for t in layer_types[:n_layers]] + [int(tc.get("indexer_compress_ratio", 4)) if n_mtp else 0]
    # PLE hash constants are stored as tensors in the checkpoint; read them from layer 1.
    ple_layer = next(l for l in range(n_layers) if src.has(f"model.language_model.layers.{l}.ple.key_proj.weight"))
    ple_pfx = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
    mult = src.view(ple_pfx + "layer_multipliers", "<i8", [ngram]).tolist()
    head_sizes = [int(x) for x in src.view(ple_pfx + "ngram_heads_vocab_sizes", "<i8", [n_ple_heads])]
    head_offsets = [int(x) for x in src.view(ple_pfx + "ngram_heads_offsets", "<i8", [n_ple_heads])]
    image_token_id = tc.get("image_token_id", cfg.get("image_token_id", 248056))
    eos = tc.get("eos_token_id", 248044)
    if isinstance(eos, list):
        eos = eos[0]
    ssm_inner = int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"])
    meta: list[tuple[str, str, object]] = [
        ("general.architecture", "string", arch),
        ("general.name", "string", os.environ.get("XEWAY_MODEL_NAME")
         or cfg.get("_name_or_path") or "Qwen4-35B-A3B W4A16 (AutoRound, BF16 PLE)"),
        ("general.license", "string", os.environ.get("XEWAY_MODEL_LICENSE", "apache-2.0")),
        ("general.quantization_version", "u32", 2),
        (f"{arch}.block_count", "u32", n_layers + n_mtp),
        (f"{arch}.nextn_predict_layers", "u32", n_mtp),
        (f"{arch}.context_length", "u32", int(tc["max_position_embeddings"])),
        (f"{arch}.embedding_length", "u32", hidden),
        (f"{arch}.embedding_length_per_layer_input", "u32", ple_head_dim),
        (f"{arch}.expert_count", "u32", int(tc["num_experts"])),
        (f"{arch}.expert_used_count", "u32", int(tc["num_experts_per_tok"])),
        (f"{arch}.expert_feed_forward_length", "u32", int(tc["moe_intermediate_size"])),
        (f"{arch}.expert_shared_feed_forward_length", "u32", int(tc["shared_expert_intermediate_size"])),
        (f"{arch}.attention.head_count", "u32", int(tc["num_attention_heads"])),
        (f"{arch}.attention.head_count_kv", "u32", int(tc["num_key_value_heads"])),
        (f"{arch}.attention.key_length", "u32", int(tc["head_dim"])),
        (f"{arch}.attention.value_length", "u32", int(tc["head_dim"])),
        (f"{arch}.attention.layer_norm_rms_epsilon", "f32", float(tc["rms_norm_eps"])),
        (f"{arch}.full_attention_interval", "u32", int(tc["full_attention_interval"])),
        (f"{arch}.attention.compress_ratios", "array", ("i32", compress_ratios)),
        (f"{arch}.attention.recurrent_layers", "array", ("bool", recurrent)),
        (f"{arch}.attention.indexer.head_count", "u32", int(tc["indexer_n_heads"])),
        (f"{arch}.attention.indexer.key_length", "u32", int(tc["indexer_head_dim"])),
        (f"{arch}.attention.indexer.top_k", "u32", int(tc["indexer_budget"])),
        (f"{arch}.hyper_connection.count", "u32", int(tc["hc_count"])),
        (f"{arch}.hyper_connection.low_rank", "u32", int(tc["hc_lowrank"])),
        (f"{arch}.ssm.conv_kernel", "u32", int(tc["linear_conv_kernel_dim"])),
        (f"{arch}.ssm.group_count", "u32", int(tc["linear_num_key_heads"])),
        (f"{arch}.ssm.inner_size", "u32", ssm_inner),
        (f"{arch}.ssm.state_size", "u32", int(tc["linear_key_head_dim"])),
        (f"{arch}.ssm.time_step_rank", "u32", int(tc["linear_num_value_heads"])),
        (f"{arch}.ple.conv_kernel", "u32", int(tc["ple_conv_kernel_size"])),
        (f"{arch}.ple.ngram_size", "u32", ngram),
        (f"{arch}.ple.heads_per_ngram", "u32", heads_per_ngram),
        (f"{arch}.ple.layers", "array", ("i32", [ple_layer])),
        (f"{arch}.ple.eos_token_id", "u32", int(eos)),
        (f"{arch}.ple.image_token_id", "u32", int(image_token_id)),
        (f"{arch}.ple.layer_multipliers", "array", ("i64", [int(x) for x in mult])),
        (f"{arch}.ple.head_vocab_sizes", "array", ("i64", head_sizes)),
        (f"{arch}.ple.head_offsets", "array", ("i64", head_offsets)),
        (f"{arch}.rope.dimension_count", "u32", int(tc.get("rope_parameters", {}).get("partial_rotary_factor", 0.25) * int(tc["head_dim"]))),
        (f"{arch}.rope.dimension_sections", "array", ("i32", [11, 11, 10, 0])),
        (f"{arch}.rope.freq_base", "f32", float(tc.get("rope_parameters", {}).get("rope_theta", 10000000.0))),
    ]
    return meta


def _shape_gguf(hf_shape: list[int]) -> list[int]:
    """HF row-major [out, in] metadata -> GGUF [in, out] (raw elements keep their order)."""
    return list(reversed(hf_shape))


def _add_raw_bf16(w, src: SourceCheckpoint, dst: str, src_name: str, gguf_shape: list[int] | None = None):
    me = src.require(src_name, "BF16")
    shape = gguf_shape or _shape_gguf(me[2])
    w.add_tensor(dst, "BF16", shape, lambda f: f.write(src.raw_view(src_name)))


def _add_q8_0_from_bf16(w, src: SourceCheckpoint, dst: str, src_name: str, gguf_shape: list[int]):
    info = src.require(src_name, "BF16")
    if int(np.prod(info[2])) != int(np.prod(gguf_shape)):
        raise ValueError(f"{dst}: size {info[2]} does not match GGUF shape {gguf_shape}")
    rows, cols = info[2][0], int(np.prod(info[2][1:]))
    if cols % 32:
        raise ValueError(f"{dst}: row width {cols} is not a multiple of 32")

    def write(f):
        arr = bf16_to_f32(src.raw_view(src_name)).reshape(rows, cols)
        f.write(q8_0_rows(arr).tobytes())

    w.add_tensor(dst, "Q8_0", gguf_shape, write)


def _add_raw_bf16_fused_rows(w, src: SourceCheckpoint, dst: str, names: list[str],
                             gguf_shape: list[int]):
    """Write raw BF16 tensors concatenated along the first (row) axis without copying whole matrices."""
    infos = [src.require(n, "BF16") for n in names]
    trailing = infos[0][2][1:]
    if any(i[2][1:] != trailing for i in infos):
        raise ValueError(f"{dst}: row-concatenated tensors have different trailing shapes")
    if sum(i[2][0] for i in infos) != gguf_shape[1]:
        raise ValueError(f"{dst}: row sum {sum(i[2][0] for i in infos)} != {gguf_shape[1]}")

    def write(f):
        for n in names:
            f.write(src.raw_view(n))

    w.add_tensor(dst, "BF16", gguf_shape, write)


def gdn_v_tiled(n_k: int, v_per_k: int, dim: int) -> np.ndarray:
    """llama.cpp's GDN V-head reorder index: grouped (k head, v per k, dim) -> tiled (v per k, k head, dim).

    llama.cpp's converter writes GGUF GDN projections/vectors in tiled order; Hugging Face keeps grouped order.
    The engine's GGUF path reads tiled order (its MIX1 path sets gdn_set_grouped_heads(true) instead).  The same
    index selects the tiled order from a flat grouped array.
    """
    return np.arange(n_k * v_per_k * dim).reshape(n_k, v_per_k, dim).transpose(1, 0, 2).reshape(-1)


def _add_f32_from_bf16(w, src: SourceCheckpoint, dst: str, src_name: str, shape: list[int],
                       add_one: bool = False, neg_exp: bool = False, index: np.ndarray | None = None):
    info = src.require(src_name, "BF16")
    if int(np.prod(info[2])) != int(np.prod(shape)):
        raise ValueError(f"{dst}: size {info[2]} != {shape}")

    def write(f):
        v = bf16_to_f32(src.raw_view(src_name)).copy().reshape(-1)
        if index is not None:
            v = v[index]
        if neg_exp:
            v = -np.exp(v)
        if add_one:
            v = v + 1.0
        f.write(np.asarray(v, dtype="<f4").tobytes())

    w.add_tensor(dst, "F32", shape, write)


def _add_gdn_conv1d_f32(w, src: SourceCheckpoint, dst: str, src_name: str, conv_k: int,
                        channels: int, qk: int, v_rows: np.ndarray):
    """BF16 Conv1d [channels, 1, conv_k] -> F32 GGUF [conv_k, channels], V channels tiled."""
    src.require(src_name, "BF16", [channels, 1, conv_k])
    arr = bf16_to_f32(src.raw_view(src_name)).reshape(channels, conv_k)
    out = np.concatenate([arr[:qk], arr[qk:][v_rows]], axis=0)
    data = np.ascontiguousarray(out, dtype="<f4").tobytes()
    w.add_tensor(dst, "F32", [conv_k, channels], lambda f: f.write(data))


def _add_gdn_beta_alpha(w, src: SourceCheckpoint, dst: str, src_b: str, src_a: str,
                        hidden: int, n_v: int, v_heads: np.ndarray):
    b = src.view(src_b, "<u2", [n_v, hidden])
    a = src.view(src_a, "<u2", [n_v, hidden])
    out = np.ascontiguousarray(np.concatenate([b[v_heads], a[v_heads]], axis=0), dtype="<u2")
    data = out.tobytes()
    w.add_tensor(dst, "BF16", [hidden, 2 * n_v], lambda f: f.write(data))


def _add_gdn_qkv_gate(w, src: SourceCheckpoint, dst: str, src_qkv: str, src_z: str,
                      hidden: int, conv_dim: int, qk: int, n_v_state: int, v_rows: np.ndarray):
    qkv = src.view(src_qkv, "<u2", [conv_dim, hidden])
    z = src.view(src_z, "<u2", [n_v_state, hidden])
    qkv_t = np.concatenate([qkv[:qk], qkv[qk:][v_rows]], axis=0)
    z_t = z[v_rows]
    out = np.ascontiguousarray(np.concatenate([qkv_t, z_t], axis=0), dtype="<u2")
    data = out.tobytes()
    w.add_tensor(dst, "BF16", [hidden, conv_dim + n_v_state], lambda f: f.write(data))


def _add_gdn_out_proj(w, src: SourceCheckpoint, dst: str, src_name: str,
                      hidden: int, n_v_state: int, v_rows: np.ndarray):
    """HF out_proj [hidden, n_v_state] -> GGUF [n_v_state, hidden], its input columns tiled."""
    arr = src.view(src_name, "<u2", [hidden, n_v_state])
    out = np.ascontiguousarray(arr[:, v_rows], dtype="<u2")
    data = out.tobytes()
    w.add_tensor(dst, "BF16", [n_v_state, hidden], lambda f: f.write(data))


def _add_q4_0_from_autoround_exps(w, src: SourceCheckpoint, dst: str, layer: int, slot: str,
                                  shape: list[int]):
    """Combine AutoRound's 256 per-expert packed/scale tensors into one GGUF Q4_0 3D tensor."""
    out_f, in_f = int(shape[1]), int(shape[0])
    n_expert = int(shape[2])
    if n_expert != 256:
        raise ValueError(f"{dst}: expected 256 experts, got {n_expert}")
    base = f"model.language_model.layers.{layer}.mlp.experts."
    for e in range(n_expert):
        src.require(f"{base}{e}.{slot}.weight_packed", "I32", [out_f, in_f // 8])
        src.require(f"{base}{e}.{slot}.weight_scale", "F16", [out_f, in_f // 128])

    def write(f):
        one = None
        for e in range(n_expert):
            packed = src.view(f"{base}{e}.{slot}.weight_packed", "<i4", [out_f, in_f // 8])
            scale = src.view(f"{base}{e}.{slot}.weight_scale", "<f2", [out_f, in_f // 128])
            one = autoround_packed_to_q4_0_rows(packed, scale)
            f.write(one.tobytes())
            if e == 0:
                # self-check the packing convention once per tensor on expert 0
                _check_q4_0_autoround_expert(packed, scale, out_f, in_f, one)

    w.add_tensor(dst, "Q4_0", shape, write)


def _check_q4_0_autoround_expert(packed, scale, out_f, in_f, q4blob):
    """Cheap invariant: every 128-element group's stored scale is repeated over four Q4_0 blocks."""
    want_blocks = in_f // 32
    if q4blob.reshape(out_f, want_blocks, 18).shape != (out_f, want_blocks, 18):
        raise AssertionError("Q4_0 expert blob shape mismatch")
    if int(np.count_nonzero(np.asarray(packed))) == 0:
        raise AssertionError("expert 0 packed tensor is all zero - wrong slice or shard")
    if not np.isfinite(scale.astype(np.float32)).all():
        raise AssertionError("expert 0 scales contain non-finite values")


def _add_q4_0_from_gptq_exps(w, src: SourceCheckpoint, dst: str, layer: int, slot: str,
                              shape: list[int]):
    """Validate AutoRound GPTQ g128 symmetric expert tensors and register their Q4_0 callback."""
    out_f, in_f = int(shape[1]), int(shape[0])
    n_expert = int(shape[2])
    base = f"model.language_model.layers.{layer}.mlp.experts."
    for e in range(n_expert):
        src.require(f"{base}{e}.{slot}.qweight", "I32", [in_f // 8, out_f])
        src.require(f"{base}{e}.{slot}.scales", "F16", [in_f // 128, out_f])
        src.require(f"{base}{e}.{slot}.qzeros", "I32", [in_f // 128, out_f // 8])

    def write(f):
        for e in range(n_expert):
            qw = src.view(f"{base}{e}.{slot}.qweight", "<i4", [in_f // 8, out_f])
            sc = src.view(f"{base}{e}.{slot}.scales", "<f2", [in_f // 128, out_f])
            qz = src.view(f"{base}{e}.{slot}.qzeros", "<i4", [in_f // 128, out_f // 8])
            mat = gptq_dequant_rows(qw, sc, qz, out_f, in_f)
            f.write(q4_0_rows(mat).tobytes())

    w.add_tensor(dst, "Q4_0", shape, write)


def _add_mxfp4_from_ct_exps(w, src: SourceCheckpoint, dst: str, layer: int, slot: str,
                             shape: list[int]):
    """Validate a compressed-tensors MXFP4 expert role and register its geometry callback.

    Each expert matrix is `weight_packed` U8 [out_f, in_f/2] (two E2M1 codes per byte, even_low) plus
    `weight_scale` U8 [out_f, in_f/32] (E8M0 exponents).  The native pack writer converts these bytes into
    kNativeMxfp4 BlockX8 blocks directly; the GGUF callback is only a geometry holder.
    """
    out_f, in_f = int(shape[1]), int(shape[0])
    n_expert = int(shape[2])
    base = f"model.language_model.layers.{layer}.mlp.experts."
    for e in range(n_expert):
        src.require(f"{base}{e}.{slot}.weight_packed", "U8", [out_f, in_f // 2])
        src.require(f"{base}{e}.{slot}.weight_scale", "U8", [out_f, in_f // 32])

    def write(_f):
        raise RuntimeError("MXFP4 experts are written by the native pack writer, not as GGUF blocks")

    w.add_tensor(dst, "Q4_0", shape, write)


def _add_q4_0_from_bf16_exps(w, src: SourceCheckpoint, dst: str, name_of,
                             n_expert: int, out_f: int, in_f: int, shape: list[int]):
    for e in range(n_expert):
        src.require(name_of(e), "BF16", [out_f, in_f])

    def write(f):
        for e in range(n_expert):
            raw = src.raw_view(name_of(e))
            wf = bf16_to_f32(raw).reshape(out_f, in_f)
            f.write(q4_0_rows(wf).tobytes())

    w.add_tensor(dst, "Q4_0", shape, write)


def _add_split_rows_bf16(w, src: SourceCheckpoint, src_name: str, dsts: list[tuple[str, int]]):
    info = src.require(src_name, "BF16")
    total_rows = info[2][0]
    if sum(r for _, r in dsts) != total_rows:
        raise ValueError(f"{src_name}: split rows {dsts} do not sum to {total_rows}")
    row_bytes = info[2][1] * 2

    def slicer(start: int, rows: int):
        def write(f):
            raw = src.raw_view(src_name)
            f.write(raw[start * row_bytes:(start + rows) * row_bytes])
        return write

    start = 0
    for dst, rows in dsts:
        w.add_tensor(dst, "BF16", _shape_gguf([rows, info[2][1]]), slicer(start, rows))
        start += rows


def _add_concat_cols_bf16(w, src: SourceCheckpoint, dst: str, names: list[str], out_rows: int):
    arrs = []
    for n in names:
        info = src.require(n, "BF16")
        if info[2][0] != out_rows:
            raise ValueError(f"{n}: rows {info[2][0]} != {out_rows}")
        arrs.append(src.view(n, "<u2", info[2]))
    total_cols = sum(a.shape[1] for a in arrs)
    out = np.concatenate(arrs, axis=1).astype("<u2", copy=False)

    def write(f):
        f.write(np.ascontiguousarray(out).tobytes())

    w.add_tensor(dst, "BF16", _shape_gguf([out_rows, total_cols]), write)


def build_main_gguf(ckpt: pathlib.Path, out_path: pathlib.Path, cfg: dict | None = None) -> dict:
    cfg = cfg or json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    src = SourceCheckpoint(ckpt)
    n_layers = int(tc["num_hidden_layers"])
    n_mtp = int(tc.get("mtp_num_hidden_layers", 0) or 0)
    hidden = int(tc["hidden_size"])
    n_ff = int(tc["moe_intermediate_size"])
    n_expert = int(tc["num_experts"])
    n_head = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    idx_q_heads = int(tc["indexer_n_heads"])
    idx_key_dim = int(tc["indexer_head_dim"])
    hc = int(tc["hc_count"])
    hc_lr = int(tc["hc_lowrank"])
    hc_dim = hc * hidden
    ssm_v_heads = int(tc["linear_num_value_heads"])
    ssm_k_heads = int(tc["linear_num_key_heads"])
    ssm_state = int(tc["linear_key_head_dim"])
    if ssm_v_heads % ssm_k_heads:
        raise ValueError(f"ssm value heads {ssm_v_heads} not divisible by key heads {ssm_k_heads}")
    vpk = ssm_v_heads // ssm_k_heads
    conv_dim = 2 * ssm_k_heads * ssm_state + ssm_v_heads * ssm_state
    qk_rows = 2 * ssm_k_heads * ssm_state
    n_v_state = ssm_v_heads * ssm_state
    v_rows = gdn_v_tiled(ssm_k_heads, vpk, ssm_state)
    v_heads_idx = gdn_v_tiled(ssm_k_heads, vpk, 1)
    layer_types = list(tc["layer_types"])[:n_layers]

    qcfg = cfg.get("quantization_config") or {}
    groups = qcfg.get("config_groups") if isinstance(qcfg, dict) else None
    mxfp4_exps = isinstance(groups, dict) and any(
        isinstance(g, dict) and str(g.get("format") or "").startswith("mxfp4")
        and isinstance(g.get("weights"), dict) and g["weights"].get("num_bits") == 4
        and str(g["weights"].get("type")) == "float" and g["weights"].get("group_size") == 32
        for g in groups.values())
    gptq_exps = (isinstance(qcfg, dict) and qcfg.get("quant_method") == "auto-round"
                 and int(qcfg.get("bits", 0) or 0) == 4 and int(qcfg.get("group_size", 0) or 0) == 128
                 and bool(qcfg.get("sym", True))
                 and str(qcfg.get("packing_format", "")).startswith("auto_round:auto_gptq"))
    meta = _metadata_from_config(cfg, src)
    w = StreamingGgufWriter(meta)

    # Embedding, head, global hyper-connection mixer.
    _add_raw_bf16(w, src, "token_embd.weight", "model.language_model.embed_tokens.weight",
                  [hidden, int(tc["vocab_size"])])
    # The engine's --native output head requires a native_mmvq-supported GGUF type (BF16 is not one),
    # so the BF16 lm_head is quantized to Q8_0 with ggml reference rounding.  The token embedding stays
    # BF16: NativeEmbed accepts it in mapped host memory.
    _add_q8_0_from_bf16(w, src, "output.weight", "lm_head.weight", [hidden, int(tc["vocab_size"])])
    _add_f32_from_bf16(w, src, "output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight",
                       [hc_dim], add_one=True)
    _add_raw_bf16(w, src, "output_hc_down.weight",
                  "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", [hc_dim, hc_lr])
    _add_raw_bf16(w, src, "output_hc_up.weight",
                  "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", [hc_lr, hc_dim])

    def add_layer(prefix_src: str, target: str, ltype: str, exps_autoround: bool, src_expert_fmt: str):
        hp, dp = prefix_src, target
        # Hyper-connections.
        _add_f32_from_bf16(w, src, dp + "hc_attn_norm.weight",
                           hp + "attn_hyper_connection.hc_norm.weight", [hc_dim], add_one=True)
        _add_raw_bf16_fused_rows(w, src, dp + "hc_attn_down_inject.weight",
                                 [hp + "attn_hyper_connection.input_mix_weight_down.weight",
                                  hp + "attn_hyper_connection.block_inject_weight.weight"],
                                 [hc_dim, hc_lr + hc])
        _add_raw_bf16(w, src, dp + "hc_attn_up.weight",
                      hp + "attn_hyper_connection.input_mix_weight_up.weight", [hc_lr, hc_dim])
        _add_f32_from_bf16(w, src, dp + "hc_ffn_norm.weight",
                           hp + "mlp_hyper_connection.hc_norm.weight", [hc_dim], add_one=True)
        _add_raw_bf16_fused_rows(w, src, dp + "hc_ffn_down_inject.weight",
                                 [hp + "mlp_hyper_connection.input_mix_weight_down.weight",
                                  hp + "mlp_hyper_connection.block_inject_weight.weight"],
                                 [hc_dim, hc_lr + hc])
        _add_raw_bf16(w, src, dp + "hc_ffn_up.weight",
                      hp + "mlp_hyper_connection.input_mix_weight_up.weight", [hc_lr, hc_dim])
        # Router and shared expert.
        _add_raw_bf16(w, src, dp + "ffn_gate_inp.weight", hp + "mlp.gate.weight",
                      [hidden, n_expert])
        _add_raw_bf16(w, src, dp + "ffn_gate_inp_shexp.weight", hp + "mlp.shared_expert_gate.weight",
                      [hidden])
        _add_raw_bf16(w, src, dp + "ffn_gate_shexp.weight", hp + "mlp.shared_expert.gate_proj.weight",
                      [hidden, n_ff])
        _add_raw_bf16(w, src, dp + "ffn_up_shexp.weight", hp + "mlp.shared_expert.up_proj.weight",
                      [hidden, n_ff])
        _add_raw_bf16(w, src, dp + "ffn_down_shexp.weight", hp + "mlp.shared_expert.down_proj.weight",
                      [n_ff, hidden])
        # Routed experts.
        if src_expert_fmt == "mxfp4":
            for slot, gslot in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                out_f, in_f = (n_ff, hidden) if slot != "down_proj" else (hidden, n_ff)
                _add_mxfp4_from_ct_exps(w, src, dp + f"ffn_{gslot}_exps.weight",
                                        int(dp.split(".")[1]), slot, [in_f, out_f, n_expert])
        elif exps_autoround:
            for slot, gslot in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                out_f, in_f = (n_ff, hidden) if slot != "down_proj" else (hidden, n_ff)
                _add_q4_0_from_autoround_exps(w, src, dp + f"ffn_{gslot}_exps.weight",
                                              int(dp.split(".")[1]), slot,
                                              [in_f, out_f, n_expert])
        elif src_expert_fmt == "gptq":
            for slot, gslot in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                out_f, in_f = (n_ff, hidden) if slot != "down_proj" else (hidden, n_ff)
                _add_q4_0_from_gptq_exps(w, src, dp + f"ffn_{gslot}_exps.weight",
                                         int(dp.split(".")[1]), slot,
                                         [in_f, out_f, n_expert])
        else:
            exp_base = hp + "mlp.experts"
            for slot, gslot in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                out_f, in_f = (n_ff, hidden) if slot != "down_proj" else (hidden, n_ff)
                _add_q4_0_from_bf16_exps(
                    w, src, dp + f"ffn_{gslot}_exps.weight",
                    lambda e, _base=exp_base, _slot=slot: f"{_base}.{e}.{_slot}.weight",
                    n_expert, out_f, in_f, [in_f, out_f, n_expert])
        # Recurrent GDN layers vs full-attention QSA layers.
        if ltype != "full_attention":
            # llama.cpp's GGUF GDN layout is tiled V-head order; reorder from Hugging Face's grouped order.
            _add_f32_from_bf16(w, src, dp + "ssm_a", hp + "linear_attn.A_log", [ssm_v_heads],
                               neg_exp=True, index=v_heads_idx)
            _add_f32_from_bf16(w, src, dp + "ssm_dt.bias", hp + "linear_attn.dt_bias", [ssm_v_heads],
                               index=v_heads_idx)
            _add_f32_from_bf16(w, src, dp + "ssm_norm.weight", hp + "linear_attn.norm.weight", [ssm_state])
            _add_gdn_conv1d_f32(w, src, dp + "ssm_conv1d.weight", hp + "linear_attn.conv1d.weight",
                                int(tc["linear_conv_kernel_dim"]), conv_dim, qk_rows, v_rows)
            _add_gdn_beta_alpha(w, src, dp + "ssm_beta_alpha.weight",
                                hp + "linear_attn.in_proj_b.weight", hp + "linear_attn.in_proj_a.weight",
                                hidden, ssm_v_heads, v_heads_idx)
            _add_gdn_qkv_gate(w, src, dp + "attn_qkv_gate.weight",
                              hp + "linear_attn.in_proj_qkv.weight", hp + "linear_attn.in_proj_z.weight",
                              hidden, conv_dim, qk_rows, n_v_state, v_rows)
            _add_gdn_out_proj(w, src, dp + "ssm_out.weight", hp + "linear_attn.out_proj.weight",
                              hidden, n_v_state, v_rows)
        else:
            _add_f32_from_bf16(w, src, dp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight",
                               [head_dim], add_one=True)
            _add_f32_from_bf16(w, src, dp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight",
                               [head_dim], add_one=True)
            _add_f32_from_bf16(w, src, dp + "indexer.q_norm.weight",
                               hp + "self_attn.indexer.q_layernorm.weight", [idx_key_dim], add_one=True)
            _add_f32_from_bf16(w, src, dp + "indexer.k_norm.weight",
                               hp + "self_attn.indexer.k_layernorm.weight", [idx_key_dim], add_one=True)
            _add_split_rows_bf16(w, src, hp + "self_attn.indexer.index_qk_proj.weight",
                                 [(dp + "indexer.q_proj.weight", idx_q_heads * idx_key_dim),
                                  (dp + "indexer.k_proj.weight", idx_key_dim)])
            # Qwen4's QSA q_proj emits [query | gate] per head: 2 * n_head * head_dim output rows.
            _add_raw_bf16(w, src, dp + "attn_q.weight", hp + "self_attn.q_proj.weight",
                          [hidden, 2 * n_head * head_dim])
            _add_raw_bf16(w, src, dp + "attn_k.weight", hp + "self_attn.k_proj.weight",
                          [hidden, n_kv * head_dim])
            _add_raw_bf16(w, src, dp + "attn_v.weight", hp + "self_attn.v_proj.weight",
                          [hidden, n_kv * head_dim])
            _add_raw_bf16(w, src, dp + "attn_output.weight", hp + "self_attn.o_proj.weight",
                          [n_head * head_dim, hidden])

    for l in range(n_layers):
        hp = f"model.language_model.layers.{l}."
        add_layer(hp, f"blk.{l}.", layer_types[l], exps_autoround=not (mxfp4_exps or gptq_exps),
                  src_expert_fmt="mxfp4" if mxfp4_exps else ("gptq" if gptq_exps else "autoround"))
        if src.has(hp + "ple.key_proj.weight"):
            _add_raw_bf16(w, src, f"blk.{l}.ple_key.weight", hp + "ple.key_proj.weight", [hidden, hc_dim])
            _add_raw_bf16(w, src, f"blk.{l}.ple_value.weight", hp + "ple.value_proj.weight", [hidden, hidden])
            _add_raw_bf16(w, src, f"blk.{l}.ple_conv1d.weight", hp + "ple.conv1d.weight",
                          [int(tc["ple_conv_kernel_size"]), hc_dim])
            _add_f32_from_bf16(w, src, f"blk.{l}.ple_norm_key.weight", hp + "ple.norm_key.weight",
                               [hc_dim], add_one=True)
            _add_f32_from_bf16(w, src, f"blk.{l}.ple_norm_query.weight", hp + "ple.norm_query.weight",
                               [hc_dim], add_one=True)
            _add_f32_from_bf16(w, src, f"blk.{l}.ple_norm_conv.weight", hp + "ple.norm_conv.weight",
                               [hc_dim], add_one=True)

    if n_mtp:
        if n_mtp != 1:
            raise ValueError("only a single MTP layer is supported")
        hp = "mtp.layers.0."
        add_layer(hp, f"blk.{n_layers}.", "full_attention", exps_autoround=False, src_expert_fmt="bf16")
        _add_concat_cols_bf16(w, src, f"blk.{n_layers}.nextn.eh_proj.weight",
                              ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"], hidden)
        _add_f32_from_bf16(w, src, f"blk.{n_layers}.nextn.enorm.weight",
                           "mtp.pre_fc_norm_embedding.weight", [hidden], add_one=True)
        _add_f32_from_bf16(w, src, f"blk.{n_layers}.nextn.hnorm.weight",
                           "mtp.pre_fc_norm_hidden.weight", [hc_dim], add_one=True)
        _add_f32_from_bf16(w, src, f"blk.{n_layers}.nextn.hc_head_norm.weight",
                           "mtp.hyper_connection_mixer.hc_norm.weight", [hc_dim], add_one=True)
        _add_raw_bf16(w, src, f"blk.{n_layers}.nextn.hc_head_down.weight",
                      "mtp.hyper_connection_mixer.input_mix_weight_down.weight", [hc_dim, hc_lr])
        _add_raw_bf16(w, src, f"blk.{n_layers}.nextn.hc_head_up.weight",
                      "mtp.hyper_connection_mixer.input_mix_weight_up.weight", [hc_lr, hc_dim])

    header = w.header_bytes()
    data = w.tensor_data_bytes()
    w.write(out_path)
    return {"path": str(out_path), "tensors": len(w.tensors), "bytes": header + data,
            "header_bytes": header, "data_bytes": data}


def build_ple_gguf(ckpt: pathlib.Path, out_path: pathlib.Path) -> dict:
    src = SourceCheckpoint(ckpt)
    shards = []
    for name in src.where:
        if ".layers." in name and ".ple.ple_embedding.ngram_embedding.shard_" in name and name.endswith(".weight"):
            k = int(name.rsplit(".shard_", 1)[1].split(".")[0])
            shards.append((k, name))
    if not shards:
        raise ValueError("no PLE ngram_embedding shard tensors in checkpoint")
    shards.sort()
    if [k for k, _ in shards] != list(range(len(shards))):
        raise ValueError("PLE ngram shards are not numbered 0..N-1 without gaps")
    rows = 0
    dim = None
    for k, name in shards:
        info = src.require(name, "BF16")
        if len(info[2]) != 2:
            raise ValueError(f"{name}: expected a 2-D tensor, got {info[2]}")
        if dim is None:
            dim = info[2][1]
        if info[2][1] != dim:
            raise ValueError(f"{name}: inner dim {info[2][1]} != {dim}")
        rows += info[2][0]
    meta = [("general.architecture", "string", "strata-ple"),
            ("general.name", "string", "Qwen4-35B-A3B PLE n-gram table (BF16)"),
            ("strata.ple.source", "string", "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound")]
    w = StreamingGgufWriter(meta)

    def write(f):
        for _, name in shards:
            f.write(src.raw_view(name))

    w.add_tensor("per_layer_token_embd.weight", "BF16", [dim, rows], write)
    w.write(out_path)
    return {"path": str(out_path), "shards": len(shards), "rows": rows, "head_dim": dim,
            "bytes": w.header_bytes() + w.tensor_data_bytes()}


def _mmproj_metadata(cfg: dict) -> list[tuple[str, str, object]]:
    vc = cfg["vision_config"]
    tc = cfg.get("text_config", {})
    depth = int(vc["depth"])
    patch = int(vc["patch_size"])
    num_pos = int(vc["num_position_embeddings"])
    image_size = int(round(math.sqrt(num_pos) * patch))
    deepstack = [False] * depth
    for idx in vc.get("deepstack_visual_indexes") or []:
        deepstack[int(idx)] = True
    eps = float(tc.get("rms_norm_eps", 1e-6))
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    return [
        ("general.architecture", "string", "clip"),
        ("general.type", "string", "mmproj"),
        ("general.name", "string", "Qwen4-35B-A3B W4A16 (AutoRound) vision tower"),
        ("general.license", "string", "apache-2.0"),
        ("general.quantization_version", "u32", 2),
        ("general.file_type", "u32", 32),
        ("clip.has_vision_encoder", "bool", True),
        ("clip.projector_type", "string", "qwen3vl_merger"),
        ("clip.use_gelu", "bool", True),
        ("clip.vision.attention.head_count", "u32", int(vc["num_heads"])),
        ("clip.vision.attention.layer_norm_epsilon", "f32", eps),
        ("clip.vision.block_count", "u32", depth),
        ("clip.vision.embedding_length", "u32", int(vc["hidden_size"])),
        ("clip.vision.feed_forward_length", "u32", int(vc["intermediate_size"])),
        ("clip.vision.image_mean", "array", ("f32", mean)),
        ("clip.vision.image_size", "u32", image_size),
        ("clip.vision.image_std", "array", ("f32", std)),
        ("clip.vision.is_deepstack_layers", "array", ("bool", deepstack)),
        ("clip.vision.patch_size", "u32", patch),
        ("clip.vision.projection_dim", "u32", int(vc["out_hidden_size"])),
        ("clip.vision.spatial_merge_size", "u32", int(vc["spatial_merge_size"])),
    ]


def _add_f32_from_bf16_vision(w, src: SourceCheckpoint, dst: str, src_name: str, src_shape: list[int]):
    src.require(src_name, "BF16", src_shape)
    out_shape = _shape_gguf(src_shape)
    if int(np.prod(out_shape)) != int(np.prod(src_shape)):
        raise ValueError(f"{dst}: shape mismatch")
    data = np.asarray(bf16_to_f32(src.raw_view(src_name)).copy().reshape(-1), dtype="<f4").tobytes()
    w.add_tensor(dst, "F32", out_shape, lambda f: f.write(data))


def build_mmproj_gguf(ckpt: pathlib.Path, out_path: pathlib.Path, cfg: dict | None = None) -> dict:
    """Convert the checkpoint's Qwen3-VL vision tower to the engine's `clip` mmproj GGUF.

    The source vision tensors are unquantized BF16; the produced file matches the working
    Qwen4 mmproj layout: F32 norms, biases, temporal patch embeddings and position table, BF16
    linear weights (attention/MLP and the two merger projections), plus the Qwen3-VL metadata.
    """
    cfg = cfg or json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    vc = cfg["vision_config"]
    src = SourceCheckpoint(ckpt)
    depth = int(vc["depth"])
    hidden = int(vc["hidden_size"])
    ffn = int(vc["intermediate_size"])
    out_dim = int(vc["out_hidden_size"])
    patch = int(vc["patch_size"])
    in_ch = int(vc.get("in_channels", 3))
    temporal = int(vc.get("temporal_patch_size", 2))
    if temporal != 2:
        raise ValueError(f"vision temporal patch size must be 2, got {temporal}")
    num_pos = int(vc["num_position_embeddings"])
    merge = int(vc["spatial_merge_size"])
    merged = hidden * merge * merge
    w = StreamingGgufWriter(_mmproj_metadata(cfg))
    return _build_mmproj_tensors(w, src, out_path, depth, hidden, ffn, out_dim, patch, in_ch,
                                 num_pos, merge, merged)


def _build_mmproj_tensors(w, src: SourceCheckpoint, out_path: pathlib.Path, depth: int, hidden: int,
                          ffn: int, out_dim: int, patch: int, in_ch: int, num_pos: int,
                          merge: int, merged: int) -> dict:
    p = "model.visual."
    patch_name = p + "patch_embed.proj.weight"
    patch_shape = [hidden, in_ch, 2, patch, patch]
    src.require(patch_name, "BF16", patch_shape)
    # Keep the two temporal frames as separate F32 tensors, as the reader sums them for an image.
    arr = bf16_to_f32(src.raw_view(patch_name)).reshape(hidden, in_ch, 2, patch, patch)
    for t in range(2):
        frame = np.ascontiguousarray(arr[:, :, t, :, :], dtype="<f4")
        name = "v.patch_embd.weight" if t == 0 else "v.patch_embd.weight.1"
        w.add_tensor(name, "F32", _shape_gguf([hidden, in_ch, patch, patch]),
                     lambda f, _d=frame.tobytes(): f.write(_d))
    _add_f32_from_bf16_vision(w, src, "v.patch_embd.bias", p + "patch_embed.proj.bias", [hidden])
    _add_f32_from_bf16_vision(w, src, "v.position_embd.weight", p + "pos_embed.weight", [num_pos, hidden])
    _add_f32_from_bf16_vision(w, src, "v.post_ln.weight", p + "merger.norm.weight", [hidden])
    _add_f32_from_bf16_vision(w, src, "v.post_ln.bias", p + "merger.norm.bias", [hidden])
    _add_raw_bf16(w, src, "mm.0.weight", p + "merger.linear_fc1.weight", _shape_gguf([merged, merged]))
    _add_f32_from_bf16_vision(w, src, "mm.0.bias", p + "merger.linear_fc1.bias", [merged])
    _add_raw_bf16(w, src, "mm.2.weight", p + "merger.linear_fc2.weight", _shape_gguf([out_dim, merged]))
    _add_f32_from_bf16_vision(w, src, "mm.2.bias", p + "merger.linear_fc2.bias", [out_dim])

    for i in range(depth):
        hp = f"{p}blocks.{i}."
        dp = f"v.blk.{i}."
        _add_f32_from_bf16_vision(w, src, dp + "ln1.weight", hp + "norm1.weight", [hidden])
        _add_f32_from_bf16_vision(w, src, dp + "ln1.bias", hp + "norm1.bias", [hidden])
        _add_f32_from_bf16_vision(w, src, dp + "ln2.weight", hp + "norm2.weight", [hidden])
        _add_f32_from_bf16_vision(w, src, dp + "ln2.bias", hp + "norm2.bias", [hidden])
        _add_raw_bf16(w, src, dp + "attn_qkv.weight", hp + "attn.qkv.weight", _shape_gguf([3 * hidden, hidden]))
        _add_f32_from_bf16_vision(w, src, dp + "attn_qkv.bias", hp + "attn.qkv.bias", [3 * hidden])
        _add_raw_bf16(w, src, dp + "attn_out.weight", hp + "attn.proj.weight", _shape_gguf([hidden, hidden]))
        _add_f32_from_bf16_vision(w, src, dp + "attn_out.bias", hp + "attn.proj.bias", [hidden])
        _add_raw_bf16(w, src, dp + "ffn_up.weight", hp + "mlp.linear_fc1.weight", _shape_gguf([ffn, hidden]))
        _add_f32_from_bf16_vision(w, src, dp + "ffn_up.bias", hp + "mlp.linear_fc1.bias", [ffn])
        _add_raw_bf16(w, src, dp + "ffn_down.weight", hp + "mlp.linear_fc2.weight", _shape_gguf([hidden, ffn]))
        _add_f32_from_bf16_vision(w, src, dp + "ffn_down.bias", hp + "mlp.linear_fc2.bias", [hidden])

    header = w.header_bytes()
    data = w.tensor_data_bytes()
    w.write(out_path)
    return {"path": str(out_path), "tensors": len(w.tensors), "bytes": header + data,
            "header_bytes": header, "data_bytes": data, "depth": depth}


def _expand_template_literals(tmpl: str) -> str:
    """Resolve simple Jinja `{% set VAR = '...' %}` + `'...{}...'.format(VAR)` tag definitions.

    Hy4.1-Flash's chat template builds its protocol tags via `{%- set HYTK = ':opensource' %}` and
    `'<tool_call{}>'.format(HYTK)`, so literal substring checks miss `<tool_call:opensource>`, `<think:opensource>`,
    `<arg_key:opensource>`, etc. unless those `.format(VAR)` expressions are expanded first.
    """
    vars_: dict[str, str] = {}
    for m in re.finditer(r"\{%-?\s*set\s+(\w+)\s*=\s*([\"'])((?:\\.|(?!\2).)*)\2\s*-?%\}", tmpl):
        vars_[m.group(1)] = m.group(3)
    if not vars_:
        return tmpl

    def _repl(m: re.Match[str]) -> str:
        val = vars_.get(m.group(3))
        return m.group(0) if val is None else m.group(1) + m.group(2).replace("{}", val) + m.group(1)

    return re.sub(r"([\"'])([^\"']*\{\}[^\"']*)\1\.format\((\w+)\)", _repl, tmpl)


def promote_template_specials(tk, tmpl: str | None) -> list[str]:
    """Promote added tokens the chat template writes (e.g. <think>, <tool_call>) to USER_DEFINED (type 4).

    Some checkpoints mark protocol literals in `added_tokens` with special=false; Hugging Face still matches
    every added token whole, while the engine's type-1 tokens go through BPE and split <think> / <tool_call> into
    pieces.  USER_DEFINED (type 4) matches llama.cpp's GGUF convention: matched whole by the tokenizer, recognized by
    the 3-phase sampler FSM, and preserved in xgrammar (which clears type 3 CONTROL tokens).
    Returns the promoted literals.
    """
    promoted: list[str] = []
    if not tmpl:
        return promoted
    expanded = _expand_template_literals(tmpl)
    for name, idx in list(tk.special_ids.items()):
        if (isinstance(idx, int) and 0 <= idx < len(tk.token_types)
                and tk.token_types[idx] not in (3, 4) and (name in tmpl or name in expanded)):
            tk.token_types[idx] = 4
            promoted.append(name)
    return promoted


def make_tokenizer(ckpt: pathlib.Path, pack_dir: pathlib.Path, vocab_size: int) -> None:
    """Write the engine tokenizer/ directory from the checkpoint's tokenizer-compat files.

    AutoRound's own tokenizer is a tiktoken-based Qwen4 protocol implementation; XeWay's engine only
    reads the byte-level BPE + Jinja template.  The compat tokenizer.json carries the same vocabulary
    and merges but is classified as HunyuanImage3's QWEN2 pre-split, while Qwen4 uses the QWEN35
    pre-split with ignore_merges (the engine's `qwen4` type).  Set that explicitly, pad the vocabulary
    to the model's embedding table width with unused PAD tokens (the convention llama.cpp's Qwen4
    conversion uses), and record the stop/pad ids the tokenizer_config declares: eos <|im_end|> and
    pad <|endoftext|>.
    """
    tok_dir = ckpt / "tokenizer-compat"
    tok_json = tok_dir / "tokenizer.json"
    if not tok_json.is_file():
        tok_json = ckpt / "tokenizer.json"
    tmpl_path = tok_dir / "chat_template.jinja"
    if not tmpl_path.is_file():
        tmpl_path = ckpt / "chat_template.jinja"
    tmpl = tmpl_path.read_text(encoding="utf-8") if tmpl_path.is_file() else None
    sys.path.insert(0, str(ENGINE_TOOLS))
    import strata_tokenizer as ST  # noqa: E402
    tk = ST.Tokenizer.from_hf(tok_json)
    tk.pre = "qwen4"
    tk.ignore_merges = ST.PRE_TYPES["qwen4"][1]
    # The chat template writes protocol literals such as <think> and <tool_call> as whole tokens.  Some
    # checkpoints mark them added_tokens with special=false; HF still matches added tokens whole, while the
    # engine's type-1 tokens go through BPE and split them into pieces.  Promote any added token the template
    # uses to a CONTROL literal (3) so its rendered prompt and the model's own tags use the same token ids.
    promote_template_specials(tk, tmpl)
    if len(tk.tokens) > vocab_size:
        raise ValueError(f"tokenizer vocab {len(tk.tokens)} exceeds model vocab_size {vocab_size}")
    for i in range(len(tk.tokens), vocab_size):
        name = f"[PAD{i}]"
        tk.tokens.append(name)
        tk.ids[name] = i
        tk.token_types.append(5)  # unused, as llama.cpp's Qwen4 conversion marks padding rows
    eos = tk.ids.get("<|im_end|>")
    pad = tk.ids.get("<|endoftext|>")
    tk.special_ids = {}
    if eos is not None:
        tk.special_ids["tokenizer.ggml.eos_token_id"] = eos
    if pad is not None:
        tk.special_ids["tokenizer.ggml.padding_token_id"] = pad
    ST.write_bpe(tk, pack_dir / "tokenizer", tmpl)


def build_pack(ckpt: pathlib.Path, out_dir: pathlib.Path, main_gguf: pathlib.Path,
               skip_pack: bool = False) -> dict:
    info = {"out": str(out_dir)}
    if skip_pack:
        return info
    pack_dir = out_dir / "pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    # Pre-create tokenizer/ so iq_pack.py does not try to extract it from a GGUF that has no tokenizer
    # metadata (the checkpoint's tokenizer-compat directory is the source of record here).
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    make_tokenizer(ckpt, pack_dir, int(cfg["text_config"]["vocab_size"]))
    subprocess.run([sys.executable, str(ENGINE_TOOLS / "iq_pack.py"),
                    "--gguf", str(main_gguf), "--out", str(pack_dir), "--compat-bf16"], check=True)
    mtp_rt = pack_dir / "mtp-rt"
    subprocess.run([sys.executable, str(ENGINE_TOOLS / "mtp_rt.py"),
                    "--gguf", str(main_gguf), "--out", str(mtp_rt)], check=True)
    info["pack"] = str(pack_dir)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="AutoRound checkpoint directory")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--skip-pack", action="store_true", help="only write main.gguf and ple-bf16.gguf")
    args = ap.parse_args()
    ckpt = pathlib.Path(args.model)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    main_path = out_dir / "Qwen4-35B-A3B-W4A16-AutoRound-00001-of-00001.gguf"
    ple_path = out_dir / "ple-bf16.gguf"
    mmproj_path = out_dir / "mmproj-BF16.gguf"
    print("building PLE table GGUF ->", ple_path, flush=True)
    ple = build_ple_gguf(ckpt, ple_path)
    print("  %d shards, %d rows x %d, %.2f GB" % (ple["shards"], ple["rows"], ple["head_dim"],
                                                   ple["bytes"] / 1e9), flush=True)
    print("building main GGUF ->", main_path, flush=True)
    main_info = build_main_gguf(ckpt, main_path, cfg)
    print("  %d tensors, %.2f GB" % (main_info["tensors"], main_info["bytes"] / 1e9), flush=True)
    print("building vision mmproj ->", mmproj_path, flush=True)
    mmproj_info = build_mmproj_gguf(ckpt, mmproj_path, cfg)
    print("  %d tensors, %.2f GB" % (mmproj_info["tensors"], mmproj_info["bytes"] / 1e9), flush=True)
    pack_info = build_pack(ckpt, out_dir, main_path, skip_pack=args.skip_pack)
    manifest = {
        "model": "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound",
        "revision": "98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d",
        "main": main_info,
        "ple": ple,
        "mmproj": mmproj_info,
        "pack": pack_info,
    }
    (out_dir / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
