# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build a GGUF-free XeWay Native pack for DeepSeek-V4.1-Flash from its MXFP4 AutoRound safetensors checkpoint.

The checkpoint (intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound) stores the routed experts as compressed-tensors
MXFP4 (U8 weight_packed + U8 E8M0 weight_scale per 32 values), most attention/shared-expert projections as MXFP8
(F8_E4M3 + U8 E8M0 weight_scale per 32 values on each row), a few projections as BF16/F32, and the two Engram tables
as F8_E4M3 codes with F8_E8M0 scales per 32 values.  This converter writes:

  xeway_model.json   pack manifest (source pin, geometry, tensor/expert/PLE inventory, file sizes/hashes)
  model.meta         model.meta with the same keys as the GGUF `deepseek41` metadata (read by the engine)
  tensors.bin/txt    canonical `blk.N.*` dense tensors in GGUF type ids (Q8_0 projections, F32/BF16 small tensors,
                     and the concatenated Engram table `per_layer_token_embd.weight` as MXFP8Rows)
  experts.bin        native expert blobs [gate | up | down], one blob per (layer, expert)
  native_experts.txt native expert layout for MXFP4 (lossless regroup to kNativeMxfp4) or a derived
                     INT4/INT3/INT2 tier quantized from this checkpoint's own MXFP4 experts
  tokenizer/         engine tokenizer/chat template from the checkpoint's own HF tokenizer files

The source checkpoint is 510 GB and the base pack is about 500 GB; `--stream-shards` lets a downloader feed the
safetensors shards in file order (waiting for each) while `--delete-shards` unlinks each shard as soon as its needed
tensors are in the pack, so the disk holds the pack and only one shard at a time.  A derived INT tier can be built
from an existing MXFP4 pack with `--from-pack` (its dense/PLE/tokenizer files are reused through symlinks, with a
hardlink or copy fallback on filesystems that do not support symlinks), which needs no source checkpoint at all.

No GGUF weight or metadata shard is written and no other model's weights, quantization or Engram table are used.
"""
from __future__ import annotations

import argparse
import datetime
import errno
import gc
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import sys
import time
import unicodedata

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))
import autoround_qwen4_native as N  # noqa: E402
import autoround_qwen4_pack as A  # noqa: E402

FORMAT = "xeway-native-plain-v1"
TENSOR_INDEX_FORMAT = "xeway-tensor-index-v1"
ALIGN = 64
ARCH = "deepseek41"
ENGRAM_SEED_STRIDE = 10007
ENGRAM_ROW = 256
MXFP8_ROWS = "MXFP8Rows"

# Engine native expert format ids (autoround_tiers.hpp / native_mmvq.hpp)
EXPERT_FORMATS = {
    "MXFP4": ("Mxfp4", 0x58530005, 256, 136),
    "INT4": ("AutoRound4", 0x58530006, 128, 66),
    "INT3": ("AutoRound3", 0x58530008, 128, 52),
    "INT2": ("AutoRound2", 0x58530009, 128, 36),
}
MXFP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

# Source tensor (without `layers.N.`) -> (canonical target suffix, conversion kind, source is FP8).
# The dense target kinds: `q8` (quantize the source matrix to Q8_0), `f32` (store widened exact F32), `bf16` (copy
# BF16 bytes), `f32_fp8` (decode FP8 with its row-wise scale, store exact F32), `gate_product` (engram_q x engram_k).
LAYER_MAP = {
    "attn_norm.weight": ("attn_norm.weight", "f32", False),
    "ffn_norm.weight": ("ffn_norm.weight", "f32", False),
    "hc_attn_fn": ("hc_attn_fn.weight", "f32", False),
    "hc_attn_base": ("hc_attn_base.weight", "f32", False),
    "hc_attn_scale": ("hc_attn_scale.weight", "f32", False),
    "hc_ffn_fn": ("hc_ffn_fn.weight", "f32", False),
    "hc_ffn_base": ("hc_ffn_base.weight", "f32", False),
    "hc_ffn_scale": ("hc_ffn_scale.weight", "f32", False),
    "attn.wq_a.weight": ("attn_q_a.weight", "q8", True),
    "attn.wq_b.weight": ("attn_q_b.weight", "q8", True),
    "attn.wkv.weight": ("attn_kv.weight", "q8", True),
    "attn.wo_a.weight": ("attn_output_a.weight", "q8", True),
    "attn.wo_b.weight": ("attn_output_b.weight", "q8", True),
    "attn.q_norm.weight": ("attn_q_a_norm.weight", "f32", False),
    "attn.kv_norm.weight": ("attn_kv_a_norm.weight", "f32", False),
    "attn.attn_sink": ("attn_sinks.weight", "f32", False),
    "attn.compressor.wkv.weight": ("attn_compressor_kv.weight", "bf16", False),
    "attn.compressor.wgate.weight": ("attn_compressor_gate.weight", "bf16", False),
    "attn.compressor.norm.weight": ("attn_compressor_norm.weight", "f32", False),
    "attn.indexer.wk.weight": ("indexer.attn_k.weight", "bf16", False),
    "attn.indexer.k_norm.weight": ("indexer.k_norm.weight", "f32", False),
    "attn.indexer.wq_b.weight": ("indexer.attn_q_b.weight", "f32_fp8", True),
    "attn.indexer.weights_proj.weight": ("indexer.proj.weight", "bf16", False),
    "ffn.gate.weight": ("ffn_gate_inp.weight", "bf16", False),
    "ffn.gate.bias": ("exp_probs_b.bias", "f32", False),
    "ffn.shared_experts.w1.weight": ("ffn_gate_shexp.weight", "q8", True),
    "ffn.shared_experts.w3.weight": ("ffn_up_shexp.weight", "q8", True),
    "ffn.shared_experts.w2.weight": ("ffn_down_shexp.weight", "q8", True),
    "engram.wkv.weight": ("engram_kv.weight", "q8", True),
    "engram.q_weight": ("engram_gate.weight", "gate_product", False),
}
GLOBAL_MAP = {
    "embed.weight": ("token_embd.weight", "bf16"),
    "head.weight": ("output.weight", "q8"),
    "norm.weight": ("output_norm.weight", "f32"),
}
# Source names that are deliberately not in the text pack (vision / DSpark drafter / text-unused vision bias).
EXCLUDED_PREFIXES = ("mtp.", "vision.", "aligner.", "image_")
EXCLUDED_LAYER_SOURCE = frozenset({"ffn.gate.bias_vl"})
EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight_packed|weight_scale)$")
ENGRAM_EMBED_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _payload_bytes(dtype: str, shape: list[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    if dtype == "F32":
        return n * 4
    if dtype in ("BF16", "F16"):
        return n * 2
    if dtype == "Q8_0":
        if n % 32:
            raise ValueError(f"Q8_0 shape {shape} is not a whole number of blocks")
        return n // 32 * 34
    if dtype == MXFP8_ROWS:
        if shape[0] % 32:
            raise ValueError(f"MXFP8Rows row width {shape[0]} is not a multiple of 32")
        return (n // 32) * 33
    raise ValueError(f"unsupported native tensor dtype {dtype}")


def _gguf_shape(numpy_shape) -> list[int]:
    return [int(x) for x in reversed(list(numpy_shape))]


def _f32_from_bf16(raw: np.ndarray) -> np.ndarray:
    return A.bf16_to_f32(np.ascontiguousarray(raw))


def _mxfp8_decode(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """F8_E4M3 [rows, cols] x per-row U8 E8M0 scales [rows, cols/32] -> float32 (row-wise MXFP8)."""
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    s = np.ascontiguousarray(scales, dtype=np.uint8)
    rows, cols = c.shape
    if cols % 32 or s.shape != (rows, cols // 32):
        raise ValueError(f"MXFP8 scale shape {s.shape} does not match codes {c.shape}")
    vals = N.e4m3fn_to_f32(c).reshape(rows, cols // 32, 32)
    fac = np.ldexp(np.float32(1.0), s.astype(np.int32) - 127).astype(np.float32)
    return (vals * fac[:, :, None]).reshape(rows, cols)


def _mxfp4_decode(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    s = np.ascontiguousarray(scales, dtype=np.uint8)
    rows, half = p.shape
    cols = half * 2
    if cols % 32 or s.shape != (rows, cols // 32):
        raise ValueError(f"MXFP4 scale shape {s.shape} does not match packed {p.shape}")
    b = p.reshape(rows, cols // 32, 16)
    codes = np.empty((rows, cols // 32, 32), dtype=np.uint8)
    codes[:, :, 0::2] = b & 0x0F
    codes[:, :, 1::2] = b >> 4
    vals = MXFP4_LUT[codes]
    fac = np.ldexp(np.float32(1.0), s.astype(np.int32) - 127).astype(np.float32)
    return (vals * fac[:, :, None]).reshape(rows, cols)


def autoround4_rows_from_f32(w: np.ndarray) -> np.ndarray:
    """AutoRound4 group-128 blocks (64 code bytes + fp16 scale = 66 B) from float rows."""
    x = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = x.shape
    if cols % 128:
        raise ValueError(f"AutoRound4 needs cols % 128 == 0, got {cols}")
    g = x.reshape(rows, cols // 128, 128)
    pos = np.maximum(g, 0).max(axis=2)
    neg = np.maximum(-g, 0).max(axis=2)
    scale = np.maximum(pos / np.float32(7.0), neg / np.float32(8.0))
    scale16 = scale.astype(np.float16)
    sc = scale16.astype(np.float32)
    safe = np.where(sc > 0, sc, np.float32(1.0))
    q = np.where(sc[:, :, None] > 0, np.rint(g / safe[:, :, None]) + 8, np.float32(8.0))
    q = np.clip(q, 0, 15).astype(np.uint8).reshape(rows, cols // 128, 64, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).astype(np.uint8)
    out = np.empty((rows, cols // 128, 66), dtype=np.uint8)
    out[:, :, :64] = packed
    out[:, :, 64:66] = np.ascontiguousarray(scale16).view(np.uint8).reshape(rows, cols // 128, 2)
    return out.reshape(rows, cols // 128 * 66)


def _quant_rows(tier: str, w: np.ndarray) -> np.ndarray:
    if tier == "INT4":
        return autoround4_rows_from_f32(w)
    if tier == "INT3":
        return N.autoround3_rows(w)
    if tier == "INT2":
        return N.autoround2_rows(w)
    raise ValueError(f"not a derived tier: {tier}")


def mxfp4_blocks_to_f32(blob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Engine kNativeMxfp4 BlockX8 rows [rows, (cols/256)*136] -> float32 [rows, cols]."""
    raw = np.ascontiguousarray(blob, dtype=np.uint8)
    if raw.ndim == 1:
        raw = raw.reshape(rows, -1)
    if cols % 256 or raw.shape != (rows, (cols // 256) * 136):
        raise ValueError(f"MXFP4 block blob shape {raw.shape} does not fit [{rows}, {cols}]")
    ng = cols // 256
    b = raw.reshape(rows, ng, 136)
    e = b[:, :, :8]
    qs = b[:, :, 8:].reshape(rows, ng, 8, 16)
    # split_half: byte j holds value j in the low nibble and value j + 16 in the high nibble (engine mxfp4_row_to_float)
    codes = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).astype(np.uint8)
    vals = MXFP4_LUT[codes]
    fac = np.ldexp(np.float32(1.0), e.astype(np.int32) - 127).astype(np.float32)
    return (vals * fac[:, :, :, None]).reshape(rows, cols)


def _row_bytes(tier: str, cols: int) -> int:
    _, _, block, size = EXPERT_FORMATS[tier]
    if cols <= 0 or cols % block:
        raise ValueError(f"{tier} expert rows need width % {block} == 0, got {cols}")
    return (cols // block) * size


# ---------------------------------------------------------------------------------------------------- Engram constants
def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % k for k in range(3, math.isqrt(n) + 1, 2))


def engram_primes(n_layers: int, max_ngram: int, n_heads: int, vocab_size: int) -> list[list[list[int]]]:
    seen: set[int] = set()
    out = []
    for _ in range(n_layers):
        per = []
        for _ in range(max_ngram - 1):
            sizes, cur = [], vocab_size - 1
            for _ in range(n_heads):
                cur += 1
                while not _is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return out


def engram_multipliers(layer_ids, max_ngram: int, compressed_vocab: int) -> list[int]:
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    out = []
    for layer in layer_ids:
        v = np.random.default_rng(10007 * int(layer)).integers(0, bound, size=(max_ngram,), dtype=np.int64)
        out += [int(x) * 2 + 1 for x in v]
    return out


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_OF = {c: b for b, c in _bytes_to_unicode().items()}
WHITE_SPACE = frozenset("\t\n\v\f\r \x85\xa0 \u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
                        "\u2028\u2029\u202f\u205f\u3000")
SENTINEL = "\ue000"
RUNS = re.compile(r"[ \t\r\n]+")


def _engram_key_text(text: str) -> str:
    t = unicodedata.normalize("NFD", unicodedata.normalize("NFKC", text))
    t = "".join(c for c in t if unicodedata.category(c)[0] != "M").lower()
    t = RUNS.sub(" ", t)
    if t == " ":
        t = SENTINEL
    a, b = 0, len(t)
    while a < b and t[a] in WHITE_SPACE:
        a += 1
    while b > a and t[b - 1] in WHITE_SPACE:
        b -= 1
    return t[a:b].replace(SENTINEL, " ")


def engram_token_map(tokens: list[str], added: set[int]) -> tuple[list[int], int]:
    key_to_new: dict[str, int] = {}
    out = []
    for i, tok in enumerate(tokens):
        if i in added:
            text = tok
        else:
            try:
                text = bytes(BYTE_OF[c] for c in tok).decode("utf-8", errors="replace")
            except KeyError:
                text = "\ufffd"
        if "\ufffd" in text:
            key = tok
        else:
            n = _engram_key_text(text)
            key = n if n else text
        out.append(key_to_new.setdefault(key, len(key_to_new)))
    return out, len(key_to_new)


def tokenizer_tokens(ckpt: pathlib.Path, vocab: int) -> tuple[list[str], set[int]]:
    tj = json.loads((ckpt / "tokenizer.json").read_text(encoding="utf-8"))
    model = tj.get("model") or {}
    if model.get("type") != "BPE":
        raise ValueError("tokenizer.json: not a byte-level BPE tokenizer")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= vocab:
        raise ValueError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {vocab}")
    tokens = [rev.get(i, f"[PAD{i}]") for i in range(vocab)]
    return tokens, set(added)


# ---------------------------------------------------------------------------------------------------- source shards
class Shard:
    """One safetensors file mapped read-only, with its header and per-tensor byte ranges."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                raise ValueError(f"{path}: truncated safetensors length")
            n = struct.unpack("<Q", head)[0]
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError(f"{path}: truncated safetensors header")
        self.header_len = n
        self.header = json.loads(raw)
        base = 8 + n
        size = path.stat().st_size
        max_end = 0
        self.entries = {}
        for name, info in self.header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            max_end = max(max_end, b)
            self.entries[name] = (base + a, base + b, info["dtype"], list(info["shape"]))
        if base + max_end != size:
            raise ValueError(f"{path}: incomplete shard ({size} bytes, expected {base + max_end})")
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def close(self):
        mm = getattr(self, "mm", None)
        if mm is not None:
            del self.mm
            self.mm = None
            del mm
        gc.collect()

    def raw(self, name: str) -> np.ndarray:
        if name not in self.entries:
            raise KeyError(f"{self.path.name}: missing tensor {name}")
        a, b, dt, sh = self.entries[name]
        return self.mm[a:b]

    def info(self, name: str):
        if name not in self.entries:
            raise KeyError(f"{self.path.name}: missing tensor {name}")
        _, _, dt, sh = self.entries[name]
        return dt, sh

    def float_array(self, name: str, f8_scale: str | None = None) -> np.ndarray:
        a, b, dt, sh = self.entries[name]
        if dt == "BF16":
            raw = np.asarray(self.mm[a:b])
            x = _f32_from_bf16(raw.view("<u2")).reshape(sh)
        elif dt == "F32":
            x = np.asarray(self.mm[a:b]).view("<f4").reshape(sh).copy()
        elif dt == "F16":
            x = np.asarray(self.mm[a:b]).view("<f2").astype(np.float32).reshape(sh)
        elif dt == "F8_E4M3":
            if f8_scale is None or f8_scale not in self.entries:
                raise ValueError(f"{name}: F8_E4M3 tensor without its weight_scale ({f8_scale})")
            sa, sb, sdt, ssh = self.entries[f8_scale]
            if sdt not in ("U8", "F8_E8M0"):
                raise ValueError(f"{f8_scale}: unsupported scale dtype {sdt}")
            codes = np.asarray(self.mm[a:b]).reshape(sh)
            scales = np.asarray(self.mm[sa:sb]).reshape(ssh)
            x = _mxfp8_decode(codes, scales)
        else:
            raise ValueError(f"{name}: unsupported dense dtype {dt}")
        return x


# ---------------------------------------------------------------------------------------------------- pack writer
_DERIVED_CTX: dict = {}


def _derived_worker_init(ctx: dict) -> None:
    _DERIVED_CTX.clear()
    _DERIVED_CTX.update(ctx)
    _DERIVED_CTX["mm"] = np.memmap(ctx["base_file"], dtype=np.uint8, mode="r")
    _DERIVED_CTX["out_fd"] = os.open(ctx["out_file"], os.O_RDWR)


def _derived_worker_task(task):
    l, e0 = task
    C = _DERIVED_CTX
    E, ff, hidden = C["E"], C["ff"], C["hidden"]
    base_blob, base_gate, base_up, base_down = C["base_blob"], C["base_gate"], C["base_up"], C["base_down"]
    new_blob, new_gate, new_up, new_down = C["new_blob"], C["new_gate"], C["new_up"], C["new_down"]
    n = min(C["chunk"], E - e0)
    base_layer = l * E * base_blob
    gb = np.empty((n, base_gate), dtype=np.uint8)
    ub = np.empty((n, base_up), dtype=np.uint8)
    db = np.empty((n, base_down), dtype=np.uint8)
    mm = C["mm"]
    for j in range(n):
        off = base_layer + (e0 + j) * base_blob
        blob = np.asarray(mm[off: off + base_blob], dtype=np.uint8)
        gb[j] = blob[:base_gate]
        ub[j] = blob[base_gate:base_gate + base_up]
        db[j] = blob[base_gate + base_up:]
    qf = (autoround4_rows_from_f32 if C["tier"] == "INT4" else
          (N.autoround3_rows if C["tier"] == "INT3" else N.autoround2_rows))
    gate = qf(mxfp4_blocks_to_f32(gb.reshape(n * ff, -1), n * ff, hidden))
    up = qf(mxfp4_blocks_to_f32(ub.reshape(n * ff, -1), n * ff, hidden))
    down = qf(mxfp4_blocks_to_f32(db.reshape(n * hidden, -1), n * hidden, ff))
    if gate.nbytes != n * new_gate or up.nbytes != n * new_up or down.nbytes != n * new_down:
        raise RuntimeError(f"layer {l} experts {e0}..{e0 + n - 1}: quantized sizes disagree")
    outb = np.empty((n, new_blob), dtype=np.uint8)
    for j in range(n):
        outb[j, :new_gate] = gate.reshape(-1)[j * new_gate:(j + 1) * new_gate]
        outb[j, new_gate:new_gate + new_up] = up.reshape(-1)[j * new_up:(j + 1) * new_up]
        outb[j, new_gate + new_up:] = down.reshape(-1)[j * new_down:(j + 1) * new_down]
    os.pwrite(C["out_fd"], outb.tobytes(), (l * E + e0) * new_blob)
    return l, e0


class PackWriter:
    def __init__(self, ckpt: pathlib.Path | None, out_dir: pathlib.Path, *, hash_files: bool = True,
                 expert_tier: str = "MXFP4", repository: str = "", revision: str = "",
                 stream_shards: bool = False, delete_shards: bool = False):
        self.dir = pathlib.Path(ckpt) if ckpt is not None else None
        self.out = pathlib.Path(out_dir)
        self.hash_files = hash_files
        if expert_tier not in EXPERT_FORMATS:
            raise ValueError(f"unsupported expert tier {expert_tier!r}")
        self.expert_tier = expert_tier
        self.repo = repository
        self.rev = revision
        self.stream = stream_shards
        self.delete_shards = delete_shards
        if self.dir is not None:
            self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
            self.tc = self.config.get("text_config", self.config)
            index_path = self.dir / "model.safetensors.index.json"
            if not index_path.is_file():
                raise FileNotFoundError(f"missing {index_path}")
            self.where = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            self.config = {}
            self.tc = {}
            self.where = {}
        self.out.mkdir(parents=True, exist_ok=True)
        self.targets: list[dict] = []
        self.target_by_name: dict[str, dict] = {}
        self.expert_layers: list[int] = []
        self.engram_layers: list[int] = []
        self.engram_rows_by_layer: dict[int, int] = {}
        self.tensors_total = 0
        self.dense_total = 0
        self.ple_offset = 0
        self.ple_bytes = 0
        self.ple_rows = 0
        self.ple_written = 0
        self.dense_written = 0
        self.expert_file_bytes = 0
        self.expert_blob_bytes = 0
        self.expert_sha256 = None
        self.tensors_sha256 = None
        self.meta_rows: list[tuple[str, str, object]] = []
        self.geometry: dict = {}
        self.tokenizer_info: dict = {}
        self.extra_files: list[dict] = []
        self.engram_token_map_value: list[int] = []

    # ---------------------------------------------------------------- source checks
    def has(self, name: str) -> bool:
        return name in self.where

    def require_source(self, name: str, dtype: str | None = None, shape: list[int] | None = None):
        if name not in self.where:
            raise KeyError(f"checkpoint lacks source tensor {name}")
        return self.where[name]

    # ---------------------------------------------------------------- plan
    def _add_target(self, name: str, dtype: str, gguf_shape: list[int], kind: str, sources: list[str],
                    producer=None, meta: dict | None = None):
        if name in self.target_by_name:
            return self.target_by_name[name]
        t = {"name": name, "type": dtype, "shape": [int(x) for x in gguf_shape], "kind": kind,
             "sources": sources, "producer": producer, "meta": meta or {}}
        t["bytes"] = _payload_bytes(dtype, t["shape"])
        t["offset"] = -1
        self.target_by_name[name] = t
        self.targets.append(t)
        return t

    def _layer_shape(self, rel: str, src: str, present: bool):
        tc = self.tc
        N = int(tc["hidden_size"])
        ql = int(tc["q_lora_rank"])
        H = int(tc["num_attention_heads"])
        D = int(tc["head_dim"])
        IH = int(tc["index_n_heads"])
        ID = int(tc["index_head_dim"])
        ff = int(tc["moe_intermediate_size"])
        E = int(tc["n_routed_experts"])
        if rel == "attn.wq_a.weight":
            return [ql, N]
        if rel == "attn.wq_b.weight":
            return [H * D, ql]
        if rel == "attn.wkv.weight":
            return [D, N]
        if rel == "attn.wo_a.weight":
            return [int(tc["o_groups"]) * int(tc["o_lora_rank"]), (H * D) // int(tc["o_groups"])]
        if rel == "attn.wo_b.weight":
            return [N, int(tc["o_groups"]) * int(tc["o_lora_rank"])]
        if rel == "attn.compressor.wkv.weight":
            return [D, N]
        if rel == "attn.compressor.wgate.weight":
            return [D, N]
        if rel == "attn.compressor.norm.weight":
            return [D]
        if rel == "attn.indexer.wk.weight":
            return [ID, D]
        if rel == "attn.indexer.k_norm.weight":
            return [ID]
        if rel == "attn.indexer.wq_b.weight":
            return [IH * ID, ql]
        if rel == "attn.indexer.weights_proj.weight":
            return [IH, N]
        if rel == "ffn.gate.weight":
            return [E, N]
        if rel == "ffn.gate.bias":
            return [E]
        if rel == "ffn.shared_experts.w1.weight":
            return [ff, N]
        if rel == "ffn.shared_experts.w3.weight":
            return [ff, N]
        if rel == "ffn.shared_experts.w2.weight":
            return [N, ff]
        if rel == "engram.wkv.weight":
            nh = (int(tc["engram_max_ngram_size"]) - 1) * int(tc["engram_n_heads"])
            return [N * int(tc["hc_mult"]) + N, nh * int(tc["engram_head_dim"])]
        if rel == "engram.q_weight":
            return [int(tc["hc_mult"]), N]
        if rel == "engram.k_weight":
            return [int(tc["hc_mult"]), N]
        if rel in ("attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink"):
            return [ql] if rel == "attn.q_norm.weight" else ([D] if rel == "attn.kv_norm.weight" else [H])
        if rel in ("attn_norm.weight", "ffn_norm.weight"):
            return [N]
        if rel.startswith("hc_"):
            hc = int(tc["hc_mult"])
            if rel.endswith("_fn"):
                return [hc * N, (2 + hc) * hc]
            if rel.endswith("_base"):
                return [(2 + hc) * hc]
            return [3]
        raise KeyError(f"no shape rule for {rel}")

    def plan(self):
        tc = self.tc
        if self.config.get("model_type") != "deepseek_v41" and tc.get("model_type") != "deepseek_v41_text":
            raise ValueError("checkpoint config.json is not DeepSeek-V4.1 (model_type deepseek_v41)")
        n_layer = int(tc["num_hidden_layers"])
        if n_layer != 40 and n_layer < 1:
            raise ValueError(f"DeepSeek-V4.1-Flash converter needs positive layers, got {n_layer}")
        if int(tc.get("num_nextn_predict_layers", 0) or 0) != 0:
            # The checkpoint's mtp.0..2 are a separate DSpark drafter, not trunk layers: the trunk pack excludes them.
            pass
        self.n_layer = n_layer
        hidden = int(tc["hidden_size"])
        n_expert = int(tc["n_routed_experts"])
        ff = int(tc["moe_intermediate_size"])
        vocab = int(tc["vocab_size"])
        if hidden % 256 or ff % 128:
            raise ValueError(f"hidden_size {hidden} must be a multiple of 256 and moe_intermediate_size {ff} a multiple of 128")
        self.n_expert = n_expert
        self.hidden = hidden
        self.ff = ff
        self.vocab = vocab

        # Global dense targets
        for src, (dst, kind) in GLOBAL_MAP.items():
            self.require_source(src)
            if src == "embed.weight":
                shape = _gguf_shape([vocab, hidden])
            elif src == "head.weight":
                shape = _gguf_shape([vocab, hidden])
            elif src == "norm.weight":
                shape = [hidden]
            else:
                raise KeyError(src)
            self._add_target(dst, {"bf16": "BF16", "q8": "Q8_0", "f32": "F32"}[kind], shape, kind, [src])

        engram_set = set(int(x) for x in (tc.get("engram_layer_ids") or []))
        for l in range(n_layer):
            p = f"layers.{l}."
            o = f"blk.{l}."
            # Every mapped layer tensor that is present in the index, in a fixed order.
            for rel, (dst, kind, is_fp8) in LAYER_MAP.items():
                src = p + rel
                if self.has(src):
                    if kind == "gate_product":
                        ksrc = p + "engram.k_weight"
                        self.require_source(ksrc)
                        shape = self._layer_shape(rel, src, True)
                        self._add_target(o + dst, "F32", _gguf_shape(shape), kind, [src, ksrc])
                        continue
                    if is_fp8:
                        ssrc = src.removesuffix(".weight") + ".weight_scale"
                        self.require_source(ssrc)
                        sources = [src, ssrc]
                    else:
                        sources = [src]
                    shape = self._layer_shape(rel, src, True)
                    dtype = {"q8": "Q8_0", "f32": "F32", "bf16": "BF16", "f32_fp8": "F32"}[kind]
                    self._add_target(o + dst, dtype, _gguf_shape(shape), kind, sources)
            # Existing compressor/indexer targets when their source is present (the shape rules check them).
            for rel in ("attn.compressor.wgate.weight", "attn.compressor.wkv.weight", "attn.compressor.norm.weight",
                        "attn.indexer.wk.weight", "attn.indexer.k_norm.weight",
                        "attn.indexer.wq_b.weight", "attn.indexer.weights_proj.weight"):
                # already handled by LAYER_MAP above; kept for clarity when extending
                pass
            # Engram gate's k_weight is the companion of q_weight (handled there); unpaired k is an error below.

        # Accessory source tensors that must be consumed by a target
        used_sources = {s for t in self.targets for s in t["sources"]}
        # Fill in shapes from actual expectations without reading unopened shards: validate names now.
        for l in range(n_layer):
            p = f"layers.{l}."
            for rel in LAYER_MAP:
                if rel == "engram.q_weight":
                    if self.has(p + rel) != self.has(p + "engram.k_weight"):
                        raise ValueError(f"layer {l}: engram q_weight and k_weight must both be present")
                if self.has(p + rel):
                    used_sources.add(p + rel)
                    dst, kind, is_fp8 = LAYER_MAP[rel]
                    if is_fp8:
                        ssrc = p + rel.removesuffix(".weight") + ".weight_scale"
                        used_sources.add(ssrc)
            if self.has(p + "engram.k_weight"):
                used_sources.add(p + "engram.k_weight")
        # PLE engram tables
        engram_layers = sorted(engram_set)
        if not engram_layers:
            raise ValueError("config.json: no engram_layer_ids")
        sizes_cfg = [int(x) for x in tc["engram_num_embeddings"]]
        if len(sizes_cfg) != len(engram_layers):
            raise ValueError("engram_num_embeddings length does not match engram_layer_ids")
        self.engram_layers = engram_layers
        for li, l in enumerate(engram_layers):
            w = f"layers.{l}.engram.embed.weight"
            s = f"layers.{l}.engram.embed.scale"
            self.require_source(w)
            self.require_source(s)
            used_sources.update({w, s})
            self.engram_rows_by_layer[l] = sizes_cfg[li]
        # Validate all index entries are accounted for (excluded ones documented)
        unknown = []
        for name in self.where:
            if name in used_sources:
                continue
            if name.startswith(EXCLUDED_PREFIXES):
                continue
            if EXTRACT := EXPERT_RE.match(name):  # noqa: F841
                continue
            if self.where[name] and name.endswith((".weight_scale", ".scale")):
                # a scale already consumed with its weight above, or an intentionally excluded side tensor
                base = name.removesuffix(".weight_scale").removesuffix(".scale")
                if base in used_sources or base + ".weight" in used_sources or name.startswith(EXCLUDED_PREFIXES):
                    continue
            m = re.match(r"^layers\.\d+\.(.+)$", name)
            if m and m.group(1) in EXCLUDED_LAYER_SOURCE:
                continue
            if name in ("embed.weight", "head.weight", "norm.weight"):
                continue
            unknown.append(name)
        if unknown:
            raise ValueError("checkpoint tensors with no native-pack place: " + ", ".join(sorted(unknown)[:12]))
        # Experts plan: all trunk layers route experts (DeepSeek-V4.1 has no dense leading layers).
        self.expert_layers = list(range(n_layer))
        self.blob_bytes = (ff * _row_bytes(self.expert_tier, hidden) * 2 +
                           hidden * _row_bytes(self.expert_tier, ff))
        self.base_blob_bytes = (ff * _row_bytes("MXFP4", hidden) * 2 +
                                hidden * _row_bytes("MXFP4", ff))
        for l in range(n_layer):
            for e in range(n_expert):
                for role in ("w1", "w2", "w3"):
                    for suffix in ("weight_packed", "weight_scale"):
                        name = f"layers.{l}.ffn.experts.{e}.{role}.{suffix}"
                        if name not in self.where:
                            raise KeyError(f"missing MXFP4 expert tensor {name}")
        self.expert_total_bytes = len(self.expert_layers) * n_expert * self.blob_bytes

        # Offsets for the dense portion of tensors.bin, aligned up to 64 bytes.
        offset = 0
        for t in self.targets:
            pad = (-offset) % ALIGN
            offset += pad
            t["offset"] = offset
            offset += t["bytes"]
        pad = (-offset) % ALIGN
        offset += pad
        self.ple_offset = offset
        self.ple_rows = sum(self.engram_rows_by_layer[l] for l in engram_layers)
        self.ple_bytes = self.ple_rows * (ENGRAM_ROW // 32) * 33
        self.tensors_total_bytes = self.ple_offset + self.ple_bytes
        self.dense_total = sum(t["bytes"] for t in self.targets)
        self.ple_written = 0
        self.total_rows_offset: dict[int, int] = {}
        run = 0
        for l in engram_layers:
            self.total_rows_offset[l] = run
            run += self.engram_rows_by_layer[l]
        # Dependency maps from source shard to what must be produced there.
        self.targets_by_shard: dict[str, list[dict]] = {}
        for t in self.targets:
            shards = {self.where[s] for s in t["sources"]}
            if len(shards) != 1:
                raise ValueError(f"{t['name']}: its sources span several shards {sorted(shards)}; this converter expects one")
            self.targets_by_shard.setdefault(next(iter(shards)), []).append(t)
            for s in t["sources"]:
                if s not in self.where:
                    raise KeyError(s)
        self.experts_by_shard: dict[str, list[int]] = {}
        for l in range(n_layer):
            shards = set()
            for e in range(n_expert):
                for role in ("w1", "w2", "w3"):
                    for suffix in ("weight_packed", "weight_scale"):
                        shards.add(self.where[f"layers.{l}.ffn.experts.{e}.{role}.{suffix}"])
            if len(shards) != 1:
                raise ValueError(f"layer {l}'s experts span several shards {sorted(shards)}")
            self.experts_by_shard.setdefault(next(iter(shards)), []).append(l)
        self.engram_by_shard: dict[str, list[int]] = {}
        for l in engram_layers:
            shards = {self.where[f"layers.{l}.engram.embed.weight"], self.where[f"layers.{l}.engram.embed.scale"]}
            if len(shards) != 1:
                raise ValueError(f"layer {l}'s Engram table spans several shards")
            self.engram_by_shard.setdefault(next(iter(shards)), []).append(l)
        self.needed_shards = sorted(set(self.targets_by_shard) | set(self.experts_by_shard) | set(self.engram_by_shard))
        self.plan_metadata()

    def plan_metadata(self):
        tc = self.tc
        n = self.n_layer
        N = self.hidden
        P = f"{ARCH}."
        layers = self.engram_layers
        order = int(tc["engram_max_ngram_size"])
        heads = int(tc["engram_n_heads"])
        vocab_size = int(tc["vocab_size"])
        cvocab_cfg = int(tc["engram_compressed_vocab_size"])
        primes = engram_primes(len(layers), order, heads, int(tc["engram_vocab_size"]))
        for li, lp in enumerate(primes):
            if sum(p for per in lp for p in per) != int(tc["engram_num_embeddings"][li]):
                raise ValueError(f"Engram layer {layers[li]}: prime buckets do not add up to engram_num_embeddings")
        tokens, added = tokenizer_tokens(self.dir, vocab_size)
        token_map, cvocab = engram_token_map(tokens, added)
        if cvocab != cvocab_cfg:
            raise ValueError(f"Engram compressed token map has {cvocab} ids, config says {cvocab_cfg}")
        self.engram_token_map_value = token_map
        sizes = [p for lp in primes for per in lp for p in per]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        rs = tc.get("rope_scaling") or {}
        ratios = [int(x) for x in tc["compress_ratios"]]
        required_ratios = ratios[:n]
        if len(required_ratios) < n:
            raise ValueError("compress_ratios is shorter than num_hidden_layers")
        self.meta_rows = [
            ("general.architecture", "string", ARCH),
            ("general.type", "string", "model"),
            ("general.name", "string", "DeepSeek-V4.1-Flash"),
            ("general.license", "string", "mit"),
            (P + "block_count", "u32", n),
            (P + "context_length", "u32", int(tc["max_position_embeddings"])),
            (P + "embedding_length", "u32", N),
            (P + "attention.head_count", "u32", int(tc["num_attention_heads"])),
            (P + "attention.head_count_kv", "u32", int(tc["num_key_value_heads"])),
            (P + "rope.scaling.type", "string", rs.get("rope_type", rs.get("type", "yarn"))),
            (P + "rope.scaling.factor", "f32", float(rs["factor"])),
            (P + "rope.scaling.original_context_length", "u32", int(rs["original_max_position_embeddings"])),
            (P + "rope.scaling.yarn_beta_fast", "f32", float(rs["beta_fast"])),
            (P + "rope.scaling.yarn_beta_slow", "f32", float(rs["beta_slow"])),
            (P + "rope.freq_base", "f32", float(tc["rope_theta"])),
            (P + "attention.layer_norm_rms_epsilon", "f32", float(tc["rms_norm_eps"])),
            (P + "expert_count", "u32", int(tc["n_routed_experts"])),
            (P + "expert_used_count", "u32", int(tc["num_experts_per_tok"])),
            (P + "expert_gating_func", "u32", 4),
            (P + "attention.key_length", "u32", int(tc["head_dim"])),
            (P + "attention.value_length", "u32", int(tc["head_dim"])),
            (P + "rope.dimension_count", "u32", int(tc["qk_rope_head_dim"])),
            (P + "attention.q_lora_rank", "u32", int(tc["q_lora_rank"])),
            (P + "attention.sliding_window", "u32", int(tc["sliding_window"])),
            (P + "expert_feed_forward_length", "u32", int(tc["moe_intermediate_size"])),
            (P + "expert_shared_count", "u32", int(tc["n_shared_experts"])),
            (P + "expert_weights_scale", "f32", float(tc["routed_scaling_factor"])),
            (P + "expert_weights_norm", "bool", bool(tc["norm_topk_prob"])),
            (P + "swiglu_clamp_exp", "array_f32", [float(tc["swiglu_limit"])] * n),
            (P + "swiglu_clamp_shexp", "array_f32", [float(tc["swiglu_limit"])] * n),
            (P + "attention.indexer.head_count", "u32", int(tc["index_n_heads"])),
            (P + "attention.indexer.key_length", "u32", int(tc["index_head_dim"])),
            (P + "attention.indexer.top_k", "u32", int(tc["index_topk"])),
            (P + "attention.output_group_count", "u32", int(tc["o_groups"])),
            (P + "attention.output_lora_rank", "u32", int(tc["o_lora_rank"])),
            (P + "attention.compress_ratios", "array_i32", ratios),
            (P + "attention.compress_rope_freq_base", "f32", float(tc["compress_rope_theta"])),
            (P + "hyper_connection.count", "u32", int(tc["hc_mult"])),
            (P + "hyper_connection.sinkhorn_iterations", "u32", int(tc["hc_sinkhorn_iters"])),
            (P + "hyper_connection.epsilon", "f32", float(tc["hc_eps"])),
            (P + "embedding_length_out", "u32", N * int(tc["hc_mult"])),
            (P + "attention.kv_source_layers", "array_u32", [int(x) for x in tc["kv_source_layer_ids"]]),
            (P + "attention.indexer.source_layers", "array_u32", [int(x) for x in tc["index_source_layer_ids"]]),
            (P + "hash_layer_count", "u32", int(tc.get("num_hash_layers", 0))),
            (P + "ple.layers", "array_u32", layers),
            (P + "ple.ngram_size", "u32", order),
            (P + "ple.heads_per_ngram", "u32", heads),
            (P + "embedding_length_per_layer_input", "u32", int(tc["engram_head_dim"])),
            (P + "ple.layer_multipliers", "array_u64", engram_multipliers(layers, order, cvocab)),
            (P + "ple.head_offsets", "array_u64", offsets),
            (P + "ple.head_vocab_sizes", "array_u64", sizes),
            (P + "engram.vocab_size", "u32", int(tc["engram_vocab_size"])),
            (P + "engram.pad_token_id", "u32", int(tc["engram_pad_token_id"])),
            (P + "engram.compressed_vocab_size", "u32", cvocab),
            (P + "engram.token_map", "array_i32", token_map),
        ]
        if int(tc.get("candidate_source_layer_id", -1)) >= 0:
            self.meta_rows += [
                (P + "attention.indexer.candidate_source_layer", "i32", int(tc["candidate_source_layer_id"])),
                (P + "attention.indexer.candidate_top_k_blocks", "u32", int(tc["candidate_topk_blocks"])),
                (P + "attention.indexer.candidate_block_size", "u32", int(tc["candidate_block_size"])),
            ]
        for key, kind, cfg_key in (
            ("dspark.block_size", "u32", "dspark_block_size"),
            ("dspark.noise_token_id", "u32", "dspark_noise_token_id"),
            ("dspark.markov_rank", "u32", "dspark_markov_rank"),
            ("dspark.expert_count", "u32", "dspark_n_routed_experts"),
            ("dspark.expert_used_count", "u32", "dspark_num_experts_per_tok"),
        ):
            if cfg_key in tc:
                self.meta_rows.append((P + key, kind, int(tc[cfg_key])))
        if "dspark_target_layer_ids" in tc:
            self.meta_rows.append((P + "dspark.target_layers", "array_u32",
                                   [int(x) for x in tc["dspark_target_layer_ids"]]))
        self.geometry = {
            "hidden_size": N, "num_hidden_layers": n, "vocab_size": int(tc["vocab_size"]),
            "num_attention_heads": int(tc["num_attention_heads"]),
            "num_key_value_heads": int(tc["num_key_value_heads"]),
            "head_dim": int(tc["head_dim"]), "q_lora_rank": int(tc["q_lora_rank"]),
            "o_groups": int(tc["o_groups"]), "o_lora_rank": int(tc["o_lora_rank"]),
            "moe_intermediate_size": int(tc["moe_intermediate_size"]),
            "n_routed_experts": int(tc["n_routed_experts"]),
            "num_experts_per_tok": int(tc["num_experts_per_tok"]),
            "engram_layers": layers, "engram_head_dim": int(tc["engram_head_dim"]),
            "engram_rows": self.ple_rows, "engram_compressed_vocab": cvocab,
        }

    # ---------------------------------------------------------------- dense / engram conversions
    def _write_dense(self, target: dict, sh: Shard, fout):
        name = target["name"]
        kind = target["kind"]
        srcs = target["sources"]
        if kind == "bf16":
            src = srcs[0]
            dt, shp = sh.info(src)
            if dt != "BF16":
                raise ValueError(f"{src}: dtype {dt}, expected BF16")
            data = np.asarray(sh.raw(src)).tobytes()
        elif kind == "f32":
            src = srcs[0]
            arr = sh.float_array(src)
            data = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif kind == "f32_fp8":
            src = srcs[0]
            scale = srcs[1]
            arr = sh.float_array(src, f8_scale=scale)
            data = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif kind == "q8":
            src = srcs[0]
            scale = srcs[1] if len(srcs) > 1 else None
            arr = sh.float_array(src, f8_scale=scale)
            if arr.ndim != 2:
                raise ValueError(f"{src}: Q8_0 target must be a matrix, got {arr.shape}")
            data = A.q8_0_rows(arr).tobytes()
        elif kind == "gate_product":
            q = sh.float_array(srcs[0])
            k = sh.float_array(srcs[1])
            if q.shape != k.shape:
                raise ValueError(f"{name}: engram q {q.shape} and k {k.shape} differ")
            data = np.ascontiguousarray((q.astype(np.float32) * k.astype(np.float32)), dtype=np.float32).tobytes()
        else:
            raise ValueError(f"{name}: unknown conversion kind {kind}")
        if len(data) != target["bytes"]:
            raise RuntimeError(f"{name}: converted {len(data)} bytes, planned {target['bytes']} "
                               f"(shape {target['shape']} type {target['type']})")
        fout.seek(target["offset"])
        fout.write(data)
        self.dense_written += 1

    def _write_engram(self, l: int, sh: Shard, fout):
        wname = f"layers.{l}.engram.embed.weight"
        sname = f"layers.{l}.engram.embed.scale"
        wdt, wsh = sh.info(wname)
        sdt, ssh = sh.info(sname)
        rows = self.engram_rows_by_layer[l]
        if wdt != "F8_E4M3" or wsh != [rows, ENGRAM_ROW]:
            raise ValueError(f"{wname}: {wdt} {wsh}, expected F8_E4M3 [{rows}, {ENGRAM_ROW}]")
        if sdt not in ("F8_E8M0", "U8") or ssh != [rows, ENGRAM_ROW // 32]:
            raise ValueError(f"{sname}: {sdt} {ssh}, expected F8_E8M0 [{rows}, {ENGRAM_ROW // 32}]")
        wa, wb, _, _ = sh.entries[wname]
        sa, sb, _, _ = sh.entries[sname]
        row_off = self.total_rows_offset[l]
        row_bytes = (ENGRAM_ROW // 32) * 33
        chunk = 1 << 18   # 262144 rows: 69 MB of output
        for r0 in range(0, rows, chunk):
            n = min(chunk, rows - r0)
            codes = np.asarray(sh.mm[wa + r0 * ENGRAM_ROW: wa + (r0 + n) * ENGRAM_ROW], dtype=np.uint8).reshape(n, 8, 32)
            scales = np.asarray(sh.mm[sa + r0 * 8: sa + (r0 + n) * 8], dtype=np.uint8).reshape(n, 8)
            out = np.empty((n, 8, 33), dtype=np.uint8)
            out[:, :, 0] = scales
            out[:, :, 1:] = codes
            fout.seek(self.ple_offset + (row_off + r0) * row_bytes)
            fout.write(out.tobytes())
            self.ple_written += n
        print(f"deepseek41-native: wrote Engram table layer {l} ({rows} rows)", flush=True)

    # ---------------------------------------------------------------- experts
    def _write_experts_layer_source(self, l: int, sh: Shard, fout):
        tier = self.expert_tier
        E = self.n_expert
        h, ff = self.hidden, self.ff
        row_base = {
            "gate": _row_bytes(tier, h) * ff,
            "up": _row_bytes(tier, h) * ff,
            "down": _row_bytes(tier, ff) * h,
        }
        assert row_base["gate"] + row_base["up"] + row_base["down"] == self.blob_bytes
        layer_off = l * E * self.blob_bytes
        chunk = 8
        for e0 in range(0, E, chunk):
            n = min(chunk, E - e0)
            gp = np.empty((n * ff, h // 2), dtype=np.uint8)
            gs = np.empty((n * ff, h // 32), dtype=np.uint8)
            up_p = np.empty((n * ff, h // 2), dtype=np.uint8)
            up_s = np.empty((n * ff, h // 32), dtype=np.uint8)
            dp = np.empty((n * h, ff // 2), dtype=np.uint8)
            ds = np.empty((n * h, ff // 32), dtype=np.uint8)
            for j in range(n):
                e = e0 + j
                p = f"layers.{l}.ffn.experts.{e}."
                for role, wk, outp, outs, rows, cols in (
                    ("gate", "w1", gp, gs, ff, h), ("up", "w3", up_p, up_s, ff, h),
                    ("down", "w2", dp, ds, h, ff),
                ):
                    dt, shp = sh.info(p + wk + ".weight_packed")
                    sdt, ssh = sh.info(p + wk + ".weight_scale")
                    if dt != "U8" or sdt != "U8":
                        raise ValueError(f"{p}{wk}: expected U8 packed/scale, got {dt}/{sdt}")
                    if len(shp) != 2 or shp != [rows, cols // 2] or ssh != [rows, cols // 32]:
                        raise ValueError(f"{p}{wk}: packed {shp} scale {ssh} do not fit {rows}x{cols}")
                    outp[j * rows:(j + 1) * rows] = np.asarray(sh.raw(p + wk + ".weight_packed"),
                                                               dtype=np.uint8).reshape(rows, cols // 2)
                    outs[j * rows:(j + 1) * rows] = np.asarray(sh.raw(p + wk + ".weight_scale"),
                                                                dtype=np.uint8).reshape(rows, cols // 32)
            if tier == "MXFP4":
                gate = N.mxfp4_packed_to_blocks(gp, gs)
                up = N.mxfp4_packed_to_blocks(up_p, up_s)
                down = N.mxfp4_packed_to_blocks(dp, ds)
            else:
                qf = autoround4_rows_from_f32 if tier == "INT4" else (N.autoround3_rows if tier == "INT3" else N.autoround2_rows)
                gate = qf(_mxfp4_decode(gp, gs))
                up = qf(_mxfp4_decode(up_p, up_s))
                down = qf(_mxfp4_decode(dp, ds))
            if (gate.nbytes != n * row_base["gate"] or up.nbytes != n * row_base["up"] or
                    down.nbytes != n * row_base["down"]):
                raise RuntimeError(f"layer {l} experts {e0}..{e0 + n - 1}: quantized sizes disagree")
            out = np.empty((n, self.blob_bytes), dtype=np.uint8)
            gbg = row_base["gate"]
            geg = ff * _row_bytes(tier, h)
            dee = h * _row_bytes(tier, ff)
            for j in range(n):
                out[j, :gbg] = gate.reshape(-1)[j * geg:(j + 1) * geg]
                out[j, gbg:2 * gbg] = up.reshape(-1)[j * geg:(j + 1) * geg]
                out[j, 2 * gbg:] = down.reshape(-1)[j * dee:(j + 1) * dee]
            fout.seek(layer_off + e0 * self.blob_bytes)
            fout.write(out.tobytes())
        print(f"deepseek41-native: packed experts layer {l} ({l + 1}/{self.n_layer})", flush=True)

    # ---------------------------------------------------------------- streaming main loop
    def _wait_shard(self, name: str):
        path = self.dir / name
        if not path.is_file():
            if not self.stream:
                raise FileNotFoundError(f"checkpoint shard {path} is missing (use --stream-shards to wait for it)")
            print(f"deepseek41-native: waiting for {name} ...", flush=True)
            while not path.is_file():
                time.sleep(5)
        return path

    def convert_source(self):
        self.plan()
        tensors_part = self.out / "tensors.bin.part"
        experts_part = self.out / "experts.bin.part"
        with open(tensors_part, "wb") as tf, open(experts_part, "wb") as ef:
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(tf.fileno(), 0, self.tensors_total_bytes)
                except OSError:
                    tf.truncate(self.tensors_total_bytes)
            else:
                tf.truncate(self.tensors_total_bytes)
            ef.truncate(self.expert_total_bytes)
            for name in self.needed_shards:
                path = self._wait_shard(name)
                sh = Shard(path)
                try:
                    for t in self.targets_by_shard.get(name, []):
                        self._write_dense(t, sh, tf)
                    for l in self.experts_by_shard.get(name, []):
                        self._write_experts_layer_source(l, sh, ef)
                    for l in self.engram_by_shard.get(name, []):
                        self._write_engram(l, sh, tf)
                finally:
                    sh.close()
                if self.delete_shards:
                    path.unlink(missing_ok=True)
                    print(f"deepseek41-native: removed source shard {name}", flush=True)
        if self.dense_written != len(self.targets):
            raise RuntimeError(f"dense targets written {self.dense_written}/{len(self.targets)}")
        if self.ple_written != self.ple_rows:
            raise RuntimeError(f"Engram rows written {self.ple_written}/{self.ple_rows}")
        if self.hash_files:
            print("deepseek41-native: hashing tensors.bin and experts.bin ...", flush=True)
            self.tensors_sha256 = _sha256(tensors_part)
            self.expert_sha256 = _sha256(experts_part)
        tensors_part.replace(self.out / "tensors.bin")
        experts_part.replace(self.out / "experts.bin")
        self.expert_file_bytes = self.expert_total_bytes
        self.write_layout()
        self.write_tensor_index()
        self.write_meta()
        self.copy_tokenizer()
        self.extra_files = []
        if (self.dir / "LICENSE").is_file():
            shutil.copyfile(self.dir / "LICENSE", self.out / "LICENSE")
            self.extra_files.append({"name": "LICENSE"})
        return self.write_manifest(source=True)

    # ---------------------------------------------------------------- derived tiers from an existing pack
    def convert_from_pack(self, base_dir: pathlib.Path):
        base = pathlib.Path(base_dir)
        man = json.loads((base / "xeway_model.json").read_text(encoding="utf-8"))
        if man.get("format") != FORMAT or man.get("architecture") != ARCH:
            raise ValueError(f"--from-pack {base} is not a {ARCH} {FORMAT} pack")
        if (man.get("experts") or {}).get("format") != "MXFP4":
            raise ValueError(f"--from-pack {base} is not an MXFP4 base pack (format {man.get('experts', {}).get('format')!r})")
        if self.expert_tier == "MXFP4":
            raise ValueError("--from-pack builds a derived tier; use MXFP4 from the source checkpoint")
        self.geometry = dict(man.get("geometry") or {})
        self.n_layer = int(self.geometry["num_hidden_layers"])
        self.n_expert = int(self.geometry["n_routed_experts"])
        self.hidden = int(self.geometry["hidden_size"])
        self.ff = int(self.geometry["moe_intermediate_size"])
        self.vocab = int(self.geometry["vocab_size"])
        self.expert_layers = list(range(self.n_layer))
        self.blob_bytes = (self.ff * _row_bytes(self.expert_tier, self.hidden) * 2 +
                           self.hidden * _row_bytes(self.expert_tier, self.ff))
        self.base_blob_bytes = (self.ff * _row_bytes("MXFP4", self.hidden) * 2 +
                                self.hidden * _row_bytes("MXFP4", self.ff))
        base_experts = base / "experts.bin"
        if not base_experts.is_file():
            raise FileNotFoundError(f"{base_experts} is missing")
        self.expert_total_bytes = self.n_layer * self.n_expert * self.blob_bytes
        self.ple_rows = int((man.get("ple") or {}).get("rows") or 0)
        self.ple_bytes = int((man.get("ple") or {}).get("bytes") or 0)
        self.tensors_total_bytes = int((man.get("tensor_store") or {}).get("bytes") or 0)
        experts_part = self.out / "experts.bin.part"
        with open(experts_part, "wb") as ef:
            if hasattr(os, "posix_fallocate"):
                try:
                    os.posix_fallocate(ef.fileno(), 0, self.expert_total_bytes)
                except OSError:
                    ef.truncate(self.expert_total_bytes)
            else:
                ef.truncate(self.expert_total_bytes)
        base_gate = self.ff * _row_bytes("MXFP4", self.hidden)
        base_up = self.ff * _row_bytes("MXFP4", self.hidden)
        base_down = self.hidden * _row_bytes("MXFP4", self.ff)
        new_gate = self.ff * _row_bytes(self.expert_tier, self.hidden)
        new_up = self.ff * _row_bytes(self.expert_tier, self.hidden)
        new_down = self.hidden * _row_bytes(self.expert_tier, self.ff)
        ctx = {
            "base_file": str(base_experts), "out_file": str(experts_part), "chunk": 8,
            "E": self.n_expert, "ff": self.ff, "hidden": self.hidden,
            "base_blob": self.base_blob_bytes, "base_gate": base_gate, "base_up": base_up, "base_down": base_down,
            "new_blob": self.blob_bytes, "new_gate": new_gate, "new_up": new_up, "new_down": new_down,
            "tier": self.expert_tier,
        }
        tasks = [(l, e0) for l in range(self.n_layer) for e0 in range(0, self.n_expert, 8)]
        import multiprocessing as mp
        workers = max(1, min(16, (os.cpu_count() or 4) - 1))
        chunks_per_layer = len(range(0, self.n_expert, 8))
        done_per_layer = [0] * self.n_layer
        with mp.get_context("fork").Pool(workers, initializer=_derived_worker_init, initargs=(ctx,)) as pool:
            for l, e0 in pool.imap_unordered(_derived_worker_task, tasks, chunksize=1):
                done_per_layer[l] += 1
                if done_per_layer[l] == chunks_per_layer:
                    print(f"deepseek41-native: derived {self.expert_tier} experts layer {l} "
                          f"({sum(1 for x in done_per_layer if x)}/{self.n_layer})", flush=True)
        if self.hash_files:
            print(f"deepseek41-native: hashing derived experts.bin ...", flush=True)
            self.expert_sha256 = _sha256(experts_part)
        experts_part.replace(self.out / "experts.bin")
        self.expert_file_bytes = self.expert_total_bytes
        # Reuse dense/PLE/meta/tokenizer from the base pack via symlinks/copies; no source checkpoint needed.
        for name in ("tensors.bin", "tensors.txt", "model.meta"):
            src = base / name
            if not src.is_file():
                raise FileNotFoundError(f"--from-pack lacks {src}")
            dst = self.out / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            src = src.resolve()
            try:
                os.symlink(src, dst)
            except OSError as e:
                if e.errno not in (errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS, errno.EACCES):
                    raise
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
        tok_src = base / "tokenizer"
        tok_dst = self.out / "tokenizer"
        if tok_src.is_dir():
            if tok_dst.exists():
                shutil.rmtree(tok_dst)
            shutil.copytree(tok_src, tok_dst)
            self.tokenizer_info = {"status": "ready", "dir": "tokenizer",
                                   "files": sorted(p.name for p in tok_dst.iterdir() if p.is_file())}
        else:
            self.tokenizer_info = {"status": "absent"}
        if (base / "LICENSE").is_file():
            shutil.copyfile(base / "LICENSE", self.out / "LICENSE")
        self.write_layout()
        self.geometry = dict(man.get("geometry") or {})
        self.source = dict(man.get("source") or {})
        self.ple_rows = int((man.get("ple") or {}).get("rows") or 0)
        self.ple_bytes = int((man.get("ple") or {}).get("bytes") or 0)
        self.tensors_total_bytes = int((man.get("tensor_store") or {}).get("bytes") or 0)
        self.base_manifest = man
        self.dense_total = int((man.get("dense") or {}).get("pool_bytes") or 0)
        return self.write_manifest(source=False, base=man)

    # ---------------------------------------------------------------- metadata / index / manifest writers
    def write_layout(self):
        _, type_id, _, _ = EXPERT_FORMATS[self.expert_tier]
        n_expert = self.n_expert
        lines = [
            f"# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
            f"(n_expert {n_expert}, expert_embd {self.hidden}, expert_ff {self.ff}, total {self.expert_total_bytes}; "
            f"expert_tier {self.expert_tier}, format={EXPERT_FORMATS[self.expert_tier][0]}={type_id})"
        ]
        for l in range(self.n_layer):
            lines.append(f"{l} {type_id} {type_id} {l * n_expert * self.blob_bytes} {self.blob_bytes}")
        (self.out / "native_experts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_tensor_index(self):
        records = []
        if self.out.joinpath("tensors.txt").is_symlink():
            # from-pack mode: reuse base's index
            return
        for t in self.targets:
            records.append({"name": t["name"], "type": t["type"], "shape": t["shape"],
                            "offset": t["offset"], "bytes": t["bytes"]})
        records.append({"name": "per_layer_token_embd.weight", "type": MXFP8_ROWS,
                        "shape": [ENGRAM_ROW, self.ple_rows], "offset": self.ple_offset, "bytes": self.ple_bytes})
        with open(self.out / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("# xeway native tensor index v1 -- generated by tools/deepseek41_native.py\n")
            f.write(f"# align {ALIGN} file tensors.bin total_bytes {self.tensors_total_bytes} tensors {len(records)}\n")
            f.write("# name type shape offset bytes\n")
            for r in records:
                f.write(f"{r['name']} {r['type']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")
        self.tensor_records = records

    def write_meta(self):
        lines = ["# xeway native model meta v1  --  generated by tools/deepseek41_native.py; do not hand-edit"]
        for key, kind, value in self.meta_rows:
            if kind == "string":
                if "\n" in str(value):
                    raise ValueError(f"{key}: newline in string metadata")
                lines.append(f"{key} string {value}")
            elif kind.startswith("array_"):
                if kind == "array_bool":
                    vals = ",".join("1" if x else "0" for x in value)
                elif kind in ("array_f32", "array_f64"):
                    vals = ",".join(f"{float(x):.9g}" for x in value)
                else:
                    vals = ",".join(str(int(x)) for x in value)
                lines.append(f"{key} {kind} {vals}")
            elif kind == "f32":
                lines.append(f"{key} f32 {float(value):.9g}")
            elif kind == "bool":
                lines.append(f"{key} bool {1 if value else 0}")
            else:
                lines.append(f"{key} {kind} {int(value)}")
        (self.out / "model.meta").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def copy_tokenizer(self):
        tok = self.out / "tokenizer"
        if tok.exists():
            shutil.rmtree(tok)
        if not (self.dir / "tokenizer.json").is_file():
            self.tokenizer_info = {"status": "absent", "note": "checkpoint has no tokenizer.json"}
            return
        import strata_tokenizer as ST
        tk = ST.Tokenizer.from_hf(self.dir / "tokenizer.json")
        # Both joyai-llm and hy_v4 share the DeepSeek-V3 pre-tokenizer patterns; DeepSeek-V4.1 uses joyai-llm.
        tk.pre = "joyai-llm"
        tk.ignore_merges = ST.PRE_TYPES["joyai-llm"][1]
        tpl = None
        if (self.dir / "chat_template.jinja").is_file():
            tpl = (self.dir / "chat_template.jinja").read_text(encoding="utf-8")
        elif (self.dir / "tokenizer_config.json").is_file():
            tc = json.loads((self.dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            if isinstance(tc.get("chat_template"), str):
                tpl = tc["chat_template"]
        A.promote_template_specials(tk, tpl)
        if len(tk.tokens) > self.vocab:
            raise ValueError(f"tokenizer vocab {len(tk.tokens)} exceeds model vocab_size {self.vocab}")
        for i in range(len(tk.tokens), self.vocab):
            name = f"[PAD{i}]"
            tk.tokens.append(name)
            tk.ids[name] = i
            tk.token_types.append(5)
        cfg = self.config if "bos_token_id" in self.config else self.tc
        tk.special_ids = {}
        for key, field in (("bos", "bos_token_id"), ("eos", "eos_token_id"), ("padding", "pad_token_id")):
            v = cfg.get(field)
            if isinstance(v, int) and not isinstance(v, bool):
                tk.special_ids[f"tokenizer.ggml.{key}_token_id"] = v
        ST.write_bpe(tk, tok, tpl)
        files = sorted(p.name for p in tok.iterdir() if p.is_file())
        self.tokenizer_info = {"status": "ready", "dir": "tokenizer", "files": files}

    def write_manifest(self, source: bool, base: dict | None = None):
        man = getattr(self, "base_manifest", None)
        files = []
        paths = [self.out / "model.meta", self.out / "tensors.txt", self.out / "tensors.bin",
                 self.out / "experts.bin", self.out / "native_experts.txt"]
        for p in paths:
            if not p.exists():
                continue
            rec = {"path": p.name, "bytes": p.stat().st_size}
            if self.hash_files:
                if p.name == "tensors.bin" and self.tensors_sha256:
                    rec["sha256"] = self.tensors_sha256
                elif p.name == "experts.bin" and self.expert_sha256:
                    rec["sha256"] = self.expert_sha256
                elif man:
                    # Derived packs reuse the base dense/PLE files unchanged whether they were symlinked,
                    # hardlinked or copied (a filesystem without symlink support gets the copy fallback).
                    for old in man.get("files") or []:
                        if old.get("path") == p.name and old.get("bytes") == rec["bytes"]:
                            if old.get("sha256"):
                                rec["sha256"] = old["sha256"]
                            break
                if p.name != "tensors.bin" or not rec.get("sha256"):
                    if p.name in ("model.meta", "tensors.txt", "native_experts.txt") or (
                            p.name == "experts.bin" and not self.expert_sha256):
                        rec["sha256"] = _sha256(p)
            files.append(rec)
        if (self.out / "LICENSE").is_file():
            rec = {"path": "LICENSE", "bytes": (self.out / "LICENSE").stat().st_size}
            if self.hash_files:
                rec["sha256"] = _sha256(self.out / "LICENSE")
            files.append(rec)
        tok_dir = self.out / "tokenizer"
        if tok_dir.is_dir():
            for p in sorted(tok_dir.iterdir()):
                if p.is_file():
                    rec = {"path": p.relative_to(self.out).as_posix(), "bytes": p.stat().st_size}
                    if self.hash_files:
                        rec["sha256"] = _sha256(p)
                    files.append(rec)
        if source:
            source_rec = {"repository": self.repo, "revision": self.rev, "checkpoint": str(self.dir)}
            geometry = self.geometry
        else:
            source_rec = dict(getattr(self, "source", {}) or {})
            geometry = self.geometry
        tier = self.expert_tier
        _, type_id, _, _ = EXPERT_FORMATS[tier]
        created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {
            "format": FORMAT,
            "version": 1,
            "created": created,
            "architecture": ARCH,
            "source": source_rec,
            "geometry": geometry,
            "quantization": {
                "experts": (f"{tier} ({EXPERT_FORMATS[tier][0]}, type {type_id}): "
                            + ("lossless repack of this checkpoint's own compressed-tensors MXFP4 experts"
                               if tier == "MXFP4" else
                               f"derived by XeWay's native writer from this checkpoint's own MXFP4 experts "
                               f"(dequantized then quantized to {EXPERT_FORMATS[tier][0]})")),
                "dense": "Q8_0 dense projections; F32/BF16 exact small tensors (BF16 where stored BF16); embedding BF16; head Q8_0",
                "engram": "Engram table from this checkpoint's own per-layer tables as MXFP8Rows (E8M0 scale + 32 E4M3 codes per 32 values)",
            },
            "metadata_file": "model.meta",
            "tensor_store": {
                "file": "tensors.bin", "index": "tensors.txt", "format": TENSOR_INDEX_FORMAT,
                "alignment": ALIGN, "tensors": (len(self.targets) + 1) if source else int(
                    (base or man or {}).get("tensor_store", {}).get("tensors") or 0),
                "bytes": self.tensors_total_bytes,
            },
            "dense": {
                "file": "tensors.bin", "index": "tensors.txt", "pool_bytes": int(self.dense_total),
                "tensors": (len(self.targets) + 1) if source else int((base or man or {}).get("dense", {}).get("tensors") or 0),
            },
            "experts": {
                "file": "experts.bin", "layout": "native_experts.txt", "format": tier,
                "engine_format": EXPERT_FORMATS[tier][0], "type_id": type_id,
                "layers": self.n_layer, "experts_per_layer": self.n_expert,
                "bytes": self.expert_file_bytes, "blob_bytes": self.blob_bytes,
            },
            "ple": {
                "tensor": "per_layer_token_embd.weight", "file": "tensors.bin", "format": MXFP8_ROWS,
                "rows": self.ple_rows, "width": ENGRAM_ROW, "bytes": self.ple_bytes, "streamed": True,
            },
            "vision": {"status": "absent",
                       "note": "native DeepSeek-V4.1 vision adapter not wired yet; text pack (vision.*/aligner.*/image_* excluded)"},
            "dspark": {"status": "absent",
                       "note": "DSpark drafter (mtp.0..2) is not included in this text trunk pack"},
            "tokenizer": self.tokenizer_info,
            "files": files,
        }
        payload = sum(f["bytes"] for f in files)
        total = payload
        for _ in range(4):
            manifest["total_bytes"] = total
            text = json.dumps(manifest, indent=2) + "\n"
            actual = payload + len(text.encode("utf-8"))
            if actual == total:
                break
            total = actual
        manifest["total_bytes"] = total
        (self.out / "xeway_model.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest


def build_pack(model_dir: pathlib.Path, out_dir: pathlib.Path, *, hash_files: bool = True,
               expert_tier: str = "MXFP4", repository: str = "", revision: str = "",
               stream_shards: bool = False, delete_shards: bool = False) -> dict:
    w = PackWriter(model_dir, out_dir, hash_files=hash_files, expert_tier=expert_tier,
                   repository=repository, revision=revision, stream_shards=stream_shards,
                   delete_shards=delete_shards)
    return w.convert_source()


def build_derived(base_pack: pathlib.Path, out_dir: pathlib.Path, *, expert_tier: str = "INT4",
                  hash_files: bool = True) -> dict:
    w = PackWriter(None, out_dir, hash_files=hash_files, expert_tier=expert_tier)
    return w.convert_from_pack(base_pack)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, default=None,
                    help="DeepSeek-V4.1-Flash MXFP4 AutoRound safetensors checkpoint directory")
    ap.add_argument("--from-pack", type=pathlib.Path, default=None,
                    help="build a derived INT4/INT3/INT2 expert tier from an existing MXFP4 pack")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="native pack output directory")
    ap.add_argument("--repository", default="intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound")
    ap.add_argument("--revision", default="")
    ap.add_argument("--expert-tier", choices=tuple(EXPERT_FORMATS), default="MXFP4")
    ap.add_argument("--stream-shards", action="store_true",
                    help="wait for source shards to appear in file order as they are downloaded")
    ap.add_argument("--delete-shards", action="store_true",
                    help="unlink each source shard after its needed tensors are in the pack")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 in the manifest")
    args = ap.parse_args()
    if args.from_pack is not None:
        if args.model is not None:
            ap.error("--from-pack and --model are mutually exclusive")
        if args.expert_tier == "MXFP4":
            ap.error("--from-pack needs --expert-tier INT4, INT3 or INT2")
        man = build_derived(args.from_pack, args.out, expert_tier=args.expert_tier, hash_files=not args.no_hash)
    else:
        if args.model is None:
            ap.error("--model is required unless --from-pack is given")
        man = build_pack(args.model, args.out, hash_files=not args.no_hash, expert_tier=args.expert_tier,
                         repository=args.repository, revision=args.revision,
                         stream_shards=args.stream_shards, delete_shards=args.delete_shards)
    print(json.dumps({"format": man["format"], "tier": args.expert_tier,
                      "experts": man["experts"], "tensor_store": man["tensor_store"],
                      "ple": man["ple"], "total_bytes": man["total_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
