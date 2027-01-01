# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build a GGUF-free XeWay Native pack for Hy4.1-Flash from its MXFP4 AutoRound safetensors checkpoint.

The checkpoint (intel-ai/Hy4.1-flash-MXFP4-AutoRound) stores the routed experts as compressed-tensors
MXFP4 (U8 weight_packed + U8 E8M0 weight_scale per 32 values), a few attention projections as MXFP8,
and the rest as BF16/F32.  This converter writes:

  xeway_model.json   pack manifest (source pin, geometry, tensor/expert/PLE inventory, file sizes/hashes)
  model.meta         model.meta with the same keys as the GGUF `hy_v4_flash` metadata (read by the engine)
  tensors.bin/txt    canonical `blk.N.*` dense tensors in GGUF type ids (Q8_0 projections, BF16/F32 small tensors,
                     and the concatenated BF16 Engram table `per_layer_token_embd.weight`)
  experts.bin        native expert blobs [gate | up | down], one blob per (MoE layer, expert)
  native_experts.txt native expert layout for MXFP4 (lossless regroup to kNativeMxfp4) or a derived
                     INT4/INT3/INT2 tier quantized from this checkpoint's own MXFP4 experts
  tokenizer/         engine tokenizer/chat template from the checkpoint's own HF tokenizer files
  vision.bin/txt     native vision store (xeway-native-vision-v1): raw vit.* source tensors from the
                     checkpoint's own vision tower + projector, with hy_v4_flash config metadata

No GGUF weight or metadata shard is written and no other model's weights, quantization or Engram table are used.
"""
from __future__ import annotations

import argparse
import datetime
import errno
import gc
import hashlib
import json
import os
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))
import autoround_qwen4_native as N  # noqa: E402
import autoround_qwen4_pack as A  # noqa: E402

FORMAT = "xeway-native-plain-v1"
TENSOR_INDEX_FORMAT = "xeway-tensor-index-v1"
DFLY_FORMAT = "xeway-dfly-native-v1"
VISION_INDEX_FORMAT = "xeway-native-vision-v1"
DFLY_PREFIX = "model.dfly_layers."
DFLY_TENSOR_PREFIX = "dfly."
ALIGN = 64
ARCH = "hy_v4_flash"
ENGRAM_SEED_STRIDE = 10007

# Hy4.1-Flash vision tower: checkpoint `vit.*` source names -> engine canonical names.
# The engine's read_xeway_vision maps these through hy4_vision_canonical_name().
VISION_PREFIX = "vit."

# Engine native expert format ids (autoround_tiers.hpp / native_mmvq.hpp)
EXPERT_FORMATS = {
    "MXFP4": ("Mxfp4", 0x58530005, 256, 136),
    "INT4": ("AutoRound4", 0x58530006, 128, 66),
    "INT3": ("AutoRound3", 0x58530008, 128, 52),
    "INT2": ("AutoRound2", 0x58530009, 128, 36),
}
MXFP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class HashWriter:
    def __init__(self, f, enabled: bool):
        self.f = f
        self.h = hashlib.sha256() if enabled else None

    def write(self, b):
        if self.h is not None:
            self.h.update(memoryview(b))
        return self.f.write(b)

    def hexdigest(self) -> str | None:
        return self.h.hexdigest() if self.h is not None else None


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
    raise ValueError(f"unsupported native tensor dtype {dtype}")


def _gguf_shape(numpy_shape) -> list[int]:
    return [int(x) for x in reversed(list(numpy_shape))]


def _f32_from_bf16(raw: np.ndarray) -> np.ndarray:
    return A.bf16_to_f32(np.ascontiguousarray(raw))


def _mxfp8_decode(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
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


def _f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 values to contiguous little-endian BF16 bytes."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    # preserve finite rounding; all weights are finite
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
    return np.ascontiguousarray(r).tobytes()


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


def _row_bytes_for(tier: str, cols: int) -> int:
    _, _, block, size = EXPERT_FORMATS[tier]
    if cols <= 0 or cols % block:
        raise ValueError(f"{tier} expert rows need width % {block} == 0, got {cols}")
    return (cols // block) * size


def expert_role_tier(tier: str, block_id: int, role: str, *,
                     moe_blocks: list[int],
                     sparse_moe_blocks: set[int]) -> str:
    """Select per-layer/per-role expert precision for a Hy4.1-Flash native tier.

    - MXFP4: lossless checkpoint MXFP4 across all MoE layers.
    - INT4: uniform AutoRound4 (CLI backwards-compatibility only; Playbook prefers lossless MXFP4).
    - INT3 (mixed, MSE-clipped): 4 boundary MoE layers (first 2 + last 2) and down_proj on interior
      sparse-attention / DFly-target MoE layers stay in lossless MXFP4; remaining roles use MSE-clipped
      AutoRound3.
    - INT2 (mixed, MSE-clipped): 4 boundary MoE layers and down_proj on interior sparse-attention /
      DFly-target MoE layers use MSE-clipped AutoRound3; remaining roles use MSE-clipped AutoRound2.
    """
    if tier == "MXFP4":
        return "MXFP4"
    if tier == "INT4":
        return "INT4"
    boundary = set(moe_blocks[:2] + moe_blocks[-2:]) if len(moe_blocks) >= 6 else set()
    if tier == "INT3":
        if block_id in boundary:
            return "MXFP4"
        if role == "down" and block_id in sparse_moe_blocks:
            return "MXFP4"
        return "INT3"
    if tier == "INT2":
        if block_id in boundary:
            return "INT3"
        if role == "down" and block_id in sparse_moe_blocks:
            return "INT3"
        return "INT2"
    raise ValueError(f"unsupported expert tier {tier!r}")


def _link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    target = src.resolve()
    try:
        os.symlink(target, dst)
    except OSError as e:
        if e.errno not in (errno.EOPNOTSUPP, errno.EPERM, errno.ENOSYS, errno.EACCES):
            raise
        try:
            os.link(target, dst)
        except OSError:
            shutil.copyfile(target, dst)


def _parse_hy4_layer_map(base_dir: pathlib.Path) -> tuple[list[int], set[int]]:
    """Read MoE block indices and sparse-attention MoE block indices from model.meta."""
    meta_path = base_dir / "model.meta"
    n_layer = None
    dense_lead = 1
    idx_flags: list[bool] | None = None
    if meta_path.is_file():
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue
            key, _kind, val = parts
            if key == f"{ARCH}.block_count":
                n_layer = int(val)
            elif key == f"{ARCH}.leading_dense_block_count":
                dense_lead = int(val)
            elif key == f"{ARCH}.attention.indexer.types":
                idx_flags = [x.strip() == "1" for x in val.split(",") if x.strip()]
    if n_layer is None:
        man = json.loads((base_dir / "xeway_model.json").read_text(encoding="utf-8"))
        n_layer = int((man.get("geometry") or {}).get("num_hidden_layers") or 0)
        n_moe = int((man.get("experts") or {}).get("layers") or 0)
        dense_lead = max(0, n_layer - n_moe)
    moe_blocks = list(range(dense_lead, n_layer))
    sparse_moe: set[int] = set()
    if idx_flags is not None and len(idx_flags) >= n_layer:
        sparse_moe = {l for l in moe_blocks if idx_flags[l]}
    return moe_blocks, sparse_moe


def _bf16_raw_to_q8_bytes(raw_u8: np.ndarray, rows: int, cols: int) -> bytes:
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 requires width % 32 == 0, got {cols}")
    f32 = _f32_from_bf16(np.ascontiguousarray(raw_u8, dtype=np.uint8)).reshape(rows, cols)
    return A.q8_0_rows(f32).tobytes()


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


class PlainPackWriter:
    def __init__(self, ckpt: pathlib.Path, out_dir: pathlib.Path, *, hash_files: bool = True,
                 expert_tier: str = "MXFP4", reuse_pack: pathlib.Path | None = None,
                 repository: str = "", revision: str = "",
                 engram_format: str = "Q8_0", embed_format: str = "Q8_0",
                 include_vision: bool = True):
        self.dir = pathlib.Path(ckpt)
        self.out = pathlib.Path(out_dir)
        self.hash_files = hash_files
        if expert_tier not in EXPERT_FORMATS:
            raise ValueError(f"unsupported expert tier {expert_tier!r}")
        if engram_format not in ("Q8_0", "BF16"):
            raise ValueError(f"unsupported engram_format {engram_format!r}")
        if embed_format not in ("Q8_0", "BF16"):
            raise ValueError(f"unsupported embed_format {embed_format!r}")
        self.expert_tier = expert_tier
        self.engram_format = engram_format
        self.embed_format = embed_format
        self.reuse_pack = pathlib.Path(reuse_pack) if reuse_pack else None
        self.repo = repository
        self.rev = revision
        self.src = A.SourceCheckpoint(self.dir)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.tc = self.config.get("text_config", self.config)
        self.out.mkdir(parents=True, exist_ok=True)
        self.targets: list[tuple[str, str, list[int], object]] = []
        self.written: list[dict] = []
        self.meta_rows: list[tuple[str, str, object]] = []
        self.expert_rows: list[dict] = []
        self.expert_format_stats: dict[str, dict[str, int]] = {}
        self.tensor_file_bytes = 0
        self.expert_file_bytes = 0
        self.ple_bytes = 0
        self.ple_rows = 0
        self.table_names: list[str] = []
        self.dense_pool_bytes = 0
        self.tensors_sha256 = None
        self.expert_sha256 = None
        self.dfly_targets: list[tuple[str, str, list[int], object]] = []
        self.dfly_written: list[dict] = []
        self.dfly_file_bytes = 0
        self.dfly_sha256 = None
        self.dfly_meta: dict | None = None
        self.vision_specs: list[dict] = []
        self.vision_meta: dict | None = None
        self.vision_file_bytes = 0
        self.vision_sha256 = None
        self.include_vision = include_vision

    # ---------------------------------------------------------------- source helpers
    def has(self, name: str) -> bool:
        return self.src.has(name)

    def raw(self, name: str) -> np.ndarray:
        return self.src.raw_view(name)

    def dtype_shape(self, name: str):
        return self.src.where[name][1], list(self.src.where[name][2])

    def read_float(self, name: str) -> np.ndarray:
        dt, shape = self.dtype_shape(name)
        raw = np.asarray(self.raw(name))
        if dt == "F32":
            return np.asarray(raw.view("<f4"), dtype=np.float32).reshape(shape).copy()
        if dt == "BF16":
            return _f32_from_bf16(raw).reshape(shape)
        if dt == "F16":
            return np.asarray(raw.view("<f2"), dtype=np.float32).reshape(shape).copy()
        if dt == "F8_E4M3":
            scale_name = name[:-7] + ".weight_scale" if name.endswith(".weight") else ""
            if not scale_name or not self.has(scale_name):
                raise ValueError(f"{name}: F8_E4M3 tensor without its weight_scale")
            sdt, sshape = self.dtype_shape(scale_name)
            if sdt not in ("U8", "F8_E8M0"):
                raise ValueError(f"{scale_name}: unsupported scale dtype {sdt}")
            return _mxfp8_decode(raw.reshape(shape), np.asarray(self.raw(scale_name)).reshape(sshape))
        raise ValueError(f"{name}: unsupported dense dtype {dt}")

    def read_matrix_float(self, base: str) -> np.ndarray:
        wname = base + ".weight"
        if not self.has(wname):
            raise KeyError(f"missing source tensor {wname}")
        dt, shape = self.dtype_shape(wname)
        if len(shape) != 2:
            raise ValueError(f"{wname}: expected a rank-2 matrix, got {shape}")
        raw = np.asarray(self.raw(wname))
        if dt == "BF16":
            return _f32_from_bf16(raw).reshape(shape)
        if dt == "F32":
            return np.asarray(raw.view("<f4"), dtype=np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.asarray(raw.view("<f2"), dtype=np.float32).reshape(shape).copy()
        if dt == "F8_E4M3":
            sname = base + ".weight_scale"
            if not self.has(sname):
                raise KeyError(f"missing source tensor {sname} for the MXFP8 matrix {wname}")
            sdt, sshape = self.dtype_shape(sname)
            if sdt not in ("U8", "F8_E8M0"):
                raise ValueError(f"{sname}: unsupported scale dtype {sdt}")
            return _mxfp8_decode(raw.reshape(shape), np.asarray(self.raw(sname)).reshape(sshape))
        raise ValueError(f"{wname}: unsupported matrix dtype {dt}")

    # ---------------------------------------------------------------- tensor emission
    def add_tensor(self, name: str, dtype: str, gguf_shape: list[int], producer):
        self.targets.append((name, dtype, [int(x) for x in gguf_shape], producer))

    def add_f32(self, name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        self.add_tensor(name, "F32", _gguf_shape(a.shape), lambda a=a: a.tobytes())

    def add_bf16(self, name: str, raw_bytes, numpy_shape: list[int]):
        raw = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
        n = 1
        for d in numpy_shape:
            n *= int(d)
        if raw.size != n * 2:
            raise ValueError(f"{name}: {raw.size} bytes does not fit BF16 {numpy_shape}")
        self.add_tensor(name, "BF16", _gguf_shape(numpy_shape), lambda raw=raw: raw.tobytes())

    def add_q8(self, name, w_f32: np.ndarray):
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError(f"{name}: Q8_0 target must be a matrix")
        q = A.q8_0_rows(w)
        self.add_tensor(name, "Q8_0", [w.shape[1], w.shape[0]], lambda q=q: q.tobytes())

    def add_linear_q8(self, name: str, base: str):
        w = self.read_matrix_float(base)
        self.add_q8(name, w)

    def add_vector_f32(self, name: str, base: str):
        w = self.read_float(base)
        self.add_f32(name, w)

    def add_chunked_tensor(self, name: str, dtype: str, gguf_shape: list[int], chunks, nbytes: int):
        self.targets.append((name, dtype, [int(x) for x in gguf_shape], (chunks, nbytes)))

    # ---------------------------------------------------------------- DFly2.1 drafter (Hy4.1's own MTP/draft head)
    def _dfly_config(self) -> dict:
        """The checkpoint's dfly_* settings: config.json keeps them at the top level, some exports nest them."""
        cfg = {**self.config.get("text_config", {}), **self.config}
        return cfg

    def _add_dfly_f32(self, suffix: str, array_shape=None):
        src = DFLY_PREFIX + suffix
        if not self.has(src):
            raise KeyError(f"missing source tensor {src}")
        w = self.read_float(src)
        if array_shape is not None and list(w.shape) != list(array_shape):
            raise ValueError(f"{src}: shape {list(w.shape)} != expected {list(array_shape)}")
        a = np.ascontiguousarray(w, dtype=np.float32)
        self.dfly_targets.append((DFLY_TENSOR_PREFIX + suffix, "F32", _gguf_shape(a.shape), lambda a=a: a.tobytes()))

    def _read_dfly_matrix(self, suffix: str) -> np.ndarray:
        wname = DFLY_PREFIX + suffix + ".weight"
        pname = DFLY_PREFIX + suffix + ".weight_packed"
        sname = DFLY_PREFIX + suffix + ".weight_scale"
        if self.has(wname):
            return self.read_matrix_float(DFLY_PREFIX + suffix)
        if not self.has(pname) or not self.has(sname):
            raise KeyError(f"missing source matrix {wname} (or {pname} + {sname})")
        pdt, pshape = self.dtype_shape(pname)
        sdt, sshape = self.dtype_shape(sname)
        if pdt != "U8" or sdt != "U8" or len(pshape) != 2 or len(sshape) != 2:
            raise ValueError(f"{pname}: expected packed U8 [rows, cols/2] and U8 scale [rows, cols/32], "
                             f"got {pdt} {pshape} / {sdt} {sshape}")
        packed = np.asarray(self.raw(pname), dtype=np.uint8).reshape(pshape)
        scales = np.asarray(self.raw(sname), dtype=np.uint8).reshape(sshape)
        return _mxfp4_decode(packed, scales)

    def _add_dfly_matrix(self, suffix: str, *, q8: bool = False):
        w = np.ascontiguousarray(self._read_dfly_matrix(suffix), dtype=np.float32)
        if q8:
            q = A.q8_0_rows(w)
            self.dfly_targets.append((DFLY_TENSOR_PREFIX + suffix + ".weight", "Q8_0",
                                      [w.shape[1], w.shape[0]], lambda q=q: q.tobytes()))
        else:
            raw = _f32_to_bf16_bytes(w)
            self.dfly_targets.append((DFLY_TENSOR_PREFIX + suffix + ".weight", "BF16",
                                      [w.shape[1], w.shape[0]], lambda raw=raw: raw))

    def _add_dfly_kv_b(self, layer: int, cfg: dict):
        """Split source kv_b [H*(nope+v), R] into per-head absorbed K [R, H*nope] and V [v, H*R] Q8_0 rows."""
        w = np.ascontiguousarray(self._read_dfly_matrix(f"{layer}.self_attn.kv_b_proj"), dtype=np.float32)
        nope = int(self.tc["qk_nope_head_dim"])
        v_head = int(self.tc["v_head_dim"])
        rank = int(self.tc["kv_lora_rank"])
        lg_rows = int(self.dtype_shape(DFLY_PREFIX + "0.self_attn.linear_gate.weight")[1][0])
        H = lg_rows // v_head
        if w.shape != (H * (nope + v_head), rank):
            raise ValueError(f"DFly layer {layer} kv_b_proj shape {w.shape}, expected {(H * (nope + v_head), rank)}")
        kv = w.reshape(H, nope + v_head, rank)
        # absorbed Q: per head, W_key is source [nope][rank]; engine heads kernel expects output rows=rank, input=nope
        k_rows = np.ascontiguousarray(kv[:, :nope, :].transpose(0, 2, 1)).reshape(H * rank, nope)
        kq = A.q8_0_rows(k_rows)
        self.dfly_targets.append((DFLY_TENSOR_PREFIX + f"{layer}.self_attn.k_b.weight", "Q8_0",
                                  [nope, rank, H], lambda kq=kq: kq.tobytes()))
        # value expansion: per head, source value rows [v_head][rank]; engine expects output rows=v_head, input=rank
        v_rows = np.ascontiguousarray(kv[:, nope:, :]).reshape(H * v_head, rank)
        vq = A.q8_0_rows(v_rows)
        self.dfly_targets.append((DFLY_TENSOR_PREFIX + f"{layer}.self_attn.v_b.weight", "Q8_0",
                                  [rank, v_head, H], lambda vq=vq: vq.tobytes()))

    def plan_dfly(self):
        cfg = self._dfly_config()
        layers = int(cfg.get("dfly_num_hidden_layers") or 0)
        if layers <= 0:
            self.dfly_meta = None
            return
        if not self.has(DFLY_PREFIX + "0.input_layernorm.weight"):
            raise KeyError(f"config.json declares {layers} DFly layers but the checkpoint has no {DFLY_PREFIX}* tensors")
        mask_id = int(cfg["dfly_mask_token_id"])
        target_kv = [int(x) for x in cfg["dfly_target_kv_layers"]]
        target_idx = [int(x) for x in cfg["dfly_target_index_layer"]]
        if len(target_kv) != layers or len(target_idx) != layers:
            raise ValueError(f"DFly target_kv_layers {target_kv} / target_index_layer {target_idx} do not match {layers} layers")
        fusion = str(cfg.get("dfly_mtp_fusion") or "slot0")
        block_size = int(cfg.get("dfly_block_size") or 0)
        has_own_head = bool(cfg.get("dfly_has_own_lm_head"))
        if fusion != "fuse012" or not bool(cfg.get("dfly_enable_logit_correction")):
            raise ValueError(f"unsupported Hy4.1 DFly drafter config: fusion={fusion}, "
                             f"logit_correction={cfg.get('dfly_enable_logit_correction')}")
        for i in range(layers):
            p = f"{i}."
            for v in ("input_layernorm.weight", "post_attention_layernorm.weight",
                      "self_attn.q_a_layernorm.weight", "self_attn.kv_a_layernorm.weight",
                      "self_attn.post_proj_norm.weight", "self_attn.learnable_sink_param"):
                self._add_dfly_f32(p + v)
            for m in ("self_attn.q_a_proj", "self_attn.q_b_proj",
                      "self_attn.kv_a_proj_with_mqa", "self_attn.o_proj",
                      "self_attn.linear_gate", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                self._add_dfly_matrix(p + m, q8=False)
            self._add_dfly_kv_b(i, cfg)
        for v in ("final_norm.weight", "mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
                  "mtp_fusion.gate", "mtp_fusion.gate1", "mtp_fusion.gate2",
                  "confidence_head.proj.weight", "confidence_head.proj.bias",
                  "logit_correction.hidden_norm.weight", "logit_correction.embed_norm.weight",
                  "logit_correction.slot_scale"):
            self._add_dfly_f32(v)
        self._add_dfly_matrix("mtp_fusion.eh_proj", q8=False)
        self._add_dfly_matrix("logit_correction.gate_proj", q8=False)
        self._add_dfly_matrix("logit_correction.up_proj", q8=False)
        self._add_dfly_matrix("logit_correction.down_proj", q8=False)
        self._add_dfly_matrix("logit_correction.out_proj", q8=False)
        if has_own_head:
            self._add_dfly_matrix("lm_head", q8=True)
        self.dfly_meta = {
            "kind": "dfly2.1",
            "format": DFLY_FORMAT,
            "dir": "dfly",
            "status": "ready",
            "layers": layers,
            "block_size": block_size,
            "max_drafts": max(0, block_size - 1),
            "mask_token_id": mask_id,
            "target_kv_layers": target_kv,
            "target_index_layers": target_idx,
            "target_index_topk": int(cfg.get("dfly_target_index_topk") or 2048),
            "context_local_window": int(cfg.get("dfly_context_local_window") or 0),
            "mtp_fusion": fusion,
            "use_mtp_fuse012": bool(cfg.get("dfly_use_mtp_fuse012")),
            "enable_logit_correction": bool(cfg.get("dfly_enable_logit_correction")),
            "logit_correction_rank": int(cfg.get("dfly_logit_correction_rank") or 0),
            "logit_correction_intermediate_size": int(cfg.get("dfly_logit_correction_intermediate_size") or 0),
            "logit_correction_num_slots": int(cfg.get("dfly_logit_correction_num_slots") or 0),
            "enable_confidence_head": bool(cfg.get("dfly_enable_confidence_head")),
            "confidence_head_with_lc": bool(cfg.get("dfly_confidence_head_with_lc")),
            "has_own_lm_head": has_own_head,
            "lm_head": "dfly.lm_head.weight" if has_own_head else "shared",
            "rms_norm_eps": float(cfg.get("dfly_rms_norm_eps") or 1e-5),
            "quantization": "F32 vectors; BF16 drafter projections (MXFP8/MXFP4/BF16 decoded then rounded to BF16); "
                            "Q8_0 per-head k_b/v_b and drafter lm_head",
            "rope_base": 10000000.0,
            "note": "Hy4.1 DFly2.1 drafter from this checkpoint's own model.dfly_layers.* tensors.",
        }

    def write_dfly(self):
        if self.dfly_meta is None:
            return None
        d = self.out / "dfly"
        d.mkdir(parents=True, exist_ok=True)
        path = d / "tensors.bin"
        tmp = path.with_suffix(".bin.part")
        records = []
        offset = 0
        with open(tmp, "wb") as raw_f:
            wf = HashWriter(raw_f, self.hash_files)
            for name, dtype, shape, prod in self.dfly_targets:
                want = _payload_bytes(dtype, shape)
                pad = (-offset) % ALIGN
                if pad:
                    wf.write(b"\0" * pad)
                    offset += pad
                start = offset
                data = prod()
                if len(data) != want:
                    raise RuntimeError(f"{name}: wrote {len(data)} bytes, expected {want}")
                wf.write(data)
                offset += want
                records.append({"name": name, "type": dtype, "shape": shape, "offset": start, "bytes": want})
            if offset % ALIGN:
                wf.write(b"\0" * ((-offset) % ALIGN))
                offset += (-offset) % ALIGN
            self.dfly_file_bytes = raw_f.tell()
            self.dfly_sha256 = wf.hexdigest()
        tmp.replace(path)
        with open(d / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("# xeway native tensor index v1 -- Hy4.1 DFly2.1 drafter -- generated by tools/hy41flash_native.py\n")
            f.write(f"# align {ALIGN} file tensors.bin total_bytes {self.dfly_file_bytes} tensors {len(records)}\n")
            f.write("# name type shape offset bytes\n")
            for r in records:
                f.write(f"{r['name']} {r['type']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")
        m = self.dfly_meta
        cfg_lines = [
            f"layers {m['layers']}",
            f"block_size {m['block_size']}",
            f"max_drafts {m['max_drafts']}",
            f"mask_token_id {m['mask_token_id']}",
            f"target_kv_layers {','.join(str(x) for x in m['target_kv_layers'])}",
            f"target_index_layers {','.join(str(x) for x in m['target_index_layers'])}",
            f"target_index_topk {m['target_index_topk']}",
            f"logit_correction_rank {m['logit_correction_rank']}",
            f"logit_correction_intermediate_size {m['logit_correction_intermediate_size']}",
            f"logit_correction_num_slots {m['logit_correction_num_slots']}",
            f"rms_norm_eps {m['rms_norm_eps']:.9g}",
            f"rope_base {m['rope_base']:.9g}",
            f"has_own_lm_head {1 if m['has_own_lm_head'] else 0}",
        ]
        (d / "config.txt").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        self.dfly_written = records
        meta = dict(self.dfly_meta)
        meta["tensor_store"] = {
            "file": "dfly/tensors.bin", "index": "dfly/tensors.txt", "format": TENSOR_INDEX_FORMAT,
            "alignment": ALIGN, "tensors": len(records), "bytes": self.dfly_file_bytes,
        }
        self.dfly_meta = meta
        return meta

    # ---------------------------------------------------------------- Hy4.1 vision tower (vit.*)
    def plan_vision(self) -> bool:
        """Collect the checkpoint's vit.* vision tensors for the native vision store.

        Returns True when the checkpoint has a vision tower.  The source tensor names are kept as-is;
        the engine's read_xeway_vision maps them through hy4_vision_canonical_name() and build_hy4_vit()
        applies the projector conv permutation, exactly as the GGUF mmproj loader does.
        """
        self.vision_specs: list[dict] = []
        self.vision_meta: dict | None = None
        vc = self.config.get("vision_config")
        if not isinstance(vc, dict) or not vc:
            return False
        if not self.has("vit.embeddings.patch_embedding.weight"):
            return False
        layers = int(vc["num_hidden_layers"])
        hidden = int(vc["hidden_size"])
        ffn = int(vc["intermediate_size"])
        heads = int(vc["num_attention_heads"])
        out_dim = int(vc.get("out_hidden_size") or vc.get("text_hidden_size") or 0)
        patch = int(vc["patch_size"])
        merge = int(vc.get("spatial_merge_size") or 2)
        eps = float(vc.get("rms_norm_eps") or 1e-5)
        rope_theta = float(vc.get("rope_2d_theta") or 10000.0)
        max_image = int(vc.get("max_image_size") or vc.get("resize_resolution") or 0)
        if layers <= 0 or hidden <= 0 or ffn <= 0 or heads <= 0 or out_dim <= 0 or patch <= 0 or merge <= 1:
            raise ValueError("vision_config has invalid geometry")
        if hidden % heads != 0:
            raise ValueError(f"vision hidden_size {hidden} not divisible by heads {heads}")

        specs: list[dict] = []

        def add(src: str):
            if not self.has(src):
                raise KeyError(f"missing vision tensor {src}")
            dt, shape = self.dtype_shape(src)
            specs.append({"name": src, "dtype": dt, "shape": list(shape), "source": src})

        # Patch + position embeddings
        add("vit.embeddings.patch_embedding.weight")
        add("vit.embeddings.patch_embedding.bias")
        add("vit.embeddings.position_embedding.weight")
        # 27 ViT layers: LayerNorm (weight+bias), Q/K/V/O projections (weight+bias), MLP (weight+bias)
        for i in range(layers):
            p = f"vit.layers.{i}."
            for suffix in ("input_layernorm.weight", "input_layernorm.bias",
                           "post_attention_layernorm.weight", "post_attention_layernorm.bias",
                           "self_attn.q_proj.weight", "self_attn.q_proj.bias",
                           "self_attn.k_proj.weight", "self_attn.k_proj.bias",
                           "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                           "self_attn.o_proj.weight", "self_attn.o_proj.bias",
                           "mlp.dense_h_to_4h.weight", "mlp.dense_h_to_4h.bias",
                           "mlp.dense_4h_to_h.weight", "mlp.dense_4h_to_h.bias"):
                add(p + suffix)
        # Projector: RMSNorm pre-norm (no bias), 2x2 stride-2 conv, 1x1 conv, image_newline
        add("vit.perceive.norm.weight")
        add("vit.perceive.proj.0.weight")
        add("vit.perceive.proj.0.bias")
        add("vit.perceive.proj.2.weight")
        add("vit.perceive.proj.2.bias")
        add("vit.perceive.image_newline")

        # Validate critical shapes
        pdt, pshape = self.dtype_shape("vit.embeddings.patch_embedding.weight")
        pk = 3 * patch * patch
        pshape_int = [int(x) for x in pshape]
        if pshape_int != [hidden, pk] and pshape_int != [hidden, 3, patch, patch]:
            raise ValueError(
                f"vit patch_embedding.weight is {pshape}, expected [{hidden}, {pk}] or [{hidden}, 3, {patch}, {patch}]"
            )
        pos_dt, pos_shape = self.dtype_shape("vit.embeddings.position_embedding.weight")
        if len(pos_shape) != 2 or int(pos_shape[1]) != hidden:
            raise ValueError(f"vit position_embedding.weight is {pos_shape}, expected [grid*grid, {hidden}]")
        pos_rows = int(pos_shape[0])
        grid = int(round(pos_rows ** 0.5))
        pos_skip_rows = 0
        if grid * grid != pos_rows:
            grid = int(round((pos_rows - 1) ** 0.5))
            if grid * grid == pos_rows - 1:
                pos_skip_rows = 1
            else:
                raise ValueError(f"vit position_embedding rows {pos_rows} is not a perfect square (or square + 1)")
        if pos_skip_rows:
            elem_bytes = {"BF16": 2, "F16": 2, "F32": 4}.get(pos_dt)
            if elem_bytes is None:
                raise ValueError(f"unsupported position_embedding dtype {pos_dt}")
            for sp in specs:
                if sp["name"] == "vit.embeddings.position_embedding.weight":
                    sp["shape"] = [grid * grid, hidden]
                    sp["skip_bytes"] = pos_skip_rows * hidden * elem_bytes
                    break
        nl_dt, nl_shape = self.dtype_shape("vit.perceive.image_newline")
        if int(nl_shape[0]) != out_dim:
            raise ValueError(f"vit.perceive.image_newline is {nl_shape}, expected [{out_dim}]")

        self.vision_specs = specs
        self.vision_meta = {
            "projector_type": "hy_v4_flash",
            "block_count": str(layers),
            "embedding_length": str(hidden),
            "feed_forward_length": str(ffn),
            "projection_dim": str(out_dim),
            "attention.head_count": str(heads),
            "attention.layer_norm_epsilon": repr(eps),
            "patch_size": str(patch),
            "spatial_merge_size": str(merge),
            "image_longest_edge": str(max_image),
            "rope.freq_base": repr(rope_theta),
            "position_grid": str(grid),
        }
        return True

    def write_vision(self) -> dict:
        """Write vision.bin + vision.txt (xeway-native-vision-v1) from the planned vit.* specs."""
        if not self.vision_specs or self.vision_meta is None:
            return {"status": "absent", "note": "checkpoint has no vit.* vision tower"}
        voff = 0
        for v in self.vision_specs:
            _, _, _, o0, o1 = self.src.where[v["source"]]
            skip = int(v.get("skip_bytes") or 0)
            v["nbytes"] = (o1 - o0) - skip
            voff = (voff + ALIGN - 1) // ALIGN * ALIGN
            v["offset"] = voff
            voff += v["nbytes"]
        vision_total = (voff + ALIGN - 1) // ALIGN * ALIGN
        vpath = self.out / "vision.bin"
        tmp = vpath.with_suffix(".bin.part")
        offset = 0
        with open(tmp, "wb") as raw_f:
            wf = HashWriter(raw_f, self.hash_files)
            for v in self.vision_specs:
                pad = (-offset) % ALIGN
                if pad:
                    wf.write(b"\0" * pad)
                    offset += pad
                skip = int(v.get("skip_bytes") or 0)
                data = self.src.raw_view(v["source"])[skip:]
                if len(data) != v["nbytes"]:
                    raise RuntimeError(f"{v['name']}: read {len(data)} bytes, expected {v['nbytes']}")
                wf.write(data)
                offset += v["nbytes"]
            if offset % ALIGN:
                wf.write(b"\0" * ((-offset) % ALIGN))
                offset += (-offset) % ALIGN
            self.vision_file_bytes = raw_f.tell()
            self.vision_sha256 = wf.hexdigest()
        tmp.replace(vpath)
        with open(self.out / "vision.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("# xeway native vision source index v1 -- generated by tools/hy41flash_native.py\n")
            for key in sorted(self.vision_meta):
                f.write(f"# meta {key} {self.vision_meta[key]}\n")
            f.write(f"# align {ALIGN} file vision.bin total_bytes {self.vision_file_bytes} tensors {len(self.vision_specs)}\n")
            f.write("# name dtype shape offset bytes\n")
            for v in self.vision_specs:
                f.write(f"{v['name']} {v['dtype']} {','.join(str(x) for x in v['shape'])} "
                        f"{v['offset']} {v['nbytes']}\n")
        return {
            "status": "ready",
            "format": VISION_INDEX_FORMAT,
            "projector_type": "hy_v4_flash",
            "source": "raw-source",
            "file": "vision.bin",
            "index": "vision.txt",
            "tensors": len(self.vision_specs),
            "bytes": self.vision_file_bytes,
            "blocks": int(self.vision_meta["block_count"]),
            "projection_dim": int(self.vision_meta["projection_dim"]),
            "image_longest_edge": int(self.vision_meta["image_longest_edge"]),
            "image_token_id": int(self.config.get("image_token_id") or 0),
            "image_start_token_id": int(self.config.get("image_start_token_id") or 0),
            "image_end_token_id": int(self.config.get("image_end_token_id") or 0),
            "image_newline_token_id": int(self.config.get("image_newline_token_id") or 0),
            "video_token_id": int(self.config.get("video_token_id") or 0),
            "video_start_token_id": int(self.config.get("video_start_token_id") or 0),
            "video_end_token_id": int(self.config.get("video_end_token_id") or 0),
        }

    # ---------------------------------------------------------------- Hy4 plan
    def plan_hy4(self):
        tc = self.tc
        if self.config.get("model_type") != "hy_v4_flash" and tc.get("model_type") != "hy_v4_flash":
            raise ValueError("checkpoint config.json is not model_type hy_v4_flash")
        n_layer = int(tc["num_hidden_layers"])
        if n_layer < 2:
            raise ValueError(f"Hy4.1-Flash converter needs at least two layers, got {n_layer}")
        if int(tc.get("num_nextn_predict_layers", 0) or 0) != 0:
            raise ValueError("Hy4.1-Flash converter expects no embedded MTP layers")
        hidden = int(tc["hidden_size"])
        n_head = int(tc["num_attention_heads"])
        n_head_swa = int(tc["swa_num_attention_heads"])
        layer_types = tc["layer_types"][:n_layer]
        if len(layer_types) != n_layer:
            raise ValueError("layer_types length mismatch")
        swa = [t == "sliding_attention" for t in layer_types]
        idx = [t in ("deepseek_sparse_attention", "sparse_attention") for t in layer_types]
        if not any(swa) or not any(idx) or any(swa[l] and idx[l] for l in range(n_layer)):
            raise ValueError("Hy4.1-Flash layer_types must mix sparse and sliding layers")
        mlp_types = tc.get("mlp_layer_types") or []
        dense_lead = int(tc.get("first_k_dense_replace", 0))
        if dense_lead != 1:
            raise ValueError(f"Hy4.1-Flash converter expects first_k_dense_replace 1, got {dense_lead}")
        if any(t == "dense" for t in mlp_types[dense_lead:]):
            raise ValueError("Hy4.1-Flash dense layers must be a contiguous leading block")

        vocab = int(self.config.get("vocab_size") or self.dtype_shape("model.embed_tokens.weight")[1][0])
        n_expert = int(tc["n_routed_experts"])
        n_used = int(tc["num_experts_per_tok"])
        ff_exp = int(tc["moe_intermediate_size"])
        ff_dense = int(tc["intermediate_size"])
        latent = int(tc["routed_expert_hidden_size"])
        shared = int(tc.get("n_shared_experts", 1))
        ql = int(tc["q_lora_rank"])
        kvl = int(tc["kv_lora_rank"])
        qk_nope = int(tc["qk_nope_head_dim"])
        qk_rope = int(tc["qk_rope_head_dim"])
        v_head = int(tc["v_head_dim"])
        idx_heads = int(tc["compressed_indexer_num_attention_heads"])
        idx_dim = int(tc["compressed_indexer_head_dim"])
        idx_topk = int(tc["index_topk"])
        kpool = int(tc["compressed_indexer_compress_ratio"])
        win = int(tc["sliding_window"])
        rope = tc["rope_parameters"]
        sparse_rope = rope.get("deepseek_sparse_attention") or rope.get("sparse_attention")
        window_rope = rope["sliding_attention"]
        if sparse_rope is None or window_rope is None:
            raise ValueError("config rope_parameters lacks sparse/sliding entries")
        sections = list(sparse_rope["mrope_section"])
        if window_rope.get("mrope_section") != sections or len(sections) != 3 or 2 * sum(sections) != qk_rope:
            raise ValueError("Hy4.1-Flash expects one valid mrope_section for both layer types")
        hc = int(tc["hc_mult"])
        if hc != 4:
            raise ValueError(f"Hy4.1-Flash expects hc_mult 4, got {hc}")

        emb_dt, emb_shape = self.dtype_shape("model.embed_tokens.weight")
        if emb_dt != "BF16" or emb_shape != [vocab, hidden]:
            raise ValueError(f"model.embed_tokens.weight is {emb_dt} {emb_shape}, expected BF16 [{vocab}, {hidden}]")
        if self.embed_format == "Q8_0":
            if hidden % 32 != 0:
                raise ValueError(f"Q8_0 token_embd.weight needs hidden % 32 == 0, got {hidden}")
            emb_q8_bytes = vocab * (hidden // 32) * 34

            def emb_chunks():
                raw = self.raw("model.embed_tokens.weight")
                row_bytes = hidden * 2
                step = 8192
                for r0 in range(0, vocab, step):
                    r1 = min(vocab, r0 + step)
                    yield _bf16_raw_to_q8_bytes(raw[r0 * row_bytes:r1 * row_bytes], r1 - r0, hidden)

            self.add_chunked_tensor("token_embd.weight", "Q8_0", [hidden, vocab], emb_chunks, emb_q8_bytes)
        else:
            self.add_bf16("token_embd.weight", self.raw("model.embed_tokens.weight"), [vocab, hidden])
        self.add_q8("output.weight", self.read_matrix_float("lm_head"))
        self.add_vector_f32("output_norm.weight", "model.norm.weight")
        self.add_f32("output_hc_fn.weight", self.read_float("model.hc_head.hc_head_fn"))
        self.add_f32("output_hc_base.weight", self.read_float("model.hc_head.hc_head_base"))
        self.add_f32("output_hc_scale.weight", self.read_float("model.hc_head.hc_head_scale"))

        engram_layers = sorted(int(x) for x in (tc.get("engram_layer_ids") or []))
        engram0 = [x - 1 for x in engram_layers]
        if not engram0:
            raise ValueError("Hy4.1-Flash checkpoint has no Engram layers")
        engram_set = set(engram0)
        n_gram = int(tc["engram_max_ngram_size"])
        n_head_ng = int(tc["engram_n_head_per_ngram"])
        n_hash_cols = (n_gram - 1) * n_head_ng
        for l in range(n_layer):
            p = f"model.layers.{l}."
            o = f"blk.{l}."
            self.add_vector_f32(o + "attn_norm.weight", p + "input_layernorm.weight")
            self.add_vector_f32(o + "ffn_norm.weight", p + "post_attention_layernorm.weight")
            self.add_vector_f32(o + "post_attention_norm.weight", p + "self_attn.post_proj_norm.weight")
            ff_post = p + ("mlp.post_fc2_norm.weight" if l < dense_lead else "mlp.combine_output_norm.weight")
            self.add_vector_f32(o + "post_ffw_norm.weight", ff_post)
            self.add_f32(o + "hc_attn_fn.weight", self.read_float(p + "hc_attn_layer.hc_pre.hc_fn"))
            self.add_f32(o + "hc_attn_base.weight", self.read_float(p + "hc_attn_layer.hc_pre.hc_base"))
            self.add_f32(o + "hc_attn_scale.weight", self.read_float(p + "hc_attn_layer.hc_pre.hc_scale"))
            self.add_f32(o + "hc_ffn_fn.weight", self.read_float(p + "hc_mlp_layer.hc_pre.hc_fn"))
            self.add_f32(o + "hc_ffn_base.weight", self.read_float(p + "hc_mlp_layer.hc_pre.hc_base"))
            self.add_f32(o + "hc_ffn_scale.weight", self.read_float(p + "hc_mlp_layer.hc_pre.hc_scale"))
            self.add_linear_q8(o + "attn_q_a.weight", p + "self_attn.q_a_proj")
            self.add_linear_q8(o + "attn_q_b.weight", p + "self_attn.q_b_proj")
            self.add_linear_q8(o + "attn_kv_a_mqa.weight", p + "self_attn.kv_a_proj_with_mqa")
            h = n_head_swa if swa[l] else n_head
            kvd = self.read_matrix_float(p + "self_attn.kv_b_proj")
            if kvd.shape != (h * (qk_nope + v_head), kvl):
                raise ValueError(f"layer {l} kv_b_proj is {kvd.shape}, expected {(h * (qk_nope + v_head), kvl)}")
            kv = kvd.reshape(h, qk_nope + v_head, kvl)
            k_b = np.ascontiguousarray(kv[:, :qk_nope, :].transpose(0, 2, 1))
            v_b = np.ascontiguousarray(kv[:, qk_nope:, :])
            kq = A.q8_0_rows(k_b.reshape(h * kvl, qk_nope))
            vq = A.q8_0_rows(v_b.reshape(h * v_head, kvl))
            self.add_tensor(o + "attn_k_b.weight", "Q8_0", [qk_nope, kvl, h], lambda kq=kq: kq.tobytes())
            self.add_tensor(o + "attn_v_b.weight", "Q8_0", [kvl, v_head, h], lambda vq=vq: vq.tobytes())
            self.add_linear_q8(o + "attn_output.weight", p + "self_attn.o_proj")
            self.add_linear_q8(o + "attn_gate.weight", p + "self_attn.linear_gate")
            self.add_vector_f32(o + "attn_q_a_norm.weight", p + "self_attn.q_a_layernorm.weight")
            self.add_vector_f32(o + "attn_kv_a_norm.weight", p + "self_attn.kv_a_layernorm.weight")
            self.add_vector_f32(o + "attn_sinks.weight", p + "self_attn.learnable_sink_param")
            if idx[l]:
                ci = p + "self_attn.compressed_indexer."
                self.add_vector_f32(o + "indexer.attn_k.weight", ci + "token_key_projection.weight")
                self.add_vector_f32(o + "indexer.attn_q_b.weight", ci + "query_projection.weight")
                self.add_vector_f32(o + "indexer_compressor_value.weight", ci + "key_value_projection.weight")
                self.add_vector_f32(o + "indexer_compressor_gate.weight", ci + "key_gate_projection.weight")
                self.add_vector_f32(o + "indexer.k_norm.weight", ci + "token_key_norm.weight")
                self.add_vector_f32(o + "indexer.proj.weight", ci + "head_weight_projection.weight")
                self.add_vector_f32(o + "indexer_compressor_ape.weight", ci + "intra_group_ape")
                self.add_vector_f32(o + "indexer_compressor_norm.weight", ci + "key_norm.weight")
            if l in engram_set:
                e = p + "engram_layer."
                kv_parts = [e + f"key_projs.{c}.weight" for c in range(hc)] + [e + "value_proj.weight"]
                kv = np.concatenate([self.read_matrix_float(n[:-7]) for n in kv_parts], axis=0)
                self.add_q8(o + "engram_kv.weight", kv)
                kb = np.stack([self.read_float(n) for n in
                               [e + f"key_projs.{c}.bias" for c in range(hc)] + [e + "value_proj.bias"]], axis=0)
                self.add_f32(o + "engram_kv_b.weight", kb)
                gate = np.stack([self.read_float(e + f"norm_key.{c}.weight") *
                                 self.read_float(e + f"norm_query.{c}.weight") for c in range(hc)], axis=0)
                self.add_f32(o + "engram_gate.weight", gate)
                norms = np.stack([self.read_float(e + f"lookup_per_head_norms.{c}.weight")
                                  for c in range(n_hash_cols)], axis=0)
                if norms.shape[0] != n_hash_cols or norms.shape[1] != int(tc["engram_n_embed_per_ngram"]) // int(tc["engram_n_head_per_ngram"]):
                    raise ValueError(f"layer {l} Engram lookup norms have shape {norms.shape}")
                self.add_f32(o + "engram_lookup_norm.weight", norms)
                scales = np.stack([self.read_float(e + f"unified_per_hc_scales.{c}") for c in range(hc)], axis=0)
                self.add_f32(o + "engram_hc_scale.weight", scales)
                self.add_vector_f32(o + "engram_pre_gamma.weight", e + "unified_pre_gamma")
            if l < dense_lead:
                self.add_linear_q8(o + "ffn_gate.weight", p + "mlp.gate_proj")
                self.add_linear_q8(o + "ffn_up.weight", p + "mlp.up_proj")
                self.add_linear_q8(o + "ffn_down.weight", p + "mlp.down_proj")
            else:
                self.add_linear_q8(o + "ffn_gate_shexp.weight", p + "mlp.shared_experts.gate_proj")
                self.add_linear_q8(o + "ffn_up_shexp.weight", p + "mlp.shared_experts.up_proj")
                self.add_linear_q8(o + "ffn_down_shexp.weight", p + "mlp.shared_experts.down_proj")
                self.add_vector_f32(o + "ffn_gate_inp.weight", p + "mlp.gate.weight")
                self.add_vector_f32(o + "exp_probs_b.bias", p + "mlp.gate.e_score_correction_bias")
                if latent > 0:
                    self.add_linear_q8(o + "ffn_routed_down.weight", p + "mlp.routed_expert_down_proj")
                    self.add_linear_q8(o + "ffn_routed_up.weight", p + "mlp.routed_expert_up_proj")

        head_dim = int(tc["engram_n_embed_per_ngram"]) // n_head_ng
        if int(tc["engram_n_embed_per_ngram"]) % n_head_ng:
            raise ValueError("engram_n_embed_per_ngram is not a multiple of engram_n_head_per_ngram")
        primes_by_layer = {}
        for lid in engram_layers:
            groups = tc["engram_layer_head_vocab_sizes"].get(str(lid)) or tc["engram_layer_head_vocab_sizes"].get(lid)
            if groups is None or len(groups) != n_gram - 1 or any(len(g) != n_head_ng for g in groups):
                raise ValueError(f"layer {lid}: bad engram_layer_head_vocab_sizes")
            primes_by_layer[lid] = [int(p) for g in groups for p in g]
        lookup_names = [f"model.layers.{lid - 1}.engram_layer.lookup_table" for lid in engram_layers]
        table = None
        for ln in lookup_names:
            dt, sh = self.dtype_shape(ln)
            arr = np.asarray(self.raw(ln))
            if dt == "I32":
                vals = arr.view("<i4").reshape(sh).astype(np.int64)
            elif dt == "U32":
                vals = arr.view("<u4").reshape(sh).astype(np.int64)
            elif dt == "I64":
                vals = arr.view("<i8").reshape(sh).astype(np.int64)
            elif dt == "U64":
                vals = arr.view("<u8").reshape(sh).astype(np.int64)
            else:
                raise ValueError(f"{ln}: unexpected dtype {dt}")
            vals = vals.reshape(-1)
            if table is None:
                table = vals
            elif not np.array_equal(table, vals):
                raise ValueError(f"{ln}: lookup table differs from {lookup_names[0]}")
        if table is None:
            raise FileNotFoundError("Hy4.1-Flash Engram lookup_table tensor is missing")
        compressed = int(table.max()) + 1
        if int(table.min()) != 0 or len(np.unique(table)) != compressed:
            raise ValueError("Hy4.1-Flash Engram lookup table is not a dense id range from 0")
        token_map = [int(x) for x in table]
        token_map += list(range(len(token_map), vocab))

        offsets, sizes, multipliers = [], [], []
        base = 0
        for lid in engram_layers:
            for p in primes_by_layer[lid]:
                offsets.append(base)
                sizes.append(p)
                base += p
            seed = int(tc.get("engram_seed", 0))
            bound = max(1, ((2**63 - 1) // compressed) // 2)
            rng = np.random.default_rng(seed + ENGRAM_SEED_STRIDE * lid)
            multipliers += [int(x) * 2 + 1 for x in rng.integers(0, bound, size=n_gram, dtype=np.int64)]
        rows_table = 0
        self.table_names = []
        for lid in engram_layers:
            name = f"model.layers.{lid - 1}.engram_layer.multi_head_embedding.embedding.weight"
            dt, sh = self.dtype_shape(name)
            if dt != "BF16" or len(sh) != 2 or sh[1] != head_dim:
                raise ValueError(f"{name}: expected BF16 [rows, {head_dim}], got {dt} {sh}")
            rows_table += int(sh[0])
            self.table_names.append(name)
        if base != rows_table:
            raise ValueError(f"Engram bucket offsets end at {base} rows, tables hold {rows_table}")
        self.ple_rows = rows_table
        if self.engram_format == "Q8_0":
            if head_dim % 32 != 0:
                raise ValueError(f"Q8_0 Engram table requires engram_head_dim % 32 == 0, got {head_dim} "
                                 "(pass --engram-format BF16 for smaller synthetic widths)")
            self.ple_bytes = rows_table * (head_dim // 32) * 34

            def table_chunks():
                row_bytes = head_dim * 2
                step = 1 << 18
                for name in self.table_names:
                    raw = self.raw(name)
                    rows = int(self.src.where[name][2][0])
                    for r0 in range(0, rows, step):
                        r1 = min(rows, r0 + step)
                        yield _bf16_raw_to_q8_bytes(raw[r0 * row_bytes:r1 * row_bytes], r1 - r0, head_dim)

            self.add_chunked_tensor("per_layer_token_embd.weight", "Q8_0", [head_dim, rows_table],
                                    table_chunks, self.ple_bytes)
        else:
            self.ple_bytes = rows_table * head_dim * 2

            def table_chunks():
                row_bytes = head_dim * 2
                step = 1 << 20
                for name in self.table_names:
                    raw = self.raw(name)
                    rows = int(self.src.where[name][2][0])
                    for r0 in range(0, rows, step):
                        r1 = min(rows, r0 + step)
                        yield raw[r0 * row_bytes:r1 * row_bytes].tobytes()

            self.add_chunked_tensor("per_layer_token_embd.weight", "BF16", [head_dim, rows_table],
                                    table_chunks, self.ple_bytes)

        A_ = ARCH
        self.meta_rows = [
            ("general.architecture", "string", A_),
            ("general.type", "string", "model"),
            ("general.name", "string", "Hy4.1-Flash"),
            ("general.license", "string", "other"),
            (f"{A_}.block_count", "u32", n_layer),
            (f"{A_}.context_length", "u32", int(tc["max_position_embeddings"])),
            (f"{A_}.embedding_length", "u32", hidden),
            (f"{A_}.attention.head_count", "array_u32", [n_head_swa if s else n_head for s in swa]),
            (f"{A_}.attention.head_count_kv", "u32", 1),
            (f"{A_}.attention.key_length", "u32", kvl + qk_rope),
            (f"{A_}.attention.value_length", "u32", kvl),
            (f"{A_}.attention.key_length_mla", "u32", qk_nope + qk_rope),
            (f"{A_}.attention.value_length_mla", "u32", v_head),
            (f"{A_}.attention.q_lora_rank", "u32", ql),
            (f"{A_}.attention.kv_lora_rank", "u32", kvl),
            (f"{A_}.attention.sliding_window", "u32", win),
            (f"{A_}.attention.sliding_window_pattern", "array_bool", swa),
            (f"{A_}.attention.layer_norm_rms_epsilon", "f32", float(tc["rms_norm_eps"])),
            (f"{A_}.attention.layer_norm_epsilon", "f32", float(tc["rms_norm_eps"])),
            (f"{A_}.rope.dimension_count", "u32", qk_rope),
            (f"{A_}.rope.freq_base", "f32", float(sparse_rope["rope_theta"])),
            (f"{A_}.rope.freq_base_swa", "f32", float(window_rope["rope_theta"])),
            (f"{A_}.rope.dimension_sections", "array_u32", sections + [0]),
            (f"{A_}.expert_count", "u32", n_expert),
            (f"{A_}.expert_used_count", "u32", n_used),
            (f"{A_}.expert_shared_count", "u32", shared),
            (f"{A_}.expert_feed_forward_length", "u32", ff_exp),
            (f"{A_}.expert_latent_length", "u32", latent),
            (f"{A_}.leading_dense_block_count", "u32", dense_lead),
            (f"{A_}.feed_forward_length", "u32", ff_dense),
            (f"{A_}.expert_gating_func", "u32", 2),
            (f"{A_}.expert_weights_norm", "bool", bool(tc.get("norm_topk_prob", True))),
            (f"{A_}.expert_weights_scale", "f32", float(tc.get("routed_scaling_factor", 1.0))),
            (f"{A_}.swiglu_clamp_exp", "array_f32", [float(tc.get("swiglu_limit", 0.0))] * n_layer),
            (f"{A_}.hyper_connection.count", "u32", hc),
            (f"{A_}.hyper_connection.epsilon", "f32", float(tc["hc_eps"])),
            (f"{A_}.hyper_connection.magnitude", "f32", float(tc["hc_magnitude"])),
            (f"{A_}.attention.indexer.head_count", "u32", idx_heads),
            (f"{A_}.attention.indexer.key_length", "u32", idx_dim),
            (f"{A_}.attention.indexer.top_k", "u32", idx_topk),
            (f"{A_}.attention.indexer.kpool", "u32", kpool),
            (f"{A_}.attention.indexer.kpool_select_tail", "bool", True),
            (f"{A_}.attention.indexer.types", "array_bool", idx),
            (f"{A_}.ple.layers", "array_u32", engram0),
            (f"{A_}.ple.ngram_size", "u32", n_gram),
            (f"{A_}.ple.heads_per_ngram", "u32", n_head_ng),
            (f"{A_}.embedding_length_per_layer_input", "u32", head_dim),
            (f"{A_}.ple.layer_multipliers", "array_u64", multipliers),
            (f"{A_}.ple.head_offsets", "array_u64", offsets),
            (f"{A_}.ple.head_vocab_sizes", "array_u64", sizes),
            (f"{A_}.engram.pad_token_id", "u32", int(tc["engram_pad_id"])),
            (f"{A_}.engram.token_map", "array_i32", token_map),
        ]
        self.geometry = {
            "hidden_size": hidden, "num_hidden_layers": n_layer, "vocab_size": vocab,
            "num_attention_heads": n_head, "swa_num_attention_heads": n_head_swa,
            "q_lora_rank": ql, "kv_lora_rank": kvl, "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope, "v_head_dim": v_head, "sliding_window": win,
            "num_experts": n_expert, "num_experts_per_tok": n_used, "expert_feed_forward_length": ff_exp,
            "expert_latent_length": latent, "dense_feed_forward_length": ff_dense,
            "engram_layers": engram0, "engram_head_dim": head_dim,
            "engram_rows": rows_table, "engram_compressed_vocab": compressed,
        }
        self.plan_experts()

    def plan_experts(self):
        tc = self.tc
        n_layer = int(tc["num_hidden_layers"])
        dense_lead = int(tc.get("first_k_dense_replace", 0))
        n_expert = int(tc["n_routed_experts"])
        latent = int(tc["routed_expert_hidden_size"])
        ff = int(tc["moe_intermediate_size"])
        tiers = self.expert_tier
        fmt_name, type_id, _block, _bpb = EXPERT_FORMATS[tiers]
        moe_layers = [l for l in range(dense_lead, n_layer)]
        for l in moe_layers:
            for suffix in ("gate_up_proj", "down_proj"):
                wp = f"model.layers.{l}.mlp.experts.{suffix}.weight_packed"
                ws = f"model.layers.{l}.mlp.experts.{suffix}.weight_scale"
                if not self.has(wp) or not self.has(ws):
                    raise ValueError(f"missing MXFP4 expert tensors for layer {l} ({suffix})")
                wdt, wsh = self.dtype_shape(wp)
                sdt, ssh = self.dtype_shape(ws)
                if wdt != "U8" or sdt != "U8" or len(wsh) != 3 or len(ssh) != 3 or wsh[0] != n_expert:
                    raise ValueError(f"layer {l} {suffix}: unexpected packed/scale {wdt} {wsh} / {sdt} {ssh}")
        l0 = moe_layers[0]
        _, gsh = self.dtype_shape(f"model.layers.{l0}.mlp.experts.gate_up_proj.weight_packed")
        _, dsh = self.dtype_shape(f"model.layers.{l0}.mlp.experts.down_proj.weight_packed")
        in_gu, out_gu = int(gsh[2]) * 2, int(gsh[1])
        in_d, out_d = int(dsh[2]) * 2, int(dsh[1])
        if in_gu != latent or out_gu != 2 * ff or in_d != ff or out_d != latent:
            raise ValueError(f"Hy4.1-Flash expert geometry mismatch: gate_up {gsh}, down {dsh}, "
                             f"expected latent={latent}, ff={ff}")

        layer_types = tc["layer_types"][:n_layer]
        sparse_moe = {l for l in moe_layers if layer_types[l] in ("deepseek_sparse_attention", "sparse_attention")}
        self.expert_rows = []
        self.expert_format_stats = {}
        out_path = self.out / "experts.bin"
        tmp = out_path.with_suffix(".bin.part")
        cur_off = 0
        with open(tmp, "wb") as raw_f:
            wf = HashWriter(raw_f, self.hash_files)
            for li, l in enumerate(moe_layers):
                gu_tier = expert_role_tier(tiers, l, "gate", moe_blocks=moe_layers, sparse_moe_blocks=sparse_moe)
                d_tier = expert_role_tier(tiers, l, "down", moe_blocks=moe_layers, sparse_moe_blocks=sparse_moe)
                gu_fmt_name, gu_type_id, _, _ = EXPERT_FORMATS[gu_tier]
                d_fmt_name, d_type_id, _, _ = EXPERT_FORMATS[d_tier]
                per_role = {
                    "gate": _row_bytes_for(gu_tier, latent) * ff,
                    "up": _row_bytes_for(gu_tier, latent) * ff,
                    "down": _row_bytes_for(d_tier, ff) * latent,
                }
                blob_bytes = sum(per_role.values())
                self.expert_rows.append({
                    "layer": li, "block": l, "offset": cur_off, "blob": blob_bytes,
                    "gu_tier": gu_tier, "d_tier": d_tier, "gu_type": gu_type_id, "d_type": d_type_id,
                })
                cur_off += blob_bytes * n_expert
                st_gu = self.expert_format_stats.setdefault(gu_fmt_name, {"roles": 0, "bytes": 0})
                st_gu["roles"] += 2
                st_gu["bytes"] += n_expert * (per_role["gate"] + per_role["up"])
                st_d = self.expert_format_stats.setdefault(d_fmt_name, {"roles": 0, "bytes": 0})
                st_d["roles"] += 1
                st_d["bytes"] += n_expert * per_role["down"]

                p = f"model.layers.{l}.mlp.experts."
                sh_gu = list(self.src.where[p + "gate_up_proj.weight_scale"][2])
                sh_d = list(self.src.where[p + "down_proj.weight_scale"][2])
                wp_gu = self.src.view(p + "gate_up_proj.weight_packed", "<u1", gsh)
                ws_gu = self.src.view(p + "gate_up_proj.weight_scale", "<u1", sh_gu)
                wp_d = self.src.view(p + "down_proj.weight_packed", "<u1", dsh)
                ws_d = self.src.view(p + "down_proj.weight_scale", "<u1", sh_d)
                for e in range(n_expert):
                    if gu_tier == "MXFP4":
                        gu_p = np.ascontiguousarray(wp_gu[e])
                        gu_s = np.ascontiguousarray(ws_gu[e])
                        gate = np.ascontiguousarray(N.mxfp4_packed_to_blocks(gu_p[:ff], gu_s[:ff]))
                        up = np.ascontiguousarray(N.mxfp4_packed_to_blocks(gu_p[ff:2 * ff], gu_s[ff:2 * ff]))
                    else:
                        gu_f = _mxfp4_decode(np.ascontiguousarray(wp_gu[e]), np.ascontiguousarray(ws_gu[e]))
                        gate = _derived_quant(gu_tier, gu_f[:ff])
                        up = _derived_quant(gu_tier, gu_f[ff:2 * ff])
                    if d_tier == "MXFP4":
                        down = np.ascontiguousarray(N.mxfp4_packed_to_blocks(np.ascontiguousarray(wp_d[e]),
                                                                             np.ascontiguousarray(ws_d[e])))
                    else:
                        down_f = _mxfp4_decode(np.ascontiguousarray(wp_d[e]), np.ascontiguousarray(ws_d[e]))
                        down = _derived_quant(d_tier, down_f)
                    if gate.nbytes != per_role["gate"] or up.nbytes != per_role["up"] or down.nbytes != per_role["down"]:
                        raise RuntimeError(f"layer {l} expert {e}: quantized sizes disagree")
                    wf.write(gate.tobytes()); wf.write(up.tobytes()); wf.write(down.tobytes())
                print(f"hy41flash-native: packed experts layer {l} ({li + 1}/{len(moe_layers)}, "
                      f"gu={gu_tier}, down={d_tier})", flush=True)
            self.expert_file_bytes = raw_f.tell()
            self.expert_sha256 = wf.hexdigest()
        tmp.replace(out_path)
        self.expert_type_id = type_id
        self.expert_fmt_name = fmt_name
        self.expert_layers = moe_layers
        mixed = len(self.expert_format_stats) > 1
        fmt_desc = ", ".join(f"{k}:{v['roles']}r" for k, v in sorted(self.expert_format_stats.items()))
        layouts = ["# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
                   f"(n_expert {n_expert}, expert_embd {latent}, expert_ff {ff}, total {self.expert_file_bytes}; "
                   f"expert_tier {tiers}, format={'mixed(' + fmt_desc + ')' if mixed else fmt_name + '=' + str(type_id)})"]
        for row in self.expert_rows:
            layouts.append(f"{row['layer']} {row['gu_type']} {row['d_type']} {row['offset']} {row['blob']}")
        (self.out / "native_experts.txt").write_text("\n".join(layouts) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- writers
    def write_meta(self):
        lines = ["# xeway native model meta v1  --  generated by tools/hy41flash_native.py; do not hand-edit"]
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

    def write_tensors(self, reuse: pathlib.Path | None = None):
        tensor_path = self.out / "tensors.bin"
        if reuse is not None:
            for name in ("tensors.bin", "tensors.txt"):
                dst = self.out / name
                src = reuse / name
                if not src.is_file():
                    raise FileNotFoundError(f"--reuse-pack lacks {src}")
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(src.resolve(), dst)
            old = json.loads((reuse / "xeway_model.json").read_text(encoding="utf-8"))
            self.tensor_file_bytes = int((old.get("tensor_store") or {}).get("bytes") or (reuse / "tensors.bin").stat().st_size)
            self.dense_pool_bytes = int((old.get("dense") or {}).get("pool_bytes") or 0)
            self.tensors_sha256 = None
            with open(reuse / "tensors.txt", encoding="utf-8") as f:
                self.written = [{} for line in f if line.strip() and not line.startswith("#")]
            if self.hash_files:
                for rec in old.get("files") or []:
                    if rec.get("path") == "tensors.bin":
                        self.tensors_sha256 = rec.get("sha256")
            return
        tmp = tensor_path.with_suffix(".bin.part")
        records = []
        offset = 0
        dense_pool = 0
        with open(tmp, "wb") as raw_f:
            wf = HashWriter(raw_f, self.hash_files)
            for name, dtype, shape, prod in self.targets:
                want = _payload_bytes(dtype, shape)
                pad = (-offset) % ALIGN
                if pad:
                    wf.write(b"\0" * pad)
                    offset += pad
                start = offset
                if isinstance(prod, tuple) and len(prod) == 2 and callable(prod[0]):
                    chunks, nbytes = prod
                    if nbytes != want:
                        raise RuntimeError(f"{name}: chunk bytes {nbytes} != {want}")
                    wrote = 0
                    for chunk in chunks():
                        wf.write(chunk)
                        wrote += len(chunk)
                    if wrote != want:
                        raise RuntimeError(f"{name}: wrote {wrote} bytes, expected {want}")
                else:
                    data = prod()
                    if len(data) != want:
                        raise RuntimeError(f"{name}: wrote {len(data)} bytes, expected {want}")
                    wf.write(data)
                offset += want
                records.append({"name": name, "type": dtype, "shape": shape, "offset": start, "bytes": want})
                if name != "per_layer_token_embd.weight":
                    dense_pool += want
            if offset % ALIGN:
                wf.write(b"\0" * ((-offset) % ALIGN))
                offset += (-offset) % ALIGN
            self.tensor_file_bytes = raw_f.tell()
            self.tensors_sha256 = wf.hexdigest()
        tmp.replace(tensor_path)
        with open(self.out / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("# xeway native tensor index v1 -- generated by tools/hy41flash_native.py\n")
            f.write(f"# align {ALIGN} file tensors.bin total_bytes {self.tensor_file_bytes} tensors {len(records)}\n")
            f.write("# name type shape offset bytes\n")
            for r in records:
                f.write(f"{r['name']} {r['type']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")
        self.written = records
        self.dense_pool_bytes = int(dense_pool)

    def copy_tokenizer(self):
        tok = self.out / "tokenizer"
        if tok.exists():
            shutil.rmtree(tok)
        vocab = int(self.config.get("vocab_size") or self.dtype_shape("model.embed_tokens.weight")[1][0])
        if not (self.dir / "tokenizer.json").is_file():
            return {"status": "absent", "note": "checkpoint has no tokenizer.json"}
        sys.path.insert(0, str(ROOT / "engine" / "tools"))
        import strata_tokenizer as ST
        tk = ST.Tokenizer.from_hf(self.dir / "tokenizer.json")
        # Hy4's pre-tokenizer is the DeepSeek-V3 three-Split sequence (llama.cpp's hy_v4; the file's Sequence ends
        # in a byte-level step), not Qwen's one-regex pre-split.
        tk.pre = "hy_v4"
        tk.ignore_merges = ST.PRE_TYPES["hy_v4"][1]
        tpl_path = self.dir / "chat_template.jinja"
        tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else None
        A.promote_template_specials(tk, tpl)
        if len(tk.tokens) > vocab:
            raise ValueError(f"tokenizer vocab {len(tk.tokens)} exceeds model vocab_size {vocab}")
        for i in range(len(tk.tokens), vocab):
            name = f"[PAD{i}]"
            tk.tokens.append(name)
            tk.ids[name] = i
            tk.token_types.append(5)
            tk.special_ids[name] = i
        # The tokenizer's own stop/pad ids, before write_bpe renames the ':opensource' specials to their bare forms.
        tcfg = json.loads((self.dir / "tokenizer_config.json").read_text(encoding="utf-8")) if (
            self.dir / "tokenizer_config.json").is_file() else {}
        def tok_id(key):
            v = tcfg.get(key)
            if isinstance(v, dict):
                v = v.get("content")
            return tk.ids.get(v) if isinstance(v, str) else None
        tk.special_ids = {}
        for key, field in (("bos", "bos_token"), ("eos", "eos_token"), ("padding", "pad_token")):
            i = tok_id(field)
            if i is not None:
                tk.special_ids[f"tokenizer.ggml.{key}_token_id"] = i
        ST.write_bpe(tk, tok, tpl)
        files = sorted(p.name for p in tok.iterdir() if p.is_file())
        return {"status": "ready", "dir": "tokenizer", "files": files}

    def finish(self):
        self.write_meta()
        self.write_tensors(reuse=self.reuse_pack)
        drafter = self.write_dfly()
        vision = self.write_vision() if self.include_vision else {"status": "absent", "note": "vision disabled"}
        tokenizer = self.copy_tokenizer()
        lic = None
        if (self.dir / "LICENSE").is_file():
            shutil.copyfile(self.dir / "LICENSE", self.out / "LICENSE")
            lic = "LICENSE"

        files = []
        paths = [self.out / "model.meta", self.out / "tensors.txt", self.out / "tensors.bin",
                 self.out / "experts.bin", self.out / "native_experts.txt"]
        for p in paths:
            rec = {"path": p.name, "bytes": p.stat().st_size}
            if self.hash_files:
                if p.name == "tensors.bin" and self.tensors_sha256:
                    rec["sha256"] = self.tensors_sha256
                elif p.name == "experts.bin" and self.expert_sha256:
                    rec["sha256"] = self.expert_sha256
                else:
                    rec["sha256"] = _sha256(p)
            files.append(rec)
        if vision.get("status") == "ready":
            for name in ("vision.bin", "vision.txt"):
                p = self.out / name
                rec = {"path": name, "bytes": p.stat().st_size}
                if self.hash_files:
                    rec["sha256"] = self.vision_sha256 if name == "vision.bin" else _sha256(p)
                files.append(rec)
        if lic:
            p = self.out / lic
            rec = {"path": lic, "bytes": p.stat().st_size}
            if self.hash_files:
                rec["sha256"] = _sha256(p)
            files.append(rec)
        tok_dir = self.out / "tokenizer"
        if tok_dir.is_dir():
            for p in sorted(tok_dir.iterdir()):
                if p.is_file():
                    rec = {"path": p.relative_to(self.out).as_posix(), "bytes": p.stat().st_size}
                    if self.hash_files:
                        rec["sha256"] = _sha256(p)
                    files.append(rec)
        if drafter is not None:
            for p in (self.out / "dfly" / "tensors.txt", self.out / "dfly" / "tensors.bin",
                      self.out / "dfly" / "config.txt"):
                rec = {"path": p.relative_to(self.out).as_posix(), "bytes": p.stat().st_size}
                if self.hash_files:
                    rec["sha256"] = self.dfly_sha256 if p.name == "tensors.bin" else _sha256(p)
                files.append(rec)

        tier = self.expert_tier
        mixed = len(self.expert_format_stats) > 1
        fmt_desc = ", ".join(f"{k}:{v['roles']}r" for k, v in sorted(self.expert_format_stats.items()))
        if tier == "MXFP4":
            exp_desc = (f"{tier} ({self.expert_fmt_name}, type {self.expert_type_id}): "
                        "lossless repack of this checkpoint's own compressed-tensors MXFP4 experts")
        elif mixed:
            exp_desc = (f"XeWay mixed {tier} ({fmt_desc}): sensitivity-aware MSE-optimal clipped group-128 "
                        f"AutoRound formats derived from this checkpoint's own MXFP4 experts "
                        f"(boundary layers and sparse/DFly down_proj protected)")
        else:
            exp_desc = (f"{tier} ({self.expert_fmt_name}, type {self.expert_type_id}): "
                        f"derived by XeWay's native writer from this checkpoint's own MXFP4 experts "
                        f"(MSE-optimal clipped {self.expert_fmt_name})" if tier in ("INT3", "INT2") else
                        f"{tier} ({self.expert_fmt_name}, type {self.expert_type_id}): "
                        f"derived by XeWay's native writer from this checkpoint's own MXFP4 experts "
                        f"(dequantized then quantized to {self.expert_fmt_name})")
        blobs = [int(r["blob"]) for r in self.expert_rows] or [0]
        created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {
            "format": FORMAT,
            "version": 1,
            "created": created,
            "architecture": ARCH,
            "source": {"repository": self.repo, "revision": self.rev, "checkpoint": str(self.dir)},
            "geometry": self.geometry,
            "quantization": {
                "experts": exp_desc,
                "dense": (f"Q8_0 dense projections; F32/BF16 exact small tensors; "
                          f"embedding {self.embed_format}; head Q8_0"),
                "engram": (f"{self.engram_format} Engram table from this checkpoint's own per-layer embeddings "
                           "(tensor store, streamed)"),
            },
            "metadata_file": "model.meta",
            "tensor_store": {
                "file": "tensors.bin", "index": "tensors.txt", "format": TENSOR_INDEX_FORMAT,
                "alignment": ALIGN, "tensors": len(self.written), "bytes": self.tensor_file_bytes,
            },
            "dense": {
                "file": "tensors.bin", "index": "tensors.txt", "pool_bytes": int(self.dense_pool_bytes),
                "tensors": len(self.written),
            },
            "experts": {
                "file": "experts.bin", "layout": "native_experts.txt", "format": tier,
                "engine_format": "mixed" if mixed else self.expert_fmt_name,
                "primary_format": self.expert_fmt_name,
                "type_id": self.expert_type_id,
                "formats": self.expert_format_stats,
                "layers": len(self.expert_layers), "experts_per_layer": int(self.tc["n_routed_experts"]),
                "bytes": self.expert_file_bytes, "blob_bytes": max(blobs), "min_blob_bytes": min(blobs),
            },
            "ple": {
                "tensor": "per_layer_token_embd.weight", "file": "tensors.bin", "format": self.engram_format,
                "rows": self.ple_rows, "width": int(self.geometry["engram_head_dim"]), "bytes": self.ple_bytes,
                "streamed": True,
            },
            "vision": vision,
            "tokenizer": tokenizer,
            "files": files,
        }
        if drafter is not None:
            manifest["drafter"] = drafter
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


_DERIVED_CTX: dict = {}
_Q8_UPGRADE_CTX: dict = {}


def _derived_worker_init(ctx: dict) -> None:
    import multiprocessing  # noqa: F401
    _DERIVED_CTX.clear()
    _DERIVED_CTX.update(ctx)
    _DERIVED_CTX["mm"] = np.memmap(ctx["base_file"], dtype=np.uint8, mode="r")
    _DERIVED_CTX["out_fd"] = os.open(ctx["out_file"], os.O_RDWR)


def _q8_upgrade_worker_init(src_path: str, dst_path: str) -> None:
    _Q8_UPGRADE_CTX.clear()
    _Q8_UPGRADE_CTX["src_fd"] = os.open(src_path, os.O_RDONLY)
    _Q8_UPGRADE_CTX["dst_fd"] = os.open(dst_path, os.O_RDWR)


def _q8_upgrade_worker_task(task):
    src_off, dst_off, rows, cols = task
    src_fd = _Q8_UPGRADE_CTX["src_fd"]
    dst_fd = _Q8_UPGRADE_CTX["dst_fd"]
    want_in = rows * cols * 2
    buf = os.pread(src_fd, want_in, src_off)
    if len(buf) != want_in:
        raise IOError(f"short pread at {src_off}: got {len(buf)}, want {want_in}")
    out_bytes = _bf16_raw_to_q8_bytes(np.frombuffer(buf, dtype=np.uint8), rows, cols)
    wrote = 0
    mv = memoryview(out_bytes)
    while wrote < len(out_bytes):
        n = os.pwrite(dst_fd, mv[wrote:], dst_off + wrote)
        if n <= 0:
            raise IOError(f"short pwrite at {dst_off + wrote}")
        wrote += n
    return rows


def _copy_range_fd(src_fd: int, dst_fd: int, src_off: int, dst_off: int, nbytes: int) -> None:
    left = nbytes
    so, do = src_off, dst_off
    chunk = 8 << 20
    while left > 0:
        step = min(left, chunk)
        buf = os.pread(src_fd, step, so)
        if len(buf) != step:
            raise IOError(f"short pread at {so}: got {len(buf)}, want {step}")
        wrote = 0
        mv = memoryview(buf)
        while wrote < step:
            n = os.pwrite(dst_fd, mv[wrote:], do + wrote)
            if n <= 0:
                raise IOError(f"short pwrite at {do + wrote}")
            wrote += n
        so += step
        do += step
        left -= step


def _derived_quant(tier: str, w: np.ndarray) -> np.ndarray:
    if tier == "INT4":
        return autoround4_rows_from_f32(w)
    if tier == "INT3":
        return N.autoround3_rows(w)
    return N.autoround2_rows(w)


def _derived_worker_task(task):
    l, e0 = task
    C = _DERIVED_CTX
    E, ff, latent = C["E"], C["ff"], C["latent"]
    base_blob, base_gate, base_up, base_down = C["base_blob"], C["base_gate"], C["base_up"], C["base_down"]
    spec = C["layer_specs"][l]
    gu_tier, d_tier = spec["gu_tier"], spec["d_tier"]
    new_blob, new_gate, new_up, new_down = spec["blob"], spec["gate"], spec["up"], spec["down"]
    out_layer_off = spec["offset"]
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
    if gu_tier == "MXFP4":
        gate = gb
        up = ub
    else:
        gate = _derived_quant(gu_tier, mxfp4_blocks_to_f32(gb.reshape(n * ff, -1), n * ff, latent))
        up = _derived_quant(gu_tier, mxfp4_blocks_to_f32(ub.reshape(n * ff, -1), n * ff, latent))
    if d_tier == "MXFP4":
        down = db
    else:
        down = _derived_quant(d_tier, mxfp4_blocks_to_f32(db.reshape(n * latent, -1), n * latent, ff))
    if gate.nbytes != n * new_gate or up.nbytes != n * new_up or down.nbytes != n * new_down:
        raise RuntimeError(f"layer {l} experts {e0}..{e0 + n - 1}: quantized sizes disagree")
    outb = np.empty((n, new_blob), dtype=np.uint8)
    g_flat = gate.reshape(-1)
    u_flat = up.reshape(-1)
    d_flat = down.reshape(-1)
    for j in range(n):
        outb[j, :new_gate] = g_flat[j * new_gate:(j + 1) * new_gate]
        outb[j, new_gate:new_gate + new_up] = u_flat[j * new_up:(j + 1) * new_up]
        outb[j, new_gate + new_up:] = d_flat[j * new_down:(j + 1) * new_down]
    os.pwrite(C["out_fd"], outb.tobytes(), out_layer_off + e0 * new_blob)
    return l, e0


def _read_tensor_index(path: pathlib.Path) -> list[dict]:
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, dtype, shape_s, off_s, nb_s = line.split()
        recs.append({
            "name": name, "type": dtype,
            "shape": [int(x) for x in shape_s.split(",")],
            "offset": int(off_s), "bytes": int(nb_s),
        })
    return recs


def upgrade_pack_tensors_q8(base_pack: pathlib.Path, out_dir: pathlib.Path, *,
                            engram_format: str = "Q8_0", embed_format: str = "Q8_0",
                            hash_files: bool = True, require_experts: bool = True) -> dict:
    """Upgrade a Hy4.1-Flash native pack's tensors.bin to Q8_0 Engram and/or Q8_0 token_embd.weight.

    Preserves all other dense tensors, lossless MXFP4 experts, DFly2.1 drafter, tokenizer and model.meta.
    When ``require_experts=False`` and ``base_pack/experts.bin`` is absent, carries over the manifest's
    experts record so ``experts.bin`` can be fetched directly into ``out_dir`` after freeing the old tensors.bin.
    """
    import copy
    import multiprocessing as mp

    if engram_format not in ("Q8_0", "BF16") or embed_format not in ("Q8_0", "BF16"):
        raise ValueError(f"unsupported formats: engram={engram_format!r}, embed={embed_format!r}")
    base = pathlib.Path(base_pack)
    out = pathlib.Path(out_dir)
    bm = json.loads((base / "xeway_model.json").read_text(encoding="utf-8"))
    if bm.get("format") != FORMAT or bm.get("architecture") != ARCH:
        raise ValueError(f"--from-pack {base} is not a {ARCH} {FORMAT} pack")
    old_recs = _read_tensor_index(base / "tensors.txt")
    src_bin = base / "tensors.bin"
    if not src_bin.is_file():
        raise FileNotFoundError(src_bin)

    plan = []
    offset = 0
    dense_pool = 0
    ple_bytes = 0
    actual_engram_fmt = str((bm.get("ple") or {}).get("format") or "BF16")
    actual_embed_fmt = "BF16"
    for r in old_recs:
        name, sdt, shape, old_off, old_nb = r["name"], r["type"], r["shape"], r["offset"], r["bytes"]
        ndt = sdt
        if name == "per_layer_token_embd.weight":
            if engram_format == "Q8_0" and sdt == "BF16":
                if shape[0] % 32 != 0:
                    raise ValueError(f"{name}: Q8_0 requires width % 32 == 0, got {shape[0]}")
                ndt = "Q8_0"
            actual_engram_fmt = ndt
        elif name == "token_embd.weight":
            if embed_format == "Q8_0" and sdt == "BF16":
                if shape[0] % 32 != 0:
                    raise ValueError(f"{name}: Q8_0 requires width % 32 == 0, got {shape[0]}")
                ndt = "Q8_0"
            actual_embed_fmt = ndt
        nbytes = _payload_bytes(ndt, shape)
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        plan.append({
            "name": name, "src_type": sdt, "type": ndt, "shape": shape,
            "src_offset": old_off, "src_bytes": old_nb,
            "offset": offset, "bytes": nbytes,
        })
        offset += nbytes
        if name == "per_layer_token_embd.weight":
            ple_bytes = nbytes
        else:
            dense_pool += nbytes
    total_tensors = (offset + ALIGN - 1) // ALIGN * ALIGN

    out.mkdir(parents=True, exist_ok=True)
    out_bin = out / "tensors.bin"
    out_part = out / "tensors.bin.part"
    with open(out_part, "wb") as f:
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(f.fileno(), 0, total_tensors)
            except OSError:
                f.truncate(total_tensors)
        else:
            f.truncate(total_tensors)

    src_fd = os.open(src_bin, os.O_RDONLY)
    dst_fd = os.open(out_part, os.O_RDWR)
    q8_jobs = []
    try:
        for r in plan:
            if r["src_type"] == r["type"]:
                _copy_range_fd(src_fd, dst_fd, r["src_offset"], r["offset"], r["bytes"])
            else:
                cols, rows = int(r["shape"][0]), int(r["shape"][1])
                q8_jobs.append((r["name"], r["src_offset"], r["offset"], rows, cols))
    finally:
        os.close(src_fd)
        os.close(dst_fd)

    workers = max(1, min(16, int(os.environ.get("HY4_Q8_WORKERS", (os.cpu_count() or 4) - 1))))
    for name, src_off, dst_off, rows, cols in q8_jobs:
        in_row = cols * 2
        out_row = (cols // 32) * 34
        chunk_rows = 1 << 18 if rows >= 65536 else rows
        tasks = [
            (src_off + r0 * in_row, dst_off + r0 * out_row, min(chunk_rows, rows - r0), cols)
            for r0 in range(0, rows, chunk_rows)
        ]
        if len(tasks) == 1 or workers == 1:
            _q8_upgrade_worker_init(str(src_bin), str(out_part))
            try:
                for t in tasks:
                    _q8_upgrade_worker_task(t)
            finally:
                os.close(_Q8_UPGRADE_CTX["src_fd"])
                os.close(_Q8_UPGRADE_CTX["dst_fd"])
        else:
            done_rows = 0
            next_log = max(1, rows // 20)
            with mp.get_context("fork").Pool(workers, initializer=_q8_upgrade_worker_init,
                                             initargs=(str(src_bin), str(out_part))) as pool:
                for done in pool.imap_unordered(_q8_upgrade_worker_task, tasks, chunksize=1):
                    done_rows += done
                    if done_rows >= next_log or done_rows == rows:
                        pct = 100.0 * done_rows / max(1, rows)
                        print(f"hy41flash-native: quantized {name} to Q8_0: "
                              f"{done_rows:,}/{rows:,} rows ({pct:.1f}%)", flush=True)
                        next_log = done_rows + max(1, rows // 20)

    out_part.replace(out_bin)
    with open(out / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# xeway native tensor index v1 -- generated by tools/hy41flash_native.py\n")
        f.write(f"# align {ALIGN} file tensors.bin total_bytes {total_tensors} tensors {len(plan)}\n")
        f.write("# name type shape offset bytes\n")
        for r in plan:
            f.write(f"{r['name']} {r['type']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")

    for name in ("model.meta", "native_experts.txt"):
        src = base / name
        if src.is_file():
            shutil.copyfile(src, out / name)
    if (base / "LICENSE").is_file():
        shutil.copyfile(base / "LICENSE", out / "LICENSE")
    tok_src, tok_dst = base / "tokenizer", out / "tokenizer"
    if tok_src.is_dir():
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)
    dfly_src, dfly_dst = base / "dfly", out / "dfly"
    if (bm.get("drafter") is not None) and dfly_src.is_dir():
        if dfly_dst.exists():
            shutil.rmtree(dfly_dst)
        dfly_dst.mkdir(parents=True, exist_ok=True)
        for name in ("tensors.bin", "tensors.txt", "config.txt"):
            src = dfly_src / name
            if not src.is_file():
                raise FileNotFoundError(f"--from-pack lacks {src}")
            shutil.copyfile(src, dfly_dst / name)

    exp_src = base / "experts.bin"
    has_exp = exp_src.is_file()
    if require_experts and not has_exp:
        raise FileNotFoundError(exp_src)
    if has_exp:
        _link_or_copy(exp_src, out / "experts.bin")

    base_files = {f["path"]: f for f in bm.get("files") or []}
    files = []
    for name in ("model.meta", "tensors.txt", "tensors.bin", "experts.bin", "native_experts.txt"):
        p = out / name
        if name == "experts.bin" and not p.exists():
            if "experts.bin" in base_files:
                files.append(dict(base_files["experts.bin"]))
            continue
        rec = {"path": name, "bytes": p.stat().st_size}
        if hash_files:
            if name in ("tensors.bin", "tensors.txt"):
                rec["sha256"] = _sha256(p)
            elif name in base_files and base_files[name].get("sha256") and base_files[name].get("bytes") == rec["bytes"]:
                rec["sha256"] = base_files[name]["sha256"]
            else:
                rec["sha256"] = _sha256(p)
        files.append(rec)
    if (out / "LICENSE").is_file():
        rec = {"path": "LICENSE", "bytes": (out / "LICENSE").stat().st_size}
        if hash_files:
            rec["sha256"] = _sha256(out / "LICENSE")
        files.append(rec)
    for p in sorted(tok_dst.iterdir()) if tok_dst.is_dir() else []:
        if p.is_file():
            rel = p.relative_to(out).as_posix()
            rec = {"path": rel, "bytes": p.stat().st_size}
            if hash_files:
                rec["sha256"] = _sha256(p)
            files.append(rec)
    if dfly_dst.is_dir():
        for name in ("tensors.txt", "tensors.bin", "config.txt"):
            p = dfly_dst / name
            rel = f"dfly/{name}"
            rec = {"path": rel, "bytes": p.stat().st_size}
            if hash_files:
                rec["sha256"] = (base_files[rel]["sha256"]
                                 if rel in base_files and base_files[rel].get("sha256")
                                 and base_files[rel].get("bytes") == rec["bytes"]
                                 else _sha256(p))
            files.append(rec)

    man = copy.deepcopy(bm)
    man["created"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man["quantization"]["dense"] = (f"Q8_0 dense projections; F32/BF16 exact small tensors; "
                                    f"embedding {actual_embed_fmt}; head Q8_0")
    man["quantization"]["engram"] = (f"{actual_engram_fmt} Engram table from this checkpoint's own per-layer "
                                     "embeddings (tensor store, streamed)")
    man["tensor_store"] = {
        "file": "tensors.bin", "index": "tensors.txt", "format": TENSOR_INDEX_FORMAT,
        "alignment": ALIGN, "tensors": len(plan), "bytes": total_tensors,
    }
    man["dense"] = {
        "file": "tensors.bin", "index": "tensors.txt", "pool_bytes": int(dense_pool),
        "tensors": len(plan),
    }
    man["ple"]["format"] = actual_engram_fmt
    man["ple"]["bytes"] = int(ple_bytes)
    man["ple"]["streamed"] = True
    man["files"] = files
    payload = sum(int(f["bytes"]) for f in files)
    total = payload
    for _ in range(4):
        man["total_bytes"] = total
        text = json.dumps(man, indent=2) + "\n"
        actual = payload + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    man["total_bytes"] = total
    (out / "xeway_model.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def build_derived_pack(base_pack: pathlib.Path, out_dir: pathlib.Path, *, expert_tier: str = "INT3",
                       hash_files: bool = True, engram_format: str | None = None,
                       embed_format: str | None = None) -> dict:
    """Build a derived pack from an existing MXFP4 Hy4 pack.

    - ``expert_tier="MXFP4"`` with ``engram_format="Q8_0"`` or ``embed_format="Q8_0"`` upgrades the base pack's
      ``tensors.bin`` to Q8_0 Engram/embedding while preserving lossless MXFP4 experts.
    - ``expert_tier in ("INT4", "INT3", "INT2")`` builds sensitivity-aware mixed-precision MSE-clipped experts
      from the base pack's MXFP4 ``experts.bin``, reusing dense/Engram/DFly/tokenizer files.
    """
    import copy
    if expert_tier == "MXFP4":
        if engram_format != "Q8_0" and embed_format != "Q8_0":
            raise ValueError("--from-pack with --expert-tier MXFP4 requires --engram-format Q8_0 or --embed-format Q8_0")
        return upgrade_pack_tensors_q8(base_pack, out_dir,
                                       engram_format=engram_format or "Q8_0",
                                       embed_format=embed_format or "Q8_0",
                                       hash_files=hash_files)
    if expert_tier not in EXPERT_FORMATS:
        raise ValueError(f"unsupported expert tier {expert_tier!r}")
    base = pathlib.Path(base_pack)
    out = pathlib.Path(out_dir)
    base_man_path = base / "xeway_model.json"
    base_man_sha = _sha256(base_man_path) if hash_files else ""
    bm = json.loads(base_man_path.read_text(encoding="utf-8"))
    if bm.get("format") != FORMAT or bm.get("architecture") != ARCH:
        raise ValueError(f"--from-pack {base} is not a {ARCH} {FORMAT} pack")
    if (bm.get("experts") or {}).get("format") != "MXFP4":
        raise ValueError(f"--from-pack {base} is not an MXFP4 base pack")
    geom = bm["geometry"]
    n_moe = int(bm["experts"]["layers"])
    E = int(bm["experts"]["experts_per_layer"])
    ff = int(geom["expert_feed_forward_length"])
    latent = int(geom["expert_latent_length"])
    base_gate = ff * _row_bytes_for("MXFP4", latent)
    base_up = ff * _row_bytes_for("MXFP4", latent)
    base_down = latent * _row_bytes_for("MXFP4", ff)
    base_blob = base_gate + base_up + base_down
    if int((bm.get("experts") or {}).get("blob_bytes") or 0) != base_blob:
        raise ValueError(f"base pack blob_bytes {bm['experts'].get('blob_bytes')} != {base_blob}")
    base_file = base / "experts.bin"
    if not base_file.is_file():
        raise FileNotFoundError(base_file)

    moe_blocks, sparse_moe = _parse_hy4_layer_map(base)
    if len(moe_blocks) != n_moe:
        moe_blocks = list(range(1, n_moe + 1))
    layer_specs = []
    format_stats: dict[str, dict[str, int]] = {}
    cur_off = 0
    for li, bid in enumerate(moe_blocks):
        gu_tier = expert_role_tier(expert_tier, bid, "gate", moe_blocks=moe_blocks, sparse_moe_blocks=sparse_moe)
        d_tier = expert_role_tier(expert_tier, bid, "down", moe_blocks=moe_blocks, sparse_moe_blocks=sparse_moe)
        gu_fmt, gu_tid, _, _ = EXPERT_FORMATS[gu_tier]
        d_fmt, d_tid, _, _ = EXPERT_FORMATS[d_tier]
        g_b = ff * _row_bytes_for(gu_tier, latent)
        u_b = ff * _row_bytes_for(gu_tier, latent)
        d_b = latent * _row_bytes_for(d_tier, ff)
        blob_b = g_b + u_b + d_b
        layer_specs.append({
            "layer": li, "block": bid, "gu_tier": gu_tier, "d_tier": d_tier,
            "gu_type": gu_tid, "d_type": d_tid,
            "gate": g_b, "up": u_b, "down": d_b, "blob": blob_b, "offset": cur_off,
        })
        cur_off += E * blob_b
        st_gu = format_stats.setdefault(gu_fmt, {"roles": 0, "bytes": 0})
        st_gu["roles"] += 2
        st_gu["bytes"] += E * (g_b + u_b)
        st_d = format_stats.setdefault(d_fmt, {"roles": 0, "bytes": 0})
        st_d["roles"] += 1
        st_d["bytes"] += E * d_b
    expert_bytes = cur_off

    out.mkdir(parents=True, exist_ok=True)
    expert_part = out / "experts.bin.part"
    with open(expert_part, "wb") as ef:
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(ef.fileno(), 0, expert_bytes)
            except OSError:
                ef.truncate(expert_bytes)
        else:
            ef.truncate(expert_bytes)
    ctx = {
        "base_file": str(base_file), "out_file": str(expert_part), "chunk": 8, "E": E, "ff": ff, "latent": latent,
        "base_blob": base_blob, "base_gate": base_gate, "base_up": base_up, "base_down": base_down,
        "layer_specs": layer_specs, "tier": expert_tier,
    }
    tasks = [(l, e0) for l in range(n_moe) for e0 in range(0, E, 8)]
    import multiprocessing as mp
    workers = max(1, min(16, int(os.environ.get("HY4_DERIVE_WORKERS", (os.cpu_count() or 4) - 1))))
    chunks_per_layer = len(range(0, E, 8))
    done_per_layer = [0] * n_moe
    with mp.get_context("fork").Pool(workers, initializer=_derived_worker_init, initargs=(ctx,)) as pool:
        for l, e0 in pool.imap_unordered(_derived_worker_task, tasks, chunksize=1):
            done_per_layer[l] += 1
            if done_per_layer[l] == chunks_per_layer:
                sp = layer_specs[l]
                finished = sum(1 for x in done_per_layer if x == chunks_per_layer)
                print(f"hy41flash-native: derived {expert_tier} layer blk.{sp['block']} "
                      f"(gu={sp['gu_tier']}, down={sp['d_tier']}) ({finished}/{n_moe})", flush=True)
    expert_part.replace(out / "experts.bin")
    fmt_name, type_id, _, _ = EXPERT_FORMATS[expert_tier]
    mixed = len(format_stats) > 1
    fmt_desc = ", ".join(f"{k}:{v['roles']}r" for k, v in sorted(format_stats.items()))
    layouts = ["# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
               f"(n_expert {E}, expert_embd {latent}, expert_ff {ff}, total {expert_bytes}; "
               f"expert_tier {expert_tier}, format={'mixed(' + fmt_desc + ')' if mixed else fmt_name + '=' + str(type_id)})"]
    for sp in layer_specs:
        layouts.append(f"{sp['layer']} {sp['gu_type']} {sp['d_type']} {sp['offset']} {sp['blob']}")
    (out / "native_experts.txt").write_text("\n".join(layouts) + "\n", encoding="utf-8")
    # Reuse dense/PLE/meta/tokenizer from the base pack via symlinks (hardlink/copy fallback).
    for name in ("tensors.bin", "tensors.txt", "model.meta"):
        src = base / name
        if not src.is_file():
            raise FileNotFoundError(f"--from-pack lacks {src}")
        _link_or_copy(src, out / name)
    tok_src, tok_dst = base / "tokenizer", out / "tokenizer"
    if tok_src.is_dir():
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)
    if (base / "LICENSE").is_file():
        shutil.copyfile(base / "LICENSE", out / "LICENSE")
    dfly_src, dfly_dst = base / "dfly", out / "dfly"
    if (bm.get("drafter") is not None) and dfly_src.is_dir():
        if dfly_dst.exists():
            shutil.rmtree(dfly_dst)
        dfly_dst.mkdir(parents=True, exist_ok=True)
        for name in ("tensors.bin", "tensors.txt", "config.txt"):
            src = dfly_src / name
            if not src.is_file():
                raise FileNotFoundError(f"--from-pack lacks {src}")
            _link_or_copy(src, dfly_dst / name)
    base_files = {f["path"]: f for f in bm.get("files") or []}
    files = []
    for p in [out / "model.meta", out / "tensors.txt", out / "tensors.bin", out / "experts.bin",
              out / "native_experts.txt"]:
        rec = {"path": p.name, "bytes": p.stat().st_size}
        if hash_files:
            if p.name in ("experts.bin", "native_experts.txt"):
                rec["sha256"] = _sha256(p)
            elif p.name in base_files and base_files[p.name].get("sha256") and base_files[p.name].get("bytes") == rec["bytes"]:
                rec["sha256"] = base_files[p.name]["sha256"]
            else:
                rec["sha256"] = _sha256(p)
        files.append(rec)
    if (out / "LICENSE").is_file():
        rec = {"path": "LICENSE", "bytes": (out / "LICENSE").stat().st_size}
        if hash_files:
            rec["sha256"] = _sha256(out / "LICENSE")
        files.append(rec)
    for p in sorted(tok_dst.iterdir()) if tok_dst.is_dir() else []:
        if p.is_file():
            rel = p.relative_to(out).as_posix()
            rec = {"path": rel, "bytes": p.stat().st_size}
            if hash_files:
                rec["sha256"] = _sha256(p)
            files.append(rec)
    if dfly_dst.is_dir():
        for name in ("tensors.txt", "tensors.bin", "config.txt"):
            p = dfly_dst / name
            rel = f"dfly/{name}"
            rec = {"path": rel, "bytes": p.stat().st_size}
            if hash_files:
                rec["sha256"] = (base_files[rel]["sha256"]
                                 if rel in base_files and base_files[rel].get("sha256")
                                 and base_files[rel].get("bytes") == rec["bytes"]
                                 else _sha256(p))
            files.append(rec)
    man = copy.deepcopy(bm)
    man["created"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man["derived_from"] = {
        "pack": base.name,
        "manifest_sha256": base_man_sha,
        "experts_format": "MXFP4",
        "method": (f"sensitivity-aware mixed-precision {expert_tier} ({fmt_desc}) from this pack's own MXFP4 "
                   "experts with MSE-optimal clipped affine quantization; boundary MoE layers and interior "
                   "sparse/DFly down_proj protected; dense, Engram, DFly2.1 drafter and tokenizer unchanged"
                   if mixed else
                   f"derived {expert_tier} ({fmt_name}) from this pack's own MXFP4 experts"),
    }
    man["quantization"]["experts"] = (
        f"XeWay mixed {expert_tier} ({fmt_desc}): sensitivity-aware MSE-optimal clipped group-128 AutoRound "
        f"formats derived from this checkpoint's own MXFP4 experts (boundary MoE layers and interior sparse/DFly "
        f"down_proj protected)" if mixed else
        f"{expert_tier} ({fmt_name}, type {type_id}): derived by XeWay's native writer from this checkpoint's own "
        f"MXFP4 experts (MSE-optimal clipped {fmt_name})" if expert_tier in ("INT3", "INT2") else
        f"{expert_tier} ({fmt_name}, type {type_id}): derived by XeWay's native writer from this checkpoint's own "
        f"MXFP4 experts (dequantized then quantized to {fmt_name})"
    )
    blobs = [int(sp["blob"]) for sp in layer_specs] or [0]
    man["experts"] = {
        "file": "experts.bin", "layout": "native_experts.txt", "format": expert_tier,
        "engine_format": "mixed" if mixed else fmt_name,
        "primary_format": fmt_name, "type_id": type_id,
        "formats": format_stats,
        "layers": n_moe, "experts_per_layer": E,
        "bytes": expert_bytes, "blob_bytes": max(blobs), "min_blob_bytes": min(blobs),
    }
    man["files"] = files
    payload = sum(int(f["bytes"]) for f in files)
    total = payload
    for _ in range(4):
        man["total_bytes"] = total
        text = json.dumps(man, indent=2) + "\n"
        actual = payload + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    man["total_bytes"] = total
    (out / "xeway_model.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def build_pack(model_dir: pathlib.Path, out_dir: pathlib.Path, *, hash_files: bool = True,
               expert_tier: str = "MXFP4", reuse_pack: pathlib.Path | None = None,
               repository: str = "", revision: str = "",
               engram_format: str = "Q8_0", embed_format: str = "Q8_0",
               include_vision: bool = True) -> dict:
    w = PlainPackWriter(model_dir, out_dir, hash_files=hash_files, expert_tier=expert_tier,
                        reuse_pack=reuse_pack, repository=repository, revision=revision,
                        engram_format=engram_format, embed_format=embed_format,
                        include_vision=include_vision)
    w.plan_hy4()
    w.plan_dfly()
    if include_vision:
        w.plan_vision()
    return w.finish()


def attach_dfly(pack_dir: pathlib.Path, source_dir: pathlib.Path, *, hash_files: bool = True) -> dict:
    """Write a DFly2.1 drafter sidecar into an existing native pack and update its manifest (main files untouched)."""
    pack = pathlib.Path(pack_dir)
    manifest_path = pack / "xeway_model.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{pack}: no xeway_model.json")
    w = PlainPackWriter(pathlib.Path(source_dir), pack, hash_files=hash_files)
    w.plan_dfly()
    if w.dfly_meta is None:
        raise ValueError(f"{source_dir}: checkpoint has no DFly drafter weights/config")
    drafter = w.write_dfly()
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = [f for f in man.get("files", []) if not str(f.get("path", "")).startswith("dfly/")]
    for p in (pack / "dfly" / "tensors.txt", pack / "dfly" / "tensors.bin",
              pack / "dfly" / "config.txt"):
        rec = {"path": p.relative_to(pack).as_posix(), "bytes": p.stat().st_size}
        if hash_files:
            rec["sha256"] = w.dfly_sha256 if p.name == "tensors.bin" else _sha256(p)
        files.append(rec)
    man["drafter"] = drafter
    man["files"] = files
    payload = sum(int(f["bytes"]) for f in files)
    total = payload
    for _ in range(4):
        man["total_bytes"] = total
        text = json.dumps(man, indent=2) + "\n"
        actual = payload + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    man["total_bytes"] = total
    manifest_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def attach_vision(pack_dir: pathlib.Path, source_dir: pathlib.Path, *, hash_files: bool = True) -> dict:
    """Write the native vision store (vision.bin + vision.txt) into an existing native pack and update its manifest."""
    pack = pathlib.Path(pack_dir)
    manifest_path = pack / "xeway_model.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{pack}: no xeway_model.json")
    w = PlainPackWriter(pathlib.Path(source_dir), pack, hash_files=hash_files, include_vision=True)
    if not w.plan_vision():
        raise ValueError(f"{source_dir}: checkpoint has no vit.* vision tower/config")
    vision = w.write_vision()
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = [f for f in man.get("files", []) if str(f.get("path", "")) not in ("vision.bin", "vision.txt")]
    for name in ("vision.bin", "vision.txt"):
        p = pack / name
        rec = {"path": name, "bytes": p.stat().st_size}
        if hash_files:
            rec["sha256"] = w.vision_sha256 if name == "vision.bin" else _sha256(p)
        files.append(rec)
    man["vision"] = vision
    man["files"] = files
    payload = sum(int(f["bytes"]) for f in files)
    total = payload
    for _ in range(4):
        man["total_bytes"] = total
        text = json.dumps(man, indent=2) + "\n"
        actual = payload + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    man["total_bytes"] = total
    manifest_path.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, default=None, help="Hy4.1-Flash safetensors checkpoint directory")
    ap.add_argument("--from-pack", type=pathlib.Path, default=None,
                    help="derive a tier or upgrade tensors.bin to Q8_0 from an existing MXFP4 pack")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="native pack output directory")
    ap.add_argument("--repository", default="intel-ai/Hy4.1-flash-MXFP4-AutoRound")
    ap.add_argument("--revision", default="")
    ap.add_argument("--expert-tier", choices=tuple(EXPERT_FORMATS), default="MXFP4")
    ap.add_argument("--engram-format", choices=("Q8_0", "BF16"), default="Q8_0",
                    help="target format for streamed per_layer_token_embd.weight (default: Q8_0)")
    ap.add_argument("--embed-format", choices=("Q8_0", "BF16"), default="Q8_0",
                    help="target format for token_embd.weight (default: Q8_0)")
    ap.add_argument("--upgrade-tensors-only", action="store_true",
                    help="with --from-pack --expert-tier MXFP4: upgrade tensors.bin even if experts.bin is not yet present")
    ap.add_argument("--reuse-pack", type=pathlib.Path, default=None,
                    help="existing same-source pack whose dense/PLE/tokenizer files are reused (symlinked)")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 in the manifest")
    ap.add_argument("--no-vision", action="store_true", help="skip the vit.* vision tower export (text-only pack)")
    ap.add_argument("--attach-dfly", action="store_true",
                    help="with --model SOURCE_DIR and --out PACK: add the DFly2.1 drafter sidecar to an existing pack")
    ap.add_argument("--attach-vision", action="store_true",
                    help="with --model SOURCE_DIR and --out PACK: add vision.bin + vision.txt to an existing pack")
    args = ap.parse_args()
    if args.attach_dfly:
        if args.model is None:
            ap.error("--attach-dfly needs --model SOURCE_DIR")
        man = attach_dfly(args.out, args.model, hash_files=not args.no_hash)
        print(json.dumps({"format": man["format"], "drafter": man.get("drafter"),
                          "total_bytes": man["total_bytes"]}, indent=2))
        return 0
    if args.attach_vision:
        if args.model is None:
            ap.error("--attach-vision needs --model SOURCE_DIR")
        man = attach_vision(args.out, args.model, hash_files=not args.no_hash)
        print(json.dumps({"format": man["format"], "vision": man.get("vision"),
                          "total_bytes": man["total_bytes"]}, indent=2))
        return 0
    if args.from_pack is not None:
        if args.model is not None or args.reuse_pack is not None:
            ap.error("--from-pack cannot be combined with --model or --reuse-pack")
        if args.expert_tier == "MXFP4":
            man = upgrade_pack_tensors_q8(args.from_pack, args.out,
                                          engram_format=args.engram_format,
                                          embed_format=args.embed_format,
                                          hash_files=not args.no_hash,
                                          require_experts=not args.upgrade_tensors_only)
        else:
            man = build_derived_pack(args.from_pack, args.out, expert_tier=args.expert_tier,
                                     hash_files=not args.no_hash)
    else:
        if args.model is None:
            ap.error("--model is required unless --from-pack is given")
        man = build_pack(args.model, args.out, hash_files=not args.no_hash, expert_tier=args.expert_tier,
                         reuse_pack=args.reuse_pack, repository=args.repository, revision=args.revision,
                         engram_format=args.engram_format, embed_format=args.embed_format,
                         include_vision=not args.no_vision)
    print(json.dumps({"format": man["format"], "tier": args.expert_tier,
                      "experts": man["experts"], "tensor_store": man["tensor_store"],
                      "ple": man["ple"], "total_bytes": man["total_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
