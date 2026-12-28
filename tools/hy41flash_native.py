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

No GGUF weight or metadata shard is written and no other model's weights, quantization or Engram table are used.
"""
from __future__ import annotations

import argparse
import datetime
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
DFLY_PREFIX = "model.dfly_layers."
DFLY_TENSOR_PREFIX = "dfly."
ALIGN = 64
ARCH = "hy_v4_flash"
ENGRAM_SEED_STRIDE = 10007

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
                 repository: str = "", revision: str = ""):
        self.dir = pathlib.Path(ckpt)
        self.out = pathlib.Path(out_dir)
        self.hash_files = hash_files
        if expert_tier not in EXPERT_FORMATS:
            raise ValueError(f"unsupported expert tier {expert_tier!r}")
        self.expert_tier = expert_tier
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

        def row_bytes(cols):
            _, _, b, sz = EXPERT_FORMATS[tiers]
            if cols % b:
                raise ValueError(f"{tiers} expert rows need width % {b} == 0, got {cols}")
            return (cols // b) * sz

        per_role = {"gate": row_bytes(latent) * ff, "up": row_bytes(latent) * ff,
                    "down": row_bytes(ff) * latent}
        blob_bytes = sum(per_role.values())
        self.expert_rows = []
        out_path = self.out / "experts.bin"
        tmp = out_path.with_suffix(".bin.part")
        with open(tmp, "wb") as raw_f:
            wf = HashWriter(raw_f, self.hash_files)
            for li, l in enumerate(moe_layers):
                off = li * blob_bytes * n_expert
                self.expert_rows.append({"layer": li, "block": l, "offset": off, "blob": blob_bytes})
                p = f"model.layers.{l}.mlp.experts."
                sh_gu = list(self.src.where[p + "gate_up_proj.weight_scale"][2])
                sh_d = list(self.src.where[p + "down_proj.weight_scale"][2])
                wp_gu = self.src.view(p + "gate_up_proj.weight_packed", "<u1", gsh)
                ws_gu = self.src.view(p + "gate_up_proj.weight_scale", "<u1", sh_gu)
                wp_d = self.src.view(p + "down_proj.weight_packed", "<u1", dsh)
                ws_d = self.src.view(p + "down_proj.weight_scale", "<u1", sh_d)
                for e in range(n_expert):
                    if tiers == "MXFP4":
                        gu_p = np.ascontiguousarray(wp_gu[e])
                        gu_s = np.ascontiguousarray(ws_gu[e])
                        gate = np.ascontiguousarray(N.mxfp4_packed_to_blocks(gu_p[:ff], gu_s[:ff]))
                        up = np.ascontiguousarray(N.mxfp4_packed_to_blocks(gu_p[ff:2 * ff], gu_s[ff:2 * ff]))
                        down = np.ascontiguousarray(N.mxfp4_packed_to_blocks(np.ascontiguousarray(wp_d[e]),
                                                                             np.ascontiguousarray(ws_d[e])))
                        wf.write(gate.tobytes()); wf.write(up.tobytes()); wf.write(down.tobytes())
                    else:
                        gu_f = _mxfp4_decode(np.ascontiguousarray(wp_gu[e]), np.ascontiguousarray(ws_gu[e]))
                        gate_f, up_f = gu_f[:ff], gu_f[ff:2 * ff]
                        down_f = _mxfp4_decode(np.ascontiguousarray(wp_d[e]), np.ascontiguousarray(ws_d[e]))
                        if tiers == "INT4":
                            qf = autoround4_rows_from_f32
                        elif tiers == "INT3":
                            qf = N.autoround3_rows
                        else:
                            qf = N.autoround2_rows
                        gate = qf(gate_f); up = qf(up_f); down = qf(down_f)
                        if gate.nbytes != per_role["gate"] or up.nbytes != per_role["up"] or down.nbytes != per_role["down"]:
                            raise RuntimeError(f"layer {l} expert {e}: quantized sizes disagree")
                        wf.write(gate.tobytes()); wf.write(up.tobytes()); wf.write(down.tobytes())
                print(f"hy41flash-native: packed experts layer {l} ({li + 1}/{len(moe_layers)})", flush=True)
            self.expert_file_bytes = raw_f.tell()
            self.expert_sha256 = wf.hexdigest()
        tmp.replace(out_path)
        self.expert_type_id = type_id
        self.expert_fmt_name = fmt_name
        self.expert_layers = moe_layers
        layouts = ["# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
                   f"(n_expert {n_expert}, expert_embd {latent}, expert_ff {ff}, total {self.expert_file_bytes}; "
                   f"expert_tier {tiers}, format={fmt_name}={type_id})"]
        for row in self.expert_rows:
            layouts.append(f"{row['layer']} {type_id} {type_id} {row['offset']} {row['blob']}")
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
        created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        manifest = {
            "format": FORMAT,
            "version": 1,
            "created": created,
            "architecture": ARCH,
            "source": {"repository": self.repo, "revision": self.rev, "checkpoint": str(self.dir)},
            "geometry": self.geometry,
            "quantization": {
                "experts": (f"{tier} ({self.expert_fmt_name}, type {self.expert_type_id}): "
                            + ("lossless repack of this checkpoint's own compressed-tensors MXFP4 experts"
                               if tier == "MXFP4" else
                               f"derived by XeWay's native writer from this checkpoint's own MXFP4 experts "
                               f"(dequantized then quantized to {self.expert_fmt_name})")),
                "dense": "Q8_0 dense projections; F32/BF16 exact small tensors; embedding BF16; head Q8_0",
                "engram": "BF16 Engram table from this checkpoint's own per-layer embeddings (tensor store)",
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
                "engine_format": self.expert_fmt_name, "type_id": self.expert_type_id,
                "layers": len(self.expert_layers), "experts_per_layer": int(self.tc["n_routed_experts"]),
                "bytes": self.expert_file_bytes, "blob_bytes": self.expert_rows[0]["blob"] if self.expert_rows else 0,
            },
            "ple": {
                "tensor": "per_layer_token_embd.weight", "file": "tensors.bin", "format": "BF16",
                "rows": self.ple_rows, "width": int(self.geometry["engram_head_dim"]), "bytes": self.ple_bytes,
                "streamed": True,
            },
            "vision": {"status": "absent", "note": "native Hy4.1 vision adapter not wired yet; text pack"},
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


def _derived_worker_init(ctx: dict) -> None:
    import multiprocessing  # noqa: F401
    _DERIVED_CTX.clear()
    _DERIVED_CTX.update(ctx)
    _DERIVED_CTX["mm"] = np.memmap(ctx["base_file"], dtype=np.uint8, mode="r")
    _DERIVED_CTX["out_fd"] = os.open(ctx["out_file"], os.O_RDWR)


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
    gate = _derived_quant(C["tier"], mxfp4_blocks_to_f32(gb.reshape(n * ff, -1), n * ff, latent))
    up = _derived_quant(C["tier"], mxfp4_blocks_to_f32(ub.reshape(n * ff, -1), n * ff, latent))
    down = _derived_quant(C["tier"], mxfp4_blocks_to_f32(db.reshape(n * latent, -1), n * latent, ff))
    if gate.nbytes != n * new_gate or up.nbytes != n * new_up or down.nbytes != n * new_down:
        raise RuntimeError(f"layer {l} experts {e0}..{e0 + n - 1}: quantized sizes disagree")
    outb = np.empty((n, new_blob), dtype=np.uint8)
    for j in range(n):
        outb[j, :new_gate] = gate.reshape(-1)[j * new_gate:(j + 1) * new_gate]
        outb[j, new_gate:new_gate + new_up] = up.reshape(-1)[j * new_up:(j + 1) * new_up]
        outb[j, new_gate + new_up:] = down.reshape(-1)[j * new_down:(j + 1) * new_down]
    os.pwrite(C["out_fd"], outb.tobytes(), (l * E + e0) * new_blob)
    return l, e0


def build_derived_pack(base_pack: pathlib.Path, out_dir: pathlib.Path, *, expert_tier: str = "INT4",
                       hash_files: bool = True) -> dict:
    """Build a derived INT4/INT3/INT2 pack from an existing MXFP4 Hy4 pack, reusing dense/PLE/tokenizer via symlinks."""
    import copy
    if expert_tier == "MXFP4":
        raise ValueError("--from-pack builds INT4, INT3 or INT2; MXFP4 comes from the source checkpoint")
    if expert_tier not in EXPERT_FORMATS:
        raise ValueError(f"unsupported expert tier {expert_tier!r}")
    base = pathlib.Path(base_pack)
    out = pathlib.Path(out_dir)
    bm = json.loads((base / "xeway_model.json").read_text(encoding="utf-8"))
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
    new_gate = ff * _row_bytes_for(expert_tier, latent)
    new_up = ff * _row_bytes_for(expert_tier, latent)
    new_down = latent * _row_bytes_for(expert_tier, ff)
    new_blob = new_gate + new_up + new_down
    if int((bm.get("experts") or {}).get("blob_bytes") or 0) != base_blob:
        raise ValueError(f"base pack blob_bytes {bm['experts'].get('blob_bytes')} != {base_blob}")
    base_file = base / "experts.bin"
    if not base_file.is_file():
        raise FileNotFoundError(base_file)
    out.mkdir(parents=True, exist_ok=True)
    expert_part = out / "experts.bin.part"
    total_experts = n_moe * E
    with open(expert_part, "wb") as ef:
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(ef.fileno(), 0, total_experts * new_blob)
            except OSError:
                ef.truncate(total_experts * new_blob)
        else:
            ef.truncate(total_experts * new_blob)
    ctx = {
        "base_file": str(base_file), "out_file": str(expert_part), "chunk": 8, "E": E, "ff": ff, "latent": latent,
        "base_blob": base_blob, "base_gate": base_gate, "base_up": base_up, "base_down": base_down,
        "new_blob": new_blob, "new_gate": new_gate, "new_up": new_up, "new_down": new_down, "tier": expert_tier,
    }
    tasks = [(l, e0) for l in range(n_moe) for e0 in range(0, E, 8)]
    import multiprocessing as mp
    workers = max(1, min(16, (os.cpu_count() or 4) - 1))
    done_per_layer = [0] * n_moe
    with mp.get_context("fork").Pool(workers, initializer=_derived_worker_init, initargs=(ctx,)) as pool:
        for l, e0 in pool.imap_unordered(_derived_worker_task, tasks, chunksize=1):
            done_per_layer[l] += 1
            if done_per_layer[l] == len(range(0, E, 8)):
                print(f"hy41flash-native: derived {expert_tier} experts layer {l} ({sum(1 for x in done_per_layer if x)}/{n_moe})",
                      flush=True)
    expert_part.replace(out / "experts.bin")
    expert_bytes = n_moe * E * new_blob
    _, type_id, _, _ = EXPERT_FORMATS[expert_tier]
    fmt_name = EXPERT_FORMATS[expert_tier][0]
    layouts = ["# xestrata native experts xs1: layer gu_type d_type offset blob_bytes "
               f"(n_expert {E}, expert_embd {latent}, expert_ff {ff}, total {expert_bytes}; "
               f"expert_tier {expert_tier}, format={fmt_name}={type_id})"]
    for l in range(n_moe):
        layouts.append(f"{l} {type_id} {type_id} {l * E * new_blob} {new_blob}")
    (out / "native_experts.txt").write_text("\n".join(layouts) + "\n", encoding="utf-8")
    # Reuse dense/PLE/meta/tokenizer from the base pack via symlinks/copies.
    for name in ("tensors.bin", "tensors.txt", "model.meta"):
        src = base / name
        if not src.is_file():
            raise FileNotFoundError(f"--from-pack lacks {src}")
        dst = out / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src.resolve(), dst)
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
            dst = dfly_dst / name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst)
    base_files = {f["path"]: f for f in bm.get("files") or []}
    files = []
    for p in [out / "model.meta", out / "tensors.txt", out / "tensors.bin", out / "experts.bin",
              out / "native_experts.txt"]:
        rec = {"path": p.name, "bytes": p.stat().st_size}
        if hash_files:
            if p.name == "experts.bin":
                rec["sha256"] = _sha256(p)
            elif p.name == "native_experts.txt":
                rec["sha256"] = _sha256(p)
            elif p.name in base_files and base_files[p.name].get("sha256"):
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
                rec["sha256"] = (_sha256(p) if not base_files.get(rel, {}).get("sha256")
                                 else base_files[rel]["sha256"])
            files.append(rec)
    man = copy.deepcopy(bm)
    man["created"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man["quantization"]["experts"] = (f"{expert_tier} ({fmt_name}, type {type_id}): derived by XeWay's native "
                                      f"writer from this checkpoint's own MXFP4 experts (dequantized then quantized to "
                                      f"{fmt_name})")
    man["experts"] = {
        "file": "experts.bin", "layout": "native_experts.txt", "format": expert_tier,
        "engine_format": fmt_name, "type_id": type_id, "layers": n_moe, "experts_per_layer": E,
        "bytes": expert_bytes, "blob_bytes": new_blob,
    }
    man["files"] = files
    payload = sum(f["bytes"] for f in files)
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
               repository: str = "", revision: str = "") -> dict:
    w = PlainPackWriter(model_dir, out_dir, hash_files=hash_files, expert_tier=expert_tier,
                        reuse_pack=reuse_pack, repository=repository, revision=revision)
    w.plan_hy4()
    w.plan_dfly()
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, default=None, help="Hy4.1-Flash safetensors checkpoint directory")
    ap.add_argument("--from-pack", type=pathlib.Path, default=None,
                    help="build a derived INT4/INT3/INT2 expert tier from an existing MXFP4 pack")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="native pack output directory")
    ap.add_argument("--repository", default="intel-ai/Hy4.1-flash-MXFP4-AutoRound")
    ap.add_argument("--revision", default="")
    ap.add_argument("--expert-tier", choices=tuple(EXPERT_FORMATS), default="MXFP4")
    ap.add_argument("--reuse-pack", type=pathlib.Path, default=None,
                    help="existing same-source pack whose dense/PLE/tokenizer files are reused (symlinked)")
    ap.add_argument("--no-hash", action="store_true", help="skip SHA-256 in the manifest")
    ap.add_argument("--attach-dfly", action="store_true",
                    help="with --model SOURCE_DIR and --out PACK: add the DFly2.1 drafter sidecar to an existing pack")
    args = ap.parse_args()
    if args.attach_dfly:
        if args.model is None:
            ap.error("--attach-dfly needs --model SOURCE_DIR")
        man = attach_dfly(args.out, args.model, hash_files=not args.no_hash)
        print(json.dumps({"format": man["format"], "drafter": man.get("drafter"),
                          "total_bytes": man["total_bytes"]}, indent=2))
        return 0
    if args.from_pack is not None:
        if args.model is not None or args.reuse_pack is not None:
            ap.error("--from-pack cannot be combined with --model or --reuse-pack")
        if args.expert_tier == "MXFP4":
            ap.error("--from-pack needs --expert-tier INT4, INT3 or INT2")
        man = build_derived_pack(args.from_pack, args.out, expert_tier=args.expert_tier,
                                 hash_files=not args.no_hash)
    else:
        if args.model is None:
            ap.error("--model is required unless --from-pack is given")
        man = build_pack(args.model, args.out, hash_files=not args.no_hash, expert_tier=args.expert_tier,
                         reuse_pack=args.reuse_pack, repository=args.repository, revision=args.revision)
    print(json.dumps({"format": man["format"], "tier": args.expert_tier,
                      "experts": man["experts"], "tensor_store": man["tensor_store"],
                      "ple": man["ple"], "total_bytes": man["total_bytes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
