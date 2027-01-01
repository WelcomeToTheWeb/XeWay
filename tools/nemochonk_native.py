# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build a GGUF-free XeWay native pack (v1) for NemoChonk Nano from the Mistral base safetensors.

The base checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) lays its 72 hybrid layer positions out
as 40 NemoChonk blocks (each block is ``[M*][-E]?``) plus one ``mtp_layers.0`` block.  The converter pins
that geometry from ``params.json`` and maps every source tensor to the canonical ``blk.N.*`` names the
XeStrata NemoChonk runner already consumes:

  * dense tensors keep their exact source BF16/F32 bytes with GGUF-order shapes (no re-quantization);
  * an AutoRound W4A16 g64 checkpoint's quantized GDP linears (``.qweight``/``.scales``/``.qzeros`` with
    symmetric 0x77777777 zeros) are repacked row-major into ``AutoRoundG64Rot128`` (34 B per 64 values:
    32 code bytes + fp16 scale, value=(code-8)*scale) and marked as pre-rotated by block-Hadamard H128;
  * routed experts (compressed-tensors MXFP4: ``E.w1/w2.weight`` + ``weight_scale`` per 32 values) are
    repacked losslessly into ggml ``block_mxfp4`` (17 B per 32 values: scale + 16 split_half code bytes)
    and stacked as ``[in, out, experts]`` per layer;
  * the base's BF16 stream logits, decay A_log, retention diagonals and M-layer update ordering are
    transformed exactly as llama.cpp's NemoChonk converter does;
  * the MTP layer is written as ``blk.40.*`` (``block_count 41, nextn_predict_layers 1``) in the same
    tensor store; vision tensors are stored raw in a separate vision store for the later native vision
    wiring, and ``tekken.json`` is copied as the tokenizer source.

Output directory (``--out``):

  xeway_model.json    manifest: format/version, source pins, geometry map, tensor-store summary, hashes
  model.meta          text key/type/value metadata (same keys as the ``nemochonk`` GGUF metadata)
  tensors.bin         canonical tensor payloads, aligned to 64 bytes
  tensors.txt         tensor index: name type shape offset bytes
  vision.bin          raw source vision tensors (BF16/F32) + derived img_break, when the checkpoint has them
  vision.txt          vision tensor index with Pixtral comment metadata: name dtype shape offset bytes
  tokenizer/          tekken.json source plus converted vocab/merges/type/chat template
  LICENSE.md          source license copied when present

No GGUF weight or metadata shard is written.

Usage:
  # base checkpoint (MXFP4 experts, BF16 dense)
  python3 tools/nemochonk_native.py --model /home/webadmin/nemochonk-base --out /home/webadmin/xeway-native-nemochonk-v1 \\
      --repository mistralai/NemoChonk-Nano-95B-A7B-Preview \\
      --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18
  # AutoRound W4A16 g64 checkpoint (gated-delta linears AutoRound, experts MXFP4)
  python3 tools/nemochonk_native.py --model /home/webadmin/nemochonk-autoround-base \\
      --out /home/webadmin/xeway-native-nemochonk-ar-g64-v1 \\
      --repository urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound \\
      --revision 0014ce4321ab80f8347e16149e6bddeae0a8c6de \\
      --base-repository mistralai/NemoChonk-Nano-95B-A7B-Preview \\
      --base-revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import pathlib
import re
import shutil
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))
import autoround_qwen4_native as AR  # noqa: E402
import autoround_qwen4_pack as A  # noqa: E402
import strata_tokenizer as ST  # noqa: E402

FORMAT = "xeway-native-nemochonk-v1"
TENSOR_INDEX_FORMAT = "xeway-tensor-index-v1"
VISION_INDEX_FORMAT = "xeway-native-vision-v1"
PIXTRAL_IMAGE_MEAN = (0.48145467042922974, 0.45782750844955444, 0.40821072459220886)
PIXTRAL_IMAGE_STD = (0.2686295509338379, 0.2613025903701782, 0.27577710151672363)
ALIGN = 64
BLOCK_RE = re.compile(r"[M*][-E]?")
EXPERT_RE = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
MTP_EXPERT_RE = re.compile(r"^mtp_layers\.0\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")
AR_GDP_RE = re.compile(r"^layers\.(\d+)\.attention\.(wq|wk|wv|wo|wo_gate|w_decay|w_beta)\."
                       r"(qweight|scales|qzeros)$")
MTP_RE = re.compile(r"^mtp_layers\.0\.(.+)$")
LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
VISION_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
AUTOROUND_G64_TYPE = "AutoRoundG64Rot128"
AR_GDP_TAILS = {
    "wq": "attn_q.weight",
    "wk": "attn_k.weight",
    "wv": "attn_v.weight",
    "wo": "attn_output.weight",
    "wo_gate": "attn_gate.weight",
    "w_decay": "ssm_alpha.weight",
    "w_beta": "ssm_beta.weight",
}
AR_G64_GROUP = 64
AR_G64_BLOCK_BYTES = 34          # 32 code bytes + 2 fp16 scale bytes
AR_QZEROS_CONSTANT = 0x77777777  # auto_round symmetric zero code (value = (q - 8) * scale)
# Routed-expert tiers: the same AutoRound group-128 formats the other XeWay Native models use.
EXPERT_TIERS = {
    "INT4": {"name": "AutoRound4", "type_id": 0x58530006, "group": 128, "block_bytes": 66, "bits": 4.125},
    "INT3": {"name": "AutoRound3", "type_id": 0x58530008, "group": 128, "block_bytes": 52, "bits": 3.25},
    "INT2": {"name": "AutoRound2", "type_id": 0x58530009, "group": 128, "block_bytes": 36, "bits": 2.25},
}


def expert_role_tier(tier: str, bid: int, role: str, *,
                     mtp_block: int | None,
                     trunk_moe_blocks: list[int],
                     attn_moe_blocks: set[int]) -> str:
    """Select per-layer/per-role expert precision for a NemoChonk native tier.

    Protects the MTP drafter block in lossless MXFP4 across all tiers, and applies sensitivity-aware
    mixed precision for INT3 (boundary MoE layers MXFP4, middle MSE-AutoRound3) and INT2 (boundary
    MoE layers + attention-paired *E down projections MSE-AutoRound3, remaining trunk MSE-AutoRound2).
    """
    if tier == "MXFP4":
        return "MXFP4"
    if mtp_block is not None and bid == mtp_block:
        return "MXFP4"
    boundary = set(trunk_moe_blocks[:2] + trunk_moe_blocks[-2:]) if len(trunk_moe_blocks) >= 6 else set()
    if tier == "INT4":
        return "INT4"
    if tier == "INT3":
        return "MXFP4" if bid in boundary else "INT3"
    if tier == "INT2":
        if bid in boundary:
            return "INT3"
        if role == "down" and bid in attn_moe_blocks:
            return "INT3"
        return "INT2"
    raise ValueError(f"unknown expert tier {tier!r}")

# Dense / embed / head tensors that engine/src/core/nemochonk.cpp loads as Q8_0 matrices (mat/mat_q8/embd_dev).
# Small/vector tensors loaded via vec() (norms, biases, hc_*, ssm_conv1d/dt/a, ffn_gate_inp router, nextn norms)
# and AutoRoundG64Rot128 GDP linears are never quantized here.
Q8_DENSE_NAMES = frozenset({"token_embd.weight", "output.weight"})
Q8_DENSE_SUFFIXES = (
    ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
    ".indexer.attn_q_b.weight", ".indexer.attn_k.weight", ".indexer.proj.weight",
    ".ffn_up.weight", ".ffn_down.weight",
    ".ffn_latent_down.weight", ".ffn_latent_up.weight",
    ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
    ".nextn.eh_proj.weight",
)


def is_q8_dense_eligible(name: str, dtype: str, gguf_shape: list[int]) -> bool:
    """True when a canonical NemoChonk tensor can be pre-packed as GGML Q8_0 without changing vec()/GDP tensors."""
    if dtype not in ("BF16", "F16", "F32") or len(gguf_shape) != 2:
        return False
    cols, rows = int(gguf_shape[0]), int(gguf_shape[1])
    if cols <= 0 or rows <= 0 or cols % 32 != 0:
        return False
    return name in Q8_DENSE_NAMES or name.endswith(Q8_DENSE_SUFFIXES)


def quantize_raw_rows_q8_0(raw: np.ndarray, src_dtype: str, rows: int, cols: int,
                           out_dst: np.ndarray | None = None, *, chunk_rows: int = 4096) -> np.ndarray:
    """Convert row-major BF16/F16/F32 byte buffer [rows, cols] to GGML Q8_0 rows [rows, cols/32 * 34]."""
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 needs cols % 32 == 0, got {cols}")
    in_row = cols * _source_itemsize(src_dtype)
    out_row = (cols // 32) * 34
    if raw.size != rows * in_row:
        raise ValueError(f"Q8_0 input bytes {raw.size} != expected {rows * in_row} for {src_dtype} [{rows},{cols}]")
    dst = out_dst if out_dst is not None else np.empty(rows * out_row, dtype=np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        w = _f32(raw[r0 * in_row:r1 * in_row], src_dtype).reshape(r1 - r0, cols)
        q = A.q8_0_rows(w).reshape(-1)
        dst[r0 * out_row:r1 * out_row] = q
    return dst
MXFP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


@dataclass
class Geometry:
    pattern: str
    blocks: list[str]
    block_ids: list[int]              # one block id per source layer position
    mtp_block: int | None = None

    @property
    def trunk_blocks(self) -> int:
        return len(self.blocks)

    @property
    def block_count(self) -> int:
        return self.trunk_blocks + (1 if self.mtp_block is not None else 0)

    def block(self, bid: int) -> str:
        if bid == self.mtp_block:
            return "*E"
        return self.blocks[bid]

    def source_positions(self) -> list[dict]:
        return [{"position": i, "block": block_id, "kind": self.block(block_id)}
                for i, block_id in enumerate(self.block_ids)]


def parse_geometry(params: dict, include_mtp: bool = True) -> Geometry:
    """Resolve the 72-position base layer pattern into NemoChonk's 40 blocks (+ optional MTP block)."""
    if "hybrid_layer_pattern" not in params or "n_layers" not in params:
        raise ValueError("params.json: missing hybrid_layer_pattern or n_layers")
    pattern = str(params["hybrid_layer_pattern"])
    n_layers = int(params["n_layers"])
    if len(pattern) != n_layers:
        raise ValueError(f"hybrid_layer_pattern length {len(pattern)} != n_layers {n_layers}")
    blocks = BLOCK_RE.findall(pattern)
    if "".join(blocks) != pattern:
        raise ValueError(f"invalid hybrid_layer_pattern: {pattern!r}")
    block_ids = [bid for bid, block in enumerate(blocks) for _ in block]
    if len(block_ids) != n_layers:
        raise ValueError("geometry mapping did not cover every source position")
    gdp = params.get("gdp") or {}
    if int(gdp.get("num_householder", 0)) != 3:
        raise ValueError("NemoChonk native pack expects gdp.num_householder == 3")
    if float(params.get("squared_relu_tanh_clamp_scale", 0.0)) != 16.0:
        raise ValueError("NemoChonk native pack expects squared_relu_tanh_clamp_scale == 16")
    mtp = params.get("mtp")
    mtp_block = len(blocks) if (include_mtp and mtp) else None
    if mtp_block is not None:
        if mtp.get("n_layers") != 1 or not mtp.get("is_moe") or mtp.get("norm_strategy") != "megatron":
            raise ValueError("NemoChonk native pack expects one MTP MoE layer with Megatron norms")
    return Geometry(pattern=pattern, blocks=blocks, block_ids=block_ids, mtp_block=mtp_block)


def normalize_source_name(name: str) -> str:
    """llama.cpp's NemoChonk filter_tensors suffix normalization."""
    if name.endswith((".read_logit", ".write_logit", ".retention_logit", ".A_log")):
        return name + ".weight"
    if name.endswith((".dt_bias", ".router_biases")):
        return name + ".bias"
    return name


def layer_rest_to_gguf(rest: str, block: str) -> tuple[str, str] | None:
    """Map a NemoChonk source layer suffix to (target tail, transform kind), or None for unmapped."""
    table = {
        "attention_norm.weight": ("attn_norm.weight", "copy"),
        "ffn_norm.weight": ("ffn_norm.weight", "copy"),
        "attention_connection.reader.read_logit.weight": ("hc_attn_read.weight", "sigmoid"),
        "attention_connection.writer.write_logit.weight": ("hc_attn_write.weight", "write"),
        "attention_connection.writer.discount.retention_logit.weight": ("hc_attn_mix.weight", "retention"),
        "ffn_connection.reader.read_logit.weight": ("hc_ffn_read.weight", "sigmoid"),
        "ffn_connection.writer.write_logit.weight": ("hc_ffn_write.weight", "write"),
        "ffn_connection.writer.discount.retention_logit.weight": ("hc_ffn_mix.weight", "retention"),
        "shortcut_moe_reader.read_logit.weight": ("hc_moe_read.weight", "sigmoid"),
        "shortcut_moe_pre_norm.weight": ("ffn_pre_exp_norm.weight", "copy"),
        "attention.wq.weight": ("attn_q.weight", "copy"),
        "attention.wk.weight": ("attn_k.weight", "reorder" if "M" in block else "copy"),
        "attention.wv.weight": ("attn_v.weight", "reorder" if "M" in block else "copy"),
        "attention.wo.weight": ("attn_output.weight", "copy"),
        "attention.wo_gate.weight": ("attn_gate.weight", "copy"),
        "attention.w_decay.weight": ("ssm_alpha.weight", "copy"),
        "attention.w_beta.weight": ("ssm_beta.weight", "reorder" if "M" in block else "copy"),
        "attention.decay.A_log.weight": ("ssm_a.weight", "neg_exp"),
        "attention.decay.dt_bias.bias": ("ssm_dt.bias", "copy"),
        "attention.o_norm.weight": ("ssm_norm.weight", "copy"),
        "attention.indexer.wq_b.weight": ("indexer.attn_q_b.weight", "copy"),
        "attention.indexer.wk.weight": ("indexer.attn_k.weight", "copy"),
        "attention.indexer.weights_proj.weight": ("indexer.proj.weight", "copy"),
        "attention.indexer.q_input_norm.weight": ("indexer.q_norm.weight", "copy"),
        "attention.indexer.q_input_norm.bias": ("indexer.q_norm.bias", "copy"),
        "attention.indexer.k_norm.weight": ("indexer.k_norm.weight", "copy"),
        "attention.indexer.k_norm.bias": ("indexer.k_norm.bias", "copy"),
        "ffn.ffn.w1.weight": ("ffn_up.weight", "copy"),
        "ffn.ffn.w2.weight": ("ffn_down.weight", "copy"),
        "shared_experts.w1.weight": ("ffn_up_shexp.weight", "copy"),
        "shared_experts.w2.weight": ("ffn_down_shexp.weight", "copy"),
        "routed_expert_down_proj.weight": ("ffn_latent_down.weight", "copy"),
        "routed_expert_up_proj.weight": ("ffn_latent_up.weight", "copy"),
        "routed_expert_norm.weight": ("ffn_routed_norm.weight", "copy"),
        "gate.weight": ("ffn_gate_inp.weight", "copy"),
        "router_biases.bias": ("exp_probs_b.bias", "copy"),
    }
    return table.get(rest)


def global_name_to_gguf(name: str, mtp_block: int | None) -> tuple[int | None, str, str] | None:
    table = {
        "tok_embeddings.weight": (None, "token_embd.weight", "copy"),
        "output.weight": (None, "output.weight", "copy"),
        "norm.weight": (None, "output_norm.weight", "copy"),
        "wide_residual_readout.read_logit.weight": (None, "hc_head_read.weight", "sigmoid"),
    }
    if name in table:
        return table[name]
    if mtp_block is not None:
        mtp_table = {
            "mtp_linear.weight": ("eh_proj.weight", "copy"),
            "mtp_norm_e.weight": ("enorm.weight", "copy"),
            "mtp_norm_h.weight": ("hnorm.weight", "copy"),
            "mtp_norm.weight": ("shared_head_norm.weight", "copy"),
        }
        if name in mtp_table:
            tail, kind = mtp_table[name]
            return mtp_block, f"nextn.{tail}", kind
    return None


@dataclass
class Target:
    name: str
    dtype: str             # GGUF type name (F32, BF16, MXFP4, ...)
    shape: list[int]       # GGUF order (dim 0 varies fastest)
    nbytes: int
    kind: str              # copy / sigmoid / write / retention / neg_exp / reorder / conv_fuse / experts
    source: object = None
    offset: int = 0

    def index_shape(self) -> str:
        return ",".join(str(x) for x in self.shape)


def _shape_bytes(shape: list[int], item: int) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * item


def _source_itemsize(dtype: str) -> int:
    return {"BF16": 2, "F16": 2, "F32": 4}[dtype]


def _f32(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return A.bf16_to_f32(raw)
    if dtype == "F16":
        return np.asarray(raw.view("<f2"), dtype=np.float32)
    if dtype == "F32":
        return np.asarray(raw.view("<f4"), dtype=np.float32).copy()
    raise ValueError(f"unsupported float dtype {dtype}")


def reorder_updates(raw: np.ndarray, dtype: str, shape: list[int], params: dict) -> bytes:
    """llama.cpp NemoChonk _reorder_updates: head-major -> update-major over (n_qk_heads, num_householder)."""
    gdp = params.get("gdp") or {}
    heads = int(gdp["n_qk_heads"])
    updates = int(gdp["num_householder"])
    rows, cols = int(shape[0]), int(shape[1])
    if rows % (heads * updates):
        raise ValueError(f"reorder weight shape {shape} not divisible by {heads}x{updates}")
    unit = _source_itemsize(dtype)
    buf = (np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview))
           else np.ascontiguousarray(raw, dtype=np.uint8))
    arr = buf.view(np.dtype(f"<u{unit}")).reshape(rows, cols)
    arr = arr.reshape(heads, updates, rows // (heads * updates), cols).swapaxes(0, 1).reshape(rows, cols)
    return np.ascontiguousarray(arr).view(np.uint8).tobytes()


def reorder_row_perm(rows: int, cols: int, params: dict) -> np.ndarray:
    """Permutation of output rows for NemoChonk's M-layer wk/wv/w_beta update ordering."""
    gdp = params.get("gdp") or {}
    heads = int(gdp["n_qk_heads"])
    updates = int(gdp["num_householder"])
    if rows <= 0 or rows % (heads * updates):
        raise ValueError(f"reorder rows {rows} not divisible by {heads}x{updates}")
    inner = rows // (heads * updates)
    return np.arange(rows, dtype=np.int64).reshape(heads, updates, inner).swapaxes(0, 1).reshape(rows)


def autoround_g64_rot_rows(qweight: np.ndarray, scales: np.ndarray, qzeros: np.ndarray,
                           row_perm: np.ndarray | None = None) -> np.ndarray:
    """AutoRound auto_gptq g64 symmetric int4 weights -> row-major AutoRoundG64Rot128 payload.

    The AutoRound export stores ``qweight`` int32 ``[in/8, out]`` (8 codes per word along the input,
    lowest code first), ``scales`` fp16 ``[in/64, out]``, and symmetric ``qzeros`` int32 ``[in/64, out/8]``
    all ``0x77777777``.  The row layout written here is ``[out, in/64, 34]``: each 64-value group is the
    32 code bytes of its 8 little-endian words (code 2j low nibble, code 2j+1 high nibble) followed by its
    2-byte fp16 scale.  Value = (code - 8) * scale.  The weights in this checkpoint are pre-rotated
    ``W' = W R`` with R block-diagonal normalized Sylvester Hadamard H128 along the input; the runtime
    must rotate activations by R (H128) before the product.  ``row_perm`` applies NemoChonk's M-layer
    output-row update reordering to wk/wv/w_beta, matching the base converter's ``reorder_updates``.
    """
    qw = np.ascontiguousarray(qweight, dtype="<i4")
    sc = np.ascontiguousarray(scales, dtype="<f2")
    qz = np.ascontiguousarray(qzeros, dtype="<i4")
    if qw.ndim != 2 or sc.ndim != 2 or qz.ndim != 2:
        raise ValueError("AutoRound g64 qweight/scales/qzeros must be 2-D")
    words, out_dim = qw.shape
    in_dim = words * 8
    if in_dim <= 0 or in_dim % AR_G64_GROUP:
        raise ValueError(f"AutoRound g64 input width {in_dim} is not a positive multiple of {AR_G64_GROUP}")
    groups = in_dim // AR_G64_GROUP
    if sc.shape != (groups, out_dim):
        raise ValueError(f"AutoRound g64 scales shape {sc.shape}, expected {(groups, out_dim)}")
    if out_dim % 8:
        raise ValueError(f"AutoRound g64 output width {out_dim} is not a multiple of 8")
    if qz.shape != (groups, out_dim // 8):
        raise ValueError(f"AutoRound g64 qzeros shape {qz.shape}, expected {(groups, out_dim // 8)}")
    if not np.all(qz == np.int32(AR_QZEROS_CONSTANT)):
        raise ValueError("AutoRound g64 qzeros must be symmetric 0x77777777 everywhere")
    if row_perm is not None:
        perm = np.asarray(row_perm, dtype=np.int64)
        if perm.shape != (out_dim,) or not np.array_equal(np.sort(perm), np.arange(out_dim)):
            raise ValueError("AutoRound g64 row permutation has the wrong shape or is not a permutation")
        qw = np.ascontiguousarray(qw[:, perm])
        sc = np.ascontiguousarray(sc[:, perm])
    # [groups, 8 words, out] -> [out, groups, 8 words] -> the 32 code bytes of each group.
    qbytes = np.ascontiguousarray(qw.reshape(groups, 8, out_dim).transpose(2, 0, 1)).view(np.uint8)
    qbytes = qbytes.reshape(out_dim, groups, 32)
    sbytes = np.ascontiguousarray(sc.T).view(np.uint8).reshape(out_dim, groups, 2)
    out = np.empty((out_dim, groups, AR_G64_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, :32] = qbytes
    out[:, :, 32:] = sbytes
    return out


def mxfp4_compressed_to_ggml(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """compressed-tensors even_low MXFP4 -> ggml block_mxfp4 payload (scale byte + 16 split_half bytes).

    packed: [rows, cols/2] U8 (value 2j low nibble, 2j+1 high nibble).
    scale:  [rows, cols/32] U8 E8M0 exponent per 32 values.
    Returns uint8 [rows, cols/32, 17].
    """
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    s = np.ascontiguousarray(scale, dtype=np.uint8)
    if p.ndim != 2 or s.ndim != 2:
        raise ValueError("MXFP4 packed and scale must be 2-D")
    rows, half = p.shape
    cols = half * 2
    if cols % 32:
        raise ValueError(f"MXFP4 row width {cols} is not a multiple of 32")
    nb = cols // 32
    if s.shape != (rows, nb):
        raise ValueError(f"MXFP4 scale shape {s.shape}, expected {(rows, nb)}")
    b = p.reshape(rows, nb, 16)
    vals = np.empty((rows, nb, 32), dtype=np.uint8)
    vals[:, :, 0::2] = b & 0x0F
    vals[:, :, 1::2] = b >> 4
    split_half = (vals[:, :, :16] | (vals[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = s
    out[:, :, 1:] = split_half
    return out


def mxfp4_compressed_to_f32(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """compressed-tensors even_low MXFP4 U8 [rows, cols/2] + E8M0 [rows, cols/32] -> float32 [rows, cols]."""
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    s = np.ascontiguousarray(scale, dtype=np.uint8)
    if p.ndim != 2 or s.ndim != 2:
        raise ValueError("MXFP4 packed and scale must be 2-D")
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


def mxfp4_blocks_to_f32(blob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """ggml block_mxfp4 rows [rows, cols/32, 17] (scale + 16 split_half bytes) -> float32 [rows, cols]."""
    raw = np.ascontiguousarray(blob, dtype=np.uint8)
    if raw.ndim == 1:
        raw = raw.reshape(rows, -1)
    if cols % 32 or raw.shape != (rows, (cols // 32) * 17):
        raise ValueError(f"MXFP4 block blob shape {raw.shape} does not fit [{rows}, {cols}]")
    b = raw.reshape(rows, cols // 32, 17)
    scales = b[:, :, 0]
    qs = b[:, :, 1:]
    codes = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).astype(np.uint8)
    vals = MXFP4_LUT[codes]
    fac = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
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


def quantize_expert_rows(tier: str, w: np.ndarray) -> np.ndarray:
    if tier == "INT4":
        return autoround4_rows_from_f32(w)
    if tier == "INT3":
        return AR.autoround3_rows(w)
    if tier == "INT2":
        return AR.autoround2_rows(w)
    raise ValueError(f"unknown expert tier {tier!r}")


_DERIVE_BASE_MM = None
_DERIVE_OUT_FD = -1


def _derive_worker_init(base_path: str, out_path: str) -> None:
    global _DERIVE_BASE_MM, _DERIVE_OUT_FD
    _DERIVE_BASE_MM = np.memmap(base_path, dtype=np.uint8, mode="r")
    _DERIVE_OUT_FD = os.open(out_path, os.O_RDWR)


def _derive_worker_task(task) -> tuple[str, int, int]:
    (name, rows, cols, e0, e1, base_off, new_off, base_per, new_per, tier) = task
    fmt = EXPERT_TIERS[tier]
    if base_per != rows * (cols // 32) * 17:
        raise ValueError(f"{name}: base expert bytes {base_per} do not fit {rows}x{cols} MXFP4")
    if new_per != rows * (cols // fmt["group"]) * fmt["block_bytes"]:
        raise ValueError(f"{name}: target expert bytes {new_per} do not fit {rows}x{cols} {fmt['name']}")
    mm = _DERIVE_BASE_MM
    for e in range(e0, e1):
        a = base_off + e * base_per
        raw = np.asarray(mm[a:a + base_per], dtype=np.uint8)
        w = mxfp4_blocks_to_f32(raw, rows, cols)
        q = quantize_expert_rows(tier, w)
        if q.nbytes != new_per:
            raise RuntimeError(f"{name} expert {e}: quantized {q.nbytes} bytes, planned {new_per}")
        payload = np.ascontiguousarray(q).tobytes()
        got = os.pwrite(_DERIVE_OUT_FD, payload, new_off + e * new_per)
        if got != len(payload):
            raise RuntimeError(f"{name} expert {e}: short write {got}/{len(payload)}")
    return name, e0, e1


def _parse_tensor_index(path: pathlib.Path) -> list[tuple[str, str, list[int], int, int]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, dtype, shape_s, off_s, bytes_s = line.split()
        out.append((name, dtype, [int(x) for x in shape_s.split(",")], int(off_s), int(bytes_s)))
    return out


def _hardlink_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_file_range(src_fd: int, dst_fd: int, count: int, src_off: int, dst_off: int) -> None:
    remaining, s, d = count, src_off, dst_off
    while remaining > 0:
        try:
            n = os.copy_file_range(src_fd, dst_fd, remaining, s, d)
        except (AttributeError, OSError):
            n = 0
        if n <= 0:
            chunk = os.pread(src_fd, min(remaining, 8 << 20), s)
            if not chunk:
                raise RuntimeError("copy_file_range: unexpected end of source file")
            got = os.pwrite(dst_fd, chunk, d)
            if got != len(chunk):
                raise RuntimeError("copy_file_range: short fallback write")
            n = len(chunk)
        s += n
        d += n
        remaining -= n


def derive_tier_pack(base_dir: pathlib.Path, out_dir: pathlib.Path, tier: str, *,
                     q8_dense: bool = False, hash_files: bool = True) -> dict:
    """Derive a pack from a completed MXFP4 NemoChonk native pack.

    Supports:
    - ``tier="MXFP4", q8_dense=True``: keeps all 29 routed-expert layers' MXFP4 blocks and all
      AutoRoundG64Rot128 GDP linears byte-exact while pre-packing eligible BF16/F16/F32 dense,
      embedding and head matrices as Q8_0 (cutting startup CPU quantization time and disk size).
    - ``tier in ("INT4", "INT3", "INT2")``: decodes the 29 routed-expert layers' MXFP4 tensors
      and quantizes them to the requested AutoRound group-128 format (optionally also pre-packing
      Q8_0 dense when ``q8_dense=True``)."""
    base_dir, out_dir = pathlib.Path(base_dir), pathlib.Path(out_dir)
    if tier != "MXFP4" and tier not in EXPERT_TIERS:
        raise ValueError(f"unsupported expert tier {tier!r}")
    if tier == "MXFP4" and not q8_dense:
        raise ValueError("derive_tier_pack with tier='MXFP4' requires q8_dense=True")
    base_manifest_path = base_dir / "xeway_model.json"
    base_man = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    if base_man.get("format") != FORMAT or base_man.get("architecture") != "nemochonk":
        raise ValueError(f"{base_dir} is not a {FORMAT} pack")
    base_experts = base_man.get("experts") or {}
    if base_experts.get("format") != "MXFP4":
        raise ValueError(f"{base_dir} is not an MXFP4 base pack (experts format {base_experts.get('format')!r})")
    base_man_sha = _sha256(base_manifest_path)
    records = _parse_tensor_index(base_dir / "tensors.txt")
    expert_names = {name for name, dtype, shape, off, nb in records
                    if name.endswith((".ffn_up_exps.weight", ".ffn_down_exps.weight"))}
    if not expert_names:
        raise ValueError(f"{base_dir}: no routed-expert tensors in tensors.txt")
    geom_man = base_man.get("geometry") or {}
    mtp_block = geom_man.get("mtp_block")
    if mtp_block is not None:
        mtp_block = int(mtp_block)
    trunk_kinds = list(geom_man.get("trunk_block_kinds") or [])
    if trunk_kinds:
        trunk_moe_blocks = [i for i, k in enumerate(trunk_kinds) if "E" in k]
        attn_moe_blocks = {i for i, k in enumerate(trunk_kinds) if "*" in k and "E" in k}
    else:
        trunk_moe_blocks = sorted({int(n.split(".")[1]) for n in expert_names
                                   if mtp_block is None or int(n.split(".")[1]) != mtp_block})
        attn_moe_blocks = set()

    out_records = []
    q8_names: set[str] = set()
    expert_plan: dict[str, str] = {}
    format_stats: dict[str, dict[str, int]] = {}
    offset = 0
    expert_bytes = 0
    expert_layers = set()
    for name, dtype, shape, old_off, old_bytes in records:
        if name in expert_names:
            if dtype != "MXFP4":
                raise ValueError(f"{base_dir}: {name} is {dtype}, not MXFP4")
            bid = int(name.split(".")[1])
            role = "up" if name.endswith(".ffn_up_exps.weight") else "down"
            rtier = expert_role_tier(tier, bid, role, mtp_block=mtp_block,
                                     trunk_moe_blocks=trunk_moe_blocks, attn_moe_blocks=attn_moe_blocks)
            expert_plan[name] = rtier
            if rtier == "MXFP4":
                new_dtype, new_bytes = dtype, old_bytes
            else:
                rfmt = EXPERT_TIERS[rtier]
                if int(shape[0]) % rfmt["group"]:
                    raise ValueError(f"{base_dir}: {name} shape {shape} is not a whole {rfmt['name']} row")
                new_dtype = rfmt["name"]
                new_bytes = int(shape[0]) * int(shape[1]) * int(shape[2]) // rfmt["group"] * rfmt["block_bytes"]
            st = format_stats.setdefault(new_dtype, {"tensors": 0, "bytes": 0})
            st["tensors"] += 1
            st["bytes"] += new_bytes
            expert_bytes += new_bytes
            expert_layers.add(str(bid))
        elif q8_dense and is_q8_dense_eligible(name, dtype, shape):
            new_dtype = "Q8_0"
            new_bytes = int(shape[1]) * (int(shape[0]) // 32) * 34
            q8_names.add(name)
        else:
            new_dtype, new_bytes = dtype, old_bytes
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        out_records.append((name, new_dtype, shape, offset, new_bytes, old_off, old_bytes, dtype))
        offset += new_bytes
    total_text = (offset + ALIGN - 1) // ALIGN * ALIGN
    expected_layers = int(base_experts.get("layers") or 0)
    if len(expert_layers) != expected_layers:
        raise ValueError(f"{base_dir}: found {len(expert_layers)} expert layers, manifest says {expected_layers}")

    quant_expert_names = {n for n, rt in expert_plan.items() if rt != "MXFP4"}

    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / "tensors.bin"
    base_bin = base_dir / "tensors.bin"
    out_fd = os.open(out_bin, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    base_fd = os.open(base_bin, os.O_RDONLY)
    try:
        os.ftruncate(out_fd, total_text)
        for name, dtype, shape, new_off, new_bytes, old_off, old_bytes, old_dtype in out_records:
            if name in q8_names or name in quant_expert_names:
                continue
            _copy_file_range(base_fd, out_fd, old_bytes, old_off, new_off)
    finally:
        os.close(out_fd)
        os.close(base_fd)

    if q8_names:
        base_mm = np.memmap(base_bin, dtype=np.uint8, mode="r")
        out_mm = np.memmap(out_bin, dtype=np.uint8, mode="r+")
        try:
            q8_done = 0
            for name, dtype, shape, new_off, new_bytes, old_off, old_bytes, old_dtype in out_records:
                if name not in q8_names:
                    continue
                cols, rows = int(shape[0]), int(shape[1])
                raw = np.asarray(base_mm[old_off:old_off + old_bytes], dtype=np.uint8)
                quantize_raw_rows_q8_0(raw, old_dtype, rows, cols, out_dst=out_mm[new_off:new_off + new_bytes])
                q8_done += 1
                if q8_done % 50 == 0 or q8_done == len(q8_names):
                    print(f"nemochonk-native: quantized Q8_0 dense {q8_done}/{len(q8_names)} tensors", flush=True)
        finally:
            del out_mm
            del base_mm

    if quant_expert_names:
        tasks = []
        chunk_experts = 8
        for name, dtype, shape, new_off, new_bytes, old_off, old_bytes, _ in out_records:
            if name not in quant_expert_names:
                continue
            rtier = expert_plan[name]
            rfmt = EXPERT_TIERS[rtier]
            rows, cols, n_experts = int(shape[1]), int(shape[0]), int(shape[2])
            base_per = old_bytes // n_experts
            new_per = new_bytes // n_experts
            if base_per != rows * (cols // 32) * 17:
                raise ValueError(f"{name}: base bytes {old_bytes} do not fit [{rows},{cols}]x{n_experts} MXFP4")
            if new_per != rows * (cols // rfmt["group"]) * rfmt["block_bytes"]:
                raise ValueError(f"{name}: target bytes {new_bytes} do not fit [{rows},{cols}]x{n_experts}")
            for e0 in range(0, n_experts, chunk_experts):
                tasks.append((name, rows, cols, e0, min(n_experts, e0 + chunk_experts),
                              old_off, new_off, base_per, new_per, rtier))
        workers = max(1, min(16, int(os.environ.get("NC_DERIVE_WORKERS", (os.cpu_count() or 4) - 1))))
        total_chunks: dict[str, int] = {}
        for t in tasks:
            total_chunks[t[0]] = total_chunks.get(t[0], 0) + 1
        done_by_tensor = {name: 0 for name in quant_expert_names}
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_derive_worker_init, initargs=(str(base_bin), str(out_bin))) as pool:
            for name, e0, e1 in pool.imap_unordered(_derive_worker_task, tasks, chunksize=1):
                done_by_tensor[name] += 1
                if done_by_tensor[name] == total_chunks[name]:
                    print(f"nemochonk-native: derived {expert_plan[name]} {name} "
                          f"({done_by_tensor[name]}/{total_chunks[name]} chunks)", flush=True)

    txt = out_dir / "tensors.txt"
    with open(txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("# xeway native tensor index v1 -- generated by tools/nemochonk_native.py\n")
        f.write(f"# tier {tier} from {base_dir.name} ({base_man_sha})\n")
        f.write(f"# align {ALIGN} file tensors.bin total_bytes {total_text} tensors {len(out_records)}\n")
        f.write("# name type shape offset bytes\n")
        for name, dtype, shape, off, nbytes, _, _, _ in out_records:
            f.write(f"{name} {dtype} {','.join(str(x) for x in shape)} {off} {nbytes}\n")

    base_paths = [f["path"] for f in base_man.get("files") or []]
    for rel in base_paths:
        if rel in ("tensors.bin", "tensors.txt", "xeway_model.json"):
            continue
        src = base_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"{base_dir}/{rel} is missing")
        _hardlink_or_copy(src, out_dir / rel)

    man = copy.deepcopy(base_man)
    man["created"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    man["tier"] = tier
    q8_count = sum(1 for _, dtype, *_ in out_records if dtype == "Q8_0")
    if tier == "MXFP4":
        man["derived_from"] = {
            "pack": base_dir.name,
            "manifest_sha256": base_man_sha,
            "experts_format": "MXFP4",
            "method": (f"lossless MXFP4 routed experts, AutoRoundG64Rot128 linears, vision and tokenizer carried over "
                       f"byte-exact; {q8_count} eligible dense/embed/head matrices pre-packed as Q8_0"),
        }
    else:
        fmt = EXPERT_TIERS[tier]
        mixed = len(format_stats) > 1
        fmt_desc = ", ".join(f"{k}:{v['tensors']}t" for k, v in sorted(format_stats.items()))
        man["derived_from"] = {
            "pack": base_dir.name,
            "manifest_sha256": base_man_sha,
            "experts_format": "MXFP4",
            "method": (f"sensitivity-aware mixed-precision {tier} ({fmt_desc}) from this pack's own MXFP4 blocks "
                       f"with MSE-optimal clipped affine quantization and lossless MXFP4 MTP block; "
                       f"AutoRoundG64Rot128 linears, vision and tokenizer unchanged"
                       + (f"; {q8_count} eligible dense/embed/head matrices pre-packed as Q8_0" if q8_count else "")),
        }
        man["quantization"]["experts"] = (
            f"XeWay mixed {tier} ({fmt_desc}): MSE-optimal clipped group-128 AutoRound formats derived from this "
            f"pack's own MXFP4 routed experts; MTP block 40 kept in lossless MXFP4")
        if "mtp" in man["quantization"]:
            man["quantization"]["mtp"] = "MTP layer in blk.* of the same tensor store; experts lossless MXFP4"
        man["experts"] = {
            "format": tier,
            "engine_format": "mixed" if mixed else fmt["name"],
            "primary_format": fmt["name"],
            "ggml_type": fmt["type_id"],
            "bits": fmt["bits"],
            "group_size": fmt["group"],
            "block_bytes": fmt["block_bytes"],
            "mtp_format": "MXFP4",
            "formats": format_stats,
            "layers": len(expert_layers),
            "experts_per_layer": int(base_experts.get("experts_per_layer") or 0),
            "bytes": expert_bytes,
        }
    if q8_count:
        man["quantization"]["dense"] = (
            f"AutoRound W4A16 g64 rotated linears in AutoRoundG64Rot128 when present; {q8_count} eligible dense, "
            f"embedding and head matrices pre-packed as GGML Q8_0; norms/routers/hc/conv/small vectors exact BF16/F32")
        man["dense"] = {
            "format": "Q8_0",
            "q8_0_tensors": q8_count,
            "q8_0_bytes": sum(nb for _, dt, _, _, nb, _, _, _ in out_records if dt == "Q8_0"),
        }
    man["tensor_store"]["bytes"] = total_text
    man["tensor_store"]["tensors"] = len(out_records)
    base_file_recs = {f["path"]: f for f in base_man.get("files") or []}
    files = []
    for rel in base_paths:
        p = out_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"derived pack is missing {rel}")
        rec = {"path": rel, "bytes": p.stat().st_size}
        if hash_files:
            old = base_file_recs.get(rel) or {}
            if rel not in ("tensors.bin", "tensors.txt") and old.get("sha256") and old.get("bytes") == rec["bytes"]:
                rec["sha256"] = old["sha256"]
            else:
                rec["sha256"] = _sha256(p)
        files.append(rec)
    man["files"] = files
    payload_bytes = sum(f["bytes"] for f in files)
    total = payload_bytes
    for _ in range(4):
        man["total_bytes"] = total
        text = json.dumps(man, indent=2) + "\n"
        actual = payload_bytes + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    man["total_bytes"] = total
    text = json.dumps(man, indent=2) + "\n"
    if payload_bytes + len(text.encode("utf-8")) != total:
        raise RuntimeError("xeway_model.json total_bytes did not converge")
    (out_dir / "xeway_model.json").write_text(text, encoding="utf-8")
    return man


def build_targets(ckpt: A.SourceCheckpoint, geom: Geometry, params: dict,
                  include_mtp: bool = True, expert_tier: str = "MXFP4",
                  q8_dense: bool = False
                  ) -> tuple[list[Target], list[dict], list[tuple[str, str]]]:
    """Plan canonical text tensors plus the raw vision list and skipped qscale list."""
    targets: dict[str, Target] = {}
    vision: list[dict] = []
    skipped_qscale: list[tuple[str, str]] = []

    def add(t: Target) -> None:
        if t.name in targets:
            raise ValueError(f"duplicate target tensor {t.name}")
        targets[t.name] = t

    def source(name: str):
        if not ckpt.has(name):
            raise KeyError(f"missing source tensor {name}")
        return ckpt.where[name]

    # Expert groups: one canonical stacked tensor per (block, role).
    expert_groups: dict[tuple[int, str], list[tuple[int, str, str]]] = {}
    n_experts = int((params.get("moe") or {}).get("num_experts", 0))
    if n_experts <= 0:
        raise ValueError("params.json: missing moe.num_experts")
    moe_f = int((params.get("moe") or {}).get("expert_hidden_dim", 0))
    latent = int((params.get("moe") or {}).get("expert_latent_dim", 0))
    if moe_f <= 0 or latent <= 0:
        raise ValueError("params.json: missing moe.expert_hidden_dim or expert_latent_dim")

    conv_needed: dict[int, dict[str, str]] = {}
    qscale_pairs: list[str] = []
    ar_groups: dict[tuple[int, str], dict[str, str]] = {}
    for name in ckpt.where:
        am = AR_GDP_RE.match(name)
        if am:
            src_layer, proj, field_name = int(am.group(1)), am.group(2), am.group(3)
            ar_groups.setdefault((src_layer, proj), {})[field_name] = name
    for (src_layer, proj), fields in sorted(ar_groups.items()):
        if set(fields) != {"qweight", "scales", "qzeros"}:
            raise ValueError(f"layers.{src_layer}.attention.{proj}: incomplete AutoRound triplet "
                             f"{sorted(fields)}")
        if src_layer >= len(geom.block_ids):
            raise ValueError(f"layers.{src_layer}.attention.{proj}: source layer out of range")
        bid = geom.block_ids[src_layer]
        if "M" not in geom.blocks[bid]:
            raise ValueError(f"layers.{src_layer}.attention.{proj}: quantized linear on non-GDP block {bid}")
        _, qdt, qshape, _, _ = source(fields["qweight"])
        _, sdt, sshape, _, _ = source(fields["scales"])
        _, zdt, zshape, _, _ = source(fields["qzeros"])
        if qdt != "I32" or sdt != "F16" or zdt != "I32" or len(qshape) != 2:
            raise ValueError(f"layers.{src_layer}.attention.{proj}: unexpected AutoRound dtypes "
                             f"{qdt}/{sdt}/{zdt} shapes {qshape}/{sshape}/{zshape}")
        in_dim, out_dim = int(qshape[0]) * 8, int(qshape[1])
        if in_dim % 128 or in_dim % AR_G64_GROUP:
            raise ValueError(f"layers.{src_layer}.attention.{proj}: input width {in_dim} must be a multiple "
                             f"of the 128-wide Hadamard block and 64-value group")
        if sshape != [in_dim // AR_G64_GROUP, out_dim] or zshape != [in_dim // AR_G64_GROUP, out_dim // 8]:
            raise ValueError(f"layers.{src_layer}.attention.{proj}: scale/zero shapes {sshape}/{zshape} "
                             f"do not match input {in_dim} output {out_dim}")
        tail = AR_GDP_TAILS[proj]
        reorder = proj in ("wk", "wv", "w_beta")
        add(Target(f"blk.{bid}.{tail}", AUTOROUND_G64_TYPE, [in_dim, out_dim],
                   out_dim * (in_dim // AR_G64_GROUP) * AR_G64_BLOCK_BYTES, "autoround_g64",
                   source=(fields["qweight"], fields["scales"], fields["qzeros"], reorder)))

    for name in ckpt.where:
        if AR_GDP_RE.match(name):
            continue
        if name.endswith(".qscale_weight"):
            weight = name[:-len(".qscale_weight")] + ".weight"
            if ckpt.has(weight):
                qscale_pairs.append(name)
            continue
        if name.startswith(VISION_PREFIXES):
            _, dt, shape, _, _ = ckpt.where[name]
            vision.append({"name": name, "dtype": dt, "shape": shape, "source": name})
            continue
        if name.startswith("mtp_layers.0.") or name.startswith("mtp_"):
            if not include_mtp or geom.mtp_block is None:
                continue
        m = EXPERT_RE.match(name)
        if m:
            src_layer, eid, proj, field_name = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            if src_layer >= len(geom.block_ids):
                raise ValueError(f"{name}: source layer out of range")
            bid = geom.block_ids[src_layer]
            if "E" not in geom.blocks[bid]:
                raise ValueError(f"{name}: expert tensor on non-MoE block {bid}")
            group = expert_groups.setdefault((bid, proj), {})
            entry = group.setdefault(eid, {})
            entry[field_name] = name
            continue
        m = MTP_EXPERT_RE.match(name)
        if m:
            if geom.mtp_block is None:
                continue
            eid, proj, field_name = int(m.group(1)), m.group(2), m.group(3)
            group = expert_groups.setdefault((geom.mtp_block, proj), {})
            entry = group.setdefault(eid, {})
            entry[field_name] = name
            continue

        norm = normalize_source_name(name)
        if name.startswith("mtp_layers.0."):
            if geom.mtp_block is None:
                continue
            rest = normalize_source_name(name)[len("mtp_layers.0."):]
            bid = geom.mtp_block
            block = geom.block(bid)
            mapped = layer_rest_to_gguf(rest, block)
            if mapped is None:
                raise ValueError(f"unmapped NemoChonk MTP tensor {name} (rest {rest})")
            tail, kind = mapped
            _add_simple(add, f"blk.{bid}.{tail}", kind, source(name), name, source, q8_dense=q8_dense)
            continue
        if norm.startswith("mtp_"):
            gl = global_name_to_gguf(norm, geom.mtp_block)
            if gl is None:
                raise ValueError(f"unmapped MTP global tensor {name}")
            bid, tail, kind = gl
            assert bid is not None
            tname = f"blk.{bid}.{tail}"
            _add_simple(add, tname, kind, source(name), name, source, q8_dense=q8_dense)
            continue
        lm = LAYER_RE.match(norm)
        if lm:
            src_layer = int(lm.group(1))
            rest = lm.group(2)
            if src_layer >= len(geom.block_ids):
                raise ValueError(f"{name}: source layer index {src_layer} out of range")
            bid = geom.block_ids[src_layer]
            block = geom.blocks[bid]
            if rest in ("attention.q_conv1d.weight", "attention.k_conv1d.weight", "attention.v_conv1d.weight"):
                conv_needed.setdefault(bid, {})[rest.split(".")[1]] = name
                continue
            mapped = layer_rest_to_gguf(rest, block)
            if mapped is None:
                raise ValueError(f"unmapped NemoChonk source tensor {name} (block {bid}, rest {rest})")
            tail, kind = mapped
            _add_simple(add, f"blk.{bid}.{tail}", kind, source(name), name, source, q8_dense=q8_dense)
            continue
        gl = global_name_to_gguf(norm, geom.mtp_block)
        if gl is not None:
            bid, tail, kind = gl
            tname = tail if bid is None else f"blk.{bid}.{tail}"
            _add_simple(add, tname, kind, source(name), name, source, q8_dense=q8_dense)
            continue
        raise ValueError(f"unmapped NemoChonk source tensor {name}")

    # Pixtral's learned row-break embedding (v.token_embd.img_break in the qualified GGUF mmproj): the text token
    # embedding row of the image-break token ([IMG_BREAK], token id 12 in Mistral 5's Tekken vocabulary).
    if vision:
        ve = params.get("vision_encoder") or {}
        break_id = int(ve.get("image_break_token_id", 12))
        if ckpt.has("tok_embeddings.weight"):
            _, tdt, tshape, _, _ = source("tok_embeddings.weight")
            if tdt not in ("BF16", "F16", "F32") or len(tshape) != 2:
                raise ValueError(f"tok_embeddings.weight: unexpected {tdt} {tshape}")
            if break_id < 0 or break_id >= int(tshape[0]):
                raise ValueError(f"image_break_token_id {break_id} outside tok_embeddings rows {tshape[0]}")
            vision.append({"name": "v.token_embd.img_break", "dtype": "F32", "shape": [int(tshape[1])],
                           "source": ("row", "tok_embeddings.weight", break_id), "source_dtype": tdt})

    # Fused ssm_conv1d for every M block from q/k/v conv1d.
    for bid, parts in sorted(conv_needed.items()):
        if set(parts) != {"q_conv1d", "k_conv1d", "v_conv1d"}:
            raise ValueError(f"block {bid}: incomplete conv1d trio {sorted(parts)}")
        srcs = [parts["q_conv1d"], parts["k_conv1d"], parts["v_conv1d"]]
        total_rows = 0
        dtype = None
        for s in srcs:
            _, dt, shape, _, _ = source(s)
            if dtype is None:
                dtype = dt
            elif dtype != dt:
                raise ValueError(f"block {bid}: conv1d dtypes differ")
            if len(shape) != 2 or shape[1] != 4:
                raise ValueError(f"{s}: expected [rows, 4], got {shape}")
            total_rows += int(shape[0])
        add(Target(f"blk.{bid}.ssm_conv1d.weight", dtype, [4, total_rows],
                   _shape_bytes([4, total_rows], _source_itemsize(dtype)), "conv_fuse",
                   source=(srcs, [int(source(s)[2][0]) for s in srcs])))

    # Stack experts into one tensor per layer/role in the requested expert format (MTP protected in MXFP4).
    if expert_tier != "MXFP4" and expert_tier not in EXPERT_TIERS:
        raise ValueError(f"unknown expert tier {expert_tier!r}")
    trunk_moe_blocks = [i for i, k in enumerate(geom.blocks) if "E" in k]
    attn_moe_blocks = {i for i, k in enumerate(geom.blocks) if "*" in k and "E" in k}
    for (bid, proj), entries in sorted(expert_groups.items()):
        if sorted(entries) != list(range(n_experts)):
            raise ValueError(f"block {bid} {proj}: expected experts 0..{n_experts - 1}, got {len(entries)}")
        in_dim, out_dim = (latent, moe_f) if proj == "w1" else (moe_f, latent)
        role = "up" if proj == "w1" else "down"
        tname = f"blk.{bid}.ffn_{role}_exps.weight"
        rtier = expert_role_tier(expert_tier, bid, role, mtp_block=geom.mtp_block,
                                 trunk_moe_blocks=trunk_moe_blocks, attn_moe_blocks=attn_moe_blocks)
        if rtier == "MXFP4":
            exp_dtype = "MXFP4"
            per_expert = out_dim * (in_dim // 32) * 17
        else:
            fmt = EXPERT_TIERS[rtier]
            if in_dim % fmt["group"]:
                raise ValueError(f"block {bid} {proj}: input width {in_dim} is not a whole {fmt['name']} row")
            exp_dtype = fmt["name"]
            per_expert = out_dim * (in_dim // fmt["group"]) * fmt["block_bytes"]
        add(Target(tname, exp_dtype, [in_dim, out_dim, n_experts], per_expert * n_experts, "experts",
                   source=(bid, proj, [entries[e] for e in range(n_experts)])))
        # source order is w1=up, w2=down; validate every expert has both fields below

    # Validate expert source pairs.
    for (bid, proj), entries in sorted(expert_groups.items()):
        for eid, entry in sorted(entries.items()):
            if set(entry) != {"weight", "weight_scale"}:
                raise ValueError(f"block {bid} {proj} expert {eid}: incomplete fields {sorted(entry)}")
            _, dt, shape, _, _ = source(entry["weight"])
            _, sdt, sshape, _, _ = source(entry["weight_scale"])
            expect_rows = moe_f if proj == "w1" else latent
            expect_cols = latent if proj == "w1" else moe_f
            if dt != "U8" or sdt != "U8" or shape != [expect_rows, expect_cols // 2] or \
                    sshape != [expect_rows, expect_cols // 32]:
                raise ValueError(f"block {bid} {proj} expert {eid}: unexpected MXFP4 shapes "
                                 f"{shape} {sshape} for [{expect_rows}, {expect_cols}]")

    # Validate required canonical tensors from geometry.
    required = _required_names(geom, include_mtp)
    missing = sorted(n for n in required if n not in targets)
    if missing:
        raise ValueError("NemoChonk pack is missing canonical tensors: " + ", ".join(missing[:16]) +
                         (f" (+{len(missing) - 16} more)" if len(missing) > 16 else ""))

    # Validate qscale pairs are paired with non-FP8 dense weights (this converter does not dequantize FP8).
    for qname in qscale_pairs:
        weight = qname[:-len(".qscale_weight")] + ".weight"
        _, wdt, _, _, _ = ckpt.where[weight]
        if wdt not in ("BF16", "F16", "F32"):
            raise ValueError(f"{qname}: dense weight {weight} is {wdt}; FP8 qscale dense weights are not supported yet")
        skipped_qscale.append((qname, weight))

    ordered = sorted(targets.values(), key=lambda t: (t.name != "token_embd.weight", t.name))
    return ordered, vision, skipped_qscale


def _add_simple(add, tname: str, kind: str, meta, src_name: str, source, *, q8_dense: bool = False) -> None:
    _, dt, shape, o0, o1 = meta
    nbytes = o1 - o0
    gguf_shape = list(reversed(shape))
    if kind == "copy":
        if q8_dense and is_q8_dense_eligible(tname, dt, gguf_shape):
            qbytes = int(gguf_shape[1]) * (int(gguf_shape[0]) // 32) * 34
            add(Target(tname, "Q8_0", gguf_shape, qbytes, "copy_q8", source=src_name))
        else:
            add(Target(tname, dt, gguf_shape, nbytes, "copy", source=src_name))
    elif kind in ("sigmoid", "write"):
        n = _shape_bytes(shape, 1)
        add(Target(tname, "F32", [n], n * 4, kind, source=src_name))
    elif kind == "retention":
        n = _shape_bytes(shape, 1)
        add(Target(tname, "F32", [n, n], n * n * 4, kind, source=src_name))
    elif kind == "neg_exp":
        n = _shape_bytes(shape, 1)
        add(Target(tname, "F32", [n], n * 4, kind, source=src_name))
    elif kind == "reorder":
        if q8_dense and is_q8_dense_eligible(tname, dt, gguf_shape):
            qbytes = int(gguf_shape[1]) * (int(gguf_shape[0]) // 32) * 34
            add(Target(tname, "Q8_0", gguf_shape, qbytes, "reorder_q8", source=src_name))
        else:
            add(Target(tname, dt, gguf_shape, nbytes, "reorder", source=src_name))
    else:
        raise ValueError(f"unknown transform kind {kind}")


def _required_names(geom: Geometry, include_mtp: bool) -> set[str]:
    req: set[str] = {"token_embd.weight", "output.weight", "output_norm.weight", "hc_head_read.weight"}
    for bid, block in enumerate(geom.blocks):
        p = f"blk.{bid}."
        req.update({p + "attn_norm.weight", p + "hc_attn_read.weight", p + "hc_attn_write.weight",
                    p + "hc_attn_mix.weight"})
        if "M" in block:
            req.update({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
                        p + "attn_gate.weight", p + "ssm_alpha.weight", p + "ssm_beta.weight", p + "ssm_conv1d.weight",
                        p + "ssm_dt.bias", p + "ssm_a.weight", p + "ssm_norm.weight"})
        else:
            req.update({p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_output.weight",
                        p + "indexer.attn_q_b.weight", p + "indexer.attn_k.weight", p + "indexer.proj.weight",
                        p + "indexer.q_norm.weight", p + "indexer.q_norm.bias", p + "indexer.k_norm.weight",
                        p + "indexer.k_norm.bias"})
        if "-" in block or "E" in block:
            req.update({p + "ffn_norm.weight", p + "hc_ffn_read.weight", p + "hc_ffn_write.weight",
                        p + "hc_ffn_mix.weight"})
        if "-" in block:
            req.update({p + "ffn_up.weight", p + "ffn_down.weight"})
        if "E" in block:
            req.update({p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight", p + "ffn_gate_inp.weight",
                        p + "exp_probs_b.bias", p + "ffn_routed_norm.weight", p + "ffn_latent_down.weight",
                        p + "ffn_latent_up.weight", p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight",
                        p + "ffn_up_exps.weight", p + "ffn_down_exps.weight"})
    if include_mtp and geom.mtp_block is not None:
        p = f"blk.{geom.mtp_block}."
        req.update({p + "attn_norm.weight", p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight",
                    p + "attn_output.weight", p + "indexer.attn_q_b.weight", p + "indexer.attn_k.weight",
                    p + "indexer.proj.weight", p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                    p + "indexer.k_norm.weight", p + "indexer.k_norm.bias", p + "ffn_norm.weight",
                    p + "ffn_pre_exp_norm.weight", p + "ffn_gate_inp.weight", p + "exp_probs_b.bias",
                    p + "ffn_routed_norm.weight", p + "ffn_latent_down.weight", p + "ffn_latent_up.weight",
                    p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", p + "ffn_up_exps.weight",
                    p + "ffn_down_exps.weight", p + "nextn.eh_proj.weight", p + "nextn.enorm.weight",
                    p + "nextn.hnorm.weight", p + "nextn.shared_head_norm.weight"})
    return req


def _write_tensor(desc: Target, out: np.memmap, ckpt: A.SourceCheckpoint, params: dict) -> None:
    dst = out[desc.offset:desc.offset + desc.nbytes]
    if desc.kind == "copy":
        src = ckpt.raw_view(desc.source)
        if src.size != desc.nbytes:
            raise ValueError(f"{desc.name}: source bytes {src.size} != target bytes {desc.nbytes}")
        dst[:] = src
        return
    if desc.kind == "copy_q8":
        _, sdt, shape, _, _ = ckpt.where[desc.source]
        rows, cols = int(shape[0]), int(shape[1])
        quantize_raw_rows_q8_0(ckpt.raw_view(desc.source), sdt, rows, cols, out_dst=dst)
        return
    if desc.kind == "reorder_q8":
        _, sdt, shape, _, _ = ckpt.where[desc.source]
        rows, cols = int(shape[0]), int(shape[1])
        raw = np.frombuffer(reorder_updates(ckpt.raw_view(desc.source), sdt, shape, params), dtype=np.uint8)
        quantize_raw_rows_q8_0(raw, sdt, rows, cols, out_dst=dst)
        return
    if desc.kind in ("sigmoid", "write", "retention", "neg_exp"):
        _, sdt, shape, _, _ = ckpt.where[desc.source]
        vals = _f32(ckpt.raw_view(desc.source), sdt)
        if desc.kind == "sigmoid":
            vals = (1.0 / (1.0 + np.exp(-vals))).astype(np.float32)
        elif desc.kind == "write":
            vals = (2.0 / (1.0 + np.exp(-vals))).astype(np.float32)
        elif desc.kind == "neg_exp":
            vals = (-np.exp(vals)).astype(np.float32)
        else:
            max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
            keep = (1.0 - max_forget * (1.0 / (1.0 + np.exp(vals)))).astype(np.float32)
            diag = np.zeros((vals.size, vals.size), dtype=np.float32)
            np.fill_diagonal(diag, keep)
            vals = diag
        raw = np.ascontiguousarray(vals, dtype="<f4").tobytes()
        if len(raw) != desc.nbytes:
            raise ValueError(f"{desc.name}: transform produced {len(raw)} bytes, expected {desc.nbytes}")
        dst[:] = np.frombuffer(raw, dtype=np.uint8)
        return
    if desc.kind == "reorder":
        _, sdt, shape, _, _ = ckpt.where[desc.source]
        raw = reorder_updates(ckpt.raw_view(desc.source), sdt, shape, params)
        if len(raw) != desc.nbytes:
            raise ValueError(f"{desc.name}: reorder produced {len(raw)} bytes, expected {desc.nbytes}")
        dst[:] = np.frombuffer(raw, dtype=np.uint8)
        return
    if desc.kind == "conv_fuse":
        srcs, rows = desc.source
        q_name, k_name, v_name = srcs
        q = ckpt.raw_view(q_name)
        _, kdt, kshape, _, _ = ckpt.where[k_name]
        _, vdt, vshape, _, _ = ckpt.where[v_name]
        k = reorder_updates(ckpt.raw_view(k_name), kdt, kshape, params)
        v = reorder_updates(ckpt.raw_view(v_name), vdt, vshape, params)
        blob = q.tobytes() + k + v
        if len(blob) != desc.nbytes:
            raise ValueError(f"{desc.name}: fuse produced {len(blob)} bytes, expected {desc.nbytes}")
        dst[:] = np.frombuffer(blob, dtype=np.uint8)
        return
    if desc.kind == "autoround_g64":
        qw_name, sc_name, qz_name, reorder = desc.source
        _, qdt, qshape, _, _ = ckpt.where[qw_name]
        _, sdt, sshape, _, _ = ckpt.where[sc_name]
        _, zdt, zshape, _, _ = ckpt.where[qz_name]
        if qdt != "I32" or sdt != "F16" or zdt != "I32":
            raise ValueError(f"{desc.name}: AutoRound source dtypes {qdt}/{sdt}/{zdt} are not I32/F16/I32")
        qweight = ckpt.raw_view(qw_name).view("<i4").reshape(qshape)
        scales = ckpt.raw_view(sc_name).view("<f2").reshape(sshape)
        qzeros = ckpt.raw_view(qz_name).view("<i4").reshape(zshape)
        perm = reorder_row_perm(int(qshape[1]), int(qshape[0]) * 8, params) if reorder else None
        rows = autoround_g64_rot_rows(qweight, scales, qzeros, row_perm=perm)
        raw = np.ascontiguousarray(rows).tobytes()
        if len(raw) != desc.nbytes:
            raise ValueError(f"{desc.name}: AutoRound rows produced {len(raw)} bytes, expected {desc.nbytes}")
        dst[:] = np.frombuffer(raw, dtype=np.uint8)
        return
    if desc.kind == "experts":
        bid, proj, entries = desc.source
        per_expert = desc.nbytes // int(desc.shape[2])
        tier_name = next((t for t, f in EXPERT_TIERS.items() if f["name"] == desc.dtype), None)
        for eid, entry in enumerate(entries):
            _, dt, wshape, _, _ = ckpt.where[entry["weight"]]
            _, sdt, sshape, _, _ = ckpt.where[entry["weight_scale"]]
            if dt != "U8" or sdt != "U8":
                raise ValueError(f"block {bid} {proj} expert {eid}: MXFP4 tensors are not U8")
            packed = ckpt.raw_view(entry["weight"]).reshape(wshape)
            scale = ckpt.raw_view(entry["weight_scale"]).reshape(sshape)
            if desc.dtype == "MXFP4":
                raw = np.ascontiguousarray(mxfp4_compressed_to_ggml(packed, scale)).tobytes()
            else:
                if tier_name is None:
                    raise ValueError(f"block {bid} {proj} expert {eid}: unknown expert dtype {desc.dtype}")
                w = mxfp4_compressed_to_f32(packed, scale)
                raw = np.ascontiguousarray(quantize_expert_rows(tier_name, w)).tobytes()
            if len(raw) != per_expert:
                raise ValueError(f"block {bid} {proj} expert {eid}: byte count {len(raw)} != {per_expert}")
            dst[eid * per_expert:(eid + 1) * per_expert] = np.frombuffer(raw, dtype=np.uint8)
        if int(desc.shape[2]) != n_experts_of(entries):
            raise ValueError(f"block {bid} {proj}: expert count mismatch")
        return
    raise ValueError(f"unknown tensor writer kind {desc.kind}")


def n_experts_of(entries) -> int:
    return len(entries)


def build_meta_lines(params: dict, geom: Geometry, source_name: str) -> list[tuple[str, str, object]]:
    """Emit model.meta rows matching the nemochonk GGUF keys the ModelSpec parser reads."""
    A = "nemochonk"
    moe = params["moe"]
    gdp = params["gdp"]
    dsa = params["dsa"]
    residual = params["residual"]["wide_residual"]
    blocks = list(geom.blocks)
    if geom.mtp_block is not None:
        blocks.append("*E")
    head_kv = [0 if "M" in b else int(params["n_kv_heads"]) for b in blocks]
    ff_exp = [int(moe["expert_hidden_dim"]) if "E" in b else 0 for b in blocks]
    ff_dense = [int(params["hidden_dim"]) if "-" in b else 0 for b in blocks]
    if "M" not in "".join(blocks):
        raise ValueError("NemoChonk pattern has no M blocks")
    decay_min = ((gdp.get("decay") or {}).get("lower_bound"))
    strategy = moe.get("renorm_strategy")
    if strategy not in ("SIGMOID", "NORMALIZED_SIGMOID"):
        raise ValueError(f"unsupported NemoChonk renorm_strategy {strategy}")
    rows: list[tuple[str, str, object]] = [
        ("general.architecture", "string", A),
        ("general.name", "string", source_name),
        ("general.license", "string", "other"),
        ("general.quantization_version", "u32", 2),
        (f"{A}.block_count", "u32", geom.block_count),
        (f"{A}.nextn_predict_layers", "u32", 1 if geom.mtp_block is not None else 0),
        (f"{A}.context_length", "u32", int(params["max_position_embeddings"])),
        (f"{A}.embedding_length", "u32", int(params["dim"])),
        (f"{A}.attention.head_count", "u32", int(params["n_heads"])),
        (f"{A}.attention.head_count_kv", "array_u32", head_kv),
        (f"{A}.attention.key_length", "u32", int(params["head_dim"])),
        (f"{A}.attention.value_length", "u32", int(params["head_dim"])),
        (f"{A}.attention.layer_norm_rms_epsilon", "f32", float(params["norm_eps"])),
        (f"{A}.attention.layer_norm_epsilon", "f32", float(params["dsa"]["norm_eps"])),
        (f"{A}.attention.indexer.head_count", "u32", int(dsa["n_heads"])),
        (f"{A}.attention.indexer.key_length", "u32", int(dsa["head_dim"])),
        (f"{A}.attention.indexer.top_k", "u32", int(dsa["topk"])),
        (f"{A}.rope.freq_base", "f32", float(params.get("rope_theta", 10000.0))),
        (f"{A}.ssm.conv_kernel", "u32", int(gdp["conv_kernel_size"])),
        (f"{A}.ssm.group_count", "u32", int(gdp["n_qk_heads"])),
        (f"{A}.ssm.state_size", "u32", int(gdp["qk_head_dim"])),
        (f"{A}.ssm.time_step_rank", "u32", int(gdp["n_v_heads"])),
        (f"{A}.ssm.inner_size", "u32", int(gdp["n_v_heads"]) * int(gdp["v_head_dim"])),
        (f"{A}.hyper_connection.count", "u32", int(residual["num_residuals"])),
        (f"{A}.moe_latent_size", "u32", int(moe["expert_latent_dim"])),
        (f"{A}.expert_count", "u32", int(moe["num_experts"])),
        (f"{A}.expert_used_count", "u32", int(moe["num_experts_per_tok"])),
        (f"{A}.expert_shared_count", "u32", int(moe["num_shared_experts"])),
        (f"{A}.expert_feed_forward_length", "array_u32", ff_exp),
        (f"{A}.feed_forward_length", "array_u32", ff_dense),
        (f"{A}.expert_weights_scale", "f32", float(moe["routed_scale"])),
        (f"{A}.expert_weights_norm", "bool", 1 if strategy == "NORMALIZED_SIGMOID" else 0),
        (f"{A}.expert_gating_func", "u32", 2),   # SIGMOID
        (f"{A}.router_bias_space", "string", str(moe.get("router_bias_space", "score"))),
    ]
    if decay_min is not None:
        rows.append((f"{A}.ssm.decay_min", "f32", float(decay_min)))
    return rows


def _write_meta(path: pathlib.Path, rows: list[tuple[str, str, object]]) -> None:
    lines = ["# xeway native model meta v1  --  generated by tools/nemochonk_native.py; do not hand-edit"]
    for key, kind, value in rows:
        if kind == "string":
            if "\n" in str(value):
                raise ValueError(f"{key}: newline in string metadata")
            lines.append(f"{key} string {value}")
        elif kind.startswith("array_"):
            vals = ",".join(str(int(x)) if kind != "array_bool" else ("1" if x else "0") for x in value)
            lines.append(f"{key} {kind} {vals}")
        elif kind == "f32":
            lines.append(f"{key} f32 {float(value):.9g}")
        else:
            lines.append(f"{key} {kind} {int(value)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _vision_config_meta(params: dict, vision_specs: list[dict]) -> dict:
    """The Pixtral vision config written as vision.txt comment metadata and the manifest's vision block."""
    ve = params.get("vision_encoder")
    if not isinstance(ve, dict) or not ve:
        raise ValueError("params.json has vision tensors but no vision_encoder block")
    out_spec = next((v for v in vision_specs if v["name"] == "vision_language_adapter.w_out.weight"), None)
    out_dim = int(out_spec["shape"][0]) if out_spec else int(params["dim"])
    layers = int(ve["num_hidden_layers"])
    hidden = int(ve["hidden_size"])
    ffn = int(ve["intermediate_size"])
    heads = int(ve["num_attention_heads"])
    patch = int(ve["patch_size"])
    merge = int(ve["spatial_merge_size"])
    longest = int(ve.get("max_image_size") or ve.get("image_size") or 0)
    if patch <= 0 or merge <= 1 or longest <= 0:
        raise ValueError("vision_encoder: invalid patch/merge/image size")
    meta = {
        "projector_type": "pixtral",
        "block_count": str(layers),
        "embedding_length": str(hidden),
        "feed_forward_length": str(ffn),
        "projection_dim": str(out_dim),
        "attention.head_count": str(heads),
        "attention.layer_norm_epsilon": repr(1e-5),
        "patch_size": str(patch),
        "spatial_merge_size": str(merge),
        "image_longest_edge": str(longest),
        "rope.freq_base": repr(float(ve.get("rope_theta", 10000.0))),
        "image_mean": ",".join(repr(x) for x in PIXTRAL_IMAGE_MEAN),
        "image_std": ",".join(repr(x) for x in PIXTRAL_IMAGE_STD),
    }
    # The canonical Pixtral tensors the native engine reads (plus the derived row-break embedding).
    need = {"vision_encoder.ln_pre.weight", "vision_encoder.patch_conv.weight",
            "patch_merger.merging_layer.weight", "pre_mm_projector_norm.weight",
            "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight",
            "v.token_embd.img_break"}
    for i in range(layers):
        pfx = f"vision_encoder.transformer.layers.{i}."
        need.update({pfx + "attention.wq.weight", pfx + "attention.wk.weight", pfx + "attention.wv.weight",
                     pfx + "attention.wo.weight", pfx + "attention_norm.weight", pfx + "ffn_norm.weight",
                     pfx + "feed_forward.w1.weight", pfx + "feed_forward.w2.weight",
                     pfx + "feed_forward.w3.weight"})
    have = {v["name"] for v in vision_specs}
    missing = sorted(need - have)
    if missing:
        raise ValueError("vision store is missing tensors: " + ", ".join(missing[:12]))
    return meta


def write_tokenizer_dir(model_dir: pathlib.Path, out_dir: pathlib.Path) -> dict:
    """Convert the source checkpoint's tekken.json into the tokenizer directory the server and engine read.

    Writes the byte-level BPE files (vocab.json, merges.txt, token_type.json, tokenizer.json) plus the model's chat
    template, and keeps tekken.json beside them (the engine's token/EOS metadata reader).  Returns the manifest block.
    """
    src = model_dir / "tekken.json"
    if not src.is_file():
        return {"status": "absent"}
    tok_dir = out_dir / "tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tk = ST.Tokenizer.from_tekken(src)
    tpl_path = ROOT / "engine" / "serve" / "fixtures" / "nemochonk" / "chat_template.jinja"
    tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else None
    ST.write_bpe(tk, tok_dir, tpl)
    shutil.copyfile(src, tok_dir / "tekken.json")
    files = ["chat_template.jinja", "merges.txt", "tekken.json", "token_type.json", "tokenizer.json", "vocab.json"]
    files = [n for n in files if (tok_dir / n).is_file()]
    return {"status": "ready", "format": "xeway-native-tokenizer-v1", "dir": "tokenizer",
            "source": "tekken.json", "pre": tk.pre, "vocab_size": len(tk.tokens),
            "merges": len(tk.ranks), "files": files}


def build_native_pack(model_dir: pathlib.Path, out_dir: pathlib.Path, *,
                      repository: str = "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                      revision: str = "", base_repository: str = "", base_revision: str = "",
                      include_mtp: bool = True, include_vision: bool = True,
                      hash_files: bool = True, expert_tier: str = "MXFP4",
                      q8_dense: bool = False) -> dict:
    model_dir = pathlib.Path(model_dir)
    out_dir = pathlib.Path(out_dir)
    if not (model_dir / "params.json").is_file():
        raise FileNotFoundError(f"{model_dir}/params.json not found")
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    ckpt = A.SourceCheckpoint(model_dir)
    geom = parse_geometry(params, include_mtp=include_mtp)
    # If MTP tensors are absent despite params.mtp, drop the MTP block before planning.
    has_mtp_tensors = any(n.startswith(("mtp_layers.0.", "mtp_")) for n in ckpt.where)
    if geom.mtp_block is not None and not has_mtp_tensors:
        geom = parse_geometry(params, include_mtp=False)
    targets, vision_specs, skipped_qscale = build_targets(ckpt, geom, params,
                                                          include_mtp=geom.mtp_block is not None,
                                                          expert_tier=expert_tier,
                                                          q8_dense=q8_dense)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Layout canonical tensors with 64-byte alignment.
    offset = 0
    for t in targets:
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        t.offset = offset
        offset += t.nbytes
    total_text = (offset + ALIGN - 1) // ALIGN * ALIGN

    # Write canonical tensor payloads through an mmap of the preallocated output.
    tensor_path = out_dir / "tensors.bin"
    with open(tensor_path, "wb") as f:
        f.truncate(total_text)
    out_mm = np.memmap(tensor_path, dtype=np.uint8, mode="r+")
    try:
        if total_text:
            out_mm[-1] = 0     # materialize the last page before writing below
        for i, t in enumerate(targets):
            _write_tensor(t, out_mm, ckpt, params)
            if (i + 1) % 50 == 0 or i + 1 == len(targets):
                print(f"nemochonk-native: wrote {i + 1}/{len(targets)} tensors ({offset / 2**30:.2f} GiB planned)", flush=True)
    finally:
        del out_mm

    with open(out_dir / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# xeway native tensor index v1 -- generated by tools/nemochonk_native.py\n")
        f.write(f"# align {ALIGN} file tensors.bin total_bytes {total_text} tensors {len(targets)}\n")
        f.write("# name type shape offset bytes\n")
        for t in targets:
            f.write(f"{t.name} {t.dtype} {t.index_shape()} {t.offset} {t.nbytes}\n")

    # Vision store: raw source tensors + the derived row-break embedding, with Pixtral config as comment metadata.
    vision_meta = {"status": "absent", "tensors": 0, "bytes": 0}
    if include_vision and vision_specs:
        vcfg = _vision_config_meta(params, vision_specs)
        voff = 0
        for v in vision_specs:
            if isinstance(v.get("source"), tuple) and v["source"][0] == "row":
                _, _, tshape, _, _ = ckpt.where[v["source"][1]]
                v["nbytes"] = int(tshape[1]) * 4
            else:
                _, _, _, o0, o1 = ckpt.where[v["source"]]
                v["nbytes"] = o1 - o0
            voff = (voff + ALIGN - 1) // ALIGN * ALIGN
            v["offset"] = voff
            voff += v["nbytes"]
        vision_total = (voff + ALIGN - 1) // ALIGN * ALIGN
        vpath = out_dir / "vision.bin"
        with open(vpath, "wb") as f:
            f.truncate(vision_total)
        vmm = np.memmap(vpath, dtype=np.uint8, mode="r+")
        try:
            for v in vision_specs:
                if isinstance(v.get("source"), tuple) and v["source"][0] == "row":
                    _, tname, row = v["source"]
                    _, tdt, tshape, o0, _ = ckpt.where[tname]
                    raw = ckpt.raw_view(tname)[row * int(tshape[1]) * _source_itemsize(tdt):
                                               (row + 1) * int(tshape[1]) * _source_itemsize(tdt)]
                    dst = _f32(raw, tdt)
                    if dst.size != v["nbytes"] // 4:
                        raise ValueError(f"{v['name']}: row width mismatch")
                    vmm[v["offset"]:v["offset"] + v["nbytes"]] = dst.astype("<f4").view(np.uint8)
                else:
                    vmm[v["offset"]:v["offset"] + v["nbytes"]] = ckpt.raw_view(v["source"])
        finally:
            del vmm
        with open(out_dir / "vision.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("# xeway native vision source index v1 -- generated by tools/nemochonk_native.py\n")
            for key in sorted(vcfg):
                f.write(f"# meta {key} {vcfg[key]}\n")
            f.write(f"# align {ALIGN} file vision.bin total_bytes {vision_total} tensors {len(vision_specs)}\n")
            f.write("# name dtype shape offset bytes\n")
            for v in vision_specs:
                f.write(f"{v['name']} {v['dtype']} {','.join(str(x) for x in v['shape'])} "
                        f"{v['offset']} {v['nbytes']}\n")
        vision_meta = {"status": "ready", "format": VISION_INDEX_FORMAT, "projector_type": "pixtral",
                       "source": "raw-source", "file": "vision.bin", "index": "vision.txt",
                       "tensors": len(vision_specs), "bytes": vision_total,
                       "blocks": int(vcfg["block_count"]), "projection_dim": int(vcfg["projection_dim"]),
                       "image_longest_edge": int(vcfg["image_longest_edge"]),
                       "image_token_id": int((params.get("vision_encoder") or {}).get("image_token_id", 10)),
                       "image_break_token_id": int((params.get("vision_encoder") or {}).get(
                           "image_break_token_id", 12)),
                       "image_end_token_id": int((params.get("vision_encoder") or {}).get("image_end_token_id", 13))}

    # Tokenizer: tekken.json converted to the tokenizer directory the engine and server read.
    tokenizer_meta = write_tokenizer_dir(model_dir, out_dir)
    if (model_dir / "LICENSE.md").is_file():
        shutil.copyfile(model_dir / "LICENSE.md", out_dir / "LICENSE.md")

    meta_rows = build_meta_lines(params, geom, repository)
    _write_meta(out_dir / "model.meta", meta_rows)

    # Pack manifest.
    expert_bytes = sum(t.nbytes for t in targets if t.kind == "experts")
    expert_layers = len({t.name.split(".")[1] for t in targets if t.kind == "experts"})
    ar_targets = [t for t in targets if t.dtype == AUTOROUND_G64_TYPE]
    ar_blocks = sorted({int(t.name.split(".")[1]) for t in ar_targets})
    autoround_meta = {
        "status": "ready" if ar_targets else "absent",
        "format": "W4A16 g64 symmetric AutoRound (auto_gptq packing), pre-rotated inputs",
        "native_type": AUTOROUND_G64_TYPE,
        "bits": 4,
        "group_size": AR_G64_GROUP,
        "symmetric": True,
        "zero_point_code": 8,
        "block_bytes": AR_G64_BLOCK_BYTES,
        "linears": len(ar_targets),
        "blocks": len(ar_blocks),
        "block_ids": ar_blocks,
        "bytes": sum(t.nbytes for t in ar_targets),
        "qzeros_constant": f"0x{AR_QZEROS_CONSTANT:08x}",
        "roles": ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                  "attn_gate.weight", "ssm_alpha.weight", "ssm_beta.weight"],
        "input_rotation": {
            "kind": "block_hadamard",
            "block": 128,
            "normalised": True,
            "order": "sylvester",
            "stored": "W R",
            "runtime": "x R",
            "linears": ["wq", "wk", "wv", "wo_gate", "wo", "w_decay", "w_beta"],
        },
    }
    created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = {
        "format": FORMAT,
        "version": 1,
        "created": created,
        "source": {
            "repository": repository,
            "revision": revision,
            "checkpoint": str(model_dir),
            **({"base_repository": base_repository, "base_revision": base_revision}
               if base_repository or base_revision else {}),
        },
        "architecture": "nemochonk",
        "geometry": {
            "source_positions": len(geom.block_ids),
            "trunk_blocks": geom.trunk_blocks,
            "mtp_blocks": 1 if geom.mtp_block is not None else 0,
            "pack_blocks": geom.block_count,
            "hybrid_layer_pattern": geom.pattern,
            "trunk_block_kinds": list(geom.blocks),
            "mtp_block": geom.mtp_block,
            "source_layer_to_block": list(geom.block_ids),
        },
        "config": {
            "hidden_size": int(params["dim"]),
            "num_hidden_layers": int(params["n_layers"]),
            "n_head": int(params["n_heads"]),
            "n_kv_heads": int(params["n_kv_heads"]),
            "head_dim": int(params["head_dim"]),
            "vocab_size": int(params["vocab_size"]),
            "num_experts": int(params["moe"]["num_experts"]),
            "num_experts_per_tok": int(params["moe"]["num_experts_per_tok"]),
            "expert_hidden_dim": int(params["moe"]["expert_hidden_dim"]),
            "expert_latent_dim": int(params["moe"]["expert_latent_dim"]),
            "max_position_embeddings": int(params["max_position_embeddings"]),
        },
        "quantization": {
            "experts": ("lossless repack of source compressed-tensors MXFP4 to ggml block_mxfp4 (17 B per 32 values)"
                        if expert_tier == "MXFP4" else
                        f"AutoRound {expert_tier} ({EXPERT_TIERS[expert_tier]['name']}, type "
                        f"{EXPERT_TIERS[expert_tier]['type_id']}): group-128 derived by XeWay from this checkpoint's "
                        f"own compressed-tensors MXFP4 routed experts ({EXPERT_TIERS[expert_tier]['bits']} bpw)"),
            "dense": (f"AutoRound W4A16 g64 rotated linears in AutoRoundG64Rot128 when present; "
                      f"{sum(1 for t in targets if t.dtype == 'Q8_0')} eligible dense, embedding and head matrices "
                      f"pre-packed as GGML Q8_0; norms/routers/hc/conv/small vectors exact BF16/F32"
                      if q8_dense else
                      "AutoRound W4A16 g64 rotated linears in AutoRoundG64Rot128 when present; other source "
                      "BF16/F32 bytes preserved exactly; stream logits/decay transforms as llama.cpp NemoChonk converter"),
            "autoround": "AutoRoundG64Rot128: 34 B per 64 values (32 code bytes + fp16 scale), value=(code-8)*scale"
                         if ar_targets else "none in source",
            "mtp": f"MTP layer in blk.40.* of the same tensor store; experts {expert_tier}",
            "vision": ("raw source vision tensors + derived row-break vector in vision.bin/vision.txt; "
                       "native Pixtral runtime mapping"),
        },
        "autoround": autoround_meta,
        "tier": expert_tier,
        **({"dense": {
            "format": "Q8_0",
            "q8_0_tensors": sum(1 for t in targets if t.dtype == "Q8_0"),
            "q8_0_bytes": sum(t.nbytes for t in targets if t.dtype == "Q8_0"),
        }} if q8_dense else {}),
        "metadata_file": "model.meta",
        "tensor_store": {
            "file": "tensors.bin",
            "index": "tensors.txt",
            "format": TENSOR_INDEX_FORMAT,
            "alignment": ALIGN,
            "tensors": len(targets),
            "bytes": total_text,
        },
        "experts": ({"format": "MXFP4", "ggml_type": 39,
                     "layers": expert_layers,
                     "experts_per_layer": int(params["moe"]["num_experts"]),
                     "bytes": expert_bytes}
                    if expert_tier == "MXFP4" else
                    {"format": expert_tier, "engine_format": EXPERT_TIERS[expert_tier]["name"],
                     "ggml_type": EXPERT_TIERS[expert_tier]["type_id"],
                     "bits": EXPERT_TIERS[expert_tier]["bits"],
                     "group_size": EXPERT_TIERS[expert_tier]["group"],
                     "block_bytes": EXPERT_TIERS[expert_tier]["block_bytes"],
                     "layers": expert_layers,
                     "experts_per_layer": int(params["moe"]["num_experts"]),
                     "bytes": expert_bytes}),
        "mtp": {
            "status": "ready" if geom.mtp_block is not None else "absent",
            "block": geom.mtp_block,
            "tensors": sum(1 for t in targets if geom.mtp_block is not None and
                           t.name.startswith(f"blk.{geom.mtp_block}.")),
        },
        "vision": vision_meta,
        "tokenizer": tokenizer_meta,
        "skipped_qscale_tensors": len(skipped_qscale),
    }

    files = []
    file_paths = [out_dir / "model.meta", out_dir / "tensors.txt", tensor_path]
    for extra in ("vision.bin", "vision.txt"):
        if (out_dir / extra).is_file():
            file_paths.append(out_dir / extra)
    tok_dir = out_dir / "tokenizer"
    if tok_dir.is_dir():
        file_paths.extend(sorted(p for p in tok_dir.iterdir() if p.is_file()))
    if (out_dir / "LICENSE.md").is_file():
        file_paths.append(out_dir / "LICENSE.md")
    for p in file_paths:
        rec = {"path": p.relative_to(out_dir).as_posix(), "bytes": p.stat().st_size}
        if hash_files:
            rec["sha256"] = _sha256(p)
        files.append(rec)
    manifest["files"] = files
    payload_bytes = sum(f["bytes"] for f in files)
    total = payload_bytes
    for _ in range(4):
        manifest["total_bytes"] = total
        text = json.dumps(manifest, indent=2) + "\n"
        actual = payload_bytes + len(text.encode("utf-8"))
        if actual == total:
            break
        total = actual
    manifest["total_bytes"] = total
    text = json.dumps(manifest, indent=2) + "\n"
    if payload_bytes + len(text.encode("utf-8")) != total:
        raise RuntimeError("xeway_model.json total_bytes did not converge")
    (out_dir / "xeway_model.json").write_text(text, encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=pathlib.Path, default=None, help="base safetensors checkpoint directory")
    ap.add_argument("--from-pack", type=pathlib.Path, default=None,
                    help="derive an INT4/INT3/INT2 expert tier from an existing MXFP4 native pack")
    ap.add_argument("--expert-tier", choices=("MXFP4",) + tuple(EXPERT_TIERS), default="MXFP4",
                    help="routed-expert format (MXFP4 for a source build, or an AutoRound tier)")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="native pack output directory")
    ap.add_argument("--repository", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    ap.add_argument("--revision", default="")
    ap.add_argument("--base-repository", default="", help="upstream base checkpoint repository (for AutoRound sources)")
    ap.add_argument("--base-revision", default="", help="upstream base checkpoint revision (for AutoRound sources)")
    ap.add_argument("--q8-dense", action="store_true",
                    help="pre-pack eligible BF16/F16/F32 dense, embedding and head matrices as GGML Q8_0")
    ap.add_argument("--no-mtp", action="store_true", help="omit MTP tensors and nextn metadata")
    ap.add_argument("--no-vision", action="store_true", help="omit the raw vision store")
    ap.add_argument("--no-hash", action="store_true", help="skip per-file SHA-256 in the manifest")
    args = ap.parse_args()
    if args.from_pack is not None:
        if args.model is not None:
            ap.error("--from-pack and --model are mutually exclusive")
        if args.expert_tier == "MXFP4" and not args.q8_dense:
            ap.error("--from-pack needs --expert-tier INT4/INT3/INT2 or --q8-dense")
        manifest = derive_tier_pack(args.from_pack, args.out, args.expert_tier,
                                    q8_dense=args.q8_dense, hash_files=not args.no_hash)
    else:
        if args.model is None:
            ap.error("--model is required unless --from-pack is given")
        manifest = build_native_pack(args.model, args.out, repository=args.repository, revision=args.revision,
                                     base_repository=args.base_repository, base_revision=args.base_revision,
                                     include_mtp=not args.no_mtp, include_vision=not args.no_vision,
                                     hash_files=not args.no_hash, expert_tier=args.expert_tier,
                                     q8_dense=args.q8_dense)
    print(f"nemochonk-native: wrote {args.out} ({manifest['format']}): "
          f"{manifest['tensor_store']['tensors']} tensors, {manifest['tensor_store']['bytes'] / 2**30:.2f} GiB, "
          f"experts {manifest['experts']['format']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
