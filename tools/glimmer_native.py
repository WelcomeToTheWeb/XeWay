#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Build a GGUF-free XeWay Native pack for Muse Glimmer 1.5 30B from Intel's MXFP4 AutoRound checkpoint.

Upstream checkpoint: intel-ai/Muse-Glimmer-1.5-30B-MXFP4-Mixed-W4A16 (Apache-2.0, compressed-tensors MXFP4
for all 52 dense language layers + embed/head + vision fc1, MXFP8 for vision attention/fc2, BF16 for norms,
vision adapter/projection, patch & position embeddings).

Optional native DFlash2 drafter: meta-models/Muse-Glimmer-1.5-30B-assistant (Apache-2.0 safetensors),
packed via engine/tools/dflash2_pack.py into dflash2.pack with zero GGUF.

Outputs (xeway-native-plain-v1, zero .gguf files):
  xeway_model.json   pack manifest (source pins, geometry, quantization breakdown, file sizes & SHA-256)
  model.meta         XeWay meta file with muse-glimmer architecture keys
  tensors.bin/txt    canonical blk.N.* dense tensors (Mxfp4 BlockX8 / AutoRound3 / AutoRound2 / F32 norms)
  vision.bin/txt     native vision store (xeway-native-vision-v1, projector_type=muse-glimmer-1.5)
  dflash2.pack       optional native DFlash2 drafter (DF2P format, Q4_0 matrices + BF16 selector)
  tokenizer/         native BPE tokenizer + ATEM chat template + special_ids (<|eot|>, <|patch|>, <|video|>)
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import autoround_qwen4_native as A  # noqa: E402
import autoround_qwen4_pack as P  # noqa: E402

ALIGN = 64
VISION_INDEX_FORMAT = "xeway-native-vision-v1"

# E4M3FN lookup table (256 entries, float32) for decoding MXFP8 vision tensors.
def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = 0.0  # NaN -> 0
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = np.float32(sign * val)
    return lut


_E4M3_LUT = _build_e4m3_lut()
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class HashWriter:
    def __init__(self, f, do_hash: bool = True):
        self.f = f
        self.h = hashlib.sha256() if do_hash else None

    def write(self, data: bytes | memoryview) -> None:
        self.f.write(data)
        if self.h is not None:
            self.h.update(data)

    def hexdigest(self) -> str | None:
        return self.h.hexdigest() if self.h is not None else None


class SafeTensorsIndex:
    """Minimal zero-torch sharded safetensors reader."""

    def __init__(self, ckpt_dir: pathlib.Path):
        self.dir = ckpt_dir
        idx_path = ckpt_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = idx["weight_map"]
        else:
            single = ckpt_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no safetensors index or model.safetensors in {ckpt_dir}")
            self.weight_map = {}
            hdr = self._read_header(single)[0]
            for k in hdr:
                if k != "__metadata__":
                    self.weight_map[k] = "model.safetensors"
        self._headers: dict[str, tuple[dict, int]] = {}

    @staticmethod
    def _read_header(path: pathlib.Path) -> tuple[dict, int]:
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        hdr.pop("__metadata__", None)
        return hdr, 8 + hlen

    def _shard_info(self, shard: str) -> tuple[dict, int]:
        if shard not in self._headers:
            self._headers[shard] = self._read_header(self.dir / shard)
        return self._headers[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> tuple[str, list[int]]:
        shard = self.weight_map[name]
        hdr, _ = self._shard_info(shard)
        info = hdr[name]
        return info["dtype"], list(info["shape"])

    def read_raw(self, name: str) -> tuple[str, list[int], bytes]:
        shard = self.weight_map[name]
        hdr, base = self._shard_info(shard)
        info = hdr[name]
        lo, hi = info["data_offsets"]
        with open(self.dir / shard, "rb") as f:
            f.seek(base + lo)
            buf = f.read(hi - lo)
        return info["dtype"], list(info["shape"]), buf

    def read_u8(self, name: str) -> np.ndarray:
        dtype, shape, buf = self.read_raw(name)
        if dtype not in ("U8", "F8_E4M3"):
            raise ValueError(f"{name}: expected U8/F8_E4M3, got {dtype}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(shape).copy()

    def read_f32(self, name: str) -> np.ndarray:
        dtype, shape, buf = self.read_raw(name)
        if dtype == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"{name}: unsupported float dtype {dtype}")

    def read_bf16_u16(self, name: str) -> np.ndarray:
        dtype, shape, buf = self.read_raw(name)
        if dtype == "BF16":
            return np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()
        arr = self.read_f32(name)
        return f32_to_bf16_u16(arr)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def unpermute_rope_rows(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """Invert HF rotate_half layout to ggml/XeStrata adjacent-pair (NORM) RoPE layout along axis 0."""
    if arr.ndim == 2:
        d0, d1 = arr.shape
        return np.ascontiguousarray(arr.reshape(n_heads, 2, d0 // n_heads // 2, d1).transpose(0, 2, 1, 3).reshape(d0, d1))
    if arr.ndim == 1:
        (d0,) = arr.shape
        return np.ascontiguousarray(arr.reshape(n_heads, 2, d0 // n_heads // 2).transpose(0, 2, 1).reshape(d0))
    raise ValueError(f"unpermute_rope_rows: unexpected shape {arr.shape}")


def decode_mxfp4_to_f32(packed_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Decode compressed-tensors MXFP4 (even_low U8 + E8M0/32) to float32 [rows, cols]."""
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lo = _E2M1_LUT[packed_u8 & np.uint8(0x0F)]
    hi = _E2M1_LUT[(packed_u8 >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    sc = (scale_u8.astype(np.uint32) << np.uint32(23)).view(np.float32)
    return (vals.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)


def decode_mxfp8_to_f32(w_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Decode compressed-tensors MXFP8 (F8_E4M3 + E8M0/32) to float32 [rows, cols]."""
    rows, cols = w_u8.shape
    vals = _E4M3_LUT[w_u8]
    sc = (scale_u8.astype(np.uint32) << np.uint32(23)).view(np.float32)
    return (vals.reshape(rows, cols // 32, 32) * sc[:, :, None]).reshape(rows, cols)


def pack_mxfp4_blockx8(packed_u8: np.ndarray, scale_u8: np.ndarray) -> bytes:
    """Lossless regroup of compressed-tensors MXFP4 (even_low, E8M0/32) -> kNativeMxfp4 BlockX8 (136 B / 256 vals)."""
    return A.mxfp4_packed_to_blocks(packed_u8, scale_u8).tobytes()


def quantize_ar3_or_ar2(w_f32: np.ndarray, fmt: str) -> bytes:
    """MSE-optimal clipped AutoRound3 (52 B/128) or AutoRound2 (36 B/128) rows."""
    if fmt == "AutoRound3":
        return A.autoround3_rows(w_f32).tobytes()
    if fmt == "AutoRound2":
        return A.autoround2_rows(w_f32).tobytes()
    raise ValueError(f"unsupported quant format: {fmt}")


def role_format(tier: str, layer: int, role: str, n_layers: int, swa_pattern: list[bool]) -> str:
    """Return XeWay tensor type name ('Mxfp4', 'AutoRound3', 'AutoRound2') for a language-layer projection."""
    if tier == "mxfp4":
        return "Mxfp4"
    boundary = layer in (0, 1, n_layers - 2, n_layers - 1)
    is_full_attn = not swa_pattern[layer]
    critical_full = is_full_attn and role in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "ffn_down")
    protected = boundary or critical_full
    if tier == "int3":
        return "Mxfp4" if protected else "AutoRound3"
    if tier == "int2":
        return "AutoRound3" if protected else "AutoRound2"
    raise ValueError(f"unknown tier: {tier}")


def write_model_meta(out: pathlib.Path, tc: dict) -> pathlib.Path:
    n_layers = int(tc["num_hidden_layers"])
    head_dim = int(tc["head_dim"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    layer_types = tc.get("layer_types") or [("sliding_attention" if i % 4 < 3 else "full_attention") for i in range(n_layers)]
    swa_flags = ["1" if t == "sliding_attention" else "0" for t in layer_types]
    rope_theta = float((tc.get("rope_parameters") or {}).get("rope_theta", 500000.0))
    lines = [
        "# xeway native model meta v1 -- generated by tools/glimmer_native.py",
        "general.architecture string muse-glimmer",
        "general.name string intel-ai/Muse-Glimmer-1.5-30B-MXFP4-Mixed-W4A16",
        "general.license string apache-2.0",
        f"muse-glimmer.block_count u32 {n_layers}",
        f"muse-glimmer.embedding_length u32 {int(tc['hidden_size'])}",
        f"muse-glimmer.feed_forward_length u32 {int(tc['intermediate_size'])}",
        f"muse-glimmer.attention.head_count u32 {n_head}",
        f"muse-glimmer.attention.head_count_kv u32 {n_head_kv}",
        f"muse-glimmer.attention.key_length u32 {head_dim}",
        f"muse-glimmer.attention.value_length u32 {head_dim}",
        f"muse-glimmer.attention.layer_norm_rms_epsilon f32 {float(tc.get('rms_norm_eps', 1e-5))!r}",
        f"muse-glimmer.rope.freq_base f32 {rope_theta!r}",
        f"muse-glimmer.attention.sliding_window u32 {int(tc.get('sliding_window', 2048))}",
        f"muse-glimmer.attention.sliding_window_pattern array_u32 {','.join(swa_flags)}",
        f"muse-glimmer.context_length u32 {int(tc.get('max_position_embeddings', 1048576))}",
        f"muse-glimmer.logit_scale f32 {float(tc['output_multiplier'])!r}",
        f"muse-glimmer.final_logit_softcapping f32 {float(tc.get('final_logit_softcapping', 20.0))!r}",
    ]
    p = out / "model.meta"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return p


def write_vision(src: SafeTensorsIndex, cfg: dict, out: pathlib.Path, hash_files: bool) -> dict:
    vc = cfg.get("vision_config") or {}
    tc = cfg.get("text_config") or cfg
    n_layers = int(vc.get("num_hidden_layers", 50))
    width = int(vc.get("hidden_size", 1536))
    ffn = int(vc.get("intermediate_size", 8960))
    heads = int(vc.get("num_attention_heads", 16))
    patch = int(vc.get("patch_size", 14))
    merge = int(vc.get("merge_size", 2))
    pos_grid = int(vc.get("pos_emb_height", 32))
    proj_hidden = int(vc.get("adapter_hidden_size", 4096))
    out_dim = int(tc.get("hidden_size", 6656))
    eps = float(vc.get("layer_norm_eps", 1e-5))
    rope_theta = float(vc.get("rope_theta", 10000.0))

    def load_vis_linear_bf16(prefix: str, permute_heads: int = 0) -> np.ndarray:
        if src.has(prefix + ".weight_packed"):
            w = decode_mxfp4_to_f32(src.read_u8(prefix + ".weight_packed"), src.read_u8(prefix + ".weight_scale"))
        elif src.has(prefix + ".weight_scale"):
            w = decode_mxfp8_to_f32(src.read_u8(prefix + ".weight"), src.read_u8(prefix + ".weight_scale"))
        else:
            w = src.read_f32(prefix + ".weight")
        if permute_heads > 0:
            w = unpermute_rope_rows(w, permute_heads)
        return f32_to_bf16_u16(w)

    def load_f32(name: str, permute_heads: int = 0) -> np.ndarray:
        arr = src.read_f32(name)
        if permute_heads > 0:
            arr = unpermute_rope_rows(arr, permute_heads)
        return np.ascontiguousarray(arr, dtype=np.float32)

    records: list[dict] = []
    vpath = out / "vision.bin"
    tmp = vpath.with_suffix(".bin.part")
    offset = 0

    def emit(wf: HashWriter, name: str, dtype: str, arr: np.ndarray) -> None:
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (-offset) % ALIGN
        if pad:
            wf.write(b"\0" * pad)
            offset += pad
        rec_off = offset
        wf.write(raw)
        offset += len(raw)
        records.append({
            "name": name,
            "dtype": dtype,
            "shape": list(arr.shape),
            "offset": rec_off,
            "bytes": len(raw),
        })

    with open(tmp, "wb") as raw_f:
        wf = HashWriter(raw_f, hash_files)
        # Temporal patch embedding: split pt=2 slabs into v.patch_embd.weight and v.patch_embd.weight.1
        pe = load_f32("model.vision_tower.patch_embedder.patch_embedding.weight")
        pt = int(vc.get("patch_temporal", 2))
        if pe.shape == (width, pt * 3 * patch * patch):
            pe = pe.reshape(width, pt, 3, patch, patch)
        elif pe.shape == (width, 3, pt, patch, patch):
            pe = np.ascontiguousarray(pe.transpose(0, 2, 1, 3, 4))
        elif pe.shape == (width, pt, 3, patch, patch):
            pass
        else:
            raise ValueError(f"unexpected patch_embedding shape {pe.shape}")
        emit(wf, "v.patch_embd.weight", "F32", np.ascontiguousarray(pe[:, 0, :, :, :]))
        emit(wf, "v.patch_embd.weight.1", "F32", np.ascontiguousarray(pe[:, 1, :, :, :]))

        pos = load_f32("model.vision_tower.patch_embedder.position_embedding_table.weight")
        pos = pos.reshape(pos_grid * pos_grid, width)
        emit(wf, "v.position_embd.weight", "F32", pos)
        emit(wf, "v.pre_ln.weight", "F32", load_f32("model.vision_tower.ln_pre.weight"))
        emit(wf, "v.pre_ln.bias", "F32", load_f32("model.vision_tower.ln_pre.bias"))
        emit(wf, "v.post_ln.weight", "F32", load_f32("model.vision_tower.ln_post.weight"))
        emit(wf, "v.post_ln.bias", "F32", load_f32("model.vision_tower.ln_post.bias"))

        for i in range(n_layers):
            sp = f"model.vision_tower.layers.{i}"
            dp = f"v.blk.{i}"
            emit(wf, f"{dp}.ln1.weight", "F32", load_f32(f"{sp}.norm1.weight"))
            emit(wf, f"{dp}.ln1.bias", "F32", load_f32(f"{sp}.norm1.bias"))
            emit(wf, f"{dp}.ln2.weight", "F32", load_f32(f"{sp}.norm2.weight"))
            emit(wf, f"{dp}.ln2.bias", "F32", load_f32(f"{sp}.norm2.bias"))
            emit(wf, f"{dp}.attn_q.weight", "BF16", load_vis_linear_bf16(f"{sp}.attn.q_proj", permute_heads=heads))
            emit(wf, f"{dp}.attn_q.bias", "F32", load_f32(f"{sp}.attn.q_proj.bias", permute_heads=heads))
            emit(wf, f"{dp}.attn_k.weight", "BF16", load_vis_linear_bf16(f"{sp}.attn.k_proj", permute_heads=heads))
            emit(wf, f"{dp}.attn_k.bias", "F32", load_f32(f"{sp}.attn.k_proj.bias", permute_heads=heads))
            emit(wf, f"{dp}.attn_v.weight", "BF16", load_vis_linear_bf16(f"{sp}.attn.v_proj"))
            emit(wf, f"{dp}.attn_v.bias", "F32", load_f32(f"{sp}.attn.v_proj.bias"))
            emit(wf, f"{dp}.attn_out.weight", "BF16", load_vis_linear_bf16(f"{sp}.attn.proj"))
            emit(wf, f"{dp}.attn_out.bias", "F32", load_f32(f"{sp}.attn.proj.bias"))
            emit(wf, f"{dp}.ffn_up.weight", "BF16", load_vis_linear_bf16(f"{sp}.mlp.fc1"))
            emit(wf, f"{dp}.ffn_up.bias", "F32", load_f32(f"{sp}.mlp.fc1.bias"))
            emit(wf, f"{dp}.ffn_down.weight", "BF16", load_vis_linear_bf16(f"{sp}.mlp.fc2"))
            emit(wf, f"{dp}.ffn_down.bias", "F32", load_f32(f"{sp}.mlp.fc2.bias"))

        emit(wf, "mm.0.weight", "BF16", load_vis_linear_bf16("model.vision_adapter.fc1"))
        emit(wf, "mm.1.weight", "BF16", load_vis_linear_bf16("model.vision_adapter.fc2"))
        emit(wf, "mm.2.weight", "BF16", load_vis_linear_bf16("model.vision_projection"))

        if offset % ALIGN:
            wf.write(b"\0" * ((-offset) % ALIGN))
            offset += (-offset) % ALIGN
        total_bytes = raw_f.tell()
        v_sha = wf.hexdigest()
    tmp.replace(vpath)

    vision_meta = {
        "projector_type": "muse-glimmer-1.5",
        "block_count": str(n_layers),
        "embedding_length": str(width),
        "feed_forward_length": str(ffn),
        "attention.head_count": str(heads),
        "patch_size": str(patch),
        "spatial_merge_size": str(merge),
        "projection_dim": str(out_dim),
        "attention.layer_norm_epsilon": repr(eps),
        "rope.freq_base": repr(rope_theta),
        "pos_grid": str(pos_grid),
        "projector_hidden": str(proj_hidden),
        "video_pool_factor": "2",
        "video_max_frame_tokens": "256",
    }
    with open(out / "vision.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# xeway native vision source index v1 -- generated by tools/glimmer_native.py\n")
        for k in sorted(vision_meta):
            f.write(f"# meta {k} {vision_meta[k]}\n")
        f.write(f"# align {ALIGN} file vision.bin total_bytes {total_bytes} tensors {len(records)}\n")
        f.write("# name dtype shape offset bytes\n")
        for r in records:
            f.write(f"{r['name']} {r['dtype']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")
    return {
        "status": "ready",
        "format": VISION_INDEX_FORMAT,
        "projector_type": "muse-glimmer-1.5",
        "file": "vision.bin",
        "index": "vision.txt",
        "tensors": len(records),
        "bytes": total_bytes,
        "sha256": v_sha,
        "blocks": n_layers,
        "projection_dim": out_dim,
    }


def write_tokenizer(ckpt_dir: pathlib.Path, out: pathlib.Path, tc: dict) -> dict:
    tok = out / "tokenizer"
    if tok.exists():
        shutil.rmtree(tok)
    sys.path.insert(0, str(ROOT / "engine" / "tools"))
    import strata_tokenizer as ST

    tk = ST.Tokenizer.from_hf(ckpt_dir / "tokenizer.json")
    tpl_path = ckpt_dir / "chat_template.jinja"
    tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else None
    P.promote_template_specials(tk, tpl)
    vocab = int(tc.get("vocab_size", len(tk.tokens)))
    for i in range(len(tk.tokens), vocab):
        name = f"[PAD{i}]"
        tk.tokens.append(name)
        tk.ids[name] = i
        tk.token_types.append(5)
        tk.special_ids[name] = i
    sp: dict[str, int] = {}
    for gguf_key, tok_str, fallback in (
        ("tokenizer.ggml.bos_token_id", "<|bos|>", tc.get("bos_token_id")),
        ("tokenizer.ggml.eos_token_id", "<|eos|>", tc.get("eos_token_id")),
        ("tokenizer.ggml.eot_token_id", "<|eot|>", 200008),
        ("tokenizer.ggml.padding_token_id", "<|pad|>", tc.get("pad_token_id")),
    ):
        idx = tk.ids.get(tok_str)
        if idx is None and fallback is not None:
            idx = int(fallback)
        if idx is not None:
            sp[gguf_key] = int(idx)
    for literal in ("<|patch|>", "<|video|>", "<|eot|>", "<|eom|>"):
        if literal in tk.ids:
            sp[literal] = int(tk.ids[literal])
    tk.special_ids = sp
    ST.write_bpe(tk, tok, tpl)
    return {"status": "ready", "dir": "tokenizer", "files": sorted(p.name for p in tok.iterdir() if p.is_file())}


def write_dflash(dflash_dir: pathlib.Path, out: pathlib.Path, hash_files: bool) -> dict:
    pack_path = out / "dflash2.pack"
    st_path = dflash_dir / "model.safetensors"
    cfg_path = dflash_dir / "config.json"
    if not st_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(f"DFlash safetensors or config.json missing in {dflash_dir}")
    cmd = [
        sys.executable,
        str(ROOT / "engine" / "tools" / "dflash2_pack.py"),
        str(st_path),
        str(cfg_path),
        str(pack_path),
        "--q4_0",
    ]
    subprocess.run(cmd, check=True)
    return {
        "status": "ready",
        "kind": "dflash2",
        "file": "dflash2.pack",
        "bytes": pack_path.stat().st_size,
        "sha256": _sha256(pack_path) if hash_files else None,
        "source": "meta-models/Muse-Glimmer-1.5-30B-assistant",
    }


def _hardlink_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_pack(
    ckpt_dir: pathlib.Path,
    out_dir: pathlib.Path,
    tier: str,
    source_repo: str,
    source_revision: str,
    dflash_dir: pathlib.Path | None,
    reuse_pack: pathlib.Path | None,
    hash_files: bool,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config") or cfg
    src = SafeTensorsIndex(ckpt_dir)

    n_layers = int(tc["num_hidden_layers"])
    n_head = int(tc["num_attention_heads"])
    n_head_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    q_scale = float(tc.get("qk_scale_factor", 3.87))
    layer_types = tc.get("layer_types") or [("sliding_attention" if i % 4 < 3 else "full_attention") for i in range(n_layers)]
    swa_pattern = [t == "sliding_attention" for t in layer_types]

    write_model_meta(out_dir, tc)

    records: list[dict] = []
    fmt_counts: dict[str, int] = {}
    fmt_bytes: dict[str, int] = {}
    tpath = out_dir / "tensors.bin"
    tmp = tpath.with_suffix(".bin.part")
    offset = 0

    def emit_bytes(wf: HashWriter, name: str, dtype: str, gguf_shape: list[int], raw: bytes) -> None:
        nonlocal offset
        pad = (-offset) % ALIGN
        if pad:
            wf.write(b"\0" * pad)
            offset += pad
        rec_off = offset
        wf.write(raw)
        offset += len(raw)
        records.append({
            "name": name,
            "type": dtype,
            "shape": gguf_shape,
            "offset": rec_off,
            "bytes": len(raw),
        })
        fmt_counts[dtype] = fmt_counts.get(dtype, 0) + 1
        fmt_bytes[dtype] = fmt_bytes.get(dtype, 0) + len(raw)

    def emit_proj(wf: HashWriter, hf_prefix: str, gguf_name: str, target_fmt: str, permute_heads: int = 0) -> None:
        if src.has(hf_prefix + ".weight_packed"):
            wp = src.read_u8(hf_prefix + ".weight_packed")
            ws = src.read_u8(hf_prefix + ".weight_scale")
            if permute_heads > 0:
                wp = unpermute_rope_rows(wp, permute_heads)
                ws = unpermute_rope_rows(ws, permute_heads)
            out_f, half_in = wp.shape
            in_f = half_in * 2
            if target_fmt == "Mxfp4":
                raw = pack_mxfp4_blockx8(wp, ws)
            else:
                w_f32 = decode_mxfp4_to_f32(wp, ws)
                raw = quantize_ar3_or_ar2(w_f32, target_fmt)
        else:
            w_f32 = src.read_f32(hf_prefix + ".weight")
            if permute_heads > 0:
                w_f32 = unpermute_rope_rows(w_f32, permute_heads)
            out_f, in_f = w_f32.shape
            if target_fmt == "Mxfp4":
                raise ValueError(f"{hf_prefix} is not MXFP4 in checkpoint")
            raw = quantize_ar3_or_ar2(w_f32, target_fmt)
        # GGUF shape order: [in_f, out_f] (dim 0 varies fastest)
        emit_bytes(wf, gguf_name, target_fmt, [in_f, out_f], raw)

    def emit_f32_vec(wf: HashWriter, name: str, vec: np.ndarray) -> None:
        v = np.ascontiguousarray(vec, dtype=np.float32).reshape(-1)
        emit_bytes(wf, name, "F32", [int(v.shape[0])], v.tobytes())

    q_norm_vec = np.full((head_dim,), q_scale, dtype=np.float32)
    k_norm_vec = np.ones((head_dim,), dtype=np.float32)

    with open(tmp, "wb") as raw_f:
        wf = HashWriter(raw_f, hash_files)
        # Protect token_embd & output head in lossless Mxfp4 across all tiers
        emit_proj(wf, "model.language_model.embed_tokens", "token_embd.weight", "Mxfp4")
        emit_proj(wf, "lm_head", "output.weight", "Mxfp4")
        emit_f32_vec(wf, "output_norm.weight", src.read_f32("model.language_model.norm.weight"))

        for l in range(n_layers):
            hp = f"model.language_model.layers.{l}"
            gp = f"blk.{l}"
            # All 4 block layernorms use +1.0 shift (muse_glimmer.py norm_shift)
            emit_f32_vec(wf, f"{gp}.attn_norm.weight", src.read_f32(f"{hp}.input_layernorm.weight") + 1.0)
            emit_f32_vec(wf, f"{gp}.post_attention_norm.weight", src.read_f32(f"{hp}.post_attention_layernorm.weight") + 1.0)
            emit_f32_vec(wf, f"{gp}.ffn_norm.weight", src.read_f32(f"{hp}.pre_feedforward_layernorm.weight") + 1.0)
            emit_f32_vec(wf, f"{gp}.post_ffw_norm.weight", src.read_f32(f"{hp}.post_feedforward_layernorm.weight") + 1.0)
            emit_f32_vec(wf, f"{gp}.attn_q_norm.weight", q_norm_vec)
            emit_f32_vec(wf, f"{gp}.attn_k_norm.weight", k_norm_vec)

            emit_proj(wf, f"{hp}.self_attn.q_proj", f"{gp}.attn_q.weight",
                      role_format(tier, l, "attn_q", n_layers, swa_pattern), permute_heads=n_head)
            emit_proj(wf, f"{hp}.self_attn.k_proj", f"{gp}.attn_k.weight",
                      role_format(tier, l, "attn_k", n_layers, swa_pattern), permute_heads=n_head_kv)
            emit_proj(wf, f"{hp}.self_attn.v_proj", f"{gp}.attn_v.weight",
                      role_format(tier, l, "attn_v", n_layers, swa_pattern))
            emit_proj(wf, f"{hp}.self_attn.o_proj", f"{gp}.attn_output.weight",
                      role_format(tier, l, "attn_output", n_layers, swa_pattern))
            emit_proj(wf, f"{hp}.self_attn.gate_proj", f"{gp}.attn_gate.weight",
                      role_format(tier, l, "attn_gate", n_layers, swa_pattern))
            emit_proj(wf, f"{hp}.mlp.gate_proj", f"{gp}.ffn_gate.weight",
                      role_format(tier, l, "ffn_gate", n_layers, swa_pattern))
            emit_proj(wf, f"{hp}.mlp.up_proj", f"{gp}.ffn_up.weight",
                      role_format(tier, l, "ffn_up", n_layers, swa_pattern))
            emit_proj(wf, f"{hp}.mlp.down_proj", f"{gp}.ffn_down.weight",
                      role_format(tier, l, "ffn_down", n_layers, swa_pattern))
            if (l + 1) % 10 == 0 or l + 1 == n_layers:
                print(f"  [{tier}] packed layer {l + 1}/{n_layers} ({offset / 1e9:.2f} GB)", flush=True)

        if offset % ALIGN:
            wf.write(b"\0" * ((-offset) % ALIGN))
            offset += (-offset) % ALIGN
        tensors_bytes = raw_f.tell()
        tensors_sha = wf.hexdigest()
    tmp.replace(tpath)

    with open(out_dir / "tensors.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("# xeway native tensor store v1 -- generated by tools/glimmer_native.py\n")
        f.write(f"# align {ALIGN} file tensors.bin total_bytes {tensors_bytes} tensors {len(records)}\n")
        for r in records:
            f.write(f"{r['name']} {r['type']} {','.join(str(x) for x in r['shape'])} {r['offset']} {r['bytes']}\n")

    # Vision, tokenizer, and optional DFlash2 (reused via hardlinks when --reuse-pack is provided)
    if reuse_pack is not None and (reuse_pack / "vision.bin").is_file():
        _hardlink_or_copy(reuse_pack / "vision.bin", out_dir / "vision.bin")
        _hardlink_or_copy(reuse_pack / "vision.txt", out_dir / "vision.txt")
        rm = json.loads((reuse_pack / "xeway_model.json").read_text(encoding="utf-8"))
        vision_info = dict(rm.get("vision") or {"status": "ready", "file": "vision.bin", "index": "vision.txt"})
    else:
        vision_info = write_vision(src, cfg, out_dir, hash_files)

    if reuse_pack is not None and (reuse_pack / "tokenizer").is_dir():
        tok_dst = out_dir / "tokenizer"
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        tok_dst.mkdir(parents=True, exist_ok=True)
        for p in (reuse_pack / "tokenizer").iterdir():
            if p.is_file():
                _hardlink_or_copy(p, tok_dst / p.name)
        tok_info = {"status": "ready", "dir": "tokenizer", "files": sorted(p.name for p in tok_dst.iterdir() if p.is_file())}
    else:
        tok_info = write_tokenizer(ckpt_dir, out_dir, tc)

    if reuse_pack is not None and (reuse_pack / "dflash2.pack").is_file():
        _hardlink_or_copy(reuse_pack / "dflash2.pack", out_dir / "dflash2.pack")
        rm = json.loads((reuse_pack / "xeway_model.json").read_text(encoding="utf-8"))
        dflash_info = dict(rm.get("drafter") or {"status": "ready", "kind": "dflash2", "file": "dflash2.pack"})
    elif dflash_dir is not None:
        dflash_info = write_dflash(dflash_dir, out_dir, hash_files)
    else:
        dflash_info = {"status": "absent"}

    for extra in ("LICENSE", "USAGE_POLICY.md"):
        if (ckpt_dir / extra).is_file():
            shutil.copy2(ckpt_dir / extra, out_dir / extra)

    # File inventory
    inv_paths = [out_dir / "model.meta", out_dir / "tensors.txt", out_dir / "tensors.bin",
                 out_dir / "vision.bin", out_dir / "vision.txt"]
    if dflash_info.get("status") == "ready":
        inv_paths.append(out_dir / "dflash2.pack")
    for p in sorted((out_dir / "tokenizer").iterdir()):
        if p.is_file():
            inv_paths.append(p)
    for extra in ("LICENSE", "USAGE_POLICY.md"):
        if (out_dir / extra).is_file():
            inv_paths.append(out_dir / extra)

    files_inv = []
    for p in inv_paths:
        rel = p.relative_to(out_dir).as_posix()
        rec = {"path": rel, "bytes": p.stat().st_size}
        if hash_files:
            if rel == "tensors.bin" and tensors_sha:
                rec["sha256"] = tensors_sha
            elif rel == "vision.bin" and vision_info.get("sha256"):
                rec["sha256"] = vision_info["sha256"]
            elif rel == "dflash2.pack" and dflash_info.get("sha256"):
                rec["sha256"] = dflash_info["sha256"]
            else:
                rec["sha256"] = _sha256(p)
        files_inv.append(rec)

    manifest = {
        "format": "xeway-native-plain-v1",
        "version": 1,
        "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "repository": source_repo,
            "revision": source_revision,
            "base_model": "meta-models/Muse-Glimmer-1.5-30B",
        },
        "architecture": "muse-glimmer",
        "tier": tier.upper(),
        "config": {
            "hidden_size": int(tc["hidden_size"]),
            "num_hidden_layers": n_layers,
            "intermediate_size": int(tc["intermediate_size"]),
            "num_attention_heads": n_head,
            "num_key_value_heads": n_head_kv,
            "head_dim": head_dim,
            "vocab_size": int(tc["vocab_size"]),
            "sliding_window": int(tc.get("sliding_window", 2048)),
            "max_position_embeddings": int(tc.get("max_position_embeddings", 1048576)),
        },
        "quantization": {
            "tier": tier.upper(),
            "format_counts": fmt_counts,
            "format_bytes": fmt_bytes,
            "policy": (
                "Lossless MXFP4 BlockX8 (4.25 bpw) regrouped from Intel AutoRound checkpoint"
                if tier == "mxfp4" else
                "Playbook sensitivity-ranked mixed INT3: boundary layers (0,1,50,51) + interior full-attention "
                "attn/ffn_down + embed/head in lossless MXFP4, rest MSE-clipped AutoRound3 (3.25 bpw)"
                if tier == "int3" else
                "Playbook sensitivity-ranked mixed INT2: embed/head lossless MXFP4, boundary + interior full-attention "
                "attn/ffn_down MSE-clipped AutoRound3 (3.25 bpw), rest MSE-clipped AutoRound2 (2.25 bpw)"
            ),
        },
        "metadata_file": "model.meta",
        "dense": {
            "file": "tensors.bin",
            "index": "tensors.txt",
            "tensors": len(records),
            "bytes": tensors_bytes,
        },
        "resident_bytes": tensors_bytes + (dflash_info.get("bytes", 0) if dflash_info.get("status") == "ready" else 0),
        "vision": {k: v for k, v in vision_info.items() if k != "sha256"},
        "drafter": {k: v for k, v in dflash_info.items() if k != "sha256"},
        "tokenizer": tok_info,
        "files": files_inv,
        "engine_contract": {
            "loader": "xeway-native-plain-v1",
            "no_gguf_weight_shard": True,
            "no_gguf_metadata_shard": True,
        },
    }
    mpath = out_dir / "xeway_model.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_pack = sum(f["bytes"] for f in files_inv) + mpath.stat().st_size
    print(f"DONE [{tier.upper()}]: tensors={tensors_bytes/1e9:.2f} GB, total_pack={total_pack/1e9:.2f} GB -> {out_dir}")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Muse Glimmer 1.5 XeWay Native packs (MXFP4/INT3/INT2)")
    ap.add_argument("--model", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--tier", choices=["mxfp4", "int3", "int2"], default="mxfp4")
    ap.add_argument("--source-repo", default="intel-ai/Muse-Glimmer-1.5-30B-MXFP4-Mixed-W4A16")
    ap.add_argument("--source-revision", default="cad6c568aa63f1a37557d90f265d6437f72c6c19")
    ap.add_argument("--dflash-model", type=pathlib.Path, default=None)
    ap.add_argument("--reuse-pack", type=pathlib.Path, default=None)
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()
    build_pack(
        ckpt_dir=args.model,
        out_dir=args.out,
        tier=args.tier,
        source_repo=args.source_repo,
        source_revision=args.source_revision,
        dflash_dir=args.dflash_model,
        reuse_pack=args.reuse_pack,
        hash_files=not args.no_hash,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
