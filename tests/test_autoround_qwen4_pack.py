# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only tests for tools/autoround_qwen4_pack.py (no GPU, no model download)."""
from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))

import autoround_qwen4_pack as A  # noqa: E402
import autoround_qwen4_native as N  # noqa: E402
import gguf_reader as G           # noqa: E402


def _pack_autoround_words(codes: np.ndarray) -> np.ndarray:
    """codes [rows, in] -> AutoRound int32 words [rows, in/8] (8 codes per word, little-endian)."""
    rows, cols = codes.shape
    words = np.zeros((rows, cols // 8), dtype="<i4")
    for j in range(cols // 8):
        w = np.zeros(rows, dtype=np.uint32)
        for k in range(8):
            w |= codes[:, j * 8 + k].astype(np.uint32) << (4 * k)
        words[:, j] = w.view(np.int32)
    return words


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        o0 = len(body)
        body += raw
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [o0, len(body)]}
    h = json.dumps(header, separators=(",", ":")).encode()
    pad = (-len(h)) % 8
    h += b" " * pad
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(body))


def _bf16(shape, fill=None):
    if fill is None:
        arr = np.zeros(int(np.prod(shape)), dtype="<u2")
    else:
        v = np.float32(fill)
        u = v.view(np.uint32) >> 16
        arr = np.full(int(np.prod(shape)), u, dtype="<u2")
    return "BF16", list(shape), arr.tobytes()


def _tensor_dict(tc: dict) -> dict:
    hidden = tc["hidden_size"]
    n_ff = tc["moe_intermediate_size"]
    hc_dim = tc["hc_count"] * hidden
    hc = tc["hc_count"]
    hc_lr = tc["hc_lowrank"]
    n_expert = tc["num_experts"]
    n_head, n_kv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    idx_q, idx_kd = tc["indexer_n_heads"], tc["indexer_head_dim"]
    kv = tc["linear_num_key_heads"]
    vh = tc["linear_num_value_heads"]
    state = tc["linear_key_head_dim"]
    conv_k = tc["linear_conv_kernel_dim"]
    conv_dim = 2 * kv * state + vh * state
    ssm_val = vh * state
    ple_hd = hidden // ((tc["ngram_size"] - 1) * tc["heads_per_ngram"])
    n_ple_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
    T = {}
    T["model.language_model.embed_tokens.weight"] = _bf16([tc["vocab_size"], hidden])
    T["lm_head.weight"] = _bf16([tc["vocab_size"], hidden])
    T["model.language_model.hyper_connection_mixer.hc_norm.weight"] = _bf16([hc_dim], fill=0.5)
    T["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = _bf16([hc_lr, hc_dim])
    T["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = _bf16([hc_dim, hc_lr])

    def add_layer(hp: str, qsa: bool, autoround_exps: bool):
        T[hp + "attn_hyper_connection.hc_norm.weight"] = _bf16([hc_dim], fill=0.5)
        T[hp + "attn_hyper_connection.input_mix_weight_down.weight"] = _bf16([hc_lr, hc_dim])
        T[hp + "attn_hyper_connection.input_mix_weight_up.weight"] = _bf16([hc_dim, hc_lr])
        T[hp + "attn_hyper_connection.block_inject_weight.weight"] = _bf16([hc, hc_dim])
        T[hp + "mlp_hyper_connection.hc_norm.weight"] = _bf16([hc_dim], fill=0.5)
        T[hp + "mlp_hyper_connection.input_mix_weight_down.weight"] = _bf16([hc_lr, hc_dim])
        T[hp + "mlp_hyper_connection.input_mix_weight_up.weight"] = _bf16([hc_dim, hc_lr])
        T[hp + "mlp_hyper_connection.block_inject_weight.weight"] = _bf16([hc, hc_dim])
        T[hp + "mlp.gate.weight"] = _bf16([n_expert, hidden])
        T[hp + "mlp.shared_expert_gate.weight"] = _bf16([1, hidden])
        T[hp + "mlp.shared_expert.gate_proj.weight"] = _bf16([n_ff, hidden])
        T[hp + "mlp.shared_expert.up_proj.weight"] = _bf16([n_ff, hidden])
        T[hp + "mlp.shared_expert.down_proj.weight"] = _bf16([hidden, n_ff])
        base = hp + "mlp.experts"
        for e in range(n_expert):
            for slot, out_f, in_f in (("gate_proj", n_ff, hidden), ("up_proj", n_ff, hidden),
                                      ("down_proj", hidden, n_ff)):
                if autoround_exps:
                    codes = np.full((out_f, in_f), 9, dtype=np.uint8)
                    T[f"{base}.{e}.{slot}.weight_packed"] = (
                        "I32", [out_f, in_f // 8], _pack_autoround_words(codes).tobytes())
                    T[f"{base}.{e}.{slot}.weight_scale"] = (
                        "F16", [out_f, in_f // 128],
                        np.full((out_f, in_f // 128), 0.25, dtype="<f2").tobytes())
                else:
                    T[f"{base}.{e}.{slot}.weight"] = _bf16([out_f, in_f], fill=0.25)
        if not qsa:
            T[hp + "linear_attn.A_log"] = _bf16([vh], fill=-1.0)
            T[hp + "linear_attn.dt_bias"] = _bf16([vh])
            T[hp + "linear_attn.norm.weight"] = _bf16([state], fill=1.0)
            T[hp + "linear_attn.conv1d.weight"] = _bf16([conv_dim, 1, conv_k])
            T[hp + "linear_attn.in_proj_b.weight"] = _bf16([vh, hidden])
            T[hp + "linear_attn.in_proj_a.weight"] = _bf16([vh, hidden])
            T[hp + "linear_attn.in_proj_qkv.weight"] = _bf16([conv_dim, hidden])
            T[hp + "linear_attn.in_proj_z.weight"] = _bf16([ssm_val, hidden])
            T[hp + "linear_attn.out_proj.weight"] = _bf16([hidden, ssm_val])
        else:
            T[hp + "self_attn.q_norm.weight"] = _bf16([hd], fill=0.5)
            T[hp + "self_attn.k_norm.weight"] = _bf16([hd], fill=0.5)
            T[hp + "self_attn.indexer.q_layernorm.weight"] = _bf16([idx_kd], fill=0.5)
            T[hp + "self_attn.indexer.k_layernorm.weight"] = _bf16([idx_kd], fill=0.5)
            T[hp + "self_attn.indexer.index_qk_proj.weight"] = _bf16([(idx_q + 1) * idx_kd, hidden])
            T[hp + "self_attn.q_proj.weight"] = _bf16([2 * n_head * hd, hidden])
            T[hp + "self_attn.k_proj.weight"] = _bf16([n_kv * hd, hidden])
            T[hp + "self_attn.v_proj.weight"] = _bf16([n_kv * hd, hidden])
            T[hp + "self_attn.o_proj.weight"] = _bf16([hidden, n_head * hd])

    for l in range(tc["num_hidden_layers"]):
        hp = f"model.language_model.layers.{l}."
        add_layer(hp, tc["layer_types"][l] == "full_attention", True)
        if l == 1:
            T[hp + "ple.key_proj.weight"] = _bf16([hc_dim, hidden])
            T[hp + "ple.value_proj.weight"] = _bf16([hidden, hidden])
            # non-zero so the native packer's BF16->F16 conversion of ple_conv1d is observable
            T[hp + "ple.conv1d.weight"] = _bf16([hc_dim, 1, conv_k], fill=0.3)
            T[hp + "ple.norm_key.weight"] = _bf16([hc_dim], fill=0.5)
            T[hp + "ple.norm_query.weight"] = _bf16([hc_dim], fill=0.5)
            T[hp + "ple.norm_conv.weight"] = _bf16([hc_dim], fill=0.5)
            T[hp + "ple.ple_embedding.layer_multipliers"] = (
                "I64", [3], np.array([11, 22, 33], dtype="<i8").tobytes())
            T[hp + "ple.ple_embedding.ngram_heads_vocab_sizes"] = (
                "I64", [n_ple_heads], np.array([10] * n_ple_heads, dtype="<i8").tobytes())
            T[hp + "ple.ple_embedding.ngram_heads_offsets"] = (
                "I64", [n_ple_heads], np.array([0, 10] + [20] * (n_ple_heads - 2), dtype="<i8")[:n_ple_heads].tobytes())
            for k in range(2):
                T[hp + f"ple.ple_embedding.ngram_embedding.shard_{k}.weight"] = _bf16([3, ple_hd])
    if tc["mtp_num_hidden_layers"]:
        add_layer("mtp.layers.0.", True, False)
        T["mtp.fc_embedding.weight"] = _bf16([hidden, hidden])
        T["mtp.fc_hidden.weight"] = _bf16([hidden, hidden])
        T["mtp.pre_fc_norm_embedding.weight"] = _bf16([hidden], fill=0.5)
        T["mtp.pre_fc_norm_hidden.weight"] = _bf16([hc_dim], fill=0.5)
        T["mtp.hyper_connection_mixer.hc_norm.weight"] = _bf16([hc_dim], fill=0.5)
        T["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _bf16([hc_lr, hc_dim])
        T["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _bf16([hc_dim, hc_lr])
    return T


def _vision_tensor_dict(vc: dict) -> dict:
    hidden = vc["hidden_size"]
    ffn = vc["intermediate_size"]
    out_dim = vc["out_hidden_size"]
    patch = vc["patch_size"]
    in_ch = vc["in_channels"]
    temporal = vc["temporal_patch_size"]
    merge2 = vc["spatial_merge_size"] ** 2
    merged = hidden * merge2
    T = {
        "model.visual.patch_embed.proj.weight": _bf16([hidden, in_ch, temporal, patch, patch], fill=0.25),
        "model.visual.patch_embed.proj.bias": _bf16([hidden], fill=0.5),
        "model.visual.pos_embed.weight": _bf16([vc["num_position_embeddings"], hidden], fill=0.25),
        "model.visual.merger.norm.weight": _bf16([hidden], fill=1.0),
        "model.visual.merger.norm.bias": _bf16([hidden]),
        "model.visual.merger.linear_fc1.weight": _bf16([merged, merged], fill=0.25),
        "model.visual.merger.linear_fc1.bias": _bf16([merged], fill=0.5),
        "model.visual.merger.linear_fc2.weight": _bf16([out_dim, merged], fill=0.25),
        "model.visual.merger.linear_fc2.bias": _bf16([out_dim], fill=0.5),
    }
    for i in range(vc["depth"]):
        hp = f"model.visual.blocks.{i}."
        T[hp + "norm1.weight"] = _bf16([hidden], fill=1.0)
        T[hp + "norm1.bias"] = _bf16([hidden])
        T[hp + "norm2.weight"] = _bf16([hidden], fill=1.0)
        T[hp + "norm2.bias"] = _bf16([hidden])
        T[hp + "attn.qkv.weight"] = _bf16([3 * hidden, hidden], fill=0.25)
        T[hp + "attn.qkv.bias"] = _bf16([3 * hidden], fill=0.5)
        T[hp + "attn.proj.weight"] = _bf16([hidden, hidden], fill=0.25)
        T[hp + "attn.proj.bias"] = _bf16([hidden], fill=0.5)
        T[hp + "mlp.linear_fc1.weight"] = _bf16([ffn, hidden], fill=0.25)
        T[hp + "mlp.linear_fc1.bias"] = _bf16([ffn], fill=0.5)
        T[hp + "mlp.linear_fc2.weight"] = _bf16([hidden, ffn], fill=0.25)
        T[hp + "mlp.linear_fc2.bias"] = _bf16([hidden], fill=0.5)
    return T


def _tiny_config() -> dict:
    return {
        "image_token_id": 99,
        "text_config": {
            "hidden_size": 128, "num_hidden_layers": 4, "mtp_num_hidden_layers": 1,
            "moe_intermediate_size": 128, "shared_expert_intermediate_size": 128,
            "num_experts": 256, "num_experts_per_tok": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "rms_norm_eps": 1e-6, "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "indexer_n_heads": 2, "indexer_head_dim": 8, "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "hc_count": 2, "hc_lowrank": 8,
            "linear_conv_kernel_dim": 2, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "ple_conv_kernel_size": 2, "ngram_size": 3, "heads_per_ngram": 1,
            "max_position_embeddings": 1024, "vocab_size": 32, "eos_token_id": 99,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
        },
        "vision_config": {
            "depth": 1, "hidden_size": 8, "intermediate_size": 16, "out_hidden_size": 16,
            "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "in_channels": 3, "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }


class QuantHelpers(unittest.TestCase):
    def test_gdn_v_tiled_index(self):
        # grouped (k, v per k) -> tiled (v per k, k)
        np.testing.assert_array_equal(A.gdn_v_tiled(2, 2, 1), [0, 2, 1, 3])
        np.testing.assert_array_equal(A.gdn_v_tiled(2, 2, 2), [0, 1, 4, 5, 2, 3, 6, 7])

    def test_autoround_repack_is_weight_exact(self):
        rng = np.random.default_rng(1)
        out_f, in_f = 3, 256
        codes = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        words = _pack_autoround_words(codes)
        scale = rng.random((out_f, in_f // 128)).astype(np.float16)
        q4 = A.autoround_packed_to_q4_0_rows(words, scale)
        got = A.dequant_q4_0_rows(q4, out_f, in_f)
        want = (codes.astype(np.float32) - 8.0) * np.repeat(scale.astype(np.float32), 128, axis=1)
        np.testing.assert_array_equal(got, want)
        blocks = q4.reshape(out_f, in_f // 32, 18)
        scale_bits = blocks[:, :, :2].copy().view(np.uint16).reshape(out_f, in_f // 32)
        for g in range(in_f // 128):
            for j in range(4):
                np.testing.assert_array_equal(scale_bits[:, g * 4 + j],
                                              scale[:, g].view(np.uint16))

    def test_q4_0_roundtrip_and_block_order(self):
        rng = np.random.default_rng(2)
        w = rng.standard_normal((4, 128)).astype(np.float32)
        blob = A.q4_0_rows(w)
        back = A.dequant_q4_0_rows(blob, 4, 128)
        # Q4_0 is lossy, but the block layout and scale sign must be right (no plausible-but-wrong swap).
        err = float(np.sqrt(((back - w) ** 2).mean()) / np.sqrt((w ** 2).mean()))
        self.assertLess(err, 0.15)

    def test_q8_0_head_is_close(self):
        rng = np.random.default_rng(3)
        w = rng.standard_normal((5, 64)).astype(np.float32)
        blob = A.q8_0_rows(w)
        a = blob.reshape(-1, 34)
        d = a[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
        back = (a[:, 2:].view(np.int8).astype(np.float32) * d[:, None]).reshape(5, 64)
        err = float(np.sqrt(((back - w) ** 2).mean()) / np.sqrt((w ** 2).mean()))
        self.assertLess(err, 0.01)

    def test_q5_0_and_q6_k_quantizers_roundtrip(self):
        gguf_py = ROOT / "engine" / "third_party" / "main" / "llama.cpp" / "gguf-py"
        if str(gguf_py) not in sys.path:
            sys.path.insert(0, str(gguf_py))
        from gguf import quants, GGMLQuantizationType
        rng = np.random.default_rng(11)
        for name, fn, gtype, cols, max_err in (("Q5_0", N.q5_0_rows, "Q5_0", 128, 0.08),
                                               ("Q6_K", N.q6_k_rows, "Q6_K", 512, 0.04)):
            w = rng.standard_normal((3, cols)).astype(np.float32)
            blob = fn(w)
            self.assertEqual(blob.nbytes, 3 * (cols // N.EXPERT_FORMATS[name][1]) * N.EXPERT_FORMATS[name][2])
            back = quants.dequantize(np.asarray(blob, dtype=np.uint8), GGMLQuantizationType[gtype]).reshape(w.shape)
            err = float(np.sqrt(((back - w) ** 2).mean()) / np.sqrt((w ** 2).mean()))
            self.assertLess(err, max_err, name)
            zero_q = fn(np.zeros((1, cols), dtype=np.float32))
            zero_back = quants.dequantize(np.asarray(zero_q, dtype=np.uint8),
                                           GGMLQuantizationType[gtype]).astype(np.float32)
            self.assertEqual(float(np.abs(zero_back).max()), 0.0, name)

    def test_mxfp4_packed_to_blocks_roundtrip(self):
        rng = np.random.default_rng(23)
        out_f, in_f = 2, 512
        vals = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        packed = (vals[:, 0::2] | (vals[:, 1::2] << 4)).astype(np.uint8)
        scales = rng.integers(115, 131, size=(out_f, in_f // 32), dtype=np.uint8)
        blocks = N.mxfp4_packed_to_blocks(packed, scales)
        self.assertEqual(blocks.shape, (out_f, (in_f // 256) * 136))
        self.assertEqual(blocks.nbytes, out_f * in_f * 17 // 32)
        for r in range(out_f):
            for sb in range(in_f // 32):
                blk = blocks[r, (sb // 8) * 136:(sb // 8 + 1) * 136]
                np.testing.assert_array_equal(blk[:8], scales[r, (sb // 8) * 8:(sb // 8) * 8 + 8])
                q = blk[8 + (sb % 8) * 16:8 + (sb % 8 + 1) * 16]
                # split_half: byte j low = value j, high = value j+16
                got = np.empty(32, dtype=np.uint8)
                got[0:16] = q & 0x0F
                got[16:32] = q >> 4
                np.testing.assert_array_equal(got, vals[r, sb * 32:(sb + 1) * 32])
        # invalid width / scale shapes are refused
        with self.assertRaises(ValueError):
            N.mxfp4_packed_to_blocks(np.zeros((1, 64), dtype=np.uint8), np.zeros((1, 4), dtype=np.uint8))
        self.assertEqual(N.expert_row_bytes("Mxfp4", 512), 2 * 136)
        self.assertEqual(N.EXPERT_FORMATS["Mxfp4"][0], 0x58530005)

    def test_autoround_ar4_blocks_keep_words_and_scales(self):
        rng = np.random.default_rng(19)
        out_f, in_f = 3, 256
        codes = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        words = _pack_autoround_words(codes)
        scale = rng.random((out_f, in_f // 128)).astype(np.float16)
        blocks = N.autoround_packed_to_ar4_blocks(words, scale)
        self.assertEqual(blocks.shape, (out_f, 2, 66))
        raw_words = np.ascontiguousarray(words, dtype="<i4").view(np.uint8).reshape(out_f, 2, 64)
        np.testing.assert_array_equal(blocks[:, :, :64], raw_words)
        np.testing.assert_array_equal(blocks[:, :, 64:66], scale.view(np.uint8).reshape(out_f, 2, 2))
        # no code rewrite: decoding the unchanged words gives the source codes
        b = blocks[:, :, :64].reshape(out_f, in_f // 2)
        got = np.empty((out_f, in_f), dtype=np.uint8)
        for j in range(in_f // 2):
            by = b[:, j]
            got[:, 2 * j] = by & 0x0F
            got[:, 2 * j + 1] = by >> 4
        np.testing.assert_array_equal(got, codes)

    def test_autoround_tier_quantizers_layout_and_accuracy(self):
        rng = np.random.default_rng(21)
        w = rng.standard_normal((3, 256)).astype(np.float32)
        # AutoRound8: signed int8 + fp16 scale (130 B / 128 values)
        b8 = N.autoround8_rows(w)
        self.assertEqual(b8.shape, (3, 2 * 130))
        a8 = b8.reshape(3, 2, 130)
        d8 = a8[:, :, 128:130].copy().view("<f2").astype(np.float32).reshape(3, 2)
        back8 = (a8[:, :, :128].view(np.int8).astype(np.float32) * d8[:, :, None]).reshape(w.shape)
        self.assertLess(float(np.sqrt(((back8 - w) ** 2).mean()) / np.sqrt((w ** 2).mean())), 0.01)
        self.assertLessEqual(np.abs(a8[:, :, :128].view(np.int8)).max(), 127)
        # AutoRound3: 3-bit affine group-128
        b3 = N.autoround3_rows(w)
        self.assertEqual(b3.shape, (3, 2 * 52))
        a3 = b3.reshape(3, 2, 52)
        sc3 = a3[:, :, 48:50].copy().view("<f2").astype(np.float32).reshape(3, 2)
        bi3 = a3[:, :, 50:52].copy().view("<f2").astype(np.float32).reshape(3, 2)
        codes3 = np.empty((3, 2, 128), dtype=np.uint8)
        for r in range(3):
            for b in range(2):
                raw = a3[r, b, :48]
                for i in range(128):
                    bit = 3 * i
                    by, sh = bit >> 3, bit & 7
                    v = int(raw[by]) >> sh
                    if sh > 5:
                        v |= int(raw[by + 1]) << (8 - sh)
                    codes3[r, b, i] = v & 7
        back3 = (codes3.astype(np.float32) * sc3[:, :, None] + bi3[:, :, None]).reshape(w.shape)
        self.assertLess(float(np.sqrt(((back3 - w) ** 2).mean()) / np.sqrt((w ** 2).mean())), 0.25)
        # AutoRound2: 2-bit affine group-128
        b2 = N.autoround2_rows(w)
        self.assertEqual(b2.shape, (3, 2 * 36))
        a2 = b2.reshape(3, 2, 36)
        sc2 = a2[:, :, 32:34].copy().view("<f2").astype(np.float32).reshape(3, 2)
        bi2 = a2[:, :, 34:36].copy().view("<f2").astype(np.float32).reshape(3, 2)
        codes2 = np.empty((3, 2, 128), dtype=np.uint8)
        for i in range(128):
            codes2[:, :, i] = (a2[:, :, i // 4] >> (2 * (i % 4))) & 3
        back2 = (codes2.astype(np.float32) * sc2[:, :, None] + bi2[:, :, None]).reshape(w.shape)
        self.assertLess(float(np.sqrt(((back2 - w) ** 2).mean()) / np.sqrt((w ** 2).mean())), 0.55)
        # zero groups dequantize to exactly zero, no NaNs
        for fn, size in ((N.autoround8_rows, 130), (N.autoround3_rows, 52), (N.autoround2_rows, 36)):
            z = fn(np.zeros((1, 128), dtype=np.float32))
            self.assertEqual(z.shape, (1, size))
            raw = z.reshape(-1)
            self.assertEqual(int(raw[-4:].max()) if size > 0 else 0, 0)

    def test_gptq_layout_matches_compressed_tensors(self):
        rng = np.random.default_rng(31)
        out_f, in_f = 8, 256
        codes = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        words = _pack_autoround_words(codes)                        # [out, in/8] compressed-tensors order
        scales = rng.random((out_f, in_f // 128)).astype(np.float16)
        groups = in_f // 128
        qweight = np.ascontiguousarray(words.T)                    # AutoGPTQ [in/8, out]
        qzeros = np.full((groups, out_f // 8), 0x77777777, dtype=np.int32)
        got = A.gptq_to_ar4_blocks(qweight, scales.T, qzeros, out_f, in_f)
        want = N.autoround_packed_to_ar4_blocks(words, scales)
        np.testing.assert_array_equal(got, want)
        dec = A.gptq_dequant_rows(qweight, scales.T, qzeros, out_f, in_f)
        ref = (codes.astype(np.float32) - 8.0) * np.repeat(scales.astype(np.float32), 128, axis=1)
        np.testing.assert_allclose(dec, ref)
        bad = qzeros.copy()
        bad[0, 0] = 0x78888888
        with self.assertRaises(ValueError):
            A.gptq_dequant_rows(qweight, scales.T, bad, out_f, in_f)

    def test_e4m3_and_fp8_tier_source(self):
        self.assertTrue(np.isnan(N.e4m3fn_to_f32(np.array([0x7F], dtype=np.uint8))[0]))
        np.testing.assert_allclose(N.e4m3fn_to_f32(np.array([0x38, 0xB8, 0x7E], dtype=np.uint8)),
                                   [1.0, -1.0, 448.0])
        tmp = Path(tempfile.mkdtemp(prefix="fp8-tier-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        tier = tmp / "fp8_tier"
        tier.mkdir()
        out_f, in_f = 128, 128
        wname = "model.language_model.layers.0.mlp.experts.7.gate_proj.weight"
        sname = wname + "_scale_inv"
        vals = np.full(out_f * in_f, 0x38, dtype=np.uint8)       # every weight 1.0
        scale = np.array([[0.5]], dtype="<f4")
        _write_safetensors(tier / "model.safetensors", {
            wname: ("F8_E4M3", [out_f, in_f], vals.tobytes()),
            sname: ("F32", [1, 1], scale.tobytes()),
        })
        ts = N.TierSource(tier)
        got = ts.read_matrix(0, 7, "gate_proj")
        self.assertEqual(got.shape, (out_f, in_f))
        np.testing.assert_allclose(got, np.float32(0.5))

    def test_compressed_autoround_tier_source_uses_same_checkpoint(self):
        rng = np.random.default_rng(37)
        out_f, in_f = 4, 256
        codes = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        words = _pack_autoround_words(codes)
        scales = rng.random((out_f, in_f // 128)).astype(np.float16)
        tmp = Path(tempfile.mkdtemp(prefix="ct-tier-test-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        wname = "model.language_model.layers.0.mlp.experts.3.gate_proj"
        _write_safetensors(tmp / "model.safetensors", {
            wname + ".weight_packed": ("I32", [out_f, in_f // 8], words.tobytes()),
            wname + ".weight_scale": ("F16", [out_f, in_f // 128], scales.tobytes()),
        })
        got = N.TierSource(tmp).read_matrix(0, 3, "gate_proj")
        want = (codes.astype(np.float32) - 8.0) * np.repeat(scales.astype(np.float32), 128, axis=1)
        np.testing.assert_allclose(got, want)

    def test_tier_plan_validation(self):
        plan = N.load_expert_tier_plan({"version": 1, "default": {"gate": "Q4_0", "up": "Q4_0", "down": "Q4_0"},
                                        "layers": [{"range": [0, 1], "down": "Q5_0"},
                                                   {"layer": 1, "gate": "Q6_K"}]}, 4)
        self.assertEqual(plan["formats"][0], {"gate": "Q4_0", "up": "Q4_0", "down": "Q5_0"})
        for fmt, tid in (("AutoRound8", 0x58530007), ("AutoRound3", 0x58530008), ("AutoRound2", 0x58530009)):
            ar = N.load_expert_tier_plan({"version": 1, "default": {"gate": fmt, "up": fmt, "down": fmt}}, 2)
            self.assertEqual(ar["formats"][0], {"gate": fmt, "up": fmt, "down": fmt})
            self.assertEqual(N.EXPERT_FORMATS[fmt][0], tid)
        self.assertEqual(plan["formats"][1], {"gate": "Q6_K", "up": "Q4_0", "down": "Q5_0"})
        self.assertEqual(plan["formats"][2]["down"], "Q4_0")
        for bad in (
            {"version": 1, "default": {"down": "Q3_K"}},
            {"version": 1, "layers": [{"layer": 4, "down": "Q5_0"}]},
            {"version": 1, "layers": [{"range": [2, 1], "down": "Q5_0"}]},
            {"version": 1, "layers": [{"layer": 0, "bogus": "Q5_0"}]},
        ):
            with self.assertRaises(ValueError):
                N.load_expert_tier_plan(bad, 4)
        with self.assertRaises(ValueError):
            N.expert_row_bytes("Q5_0", 100)


class TokenizerHelpers(unittest.TestCase):
    def test_promote_template_specials_marks_only_template_literals(self):
        class T:
            pass
        tk = T()
        tk.tokens = ["a", "<think>", "</think>", "<unused>"]
        tk.token_types = [1, 1, 1, 1]
        tk.special_ids = {"<think>": 1, "</think>": 2, "<unused>": 3}
        got = A.promote_template_specials(tk, "<think>x</think>")
        self.assertEqual(got, ["<think>", "</think>"])
        self.assertEqual(tk.token_types, [1, 4, 4, 1])
        self.assertEqual(A.promote_template_specials(tk, None), [])
        self.assertEqual(tk.token_types, [1, 4, 4, 1])

    def test_promote_template_specials_expands_jinja_format_vars(self):
        class T:
            pass
        tk = T()
        tk.tokens = ["a", "<tool_call:opensource>", "</tool_call:opensource>", "<arg_key:opensource>", "<unused>"]
        tk.token_types = [1, 1, 1, 1, 1]
        tk.special_ids = {t: i for i, t in enumerate(tk.tokens) if i > 0}
        tmpl = (
            "{%- set HYTK = ':opensource' %}\n"
            "{%- set toolcall_begin_token = '<tool_call{}>'.format(HYTK) %}\n"
            "{%- set toolcall_end_token = '</tool_call{}>'.format(HYTK) %}\n"
            "{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) %}\n"
        )
        got = A.promote_template_specials(tk, tmpl)
        self.assertEqual(got, ["<tool_call:opensource>", "</tool_call:opensource>", "<arg_key:opensource>"])
        self.assertEqual(tk.token_types, [1, 4, 4, 4, 1])


class PackBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="autoround-pack-test-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.cfg = _tiny_config()
        (self.tmp / "config.json").write_text(json.dumps(self.cfg), encoding="utf-8")
        tensors = _tensor_dict(self.cfg["text_config"])
        tensors.update(_vision_tensor_dict(self.cfg["vision_config"]))
        _write_safetensors(self.tmp / "model.safetensors", tensors)

    def test_build_ggufs(self):
        main = self.tmp / "out" / "main.gguf"
        info = A.build_main_gguf(self.tmp, main, self.cfg)
        self.assertGreater(info["tensors"], 100)
        g = G.GGUFFile(main)
        self.assertEqual(g.metadata["general.architecture"], "qwen4exp")
        self.assertEqual(g.metadata["qwen4exp.block_count"], 5)
        self.assertEqual(g.metadata["qwen4exp.nextn_predict_layers"], 1)
        self.assertEqual(g.metadata["qwen4exp.full_attention_interval"], 4)
        self.assertEqual(g.metadata["qwen4exp.attention.recurrent_layers"],
                         [True, True, True, False, False])
        names = {t.name: t for t in g.tensors}
        self.assertIn("blk.0.ffn_gate_exps.weight", names)
        self.assertEqual(names["blk.0.ffn_gate_exps.weight"].type_name, "Q4_0")
        self.assertEqual(tuple(names["blk.0.ffn_gate_exps.weight"].shape), (128, 128, 256))
        self.assertEqual(tuple(names["blk.3.indexer.q_proj.weight"].shape), (128, 16))
        self.assertEqual(tuple(names["blk.3.indexer.k_proj.weight"].shape), (128, 8))
        self.assertEqual(tuple(names["blk.3.attn_q.weight"].shape), (128, 128))
        self.assertEqual(names["output.weight"].type_name, "Q8_0")
        self.assertEqual(tuple(names["output.weight"].shape), (128, 32))
        self.assertEqual(tuple(names["blk.4.nextn.eh_proj.weight"].shape), (256, 128))
        # add_one applied to the zero-centered norm weights (source 0.5 -> 1.5).
        t = names["blk.0.hc_attn_norm.weight"]
        raw = np.asarray(np.memmap(main, dtype=np.uint8, mode="r")[g.data_start + t.offset:
                                                                      g.data_start + t.offset + t.expected_bytes()])
        vals = raw.view("<f4")
        self.assertTrue(np.allclose(vals, 1.5))
        # ssm_a is -exp(A_log) (source -1.0 -> -e).
        t = names["blk.0.ssm_a"]
        raw = np.asarray(np.memmap(main, dtype=np.uint8, mode="r")[g.data_start + t.offset:
                                                                      g.data_start + t.offset + t.expected_bytes()])
        self.assertTrue(np.allclose(raw.view("<f4"), -np.exp(-1.0)))

        ple = self.tmp / "out" / "ple.gguf"
        pinfo = A.build_ple_gguf(self.tmp, ple)
        self.assertEqual((pinfo["shards"], pinfo["rows"], pinfo["head_dim"]), (2, 6, 64))
        pg = G.GGUFFile(ple)
        self.assertEqual([t.name for t in pg.tensors], ["per_layer_token_embd.weight"])
        self.assertEqual(tuple(pg.tensors[0].shape), (64, 6))
        self.assertEqual(pg.tensors[0].type_name, "BF16")

        mmproj = self.tmp / "out" / "mmproj.gguf"
        minfo = A.build_mmproj_gguf(self.tmp, mmproj, self.cfg)
        self.assertEqual(minfo["tensors"], 10 + 12)
        mg = G.GGUFFile(mmproj)
        self.assertEqual(mg.metadata["clip.projector_type"], "qwen3vl_merger")
        self.assertEqual(mg.metadata["clip.vision.block_count"], 1)
        self.assertEqual(mg.metadata["clip.vision.image_size"], 8)
        self.assertEqual(mg.metadata["clip.vision.is_deepstack_layers"], [False])
        mt = {t.name: t for t in mg.tensors}
        self.assertEqual(mt["v.patch_embd.weight"].type_name, "F32")
        self.assertEqual(tuple(mt["v.patch_embd.weight"].shape), (2, 2, 3, 8))
        self.assertEqual(tuple(mt["v.patch_embd.weight.1"].shape), (2, 2, 3, 8))
        self.assertEqual(mt["v.position_embd.weight"].type_name, "F32")
        self.assertEqual(tuple(mt["v.position_embd.weight"].shape), (8, 16))
        self.assertEqual(mt["v.blk.0.attn_qkv.weight"].type_name, "BF16")
        self.assertEqual(tuple(mt["v.blk.0.attn_qkv.weight"].shape), (8, 24))
        self.assertEqual(mt["v.blk.0.attn_qkv.bias"].type_name, "F32")
        self.assertEqual(mt["mm.0.weight"].type_name, "BF16")
        self.assertEqual(tuple(mt["mm.0.weight"].shape), (32, 32))
        self.assertEqual(tuple(mt["mm.2.weight"].shape), (32, 16))


class NativePackBuild(PackBuild):
    """The GGUF-free native pack v1 written directly from the same synthetic checkpoint."""

    def test_native_pack_compressed_tensors_tier_from_own_checkpoint(self):
        plan = {"version": 1, "default": {"gate": "AutoRound3", "up": "AutoRound3", "down": "AutoRound3"}}
        out = self.tmp / "native_ct_int3"
        m = N.build_native_pack(self.tmp, out, q8_dense=True, expert_tiers=plan, tier_model=self.tmp)
        self.assertEqual(m["experts"]["format"], "AutoRound3")
        self.assertEqual(m["experts"]["experts_per_layer"], 256)
        self.assertEqual((out / "experts.bin").stat().st_size, 4 * 256 * (128 * 128 * 3 // 128) * 52)
        self.assertIn("tier_source", m["source"])

    def test_native_pack_gptq_checkpoint_with_separate_fp8_ple(self):
        cfg = _tiny_config()
        cfg["quantization_config"] = {
            "bits": 4, "data_type": "int", "group_size": 128, "sym": True,
            "quant_method": "auto-round", "packing_format": "auto_round:auto_gptq",
        }
        tensors = _tensor_dict(cfg["text_config"])
        tensors.update(_vision_tensor_dict(cfg["vision_config"]))
        # Replace compressed-tensors expert tensors with AutoGPTQ qweight/scales/qzeros triplets.
        base = "model.language_model.layers."
        for name in [n for n in tensors if ".mlp.experts." in n and ".weight_packed" in n]:
            stem = name[:-len(".weight_packed")]
            shape = tensors[name][1]
            out_f, words = shape[0], shape[1]
            in_f = words * 8
            del tensors[name]
            del tensors[stem + ".weight_scale"]
            codes = np.full((out_f, in_f), 9, dtype=np.uint8)
            tensors[stem + ".qweight"] = (
                "I32", [in_f // 8, out_f],
                np.ascontiguousarray(_pack_autoround_words(codes).T).tobytes())
            tensors[stem + ".scales"] = (
                "F16", [in_f // 128, out_f],
                np.full((in_f // 128, out_f), 0.25, dtype="<f2").tobytes())
            tensors[stem + ".qzeros"] = (
                "I32", [in_f // 128, out_f // 8],
                np.full((in_f // 128, out_f // 8), 0x77777777, dtype="<i4").tobytes())
        ckpt = self.tmp / "gptq"
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        _write_safetensors(ckpt / "model.safetensors", tensors)

        # Separate FP8 PLE table (F8_E4M3 shards + scalar BF16 weight_scale), as with Qwen3.8.
        ple = self.tmp / "ple"
        ple.mkdir()
        tc = cfg["text_config"]
        ple_hd = tc["hidden_size"] // ((tc["ngram_size"] - 1) * tc["heads_per_ngram"])
        ple_pfx = "model.language_model.layers.1.ple.ple_embedding."
        pt = {
            ple_pfx + "ngram_embedding.shard_0.weight": (
                "F8_E4M3", [3, ple_hd], np.full(3 * ple_hd, 0x38, dtype=np.uint8).tobytes()),
            ple_pfx + "ngram_embedding.shard_1.weight": (
                "F8_E4M3", [3, ple_hd], np.full(3 * ple_hd, 0x38, dtype=np.uint8).tobytes()),
            ple_pfx + "ngram_embedding.weight_scale": ("BF16", [1], b"\x00\x40"),  # 2.0
        }
        _write_safetensors(ple / "model.safetensors", pt)

        out = self.tmp / "native_gptq"
        m = N.build_native_pack(ckpt, out, q8_dense=True, ple_model=ple)
        self.assertEqual(m["experts"]["format"], "AutoRound4")
        self.assertEqual(m["experts"]["experts_per_layer"], 256)
        self.assertEqual(m["ple"]["status"], "fp8-decoded-q8_0")
        self.assertEqual(m["ple"]["source_format"].split()[0], "F8_E4M3")
        # expert blob starts with the unchanged 64 code bytes + fp16 scale; code 9 -> (9-8)*0.25
        a = np.frombuffer((out / "experts.bin").read_bytes()[:66 * 256], dtype=np.uint8)
        blk = a.reshape(256, 66)
        # gate first row starts with 9,9 nibbles -> byte 0x99; scale 0.25 fp16 bytes 00 34
        self.assertEqual(int(blk[0, 0]), 0x99)
        self.assertEqual(float(blk[0, 64:66].copy().view("<f2")[0]), 0.25)
        # INT3 derived from the same GPTQ checkpoint as tier source
        plan = {"version": 1, "default": {"gate": "AutoRound3", "up": "AutoRound3", "down": "AutoRound3"}}
        out3 = self.tmp / "native_gptq_int3"
        m3 = N.build_native_pack(ckpt, out3, q8_dense=True, ple_model=ple, expert_tiers=plan,
                                 tier_model=ckpt)
        self.assertEqual(m3["experts"]["format"], "AutoRound3")
        self.assertEqual((out3 / "experts.bin").stat().st_size, 4 * 256 * (128 * 128 * 3 // 128) * 52)

    def test_native_pack_writes_dense_experts_ple_metadata_without_gguf(self):
        out = self.tmp / "native"
        m = N.build_native_pack(self.tmp, out)
        self.assertEqual(m["format"], "xeway-native-auto-round-v1")
        self.assertEqual(m["architecture"], "qwen4exp")
        self.assertEqual(m["geometry"], "qwen4_35b_a3b")
        self.assertEqual(m["config"]["num_hidden_layers"], 4)
        self.assertFalse(list(out.glob("*.gguf")))
        # manifest files and hashes exist; every declared file is present with its size
        self.assertTrue(m["files"])
        for f in m["files"]:
            p = out / f["path"]
            self.assertTrue(p.is_file(), f["path"])
            self.assertEqual(p.stat().st_size, f["bytes"])
            self.assertEqual(len(f["sha256"]), 64)
        # metadata text equals the GGUF converter's semantic metadata
        meta = (out / "model.meta").read_text()
        self.assertIn("general.architecture string qwen4exp", meta)
        self.assertIn("qwen4exp.block_count u32 5", meta)
        self.assertIn("qwen4exp.nextn_predict_layers u32 1", meta)
        self.assertIn("qwen4exp.attention.recurrent_layers array_bool 1,1,1,0,0", meta)
        self.assertIn("qwen4exp.ple.layers array_i32 1", meta)
        # dense index: token embedding raw16, output head Q8_0 separated planes, norms F32/BF16 as mapped
        rows = {}
        for line in (out / "index.txt").read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            c = line.split()
            rows[c[0]] = c
        self.assertEqual(rows["token_embd.weight"][2], "4")
        self.assertEqual(int(rows["token_embd.weight"][7]), 128)
        self.assertEqual(int(rows["token_embd.weight"][8]), 32)
        head = rows["output.weight"]
        self.assertEqual(head[2], "0")
        self.assertEqual((int(head[9]), int(head[10]), int(head[11]), int(head[17])), (8, -128, 32, 1))
        elems = 128 * 32
        self.assertEqual(int(head[14]), elems)          # codes plane: one byte/element
        self.assertEqual(int(head[15]), (elems // 32) * 4)
        self.assertEqual(int(head[4]), elems + (elems // 32) * 2)
        self.assertEqual(int(head[6]), elems + (elems // 32) * 4)
        # the canonical S8 codes are unsigned (signed Q8_0 q + 128), with code_bias -128
        src = A.SourceCheckpoint(self.tmp)
        lm = A.bf16_to_f32(src.raw_view("lm_head.weight")).reshape(32, 128)
        q8 = A.q8_0_rows(lm).reshape(-1, 34)
        want_codes = (q8[:, 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8).tobytes()
        want_scales = q8[:, :2].tobytes()
        dense = (out / "dense.bin").read_bytes()
        head_src = int(head[3])
        self.assertEqual(dense[head_src:head_src + elems], want_codes)
        self.assertEqual(dense[head_src + elems:head_src + elems + (elems // 32) * 2], want_scales)
        # the destination arena layout widens the fp16 scale plane to f32, so later tensors must start after
        # the expanded head, not after its on-disk span (otherwise the widened scales overwrite them)
        order = list(rows)
        for prev_name, next_name in zip(order, order[1:]):
            prev, nxt = rows[prev_name], rows[next_name]
            prev_end = int(prev[5]) + int(prev[6])
            self.assertEqual(int(nxt[5]), (prev_end + 63) // 64 * 64)
        self.assertEqual(int(rows["output_hc_norm.weight"][5]),
                         (int(head[5]) + int(head[15]) + elems + 63) // 64 * 64)
        # Qwen4's converter fuses these pairs; the native writer splits them into the engine's names
        # (matching iq_pack.py), with the row slices in the converter's order.
        for fused in ("attn_qkv_gate", "hc_attn_down_inject", "hc_ffn_down_inject", "ssm_beta_alpha"):
            self.assertFalse(any(fused in k for k in rows), fused)
        self.assertEqual((int(rows["blk.0.attn_qkv.weight"][7]), int(rows["blk.0.attn_qkv.weight"][8])), (128, 128))
        self.assertEqual((int(rows["blk.0.attn_gate.weight"][7]), int(rows["blk.0.attn_gate.weight"][8])), (128, 64))
        self.assertEqual((int(rows["blk.0.hc_attn_down.weight"][7]), int(rows["blk.0.hc_attn_down.weight"][8])), (256, 8))
        self.assertEqual((int(rows["blk.0.hc_attn_inject.weight"][7]), int(rows["blk.0.hc_attn_inject.weight"][8])), (256, 2))
        self.assertEqual((int(rows["blk.0.hc_ffn_down.weight"][7]), int(rows["blk.0.hc_ffn_down.weight"][8])), (256, 8))
        self.assertEqual((int(rows["blk.0.hc_ffn_inject.weight"][7]), int(rows["blk.0.hc_ffn_inject.weight"][8])), (256, 2))
        self.assertEqual((int(rows["blk.0.ssm_beta.weight"][7]), int(rows["blk.0.ssm_beta.weight"][8])), (128, 4))
        self.assertEqual((int(rows["blk.0.ssm_alpha.weight"][7]), int(rows["blk.0.ssm_alpha.weight"][8])), (128, 4))
        # the PLE conv1d is stored F16 (index kind 5), as the PLE kernel expects
        conv = rows["blk.1.ple_conv1d.weight"]
        self.assertEqual(conv[2], "5")
        conv_off, conv_n = int(conv[3]), int(conv[4])
        # hc_dim = hc_count * hidden = 2 * 128, conv_k = 2 -> 512 elements x 2 bytes
        self.assertEqual(conv_n, 2 * 128 * 2 * 2)
        src = A.SourceCheckpoint(self.tmp)
        want = np.asarray(A.bf16_to_f32(src.raw_view("model.language_model.layers.1.ple.conv1d.weight")),
                          dtype="<f2").tobytes()
        got = (out / "dense.bin").read_bytes()[conv_off:conv_off + conv_n]
        self.assertEqual(got, want)
        # experts: 4 trunk layers, 256 Q4_0 blobs, MTP block 4 excluded and recorded
        self.assertEqual(m["experts"]["layers"], 4)
        self.assertEqual(m["experts"]["experts_per_layer"], 256)
        self.assertEqual(m["experts"]["format"], "Q4_0")
        self.assertEqual(m["experts"]["mtp_expert_blocks_not_packed"], [4])
        self.assertEqual((out / "experts.bin").stat().st_size, m["experts"]["bytes"])
        exp_lines = [l for l in (out / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(exp_lines), 4)
        # every expert blob is gate + up + down Q4_0 bytes and offsets are contiguous
        at = 0
        for line in exp_lines:
            layer, gt, dt, off, blob = map(int, line.split())
            self.assertEqual((gt, dt, off), (2, 2, at))
            self.assertEqual(blob, (128 * (128 // 32) * 18) * 2 + (128 * (128 // 32) * 18))
            at += blob * 256
        self.assertEqual(at, m["experts"]["bytes"])
        # PLE: Q8_0 rows by default (2 blocks of 34 B per 64-value row), exact BF16 available with --ple-format bf16
        self.assertEqual((m["ple"]["rows"], m["ple"]["head_dim"]), (6, 64))
        self.assertEqual(m["ple"]["format"], "Q8_0")
        self.assertEqual((out / "ple.bin").stat().st_size, 6 * (64 // 32) * 34)
        self.assertIn("qwen4exp.ple.format string Q8_0", (out / "model.meta").read_text())
        bf = self.tmp / "native_ple_bf16"
        mb = N.build_native_pack(self.tmp, bf, ple_format="bf16")
        self.assertEqual(mb["ple"]["format"], "BF16")
        self.assertEqual((bf / "ple.bin").stat().st_size, 6 * 64 * 2)
        self.assertIn("qwen4exp.ple.format string BF16", (bf / "model.meta").read_text())
        self.assertEqual(m["tokenizer"]["status"], "missing-in-checkpoint")
        self.assertEqual(m["mtp"]["status"], "ready")
        self.assertEqual(m["mtp"]["dir"], "mtp-rt")
        rt = out / "mtp-rt"
        self.assertEqual((rt / "dense.bin").stat().st_size, m["mtp"]["dense_bytes"])
        self.assertEqual((rt / "experts.bin").stat().st_size, m["mtp"]["experts_bytes"])
        mtp_dense = [l.split() for l in (rt / "dense.txt").read_text().splitlines() if l.strip()]
        self.assertEqual(len(mtp_dense), m["mtp"]["dense_tensors"])
        self.assertEqual(len(mtp_dense), 26)
        mtp_names = {r[0]: r for r in mtp_dense}
        for name in ("fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight",
                     "mlp.shared_expert.gate_proj.weight", "hyper_connection_mixer.hc_norm.weight"):
            self.assertIn(name, mtp_names)
        self.assertEqual(mtp_names["fc_embedding.weight"][1], "q8_0")
        self.assertEqual(mtp_names["hyper_connection_mixer.hc_norm.weight"][1], "f32")
        # native vision: a safetensors file with Qwen3-VL metadata and the same tensor payload as the GGUF mmproj
        self.assertEqual(m["vision"]["status"], "ready")
        self.assertEqual(m["vision"]["file"], "vision.safetensors")
        self.assertEqual(m["vision"]["projector_type"], "qwen3vl_merger")
        self.assertEqual((m["vision"]["tensors"], m["vision"]["blocks"]), (22, 1))
        vis_path = out / "vision.safetensors"
        self.assertEqual(vis_path.stat().st_size, m["vision"]["bytes"])
        raw_vis = vis_path.read_bytes()
        hlen = struct.unpack("<Q", raw_vis[:8])[0]
        vh = json.loads(raw_vis[8:8 + hlen])
        vmeta = vh["__metadata__"]
        self.assertEqual(vmeta["xeway.vision.projector_type"], "qwen3vl_merger")
        self.assertEqual(vmeta["xeway.vision.block_count"], "1")
        self.assertEqual(vmeta["xeway.vision.embedding_length"], "8")
        self.assertEqual(vmeta["xeway.vision.projection_dim"], "16")
        self.assertEqual(vmeta["xeway.vision.num_position_embeddings"], "16")
        self.assertEqual(len(vh) - 1, 22)
        self.assertEqual((vh["v.blk.0.attn_qkv.weight"]["dtype"],
                          vh["v.blk.0.attn_qkv.weight"]["shape"]), ("BF16", [24, 8]))
        self.assertEqual((vh["mm.0.weight"]["dtype"], vh["mm.0.weight"]["shape"]), ("BF16", [32, 32]))
        self.assertEqual((vh["mm.2.weight"]["dtype"], vh["mm.2.weight"]["shape"]), ("BF16", [16, 32]))
        self.assertEqual((vh["v.position_embd.weight"]["dtype"],
                          vh["v.position_embd.weight"]["shape"]), ("F32", [16, 8]))
        self.assertEqual((vh["v.patch_embd.weight"]["dtype"],
                          vh["v.patch_embd.weight"]["shape"]), ("F32", [8, 3, 2, 2]))
        src = A.SourceCheckpoint(self.tmp)
        body = raw_vis[8 + hlen:]

        def vbytes(name):
            o0, o1 = vh[name]["data_offsets"]
            return body[o0:o1]
        self.assertEqual(vbytes("v.blk.0.attn_qkv.weight"),
                         src.raw_view("model.visual.blocks.0.attn.qkv.weight").tobytes())
        want_patch = A.bf16_to_f32(src.raw_view("model.visual.patch_embed.proj.weight")).reshape(
            8, 3, 2, 2, 2)[:, :, 0, :, :]
        self.assertEqual(vbytes("v.patch_embd.weight"),
                         np.ascontiguousarray(want_patch, dtype="<f4").tobytes())
        want_norm = A.bf16_to_f32(src.raw_view("model.visual.blocks.0.norm1.weight"))
        self.assertEqual(vbytes("v.blk.0.ln1.weight"),
                         np.asarray(want_norm, dtype="<f4").tobytes())
        vfile = next(f for f in m["files"] if f["path"] == "vision.safetensors")
        self.assertEqual(vfile["bytes"], vis_path.stat().st_size)
        self.assertEqual(len(vfile["sha256"]), 64)

    def test_native_pack_tiered_experts_xs3(self):
        # Higher-precision roles come from a BF16 tier source; Q4_0 roles stay exact AutoRound INT4.
        tier = self.tmp / "tier_bf16"
        tier.mkdir()
        h = self.cfg["text_config"]["hidden_size"]
        ff = self.cfg["text_config"]["moe_intermediate_size"]
        rng = np.random.default_rng(7)
        # Layer 0: gate Q4_0 (AutoRound) + up Q5_0 (tier) + down Q4_0 (AutoRound) -> xs3 mixed gate,up line.
        # Layer 2: gate/up Q4_0 + down Q8_0 (tier) -> xs1 line with d_type 8.
        tdict = {}
        up_w = {}
        dn_w = {}
        for e in range(256):
            for slot, shape, store in (("up_proj", [ff, h], up_w), ("down_proj", [h, ff], dn_w)):
                layer = 0 if slot == "up_proj" else 2
                arr = rng.standard_normal(shape).astype(np.float32)
                if slot == "down_proj" and e == 0:
                    # keep one sample for byte-exact comparison below
                    pass
                name = f"model.language_model.layers.{layer}.mlp.experts.{e}.{slot}.weight"
                bf = (arr.view(np.float32).view(np.uint32) >> 16).astype("<u2")
                store[e] = A.bf16_to_f32(bf).reshape(shape)
                tdict[name] = ("BF16", shape, bf.tobytes())
        _write_safetensors(tier / "model.safetensors", tdict)
        plan_path = self.tmp / "plan.json"
        plan_path.write_text(json.dumps({
            "version": 1, "name": "tiny-test",
            "default": {"gate": "Q4_0", "up": "Q4_0", "down": "Q4_0"},
            "layers": [
                {"layer": 0, "up": "Q5_0"},
                {"layer": 2, "down": "Q8_0"},
            ],
        }), encoding="utf-8")
        out = self.tmp / "native_tiered"
        m = N.build_native_pack(self.tmp, out, expert_tiers=plan_path, tier_model=tier)
        self.assertEqual(m["experts"]["format"], "mixed")
        self.assertEqual(m["experts"]["layout_version"], "xs3")
        self.assertEqual(m["experts"]["tier_plan"]["name"], "tiny-test")
        self.assertEqual(m["source"]["tier_source"]["checkpoint"], str(tier.resolve()))
        # format roles/bytes: 4 layers * 3 roles = 12 role packets; 3 are non-Q4_0 (layer0 up plus layer2 down? =2)
        self.assertEqual(m["experts"]["formats"]["Q5_0"]["roles"], 1)
        self.assertEqual(m["experts"]["formats"]["Q8_0"]["roles"], 1)
        self.assertEqual(m["experts"]["formats"]["Q4_0"]["roles"], 10)
        lines = [l for l in (out / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
        self.assertTrue((out / "native_experts.txt").read_text().startswith(
            "# xestrata native experts xs3: layer gate,up_type d_type offset blob_bytes"))
        self.assertEqual(len(lines), 4)
        per_q4 = h * (h // 32) * 18
        per_q5 = ff * (h // 32) * 22
        per_q8 = h * (ff // 32) * 34
        at = 0
        for idx, line in enumerate(lines):
            layer, gu, dt, off, blob = line.split()
            self.assertEqual(int(off), at)
            if idx == 0:
                self.assertEqual((layer, gu, dt), ("0", "2,6", "2"))
                self.assertEqual(int(blob), 2 * per_q4 + per_q5)
            elif idx == 2:
                self.assertEqual((layer, gu, dt), ("2", "2,2", "8"))
                self.assertEqual(int(blob), 2 * per_q4 + per_q8)
            else:
                self.assertEqual((gu, dt), ("2,2", "2"))
                self.assertEqual(int(blob), 3 * per_q4)
            at += int(blob) * 256
        self.assertEqual(at, m["experts"]["bytes"])
        self.assertEqual((out / "experts.bin").stat().st_size, at)
        # expert 0 of layer 0: [gate Q4_0][up Q5_0][down Q4_0]; up blob came from tier source layer0 expert0
        raw = (out / "experts.bin").read_bytes()
        got_up = raw[per_q4:per_q4 + per_q5]
        want_up = N.q5_0_rows(up_w[0].reshape(ff, h)).tobytes()
        self.assertEqual(got_up, want_up)
        # expert 0 of layer 2 down Q8_0 from tier source
        lay2_off = int(lines[2].split()[3])
        lay2_blob = int(lines[2].split()[4])
        # last layer occupies 4*blob*256; find its start from line 2
        start = lay2_off
        # layer 2 is index 2, its first blob at start; down starts after 2*per_q4
        got_dn = raw[start + 2 * per_q4:start + 2 * per_q4 + per_q8]
        want_dn = A.q8_0_rows(dn_w[0].reshape(h, ff)).tobytes()
        self.assertEqual(got_dn, want_dn)
        # Q4_0 roles remain byte-exact AutoRound INT4
        src = A.SourceCheckpoint(self.tmp)
        packed = src.view("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed", "<i4", [ff, h // 8])
        scale = src.view("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale", "<f2", [ff, h // 128])
        want_gate = A.autoround_packed_to_q4_0_rows(packed, scale).tobytes()
        self.assertEqual(raw[:per_q4], want_gate)
        # A plan that asks for Q5_0 without --tier-model is refused.
        with self.assertRaises(ValueError):
            N.build_native_pack(self.tmp, self.tmp / "native_no_tier", expert_tiers=plan_path)

    def test_native_pack_autoround4_experts(self):
        plan = self.tmp / "ar4_plan.json"
        plan.write_text(json.dumps({
            "version": 1, "name": "tiny-ar4",
            "default": {"gate": "AutoRound4", "up": "AutoRound4", "down": "AutoRound4"},
        }), encoding="utf-8")
        out = self.tmp / "native_ar4"
        m = N.build_native_pack(self.tmp, out, expert_tiers=plan)
        tid = N.EXPERT_FORMATS["AutoRound4"][0]
        self.assertEqual(m["experts"]["format"], "AutoRound4")
        self.assertEqual(m["quantization"]["experts"]["engine_pack"], "AutoRound4")
        self.assertEqual(m["experts"]["formats"]["AutoRound4"]["ggml_type"], tid)
        self.assertEqual(m["experts"]["formats"]["AutoRound4"]["roles"], 12)
        # geometry: hidden=128, ff=128, 256 experts; 2 blocks of 66 B per row, 128 rows per matrix
        per_matrix = 128 * (128 // 128) * 66
        self.assertEqual(per_matrix, 8448)
        self.assertEqual(m["experts"]["bytes"], 4 * 3 * per_matrix * 256)
        lines = [l for l in (out / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), 4)
        at = 0
        for line in lines:
            layer, gu, dt, off, blob = map(int, line.split())
            self.assertEqual((gu, dt, off, blob), (tid, tid, at, 3 * per_matrix))
            at += blob * 256
        self.assertEqual(at, m["experts"]["bytes"])
        # expert 0 layer 0 gate bytes are the source packed words + group scale with no re-encode
        raw = (out / "experts.bin").read_bytes()
        src = A.SourceCheckpoint(self.tmp)
        name = "model.language_model.layers.0.mlp.experts.0.gate_proj"
        packed = src.view(name + ".weight_packed", "<i4", [128, 128 // 8])
        scale = src.view(name + ".weight_scale", "<f2", [128, 128 // 128])
        want = N.autoround_packed_to_ar4_blocks(packed, scale).tobytes()
        self.assertEqual(raw[:per_matrix], want)

    def test_native_pack_mxfp4_experts_and_mxfp8_ple(self):
        root = self.tmp / "mxfp4_ckpt"
        root.mkdir()
        cfg = json.loads(json.dumps(self.cfg))
        tc = cfg["text_config"]
        tc.update({"hidden_size": 256, "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256,
                   "num_experts": 2, "num_experts_per_tok": 1})
        cfg["quantization_config"] = {
            "quant_method": "compressed-tensors", "format": "mixed-precision",
            "config_groups": {
                "group_0": {"format": "mxfp8-quantized",
                            "targets": ["model.language_model.layers.1.ple.ple_embedding."
                                        "ngram_embedding.shard_0.weight"],
                            "weights": {"num_bits": 8, "type": "float", "group_size": 32}},
                "group_1": {"format": "mxfp4-pack-quantized", "targets": ["Linear", "RoutedExperts"],
                            "weights": {"num_bits": 4, "type": "float", "group_size": 32}},
            },
        }
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        T = _tensor_dict(tc)
        n_ff, hidden = tc["moe_intermediate_size"], tc["hidden_size"]
        rng = np.random.default_rng(31)
        ple_pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
        for k in range(2):
            # 1.0 in E4M3 (0x38) times E8M0 exponent 127 (2^0), rows=3, head dim 128
            T[ple_pfx + f"shard_{k}.weight"] = (
                "F8_E4M3", [3, 128], np.full((3, 128), 0x38, dtype=np.uint8).tobytes())
            T[ple_pfx + f"shard_{k}.weight_scale"] = (
                "U8", [3, 4], np.full((3, 4), 127, dtype=np.uint8).tobytes())
        for l in range(4):
            hp = f"model.language_model.layers.{l}.mlp.experts."
            for e in range(2):
                for slot, out_f, in_f in (("gate_proj", n_ff, hidden), ("up_proj", n_ff, hidden),
                                          ("down_proj", hidden, n_ff)):
                    vals = rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
                    packed = (vals[:, 0::2] | (vals[:, 1::2] << 4)).astype(np.uint8)
                    scales = rng.integers(121, 129, size=(out_f, in_f // 32), dtype=np.uint8)
                    T[f"{hp}{e}.{slot}.weight_packed"] = ("U8", [out_f, in_f // 2], packed.tobytes())
                    T[f"{hp}{e}.{slot}.weight_scale"] = ("U8", [out_f, in_f // 32], scales.tobytes())
        _write_safetensors(root / "model.safetensors", T)
        out = self.tmp / "native_mxfp4"
        m = N.build_native_pack(root, out)
        tid = N.EXPERT_FORMATS["Mxfp4"][0]
        self.assertEqual(m["experts"]["format"], "Mxfp4")
        self.assertEqual(m["quantization"]["experts"]["engine_pack"], "Mxfp4")
        self.assertEqual(m["experts"]["formats"]["Mxfp4"]["ggml_type"], tid)
        self.assertEqual(m["experts"]["formats"]["Mxfp4"]["roles"], 12)
        per_matrix = 256 * (256 // 256) * 136
        self.assertEqual(m["experts"]["bytes"], 4 * 3 * per_matrix * 2)
        lines = [x for x in (out / "native_experts.txt").read_text().splitlines()
                 if x and not x.startswith("#")]
        self.assertEqual(len(lines), 4)
        for line in lines:
            l, gu, dt, off, blob = map(int, line.split())
            self.assertEqual((gu, dt, blob), (tid, tid, 3 * per_matrix))
        self.assertEqual(m["ple"]["status"], "mxfp8-decoded-q8_0")
        self.assertEqual(m["ple"]["source_format"], "MXFP4 F8_E4M3 group-32 E8M0".replace("MXFP4", "MXFP8"))
        self.assertEqual((m["ple"]["rows"], m["ple"]["head_dim"]), (6, 128))
        # verify the first expert's first layer gate bytes are the exact regrouped BlockX8
        raw = (out / "experts.bin").read_bytes()[:per_matrix]
        src = A.SourceCheckpoint(root)
        base = "model.language_model.layers.0.mlp.experts.0.gate_proj"
        p = src.view(base + ".weight_packed", "u1", [256, 128])
        sc = src.view(base + ".weight_scale", "u1", [256, 8])
        self.assertEqual(raw, N.mxfp4_packed_to_blocks(p, sc).tobytes())
        # the PLE table decodes to Q8_0 rows of 1.0
        ple = (out / "ple.bin").read_bytes()
        self.assertEqual(len(ple), 6 * (128 // 32) * 34)
        blk = np.frombuffer(ple, dtype=np.uint8)[:34]
        d = float(blk[:2].copy().view("<f2")[0])
        q = blk[2:].view(np.int8)
        self.assertTrue(np.all(q == 127))
        self.assertAlmostEqual(d * 127.0, 1.0, places=2)
        # zero-size/unsupported mixed quantization still refused
        bad = json.loads(json.dumps(cfg))
        bad["quantization_config"]["config_groups"]["group_0"]["targets"] = ["Linear"]
        (root / "config.json").write_text(json.dumps(bad), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "MXFP8 PLE"):
            N.build_native_pack(root, self.tmp / "bad_mxfp4")

    def test_native_pack_reuse_pack_symlinks_shared_files(self):
        ref = self.tmp / "reuse_ref"
        N.build_native_pack(self.tmp, ref)
        out = self.tmp / "reuse_out"
        m = N.build_native_pack(self.tmp, out, reuse_pack=ref)
        self.assertTrue((out / "dense.bin").is_symlink())
        self.assertTrue((out / "ple.bin").is_symlink())
        self.assertTrue((out / "mtp-rt").exists())
        self.assertFalse((out / "experts.bin").is_symlink())
        self.assertEqual((out / "experts.bin").stat().st_size, m["experts"]["bytes"])
        self.assertEqual(m["dense"]["pool_bytes"], json.loads((ref / "xeway_model.json").read_text())["dense"]["pool_bytes"])

    def test_native_pack_q4_draft_experts(self):
        ref = self.tmp / "mtp_q2"
        N.build_native_pack(self.tmp, ref)
        out = self.tmp / "mtp_q4"
        m = N.build_native_pack(self.tmp, out, mtp_experts="q4_0")
        self.assertEqual(m["mtp"]["experts_format"], "Q4_0")
        self.assertEqual(m["mtp"]["experts_bytes"], 2 * 3 * (128 * 128 * 18 // 64) * 256)
        self.assertEqual((out / "mtp-rt" / "experts.bin").stat().st_size, m["mtp"]["experts_bytes"])
        self.assertEqual((out / "mtp-rt" / "format.txt").read_text().strip(), "q4_0")
        self.assertEqual((out / "mtp-rt" / "dense.bin").stat().st_size, m["mtp"]["dense_bytes"])
        out8 = self.tmp / "mtp_q8"
        m8 = N.build_native_pack(self.tmp, out8, mtp_experts="q8_0")
        self.assertEqual(m8["mtp"]["experts_format"], "Q8_0")
        self.assertEqual(m8["mtp"]["experts_bytes"], 3 * (128 * 128 * 34 // 32) * 256)
        self.assertEqual((out8 / "mtp-rt" / "experts.bin").stat().st_size, m8["mtp"]["experts_bytes"])
        self.assertEqual((out8 / "mtp-rt" / "format.txt").read_text().strip(), "q8_0")

    def test_native_pack_refuses_unsupported_autoround_tiers(self):
        cases = [
            ("mxfp8", {"num_bits": 8, "type": "float", "group_size": 32}, "mxfp8-quantized", "MXFP8"),
            ("int3", {"num_bits": 3, "type": "int", "group_size": 128}, "pack-quantized", "INT3"),
        ]
        for name, weights, fmt, why in cases:
            ckpt = self.tmp / f"bad_{name}"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps({"quantization_config": {
                "quant_method": "compressed-tensors", "format": fmt,
                "config_groups": {"group_0": {"weights": weights}}}}))
            with self.assertRaisesRegex(ValueError, why):
                N.build_native_pack(ckpt, self.tmp / f"bad_out_{name}")

    def test_native_pack_q8_dense_rows(self):
        ref = self.tmp / "native_bf16"
        N.build_native_pack(self.tmp, ref)
        out = self.tmp / "native_q8"
        m = N.build_native_pack(self.tmp, out, q8_dense=True)
        self.assertGreater(m["dense"]["q8_0_native_rows"], 0)
        self.assertGreater(m["dense"]["q8_0_bytes"], 0)

        def rows(path):
            r = {
                line.split()[0]: line.split()
                for line in (path / "index.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")
            }
            return r

        rr, qr = rows(ref), rows(out)
        # native-eligible projections (including the fused attn_qkv_gate split) are written as kind 6 native Q8 rows
        for name in ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                     "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight",
                     "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                     "blk.3.attn_output.weight"):
            self.assertEqual(qr[name][2], "6", name)
        # sensitive/small/non-targeted tensors stay BF16/F32; the head stays canonical Q8_0
        for name in ("blk.0.hc_attn_down.weight", "blk.0.ffn_gate_inp.weight", "token_embd.weight"):
            self.assertEqual(qr[name][2], rr[name][2], name)
        self.assertEqual(qr["output.weight"][2], "6")
        # a Q8 row's layout is the native rows split (qs plane then d plane per row) computed from the BF16 bytes
        name = "blk.0.attn_qkv.weight"
        r, q = rr[name], qr[name]
        ne0, ne1 = int(q[7]), int(q[8])
        src_bytes = int(q[4])
        blocks_per_row = ne0 // 32
        self.assertEqual(src_bytes, ne1 * blocks_per_row * 34)
        self.assertEqual(int(q[4]), int(q[6]))
        begin = int(r[3])
        bf16 = (ref / "dense.bin").read_bytes()[begin:begin + int(r[4])]
        got = (out / "dense.bin").read_bytes()[int(q[3]):int(q[3]) + src_bytes]
        self.assertEqual(got, N.q8_0_native_rows(bf16, ne0, ne1))
        # every native row is 4-byte aligned and contiguous in the destination arena
        order = list(qr)
        for prev, nxt in zip(order, order[1:]):
            self.assertEqual(int(qr[nxt][5]), (int(qr[prev][5]) + int(qr[prev][6]) + 63) // 64 * 64)

    def test_qwen38_mixed_int3_int2_tier_plans(self):
        plans_dir = ROOT / "tools" / "tier_plans"
        boundary = {0, 1, 46, 47}
        interior_qsa = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43}
        # Qwen3.8-Flash-Next geometry: 48 layers, 512 experts, 2560x640 gate/up and 640x2560 down
        mxfp4_plan = N.load_expert_tier_plan(plans_dir / "qwen38-flash-next-autoround-mxfp4.json", 48)
        mxfp4_total = 0
        for layer in range(48):
            f = mxfp4_plan["formats"][layer]
            self.assertEqual((f["gate"], f["up"], f["down"]), ("Mxfp4", "Mxfp4", "Mxfp4X4"))
            mxfp4_total += (N.expert_matrix_bytes(f["gate"], 2560, 640)
                            + N.expert_matrix_bytes(f["up"], 2560, 640)
                            + N.expert_matrix_bytes(f["down"], 640, 2560)) * 512
        self.assertEqual(mxfp4_total, 64_172_851_200)

        for fname, primary, prot_gu, prot_d, want_experts_bytes in (
            ("qwen38-flash-next-autoround-int3.json", "AutoRound3", "Mxfp4", "Mxfp4X4", 51_485_081_600),
            ("qwen38-flash-next-autoround-int2.json", "AutoRound2", "AutoRound3", "AutoRound3", 36_385_587_200),
        ):
            plan = N.load_expert_tier_plan(plans_dir / fname, 48)
            fmts = plan["formats"]
            self.assertEqual(len(fmts), 48)
            total = 0
            for layer in range(48):
                g, u, d = fmts[layer]["gate"], fmts[layer]["up"], fmts[layer]["down"]
                self.assertEqual(g, u, f"{fname} layer {layer}: gate/up should stay matched for xs1")
                if layer in boundary:
                    self.assertEqual((g, u, d), (prot_gu, prot_gu, prot_d), f"{fname} layer {layer}")
                elif layer in interior_qsa:
                    self.assertEqual((g, u, d), (primary, primary, prot_d), f"{fname} layer {layer}")
                else:
                    self.assertEqual((g, u, d), (primary, primary, primary), f"{fname} layer {layer}")
                total += (N.expert_matrix_bytes(g, 2560, 640)
                          + N.expert_matrix_bytes(u, 2560, 640)
                          + N.expert_matrix_bytes(d, 640, 2560)) * 512
            self.assertEqual(total, want_experts_bytes, fname)

        # Verify Mxfp4X4 BlockX4 regrouping matches mxfp4_dequant_rows on a 640-wide matrix.
        rng = np.random.default_rng(13)
        p = rng.integers(0, 256, size=(8, 320), dtype=np.uint8)
        s = rng.integers(120, 134, size=(8, 20), dtype=np.uint8)
        x4 = N.mxfp4_packed_to_blocks_x4(p, s)
        self.assertEqual(x4.shape, (8, 5 * 68))
        dec = N.mxfp4_dequant_rows(p, s)
        self.assertEqual(dec.shape, (8, 640))
        # Decode BlockX4 manually and confirm bit-exact match against mxfp4_dequant_rows.
        x4v = x4.reshape(8, 5, 68)
        rec = np.empty((8, 640), dtype=np.float32)
        for b in range(5):
            e_sc = np.ldexp(np.float32(1.0), x4v[:, b, :4].astype(np.int32) - 127)
            qs = x4v[:, b, 4:].reshape(8, 4, 16)
            for i in range(4):
                lo = N._MXFP4_E2M1_LUT[qs[:, i, :] & 0x0F] * e_sc[:, i:i + 1]
                hi = N._MXFP4_E2M1_LUT[qs[:, i, :] >> 4] * e_sc[:, i:i + 1]
                rec[:, b * 128 + i * 32:b * 128 + i * 32 + 16] = lo
                rec[:, b * 128 + i * 32 + 16:b * 128 + i * 32 + 32] = hi
        np.testing.assert_array_equal(rec, dec)

        # Verify the native writer builds a mixed AutoRound4+AutoRound3 xs1 pack from an AutoRound INT4 checkpoint.
        plan_path = self.tmp / "mixed_ar3.json"
        plan_path.write_text(json.dumps({
            "version": 1, "name": "tiny-mixed-ar3",
            "default": {"gate": "AutoRound3", "up": "AutoRound3", "down": "AutoRound3"},
            "layers": [
                {"layers": [0, 3], "gate": "AutoRound4", "up": "AutoRound4", "down": "AutoRound4"},
                {"layers": [1], "down": "AutoRound4"},
            ],
        }), encoding="utf-8")
        out = self.tmp / "native_mixed_ar3"
        m = N.build_native_pack(self.tmp, out, expert_tiers=plan_path, tier_model=self.tmp)
        self.assertEqual(m["experts"]["format"], "mixed")
        self.assertEqual(m["experts"]["layout_version"], "xs1")
        self.assertEqual(m["experts"]["formats"]["AutoRound4"]["roles"], 7)
        self.assertEqual(m["experts"]["formats"]["AutoRound3"]["roles"], 5)
        lines = [l for l in (out / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lines), 4)
        ar4_t, ar3_t = N.EXPERT_FORMATS["AutoRound4"][0], N.EXPERT_FORMATS["AutoRound3"][0]
        self.assertEqual(tuple(map(int, lines[0].split()[:3])), (0, ar4_t, ar4_t))
        self.assertEqual(tuple(map(int, lines[1].split()[:3])), (1, ar3_t, ar4_t))
        self.assertEqual(tuple(map(int, lines[2].split()[:3])), (2, ar3_t, ar3_t))
        self.assertEqual(tuple(map(int, lines[3].split()[:3])), (3, ar4_t, ar4_t))


if __name__ == "__main__":
    unittest.main()
