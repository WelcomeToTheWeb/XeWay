#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Offline synthetic unit tests for tools/glimmer_native.py (no GPU or network)."""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import glimmer_native as G  # noqa: E402


def _write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [lo, len(body)]}
    hbytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)


def _mxfp4_pair(rows: int, cols: int, seed: int) -> tuple[tuple[str, list[int], bytes], tuple[str, list[int], bytes]]:
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scale = rng.integers(120, 130, size=(rows, cols // 32), dtype=np.uint8)
    return ("U8", [rows, cols // 2], packed.tobytes()), ("U8", [rows, cols // 32], scale.tobytes())


class TestGlimmerNative(unittest.TestCase):
    def _make_tiny_ckpt(self, d: pathlib.Path) -> pathlib.Path:
        d.mkdir(parents=True, exist_ok=True)
        # Tiny 4-layer Muse-Glimmer geometry (all widths multiples of 256)
        H, FF, NH, NKV, HD, V = 256, 256, 2, 1, 128, 32
        VH, VFF, VNH, VP, VM, VG, VPH = 32, 64, 2, 2, 2, 2, 64
        cfg = {
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "hidden_size": H,
                "intermediate_size": FF,
                "num_hidden_layers": 4,
                "num_attention_heads": NH,
                "num_key_value_heads": NKV,
                "head_dim": HD,
                "vocab_size": V,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "sliding_window": 2048,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "rope_parameters": {"rope_theta": 500000.0},
                "max_position_embeddings": 1048576,
                "bos_token_id": 0,
                "eos_token_id": 1,
                "pad_token_id": 3,
            },
            "vision_config": {
                "num_hidden_layers": 1,
                "hidden_size": VH,
                "intermediate_size": VFF,
                "num_attention_heads": VNH,
                "patch_size": VP,
                "patch_temporal": 2,
                "merge_size": VM,
                "pos_emb_height": VG,
                "adapter_hidden_size": VPH,
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
            },
        }
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        # Minimal HF tokenizer.json
        vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|eot|>": 2, "<|pad|>": 3, "<|patch|>": 4, "<|video|>": 5, "a": 6}
        tok = {
            "version": "1.0",
            "added_tokens": [
                {"id": i, "content": s, "special": True}
                for s, i in vocab.items() if s.startswith("<|")
            ],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
        }
        (d / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
        (d / "chat_template.jinja").write_text("{{ '<|eot|>' }}", encoding="utf-8")

        t: dict[str, tuple[str, list[int], bytes]] = {}
        t["model.language_model.embed_tokens.weight_packed"], t["model.language_model.embed_tokens.weight_scale"] = _mxfp4_pair(V, H, 1)
        t["lm_head.weight_packed"], t["lm_head.weight_scale"] = _mxfp4_pair(V, H, 2)
        t["model.language_model.norm.weight"] = ("F32", [H], np.full(H, 0.5, dtype=np.float32).tobytes())

        for l in range(4):
            p = f"model.language_model.layers.{l}"
            for nm, val in (
                ("input_layernorm.weight", 0.25),
                ("post_attention_layernorm.weight", 0.5),
                ("pre_feedforward_layernorm.weight", 0.75),
                ("post_feedforward_layernorm.weight", 1.0),
            ):
                t[f"{p}.{nm}"] = ("F32", [H], np.full(H, val, dtype=np.float32).tobytes())
            for r, (rows, cols) in (
                ("self_attn.q_proj", (NH * HD, H)),
                ("self_attn.k_proj", (NKV * HD, H)),
                ("self_attn.v_proj", (NKV * HD, H)),
                ("self_attn.o_proj", (H, NH * HD)),
                ("self_attn.gate_proj", (NH * HD, H)),
                ("mlp.gate_proj", (FF, H)),
                ("mlp.up_proj", (FF, H)),
                ("mlp.down_proj", (H, FF)),
            ):
                t[f"{p}.{r}.weight_packed"], t[f"{p}.{r}.weight_scale"] = _mxfp4_pair(rows, cols, 10 + l * 10 + len(r))

        # Vision tensors
        t["model.vision_tower.patch_embedder.patch_embedding.weight"] = (
            "F32", [VH, 2, 3, VP, VP], np.arange(VH * 2 * 3 * VP * VP, dtype=np.float32).tobytes()
        )
        t["model.vision_tower.patch_embedder.position_embedding_table.weight"] = (
            "F32", [VG * VG, VH], np.zeros((VG * VG, VH), dtype=np.float32).tobytes()
        )
        for nm in ("ln_pre", "ln_post"):
            t[f"model.vision_tower.{nm}.weight"] = ("F32", [VH], np.ones(VH, dtype=np.float32).tobytes())
            t[f"model.vision_tower.{nm}.bias"] = ("F32", [VH], np.zeros(VH, dtype=np.float32).tobytes())
        vp = "model.vision_tower.layers.0"
        for nm in ("norm1", "norm2"):
            t[f"{vp}.{nm}.weight"] = ("F32", [VH], np.ones(VH, dtype=np.float32).tobytes())
            t[f"{vp}.{nm}.bias"] = ("F32", [VH], np.zeros(VH, dtype=np.float32).tobytes())
        for nm, r, c in (
            ("attn.q_proj", VH, VH), ("attn.k_proj", VH, VH), ("attn.v_proj", VH, VH), ("attn.proj", VH, VH),
            ("mlp.fc1", VFF, VH), ("mlp.fc2", VH, VFF),
        ):
            t[f"{vp}.{nm}.weight"] = ("BF16", [r, c], G.f32_to_bf16_u16(np.ones((r, c), dtype=np.float32)).tobytes())
            t[f"{vp}.{nm}.bias"] = ("F32", [r], np.arange(r, dtype=np.float32).tobytes())
        t["model.vision_adapter.fc1.weight"] = ("BF16", [VPH, VH * VM * VM], G.f32_to_bf16_u16(np.ones((VPH, VH * VM * VM), dtype=np.float32)).tobytes())
        t["model.vision_adapter.fc2.weight"] = ("BF16", [VPH, VPH], G.f32_to_bf16_u16(np.ones((VPH, VPH), dtype=np.float32)).tobytes())
        t["model.vision_projection.weight"] = ("BF16", [H, VPH], G.f32_to_bf16_u16(np.ones((H, VPH), dtype=np.float32)).tobytes())

        _write_safetensors(d / "model.safetensors", t)
        return d

    def test_mxfp4_int3_int2_and_norm_shift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ckpt = self._make_tiny_ckpt(root / "ckpt")
            out4 = root / "pack-mxfp4"
            out3 = root / "pack-int3"
            out2 = root / "pack-int2"
            m4 = G.build_pack(ckpt, out4, "mxfp4", "test/repo", "rev1", None, None, True)
            self.assertEqual(m4["format"], "xeway-native-plain-v1")
            self.assertEqual(m4["architecture"], "muse-glimmer")
            # Zero .gguf files anywhere
            self.assertEqual(list(out4.rglob("*.gguf")), [])
            # Verify +1.0 norm shift on blk.0.attn_norm.weight vs 0.0 on output_norm.weight
            tidx = {}
            for line in (out4 / "tensors.txt").read_text().splitlines():
                if not line or line.startswith("#"):
                    continue
                nm, ty, sh, off, nb = line.split()
                tidx[nm] = (ty, sh, int(off), int(nb))
            raw = (out4 / "tensors.bin").read_bytes()
            o0, n0 = tidx["blk.0.attn_norm.weight"][2:]
            self.assertAlmostEqual(float(np.frombuffer(raw[o0:o0 + n0], dtype=np.float32)[0]), 1.25, places=5)
            on, nn = tidx["output_norm.weight"][2:]
            self.assertAlmostEqual(float(np.frombuffer(raw[on:on + nn], dtype=np.float32)[0]), 0.5, places=5)
            oq, nq = tidx["blk.0.attn_q_norm.weight"][2:]
            self.assertAlmostEqual(float(np.frombuffer(raw[oq:oq + nq], dtype=np.float32)[0]), 3.87, places=5)
            ok, nk = tidx["blk.0.attn_k_norm.weight"][2:]
            self.assertAlmostEqual(float(np.frombuffer(raw[ok:ok + nk], dtype=np.float32)[0]), 1.0, places=5)
            self.assertEqual(tidx["blk.0.attn_q.weight"][0], "Mxfp4")

            # Verify vision.txt has both temporal slabs and metadata
            vtxt = (out4 / "vision.txt").read_text()
            self.assertIn("# meta projector_type muse-glimmer-1.5", vtxt)
            self.assertIn("v.patch_embd.weight F32 32,3,2,2 ", vtxt)
            self.assertIn("v.patch_embd.weight.1 F32 32,3,2,2 ", vtxt)

            # Verify tokenizer special_ids include EOT and media markers
            tok_meta = json.loads((out4 / "tokenizer" / "tokenizer.json").read_text())
            self.assertEqual(tok_meta["special_ids"]["tokenizer.ggml.eot_token_id"], 2)
            self.assertEqual(tok_meta["special_ids"]["<|patch|>"], 4)
            self.assertEqual(tok_meta["special_ids"]["<|video|>"], 5)

            # Verify INT3 and INT2 reuse vision/tokenizer via hardlinks
            G.build_pack(ckpt, out3, "int3", "test/repo", "rev1", None, out4, True)
            G.build_pack(ckpt, out2, "int2", "test/repo", "rev1", None, out4, True)
            self.assertFalse((out3 / "vision.bin").is_symlink())
            self.assertEqual((out3 / "vision.bin").stat().st_ino, (out4 / "vision.bin").stat().st_ino)
            self.assertEqual(G.role_format("int3", 0, "ffn_gate", 52, [i % 4 < 3 for i in range(52)]), "Mxfp4")
            self.assertEqual(G.role_format("int3", 2, "ffn_gate", 52, [i % 4 < 3 for i in range(52)]), "AutoRound3")
            self.assertEqual(G.role_format("int3", 3, "ffn_down", 52, [i % 4 < 3 for i in range(52)]), "Mxfp4")
            self.assertEqual(G.role_format("int2", 2, "ffn_gate", 52, [i % 4 < 3 for i in range(52)]), "AutoRound2")
            self.assertEqual(G.role_format("int2", 3, "ffn_down", 52, [i % 4 < 3 for i in range(52)]), "AutoRound3")


if __name__ == "__main__":
    unittest.main()
