# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only tests for tools/nemochonk_native.py (no GPU, no model download)."""
from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import nemochonk_native as N  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        o0 = len(body)
        body += raw
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [o0, len(body)]}
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((-len(h)) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(body))


def _bf16(shape, fill: float = 0.0) -> tuple[str, list[int], bytes]:
    arr = np.full(int(np.prod(shape)), np.float32(fill), dtype=np.float32)
    u = arr.view(np.uint32) >> 16
    return "BF16", list(shape), u.astype("<u2").tobytes()


def _bf16_vals(values) -> tuple[str, list[int], bytes]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    u = arr.view(np.uint32) >> 16
    return "BF16", [arr.size], u.astype("<u2").tobytes()


def _f32(shape, fill: float = 0.0) -> tuple[str, list[int], bytes]:
    return "F32", list(shape), np.full(int(np.prod(shape)), fill, dtype="<f4").tobytes()


def _u8(shape, raw: bytes) -> tuple[str, list[int], bytes]:
    return "U8", list(shape), raw


def _tiny_tekken() -> dict:
    """A minimal valid Tekken JSON: 4 special tokens and the 256 byte tokens plus one 2-byte merge."""
    specials = [{"rank": i, "token_str": s, "is_control": True}
                for i, s in enumerate(("<unk>", "<s>", "</s>", "<pad>"))]
    normal = [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode(), "token_str": chr(b)}
              for b in range(256)]
    normal.append({"rank": 256, "token_bytes": base64.b64encode(b"aa").decode(), "token_str": "aa"})
    return {
        "config": {"pattern": N.ST.TEKKEN_NUM3_PATTERN,
                   "num_vocab_tokens": len(specials) + len(normal)},
        "vocab": normal,
        "special_tokens": specials,
    }


def _tiny_params(n_experts: int = 2) -> dict:
    return {
        "dim": 32,
        "n_layers": 4,
        "head_dim": 8,
        "hidden_dim": 32,
        "n_heads": 4,
        "n_kv_heads": 1,
        "vocab_size": 8,
        "max_position_embeddings": 4096,
        "norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "dsa": {"topk": 8, "n_heads": 2, "head_dim": 4, "norm_eps": 1e-6},
        "moe": {
            "num_experts": n_experts,
            "num_experts_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 32,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 8,
            "v_head_dim": 4,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M-*E",
        "mtp": {"n_layers": 1, "is_moe": True, "norm_strategy": "megatron"},
        "vision_encoder": {
            "image_token_id": 1, "image_break_token_id": 2, "image_end_token_id": 3,
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 4, "spatial_merge_size": 2, "patch_size": 2,
            "image_size": 16, "max_image_size": 16, "num_channels": 3,
            "rope_theta": 10000.0, "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
    }


def _quant_params() -> dict:
    """Dimensions large enough for the AutoRound g64/H128 fixture (all GDP inputs are multiples of 128)."""
    p = _tiny_params()
    p.update({"dim": 128, "head_dim": 16, "hidden_dim": 128, "n_heads": 8})
    p["gdp"] = {"n_qk_heads": 8, "n_v_heads": 8, "qk_head_dim": 16, "v_head_dim": 16,
                "conv_kernel_size": 4, "num_householder": 3}
    p["moe"].update({"expert_hidden_dim": 128, "expert_latent_dim": 64})
    return p


def _add_autoround_linear(T: dict, prefix: str, in_dim: int, out_dim: int, seed: int) -> None:
    """Emit auto_round:auto_gptq symmetric g64 qweight/scales/qzeros in the source's [in/8, out] layout."""
    assert in_dim % 128 == 0 and out_dim % 8 == 0
    words = np.zeros((in_dim // 8, out_dim), dtype=np.uint32)
    for w in range(words.shape[0]):
        for k in range(8):
            codes = ((w * 8 + k) * 3 + np.arange(out_dim) * 5 + seed) & 0xF
            words[w] |= codes.astype(np.uint32) << (4 * k)
    qweight = words.view("<i4")
    T[prefix + ".qweight"] = ("I32", list(qweight.shape), qweight.tobytes())
    sc = (0.01 * (1 + ((np.arange(in_dim // 64)[:, None] + np.arange(out_dim)[None, :]) % 7))).astype("<f2")
    T[prefix + ".scales"] = ("F16", list(sc.shape), sc.tobytes())
    qz = np.full((in_dim // 64, out_dim // 8), 0x77777777, dtype="<i4")
    T[prefix + ".qzeros"] = ("I32", list(qz.shape), qz.tobytes())


def _tiny_tensors(params: dict, quantize_gdp: bool = False) -> dict[str, tuple[str, list[int], bytes]]:
    N = params["dim"]
    QW = params["gdp"]["n_qk_heads"] * params["gdp"]["qk_head_dim"]
    KW = QW * params["gdp"]["num_householder"]
    VW = params["gdp"]["n_v_heads"] * params["gdp"]["v_head_dim"] * params["gdp"]["num_householder"]
    HV = params["gdp"]["n_v_heads"] * params["gdp"]["v_head_dim"]
    H = params["gdp"]["n_qk_heads"]
    R = params["gdp"]["num_householder"]
    moe_f = params["moe"]["expert_hidden_dim"]
    L = params["moe"]["expert_latent_dim"]
    E = params["moe"]["num_experts"]
    hid = params["hidden_dim"]
    NH, HD = params["n_heads"], params["head_dim"]
    IH, ID = params["dsa"]["n_heads"], params["dsa"]["head_dim"]
    T: dict[str, tuple[str, list[int], bytes]] = {}

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.float32(x)))

    T["tok_embeddings.weight"] = _bf16([params["vocab_size"], N], 0.25)
    T["output.weight"] = _bf16([params["vocab_size"], N], 0.5)
    T["norm.weight"] = _bf16([N], 1.0)
    T["wide_residual_readout.read_logit"] = _bf16([3], 0.0)
    if not quantize_gdp:
        T["layers.0.attention.wq.qscale_weight"] = _f32([16, 1], 0.0)  # skipped dense FP8-metadata scale

    # block 0 = "M-" (dense FFN): mixer at source position 0, FFN at position 1.
    a = "layers.0.attention."
    if quantize_gdp:
        _add_autoround_linear(T, a + "wq", N, QW, 1)
        _add_autoround_linear(T, a + "wk", N, KW, 2)
        _add_autoround_linear(T, a + "wv", N, VW, 3)
        _add_autoround_linear(T, a + "wo", HV, N, 4)
        _add_autoround_linear(T, a + "wo_gate", N, HV, 5)
        _add_autoround_linear(T, a + "w_decay", N, H, 6)
        _add_autoround_linear(T, a + "w_beta", N, H * R, 7)
    else:
        T[a + "wq.weight"] = _bf16([QW, N], 0.1)
        T[a + "wk.weight"] = _bf16([KW, N], 0.2)
        T[a + "wv.weight"] = _bf16([VW, N], 0.3)
        T[a + "wo.weight"] = _bf16([N, HV], 0.4)
        T[a + "wo_gate.weight"] = _bf16([HV, N], 0.5)
        T[a + "w_decay.weight"] = _bf16([H, N], 0.6)
        T[a + "w_beta.weight"] = _bf16([H * R, N], 0.7)
    T[a + "q_conv1d.weight"] = _bf16([QW, 4], 0.8)
    T[a + "k_conv1d.weight"] = _bf16([KW, 4], 0.9)
    T[a + "v_conv1d.weight"] = _bf16([VW, 4], 1.0)
    T[a + "decay.A_log"] = _bf16_vals([0.0, 1.0])
    T[a + "decay.dt_bias"] = _bf16([H], 0.5)
    T[a + "o_norm.weight"] = _bf16([HV], 1.1)
    T["layers.0.attention_connection.reader.read_logit"] = _bf16_vals([0.0, 1.0, -1.0])
    T["layers.0.attention_connection.writer.write_logit"] = _bf16_vals([0.0, 1.0, -1.0])
    T["layers.0.attention_connection.writer.discount.retention_logit"] = _bf16_vals([0.0, 0.5, -0.5])
    T["layers.0.attention_norm.weight"] = _bf16([N], 1.2)

    f = "layers.1.ffn.ffn."
    T[f + "w1.weight"] = _bf16([hid, N], 0.11)
    T[f + "w2.weight"] = _bf16([N, hid], 0.12)
    T["layers.1.ffn_connection.reader.read_logit"] = _bf16([3], 0.0)
    T["layers.1.ffn_connection.writer.write_logit"] = _bf16([3], 1.0)
    T["layers.1.ffn_connection.writer.discount.retention_logit"] = _bf16([3], 0.0)
    T["layers.1.ffn_norm.weight"] = _bf16([N], 1.3)

    def add_attention_moe(prefix: str, layer_index: int | None, *, indexer: bool = True,
                          connections: bool = True):
        if layer_index is not None:
            p = f"layers.{layer_index}."
        else:
            p = prefix
        T[p + "attention_norm.weight"] = _bf16([N], 1.4)
        if connections:
            T[p + "attention_connection.reader.read_logit"] = _bf16([3], 0.0)
            T[p + "attention_connection.writer.write_logit"] = _bf16([3], 1.0)
            T[p + "attention_connection.writer.discount.retention_logit"] = _bf16([3], 0.0)
        T[p + "attention.wq.weight"] = _bf16([NH * HD, N], 0.13)
        T[p + "attention.wk.weight"] = _bf16([HD, N], 0.14)
        T[p + "attention.wv.weight"] = _bf16([HD, N], 0.15)
        T[p + "attention.wo.weight"] = _bf16([N, NH * HD], 0.16)
        if indexer:
            T[p + "attention.indexer.wq_b.weight"] = _bf16([IH * ID, N], 0.17)
            T[p + "attention.indexer.wk.weight"] = _bf16([ID, N], 0.18)
            T[p + "attention.indexer.weights_proj.weight"] = _bf16([IH, N], 0.19)
            T[p + "attention.indexer.q_input_norm.weight"] = _bf16([N], 1.5)
            T[p + "attention.indexer.q_input_norm.bias"] = _bf16([N], 0.0)
            T[p + "attention.indexer.k_norm.weight"] = _bf16([ID], 1.6)
            T[p + "attention.indexer.k_norm.bias"] = _bf16([ID], 0.0)
        T[p + "ffn_norm.weight"] = _bf16([N], 1.7)
        T[p + "ffn_connection.reader.read_logit"] = _bf16([3], 0.0)
        T[p + "ffn_connection.writer.write_logit"] = _bf16([3], 1.0)
        T[p + "ffn_connection.writer.discount.retention_logit"] = _bf16([3], 0.0)
        T[p + "shortcut_moe_reader.read_logit"] = _bf16([3], 0.0)
        T[p + "shortcut_moe_pre_norm.weight"] = _bf16([N], 1.8)
        T[p + "shared_experts.w1.weight"] = _bf16([moe_f, N], 0.21)
        T[p + "shared_experts.w2.weight"] = _bf16([N, moe_f], 0.22)
        T[p + "routed_expert_down_proj.weight"] = _bf16([L, N], 0.23)
        T[p + "routed_expert_up_proj.weight"] = _bf16([N, L], 0.24)
        T[p + "routed_expert_norm.weight"] = _bf16([L], 1.9)
        T[p + "gate.weight"] = _bf16([E, N], 0.25)
        T[p + "router_biases"] = _f32([E], 0.0)
        # Source compressed-tensors MXFP4: each 32-value block is 16 even_low bytes + one scale byte.
        ep = f"{p}experts."
        for e in range(E):
            wp = bytes(((e * 7 + j) & 0xFF) for j in range(moe_f * (L // 2)))
            sp = bytes(((100 + e * 3 + j) & 0xFF) for j in range(moe_f * (L // 32)))
            T[f"{ep}{e}.w1.weight"] = _u8([moe_f, L // 2], wp)
            T[f"{ep}{e}.w1.weight_scale"] = _u8([moe_f, L // 32], sp)
            wp2 = bytes(((e * 11 + j) & 0xFF) for j in range(L * (moe_f // 2)))
            sp2 = bytes(((120 + e * 5 + j) & 0xFF) for j in range(L * (moe_f // 32)))
            T[f"{ep}{e}.w2.weight"] = _u8([L, moe_f // 2], wp2)
            T[f"{ep}{e}.w2.weight_scale"] = _u8([L, moe_f // 32], sp2)

    # block 1 = "*E" (NoPE MQA + MoE): mixer and experts at source position 2.
    add_attention_moe("layers.2.", 2)

    # MTP block 2 = "*E": mtp_layers.0.* plus mtp_* global projections.
    T["mtp_linear.weight"] = _bf16([N, 2 * N], 0.31)
    T["mtp_norm_e.weight"] = _bf16([N], 1.0)
    T["mtp_norm_h.weight"] = _bf16([N], 1.0)
    T["mtp_norm.weight"] = _bf16([N], 1.0)
    # MTP uses mtp_layers.0 prefix but global-name mapping only covers mtp_*; layer mapping is by rest.
    # add_attention_moe with prefix writes mtp_layers.0.* for attention/ffn/expert part.
    add_attention_moe("mtp_layers.0.", None, connections=False)

    # Complete tiny Pixtral vision tower for the native vision store.
    ve = params["vision_encoder"]
    vh = ve["hidden_size"]; vf = ve["intermediate_size"]; vp = ve["patch_size"]; vm = ve["spatial_merge_size"]
    T["vision_encoder.ln_pre.weight"] = _bf16([vh], 1.0)
    T["vision_encoder.patch_conv.weight"] = _bf16([vh, 3, vp, vp], 0.25)
    T["patch_merger.merging_layer.weight"] = _bf16([vh, vh * vm * vm], 0.5)
    T["pre_mm_projector_norm.weight"] = _bf16([vh], 1.0)
    T["vision_language_adapter.w_in.weight"] = _bf16([N, vh], 0.3)
    T["vision_language_adapter.w_out.weight"] = _bf16([N, N], 0.4)
    for i in range(ve["num_hidden_layers"]):
        lp = f"vision_encoder.transformer.layers.{i}."
        T[lp + "attention.wq.weight"] = _bf16([vh, vh], 0.1)
        T[lp + "attention.wk.weight"] = _bf16([vh, vh], 0.2)
        T[lp + "attention.wv.weight"] = _bf16([vh, vh], 0.3)
        T[lp + "attention.wo.weight"] = _bf16([vh, vh], 0.4)
        T[lp + "attention_norm.weight"] = _bf16([vh], 1.0)
        T[lp + "ffn_norm.weight"] = _bf16([vh], 1.0)
        T[lp + "feed_forward.w1.weight"] = _bf16([vf, vh], 0.5)
        T[lp + "feed_forward.w2.weight"] = _bf16([vh, vf], 0.6)
        T[lp + "feed_forward.w3.weight"] = _bf16([vf, vh], 0.7)
    return T


class NemoChonkNativeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.params = _tiny_params()
        self.model = self.tmp / "model"
        self.model.mkdir()
        (self.model / "params.json").write_text(json.dumps(self.params), encoding="utf-8")
        _write_safetensors(self.model / "consolidated-00001-of-00001.safetensors", _tiny_tensors(self.params))
        (self.model / "tekken.json").write_text(json.dumps(_tiny_tekken()), encoding="utf-8")
        (self.model / "LICENSE.md").write_text("license\n", encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def test_tekken_json_converts_to_the_qualified_tokenizer(self):
        tk = N.ST.Tokenizer.from_tekken(self.model / "tekken.json")
        self.assertEqual(tk.pre, "tekken-num3")
        self.assertEqual(len(tk.tokens), 4 + 257)
        self.assertEqual(tk.tokens[:4], ["<unk>", "<s>", "</s>", "<pad>"])
        self.assertEqual(tk.special_ids["tokenizer.ggml.bos_token_id"], 1)
        self.assertEqual(tk.special_ids["tokenizer.ggml.eos_token_id"], 2)
        self.assertEqual(tk.special_ids["tokenizer.ggml.padding_token_id"], 3)
        # the 256 byte alphabet then the "aa" merge; merges derived by rank (byte pair + the 2-byte token)
        self.assertEqual(tk.ids["aa"], 4 + 256)
        self.assertEqual(tk.token_bytes(4 + ord("a")), b"a")
        self.assertEqual(tk.decode([4 + 256]), "aa")
        self.assertIn(("a", "a"), tk.ranks)
        ids = tk.encode("aa", parse_special=False)
        self.assertEqual(ids, [4 + 256])
        self.assertEqual(tk.decode(ids), "aa")

    def test_geometry_pins_72_positions_to_40_blocks_and_mtp(self):
        base = {
            "n_layers": 72,
            "hybrid_layer_pattern":
                "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "gdp": {"num_householder": 3},
            "squared_relu_tanh_clamp_scale": 16.0,
            "mtp": {"n_layers": 1, "is_moe": True, "norm_strategy": "megatron"},
        }
        geom = N.parse_geometry(base)
        self.assertEqual(geom.trunk_blocks, 40)
        self.assertEqual(geom.mtp_block, 40)
        self.assertEqual(geom.block_count, 41)
        self.assertEqual(len(geom.block_ids), 72)
        self.assertEqual(geom.blocks[0], "M-")
        self.assertEqual(geom.blocks[3], "*E")
        self.assertEqual(geom.block_ids[0], 0)
        self.assertEqual(geom.block_ids[1], 0)
        self.assertEqual(geom.block_ids[5], 3)
        self.assertEqual(geom.block_ids[69], 38)
        self.assertEqual(sum(1 for b in geom.blocks if "E" in b), 28)
        self.assertEqual(sum(1 for b in geom.blocks if "-" in b), 4)
        with self.assertRaises(ValueError):
            N.parse_geometry({**base, "hybrid_layer_pattern": "M-X"})

    def test_tiny_geometry_and_meta(self):
        geom = N.parse_geometry(self.params)
        self.assertEqual(geom.blocks, ["M-", "*E"])
        self.assertEqual(geom.mtp_block, 2)
        self.assertEqual(geom.block_ids, [0, 0, 1, 1])
        rows = dict((k, v) for k, _kind, v in N.build_meta_lines(self.params, geom, "tiny"))
        self.assertEqual(rows["nemochonk.block_count"], 3)
        self.assertEqual(rows["nemochonk.nextn_predict_layers"], 1)
        self.assertEqual(rows["nemochonk.attention.head_count_kv"], [0, 1, 1])
        self.assertEqual(rows["nemochonk.expert_feed_forward_length"], [0, 32, 32])
        self.assertEqual(rows["nemochonk.feed_forward_length"], [32, 0, 0])
        self.assertEqual(rows["nemochonk.expert_count"], 2)
        self.assertEqual(rows["nemochonk.router_bias_space"], "score")

    def test_mxfp4_repack_is_split_half_after_scale(self):
        # one row, one 32-value block: byte i = (2i low nibble, 2i+1 high nibble)
        packed = np.arange(16, dtype=np.uint8)[None, :]
        scale = np.array([[127]], dtype=np.uint8)
        out = N.mxfp4_compressed_to_ggml(packed, scale)
        self.assertEqual(out.shape, (1, 1, 17))
        self.assertEqual(int(out[0, 0, 0]), 127)
        # value j = low nibble of packed[j//2] if j even else high nibble
        vals = []
        for j in range(32):
            b = int(packed[0, j // 2])
            vals.append(b & 0xF if j % 2 == 0 else b >> 4)
        for j in range(16):
            self.assertEqual(int(out[0, 0, 1 + j]), vals[j] | (vals[j + 16] << 4))
        # output contains the same 32 codes, just regrouped
        decoded = []
        for j in range(32):
            b = int(out[0, 0, 1 + (j % 16)])
            decoded.append(b & 0xF if j < 16 else b >> 4)
        self.assertEqual(decoded, vals)

    def test_reorder_updates_permutes_heads_before_updates(self):
        params = {"gdp": {"n_qk_heads": 2, "num_householder": 3}}
        raw = np.arange(24 * 4, dtype=np.float32).astype("<f4").tobytes()
        got = np.frombuffer(N.reorder_updates(raw, "F32", [24, 4], params), dtype="<f4").reshape(24, 4)
        # reshape [heads=2, updates=3, inner=4, cols=4] -> transpose(0,1) -> [3,2,4,4]
        want = np.arange(24 * 4, dtype=np.float32).reshape(2, 3, 4, 4).swapaxes(0, 1).reshape(24, 4)
        self.assertEqual(got.shape, (24, 4))
        self.assertTrue(np.array_equal(got, want))

    def test_build_pack_writes_native_store_meta_and_transforms(self):
        out = self.tmp / "pack"
        manifest = N.build_native_pack(self.model, out, revision="rev-test", hash_files=False)
        self.assertEqual(manifest["format"], N.FORMAT)
        self.assertEqual(manifest["geometry"]["source_positions"], 4)
        self.assertEqual(manifest["geometry"]["trunk_blocks"], 2)
        self.assertEqual(manifest["geometry"]["pack_blocks"], 3)
        self.assertEqual(manifest["geometry"]["source_layer_to_block"], [0, 0, 1, 1])
        self.assertEqual(manifest["experts"]["layers"], 2)   # block 1 and MTP block 2
        self.assertEqual(manifest["tokenizer"]["status"], "ready")
        self.assertEqual(manifest["tokenizer"]["pre"], "tekken-num3")
        self.assertTrue((out / "tokenizer" / "vocab.json").is_file())
        self.assertTrue((out / "tokenizer" / "merges.txt").is_file())
        self.assertTrue((out / "tokenizer" / "chat_template.jinja").is_file())
        self.assertEqual(manifest["vision"]["status"], "ready")
        self.assertEqual(manifest["vision"]["projector_type"], "pixtral")
        self.assertEqual(manifest["skipped_qscale_tensors"], 1)
        self.assertFalse(any(p.suffix == ".gguf" for p in out.iterdir()))

        meta = (out / "model.meta").read_text()
        self.assertIn("general.architecture string nemochonk", meta)
        self.assertIn("nemochonk.block_count u32 3", meta)
        self.assertIn("nemochonk.nextn_predict_layers u32 1", meta)
        self.assertIn("nemochonk.attention.head_count_kv array_u32 0,1,1", meta)
        self.assertIn("nemochonk.expert_feed_forward_length array_u32 0,32,32", meta)
        self.assertIn("nemochonk.feed_forward_length array_u32 32,0,0", meta)

        rows = {}
        for line in (out / "tensors.txt").read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            name, dtype, shape, off, nbytes = line.split()
            rows[name] = (dtype, [int(x) for x in shape.split(",")], int(off), int(nbytes))
        for name in ("token_embd.weight", "output.weight", "blk.0.ssm_conv1d.weight",
                     "blk.0.ffn_up.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight",
                     "blk.2.ffn_up_exps.weight", "blk.2.nextn.eh_proj.weight"):
            self.assertIn(name, rows)
        self.assertEqual(rows["token_embd.weight"][0], "BF16")
        self.assertEqual(rows["token_embd.weight"][1], [32, 8])
        self.assertEqual(rows["blk.0.ssm_conv1d.weight"][0], "BF16")
        self.assertEqual(rows["blk.0.ssm_conv1d.weight"][1], [4, 16 + 48 + 24])
        self.assertEqual(rows["blk.0.ffn_up.weight"][1], [32, 32])
        self.assertEqual(rows["blk.1.ffn_up_exps.weight"][0], "MXFP4")
        self.assertEqual(rows["blk.1.ffn_up_exps.weight"][1], [32, 32, 2])
        self.assertEqual(rows["blk.1.ffn_down_exps.weight"][1], [32, 32, 2])
        # qscale tensor is not written
        self.assertNotIn("blk.0.attn_q.qscale_weight", rows)
        self.assertFalse(any("qscale" in k for k in rows))

        blob = np.memmap(out / "tensors.bin", dtype=np.uint8, mode="r")

        def tensor(name):
            dt, shape, off, n = rows[name]
            return blob[off:off + n]

        # transformed stream logits and retention diag (F32)
        for name in ("blk.0.hc_attn_read.weight", "blk.0.hc_attn_write.weight"):
            self.assertEqual(rows[name][0], "F32")
            self.assertEqual(rows[name][1], [3])
        read = np.frombuffer(tensor("blk.0.hc_attn_read.weight"), dtype="<f4")
        write = np.frombuffer(tensor("blk.0.hc_attn_write.weight"), dtype="<f4")
        s = np.float32(1.0 / (1.0 + np.exp(-1.0)))
        self.assertTrue(np.allclose(read, [0.5, s, 1 - s], atol=1e-6))
        self.assertTrue(np.allclose(write, [1.0, 2 * s, 2 * (1 - s)], atol=1e-6))
        mix = np.frombuffer(tensor("blk.0.hc_attn_mix.weight"), dtype="<f4").reshape(3, 3)
        keep = [1.0 - 0.1 / (1.0 + np.exp(v)) for v in (0.0, 0.5, -0.5)]
        self.assertTrue(np.allclose(mix, np.diag(keep), atol=1e-6))
        a_log = np.frombuffer(tensor("blk.0.ssm_a.weight"), dtype="<f4")
        self.assertTrue(np.allclose(a_log, [-1.0, -np.exp(1.0)], atol=1e-5))

        # experts: exact split_half pack in expert-major order
        T = _tiny_tensors(self.params)
        up = tensor("blk.1.ffn_up_exps.weight")
        per = 32 * (32 // 32) * 17
        for e in range(2):
            packed = np.frombuffer(T[f"layers.2.experts.{e}.w1.weight"][2], dtype=np.uint8).reshape(32, 16)
            scale = np.frombuffer(T[f"layers.2.experts.{e}.w1.weight_scale"][2], dtype=np.uint8).reshape(32, 1)
            want = N.mxfp4_compressed_to_ggml(packed, scale).reshape(-1)
            self.assertEqual(np.frombuffer(up[e * per:(e + 1) * per], dtype=np.uint8).tobytes(), want.tobytes())

        # fused conv1d is q + reordered k + reordered v (BF16 bytes)
        conv = tensor("blk.0.ssm_conv1d.weight")
        q = np.frombuffer(T["layers.0.attention.q_conv1d.weight"][2], dtype="<u2")
        k = np.frombuffer(N.reorder_updates(T["layers.0.attention.k_conv1d.weight"][2], "BF16",
                                            [48, 4], self.params), dtype="<u2")
        v = np.frombuffer(N.reorder_updates(T["layers.0.attention.v_conv1d.weight"][2], "BF16",
                                            [24, 4], self.params), dtype="<u2")
        self.assertEqual(np.frombuffer(conv, dtype="<u2").tobytes(), np.concatenate([q, k, v]).tobytes())

        # vision store raw bytes survive; img_break is the image-break token's text embedding row as F32
        vtext = (out / "vision.txt").read_text().splitlines()
        self.assertIn("# meta projector_type pixtral", vtext)
        self.assertIn("# meta block_count 1", vtext)
        vrows = [line.split() for line in vtext if line and not line.startswith("#")]
        vnames = {r[0] for r in vrows}
        self.assertIn("vision_encoder.ln_pre.weight", vnames)
        self.assertIn("patch_merger.merging_layer.weight", vnames)
        self.assertIn("pre_mm_projector_norm.weight", vnames)
        self.assertIn("v.token_embd.img_break", vnames)
        ib = next(r for r in vrows if r[0] == "v.token_embd.img_break")
        vblob = np.memmap(out / "vision.bin", dtype=np.uint8, mode="r")
        got_ib = np.frombuffer(vblob[int(ib[3]):int(ib[3]) + int(ib[4])], dtype="<f4")
        want_ib = np.full([32], 0.25, dtype="<f4")
        self.assertTrue(np.array_equal(got_ib, want_ib))

    def _make_autoround_model(self) -> tuple[Path, dict]:
        d = self.tmp / "armodel"
        d.mkdir()
        params = _quant_params()
        (d / "params.json").write_text(json.dumps(params), encoding="utf-8")
        _write_safetensors(d / "consolidated-00001-of-00001.safetensors",
                           _tiny_tensors(params, quantize_gdp=True))
        return d, params

    def test_autoround_g64_pack_layout_and_manifest(self):
        d, params = self._make_autoround_model()
        out = self.tmp / "arpack"
        manifest = N.build_native_pack(d, out, repository="urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound",
                                       revision="0014ce4321ab80f8347e16149e6bddeae0a8c6de", hash_files=False)
        self.assertEqual(manifest["autoround"]["status"], "ready")
        self.assertEqual(manifest["autoround"]["linears"], 7)
        self.assertEqual(manifest["autoround"]["blocks"], 1)
        self.assertEqual(manifest["autoround"]["block_ids"], [0])
        self.assertEqual(manifest["autoround"]["group_size"], 64)
        self.assertEqual(manifest["autoround"]["native_type"], N.AUTOROUND_G64_TYPE)
        self.assertEqual(manifest["autoround"]["input_rotation"]["block"], 128)
        self.assertEqual(manifest["experts"]["layers"], 2)  # block 1 and MTP block 2

        rows = {}
        for line in (out / "tensors.txt").read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            name, dtype, shape, off, nbytes = line.split()
            rows[name] = (dtype, [int(x) for x in shape.split(",")], int(off), int(nbytes))
        self.assertFalse(any(k.endswith((".qweight", ".scales", ".qzeros")) for k in rows))
        self.assertEqual(rows["blk.1.attn_q.weight"][0], "BF16")  # non-GDP attention block unchanged

        T = _tiny_tensors(params, quantize_gdp=True)
        blob = np.memmap(out / "tensors.bin", dtype=np.uint8, mode="r")
        targets = {
            "blk.0.attn_q.weight": "wq",
            "blk.0.attn_k.weight": "wk",
            "blk.0.attn_v.weight": "wv",
            "blk.0.attn_output.weight": "wo",
            "blk.0.attn_gate.weight": "wo_gate",
            "blk.0.ssm_alpha.weight": "w_decay",
            "blk.0.ssm_beta.weight": "w_beta",
        }
        total_ar = 0
        for target, proj in targets.items():
            dtype, shape, off, n = rows[target]
            self.assertEqual(dtype, "AutoRoundG64Rot128")
            base = f"layers.0.attention.{proj}"
            _, qs, qraw = T[base + ".qweight"]
            _, ss, sraw = T[base + ".scales"]
            _, zs, zraw = T[base + ".qzeros"]
            self.assertEqual(shape, [qs[0] * 8, qs[1]])
            groups = qs[0] // 8
            self.assertEqual(n, qs[1] * groups * 34)
            qw = np.frombuffer(qraw, dtype="<i4").reshape(qs)
            sc = np.frombuffer(sraw, dtype="<f2").reshape(ss)
            qz = np.frombuffer(zraw, dtype="<i4").reshape(zs)
            reorder = proj in ("wk", "wv", "w_beta")
            perm = N.reorder_row_perm(qs[1], qs[0] * 8, params) if reorder else None
            want = N.autoround_g64_rot_rows(qw, sc, qz, row_perm=perm)
            got = blob[off:off + n].reshape(qs[1], groups, 34)
            self.assertEqual(got.tobytes(), want.tobytes())
            if not reorder:
                # first row/group: 32 code bytes from the 8 little-endian words, then the fp16 scale
                bytes0 = b"".join((int(qw[w, 0]) & 0xFFFFFFFF).to_bytes(4, "little") for w in range(8))
                self.assertEqual(got[0, 0, :32].tobytes(), bytes0)
                self.assertEqual(got[0, 0, 32:].tobytes(),
                                 np.asarray(sc[0, 0], dtype="<f2").tobytes())
            total_ar += n
        self.assertEqual(manifest["autoround"]["bytes"], total_ar)

    def _make_tier_model(self) -> Path:
        d = self.tmp / "tiermodel"
        d.mkdir()
        params = _quant_params()
        params["moe"]["expert_latent_dim"] = 128
        (d / "params.json").write_text(json.dumps(params), encoding="utf-8")
        _write_safetensors(d / "consolidated-00001-of-00001.safetensors",
                           _tiny_tensors(params, quantize_gdp=True))
        (d / "tekken.json").write_text(json.dumps(_tiny_tekken()), encoding="utf-8")
        (d / "LICENSE.md").write_text("license\n", encoding="utf-8")
        return d

    def test_expert_tier_derivation_and_source_build(self):
        model = self._make_tier_model()
        base = self.tmp / "tierbase"
        base_man = N.build_native_pack(model, base, hash_files=False,
                                       repository="urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound",
                                       revision="0014ce4321ab80f8347e16149e6bddeae0a8c6de")
        self.assertEqual(base_man["experts"]["format"], "MXFP4")
        base_rows = {r[0]: r for r in N._parse_tensor_index(base / "tensors.txt")}
        base_blob = np.memmap(base / "tensors.bin", dtype=np.uint8, mode="r")
        self.assertEqual(base_rows["blk.1.ffn_up_exps.weight"][1], "MXFP4")
        for tier, name, type_id, block_bytes in (("INT4", "AutoRound4", 0x58530006, 66),
                                                 ("INT3", "AutoRound3", 0x58530008, 52),
                                                 ("INT2", "AutoRound2", 0x58530009, 36)):
            out = self.tmp / f"tier-{tier.lower()}"
            man = N.derive_tier_pack(base, out, tier, hash_files=False)
            self.assertEqual(man["tier"], tier)
            self.assertEqual(man["experts"]["format"], tier)
            self.assertEqual(man["experts"]["primary_format"], name)
            self.assertEqual(man["experts"]["mtp_format"], "MXFP4")
            self.assertEqual(man["experts"]["ggml_type"], type_id)
            self.assertEqual(man["experts"]["bits"], N.EXPERT_TIERS[tier]["bits"])
            self.assertEqual(man["experts"]["layers"], 2)   # block 1 and MTP block 2
            rows = {r[0]: r for r in N._parse_tensor_index(out / "tensors.txt")}
            exp = rows["blk.1.ffn_up_exps.weight"]
            self.assertEqual(exp[1], name)
            self.assertEqual(exp[2], [128, 128, 2])
            per_expert = 128 * (128 // 128) * block_bytes
            self.assertEqual(exp[4], per_expert * 2)
            # MTP block experts are protected in lossless MXFP4 across every tier
            self.assertEqual(rows["blk.2.ffn_up_exps.weight"][1], "MXFP4")
            self.assertEqual(rows["blk.2.ffn_down_exps.weight"][1], "MXFP4")
            self.assertEqual(rows["token_embd.weight"][1], "BF16")
            # non-expert bytes are unchanged
            tok = rows["token_embd.weight"]
            self.assertEqual(base_blob[base_rows["token_embd.weight"][3]:
                                       base_rows["token_embd.weight"][3] + base_rows["token_embd.weight"][4]].tobytes(),
                             np.asarray(np.memmap(out / "tensors.bin", dtype=np.uint8, mode="r",
                                                  offset=tok[3], shape=tok[4])).tobytes())
            # trunk expert bytes are the tier quantization; MTP expert bytes are byte-exact MXFP4
            out_blob = np.memmap(out / "tensors.bin", dtype=np.uint8, mode="r")
            up_base = base_rows["blk.1.ffn_up_exps.weight"]
            bper = up_base[4] // 2
            for e in range(2):
                src = base_blob[up_base[3] + e * bper: up_base[3] + (e + 1) * bper]
                w = N.mxfp4_blocks_to_f32(src, 128, 128)
                want = N.quantize_expert_rows(tier, w).tobytes()
                got = out_blob[exp[3] + e * per_expert: exp[3] + (e + 1) * per_expert].tobytes()
                self.assertEqual(got, want)
            mtp_b = base_rows["blk.2.ffn_down_exps.weight"]
            mtp_o = rows["blk.2.ffn_down_exps.weight"]
            self.assertEqual(base_blob[mtp_b[3]:mtp_b[3] + mtp_b[4]].tobytes(),
                             out_blob[mtp_o[3]:mtp_o[3] + mtp_o[4]].tobytes())
            # shared files are the same bytes
            self.assertEqual((out / "vision.bin").read_bytes(), (base / "vision.bin").read_bytes())
            self.assertEqual((out / "tokenizer" / "vocab.json").read_bytes(),
                             (base / "tokenizer" / "vocab.json").read_bytes())
            self.assertEqual(man["files"], [f for f in man["files"]])
        # Verify mixed-precision boundary + *E down_proj policy on real 40-block NemoChonk geometry
        pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        real_geom = N.parse_geometry({**_quant_params(), "n_layers": 72, "hybrid_layer_pattern": pat})
        trunk_moe = [i for i, k in enumerate(real_geom.blocks) if "E" in k]
        attn_moe = {i for i, k in enumerate(real_geom.blocks) if "*" in k and "E" in k}
        self.assertEqual(N.expert_role_tier("INT3", 40, "down", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "MXFP4")
        self.assertEqual(N.expert_role_tier("INT3", 3, "up", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "MXFP4")
        self.assertEqual(N.expert_role_tier("INT3", 37, "down", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "MXFP4")
        self.assertEqual(N.expert_role_tier("INT3", 12, "up", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "INT3")
        self.assertEqual(N.expert_role_tier("INT2", 40, "up", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "MXFP4")
        self.assertEqual(N.expert_role_tier("INT2", 3, "up", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "INT3")
        self.assertEqual(N.expert_role_tier("INT2", 12, "down", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "INT3")
        self.assertEqual(N.expert_role_tier("INT2", 12, "up", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "INT2")
        self.assertEqual(N.expert_role_tier("INT2", 14, "down", mtp_block=40, trunk_moe_blocks=trunk_moe, attn_moe_blocks=attn_moe), "INT2")
        # A direct source build with --expert-tier produces the same expert bytes as the derived tier.
        src_out = self.tmp / "tier-int3-source"
        src_man = N.build_native_pack(model, src_out, hash_files=False, expert_tier="INT3")
        self.assertEqual(src_man["experts"]["format"], "INT3")
        r1 = {r[0]: r for r in N._parse_tensor_index(self.tmp / "tier-int3" / "tensors.txt")}
        r2 = {r[0]: r for r in N._parse_tensor_index(src_out / "tensors.txt")}
        for nm in ("blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight",
                   "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight"):
            a, b = r1[nm], r2[nm]
            self.assertEqual((a[1], a[2], a[4]), (b[1], b[2], b[4]))
            self.assertEqual(np.asarray(np.memmap(self.tmp / "tier-int3" / "tensors.bin", dtype=np.uint8,
                                                   mode="r", offset=a[3], shape=a[4])).tobytes(),
                             np.asarray(np.memmap(src_out / "tensors.bin", dtype=np.uint8,
                                                   mode="r", offset=b[3], shape=b[4])).tobytes())
        with self.assertRaises(ValueError):
            N.derive_tier_pack(self.tmp / "tier-int2", self.tmp / "bad-derive", "INT4", hash_files=False)

    def test_q8_dense_source_and_from_pack_preserve_mxfp4_and_vec_tensors(self):
        model = self.tmp / "q8model"
        model.mkdir()
        params = _quant_params()
        (model / "params.json").write_text(json.dumps(params), encoding="utf-8")
        _write_safetensors(model / "consolidated-00001-of-00001.safetensors", _tiny_tensors(params, quantize_gdp=True))
        base = self.tmp / "q8base"
        base_man = N.build_native_pack(model, base, hash_files=False)
        src_q8 = self.tmp / "q8src"
        src_man = N.build_native_pack(model, src_q8, hash_files=False, q8_dense=True)
        drv_q8 = self.tmp / "q8drv"
        drv_man = N.derive_tier_pack(base, drv_q8, "MXFP4", q8_dense=True, hash_files=False)

        for man, pdir in ((src_man, src_q8), (drv_man, drv_q8)):
            self.assertEqual(man["tier"], "MXFP4")
            self.assertEqual(man["experts"]["format"], "MXFP4")
            self.assertEqual(man["dense"]["format"], "Q8_0")
            self.assertGreater(man["dense"]["q8_0_tensors"], 0)
            rows = {r[0]: r for r in N._parse_tensor_index(pdir / "tensors.txt")}
            # Eligible dense/embed/head tensors are Q8_0
            self.assertEqual(rows["token_embd.weight"][1], "Q8_0")
            self.assertEqual(rows["output.weight"][1], "Q8_0")
            self.assertEqual(rows["blk.1.attn_q.weight"][1], "Q8_0")
            self.assertEqual(rows["blk.1.ffn_latent_down.weight"][1], "Q8_0")
            self.assertEqual(rows["blk.2.nextn.eh_proj.weight"][1], "Q8_0")
            # AutoRoundG64Rot128 GDP linears, MXFP4 experts, and vec() tensors are untouched
            self.assertEqual(rows["blk.0.attn_q.weight"][1], N.AUTOROUND_G64_TYPE)
            self.assertEqual(rows["blk.1.ffn_up_exps.weight"][1], "MXFP4")
            self.assertEqual(rows["blk.2.ffn_down_exps.weight"][1], "MXFP4")
            self.assertEqual(rows["blk.0.attn_norm.weight"][1], "BF16")
            self.assertEqual(rows["blk.1.ffn_gate_inp.weight"][1], "BF16")
            self.assertEqual(rows["output_norm.weight"][1], "BF16")
        # Direct source build and --from-pack derivation produce byte-identical tensors.bin
        self.assertEqual((src_q8 / "tensors.bin").read_bytes(), (drv_q8 / "tensors.bin").read_bytes())
        # MXFP4 expert bytes are byte-exact to the base pack
        b_rows = {r[0]: r for r in N._parse_tensor_index(base / "tensors.txt")}
        d_rows = {r[0]: r for r in N._parse_tensor_index(drv_q8 / "tensors.txt")}
        b_mm = np.memmap(base / "tensors.bin", dtype=np.uint8, mode="r")
        d_mm = np.memmap(drv_q8 / "tensors.bin", dtype=np.uint8, mode="r")
        for nm in ("blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight", "blk.0.attn_q.weight"):
            self.assertEqual(b_mm[b_rows[nm][3]:b_rows[nm][3] + b_rows[nm][4]].tobytes(),
                             d_mm[d_rows[nm][3]:d_rows[nm][3] + d_rows[nm][4]].tobytes())
        with self.assertRaises(ValueError):
            N.derive_tier_pack(base, self.tmp / "bad-mxfp4-noop", "MXFP4", q8_dense=False, hash_files=False)

    def test_autoround_g64_refuses_non_symmetric_qzeros(self):
        d = self.tmp / "arbad"
        d.mkdir()
        params = _quant_params()
        (d / "params.json").write_text(json.dumps(params), encoding="utf-8")
        T = _tiny_tensors(params, quantize_gdp=True)
        key = "layers.0.attention.wq.qzeros"
        dt, shape, raw = T[key]
        z = np.full(shape, 0, dtype="<i4")
        T[key] = (dt, shape, z.tobytes())
        _write_safetensors(d / "consolidated-00001-of-00001.safetensors", T)
        with self.assertRaises(ValueError):
            N.build_native_pack(d, self.tmp / "arbadpack", hash_files=False)

    def test_no_mtp_and_no_vision(self):
        out = self.tmp / "pack2"
        manifest = N.build_native_pack(self.model, out, include_mtp=False, include_vision=False,
                                       hash_files=False)
        self.assertEqual(manifest["geometry"]["mtp_blocks"], 0)
        self.assertEqual(manifest["geometry"]["pack_blocks"], 2)
        self.assertEqual(manifest["mtp"]["status"], "absent")
        self.assertEqual(manifest["vision"]["status"], "absent")
        meta = (out / "model.meta").read_text()
        self.assertIn("nemochonk.block_count u32 2", meta)
        self.assertIn("nemochonk.nextn_predict_layers u32 0", meta)
        rows = {l.split()[0] for l in (out / "tensors.txt").read_text().splitlines()
                if l and not l.startswith("#")}
        self.assertFalse(any(n.startswith("blk.2.") for n in rows))


if __name__ == "__main__":
    unittest.main()
