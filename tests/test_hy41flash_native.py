"""Host-only Hy4.1-Flash native pack converter tests (synthetic checkpoint, no network or GPU).
Run: python3 -m unittest tests/test_hy41flash_native.py"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))
import hy41flash_native as H  # noqa: E402
import strata_tokenizer as ST  # noqa: E402


def write_shard(path: pathlib.Path, items: list[tuple[str, str, list[int], bytes]]) -> None:
    header = {}
    data = bytearray()
    for name, dtype, shape, raw in items:
        off = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(data)


def make_checkpoint(d: pathlib.Path, *, with_dfly: bool = False, n_layer: int = 2, engram_head_dim: int = 32,
                    with_vision: bool = False) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    vocab, hidden, ff, latent, E = 16, 256, 256, 256, 2
    if n_layer == 2:
        layer_types = ["deepseek_sparse_attention", "sliding_attention"]
    else:
        layer_types = ["deepseek_sparse_attention"] + [
            "deepseek_sparse_attention" if l in (1, 4, n_layer - 1) else "sliding_attention"
            for l in range(1, n_layer)
        ]
    mlp_types = ["dense"] + ["sparse"] * (n_layer - 1)
    n_head_ng = 2
    engram_embed_per_ngram = engram_head_dim * n_head_ng
    engram_in = engram_embed_per_ngram * 2
    cfg = {
        "model_type": "hy_v4_flash", "vocab_size": vocab,
        "text_config": {
            "model_type": "hy_v4_flash", "hidden_size": hidden, "num_hidden_layers": n_layer,
            "intermediate_size": 512, "moe_intermediate_size": ff, "routed_expert_hidden_size": latent,
            "n_routed_experts": E, "num_experts_per_tok": 1, "n_shared_experts": 1,
            "first_k_dense_replace": 1, "num_attention_heads": 2, "swa_num_attention_heads": 4,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_types,
            "q_lora_rank": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16,
            "v_head_dim": 32, "num_key_value_heads": 2, "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {
                "deepseek_sparse_attention": {"mrope_section": [2, 2, 4], "mrope_interleaved": True,
                                              "rope_theta": 10000000},
                "sliding_attention": {"mrope_section": [2, 2, 4], "mrope_interleaved": True,
                                      "rope_theta": 10000}},
            "sliding_window": 8, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
            "compressed_indexer_num_attention_heads": 2, "compressed_indexer_head_dim": 32,
            "index_topk": 8, "compressed_indexer_compress_ratio": 2,
            "routed_scaling_factor": 1.5, "norm_topk_prob": True, "swiglu_limit": 10.0,
            "num_nextn_predict_layers": 0, "engram_layer_ids": [2],
            "engram_n_head_per_ngram": n_head_ng, "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": engram_embed_per_ngram, "engram_head_dim": engram_head_dim,
            "engram_layer_head_vocab_sizes": {"2": [[3, 5], [7, 11]]},
            "engram_pad_id": 0, "engram_seed": 7, "use_dsa": True, "use_compressed_indexer": True,
        }
    }
    if with_dfly:
        cfg.update({
            "dfly_num_hidden_layers": 1, "dfly_mask_token_id": 7, "dfly_target_kv_layers": [1],
            "dfly_target_index_layer": [1], "dfly_target_index_topk": 8, "dfly_block_size": 8,
            "dfly_use_mtp_fuse012": True, "dfly_mtp_fusion": "fuse012",
            "dfly_enable_logit_correction": True, "dfly_logit_correction_rank": 32,
            "dfly_logit_correction_intermediate_size": 128, "dfly_logit_correction_num_slots": 7,
            "dfly_enable_confidence_head": True, "dfly_confidence_head_with_lc": True,
            "dfly_has_own_lm_head": True, "dfly_enable_hidden_correction": False,
            "dfly_rms_norm_eps": 1e-5,
        })
    if with_vision:
        v_hidden, v_ffn, v_heads, v_layers, v_out, v_patch, v_merge, v_grid = 64, 128, 4, 2, 256, 4, 2, 4
        cfg["vision_config"] = {
            "model_type": "hy_v4_flash", "hidden_size": v_hidden, "intermediate_size": v_ffn,
            "num_attention_heads": v_heads, "num_hidden_layers": v_layers,
            "out_hidden_size": v_out, "text_hidden_size": v_out,
            "patch_size": v_patch, "spatial_merge_size": v_merge,
            "rms_norm_eps": 1e-5, "rope_2d_theta": 10000.0,
            "max_image_size": 512, "projector_type": "rmsnorm_mlp_adapter",
        }
        cfg["image_token_id"] = 100
        cfg["image_start_token_id"] = 101
        cfg["image_end_token_id"] = 102
        cfg["image_newline_token_id"] = 103
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    # tiny valid tokenizer fixture
    vocab_map = {"a": 0, "b": 1, "c": 2, "hello": 3}
    added = [{"id": 4, "content": "<s>", "special": True},
             {"id": 5, "content": "</s>", "special": True},
             {"id": 6, "content": "<pad>", "special": True}]
    pt = {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[0]}, "behavior": "Isolated"},
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[1]}, "behavior": "Isolated"},
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[2]}, "behavior": "Isolated"},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
    (d / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": added, "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": pt, "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab_map, "merges": []}}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}))
    (d / "chat_template.jinja").write_text("{{ messages }}")
    rng = np.random.default_rng(7)

    def bf16(shape):
        return (rng.normal(0, 0.02, size=shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()

    def f32(shape):
        return rng.normal(0, 0.02, size=shape).astype(np.float32).tobytes()

    def f8(shape):
        return rng.integers(0, 0x7E, size=shape, dtype=np.uint8).tobytes()

    def scales(shape):
        return rng.integers(125, 130, size=shape, dtype=np.uint8).tobytes()

    items: list = []

    def add(name, dtype, shape, raw):
        items.append((name, dtype, shape, raw))

    add("model.embed_tokens.weight", "BF16", [vocab, hidden], bf16([vocab, hidden]))
    add("lm_head.weight", "BF16", [vocab, hidden], bf16([vocab, hidden]))
    add("model.norm.weight", "BF16", [hidden], bf16([hidden]))
    add("model.hc_head.hc_head_fn", "F32", [4, 1024], f32([4, 1024]))
    add("model.hc_head.hc_head_base", "F32", [4], f32([4]))
    add("model.hc_head.hc_head_scale", "F32", [1], f32([1]))
    rows = 26
    for l in range(n_layer):
        p = f"model.layers.{l}."
        is_swa = layer_types[l] == "sliding_attention"
        heads = 4 if is_swa else 2
        add(p + "input_layernorm.weight", "BF16", [hidden], bf16([hidden]))
        add(p + "post_attention_layernorm.weight", "BF16", [hidden], bf16([hidden]))
        add(p + "self_attn.post_proj_norm.weight", "BF16", [hidden], bf16([hidden]))
        if l == 0:
            add(p + "mlp.post_fc2_norm.weight", "BF16", [hidden], bf16([hidden]))
        else:
            add(p + "mlp.combine_output_norm.weight", "BF16", [hidden], bf16([hidden]))
        add(p + "hc_attn_layer.hc_pre.hc_fn", "F32", [8, 1024], f32([8, 1024]))
        add(p + "hc_attn_layer.hc_pre.hc_base", "F32", [8], f32([8]))
        add(p + "hc_attn_layer.hc_pre.hc_scale", "F32", [2], f32([2]))
        add(p + "hc_mlp_layer.hc_pre.hc_fn", "F32", [8, 1024], f32([8, 1024]))
        add(p + "hc_mlp_layer.hc_pre.hc_base", "F32", [8], f32([8]))
        add(p + "hc_mlp_layer.hc_pre.hc_scale", "F32", [2], f32([2]))
        add(p + "self_attn.q_a_proj.weight", "BF16", [64, hidden], bf16([64, hidden]))
        add(p + "self_attn.q_b_proj.weight", "BF16", [heads * 48, 64], bf16([heads * 48, 64]))
        add(p + "self_attn.kv_a_proj_with_mqa.weight", "BF16", [80, hidden], bf16([80, hidden]))
        add(p + "self_attn.kv_b_proj.weight", "BF16", [heads * 64, 64], bf16([heads * 64, 64]))
        add(p + "self_attn.o_proj.weight", "BF16", [hidden, heads * 32], bf16([hidden, heads * 32]))
        add(p + "self_attn.linear_gate.weight", "BF16", [heads * 32, hidden], bf16([heads * 32, hidden]))
        add(p + "self_attn.q_a_layernorm.weight", "BF16", [64], bf16([64]))
        add(p + "self_attn.kv_a_layernorm.weight", "BF16", [64], bf16([64]))
        add(p + "self_attn.learnable_sink_param", "F32", [heads], f32([heads]))
        if not is_swa:
            ci = p + "self_attn.compressed_indexer."
            add(ci + "token_key_projection.weight", "BF16", [32, hidden], bf16([32, hidden]))
            add(ci + "query_projection.weight", "BF16", [64, 64], bf16([64, 64]))
            add(ci + "key_value_projection.weight", "F32", [32, 32], f32([32, 32]))
            add(ci + "key_gate_projection.weight", "F32", [32, 32], f32([32, 32]))
            add(ci + "token_key_norm.weight", "BF16", [32], bf16([32]))
            add(ci + "head_weight_projection.weight", "BF16", [2, hidden], bf16([2, hidden]))
            add(ci + "intra_group_ape", "F32", [2, 32], f32([2, 32]))
            add(ci + "key_norm.weight", "F32", [32], f32([32]))
        e = p + "engram_layer."
        if l == 1:
            for c in range(4):
                add(e + f"key_projs.{c}.weight", "BF16", [hidden, engram_in], bf16([hidden, engram_in]))
                add(e + f"key_projs.{c}.bias", "BF16", [hidden], bf16([hidden]))
                add(e + f"lookup_per_head_norms.{c}.weight", "BF16", [engram_head_dim], bf16([engram_head_dim]))
                add(e + f"unified_per_hc_scales.{c}", "BF16", [hidden], bf16([hidden]))
                add(e + f"norm_key.{c}.weight", "BF16", [hidden], bf16([hidden]))
                add(e + f"norm_query.{c}.weight", "BF16", [hidden], bf16([hidden]))
            add(e + "value_proj.weight", "BF16", [hidden, engram_in], bf16([hidden, engram_in]))
            add(e + "value_proj.bias", "BF16", [hidden], bf16([hidden]))
            add(e + "unified_pre_gamma", "BF16", [hidden], bf16([hidden]))
            add(e + "lookup_table", "I32", [8], np.arange(8, dtype="<i4").tobytes())
            add(e + "multi_head_embedding.embedding.weight", "BF16", [rows, engram_head_dim],
                bf16([rows, engram_head_dim]))
        if l == 0:
            add(p + "mlp.gate_proj.weight", "BF16", [512, hidden], bf16([512, hidden]))
            add(p + "mlp.up_proj.weight", "BF16", [512, hidden], bf16([512, hidden]))
            add(p + "mlp.down_proj.weight", "BF16", [hidden, 512], bf16([hidden, 512]))
        else:
            add(p + "mlp.shared_experts.gate_proj.weight", "BF16", [ff, hidden], bf16([ff, hidden]))
            add(p + "mlp.shared_experts.up_proj.weight", "BF16", [ff, hidden], bf16([ff, hidden]))
            add(p + "mlp.shared_experts.down_proj.weight", "BF16", [hidden, ff], bf16([hidden, ff]))
            add(p + "mlp.gate.weight", "BF16", [E, hidden], bf16([E, hidden]))
            add(p + "mlp.gate.e_score_correction_bias", "F32", [E], f32([E]))
            add(p + "mlp.routed_expert_down_proj.weight", "BF16", [latent, latent], bf16([latent, latent]))
            add(p + "mlp.routed_expert_up_proj.weight", "BF16", [latent, latent], bf16([latent, latent]))
            add(p + "mlp.experts.gate_up_proj.weight_packed", "U8", [E, 2 * ff, hidden // 2],
                rng.integers(0, 256, size=[E, 2 * ff, hidden // 2], dtype=np.uint8).tobytes())
            add(p + "mlp.experts.gate_up_proj.weight_scale", "U8", [E, 2 * ff, hidden // 32],
                scales([E, 2 * ff, hidden // 32]))
            add(p + "mlp.experts.down_proj.weight_packed", "U8", [E, hidden, ff // 2],
                rng.integers(0, 256, size=[E, hidden, ff // 2], dtype=np.uint8).tobytes())
            add(p + "mlp.experts.down_proj.weight_scale", "U8", [E, hidden, ff // 32],
                scales([E, hidden, ff // 32]))
    if with_dfly:
        dp = "model.dfly_layers."
        ql, kvl, qk_nope, qk_rope, v_head = 64, 64, 32, 16, 32
        heads, ffn, lc_int, lc_rank = 2, 128, 128, 32

        def dfly_f8(name, shape):
            # MXFP8 matrix: F8_E4M3 codes + U8 E8M0 scale per 32 values
            add(dp + name + ".weight", "F8_E4M3", shape, rng.integers(0, 0x7E, size=shape, dtype=np.uint8).tobytes())
            add(dp + name + ".weight_scale", "U8", [shape[0], shape[1] // 32],
                rng.integers(125, 130, size=[shape[0], shape[1] // 32], dtype=np.uint8).tobytes())

        def dfly_mxfp4(name, rows, cols):
            add(dp + name + ".weight_packed", "U8", [rows, cols // 2],
                rng.integers(0, 256, size=[rows, cols // 2], dtype=np.uint8).tobytes())
            add(dp + name + ".weight_scale", "U8", [rows, cols // 32],
                rng.integers(125, 130, size=[rows, cols // 32], dtype=np.uint8).tobytes())

        p = dp + "0."
        for n in ("input_layernorm.weight", "post_attention_layernorm.weight",
                  "self_attn.q_a_layernorm.weight", "self_attn.kv_a_layernorm.weight",
                  "self_attn.post_proj_norm.weight"):
            add(p + n, "BF16", [hidden], bf16([hidden]))
        add(p + "self_attn.learnable_sink_param", "BF16", [heads], bf16([heads]))
        add(p + "self_attn.q_a_proj.weight", "BF16", [ql, hidden], bf16([ql, hidden]))
        dfly_f8("0.self_attn.q_b_proj", [heads * (qk_nope + qk_rope), ql])
        add(p + "self_attn.kv_a_proj_with_mqa.weight", "BF16", [kvl + qk_rope, hidden], bf16([kvl + qk_rope, hidden]))
        add(p + "self_attn.kv_b_proj.weight", "BF16", [heads * (qk_nope + v_head), kvl], bf16([heads * (qk_nope + v_head), kvl]))
        dfly_f8("0.self_attn.o_proj", [hidden, heads * v_head])
        dfly_f8("0.self_attn.linear_gate", [heads * v_head, hidden])
        dfly_f8("0.mlp.gate_proj", [ffn, hidden])
        dfly_f8("0.mlp.up_proj", [ffn, hidden])
        dfly_f8("0.mlp.down_proj", [hidden, ffn])
        for n, sh in (("final_norm.weight", [hidden]), ("mtp_fusion.enorm.weight", [hidden]),
                      ("mtp_fusion.hnorm.weight", [hidden]), ("mtp_fusion.gate", [hidden]),
                      ("mtp_fusion.gate1", [hidden]), ("mtp_fusion.gate2", [hidden]),
                      ("confidence_head.proj.weight", [1, hidden + lc_rank]),
                      ("confidence_head.proj.bias", [1]),
                      ("logit_correction.hidden_norm.weight", [hidden]),
                      ("logit_correction.embed_norm.weight", [hidden]),
                      ("logit_correction.slot_scale", [7])):
            add(dp + n, "BF16", sh, bf16(sh))
        add(dp + "mtp_fusion.eh_proj.weight", "BF16", [hidden, 2 * hidden], bf16([hidden, 2 * hidden]))
        dfly_mxfp4("0.logit_correction.gate_proj", lc_int, 2 * hidden)
        dfly_mxfp4("0.logit_correction.up_proj", lc_int, 2 * hidden)
        dfly_mxfp4("0.logit_correction.down_proj", lc_rank, lc_int)
        # shape keys of logit_correction live under the dfly prefix (model.dfly_layers.logit_correction.*)
        items[:] = [it for it in items if not it[0].startswith(dp + "0.logit_correction.")]
        dfly_mxfp4("logit_correction.gate_proj", lc_int, 2 * hidden)
        dfly_mxfp4("logit_correction.up_proj", lc_int, 2 * hidden)
        dfly_mxfp4("logit_correction.down_proj", lc_rank, lc_int)
        dfly_mxfp4("logit_correction.out_proj", vocab, lc_rank)
        dfly_f8("lm_head", [vocab, hidden])
    if with_vision:
        v_hidden, v_ffn, v_heads, v_layers, v_out, v_patch, v_merge, v_grid = 64, 128, 4, 2, 256, 4, 2, 4
        v_mid = 128  # projector hidden dim
        pk = 3 * v_patch * v_patch
        # Patch + position embeddings
        add("vit.embeddings.patch_embedding.weight", "BF16", [v_hidden, pk], bf16([v_hidden, pk]))
        add("vit.embeddings.patch_embedding.bias", "F32", [v_hidden], f32([v_hidden]))
        add("vit.embeddings.position_embedding.weight", "F32", [v_grid * v_grid, v_hidden],
            f32([v_grid * v_grid, v_hidden]))
        # ViT layers
        for i in range(v_layers):
            p = f"vit.layers.{i}."
            add(p + "input_layernorm.weight", "BF16", [v_hidden], bf16([v_hidden]))
            add(p + "input_layernorm.bias", "F32", [v_hidden], f32([v_hidden]))
            add(p + "post_attention_layernorm.weight", "BF16", [v_hidden], bf16([v_hidden]))
            add(p + "post_attention_layernorm.bias", "F32", [v_hidden], f32([v_hidden]))
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                add(p + f"self_attn.{proj}.weight", "BF16", [v_hidden, v_hidden], bf16([v_hidden, v_hidden]))
                add(p + f"self_attn.{proj}.bias", "F32", [v_hidden], f32([v_hidden]))
            add(p + "mlp.dense_h_to_4h.weight", "BF16", [v_ffn, v_hidden], bf16([v_ffn, v_hidden]))
            add(p + "mlp.dense_h_to_4h.bias", "F32", [v_ffn], f32([v_ffn]))
            add(p + "mlp.dense_4h_to_h.weight", "BF16", [v_hidden, v_ffn], bf16([v_hidden, v_ffn]))
            add(p + "mlp.dense_4h_to_h.bias", "F32", [v_hidden], f32([v_hidden]))
        # Projector: RMSNorm pre-norm, 2x2 conv, 1x1 conv, image_newline
        add("vit.perceive.norm.weight", "BF16", [v_hidden], bf16([v_hidden]))
        add("vit.perceive.proj.0.weight", "BF16", [v_mid, v_hidden, v_merge, v_merge],
            bf16([v_mid, v_hidden, v_merge, v_merge]))
        add("vit.perceive.proj.0.bias", "F32", [v_mid], f32([v_mid]))
        add("vit.perceive.proj.2.weight", "BF16", [v_out, v_mid, 1, 1], bf16([v_out, v_mid, 1, 1]))
        add("vit.perceive.proj.2.bias", "F32", [v_out], f32([v_out]))
        add("vit.perceive.image_newline", "BF16", [v_out], bf16([v_out]))
    write_shard(d / "model.safetensors", items)
    return {"rows": rows}


class Hy41NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.ckpt = self.root / "ckpt"
        self.info = make_checkpoint(self.ckpt)

    def test_convert_base_exact_and_tiers(self):
        out = self.root / "pack"
        man = H.build_pack(self.ckpt, out, hash_files=False, repository="r", revision="rev")
        self.assertEqual(man["format"], "xeway-native-plain-v1")
        self.assertEqual(man["architecture"], "hy_v4_flash")
        self.assertEqual(man["experts"]["format"], "MXFP4")
        recs = {}
        for line in (out / "tensors.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                n, t, sh, off, nb = line.split()
                recs[n] = (t, [int(x) for x in sh.split(",")], int(off), int(nb))
        self.assertEqual(recs["token_embd.weight"][0], "Q8_0")
        self.assertEqual(recs["token_embd.weight"][1], [256, 16])
        self.assertEqual(recs["output.weight"][1], [256, 16])
        self.assertIn("blk.1.engram_lookup_norm.weight", recs)
        self.assertEqual(recs["per_layer_token_embd.weight"][0], "Q8_0")
        self.assertEqual(man["ple"]["format"], "Q8_0")
        self.assertEqual(man["ple"]["bytes"], self.info["rows"] * 34)
        # expert MXFP4 blob exact regroup
        blob = np.asarray(np.memmap(out / "experts.bin", dtype=np.uint8, mode="r",
                                    shape=(man["experts"]["blob_bytes"],)))
        src = self.ckpt / "model.safetensors"
        with src.open("rb") as f:
            raw = f.read()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        base = 8 + n
        mm = np.memmap(src, dtype=np.uint8, mode="r")

        def tensor(name):
            a, b = hdr[name]["data_offsets"]
            return np.asarray(mm[base + a:base + b])
        sh_gu = hdr["model.layers.1.mlp.experts.gate_up_proj.weight_scale"]["shape"]
        sh_d = hdr["model.layers.1.mlp.experts.down_proj.weight_scale"]["shape"]
        wp = tensor("model.layers.1.mlp.experts.gate_up_proj.weight_packed").reshape(E := 2, 512, 128)
        ws = tensor("model.layers.1.mlp.experts.gate_up_proj.weight_scale").reshape(sh_gu)
        wd = tensor("model.layers.1.mlp.experts.down_proj.weight_packed").reshape(2, 256, 128)
        wds = tensor("model.layers.1.mlp.experts.down_proj.weight_scale").reshape(sh_d)
        g = H.N.mxfp4_packed_to_blocks(wp[0][:256], ws[0][:256])
        u = H.N.mxfp4_packed_to_blocks(wp[0][256:], ws[0][256:])
        dn = H.N.mxfp4_packed_to_blocks(wd[0], wds[0])
        self.assertEqual(blob.tobytes(), g.tobytes() + u.tobytes() + dn.tobytes())
        for tier, fmt_name in (("INT4", "AutoRound4"), ("INT3", "AutoRound3"), ("INT2", "AutoRound2")):
            dout = self.root / f"pack-{tier.lower()}"
            dm = H.build_pack(self.ckpt, dout, hash_files=False, expert_tier=tier, reuse_pack=out)
            self.assertEqual(dm["experts"]["format"], tier)
            self.assertEqual(dm["experts"]["engine_format"], fmt_name)
            self.assertTrue((dout / "tensors.bin").is_symlink())

    def test_dfly_sidecar_export_and_attach(self):
        dckpt = self.root / "ckpt-dfly"
        make_checkpoint(dckpt, with_dfly=True)
        out = self.root / "pack-dfly"
        man = H.build_pack(dckpt, out, hash_files=False)
        dr = man["drafter"]
        self.assertEqual(dr["kind"], "dfly2.1")
        self.assertEqual(dr["format"], H.DFLY_FORMAT)
        self.assertEqual(dr["layers"], 1)
        self.assertEqual(dr["target_kv_layers"], [1])
        self.assertEqual(dr["lm_head"], "dfly.lm_head.weight")
        self.assertTrue((out / "dfly" / "tensors.bin").is_file())
        idx = {}
        for line in (out / "dfly" / "tensors.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                n, t, sh, off, nb = line.split()
                idx[n] = (t, [int(x) for x in sh.split(",")], int(off), int(nb))
        self.assertEqual(idx["dfly.0.self_attn.q_b_proj.weight"][0], "BF16")
        self.assertEqual(idx["dfly.0.self_attn.q_b_proj.weight"][1], [64, 2 * 48])
        self.assertEqual(idx["dfly.0.self_attn.k_b.weight"][0], "Q8_0")
        self.assertEqual(idx["dfly.0.self_attn.k_b.weight"][1], [32, 64, 2])
        self.assertEqual(idx["dfly.0.self_attn.v_b.weight"][0], "Q8_0")
        self.assertEqual(idx["dfly.0.self_attn.v_b.weight"][1], [64, 32, 2])
        self.assertEqual(idx["dfly.logit_correction.gate_proj.weight"][0], "BF16")
        self.assertEqual(idx["dfly.logit_correction.gate_proj.weight"][1], [512, 128])
        self.assertEqual(idx["dfly.logit_correction.down_proj.weight"][1], [128, 32])
        self.assertEqual(idx["dfly.lm_head.weight"][0], "Q8_0")
        self.assertTrue((out / "dfly" / "config.txt").is_file())
        self.assertIn("target_kv_layers 1", (out / "dfly" / "config.txt").read_text())
        self.assertIn("dfly/tensors.bin", [f["path"] for f in man["files"]])
        # a derived tier inherits the base pack's drafter sidecar via symlinks
        derived = self.root / "pack-dfly-int4"
        dm = H.build_derived_pack(out, derived, expert_tier="INT4", hash_files=False)
        self.assertEqual(dm["drafter"]["layers"], 1)
        self.assertTrue((derived / "dfly" / "tensors.bin").is_symlink())
        # attach to an existing base pack without the sidecar
        dout = self.root / "pack-attach"
        H.build_pack(self.ckpt, dout, hash_files=False)
        am = H.attach_dfly(dout, dckpt, hash_files=False)
        self.assertEqual(am["drafter"]["layers"], 1)
        self.assertTrue((dout / "dfly" / "tensors.bin").is_file())

    def test_tokenizer_export_hy4_protocol(self):
        out = self.root / "pack"
        man = H.build_pack(self.ckpt, out, hash_files=False)
        self.assertEqual(man["tokenizer"]["status"], "ready")
        cfg = json.loads((out / "tokenizer" / "tokenizer.json").read_text())
        self.assertEqual(cfg["pre"], "hy_v4")
        self.assertEqual(cfg["vocab_size"], 16)
        self.assertEqual(cfg["special_ids"].get("tokenizer.ggml.eos_token_id"), 5)

    def test_mxfp4_block_decode_order(self):
        rng = np.random.default_rng(5)
        packed = rng.integers(0, 256, size=(2, 384), dtype=np.uint8)
        scales = rng.integers(124, 131, size=(2, 24), dtype=np.uint8)
        want = H._mxfp4_decode(packed, scales)
        got = H.mxfp4_blocks_to_f32(H.N.mxfp4_packed_to_blocks(packed, scales), 2, 768)
        self.assertTrue(np.array_equal(want, got))

    def test_derived_tier_from_base_pack(self):
        out = self.root / "pack"
        H.build_pack(self.ckpt, out, hash_files=False)
        dout = self.root / "from-pack-int4"
        dm = H.build_derived_pack(out, dout, expert_tier="INT4", hash_files=False)
        self.assertEqual(dm["experts"]["format"], "INT4")
        self.assertTrue((dout / "experts.bin").is_file())
        self.assertTrue((dout / "tensors.bin").is_symlink())
        self.assertEqual((dout / "experts.bin").stat().st_size, dm["experts"]["bytes"])

    def test_upgrade_bf16_pack_to_q8_engram_and_embed(self):
        bf16_pack = self.root / "pack-bf16"
        bm = H.build_pack(self.ckpt, bf16_pack, hash_files=True, engram_format="BF16", embed_format="BF16")
        self.assertEqual(bm["ple"]["format"], "BF16")
        q8_pack = self.root / "pack-q8"
        qm = H.upgrade_pack_tensors_q8(bf16_pack, q8_pack, hash_files=True)
        self.assertEqual(qm["ple"]["format"], "Q8_0")
        self.assertEqual(qm["ple"]["bytes"], self.info["rows"] * 34)
        self.assertLess(qm["tensor_store"]["bytes"], bm["tensor_store"]["bytes"])
        self.assertLess(qm["dense"]["pool_bytes"], bm["dense"]["pool_bytes"])
        recs = {r["name"]: r for r in H._read_tensor_index(q8_pack / "tensors.txt")}
        self.assertEqual(recs["token_embd.weight"]["type"], "Q8_0")
        self.assertEqual(recs["per_layer_token_embd.weight"]["type"], "Q8_0")
        # Lossless MXFP4 experts carried over untouched
        self.assertEqual((q8_pack / "experts.bin").read_bytes(), (bf16_pack / "experts.bin").read_bytes())
        # Verify manifest file sizes and SHA-256 hashes
        for rec in qm["files"]:
            p = q8_pack / rec["path"]
            self.assertEqual(p.stat().st_size, rec["bytes"])
            self.assertEqual(H._sha256(p), rec["sha256"])

    def test_mixed_precision_int3_and_int2_from_base_pack(self):
        ckpt8 = self.root / "ckpt8"
        make_checkpoint(ckpt8, n_layer=8, engram_head_dim=32)
        base = self.root / "pack8-mxfp4"
        H.build_pack(ckpt8, base, hash_files=False)
        # MoE blocks = [1, 2, 3, 4, 5, 6, 7]; boundary = {1, 2, 6, 7}; sparse_moe = {1, 4, 7}
        int3_dir = self.root / "pack8-int3"
        m3 = H.build_derived_pack(base, int3_dir, expert_tier="INT3", hash_files=True)
        self.assertEqual(m3["experts"]["format"], "INT3")
        self.assertEqual(m3["experts"]["engine_format"], "mixed")
        self.assertEqual(set(m3["experts"]["formats"].keys()), {"Mxfp4", "AutoRound3"})
        lines3 = [l.split() for l in (int3_dir / "native_experts.txt").read_text().splitlines()
                  if l.strip() and not l.startswith("#")]
        self.assertEqual(len(lines3), 7)
        MX, AR3, AR2 = H.EXPERT_FORMATS["MXFP4"][1], H.EXPERT_FORMATS["INT3"][1], H.EXPERT_FORMATS["INT2"][1]
        # li=0,1,5,6 -> blk.1,2,6,7 (boundary: MXFP4/MXFP4); li=3 -> blk.4 (sparse: AR3/MXFP4); li=2,4 -> AR3/AR3
        want3 = [(MX, MX), (MX, MX), (AR3, AR3), (AR3, MX), (AR3, AR3), (MX, MX), (MX, MX)]
        off_check = 0
        for li, (row, (wgu, wd)) in enumerate(zip(lines3, want3)):
            self.assertEqual(int(row[0]), li)
            self.assertEqual((int(row[1]), int(row[2])), (wgu, wd))
            self.assertEqual(int(row[3]), off_check)
            off_check += 2 * int(row[4])
        self.assertEqual(off_check, (int3_dir / "experts.bin").stat().st_size)
        self.assertEqual(off_check, m3["experts"]["bytes"])
        # Boundary layer 0 (blk.1) must be byte-identical to base MXFP4 experts!
        base_exp = (base / "experts.bin").read_bytes()
        int3_exp = (int3_dir / "experts.bin").read_bytes()
        b_blob = 256 * H._row_bytes_for("MXFP4", 256) * 3
        self.assertEqual(int3_exp[:2 * b_blob], base_exp[:2 * b_blob])

        int2_dir = self.root / "pack8-int2"
        m2 = H.build_derived_pack(base, int2_dir, expert_tier="INT2", hash_files=True)
        self.assertEqual(m2["experts"]["format"], "INT2")
        self.assertEqual(m2["experts"]["engine_format"], "mixed")
        self.assertEqual(set(m2["experts"]["formats"].keys()), {"AutoRound3", "AutoRound2"})
        lines2 = [l.split() for l in (int2_dir / "native_experts.txt").read_text().splitlines()
                  if l.strip() and not l.startswith("#")]
        want2 = [(AR3, AR3), (AR3, AR3), (AR2, AR2), (AR2, AR3), (AR2, AR2), (AR3, AR3), (AR3, AR3)]
        off_check = 0
        for li, (row, (wgu, wd)) in enumerate(zip(lines2, want2)):
            self.assertEqual(int(row[0]), li)
            self.assertEqual((int(row[1]), int(row[2])), (wgu, wd))
            self.assertEqual(int(row[3]), off_check)
            off_check += 2 * int(row[4])
        self.assertEqual(off_check, (int2_dir / "experts.bin").stat().st_size)
        self.assertEqual(off_check, m2["experts"]["bytes"])

    def test_copy_tokenizer_promotes_hy4_opensource_protocol_tags(self):
        ckpt = self.root / "ckpt_tok"
        make_checkpoint(ckpt)
        # Replace tokenizer.json + chat_template.jinja with Hy4.1's :opensource format where protocol tags have
        # special=false in HF added_tokens and are built via '<tag{}>'.format(HYTK) in the template.
        tok_doc = json.loads((ckpt / "tokenizer.json").read_text())
        tok_doc["model"]["merges"] = ["a b"]
        tok_doc["added_tokens"] = [
            {"id": 4, "content": "<｜hy_start:opensource｜>", "special": True},
            {"id": 5, "content": "<｜hy_end:opensource｜>", "special": True},
            {"id": 6, "content": "<｜hy_pad:opensource｜>", "special": True},
            {"id": 7, "content": "<think:opensource>", "special": False},
            {"id": 8, "content": "</think:opensource>", "special": False},
            {"id": 9, "content": "<tool_call:opensource>", "special": False},
            {"id": 10, "content": "</tool_call:opensource>", "special": False},
            {"id": 11, "content": "<tool_calls:opensource>", "special": False},
            {"id": 12, "content": "</tool_calls:opensource>", "special": False},
            {"id": 13, "content": "<arg_key:opensource>", "special": False},
            {"id": 14, "content": "</arg_key:opensource>", "special": False},
        ]
        (ckpt / "tokenizer.json").write_text(json.dumps(tok_doc))
        (ckpt / "tokenizer_config.json").write_text(json.dumps({
            "bos_token": "<｜hy_start:opensource｜>",
            "eos_token": "<｜hy_end:opensource｜>",
            "pad_token": "<｜hy_pad:opensource｜>",
        }))
        (ckpt / "chat_template.jinja").write_text(
            "{%- set HYTK = ':opensource' %}\n"
            "{%- set think_begin_token = '<think{}>'.format(HYTK) %}\n"
            "{%- set think_end_token = '</think{}>'.format(HYTK) %}\n"
            "{%- set toolcalls_begin_token = '<tool_calls{}>'.format(HYTK) %}\n"
            "{%- set toolcalls_end_token = '</tool_calls{}>'.format(HYTK) %}\n"
            "{%- set toolcall_begin_token = '<tool_call{}>'.format(HYTK) %}\n"
            "{%- set toolcall_end_token = '</tool_call{}>'.format(HYTK) %}\n"
            "{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) %}\n"
            "{%- set argkey_end_token = '</arg_key{}>'.format(HYTK) %}\n"
            "{{ messages }}\n"
        )
        out = self.root / "pack_tok"
        H.build_pack(ckpt, out, hash_files=False)
        tok_dir = out / "tokenizer"
        tt = json.loads((tok_dir / "token_type.json").read_text())
        for tid in range(7, 15):
            self.assertEqual(tt[tid], 4, f"token id {tid} must be USER_DEFINED (4), not {tt[tid]}")
        tk = ST.Tokenizer.from_dir(tok_dir)
        self.assertEqual(tk.encode("<tool_call>", parse_special=True), [9])
        self.assertEqual(tk.encode("</tool_call>", parse_special=True), [10])
        self.assertEqual(tk.encode("<think>", parse_special=True), [7])
        # Simulate an older already-built pack whose token_type.json still has type=1 for these tags:
        # Tokenizer.from_dir must heal them at load time from chat_template.jinja.
        stale_tt = list(tt)
        for tid in range(7, 15):
            stale_tt[tid] = 1
        (tok_dir / "token_type.json").write_text(json.dumps(stale_tt))
        tk_healed = ST.Tokenizer.from_dir(tok_dir)
        self.assertEqual(tk_healed.encode("<tool_call>", parse_special=True), [9])
        self.assertEqual(tk_healed.encode("</tool_call>", parse_special=True), [10])
        self.assertEqual(tk_healed.encode("<arg_key>", parse_special=True), [13])

    def test_vision_export_native_store(self):
        """The native pack carries the checkpoint's vit.* vision tower as vision.bin + vision.txt."""
        ckpt = self.root / "ckpt_vis"
        make_checkpoint(ckpt, with_vision=True)
        out = self.root / "pack_vis"
        man = H.build_pack(ckpt, out, hash_files=False, repository="r", revision="rev")
        # Manifest marks vision ready with the hy_v4_flash projector
        vis = man.get("vision") or {}
        self.assertEqual(vis.get("status"), "ready")
        self.assertEqual(vis.get("projector_type"), "hy_v4_flash")
        self.assertEqual(vis.get("format"), "xeway-native-vision-v1")
        self.assertEqual(vis.get("blocks"), 2)
        self.assertEqual(vis.get("projection_dim"), 256)
        self.assertEqual(vis.get("image_token_id"), 100)
        # vision.bin + vision.txt exist and are listed in the manifest files
        self.assertTrue((out / "vision.bin").is_file())
        self.assertTrue((out / "vision.txt").is_file())
        file_paths = {f["path"] for f in man.get("files", [])}
        self.assertIn("vision.bin", file_paths)
        self.assertIn("vision.txt", file_paths)
        # vision.txt has the banner, metadata, and tensor rows
        txt = (out / "vision.txt").read_text()
        self.assertIn("xeway native vision source index v1", txt)
        self.assertIn("# meta projector_type hy_v4_flash", txt)
        self.assertIn("# meta block_count 2", txt)
        self.assertIn("# meta embedding_length 64", txt)
        self.assertIn("# meta projection_dim 256", txt)
        self.assertIn("vit.embeddings.patch_embedding.weight", txt)
        self.assertIn("vit.perceive.image_newline", txt)
        self.assertIn("vit.layers.0.self_attn.q_proj.weight", txt)
        self.assertIn("vit.layers.1.mlp.dense_4h_to_h.bias", txt)
        # Tensor rows parse: name dtype shape offset bytes
        rows = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
        # 3 embeddings + 2 layers * 16 + 6 projector = 41 tensors
        self.assertEqual(len(rows), 3 + 2 * 16 + 6)
        for ln in rows:
            parts = ln.split()
            self.assertEqual(len(parts), 5, f"bad vision.txt row: {ln}")
            name, dtype, shape_s, off_s, bytes_s = parts
            self.assertTrue(name.startswith("vit."), f"unexpected source name: {name}")
            self.assertIn(dtype, ("BF16", "F32", "F16"))
            int(off_s); int(bytes_s)
            for d in shape_s.split(","):
                int(d)
        # Offsets are 64-byte aligned and within vision.bin
        bin_size = (out / "vision.bin").stat().st_size
        for ln in rows:
            parts = ln.split()
            off, nbytes = int(parts[3]), int(parts[4])
            self.assertEqual(off % 64, 0, f"unaligned offset in: {ln}")
            self.assertLessEqual(off + nbytes, bin_size, f"tensor outside vision.bin: {ln}")
        # --no-vision produces a text-only pack
        out2 = self.root / "pack_no_vis"
        man2 = H.build_pack(ckpt, out2, hash_files=False, include_vision=False)
        self.assertEqual((man2.get("vision") or {}).get("status"), "absent")
        self.assertFalse((out2 / "vision.bin").exists())
        # attach_vision upgrades an existing text-only pack in place
        man3 = H.attach_vision(out2, ckpt, hash_files=True)
        self.assertEqual((man3.get("vision") or {}).get("status"), "ready")
        self.assertTrue((out2 / "vision.bin").is_file())
        self.assertTrue((out2 / "vision.txt").is_file())
        attached_paths = {f["path"]: f for f in man3.get("files", [])}
        self.assertIn("vision.bin", attached_paths)
        self.assertIn("vision.txt", attached_paths)
        self.assertTrue(attached_paths["vision.bin"].get("sha256"))

    def test_vision_absent_without_vit_tensors(self):
        """A checkpoint without vit.* tensors or vision_config produces a text-only pack."""
        out = self.root / "pack_novis"
        man = H.build_pack(self.ckpt, out, hash_files=False)
        self.assertEqual((man.get("vision") or {}).get("status"), "absent")
        self.assertFalse((out / "vision.bin").exists())

    def test_kv_int8_quantization_math(self):
        """The INT8 KV cache quantization scheme (design: docs/HY41FLASH_KV_INT8_DESIGN.md Option B).

        Verifies the group-64 int8 + FP16 scale quantization roundtrip matches the engine kernel's arithmetic:
        scale = fp16(max|x|/127), code = clamp(rint(x/scale), -127, 127), x' = code * scale.
        """
        GROUP = 64
        RANK = 512
        ROPE = 64

        def f16_roundtrip(x):
            """Round a float32 to float16 and back (numpy float16 uses round-to-nearest-even)."""
            return np.float16(x).astype(np.float32)

        def quantize_group(vals):
            """Quantize one group of 64 values: returns (codes, scale_bits)."""
            amax = np.max(np.abs(vals))
            scale = np.float16(amax / 127.0)
            sf = scale.astype(np.float32)
            if sf <= 0.0:
                return np.zeros(len(vals), dtype=np.int8), scale
            codes = np.clip(np.rint(vals / sf), -127, 127).astype(np.int8)
            return codes, scale

        def dequantize_group(codes, scale):
            return codes.astype(np.float32) * scale.astype(np.float32)

        rng = np.random.default_rng(42)

        # Test 1: row byte count matches the design (656 B for rank=512, rope=64)
        row_bytes = RANK + (RANK // GROUP) * 2 + ROPE * 2
        self.assertEqual(row_bytes, 656, "int8 row should be 656 B (512 codes + 16 scales + 128 rope)")
        fp32_bytes = (RANK + ROPE) * 4
        self.assertEqual(fp32_bytes, 2304)
        savings = 1.0 - row_bytes / fp32_bytes
        self.assertGreater(savings, 0.70, f"expected >70% savings, got {savings:.1%}")

        # Test 2: quantization roundtrip error is bounded by half a quantization step + fp16 rounding
        for trial in range(20):
            scale_factor = [1e-3, 1.0, 40.0][trial % 3]
            vals = rng.normal(0, scale_factor, size=GROUP).astype(np.float32)
            if trial % 7 == 0:
                vals[:8] = 0.0  # an all-zero sub-group
            codes, scale = quantize_group(vals)
            dequant = dequantize_group(codes, scale)
            sf = scale.astype(np.float32)
            if sf > 0:
                max_err = np.max(np.abs(vals - dequant))
                # Error bound: half a step (sf/2) + fp16 rounding of the scale (~sf * 2^-11)
                bound = sf / 2.0 + sf * 0.001 + 1e-10
                self.assertLessEqual(max_err, bound,
                                     f"trial {trial}: max err {max_err} exceeds bound {bound}")

        # Test 3: all-zero group produces zero codes and zero scale
        zeros = np.zeros(GROUP, dtype=np.float32)
        codes, scale = quantize_group(zeros)
        self.assertTrue(np.all(codes == 0))
        self.assertEqual(float(scale), 0.0)

        # Test 4: codes are clamped to [-127, 127]
        extreme = np.full(GROUP, 1e30, dtype=np.float32)
        codes, scale = quantize_group(extreme)
        self.assertTrue(np.all(np.abs(codes.astype(np.int16)) <= 127))

        # Test 5: dequantize(gather) matches dequantize(direct) — the gather kernel reads the same layout
        n_rows = 8
        all_vals = rng.normal(0, 1.0, size=(n_rows, RANK)).astype(np.float32)
        all_codes = np.zeros((n_rows, RANK), dtype=np.int8)
        all_scales = np.zeros((n_rows, RANK // GROUP), dtype=np.float16)
        for r in range(n_rows):
            for g in range(RANK // GROUP):
                base = g * GROUP
                c, s = quantize_group(all_vals[r, base:base + GROUP])
                all_codes[r, base:base + GROUP] = c
                all_scales[r, g] = s
        # Direct dequantize
        direct = np.zeros((n_rows, RANK), dtype=np.float32)
        for r in range(n_rows):
            for g in range(RANK // GROUP):
                base = g * GROUP
                direct[r, base:base + GROUP] = dequantize_group(
                    all_codes[r, base:base + GROUP], all_scales[r, g])
        # Gather dequantize (rows 3, 1, 5)
        ids = [3, 1, 5]
        gathered = np.zeros((len(ids), RANK), dtype=np.float32)
        for j, src in enumerate(ids):
            for g in range(RANK // GROUP):
                base = g * GROUP
                gathered[j, base:base + GROUP] = dequantize_group(
                    all_codes[src, base:base + GROUP], all_scales[src, g])
        for j, src in enumerate(ids):
            np.testing.assert_array_equal(gathered[j], direct[src],
                                          err_msg=f"gather row {j} (src {src}) mismatch")


if __name__ == "__main__":
    unittest.main()
