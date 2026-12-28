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


def make_checkpoint(d: pathlib.Path, *, with_dfly: bool = False) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    vocab, hidden, ff, latent, E = 16, 256, 256, 256, 2
    n_layer = 2
    cfg = {
        "model_type": "hy_v4_flash", "vocab_size": vocab,
        "text_config": {
            "model_type": "hy_v4_flash", "hidden_size": hidden, "num_hidden_layers": n_layer,
            "intermediate_size": 512, "moe_intermediate_size": ff, "routed_expert_hidden_size": latent,
            "n_routed_experts": E, "num_experts_per_tok": 1, "n_shared_experts": 1,
            "first_k_dense_replace": 1, "num_attention_heads": 2, "swa_num_attention_heads": 4,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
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
            "engram_n_head_per_ngram": 2, "engram_max_ngram_size": 3,
            "engram_n_embed_per_ngram": 16, "engram_head_dim": 8,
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
        heads = 4 if l == 1 else 2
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
        if l == 0:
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
                add(e + f"key_projs.{c}.weight", "BF16", [hidden, 32], bf16([hidden, 32]))
                add(e + f"key_projs.{c}.bias", "BF16", [hidden], bf16([hidden]))
                add(e + f"lookup_per_head_norms.{c}.weight", "BF16", [8], bf16([8]))
                add(e + f"unified_per_hc_scales.{c}", "BF16", [hidden], bf16([hidden]))
                add(e + f"norm_key.{c}.weight", "BF16", [hidden], bf16([hidden]))
                add(e + f"norm_query.{c}.weight", "BF16", [hidden], bf16([hidden]))
            add(e + "value_proj.weight", "BF16", [hidden, 32], bf16([hidden, 32]))
            add(e + "value_proj.bias", "BF16", [hidden], bf16([hidden]))
            add(e + "unified_pre_gamma", "BF16", [hidden], bf16([hidden]))
            add(e + "lookup_table", "I32", [8], np.arange(8, dtype="<i4").tobytes())
            add(e + "multi_head_embedding.embedding.weight", "BF16", [rows, 8], bf16([rows, 8]))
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
        self.assertEqual(recs["token_embd.weight"][1], [256, 16])
        self.assertEqual(recs["output.weight"][1], [256, 16])
        self.assertIn("blk.1.engram_lookup_norm.weight", recs)
        self.assertEqual(recs["per_layer_token_embd.weight"][0], "BF16")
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


if __name__ == "__main__":
    unittest.main()
