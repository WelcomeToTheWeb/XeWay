"""Host-only DeepSeek-V4.1-Flash native pack tests: converter, exact source mappings, derived tiers, streaming.
Run: python3 -m unittest tests/test_deepseek41_native.py"""
from __future__ import annotations

import errno
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "tools"))
import deepseek41_native as D  # noqa: E402
import strata_tokenizer as ST  # noqa: E402


def write_tokenizer(d: pathlib.Path) -> tuple[int, int]:
    vocab = {"a": 0, "b": 1, "c": 2, "hello": 3}
    added = [{"id": 4, "content": "<s>", "special": True},
             {"id": 5, "content": "</s>", "special": True},
             {"id": 6, "content": "<pad>", "special": True},
             {"id": 7, "content": "<x>", "special": True}]
    pt = {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[0]},
         "behavior": "Isolated", "invert": False},
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[1]},
         "behavior": "Isolated", "invert": False},
        {"type": "Split", "pattern": {"Regex": ST.DEEPSEEK3_PATTERNS[2]},
         "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    ]}
    tj = {"version": "1.0", "added_tokens": added, "normalizer": {"type": "Sequence", "normalizers": []},
          "pre_tokenizer": pt, "decoder": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": vocab, "merges": []}}
    (d / "tokenizer.json").write_text(json.dumps(tj))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>",
         "add_bos_token": False, "add_eos_token": False}))
    (d / "chat_template.jinja").write_text("{{ messages }}")
    tokens, added_ids = D.tokenizer_tokens(d, 8)
    _, cvocab = D.engram_token_map(tokens, added_ids)
    return 8, cvocab


def write_shard(path: pathlib.Path, items: list[tuple[str, str, list[int], bytes]]) -> None:
    header = {}
    data = bytearray()
    for name, dtype, shape, raw in items:
        n = int(np.prod(shape))
        size = n * {"F32": 4, "BF16": 2, "F8_E4M3": 1, "U8": 1, "F8_E8M0": 1}[dtype]
        if len(raw) != size:
            raise ValueError((name, dtype, shape, len(raw), size))
        off = len(data)
        data.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(data)


def make_checkpoint(d: pathlib.Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    vocab, cvocab = write_tokenizer(d)
    N, ff, E, n_layer = 256, 256, 2, 2
    primes = D.engram_primes(1, 3, 2, 100)
    rows = sum(p for per in primes[0] for p in per)
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
        "text_config": {
            "model_type": "deepseek_v41_text", "vocab_size": vocab, "hidden_size": N,
            "moe_intermediate_size": ff, "num_hidden_layers": n_layer,
            "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64, "qk_rope_head_dim": 16,
            "q_lora_rank": 64, "o_lora_rank": 32, "o_groups": 2, "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "rope_theta": 10000.0,
            "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                             "original_max_position_embeddings": 65536},
            "n_routed_experts": E, "n_shared_experts": 1, "num_experts_per_tok": 1,
            "scoring_func": "sqrtsoftplus", "norm_topk_prob": True, "routed_scaling_factor": 1.5,
            "sliding_window": 8, "compress_ratios": [1, 1, 0], "compress_rope_theta": 160000.0,
            "kv_source_layer_ids": [0], "index_source_layer_ids": [0],
            "index_n_heads": 2, "index_head_dim": 128, "index_topk": 4,
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "engram_layer_ids": [1], "engram_num_embeddings": [rows],
            "engram_max_ngram_size": 3, "engram_vocab_size": 100, "engram_n_heads": 2,
            "engram_head_dim": 256, "engram_pad_token_id": 2, "engram_compressed_vocab_size": cvocab,
            "num_nextn_predict_layers": 3, "dspark_block_size": 5, "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [0, 1], "dspark_markov_rank": 256,
            "dspark_n_routed_experts": 2, "dspark_num_experts_per_tok": 1,
        }
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    (d / "LICENSE").write_text("MIT test\n")
    rng = np.random.default_rng(1234)

    def bf16(shape):
        return (rng.normal(0, 0.02, size=shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()

    def f32(shape):
        return rng.normal(0, 0.02, size=shape).astype(np.float32).tobytes()

    def f8(shape):
        return rng.integers(0, 0x7E, size=shape, dtype=np.uint8).tobytes()

    def scales(shape):
        return rng.integers(125, 130, size=shape, dtype=np.uint8).tobytes()

    shards: dict[int, list] = {}

    def add(name, dtype, shape, raw, shard):
        shards.setdefault(shard, []).append((name, dtype, shape, raw))

    add("embed.weight", "BF16", [vocab, N], bf16([vocab, N]), 1)
    add("head.weight", "BF16", [vocab, N], bf16([vocab, N]), 1)
    add("norm.weight", "BF16", [N], bf16([N]), 1)

    def add_layer(l: int, shard: int):
        p = f"layers.{l}."
        add(p + "attn_norm.weight", "BF16", [N], bf16([N]), shard)
        add(p + "ffn_norm.weight", "BF16", [N], bf16([N]), shard)
        hc = 4
        mix = (2 + hc) * hc
        add(p + "hc_attn_fn", "F32", [mix, hc * N], f32([mix, hc * N]), shard)
        add(p + "hc_attn_base", "F32", [mix], f32([mix]), shard)
        add(p + "hc_attn_scale", "F32", [3], f32([3]), shard)
        add(p + "hc_ffn_fn", "F32", [mix, hc * N], f32([mix, hc * N]), shard)
        add(p + "hc_ffn_base", "F32", [mix], f32([mix]), shard)
        add(p + "hc_ffn_scale", "F32", [3], f32([3]), shard)

        def f8_weight(base, out_f, in_f):
            add(p + base + ".weight", "F8_E4M3", [out_f, in_f], f8([out_f, in_f]), shard)
            add(p + base + ".weight_scale", "U8", [out_f, in_f // 32], scales([out_f, in_f // 32]), shard)

        f8_weight("attn.wq_a", 64, N)
        f8_weight("attn.wq_b", 4 * 64, 64)
        f8_weight("attn.wkv", 64, N)
        f8_weight("attn.wo_a", 64, 128)
        f8_weight("attn.wo_b", N, 64)
        add(p + "attn.q_norm.weight", "BF16", [64], bf16([64]), shard)
        add(p + "attn.kv_norm.weight", "BF16", [64], bf16([64]), shard)
        add(p + "attn.attn_sink", "F32", [4], f32([4]), shard)
        if l == 0:
            add(p + "attn.compressor.wkv.weight", "BF16", [64, N], bf16([64, N]), shard)
            add(p + "attn.compressor.wgate.weight", "BF16", [64, N], bf16([64, N]), shard)
            add(p + "attn.compressor.norm.weight", "BF16", [64], bf16([64]), shard)
            add(p + "attn.indexer.wk.weight", "BF16", [128, 64], bf16([128, 64]), shard)
            add(p + "attn.indexer.k_norm.weight", "BF16", [128], bf16([128]), shard)
            f8_weight("attn.indexer.wq_b", 2 * 128, 64)
            add(p + "attn.indexer.weights_proj.weight", "BF16", [2, N], bf16([2, N]), shard)
        add(p + "ffn.gate.weight", "BF16", [E, N], bf16([E, N]), shard)
        add(p + "ffn.gate.bias", "F32", [E], f32([E]), shard)
        add(p + "ffn.gate.bias_vl", "F32", [E], f32([E]), shard)
        f8_weight("ffn.shared_experts.w1", ff, N)
        f8_weight("ffn.shared_experts.w3", ff, N)
        f8_weight("ffn.shared_experts.w2", N, ff)
        if l == 1:
            nh = (3 - 1) * 2
            f8_weight("engram.wkv", N * 5, nh * 256)
            add(p + "engram.q_weight", "BF16", [4, N], bf16([4, N]), shard)
            add(p + "engram.k_weight", "BF16", [4, N], bf16([4, N]), shard)
            add(p + "engram.embed.weight", "F8_E4M3", [rows, 256], f8([rows, 256]), shard)
            add(p + "engram.embed.scale", "F8_E8M0", [rows, 8], scales([rows, 8]), shard)
        for e in range(E):
            for role, out_f, in_f in (("w1", ff, N), ("w3", ff, N), ("w2", N, ff)):
                add(p + f"ffn.experts.{e}.{role}.weight_packed", "U8", [out_f, in_f // 2],
                    rng.integers(0, 256, size=[out_f, in_f // 2], dtype=np.uint8).tobytes(), shard)
                add(p + f"ffn.experts.{e}.{role}.weight_scale", "U8", [out_f, in_f // 32],
                    scales([out_f, in_f // 32]), shard)

    add_layer(0, 1)
    add_layer(1, 2)
    add("vision.patch_embed.proj.weight", "BF16", [4, 8], bf16([4, 8]), 1)
    add("mtp.0.attn_norm.weight", "BF16", [N], bf16([N]), 2)
    index = {}
    for shard, items in shards.items():
        fname = f"model-{shard:05d}-of-00002.safetensors"
        write_shard(d / fname, items)
        for name, *_ in items:
            index[name] = fname
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
    return {"rows": rows, "config": cfg}


class DeepSeek41NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = pathlib.Path(tmp.name)
        self.ckpt = self.root / "ckpt"
        self.info = make_checkpoint(self.ckpt)

    def test_convert_base_exact_and_manifest(self):
        out = self.root / "pack"
        man = D.build_pack(self.ckpt, out, hash_files=False, repository="r", revision="rev")
        self.assertEqual(man["format"], "xeway-native-plain-v1")
        self.assertEqual(man["architecture"], "deepseek41")
        self.assertEqual(man["experts"]["format"], "MXFP4")
        self.assertEqual(man["ple"]["format"], "MXFP8Rows")
        self.assertEqual(man["ple"]["rows"], self.info["rows"])
        recs = {}
        for line in (out / "tensors.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                n, t, sh, off, nb = line.split()
                recs[n] = (t, [int(x) for x in sh.split(",")], int(off), int(nb))
        self.assertIn("blk.0.attn_q_b.weight", recs)
        self.assertEqual(recs["token_embd.weight"][1][0], 256)
        self.assertEqual(recs["blk.1.engram_gate.weight"][1], [256, 4])
        self.assertEqual(recs["per_layer_token_embd.weight"][0], "MXFP8Rows")
        # PLE bytes are the source tables regrouped losslessly (scale + 32 codes per 32 values)
        off, nb = recs["per_layer_token_embd.weight"][2:]
        got = np.asarray(np.memmap(out / "tensors.bin", dtype=np.uint8, mode="r", offset=off,
                                   shape=nb)).reshape(self.info["rows"], 8, 33)
        sh = self.ckpt / "model-00002-of-00002.safetensors"
        with sh.open("rb") as f:
            raw = f.read()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        base = 8 + n
        mm = np.memmap(sh, dtype=np.uint8, mode="r")
        wa, wb = hdr["layers.1.engram.embed.weight"]["data_offsets"]
        sa, sb = hdr["layers.1.engram.embed.scale"]["data_offsets"]
        codes = np.asarray(mm[base + wa:base + wb]).reshape(self.info["rows"], 8, 32)
        sc = np.asarray(mm[base + sa:base + sb]).reshape(self.info["rows"], 8)
        want = np.empty((self.info["rows"], 8, 33), dtype=np.uint8)
        want[:, :, 0] = sc
        want[:, :, 1:] = codes
        self.assertTrue(np.array_equal(got, want))
        # experts.bin blob is the exact regroup of source MXFP4 packed/scales
        blob = np.asarray(np.memmap(out / "experts.bin", dtype=np.uint8, mode="r",
                                    shape=(man["experts"]["blob_bytes"],)))
        src = self.ckpt / "model-00001-of-00002.safetensors"
        with src.open("rb") as f:
            raw = f.read()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        base = 8 + n
        mm = np.memmap(src, dtype=np.uint8, mode="r")
        parts = []
        for wk in ("w1", "w3", "w2"):
            wp = f"layers.0.ffn.experts.0.{wk}.weight_packed"
            ws = f"layers.0.ffn.experts.0.{wk}.weight_scale"
            a, b = hdr[wp]["data_offsets"]
            sa, sb = hdr[ws]["data_offsets"]
            rows, half = hdr[wp]["shape"]
            cols = half * 2
            packed = np.asarray(mm[base + a:base + b]).reshape(rows, half)
            scale = np.asarray(mm[base + sa:base + sb]).reshape(rows, cols // 32)
            parts.append(D.N.mxfp4_packed_to_blocks(packed, scale).tobytes())
        self.assertEqual(blob.tobytes(), b"".join(parts))
        # derived tiers: INT4 stays uniform (CLI legacy compat), INT3/INT2 are mixed-precision
        dout4 = self.root / "pack-int4"
        dm4 = D.build_derived(out, dout4, expert_tier="INT4", hash_files=False)
        self.assertEqual(dm4["experts"]["format"], "INT4")
        self.assertEqual(dm4["experts"]["engine_format"], "AutoRound4")
        self.assertEqual(dm4["experts"]["type_id"], 0x58530006)
        self.assertTrue((dout4 / "tensors.bin").is_symlink())
        self.assertEqual(dm4["experts"]["bytes"], 2 * 2 * dm4["experts"]["blob_bytes"])

        base_exp = (out / "experts.bin").read_bytes()
        base_blob = man["experts"]["blob_bytes"]
        base_gu = 256 * D._row_bytes("MXFP4", 256) * 2
        for tier, fmt_name, type_id, down_fmt in (
                ("INT3", "AutoRound3", 0x58530008, "Mxfp4"),
                ("INT2", "AutoRound2", 0x58530009, "AutoRound3")):
            dout = self.root / f"pack-{tier.lower()}"
            dm = D.build_derived(out, dout, expert_tier=tier, hash_files=False)
            self.assertEqual(dm["experts"]["format"], tier)
            self.assertEqual(dm["experts"]["engine_format"], "mixed")
            self.assertEqual(dm["experts"]["primary_format"], fmt_name)
            self.assertEqual(dm["experts"]["type_id"], type_id)
            self.assertIn(fmt_name, dm["experts"]["formats"])
            self.assertIn(down_fmt, dm["experts"]["formats"])
            self.assertEqual(dm["derived_from"]["experts_format"], "MXFP4")
            self.assertTrue((dout / "tensors.bin").is_symlink())
            self.assertEqual(dm["experts"]["bytes"], (dout / "experts.bin").stat().st_size)
            if tier == "INT3":
                # Protected down_proj on critical layers 0 and 1 must be byte-exact to base MXFP4
                d_exp = (dout / "experts.bin").read_bytes()
                int3_gu = 256 * D._row_bytes("INT3", 256) * 2
                int3_blob = dm["experts"]["blob_bytes"]
                for l in range(2):
                    for e in range(2):
                        b_off = (l * 2 + e) * base_blob
                        d_off = (l * 2 + e) * int3_blob
                        self.assertEqual(d_exp[d_off + int3_gu:d_off + int3_blob],
                                         base_exp[b_off + base_gu:b_off + base_blob])

    def test_mixed_precision_boundary_and_critical_protection(self):
        # Full 40-layer DeepSeek-V4.1 geometry role counts and exact Playbook byte totals
        moe40 = list(range(40))
        crit40 = {1, 2, 8, 14, 20, 24, 28, 32, 36, 37, 38, 39}
        for tier, want_bytes, want_roles in (
            ("MXFP4", 288777830400, {"Mxfp4": 120}),
            ("INT3", 232720957440, {"Mxfp4": 21, "AutoRound3": 99}),
            ("INT2", 164773232640, {"AutoRound3": 21, "AutoRound2": 99}),
        ):
            specs, stats, total = D._plan_layer_specs(tier, 40, 384, 5120, 2304, crit40)
            self.assertEqual(total, want_bytes)
            self.assertEqual({k: v["roles"] for k, v in stats.items()}, want_roles)
            if tier == "INT3":
                for b in (0, 1, 38, 39):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("MXFP4", "MXFP4"))
                for b in (2, 8, 14, 20, 24, 28, 32, 36, 37):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("INT3", "MXFP4"))
                for b in (3, 15, 25, 35):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("INT3", "INT3"))
            elif tier == "INT2":
                for b in (0, 1, 38, 39):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("INT3", "INT3"))
                for b in (2, 8, 14, 20, 24, 28, 32, 36, 37):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("INT2", "INT3"))
                for b in (3, 15, 25, 35):
                    self.assertEqual((specs[b]["gu_tier"], specs[b]["d_tier"]), ("INT2", "INT2"))
        # Verify mixed-layer layout offsets on 8-layer pack via synthetic base pack
        base = self.root / "base8"
        base.mkdir()
        meta_lines = [
            "general.architecture string deepseek41",
            "deepseek41.block_count u32 8",
            "deepseek41.attention.kv_source_layers array_u32 2",
            "deepseek41.attention.indexer.source_layers array_u32 2,4",
            "deepseek41.ple.layers array_u32 1",
            "deepseek41.dspark.target_layers array_u32 6,7",
        ]
        (base / "model.meta").write_text("\n".join(meta_lines) + "\n")
        (base / "tensors.txt").write_text("# index\n")
        (base / "tensors.bin").write_bytes(b"T" * 64)
        (base / "tokenizer").mkdir()
        (base / "tokenizer/tokenizer.json").write_text("{}")
        N, ff, E = 256, 256, 2
        blob4 = ff * D._row_bytes("MXFP4", N) * 2 + N * D._row_bytes("MXFP4", ff)
        rng = np.random.default_rng(7)
        blocks = rng.integers(0, 256, size=(8 * E * (blob4 // 136), 136), dtype=np.uint8)
        blocks[:, :8] = rng.integers(124, 130, size=(blocks.shape[0], 8), dtype=np.uint8)
        exp_raw = blocks.tobytes()
        (base / "experts.bin").write_bytes(exp_raw)
        (base / "xeway_model.json").write_text(json.dumps({
            "format": "xeway-native-plain-v1", "architecture": "deepseek41",
            "geometry": {"num_hidden_layers": 8, "n_routed_experts": E, "hidden_size": N,
                         "moe_intermediate_size": ff, "vocab_size": 8},
            "dense": {"pool_bytes": 64, "tensors": 1},
            "tensor_store": {"bytes": 64, "tensors": 1},
            "experts": {"format": "MXFP4", "layers": 8, "experts_per_layer": E,
                        "bytes": len(exp_raw), "blob_bytes": blob4},
            "ple": {"rows": 0, "bytes": 0, "format": "MXFP8Rows"},
            "files": [{"path": "tensors.bin", "bytes": 64}],
        }))
        out3 = self.root / "derived8-int3"
        m3 = D.build_derived(base, out3, expert_tier="INT3", hash_files=False)
        self.assertEqual(m3["experts"]["engine_format"], "mixed")
        self.assertGreater(m3["experts"]["blob_bytes"], m3["experts"]["min_blob_bytes"])
        lay_lines = [l for l in (out3 / "native_experts.txt").read_text().splitlines() if l and not l.startswith("#")]
        self.assertEqual(len(lay_lines), 8)
        d3 = (out3 / "experts.bin").read_bytes()
        off_check = 0
        for line in lay_lines:
            l_i, gu_t, d_t, off_i, bl_i = [int(x) for x in line.split()]
            self.assertEqual(off_i, off_check)
            off_check += E * bl_i
            if l_i in (0, 1, 6, 7):
                # Boundary layers copied verbatim from base MXFP4
                self.assertEqual((gu_t, d_t), (0x58530005, 0x58530005))
                self.assertEqual(d3[off_i:off_i + E * bl_i], exp_raw[l_i * E * blob4:(l_i + 1) * E * blob4])
            elif l_i in (2, 4):
                self.assertEqual((gu_t, d_t), (0x58530008, 0x58530005))
            else:
                self.assertEqual((gu_t, d_t), (0x58530008, 0x58530008))
        self.assertEqual(off_check, len(d3))

    def test_embed_format_q8_0_option(self):
        out = self.root / "pack-q8-embed"
        man = D.build_pack(self.ckpt, out, hash_files=False, embed_format="Q8_0")
        recs = {line.split()[0]: line.split() for line in (out / "tensors.txt").read_text().splitlines()
                if line and not line.startswith("#")}
        self.assertEqual(recs["token_embd.weight"][1], "Q8_0")
        self.assertEqual(int(recs["token_embd.weight"][4]), 8 * (256 // 32) * 34)
        self.assertIn("embedding Q8_0", man["quantization"]["dense"])

    def test_derived_pack_copies_shared_files_when_symlinks_are_unsupported(self):
        self.info = make_checkpoint(self.ckpt)
        base = self.root / "base-pack"
        bm = D.build_pack(self.ckpt, base, hash_files=True)
        dout = self.root / "derived-nosymlink"
        with mock.patch.object(D.os, "symlink", side_effect=OSError(errno.EOPNOTSUPP, "no symlinks")):
            dm = D.build_derived(base, dout, expert_tier="INT2", hash_files=True)
        self.assertFalse((dout / "tensors.bin").is_symlink())
        self.assertTrue((dout / "tensors.bin").is_file())
        base_sha = {f["path"]: f.get("sha256") for f in bm["files"]}
        derived_sha = {f["path"]: f.get("sha256") for f in dm["files"]}
        for name in ("tensors.bin", "tensors.txt", "model.meta"):
            self.assertEqual(derived_sha[name], base_sha[name])

    def test_streaming_shards_deleted(self):
        copy = self.root / "stream-ckpt"
        shutil.copytree(self.ckpt, copy)
        out = self.root / "stream-pack"
        man = D.build_pack(copy, out, hash_files=False, stream_shards=True, delete_shards=True)
        self.assertEqual(man["experts"]["format"], "MXFP4")
        self.assertEqual(list(copy.glob("*.safetensors")), [])
        self.assertTrue((copy / "model.safetensors.index.json").is_file())

    def test_engram_constants_match_config(self):
        tokens, added = D.tokenizer_tokens(self.ckpt, 8)
        _, cv = D.engram_token_map(tokens, added)
        self.assertEqual(cv, self.info["config"]["text_config"]["engram_compressed_vocab_size"])
        rng = np.random.default_rng(3)
        packed = rng.integers(0, 256, size=(2, 384), dtype=np.uint8)
        scales = rng.integers(124, 131, size=(2, 24), dtype=np.uint8)
        want = D._mxfp4_decode(packed, scales)
        got = D.mxfp4_blocks_to_f32(D.N.mxfp4_packed_to_blocks(packed, scales), 2, 768)
        self.assertTrue(np.array_equal(want, got))

    def test_attach_vision_and_preserve_on_derived(self):
        vckpt = self.root / "vckpt"
        vckpt.mkdir()
        N = 256
        rng = np.random.default_rng(9)
        bf16 = lambda sh: (rng.normal(0, 0.02, size=sh).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        f32 = lambda sh: rng.normal(0, 0.02, size=sh).astype(np.float32).tobytes()
        cfg = {
            "text_config": {"hidden_size": N, "num_hidden_layers": 2},
            "vision_config": {
                "vision_n_layers": 1, "vision_dim": 64, "vision_n_heads": 4, "vision_inter_dim": 128,
                "vision_patch_size": 14, "vision_downsample_ratio": 3, "vision_max_n_token": 1024,
                "vision_min_pixels": 295936, "vision_rope_theta": 10000.0, "image_token_id": 129264,
            },
        }
        (vckpt / "config.json").write_text(json.dumps(cfg))
        items = [
            ("vision.patch_embed.proj.weight", "BF16", [64, 588], bf16([64, 588])),
            ("vision.patch_embed.proj.bias", "BF16", [64], bf16([64])),
            ("vision.blocks.0.norm1.weight", "BF16", [64], bf16([64])),
            ("vision.blocks.0.attn.wqkv.weight", "BF16", [192, 64], bf16([192, 64])),
            ("vision.blocks.0.attn.wqkv.bias", "BF16", [192], bf16([192])),
            ("vision.blocks.0.attn.wo.weight", "BF16", [64, 64], bf16([64, 64])),
            ("vision.blocks.0.attn.wo.bias", "BF16", [64], bf16([64])),
            ("vision.blocks.0.norm2.weight", "BF16", [64], bf16([64])),
            ("vision.blocks.0.mlp.w1.weight", "BF16", [256, 64], bf16([256, 64])),
            ("vision.blocks.0.mlp.w2.weight", "BF16", [64, 128], bf16([64, 128])),
            ("vision.norm.weight", "BF16", [64], bf16([64])),
            ("aligner.w1.weight", "BF16", [N, 64 * 9], bf16([N, 64 * 9])),
            ("aligner.w1.bias", "BF16", [N], bf16([N])),
            ("aligner.w2.weight", "BF16", [N, N], bf16([N, N])),
            ("aligner.w2.bias", "BF16", [N], bf16([N])),
            ("image_start", "BF16", [N], bf16([N])),
            ("image_end", "BF16", [N], bf16([N])),
            ("image_newline", "BF16", [N], bf16([N])),
            ("layers.0.ffn.gate.bias_vl", "F32", [2], f32([2])),
            ("layers.1.ffn.gate.bias_vl", "F32", [2], f32([2])),
        ]
        write_shard(vckpt / "model-00001-of-00001.safetensors", items)
        (vckpt / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k, *_ in items}
        }))
        out = self.root / "pack-vis"
        D.build_pack(self.ckpt, out, hash_files=False)
        man = D.attach_vision(out, model_dir=vckpt, hash_files=True)
        self.assertEqual(man["vision"]["status"], "ready")
        self.assertEqual(man["vision"]["projector_type"], "deepseek4v")
        self.assertEqual(man["vision"]["vl_bias_layers"], 2)
        self.assertEqual(man["vision"]["tensors"], 18)
        vtxt = (out / "vision.txt").read_text(encoding="utf-8")
        self.assertIn("# meta projector_type deepseek4v", vtxt)
        self.assertIn("layers.0.ffn.gate.bias_vl F32 2 ", vtxt)
        # Derived INT3 pack preserves vision.bin, vision.txt, and manifest vision metadata
        out3 = self.root / "pack-vis-int3"
        dm = D.build_derived(out, out3, expert_tier="INT3", hash_files=True)
        self.assertEqual(dm["vision"]["status"], "ready")
        self.assertEqual(dm["vision"]["projector_type"], "deepseek4v")
        self.assertTrue((out3 / "vision.bin").exists())
        self.assertTrue((out3 / "vision.txt").exists())
        self.assertIn("vision.bin", {f["path"] for f in dm["files"]})

    def test_attach_dspark_and_preserve_on_derived(self):
        dckpt = self.root / "dckpt"
        dckpt.mkdir()
        N, ff, E_d, vocab = 256, 256, 2, 8
        rng = np.random.default_rng(19)
        bf16 = lambda sh: (rng.normal(0, 0.02, size=sh).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        f32 = lambda sh: rng.normal(0, 0.02, size=sh).astype(np.float32).tobytes()
        f8 = lambda sh: rng.integers(0, 0x7E, size=sh, dtype=np.uint8).tobytes()
        sc = lambda sh: rng.integers(125, 130, size=sh, dtype=np.uint8).tobytes()
        cfg = json.loads((self.ckpt / "config.json").read_text(encoding="utf-8"))
        cfg["text_config"].update({
            "num_nextn_predict_layers": 2, "dspark_block_size": 3, "dspark_noise_token_id": 2,
            "dspark_target_layer_ids": [0, 1], "dspark_markov_rank": 32,
            "dspark_n_routed_experts": E_d, "dspark_num_experts_per_tok": 1,
        })
        (dckpt / "config.json").write_text(json.dumps(cfg))
        items = [
            ("mtp.0.main_proj.weight", "F8_E4M3", [N, 2 * N], f8([N, 2 * N])),
            ("mtp.0.main_proj.weight_scale", "U8", [N, (2 * N) // 32], sc([N, (2 * N) // 32])),
            ("mtp.0.main_norm.weight", "BF16", [N], bf16([N])),
        ]
        hc = 4
        mix = (2 + hc) * hc
        for m in range(2):
            p = f"mtp.{m}."
            items += [
                (p + "attn_norm.weight", "BF16", [N], bf16([N])),
                (p + "ffn_norm.weight", "BF16", [N], bf16([N])),
                (p + "hc_attn_fn", "F32", [mix, hc * N], f32([mix, hc * N])),
                (p + "hc_attn_base", "F32", [mix], f32([mix])),
                (p + "hc_attn_scale", "F32", [3], f32([3])),
                (p + "hc_ffn_fn", "F32", [mix, hc * N], f32([mix, hc * N])),
                (p + "hc_ffn_base", "F32", [mix], f32([mix])),
                (p + "hc_ffn_scale", "F32", [3], f32([3])),
                (p + "attn.wq_a.weight", "F8_E4M3", [64, N], f8([64, N])),
                (p + "attn.wq_a.weight_scale", "U8", [64, N // 32], sc([64, N // 32])),
                (p + "attn.wq_b.weight", "F8_E4M3", [256, 64], f8([256, 64])),
                (p + "attn.wq_b.weight_scale", "U8", [256, 2], sc([256, 2])),
                (p + "attn.wkv.weight", "F8_E4M3", [64, N], f8([64, N])),
                (p + "attn.wkv.weight_scale", "U8", [64, N // 32], sc([64, N // 32])),
                (p + "attn.wo_a.weight", "F8_E4M3", [64, 128], f8([64, 128])),
                (p + "attn.wo_a.weight_scale", "U8", [64, 4], sc([64, 4])),
                (p + "attn.wo_b.weight", "F8_E4M3", [N, 64], f8([N, 64])),
                (p + "attn.wo_b.weight_scale", "U8", [N, 2], sc([N, 2])),
                (p + "attn.q_norm.weight", "BF16", [64], bf16([64])),
                (p + "attn.kv_norm.weight", "BF16", [64], bf16([64])),
                (p + "attn.attn_sink", "F32", [4], f32([4])),
                (p + "ffn.gate.weight", "BF16", [E_d, N], bf16([E_d, N])),
                (p + "ffn.gate.bias", "F32", [E_d], f32([E_d])),
                (p + "ffn.shared_experts.w1.weight", "F8_E4M3", [ff, N], f8([ff, N])),
                (p + "ffn.shared_experts.w1.weight_scale", "U8", [ff, N // 32], sc([ff, N // 32])),
                (p + "ffn.shared_experts.w3.weight", "F8_E4M3", [ff, N], f8([ff, N])),
                (p + "ffn.shared_experts.w3.weight_scale", "U8", [ff, N // 32], sc([ff, N // 32])),
                (p + "ffn.shared_experts.w2.weight", "F8_E4M3", [N, ff], f8([N, ff])),
                (p + "ffn.shared_experts.w2.weight_scale", "U8", [N, ff // 32], sc([N, ff // 32])),
            ]
            for e in range(E_d):
                for role, r_o, c_i in (("w1", ff, N), ("w3", ff, N), ("w2", N, ff)):
                    items.append((p + f"ffn.experts.{e}.{role}.weight_packed", "U8", [r_o, c_i // 2],
                                  rng.integers(0, 256, size=[r_o, c_i // 2], dtype=np.uint8).tobytes()))
                    items.append((p + f"ffn.experts.{e}.{role}.weight_scale", "U8", [r_o, c_i // 32],
                                  sc([r_o, c_i // 32])))
        items += [
            ("mtp.1.norm.weight", "BF16", [N], bf16([N])),
            ("mtp.1.markov_head.embed.weight", "BF16", [vocab, 32], bf16([vocab, 32])),
            ("mtp.1.markov_head.head.weight", "BF16", [vocab, 32], bf16([vocab, 32])),
            ("mtp.1.confidence_head.proj.weight", "BF16", [1, N + 32], bf16([1, N + 32])),
        ]
        write_shard(dckpt / "model-00001-of-00001.safetensors", items)
        (dckpt / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k, *_ in items}
        }))
        out = self.root / "pack-ds"
        D.build_pack(self.ckpt, out, hash_files=False)
        man = D.attach_dspark(out, model_dir=dckpt, hash_files=True)
        self.assertEqual(man["dspark"]["status"], "ready")
        self.assertEqual(man["dspark"]["format"], "xeway-dspark-native-v1")
        self.assertEqual(man["dspark"]["layers"], 2)
        self.assertEqual(man["dspark"]["experts_format"], "MXFP4")
        self.assertTrue((out / "dspark" / "config.txt").is_file())
        self.assertTrue((out / "dspark" / "experts.bin").is_file())
        # Derived INT2 pack preserves protected lossless MXFP4 dspark/ sidecar
        out2 = self.root / "pack-ds-int2"
        dm = D.build_derived(out, out2, expert_tier="INT2", hash_files=True)
        self.assertEqual(dm["dspark"]["status"], "ready")
        self.assertEqual(dm["dspark"]["experts_format"], "MXFP4")
        self.assertTrue((out2 / "dspark" / "experts.bin").exists())
        self.assertIn("dspark/experts.bin", {f["path"] for f in dm["files"]})

    def test_fast_c_derive_matches_numpy_fallback(self):
        base = self.root / "pack-base-parity"
        D.build_pack(self.ckpt, base, hash_files=False)
        for tier in ("INT3", "INT2"):
            prev_env = os.environ.get("DS41_NO_FAST_C")
            try:
                D._FAST_QUANT_LIB = False
                os.environ.pop("DS41_NO_FAST_C", None)
                out_c = self.root / f"pack-parity-{tier}-c"
                D.build_derived(base, out_c, expert_tier=tier, hash_files=False)
                D._FAST_QUANT_LIB = False
                os.environ["DS41_NO_FAST_C"] = "1"
                out_py = self.root / f"pack-parity-{tier}-py"
                D.build_derived(base, out_py, expert_tier=tier, hash_files=False)
            finally:
                D._FAST_QUANT_LIB = False
                if prev_env is None:
                    os.environ.pop("DS41_NO_FAST_C", None)
                else:
                    os.environ["DS41_NO_FAST_C"] = prev_env
            bc = (out_c / "experts.bin").read_bytes()
            bp = (out_py / "experts.bin").read_bytes()
            self.assertEqual(len(bc), len(bp))
            self.assertEqual((out_c / "native_experts.txt").read_text(encoding="utf-8"),
                             (out_py / "native_experts.txt").read_text(encoding="utf-8"))
            diff_bytes = sum(1 for a, b in zip(bc, bp) if a != b)
            # Allow rare 1-ULP MSE-tie differences across thousands of 128-element groups
            self.assertLess(diff_bytes, max(64, len(bc) // 2000), f"{tier} C vs NumPy diverged: {diff_bytes}/{len(bc)}")


if __name__ == "__main__":
    unittest.main()
