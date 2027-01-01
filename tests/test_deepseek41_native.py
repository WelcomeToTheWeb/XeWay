"""Host-only DeepSeek-V4.1-Flash native pack tests: converter, exact source mappings, derived tiers, streaming.
Run: python3 -m unittest tests/test_deepseek41_native.py"""
from __future__ import annotations

import errno
import json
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
        # derived tiers
        for tier, fmt_name, type_id in (("INT4", "AutoRound4", 0x58530006),
                                        ("INT3", "AutoRound3", 0x58530008),
                                        ("INT2", "AutoRound2", 0x58530009)):
            dout = self.root / f"pack-{tier.lower()}"
            dm = D.build_derived(out, dout, expert_tier=tier, hash_files=False)
            self.assertEqual(dm["experts"]["format"], tier)
            self.assertEqual(dm["experts"]["engine_format"], fmt_name)
            self.assertEqual(dm["experts"]["type_id"], type_id)
            self.assertTrue((dout / "tensors.bin").is_symlink())
            self.assertEqual(dm["experts"]["bytes"], 2 * 2 * dm["experts"]["blob_bytes"])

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


if __name__ == "__main__":
    unittest.main()
