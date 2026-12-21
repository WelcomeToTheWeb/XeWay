# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""tools/dflash2_pack.py --from-gguf: the GGUF reader's dequantization, the tensor name mapping, the cfg lines
(the taps lowered from layer inputs to completed outputs, the mask token), and the pack index agreement.

    python -m unittest tools.test_dflash2_gguf
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dflash2_pack as pk  # noqa: E402
import gguf_reader as gr  # noqa: E402

# A tiny synthetic DFlash GGUF: hidden 512 (the smallest the loader takes), 2 layers, vocab 1024.
H, L, NH, NKV, HD, INTER, RANK, VOCAB = 512, 2, 32, 8, 128, 1024, 256, 1024
TAPS_INPUT = [2, 5]          # GGUF target_layers (layer inputs)
TAPS_PACK = [1, 4]           # the pack's taps (completed-output indexes)
MASK_TOKEN = 1000
WINDOW = 2048


def fp16_bits(f):
    """float32 -> fp16 bits (round to nearest even), for writing Q4_K super-scales."""
    u = np.float32(f).view(np.uint32)
    sign = (u >> 16) & 0x8000
    exp = (u >> 23) & 0xFF
    man = u & 0x7FFFFF
    if exp == 0xFF:
        return np.uint16(sign | 0x7C00 | (0x200 if man else 0))
    e = int(exp) - 127 + 15
    if e >= 31:
        return np.uint16(sign | 0x7C00)
    if e <= 0:
        return np.uint16(sign)
    m = man >> 13
    r = man & 0x1FFF
    if r > 0x1000 or (r == 0x1000 and (m & 1)):
        m += 1
        if m == 0x400:
            m = 0
            e += 1
    return np.uint16(sign | (e << 10) | m)


def fp16f(bits):
    """fp16 bits -> float32."""
    u = int(bits)
    sign = (u & 0x8000) << 16
    exp = (u >> 10) & 0x1F
    man = u & 0x3FF
    if exp == 0:
        bits32 = sign | (man << 13)
    elif exp == 31:
        bits32 = sign | 0x7F800000 | (man << 13)
    else:
        bits32 = sign | ((exp - 15 + 127) << 23) | (man << 13)
    return np.uint32(bits32).view(np.float32)


def make_q4_k_block(rng):
    """One synthetic Q4_K block (144 bytes -> 256 float32 values) and its reference dequantization."""
    d = np.float32(rng.uniform(0.01, 0.1))
    dmin = np.float32(rng.uniform(0.001, 0.01))
    sc6 = rng.integers(1, 64, size=8, dtype=np.uint8)    # 6-bit scales
    mn6 = rng.integers(1, 64, size=8, dtype=np.uint8)    # 6-bit mins
    quants = rng.integers(0, 16, size=256, dtype=np.uint8)

    # Pack the 12 scale bytes (inverse of get_scale_min_k4):
    #   q[0..3]  low 6 bits = sc[0..3],  high 2 bits = sc[4..7] bits 4-5
    #   q[4..7]  low 6 bits = mn[0..3],  high 2 bits = mn[4..7] bits 4-5
    #   q[8..11] low 4 bits = sc[4..7] bits 0-3,  high 4 bits = mn[4..7] bits 0-3
    scales = np.zeros(12, dtype=np.uint8)
    for j in range(4):
        scales[j] = (sc6[j] & 0x3F) | ((sc6[j + 4] & 0x30) << 2)
        scales[j + 4] = (mn6[j] & 0x3F) | ((mn6[j + 4] & 0x30) << 2)
        scales[j + 8] = (sc6[j + 4] & 0x0F) | ((mn6[j + 4] & 0x0F) << 4)

    # pack the 128 quant bytes: value i in the low nibble of byte i%32 of group i//64,
    # value i+32 in the high nibble (per dequantize_row_q4_K)
    qs = np.zeros(128, dtype=np.uint8)
    for g in range(4):
        for lane in range(32):
            lo = quants[g * 64 + lane]
            hi = quants[g * 64 + 32 + lane]
            qs[g * 32 + lane] = lo | (hi << 4)

    block = np.zeros(144, dtype=np.uint8)
    block[0:2] = np.array([fp16_bits(d)], dtype=np.uint16).view(np.uint8)
    block[2:4] = np.array([fp16_bits(dmin)], dtype=np.uint16).view(np.uint8)
    block[4:16] = scales
    block[16:144] = qs

    # reference dequantization (straight from the C code)
    df = float(fp16f(struct.unpack("<H", block[0:2].tobytes())[0]))
    dminf = float(fp16f(struct.unpack("<H", block[2:4].tobytes())[0]))
    ref = np.empty(256, dtype=np.float32)
    q_ptr = 16
    is_ = 0
    for j in range(0, 256, 64):
        # get_scale_min_k4(is), get_scale_min_k4(is+1)
        def gsm(k):
            if k < 4:
                return scales[k] & 63, scales[k + 4] & 63
            return ((scales[k + 4] & 0xF) | ((scales[k - 4] >> 6) << 4),
                    (scales[k + 4] >> 4) | ((scales[k] >> 6) << 4))
        sc0, m0 = gsm(is_)
        sc1, m1 = gsm(is_ + 1)
        d1, m1f = df * sc0, dminf * m0
        d2, m2f = df * sc1, dminf * m1
        for lane in range(32):
            ref[j + lane] = d1 * (block[q_ptr + lane] & 0xF) - m1f
        for lane in range(32):
            ref[j + 32 + lane] = d2 * (block[q_ptr + lane] >> 4) - m2f
        q_ptr += 32
        is_ += 2
    return block, ref


def write_synthetic_gguf(path):
    """Write a minimal DFlash-architecture GGUF v3 file with synthetic tensors."""
    rng = np.random.default_rng(42)
    metadata = {
        "general.architecture": "dflash",
        "general.name": "synthetic-dflash-test",
        "dflash.block_count": L,
        "dflash.embedding_length": H,
        "dflash.feed_forward_length": INTER,
        "dflash.attention.head_count": NH,
        "dflash.attention.head_count_kv": NKV,
        "dflash.attention.key_length": HD,
        "dflash.attention.value_length": HD,
        "dflash.attention.layer_norm_rms_epsilon": 1e-5,
        "dflash.attention.sliding_window": WINDOW,
        "dflash.rope.freq_base": 500000.0,
        "dflash.block_size": 16,
        "dflash.conv_kernel_size": 2,
        "dflash.conv_group_size": 16,
        "dflash.selector_rank": RANK,
        "dflash.selector_top_k": 16,
        "dflash.target_layers": TAPS_INPUT,
        # the real artifact carries the mask token under tokenizer.ggml.*, not dflash.*
        "tokenizer.ggml.mask_token_id": MASK_TOKEN,
    }
    tensors = []       # (name, dims (GGUF order), type_id, data bytes)
    refs = {}          # name -> reference float32 array (numpy [out, in] order)

    def add_f32(name, dims, arr):
        tensors.append((name, dims, 0, np.ascontiguousarray(arr, np.float32).tobytes()))
        refs[name] = arr

    def add_bf16(name, dims, arr):
        bits = (np.ascontiguousarray(arr, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        tensors.append((name, dims, 30, bits.tobytes()))
        refs[name] = (bits.astype(np.uint32) << 16).view(np.float32).reshape(arr.shape)

    def add_q4k(name, dims, n_elems):
        n_blocks = n_elems // 256
        blocks = np.zeros((n_blocks, 144), dtype=np.uint8)
        ref = np.empty(n_elems, dtype=np.float32)
        for i in range(n_blocks):
            b, r = make_q4_k_block(rng)
            blocks[i] = b
            ref[i * 256:(i + 1) * 256] = r
        tensors.append((name, dims, 12, blocks.tobytes()))
        refs[name] = ref.reshape(gr.numpy_shape(dims))

    # top-level
    add_q4k("fc.weight", [len(TAPS_INPUT) * H, H], H * len(TAPS_INPUT) * H)
    add_f32("enc.output_norm.weight", [H], rng.standard_normal(H).astype(np.float32))
    add_f32("output_norm.weight", [H], rng.standard_normal(H).astype(np.float32))
    add_bf16("selector_hidden.weight", [H, RANK], rng.standard_normal((RANK, H)).astype(np.float32) * 0.1)
    add_bf16("selector_predecessor.weight", [RANK, VOCAB],
             rng.standard_normal((VOCAB, RANK)).astype(np.float32) * 0.1)
    add_bf16("selector_successor.weight", [RANK, VOCAB],
             rng.standard_normal((VOCAB, RANK)).astype(np.float32) * 0.1)

    # per-layer
    for ly in range(L):
        p = "blk.%d." % ly
        add_f32(p + "attn_norm.weight", [H], rng.standard_normal(H).astype(np.float32))
        add_f32(p + "ffn_norm.weight", [H], rng.standard_normal(H).astype(np.float32))
        add_q4k(p + "attn_q.weight", [H, NH * HD], NH * HD * H)
        add_q4k(p + "attn_k.weight", [H, NKV * HD], NKV * HD * H)
        add_q4k(p + "attn_v.weight", [H, NKV * HD], NKV * HD * H)
        add_q4k(p + "attn_output.weight", [NH * HD, H], H * NH * HD)
        add_f32(p + "attn_q_norm.weight", [HD], rng.standard_normal(HD).astype(np.float32))
        add_f32(p + "attn_k_norm.weight", [HD], rng.standard_normal(HD).astype(np.float32))
        add_q4k(p + "ffn_gate.weight", [H, INTER], INTER * H)
        add_q4k(p + "ffn_up.weight", [H, INTER], INTER * H)
        add_q4k(p + "ffn_down.weight", [INTER, H], H * INTER)
        add_bf16(p + "attn_conv_proj.weight", [H, H // 4],
                 rng.standard_normal((H // 4, H)).astype(np.float32) * 0.1)
        add_f32(p + "attn_conv_base", [H, 2, 2], rng.standard_normal((2, 2, H)).astype(np.float32) * 0.1)
        add_bf16(p + "ffn_conv_proj.weight", [H, H // 4],
                 rng.standard_normal((H // 4, H)).astype(np.float32) * 0.1)
        add_f32(p + "ffn_conv_base", [H, 2, 2], rng.standard_normal((2, 2, H)).astype(np.float32) * 0.1)

    # ---- write the GGUF v3 file ----
    out = bytearray()
    out += struct.pack("<I", gr.GGUF_MAGIC)
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))

    def write_str(s):
        b = s.encode("utf-8")
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)

    def write_value(v):
        if isinstance(v, str):
            out.extend(struct.pack("<I", 8))
            write_str(v)
        elif isinstance(v, bool):
            out.extend(struct.pack("<I?", 7, v))
        elif isinstance(v, int):
            out.extend(struct.pack("<Ii", 5, v))
        elif isinstance(v, float):
            out.extend(struct.pack("<If", 6, v))
        elif isinstance(v, list):
            out.extend(struct.pack("<I", 9))
            if all(isinstance(x, int) for x in v):
                out.extend(struct.pack("<IQ", 5, len(v)))
                out.extend(struct.pack("<%di" % len(v), *v))
            else:
                raise ValueError("unsupported array")
        else:
            raise ValueError("unsupported type %r" % type(v))

    for k, v in metadata.items():
        write_str(k)
        write_value(v)

    # tensor infos
    data_offset = 0
    infos = []
    for name, dims, type_id, data in tensors:
        write_str(name)
        out.extend(struct.pack("<I", len(dims)))
        for d in dims:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", type_id, data_offset))
        infos.append((name, data))
        data_offset += len(data)
        # align to 32
        data_offset = (data_offset + 31) & ~31

    # pad to alignment, then tensor data
    align = 32
    while len(out) % align:
        out.append(0)
    for name, data in infos:
        out.extend(data)
        while len(out) % align:
            out.append(0)

    path.write_bytes(bytes(out))
    return refs


class GGUFDequantTest(unittest.TestCase):
    """The Q4_K and BF16 dequantization against references written straight from the ggml C code."""

    def test_q4_k_dequant_matches_reference(self):
        rng = np.random.default_rng(123)
        for _ in range(20):
            block, ref = make_q4_k_block(rng)
            got = gr.dequant_q4_k(block.tobytes(), 256)
            np.testing.assert_array_equal(got, ref)

    def test_q4_k_multi_block(self):
        rng = np.random.default_rng(456)
        blocks = []
        refs = []
        for _ in range(5):
            b, r = make_q4_k_block(rng)
            blocks.append(b)
            refs.append(r)
        data = b"".join(b.tobytes() for b in blocks)
        got = gr.dequant_q4_k(data, 5 * 256)
        np.testing.assert_array_equal(got, np.concatenate(refs))

    def test_bf16_dequant_exact(self):
        rng = np.random.default_rng(789)
        arr = rng.standard_normal((64, 128)).astype(np.float32)
        bits = (arr.view(np.uint32) >> 16).astype(np.uint16)
        got = gr.dequant_bf16(bits.tobytes(), [64, 128])
        want = (bits.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(got, want)

    def test_numpy_shape_reverses(self):
        self.assertEqual(gr.numpy_shape([6656, 256]), [256, 6656])
        self.assertEqual(gr.numpy_shape([6656, 2, 2]), [2, 2, 6656])
        self.assertEqual(gr.numpy_shape([128]), [128])


class PackFromGGUFTest(unittest.TestCase):
    """The full --from-gguf pack path on a synthetic GGUF: names, cfg, taps, mask, index agreement."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.gguf_path = cls.dir / "synthetic.gguf"
        cls.refs = write_synthetic_gguf(cls.gguf_path)
        cls.pack_path = cls.dir / "out.pack"
        pk.pack_from_gguf(str(cls.gguf_path), str(cls.pack_path), say=lambda *_: None, q4=True,
                          mask_token=MASK_TOKEN, source="synthetic/test 12345678")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cfg_lines(self):
        cfg_lines, tensors, base = pk.read_index(str(self.pack_path))
        cfg = {}
        for ln in cfg_lines:
            _, k, v = ln.split(" ", 2)
            cfg[k] = v
        self.assertEqual(cfg["hidden"], str(H))
        self.assertEqual(cfg["layers"], str(L))
        self.assertEqual(cfg["heads"], str(NH))
        self.assertEqual(cfg["kv_heads"], str(NKV))
        self.assertEqual(cfg["head_dim"], str(HD))
        self.assertEqual(cfg["inter"], str(INTER))
        self.assertEqual(cfg["window"], str(WINDOW))
        self.assertEqual(cfg["rope_theta"], "500000.0")
        self.assertEqual(cfg["block"], "16")
        self.assertEqual(cfg["conv_group"], "16")
        self.assertEqual(cfg["conv_kernel"], "2")
        self.assertEqual(cfg["rank"], str(RANK))
        self.assertEqual(cfg["top_k"], "16")
        self.assertEqual(cfg["vocab"], str(VOCAB))
        self.assertEqual(cfg["mask_token"], str(MASK_TOKEN))
        self.assertEqual(cfg["source"], "synthetic/test_12345678")

    def test_taps_lowered_from_layer_inputs(self):
        cfg_lines, _, _ = pk.read_index(str(self.pack_path))
        taps_line = next(ln for ln in cfg_lines if ln.startswith("cfg taps "))
        got = [int(x) for x in taps_line.split()[2].split(",")]
        self.assertEqual(got, TAPS_PACK)
        self.assertEqual(got, [x - 1 for x in TAPS_INPUT])

    def test_tensor_names_mapped(self):
        _, tensors, _ = pk.read_index(str(self.pack_path))
        names = {t["name"] for t in tensors}
        expected = {
            "fc.weight", "hidden_norm.weight", "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        }
        for ly in range(L):
            p = "layers.%d." % ly
            expected |= {p + n for n in (
                "input_layernorm.weight", "post_attention_layernorm.weight",
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                "attention_conv.kernel_projection.weight", "attention_conv.base_kernel",
                "mlp_conv.kernel_projection.weight", "mlp_conv.base_kernel")}
        self.assertEqual(names, expected)

    def test_no_gguf_names_leak(self):
        _, tensors, _ = pk.read_index(str(self.pack_path))
        for t in tensors:
            self.assertFalse(t["name"].startswith("blk."), t["name"])
            self.assertFalse(t["name"].startswith("selector_"), t["name"])
            self.assertNotIn("attn_", t["name"].replace("self_attn.", ""), t["name"])

    def test_matrix_dtypes_and_shapes(self):
        _, tensors, _ = pk.read_index(str(self.pack_path))
        by_name = {t["name"]: t for t in tensors}
        # Q4_K matrices -> q4_0
        self.assertEqual(by_name["fc.weight"]["dtype"], "q4_0")
        self.assertEqual((by_name["fc.weight"]["rows"], by_name["fc.weight"]["cols"]),
                         (H, len(TAPS_PACK) * H))
        self.assertEqual(by_name["layers.0.self_attn.q_proj.weight"]["dtype"], "q4_0")
        self.assertEqual((by_name["layers.0.self_attn.q_proj.weight"]["rows"],
                          by_name["layers.0.self_attn.q_proj.weight"]["cols"]), (NH * HD, H))
        self.assertEqual((by_name["layers.0.mlp.down_proj.weight"]["rows"],
                          by_name["layers.0.mlp.down_proj.weight"]["cols"]), (H, INTER))
        # BF16 projections -> q4_0 (requantized)
        self.assertEqual(by_name["layers.0.attention_conv.kernel_projection.weight"]["dtype"], "q4_0")
        self.assertEqual((by_name["layers.0.attention_conv.kernel_projection.weight"]["rows"],
                          by_name["layers.0.attention_conv.kernel_projection.weight"]["cols"]), (H // 4, H))
        self.assertEqual(by_name["candidate_selector.hidden_projection.weight"]["dtype"], "q4_0")
        # F32 norms and conv bases -> f32
        self.assertEqual(by_name["hidden_norm.weight"]["dtype"], "f32")
        self.assertEqual(by_name["norm.weight"]["dtype"], "f32")
        self.assertEqual(by_name["layers.0.input_layernorm.weight"]["dtype"], "f32")
        self.assertEqual(by_name["layers.0.attention_conv.base_kernel"]["dtype"], "f32")
        self.assertEqual(by_name["layers.0.attention_conv.base_kernel"]["rows"], 4 * H)
        # BF16 codebooks -> bf16 (byte-copied, not q4_selector)
        self.assertEqual(by_name["candidate_selector.predecessor_codebook"]["dtype"], "bf16")
        self.assertEqual((by_name["candidate_selector.predecessor_codebook"]["rows"],
                          by_name["candidate_selector.predecessor_codebook"]["cols"]), (VOCAB, RANK))

    def test_f32_norms_byte_copied(self):
        _, tensors, base = pk.read_index(str(self.pack_path))
        data = self.pack_path.read_bytes()
        by_name = {t["name"]: t for t in tensors}
        t = by_name["hidden_norm.weight"]
        got = data[base + t["offset"]:base + t["offset"] + t["bytes"]]
        want = np.ascontiguousarray(self.refs["enc.output_norm.weight"], np.float32).tobytes()
        self.assertEqual(got, want)

    def test_conv_base_byte_copied(self):
        _, tensors, base = pk.read_index(str(self.pack_path))
        data = self.pack_path.read_bytes()
        by_name = {t["name"]: t for t in tensors}
        t = by_name["layers.0.attention_conv.base_kernel"]
        got = data[base + t["offset"]:base + t["offset"] + t["bytes"]]
        want = np.ascontiguousarray(self.refs["blk.0.attn_conv_base"], np.float32).tobytes()
        self.assertEqual(got, want)

    def test_codebook_byte_copied(self):
        _, tensors, base = pk.read_index(str(self.pack_path))
        data = self.pack_path.read_bytes()
        by_name = {t["name"]: t for t in tensors}
        t = by_name["candidate_selector.predecessor_codebook"]
        got = data[base + t["offset"]:base + t["offset"] + t["bytes"]]
        # the GGUF stores BF16 bits; the pack byte-copies them
        src_bits = (np.ascontiguousarray(self.refs["selector_predecessor.weight"], np.float32)
                    .view(np.uint32) >> 16).astype(np.uint16)
        self.assertEqual(got, src_bits.tobytes())

    def test_q4k_matrix_requantized(self):
        """A Q4_K matrix in the GGUF becomes valid Q4_0 blocks in the pack (dequantized then requantized)."""
        _, tensors, base = pk.read_index(str(self.pack_path))
        data = self.pack_path.read_bytes()
        by_name = {t["name"]: t for t in tensors}
        t = by_name["layers.0.self_attn.q_proj.weight"]
        self.assertEqual(t["bytes"], t["rows"] * t["cols"] // 32 * 18)
        # dequantize the pack's Q4_0 and compare within one quantization step of the GGUF's Q4_K values
        raw = data[base + t["offset"]:base + t["offset"] + t["bytes"]]
        blocks = np.frombuffer(raw, np.uint8).reshape(t["rows"], t["cols"] // 32, 18)
        d = blocks[..., :2].copy().view(np.float16)[..., 0].astype(np.float32)
        q = np.concatenate([blocks[..., 2:] & 15, blocks[..., 2:] >> 4], axis=-1).astype(np.float32) - 8
        deq = (q * d[..., None]).reshape(t["rows"], t["cols"])
        ref = self.refs["blk.0.attn_q.weight"]
        step = np.abs(d)[..., None].repeat(32, -1).reshape(t["rows"], t["cols"])
        self.assertTrue(np.all(np.abs(deq - ref) <= 1.01 * step + 1e-6))

    def test_pack_header(self):
        data = self.pack_path.read_bytes()
        self.assertEqual(data[:4], b"DF2P")
        version, index_len = struct.unpack("<II", data[4:12])
        self.assertEqual(version, 1)
        self.assertEqual((12 + index_len) % 4096, 0)

    def test_mask_token_from_tokenizer_ggml_metadata(self):
        """Without --mask-token, the pack reads tokenizer.ggml.mask_token_id (the real artifact's key).

        The synthetic GGUF carries only tokenizer.ggml.mask_token_id (no dflash.mask_token_id),
        matching the real Muse Glimmer artifact's header layout."""
        out = self.dir / "out2.pack"
        pk.pack_from_gguf(str(self.gguf_path), str(out), say=lambda *_: None, q4=True,
                          source="synthetic/test 12345678")
        cfg_lines, _, _ = pk.read_index(str(out))
        mask_line = next(ln for ln in cfg_lines if ln.startswith("cfg mask_token "))
        self.assertEqual(mask_line.split()[2], str(MASK_TOKEN))


if __name__ == "__main__":
    unittest.main()
