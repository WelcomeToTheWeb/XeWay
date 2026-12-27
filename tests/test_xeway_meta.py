# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only compile/run test of the C++ model.meta parser (no engine build, no GPU)."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "engine" / "include" / "strata" / "artifact" / "xeway_meta.hpp"


@unittest.skipUnless(shutil.which("g++"), "g++ not installed")
class XewayMetaParser(unittest.TestCase):
    def test_parses_generated_meta_and_refuses_malformed_lines(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            meta = td / "model.meta"
            (td / "good.cpp").write_text(
                '#include "strata/artifact/xeway_meta.hpp"\n'
                "#include <cstdio>\n"
                "int main(int argc, char** argv) {\n"
                "  strata::artifact::XewayMeta m; std::string err;\n"
                "  if (!strata::artifact::read_xeway_meta(argv[1], m, err)) { std::printf(\"ERR %s\\n\", err.c_str()); return 1; }\n"
                "  int64_t bc = 0, eos = 0; std::vector<int64_t> rec, mult; double eps = 0, base = 0;\n"
                "  if (!m.integer(\"qwen4exp.block_count\", bc) || bc != 41) return 2;\n"
                "  if (m.str(\"general.architecture\") != \"qwen4exp\") return 3;\n"
                "  if (!m.int_array(\"qwen4exp.attention.recurrent_layers\", rec) || rec.size() != 41 || rec[3] != 0) return 4;\n"
                "  if (!m.int_array(\"qwen4exp.ple.layer_multipliers\", mult) || mult.size() != 3) return 5;\n"
                "  if (!m.number(\"qwen4exp.attention.layer_norm_rms_epsilon\", eps) || eps != 1e-06) return 6;\n"
                "  if (!m.number(\"qwen4exp.rope.freq_base\", base) || base != 10000000) return 7;\n"
                "  if (!m.integer(\"qwen4exp.ple.eos_token_id\", eos) || eos != 248044) return 8;\n"
                "  std::printf(\"OK %lld %zu\\n\", (long long) bc, rec.size());\n"
                "  return 0;\n"
                "}\n")
            subprocess.run(["g++", "-std=c++17", "-I", str(ROOT / "engine" / "include"), str(td / "good.cpp"),
                            "-o", str(td / "good")], check=True)
            meta.write_text(
                "# xeway native model meta v1\n"
                "general.architecture string qwen4exp\n"
                "qwen4exp.block_count u32 41\n"
                "qwen4exp.attention.layer_norm_rms_epsilon f32 1e-06\n"
                "qwen4exp.rope.freq_base f32 10000000\n"
                "qwen4exp.attention.recurrent_layers array_bool "
                + ",".join(["1"] * 3 + ["0"] + ["1"] * 3 + ["0"] * 34) + "\n"
                "qwen4exp.ple.layer_multipliers array_i64 23703573157769,20109073645365,8052911324071\n"
                "qwen4exp.ple.eos_token_id u32 248044\n")
            r = subprocess.run([str(td / "good"), str(meta)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertTrue(r.stdout.startswith("OK 41 41"))
            # malformed scalar and duplicate key are refused
            (td / "bad.cpp").write_text(
                '#include "strata/artifact/xeway_meta.hpp"\n'
                "int main(int argc, char** argv) { strata::artifact::XewayMeta m; std::string e; "
                "return strata::artifact::read_xeway_meta(argv[1], m, e) ? 0 : 3; }\n")
            subprocess.run(["g++", "-std=c++17", "-I", str(ROOT / "engine" / "include"), str(td / "bad.cpp"),
                            "-o", str(td / "bad")], check=True)
            for body in ("qwen4exp.block_count u32 41 extra\n", "qwen4exp.block_count u32 41\nqwen4exp.block_count u32 42\n",
                         "qwen4exp.block_count nonsense 4\n"):
                meta.write_text(body)
                self.assertNotEqual(subprocess.run([str(td / "bad"), str(meta)]).returncode, 0, body)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(shutil.which("g++"), "g++ not installed")
class XewayNativeBridge(unittest.TestCase):
    """Host compile/run check of the model.meta -> ModelSpec/PleConsts/raw-PLE path (no engine build)."""

    META = """
general.architecture string qwen4exp
qwen4exp.block_count u32 5
qwen4exp.nextn_predict_layers u32 1
qwen4exp.context_length u32 1024
qwen4exp.embedding_length u32 128
qwen4exp.embedding_length_per_layer_input u32 8
qwen4exp.expert_count u32 256
qwen4exp.expert_used_count u32 8
qwen4exp.expert_feed_forward_length u32 128
qwen4exp.expert_shared_feed_forward_length u32 128
qwen4exp.attention.head_count u32 2
qwen4exp.attention.head_count_kv u32 1
qwen4exp.attention.key_length u32 32
qwen4exp.attention.value_length u32 32
qwen4exp.attention.layer_norm_rms_epsilon f32 1e-06
qwen4exp.full_attention_interval u32 4
qwen4exp.attention.recurrent_layers array_bool 1,1,1,0,0
qwen4exp.attention.indexer.head_count u32 2
qwen4exp.attention.indexer.key_length u32 8
qwen4exp.attention.indexer.top_k u32 16
qwen4exp.hyper_connection.count u32 2
qwen4exp.hyper_connection.low_rank u32 8
qwen4exp.ssm.conv_kernel u32 2
qwen4exp.ssm.group_count u32 2
qwen4exp.ssm.inner_size u32 64
qwen4exp.ssm.state_size u32 16
qwen4exp.ssm.time_step_rank u32 4
qwen4exp.ple.conv_kernel u32 2
qwen4exp.ple.ngram_size u32 3
qwen4exp.ple.heads_per_ngram u32 8
qwen4exp.ple.layers array_i32 1
qwen4exp.ple.eos_token_id u32 99
qwen4exp.ple.image_token_id u32 98
qwen4exp.ple.layer_multipliers array_i64 11,22,33
qwen4exp.ple.head_vocab_sizes array_i64 10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10
qwen4exp.ple.head_offsets array_i64 0,10,20,30,40,50,60,70,80,90,100,110,120,130,140,150
qwen4exp.rope.dimension_count u32 8
qwen4exp.rope.dimension_sections array_i32 2,2,2,2
qwen4exp.rope.freq_base f32 10000000
""".strip() + "\n"

    def test_meta_maps_to_modelspec_and_ple_consts(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            meta = td / "model.meta"
            meta.write_text(self.META)
            (td / "xeway_model.json").write_text("{}")
            src = td / "bridge.cpp"
            src.write_text(
                '#include "strata/artifact/xeway_native.hpp"\n'
                "#include <cstdio>\n"
                "namespace strata::kernels {\n"
                "strata::kernels::PleConsts ple_artifact_consts() {\n"
                "  strata::kernels::PleConsts c{}; c.eos_token_id = 248044; c.image_token_id = 248056; return c;\n"
                "}\n"
                "}\n"
                "int main(int argc, char** argv) {\n"
                "  strata::artifact::XewayMeta m; std::string err;\n"
                "  if (!strata::artifact::read_xeway_meta(argv[1], m, err)) return 1;\n"
                "  if (!strata::artifact::is_xeway_native_pack_dir(argv[2])) return 2;\n"
                "  strata::ModelSpec s;\n"
                "  if (!strata::artifact::read_model_spec_meta(m, s, err)) { std::printf(\"SPEC %s\\n\", err.c_str()); return 3; }\n"
                "  if (s.arch != strata::ModelArch::Qwen4Exp || s.n_layer != 4 || s.n_nextn != 1 || s.n_embd != 128) return 4;\n"
                "  if (s.recurrent.size() != 5 || !s.recurrent[0] || !s.recurrent[2] || s.recurrent[3] || s.recurrent[4]) return 5;\n"
                "  if (s.n_head_kv.size() != 5 || s.n_head_kv[0] != 1 || s.key_length != 32 || s.rope_dims != 8) return 6;\n"
                "  if (s.hc != 2 || s.hc_low_rank != 8 || s.idx_n_head != 2 || s.idx_key_length != 8 || s.idx_top_k != 16) return 7;\n"
                "  if (s.ssm_d_inner != 64 || s.ssm_d_state != 16 || s.ssm_dt_rank != 4 || s.ssm_n_group != 2) return 8;\n"
                "  if (s.n_expert != 256 || s.n_expert_used != 8 || s.n_ff_exp != 128 || s.n_expert_shared != 1) return 9;\n"
                "  if (s.rope_sections.size() != 4 || s.rope_sections[0] != 2 || s.rope_base != 1e7) return 10;\n"
                "  strata::kernels::PleConsts p;\n"
                "  if (!strata::artifact::ple_consts_from_meta(m, p, err)) { std::printf(\"PLE %s\\n\", err.c_str()); return 11; }\n"
                "  if (p.mult[0] != 11 || p.mult[2] != 33 || p.vocab[0] != 10 || p.offset[15] != 150) return 12;\n"
                "  if (p.eos_token_id != 99 || p.image_token_id != 98) return 13;\n"
                "  std::printf(\"OK\\n\"); return 0;\n"
                "}\n")
            subprocess.run(["g++", "-std=c++20", "-I", str(ROOT / "engine" / "include"), str(src),
                            "-o", str(td / "bridge")], check=True)
            r = subprocess.run([str(td / "bridge"), str(meta), str(td)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(r.stdout.strip(), "OK")
            # wrong architecture and partial PLE constants are refused with an error
            bad = self.META.replace("general.architecture string qwen4exp",
                                    "general.architecture string other")
            meta.write_text(bad)
            r = subprocess.run([str(td / "bridge"), str(meta), str(td)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("SPEC", r.stdout)
            bad = "\n".join(l for l in self.META.splitlines()
                            if not l.startswith("qwen4exp.ple.head_offsets ")) + "\n"
            meta.write_text(bad)
            r = subprocess.run([str(td / "bridge"), str(meta), str(td)], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("PLE", r.stdout)


class NativeEngineWiring(unittest.TestCase):
    """Source-level guard for the native-pack BF16 serving paths (host-only; no engine build or GPU)."""

    def test_prefill_converts_fp16_activation_for_canonical_bf16_weights(self):
        prefill = (ROOT / "engine" / "src" / "prefill" / "prefill.cpp").read_text()
        # The prompt path's native_proj input is FP16 (mixed_h / y_h / attn_h / sh_h).  A canonical BF16 weight
        # matrix must go through the FP16->BF16 activation wrapper, never gm.bf16 on the FP16 bits.
        start = prefill.index("bool native_proj(")
        body = prefill[start:prefill.index("bool native_proj_bf16(", start)]
        self.assertIn("gm.bf16_with_f16_act(X", body)
        self.assertNotIn("gm.bf16(X", body)
        self.assertIn("if (!w->native_data)", body)
        hdr = (ROOT / "engine" / "include" / "strata" / "prefill" / "gemm.hpp").read_text()
        self.assertIn("void bf16_with_f16_act(const uint16_t* X_f16", hdr)
        kh = (ROOT / "engine" / "include" / "strata" / "prefill" / "kernels.hpp").read_text()
        kc = (ROOT / "engine" / "src" / "prefill" / "kernels.cpp").read_text()
        self.assertIn("void f16_to_bf16(const uint16_t* x, uint16_t* y", kh)
        self.assertIn("void f16_to_bf16(const uint16_t* x, uint16_t* y", kc)

    def test_canonical_bf16_verify_paths_do_not_shadow_native_forms(self):
        verify = (ROOT / "engine" / "src" / "core" / "verify.cpp").read_text()
        self.assertIn("return is_bf16_proj(w) && w->native_data == nullptr && w->iq == nullptr;", verify)
        # every branch added for canonical BF16 projections must use the canonical-only predicate
        self.assertNotIn("else if (is_bf16_proj(", verify)
        self.assertNotIn("if (is_bf16_proj(wk)", verify)
        se = (ROOT / "engine" / "src" / "kernels" / "xe" / "shared_expert.cpp").read_text()
        self.assertIn("const bool bf16_all = nw.gate_bf16 && nw.up_bf16 && nw.down_bf16;", se)

    def test_native_q8_dense_loader_head_wiring(self):
        weights = (ROOT / "engine" / "src" / "core" / "weights.cpp").read_text()
        self.assertIn("if (kind == 6)", weights)
        self.assertIn("wr.native_type = strata::kernels::kNativeQ8Rows;", weights)
        self.assertIn("wr.native_q8_1 = native_q8_scratch_;", weights)
        layer = (ROOT / "engine" / "src" / "core" / "layer.cpp").read_text()
        self.assertIn("if (wo->native_data != nullptr) {", layer)
        self.assertIn("if (r.native_data != nullptr) { f = strata::kernels::SForm{}; return true; }", layer)


if __name__ == "__main__":
    unittest.main()
