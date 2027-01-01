"""Unit tests for NemoChonk-Nano --kv int8 memory accounting, release gating, and CLI/preset settings."""
import importlib.machinery
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli_nc_kv", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli_nc_kv", _loader)
assert _spec is not None
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

GiB = 1024 ** 3


class NemoChonkKvInt8Test(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rel_new = self.tmp / "release" / "xeway-2.0.0"
        (self.rel_new / "engine").mkdir(parents=True)
        (self.rel_new / "engine" / "strata").write_text("", encoding="utf-8")
        (self.rel_new / "BUILDINFO").write_text(
            "release: xeway-2.0.0\nfeatures: nemochonk nemochonk-vision nemochonk-kv-int8\n",
            encoding="utf-8",
        )
        self.rel_old = self.tmp / "release" / "xeway-1.3.1"
        (self.rel_old / "engine").mkdir(parents=True)
        (self.rel_old / "engine" / "strata").write_text("", encoding="utf-8")
        (self.rel_old / "BUILDINFO").write_text(
            "release: xeway-1.3.1\nfeatures: nemochonk nemochonk-vision\n",
            encoding="utf-8",
        )
        self.pack = self.tmp / "pack"
        self.pack.mkdir()
        resident_b = int(50 * GiB)
        (self.pack / "xeway_model.json").write_text(
            json.dumps({
                "format": "xeway-native-nemochonk-v1",
                "tensor_store": {"bytes": resident_b},
                "files": [{"path": "tensors.bin", "bytes": resident_b}],
            }),
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _make_config(self, rel: Path, ctx: int = 131072, par: int = 2, kv: str | None = None) -> dict:
        cfg_path = self.tmp / "xeway-nemochonk-autoround-native.json"
        args = [
            "--native", str(self.pack),
            "--max-context", str(ctx),
            "--spec", "3",
            "--layer-split", "21",
            "--split-device", "0000:07:00.0",
        ]
        if kv:
            args += ["--kv", kv]
        cfg = {
            "exe": str(rel / "engine" / "strata"),
            "gpu_pci": "0000:03:00.0",
            "layer_split": "21",
            "parallel": par,
            "args": args,
            "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"},
            "xeway": {"family": "nemochonk-autoround-native", "port": 32123, "network": False},
        }
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return {"id": "xeway-nemochonk-autoround-native", "path": str(cfg_path), "cfg": cfg}

    def test_kv_token_accounting_across_all_nemochonk_families(self):
        nc_fams = [e for e in X.CATALOG if e.get("arch") == "nemochonk"]
        self.assertGreaterEqual(len(nc_fams), 4)
        for e in nc_fams:
            self.assertEqual(X.kv_token_for(e, None), 11520)
            self.assertEqual(X.kv_token_for(e, "fp16"), 11520)
            self.assertEqual(X.kv_token_for(e, "int8"), 7056)

    def test_model_need_and_fit_savings_for_native_and_gguf(self):
        m_fp16 = self._make_config(self.rel_new, ctx=131072, par=2, kv=None)
        m_int8 = self._make_config(self.rel_new, ctx=131072, par=2, kv="int8")
        need_fp16 = X.model_need(m_fp16)
        need_int8 = X.model_need(m_int8)
        self.assertEqual(need_fp16["kv_token"], 11520)
        self.assertEqual(need_int8["kv_token"], 7056)

        host = {
            "cards": 2,
            "vram": 64 * GiB,
            "card_vram": 32 * GiB,
            "vram_use": 61 * GiB,
            "ram": 96 * GiB,
            "ram_use": 88 * GiB,
            "split": True,
        }
        ft_fp16 = X.fit(need_fp16, host, 131072, 2)
        ft_int8 = X.fit(need_int8, host, 131072, 2)
        self.assertEqual(ft_fp16["kv"] - ft_int8["kv"], (11520 - 7056) * 131072 * 2)

        # Also check GGUF path model_need
        gguf_file = self.tmp / "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf"
        gguf_file.write_bytes(b"0" * 1024)
        gguf_cfg = {
            "exe": str(self.rel_new / "engine" / "strata"),
            "args": ["--native", str(gguf_file), "--max-context", "131072", "--kv", "int8"],
            "xeway": {"family": "nemochonk-unsloth"},
        }
        gguf_need = X.model_need({"id": "xeway-nemochonk-unsloth-ud-q4-k-xl", "cfg": gguf_cfg})
        self.assertEqual(gguf_need["kv_token"], 7056)

    def test_release_gate_and_allowed_kv_types(self):
        m_old = self._make_config(self.rel_old)
        e = X.family_of(m_old)
        types_old, why_old = X.kv_types_for(e, m_old["cfg"])
        self.assertEqual(types_old, ())
        self.assertIn("nemochonk-kv-int8", why_old)
        with self.assertRaisesRegex(ValueError, "nemochonk-kv-int8"):
            X.save_extras(m_old, kv="int8")
        self.assertIsNone(X.arg_of(json.loads(Path(m_old["path"]).read_text()), "--kv"))

        m_new = self._make_config(self.rel_new)
        types_new, why_new = X.kv_types_for(e, m_new["cfg"])
        self.assertEqual(types_new, ("int8", "fp16"))
        self.assertEqual(why_new, "")

        cards = [("0000:03:00.0", "Arc Pro B70"), ("0000:07:00.0", "Arc Pro B70")]
        host = {"cards": 2, "vram": 64 * GiB, "card_vram": 32 * GiB, "vram_use": 61 * GiB,
                "ram": 96 * GiB, "ram_use": 88 * GiB}
        with mock.patch.object(X, "_intel_cards", return_value=cards), \
             mock.patch.object(X, "host_memory", return_value=host):
            X.save_extras(m_new, kv="int8")
            self.assertEqual(X.arg_of(m_new["cfg"], "--kv"), "int8")
            with self.assertRaisesRegex(ValueError, "int8, fp16"):
                X.save_extras(m_new, kv="q4_0")
            self.assertEqual(X.arg_of(json.loads(Path(m_new["path"]).read_text()), "--kv"), "int8")
            X.save_extras(m_new, kv="fp16")
            self.assertEqual(X.arg_of(m_new["cfg"], "--kv"), "fp16")
            X.save_extras(m_new, kv="default")
            self.assertIsNone(X.arg_of(m_new["cfg"], "--kv"))

    def test_apply_settings_bidirectional_context_and_kv_transitions(self):
        # Tight RAM host so NC_SPILL cannot absorb overflow: 2 cards with 61 GiB usable VRAM, 50 GiB pack + 5.8 GiB fixed
        # leaves 5.2 GiB for KV + scratch.
        # At ctx=131072, par=2 on 2 cards:
        #   fp16 KV = 11520*131072*2 + 2048*131072*2 + 0.236 GiB = 3.55 GiB (fits)
        # At ctx=262144, par=2 on 2 cards:
        #   fp16 KV = 11520*262144*2 + 2048*262144*2 + 0.236 GiB = 6.86 GiB (> 5.2 GiB, no RAM for spill -> fails!)
        #   int8 KV =  7056*262144*2 + 2048*262144*2 + 0.236 GiB = 4.68 GiB (<= 5.2 GiB -> fits all in VRAM!)
        cards = [("0000:03:00.0", "Arc Pro B70"), ("0000:07:00.0", "Arc Pro B70")]
        tight_host = {
            "cards": 2, "vram": 64 * GiB, "card_vram": 32 * GiB, "vram_use": 61 * GiB,
            "ram": 4 * GiB, "ram_use": 0,
        }
        m = self._make_config(self.rel_new, ctx=131072, par=2, kv=None)
        with mock.patch.object(X, "_intel_cards", return_value=cards), \
             mock.patch.object(X, "host_memory", return_value=tight_host):
            # 262K x 2 fails with fp16
            with self.assertRaises(ValueError):
                X.apply_settings(m, {"context": 262144, "concurrency": 2})
            # Switching up to (262K x 2, kv=int8) succeeds atomically
            X.apply_settings(m, {"context": 262144, "concurrency": 2, "kv": "int8"})
            self.assertEqual(X.ctx_of(m["cfg"]), 262144)
            self.assertEqual(X.arg_of(m["cfg"], "--kv"), "int8")
            # Switching back to fp16 while keeping 262K x 2 is rejected
            with self.assertRaises(ValueError):
                X.save_extras(m, kv="fp16")
            self.assertEqual(X.arg_of(json.loads(Path(m["path"]).read_text()), "--kv"), "int8")
            # Lowering context back to 131K while restoring fp16 succeeds atomically
            X.apply_settings(m, {"context": 131072, "concurrency": 2, "kv": "fp16"})
            self.assertEqual(X.ctx_of(m["cfg"]), 131072)
            self.assertEqual(X.arg_of(m["cfg"], "--kv"), "fp16")


if __name__ == "__main__":
    unittest.main()
