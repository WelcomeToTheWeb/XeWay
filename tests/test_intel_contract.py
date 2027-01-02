"""Validate the Intel-only support contract and its documentation links.

This is a host-only text/document contract test. It does not start a server, read model weights, or use a GPU.
Run: python3 -m unittest -q tests/test_intel_contract.py
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "docs" / "INTEL_SUPPORT_CONTRACT.md"
README = ROOT / "README.md"
MODELS = ROOT / "MODELS.md"
AGENTS = ROOT / "AGENTS.md"
PROCESS = ROOT / "docs" / "MODEL_IMPLEMENTATION.md"
ENGINE_NOTES = (
    ROOT / "engine" / "AGENTS.md",
    ROOT / "engine" / "CONTRIBUTING.md",
    ROOT / "engine" / "CONTRIBUTING.ja.md",
    ROOT / "engine" / "README.md",
    ROOT / "engine" / "README.ja.md",
    ROOT / "engine" / "docs" / "INSTALL.md",
    ROOT / "engine" / "docs" / "MULTIGPU.md",
    ROOT / "engine" / ".claude" / "skills" / "release" / "SKILL.md",
)


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


class IntelOnlyContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = CONTRACT.read_text()
        cls.flat = flat(cls.contract)

    def test_contract_names_both_intel_generations_and_card_scaling(self):
        for phrase in (
            "Intel Arc GPUs only",
            "-DXEWAY_INTEL_ONLY=ON",
            "Alchemist",
            "Xe1",
            "Battlemage",
            "Xe2",
            "VRAM classes",
            "1, 2, 3–4, and up to 8 cards",
            "measured on hardware",
            "host/unit/mock tests",
            "unmeasured",
            "Never hard-code a card count, VRAM size, slot cap, or model limit",
        ):
            self.assertIn(phrase, self.flat)

    def test_non_intel_vendors_are_explicitly_out_of_scope(self):
        for phrase in (
            "NVIDIA and AMD GPUs receive no XeWay support",
            "Do not add their compatibility promises, catalog entries, release gates, qualification runs, benchmark claims, or optimization work",
            "Windows, and other accelerator vendors are not XeWay support targets",
            "not advertised as XeWay support",
        ):
            self.assertIn(phrase, self.flat)

    def test_artifact_tiers_and_native_primary_policy_are_recorded(self):
        for phrase in (
            "Tier A — XeWay Native (GGUF-free Intel-native packs)",
            "Primary runtime path",
            "MXFP4",
            "AutoRound4",
            "INTEL_QUANTIZATION_PLAYBOOK.md",
            "Optional fallback — vLLM-XPU sidecar",
            "vllm/vllm-openai-xpu@sha256:",
            "do not build or maintain a custom vLLM image",
            "no `--enforce-eager`",
            "CUDA-only flags",
            "`--moe-backend marlin`",
            "Tier B — GGUF",
            "Quality over speed",
            "must be opt-in and never enabled by default",
        ):
            self.assertIn(phrase, self.flat)
        for stale in (
            "Superseded 2026-12-30",
            "vLLM-XPU sidecar first",
            "Native engine W4A16/compressed-tensors support is deferred",
        ):
            self.assertNotIn(stale, self.flat)

    def test_local_storage_benchmark_rule_and_evidence_fields_are_exact(self):
        for phrase in (
            "local storage",
            "CIFS/SMB/NFS network share is **not valid storage for a qualified benchmark**",
            "storage-regression experiment",
            "118 s to 58 s",
            "machine and GPU generation/model, card count, and VRAM per card",
            "model family, artifact tier, quant/format, and artifact revision or pin",
            "context length, concurrency, modality, and layout",
            "XeWay release and engine SHA-256",
            "storage location and filesystem class",
            "command/config and the evidence path",
        ):
            self.assertIn(phrase, self.flat)

    def test_release_gate_checks_are_present(self):
        for phrase in (
            "Target hardware is Intel Arc Alchemist and Battlemage; no NVIDIA/AMD cells are required or claimed",
            "advertised hardware shapes are listed as measured, host-tested, or unmeasured",
            "Tier A XeWay Native pack, optional vLLM-XPU sidecar, or Tier B GGUF",
            "Every benchmark/qualification number satisfies section 4, including local storage",
            "Vendor-neutral inherited engine code is not advertised as XeWay support",
        ):
            self.assertIn(phrase, self.flat)
        self.assertGreaterEqual(self.contract.count("- [ ]"), 7)

    def test_root_docs_point_to_contract_and_state_intel_only_support(self):
        readme = flat(README.read_text())
        models = flat(MODELS.read_text())
        agents = flat(AGENTS.read_text())
        process = flat(PROCESS.read_text())
        self.assertIn("Intel Arc only", readme)
        self.assertIn("NVIDIA and AMD GPUs are out of scope", readme)
        self.assertIn("docs/INTEL_SUPPORT_CONTRACT.md", readme)
        self.assertIn("Supported hardware:** Intel Arc only", models)
        self.assertIn("NVIDIA and AMD are out of scope", models)
        self.assertIn("docs/INTEL_SUPPORT_CONTRACT.md", models)
        self.assertIn("Intel-only support contract", agents)
        self.assertIn("docs/INTEL_SUPPORT_CONTRACT.md", agents)
        self.assertIn("CIFS/SMB/NFS", agents)
        self.assertIn("Alchemist and Battlemage", agents)
        self.assertIn("Intel Arc only", process)
        self.assertIn("INTEL_SUPPORT_CONTRACT.md", process)
        self.assertIn("no CIFS/SMB/NFS", process)

    def test_engine_guidance_carries_the_xeway_scope_notice(self):
        for path in ENGINE_NOTES:
            with self.subTest(path=str(path.relative_to(ROOT))):
                text = path.read_text()
                self.assertRegex(text, r"XeWay (scope|の対象範囲)")
                self.assertIn("INTEL_SUPPORT_CONTRACT.md", text)
                self.assertIn("Alchemist", text)


if __name__ == "__main__":
    unittest.main()
