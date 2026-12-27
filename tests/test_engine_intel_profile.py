# SPDX-FileCopyrightText: 2026 the XeWay contributors
# SPDX-License-Identifier: MIT
"""Host-only checks for the Intel-only engine build profile (no compiler, no GPU)."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CMAKE = ROOT / "engine" / "CMakeLists.txt"
INSTALL = ROOT / "install.sh"


class IntelOnlyBuildProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmake = CMAKE.read_text()
        cls.install = INSTALL.read_text()

    def test_cmake_profile_option_forces_intel_only_modes(self):
        self.assertIn("option(XEWAY_INTEL_ONLY", self.cmake)
        start = self.cmake.index("if(XEWAY_INTEL_ONLY)")
        end = self.cmake.index('message(STATUS "XeWay: Intel Arc only', start)
        end = self.cmake.index("\n", end)
        block = self.cmake[start:end]
        for phrase in ("Linux only", "STRATA_LICENSE", "free (no CUDA/oneMKL/contrib build)",
                       "STRATA_CUDA_ARCHS", "STRATA_HIP_ARCHS", "STRATA_ONEMKL",
                       "XEWAY_INTEL_ONLY=1", "no CUDA/HIP/oneMKL/Windows"):
            self.assertIn(phrase, block)

    def test_installer_uses_the_intel_only_profile_for_both_geometries(self):
        configs = re.findall(r"cmake -G Ninja -S \"\$ENGINE\".*?(?=\n\s*>)", self.install, re.S)
        self.assertEqual(len(configs), 2, "expected the normal and tensor-parallel configure commands")
        for cmd in configs:
            self.assertIn("-DXEWAY_INTEL_ONLY=ON", cmd)
            self.assertIn("-DSTRATA_LICENSE=free", cmd)
            self.assertIn("-DSTRATA_CUDA_ARCHS=", cmd)
            self.assertIn("-DSTRATA_HIP_ARCHS=", cmd)
            self.assertIn("-DSTRATA_ONEMKL=OFF", cmd)

    def test_vendor_cuda_hip_modules_are_pruned(self):
        self.assertFalse((ROOT / "engine" / "src" / "kernels" / "cuda").exists())
        self.assertFalse((ROOT / "engine" / "src" / "kernels" / "hip").exists())
        self.assertFalse((ROOT / "engine" / "third_party" / "main" / "cutlass").exists())
        self.assertFalse((ROOT / "engine" / "third_party" / "main" / "comfy-kitchen").exists())
        self.assertNotIn("strata_hip_kitchen", self.cmake)
        self.assertNotIn("_strata_cutlass_src", self.cmake)
        for rel in ("engine/third_party/main/aotriton", "engine/third_party/main/cudnn-frontend",
                    "engine/tools/package/windows.sh", "engine/tools/package/windows_bundle.py",
                    "engine/tools/package/win_rocm.sh", "engine/cmake/toolchain-windows-msvc.cmake"):
            self.assertFalse((ROOT / rel).exists(), rel)
        self.assertNotIn("windows/cuda12.4", (ROOT / "engine/tools/package/build.sh").read_text())
        for vendor in ("AOTriton", "cuDNN Frontend", "cudnn-frontend"):
            self.assertNotIn(vendor, (ROOT / "engine/tools/package/engine_notices.py").read_text())


class SeededRequestDeterminism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = (ROOT / "engine" / "src" / "program" / "generate.cpp").read_text()
        cls.policy = (ROOT / "engine" / "include" / "strata" / "spec" / "draft_policy.hpp").read_text()

    def test_explicit_seed_forces_deterministic_window_and_disables_lookups(self):
        self.assertIn("req_deterministic = req_seed != 0;", self.gen)
        self.assertIn("req_minp_rule = true;", self.gen)
        self.assertIn("req_spec_min_p = 0.0;", self.gen)
        self.assertIn("const bool req_sfx = !req_deterministic && o.suffix_draft > 0;", self.gen)
        self.assertIn("if (req_deterministic) req_gumbel = false;", self.gen)
        self.assertIn("explicit sampling seed", self.policy)


if __name__ == "__main__":
    unittest.main()
